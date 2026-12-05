"""Two-pass per-modality reliability scoring, dedicated IMU/HR features, and causal baselines.

Breaking the Reliability <-> Reconstruction Circularity (Two Passes):
    Pass 1 (Signal-Intrinsic): `SignalOnlyReliabilityScorer` consumes ONLY
        non-residual features (9 IMU features / 9 HR features) and emits
        initial reliabilities r^(1) -> w^(1). This prevents dead/noisy sensors
        from corrupting the leave-one-out reconstructions of healthy sensors.
    Reconstruction: `SenseFusionNet` uses w^(1) to compute leave-one-out
        reconstructions (recon_mean, recon_logvar) for every modality m from
        M \\ {m}.
    Pass 2 (Residual-Aware): Cross-modal residuals (RMS and z-normalized) are
        appended (11 features total) and passed to `ResidualReliabilityScorer`,
        emitting refined reliabilities r^(2) -> w^(2) and 6-class fault logits.

Design rules:
    1. HR uses its OWN quality feature extractor and separate MLP heads (never
       IMU flatline/repeated-value logic, because ~9 Hz HR naturally repeats).
    2. Drift z-score uses a strictly causal EMA running baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import HR_STALE_THRESHOLD_S, TARGET_FS_HZ
from src.failures import MODALITIES, FailureType

if TYPE_CHECKING:
    from src.models import SenseFusionNet

IMU_NON_RESIDUAL_DIM = 9
IMU_FULL_DIM = 11
HR_NON_RESIDUAL_DIM = 9
HR_FULL_DIM = 11
NUM_FAULT_CLASSES = len(FailureType)


@dataclass
class CausalRunningBaseline:
    """Strictly causal per-modality running mean/std baseline updated only on healthy windows."""

    alpha: float = 0.05
    min_updates: int = 5

    def __post_init__(self) -> None:
        self.mean: dict[str, float] = {m: 0.0 for m in MODALITIES}
        self.var: dict[str, float] = {m: 1.0 for m in MODALITIES}
        self.count: dict[str, int] = {m: 0 for m in MODALITIES}

    def reset(self, modality: str | None = None) -> None:
        mods = [modality] if modality is not None else list(MODALITIES)
        for m in mods:
            self.mean[m] = 0.0
            self.var[m] = 1.0
            self.count[m] = 0

    def drift_zscore(self, modality: str, window: np.ndarray) -> float:
        """Compute causal drift z-score against past baseline before updating it."""
        sig = window[:, 0] if modality == "HR" else window
        finite = sig[np.isfinite(sig)]
        if len(finite) == 0:
            return 5.0
        w_mean = float(np.mean(finite))
        if self.count[modality] < self.min_updates:
            return 0.0
        std = max(float(np.sqrt(self.var[modality])), 0.15)
        return float(min(20.0, abs(w_mean - self.mean[modality]) / std))

    def update(self, modality: str, window: np.ndarray) -> None:
        """Update running EMA mean/variance from a confirmed healthy observed window."""
        sig = window[:, 0] if modality == "HR" else window
        finite = sig[np.isfinite(sig)]
        if len(finite) == 0:
            return
        w_mean = float(np.mean(finite))
        w_var = float(np.var(finite))
        c = self.count[modality]
        if c == 0:
            self.mean[modality] = w_mean
            self.var[modality] = max(w_var, 0.05)
        else:
            a = max(self.alpha, 1.0 / (c + 1)) if c < 20 else self.alpha
            diff = w_mean - self.mean[modality]
            self.mean[modality] = (1.0 - a) * self.mean[modality] + a * w_mean
            self.var[modality] = max(
                0.05, (1.0 - a) * self.var[modality] + a * (w_var + diff * diff)
            )
        self.count[modality] = c + 1


def _safe_hf_energy_ratio(sig: np.ndarray, fs_hz: float, cutoff_hz: float) -> float:
    """Fraction of AC spectral power strictly above cutoff_hz."""
    if sig.shape[0] < 8:
        return 0.0
    centered = sig - np.mean(sig, axis=0, keepdims=True)
    fft_pow = np.abs(np.fft.rfft(centered, axis=0)) ** 2
    freqs = np.fft.rfftfreq(sig.shape[0], d=1.0 / fs_hz)
    ac_total = float(np.sum(fft_pow[1:]))
    if ac_total < 1e-8:
        return 0.0
    hf_pow = float(np.sum(fft_pow[freqs > cutoff_hz]))
    return float(np.clip(hf_pow / ac_total, 0.0, 1.0))


def extract_imu_non_residual_features(
    window: np.ndarray,
    drift_z: float = 0.0,
    fs_hz: float = TARGET_FS_HZ,
) -> np.ndarray:
    """Extract 9 signal-intrinsic IMU quality features (Pass 1, zero residual dependence)."""
    is_finite = np.isfinite(window)
    nan_ratio = float(1.0 - np.mean(is_finite))
    x = np.nan_to_num(window, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    log_mean_var = float(np.log1p(np.mean(np.var(x, axis=0))))
    zero_flatline = float(np.mean(np.max(np.abs(x), axis=1) < 1e-4))
    if x.shape[0] > 1:
        diffs = np.max(np.abs(np.diff(x, axis=0)), axis=1)
        repeated_ratio = float(np.mean(diffs < 1e-5))
    else:
        repeated_ratio = 0.0

    hf_ratio = _safe_hf_energy_ratio(x, fs_hz=fs_hz, cutoff_hz=10.0)

    med = np.median(x, axis=0, keepdims=True)
    mad = np.median(np.abs(x - med), axis=0, keepdims=True)
    spike_ratio = float(np.log1p(np.max(np.abs(x - med) / np.maximum(mad, 1e-2))))

    quarter = max(1, x.shape[0] // 4)
    win_slope = float(np.mean(np.abs(np.mean(x[-quarter:], axis=0) - np.mean(x[:quarter], axis=0))))

    x_c = x - np.mean(x, axis=0, keepdims=True)
    denom = np.sum(x_c[:-1] ** 2, axis=0) + 1e-6
    num = np.sum(x_c[:-1] * x_c[1:], axis=0)
    lag1_ac = float(np.clip(np.mean(num / denom), -1.0, 1.0))

    return np.array(
        [
            log_mean_var,
            zero_flatline,
            repeated_ratio,
            hf_ratio,
            min(spike_ratio, 10.0),
            min(drift_z, 20.0),
            min(win_slope, 20.0),
            nan_ratio,
            lag1_ac,
        ],
        dtype=np.float32,
    )


def extract_hr_non_residual_features(
    window: np.ndarray,
    drift_z: float = 0.0,
    fs_hz: float = TARGET_FS_HZ,
    stale_threshold_s: float = HR_STALE_THRESHOLD_S,
) -> np.ndarray:
    """Extract 9 signal-intrinsic HR quality features (Pass 1, no IMU flatline/repeat logic)."""
    bpm = window[:, 0]
    age = window[:, 1]
    nan_ratio = float(1.0 - np.mean(np.isfinite(bpm)))
    bpm_clean = np.nan_to_num(bpm, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    age_clean = np.nan_to_num(age, nan=30.0, posinf=30.0, neginf=0.0).astype(np.float32)

    age_mean = float(np.mean(age_clean))
    age_max = float(np.max(age_clean))
    stale_frac = float(np.mean(age_clean > stale_threshold_s))
    age_slope = float(age_clean[-1] - age_clean[0]) if len(age_clean) > 1 else 0.0

    bpm_var = float(np.log1p(np.var(bpm_clean)))
    hf_ratio = _safe_hf_energy_ratio(bpm_clean[:, None], fs_hz=fs_hz, cutoff_hz=3.0)
    out_of_range_frac = float(np.mean(np.abs(bpm_clean) > 4.0))

    quarter = max(1, len(bpm_clean) // 4)
    win_slope = float(abs(np.mean(bpm_clean[-quarter:]) - np.mean(bpm_clean[:quarter])))

    return np.array(
        [
            min(age_mean, 30.0),
            min(age_max, 30.0),
            stale_frac,
            float(np.clip(age_slope, -5.0, 5.0)),
            bpm_var,
            hf_ratio,
            out_of_range_frac,
            min(drift_z, 20.0),
            min(win_slope + nan_ratio * 10.0, 20.0),
        ],
        dtype=np.float32,
    )


def compute_residual_features(
    window: np.ndarray,
    recon_mean: np.ndarray,
    recon_std: np.ndarray,
    is_hr: bool = False,
) -> np.ndarray:
    """Compute 2 cross-modal residual features: [rms_residual, z_normalized_residual]."""
    sig = window[:, :1] if is_hr else window
    sig_clean = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    res = sig_clean - recon_mean
    rms_res = float(np.sqrt(np.mean(res ** 2)))
    z_res = float(np.mean(np.abs(res) / np.maximum(recon_std, 0.1)))
    return np.array([min(rms_res, 20.0), min(z_res, 20.0)], dtype=np.float32)


def extract_imu_quality_features(
    window: np.ndarray,
    recon_mean: np.ndarray | None = None,
    recon_std: np.ndarray | None = None,
    drift_z: float = 0.0,
    fs_hz: float = TARGET_FS_HZ,
) -> np.ndarray:
    """Extract full 11 IMU quality features (9 signal-intrinsic + 2 cross-modal residual)."""
    base = extract_imu_non_residual_features(window, drift_z=drift_z, fs_hz=fs_hz)
    if recon_mean is not None and recon_std is not None:
        res = compute_residual_features(window, recon_mean, recon_std, is_hr=False)
    else:
        res = np.zeros(2, dtype=np.float32)
    return np.concatenate([base, res], axis=0)


def extract_hr_quality_features(
    window: np.ndarray,
    recon_mean: np.ndarray | None = None,
    recon_std: np.ndarray | None = None,
    drift_z: float = 0.0,
    fs_hz: float = TARGET_FS_HZ,
    stale_threshold_s: float = HR_STALE_THRESHOLD_S,
) -> np.ndarray:
    """Extract full 11 HR quality features (9 signal-intrinsic + 2 cross-modal residual)."""
    base = extract_hr_non_residual_features(
        window, drift_z=drift_z, fs_hz=fs_hz, stale_threshold_s=stale_threshold_s
    )
    if recon_mean is not None and recon_std is not None:
        res = compute_residual_features(window, recon_mean, recon_std, is_hr=True)
    else:
        res = np.zeros(2, dtype=np.float32)
    return np.concatenate([base, res], axis=0)


def extract_batch_non_residual_features(
    inputs: Mapping[str, np.ndarray | torch.Tensor],
    drift_zscores: Mapping[str, np.ndarray] | None = None,
) -> dict[str, torch.Tensor]:
    """Pass-1 feature extraction (zero reconstruction dependency): {modality: Tensor(B, 9)}."""
    out: dict[str, torch.Tensor] = {}
    for mod in MODALITIES:
        x_raw = inputs[mod]
        x_np = x_raw.detach().cpu().numpy() if isinstance(x_raw, torch.Tensor) else np.asarray(x_raw)
        B = x_np.shape[0]
        dz_arr = drift_zscores[mod] if (drift_zscores is not None and mod in drift_zscores) else None
        feats = []
        for i in range(B):
            dz = float(dz_arr[i]) if dz_arr is not None else 0.0
            if mod == "HR":
                feats.append(extract_hr_non_residual_features(x_np[i], drift_z=dz))
            else:
                feats.append(extract_imu_non_residual_features(x_np[i], drift_z=dz))
        out[mod] = torch.from_numpy(np.stack(feats, axis=0))
    return out


def extract_batch_quality_features(
    inputs: Mapping[str, np.ndarray | torch.Tensor],
    recon_mean: Mapping[str, np.ndarray | torch.Tensor] | None = None,
    recon_logvar: Mapping[str, np.ndarray | torch.Tensor] | None = None,
    drift_zscores: Mapping[str, np.ndarray] | None = None,
) -> dict[str, torch.Tensor]:
    """Pass-2 feature extraction (9 non-residual + 2 residual): {modality: Tensor(B, 11)}."""
    non_res = extract_batch_non_residual_features(inputs, drift_zscores=drift_zscores)
    if recon_mean is None or recon_logvar is None:
        return {
            m: torch.cat([non_res[m], torch.zeros((non_res[m].shape[0], 2), dtype=torch.float32)], dim=-1)
            for m in MODALITIES
        }

    out: dict[str, torch.Tensor] = {}
    for mod in MODALITIES:
        x_raw = inputs[mod]
        x_np = x_raw.detach().cpu().numpy() if isinstance(x_raw, torch.Tensor) else np.asarray(x_raw)
        rm = recon_mean[mod]
        rm_np = rm.detach().cpu().numpy() if isinstance(rm, torch.Tensor) else np.asarray(rm)
        rl = recon_logvar[mod]
        rl_np = rl.detach().cpu().numpy() if isinstance(rl, torch.Tensor) else np.asarray(rl)
        rs_np = np.exp(0.5 * rl_np)
        res_list = [
            compute_residual_features(x_np[i], rm_np[i], rs_np[i], is_hr=(mod == "HR"))
            for i in range(x_np.shape[0])
        ]
        res_t = torch.from_numpy(np.stack(res_list, axis=0)).to(non_res[mod].device)
        out[mod] = torch.cat([non_res[mod], res_t], dim=-1)
    return out


class _SingleBranchScorer(nn.Module):
    """Small MLP predicting reliability r_m in [0, 1] and 6-class fault logits."""

    def __init__(self, in_dim: int, hidden_dim: int = 48) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.reliability_head = nn.Linear(hidden_dim, 1)
        self.fault_head = nn.Linear(hidden_dim, NUM_FAULT_CLASSES)

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(feat)
        reliability = torch.sigmoid(self.reliability_head(h)).squeeze(-1)
        fault_logits = self.fault_head(h)
        return reliability, fault_logits


class ReliabilityScorer(nn.Module):
    """Residual-aware (Pass 2) or Signal-only (Pass 1) scorer with separate IMU & HR heads."""

    def __init__(self, imu_dim: int = IMU_FULL_DIM, hr_dim: int = HR_FULL_DIM) -> None:
        super().__init__()
        self.imu_dim = imu_dim
        self.hr_dim = hr_dim
        self.imu_scorer = _SingleBranchScorer(imu_dim + 3, hidden_dim=48)
        self.hr_scorer = _SingleBranchScorer(hr_dim, hidden_dim=48)

    def forward(
        self,
        quality_features: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Return {'reliability': (B, 4), 'fault_logits': (B, 4, 6)}."""
        rels = []
        logits = []
        imu_mods = ("HAND", "CHEST", "ANKLE")
        for mod in MODALITIES:
            feat = quality_features[mod]
            if mod == "HR":
                r_m, l_m = self.hr_scorer(feat)
            else:
                one_hot = torch.zeros((feat.shape[0], 3), dtype=feat.dtype, device=feat.device)
                one_hot[:, imu_mods.index(mod)] = 1.0
                r_m, l_m = self.imu_scorer(torch.cat([feat, one_hot], dim=-1))
            rels.append(r_m)
            logits.append(l_m)

        return {
            "reliability": torch.stack(rels, dim=1),      # (B, 4)
            "fault_logits": torch.stack(logits, dim=1),   # (B, 4, 6)
        }


class TwoPassReliabilityEstimator(nn.Module):
    """Breaks reliability <-> reconstruction circularity in two explicit passes."""

    def __init__(self) -> None:
        super().__init__()
        self.pass1_scorer = ReliabilityScorer(imu_dim=IMU_NON_RESIDUAL_DIM, hr_dim=HR_NON_RESIDUAL_DIM)
        self.pass2_scorer = ReliabilityScorer(imu_dim=IMU_FULL_DIM, hr_dim=HR_FULL_DIM)

    def forward_pass1(
        self,
        inputs: Mapping[str, torch.Tensor],
        drift_zscores: Mapping[str, np.ndarray] | None = None,
        exclude_threshold: float = 0.20,
    ) -> dict[str, object]:
        """Pass 1: predict initial reliabilities and fusion weights WITHOUT reconstruction residuals."""
        non_res = extract_batch_non_residual_features(inputs, drift_zscores=drift_zscores)
        device = next(iter(inputs.values())).device
        non_res_dev = {m: non_res[m].to(device) for m in MODALITIES}
        p1_out = self.pass1_scorer(non_res_dev)
        w1 = reliability_to_fusion_weights(p1_out["reliability"], exclude_threshold=exclude_threshold)
        return {
            "non_residual_features": non_res_dev,
            "pass1_reliability": p1_out["reliability"],
            "pass1_fault_logits": p1_out["fault_logits"],
            "pass1_weights": w1,
        }

    def forward_pass2(
        self,
        inputs: Mapping[str, torch.Tensor],
        recon_mean: Mapping[str, torch.Tensor],
        recon_logvar: Mapping[str, torch.Tensor],
        drift_zscores: Mapping[str, np.ndarray] | None = None,
        exclude_threshold: float = 0.20,
    ) -> dict[str, object]:
        """Pass 2: append cross-modal residuals and refine reliabilities & fault predictions."""
        full_feats = extract_batch_quality_features(
            inputs, recon_mean=recon_mean, recon_logvar=recon_logvar, drift_zscores=drift_zscores
        )
        device = next(iter(inputs.values())).device
        full_dev = {m: full_feats[m].to(device) for m in MODALITIES}
        p2_out = self.pass2_scorer(full_dev)
        w2 = reliability_to_fusion_weights(p2_out["reliability"], exclude_threshold=exclude_threshold)
        return {
            "full_features": full_dev,
            "reliability": p2_out["reliability"],
            "fault_logits": p2_out["fault_logits"],
            "weights": w2,
        }

    def run_two_pass(
        self,
        model: "SenseFusionNet",
        inputs: Mapping[str, torch.Tensor],
        drift_zscores: Mapping[str, np.ndarray] | None = None,
        exclude_threshold: float = 0.20,
    ) -> dict[str, object]:
        """Execute Pass 1 -> LOO reconstruction -> Pass 2 -> final reliability-weighted fusion."""
        p1 = self.forward_pass1(inputs, drift_zscores=drift_zscores, exclude_threshold=exclude_threshold)
        out_pass1 = model(inputs, weights=p1["pass1_weights"])  # type: ignore[arg-type]
        p2 = self.forward_pass2(
            inputs,
            recon_mean=out_pass1["recon_mean"],  # type: ignore[arg-type]
            recon_logvar=out_pass1["recon_logvar"],  # type: ignore[arg-type]
            drift_zscores=drift_zscores,
            exclude_threshold=exclude_threshold,
        )
        out_final = model(inputs, weights=p2["weights"])  # type: ignore[arg-type]
        return {
            "pass1": p1,
            "pass2": p2,
            "recon_mean": out_pass1["recon_mean"],
            "recon_logvar": out_pass1["recon_logvar"],
            "final_outputs": out_final,
        }


def reliability_to_fusion_weights(
    reliability: torch.Tensor,
    exclude_threshold: float = 0.20,
) -> torch.Tensor:
    """Down-weight low-reliability modalities and hard-exclude below exclude_threshold.

    Guarantees at least the single most-reliable modality retains a positive weight
    if all modalities drop below threshold (preventing divide-by-zero in fusion).
    """
    weights = torch.where(reliability >= exclude_threshold, reliability, torch.zeros_like(reliability))
    all_zero = weights.sum(dim=1) <= 1e-6
    if all_zero.any():
        best_idx = torch.argmax(reliability[all_zero], dim=1)
        rows = torch.where(all_zero)[0]
        weights[rows, best_idx] = torch.clamp(reliability[rows, best_idx], min=0.05)
    return weights


def compute_reliability_loss(
    scorer_out: dict[str, torch.Tensor],
    fault_labels: torch.Tensor,
    fault_class_weights: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Joint BCE (healthy=1, faulty=0) + 6-class fault-type CrossEntropyLoss."""
    rel = scorer_out["reliability"]
    f_logits = scorer_out["fault_logits"]

    is_healthy = (fault_labels == int(FailureType.HEALTHY)).float()
    bce = F.binary_cross_entropy(torch.clamp(rel, 1e-5, 1.0 - 1e-5), is_healthy)
    ce = F.cross_entropy(
        f_logits.reshape(-1, NUM_FAULT_CLASSES),
        fault_labels.reshape(-1),
        weight=fault_class_weights,
    )
    return {"loss": ce + bce, "fault_ce": ce, "reliability_bce": bce}
