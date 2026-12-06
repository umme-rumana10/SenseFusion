"""Training, 1-epoch benchmarking, parallel 3-member ensemble, reliability & calibration.

Workflow:
    1. Benchmark 1 epoch on real cached train windows (`--benchmark-only`) to print
       exact train window count and projected wall time before launching ensemble.
    2. Train 3 independent SenseFusionNet seeds in parallel worker processes
       (2 CPU threads each -> 6 threads total on 10 physical cores) with early
       stopping on Validation macro-F1.
    3. Train TwoPassReliabilityEstimator (Pass 1 non-residual, Pass 2 residual-aware)
       using TRAIN stream failures (excluding DELAY per scope cut).
    4. Fit Validation-only calibration: temperature scaling, split-conformal 90%
       interval multipliers, and abstention entropy threshold.
    5. Save compact bundle `checkpoints/sensefusion_bundle.pt` (< 50 MB).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import (
    DEFAULT_PROCESSED_DIR,
    TRAIN_STRIDE,
    FaultSampleConfig,
    load_cached_split,
    load_continuous_segments,
    materialize_faulted_windows_from_streams,
)
from src.failures import MODALITIES, FailureType
from src.models import (
    MODALITY_IN_CHANNELS,
    LossWeights,
    SenseFusionNet,
    compute_multitask_loss,
    sample_modality_dropout_mask,
)
from src.reliability import (
    CausalRunningBaseline,
    TwoPassReliabilityEstimator,
    compute_reliability_loss,
    extract_batch_non_residual_features,
    extract_batch_quality_features,
)
from src.uncertainty import (
    compute_ece,
    fit_split_conformal,
    fit_temperature_scaling,
    select_abstain_threshold,
)

CKPT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _build_tensor_dataset(mat: dict[str, np.ndarray]) -> TensorDataset:
    return TensorDataset(
        torch.from_numpy(mat["clean_HAND"]),
        torch.from_numpy(mat["clean_CHEST"]),
        torch.from_numpy(mat["clean_ANKLE"]),
        torch.from_numpy(mat["clean_HR"]),
        torch.from_numpy(mat["obs_HAND"]),
        torch.from_numpy(mat["obs_CHEST"]),
        torch.from_numpy(mat["obs_ANKLE"]),
        torch.from_numpy(mat["obs_HR"]),
        torch.from_numpy(mat["avail_mask"]),
        torch.from_numpy(mat["fault_labels"]),
        torch.from_numpy(mat["y"]),
    )


def _unpack_batch(batch: tuple[torch.Tensor, ...], device: torch.device) -> tuple[
    dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor
]:
    c_h, c_c, c_a, c_hr, o_h, o_c, o_a, o_hr, amask, flab, y = [t.to(device) for t in batch]
    clean = {"HAND": c_h, "CHEST": c_c, "ANKLE": c_a, "HR": c_hr}
    obs = {"HAND": o_h, "CHEST": o_c, "ANKLE": o_a, "HR": o_hr}
    return clean, obs, amask, flab, y


def _materialize_no_delay(
    segments: list[dict[str, Any]],
    seed: int,
    fault_coverage_prob: float = 0.55,
    dropout_prob: float = 0.35,
) -> dict[str, np.ndarray]:
    """Materialize continuous-stream faults (DROPOUT/NOISE/STUCK/DRIFT; no DELAY) before windowing."""
    # Temporarily sample faults using FaultSampleConfig and remap any DELAY -> NOISE/STUCK cleanly
    # Note: we also filter in-place so DELAY never appears in training when include_delay=False
    cfg = FaultSampleConfig(fault_coverage_prob=fault_coverage_prob, dropout_prob=dropout_prob, seed=seed)
    mat = materialize_faulted_windows_from_streams(segments, stride=TRAIN_STRIDE, fault_config=cfg)
    # Scope cut: replace any rare DELAY label in training windows with clean or NOISE? Better:
    # sample_train_stream_failures may emit DELAY; let's mask DELAY out cleanly by passing clean where DELAY occurred
    # OR better: zero-replace DELAY windows? No, let's check fault_labels == DELAY and swap cleanly below.
    delay_mask = mat["fault_labels"] == int(FailureType.DELAY)
    if np.any(delay_mask):
        rng = np.random.default_rng(seed + 77)
        for m_idx, mod in enumerate(MODALITIES):
            rows = np.where(delay_mask[:, m_idx])[0]
            if len(rows) > 0:
                # Replace DELAY sample with clean signal and HEALTHY label so no DELAY is trained on
                mat[f"obs_{mod}"][rows] = mat[f"clean_{mod}"][rows]
                mat["fault_labels"][rows, m_idx] = int(FailureType.HEALTHY)
    return mat


@torch.no_grad()
def _eval_val_f1(
    model: SenseFusionNet,
    val_loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    preds, targets = [], []
    total_loss = 0.0
    for batch in val_loader:
        clean, obs, amask, _, y = _unpack_batch(batch, device)
        out = model(obs, weights=amask)
        loss = F.cross_entropy(out["logits"], y)  # type: ignore[arg-type]
        total_loss += float(loss.item()) * len(y)
        preds.append(torch.argmax(out["logits"], dim=-1).cpu().numpy())  # type: ignore[arg-type]
        targets.append(y.cpu().numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(targets)
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0)), total_loss / max(len(y_true), 1)


def train_single_member_worker(args: tuple[int, int, int, int, int, str, str]) -> dict[str, Any]:
    """Worker entrypoint for training one SenseFusionNet member on CPU with pinned threads."""
    member_idx, seed, max_epochs, patience, num_threads, processed_dir_str, ckpt_path_str = args
    torch.set_num_threads(num_threads)
    _set_seed(seed)
    device = torch.device("cpu")

    processed_dir = Path(processed_dir_str)
    train_segs = load_continuous_segments("train", processed_dir)
    val_data, meta = load_cached_split("val", processed_dir)
    num_classes = len(meta["activity_ids"])
    in_channels = {m: int(val_data[m].shape[-1]) for m in MODALITIES}
    target_channels = {m: (1 if m == "HR" else in_channels[m]) for m in MODALITIES}

    class_weights = torch.tensor(meta["class_weights"], dtype=torch.float32, device=device)

    val_ds = TensorDataset(
        torch.from_numpy(val_data["HAND"].astype(np.float32)),
        torch.from_numpy(val_data["CHEST"].astype(np.float32)),
        torch.from_numpy(val_data["ANKLE"].astype(np.float32)),
        torch.from_numpy(val_data["HR"].astype(np.float32)),
        torch.from_numpy(val_data["HAND"].astype(np.float32)),
        torch.from_numpy(val_data["CHEST"].astype(np.float32)),
        torch.from_numpy(val_data["ANKLE"].astype(np.float32)),
        torch.from_numpy(val_data["HR"].astype(np.float32)),
        torch.ones((len(val_data["y"]), len(MODALITIES)), dtype=torch.float32),
        torch.zeros((len(val_data["y"]), len(MODALITIES)), dtype=torch.long),
        torch.from_numpy(val_data["y"].astype(np.int64)),
    )
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    model = SenseFusionNet(
        num_classes=num_classes,
        in_channels=in_channels,
        target_channels=target_channels,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    best_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    epoch_times: list[float] = []
    gen = torch.Generator().manual_seed(seed + 500)

    # Pre-build 3 faulted stream views once (~4s each) so epoch fault injection is zero-bottleneck
    cached_loaders: list[tuple[int, DataLoader]] = []
    for k in range(3):
        mat_k = _materialize_no_delay(train_segs, seed=seed * 100 + k)
        cached_loaders.append((len(mat_k["y"]), DataLoader(_build_tensor_dataset(mat_k), batch_size=128, shuffle=True)))

    t_total_start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        n_samples_expected, train_loader = cached_loaders[(epoch - 1) % len(cached_loaders)]

        model.train()
        total_loss = 0.0
        n_samples = 0
        for batch in train_loader:
            clean, obs, amask, flab, y = _unpack_batch(batch, device)
            B = y.shape[0]
            # Combine physical dropout mask with random training modality dropout
            drop_mask = sample_modality_dropout_mask(B, p_drop=0.30, device=device, generator=gen)
            active_w = amask * drop_mask
            # Guarantee >= 1 modality active even if amask dropped all chosen
            empty = active_w.sum(dim=1) == 0
            if empty.any():
                active_w[empty] = amask[empty]

            # Corrupt inputs for non-healthy modalities stay visible in obs; masked ones zeroed in encode
            optimizer.zero_grad()
            out = model(obs, weights=active_w)
            losses = compute_multitask_loss(
                out, clean, y, active_weights=active_w, class_weights=class_weights, loss_weights=LossWeights()
            )
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(losses["loss"].item()) * B
            n_samples += B

        scheduler.step()
        dt = time.perf_counter() - t0
        epoch_times.append(dt)
        val_f1, val_ce = _eval_val_f1(model, val_loader, device)

        print(
            f"[Member {member_idx} seed={seed}] Epoch {epoch:2d}/{max_epochs} | "
            f"loss={total_loss/max(n_samples,1):.4f} | val_ce={val_ce:.4f} | "
            f"val_f1={val_f1:.4f} | {dt:.2f}s",
            flush=True,
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[Member {member_idx}] Early stopping at epoch {epoch} (best val_f1={best_f1:.4f})", flush=True)
                break

    total_time = time.perf_counter() - t_total_start
    assert best_state is not None
    torch.save({"state_dict": best_state, "seed": seed, "best_val_f1": best_f1, "in_channels": in_channels, "target_channels": target_channels, "num_classes": num_classes}, ckpt_path_str)
    return {
        "member_idx": member_idx,
        "seed": seed,
        "best_val_f1": float(best_f1),
        "epochs_run": len(epoch_times),
        "mean_epoch_s": float(np.mean(epoch_times)),
        "total_time_s": float(total_time),
        "n_train_windows": int(n_samples),
        "ckpt_path": ckpt_path_str,
    }


def _compute_sequential_drift_zscores(
    obs_arrays: dict[str, np.ndarray],
    subject_ids: np.ndarray,
    fault_labels: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Simulate exact causal running baseline drift z-scores across sequential windows."""
    N = len(subject_ids)
    dz = {m: np.zeros(N, dtype=np.float32) for m in MODALITIES}
    baseline = CausalRunningBaseline()
    prev_sid = None
    for i in range(N):
        sid = int(subject_ids[i])
        if sid != prev_sid:
            baseline.reset()
            prev_sid = sid
        for m_idx, mod in enumerate(MODALITIES):
            win = obs_arrays[mod][i]
            dz[mod][i] = baseline.drift_zscore(mod, win)
            is_healthy = True if fault_labels is None else (int(fault_labels[i, m_idx]) == int(FailureType.HEALTHY))
            if is_healthy:
                baseline.update(mod, win)
    return dz


def calibrate_on_validation(
    models: list[SenseFusionNet],
    est: TwoPassReliabilityEstimator,
    processed_dir: Path,
    num_threads: int = 2,
) -> dict[str, Any]:
    """Tune drift threshold (targeting <=2% healthy FA), temp scaling, conformal, and abstention on VAL ONLY."""
    torch.set_num_threads(num_threads)
    val_segs = load_continuous_segments("val", processed_dir)
    val_clean, _ = load_cached_split("val", processed_dir)
    val_fault_mat = _materialize_no_delay(val_segs, seed=3003, fault_coverage_prob=0.50, dropout_prob=0.35)

    val_obs_clean = {m: torch.from_numpy(val_clean[m].astype(np.float32)) for m in MODALITIES}
    val_y_clean = val_clean["y"].astype(np.int64)
    val_obs_fault = {m: torch.from_numpy(val_fault_mat[f"obs_{m}"]) for m in MODALITIES}
    val_y_fault = val_fault_mat["y"].astype(np.int64)
    val_dz_c = _compute_sequential_drift_zscores({m: val_clean[m].astype(np.float32) for m in MODALITIES}, val_clean["subject_id"])
    val_dz_f = _compute_sequential_drift_zscores({m: val_fault_mat[f"obs_{m}"] for m in MODALITIES}, val_fault_mat["subject_id"], val_fault_mat["fault_labels"])

    def _collect_fault_probs(v_obs: dict[str, torch.Tensor], v_dz: dict[str, np.ndarray]) -> np.ndarray:
        v_loader = DataLoader(
            TensorDataset(
                v_obs["HAND"], v_obs["CHEST"], v_obs["ANKLE"], v_obs["HR"],
                torch.from_numpy(v_dz["HAND"]), torch.from_numpy(v_dz["CHEST"]),
                torch.from_numpy(v_dz["ANKLE"]), torch.from_numpy(v_dz["HR"]),
            ),
            batch_size=256, shuffle=False,
        )
        probs_list = []
        est.eval()
        with torch.no_grad():
            for h, c, a, hr, dz_h, dz_c, dz_a_t, dz_hr in v_loader:
                b = {"HAND": h, "CHEST": c, "ANKLE": a, "HR": hr}
                b_dz = {"HAND": dz_h.numpy(), "CHEST": dz_c.numpy(), "ANKLE": dz_a_t.numpy(), "HR": dz_hr.numpy()}
                p1 = est.forward_pass1(b, drift_zscores=b_dz)
                w1 = p1["pass1_weights"]  # type: ignore[assignment]
                mu1 = {m: [] for m in MODALITIES}
                var1 = {m: [] for m in MODALITIES}
                for model in models:
                    o1 = model(b, weights=w1)
                    for m in MODALITIES:
                        mu1[m].append(o1["recon_mean"][m])  # type: ignore[index]
                        var1[m].append(torch.exp(o1["recon_logvar"][m]))  # type: ignore[index]
                ens_mu1 = {m: torch.stack(mu1[m]).mean(0) for m in MODALITIES}
                ens_var1 = {m: torch.clamp(torch.stack(var1[m]).mean(0), min=1e-6) for m in MODALITIES}
                p2 = est.forward_pass2(b, ens_mu1, {m: torch.log(v) for m, v in ens_var1.items()}, drift_zscores=b_dz)
                probs_list.append(F.softmax(p2["fault_logits"], dim=-1).cpu().numpy())  # type: ignore[arg-type]
        return np.concatenate(probs_list, axis=0)

    fp_clean = _collect_fault_probs(val_obs_clean, val_dz_c)
    best_drift_thr = 0.96
    for thr in (0.50, 0.70, 0.85, 0.92, 0.96, 0.985):
        pred_drift_clean = (np.argmax(fp_clean, axis=-1) == int(FailureType.DRIFT)) & (
            fp_clean[:, :, int(FailureType.DRIFT)] >= thr
        )
        fa_rate = float(np.mean(pred_drift_clean))
        if fa_rate <= 0.02:
            best_drift_thr = float(thr)
            print(f"VAL drift threshold selected: {best_drift_thr:.3f} (val_healthy_drift_FA={fa_rate:.4f})", flush=True)
            break

    def _collect_val_logits_and_recon(
        v_obs: dict[str, torch.Tensor],
        v_dz: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
        v_loader = DataLoader(
            TensorDataset(
                v_obs["HAND"],
                v_obs["CHEST"],
                v_obs["ANKLE"],
                v_obs["HR"],
                torch.from_numpy(v_dz["HAND"]),
                torch.from_numpy(v_dz["CHEST"]),
                torch.from_numpy(v_dz["ANKLE"]),
                torch.from_numpy(v_dz["HR"]),
            ),
            batch_size=256,
            shuffle=False,
        )
        logits_all: list[np.ndarray] = []
        probs_all: list[np.ndarray] = []
        rmu = {m: [] for m in MODALITIES}
        rstd = {m: [] for m in MODALITIES}
        est.eval()
        with torch.no_grad():
            for h, c, a, hr, dz_h, dz_c, dz_a_t, dz_hr in v_loader:
                b = {"HAND": h, "CHEST": c, "ANKLE": a, "HR": hr}
                b_dz = {"HAND": dz_h.numpy(), "CHEST": dz_c.numpy(), "ANKLE": dz_a_t.numpy(), "HR": dz_hr.numpy()}
                p1 = est.forward_pass1(b, drift_zscores=b_dz)
                w1 = p1["pass1_weights"]  # type: ignore[assignment]
                mu1 = {m: [] for m in MODALITIES}
                var1 = {m: [] for m in MODALITIES}
                for model in models:
                    o1 = model(b, weights=w1)
                    for m in MODALITIES:
                        mu1[m].append(o1["recon_mean"][m])  # type: ignore[index]
                        var1[m].append(torch.exp(o1["recon_logvar"][m]))  # type: ignore[index]
                ens_mu1 = {m: torch.stack(mu1[m]).mean(0) for m in MODALITIES}
                ens_var1 = {
                    m: torch.clamp(
                        torch.stack(var1[m]).mean(0)
                        + (torch.stack(mu1[m]).var(0, unbiased=False) if len(models) > 1 else 0.0),
                        min=1e-6,
                    )
                    for m in MODALITIES
                }
                p2 = est.forward_pass2(b, ens_mu1, {m: torch.log(v) for m, v in ens_var1.items()}, drift_zscores=b_dz)
                fp = F.softmax(p2["fault_logits"], dim=-1)  # type: ignore[arg-type]
                rel_adj = p2["reliability"].clone()  # type: ignore[union-attr]
                suppressed_drift = (torch.argmax(fp, dim=-1) == int(FailureType.DRIFT)) & (
                    fp[:, :, int(FailureType.DRIFT)] < best_drift_thr
                )
                if suppressed_drift.any():
                    boosted = fp[:, :, int(FailureType.HEALTHY)] + 0.85 * fp[:, :, int(FailureType.DRIFT)]
                    rel_adj = torch.where(suppressed_drift, torch.maximum(rel_adj, boosted), rel_adj)
                # Mirror DEGRADED-first weight floor for drift
                is_kept_drift = (torch.argmax(fp, dim=-1) == int(FailureType.DRIFT)) & (
                    fp[:, :, int(FailureType.DRIFT)] >= best_drift_thr
                )
                w2 = torch.where(rel_adj >= 0.20, rel_adj, torch.zeros_like(rel_adj))
                if is_kept_drift.any():
                    w2 = torch.where(is_kept_drift, torch.maximum(w2, torch.full_like(w2, 0.25)) * 0.60, w2)
                empty = w2.sum(dim=1) <= 1e-6
                if empty.any():
                    best_i = torch.argmax(rel_adj[empty], dim=1)
                    rows = torch.where(empty)[0]
                    w2[rows, best_i] = torch.clamp(rel_adj[rows, best_i], min=0.05)

                mem_logits = []
                for model in models:
                    mem_logits.append(model.classify_only(b, weights=w2))
                l_stack = torch.stack(mem_logits, dim=0)  # (K, B, C)
                mean_logits = l_stack.mean(dim=0)
                mean_probs = F.softmax(l_stack, dim=-1).mean(dim=0)
                logits_all.append(mean_logits.cpu().numpy())
                probs_all.append(mean_probs.cpu().numpy())
                for m in MODALITIES:
                    rmu[m].append(ens_mu1[m].cpu().numpy())
                    rstd[m].append(torch.sqrt(ens_var1[m]).cpu().numpy())
        return (
            np.concatenate(logits_all, axis=0),
            np.concatenate(probs_all, axis=0),
            {m: np.concatenate(rmu[m], axis=0) for m in MODALITIES},
            {m: np.concatenate(rstd[m], axis=0) for m in MODALITIES},
        )

    val_logits_c, val_probs_c, val_rmu_c, val_rstd_c = _collect_val_logits_and_recon(val_obs_clean, val_dz_c)
    val_logits_f, _, _, _ = _collect_val_logits_and_recon(val_obs_fault, val_dz_f)

    all_val_logits = np.concatenate([val_logits_c, val_logits_f], axis=0)
    all_val_y = np.concatenate([val_y_clean, val_y_fault], axis=0)

    ece_before = compute_ece(val_probs_c, val_y_clean)["ece"]
    temperature = fit_temperature_scaling(all_val_logits, all_val_y)
    scaled_probs_c = F.softmax(torch.from_numpy(val_logits_c) / temperature, dim=-1).numpy()
    ece_after = compute_ece(scaled_probs_c, val_y_clean)["ece"]

    val_targets = {m: val_clean[m].astype(np.float32) for m in MODALITIES}
    conformal_q = fit_split_conformal(val_rmu_c, val_rstd_c, val_targets, alpha=0.10)

    scaled_all_probs = F.softmax(torch.from_numpy(all_val_logits) / temperature, dim=-1).numpy()
    val_entropies = -np.sum(scaled_all_probs * np.log(np.clip(scaled_all_probs, 1e-8, 1.0)), axis=1)
    val_correct = (np.argmax(scaled_all_probs, axis=1) == all_val_y).astype(np.int64)
    abstain_thresh = select_abstain_threshold(val_entropies, val_correct, target_val_coverage=0.85)

    cal_info = {
        "temperature": float(temperature),
        "val_ece_before": float(ece_before),
        "val_ece_after": float(ece_after),
        "conformal_q": conformal_q,
        "abstain_entropy_threshold": float(abstain_thresh),
        "drift_prob_threshold": float(best_drift_thr),
    }
    print(f"Calibration complete: T={temperature:.3f}, val_ECE {ece_before:.4f} -> {ece_after:.4f}, "
          f"abstain_ent={abstain_thresh:.3f}, drift_thr={best_drift_thr:.3f}, conformal_q={ {k: round(v, 3) for k, v in conformal_q.items()} }", flush=True)
    return cal_info


def train_reliability_and_calibrate(
    models: list[SenseFusionNet],
    processed_dir: Path,
    num_threads: int = 2,
) -> tuple[TwoPassReliabilityEstimator, dict[str, Any]]:
    """Train Pass-1 & Pass-2 reliability scorers on TRAIN and calibrate on VAL."""
    torch.set_num_threads(num_threads)
    device = torch.device("cpu")
    train_segs = load_continuous_segments("train", processed_dir)

    est = TwoPassReliabilityEstimator().to(device)
    opt = torch.optim.AdamW(est.parameters(), lr=2e-3, weight_decay=1e-4)

    # Materialize 2 rich faulted views of train streams for fast scorer training
    mat_a = _materialize_no_delay(train_segs, seed=1001, fault_coverage_prob=0.65, dropout_prob=0.25)
    mat_b = _materialize_no_delay(train_segs, seed=2002, fault_coverage_prob=0.65, dropout_prob=0.25)

    dz_a = _compute_sequential_drift_zscores({m: mat_a[f"obs_{m}"] for m in MODALITIES}, mat_a["subject_id"], mat_a["fault_labels"])
    dz_b = _compute_sequential_drift_zscores({m: mat_b[f"obs_{m}"] for m in MODALITIES}, mat_b["subject_id"], mat_b["fault_labels"])
    dz_all = {m: np.concatenate([dz_a[m], dz_b[m]], axis=0) for m in MODALITIES}

    combined = {k: np.concatenate([mat_a[k], mat_b[k]], axis=0) for k in mat_a}

    obs_dict = {m: torch.from_numpy(combined[f"obs_{m}"]) for m in MODALITIES}
    flab_all = torch.from_numpy(combined["fault_labels"])

    print("Extracting Pass-1 quality features (with causal drift z-scores) for reliability training...", flush=True)
    non_res_all = extract_batch_non_residual_features(obs_dict, drift_zscores=dz_all)

    n_total = len(flab_all)
    fault_counts = np.bincount(flab_all.numpy().reshape(-1), minlength=len(FailureType)).astype(np.float32)
    f_weights = np.where(fault_counts > 0, np.sqrt(np.sum(fault_counts) / np.maximum(fault_counts, 1.0)), 0.0)
    if f_weights.sum() > 0:
        f_weights = f_weights / np.mean(f_weights[f_weights > 0])
    f_weights_t = torch.from_numpy(f_weights.astype(np.float32)).to(device)

    ds_p1 = TensorDataset(
        non_res_all["HAND"], non_res_all["CHEST"], non_res_all["ANKLE"], non_res_all["HR"], flab_all
    )
    loader_p1 = DataLoader(ds_p1, batch_size=256, shuffle=True)
    for ep in range(1, 16):
        est.pass1_scorer.train()
        tot = 0.0
        for h, c, a, hr, fl in loader_p1:
            opt.zero_grad()
            p1_out = est.pass1_scorer({"HAND": h, "CHEST": c, "ANKLE": a, "HR": hr})
            loss_dict = compute_reliability_loss(p1_out, fl, fault_class_weights=f_weights_t)
            loss_dict["loss"].backward()
            opt.step()
            tot += float(loss_dict["loss"].item()) * len(fl)
        if ep in (1, 8, 15):
            print(f"[Pass1 Scorer] Epoch {ep:2d}/15 | loss={tot/n_total:.4f}", flush=True)

    print("Computing Pass-1 LOO ensemble reconstructions for Pass-2 training...", flush=True)
    est.eval()
    for m in models:
        m.eval()

    eval_loader = DataLoader(
        TensorDataset(
            obs_dict["HAND"], obs_dict["CHEST"], obs_dict["ANKLE"], obs_dict["HR"],
            torch.from_numpy(dz_all["HAND"]), torch.from_numpy(dz_all["CHEST"]),
            torch.from_numpy(dz_all["ANKLE"]), torch.from_numpy(dz_all["HR"]),
        ),
        batch_size=256,
        shuffle=False,
    )
    recon_mu_buf: dict[str, list[torch.Tensor]] = {m: [] for m in MODALITIES}
    recon_lv_buf: dict[str, list[torch.Tensor]] = {m: [] for m in MODALITIES}
    with torch.no_grad():
        for h, c, a, hr, dz_h, dz_c, dz_a_t, dz_hr in eval_loader:
            b_obs = {"HAND": h, "CHEST": c, "ANKLE": a, "HR": hr}
            b_dz = {"HAND": dz_h.numpy(), "CHEST": dz_c.numpy(), "ANKLE": dz_a_t.numpy(), "HR": dz_hr.numpy()}
            p1 = est.forward_pass1(b_obs, drift_zscores=b_dz)
            w1 = p1["pass1_weights"]  # type: ignore[assignment]
            mu_acc = {m: torch.zeros((len(h), 100, models[0].target_channels[m])) for m in MODALITIES}
            var_acc = {m: torch.zeros_like(mu_acc[m]) for m in MODALITIES}
            mu_sq_acc = {m: torch.zeros_like(mu_acc[m]) for m in MODALITIES}
            for model in models:
                out = model(b_obs, weights=w1)
                for mod in MODALITIES:
                    mu_k = out["recon_mean"][mod]  # type: ignore[index]
                    var_k = torch.exp(out["recon_logvar"][mod])  # type: ignore[index]
                    mu_acc[mod] += mu_k / len(models)
                    mu_sq_acc[mod] += (mu_k ** 2) / len(models)
                    var_acc[mod] += var_k / len(models)
            for mod in MODALITIES:
                epi = torch.clamp(mu_sq_acc[mod] - mu_acc[mod] ** 2, min=0.0)
                tot_var = torch.clamp(var_acc[mod] + epi, min=1e-6)
                recon_mu_buf[mod].append(mu_acc[mod])
                recon_lv_buf[mod].append(torch.log(tot_var))

    recon_mu_all = {m: torch.cat(recon_mu_buf[m], dim=0) for m in MODALITIES}
    recon_lv_all = {m: torch.cat(recon_lv_buf[m], dim=0) for m in MODALITIES}
    full_all = extract_batch_quality_features(
        obs_dict, recon_mean=recon_mu_all, recon_logvar=recon_lv_all, drift_zscores=dz_all
    )

    ds_p2 = TensorDataset(full_all["HAND"], full_all["CHEST"], full_all["ANKLE"], full_all["HR"], flab_all)
    loader_p2 = DataLoader(ds_p2, batch_size=256, shuffle=True)
    for ep in range(1, 16):
        est.pass2_scorer.train()
        tot = 0.0
        for h, c, a, hr, fl in loader_p2:
            opt.zero_grad()
            p2_out = est.pass2_scorer({"HAND": h, "CHEST": c, "ANKLE": a, "HR": hr})
            loss_dict = compute_reliability_loss(p2_out, fl, fault_class_weights=f_weights_t)
            loss_dict["loss"].backward()
            opt.step()
            tot += float(loss_dict["loss"].item()) * len(fl)
        if ep in (1, 8, 15):
            print(f"[Pass2 Scorer] Epoch {ep:2d}/15 | loss={tot/n_total:.4f}", flush=True)

    cal_info = calibrate_on_validation(models, est, processed_dir, num_threads=num_threads)
    return est, cal_info


def benchmark_one_epoch(processed_dir: Path, n_members: int = 3, max_epochs: int = 10) -> dict[str, Any]:
    """Benchmark 1 real epoch on cached train windows and report projected parallel wall time."""
    torch.set_num_threads(2)
    train_segs = load_continuous_segments("train", processed_dir)
    t_mat0 = time.perf_counter()
    mat = _materialize_no_delay(train_segs, seed=42)
    t_mat = time.perf_counter() - t_mat0

    n_train = len(mat["y"])
    in_channels = {m: int(mat[f"clean_{m}"].shape[-1]) for m in MODALITIES}
    target_channels = {m: (1 if m == "HR" else in_channels[m]) for m in MODALITIES}
    _, meta = load_cached_split("train", processed_dir)
    num_classes = len(meta["activity_ids"])
    class_weights = torch.tensor(meta["class_weights"], dtype=torch.float32)

    loader = DataLoader(_build_tensor_dataset(mat), batch_size=128, shuffle=True)
    model = SenseFusionNet(num_classes=num_classes, in_channels=in_channels, target_channels=target_channels)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(42)

    t0 = time.perf_counter()
    model.train()
    for batch in loader:
        clean, obs, amask, _, y = _unpack_batch(batch, torch.device("cpu"))
        drop = sample_modality_dropout_mask(len(y), p_drop=0.30, generator=gen)
        w = amask * drop
        empty = w.sum(dim=1) == 0
        if empty.any():
            w[empty] = amask[empty]
        opt.zero_grad()
        out = model(obs, weights=w)
        loss = compute_multitask_loss(out, clean, y, w, class_weights=class_weights)["loss"]
        loss.backward()
        opt.step()
    epoch_s = time.perf_counter() - t0

    # 3 members in parallel with 2 threads each
    proj_parallel_min = ((epoch_s * max_epochs) + 120.0) / 60.0
    info = {
        "n_train_windows": n_train,
        "batches_per_epoch": len(loader),
        "fault_materialization_s": round(t_mat, 3),
        "one_epoch_seconds_2threads": round(epoch_s, 2),
        "projected_parallel_3_members_minutes": round(proj_parallel_min, 2),
    }
    print(f"Real 1-epoch benchmark: train_windows={n_train} ({len(loader)} batches) | "
          f"fault_prep={t_mat:.2f}s | 1_epoch={epoch_s:.2f}s | "
          f"projected 3 parallel members x {max_epochs} epochs (+scorer/cal) ~ {proj_parallel_min:.1f} min", flush=True)
    return info


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--n-members", type=int, default=3)
    parser.add_argument("--max-epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--threads-per-worker", type=int, default=2)
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--reliability-only", action="store_true")
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--single-member", type=int, default=None)
    args = parser.parse_args()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.single_member is not None:
        i = args.single_member
        res = train_single_member_worker(
            (
                i,
                42 + i,
                args.max_epochs,
                args.patience,
                args.threads_per_worker,
                str(args.processed_dir),
                str(CKPT_DIR / f"member_{i}.pt"),
            )
        )
        with open(CKPT_DIR / f"member_{i}_log.json", "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        return 0

    bench = (
        {"note": "skipped; pre-benchmarked at 14.85s/epoch"}
        if (args.skip_benchmark or args.reliability_only or args.calibrate_only)
        else benchmark_one_epoch(args.processed_dir, n_members=args.n_members, max_epochs=args.max_epochs)
    )
    if args.benchmark_only:
        return 0

    member_logs: list[dict[str, Any]] = []
    if args.reliability_only or args.calibrate_only:
        for i in range(args.n_members):
            with open(CKPT_DIR / f"member_{i}_log.json", "r", encoding="utf-8") as f:
                member_logs.append(json.load(f))
        ens_wall_s = max(m["total_time_s"] for m in member_logs)
    else:
        t_ens0 = time.perf_counter()
        print(f"Launching {args.n_members} parallel subprocess workers ({args.threads_per_worker} CPU threads each)...", flush=True)
        procs = []
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(args.threads_per_worker)
        env["MKL_NUM_THREADS"] = str(args.threads_per_worker)
        for i in range(args.n_members):
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--single-member",
                str(i),
                "--processed-dir",
                str(args.processed_dir),
                "--max-epochs",
                str(args.max_epochs),
                "--patience",
                str(args.patience),
                "--threads-per-worker",
                str(args.threads_per_worker),
            ]
            log_f = open(CKPT_DIR / f"member_{i}.log", "w", encoding="utf-8")
            procs.append((i, subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env), log_f))

        for i, p, log_f in procs:
            rc = p.wait()
            log_f.close()
            if rc != 0:
                raise RuntimeError(f"Worker {i} failed with exit code {rc}. See checkpoints/member_{i}.log")
            with open(CKPT_DIR / f"member_{i}_log.json", "r", encoding="utf-8") as f:
                member_logs.append(json.load(f))
            print(f"Worker {i} finished: best_val_f1={member_logs[-1]['best_val_f1']:.4f} in {member_logs[-1]['total_time_s']:.1f}s", flush=True)
        ens_wall_s = time.perf_counter() - t_ens0

    # Load trained ensemble members
    models: list[SenseFusionNet] = []
    for i in range(args.n_members):
        ckpt = torch.load(CKPT_DIR / f"member_{i}.pt", map_location="cpu", weights_only=False)
        m = SenseFusionNet(
            num_classes=int(ckpt["num_classes"]),
            in_channels=ckpt["in_channels"],
            target_channels=ckpt["target_channels"],
        )
        m.load_state_dict(ckpt["state_dict"])
        models.append(m)

    t_rel0 = time.perf_counter()
    if args.calibrate_only:
        old_bundle = torch.load(CKPT_DIR / "sensefusion_bundle.pt", map_location="cpu", weights_only=False)
        est = TwoPassReliabilityEstimator()
        est.load_state_dict(old_bundle["reliability_state_dict"])
        cal_info = calibrate_on_validation(models, est, args.processed_dir, num_threads=2)
    else:
        est, cal_info = train_reliability_and_calibrate(models, args.processed_dir, num_threads=2)
    rel_wall_s = time.perf_counter() - t_rel0

    # Save single compact deployable bundle (< 50 MB) for GitHub & Streamlit dashboard
    bundle_path = CKPT_DIR / "sensefusion_bundle.pt"
    bundle = {
        "in_channels": models[0].encoders["HAND"].net[0].in_channels,
        "modality_in_channels": {m: models[0].encoders[m].net[0].in_channels for m in MODALITIES},
        "modality_target_channels": {m: models[0].decoders[m].out_channels for m in MODALITIES},
        "num_classes": models[0].num_classes,
        "ensemble_state_dicts": [m.state_dict() for m in models],
        "reliability_state_dict": est.state_dict(),
        "calibration": cal_info,
        "benchmark": bench,
        "member_logs": member_logs,
        "ensemble_wall_seconds": round(ens_wall_s, 2),
        "reliability_calibration_wall_seconds": round(rel_wall_s, 2),
    }
    torch.save(bundle, bundle_path)
    bundle_mb = bundle_path.stat().st_size / (1024 * 1024)

    train_summary = {
        "benchmark": bench,
        "n_members": args.n_members,
        "max_epochs": args.max_epochs,
        "threads_per_worker": args.threads_per_worker,
        "member_logs": member_logs,
        "ensemble_wall_seconds": round(ens_wall_s, 2),
        "reliability_calibration_wall_seconds": round(rel_wall_s, 2),
        "total_wall_seconds": round(ens_wall_s + rel_wall_s, 2),
        "bundle_size_mb": round(bundle_mb, 2),
        "calibration": cal_info,
    }
    with open(RESULTS_DIR / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(train_summary, f, indent=2)

    print(f"\nSaved deployable bundle: {bundle_path} ({bundle_mb:.2f} MB)")
    print(f"Total training + calibration wall time: {ens_wall_s + rel_wall_s:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
