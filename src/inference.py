"""Zero-oracle causal streaming inference, abstention, and detection metrics.

CRITICAL INVARIANT:
    Inference code (`SenseFusionInferencer.step` and `predict_stream`) accepts
    ONLY observed sensor windows (`HAND`, `CHEST`, `ANKLE`, `HR`). It NEVER
    accepts, inspects, or branches on ground-truth injector labels (`fault_labels`,
    `avail_mask`, or `FailureEvent`). All modality weights, FSM states, and
    provenance tags are produced solely by `TwoPassReliabilityEstimator` and
    `MultimodalStateManager`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score

from src.data import IDX_TO_ACTIVITY_NAME
from src.failures import DT_50HZ, FAILURE_NAMES, MODALITIES, FailureEvent, FailureType
from src.models import SenseFusionNet
from src.reliability import TwoPassReliabilityEstimator, reliability_to_fusion_weights
from src.state_machine import (
    FSMConfig,
    ModalityState,
    MultimodalStateManager,
    Provenance,
)

ABSTAIN_MESSAGE = "cannot reliably infer"


@dataclass
class InferenceStepResult:
    """Complete uncertainty- and provenance-aware output for one 2 s window."""

    step_idx: int
    pred_class: int | None
    pred_label: str
    abstained: bool
    abstention_message: str
    probs: np.ndarray
    raw_confidence: float
    effective_confidence: float
    predictive_entropy: float
    mutual_information: float
    relies_on_inferred: bool
    inferred_modalities: list[str]
    modality_states: dict[str, ModalityState]
    modality_provenance: dict[str, Provenance]
    modality_reliability: dict[str, float]
    predicted_fault_types: dict[str, FailureType]
    output_signals: dict[str, np.ndarray]
    output_std: dict[str, np.ndarray]
    recon_mean: dict[str, np.ndarray]
    recon_std_raw: dict[str, np.ndarray]
    flagged_modalities: list[str]
    events: list[dict[str, Any]]


def _to_batch_tensors(
    obs_window: Mapping[str, np.ndarray | torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    batch: dict[str, torch.Tensor] = {}
    for mod in MODALITIES:
        v = obs_window[mod]
        t = v.detach().clone().float() if isinstance(v, torch.Tensor) else torch.from_numpy(np.asarray(v, dtype=np.float32))
        if t.ndim == 2:
            t = t.unsqueeze(0)
        batch[mod] = t.to(device)
    return batch


class SenseFusionInferencer:
    """Causal streaming inference combining ensemble, 2-pass reliability, FSM, and abstention."""

    def __init__(
        self,
        ensemble_models: Sequence[SenseFusionNet],
        reliability_estimator: TwoPassReliabilityEstimator,
        temperature: float = 1.0,
        conformal_q: dict[str, float] | None = None,
        abstain_entropy_threshold: float = 1.65,
        drift_prob_threshold: float | None = None,
        fsm_config: FSMConfig = FSMConfig(),
        device: torch.device | None = None,
    ) -> None:
        if not ensemble_models:
            raise ValueError("ensemble_models must contain at least 1 SenseFusionNet.")
        self.device = device if device is not None else torch.device("cpu")
        self.models = [m.to(self.device).eval() for m in ensemble_models]
        self.reliability_estimator = reliability_estimator.to(self.device).eval()
        self.temperature = float(max(temperature, 1e-3))
        self.conformal_q = conformal_q or {m: 1.645 for m in MODALITIES}
        self.abstain_entropy_threshold = float(abstain_entropy_threshold)
        self.drift_prob_threshold = drift_prob_threshold
        self.state_manager = MultimodalStateManager(config=fsm_config)

    def reset(self) -> None:
        self.state_manager.reset()

    @torch.no_grad()
    def step(self, obs_window: Mapping[str, np.ndarray | torch.Tensor]) -> InferenceStepResult:
        """Run one strictly causal inference step on raw observed modality windows ONLY."""
        # Guardrail: fail loudly if caller ever passes oracle/ground-truth keys
        forbidden = {"fault_labels", "avail_mask", "events", "ground_truth_faults"}
        leaked = forbidden.intersection(obs_window.keys())
        if leaked:
            raise RuntimeError(f"Zero-oracle violation: inference received ground-truth keys {sorted(leaked)}")

        batch = _to_batch_tensors(obs_window, self.device)
        B = next(iter(batch.values())).shape[0]
        if B != 1:
            raise ValueError(f"Streaming step expects single window (B=1), got B={B}")

        # Causal drift z-scores against running baseline before updating
        drift_z: dict[str, np.ndarray] = {}
        obs_np: dict[str, np.ndarray] = {}
        for mod in MODALITIES:
            arr = batch[mod][0].cpu().numpy()
            obs_np[mod] = arr
            drift_z[mod] = np.array([self.state_manager.baseline.drift_zscore(mod, arr)], dtype=np.float32)

        # Pass 1: non-residual reliability -> initial weights w^(1)
        p1 = self.reliability_estimator.forward_pass1(batch, drift_zscores=drift_z)
        w1: torch.Tensor = p1["pass1_weights"]  # type: ignore[assignment]

        # Ensemble forward under w^(1) for cross-modal reconstructions
        recon_means_list: dict[str, list[torch.Tensor]] = {m: [] for m in MODALITIES}
        recon_vars_list: dict[str, list[torch.Tensor]] = {m: [] for m in MODALITIES}
        cached_latents: list[torch.Tensor] = []
        for model in self.models:
            out1 = model(batch, weights=w1)
            cached_latents.append(out1["latents"])  # type: ignore[arg-type]
            for mod in MODALITIES:
                recon_means_list[mod].append(out1["recon_mean"][mod])  # type: ignore[index]
                recon_vars_list[mod].append(torch.exp(out1["recon_logvar"][mod]))  # type: ignore[index]

        ens_recon_mean: dict[str, torch.Tensor] = {}
        ens_recon_logvar: dict[str, torch.Tensor] = {}
        ens_recon_std_np: dict[str, np.ndarray] = {}
        ens_recon_std_raw_np: dict[str, np.ndarray] = {}
        ens_recon_mean_np: dict[str, np.ndarray] = {}
        for mod in MODALITIES:
            mu_stack = torch.stack(recon_means_list[mod], dim=0)  # (K, 1, T, C)
            var_stack = torch.stack(recon_vars_list[mod], dim=0)
            mu_bar = mu_stack.mean(dim=0)
            aleatoric = var_stack.mean(dim=0)
            epistemic = mu_stack.var(dim=0, unbiased=False) if len(self.models) > 1 else torch.zeros_like(mu_bar)
            total_var = torch.clamp(aleatoric + epistemic, min=1e-6)
            ens_recon_mean[mod] = mu_bar
            ens_recon_logvar[mod] = torch.log(total_var)
            ens_recon_mean_np[mod] = mu_bar[0].cpu().numpy()
            raw_std = torch.sqrt(total_var[0]).cpu().numpy()
            ens_recon_std_raw_np[mod] = raw_std
            ens_recon_std_np[mod] = raw_std * float(self.conformal_q.get(mod, 1.0))

        # Pass 2: residual-aware reliability -> refined r^(2) and predicted fault types
        p2 = self.reliability_estimator.forward_pass2(
            batch, recon_mean=ens_recon_mean, recon_logvar=ens_recon_logvar, drift_zscores=drift_z
        )
        rel_vec = p2["reliability"][0].cpu().numpy()  # (4,)
        fault_logits = p2["fault_logits"][0]  # (4, 6)
        fault_probs = F.softmax(fault_logits, dim=-1).cpu().numpy()

        # Advance per-modality FSMs and build final fusion weights from FSM outputs
        fsm_weights = []
        states: dict[str, ModalityState] = {}
        provs: dict[str, Provenance] = {}
        rels: dict[str, float] = {}
        pred_faults: dict[str, FailureType] = {}
        out_signals: dict[str, np.ndarray] = {}
        flagged: list[str] = []
        events: list[dict[str, Any]] = []

        for m_idx, mod in enumerate(MODALITIES):
            probs_m = fault_probs[m_idx]
            raw_cls = int(np.argmax(probs_m))
            rel_m = float(rel_vec[m_idx])
            if (
                self.drift_prob_threshold is not None
                and raw_cls == int(FailureType.DRIFT)
                and float(probs_m[raw_cls]) < self.drift_prob_threshold
            ):
                # Suppress low-confidence false DRIFT alarm using Validation-tuned threshold
                masked = probs_m.copy()
                masked[int(FailureType.DRIFT)] = -1.0
                raw_cls = int(np.argmax(masked))
                rel_m = max(rel_m, float(probs_m[int(FailureType.HEALTHY)] + 0.85 * probs_m[int(FailureType.DRIFT)]))
            p_fault = FailureType(raw_cls)
            step_out = self.state_manager.step_modality(
                modality=mod,
                observed_window=obs_np[mod],
                recon_mean=ens_recon_mean_np[mod],
                recon_std=ens_recon_std_np[mod],
                reliability=rel_m,
                pred_fault=p_fault,
            )
            states[mod] = step_out.state
            provs[mod] = step_out.provenance
            rels[mod] = step_out.reliability
            pred_faults[mod] = p_fault
            out_signals[mod] = step_out.signal
            fsm_weights.append(step_out.fusion_weight)
            if step_out.flagged_inconsistent:
                flagged.append(mod)
            if step_out.event is not None:
                events.append(step_out.event)

        w_final = reliability_to_fusion_weights(
            torch.tensor([fsm_weights], dtype=torch.float32, device=self.device),
            exclude_threshold=0.05,
        )

        # Ensemble classification under FSM-derived weights + temperature scaling
        # Reuse Pass 1 per-modality latents whenever w_final only keeps a subset of (w1 > 0)
        can_reuse_latents = bool(torch.all((w_final > 0.0) <= (w1 > 0.0)).item())
        active_final = (w_final > 0.0).float().unsqueeze(-1)
        member_probs = []
        for model, lat1 in zip(self.models, cached_latents):
            if can_reuse_latents:
                z_fused, _ = model.fuse_latents(lat1 * active_final, w_final, exclude_idx=None)
                logits_k = model.classifier(z_fused)
            else:
                logits_k = model.classify_only(batch, weights=w_final)
            scaled_logits = logits_k / self.temperature
            member_probs.append(F.softmax(scaled_logits, dim=-1))

        probs_stack = torch.stack(member_probs, dim=0)  # (K, 1, 12)
        mean_probs = probs_stack.mean(dim=0)[0]  # (12,)
        eps = 1e-8
        pred_entropy = float(-torch.sum(mean_probs * torch.log(torch.clamp(mean_probs, min=eps))).item())
        member_entropies = -torch.sum(
            probs_stack * torch.log(torch.clamp(probs_stack, min=eps)), dim=-1
        ).mean(dim=0)[0]
        mutual_info = float(max(0.0, pred_entropy - float(member_entropies.item())))

        probs_np = mean_probs.cpu().numpy()
        raw_conf = float(np.max(probs_np))

        inferred_mods = [m for m in MODALITIES if provs[m] == Provenance.INFERRED]
        degraded_mods = [m for m in MODALITIES if provs[m] == Provenance.DEGRADED]
        relies_on_inferred = len(inferred_mods) > 0

        # Visibly discount reported confidence when relying on inferred/degraded modalities
        obs_fraction = (4.0 - len(inferred_mods) - 0.5 * len(degraded_mods)) / 4.0
        eff_conf = float(raw_conf * max(0.25, obs_fraction))

        abstained = pred_entropy > self.abstain_entropy_threshold
        if abstained:
            pred_class = None
            pred_label = "ABSTAIN"
            abstain_msg = ABSTAIN_MESSAGE
        else:
            pred_class = int(np.argmax(probs_np))
            pred_label = IDX_TO_ACTIVITY_NAME[pred_class]
            abstain_msg = ""

        step_idx = self.state_manager.step_idx
        self.state_manager.advance_step()

        return InferenceStepResult(
            step_idx=step_idx,
            pred_class=pred_class,
            pred_label=pred_label,
            abstained=abstained,
            abstention_message=abstain_msg,
            probs=probs_np,
            raw_confidence=raw_conf,
            effective_confidence=eff_conf,
            predictive_entropy=pred_entropy,
            mutual_information=mutual_info,
            relies_on_inferred=relies_on_inferred,
            inferred_modalities=inferred_mods,
            modality_states=states,
            modality_provenance=provs,
            modality_reliability=rels,
            predicted_fault_types=pred_faults,
            output_signals=out_signals,
            output_std=ens_recon_std_np,
            recon_mean=ens_recon_mean_np,
            recon_std_raw=ens_recon_std_raw_np,
            flagged_modalities=flagged,
            events=events,
        )


def compute_detection_metrics(
    y_true_faults: np.ndarray,
    y_pred_faults: np.ndarray,
    events: Sequence[FailureEvent] | None = None,
    window_starts: np.ndarray | None = None,
    window_len: int = 100,
    pred_states: Sequence[ModalityState] | None = None,
    stride_s: float = 1.0,
) -> dict[str, Any]:
    """Compute per-fault precision/recall/F1 and detection delay (windows & seconds)."""
    labels = [int(f) for f in FailureType]
    per_class: dict[str, dict[str, float]] = {}
    p_arr = precision_score(y_true_faults, y_pred_faults, labels=labels, average=None, zero_division=0)
    r_arr = recall_score(y_true_faults, y_pred_faults, labels=labels, average=None, zero_division=0)
    f_arr = f1_score(y_true_faults, y_pred_faults, labels=labels, average=None, zero_division=0)

    for idx, ftype in enumerate(FailureType):
        per_class[FAILURE_NAMES[ftype]] = {
            "precision": float(p_arr[idx]),
            "recall": float(r_arr[idx]),
            "f1": float(f_arr[idx]),
            "support": int(np.sum(y_true_faults == int(ftype))),
        }

    # Binary fault-vs-healthy detection metrics
    bin_true = (y_true_faults != int(FailureType.HEALTHY)).astype(int)
    bin_pred = (y_pred_faults != int(FailureType.HEALTHY)).astype(int)
    binary_f1 = float(f1_score(bin_true, bin_pred, zero_division=0))

    # Detection delay:
    # - hop delay (windows / seconds from first overlapping window)
    # - onset-to-emission latency (seconds from ev.onset to end of first detected 2s window)
    delays_win: list[int] = []
    delays_sec: list[float] = []
    onset_latencies_s: list[float] = []
    missed_events = 0
    total_input_events = 0
    no_overlap_events = 0
    ev_stats: dict[str, dict[str, Any]] = {
        FAILURE_NAMES[f]: {
            "total_events": 0,
            "no_overlap_transient_events": 0,
            "overlapping_events": 0,
            "detected_events": 0,
            "unflagged_events": 0,
            "delays_win": [],
            "delays_sec": [],
            "onset_latencies_s": [],
        }
        for f in FailureType
        if f != FailureType.HEALTHY
    }
    if events is not None and window_starts is not None:
        ws_arr = np.asarray(window_starts, dtype=np.int64)
        ws_end_arr = ws_arr + window_len
        for ev in events:
            if ev.failure_type == FailureType.HEALTHY or ev.duration <= 0:
                continue
            fname = FAILURE_NAMES[ev.failure_type]
            total_input_events += 1
            ev_stats[fname]["total_events"] += 1
            overlapping = np.flatnonzero((ws_end_arr > ev.onset) & (ws_arr < ev.end))
            if overlapping.size == 0:
                no_overlap_events += 1
                ev_stats[fname]["no_overlap_transient_events"] += 1
                continue
            ev_stats[fname]["overlapping_events"] += 1
            first_overlap = int(overlapping[0])
            detected_idx: int | None = None
            for w_i_np in overlapping:
                w_i = int(w_i_np)
                flagged_fault = y_pred_faults[w_i] != int(FailureType.HEALTHY)
                flagged_state = pred_states is not None and pred_states[w_i] != ModalityState.OBSERVED
                if flagged_fault or flagged_state:
                    detected_idx = w_i
                    break
            if detected_idx is None:
                missed_events += 1
                ev_stats[fname]["unflagged_events"] += 1
            else:
                d_win = detected_idx - first_overlap
                d_sec = float(d_win * stride_s)
                emit_sample = int(ws_arr[detected_idx]) + window_len
                lat_sec = float(max(0, emit_sample - ev.onset) * DT_50HZ)
                delays_win.append(int(d_win))
                delays_sec.append(d_sec)
                onset_latencies_s.append(lat_sec)
                ev_stats[fname]["detected_events"] += 1
                ev_stats[fname]["delays_win"].append(int(d_win))
                ev_stats[fname]["delays_sec"].append(d_sec)
                ev_stats[fname]["onset_latencies_s"].append(lat_sec)

    per_class_events: dict[str, dict[str, Any]] = {}
    for fname, st in ev_stats.items():
        n_ov = int(st["overlapping_events"])
        n_det = int(st["detected_events"])
        per_class_events[fname] = {
            "total_events": int(st["total_events"]),
            "no_overlap_transient_events": int(st["no_overlap_transient_events"]),
            "overlapping_events": n_ov,
            "detected_events": n_det,
            "unflagged_events": int(st["unflagged_events"]),
            "event_recall": float(n_det / n_ov) if n_ov > 0 else None,
            "mean_detection_delay_windows": float(np.mean(st["delays_win"])) if st["delays_win"] else None,
            "mean_detection_delay_seconds": float(np.mean(st["delays_sec"])) if st["delays_sec"] else None,
            "mean_onset_to_emission_latency_seconds": float(np.mean(st["onset_latencies_s"])) if st["onset_latencies_s"] else None,
        }

    return {
        "per_class": per_class,
        "per_class_events": per_class_events,
        "macro_f1": float(f1_score(y_true_faults, y_pred_faults, labels=labels, average="macro", zero_division=0)),
        "binary_fault_f1": binary_f1,
        "mean_detection_delay_windows": float(np.mean(delays_win)) if delays_win else None,
        "mean_detection_delay_seconds": float(np.mean(delays_sec)) if delays_sec else None,
        "mean_onset_to_emission_latency_seconds": float(np.mean(onset_latencies_s)) if onset_latencies_s else None,
        "total_input_events": int(total_input_events),
        "no_overlap_transient_events": int(no_overlap_events),
        "overlapping_events": len(delays_win) + int(missed_events),
        "detected_events": len(delays_win),
        "missed_events": int(missed_events),
    }
