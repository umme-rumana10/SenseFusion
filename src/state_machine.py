"""Per-modality causal state machine, hysteresis, provenance tagging, and recalibration.

States:
    OBSERVED -> DEGRADED -> INFERRED -> RECALIBRATING -> OBSERVED

Design guarantees:
    1. Hysteresis counters (N_degrade, N_fail, N_recover) prevent state flapping.
    2. Every emitted signal carries provenance: 'observed', 'degraded', or 'inferred'.
       Reconstructed/inferred data is NEVER tagged or stored as 'observed'.
    3. INFERRED cannot transition directly to OBSERVED without passing through
       RECALIBRATING (comparing returning signal vs. inferred signal, updating
       causal running baseline, and flagging drifted/inconsistent sensors).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from src.failures import MODALITIES, FailureType
from src.reliability import CausalRunningBaseline


class ModalityState(str, Enum):
    OBSERVED = "OBSERVED"
    DEGRADED = "DEGRADED"
    INFERRED = "INFERRED"
    RECALIBRATING = "RECALIBRATING"


class Provenance(str, Enum):
    OBSERVED = "observed"
    DEGRADED = "degraded"
    INFERRED = "inferred"


VALID_TRANSITIONS: dict[ModalityState, set[ModalityState]] = {
    ModalityState.OBSERVED: {
        ModalityState.OBSERVED,
        ModalityState.DEGRADED,
        ModalityState.INFERRED,
    },
    ModalityState.DEGRADED: {
        ModalityState.DEGRADED,
        ModalityState.INFERRED,
        ModalityState.RECALIBRATING,
    },
    ModalityState.INFERRED: {
        ModalityState.INFERRED,
        ModalityState.RECALIBRATING,
    },
    ModalityState.RECALIBRATING: {
        ModalityState.RECALIBRATING,
        ModalityState.OBSERVED,
        ModalityState.DEGRADED,
        ModalityState.INFERRED,
    },
}


def validate_transition(prev_state: ModalityState, next_state: ModalityState) -> None:
    """Raise ValueError on invalid FSM state transitions."""
    if next_state not in VALID_TRANSITIONS[prev_state]:
        raise ValueError(f"Invalid state transition: {prev_state.value} -> {next_state.value}")


@dataclass(frozen=True)
class FSMConfig:
    """Thresholds and hysteresis counts for per-modality state transitions."""

    r_observe: float = 0.70
    r_degrade: float = 0.55
    r_fail: float = 0.25
    n_degrade: int = 2
    n_fail: int = 2
    n_recover: int = 3
    n_drift_infer: int = 5
    drift_recon_z_thresh: float = 2.0
    recon_consistency_z_thresh: float = 2.0


@dataclass
class ModalityTracker:
    """Tracks FSM state, hysteresis streaks, and recalibration diagnostics for one modality."""

    modality: str
    state: ModalityState = ModalityState.OBSERVED
    degrade_streak: int = 0
    fail_streak: int = 0
    drift_infer_streak: int = 0
    recover_streak: int = 0
    flagged_inconsistent: bool = False
    last_inferred: np.ndarray | None = None
    outage_inferred_history: list[np.ndarray] = field(default_factory=list)


@dataclass
class StateStepOutput:
    """Single-window output for one modality after FSM update & provenance assignment."""

    modality: str
    state: ModalityState
    provenance: Provenance
    signal: np.ndarray
    reliability: float
    fusion_weight: float
    flagged_inconsistent: bool
    event: dict[str, Any] | None = None


class MultimodalStateManager:
    """Manages causal per-modality FSMs, provenance tagging, and recalibration."""

    def __init__(
        self,
        config: FSMConfig = FSMConfig(),
        baseline: CausalRunningBaseline | None = None,
    ) -> None:
        self.config = config
        self.baseline = baseline if baseline is not None else CausalRunningBaseline()
        self.trackers: dict[str, ModalityTracker] = {m: ModalityTracker(m) for m in MODALITIES}
        self.step_idx: int = 0

    def reset(self) -> None:
        self.baseline.reset()
        self.trackers = {m: ModalityTracker(m) for m in MODALITIES}
        self.step_idx = 0

    def step_modality(
        self,
        modality: str,
        observed_window: np.ndarray,
        recon_mean: np.ndarray,
        recon_std: np.ndarray,
        reliability: float,
        pred_fault: FailureType,
    ) -> StateStepOutput:
        """Advance one modality FSM by 1 window using ONLY predicted reliability/fault/residuals."""
        tr = self.trackers[modality]
        prev_state = tr.state
        cfg = self.config
        event: dict[str, Any] | None = None

        # Drift alone must NEVER jump directly to INFERRED; it enters DEGRADED first
        # and only escalates to INFERRED after persistent residual-confirmed disagreement.
        is_drift = pred_fault == FailureType.DRIFT
        is_hard_fault = (not is_drift) and (
            (reliability < cfg.r_fail)
            or (pred_fault in (FailureType.DROPOUT, FailureType.STUCK) and reliability < cfg.r_degrade)
        )
        is_degraded = (not is_hard_fault) and ((reliability < cfg.r_degrade) or is_drift)
        is_healthy_score = reliability >= cfg.r_observe and pred_fault == FailureType.HEALTHY

        # Cross-modal consistency check used when returning from failure
        obs_sig = observed_window[:, :1] if modality == "HR" else observed_window
        obs_clean = np.nan_to_num(obs_sig, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        recon_rmse = float(np.sqrt(np.mean((obs_clean - recon_mean) ** 2)))
        recon_z = float(np.mean(np.abs(obs_clean - recon_mean) / np.maximum(recon_std, 0.1)))

        next_state = prev_state
        tr.flagged_inconsistent = False

        if prev_state == ModalityState.OBSERVED:
            tr.recover_streak = 0
            tr.drift_infer_streak = 0
            if is_hard_fault:
                tr.fail_streak += 1
                tr.degrade_streak += 1
                if tr.fail_streak >= cfg.n_fail:
                    next_state = ModalityState.INFERRED
                elif tr.degrade_streak >= cfg.n_degrade:
                    next_state = ModalityState.DEGRADED
            elif is_degraded:
                tr.fail_streak = 0
                tr.degrade_streak += 1
                if tr.degrade_streak >= cfg.n_degrade:
                    next_state = ModalityState.DEGRADED
            else:
                tr.fail_streak = 0
                tr.degrade_streak = 0
                self.baseline.update(modality, observed_window)

        elif prev_state == ModalityState.DEGRADED:
            if is_hard_fault:
                tr.fail_streak += 1
                tr.drift_infer_streak = 0
                tr.recover_streak = 0
                if tr.fail_streak >= cfg.n_fail:
                    next_state = ModalityState.INFERRED
            elif is_drift:
                tr.fail_streak = 0
                tr.recover_streak = 0
                if recon_z >= cfg.drift_recon_z_thresh:
                    tr.drift_infer_streak += 1
                    if tr.drift_infer_streak >= cfg.n_drift_infer:
                        next_state = ModalityState.INFERRED
                else:
                    tr.drift_infer_streak = 0
            elif is_healthy_score:
                tr.fail_streak = 0
                tr.degrade_streak = 0
                tr.drift_infer_streak = 0
                next_state = ModalityState.RECALIBRATING
                tr.recover_streak = 1
            else:
                tr.fail_streak = 0
                tr.drift_infer_streak = 0
                tr.recover_streak = 0

        elif prev_state == ModalityState.INFERRED:
            if is_healthy_score:
                next_state = ModalityState.RECALIBRATING
                tr.recover_streak = 1
                tr.fail_streak = 0
            else:
                tr.recover_streak = 0

        elif prev_state == ModalityState.RECALIBRATING:
            if is_hard_fault:
                tr.fail_streak += 1
                tr.recover_streak = 0
                if tr.fail_streak >= cfg.n_fail:
                    next_state = ModalityState.INFERRED
            elif not is_healthy_score or recon_z > cfg.recon_consistency_z_thresh:
                # Returning sensor looks drifted or inconsistent with the other modalities: FLAG and down-weight
                tr.flagged_inconsistent = True
                tr.recover_streak = 0
                next_state = ModalityState.DEGRADED if not is_healthy_score else ModalityState.RECALIBRATING
                event = {
                    "step": self.step_idx,
                    "modality": modality,
                    "type": "RECALIBRATION_FLAGGED",
                    "from": prev_state.value,
                    "to": next_state.value,
                    "recon_rmse": round(recon_rmse, 4),
                    "recon_z": round(recon_z, 4),
                    "note": "Returning sensor inconsistent/drifted vs. other modalities; kept down-weighted.",
                }
            else:
                tr.recover_streak += 1
                # Compare returning observed signal with what was inferred during outage
                if tr.recover_streak >= cfg.n_recover:
                    next_state = ModalityState.OBSERVED
                    tr.degrade_streak = 0
                    tr.fail_streak = 0
                    tr.recover_streak = 0
                    self.baseline.update(modality, observed_window)

        validate_transition(prev_state, next_state)
        tr.state = next_state

        # Record transition event if state changed
        if next_state != prev_state:
            compare_err = recon_rmse
            if tr.last_inferred is not None and next_state in (
                ModalityState.RECALIBRATING,
                ModalityState.OBSERVED,
            ):
                compare_err = float(np.sqrt(np.mean((obs_clean - tr.last_inferred) ** 2)))
            event = {
                "step": self.step_idx,
                "modality": modality,
                "type": "STATE_TRANSITION",
                "from": prev_state.value,
                "to": next_state.value,
                "reliability": round(float(reliability), 4),
                "recon_rmse": round(compare_err, 4),
                "recon_z": round(recon_z, 4),
            }
            if next_state == ModalityState.OBSERVED:
                tr.outage_inferred_history.clear()
                tr.last_inferred = None

        # Assign strict provenance and emitted signal (NEVER tag inferred data as observed)
        if next_state == ModalityState.OBSERVED:
            provenance = Provenance.OBSERVED
            out_signal = obs_clean
            fusion_weight = float(reliability)
        elif next_state == ModalityState.DEGRADED:
            provenance = Provenance.DEGRADED
            out_signal = obs_clean
            # Down-weighted but still actively used in fusion
            fusion_weight = max(0.25, float(reliability)) * (0.35 if tr.flagged_inconsistent else 0.60)
        elif next_state == ModalityState.INFERRED:
            provenance = Provenance.INFERRED
            out_signal = recon_mean.astype(np.float32, copy=True)
            tr.last_inferred = out_signal
            tr.outage_inferred_history.append(out_signal)
            fusion_weight = 0.0
        else:  # RECALIBRATING: still output inferred until N consecutive verified healthy windows
            provenance = Provenance.INFERRED
            out_signal = recon_mean.astype(np.float32, copy=True)
            tr.last_inferred = out_signal
            fusion_weight = float(reliability) * (0.25 if tr.flagged_inconsistent else 0.50)

        return StateStepOutput(
            modality=modality,
            state=next_state,
            provenance=provenance,
            signal=out_signal,
            reliability=float(reliability),
            fusion_weight=float(fusion_weight),
            flagged_inconsistent=tr.flagged_inconsistent,
            event=event,
        )

    def advance_step(self) -> None:
        self.step_idx += 1
