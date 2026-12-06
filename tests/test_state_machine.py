"""Unit tests for per-modality FSM transitions, hysteresis, and recalibration flags."""

from __future__ import annotations

import numpy as np
import pytest

from src.failures import FailureType
from src.state_machine import (
    FSMConfig,
    ModalityState,
    MultimodalStateManager,
    Provenance,
    validate_transition,
)


def test_valid_and_invalid_transitions() -> None:
    validate_transition(ModalityState.OBSERVED, ModalityState.DEGRADED)
    validate_transition(ModalityState.DEGRADED, ModalityState.INFERRED)
    validate_transition(ModalityState.INFERRED, ModalityState.RECALIBRATING)
    validate_transition(ModalityState.RECALIBRATING, ModalityState.OBSERVED)

    # Cannot jump directly from INFERRED to OBSERVED without RECALIBRATING
    with pytest.raises(ValueError, match="Invalid state transition"):
        validate_transition(ModalityState.INFERRED, ModalityState.OBSERVED)

    # Cannot jump directly from OBSERVED to RECALIBRATING
    with pytest.raises(ValueError, match="Invalid state transition"):
        validate_transition(ModalityState.OBSERVED, ModalityState.RECALIBRATING)


def test_hysteresis_prevents_single_window_flapping() -> None:
    cfg = FSMConfig(r_observe=0.70, r_degrade=0.55, r_fail=0.25, n_degrade=2, n_fail=2, n_recover=3)
    mgr = MultimodalStateManager(config=cfg)
    obs = np.ones((100, 9), dtype=np.float32) * 0.1
    recon_mu = np.ones((100, 9), dtype=np.float32) * 0.1
    recon_std = np.ones((100, 9), dtype=np.float32) * 0.5

    # 1 degraded window should NOT flip OBSERVED -> DEGRADED yet (n_degrade=2)
    out1 = mgr.step_modality("HAND", obs, recon_mu, recon_std, reliability=0.40, pred_fault=FailureType.NOISE)
    assert out1.state == ModalityState.OBSERVED

    # Recovering immediately on next window keeps it OBSERVED
    out2 = mgr.step_modality("HAND", obs, recon_mu, recon_std, reliability=0.90, pred_fault=FailureType.HEALTHY)
    assert out2.state == ModalityState.OBSERVED

    # 2 consecutive hard-fail windows trigger INFERRED
    mgr.step_modality("HAND", obs, recon_mu, recon_std, reliability=0.10, pred_fault=FailureType.DROPOUT)
    out4 = mgr.step_modality("HAND", obs, recon_mu, recon_std, reliability=0.10, pred_fault=FailureType.DROPOUT)
    assert out4.state == ModalityState.INFERRED
    assert out4.provenance == Provenance.INFERRED


def test_recalibration_requires_n_healthy_consistent_windows_and_flags_drift() -> None:
    cfg = FSMConfig(n_fail=1, n_recover=3, recon_consistency_z_thresh=1.5)
    mgr = MultimodalStateManager(config=cfg)
    obs_ok = np.zeros((100, 9), dtype=np.float32)
    recon_mu = np.zeros((100, 9), dtype=np.float32)
    recon_std = np.ones((100, 9), dtype=np.float32) * 0.5

    # Enter INFERRED
    out = mgr.step_modality("CHEST", obs_ok, recon_mu, recon_std, reliability=0.05, pred_fault=FailureType.DROPOUT)
    assert out.state == ModalityState.INFERRED

    # Returning sensor looks healthy in Pass 2, enters RECALIBRATING (still tagged inferred!)
    out = mgr.step_modality("CHEST", obs_ok, recon_mu, recon_std, reliability=0.92, pred_fault=FailureType.HEALTHY)
    assert out.state == ModalityState.RECALIBRATING
    assert out.provenance == Provenance.INFERRED

    # Returning sensor is drifted/inconsistent vs other modalities (z = 4.0 > 1.5) -> FLAGGED & down-weighted
    obs_drifted = np.ones((100, 9), dtype=np.float32) * 2.0
    out_flag = mgr.step_modality("CHEST", obs_drifted, recon_mu, recon_std, reliability=0.85, pred_fault=FailureType.HEALTHY)
    assert out_flag.flagged_inconsistent is True
    assert out_flag.state == ModalityState.RECALIBRATING
    assert out_flag.provenance != Provenance.OBSERVED
    assert out_flag.fusion_weight < 0.30

    # 3 consecutive healthy + consistent windows return cleanly to OBSERVED
    for _ in range(3):
        out_rec = mgr.step_modality("CHEST", obs_ok, recon_mu, recon_std, reliability=0.95, pred_fault=FailureType.HEALTHY)
    assert out_rec.state == ModalityState.OBSERVED
    assert out_rec.provenance == Provenance.OBSERVED


def test_drift_stays_degraded_until_residual_agreement_persists() -> None:
    cfg = FSMConfig(
        n_degrade=2,
        n_fail=2,
        n_drift_infer=4,
        drift_recon_z_thresh=2.0,
    )
    mgr = MultimodalStateManager(config=cfg)
    obs_low_err = np.ones((100, 9), dtype=np.float32) * 0.2
    obs_high_err = np.ones((100, 9), dtype=np.float32) * 3.0
    recon_mu = np.zeros((100, 9), dtype=np.float32)
    recon_std = np.ones((100, 9), dtype=np.float32) * 0.5

    # Low reliability + DRIFT prediction, but low recon residual (z = 0.4 < 2.0):
    # should enter DEGRADED (down-weighted, still used), NEVER INFERRED.
    for _ in range(6):
        out = mgr.step_modality(
            "HAND",
            obs_low_err,
            recon_mu,
            recon_std,
            reliability=0.10,
            pred_fault=FailureType.DRIFT,
        )
    assert out.state == ModalityState.DEGRADED
    assert out.provenance == Provenance.DEGRADED
    assert out.fusion_weight > 0.0

    # Once recon residual agrees (z = 6.0 >= 2.0), it requires n_drift_infer=4 consecutive windows
    for _ in range(3):
        out_mid = mgr.step_modality(
            "HAND",
            obs_high_err,
            recon_mu,
            recon_std,
            reliability=0.10,
            pred_fault=FailureType.DRIFT,
        )
        assert out_mid.state == ModalityState.DEGRADED
        assert out_mid.fusion_weight > 0.0

    out_inf = mgr.step_modality(
        "HAND",
        obs_high_err,
        recon_mu,
        recon_std,
        reliability=0.10,
        pred_fault=FailureType.DRIFT,
    )
    assert out_inf.state == ModalityState.INFERRED
    assert out_inf.provenance == Provenance.INFERRED
    assert out_inf.fusion_weight == 0.0
