"""Tests enforcing zero-oracle inference, strict provenance, and detection metrics."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

from src.failures import MODALITIES, FailureEvent, FailureType
from src.inference import SenseFusionInferencer, compute_detection_metrics
from src.models import MODALITY_IN_CHANNELS, SenseFusionNet
from src.reliability import TwoPassReliabilityEstimator
from src.state_machine import FSMConfig, ModalityState, Provenance


def test_inference_rejects_and_never_reads_ground_truth_fault_labels() -> None:
    # 1. Signature of SenseFusionInferencer.step must accept ONLY obs_window (+ self)
    sig = inspect.signature(SenseFusionInferencer.step)
    params = list(sig.parameters.keys())
    assert params == ["self", "obs_window"]

    # 2. Source code of state_machine.py must not reference injector oracle metadata
    sm_path = Path(__file__).resolve().parent.parent / "src" / "state_machine.py"
    sm_source = sm_path.read_text(encoding="utf-8")
    for forbidden_token in ("fault_labels", "avail_mask", "FailureEvent", "inject_failure"):
        assert forbidden_token not in sm_source

    # 3. Runtime guardrail rejects poisoned oracle keys if ever passed
    torch.manual_seed(0)
    inf = SenseFusionInferencer([SenseFusionNet()], TwoPassReliabilityEstimator())
    sample = {
        m: np.zeros((100, MODALITY_IN_CHANNELS[m]), dtype=np.float32)
        for m in MODALITIES
    }
    sample["fault_labels"] = np.zeros(4, dtype=np.int64)  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="Zero-oracle violation"):
        inf.step(sample)


def test_provenance_never_observed_for_inferred_or_recalibrating() -> None:
    torch.manual_seed(3)
    model = SenseFusionNet()
    est = TwoPassReliabilityEstimator()
    # Configure FSM with fast fail=1 for clean test determinism
    inf = SenseFusionInferencer(
        [model],
        est,
        fsm_config=FSMConfig(r_observe=0.99, r_degrade=0.98, r_fail=0.97, n_degrade=1, n_fail=1),
    )

    # Make estimator output low reliability (forcing INFERRED state) without touching any oracle labels
    with torch.no_grad():
        for head in (est.pass1_scorer.imu_scorer.reliability_head, est.pass2_scorer.imu_scorer.reliability_head):
            head.weight.zero_()
            head.bias.fill_(-5.0)  # sigmoid(-5) ~ 0.0067 -> triggers INFERRED

    sample = {
        m: np.ones((100, MODALITY_IN_CHANNELS[m]), dtype=np.float32) * 3.0
        for m in MODALITIES
    }
    res = inf.step(sample)

    for mod in ("HAND", "CHEST", "ANKLE"):
        assert res.modality_states[mod] == ModalityState.INFERRED
        assert res.modality_provenance[mod] == Provenance.INFERRED
        assert res.modality_provenance[mod] != Provenance.OBSERVED
        # Emitted signal must NOT echo raw corrupted input 3.0 when INFERRED
        assert not np.allclose(res.output_signals[mod], sample[mod])

    assert res.relies_on_inferred is True
    assert res.effective_confidence < res.raw_confidence


def test_detection_f1_and_delay_calculation() -> None:
    # 10 windows at stride=50 (1.0 s per step), window_len=100: starts = [0, 50, ..., 450]
    window_starts = np.arange(10) * 50
    y_true = np.array([0, 0, 1, 1, 1, 0, 0, 2, 2, 0], dtype=np.int64)
    # First event (DROPOUT) starts at sample 100 (window 2), detected 1 window later (window 3)
    # Second event (NOISE) starts at sample 350 (window 7), detected immediately (window 7)
    y_pred = np.array([0, 0, 0, 1, 1, 0, 0, 2, 2, 0], dtype=np.int64)
    events = [
        FailureEvent("HAND", FailureType.DROPOUT, onset=100, duration=150, severity=1.0),
        FailureEvent("HAND", FailureType.NOISE, onset=350, duration=100, severity=1.0),
    ]
    metrics = compute_detection_metrics(
        y_true_faults=y_true,
        y_pred_faults=y_pred,
        events=events,
        window_starts=window_starts,
        window_len=100,
        stride_s=1.0,
    )
    assert metrics["detected_events"] == 2
    assert metrics["missed_events"] == 0
    assert metrics["per_class_events"]["dropout"]["event_recall"] == 1.0
    assert metrics["per_class_events"]["noise"]["event_recall"] == 1.0
    # Event 1 overlaps windows [1, 2, 3, 4] (starts 50..200 vs onset 100..250 -> first overlap idx=1, detected at idx=3 -> delay=2)
    assert metrics["mean_detection_delay_windows"] is not None
    assert metrics["binary_fault_f1"] > 0.8


def test_detection_metrics_multi_modality_alignment() -> None:
    # Verify per-(scenario, modality) offset alignment avoids cross-modality misindexing
    w_starts = np.arange(6) * 50  # 6 windows: [0..350]
    y_true_list, y_pred_list, ws_list, events = [], [], [], []
    for m_idx, mod in enumerate(MODALITIES):
        offset = m_idx * 10_000_000
        yt = np.zeros(6, dtype=np.int64)
        yp = np.zeros(6, dtype=np.int64)
        if mod == "CHEST":
            yt[2:5] = int(FailureType.NOISE)
            yp[2:5] = int(FailureType.NOISE)
            events.append(FailureEvent("CHEST", FailureType.NOISE, onset=100 + offset, duration=150, severity=1.0))
        y_true_list.append(yt)
        y_pred_list.append(yp)
        ws_list.append(w_starts + offset)

    m = compute_detection_metrics(
        y_true_faults=np.concatenate(y_true_list),
        y_pred_faults=np.concatenate(y_pred_list),
        events=events,
        window_starts=np.concatenate(ws_list),
        window_len=100,
    )
    assert m["detected_events"] == 1
    assert m["missed_events"] == 0
    assert m["per_class_events"]["noise"]["event_recall"] == 1.0
