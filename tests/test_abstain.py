"""Unit tests for abstention, confidence discounting, ECE, and split-conformal coverage."""

from __future__ import annotations

import numpy as np
import torch

from src.failures import MODALITIES
from src.inference import ABSTAIN_MESSAGE, SenseFusionInferencer
from src.models import MODALITY_IN_CHANNELS, SenseFusionNet
from src.reliability import TwoPassReliabilityEstimator
from src.state_machine import FSMConfig
from src.uncertainty import (
    compute_ece,
    compute_risk_coverage_curve,
    evaluate_interval_coverage,
    fit_split_conformal,
    select_abstain_threshold,
)


def test_abstention_triggers_above_entropy_threshold() -> None:
    torch.manual_seed(0)
    model = SenseFusionNet()
    est = TwoPassReliabilityEstimator()
    sample = {
        m: np.zeros((100, MODALITY_IN_CHANNELS[m]), dtype=np.float32)
        for m in MODALITIES
    }

    # Very low entropy threshold -> forces ABSTAIN
    inf_abstain = SenseFusionInferencer([model], est, abstain_entropy_threshold=0.01)
    res_abs = inf_abstain.step(sample)
    assert res_abs.abstained is True
    assert res_abs.pred_class is None
    assert res_abs.pred_label == "ABSTAIN"
    assert res_abs.abstention_message == ABSTAIN_MESSAGE

    # Very high entropy threshold -> answers normally
    inf_answer = SenseFusionInferencer([model], est, abstain_entropy_threshold=10.0)
    res_ans = inf_answer.step(sample)
    assert res_ans.abstained is False
    assert res_ans.pred_class is not None
    assert res_ans.pred_label != "ABSTAIN"
    assert res_ans.abstention_message == ""


def test_confidence_visibly_drops_when_relying_on_inferred_modalities() -> None:
    torch.manual_seed(5)
    model = SenseFusionNet()
    est = TwoPassReliabilityEstimator()
    sample = {
        m: np.ones((100, MODALITY_IN_CHANNELS[m]), dtype=np.float32)
        for m in MODALITIES
    }

    # Force 2 modalities INFERRED by lowering their reliability heads
    with torch.no_grad():
        est.pass1_scorer.hr_scorer.reliability_head.weight.zero_()
        est.pass1_scorer.hr_scorer.reliability_head.bias.fill_(-5.0)
        est.pass2_scorer.hr_scorer.reliability_head.weight.zero_()
        est.pass2_scorer.hr_scorer.reliability_head.bias.fill_(-5.0)

    inf = SenseFusionInferencer(
        [model],
        est,
        abstain_entropy_threshold=10.0,
        fsm_config=FSMConfig(n_fail=1, n_degrade=1),
    )
    res = inf.step(sample)
    assert res.relies_on_inferred is True
    assert "HR" in res.inferred_modalities
    assert res.effective_confidence < res.raw_confidence


def test_split_conformal_achieves_nominal_coverage_on_calibrated_gaussian() -> None:
    rng = np.random.default_rng(42)
    val_mu, val_std, val_tgt = {}, {}, {}
    test_mu, test_std, test_tgt = {}, {}, {}
    for m in MODALITIES:
        ch = 1 if m == "HR" else 9
        val_mu[m] = np.zeros((200, 10, ch), dtype=np.float32)
        val_std[m] = np.ones((200, 10, ch), dtype=np.float32)
        val_tgt[m] = rng.normal(0.0, 1.5, size=(200, 10, ch)).astype(np.float32)

        test_mu[m] = np.zeros((200, 10, ch), dtype=np.float32)
        test_std[m] = np.ones((200, 10, ch), dtype=np.float32)
        test_tgt[m] = rng.normal(0.0, 1.5, size=(200, 10, ch)).astype(np.float32)

    q = fit_split_conformal(val_mu, val_std, val_tgt, alpha=0.10)
    cov = evaluate_interval_coverage(test_mu, test_std, test_tgt, q)
    for m in MODALITIES:
        assert 0.87 <= cov[m]["coverage"] <= 0.93


def test_ece_and_risk_coverage_monotonicity() -> None:
    probs = np.array([[0.9, 0.1], [0.9, 0.1], [0.55, 0.45], [0.55, 0.45]], dtype=np.float32)
    y = np.array([0, 0, 0, 1], dtype=np.int64)
    ece_res = compute_ece(probs, y, n_bins=5)
    assert 0.0 <= ece_res["ece"] <= 1.0

    ent = np.array([0.1, 0.2, 0.8, 1.5], dtype=np.float32)
    corr = np.array([1, 1, 0, 0], dtype=np.int64)
    thresh = select_abstain_threshold(ent, corr, target_val_coverage=0.5)
    assert thresh < 0.8
    rc = compute_risk_coverage_curve(ent, corr, n_points=4)
    assert rc["accuracy"][0] >= rc["accuracy"][-1]
