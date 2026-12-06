"""Smoke tests verifying evaluate.py and dashboard.py helpers run cleanly end-to-end."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from app.dashboard import _plot_modality_signal
from scripts.evaluate import (
    _apply_scenario_to_segments,
    _evaluate_recovery_trajectory,
    _generate_figures,
    _naive_imputation_baselines,
    _run_zero_oracle_scenario,
)
from src.data import ACTIVITY_IDS
from src.failures import MODALITIES, FailureType
from src.inference import SenseFusionInferencer, compute_detection_metrics
from src.models import MODALITY_IN_CHANNELS, SenseFusionNet
from src.reliability import TwoPassReliabilityEstimator
from src.state_machine import ModalityState, Provenance
from src.uncertainty import compute_ece, compute_risk_coverage_curve


def _make_synthetic_segments(n_samples: int = 350) -> list[dict]:
    rng = np.random.default_rng(7)
    segs = []
    for sid in (106, 108):
        acts = np.full(n_samples, ACTIVITY_IDS[0], dtype=np.int32)
        acts[n_samples // 2 :] = ACTIVITY_IDS[1]
        segs.append(
            {
                "subject_id": sid,
                "HAND": rng.normal(0, 1, size=(n_samples, 9)).astype(np.float32),
                "CHEST": rng.normal(0, 1, size=(n_samples, 9)).astype(np.float32),
                "ANKLE": rng.normal(0, 1, size=(n_samples, 9)).astype(np.float32),
                "HR": np.column_stack(
                    [
                        rng.normal(0, 1, size=n_samples).astype(np.float32),
                        np.zeros(n_samples, dtype=np.float32),
                    ]
                ),
                "activity_id": acts,
                "timestamp": np.arange(n_samples, dtype=np.float64) * 0.02,
            }
        )
    return segs


def test_evaluate_pipeline_and_figures_smoke(tmp_path: Path) -> None:
    torch.manual_seed(0)
    segs = _make_synthetic_segments(360)
    models = [SenseFusionNet() for _ in range(2)]
    est = TwoPassReliabilityEstimator()
    inf = SenseFusionInferencer(models, est)

    spec_h = {}
    spec_f = {"HAND": (FailureType.DROPOUT, {"mode": "zero", "duration": 150})}
    data_h, _, _ = _apply_scenario_to_segments(segs, spec_h, seed=1)
    data_f, evs, w_starts = _apply_scenario_to_segments(segs, spec_f, seed=2)

    res_h = _run_zero_oracle_scenario(inf, data_h)
    res_f = _run_zero_oracle_scenario(inf, data_f)
    base_f = _naive_imputation_baselines(data_f, ["HAND"], models, temperature=1.0)
    assert "zero_fill" in base_f and "linear_interp" in base_f

    det = compute_detection_metrics(
        y_true_faults=data_f["fault_labels"][:, 0],
        y_pred_faults=res_f["pred_faults"][:, 0],
        events=evs,
        window_starts=w_starts,
    )
    ece = compute_ece(res_h["probs"], data_h["y"])
    rc = compute_risk_coverage_curve(res_f["entropies"], (res_f["argmax_preds"] == data_f["y"]).astype(int))
    rec = _evaluate_recovery_trajectory(inf, segs)

    fig_dir = tmp_path / "figs"
    _generate_figures(
        fig_dir=fig_dir,
        scenario_summary={"healthy": res_h, "dropout_HAND": res_f},
        baseline_table={"healthy": {}, "dropout_HAND": base_f},
        ece_before=ece,
        ece_after=ece,
        risk_cov=rc,
        y_true_clean=data_h["y"],
        y_pred_clean=res_h["argmax_preds"],
        act_names=[f"act_{i}" for i in range(12)],
        recovery=rec,
        detection_summary=det,
    )
    for fname in (
        "baseline_heatmap.png",
        "reliability_and_coverage.png",
        "risk_coverage_curve.png",
        "confusion_matrix.png",
        "recovery_error.png",
        "detection_f1.png",
    ):
        assert (fig_dir / fname).exists()


def test_dashboard_plot_styles_render() -> None:
    sig = np.zeros((100, 9), dtype=np.float32)
    std = np.ones((100, 9), dtype=np.float32) * 0.5
    for prov, st in (
        (Provenance.OBSERVED, ModalityState.OBSERVED),
        (Provenance.DEGRADED, ModalityState.DEGRADED),
        (Provenance.INFERRED, ModalityState.INFERRED),
    ):
        fig = _plot_modality_signal("HAND", sig, std, prov, st, 0.8)
        assert len(fig.data) >= 1


def test_dashboard_demo_replay_fallback(tmp_path: Path, monkeypatch) -> None:
    import app.dashboard as dash

    if not dash.DEMO_REPLAY_PATH.exists() or not dash.CKPT_PATH.exists():
        return
    dash.load_inferencer_and_data.clear()
    monkeypatch.setattr(dash, "DEFAULT_PROCESSED_DIR", tmp_path / "no_processed")
    monkeypatch.setattr(dash, "DEFAULT_RAW_DIR", tmp_path / "no_raw")
    inf, segs, act_names = dash.load_inferencer_and_data()
    assert len(segs) == 1
    assert int(segs[0]["subject_id"]) == 9
    assert len(act_names) == len(ACTIVITY_IDS)
    assert inf is not None
    dash.load_inferencer_and_data.clear()
