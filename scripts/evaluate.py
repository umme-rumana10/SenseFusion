"""Full zero-oracle evaluation, honest baselines, calibration/coverage, detection, recovery, and figures.

Rules enforced:
    1. Inference/evaluation NEVER receives ground-truth fault labels or masks;
       weights and FSM states come strictly from TwoPassReliabilityEstimator +
       MultimodalStateManager.
    2. All Test metrics are reported BOTH per subject and averaged.
    3. Unseen evaluation severities (UNSEEN_EVAL_SEVERITIES) are used to test
       out-of-distribution fault detection F1, detection delay, and conformal coverage.
    4. Stub mode (`--stub`) writes ONLY to `results/stub_check/`, never `results/`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import (
    ACTIVITY_IDS,
    DEFAULT_PROCESSED_DIR,
    MIN_WINDOW_PURITY,
    TRAIN_STRIDE,
    WINDOW_SAMPLES,
    load_cached_split,
    load_continuous_segments,
)
from src.failures import (
    FAILURE_NAMES,
    MODALITIES,
    UNSEEN_EVAL_SEVERITIES,
    FailureEvent,
    FailureType,
    inject_failure_stream,
    summarize_window_fault_labels,
)
from src.inference import SenseFusionInferencer, compute_detection_metrics
from src.models import SenseFusionNet
from src.reliability import TwoPassReliabilityEstimator
from src.state_machine import ModalityState, MultimodalStateManager, Provenance
from src.uncertainty import (
    compute_ece,
    compute_risk_coverage_curve,
    evaluate_interval_coverage,
)

CKPT_PATH = PROJECT_ROOT / "checkpoints" / "sensefusion_bundle.pt"
RESULTS_DIR = PROJECT_ROOT / "results"


def _build_scenario_specs() -> dict[str, dict[str, tuple[FailureType, dict[str, Any]]]]:
    """Define evaluation scenarios (no DELAY; unseen severities; key pairs)."""
    return {
        "healthy": {},
        "dropout_HAND": {"HAND": (FailureType.DROPOUT, {"mode": "zero", "duration": 400})},
        "dropout_CHEST": {"CHEST": (FailureType.DROPOUT, {"mode": "zero", "duration": 400})},
        "dropout_ANKLE": {"ANKLE": (FailureType.DROPOUT, {"mode": "zero", "duration": 400})},
        "dropout_HR": {"HR": (FailureType.DROPOUT, {"mode": "zero", "duration": 400})},
        "pair_HAND_HR": {
            "HAND": (FailureType.DROPOUT, {"mode": "zero", "duration": 400}),
            "HR": (FailureType.DROPOUT, {"mode": "zero", "duration": 400}),
        },
        "pair_CHEST_ANKLE": {
            "CHEST": (FailureType.DROPOUT, {"mode": "zero", "duration": 400}),
            "ANKLE": (FailureType.DROPOUT, {"mode": "zero", "duration": 400}),
        },
        "pair_HAND_ANKLE": {
            "HAND": (FailureType.DROPOUT, {"mode": "zero", "duration": 400}),
            "ANKLE": (FailureType.DROPOUT, {"mode": "zero", "duration": 400}),
        },
        "noise_HAND_unseen": {"HAND": (FailureType.NOISE, dict(UNSEEN_EVAL_SEVERITIES[FailureType.NOISE]["severe_unseen"]))},
        "noise_CHEST_subtle": {"CHEST": (FailureType.NOISE, dict(UNSEEN_EVAL_SEVERITIES[FailureType.NOISE]["subtle_unseen"]))},
        "noise_HR_unseen": {"HR": (FailureType.NOISE, dict(UNSEEN_EVAL_SEVERITIES[FailureType.NOISE]["severe_unseen"]))},
        "stuck_ANKLE_unseen": {"ANKLE": (FailureType.STUCK, dict(UNSEEN_EVAL_SEVERITIES[FailureType.STUCK]["long_stuck"]))},
        "drift_HAND_unseen": {"HAND": (FailureType.DRIFT, dict(UNSEEN_EVAL_SEVERITIES[FailureType.DRIFT]["rapid_unseen"]))},
        "drift_HR_unseen": {"HR": (FailureType.DRIFT, dict(UNSEEN_EVAL_SEVERITIES[FailureType.DRIFT]["rapid_unseen"]))},
        "mixed_HAND_drop_CHEST_noise": {
            "HAND": (FailureType.DROPOUT, {"mode": "zero", "duration": 400}),
            "CHEST": (FailureType.NOISE, dict(UNSEEN_EVAL_SEVERITIES[FailureType.NOISE]["severe_unseen"])),
        },
    }


def _apply_scenario_to_segments(
    segments: list[dict[str, Any]],
    spec: dict[str, tuple[FailureType, dict[str, Any]]],
    seed: int = 123,
) -> tuple[dict[str, np.ndarray], list[FailureEvent], np.ndarray]:
    """Inject scenario continuously before windowing (identical to training/demo)."""
    rng = np.random.default_rng(seed)
    valid_act_set = set(ACTIVITY_IDS)

    clean_mods: dict[str, list[np.ndarray]] = {m: [] for m in MODALITIES}
    obs_mods: dict[str, list[np.ndarray]] = {m: [] for m in MODALITIES}
    y_list, subj_list, flab_list, win_starts = [], [], [], []
    all_events: list[FailureEvent] = []
    global_offset = 0

    for seg in segments:
        N = len(seg["activity_id"])
        corrupted = {m: seg[m].astype(np.float32, copy=True) for m in MODALITIES}
        sample_types = {m: np.zeros(N, dtype=np.int64) for m in MODALITIES}

        # Apply periodic repeating outages/faults across continuous stream (active on ~65% of stream if faulted)
        for mod, (ftype, fkwargs) in spec.items():
            dur_req = int(fkwargs.get("duration", 400))
            kw = {k: v for k, v in fkwargs.items() if k != "duration"}
            if N <= dur_req:
                res = inject_failure_stream(corrupted[mod], mod, ftype, onset=0, duration=N, rng=rng, **kw)
                corrupted[mod] = res.stream
                sample_types[mod] = res.sample_fault_type
                ev = res.events[0]
                all_events.append(FailureEvent(ev.modality, ev.failure_type, global_offset + ev.onset, ev.duration, ev.severity, ev.params))
            else:
                # Inject fault starting after 100 healthy warm-up samples so causal baseline + detection delay are realistic
                onset = min(100, max(0, N // 6))
                cur_dur = min(N - onset, dur_req)
                while onset < N - 50:
                    res = inject_failure_stream(
                        corrupted[mod], mod, ftype, onset=onset, duration=cur_dur, rng=rng,
                        existing_types=sample_types[mod], **kw,
                    )
                    corrupted[mod] = res.stream
                    sample_types[mod] = res.sample_fault_type
                    ev = res.events[0]
                    all_events.append(FailureEvent(ev.modality, ev.failure_type, global_offset + ev.onset, ev.duration, ev.severity, ev.params))
                    onset += cur_dur + 150
                    cur_dur = min(N - onset, dur_req)

        acts = seg["activity_id"]
        for w_start in range(0, N - WINDOW_SAMPLES + 1, TRAIN_STRIDE):
            w_end = w_start + WINDOW_SAMPLES
            w_acts = acts[w_start:w_end]
            if np.any(w_acts == 0):
                continue
            vals, counts = np.unique(w_acts, return_counts=True)
            best_idx = int(np.argmax(counts))
            dom_act = int(vals[best_idx])
            if dom_act not in valid_act_set or (counts[best_idx] / WINDOW_SAMPLES) < MIN_WINDOW_PURITY:
                continue

            for m in MODALITIES:
                clean_mods[m].append(seg[m][w_start:w_end])
                obs_mods[m].append(corrupted[m][w_start:w_end])

            fl = np.zeros(len(MODALITIES), dtype=np.int64)
            for m_idx, m in enumerate(MODALITIES):
                f_cls, _ = summarize_window_fault_labels(sample_types[m][w_start:w_end])
                fl[m_idx] = f_cls
            flab_list.append(fl)
            y_list.append(ACTIVITY_IDS.index(dom_act))
            subj_list.append(int(seg["subject_id"]))
            win_starts.append(global_offset + w_start)

        global_offset += N

    out: dict[str, Any] = {
        "y": np.asarray(y_list, dtype=np.int64),
        "subject_id": np.asarray(subj_list, dtype=np.int32),
        "fault_labels": np.stack(flab_list, axis=0),
        "window_starts": np.asarray(win_starts, dtype=np.int64),
    }
    for m in MODALITIES:
        out[f"clean_{m}"] = np.stack(clean_mods[m], axis=0)
        out[f"obs_{m}"] = np.stack(obs_mods[m], axis=0)
    return out, all_events, out["window_starts"]


def _naive_imputation_baselines(
    scen_data: dict[str, Any],
    faulted_mods: list[str],
    models: list[SenseFusionNet],
    temperature: float,
) -> dict[str, Any]:
    """Compute honest naive imputation baselines (zero-fill, last-hold, linear-interp)."""
    N = len(scen_data["y"])
    results: dict[str, Any] = {}
    if not faulted_mods:
        return results

    # Impute ONLY the corrupted modality channels with naive heuristics
    imputed_variants: dict[str, dict[str, np.ndarray]] = {
        "zero_fill": {m: scen_data[f"obs_{m}"].copy() for m in MODALITIES},
        "last_hold": {m: scen_data[f"obs_{m}"].copy() for m in MODALITIES},
        "linear_interp": {m: scen_data[f"obs_{m}"].copy() for m in MODALITIES},
    }

    for m in faulted_mods:
        tgt_ch = 1 if m == "HR" else scen_data[f"clean_{m}"].shape[-1]
        arr_obs = scen_data[f"obs_{m}"]
        imputed_variants["zero_fill"][m][:, :, :tgt_ch] = 0.0

        # Last-value hold: hold last sample from previous window (or index 0)
        lh = arr_obs.copy()
        for i in range(N):
            anchor = arr_obs[i - 1, -1:, :tgt_ch] if i > 0 else arr_obs[i, 0:1, :tgt_ch]
            lh[i, :, :tgt_ch] = anchor
        imputed_variants["last_hold"][m] = lh

        # Linear interpolation across window endpoints (offline upper bound for naive interp)
        lin = arr_obs.copy()
        t_alpha = np.linspace(0.0, 1.0, WINDOW_SAMPLES, dtype=np.float32)[None, :, None]
        for i in range(N):
            start_v = arr_obs[i - 1, -1:, :tgt_ch] if i > 0 else arr_obs[i, 0:1, :tgt_ch]
            end_v = arr_obs[i + 1, 0:1, :tgt_ch] if i + 1 < N else start_v
            lin[i, :, :tgt_ch] = (1.0 - t_alpha) * start_v + t_alpha * end_v
        imputed_variants["linear_interp"][m] = lin

    y_true = scen_data["y"]
    for b_name, var_obs in imputed_variants.items():
        rmse_list = []
        for m in faulted_mods:
            tgt_ch = 1 if m == "HR" else scen_data[f"clean_{m}"].shape[-1]
            err = var_obs[m][:, :, :tgt_ch] - scen_data[f"clean_{m}"][:, :, :tgt_ch]
            rmse_list.append(float(np.sqrt(np.mean(err ** 2))))

        # Run ensemble with naive uniform weight = 1.0 (no reliability scoring)
        probs_list = []
        with torch.no_grad():
            for start in range(0, N, 256):
                end = min(N, start + 256)
                b_t = {m: torch.from_numpy(var_obs[m][start:end]) for m in MODALITIES}
                w_uni = torch.ones((end - start, len(MODALITIES)), dtype=torch.float32)
                mem_p = [F.softmax(mod.classify_only(b_t, weights=w_uni) / temperature, dim=-1) for mod in models]
                probs_list.append(torch.stack(mem_p, dim=0).mean(dim=0).numpy())
        probs = np.concatenate(probs_list, axis=0)
        y_pred = np.argmax(probs, axis=1)
        results[b_name] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "mean_recon_rmse": float(np.mean(rmse_list)),
        }
    return results


def _run_zero_oracle_scenario(
    inferencer: SenseFusionInferencer,
    scen_data: dict[str, Any],
) -> dict[str, Any]:
    """Run causal zero-oracle inference sequentially per subject across a scenario."""
    N = len(scen_data["y"])
    sids = scen_data["subject_id"]
    y_true = scen_data["y"]

    probs_all = np.zeros((N, inferencer.models[0].num_classes), dtype=np.float32)
    pred_classes = np.full(N, -1, dtype=np.int64)
    abstained = np.zeros(N, dtype=bool)
    entropies = np.zeros(N, dtype=np.float32)
    pred_faults = np.zeros((N, len(MODALITIES)), dtype=np.int64)
    pred_states: dict[str, list[ModalityState]] = {m: [] for m in MODALITIES}
    recon_mu_loo: dict[str, list[np.ndarray]] = {m: [] for m in MODALITIES}
    recon_std_loo: dict[str, list[np.ndarray]] = {m: [] for m in MODALITIES}

    prev_sid = None
    for i in range(N):
        sid = int(sids[i])
        if sid != prev_sid:
            inferencer.reset()
            prev_sid = sid

        # Strictly pass ONLY observed windows — zero oracle labels!
        obs_win = {m: scen_data[f"obs_{m}"][i] for m in MODALITIES}
        res = inferencer.step(obs_win)
        probs_all[i] = res.probs
        pred_classes[i] = -1 if res.abstained else int(res.pred_class)  # type: ignore[arg-type]
        abstained[i] = res.abstained
        entropies[i] = res.predictive_entropy
        for m_idx, m in enumerate(MODALITIES):
            pred_faults[i, m_idx] = int(res.predicted_fault_types[m])
            pred_states[m].append(res.modality_states[m])
            recon_mu_loo[m].append(res.recon_mean[m])
            recon_std_loo[m].append(res.recon_std_raw[m])

    mu_all = {m: np.stack(recon_mu_loo[m], axis=0) for m in MODALITIES}
    std_all = {m: np.stack(recon_std_loo[m], axis=0) for m in MODALITIES}
    targets = {m: scen_data[f"clean_{m}"] for m in MODALITIES}
    cov_dict = evaluate_interval_coverage(mu_all, std_all, targets, inferencer.conformal_q)

    # Metrics: all-windows argmax accuracy + selective (non-abstained) accuracy
    argmax_preds = np.argmax(probs_all, axis=1)
    answered_mask = ~abstained
    sel_acc = float(accuracy_score(y_true[answered_mask], pred_classes[answered_mask])) if np.any(answered_mask) else None
    sel_f1 = float(f1_score(y_true[answered_mask], pred_classes[answered_mask], average="macro", zero_division=0)) if np.any(answered_mask) else None

    per_subject: dict[str, dict[str, Any]] = {}
    for sid in sorted(np.unique(sids).tolist()):
        sm = sids == sid
        sm_ans = sm & answered_mask
        sub_mu = {m: mu_all[m][sm] for m in MODALITIES}
        sub_std = {m: std_all[m][sm] for m in MODALITIES}
        sub_tgt = {m: targets[m][sm] for m in MODALITIES}
        sub_cov = evaluate_interval_coverage(sub_mu, sub_std, sub_tgt, inferencer.conformal_q)
        per_subject[str(sid)] = {
            "n_windows": int(np.sum(sm)),
            "argmax_accuracy": float(accuracy_score(y_true[sm], argmax_preds[sm])),
            "argmax_macro_f1": float(f1_score(y_true[sm], argmax_preds[sm], average="macro", zero_division=0)),
            "abstain_rate": float(np.mean(abstained[sm])),
            "selective_accuracy": float(accuracy_score(y_true[sm_ans], pred_classes[sm_ans])) if np.any(sm_ans) else None,
            "mean_entropy": float(np.mean(entropies[sm])),
            "ece": compute_ece(probs_all[sm], y_true[sm])["ece"],
            "coverage_and_rmse": sub_cov,
        }

    return {
        "overall": {
            "n_windows": int(N),
            "argmax_accuracy": float(accuracy_score(y_true, argmax_preds)),
            "argmax_macro_f1": float(f1_score(y_true, argmax_preds, average="macro", zero_division=0)),
            "abstain_rate": float(np.mean(abstained)),
            "selective_accuracy": sel_acc,
            "selective_macro_f1": sel_f1,
            "mean_entropy": float(np.mean(entropies)),
            "ece": compute_ece(probs_all, y_true)["ece"],
        },
        "per_subject": per_subject,
        "coverage_and_rmse": cov_dict,
        "probs": probs_all,
        "argmax_preds": argmax_preds,
        "entropies": entropies,
        "pred_faults": pred_faults,
        "pred_states": pred_states,
    }


def _evaluate_recovery_trajectory(
    inferencer: SenseFusionInferencer,
    test_segments: list[dict[str, Any]],
) -> dict[str, Any]:
    """Simulate outage -> restore -> RECALIBRATING -> OBSERVED on longest test segment."""
    seg = max(test_segments, key=lambda s: len(s["activity_id"]))
    N = len(seg["activity_id"])
    target_mod = "HAND"
    onset = min(200, max(50, N // 5))
    dur = min(350, max(100, N // 4))
    res = inject_failure_stream(seg[target_mod], target_mod, FailureType.DROPOUT, onset=onset, duration=dur, mode="zero")

    inferencer.reset()
    steps, rmses, states, provs = [], [], [], []
    step_i = 0
    for w_start in range(0, min(N, onset + dur + 600) - WINDOW_SAMPLES + 1, TRAIN_STRIDE):
        w_end = w_start + WINDOW_SAMPLES
        obs_win = {
            m: (res.stream[w_start:w_end] if m == target_mod else seg[m][w_start:w_end])
            for m in MODALITIES
        }
        out = inferencer.step(obs_win)
        clean_seg = seg[target_mod][w_start:w_end]
        rmse = float(np.sqrt(np.mean((out.output_signals[target_mod] - clean_seg) ** 2)))
        steps.append(step_i)
        rmses.append(rmse)
        states.append(out.modality_states[target_mod].value)
        provs.append(out.modality_provenance[target_mod].value)
        step_i += 1

    # Also compute recovery error at RECALIBRATING/OBSERVED boundary
    outage_end_win = (onset + dur) // TRAIN_STRIDE
    post_restore = [r for s, r in zip(steps, rmses) if s >= outage_end_win]
    return {
        "modality": target_mod,
        "outage_start_window": int(onset // TRAIN_STRIDE),
        "outage_end_window": int(outage_end_win),
        "steps": steps,
        "rmse": rmses,
        "states": states,
        "provenance": provs,
        "mean_post_restore_rmse": float(np.mean(post_restore)) if post_restore else None,
    }


def _generate_figures(
    fig_dir: Path,
    scenario_summary: dict[str, Any],
    baseline_table: dict[str, Any],
    ece_before: dict[str, Any],
    ece_after: dict[str, Any],
    risk_cov: dict[str, Any],
    y_true_clean: np.ndarray,
    y_pred_clean: np.ndarray,
    act_names: list[str],
    recovery: dict[str, Any],
    detection_summary: dict[str, Any],
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "font.size": 9})

    # 1. Baseline vs SenseFusion Accuracy Heatmap across faulted scenarios
    scen_names = [s for s in baseline_table.keys() if baseline_table[s]]
    if scen_names:
        cols = ["SenseFusion", "zero_fill", "last_hold", "linear_interp"]
        mat = np.zeros((len(scen_names), len(cols)), dtype=np.float32)
        for r, s in enumerate(scen_names):
            mat[r, 0] = scenario_summary[s]["overall"]["argmax_accuracy"]
            for c_i, bname in enumerate(cols[1:], start=1):
                mat[r, c_i] = baseline_table[s][bname]["accuracy"]
        fig, ax = plt.subplots(figsize=(8, max(4, 0.42 * len(scen_names))))
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=20, ha="right")
        ax.set_yticks(range(len(scen_names)))
        ax.set_yticklabels(scen_names)
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                ax.text(c, r, f"{mat[r, c]:.2f}", ha="center", va="center", color="black" if mat[r, c] > 0.5 else "white")
        fig.colorbar(im, ax=ax, label="Test Accuracy")
        ax.set_title("Test Accuracy: SenseFusion vs. Naive Imputation Baselines")
        fig.tight_layout()
        fig.savefig(fig_dir / "baseline_heatmap.png")
        plt.close(fig)

    # 2. Reliability diagram (before vs after Temp Scaling) + 90% Conformal Coverage per scenario
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    b_confs = [b["confidence"] for b in ece_before["bins"] if b["count"] > 0]
    b_accs = [b["accuracy"] for b in ece_before["bins"] if b["count"] > 0]
    a_confs = [b["confidence"] for b in ece_after["bins"] if b["count"] > 0]
    a_accs = [b["accuracy"] for b in ece_after["bins"] if b["count"] > 0]
    ax1.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax1.plot(b_confs, b_accs, "o-", label=f"Uncalibrated (ECE={ece_before['ece']:.3f})")
    ax1.plot(a_confs, a_accs, "s-", label=f"Temp-Scaled (ECE={ece_after['ece']:.3f})")
    ax1.set_xlabel("Confidence")
    ax1.set_ylabel("Empirical Accuracy")
    ax1.set_title("Test Reliability Diagram")
    ax1.legend()
    ax1.grid(alpha=0.3)

    cov_scens = list(scenario_summary.keys())
    cov_means = [
        float(np.mean([scenario_summary[s]["coverage_and_rmse"][m]["coverage"] for m in MODALITIES]))
        for s in cov_scens
    ]
    y_pos = np.arange(len(cov_scens))
    ax2.barh(y_pos, cov_means, color="#3b82f6", alpha=0.85)
    ax2.axvline(0.90, color="crimson", linestyle="--", label="Nominal 90%")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(cov_scens, fontsize=8)
    ax2.set_xlim(0.0, 1.05)
    ax2.set_xlabel("Empirical 90% Interval Coverage")
    ax2.set_title("Test Conformal Coverage by Scenario")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "reliability_and_coverage.png")
    plt.close(fig)

    # 3. Risk-Coverage Curve
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(risk_cov["coverage"], risk_cov["accuracy"], "o-", color="#10b981", lw=2)
    ax.set_xlabel("Coverage (Fraction Answered)")
    ax.set_ylabel("Selective Accuracy")
    ax.set_title("Test Risk-Coverage Curve (Healthy + Faulted Mix)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "risk_coverage_curve.png")
    plt.close(fig)

    # 4. Confusion Matrix on Healthy Test
    cm = confusion_matrix(y_true_clean, y_pred_clean, labels=list(range(len(act_names))))
    cm_norm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(act_names)))
    ax.set_xticklabels(act_names, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(act_names)))
    ax.set_yticklabels(act_names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Test Activity Confusion Matrix (Healthy Sensors)")
    fig.colorbar(im, ax=ax, label="Recall")
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrix.png")
    plt.close(fig)

    # 5. Recovery Error Plot
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.plot(recovery["steps"], recovery["rmse"], "o-", lw=1.8, color="#6366f1", label=f"{recovery['modality']} RMSE")
    ax.axvspan(recovery["outage_start_window"], recovery["outage_end_window"], color="red", alpha=0.12, label="Outage (Dropout)")
    ax.set_xlabel("Streaming Window Step")
    ax.set_ylabel("Signal RMSE vs. Clean")
    ax.set_title("Outage -> Restoration -> Recalibration Recovery Error")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "recovery_error.png")
    plt.close(fig)

    # 6. Fault Detection F1 Bar Chart (Unseen Severities)
    per_cls = detection_summary.get("per_class", {})
    f_names = [k for k in per_cls if k != "delay" and per_cls[k]["support"] > 0]
    if f_names:
        f1s = [per_cls[k]["f1"] for k in f_names]
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        ax.bar(f_names, f1s, color="#f59e0b")
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("F1 Score")
        ax.set_title("Per-Fault Detection F1 (Unseen Severities on Test)")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "detection_f1.png")
        plt.close(fig)


def _load_inferencer_and_data(
    processed_dir: Path,
    ckpt: Path,
    split: str,
    stub: bool,
) -> tuple[SenseFusionInferencer, list[SenseFusionNet], TwoPassReliabilityEstimator, float, list[dict[str, Any]], list[str]]:
    _, meta = load_cached_split(split, processed_dir)
    act_names = meta["activity_names"]
    segments = load_continuous_segments(split, processed_dir)

    if stub:
        in_channels = {m: int(segments[0][m].shape[-1]) for m in MODALITIES}
        target_channels = {m: (1 if m == "HR" else in_channels[m]) for m in MODALITIES}
        models = [SenseFusionNet(num_classes=len(act_names), in_channels=in_channels, target_channels=target_channels) for _ in range(2)]
        est = TwoPassReliabilityEstimator()
        temp = 1.0
        conformal_q = {m: 1.645 for m in MODALITIES}
        abstain_thresh = 2.0
        drift_thresh = None
    else:
        bundle = torch.load(ckpt, map_location="cpu", weights_only=False)
        in_channels = bundle["modality_in_channels"]
        target_channels = bundle["modality_target_channels"]
        models = []
        for sd in bundle["ensemble_state_dicts"]:
            m = SenseFusionNet(num_classes=int(bundle["num_classes"]), in_channels=in_channels, target_channels=target_channels)
            m.load_state_dict(sd)
            models.append(m)
        est = TwoPassReliabilityEstimator()
        est.load_state_dict(bundle["reliability_state_dict"])
        cal = bundle["calibration"]
        temp = float(cal["temperature"])
        conformal_q = cal["conformal_q"]
        abstain_thresh = float(cal["abstain_entropy_threshold"])
        drift_thresh = cal.get("drift_prob_threshold")

    inferencer = SenseFusionInferencer(
        ensemble_models=models,
        reliability_estimator=est,
        temperature=temp,
        conformal_q=conformal_q,
        abstain_entropy_threshold=abstain_thresh,
        drift_prob_threshold=float(drift_thresh) if drift_thresh is not None else None,
    )
    return inferencer, models, est, temp, segments, act_names


def _run_scenario_shard(
    scenario_indices: list[int],
    shard_dir: Path,
    args: argparse.Namespace,
) -> None:
    torch.set_num_threads(1)
    shard_dir.mkdir(parents=True, exist_ok=True)
    inferencer, models, _, temp, segments, _ = _load_inferencer_and_data(
        args.processed_dir, args.ckpt, args.split, args.stub
    )
    scenarios = list(_build_scenario_specs().items())
    for s_idx in scenario_indices:
        scen_name, spec = scenarios[s_idx]
        print(f"[Worker] Evaluating [{s_idx + 1}/{len(scenarios)}]: {scen_name} ...", flush=True)
        scen_data, evs, w_starts = _apply_scenario_to_segments(segments, spec, seed=500 + s_idx)
        res = _run_zero_oracle_scenario(inferencer, scen_data)
        faulted_mods = list(spec.keys())
        b_res = _naive_imputation_baselines(scen_data, faulted_mods, models, temp)

        # Save JSON metadata + compact numpy arrays for aggregation
        meta_out = {
            "scen_name": scen_name,
            "s_idx": s_idx,
            "faulted_mods": faulted_mods,
            "overall": res["overall"],
            "per_subject": res["per_subject"],
            "coverage_and_rmse": res["coverage_and_rmse"],
            "baselines": b_res,
            "events": [
                {
                    "modality": e.modality,
                    "failure_type": int(e.failure_type),
                    "onset": int(e.onset),
                    "duration": int(e.duration),
                    "severity": float(e.severity),
                }
                for e in evs
            ],
        }
        with open(shard_dir / f"scen_{s_idx}.json", "w", encoding="utf-8") as f:
            json.dump(meta_out, f)
        np.savez_compressed(
            shard_dir / f"scen_{s_idx}.npz",
            probs=res["probs"],
            argmax_preds=res["argmax_preds"],
            entropies=res["entropies"],
            y=scen_data["y"],
            fault_labels=scen_data["fault_labels"],
            pred_faults=res["pred_faults"],
            window_starts=w_starts,
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--ckpt", type=Path, default=CKPT_PATH)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--stub", action="store_true", help="Run pipeline check with untrained weights into results/stub_check/")
    parser.add_argument("--n-workers", type=int, default=3)
    parser.add_argument("--scenario-indices", type=str, default=None)
    parser.add_argument("--shard-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.scenario_indices is not None:
        idx_list = [int(x) for x in args.scenario_indices.split(",") if x.strip()]
        assert args.shard_dir is not None
        _run_scenario_shard(idx_list, args.shard_dir, args)
        return 0

    torch.set_num_threads(1)
    out_dir = (RESULTS_DIR / "stub_check") if args.stub else RESULTS_DIR
    fig_dir = out_dir / "figures"
    shard_dir = out_dir / "_shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    if shard_dir.exists():
        shutil.rmtree(shard_dir, ignore_errors=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    scenarios = list(_build_scenario_specs().items())
    n_scen = len(scenarios)
    n_workers = max(1, min(args.n_workers, n_scen))
    buckets: list[list[int]] = [[] for _ in range(n_workers)]
    for i in range(n_scen):
        buckets[i % n_workers].append(i)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    procs = []
    for w_i, bucket in enumerate(buckets):
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--processed-dir", str(args.processed_dir),
            "--ckpt", str(args.ckpt),
            "--split", args.split,
            "--scenario-indices", ",".join(str(x) for x in bucket),
            "--shard-dir", str(shard_dir),
        ]
        if args.stub:
            cmd.append("--stub")
        procs.append(subprocess.Popen(cmd, env=env))

    for p in procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"Evaluation worker failed with exit code {rc}")

    inferencer, models, _, temp, segments, act_names = _load_inferencer_and_data(
        args.processed_dir, args.ckpt, args.split, args.stub
    )
    conformal_q = inferencer.conformal_q
    abstain_thresh = inferencer.abstain_entropy_threshold

    scenario_summary: dict[str, Any] = {}
    baseline_table: dict[str, Any] = {}
    all_fault_true, all_fault_pred = [], []
    all_events: list[FailureEvent] = []
    all_win_starts: list[np.ndarray] = []
    mixed_entropies, mixed_correct = [], []

    healthy_probs: np.ndarray | None = None
    healthy_preds: np.ndarray | None = None
    healthy_y: np.ndarray | None = None
    healthy_overall: dict[str, Any] | None = None

    for s_idx, (scen_name, _) in enumerate(scenarios):
        with open(shard_dir / f"scen_{s_idx}.json", "r", encoding="utf-8") as f:
            meta_s = json.load(f)
        with np.load(shard_dir / f"scen_{s_idx}.npz") as z:
            probs = z["probs"]
            argmax_preds = z["argmax_preds"]
            entropies = z["entropies"]
            y_s = z["y"]
            flab_s = z["fault_labels"]
            pfault_s = z["pred_faults"]
            w_starts = z["window_starts"]

        baseline_table[scen_name] = meta_s["baselines"]
        scenario_summary[scen_name] = {
            "overall": meta_s["overall"],
            "per_subject": meta_s["per_subject"],
            "coverage_and_rmse": meta_s["coverage_and_rmse"],
        }

        if scen_name == "healthy":
            healthy_probs = probs
            healthy_preds = argmax_preds
            healthy_y = y_s
            healthy_overall = meta_s["overall"]

        if meta_s["faulted_mods"]:
            for m_idx, mod_name in enumerate(MODALITIES):
                offset = (s_idx * len(MODALITIES) + m_idx) * 10_000_000
                all_fault_true.append(flab_s[:, m_idx])
                all_fault_pred.append(pfault_s[:, m_idx])
                all_win_starts.append(w_starts + offset)
                all_events.extend([
                    FailureEvent(
                        e["modality"],
                        FailureType(e["failure_type"]),
                        e["onset"] + offset,
                        e["duration"],
                        e["severity"],
                        {},
                    )
                    for e in meta_s["events"]
                    if e["modality"] == mod_name
                ])

        mixed_entropies.append(entropies)
        mixed_correct.append((argmax_preds == y_s).astype(np.int64))

    shutil.rmtree(shard_dir, ignore_errors=True)
    assert healthy_probs is not None and healthy_preds is not None and healthy_y is not None and healthy_overall is not None

    det_metrics = compute_detection_metrics(
        y_true_faults=np.concatenate(all_fault_true),
        y_pred_faults=np.concatenate(all_fault_pred),
        events=all_events,
        window_starts=np.concatenate(all_win_starts),
        window_len=WINDOW_SAMPLES,
        pred_states=None,
        stride_s=1.0,
    )

    rc_curve = compute_risk_coverage_curve(
        np.concatenate(mixed_entropies), np.concatenate(mixed_correct), n_points=18
    )

    with torch.no_grad():
        N_h = len(healthy_y)
        scen_h, _, _ = _apply_scenario_to_segments(segments, {}, seed=500)
        uncal_probs_list = []
        for start in range(0, N_h, 256):
            end = min(N_h, start + 256)
            b = {m: torch.from_numpy(scen_h[f"obs_{m}"][start:end]) for m in MODALITIES}
            w = torch.ones((end - start, len(MODALITIES)), dtype=torch.float32)
            mem = [F.softmax(mod.classify_only(b, weights=w), dim=-1) for mod in models]
            uncal_probs_list.append(torch.stack(mem, dim=0).mean(dim=0).numpy())
        uncal_probs = np.concatenate(uncal_probs_list, axis=0)
    ece_before = compute_ece(uncal_probs, healthy_y)
    ece_after = compute_ece(healthy_probs, healthy_y)

    recovery = _evaluate_recovery_trajectory(inferencer, segments)

    _generate_figures(
        fig_dir=fig_dir,
        scenario_summary=scenario_summary,
        baseline_table=baseline_table,
        ece_before=ece_before,
        ece_after=ece_after,
        risk_cov=rc_curve,
        y_true_clean=healthy_y,
        y_pred_clean=healthy_preds,
        act_names=act_names,
        recovery=recovery,
        detection_summary=det_metrics,
    )

    with open(out_dir / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump({"split": args.split, "scenarios": scenario_summary, "baselines": baseline_table}, f, indent=2)
    with open(out_dir / "calibration.json", "w", encoding="utf-8") as f:
        json.dump({"temperature": temp, "conformal_q": conformal_q, "abstain_entropy_threshold": abstain_thresh, "ece_before": ece_before, "ece_after": ece_after}, f, indent=2)
    with open(out_dir / "risk_coverage.json", "w", encoding="utf-8") as f:
        json.dump(rc_curve, f, indent=2)
    with open(out_dir / "detection.json", "w", encoding="utf-8") as f:
        json.dump(det_metrics, f, indent=2)
    with open(out_dir / "recovery.json", "w", encoding="utf-8") as f:
        json.dump(recovery, f, indent=2)

    print(f"\nEvaluation complete ({'STUB' if args.stub else 'TRAINED'}). Outputs saved to {out_dir}")
    print(f"Healthy Test Acc={healthy_overall['argmax_accuracy']:.4f}, Macro-F1={healthy_overall['argmax_macro_f1']:.4f}, ECE={ece_after['ece']:.4f}")
    print(f"Fault Detection Binary F1={det_metrics['binary_fault_f1']:.4f}, Macro-F1={det_metrics['macro_f1']:.4f}, Mean Delay={det_metrics['mean_detection_delay_seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
