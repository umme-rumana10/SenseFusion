"""Streamlit + Plotly causal streaming dashboard for SenseFusion.

Features:
    - Live causal replay of a held-out Test subject (stride 25-50) with Play/Pause/Step/Speed.
    - Per-modality failure injection panel (Kill/Dropout, Noise, Stuck, Drift, Restore)
      applied strictly to the continuous 50 Hz stream before windowing.
    - One-click "Run Scripted Scenario" (healthy -> kill sensor -> degrade second ->
      abstention -> restore -> recalibrate).
    - Zero-oracle inference via SenseFusionInferencer (masks & states from scorer + FSM only).
    - Distinct visual encoding: SOLID = observed, DOTTED = degraded, DASHED + 90% shaded band = inferred.
    - Per-modality state/reliability/provenance badges + transition & recalibration event log.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import (
    ACTIVITY_IDS,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    MIN_WINDOW_PURITY,
    REPLAY_STRIDE,
    WINDOW_SAMPLES,
    load_cached_split,
    load_continuous_segments,
    prepare_and_cache_dataset,
)
from src.failures import MODALITIES, FailureType, inject_failure_stream
from src.inference import SenseFusionInferencer
from src.models import SenseFusionNet
from src.reliability import TwoPassReliabilityEstimator
from src.state_machine import ModalityState, Provenance

CKPT_PATH = PROJECT_ROOT / "checkpoints" / "sensefusion_bundle.pt"
DEMO_REPLAY_PATH = PROJECT_ROOT / "demo" / "subject9_replay.npz"

MODALITY_LABELS = {
    "HAND": "HAND — Right Wrist IMU (9ch: acc/gyro/mag)",
    "CHEST": "CHEST — Chest Accelerometer (3ch: acc)",
    "ANKLE": "ANKLE — Left Ankle IMU (9ch: acc/gyro/mag)",
    "HR": "HR / ECG — Chest ECG Lead 1 + Causal Age (2ch)",
}

PROVENANCE_COLORS = {
    Provenance.OBSERVED: "#10b981",
    Provenance.DEGRADED: "#f59e0b",
    Provenance.INFERRED: "#ef4444",
}

STATE_COLORS = {
    ModalityState.OBSERVED: "#10b981",
    ModalityState.DEGRADED: "#f59e0b",
    ModalityState.INFERRED: "#ef4444",
    ModalityState.RECALIBRATING: "#6366f1",
}


@st.cache_resource
def load_inferencer_and_data() -> tuple[SenseFusionInferencer, list[dict[str, Any]], list[str]]:
    torch.set_num_threads(1)
    if not CKPT_PATH.exists():
        raise FileNotFoundError(
            f"Trained checkpoint bundle not found at {CKPT_PATH}. Run scripts/train.py first."
        )
    bundle = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    in_ch = bundle["modality_in_channels"]
    tgt_ch = bundle["modality_target_channels"]
    models: list[SenseFusionNet] = []
    for sd in bundle["ensemble_state_dicts"]:
        m = SenseFusionNet(
            num_classes=int(bundle["num_classes"]),
            in_channels=in_ch,
            target_channels=tgt_ch,
        )
        m.load_state_dict(sd)
        models.append(m)

    est = TwoPassReliabilityEstimator()
    est.load_state_dict(bundle["reliability_state_dict"])
    cal = bundle["calibration"]
    drift_thresh = cal.get("drift_prob_threshold")
    inferencer = SenseFusionInferencer(
        ensemble_models=models,
        reliability_estimator=est,
        temperature=float(cal["temperature"]),
        conformal_q=cal["conformal_q"],
        abstain_entropy_threshold=float(cal["abstain_entropy_threshold"]),
        drift_prob_threshold=float(drift_thresh) if drift_thresh is not None else None,
    )

    if (DEFAULT_PROCESSED_DIR / "test_streams.npz").exists():
        _, meta = load_cached_split("test", DEFAULT_PROCESSED_DIR)
        test_segs = load_continuous_segments("test", DEFAULT_PROCESSED_DIR)
        return inferencer, test_segs, meta["activity_names"]

    raw_has_mhealth = DEFAULT_RAW_DIR.exists() and any(DEFAULT_RAW_DIR.rglob("mHealth_subject1.log"))
    if raw_has_mhealth:
        prepare_and_cache_dataset(DEFAULT_RAW_DIR, DEFAULT_PROCESSED_DIR)
        _, meta = load_cached_split("test", DEFAULT_PROCESSED_DIR)
        test_segs = load_continuous_segments("test", DEFAULT_PROCESSED_DIR)
        return inferencer, test_segs, meta["activity_names"]

    if DEMO_REPLAY_PATH.exists():
        with np.load(DEMO_REPLAY_PATH, allow_pickle=False) as z:
            seg = {
                "subject_id": int(z["subject_id"]),
                "activity_id": z["activity_id"].astype(np.int32),
                "timestamp": z["timestamp"].astype(np.float64),
                **{m: z[m].astype(np.float32) for m in MODALITIES},
            }
            act_names = [str(x) for x in z["activity_names"].tolist()]
        return inferencer, [seg], act_names

    raise FileNotFoundError(
        "Neither local MHEALTH test cache (data/processed/test_streams.npz), raw MHEALTH logs "
        f"(data/raw/), nor bundled demo replay ({DEMO_REPLAY_PATH}) was found. "
        "Run scripts/download_data.py to download UCI MHEALTH."
    )


def _build_replay_windows_for_subject(
    segments: list[dict[str, Any]],
    subject_id: int,
    stride: int,
) -> tuple[dict[str, np.ndarray], list[tuple[int, int, int]], np.ndarray]:
    """Concatenate subject's continuous segments and index valid replay windows."""
    subj_segs = [s for s in segments if int(s["subject_id"]) == subject_id]
    # Use longest clean segment or concatenate with index map
    best_seg = max(subj_segs, key=lambda s: len(s["activity_id"]))
    N = len(best_seg["activity_id"])
    acts = best_seg["activity_id"]
    valid_set = set(ACTIVITY_IDS)
    windows: list[tuple[int, int, int]] = []
    for ws in range(0, N - WINDOW_SAMPLES + 1, stride):
        we = ws + WINDOW_SAMPLES
        wa = acts[ws:we]
        if np.any(wa == 0):
            continue
        vals, cnts = np.unique(wa, return_counts=True)
        bi = int(np.argmax(cnts))
        dom = int(vals[bi])
        if dom in valid_set and (cnts[bi] / WINDOW_SAMPLES) >= MIN_WINDOW_PURITY:
            windows.append((ws, we, ACTIVITY_IDS.index(dom)))
    streams = {m: best_seg[m].astype(np.float32) for m in MODALITIES}
    return streams, windows, best_seg["timestamp"]


def _plot_modality_signal(
    mod: str,
    signal: np.ndarray,
    std_band: np.ndarray,
    prov: Provenance,
    state: ModalityState,
    reliability: float,
) -> go.Figure:
    """Plot modality trajectory with distinct style for observed / degraded / inferred."""
    t_axis = np.arange(signal.shape[0]) * 0.02
    y_vals = signal[:, 0]  # Primary channel (acc_x for IMU, ECG lead 1 for HR)

    fig = go.Figure()
    if prov == Provenance.OBSERVED:
        fig.add_trace(
            go.Scatter(
                x=t_axis,
                y=y_vals,
                mode="lines",
                name="Observed",
                line=dict(color="#10b981", width=2.4, dash="solid"),
            )
        )
    elif prov == Provenance.DEGRADED:
        fig.add_trace(
            go.Scatter(
                x=t_axis,
                y=y_vals,
                mode="lines",
                name="Degraded (down-weighted)",
                line=dict(color="#f59e0b", width=2.2, dash="dot"),
            )
        )
    else:  # INFERRED
        upper = y_vals + std_band[:, 0]
        lower = y_vals - std_band[:, 0]
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([t_axis, t_axis[::-1]]),
                y=np.concatenate([upper, lower[::-1]]),
                fill="toself",
                fillcolor="rgba(239, 68, 68, 0.18)",
                line=dict(color="rgba(255,255,255,0)"),
                name="90% Conformal Band",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=t_axis,
                y=y_vals,
                mode="lines",
                name="Inferred (AI reconstructed)",
                line=dict(color="#ef4444", width=2.4, dash="dash"),
            )
        )

    label_title = MODALITY_LABELS.get(mod, mod)
    fig.update_layout(
        title=f"{label_title}<br><sup>{state.value} ({prov.value}) | r={reliability:.2f}</sup>",
        height=245,
        margin=dict(l=20, r=15, t=48, b=25),
        xaxis_title="Window time (s)",
        yaxis_title="Norm Ch 0 (acc_x / ECG1)",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def main() -> None:
    st.set_page_config(page_title="SenseFusion (MHEALTH) — Missing-Sensor Intelligence", layout="wide")
    st.title("SenseFusion: Missing-Sensor Intelligence & Uncertainty Replay")
    st.caption("Dataset: UCI MHEALTH (50 Hz) • Modalities: HAND (Wrist 9ch), CHEST (Acc 3ch), ANKLE (Ankle 9ch), HR/ECG (Lead 1 + Age 2ch) • Simulated Faults")

    try:
        inferencer, test_segs, act_names = load_inferencer_and_data()
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    avail_subjects = sorted({int(s["subject_id"]) for s in test_segs})

    # Sidebar Controls
    with st.sidebar:
        st.header("Replay Controls")
        selected_subj = st.selectbox("Test Subject", avail_subjects, index=0)
        stride = st.slider("Replay Stride (samples @ 50 Hz)", min_value=25, max_value=50, value=REPLAY_STRIDE, step=5)
        speed_s = st.slider("Step Interval (s)", min_value=0.1, max_value=1.5, value=0.4, step=0.1)

        if "step_cursor" not in st.session_state or st.session_state.get("loaded_subj") != (selected_subj, stride):
            streams, win_idx, ts = _build_replay_windows_for_subject(test_segs, selected_subj, stride)
            st.session_state.streams = streams
            st.session_state.win_idx = win_idx
            st.session_state.ts = ts
            st.session_state.loaded_subj = (selected_subj, stride)
            st.session_state.step_cursor = 0
            st.session_state.playing = False
            st.session_state.scripted_mode = False
            st.session_state.active_faults = {m: FailureType.HEALTHY for m in MODALITIES}
            st.session_state.event_log = []
            st.session_state.last_result = None
            inferencer.reset()

        c1, c2, c3 = st.columns(3)
        if c1.button("Play" if not st.session_state.playing else "Pause"):
            st.session_state.playing = not st.session_state.playing
        if c2.button("Step +1"):
            st.session_state.playing = False
            st.session_state.step_cursor = min(len(st.session_state.win_idx) - 1, st.session_state.step_cursor + 1)
        if c3.button("Reset"):
            st.session_state.playing = False
            st.session_state.scripted_mode = False
            st.session_state.step_cursor = 0
            st.session_state.active_faults = {m: FailureType.HEALTHY for m in MODALITIES}
            st.session_state.event_log = []
            st.session_state.last_result = None
            inferencer.reset()

        st.divider()
        if st.button("Run Scripted Scenario", type="primary"):
            st.session_state.scripted_mode = True
            st.session_state.step_cursor = 0
            st.session_state.playing = True
            st.session_state.event_log = []
            inferencer.reset()

        st.divider()
        st.header("Failure Injection Panel")
        fault_options = {
            "Healthy (Restore)": FailureType.HEALTHY,
            "Kill (Dropout)": FailureType.DROPOUT,
            "Add Noise": FailureType.NOISE,
            "Freeze (Stuck)": FailureType.STUCK,
            "Inject Drift": FailureType.DRIFT,
        }
        for mod in MODALITIES:
            st.subheader(MODALITY_LABELS[mod])
            cols = st.columns(5)
            for idx_b, (label, ftype) in enumerate(fault_options.items()):
                short = label.split(" ")[0]
                if cols[idx_b].button(short, key=f"btn_{mod}_{short}"):
                    st.session_state.scripted_mode = False
                    st.session_state.active_faults[mod] = ftype

    # Scripted timeline override:
    # healthy -> kill HAND -> degrade CHEST (noise) -> abstain (kill ANKLE too briefly) -> restore -> recalibrate
    cur_step = st.session_state.step_cursor
    if st.session_state.scripted_mode:
        if cur_step < 4:
            st.session_state.active_faults = {m: FailureType.HEALTHY for m in MODALITIES}
        elif cur_step < 9:
            st.session_state.active_faults = {"HAND": FailureType.DROPOUT, "CHEST": FailureType.HEALTHY, "ANKLE": FailureType.HEALTHY, "HR": FailureType.HEALTHY}
        elif cur_step < 14:
            st.session_state.active_faults = {"HAND": FailureType.DROPOUT, "CHEST": FailureType.NOISE, "ANKLE": FailureType.HEALTHY, "HR": FailureType.HEALTHY}
        elif cur_step < 18:
            st.session_state.active_faults = {"HAND": FailureType.DROPOUT, "CHEST": FailureType.NOISE, "ANKLE": FailureType.DROPOUT, "HR": FailureType.HEALTHY}
        else:
            st.session_state.active_faults = {m: FailureType.HEALTHY for m in MODALITIES}

    win_idx_list = st.session_state.win_idx
    if not win_idx_list:
        st.warning("No valid windows found for selected subject.")
        st.stop()

    ws, we, true_cls = win_idx_list[cur_step]
    true_name = act_names[true_cls]

    # Inject active failures strictly on continuous stream slice before extracting window
    obs_win: dict[str, np.ndarray] = {}
    for mod in MODALITIES:
        ftype = st.session_state.active_faults[mod]
        # Operate on continuous stream up to window end (causal!)
        stream_prefix = st.session_state.streams[mod][:we]
        if ftype == FailureType.HEALTHY:
            obs_win[mod] = stream_prefix[ws:we]
        else:
            res_inj = inject_failure_stream(
                stream_prefix,
                modality=mod,
                failure_type=ftype,
                onset=max(0, ws),
                duration=we - max(0, ws),
                snr_db=-2.0 if ftype == FailureType.NOISE else 10.0,
                bias_rate=0.06,
                scale_rate=0.008,
            )
            obs_win[mod] = res_inj.stream[ws:we]

    step_res = inferencer.step(obs_win)
    st.session_state.last_result = step_res
    for ev in step_res.events:
        st.session_state.event_log.append(ev)

    # --- MAIN STATUS PANEL ---
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Window Step", f"{cur_step + 1} / {len(win_idx_list)}")
    if step_res.abstained:
        m2.error(f"ABSTAIN: {step_res.abstention_message}")
    else:
        m2.metric("Predicted Activity", step_res.pred_label)
    m3.metric("Effective Confidence", f"{step_res.effective_confidence:.2%}", delta=f"Raw {step_res.raw_confidence:.2%}")
    m4.metric("Ground-Truth Activity", true_name)

    if step_res.relies_on_inferred:
        st.warning(
            f"Prediction relies on AI-inferred modalities: **{', '.join(step_res.inferred_modalities)}**. "
            "Confidence has been visibly discounted; inferred signals are NOT stored as observed."
        )
    if step_res.flagged_modalities:
        st.error(f"Recalibration Drift/Inconsistency Flagged: {', '.join(step_res.flagged_modalities)} (kept down-weighted)")

    # --- PER-MODALITY BADGES & LIVE PLOTS ---
    cols_top = st.columns(2)
    cols_bot = st.columns(2)
    grid = [cols_top[0], cols_top[1], cols_bot[0], cols_bot[1]]
    for idx_m, mod in enumerate(MODALITIES):
        st_m = step_res.modality_states[mod]
        pr_m = step_res.modality_provenance[mod]
        rel_m = step_res.modality_reliability[mod]
        with grid[idx_m]:
            st.markdown(
                f"**{MODALITY_LABELS[mod]}**  \n"
                f"State: `{st_m.value}` | Provenance: `{pr_m.value.upper()}` | "
                f"Reliability: `{rel_m:.2f}` | Fault: `{step_res.predicted_fault_types[mod].name}`"
            )
            fig = _plot_modality_signal(
                mod,
                step_res.output_signals[mod],
                step_res.output_std[mod],
                pr_m,
                st_m,
                rel_m,
            )
            st.plotly_chart(fig, key=f"chart_{mod}", width="stretch")

    # --- EVENT LOG ---
    st.subheader("State Transition & Recalibration Event Log")
    if st.session_state.event_log:
        st.dataframe(st.session_state.event_log[-15:][::-1], width="stretch")
    else:
        st.caption("No state transitions yet — all modalities operating normally.")

    if st.session_state.playing:
        scripted_done = bool(st.session_state.scripted_mode and cur_step >= 25)
        if not scripted_done and (cur_step + 1) < len(win_idx_list):
            time.sleep(speed_s)
            st.session_state.step_cursor += 1
            st.rerun()
        else:
            st.session_state.playing = False


if __name__ == "__main__":
    main()
