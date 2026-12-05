"""Continuous-stream sensor failure injector for SenseFusion.

Design rule:
    Failure injection ALWAYS operates on continuous normalized 50 Hz streams
    BEFORE windowing — identically in training, evaluation, and dashboard
    replay. It returns per-sample fault labels/severities alongside structured
    FailureEvent records (modality, type, onset, duration, severity).

Defines disjoint TRAIN_SEVERITY_RANGES and UNSEEN_EVAL_SEVERITIES so the
reliability scorer and conformal intervals are evaluated out-of-distribution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Literal, Sequence

import numpy as np

MODALITIES: tuple[str, ...] = ("HAND", "CHEST", "ANKLE", "HR")
DT_50HZ: float = 0.02  # 20 ms per sample at 50 Hz


class FailureType(IntEnum):
    HEALTHY = 0
    DROPOUT = 1
    NOISE = 2
    STUCK = 3
    DRIFT = 4
    DELAY = 5


FAILURE_NAMES: dict[FailureType, str] = {
    FailureType.HEALTHY: "healthy",
    FailureType.DROPOUT: "dropout",
    FailureType.NOISE: "noise",
    FailureType.STUCK: "stuck",
    FailureType.DRIFT: "drift",
    FailureType.DELAY: "delay",
}


# Training severity ranges (used when corrupting continuous streams for training)
TRAIN_SEVERITY_RANGES: dict[FailureType, dict[str, tuple[float, float]]] = {
    FailureType.DROPOUT: {
        "duration_samples": (50.0, 250.0),  # 1.0 s to 5.0 s at 50 Hz
    },
    FailureType.NOISE: {
        "snr_db": (3.0, 15.0),
        "spike_prob": (0.01, 0.05),
        "spike_scale": (2.5, 5.0),
        "duration_samples": (75.0, 250.0),
    },
    FailureType.STUCK: {
        "duration_samples": (50.0, 250.0),
    },
    FailureType.DRIFT: {
        "bias_rate": (0.012, 0.040),   # z-score units per 50 Hz sample
        "scale_rate": (0.001, 0.006),
        "duration_samples": (100.0, 300.0),
    },
    FailureType.DELAY: {
        "delay_samples": (5.0, 20.0),  # 0.1 s to 0.4 s
        "packet_hold": (2.0, 6.0),
        "duration_samples": (75.0, 250.0),
    },
}

# Held-out / unseen severities for honest OOD evaluation (outside train ranges)
UNSEEN_EVAL_SEVERITIES: dict[FailureType, dict[str, dict[str, Any]]] = {
    FailureType.DROPOUT: {
        "short_outage": {"duration": 25, "mode": "zero"},
        "long_outage": {"duration": 400, "mode": "zero"},
    },
    FailureType.NOISE: {
        "severe_unseen": {"snr_db": -2.0, "spike_prob": 0.10, "spike_scale": 7.0, "duration": 300},
        "subtle_unseen": {"snr_db": 18.0, "spike_prob": 0.005, "spike_scale": 2.0, "duration": 60},
    },
    FailureType.STUCK: {
        "short_stuck": {"duration": 30},
        "long_stuck": {"duration": 400},
    },
    FailureType.DRIFT: {
        "rapid_unseen": {"bias_rate": 0.070, "scale_rate": 0.010, "duration": 300},
        "slow_unseen": {"bias_rate": 0.006, "scale_rate": 0.0005, "duration": 150},
    },
    FailureType.DELAY: {
        "heavy_unseen": {"delay_samples": 35, "packet_hold": 10, "duration": 300},
        "mild_unseen": {"delay_samples": 3, "packet_hold": 2, "duration": 60},
    },
}


@dataclass(frozen=True)
class FailureEvent:
    """Ground-truth record of a single injected failure on a continuous stream."""

    modality: str
    failure_type: FailureType
    onset: int
    duration: int
    severity: float
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def end(self) -> int:
        return self.onset + self.duration


@dataclass
class StreamInjectionResult:
    """Output of continuous-stream failure injection for one modality."""

    stream: np.ndarray
    sample_fault_type: np.ndarray
    sample_severity: np.ndarray
    events: list[FailureEvent]


def _resolve_span(stream_len: int, onset: int | None, duration: int | None) -> tuple[int, int]:
    """Clamp onset and duration within [0, stream_len]."""
    start = 0 if onset is None else max(0, min(int(onset), stream_len - 1))
    dur = (stream_len - start) if duration is None else max(1, min(int(duration), stream_len - start))
    return start, dur


def inject_failure_stream(
    stream: np.ndarray,
    modality: str,
    failure_type: FailureType,
    severity: float = 1.0,
    onset: int | None = None,
    duration: int | None = None,
    rng: np.random.Generator | None = None,
    dt: float = DT_50HZ,
    existing_types: np.ndarray | None = None,
    existing_severities: np.ndarray | None = None,
    **kwargs: Any,
) -> StreamInjectionResult:
    """Inject a failure onto a continuous (N, C) normalized stream before windowing.

    For HR (N, 2), column 0 is normalized BPM and column 1 is continuous age
    (seconds since last real update). During DROPOUT, STUCK, and DELAY, no fresh
    HR packet arrives, so age increases causally rather than falsely resetting.
    """
    if modality not in MODALITIES:
        raise ValueError(f"Unknown modality '{modality}'. Expected one of {MODALITIES}.")
    if stream.ndim != 2:
        raise ValueError(f"Expected 2D stream (N, C), got shape {stream.shape}.")

    rng = rng if rng is not None else np.random.default_rng(0)
    out = stream.astype(np.float32, copy=True)
    N, C = out.shape

    sample_types = (
        existing_types.copy()
        if existing_types is not None
        else np.zeros(N, dtype=np.int64)
    )
    sample_sevs = (
        existing_severities.copy()
        if existing_severities is not None
        else np.zeros(N, dtype=np.float32)
    )

    if failure_type == FailureType.HEALTHY or N == 0:
        ev = FailureEvent(
            modality=modality,
            failure_type=FailureType.HEALTHY,
            onset=0,
            duration=0,
            severity=0.0,
            params={},
        )
        return StreamInjectionResult(out, sample_types, sample_sevs, [ev])

    start, dur = _resolve_span(N, onset, duration)
    end = start + dur
    is_hr = modality == "HR" and C == 2
    sig_cols = slice(0, 1) if is_hr else slice(0, C)
    params: dict[str, Any] = {}

    if failure_type == FailureType.DROPOUT:
        mode: Literal["zero", "nan"] = kwargs.get("mode", "zero")
        fill_val = np.nan if mode == "nan" else 0.0
        out[start:end, sig_cols] = fill_val
        if is_hr:
            base_age = float(out[start - 1, 1]) if start > 0 else float(out[0, 1])
            out[start:end, 1] = np.minimum(
                30.0, base_age + (np.arange(1, dur + 1, dtype=np.float32) * dt)
            )
        params = {"mode": mode}

    elif failure_type == FailureType.NOISE:
        snr_db = float(kwargs.get("snr_db", max(-5.0, 15.0 - 10.0 * severity)))
        spike_prob = float(kwargs.get("spike_prob", min(0.25, 0.02 * severity)))
        spike_scale = float(kwargs.get("spike_scale", 3.0 * max(0.5, severity)))

        seg = out[start:end, sig_cols]
        sig_power = np.maximum(np.mean(seg ** 2, axis=0, keepdims=True), 0.1)
        snr_linear = 10.0 ** (snr_db / 10.0)
        noise_std = np.sqrt(sig_power / snr_linear)

        gauss = rng.normal(0.0, 1.0, size=seg.shape).astype(np.float32) * noise_std
        spikes_mask = rng.random(size=seg.shape) < spike_prob
        spike_signs = rng.choice([-1.0, 1.0], size=seg.shape).astype(np.float32)
        spikes = (
            spikes_mask.astype(np.float32)
            * spike_signs
            * spike_scale
            * np.maximum(np.sqrt(sig_power), 0.5)
        )
        out[start:end, sig_cols] = seg + gauss + spikes
        params = {"snr_db": snr_db, "spike_prob": spike_prob, "spike_scale": spike_scale}

    elif failure_type == FailureType.STUCK:
        anchor_idx = start - 1 if start > 0 else 0
        frozen_val = out[anchor_idx : anchor_idx + 1, sig_cols].copy()
        out[start:end, sig_cols] = frozen_val
        if is_hr:
            base_age = float(out[anchor_idx, 1])
            out[start:end, 1] = np.minimum(
                30.0, base_age + (np.arange(1, dur + 1, dtype=np.float32) * dt)
            )
        params = {"anchor_idx": anchor_idx}

    elif failure_type == FailureType.DRIFT:
        bias_rate = float(kwargs.get("bias_rate", 0.025 * severity))
        scale_rate = float(kwargs.get("scale_rate", 0.004 * severity))
        initial_offset = float(kwargs.get("initial_offset", 0.0))
        direction = float(kwargs.get("direction", rng.choice([-1.0, 1.0])))

        t_rel = np.arange(dur, dtype=np.float32)[:, None]
        bias = direction * (initial_offset + bias_rate * t_rel)
        scale = 1.0 + direction * scale_rate * t_rel
        out[start:end, sig_cols] = out[start:end, sig_cols] * scale + bias
        params = {
            "bias_rate": bias_rate,
            "scale_rate": scale_rate,
            "initial_offset": initial_offset,
            "direction": direction,
        }

    elif failure_type == FailureType.DELAY:
        delay_samples = int(kwargs.get("delay_samples", max(1, round(10 * severity))))
        packet_hold = int(kwargs.get("packet_hold", max(1, round(3 * severity))))

        src_snapshot = out[:, sig_cols].copy()
        src_age = out[:, 1].copy() if is_hr else None
        for t in range(start, end):
            step_t = start + ((t - start) // packet_hold) * packet_hold
            src_idx = max(0, step_t - delay_samples)
            out[t, sig_cols] = src_snapshot[src_idx]
            if is_hr and src_age is not None:
                extra_delay_s = float(t - src_idx) * dt
                out[t, 1] = min(30.0, float(src_age[src_idx]) + extra_delay_s)
        params = {"delay_samples": delay_samples, "packet_hold": packet_hold}

    else:
        raise ValueError(f"Unsupported failure_type: {failure_type}")

    sample_types[start:end] = int(failure_type)
    sample_sevs[start:end] = float(severity)
    event = FailureEvent(
        modality=modality,
        failure_type=failure_type,
        onset=start,
        duration=dur,
        severity=float(severity),
        params=params,
    )
    return StreamInjectionResult(out, sample_types, sample_sevs, [event])


def inject_failure_schedule(
    stream: np.ndarray,
    modality: str,
    schedule: Sequence[tuple[FailureType, int, int, float, dict[str, Any]]],
    rng: np.random.Generator | None = None,
    dt: float = DT_50HZ,
) -> StreamInjectionResult:
    """Apply a sequence of (failure_type, onset, duration, severity, kwargs) onto a continuous stream."""
    rng = rng if rng is not None else np.random.default_rng(0)
    N = stream.shape[0]
    cur = stream.astype(np.float32, copy=True)
    types = np.zeros(N, dtype=np.int64)
    sevs = np.zeros(N, dtype=np.float32)
    events: list[FailureEvent] = []

    for ftype, onset, duration, severity, fkwargs in schedule:
        res = inject_failure_stream(
            cur,
            modality=modality,
            failure_type=ftype,
            severity=severity,
            onset=onset,
            duration=duration,
            rng=rng,
            dt=dt,
            existing_types=types,
            existing_severities=sevs,
            **fkwargs,
        )
        cur = res.stream
        types = res.sample_fault_type
        sevs = res.sample_severity
        events.extend(res.events)

    return StreamInjectionResult(cur, types, sevs, events)


def sample_train_stream_failures(
    streams: dict[str, np.ndarray],
    rng: np.random.Generator,
    fault_coverage_prob: float = 0.55,
    dropout_prob: float = 0.30,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], list[FailureEvent]]:
    """Inject random non-overlapping failures across continuous 50 Hz streams before windowing.

    Guarantees that at every sample timestamp t, at least 1 modality remains HEALTHY.
    """
    N = next(iter(streams.values())).shape[0]
    corrupted = {m: streams[m].astype(np.float32, copy=True) for m in MODALITIES}
    sample_types = {m: np.zeros(N, dtype=np.int64) for m in MODALITIES}
    sample_sevs = {m: np.zeros(N, dtype=np.float32) for m in MODALITIES}
    all_events: list[FailureEvent] = []

    if N < 60:
        return corrupted, sample_types, sample_sevs, all_events

    # Walk along the continuous stream inserting occasional single- or dual-modality faults
    cursor = int(rng.integers(25, 100))
    while cursor < N - 30:
        if rng.random() > fault_coverage_prob:
            cursor += int(rng.integers(50, 150))
            continue

        n_mods = int(rng.integers(1, 3))  # 1 or 2 modalities at once (at least 2 remain healthy)
        chosen_mods = rng.choice(MODALITIES, size=n_mods, replace=False)

        max_step = 0
        for mod in chosen_mods:
            if rng.random() < dropout_prob:
                ftype = FailureType.DROPOUT
            else:
                ftype = FailureType(
                    int(
                        rng.choice(
                            [FailureType.NOISE, FailureType.STUCK, FailureType.DRIFT, FailureType.DELAY]
                        )
                    )
                )

            ranges = TRAIN_SEVERITY_RANGES[ftype]
            dur_lo, dur_hi = ranges["duration_samples"]
            dur = min(N - cursor, int(rng.integers(int(dur_lo), int(dur_hi) + 1)))
            if dur < 20:
                continue

            fkwargs: dict[str, Any] = {}
            if ftype == FailureType.NOISE:
                fkwargs["snr_db"] = float(rng.uniform(*ranges["snr_db"]))
                fkwargs["spike_prob"] = float(rng.uniform(*ranges["spike_prob"]))
                fkwargs["spike_scale"] = float(rng.uniform(*ranges["spike_scale"]))
                severity = (15.0 - fkwargs["snr_db"]) / 10.0 + 0.5
            elif ftype == FailureType.DRIFT:
                fkwargs["bias_rate"] = float(rng.uniform(*ranges["bias_rate"]))
                fkwargs["scale_rate"] = float(rng.uniform(*ranges["scale_rate"]))
                severity = fkwargs["bias_rate"] / 0.025
            elif ftype == FailureType.DELAY:
                fkwargs["delay_samples"] = int(
                    rng.integers(int(ranges["delay_samples"][0]), int(ranges["delay_samples"][1]) + 1)
                )
                fkwargs["packet_hold"] = int(
                    rng.integers(int(ranges["packet_hold"][0]), int(ranges["packet_hold"][1]) + 1)
                )
                severity = fkwargs["delay_samples"] / 10.0
            else:
                severity = float(dur) / 100.0

            res = inject_failure_stream(
                corrupted[mod],
                modality=mod,
                failure_type=ftype,
                severity=severity,
                onset=cursor,
                duration=dur,
                rng=rng,
                existing_types=sample_types[mod],
                existing_severities=sample_sevs[mod],
                **fkwargs,
            )
            corrupted[mod] = res.stream
            sample_types[mod] = res.sample_fault_type
            sample_sevs[mod] = res.sample_severity
            all_events.extend(res.events)
            max_step = max(max_step, dur)

        cursor += max(50, max_step + int(rng.integers(30, 120)))

    return corrupted, sample_types, sample_sevs, all_events


def inject_failure_window(
    window: np.ndarray,
    modality: str,
    failure_type: FailureType,
    severity: float = 1.0,
    onset: int | None = None,
    duration: int | None = None,
    rng: np.random.Generator | None = None,
    **kwargs: Any,
) -> tuple[np.ndarray, FailureEvent]:
    """Convenience wrapper applying inject_failure_stream to a single (T, C) slice."""
    res = inject_failure_stream(
        stream=window,
        modality=modality,
        failure_type=failure_type,
        severity=severity,
        onset=onset,
        duration=duration,
        rng=rng,
        **kwargs,
    )
    return res.stream, res.events[0]


def summarize_window_fault_labels(
    sample_fault_type: np.ndarray,
    min_fault_fraction: float = 0.15,
) -> tuple[int, float]:
    """Summarize per-sample fault labels (T,) into (window_fault_class, fault_fraction)."""
    nonzero = sample_fault_type[sample_fault_type != int(FailureType.HEALTHY)]
    frac = float(len(nonzero) / max(len(sample_fault_type), 1))
    if frac < min_fault_fraction or len(nonzero) == 0:
        return int(FailureType.HEALTHY), frac
    vals, counts = np.unique(nonzero, return_counts=True)
    return int(vals[np.argmax(counts)]), frac
