"""Unit tests verifying continuous-stream failure injection and HR age semantics."""

from __future__ import annotations

import numpy as np

from src.failures import (
    DT_50HZ,
    MODALITIES,
    FailureType,
    inject_failure_schedule,
    inject_failure_stream,
    inject_failure_window,
    summarize_window_fault_labels,
)


def _sample_imu(T: int = 200, C: int = 9) -> np.ndarray:
    t = np.linspace(0.0, 8.0 * np.pi, T, dtype=np.float32)[:, None]
    cols = np.arange(1, C + 1, dtype=np.float32)[None, :]
    return np.sin(t * 0.5 * cols) + 0.2 * cols


def _sample_hr(T: int = 200) -> np.ndarray:
    bpm = np.linspace(-1.0, 1.0, T, dtype=np.float32)
    # Simulated ~9 Hz update cadence (reset age to 0 every 5-6 samples at 50 Hz)
    age = np.array([(i % 5) * DT_50HZ for i in range(T)], dtype=np.float32)
    return np.column_stack([bpm, age])


def test_dropout_zero_exact_span_and_per_sample_metadata() -> None:
    x = _sample_imu(200, 9)
    res = inject_failure_stream(x, "HAND", FailureType.DROPOUT, severity=1.0, onset=40, duration=60, mode="zero")
    ev = res.events[0]
    assert ev.modality == "HAND"
    assert ev.failure_type == FailureType.DROPOUT
    assert ev.onset == 40 and ev.duration == 60 and ev.severity == 1.0
    assert np.allclose(res.stream[:40], x[:40])
    assert np.all(res.stream[40:100] == 0.0)
    assert np.allclose(res.stream[100:], x[100:])
    assert np.all(res.sample_fault_type[40:100] == int(FailureType.DROPOUT))
    assert np.all(res.sample_fault_type[:40] == int(FailureType.HEALTHY))
    assert np.all(res.sample_fault_type[100:] == int(FailureType.HEALTHY))


def test_hr_dropout_and_stuck_advance_continuous_age() -> None:
    hr = _sample_hr(200)
    res = inject_failure_stream(hr, "HR", FailureType.DROPOUT, onset=50, duration=50)
    assert np.all(res.stream[50:100, 0] == 0.0)
    # Age must increase monotonically during outage instead of resetting to 0
    ages = res.stream[50:100, 1]
    assert np.all(np.diff(ages) > 0.0)
    assert ages[-1] > 0.9

    res_stuck = inject_failure_stream(hr, "HR", FailureType.STUCK, onset=50, duration=50)
    assert np.allclose(res_stuck.stream[50:100, 0], hr[49, 0])
    assert np.all(np.diff(res_stuck.stream[50:100, 1]) > 0.0)


def test_stuck_freezes_at_last_valid_sample() -> None:
    x = _sample_imu(100, 9)
    corr, ev = inject_failure_window(x, "CHEST", FailureType.STUCK, onset=25, duration=50)
    assert ev.failure_type == FailureType.STUCK
    expected = x[24:25]
    for t in range(25, 75):
        assert np.allclose(corr[t], expected[0])
    assert np.allclose(corr[:25], x[:25])
    assert np.allclose(corr[75:], x[75:])


def test_noise_snr_increases_error_only_in_span() -> None:
    x = _sample_imu(100, 9)
    rng = np.random.default_rng(123)
    corr, ev = inject_failure_window(
        x, "ANKLE", FailureType.NOISE, onset=30, duration=40, snr_db=0.0, spike_prob=0.0, rng=rng
    )
    assert ev.failure_type == FailureType.NOISE
    assert np.allclose(corr[:30], x[:30])
    assert np.allclose(corr[70:], x[70:])
    assert np.std(corr[30:70] - x[30:70]) > 0.5


def test_drift_grows_monotonically_in_abs_bias() -> None:
    x = np.zeros((100, 9), dtype=np.float32)
    corr, ev = inject_failure_window(
        x,
        "HAND",
        FailureType.DRIFT,
        onset=10,
        duration=80,
        bias_rate=0.05,
        scale_rate=0.0,
        direction=1.0,
    )
    assert ev.failure_type == FailureType.DRIFT
    assert np.allclose(corr[:10], 0.0)
    assert np.allclose(corr[10:90, 0], np.arange(80, dtype=np.float32) * 0.05)


def test_delay_is_strictly_causal() -> None:
    x = np.repeat(np.arange(100, dtype=np.float32)[:, None], 9, axis=1)
    corr, ev = inject_failure_window(
        x, "CHEST", FailureType.DELAY, onset=20, duration=60, delay_samples=10, packet_hold=5
    )
    assert ev.failure_type == FailureType.DELAY
    assert np.all(corr[20:80] <= x[20:80] - 10.0)
    assert np.allclose(corr[20:25], x[10:15][:1])


def test_stream_schedule_and_window_fault_summary() -> None:
    x = _sample_imu(250, 9)
    res = inject_failure_schedule(
        x,
        modality="HAND",
        schedule=[
            (FailureType.DROPOUT, 20, 40, 1.0, {"mode": "zero"}),
            (FailureType.STUCK, 120, 80, 1.0, {}),
        ],
    )
    assert len(res.events) == 2
    assert np.all(res.sample_fault_type[20:60] == int(FailureType.DROPOUT))
    assert np.all(res.sample_fault_type[120:200] == int(FailureType.STUCK))

    f_cls, f_frac = summarize_window_fault_labels(res.sample_fault_type[100:200])
    assert f_cls == int(FailureType.STUCK)
    assert np.isclose(f_frac, 0.80)
