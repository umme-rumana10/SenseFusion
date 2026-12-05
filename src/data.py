"""MHEALTH data loading, causal continuous segmentation, windowing, normalization, and datasets.

Switched from PAMAP2 to UCI MHEALTH (isolated cleanly inside data.py):
- 10 subjects (IDs 1-10), 12 physical activities (1-12; 0=null/transient excluded).
- Native 50 Hz sampling (no decimation needed):
    - HAND  (right wrist): 9 channels (acc3 + gyro3 + mag3)
    - CHEST (chest IMU):   3 channels (acc3)
    - ANKLE (left ankle):  9 channels (acc3 + gyro3 + mag3)
    - HR    (ECG lead 1):  2 channels (ecg_lead1_norm, continuous age_sec)
- Splits by subject: Train [1,2,3,4,5,6] / Val [7,8] / Test [9,10].
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import torch
from scipy.signal import butter, sosfilt
from torch.utils.data import Dataset

from src.failures import (
    MODALITIES,
    FailureType,
    sample_train_stream_failures,
    summarize_window_fault_labels,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

MHEALTH_URLS: list[str] = [
    "https://archive.ics.uci.edu/static/public/319/mhealth+dataset.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00319/MHEALTHDATASET.zip",
]

# Subject-wise split (10 MHEALTH subjects; never mix subjects across splits)
SPLIT_SUBJECTS: dict[str, list[int]] = {
    "train": [1, 2, 3, 4, 5, 6],
    "val": [7, 8],
    "test": [9, 10],
}
ALL_SUBJECTS: list[int] = sorted(sid for sids in SPLIT_SUBJECTS.values() for sid in sids)

# 12 MHEALTH activities (0=null/transient excluded)
PROTOCOL_ACTIVITY_MAP: dict[int, str] = {
    1: "standing still",
    2: "sitting and relaxing",
    3: "lying down",
    4: "walking",
    5: "climbing stairs",
    6: "waist bends forward",
    7: "frontal elevation of arms",
    8: "knees bending",
    9: "cycling",
    10: "jogging",
    11: "running",
    12: "jump front & back",
}

ACTIVITY_IDS: list[int] = sorted(PROTOCOL_ACTIVITY_MAP.keys())
ACTIVITY_TO_IDX: dict[int, int] = {aid: idx for idx, aid in enumerate(ACTIVITY_IDS)}
IDX_TO_ACTIVITY_NAME: dict[int, str] = {
    idx: PROTOCOL_ACTIVITY_MAP[aid] for idx, aid in enumerate(ACTIVITY_IDS)
}

# Column layout after load_raw_subject prepends synthetic 50 Hz timestamp at col 0:
# col 0: timestamp (s, 50 Hz)
# cols 1..3: chest acc (3)
# cols 4..5: ECG lead 1, lead 2 (col 4 mapped to physiological HR/ECG channel)
# cols 6..14: ankle acc(3)+gyro(3)+mag(3) (9)
# cols 15..23: wrist/hand acc(3)+gyro(3)+mag(3) (9)
# col 24: activityID (0..12)
COL_TIMESTAMP = 0
COL_HR = 4
COL_ACTIVITY = 24

CHEST_COLS: list[int] = [1, 2, 3]
ANKLE_COLS: list[int] = list(range(6, 15))
HAND_COLS: list[int] = list(range(15, 24))
ALL_IMU_COLS: list[int] = HAND_COLS + CHEST_COLS + ANKLE_COLS

# Sampling and windowing constants (MHEALTH is native 50 Hz)
RAW_FS_HZ = 50.0
TARGET_FS_HZ = 50.0
DECIMATION_FACTOR = 1
WINDOW_SAMPLES = 100          # 2.0 s at 50 Hz
TRAIN_STRIDE = 50             # 50% overlap (1.0 s)
REPLAY_STRIDE = 25            # Smaller stride (25-50) for smooth dashboard replay
MIN_WINDOW_PURITY = 0.90      # Require >= 90% single activity and zero activityID==0
MAX_IMU_GAP_100HZ = 10        # 0.2 s max short gap at 50 Hz
MAX_TIME_JUMP_S = 0.05        # Break continuous segment ONLY at real discontinuity (> 50 ms)
ANTI_ALIAS_CUTOFF_HZ = 20.0
MAX_HR_AGE_S = 30.0
HR_STALE_THRESHOLD_S = 0.50


def _download_and_extract_mhealth(raw_dir: Path) -> Path:
    """Download and extract UCI MHEALTH (~25 MB) into data/raw/mhealth."""
    import subprocess

    mhealth_dir = raw_dir / "mhealth"
    mhealth_dir.mkdir(parents=True, exist_ok=True)
    zip_path = mhealth_dir / "mhealth.zip"
    if zip_path.exists() and not zipfile.is_zipfile(zip_path):
        zip_path.unlink(missing_ok=True)

    downloaded = zip_path.exists() and zipfile.is_zipfile(zip_path)
    if not downloaded:
        for url in MHEALTH_URLS:
            print(f"Downloading MHEALTH via curl from: {url}", flush=True)
            try:
                proc = subprocess.run(
                    ["curl.exe", "-fL", "--retry", "3", "--connect-timeout", "20", "--speed-time", "60", "--speed-limit", "1024", "--max-time", "900", "-o", str(zip_path), url],
                    check=False,
                )
                if proc.returncode == 0 and zip_path.exists() and zipfile.is_zipfile(zip_path):
                    downloaded = True
                    break
            except Exception as exc:
                print(f"  curl failed ({type(exc).__name__}): {exc}", flush=True)
            zip_path.unlink(missing_ok=True)

    if not downloaded:
        headers = {"User-Agent": "SenseFusion-MHEALTH-Downloader/1.0"}
        for url in MHEALTH_URLS:
            print(f"Downloading MHEALTH via requests from: {url}", flush=True)
            try:
                with requests.get(url, stream=True, timeout=(15, 60), headers=headers) as resp:
                    resp.raise_for_status()
                    with open(zip_path, "wb") as f:
                        for chunk in resp.iter_content(chunk_size=65536):
                            if chunk:
                                f.write(chunk)
                if zip_path.exists() and zipfile.is_zipfile(zip_path):
                    downloaded = True
                    break
            except Exception as exc:
                print(f"  Download attempt failed ({type(exc).__name__}): {exc}", flush=True)
                zip_path.unlink(missing_ok=True)

    if not downloaded:
        raise FileNotFoundError("Could not download MHEALTH from UCI.")

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(mhealth_dir)
    for inner_zip in list(mhealth_dir.rglob("*.zip")):
        if inner_zip.resolve() == zip_path.resolve():
            continue
        with zipfile.ZipFile(inner_zip, "r") as zf:
            zf.extractall(inner_zip.parent)
        inner_zip.unlink(missing_ok=True)

    for p in mhealth_dir.rglob("mHealth_subject1.log"):
        return p.parent
    raise FileNotFoundError(f"MHEALTH logs not found after extraction under {mhealth_dir}")


def find_dataset_root(raw_dir: Path = DEFAULT_RAW_DIR) -> Path:
    """Locate MHEALTH folder containing mHealth_subject1.log, downloading if absent."""
    for p in raw_dir.rglob("mHealth_subject1.log"):
        return p.parent
    return _download_and_extract_mhealth(raw_dir)


def load_raw_subject(subject_id: int, raw_dir: Path = DEFAULT_RAW_DIR) -> np.ndarray:
    """Load mHealth_subjectX.log and prepend 50 Hz timestamp column -> shape (N, 25)."""
    root = find_dataset_root(raw_dir)
    path = root / f"mHealth_subject{subject_id}.log"
    if not path.exists():
        raise FileNotFoundError(f"Missing MHEALTH subject file: {path}")
    df = pd.read_csv(path, sep=r"\s+", header=None, na_values=["NaN", "nan"])
    raw = df.to_numpy(dtype=np.float64)
    if raw.shape[1] != 24:
        raise ValueError(f"Expected 24 columns in {path}, got {raw.shape[1]}")
    ts = (np.arange(len(raw), dtype=np.float64) / RAW_FS_HZ)[:, None]
    return np.hstack([ts, raw])


def _causal_ffill_1d(arr: np.ndarray) -> np.ndarray:
    """Strictly causal forward-fill along axis 0; leading NaNs remain NaN."""
    out = arr.copy()
    mask = np.isnan(out)
    idx = np.where(~mask, np.arange(len(out)), 0)
    np.maximum.accumulate(idx, out=idx)
    valid_seen = np.maximum.accumulate(~mask)
    out = out[idx]
    out[~valid_seen] = np.nan
    return out


def _causal_ffill_2d(arr: np.ndarray) -> np.ndarray:
    """Apply causal forward-fill independently per column."""
    out = arr.copy()
    for c in range(out.shape[1]):
        out[:, c] = _causal_ffill_1d(out[:, c])
    return out


def _compute_causal_hr_stream(timestamps: np.ndarray, hr_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Compute causally forward-filled physiological signal and continuous age (seconds since update)."""
    n = len(timestamps)
    hr_ff = _causal_ffill_1d(hr_raw)
    age = np.zeros(n, dtype=np.float32)

    valid_idx = np.where(~np.isnan(hr_raw))[0]
    if len(valid_idx) >= 2:
        hr_dts = np.diff(timestamps[valid_idx])
        hr_dts = hr_dts[(hr_dts > 0) & (hr_dts < 5.0)]
        cadence_stats = {
            "n_updates": int(len(valid_idx)),
            "median_dt_s": float(np.median(hr_dts)) if len(hr_dts) else 0.02,
            "p95_dt_s": float(np.percentile(hr_dts, 95)) if len(hr_dts) else 0.02,
            "max_dt_s": float(np.max(hr_dts)) if len(hr_dts) else 0.02,
            "empirical_hz": float(1.0 / np.median(hr_dts)) if len(hr_dts) and np.median(hr_dts) > 0 else 50.0,
        }
    else:
        cadence_stats = {"n_updates": int(len(valid_idx)), "median_dt_s": 0.0, "p95_dt_s": 0.0, "max_dt_s": 0.0, "empirical_hz": 0.0}

    last_update_t: float | None = None
    session_start_t = float(timestamps[0])
    for i in range(n):
        t = float(timestamps[i])
        if not np.isnan(hr_raw[i]):
            last_update_t = t
            age[i] = 0.0
        elif last_update_t is not None:
            age[i] = min(MAX_HR_AGE_S, max(0.0, t - last_update_t))
        else:
            age[i] = min(MAX_HR_AGE_S, max(0.0, t - session_start_t + 1.0))

    return hr_ff, age, cadence_stats


def _split_valid_imu_subsegments(imu_arr: np.ndarray, max_gap: int = MAX_IMU_GAP_100HZ) -> list[tuple[int, int]]:
    """Split ONLY on real IMU dropouts > max_gap (or leading NaNs)."""
    any_nan = np.any(np.isnan(imu_arr), axis=1)
    T = len(any_nan)
    if not np.any(any_nan):
        return [(0, T)]

    slices: list[tuple[int, int]] = []
    padded = np.concatenate(([False], any_nan, [False]))
    diffs = np.diff(padded.astype(np.int8))
    nan_starts = np.where(diffs == 1)[0]
    nan_ends = np.where(diffs == -1)[0]

    cur_start = 0
    for s, e in zip(nan_starts, nan_ends):
        gap_len = int(e - s)
        if s == 0:
            cur_start = int(e)
        elif gap_len > max_gap:
            if s > cur_start:
                slices.append((cur_start, int(s)))
            cur_start = int(e)

    if cur_start < T:
        slices.append((cur_start, T))
    return slices


def _causal_filter_imu(imu_50hz: np.ndarray) -> np.ndarray:
    """Causal 4th-order Butterworth low-pass (<20 Hz) preserving continuous filter state."""
    sos = butter(4, ANTI_ALIAS_CUTOFF_HZ, btype="low", fs=RAW_FS_HZ, output="sos")
    return sosfilt(sos, imu_50hz, axis=0).astype(np.float32)


def extract_subject_continuous_segments(
    subject_id: int,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract continuous 50 Hz segments per subject (filter resets only at discontinuities)."""
    raw = load_raw_subject(subject_id, raw_dir)
    timestamps = raw[:, COL_TIMESTAMP]
    act_ids = raw[:, COL_ACTIVITY].astype(np.int32)
    hr_ff, hr_age, hr_cadence = _compute_causal_hr_stream(timestamps, raw[:, COL_HR])

    n_rows = len(raw)
    segments: list[dict[str, Any]] = []
    time_breaks = 0
    nan_breaks = 0

    idx = 0
    while idx < n_rows:
        end = idx + 1
        while end < n_rows and 0.0 <= (timestamps[end] - timestamps[end - 1]) <= MAX_TIME_JUMP_S:
            end += 1
        if end < n_rows:
            time_breaks += 1

        seg_imu_all = raw[idx:end, ALL_IMU_COLS]
        sub_slices = _split_valid_imu_subsegments(seg_imu_all, max_gap=MAX_IMU_GAP_100HZ)
        if len(sub_slices) > 1:
            nan_breaks += len(sub_slices) - 1

        for s_rel, e_rel in sub_slices:
            s_abs = idx + s_rel
            e_abs = idx + e_rel
            if (e_abs - s_abs) < WINDOW_SAMPLES:
                continue

            hand_50 = _causal_filter_imu(_causal_ffill_2d(raw[s_abs:e_abs, HAND_COLS]))
            chest_50 = _causal_filter_imu(_causal_ffill_2d(raw[s_abs:e_abs, CHEST_COLS]))
            ankle_50 = _causal_filter_imu(_causal_ffill_2d(raw[s_abs:e_abs, ANKLE_COLS]))

            if np.isnan(hand_50).any() or np.isnan(chest_50).any() or np.isnan(ankle_50).any():
                continue

            hr_val_50 = hr_ff[s_abs:e_abs].astype(np.float32)
            hr_age_50 = hr_age[s_abs:e_abs].astype(np.float32)
            hr_50 = np.stack([hr_val_50, hr_age_50], axis=1)

            segments.append(
                {
                    "subject_id": subject_id,
                    "HAND": hand_50,
                    "CHEST": chest_50,
                    "ANKLE": ankle_50,
                    "HR": hr_50,
                    "activity_id": act_ids[s_abs:e_abs],
                    "timestamp": timestamps[s_abs:e_abs],
                }
            )
        idx = end

    stats = {
        "subject_id": subject_id,
        "raw_rows": int(n_rows),
        "n_continuous_segments": len(segments),
        "time_discontinuity_breaks": int(time_breaks),
        "imu_nan_gap_breaks": int(nan_breaks),
        "hr_cadence": hr_cadence,
    }
    return segments, stats


def slice_windows_from_segments(
    segments: list[dict[str, Any]],
    stride: int,
    window_samples: int = WINDOW_SAMPLES,
    min_purity: float = MIN_WINDOW_PURITY,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Slice 2s windows from continuous 50 Hz segments with strict label purity rules."""
    hand_list, chest_list, ankle_list, hr_list = [], [], [], []
    y_list, subj_list, ts_list = [], [], []
    dropped_transient = 0
    dropped_mixed = 0
    valid_act_set = set(ACTIVITY_IDS)

    for seg in segments:
        n_50 = len(seg["activity_id"])
        acts = seg["activity_id"]
        for w_start in range(0, n_50 - window_samples + 1, stride):
            w_end = w_start + window_samples
            w_acts = acts[w_start:w_end]

            if np.any(w_acts == 0):
                dropped_transient += 1
                continue

            vals, counts = np.unique(w_acts, return_counts=True)
            best_idx = int(np.argmax(counts))
            dom_act = int(vals[best_idx])
            purity = float(counts[best_idx]) / float(window_samples)

            if dom_act not in valid_act_set or purity < min_purity:
                dropped_mixed += 1
                continue

            hand_list.append(seg["HAND"][w_start:w_end])
            chest_list.append(seg["CHEST"][w_start:w_end])
            ankle_list.append(seg["ANKLE"][w_start:w_end])
            hr_list.append(seg["HR"][w_start:w_end])
            y_list.append(ACTIVITY_TO_IDX[dom_act])
            subj_list.append(int(seg["subject_id"]))
            ts_list.append(float(seg["timestamp"][w_end - 1]))

    if hand_list:
        out = {
            "HAND": np.stack(hand_list, axis=0),
            "CHEST": np.stack(chest_list, axis=0),
            "ANKLE": np.stack(ankle_list, axis=0),
            "HR": np.stack(hr_list, axis=0),
            "y": np.asarray(y_list, dtype=np.int64),
            "subject_id": np.asarray(subj_list, dtype=np.int32),
            "timestamp": np.asarray(ts_list, dtype=np.float64),
        }
    else:
        out = {
            "HAND": np.zeros((0, window_samples, len(HAND_COLS)), dtype=np.float32),
            "CHEST": np.zeros((0, window_samples, len(CHEST_COLS)), dtype=np.float32),
            "ANKLE": np.zeros((0, window_samples, len(ANKLE_COLS)), dtype=np.float32),
            "HR": np.zeros((0, window_samples, 2), dtype=np.float32),
            "y": np.zeros((0,), dtype=np.int64),
            "subject_id": np.zeros((0,), dtype=np.int32),
            "timestamp": np.zeros((0,), dtype=np.float64),
        }

    drop_stats = {
        "kept_windows": int(len(out["y"])),
        "dropped_transient_windows": int(dropped_transient),
        "dropped_transition_windows": int(dropped_mixed),
    }
    return out, drop_stats


def compute_train_norm_stats_from_segments(train_segments: list[dict[str, Any]]) -> dict[str, dict[str, list[float]]]:
    """Compute channel-wise mean/std strictly on TRAIN protocol samples."""
    stats: dict[str, dict[str, list[float]]] = {}
    for mod in ("HAND", "CHEST", "ANKLE"):
        chunks = [
            seg[mod][np.isin(seg["activity_id"], ACTIVITY_IDS)]
            for seg in train_segments
            if np.any(np.isin(seg["activity_id"], ACTIVITY_IDS))
        ]
        all_x = np.concatenate(chunks, axis=0)
        mean = np.mean(all_x, axis=0)
        std = np.maximum(np.std(all_x, axis=0), 1e-6)
        stats[mod] = {"mean": mean.tolist(), "std": std.tolist()}

    hr_chunks = [
        seg["HR"][np.isin(seg["activity_id"], ACTIVITY_IDS), 0]
        for seg in train_segments
        if np.any(np.isin(seg["activity_id"], ACTIVITY_IDS))
    ]
    hr_all = np.concatenate(hr_chunks, axis=0)
    valid_hr = hr_all[~np.isnan(hr_all)]
    hr_mean = float(np.mean(valid_hr)) if len(valid_hr) > 0 else 0.0
    hr_std = float(max(np.std(valid_hr), 1e-6)) if len(valid_hr) > 0 else 1.0
    stats["HR"] = {"mean": [hr_mean, 0.0], "std": [hr_std, 1.0]}
    return stats


def normalize_segment(seg: dict[str, Any], norm_stats: dict[str, dict[str, list[float]]]) -> dict[str, Any]:
    """Return a copy of a continuous 50 Hz segment normalized with train-only stats."""
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in seg.items()}
    for mod in ("HAND", "CHEST", "ANKLE"):
        mean = np.asarray(norm_stats[mod]["mean"], dtype=np.float32)[None, :]
        std = np.asarray(norm_stats[mod]["std"], dtype=np.float32)[None, :]
        out[mod] = (out[mod] - mean) / std

    hr = out["HR"]
    hr_mean = float(norm_stats["HR"]["mean"][0])
    hr_std = float(norm_stats["HR"]["std"][0])
    nan_mask = np.isnan(hr[:, 0])
    if np.any(nan_mask):
        hr[:, 0] = np.where(nan_mask, hr_mean, hr[:, 0])
    hr[:, 0] = (hr[:, 0] - hr_mean) / hr_std
    out["HR"] = hr
    return out


def compute_class_weights(y_train: np.ndarray, num_classes: int = len(ACTIVITY_IDS)) -> np.ndarray:
    """Compute smoothed inverse-frequency class weights on TRAIN labels only."""
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    inv = np.sqrt(np.sum(counts) / (num_classes * counts))
    inv = inv / np.mean(inv)
    return inv.astype(np.float32)


def assert_disjoint_splits(split_subjects: dict[str, list[int]]) -> None:
    """Assert no subject appears in more than one split."""
    seen: dict[int, str] = {}
    for split_name, subjects in split_subjects.items():
        for sid in subjects:
            if sid in seen:
                raise AssertionError(
                    f"Subject leakage detected: subject {sid} in both '{seen[sid]}' and '{split_name}'"
                )
            seen[sid] = split_name


def _save_continuous_segments(segments: list[dict[str, Any]], out_path: Path) -> None:
    payload: dict[str, Any] = {"n_segments": np.array([len(segments)], dtype=np.int32)}
    for i, seg in enumerate(segments):
        payload[f"seg{i}_subject_id"] = np.array([seg["subject_id"]], dtype=np.int32)
        payload[f"seg{i}_HAND"] = seg["HAND"]
        payload[f"seg{i}_CHEST"] = seg["CHEST"]
        payload[f"seg{i}_ANKLE"] = seg["ANKLE"]
        payload[f"seg{i}_HR"] = seg["HR"]
        payload[f"seg{i}_activity_id"] = seg["activity_id"]
        payload[f"seg{i}_timestamp"] = seg["timestamp"]
    np.savez_compressed(out_path, **payload)


def load_continuous_segments(
    split_name: str,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
) -> list[dict[str, Any]]:
    path = processed_dir / f"{split_name}_streams.npz"
    if not path.exists():
        raise FileNotFoundError(f"Continuous streams cache missing: {path}")
    segments: list[dict[str, Any]] = []
    with np.load(path) as z:
        n_seg = int(z["n_segments"][0])
        for i in range(n_seg):
            segments.append(
                {
                    "subject_id": int(z[f"seg{i}_subject_id"][0]),
                    "HAND": z[f"seg{i}_HAND"],
                    "CHEST": z[f"seg{i}_CHEST"],
                    "ANKLE": z[f"seg{i}_ANKLE"],
                    "HR": z[f"seg{i}_HR"],
                    "activity_id": z[f"seg{i}_activity_id"],
                    "timestamp": z[f"seg{i}_timestamp"],
                }
            )
    return segments


def prepare_and_cache_dataset(
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    split_subjects: dict[str, list[int]] | None = None,
    replay_stride: int = REPLAY_STRIDE,
    force_rebuild: bool = False,
) -> Path:
    """Build normalized continuous streams + windowed caches for train/val/test/replay."""
    split_subjects = split_subjects or SPLIT_SUBJECTS
    assert_disjoint_splits(split_subjects)
    if not (25 <= replay_stride <= 50):
        raise ValueError(f"replay_stride must be in [25, 50], got {replay_stride}")

    processed_dir.mkdir(parents=True, exist_ok=True)
    meta_path = processed_dir / "metadata.json"
    if (
        not force_rebuild
        and meta_path.exists()
        and (processed_dir / "train.npz").exists()
        and (processed_dir / "train_streams.npz").exists()
    ):
        return processed_dir

    raw_segments_by_split: dict[str, list[dict[str, Any]]] = {}
    all_subject_stats: dict[int, dict[str, Any]] = {}

    for split_name, subj_ids in split_subjects.items():
        segs_split: list[dict[str, Any]] = []
        for sid in subj_ids:
            segs, stats = extract_subject_continuous_segments(sid, raw_dir=raw_dir)
            all_subject_stats[sid] = stats
            segs_split.extend(segs)
        raw_segments_by_split[split_name] = segs_split

    norm_stats = compute_train_norm_stats_from_segments(raw_segments_by_split["train"])

    drop_summary: dict[str, dict[str, int]] = {}
    train_y_for_weights: np.ndarray | None = None

    for split_name, segs in raw_segments_by_split.items():
        normed_segs = [normalize_segment(s, norm_stats) for s in segs]
        _save_continuous_segments(normed_segs, processed_dir / f"{split_name}_streams.npz")

        win_dict, dstats = slice_windows_from_segments(normed_segs, stride=TRAIN_STRIDE)
        drop_summary[split_name] = dstats
        if split_name == "train":
            train_y_for_weights = win_dict["y"]

        np.savez_compressed(processed_dir / f"{split_name}.npz", **win_dict)

        if split_name == "test":
            replay_dict, replay_dstats = slice_windows_from_segments(normed_segs, stride=replay_stride)
            drop_summary["test_replay"] = replay_dstats
            np.savez_compressed(processed_dir / "test_replay.npz", **replay_dict)

    assert train_y_for_weights is not None
    class_weights = compute_class_weights(train_y_for_weights)

    metadata = {
        "dataset": "MHEALTH",
        "split_subjects": split_subjects,
        "activity_ids": ACTIVITY_IDS,
        "activity_names": [PROTOCOL_ACTIVITY_MAP[aid] for aid in ACTIVITY_IDS],
        "norm_stats": norm_stats,
        "class_weights": class_weights.tolist(),
        "window_samples": WINDOW_SAMPLES,
        "train_stride": TRAIN_STRIDE,
        "replay_stride": replay_stride,
        "min_window_purity": MIN_WINDOW_PURITY,
        "hr_stale_threshold_s": HR_STALE_THRESHOLD_S,
        "fs_hz": TARGET_FS_HZ,
        "window_drop_summary": drop_summary,
        "subject_stats": {str(k): v for k, v in all_subject_stats.items()},
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return processed_dir


def load_cached_split(
    split_name: str,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    npz_path = processed_dir / f"{split_name}.npz"
    meta_path = processed_dir / "metadata.json"
    if not npz_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Cached split '{split_name}' not found in {processed_dir}. Run prepare_and_cache_dataset first."
        )
    with np.load(npz_path) as z:
        data = {k: z[k] for k in z.files}
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return data, meta


@dataclass
class FaultSampleConfig:
    """Controls continuous-stream failure injection prior to window slicing."""

    fault_coverage_prob: float = 0.55
    dropout_prob: float = 0.30
    seed: int = 42


def materialize_faulted_windows_from_streams(
    segments: list[dict[str, Any]],
    stride: int = TRAIN_STRIDE,
    fault_config: FaultSampleConfig | None = None,
) -> dict[str, np.ndarray]:
    """Inject continuous-stream failures BEFORE windowing, then slice pure windows."""
    rng = np.random.default_rng(fault_config.seed if fault_config else 42)
    clean_hand, clean_chest, clean_ankle, clean_hr = [], [], [], []
    obs_hand, obs_chest, obs_ankle, obs_hr = [], [], [], []
    y_list, subj_list, fault_label_list, avail_mask_list = [], [], [], []
    valid_act_set = set(ACTIVITY_IDS)

    for seg in segments:
        clean_mods = {m: seg[m] for m in MODALITIES}
        if fault_config is not None:
            corr_mods, sample_types, _, _ = sample_train_stream_failures(
                clean_mods,
                rng=rng,
                fault_coverage_prob=fault_config.fault_coverage_prob,
                dropout_prob=fault_config.dropout_prob,
            )
        else:
            N = len(seg["activity_id"])
            corr_mods = clean_mods
            sample_types = {m: np.zeros(N, dtype=np.int64) for m in MODALITIES}

        acts = seg["activity_id"]
        n_50 = len(acts)
        for w_start in range(0, n_50 - WINDOW_SAMPLES + 1, stride):
            w_end = w_start + WINDOW_SAMPLES
            w_acts = acts[w_start:w_end]
            if np.any(w_acts == 0):
                continue
            vals, counts = np.unique(w_acts, return_counts=True)
            best_idx = int(np.argmax(counts))
            dom_act = int(vals[best_idx])
            if dom_act not in valid_act_set or (counts[best_idx] / WINDOW_SAMPLES) < MIN_WINDOW_PURITY:
                continue

            clean_hand.append(clean_mods["HAND"][w_start:w_end])
            clean_chest.append(clean_mods["CHEST"][w_start:w_end])
            clean_ankle.append(clean_mods["ANKLE"][w_start:w_end])
            clean_hr.append(clean_mods["HR"][w_start:w_end])

            obs_hand.append(corr_mods["HAND"][w_start:w_end])
            obs_chest.append(corr_mods["CHEST"][w_start:w_end])
            obs_ankle.append(corr_mods["ANKLE"][w_start:w_end])
            obs_hr.append(corr_mods["HR"][w_start:w_end])

            flabels = np.zeros(len(MODALITIES), dtype=np.int64)
            amask = np.ones(len(MODALITIES), dtype=np.float32)
            for m_idx, m in enumerate(MODALITIES):
                f_cls, f_frac = summarize_window_fault_labels(sample_types[m][w_start:w_end])
                flabels[m_idx] = f_cls
                if f_cls == int(FailureType.DROPOUT) and f_frac >= 0.9:
                    amask[m_idx] = 0.0

            fault_label_list.append(flabels)
            avail_mask_list.append(amask)
            y_list.append(ACTIVITY_TO_IDX[dom_act])
            subj_list.append(int(seg["subject_id"]))

    return {
        "clean_HAND": np.stack(clean_hand, axis=0),
        "clean_CHEST": np.stack(clean_chest, axis=0),
        "clean_ANKLE": np.stack(clean_ankle, axis=0),
        "clean_HR": np.stack(clean_hr, axis=0),
        "obs_HAND": np.stack(obs_hand, axis=0),
        "obs_CHEST": np.stack(obs_chest, axis=0),
        "obs_ANKLE": np.stack(obs_ankle, axis=0),
        "obs_HR": np.stack(obs_hr, axis=0),
        "fault_labels": np.stack(fault_label_list, axis=0),
        "avail_mask": np.stack(avail_mask_list, axis=0),
        "y": np.asarray(y_list, dtype=np.int64),
        "subject_id": np.asarray(subj_list, dtype=np.int32),
    }


class PAMAP2Dataset(Dataset):
    """PyTorch Dataset backed either by clean cached windows or stream-faulted windows."""

    def __init__(
        self,
        data: dict[str, np.ndarray],
        segments: list[dict[str, Any]] | None = None,
        fault_config: FaultSampleConfig | None = None,
        stride: int = TRAIN_STRIDE,
    ) -> None:
        self.segments = segments
        self.fault_config = fault_config
        self.stride = stride

        if segments is not None and fault_config is not None:
            mat = materialize_faulted_windows_from_streams(segments, stride=stride, fault_config=fault_config)
            self._set_arrays_from_materialized(mat)
        else:
            self.clean = {m: data[m].astype(np.float32) for m in MODALITIES}
            self.obs = self.clean
            self.fault_labels = np.zeros((len(data["y"]), len(MODALITIES)), dtype=np.int64)
            self.avail_mask = np.ones((len(data["y"]), len(MODALITIES)), dtype=np.float32)
            self.y = data["y"].astype(np.int64)
            self.subject_id = data["subject_id"].astype(np.int32)

    def _set_arrays_from_materialized(self, mat: dict[str, np.ndarray]) -> None:
        self.clean = {m: mat[f"clean_{m}"].astype(np.float32) for m in MODALITIES}
        self.obs = {m: mat[f"obs_{m}"].astype(np.float32) for m in MODALITIES}
        self.fault_labels = mat["fault_labels"]
        self.avail_mask = mat["avail_mask"]
        self.y = mat["y"]
        self.subject_id = mat["subject_id"]

    def resample_epoch_faults(self, epoch: int) -> None:
        if self.segments is not None and self.fault_config is not None:
            cfg = FaultSampleConfig(
                fault_coverage_prob=self.fault_config.fault_coverage_prob,
                dropout_prob=self.fault_config.dropout_prob,
                seed=self.fault_config.seed + epoch * 1009,
            )
            mat = materialize_faulted_windows_from_streams(self.segments, stride=self.stride, fault_config=cfg)
            self._set_arrays_from_materialized(mat)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "clean": {m: torch.from_numpy(self.clean[m][idx]) for m in MODALITIES},
            "observed": {m: torch.from_numpy(self.obs[m][idx]) for m in MODALITIES},
            "avail_mask": torch.from_numpy(self.avail_mask[idx]),
            "fault_labels": torch.from_numpy(self.fault_labels[idx]),
            "y": torch.tensor(self.y[idx], dtype=torch.long),
            "subject_id": torch.tensor(self.subject_id[idx], dtype=torch.int32),
        }
