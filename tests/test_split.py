"""Tests guaranteeing zero subject leakage across train, validation, and test splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data import (
    ALL_SUBJECTS,
    DEFAULT_PROCESSED_DIR,
    SPLIT_SUBJECTS,
    assert_disjoint_splits,
    load_cached_split,
    slice_windows_from_segments,
)


def test_split_subjects_config_disjoint() -> None:
    assert_disjoint_splits(SPLIT_SUBJECTS)
    all_sids = [sid for sids in SPLIT_SUBJECTS.values() for sid in sids]
    assert len(all_sids) == len(set(all_sids))
    assert set(all_sids) == set(ALL_SUBJECTS)


def test_assert_disjoint_detects_leakage() -> None:
    bad_split = {"train": [101, 102], "val": [102, 105], "test": [106]}
    with pytest.raises(AssertionError, match="Subject leakage"):
        assert_disjoint_splits(bad_split)


def test_cached_splits_have_no_subject_overlap() -> None:
    if not (DEFAULT_PROCESSED_DIR / "train.npz").exists():
        pytest.skip("Processed dataset cache not built yet.")

    seen_subjects: dict[str, set[int]] = {}
    for split_name in ("train", "val", "test"):
        data, _ = load_cached_split(split_name, DEFAULT_PROCESSED_DIR)
        sids = set(np.unique(data["subject_id"]).tolist())
        assert sids == set(SPLIT_SUBJECTS[split_name])
        seen_subjects[split_name] = sids

    assert seen_subjects["train"].isdisjoint(seen_subjects["val"])
    assert seen_subjects["train"].isdisjoint(seen_subjects["test"])
    assert seen_subjects["val"].isdisjoint(seen_subjects["test"])


def test_window_label_purity_and_transient_exclusion() -> None:
    # Segment length = 200 samples at 50 Hz; stride = 50 -> windows [0:100], [50:150], [100:200]
    acts = np.full(200, 1, dtype=np.int32)
    # Window 0 [0:100]: contains transient activityID == 0 at [0:5] -> MUST DROP
    acts[0:5] = 0
    # Window 1 [50:150]: 95 samples of activity 1, 5 samples of activity 4 -> 95% >= 90% -> KEEP as activity 1
    # Window 2 [100:200]: 55 samples of activity 1, 45 samples of activity 4 -> 55% < 90% -> MUST DROP
    acts[145:200] = 4

    seg = {
        "subject_id": 101,
        "HAND": np.zeros((200, 9), dtype=np.float32),
        "CHEST": np.zeros((200, 9), dtype=np.float32),
        "ANKLE": np.zeros((200, 9), dtype=np.float32),
        "HR": np.zeros((200, 2), dtype=np.float32),
        "activity_id": acts,
        "timestamp": np.arange(200, dtype=np.float64) * 0.02,
    }
    win_dict, stats = slice_windows_from_segments([seg], stride=50, window_samples=100, min_purity=0.90)
    assert stats["dropped_transient_windows"] == 1
    assert stats["dropped_transition_windows"] == 1
    assert stats["kept_windows"] == 1
    assert len(win_dict["y"]) == 1
    assert win_dict["y"][0] == 0  # activityID 1 maps to index 0
