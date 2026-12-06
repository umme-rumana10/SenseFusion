"""Verify MHEALTH columns, physiological update cadence, and print subject x activity window matrix."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import (
    ACTIVITY_IDS,
    ALL_SUBJECTS,
    COL_ACTIVITY,
    COL_HR,
    COL_TIMESTAMP,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    HR_STALE_THRESHOLD_S,
    PROTOCOL_ACTIVITY_MAP,
    SPLIT_SUBJECTS,
    _compute_causal_hr_stream,
    find_dataset_root,
    load_raw_subject,
    prepare_and_cache_dataset,
)


def inspect_readme(dataset_root: Path) -> None:
    """Extract key verification excerpts from readme.pdf and PerformedActivitiesSummary.pdf."""
    print("=" * 84)
    print("1. DATASET README VERIFICATION")
    print("=" * 84)
    readme_path = dataset_root / "readme.pdf"
    if readme_path.exists():
        reader = PdfReader(str(readme_path))
        full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        lines = [ln.strip() for ln in full_text.splitlines() if ln.strip()]
        print(f"readme.pdf pages: {len(reader.pages)}, non-empty lines: {len(lines)}")
        keywords = ("100", "9", "orientation", "invalid", "heart rate", "activity", "54", "column", "NaN", "transient")
        matched = [ln for ln in lines if any(k.lower() in ln.lower() for k in keywords)]
        for ln in matched[:35]:
            print(f"  | {ln}")
    else:
        print("WARNING: readme.pdf not found.")

    perf_path = dataset_root / "PerformedActivitiesSummary.pdf"
    if perf_path.exists():
        reader = PdfReader(str(perf_path))
        perf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        print(f"\nPerformedActivitiesSummary.pdf pages: {len(reader.pages)}")
        for ln in [l.strip() for l in perf_text.splitlines() if l.strip()][:25]:
            print(f"  | {ln}")


def inspect_raw_files_and_hr_cadence(raw_dir: Path) -> None:
    """Verify raw columns, IMU sampling rate, HR update cadence, and NaNs per subject."""
    print("\n" + "=" * 84)
    print(f"2. RAW PROTOCOL FILE & HR/PHYSIO UPDATE CADENCE VERIFICATION (Subjects {ALL_SUBJECTS[0]}-{ALL_SUBJECTS[-1]})")
    print("=" * 84)
    rows = []
    for sid in ALL_SUBJECTS:
        arr = load_raw_subject(sid, raw_dir)
        ts = arr[:, COL_TIMESTAMP]
        dt = np.diff(ts)
        median_dt = float(np.median(dt))
        _, _, hr_cad = _compute_causal_hr_stream(ts, arr[:, COL_HR])
        acts = sorted(int(a) for a in np.unique(arr[:, COL_ACTIVITY]) if int(a) != 0)
        imu_nan_pct = float(100.0 * np.isnan(arr[:, 3:]).mean()) if arr.shape[1] > 24 else float(100.0 * np.isnan(arr).mean())
        rows.append(
            {
                "subj": sid,
                "rows": len(arr),
                "cols": arr.shape[1],
                "imu_Hz": round(1.0 / median_dt, 1) if median_dt > 0 else 0.0,
                "hr_Hz": round(hr_cad["empirical_hz"], 2),
                "hr_med_dt": round(hr_cad["median_dt_s"], 3),
                "hr_p95_dt": round(hr_cad["p95_dt_s"], 3),
                "hr_max_dt": round(hr_cad["max_dt_s"], 3),
                "imu_nan%": round(imu_nan_pct, 2),
                "acts": acts,
            }
        )
    df = pd.DataFrame(rows)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 220)
    print(df.to_string(index=False))
    print(f"\nConfigured HR stale threshold: age > {HR_STALE_THRESHOLD_S:.2f} s")


def print_window_matrix(processed_dir: Path) -> None:
    """Print per-subject x per-activity window matrix and transition drop stats."""
    print("\n" + "=" * 84)
    print("3. SUBJECT x ACTIVITY WINDOW MATRIX (2s @ 50Hz, stride=50, >=90% purity, 0 transient)")
    print("=" * 84)

    with open(processed_dir / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    records: list[dict[str, int | str]] = []
    for split_name in ("train", "val", "test"):
        with np.load(processed_dir / f"{split_name}.npz") as z:
            y = z["y"]
            sids = z["subject_id"]
        for sid in SPLIT_SUBJECTS[split_name]:
            mask = sids == sid
            counts = np.bincount(y[mask], minlength=len(ACTIVITY_IDS))
            row: dict[str, int | str] = {"split": split_name, "subj": sid}
            for idx, aid in enumerate(ACTIVITY_IDS):
                col_name = f"{aid}:{PROTOCOL_ACTIVITY_MAP[aid][:7]}"
                row[col_name] = int(counts[idx])
            row["TOTAL"] = int(np.sum(counts))
            row["n_acts"] = int(np.sum(counts > 0))
            records.append(row)

    df = pd.DataFrame(records).sort_values(["split", "subj"])
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 220)
    print(df.to_string(index=False))

    print("\nPer-split window & purity drop summary:")
    for split_name, dstats in meta["window_drop_summary"].items():
        print(
            f"  {split_name:12s} | kept={dstats['kept_windows']:5d} | "
            f"dropped_transient(0)={dstats['dropped_transient_windows']:5d} | "
            f"dropped_transition(<90%)={dstats['dropped_transition_windows']:4d}"
        )

    print("\nPer-split activity coverage:")
    act_cols = [c for c in df.columns if ":" in c]
    for split_name in ("train", "val", "test"):
        sub_df = df[df["split"] == split_name]
        covered = sum(int(sub_df[c].sum() > 0) for c in act_cols)
        missing_cols = [c for c in act_cols if sub_df[c].sum() == 0]
        print(
            f"  {split_name:5s} | subjects={SPLIT_SUBJECTS[split_name]} | "
            f"windows={int(sub_df['TOTAL'].sum()):5d} | activities_covered={covered}/{len(act_cols)}"
            + (f" | MISSING={missing_cols}" if missing_cols else "")
        )


def main() -> int:
    dataset_root = find_dataset_root(DEFAULT_RAW_DIR)
    inspect_readme(dataset_root)
    inspect_raw_files_and_hr_cadence(DEFAULT_RAW_DIR)
    processed_dir = prepare_and_cache_dataset(DEFAULT_RAW_DIR, DEFAULT_PROCESSED_DIR, force_rebuild=True)
    print_window_matrix(processed_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
