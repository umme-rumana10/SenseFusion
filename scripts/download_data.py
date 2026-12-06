"""Download and verify the UCI MHEALTH dataset into data/raw/mhealth (git-ignored)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import ALL_SUBJECTS, DEFAULT_RAW_DIR, find_dataset_root


def main() -> int:
    DEFAULT_RAW_DIR.mkdir(parents=True, exist_ok=True)
    root = find_dataset_root(DEFAULT_RAW_DIR)
    missing = [
        f"mHealth_subject{sid}.log"
        for sid in ALL_SUBJECTS
        if not (root / f"mHealth_subject{sid}.log").exists()
    ]
    if missing:
        print(f"ERROR: MHEALTH directory at {root} is missing: {missing}")
        return 1
    print(f"MHEALTH dataset verified at: {root} ({len(ALL_SUBJECTS)} subjects)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
