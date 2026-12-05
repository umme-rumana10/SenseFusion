"""Download and extract the UCI PAMAP2 Physical Activity Monitoring dataset.

Downloads into data/raw/ (git-ignored). Handles both the modern UCI zip
(which may contain an inner PAMAP2_Dataset.zip) and legacy direct zips.
If offline or download fails, stops cleanly with manual instructions.
"""

from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path
from typing import Iterable

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

CANDIDATE_URLS: list[str] = [
    "https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00231/PAMAP2_Dataset.zip",
]

EXPECTED_SUBJECTS = [f"subject{i}.dat" for i in range(101, 110)]


def find_dataset_root(base_dir: Path) -> Path | None:
    """Locate the directory containing Protocol/subject101.dat."""
    if (base_dir / "Protocol" / "subject101.dat").exists():
        return base_dir
    for candidate in base_dir.rglob("Protocol"):
        if candidate.is_dir() and (candidate / "subject101.dat").exists():
            return candidate.parent
    return None


def download_file(urls: Iterable[str], dest_path: Path) -> bool:
    """Try downloading from candidate URLs; return True on success."""
    headers = {"User-Agent": "SenseFusion-PAMAP2-Downloader/1.0"}
    for url in urls:
        print(f"Attempting download from: {url}", flush=True)
        try:
            with requests.get(url, stream=True, timeout=(15, 45), headers=headers) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", 0))
                downloaded = 0
                next_report_mb = 25
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                with open(dest_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            mb = downloaded / (1024 * 1024)
                            if mb >= next_report_mb:
                                if total > 0:
                                    pct = 100.0 * downloaded / total
                                    print(
                                        f"  Downloaded {mb:.1f} / {total / (1024*1024):.1f} MB ({pct:.1f}%)",
                                        flush=True,
                                    )
                                else:
                                    print(f"  Downloaded {mb:.1f} MB ...", flush=True)
                                next_report_mb += 25
                    f.flush()
                print(f"  Finished download: {downloaded / (1024*1024):.1f} MB", flush=True)
                if dest_path.stat().st_size > 1_000_000:
                    return True
                print("  Downloaded file unexpectedly small; trying next URL.", flush=True)
        except Exception as exc:
            print(f"  Failed ({type(exc).__name__}): {exc}", flush=True)
            if dest_path.exists():
                dest_path.unlink(missing_ok=True)
    return False


def extract_recursive(zip_path: Path, target_dir: Path) -> None:
    """Extract zip_path into target_dir, plus any nested PAMAP2 zip."""
    print(f"Extracting {zip_path.name} -> {target_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)

    # Check if UCI wrapped PAMAP2_Dataset.zip inside the outer archive
    for inner_zip in list(target_dir.rglob("*.zip")):
        if inner_zip.resolve() == zip_path.resolve():
            continue
        print(f"Found nested archive {inner_zip.name}; extracting ...")
        with zipfile.ZipFile(inner_zip, "r") as zf:
            zf.extractall(inner_zip.parent)
        inner_zip.unlink(missing_ok=True)


def verify_dataset(dataset_root: Path) -> list[str]:
    """Verify expected Protocol files and docs exist; return missing items."""
    missing: list[str] = []
    protocol_dir = dataset_root / "Protocol"
    for subj_file in EXPECTED_SUBJECTS:
        if not (protocol_dir / subj_file).exists():
            missing.append(f"Protocol/{subj_file}")
    for doc_name in ("readme.pdf", "PerformedActivitiesSummary.pdf"):
        if not (dataset_root / doc_name).exists():
            missing.append(doc_name)
    return missing


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    existing = find_dataset_root(RAW_DIR)
    if existing is not None:
        missing = verify_dataset(existing)
        if not missing:
            print(f"PAMAP2 already present and verified at: {existing}")
            return 0
        print(f"Existing folder at {existing} is missing: {missing}")

    zip_path = RAW_DIR / "pamap2.zip"
    for candidate_name in ("pamap2+physical+activity+monitoring.zip", "PAMAP2_Dataset.zip", "pamap2.zip"):
        cand = RAW_DIR / candidate_name
        if cand.exists() and cand.stat().st_size >= 1_000_000 and zipfile.is_zipfile(cand):
            zip_path = cand
            break
    if zip_path.exists() and (zip_path.stat().st_size < 1_000_000 or not zipfile.is_zipfile(zip_path)):
        print(f"Removing incomplete/corrupt archive: {zip_path}", flush=True)
        zip_path.unlink(missing_ok=True)
    if not zip_path.exists():
        ok = download_file(CANDIDATE_URLS, zip_path)
        if not ok:
            print("\n" + "=" * 68)
            print("ERROR: Automatic download of PAMAP2 failed.")
            print("Please download manually from UCI:")
            print("  https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring")
            print(f"Place the extracted 'PAMAP2_Dataset' folder inside:\n  {RAW_DIR}")
            print(f"Expected file check: {RAW_DIR / 'PAMAP2_Dataset' / 'Protocol' / 'subject101.dat'}")
            print("=" * 68)
            return 1

    extract_recursive(zip_path, RAW_DIR)

    # Clean up macOS metadata artifacts if present
    macosx_dir = RAW_DIR / "__MACOSX"
    if macosx_dir.exists():
        shutil.rmtree(macosx_dir, ignore_errors=True)

    dataset_root = find_dataset_root(RAW_DIR)
    if dataset_root is None:
        print(f"ERROR: Could not locate Protocol/subject101.dat under {RAW_DIR} after extraction.")
        return 1

    missing = verify_dataset(dataset_root)
    if missing:
        print(f"WARNING: Dataset extracted to {dataset_root}, missing expected files: {missing}")
    else:
        print(f"PAMAP2 successfully downloaded and verified at: {dataset_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
