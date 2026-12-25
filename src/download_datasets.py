"""Reproducible dataset downloader for open cervical cytology datasets.

Supports:
  - Herlev (smear2005.zip, 85.17 MB) from MDE-Lab (official)
  - SIPaKMeD (5 x .7z archives, ~4.83 GB) from University of Ioannina (official)
  - Cx22 segmentation masks from GitHub (note: source images are in nachifur/LLPC)
  - HiCervix (instructions only; Zenodo record 11081816 requires access approval)
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import List

import requests
from tqdm import tqdm

from .config import ensure_dir, resolve_path

HERLEV_URL = "https://mde-lab.aegean.gr/images/stories/docs/smear2005.zip"
SIPAKMED_CLASSES = [
    "Superficial-Intermediate",
    "Parabasal",
    "Koilocytotic",
    "Metaplastic",
    "Dyskeratotic",
]
SIPAKMED_BASE = "https://www.cs.uoi.gr/~marina/SIPAKMED"
CX22_BASE = "https://raw.githubusercontent.com/LGQ330/Cx22/main"
CX22_FILES = ["Cx22-Pair.zip", "Cx22-Multi-Train.zip", "Cx22-Multi-Test.zip"]


def download_file(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] Already exists: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    print(f"[download] {url} -> {dest}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        with dest.open("wb") as f, tqdm(
            total=total if total > 0 else None,
            unit="B",
            unit_scale=True,
            desc=dest.name,
        ) as pbar:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    return dest


def _find_7z() -> str | None:
    if shutil.which("7z"):
        return shutil.which("7z")
    default_win = Path(r"C:\Program Files\7-Zip\7z.exe")
    if default_win.exists():
        return str(default_win)
    return None


def download_herlev(raw_dir: Path) -> None:
    target = ensure_dir(raw_dir / "herlev")
    zip_path = download_file(HERLEV_URL, target / "smear2005.zip")
    extract_dir = target / "extracted"
    if not extract_dir.exists() or not any(extract_dir.iterdir()):
        print(f"[extract] Extracting {zip_path} -> {extract_dir}")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    else:
        print(f"[skip] Already extracted: {extract_dir}")


def download_sipakmed(raw_dir: Path) -> None:
    target = ensure_dir(raw_dir / "sipakmed")
    extract_dir = ensure_dir(target / "extracted")
    seven_z = _find_7z()
    for cls in SIPAKMED_CLASSES:
        fname = f"im_{cls}.7z"
        arc = download_file(f"{SIPAKMED_BASE}/{fname}", target / fname)
        out_cls = extract_dir / f"im_{cls}"
        if out_cls.exists() and any(out_cls.iterdir()):
            print(f"[skip] Already extracted: {out_cls}")
            continue
        if seven_z is None:
            print(f"[warn] 7-Zip not found; please extract {arc} manually into {extract_dir}")
            continue
        print(f"[extract] {arc} -> {extract_dir}")
        subprocess.run([seven_z, "x", str(arc), f"-o{extract_dir}", "-y"], check=True)


def download_cx22_masks(raw_dir: Path) -> None:
    target = ensure_dir(raw_dir / "cx22_masks")
    for fname in CX22_FILES:
        download_file(f"{CX22_BASE}/{fname}", target / fname)
    print(
        "[note] Cx22 source images are NOT in the Cx22 repo. "
        "Download png.zip from https://github.com/nachifur/LLPC separately if training a segmenter."
    )


def print_hicervix_instructions() -> None:
    print(
        "\n[HiCervix Access Required]\n"
        "Zenodo record 11081816 (and 11087263) are restricted until your access request is approved.\n"
        "1. Request access at: https://zenodo.org/records/11081816\n"
        "2. Place extracted train/, val/, test/ and CSV files into: data/raw/hicervix/\n"
        "3. Re-run: python -m src.preprocess --datasets hicervix herlev\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download cervical cytology datasets.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["herlev"],
        choices=["herlev", "sipakmed", "cx22", "hicervix", "all"],
        help="Datasets to download.",
    )
    parser.add_argument("--raw-dir", default="data/raw")
    args = parser.parse_args()

    raw_dir = resolve_path(args.raw_dir)
    selected: List[str] = args.datasets
    if "all" in selected:
        selected = ["herlev", "sipakmed", "cx22", "hicervix"]

    for ds in selected:
        if ds == "herlev":
            download_herlev(raw_dir)
        elif ds == "sipakmed":
            download_sipakmed(raw_dir)
        elif ds == "cx22":
            download_cx22_masks(raw_dir)
        elif ds == "hicervix":
            print_hicervix_instructions()


if __name__ == "__main__":
    main()
