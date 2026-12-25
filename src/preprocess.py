"""Dataset ingestion, corruption/duplicate removal, label mapping, and patient/group-aware splitting.

Produces:
  - data/processed/manifest.csv          (cleaned, deduplicated, mapped samples)
  - data/processed/train.csv
  - data/processed/val.csv
  - data/processed/test.csv
  - data/processed/external_test.csv     (if an external dataset is held out)
  - data/processed/corrupted_files.csv
  - data/processed/duplicates.csv
  - data/processed/preprocessing_summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

try:
    import imagehash
    HAS_IMAGEHASH = True
except ImportError:
    HAS_IMAGEHASH = False

from .config import ensure_dir, load_config, load_label_mappings, resolve_path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_and_hash_image(path: Path) -> Tuple[bool, Optional[str], Optional[Tuple[int, int]], Optional[str], Optional[str]]:
    """Return (is_valid, error, (w, h), sha256, phash_hex)."""
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            size = img.size
            ph = str(imagehash.phash(img)) if HAS_IMAGEHASH else None
        digest = sha256_file(path)
        return True, None, size, digest, ph
    except Exception as exc:
        return False, str(exc), None, None, None


def _is_mask_filename(name: str) -> bool:
    low = name.lower()
    return ("-d." in low) or ("_mask" in low) or ("mask." in low) or ("groundtruth" in low)


def scan_herlev(herlev_root: Path, mapping: Dict[str, str], supported_ext: set) -> List[Dict]:
    """Scan extracted Herlev smear2005.zip directory and ignore segmentation mask files (*-d.bmp)."""
    rows: List[Dict] = []
    if not herlev_root.exists():
        return rows

    norm_map = {k.lower(): v for k, v in mapping.items()}
    for path in sorted(herlev_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in supported_ext:
            continue
        if _is_mask_filename(path.name):
            continue
        # Match parent folder name against known Herlev class names
        folder = path.parent.name.lower()
        target = norm_map.get(folder)
        if target is None:
            # Try grandparent if nested
            folder2 = path.parent.parent.name.lower()
            target = norm_map.get(folder2)
            orig = path.parent.parent.name if target else path.parent.name
        else:
            orig = path.parent.name
        if target is None:
            continue
        # Herlev has no public patient ID column; each cell image is its own group
        group_id = f"herlev_{path.stem}"
        rows.append({
            "dataset": "herlev",
            "image_path": str(path.resolve()),
            "filename": path.name,
            "original_label": orig,
            "target_label": target,
            "group_id": group_id,
            "official_split": "",
        })
    return rows


def scan_sipakmed(sipakmed_root: Path, mapping: Dict[str, str], supported_ext: set) -> List[Dict]:
    """Scan extracted SIPaKMeD directory (CROPPED single-cell folders only)."""
    rows: List[Dict] = []
    if not sipakmed_root.exists():
        return rows

    for cls_name, target in mapping.items():
        # Typical layout: extracted/im_Dyskeratotic/im_Dyskeratotic/CROPPED/001_01.bmp
        candidates = list(sipakmed_root.rglob(f"im_{cls_name}/**/CROPPED/*"))
        if not candidates:
            candidates = list(sipakmed_root.rglob(f"*{cls_name}*/*/CROPPED/*"))
        for path in sorted(candidates):
            if not path.is_file() or path.suffix.lower() not in supported_ext:
                continue
            # Parent cluster ID is prefix before '_' (e.g., 001_01.bmp -> cluster 001)
            m = re.match(r"^(\d+)", path.stem)
            cluster_id = m.group(1) if m else path.stem
            rows.append({
                "dataset": "sipakmed",
                "image_path": str(path.resolve()),
                "filename": path.name,
                "original_label": cls_name,
                "target_label": target,
                "group_id": f"sipakmed_{cls_name}_{cluster_id}",
                "official_split": "",
            })
    return rows


def scan_hicervix(hicervix_root: Path, mapping: Dict[str, str]) -> List[Dict]:
    """Scan HiCervix dataset if downloaded from Zenodo into data/raw/hicervix/."""
    rows: List[Dict] = []
    if not hicervix_root.exists():
        return rows

    for split_name in ("train", "val", "test"):
        csv_path = hicervix_root / f"{split_name}.csv"
        img_dir = hicervix_root / split_name
        if not csv_path.exists() or not img_dir.exists():
            continue
        df = pd.read_csv(csv_path)
        name_col = "image_name" if "image_name" in df.columns else "image_path"
        label_col = "class_name" if "class_name" in df.columns else "level_2"
        for _, r in df.iterrows():
            orig = str(r[label_col]).strip()
            target = mapping.get(orig)
            if target is None:
                continue
            img_name = str(r[name_col]).strip()
            img_path = img_dir / img_name
            if not img_path.exists():
                continue
            slide_col = next((c for c in ("slide_id", "patient_id", "wsi_id") if c in df.columns), None)
            grp = f"hicervix_{r[slide_col]}" if slide_col else f"hicervix_{img_path.stem}"
            rows.append({
                "dataset": "hicervix",
                "image_path": str(img_path.resolve()),
                "filename": img_path.name,
                "original_label": orig,
                "target_label": target,
                "group_id": grp,
                "official_split": split_name,
            })
    return rows


def deduplicate_dataframe(
    df: pd.DataFrame,
    phash_threshold: int = 4,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Remove exact (SHA256) and perceptual-hash near-duplicate images."""
    seen_sha: Dict[str, str] = {}
    seen_phash: List[Tuple[object, str]] = []
    keep_rows = []
    dup_rows = []

    for _, row in df.iterrows():
        sha = row["sha256"]
        if sha in seen_sha:
            dup_rows.append({
                "image_path": row["image_path"],
                "duplicate_of": seen_sha[sha],
                "reason": "exact_sha256",
            })
            continue

        is_near_dup = False
        if HAS_IMAGEHASH and row.get("phash"):
            ph = imagehash.hex_to_hash(row["phash"])
            for prev_ph, prev_path in seen_phash:
                if (ph - prev_ph) <= phash_threshold:
                    dup_rows.append({
                        "image_path": row["image_path"],
                        "duplicate_of": prev_path,
                        "reason": f"near_phash_dist_{int(ph - prev_ph)}",
                    })
                    is_near_dup = True
                    break
            if not is_near_dup:
                seen_phash.append((ph, row["image_path"]))

        if not is_near_dup:
            seen_sha[sha] = row["image_path"]
            keep_rows.append(row)

    return pd.DataFrame(keep_rows), pd.DataFrame(dup_rows)


def assign_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign train/val/test respecting official splits and group_id (patient/cluster)."""
    df = df.copy()
    has_official = df["official_split"].isin(["train", "val", "test"])
    df["split"] = ""
    df.loc[has_official, "split"] = df.loc[has_official, "official_split"]

    rem = df.loc[~has_official].copy()
    if len(rem) > 0:
        y = rem["target_label"].values
        groups = rem["group_id"].values
        n_unique_groups = len(set(groups))
        use_groups = n_unique_groups < len(rem) and n_unique_groups >= 10

        if use_groups:
            sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            folds = np.zeros(len(rem), dtype=int)
            for fold_idx, (_, val_idx) in enumerate(sgkf.split(rem, y, groups)):
                folds[val_idx] = fold_idx
            rem["split"] = np.where(folds == 0, "test", np.where(folds == 1, "val", "train"))
        else:
            sss1 = StratifiedShuffleSplit(n_splits=1, test_size=(1.0 - train_ratio), random_state=seed)
            train_idx, temp_idx = next(sss1.split(rem, y))
            temp_df = rem.iloc[temp_idx]
            val_frac = val_ratio / (1.0 - train_ratio)
            sss2 = StratifiedShuffleSplit(n_splits=1, test_size=(1.0 - val_frac), random_state=seed)
            val_rel, test_rel = next(sss2.split(temp_df, temp_df["target_label"].values))
            split_arr = np.full(len(rem), "train", dtype=object)
            split_arr[temp_idx[val_rel]] = "val"
            split_arr[temp_idx[test_rel]] = "test"
            rem["split"] = split_arr

        df.loc[~has_official, "split"] = rem["split"].values

    return df


def run_preprocessing(
    datasets: List[str],
    external_dataset: Optional[str] = None,
    config_path: str = "configs/config.yaml",
) -> Dict:
    cfg = load_config(config_path)
    mappings = load_label_mappings(cfg["paths"]["label_mappings"])
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    out_dir = ensure_dir(cfg["paths"]["processed_dir"])
    prep = cfg["preprocessing"]
    supported_ext = {e.lower() for e in prep["supported_extensions"]}

    raw_rows: List[Dict] = []
    for ds in datasets:
        if ds == "herlev":
            raw_rows.extend(scan_herlev(raw_dir / "herlev", mappings["herlev"], supported_ext))
        elif ds == "sipakmed":
            raw_rows.extend(scan_sipakmed(raw_dir / "sipakmed", mappings["sipakmed"], supported_ext))
        elif ds == "hicervix":
            raw_rows.extend(scan_hicervix(raw_dir / "hicervix", mappings["hicervix"]))

    if not raw_rows:
        raise FileNotFoundError(
            f"No valid images found for datasets={datasets} in {raw_dir}. "
            "Run: python -m src.download_datasets --datasets herlev"
        )

    print(f"[preprocess] Found {len(raw_rows)} candidate images across {datasets}. Verifying integrity...")
    valid_rows = []
    corrupt_rows = []
    for r in raw_rows:
        ok, err, size, sha, ph = verify_and_hash_image(Path(r["image_path"]))
        if not ok:
            corrupt_rows.append({"image_path": r["image_path"], "error": err})
            continue
        r["width"], r["height"] = size
        r["sha256"] = sha
        r["phash"] = ph or ""
        valid_rows.append(r)

    valid_df = pd.DataFrame(valid_rows)
    corrupt_df = pd.DataFrame(corrupt_rows)
    print(f"[preprocess] Valid: {len(valid_df)} | Corrupted: {len(corrupt_df)}")

    dedup_df, dup_df = deduplicate_dataframe(valid_df, phash_threshold=int(prep["phash_threshold"]))
    print(f"[preprocess] After deduplication: {len(dedup_df)} | Duplicates removed: {len(dup_df)}")

    if external_dataset:
        ext_df = dedup_df[dedup_df["dataset"] == external_dataset].copy()
        ext_df["split"] = "external_test"
        main_df = dedup_df[dedup_df["dataset"] != external_dataset].copy()
    else:
        ext_df = pd.DataFrame(columns=list(dedup_df.columns) + ["split"])
        main_df = dedup_df.copy()

    main_df = assign_splits(
        main_df,
        train_ratio=float(prep["train_ratio"]),
        val_ratio=float(prep["val_ratio"]),
        seed=int(cfg["project"]["seed"]),
    )

    full_manifest = pd.concat([main_df, ext_df], ignore_index=True)
    full_manifest.to_csv(out_dir / "manifest.csv", index=False)
    main_df[main_df["split"] == "train"].to_csv(out_dir / "train.csv", index=False)
    main_df[main_df["split"] == "val"].to_csv(out_dir / "val.csv", index=False)
    main_df[main_df["split"] == "test"].to_csv(out_dir / "test.csv", index=False)
    if len(ext_df) > 0:
        ext_df.to_csv(out_dir / "external_test.csv", index=False)
    corrupt_df.to_csv(out_dir / "corrupted_files.csv", index=False)
    dup_df.to_csv(out_dir / "duplicates.csv", index=False)

    summary = {
        "datasets": datasets,
        "external_dataset": external_dataset,
        "total_scanned": len(raw_rows),
        "corrupted_removed": len(corrupt_df),
        "duplicates_removed": len(dup_df),
        "total_clean": len(full_manifest),
        "split_counts": full_manifest["split"].value_counts().to_dict(),
        "class_counts_by_split": (
            pd.crosstab(full_manifest["target_label"], full_manifest["split"]).to_dict()
        ),
        "original_label_counts": full_manifest["original_label"].value_counts().to_dict(),
        "target_label_counts": full_manifest["target_label"].value_counts().to_dict(),
        "imagehash_used": HAS_IMAGEHASH,
    }
    with (out_dir / "preprocessing_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Preprocessing Summary ===")
    print(f"Total scanned: {summary['total_scanned']}")
    print(f"Corrupted removed: {summary['corrupted_removed']}")
    print(f"Duplicates removed: {summary['duplicates_removed']}")
    print(f"Total clean: {summary['total_clean']}")
    print(f"Splits: {summary['split_counts']}")
    print(f"Target classes: {summary['target_label_counts']}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess cervical cytology datasets.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["herlev"],
        help="Datasets to include (herlev, sipakmed, hicervix).",
    )
    parser.add_argument(
        "--external",
        default=None,
        help="Optional dataset name to hold out entirely as external_test.csv.",
    )
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    run_preprocessing(args.datasets, external_dataset=args.external, config_path=args.config)


if __name__ == "__main__":
    main()
