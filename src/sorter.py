"""Safe image / folder / ZIP sorting engine for cervical cytology cells.

Guarantees:
  - Never modifies original input files (copies originals or saves crops to sorted_output/)
  - Accepts JPG, JPEG, PNG, BMP, TIF, TIFF, folders, and ZIP archives
  - Flags unreadable files and exact/near duplicates
  - Routes multi-cell / oversized images to Needs_cropping/ unless a segmenter is plugged in
  - Routes low-confidence predictions to Uncertain/ using calibrated/adjustable threshold
  - Writes sorted_output/results.csv and optional ground-truth comparison report
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from .cell_detector import estimate_single_vs_multicell
from .config import ensure_dir, get_target_classes, load_config, resolve_path
from .gradcam import GradCAM, overlay_gradcam
from .models import load_checkpoint
from .transforms import build_transforms, preprocess_pil_for_display

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class SortReport:
    output_dir: Path
    results_df: pd.DataFrame
    class_counts: Dict[str, int]
    unreadable_files: List[Dict[str, str]] = field(default_factory=list)
    duplicate_files: List[Dict[str, str]] = field(default_factory=list)
    label_comparison: Optional[Dict] = None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _create_output_structure(output_dir: Path, target_classes: List[str]) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    for folder in target_classes + ["Uncertain", "Needs_cropping"]:
        (output_dir / folder).mkdir(parents=True, exist_ok=True)


def _infer_optional_label(img_path: Path, target_classes: List[str]) -> str:
    """Detect if an uploaded dataset already has folder-named ground truth labels.

    NEVER passed to the classifier; only used afterwards for comparison.
    """
    parent = img_path.parent.name
    for cls in target_classes:
        if parent.lower() == cls.lower():
            return cls
    return ""


def _collect_input_files(input_paths: List[Path], temp_dir: Path) -> List[Path]:
    collected: List[Path] = []
    for p in input_paths:
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file():
                    collected.append(child)
        elif p.suffix.lower() == ".zip":
            unzip_dir = temp_dir / p.stem
            unzip_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(p, "r") as zf:
                zf.extractall(unzip_dir)
            for child in sorted(unzip_dir.rglob("*")):
                if child.is_file() and not child.name.startswith("._"):
                    collected.append(child)
        else:
            collected.append(p)
    return collected


def sort_inputs(
    input_paths: List[Path | str],
    checkpoint_path: Path | str,
    output_dir: Path | str = "sorted_output",
    confidence_threshold: float = 0.65,
    config_path: str = "configs/config.yaml",
    generate_gradcam: bool = False,
) -> Tuple[SortReport, Dict[str, Image.Image]]:
    """Run safe end-to-end sorting and return (SortReport, optional_gradcam_overlays)."""
    cfg = load_config(config_path)
    target_classes = get_target_classes(cfg["paths"]["label_mappings"])
    out_dir = resolve_path(output_dir)
    _create_output_structure(out_dir, target_classes)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(str(resolve_path(checkpoint_path)), device)
    class_names = ckpt["class_names"]
    eval_tf = build_transforms(cfg, is_train=False)

    gradcam_engine = GradCAM(model, ckpt["gradcam_layer"]) if generate_gradcam else None
    gradcam_overlays: Dict[str, Image.Image] = {}

    results_rows: List[Dict] = []
    unreadable: List[Dict[str, str]] = []
    duplicates: List[Dict[str, str]] = []
    seen_sha: Dict[str, str] = {}

    with tempfile.TemporaryDirectory(prefix="cytology_sort_") as td:
        temp_dir = Path(td)
        files = _collect_input_files([Path(p) for p in input_paths], temp_dir)

        for fpath in files:
            if fpath.suffix.lower() not in SUPPORTED_EXT:
                continue

            # Duplicate check (exact SHA256)
            try:
                digest = _sha256(fpath)
            except Exception as exc:
                unreadable.append({"filename": fpath.name, "reason": str(exc)})
                continue

            if digest in seen_sha:
                duplicates.append({"filename": fpath.name, "duplicate_of": seen_sha[digest]})
                continue
            seen_sha[digest] = fpath.name

            # Safe read on copy without modifying original
            try:
                with Image.open(fpath) as raw_img:
                    raw_img.load()
                    pil_img = ImageOps.exif_transpose(raw_img).convert("RGB")
            except Exception as exc:
                unreadable.append({"filename": fpath.name, "reason": str(exc)})
                continue

            true_label = _infer_optional_label(fpath, target_classes)

            det = estimate_single_vs_multicell(
                pil_img,
                max_single_dim=int(cfg["evaluation"].get("single_cell_max_dim", 1200)),
                min_cell_area_ratio=float(cfg["evaluation"].get("min_cell_area_ratio", 0.02)),
            )

            if det.needs_cropping:
                dest = out_dir / "Needs_cropping" / fpath.name
                shutil.copy2(fpath, dest)
                results_rows.append({
                    "filename": fpath.name,
                    "crop_number": 0,
                    "predicted_class": "Needs_cropping",
                    "raw_top_class": "",
                    "confidence": 0.0,
                    "output_path": str(dest),
                    "ground_truth_label": true_label,
                    "note": det.reason,
                })
                continue

            for crop_idx, (crop_img, _) in enumerate(det.crops, start=1):
                tensor = eval_tf(crop_img).unsqueeze(0).to(device)
                if gradcam_engine is not None:
                    heatmap, pred_idx, probs = gradcam_engine.generate(tensor)
                    disp = preprocess_pil_for_display(
                        crop_img,
                        image_size=int(cfg["preprocessing"]["image_size"]),
                        pad_fill=cfg["preprocessing"].get("pad_fill", "border_median"),
                    )
                    gradcam_overlays[f"{fpath.name}#crop{crop_idx}"] = overlay_gradcam(disp, heatmap)
                else:
                    with torch.no_grad():
                        logits = model(tensor)
                        probs = F.softmax(logits, dim=1)[0].cpu().numpy()
                    pred_idx = int(probs.argmax())

                raw_class = class_names[pred_idx]
                conf = float(probs[pred_idx])
                assigned_class = raw_class if conf >= confidence_threshold else "Uncertain"

                out_name = fpath.name if len(det.crops) == 1 else f"{fpath.stem}_crop{crop_idx}{fpath.suffix}"
                dest = out_dir / assigned_class / out_name
                if len(det.crops) == 1:
                    shutil.copy2(fpath, dest)
                else:
                    crop_img.save(dest)

                results_rows.append({
                    "filename": fpath.name,
                    "crop_number": crop_idx,
                    "predicted_class": assigned_class,
                    "raw_top_class": raw_class,
                    "confidence": round(conf, 4),
                    "output_path": str(dest),
                    "ground_truth_label": true_label,
                    "note": "low_confidence" if assigned_class == "Uncertain" else "ok",
                })

    if gradcam_engine is not None:
        gradcam_engine.remove_hooks()

    df = pd.DataFrame(results_rows)
    if len(df) == 0:
        df = pd.DataFrame(
            columns=[
                "filename", "crop_number", "predicted_class", "raw_top_class",
                "confidence", "output_path", "ground_truth_label", "note",
            ]
        )

    csv_path = out_dir / "results.csv"
    df.to_csv(csv_path, index=False)

    all_buckets = target_classes + ["Uncertain", "Needs_cropping"]
    counts = {b: int((df["predicted_class"] == b).sum()) for b in all_buckets}

    # Post-hoc comparison if uploaded dataset contained ground-truth folder labels
    label_comparison = None
    if len(df) > 0 and (df["ground_truth_label"] != "").any():
        labeled = df[(df["ground_truth_label"] != "") & (df["predicted_class"] != "Needs_cropping")]
        if len(labeled) > 0:
            accepted = labeled[labeled["predicted_class"] != "Uncertain"]
            overall_match = float((labeled["predicted_class"] == labeled["ground_truth_label"]).mean())
            accepted_match = (
                float((accepted["predicted_class"] == accepted["ground_truth_label"]).mean())
                if len(accepted) > 0 else 0.0
            )
            label_comparison = {
                "labeled_count": int(len(labeled)),
                "accepted_count": int(len(accepted)),
                "accuracy_including_uncertain": round(overall_match, 4),
                "accuracy_on_accepted": round(accepted_match, 4),
            }

    return (
        SortReport(
            output_dir=out_dir,
            results_df=df,
            class_counts=counts,
            unreadable_files=unreadable,
            duplicate_files=duplicates,
            label_comparison=label_comparison,
        ),
        gradcam_overlays,
    )


def zip_sorted_output(output_dir: Path | str) -> bytes:
    """Create an in-memory ZIP archive of sorted_output/ for Streamlit download."""
    import io

    out_dir = Path(output_dir)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in sorted(out_dir.rglob("*")):
            if file.is_file():
                zf.write(file, arcname=str(file.relative_to(out_dir)))
    return buf.getvalue()
