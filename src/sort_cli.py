"""Command-line interface for sorting images, folders, or ZIP archives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config, resolve_path
from .sorter import sort_inputs


def main() -> None:
    cfg = load_config("configs/config.yaml")
    eval_dir = resolve_path(cfg["paths"]["evaluation_dir"])

    default_ckpt = None
    eval_json = eval_dir / "evaluation_results.json"
    if eval_json.exists():
        data = json.loads(eval_json.read_text(encoding="utf-8"))
        best_name = data.get("best_model")
        if best_name:
            cand = resolve_path(cfg["paths"]["models_dir"]) / f"{best_name}_best.pt"
            if cand.exists():
                default_ckpt = str(cand)

    default_thr = float(cfg["evaluation"]["default_confidence_threshold"])
    calib_json = eval_dir / "threshold_calibration.json"
    if calib_json.exists():
        default_thr = float(json.loads(calib_json.read_text(encoding="utf-8")).get("recommended_threshold", default_thr))

    parser = argparse.ArgumentParser(description="Sort cervical cytology images into class folders.")
    parser.add_argument("inputs", nargs="+", help="Image files, folders, or ZIP archives.")
    parser.add_argument("--checkpoint", default=default_ckpt, required=(default_ckpt is None))
    parser.add_argument("--output-dir", default=cfg["paths"]["sorted_output_dir"])
    parser.add_argument("--threshold", type=float, default=default_thr)
    parser.add_argument("--gradcam", action="store_true", help="Compute Grad-CAM heatmaps.")
    args = parser.parse_args()

    report, _ = sort_inputs(
        input_paths=[Path(p) for p in args.inputs],
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        confidence_threshold=args.threshold,
        generate_gradcam=args.gradcam,
    )

    print(f"\n=== Sorting Complete -> {report.output_dir} ===")
    print("Counts per folder:")
    for k, v in report.class_counts.items():
        if v > 0:
            print(f"  {k}: {v}")
    print(f"Unreadable files: {len(report.unreadable_files)}")
    print(f"Duplicates skipped: {len(report.duplicate_files)}")
    if report.label_comparison:
        print(f"Post-hoc label comparison: {report.label_comparison}")
    print(f"CSV saved: {report.output_dir / 'results.csv'}")


if __name__ == "__main__":
    main()
