"""Evaluation, safety audit (abnormal predicted as NILM), threshold calibration, and plots.

Produces under outputs/evaluation/:
  - evaluation_results.json          (all models: P/R/F1, accuracy, confusion matrix, safety metrics)
  - confusion_matrix_<model>.png
  - model_comparison.png
  - threshold_calibration.json       (recommended confidence threshold from validation split)
  - training_curves.png
  - external_evaluation.json         (if data/processed/external_test.csv exists)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from .config import ensure_dir, get_abnormal_classes, load_config, resolve_path
from .dataset import CytologyDataset
from .models import load_checkpoint
from .transforms import build_transforms


def predict_dataframe(
    model: torch.nn.Module,
    df: pd.DataFrame,
    class_names: List[str],
    cfg: Dict,
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    tf = build_transforms(cfg, is_train=False)
    ds = CytologyDataset(df, class_to_idx, transform=tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    all_probs = []
    all_targets = []
    model.eval()
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_targets.extend(targets.numpy().tolist())

    probs_arr = np.concatenate(all_probs, axis=0)
    preds_arr = probs_arr.argmax(axis=1)
    targets_arr = np.array(all_targets, dtype=np.int64)
    return targets_arr, preds_arr, probs_arr


def calibrate_threshold(
    targets: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
    target_accepted_acc: float = 0.90,
) -> Dict:
    """Pick the lowest confidence threshold on validation data meeting target accepted accuracy."""
    confs = probs.max(axis=1)
    best_thresh = 0.65
    best_coverage = 0.0
    best_acc = 0.0
    curve = []

    for thr in np.linspace(0.30, 0.95, 14):
        mask = confs >= thr
        coverage = float(mask.mean())
        acc = float((preds[mask] == targets[mask]).mean()) if mask.any() else 0.0
        curve.append({
            "threshold": round(float(thr), 2),
            "coverage": round(coverage, 4),
            "accepted_accuracy": round(acc, 4),
            "sent_to_uncertain": int((~mask).sum()),
        })
        if mask.any() and acc >= target_accepted_acc and coverage > best_coverage:
            best_thresh = float(thr)
            best_coverage = coverage
            best_acc = acc

    if best_coverage == 0.0:
        # Fallback: pick threshold maximizing accepted accuracy while keeping >=50% coverage
        viable = [c for c in curve if c["coverage"] >= 0.50]
        pick = max(viable, key=lambda c: c["accepted_accuracy"]) if viable else curve[len(curve) // 2]
        best_thresh = pick["threshold"]
        best_coverage = pick["coverage"]
        best_acc = pick["accepted_accuracy"]

    return {
        "recommended_threshold": round(best_thresh, 2),
        "val_coverage": round(best_coverage, 4),
        "val_accepted_accuracy": round(best_acc, 4),
        "target_accepted_accuracy": target_accepted_acc,
        "curve": curve,
    }


def compute_safety_audit(
    df: pd.DataFrame,
    targets: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
    class_names: List[str],
    abnormal_classes: List[str],
) -> Dict:
    """Highlight clinically critical false negatives: abnormal cells predicted as NILM."""
    nilm_idx = class_names.index("NILM")
    abnormal_idxs = {class_names.index(c) for c in abnormal_classes if c in class_names}

    total_abnormal = 0
    fn_cases = []
    for i in range(len(targets)):
        if int(targets[i]) in abnormal_idxs:
            total_abnormal += 1
            if int(preds[i]) == nilm_idx:
                fn_cases.append({
                    "filename": str(df.iloc[i]["filename"]),
                    "true_class": class_names[int(targets[i])],
                    "predicted_class": "NILM",
                    "confidence": round(float(probs[i, nilm_idx]), 4),
                    "original_label": str(df.iloc[i].get("original_label", "")),
                })

    fn_rate = (len(fn_cases) / total_abnormal) if total_abnormal > 0 else 0.0
    return {
        "total_abnormal_samples": total_abnormal,
        "abnormal_predicted_as_nilm_count": len(fn_cases),
        "abnormal_predicted_as_nilm_rate": round(fn_rate, 4),
        "abnormal_sensitivity": round(1.0 - fn_rate, 4),
        "examples": fn_cases[:25],
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: List[str],
    title: str,
    save_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_yticklabels(labels)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            ax.text(
                j, i, str(val),
                ha="center", va="center",
                color="white" if val > thresh else "#0f172a",
                fontsize=11, fontweight="bold",
            )
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_model_comparison(model_metrics: List[Dict], save_path: Path) -> None:
    names = [m["model_label"] for m in model_metrics]
    accs = [m["test_accuracy"] for m in model_metrics]
    f1s = [m["test_macro_f1"] for m in model_metrics]
    sens = [m["safety_audit"]["abnormal_sensitivity"] for m in model_metrics]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    b1 = ax.bar(x - w, accs, w, label="Test Accuracy", color="#2563eb")
    b2 = ax.bar(x, f1s, w, label="Macro F1", color="#059669")
    b3 = ax.bar(x + w, sens, w, label="Abnormal Sensitivity", color="#dc2626")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=8.5, xytext=(0, 3), textcoords="offset points")

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Transfer Learning Model Comparison (Test Set)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_training_curves(training_summary: Dict, save_path: Path) -> None:
    models = training_summary.get("models", [])
    if not models:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for m in models:
        hist = m["history"]
        ep = [h["epoch"] for h in hist]
        axes[0].plot(ep, [h["val_loss"] for h in hist], marker="o", markersize=3, label=m["model_label"])
        axes[1].plot(ep, [h["val_macro_f1"] for h in hist], marker="o", markersize=3, label=m["model_label"])
    axes[0].set_title("Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].set_title("Validation Macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained cervical cytology classifiers.")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    eval_dir = ensure_dir(cfg["paths"]["evaluation_dir"])
    abnormal_classes = get_abnormal_classes(cfg["paths"]["label_mappings"])

    val_df = pd.read_csv(proc_dir / "val.csv")
    test_df = pd.read_csv(proc_dir / "test.csv")

    ckpts = sorted(models_dir.glob("*_best.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No model checkpoints found in {models_dir}. Run python -m src.train first.")

    model_results = []
    best_model_entry = None
    best_f1 = -1.0

    for ckpt_path in ckpts:
        model, ckpt = load_checkpoint(str(ckpt_path), device)
        class_names = ckpt["class_names"]
        active_labels = sorted(
            set(test_df["target_label"].unique()) | set(val_df["target_label"].unique()),
            key=lambda c: class_names.index(c),
        )
        active_idxs = [class_names.index(c) for c in active_labels]

        val_y, val_p, val_probs = predict_dataframe(model, val_df, class_names, cfg, device)
        test_y, test_p, test_probs = predict_dataframe(model, test_df, class_names, cfg, device)

        report = classification_report(
            test_y,
            test_p,
            labels=active_idxs,
            target_names=active_labels,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(test_y, test_p, labels=active_idxs)
        test_acc = float((test_y == test_p).mean())
        test_macro_f1 = float(f1_score(test_y, test_p, labels=active_idxs, average="macro", zero_division=0))

        safety = compute_safety_audit(test_df, test_y, test_p, test_probs, class_names, abnormal_classes)
        calib = calibrate_threshold(
            val_y, val_p, val_probs, target_accepted_acc=float(cfg["evaluation"]["target_accepted_accuracy"])
        )

        cm_path = eval_dir / f"confusion_matrix_{ckpt['model_name']}.png"
        plot_confusion_matrix(
            cm,
            active_labels,
            f"{ckpt['model_label']} — Test Confusion Matrix (Acc={test_acc:.3f}, F1={test_macro_f1:.3f})",
            cm_path,
        )

        entry = {
            "model_name": ckpt["model_name"],
            "model_label": ckpt["model_label"],
            "checkpoint_path": str(ckpt_path),
            "active_classes": active_labels,
            "test_accuracy": round(test_acc, 4),
            "test_macro_f1": round(test_macro_f1, 4),
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "confusion_matrix_plot": str(cm_path),
            "safety_audit": safety,
            "threshold_calibration": calib,
        }
        model_results.append(entry)
        print(
            f"[eval] {ckpt['model_label']}: acc={test_acc:.4f} macro_f1={test_macro_f1:.4f} | "
            f"abnormal->NILM={safety['abnormal_predicted_as_nilm_count']}/{safety['total_abnormal_samples']} "
            f"(sens={safety['abnormal_sensitivity']:.4f}) | rec_thr={calib['recommended_threshold']}"
        )

        if test_macro_f1 > best_f1:
            best_f1 = test_macro_f1
            best_model_entry = entry

    plot_model_comparison(model_results, eval_dir / "model_comparison.png")

    ts_path = eval_dir / "training_summary.json"
    if ts_path.exists():
        with ts_path.open("r", encoding="utf-8") as f:
            plot_training_curves(json.load(f), eval_dir / "training_curves.png")

    with (eval_dir / "evaluation_results.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "best_model": best_model_entry["model_name"],
                "best_model_label": best_model_entry["model_label"],
                "models": model_results,
            },
            f,
            indent=2,
        )

    with (eval_dir / "threshold_calibration.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": best_model_entry["model_name"],
                "model_label": best_model_entry["model_label"],
                **best_model_entry["threshold_calibration"],
            },
            f,
            indent=2,
        )

    # Optional external dataset evaluation if held out
    ext_csv = proc_dir / "external_test.csv"
    if ext_csv.exists():
        ext_df = pd.read_csv(ext_csv)
        if len(ext_df) > 0:
            model, ckpt = load_checkpoint(best_model_entry["checkpoint_path"], device)
            ey, ep, eprobs = predict_dataframe(model, ext_df, ckpt["class_names"], cfg, device)
            ext_safety = compute_safety_audit(ext_df, ey, ep, eprobs, ckpt["class_names"], abnormal_classes)
            ext_acc = float((ey == ep).mean())
            with (eval_dir / "external_evaluation.json").open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "model_name": ckpt["model_name"],
                        "external_samples": len(ext_df),
                        "external_accuracy": round(ext_acc, 4),
                        "safety_audit": ext_safety,
                    },
                    f,
                    indent=2,
                )
            print(f"[external] {len(ext_df)} samples | acc={ext_acc:.4f}")

    print(f"\n[best] {best_model_entry['model_label']} -> saved reports to {eval_dir}")


if __name__ == "__main__":
    main()
