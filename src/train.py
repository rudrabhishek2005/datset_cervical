"""PyTorch transfer learning trainer comparing EfficientNet-B0, ResNet-50, and ConvNeXt-Tiny.

Features:
  - Mixed precision (AMP fp16) for fast training on 4GB+ GPUs
  - Inverse-frequency class weights + optional WeightedRandomSampler
  - Label smoothing, AdamW, CosineAnnealingLR, early stopping on val macro-F1
  - Saves best checkpoint per architecture + comparison history JSON
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from .config import ensure_dir, get_target_classes, load_config, resolve_path
from .dataset import CytologyDataset, build_weighted_sampler, compute_class_weights
from .models import build_model
from .transforms import build_transforms


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = True,
) -> Tuple[float, float, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    all_preds: List[int] = []
    all_targets: List[int] = []

    amp_enabled = use_amp and device.type == "cuda"
    context = torch.enable_grad() if is_train else torch.no_grad()

    with context:
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train:
                if scaler is not None and amp_enabled:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1).detach().cpu().numpy()
            all_preds.extend(preds.tolist())
            all_targets.extend(targets.detach().cpu().numpy().tolist())

    avg_loss = total_loss / max(len(loader.dataset), 1)
    acc = float(np.mean(np.array(all_preds) == np.array(all_targets)))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1


def train_single_model(
    model_name: str,
    model_label: str,
    cfg: Dict,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    class_names: List[str],
    device: torch.device,
    epochs_override: int | None = None,
) -> Dict:
    tr = cfg["training"]
    epochs = int(epochs_override if epochs_override is not None else tr["epochs"])
    batch_size = int(tr["batch_size"])
    lr = float(tr["learning_rate"])
    wd = float(tr["weight_decay"])
    dropout = float(tr.get("dropout", 0.3))
    patience = int(tr.get("early_stopping_patience", 5))
    use_amp = bool(tr.get("use_amp", True))
    num_workers = int(tr.get("num_workers", 2))
    label_smoothing = float(tr.get("label_smoothing", 0.05))

    class_to_idx = {c: i for i, c in enumerate(class_names)}
    train_tf = build_transforms(cfg, is_train=True)
    val_tf = build_transforms(cfg, is_train=False)

    train_ds = CytologyDataset(train_df, class_to_idx, transform=train_tf)
    val_ds = CytologyDataset(val_df, class_to_idx, transform=val_tf)

    if tr.get("use_weighted_sampler", True):
        sampler = build_weighted_sampler(train_ds.labels, len(class_names))
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model, gradcam_layer = build_model(model_name, num_classes=len(class_names), pretrained=True, dropout=dropout)
    model = model.to(device)

    class_weights = None
    if tr.get("use_class_weights", True):
        class_weights = compute_class_weights(train_ds.labels, len(class_names), device=device)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.01)
    scaler = torch.amp.GradScaler(device.type) if (use_amp and device.type == "cuda") else None

    models_dir = ensure_dir(cfg["paths"]["models_dir"])
    ckpt_path = models_dir / f"{model_name}_best.pt"

    best_f1 = -1.0
    best_epoch = 0
    bad_epochs = 0
    history: List[Dict] = []

    print(f"\n=== Training {model_label} ({model_name}) on {device} for {epochs} epochs ===")
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc, tr_f1 = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer, scaler=scaler, use_amp=use_amp
        )
        va_loss, va_acc, va_f1 = run_epoch(
            model, val_loader, criterion, device, optimizer=None, scaler=None, use_amp=use_amp
        )
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": round(tr_loss, 4),
            "train_acc": round(tr_acc, 4),
            "train_macro_f1": round(tr_f1, 4),
            "val_loss": round(va_loss, 4),
            "val_acc": round(va_acc, 4),
            "val_macro_f1": round(va_f1, 4),
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} tr_f1={tr_f1:.4f} | "
            f"va_loss={va_loss:.4f} va_acc={va_acc:.4f} va_f1={va_f1:.4f}"
        )

        if va_f1 > best_f1:
            best_f1 = va_f1
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "model_name": model_name,
                    "model_label": model_label,
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "gradcam_layer": gradcam_layer,
                    "dropout": dropout,
                    "image_size": int(cfg["preprocessing"]["image_size"]),
                    "pad_fill": cfg["preprocessing"].get("pad_fill", "border_median"),
                    "mean": cfg["preprocessing"].get("mean", [0.485, 0.456, 0.406]),
                    "std": cfg["preprocessing"].get("std", [0.229, 0.224, 0.225]),
                    "best_val_macro_f1": float(best_f1),
                    "best_val_acc": float(va_acc),
                    "best_epoch": best_epoch,
                },
                ckpt_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"[early-stop] No val macro-F1 improvement for {patience} epochs.")
                break

    elapsed = round(time.time() - t0, 1)
    print(f"[done] {model_label}: best val macro-F1={best_f1:.4f} @ epoch {best_epoch} ({elapsed}s) -> {ckpt_path}")

    return {
        "model_name": model_name,
        "model_label": model_label,
        "checkpoint_path": str(ckpt_path),
        "best_val_macro_f1": round(best_f1, 4),
        "best_epoch": best_epoch,
        "elapsed_seconds": elapsed,
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & compare cervical cytology classifiers.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--models", nargs="+", default=None, help="Subset of model names to train.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg["project"]["seed"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    train_df = pd.read_csv(proc_dir / "train.csv")
    val_df = pd.read_csv(proc_dir / "val.csv")

    all_target_classes = get_target_classes(cfg["paths"]["label_mappings"])
    # Preserve canonical 8-class order while tracking which classes are present in training
    present_classes = sorted(
        set(train_df["target_label"].unique()) | set(val_df["target_label"].unique()),
        key=lambda c: all_target_classes.index(c),
    )
    print(f"[train] Active classes in this dataset: {present_classes} (canonical 8-class space: {all_target_classes})")

    model_specs = cfg["training"]["models"]
    if args.models:
        wanted = {m.lower() for m in args.models}
        model_specs = [m for m in model_specs if m["name"].lower() in wanted]

    results = []
    for spec in model_specs:
        res = train_single_model(
            model_name=spec["name"],
            model_label=spec["label"],
            cfg=cfg,
            train_df=train_df,
            val_df=val_df,
            class_names=all_target_classes,
            device=device,
            epochs_override=args.epochs,
        )
        results.append(res)

    eval_dir = ensure_dir(cfg["paths"]["evaluation_dir"])
    summary_path = eval_dir / "training_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "device": str(device),
                "active_classes": present_classes,
                "canonical_classes": all_target_classes,
                "models": results,
            },
            f,
            indent=2,
        )

    best = max(results, key=lambda r: r["best_val_macro_f1"])
    print(f"\n[winner] Best validation model: {best['model_label']} (val macro-F1={best['best_val_macro_f1']:.4f})")
    print(f"[saved] {summary_path}")


if __name__ == "__main__":
    main()
