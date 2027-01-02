"""Scientific Image Characterisation, Feature Analysis & Statistical Validation.

Implements Step 4 experiments on any preprocessed manifest (Herlev, SIPaKMeD,
HiCervix, and/or a custom dataset):
  1. Representative medoid image selection per class + side-by-side visual grid
  2. Visual/morphometric descriptor extraction (width, height, aspect ratio, RGB stats,
     nuclear-darkness proxy)
  3. Penultimate CNN feature extraction (EfficientNet-B0 / ResNet-50 / ConvNeXt-Tiny)
  4. Intra-class & inter-class cosine similarity matrices
  5. 2D Feature distribution plots (PCA, t-SNE, and UMAP if umap-learn is installed)
  6. Class separability metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz,
     intra-class compactness vs inter-class centroid distance)
  7. Statistical validation (Kruskal-Wallis H-test & one-way ANOVA across classes)
  8. Grad-CAM representative heatmaps per class

Outputs under outputs/characterisation/:
  - characterisation_report.json
  - representative_samples.png
  - representative_gradcam.png
  - cosine_similarity_<label_col>.png
  - feature_clusters_pca_tsne.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from torch.utils.data import DataLoader

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

from .config import ensure_dir, load_config, resolve_path
from .dataset import CytologyDataset
from .gradcam import GradCAM, overlay_gradcam
from .models import load_checkpoint
from .transforms import build_transforms, preprocess_pil_for_display


def extract_visual_descriptors(df: pd.DataFrame) -> pd.DataFrame:
    """Compute objective per-image visual/morphometric descriptors."""
    records = []
    for _, row in df.iterrows():
        p = Path(row["image_path"])
        with Image.open(p) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        # Otsu dark-foreground area proxy (nuclear/dense chromatin proportion)
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        dark_ratio = float((otsu > 0).mean())
        records.append({
            "width": w,
            "height": h,
            "aspect_ratio": round(w / max(h, 1), 4),
            "mean_r": float(rgb[:, :, 0].mean()),
            "mean_g": float(rgb[:, :, 1].mean()),
            "mean_b": float(rgb[:, :, 2].mean()),
            "intensity_std": float(gray.std()),
            "dark_area_ratio": dark_ratio,
        })
    return pd.DataFrame(records)


def extract_cnn_embeddings(
    model: nn.Module,
    model_name: str,
    df: pd.DataFrame,
    class_names: List[str],
    cfg: Dict,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    """Extract L2-normalized penultimate-layer embeddings from a trained backbone."""
    # Map target_label temporarily so CytologyDataset can load images cleanly
    tmp_df = df.copy()
    if "target_label" not in tmp_df.columns:
        tmp_df["target_label"] = class_names[0]
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    tf = build_transforms(cfg, is_train=False)
    ds = CytologyDataset(tmp_df, class_to_idx, transform=tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Hook the input to the final linear classifier layer
    captured: List[torch.Tensor] = []
    key = model_name.lower()
    if key.startswith("efficientnet"):
        hook_layer = model.classifier[1]
    elif key.startswith("resnet"):
        hook_layer = model.fc[1]
    elif key.startswith("convnext"):
        hook_layer = model.classifier[2][1]
    else:
        raise ValueError(f"Unsupported model_name for embedding extraction: {model_name}")

    def _pre_hook(module, inputs):
        captured.append(inputs[0].detach().cpu())

    handle = hook_layer.register_forward_pre_hook(_pre_hook)
    model.eval()
    with torch.no_grad():
        for imgs, _ in loader:
            _ = model(imgs.to(device))
    handle.remove()

    feats = torch.cat(captured, dim=0).numpy().astype(np.float32)
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return feats / norms


def select_medoid_representatives(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    label_col: str,
) -> Dict[str, int]:
    """Pick the sample index closest to the class centroid in embedding space."""
    reps: Dict[str, int] = {}
    labels = df[label_col].tolist()
    for cls in sorted(set(labels)):
        idxs = [i for i, l in enumerate(labels) if l == cls]
        cls_emb = embeddings[idxs]
        centroid = cls_emb.mean(axis=0, keepdims=True)
        sims = cosine_similarity(cls_emb, centroid).ravel()
        best_local = int(np.argmax(sims))
        reps[cls] = idxs[best_local]
    return reps


def compute_similarity_matrix(
    embeddings: np.ndarray,
    labels: List[str],
) -> Tuple[List[str], np.ndarray]:
    """Compute mean pairwise cosine similarity within (diag) and between (off-diag) classes."""
    classes = sorted(set(labels))
    n = len(classes)
    mat = np.zeros((n, n), dtype=np.float32)
    sim_all = cosine_similarity(embeddings)

    idx_by_cls = {c: [i for i, l in enumerate(labels) if l == c] for c in classes}
    for i, ci in enumerate(classes):
        ii = idx_by_cls[ci]
        for j, cj in enumerate(classes):
            jj = idx_by_cls[cj]
            sub = sim_all[np.ix_(ii, jj)]
            if i == j and len(ii) > 1:
                # Exclude self-similarity = 1.0 on diagonal
                mask = ~np.eye(len(ii), dtype=bool)
                mat[i, j] = float(sub[mask].mean())
            else:
                mat[i, j] = float(sub.mean())
    return classes, mat


def compute_separability_metrics(embeddings: np.ndarray, labels: List[str]) -> Dict:
    classes = sorted(set(labels))
    y = np.array([classes.index(l) for l in labels])
    sil = float(silhouette_score(embeddings, y, metric="cosine"))
    db = float(davies_bouldin_score(embeddings, y))
    ch = float(calinski_harabasz_score(embeddings, y))

    centroids = np.vstack([embeddings[y == i].mean(axis=0) for i in range(len(classes))])
    centroid_dists = 1.0 - cosine_similarity(centroids)
    off_diag = centroid_dists[~np.eye(len(classes), dtype=bool)]
    intra_dists = [
        float((1.0 - cosine_similarity(embeddings[y == i], centroids[i : i + 1])).mean())
        for i in range(len(classes))
    ]
    return {
        "silhouette_cosine": round(sil, 4),
        "davies_bouldin": round(db, 4),
        "calinski_harabasz": round(ch, 2),
        "mean_intra_class_cosine_dist": round(float(np.mean(intra_dists)), 4),
        "mean_inter_centroid_cosine_dist": round(float(off_diag.mean()), 4),
        "per_class_intra_dist": {c: round(d, 4) for c, d in zip(classes, intra_dists)},
    }


def compute_statistical_tests(
    desc_df: pd.DataFrame,
    embeddings: np.ndarray,
    labels: List[str],
) -> Dict:
    """Run Kruskal-Wallis & one-way ANOVA across classes on visual descriptors + top 3 PCs."""
    pca3 = PCA(n_components=min(3, embeddings.shape[1]), random_state=42).fit_transform(embeddings)
    test_df = desc_df.copy()
    for k in range(pca3.shape[1]):
        test_df[f"CNN_PC{k+1}"] = pca3[:, k]
    test_df["_label"] = labels

    classes = sorted(set(labels))
    results = {}
    for col in [c for c in test_df.columns if c != "_label"]:
        groups = [test_df.loc[test_df["_label"] == c, col].values for c in classes]
        h_stat, h_p = stats.kruskal(*groups)
        f_stat, f_p = stats.f_oneway(*groups)
        results[col] = {
            "kruskal_H": round(float(h_stat), 4),
            "kruskal_p": float(f"{h_p:.3e}"),
            "anova_F": round(float(f_stat), 4),
            "anova_p": float(f"{f_p:.3e}"),
            "significant_p_lt_0_001": bool(h_p < 0.001),
        }
    return results


def plot_similarity_heatmap(classes: List[str], mat: np.ndarray, title: str, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=25, ha="right", fontsize=9)
    ax.set_yticklabels(classes, fontsize=9)
    for i in range(len(classes)):
        for j in range(len(classes)):
            val = mat[i, j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    color="white" if val > 0.6 else "#0f172a", fontsize=8.5, fontweight="bold")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_clusters(
    embeddings: np.ndarray,
    labels: List[str],
    save_path: Path,
    seed: int = 42,
) -> Dict:
    classes = sorted(set(labels))
    pca = PCA(n_components=2, random_state=seed)
    p2 = pca.fit_transform(embeddings)

    tsne = TSNE(n_components=2, perplexity=min(30, max(5, len(embeddings) // 10)), random_state=seed)
    t2 = tsne.fit_transform(embeddings)

    n_panels = 3 if HAS_UMAP else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5))
    cmap = plt.get_cmap("tab10")

    panels = [
        (p2, f"PCA (Var={pca.explained_variance_ratio_.sum():.1%})"),
        (t2, "t-SNE (2D)"),
    ]
    if HAS_UMAP:
        u2 = umap.UMAP(n_components=2, random_state=seed).fit_transform(embeddings)
        panels.append((u2, "UMAP (2D)"))

    for ax, (coords, title) in zip(axes, panels):
        for i, cls in enumerate(classes):
            mask = np.array([l == cls for l in labels])
            ax.scatter(coords[mask, 0], coords[mask, 1], s=18, alpha=0.75, color=cmap(i % 10), label=cls)
        ax.set_title(title)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, loc="best")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return {
        "pca_explained_variance_ratio": [round(float(x), 4) for x in pca.explained_variance_ratio_],
        "umap_available": HAS_UMAP,
    }


def plot_representatives_and_gradcam(
    df: pd.DataFrame,
    reps: Dict[str, int],
    model: nn.Module,
    gradcam_layer: str,
    cfg: Dict,
    device: torch.device,
    out_dir: Path,
) -> None:
    classes = list(reps.keys())
    n = len(classes)
    eval_tf = build_transforms(cfg, is_train=False)
    gc = GradCAM(model, gradcam_layer)

    fig_raw, axes_raw = plt.subplots(1, n, figsize=(3.2 * n, 3.6))
    fig_cam, axes_cam = plt.subplots(1, n, figsize=(3.2 * n, 3.6))
    if n == 1:
        axes_raw = [axes_raw]
        axes_cam = [axes_cam]

    for ax_r, ax_c, cls in zip(axes_raw, axes_cam, classes):
        row = df.iloc[reps[cls]]
        with Image.open(row["image_path"]) as im:
            rgb = im.convert("RGB")
        disp = preprocess_pil_for_display(
            rgb,
            image_size=int(cfg["preprocessing"]["image_size"]),
            pad_fill=cfg["preprocessing"].get("pad_fill", "border_median"),
        )
        tensor = eval_tf(rgb).unsqueeze(0).to(device)
        heatmap, _, probs = gc.generate(tensor)
        overlay = overlay_gradcam(disp, heatmap)

        ax_r.imshow(disp)
        ax_r.set_title(f"{cls}\n{row['filename']}", fontsize=8)
        ax_r.axis("off")

        ax_c.imshow(overlay)
        ax_c.set_title(f"{cls} Grad-CAM\nconf={probs.max():.2f}", fontsize=8)
        ax_c.axis("off")

    gc.remove_hooks()
    fig_raw.tight_layout()
    fig_cam.tight_layout()
    fig_raw.savefig(out_dir / "representative_samples.png", dpi=150)
    fig_cam.savefig(out_dir / "representative_gradcam.png", dpi=150)
    plt.close(fig_raw)
    plt.close(fig_cam)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run scientific image characterisation & validation.")
    parser.add_argument("--manifest", default="data/processed/manifest.csv")
    parser.add_argument("--checkpoint", default="outputs/models/efficientnet_b0_best.pt")
    parser.add_argument("--label-col", default="original_label", choices=["original_label", "target_label"])
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--out-dir", default="outputs/characterisation")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = ensure_dir(args.out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(resolve_path(args.manifest))
    model, ckpt = load_checkpoint(str(resolve_path(args.checkpoint)), device)

    print(f"[characterise] Loaded {len(df)} images from {args.manifest} | label_col={args.label_col}")
    desc_df = extract_visual_descriptors(df)
    embeddings = extract_cnn_embeddings(
        model, ckpt["model_name"], df, ckpt["class_names"], cfg, device
    )

    labels = df[args.label_col].tolist()
    reps = select_medoid_representatives(df, embeddings, args.label_col)
    classes, sim_mat = compute_similarity_matrix(embeddings, labels)
    sep = compute_separability_metrics(embeddings, labels)
    stat_tests = compute_statistical_tests(desc_df, embeddings, labels)

    plot_similarity_heatmap(
        classes, sim_mat,
        f"Mean Cosine Similarity ({args.label_col}, {ckpt['model_label']})",
        out_dir / f"cosine_similarity_{args.label_col}.png",
    )
    cluster_meta = plot_clusters(
        embeddings, labels, out_dir / f"feature_clusters_{args.label_col}.png", seed=int(cfg["project"]["seed"])
    )
    plot_representatives_and_gradcam(
        df, reps, model, ckpt["gradcam_layer"], cfg, device, out_dir
    )

    # Per-class visual descriptor summary
    merged = pd.concat([df[[args.label_col]].reset_index(drop=True), desc_df], axis=1)
    class_stats = merged.groupby(args.label_col).agg(["mean", "std"]).round(3).to_dict()

    report = {
        "manifest": args.manifest,
        "checkpoint": args.checkpoint,
        "model_label": ckpt["model_label"],
        "label_column": args.label_col,
        "num_samples": len(df),
        "classes": classes,
        "representative_medoids": {
            c: {
                "filename": str(df.iloc[idx]["filename"]),
                "image_path": str(df.iloc[idx]["image_path"]),
                "target_label": str(df.iloc[idx]["target_label"]),
            }
            for c, idx in reps.items()
        },
        "cosine_similarity_matrix": {
            "classes": classes,
            "matrix": np.round(sim_mat, 4).tolist(),
        },
        "separability_metrics": sep,
        "statistical_tests": stat_tests,
        "cluster_meta": cluster_meta,
    }
    with (out_dir / f"characterisation_{args.label_col}.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[characterise] Separability: {sep}")
    print(f"[characterise] Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
