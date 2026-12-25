# System Architecture — Cervical Cytology Single-Cell Classifier & Sorter

> **Disclaimer:** **RESEARCH TOOL ONLY — NOT FOR CLINICAL DIAGNOSIS OR PATIENT CARE.**
> This system is designed exclusively for academic research, benchmarking, and educational use.

---

## 1. End-to-End System Architecture

```mermaid
flowchart TB
    subgraph D["1. Data Sources (Open & Gated)"]
        HC["HiCervix (40,229 cells, 29 classes)\nZenodo 11081816 [Access Request]"]
        SP["SIPaKMeD (4,049 cells, 5 classes)\nUoI Official .7z Mirrors"]
        HV["Herlev (917 cells, 7 classes)\nMDE-Lab smear2005.zip"]
        SEG["Segmentation Only\nCx22 (+LLPC images) / APACS23 (OSF)"]
    end

    subgraph P["2. Preprocessing & Split Pipeline (src/preprocess.py)"]
        CORR["Integrity Check\n(PIL verify & load)"]
        DEDUP["Deduplication\n(SHA-256 + Perceptual Hash)"]
        MAP["Bethesda Label Mapping\n(configs/label_mappings.yaml)"]
        SPLIT["Group / Stratified Split\n(70% train / 15% val / 15% test\n+ optional external_test)"]
    end

    subgraph T["3. Transfer Learning Benchmark (src/train.py)"]
        AUG["Train-Only Augmentations\n(Flips, Rotation ±20°, ColorJitter)"]
        PAD["Deterministic RGB + SquarePad\n(Border Median) + Resize 224×224"]
        IMB["Class Imbalance Handling\n(WeightedRandomSampler + Class Weights)"]
        EFF["EfficientNet-B0"]
        RES["ResNet-50"]
        CNX["ConvNeXt-Tiny"]
        CKPT[("Best Checkpoints\noutputs/models/*_best.pt")]
    end

    subgraph E["4. Evaluation & Safety Audit (src/evaluate.py)"]
        MET["Per-Class Precision / Recall / F1\n& Confusion Matrices"]
        FN["Safety Audit\n(Abnormal → NILM False Negatives)"]
        THR["Validation Threshold Calibration\n(threshold_calibration.json)"]
        CAM["Grad-CAM Heatmaps\n(src/gradcam.py)"]
    end

    subgraph S["5. Safe Sorting Engine & UI (src/sorter.py, app.py)"]
        IN["User Input\nJPG / PNG / BMP / TIFF / Folder / ZIP"]
        UI["Streamlit Web App (app.py)\n+ CLI (src/sort_cli.py)"]
        OUT["sorted_output/\n8 Class Folders + Uncertain/ +\nNeeds_cropping/ + results.csv"]
        ZIP["Downloadable sorted_output.zip"]
    end

    HC & SP & HV --> CORR --> DEDUP --> MAP --> SPLIT
    SEG -. "Optional Future Segmenter" .-> UI
    SPLIT --> AUG --> PAD --> IMB
    IMB --> EFF & RES & CNX --> CKPT
    CKPT --> MET & FN & THR & CAM
    CKPT --> UI
    THR --> UI
    IN --> UI --> OUT --> ZIP
```

---

## 2. Dataset Preprocessing & Deduplication Flow

```mermaid
flowchart LR
    A["Raw Dataset Folders\n(data/raw/)"] --> B{"Ignore Masks\n(*-d.bmp, *mask*)"}
    B --> C["PIL Verify & Load\n(Corrupt → corrupted_files.csv)"]
    C --> D["SHA-256 Exact Check\n(Duplicate → duplicates.csv)"]
    D --> E["pHash Near-Duplicate Check\nHamming dist ≤ 4"]
    E --> F["Map to 8 Target Classes\nNILM, ASC-US, LSIL, ASC-H,\nHSIL, SCC, Glandular, Other"]
    F --> G["Split CSVs\ntrain.csv / val.csv / test.csv\n(+ external_test.csv)"]
```

**Why Border-Median Square Padding?**
Cervical cells vary widely in aspect ratio. Stretching an elongated cell directly to `224×224` distorts nuclear-to-cytoplasmic (N/C) ratio — a primary diagnostic feature in Bethesda cytology. `SquarePad(fill_mode="border_median")` preserves geometry without introducing harsh black borders.

---

## 3. Safe Image Sorting & Abstention Workflow

```mermaid
flowchart TD
    START["Upload / Input:\nJPG, JPEG, PNG, BMP, TIFF, Folder, or ZIP"] --> UNZIP["Extract ZIP to Temp Dir\n(Originals Never Touched)"]
    UNZIP --> HASH{"Exact Duplicate\n(SHA-256)?"}
    HASH -- Yes --> LOGDUP["Skip & Record in\nDuplicate List"]
    HASH -- No --> READ{"Readable Image?"}
    READ -- No --> LOGERR["Skip & Record in\nUnreadable List"]
    READ -- Yes --> OPT["Detect Optional Folder Label\n(Stored for Post-Hoc Compare Only)"]
    OPT --> MULTI{"Single Cell or\nMulti-Cell / Oversized?"}
    MULTI -- "Multi-Cell / Oversized\n(No Segmenter Loaded)" --> NC["Copy to\nsorted_output/Needs_cropping/"]
    MULTI -- "Single Cell" --> TEMP["Preprocess Temporary Copy\n(RGB → SquarePad → 224×224 → Normalize)\nNo Augmentation"]
    TEMP --> INF["PyTorch Model Inference\n+ Softmax Confidence\n+ Optional Grad-CAM"]
    INF --> CONF{"Confidence ≥\nThreshold?"}
    CONF -- No --> UNC["Copy to\nsorted_output/Uncertain/"]
    CONF -- Yes --> CLS["Copy to\nsorted_output/<Class>/"]
    NC & UNC & CLS --> CSV["Append Row to\nsorted_output/results.csv"]
    CSV --> DONE["Show Counts, Grad-CAM,\nOptional Label Compare & ZIP Download"]
```

---

## 4. Model Comparison & Interpretability Architecture

```mermaid
flowchart LR
    X["Input Tensor\n(B, 3, 224, 224)"] --> B1["EfficientNet-B0\n(Grad-CAM: features.8)"]
    X --> B2["ResNet-50\n(Grad-CAM: layer4)"]
    X --> B3["ConvNeXt-Tiny\n(Grad-CAM: features.7)"]
    B1 & B2 & B3 --> HEAD["Dropout(0.3) → Linear(D, 8)"]
    HEAD --> LOSS["CrossEntropyLoss\n(Class Weights + Label Smoothing 0.05)"]
    HEAD --> SOFT["Softmax Probabilities\n(8 Canonical TBS Classes)"]
    B1 & B2 & B3 -. "Forward/Backward Hooks" .-> GC["Grad-CAM Heatmap\nOverlay on Padded RGB"]
```

All three architectures share the **exact same 8-class canonical output head** (`NILM`, `ASC-US`, `LSIL`, `ASC-H`, `HSIL`, `SCC`, `Glandular`, `Other`). When training on a starter dataset like Herlev (which covers `NILM`, `LSIL`, and `HSIL`), the remaining class logits remain present so checkpoints stay schema-compatible with full HiCervix training.

---

## 5. Dataset & Label Mapping Architecture

| Dataset | Role | Stain | Direct Download | Target Classes Covered |
| :--- | :--- | :--- | :--- | :--- |
| **HiCervix** | Main training & eval | Pap / LBC | Restricted (Zenodo `11081816`) | All 8 (`NILM`, `ASC-US`, `LSIL`, `ASC-H`, `HSIL`, `SCC`, `Glandular`, `Other`) |
| **SIPaKMeD** | Starter / external test | Pap | Yes (UoI `.7z`, ~4.83 GB) | `NILM`, `LSIL` *(Koilocytotic flagged)*, `HSIL` *(Dyskeratotic flagged)* |
| **Herlev** | Starter / external test | Pap | Yes (MDE-Lab `.zip`, 85.17 MB) | `NILM`, `LSIL`, `HSIL` *(CIS flagged → HSIL per Bethesda)* |
| **Cx22** | Segmentation / cropping only | Pap / LBC | Masks on GitHub; images on `nachifur/LLPC` | None (cytoplasm/nucleus instance masks) |
| **APACS23** | Segmentation / cropping only | Pap | Code on GitHub; images on OSF `cka2f` | None (pixel-wise segmentation masks) |
| **CCAgT** | Separate optional experiment | **AgNOR** (do not mix) | Yes (Hugging Face `lapix/CCAgT`) | 7 object/cell labels (nuclei, clusters, leukocytes, etc.) |
| **AnnoCerv / MSCI** | Excluded | Colposcopy | — | Not single-cell cytology |

---

## 6. Module Responsibilities

| File | Responsibility |
| :--- | :--- |
| `configs/config.yaml` | Single source of truth for paths, image size, padding, augmentation, training hyperparameters, and threshold defaults |
| `configs/label_mappings.yaml` | Verified mappings from HiCervix, SIPaKMeD, and Herlev labels to the 8 canonical Bethesda-aligned classes |
| `src/download_datasets.py` | Reproducible downloader for Herlev, SIPaKMeD, Cx22 masks, and HiCervix instructions |
| `src/preprocess.py` | Integrity check, SHA-256 + pHash deduplication, label mapping, group/stratified splits, and summary JSON |
| `src/transforms.py` | RGB conversion, border-median square padding, bicubic resize, normalization, and train-only augmentations |
| `src/dataset.py` | PyTorch `Dataset`, balanced inverse-frequency class weights, and `WeightedRandomSampler` |
| `src/models.py` | Transfer learning factory for `efficientnet_b0`, `resnet50`, and `convnext_tiny` + checkpoint loader |
| `src/train.py` | Mixed-precision (`AMP fp16`) training loop, AdamW, cosine LR decay, early stopping on validation macro-F1 |
| `src/evaluate.py` | Per-class P/R/F1, confusion matrices, abnormal→`NILM` safety audit, validation threshold calibration, external eval |
| `src/gradcam.py` | Native PyTorch Grad-CAM hook engine and heatmap overlay utility |
| `src/cell_detector.py` | Single-cell vs. multi-cell detector with safe fallback to `Needs_cropping/` (hook ready for Cx22/APACS23 segmenter) |
| `src/sorter.py` | Non-destructive image/folder/ZIP sorting engine producing `sorted_output/` and `results.csv` |
| `src/sort_cli.py` | Command-line interface wrapping `src/sorter.py` |
| `app.py` | Streamlit web application with upload/sort UI, threshold slider, Grad-CAM preview grid, evaluation tab, and ZIP download |

---

## 8. Verified Benchmark Results (Herlev Test Set — 138 Held-Out Cells)

Dataset: Herlev `smear2005.zip` (917 scanned → 0 corrupted, 2 duplicates removed → **915 clean**: `640` train / `137` val / `138` test; active classes: `NILM`, `LSIL`, `HSIL`). Hardware: NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM, AMP `fp16`, 15 epochs).

| Model | Test Accuracy | Macro F1 | Abnormal → `NILM` (FN) | Abnormal Sensitivity | Recommended Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EfficientNet-B0** *(Best overall)* | **91.30%** | **0.9039** | 2 / 101 | **98.02%** | `0.85` |
| **ConvNeXt-Tiny** *(0 missed abnormals)* | **90.58%** | **0.8935** | **0 / 101** | **100.00%** | `0.95` |
| **ResNet-50** | 87.68% | 0.8730 | 6 / 101 | 94.06% | `0.95` |

### End-to-End Sorter Verification
- Verified on a mixed batch containing labeled cells, an intentional duplicate, an unreadable file (`corrupt_sample.jpg`), and an oversized image (`1600×1200`).
- **Results:** `12/12` Grad-CAM overlays generated, `1/1` duplicate caught, `1/1` corrupted file caught, `1/1` oversized image routed to `Needs_cropping/`, `2` low-confidence cells routed to `Uncertain/`, **100.0% accuracy on accepted predictions**, and downloadable `sorted_output.zip` built cleanly (380 KB).

---

## 7. Plugging In HiCervix Once Zenodo Access Is Approved

1. Request access at [Zenodo 11081816](https://zenodo.org/records/11081816).
2. Extract `train/`, `val/`, `test/` and their CSV files into `data/raw/hicervix/`.
3. Re-run preprocessing (holding Herlev out as an external test set):
   ```bash
   python -m src.preprocess --datasets hicervix herlev --external herlev
   ```
4. Re-train and evaluate:
   ```bash
   python -m src.train
   python -m src.evaluate
   ```
No code changes are required — the canonical 8-class space, checkpoints, Grad-CAM, sorter, and Streamlit app automatically adapt to all 8 classes.
