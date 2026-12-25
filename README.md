# Cervical Cytology Single-Cell Classifier & Sorter

> **Disclaimer:** **RESEARCH TOOL ONLY — NOT FOR CLINICAL DIAGNOSIS OR PATIENT CARE.**
> This software is intended strictly for academic research, benchmarking, and educational exploration.

A complete, reproducible PyTorch + Streamlit pipeline that classifies single-cell cervical cytology images into Bethesda-aligned categories (`NILM`, `ASC-US`, `LSIL`, `ASC-H`, `HSIL`, `SCC`, `Glandular`, `Other`), audits abnormal-predicted-as-normal false negatives, visualizes decisions with Grad-CAM, and safely sorts uploaded images, folders, or ZIP archives into class folders without altering originals.

---

## Project Structure

```text
├── configs/
│   ├── config.yaml              # Paths, preprocessing, augmentation, training, thresholds
│   └── label_mappings.yaml      # Verified mappings: HiCervix, SIPaKMeD, Herlev -> 8 TBS classes
├── src/
│   ├── config.py                # YAML loader & path utilities
│   ├── download_datasets.py     # Reproducible downloader (Herlev, SIPaKMeD, Cx22 masks, HiCervix guide)
│   ├── preprocess.py            # Corrupt check, SHA256 + pHash dedup, group-aware splits, manifest CSV
│   ├── transforms.py            # RGB convert, border-median square pad, resize, normalize, train aug
│   ├── dataset.py               # PyTorch Dataset, class weights, WeightedRandomSampler
│   ├── models.py                # Transfer learning factory: EfficientNet-B0, ResNet-50, ConvNeXt-Tiny
│   ├── train.py                 # AMP training loop, cosine LR, early stopping, benchmark runner
│   ├── evaluate.py              # Per-class P/R/F1, confusion matrix, safety audit, threshold calibration
│   ├── gradcam.py               # Native PyTorch Grad-CAM heatmap overlay
│   ├── cell_detector.py         # Single vs multi-cell check with safe fallback -> Needs_cropping/
│   ├── sorter.py                # Safe image/folder/ZIP sorting engine -> sorted_output/ + results.csv
│   └── sort_cli.py              # CLI wrapper for sorting
├── app.py                       # Streamlit research web app
├── ARCHITECTURE.md              # Detailed system architecture & Mermaid diagrams
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Datasets
Herlev (85.17 MB, official MDE-Lab mirror) starts immediately:
```bash
python -m src.download_datasets --datasets herlev
```
Optional larger datasets:
```bash
# SIPaKMeD (~4.83 GB across 5 .7z archives from University of Ioannina; needs 7-Zip)
python -m src.download_datasets --datasets sipakmed

# Cx22 segmentation masks only (source images live at https://github.com/nachifur/LLPC)
python -m src.download_datasets --datasets cx22

# HiCervix access instructions (Zenodo 11081816 is restricted)
python -m src.download_datasets --datasets hicervix
```

### 3. Preprocess (Dedup, Corrupt Check, Label Mapping, Splits)
```bash
python -m src.preprocess --datasets herlev
# With HiCervix once Zenodo access is approved, holding Herlev out as external test:
# python -m src.preprocess --datasets hicervix herlev --external herlev
```

### 4. Train & Compare Models (EfficientNet-B0, ResNet-50, ConvNeXt-Tiny)
```bash
python -m src.train
```

### 5. Evaluate, Audit Safety & Calibrate Confidence Threshold
```bash
python -m src.evaluate
```
Outputs are written to `outputs/evaluation/`:
- `evaluation_results.json`
- `threshold_calibration.json`
- `model_comparison.png`
- `training_curves.png`
- `confusion_matrix_<model>.png`

### 6. Sort New Images / Folders / ZIPs (CLI or Streamlit App)
```bash
# CLI
python -m src.sort_cli path/to/images_or_zip --gradcam

# Streamlit Web App
streamlit run app.py
```

Output folder structure:
```text
sorted_output/
  NILM/  ASC-US/  LSIL/  ASC-H/  HSIL/  SCC/  Glandular/  Other/
  Uncertain/  Needs_cropping/
  results.csv
```

---

## Documentation
See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the complete architecture, data-flow diagrams, label mapping rationale, safety mechanisms, and HiCervix plug-in workflow.
