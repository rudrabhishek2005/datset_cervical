# Scientific Image Characterisation, Class Comparison & Validation Report

> **Integrity Notice:** Per strict scientific reporting standards, this report presents **only directly measured experimental results** from datasets currently present and executed in this workspace (**Dataset 1: Herlev**, 915 clean images). **Dataset 2 (SIPaKMeD)**, **Dataset 3 (HiCervix — restricted on Zenodo `11081816`)**, and **Dataset 4 (Custom Dataset)** are **not yet present on disk**, so no experimental results or visual observations are fabricated for them. Exact reproducible commands are provided to run the identical pipeline (`src/characterise.py`) as soon as those datasets are added.

---

## Executive Summary of Dataset Availability

| Dataset Slot | Dataset | Status on Disk | Images / Classes Available |
| :--- | :--- | :--- | :--- |
| **Dataset 1** | **Herlev** (`smear2005.zip`) | **Present & Executed** | 915 clean images (7 original classes → 3 target classes: `NILM`, `LSIL`, `HSIL`) |
| **Dataset 2** | **SIPaKMeD** | **4 of 5 classes extracted (`n = 3,236`)** | `Superficial-Intermediate` (831), `Koilocytotic` (825), `Metaplastic` (793), `Parabasal` (787); `im_Dyskeratotic.7z` still downloading |
| **Dataset 3** | **HiCervix** (`zenodo:11081816`) | **Pending Zenodo access approval** | 40,229 cells, 29 classes (all 8 target classes) |
| **Dataset 4** | **Custom Dataset** | **Not provided yet** | Place under `data/raw/custom/<class_name>/` and run `src/characterise.py` |

---

## Step 1: Analysis of Existing Dataset 1 — Herlev (`smear2005.zip`)

### 1.1 Available Classes & Sample Counts (915 Clean Images)
After removing 2 exact/near-duplicate images from 917 scanned files (`0` corrupted):

| Original Herlev Class | Count | Mapped Target Class | Intra-Class Cosine Distance (Compactness) | Medoid Representative File |
| :--- | :---: | :--- | :---: | :--- |
| `normal_superficiel` | 74 | `NILM` | `0.1336` *(most compact)* | `157224458-157224483-001.BMP` |
| `normal_intermediate` | 70 | `NILM` | `0.1605` | `157223549-157223570-001.BMP` |
| `normal_columnar` | 98 | `NILM` | `0.2698` | `157185433-157185508-001.BMP` |
| `light_dysplastic` | 182 | `LSIL` | `0.2773` | `153697097-153697106-001.BMP` |
| `moderate_dysplastic` | 146 | `HSIL` | `0.3677` *(most dispersed)* | `149014929-149015008-001.BMP` |
| `severe_dysplastic` | 196 | `HSIL` | `0.3302` | `153915634-153915665-002.BMP` |
| `carcinoma_in_situ` | 149 | `HSIL` | `0.2756` | `149187049-149187090-001.BMP` |

### 1.2 Visual Observations on Representative Medoids (Distinguished from Quantitative Metrics)
From `outputs/characterisation/representative_samples.png`:
* **`NILM` (`157183332-157183361-001.BMP`, `normal_superficiel`):** Abundant eosinophilic (pink) polygonal cytoplasm with a small, compact, dark pyknotic nucleus (low nuclear-to-cytoplasmic ratio).
* **`LSIL` (`153697097-153697106-001.BMP`, `light_dysplastic`):** Abundant pale cyanophilic cytoplasm with a noticeably enlarged, round-to-oval hyperchromatic nucleus.
* **`HSIL` (`149187049-149187090-001.BMP`, `carcinoma_in_situ`):** Large, deeply hyperchromatic (dark purple) nucleus occupying most of the cell area with a very high nuclear-to-cytoplasmic ratio and scant cytoplasm.

### 1.3 Key Structural Finding Inside `NILM`
Quantitatively, `normal_superficiel` and `normal_intermediate` are tightly coupled in EfficientNet-B0 embedding space (mean pairwise cosine similarity = **`0.6735`**), whereas `normal_columnar` has much lower similarity to `normal_intermediate` (`0.2153`) and `normal_superficiel` (`0.1971`) — and slightly higher similarity to `severe_dysplastic` (`0.2088`). This explains why `NILM` forms **two distinct sub-clusters** in t-SNE (`outputs/characterisation/feature_clusters_target_label.png`): flat squamous normal cells vs. columnar/endocervical cells.

---

## Step 2: Cross-Dataset Analysis & External Validation (Herlev vs. SIPaKMeD)

> **Note:** Dataset 2 (**SIPaKMeD**) currently has 4 of 5 classes extracted (`n = 3,236`: `Superficial-Intermediate` 831, `Koilocytotic` 825, `Metaplastic` 793, `Parabasal` 787); `im_Dyskeratotic.7z` is still downloading. Dataset 3 (**HiCervix**) and Dataset 4 (**Custom**) are not yet on disk.

### 2.1 SIPaKMeD Characterisation (`n = 3,236`, EfficientNet-B0 Embeddings)
From `outputs/characterisation_sipakmed/`:
* **Representative Medoids (`representative_samples.png`):**
  * `Superficial-Intermediate` (`023_01.bmp`, `NILM`): Large polygonal pink cytoplasm with a small pyknotic nucleus.
  * `Parabasal` (`026_02.bmp`, `NILM`): Smaller oval pale-violet cell with a round central nucleus.
  * `Metaplastic` (`069_02.bmp`, `NILM`): Dense teal-blue rounded cell with a prominent dark central nucleus.
  * `Koilocytotic` (`123_05.bmp`, `LSIL`): Enlarged hyperchromatic nucleus surrounded by a clear perinuclear halo inside grey-blue cytoplasm.
* **Cosine Similarity Matrix (`cosine_similarity_original_label.png`):**
  * Diagonal (within-class) similarities: `Superficial-Intermediate` (`0.5538`), `Parabasal` (`0.4658`), `Metaplastic` (`0.4335`), `Koilocytotic` (`0.4190`).
  * **Key Overlap Finding:** `Koilocytotic` (`LSIL`) and `Metaplastic` (`NILM`) share a high mean cosine similarity of **`0.3941`** (nearly as high as `Koilocytotic`'s own within-class similarity of `0.4190`), whereas `Superficial-Intermediate` stays well separated (`0.1886–0.2155`).
* **Separability (`silhouette_cosine = 0.1524`, `Davies-Bouldin = 4.2876`, `Calinski-Harabasz = 287.53`):** All 11 morphometric and CNN features (`width`, `height`, `aspect_ratio`, `mean_r/g/b`, `intensity_std`, `dark_area_ratio`, `CNN_PC1/2/3`) show `Kruskal-Wallis p < 1e-7`.

### 2.2 Zero-Shot External Test: Herlev-Trained Models → SIPaKMeD (`n = 3,236`)
From `outputs/evaluation/external_sipakmed_4class.json`:

| Model (Trained on Herlev Only) | Herlev Test Acc | SIPaKMeD External Acc | SIPaKMeD Macro F1 | Abnormal → `NILM` (FN) | Abnormal Sensitivity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ConvNeXt-Tiny** | 90.58% | **52.53%** | **0.3791** | 150 / 825 | 81.82% |
| **ResNet-50** | 87.68% | 43.39% | 0.3297 | **71 / 825** | **91.39%** |
| **EfficientNet-B0** | **91.30%** | 40.79% | 0.3222 | 87 / 825 | 89.45% |

* **Scientific Interpretation:** Accuracy drops sharply from `87.68–91.30%` (in-domain Herlev) to `40.79–52.53%` (zero-shot SIPaKMeD). Because Herlev's `NILM` class lacks dense round `Metaplastic` and `Parabasal` squamous cells, models trained solely on Herlev exhibit strong **domain shift** and misclassify benign `Metaplastic`/`Parabasal` cells as abnormal (`NILM` recall on SIPaKMeD drops to `43.9%–55.0%`). This quantitatively proves why multi-dataset training (adding SIPaKMeD + HiCervix) is essential rather than assuming cross-dataset visual equivalence.

## Step 3: Custom Dataset Analysis *(Pending Data)*
* **Custom Dataset (Dataset 4):** Not yet provided. Once placed under `data/raw/custom/<class_name>/`, run `src/characterise.py` to test cluster separability and overlap against Herlev and SIPaKMeD.

---

## Step 4: Scientific Proof (Executed on Herlev, `n = 915`)

### 4.1 Visual Evidence & Grad-CAM Explainability
* **Files:** `outputs/characterisation/representative_samples.png` and `outputs/characterisation/representative_gradcam.png` (generated with `EfficientNet-B0`, layer `features.8`).
* **Observation:** For both `LSIL` and `HSIL` medoids (each predicted at `conf = 1.00`), Grad-CAM activations peak directly over the enlarged, hyperchromatic nucleus. For `NILM` (`conf = 1.00`), attention spans the cytoplasm/nucleus boundary.

### 4.2 Feature Extraction & Cosine Similarity Matrix (`EfficientNet-B0` Penultimate Embeddings)
From `outputs/characterisation/cosine_similarity_target_label.png`:

| Class | `HSIL` | `LSIL` | `NILM` |
| :--- | :---: | :---: | :---: |
| **`HSIL`** | **0.4264** | 0.1554 | 0.0541 |
| **`LSIL`** | 0.1554 | **0.5197** | 0.0191 |
| **`NILM`** | 0.0541 | 0.0191 | **0.4326** |

* **Finding:** Diagonal (within-class) cosine similarities (`0.4264–0.5197`) are substantially higher than off-diagonal (between-class) similarities (`0.0191–0.1554`). The largest inter-class overlap is between `LSIL` and `HSIL` (`0.1554`), matching the biological continuum of squamous dysplasia and the observed `LSIL ↔ HSIL` confusions in the test confusion matrix.

### 4.3 Feature Distribution (PCA & t-SNE)
* **File:** `outputs/characterisation/feature_clusters_target_label.png`
* **PCA:** First 2 principal components explain **`36.81%`** of total variance (`21.20%` PC1 + `15.61%` PC2).
* **UMAP:** Not plotted (`umap-learn` not installed in environment; `pip install umap-learn` enables the 3rd panel automatically).

### 4.4 Class Separability Metrics

| Grouping | Silhouette (Cosine) | Davies-Bouldin (↓ better) | Calinski-Harabasz (↑ better) | Mean Intra-Class Cosine Dist | Mean Inter-Centroid Cosine Dist |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **3 Target Classes** (`NILM`, `LSIL`, `HSIL`) | **`0.3341`** | **`1.7696`** | **`184.85`** | `0.3213` | **`0.8352`** |
| **7 Original Herlev Classes** | `0.1221` | `4.1395` | `93.58` | `0.2592` | `0.7082` |

* **Interpretation:** Grouping Herlev's 7 fine-grained subclasses into the 3 Bethesda categories (`NILM`, `LSIL`, `HSIL`) nearly triples the cosine Silhouette score (`0.1221 → 0.3341`) and halves the Davies-Bouldin index (`4.1395 → 1.7696`), quantitatively confirming that `moderate_dysplastic`, `severe_dysplastic`, and `carcinoma_in_situ` overlap strongly (`cosine sim 0.38–0.46`) and behave coherently as a unified `HSIL` manifold.

### 4.5 Statistical Validation (Kruskal-Wallis H-test & One-Way ANOVA across `NILM` / `LSIL` / `HSIL`)

| Feature | Kruskal-Wallis H | Kruskal p-value | One-Way ANOVA F | ANOVA p-value | Significant (`p < 0.001`)? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `CNN_PC1` | 678.893 | `3.80e-148` | 1615.81 | `1.71e-300` | **Yes** |
| `CNN_PC2` | 556.612 | `1.36e-121` | 1415.24 | `2.49e-280` | **Yes** |
| `width` | 271.091 | `1.36e-59` | 201.51 | `3.34e-73` | **Yes** |
| `height` | 237.355 | `2.88e-52` | 215.25 | `2.69e-77` | **Yes** |
| `mean_r` | 76.361 | `2.62e-17` | 38.16 | `1.21e-16` | **Yes** |
| `dark_area_ratio` | 72.619 | `1.70e-16` | 40.58 | `1.31e-17` | **Yes** |
| `mean_g` | 54.284 | `1.63e-12` | 25.93 | `1.11e-11` | **Yes** |
| `intensity_std` | 40.392 | `1.69e-09` | 18.24 | `1.71e-08` | **Yes** |
| `CNN_PC3` | 37.633 | `6.73e-09` | 16.85 | `6.54e-08` | **Yes** |
| `aspect_ratio` | 10.774 | `4.58e-03` | 3.61 | `2.75e-02` | No (`p >= 0.001`) |
| `mean_b` | 7.006 | `3.01e-02` | 4.31 | `1.37e-02` | No (`p >= 0.001`) |

### 4.6 Independent Test Set Classification Validation (`n = 138` Held-Out Cells)
From `outputs/evaluation/evaluation_results.json`:

| Model | Test Accuracy | Macro F1 | Abnormal → `NILM` (FN) | Abnormal Sensitivity |
| :--- | :---: | :---: | :---: | :---: |
| **EfficientNet-B0** | **91.30%** | **0.9039** | 2 / 101 | 98.02% |
| **ConvNeXt-Tiny** | 90.58% | 0.8935 | **0 / 101** | **100.00%** |
| **ResNet-50** | 87.68% | 0.8730 | 6 / 101 | 94.06% |

---

## Step 5: Scientific Justification, Limitations & Next Validation Steps

1. **Why each image belongs to its assigned class:** Both low-level morphometric descriptors (`width`, `height`, `dark_area_ratio`, `mean_r`, `intensity_std`; all `p < 1e-8`) and high-level CNN embeddings (`CNN_PC1/2`, `p < 1e-120`) show statistically significant separation across `NILM`, `LSIL`, and `HSIL`, with Grad-CAM confirming that predictions rely on nuclear morphology rather than background artifacts.
2. **Sufficient evidence to defend custom classes:** To scientifically defend Dataset 4's custom classes, they must achieve (a) higher intra-class cosine similarity than inter-class similarity against existing classes, (b) `Kruskal-Wallis p < 0.001` on independent morphometric/CNN features, (c) positive Silhouette score, and (d) held-out test F1 and Grad-CAM localization on biologically meaningful regions.
3. **Current limitations & required next validation:**
   * **Single-dataset scope:** Only Herlev (`915` cells, 3 of 8 Bethesda classes) is currently validated. Cross-dataset generalization must be measured once **SIPaKMeD** (`python -m src.download_datasets --datasets sipakmed`) and **HiCervix** (Zenodo `11081816`) are added.
   * **Stain & scanner bias:** `width`, `height`, and `mean_r` differ significantly across Herlev classes; cross-dataset testing is needed to prove the classifier learns cellular morphology rather than Herlev crop-size or color-cast biases.
   * **Re-running for Datasets 2, 3, and 4:**
     ```powershell
     python -m src.characterise --manifest data/processed/manifest.csv --label-col target_label
     ```
