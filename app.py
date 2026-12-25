"""Streamlit Web App — Cervical Cytology Single-Cell Classifier & Sorter.

RESEARCH TOOL ONLY — NOT FOR CLINICAL DIAGNOSIS OR PATIENT CARE.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st
from PIL import Image

from src.config import get_target_classes, load_config, resolve_path
from src.sorter import sort_inputs, zip_sorted_output

st.set_page_config(
    page_title="CerviScan AI — Cervical Cytology Classifier",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CFG = load_config("configs/config.yaml")
TARGET_CLASSES = get_target_classes(CFG["paths"]["label_mappings"])
MODELS_DIR = resolve_path(CFG["paths"]["models_dir"])
EVAL_DIR = resolve_path(CFG["paths"]["evaluation_dir"])
SORTED_DIR = resolve_path(CFG["paths"]["sorted_output_dir"])

# Class color tokens for badges & highlights
CLASS_COLORS: Dict[str, tuple[str, str]] = {
    "NILM": ("#065f46", "#d1fae5"),
    "ASC-US": ("#92400e", "#fef3c7"),
    "LSIL": ("#9a3412", "#ffedd5"),
    "ASC-H": ("#9f1239", "#ffe4e6"),
    "HSIL": ("#991b1b", "#fee2e2"),
    "SCC": ("#7f1d1d", "#fecaca"),
    "Glandular": ("#5b21b6", "#ede9fe"),
    "Other": ("#334155", "#e2e8f0"),
    "Uncertain": ("#475569", "#f1f5f9"),
    "Needs_cropping": ("#1e40af", "#dbeafe"),
}

CUSTOM_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  }

  .block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1280px;
  }

  /* Hero Header */
  .hero-card {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 55%, #0f766e 100%);
    color: #ffffff;
    padding: 2rem 2.2rem;
    border-radius: 18px;
    margin-bottom: 1.1rem;
    box-shadow: 0 12px 32px rgba(15, 23, 42, 0.16);
    position: relative;
    overflow: hidden;
  }
  .hero-title {
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0 0 0.35rem 0;
    line-height: 1.15;
  }
  .hero-sub {
    font-size: 0.98rem;
    color: rgba(241, 245, 249, 0.88);
    margin: 0 0 1.1rem 0;
    max-width: 780px;
  }
  .pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
  }
  .status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.22);
    backdrop-filter: blur(6px);
    color: #f8fafc;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.32rem 0.75rem;
    border-radius: 999px;
  }

  /* Disclaimer Bar */
  .disclaimer-bar {
    background: #fffbeb;
    border: 1px solid #fcd34d;
    border-left: 5px solid #d97706;
    color: #78350f;
    padding: 0.7rem 1rem;
    border-radius: 10px;
    font-size: 0.86rem;
    margin-bottom: 1.35rem;
  }

  /* KPI Cards */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 0.85rem;
    margin: 1rem 0 1.4rem 0;
  }
  .kpi-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 1rem 1.1rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
  }
  .kpi-label {
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748b;
    margin-bottom: 0.25rem;
  }
  .kpi-value {
    font-size: 1.55rem;
    font-weight: 800;
    color: #0f172a;
    line-height: 1.15;
  }
  .kpi-sub {
    font-size: 0.74rem;
    color: #64748b;
    margin-top: 0.2rem;
  }

  /* Section Card */
  .section-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 1.1rem 1.25rem;
    margin-bottom: 1rem;
  }

  /* Badges */
  .cls-badge {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.02em;
  }

  /* Tabs polish */
  button[data-baseweb="tab"] {
    font-weight: 600 !important;
    font-size: 0.94rem !important;
    padding: 0.55rem 1.1rem !important;
  }

  /* Primary Button */
  div.stButton > button[kind="primary"],
  div.stDownloadButton > button[kind="primary"] {
    border-radius: 10px;
    font-weight: 600;
    padding: 0.55rem 1.2rem;
    background: linear-gradient(135deg, #0f766e, #1d4ed8);
    border: none;
    box-shadow: 0 4px 12px rgba(15, 118, 110, 0.22);
    transition: transform 0.12s ease, box-shadow 0.12s ease;
  }
  div.stButton > button[kind="primary"]:hover,
  div.stDownloadButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(15, 118, 110, 0.30);
  }

  /* Gallery caption bar */
  .cam-meta {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-top: none;
    border-radius: 0 0 10px 10px;
    padding: 0.5rem 0.65rem;
    margin-top: -0.6rem;
    margin-bottom: 0.9rem;
    font-size: 0.78rem;
  }
  .conf-track {
    width: 100%;
    height: 5px;
    background: #e2e8f0;
    border-radius: 999px;
    overflow: hidden;
    margin-top: 0.35rem;
  }
  .conf-fill {
    height: 100%;
    border-radius: 999px;
  }

  /* Sidebar polish */
  section[data-testid="stSidebar"] {
    background: #f8fafc;
    border-right: 1px solid #e2e8f0;
  }
</style>
"""


def load_json_if_exists(path: Path) -> Dict:
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def discover_models() -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    if MODELS_DIR.exists():
        for p in sorted(MODELS_DIR.glob("*_best.pt")):
            found[p.stem.replace("_best", "")] = p
    return found


def pretty_model_name(key: str) -> str:
    return {
        "efficientnet_b0": "EfficientNet-B0",
        "convnext_tiny": "ConvNeXt-Tiny",
        "resnet50": "ResNet-50",
    }.get(key, key)


def badge_html(label: str) -> str:
    fg, bg = CLASS_COLORS.get(label, ("#334155", "#e2e8f0"))
    return f'<span class="cls-badge" style="color:{fg};background:{bg};">{label}</span>'


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    models_map = discover_models()
    calib = load_json_if_exists(EVAL_DIR / "threshold_calibration.json")
    eval_results = load_json_if_exists(EVAL_DIR / "evaluation_results.json")
    default_model_key = eval_results.get("best_model", next(iter(models_map), ""))
    default_threshold = float(
        calib.get("recommended_threshold", CFG["evaluation"]["default_confidence_threshold"])
    )

    # ---- SIDEBAR ----
    with st.sidebar:
        st.markdown("### ⚙️ Control Panel")
        if not models_map:
            st.error("No model checkpoints found in `outputs/models/`. Run `python -m src.train` first.")
            st.stop()

        model_keys = list(models_map.keys())
        default_idx = model_keys.index(default_model_key) if default_model_key in model_keys else 0
        selected_model_key = st.selectbox(
            "Model Architecture",
            model_keys,
            index=default_idx,
            format_func=pretty_model_name,
        )
        selected_ckpt = models_map[selected_model_key]

        threshold = st.slider(
            "Confidence Threshold",
            min_value=0.20,
            max_value=0.99,
            value=min(max(default_threshold, 0.20), 0.99),
            step=0.01,
            help=f"Predictions below this score route to Uncertain/. Validation-calibrated: {default_threshold:.2f}",
        )
        show_gradcam = st.toggle("Generate Grad-CAM Heatmaps", value=True)

        st.divider()
        st.markdown("#### Target Classes")
        badges = " ".join(badge_html(c) for c in TARGET_CLASSES)
        st.markdown(f'<div style="display:flex;flex-wrap:wrap;gap:6px;">{badges}</div>', unsafe_allow_html=True)

        st.divider()
        st.caption(
            "💡 **Tip:** Herlev covers `NILM`, `LSIL`, and `HSIL`. "
            "All 8 classes activate automatically once HiCervix (`zenodo:11081816`) is extracted into `data/raw/hicervix/`."
        )

    # ---- HERO HEADER ----
    st.markdown(
        f"""
        <div class="hero-card">
          <div class="hero-title">🔬 CerviScan AI</div>
          <div class="hero-sub">
            Single-cell cervical cytology classification, Grad-CAM explainability, safety auditing,
            and non-destructive dataset sorting into Bethesda-aligned class folders.
          </div>
          <div class="pill-row">
            <span class="status-pill">🧠 Active Model: {pretty_model_name(selected_model_key)}</span>
            <span class="status-pill">🎯 Threshold: {threshold:.2f}</span>
            <span class="status-pill">🛡️ Non-Destructive Copy Mode</span>
            <span class="status-pill">📊 3 Trained Backbones</span>
          </div>
        </div>
        <div class="disclaimer-bar">
          <strong>⚠️ Research Tool Only — Not for Diagnosis:</strong>
          This application is strictly for academic research, benchmarking, and education.
          It must <strong>not</strong> be used for clinical diagnosis, screening decisions, or patient care.
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_sort, tab_eval, tab_arch = st.tabs([
        "📤  Upload & Sort",
        "📊  Model Evaluation",
        "🧭  Architecture & Safety",
    ])

    # ---- TAB 1: UPLOAD & SORT ----
    with tab_sort:
        st.markdown(
            """
            <div class="section-card">
              <strong>Upload Single-Cell Images or a ZIP Dataset</strong><br/>
              <span style="color:#475569;font-size:0.88rem;">
                Supports <code>.jpg</code>, <code>.jpeg</code>, <code>.png</code>, <code>.bmp</code>,
                <code>.tif</code>, <code>.tiff</code> (any casing), and <code>.zip</code> archives.
                Originals are never altered — copies are routed safely into <code>sorted_output/</code>.
              </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        uploaded_files = st.file_uploader(
            "Choose image files or a ZIP archive",
            type=None,
            accept_multiple_files=True,
            help="Supports .jpg, .jpeg, .png, .bmp, .tif, .tiff (any case), and .zip archives.",
        )

        c_btn, c_info = st.columns([1.2, 3])
        with c_btn:
            run_clicked = st.button("🚀 Classify & Sort", type="primary", use_container_width=True, disabled=not uploaded_files)
        with c_info:
            if uploaded_files:
                st.caption(f"Ready to process **{len(uploaded_files)}** uploaded file(s) with **{pretty_model_name(selected_model_key)}**.")
            else:
                st.caption("Upload one or more cytology images or `test_sample_cells.zip` to begin.")

        if uploaded_files and run_clicked:
            with st.spinner("Running safe preprocessing, inference, and Grad-CAM..."):
                with tempfile.TemporaryDirectory(prefix="st_upload_") as td:
                    saved_paths: List[Path] = []
                    for uf in uploaded_files:
                        dest = Path(td) / uf.name
                        dest.write_bytes(uf.getbuffer())
                        saved_paths.append(dest)

                    report, overlays = sort_inputs(
                        input_paths=saved_paths,
                        checkpoint_path=selected_ckpt,
                        output_dir=SORTED_DIR,
                        confidence_threshold=threshold,
                        generate_gradcam=show_gradcam,
                    )

            total_items = len(report.results_df)
            uncertain_cnt = report.class_counts.get("Uncertain", 0)
            crop_cnt = report.class_counts.get("Needs_cropping", 0)
            accepted_cnt = max(total_items - uncertain_cnt - crop_cnt, 0)
            issue_cnt = len(report.unreadable_files) + len(report.duplicate_files)

            acc_card = ""
            if report.label_comparison:
                lc = report.label_comparison
                acc_card = (
                    f'<div class="kpi-card">'
                    f'<div class="kpi-label">Accepted Accuracy</div>'
                    f'<div class="kpi-value" style="color:#065f46;">{lc["accuracy_on_accepted"]:.1%}</div>'
                    f'<div class="kpi-sub">Post-hoc ({lc["accepted_count"]}/{lc["labeled_count"]} accepted)</div>'
                    f'</div>'
                )

            st.markdown(
                f"""
                <div class="kpi-grid">
                  <div class="kpi-card">
                    <div class="kpi-label">Total Sorted</div>
                    <div class="kpi-value">{total_items}</div>
                    <div class="kpi-sub">Copied to sorted_output/</div>
                  </div>
                  <div class="kpi-card">
                    <div class="kpi-label">Confident</div>
                    <div class="kpi-value" style="color:#0f766e;">{accepted_cnt}</div>
                    <div class="kpi-sub">Score ≥ {threshold:.2f}</div>
                  </div>
                  <div class="kpi-card">
                    <div class="kpi-label">Uncertain</div>
                    <div class="kpi-value" style="color:#64748b;">{uncertain_cnt}</div>
                    <div class="kpi-sub">Low confidence abstained</div>
                  </div>
                  <div class="kpi-card">
                    <div class="kpi-label">Needs Cropping</div>
                    <div class="kpi-value" style="color:#1e40af;">{crop_cnt}</div>
                    <div class="kpi-sub">Multi-cell / oversized</div>
                  </div>
                  <div class="kpi-card">
                    <div class="kpi-label">Skipped Issues</div>
                    <div class="kpi-value" style="color:#b45309;">{issue_cnt}</div>
                    <div class="kpi-sub">{len(report.duplicate_files)} dup · {len(report.unreadable_files)} corrupt</div>
                  </div>
                  {acc_card}
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Counts & Bar chart + ZIP Download
            counts_df = pd.DataFrame(
                [{"Class": k, "Count": v} for k, v in report.class_counts.items() if v > 0]
            )
            col_l, col_r = st.columns([1.2, 1])
            with col_l:
                st.markdown("#### 📁 Folder Distribution")
                if len(counts_df) > 0:
                    st.bar_chart(counts_df.set_index("Class")["Count"], color="#0f766e")
            with col_r:
                st.markdown("#### 📦 Export Results")
                st.dataframe(counts_df, use_container_width=True, hide_index=True)
                zip_bytes = zip_sorted_output(report.output_dir)
                st.download_button(
                    label="⬇️ Download Sorted Folders & results.csv (ZIP)",
                    data=zip_bytes,
                    file_name="sorted_output.zip",
                    mime="application/zip",
                    type="primary",
                    use_container_width=True,
                )

            if report.unreadable_files:
                with st.expander(f"⚠️ Unreadable Files ({len(report.unreadable_files)})"):
                    st.dataframe(pd.DataFrame(report.unreadable_files), use_container_width=True, hide_index=True)
            if report.duplicate_files:
                with st.expander(f"♻️ Duplicate Files Skipped ({len(report.duplicate_files)})"):
                    st.dataframe(pd.DataFrame(report.duplicate_files), use_container_width=True, hide_index=True)

            # Grad-CAM Gallery
            if show_gradcam and overlays:
                st.markdown("#### 🔥 Grad-CAM Explainability Gallery")
                items = list(overlays.items())[:12]
                cols = st.columns(4)
                for idx, (key, ov_img) in enumerate(items):
                    row = report.results_df.iloc[idx] if idx < len(report.results_df) else None
                    with cols[idx % 4]:
                        st.image(ov_img, use_container_width=True)
                        if row is not None:
                            pred = row["predicted_class"]
                            conf = float(row["confidence"])
                            fg, _ = CLASS_COLORS.get(pred, ("#0f766e", "#e2e8f0"))
                            gt_txt = f" · GT: {row['ground_truth_label']}" if row.get("ground_truth_label") else ""
                            st.markdown(
                                f"""
                                <div class="cam-meta">
                                  <div style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-weight:600;color:#0f172a;margin-bottom:4px;">
                                    {row['filename']}
                                  </div>
                                  {badge_html(pred)}
                                  <span style="color:#475569;font-weight:600;margin-left:4px;">{conf:.1%}{gt_txt}</span>
                                  <div class="conf-track">
                                    <div class="conf-fill" style="width:{min(max(conf*100,2),100):.1f}%;background:{fg};"></div>
                                  </div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

            with st.expander("🧾 View Full Predictions Table (results.csv)", expanded=True):
                st.dataframe(report.results_df, use_container_width=True, hide_index=True)

    # ---- TAB 2: MODEL EVALUATION ----
    with tab_eval:
        if not eval_results:
            st.info("No evaluation report found yet. Run `python -m src.evaluate`.")
        else:
            models_list = eval_results.get("models", [])
            best_m = max(models_list, key=lambda x: x["test_macro_f1"])
            safe_m = max(models_list, key=lambda x: x["safety_audit"]["abnormal_sensitivity"])

            st.markdown(
                f"""
                <div class="kpi-grid">
                  <div class="kpi-card">
                    <div class="kpi-label">Best Overall Model</div>
                    <div class="kpi-value" style="font-size:1.25rem;color:#0f766e;">{best_m['model_label']}</div>
                    <div class="kpi-sub">Macro-F1: {best_m['test_macro_f1']:.4f}</div>
                  </div>
                  <div class="kpi-card">
                    <div class="kpi-label">Top Test Accuracy</div>
                    <div class="kpi-value">{best_m['test_accuracy']:.2%}</div>
                    <div class="kpi-sub">Held-out Herlev test split</div>
                  </div>
                  <div class="kpi-card">
                    <div class="kpi-label">Best Safety Sensitivity</div>
                    <div class="kpi-value" style="color:#991b1b;">{safe_m['safety_audit']['abnormal_sensitivity']:.1%}</div>
                    <div class="kpi-sub">{safe_m['model_label']} ({safe_m['safety_audit']['abnormal_predicted_as_nilm_count']}/{safe_m['safety_audit']['total_abnormal_samples']} FN)</div>
                  </div>
                  <div class="kpi-card">
                    <div class="kpi-label">Calibrated Threshold</div>
                    <div class="kpi-value">{best_m['threshold_calibration']['recommended_threshold']:.2f}</div>
                    <div class="kpi-sub">Tuned on validation set</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            rows = []
            for m in models_list:
                sa = m["safety_audit"]
                rows.append({
                    "Model": m["model_label"],
                    "Test Accuracy": f"{m['test_accuracy']:.2%}",
                    "Macro F1": f"{m['test_macro_f1']:.4f}",
                    "Abnormal → NILM (FN)": f"{sa['abnormal_predicted_as_nilm_count']} / {sa['total_abnormal_samples']}",
                    "Abnormal Sensitivity": f"{sa['abnormal_sensitivity']:.2%}",
                    "Recommended Threshold": m["threshold_calibration"]["recommended_threshold"],
                })
            st.markdown("#### Benchmark Summary")
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            c1, c2 = st.columns(2)
            comp_plot = EVAL_DIR / "model_comparison.png"
            curves_plot = EVAL_DIR / "training_curves.png"
            with c1:
                if comp_plot.exists():
                    st.image(str(comp_plot), caption="Model Comparison (Accuracy, Macro-F1 & Sensitivity)", use_container_width=True)
            with c2:
                if curves_plot.exists():
                    st.image(str(curves_plot), caption="Validation Loss & Macro-F1 Curves", use_container_width=True)

            st.markdown("#### Confusion Matrices")
            cm_cols = st.columns(len(models_list))
            for i, m in enumerate(models_list):
                cp = Path(m["confusion_matrix_plot"])
                if cp.exists():
                    cm_cols[i].image(str(cp), caption=m["model_label"], use_container_width=True)

    # ---- TAB 3: ARCHITECTURE & SAFETY ----
    with tab_arch:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                """
                <div class="section-card">
                  <h4 style="margin-top:0;">🛡️ Safety & Data Integrity Guarantees</h4>
                  <ul style="color:#334155;font-size:0.9rem;line-height:1.7;">
                    <li><strong>Original files untouched:</strong> Sorting copies files into <code>sorted_output/</code> and reads temporary RGB copies only.</li>
                    <li><strong>Geometry preserved:</strong> Border-median square padding maintains N/C ratio before resizing to <code>224×224</code>.</li>
                    <li><strong>Abstention routing:</strong> Low-confidence cells go to <code>Uncertain/</code>; oversized or crowded images go to <code>Needs_cropping/</code>.</li>
                    <li><strong>False-negative audit:</strong> Every evaluation tracks abnormal cells predicted as <code>NILM</code>.</li>
                  </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                """
                <div class="section-card">
                  <h4 style="margin-top:0;">🔓 Unlocking All 8 Classes (HiCervix)</h4>
                  <ol style="color:#334155;font-size:0.9rem;line-height:1.7;">
                    <li>Request access on Zenodo: <code>zenodo.org/records/11081816</code>.</li>
                    <li>Extract <code>train/</code>, <code>val/</code>, <code>test/</code> &amp; CSVs to <code>data/raw/hicervix/</code>.</li>
                    <li>Re-run <code>python -m src.preprocess --datasets hicervix herlev --external herlev</code>.</li>
                    <li>Re-run <code>python -m src.train</code> and <code>python -m src.evaluate</code>.</li>
                  </ol>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("#### Current Model Pipeline")
        st.caption(
            "Input Image/ZIP → Duplicate & Integrity Check → Single vs. Multi-Cell Check → "
            "RGB + SquarePad(224×224) + Normalize → EfficientNet-B0 / ConvNeXt-Tiny / ResNet-50 → "
            "Confidence Gate → `sorted_output/` + `results.csv` + Grad-CAM Overlays"
        )
        st.info("Full Mermaid architecture diagrams and benchmark notes are available in `ARCHITECTURE.md`.")


if __name__ == "__main__":
    main()
