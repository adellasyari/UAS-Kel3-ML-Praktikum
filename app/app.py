"""
PneumoScan AI — Aplikasi Web Deteksi Pneumonia pada Chest X-Ray.

FIX v4 — WORKAROUND Streamlit static file middleware bug:
- Semua gambar sekarang di-embed sebagai base64 data URI di HTML.
- Bypass st.image() yang trigger RuntimeError 'Expected ASGI message...'
  pada beberapa versi Streamlit (1.50+).
- Grad-CAM pakai matplotlib.colormaps[] (fix matplotlib 3.9+).

Cara menjalankan:
    streamlit run app/app.py
"""

import base64
import glob
import json
import os
import pickle
import sys
import time
from io import BytesIO
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
RESULTS_CSV = os.path.join(RESULTS_DIR, "hasil_evaluasi.csv")
SCALER_PATH = os.path.join(MODELS_DIR, "minmax_scaler.pkl")
BEST_JSON = os.path.join(RESULTS_DIR, "ringkasan_terbaik.json")

from src.utils import compute_gradcam, overlay_gradcam  # noqa: E402

st.set_page_config(
    page_title="PneumoScan AI — Deteksi Pneumonia Chest X-Ray",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================
# CSS
# =========================
st.markdown(
    """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .navbar-hero {
        background: linear-gradient(120deg, #0b3954 0%, #087e8b 100%);
        padding: 1.6rem 2rem; border-radius: 16px; color: #fff;
        box-shadow: 0 8px 24px rgba(11,57,84,.16); margin-bottom: 1.4rem;
    }
    .navbar-badge {
        display: inline-block; background: rgba(255,255,255,.18);
        padding: .25rem .75rem; border-radius: 999px; font-size: .8rem;
        font-weight: 600; letter-spacing: .3px; margin-bottom: .5rem;
    }
    .navbar-hero h1 { margin:0; font-size: 1.95rem; font-weight: 700; }
    .navbar-hero p { margin: .35rem 0 0 0; opacity: .92; font-size: .96rem; }
    .panel-card {
        background:#fff; border:1px solid #e6ecf2; border-radius:14px;
        padding:1.25rem 1.4rem; box-shadow:0 4px 12px rgba(15,23,42,.04);
        margin-bottom:1rem;
    }
    .best-banner {
        background:#f0f9ff; border:1px solid #bae6fd; border-left:5px solid #0284c7;
        border-radius:10px; padding:.85rem 1.1rem; color:#0c4a6e; font-size:.92rem;
        margin-bottom:1.1rem;
    }
    .result-normal {
        background: linear-gradient(135deg,#ecfdf5 0%,#d1fae5 100%);
        border:1px solid #a7f3d0; border-left:6px solid #059669;
        padding:1.2rem 1.4rem; border-radius:12px; color:#064e3b;
    }
    .result-pneu {
        background: linear-gradient(135deg,#fef2f2 0%,#fee2e2 100%);
        border:1px solid #fecaca; border-left:6px solid #dc2626;
        padding:1.2rem 1.4rem; border-radius:12px; color:#7f1d1d;
    }
    .img-container {
        text-align:center;
        margin:0.5rem 0;
    }
    .img-container img {
        max-width:100%;
        height:auto;
        border-radius:6px;
        box-shadow:0 2px 8px rgba(0,0,0,.1);
    }
    .img-caption {
        text-align:center;
        font-style:italic;
        font-size:0.85rem;
        color:#64748b;
        margin-top:0.4rem;
    }
    .app-footer {
        text-align:center; color:#64748b; font-size:.84rem; margin-top:2.5rem;
        padding-top:1rem; border-top:1px solid #e2e8f0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================
# Resource loaders
# =========================
@st.cache_resource
def load_keras_model(model_path):
    return tf.keras.models.load_model(model_path)


@st.cache_resource
def load_scaler_bundle():
    if os.path.exists(SCALER_PATH):
        with open(SCALER_PATH, "rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, dict) and "scaler" in obj:
            return obj["scaler"], obj.get("img_shape", (128, 128, 1))
        return obj, (128, 128, 1)
    return None, (128, 128, 1)


def load_best_scenario():
    if os.path.exists(BEST_JSON):
        with open(BEST_JSON, "r") as f:
            return json.load(f)
    return None


# =========================
# BASE64 IMAGE DISPLAY (FIX v4 — bypass Streamlit static file bug)
# =========================
def _img_to_base64(img):
    """Convert PIL Image / numpy array ke base64 data URI PNG."""
    # Normalisasi numpy array
    if isinstance(img, np.ndarray):
        if img.dtype != np.uint8:
            if img.max() <= 1.0:
                img = (img * 255).astype(np.uint8)
            else:
                img = img.clip(0, 255).astype(np.uint8)
        if img.ndim == 3 and img.shape[-1] == 1:
            img = img.squeeze(-1)
        img = Image.fromarray(img)
    elif not isinstance(img, Image.Image):
        raise TypeError(f"Unsupported image type: {type(img)}")

    buf = BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def safe_st_image(img_source, caption=None):
    """
    Tampilkan gambar via HTML inline base64 — bypass Streamlit static file server
    yang broken di beberapa versi (menyebabkan 'Expected ASGI message' error).
    """
    try:
        # Load gambar dari path atau terima langsung
        if isinstance(img_source, str):
            if not os.path.exists(img_source):
                st.error(f"File tidak ditemukan: {img_source}")
                return
            img = Image.open(img_source)
        else:
            img = img_source

        # Encode ke base64 data URI
        data_uri = _img_to_base64(img)

        # Render via HTML markdown
        caption_html = (
            f'<div class="img-caption">{caption}</div>' if caption else ""
        )
        st.markdown(
            f'<div class="img-container"><img src="{data_uri}" alt="image" />'
            f'{caption_html}</div>',
            unsafe_allow_html=True,
        )
    except Exception as e:
        # Fallback terakhir: pakai st.image biasa
        try:
            st.image(img_source, caption=caption)
        except Exception as e2:
            st.error(f"Gagal menampilkan gambar: {e} / {e2}")


# =========================
# HEADER
# =========================
st.markdown(
    """
    <div class="navbar-hero">
        <span class="navbar-badge">DEEP LEARNING MEDICAL IMAGING • 2D CNN RESNET</span>
        <h1>🫁 PneumoScan AI — Deteksi Pneumonia Chest X-Ray</h1>
        <p>Sistem klasifikasi citra rontgen paru-paru berbasis 2D CNN (ResNet),
           PCA &amp; teknik penanganan imbalanced data (SMOTE / ROS)</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================
# SIDEBAR
# =========================
best_info = load_best_scenario()
best_file = best_info["model_keras_file"] if best_info else "model_skenario_1.keras"

SCENARIO_LABELS = {
    "model_skenario_1.keras": "Skenario 1 — Baseline (ResNet)",
    "model_skenario_2.keras": "Skenario 2 — PCA + ResNet",
    "model_skenario_3.keras": "Skenario 3 — SMOTE + ResNet",
    "model_skenario_4.keras": "Skenario 4 — ROS + ResNet",
    "model_skenario_5.keras": "Skenario 5 — PCA + SMOTE + ResNet",
    "model_skenario_6.keras": "Skenario 6 — PCA + ROS + ResNet",
}

with st.sidebar:
    st.header("⚙️ Panel Kontrol Model")

    model_files = sorted(
        glob.glob(os.path.join(MODELS_DIR, "*.keras"))
        + glob.glob(os.path.join(MODELS_DIR, "*.h5"))
    )
    if not model_files:
        st.warning("Belum ada model di folder `models/`. Jalankan `python experiments/run_all.py` dulu.")
        st.stop()

    names = [os.path.basename(m) for m in model_files]

    try:
        default_idx = names.index(best_file)
    except ValueError:
        default_idx = 0

    def _fmt(fn):
        label = SCENARIO_LABELS.get(fn, fn)
        return (f"⭐ {label} (TERBAIK)" if fn == best_file else label)

    selected_name = st.selectbox(
        "Pilih Model Skenario:", names, index=default_idx, format_func=_fmt,
    )
    model_path = os.path.join(MODELS_DIR, selected_name)
    model = load_keras_model(model_path)
    scaler, img_shape = load_scaler_bundle()

    if scaler is None:
        st.warning("File scaler belum ada. Jalankan ulang 1 skenario eksperimen "
                   "supaya `models/minmax_scaler.pkl` tersimpan.")

    if selected_name == best_file and best_info:
        st.success(
            f"⭐ **Model Terbaik Aktif**\n\n"
            f"F1 {best_info.get('F1 (%)', '?')}% | "
            f"AUC {best_info.get('AUC_ROC','?')} | "
            f"Train {best_info.get('Waktu_Training (s)','?')} dtk"
        )
    else:
        st.info(f"Model aktif: `{SCENARIO_LABELS.get(selected_name, selected_name)}`")

    st.divider()
    st.subheader("🔬 Spesifikasi Pipeline")
    st.markdown(
        f"""
        - **Arsitektur:** 2D CNN (ResNet)
        - **Dimensi Input:** `{img_shape[0]} × {img_shape[1]} × {img_shape[2]}`
        - **Normalisasi:** `MinMaxScaler` (fit on train only)
        - **Pembagian Data:** 80% Train / 20% Test (stratified)
        - **Target Kelas:** `NORMAL` vs `PNEUMONIA`
        """
    )
    st.divider()
    st.caption("👥 **Kelompok 3 — UAS ML 2026**\nAdel • Juanne • Nabila Risha")


# =========================
# INFO BANNER
# =========================
if best_info:
    st.markdown(
        f"""
        <div class="best-banner">
            <b>🏆 Info Pemilihan Model Terbaik:</b> Berdasarkan F1-score (prioritas)
            lalu AUC &amp; waktu komputasi, <b>{best_info['Skenario']}</b> dipilih
            sebagai model utama (F1 <b>{best_info.get('F1 (%)','?')}%</b>,
            AUC <b>{best_info.get('AUC_ROC','?')}</b>, training <b>{best_info.get('Waktu_Training (s)','?')} dtk</b>).
            Anda dapat mencoba skenario lain pada panel samping.
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================
# TABS
# =========================
tab_pred, tab_cam, tab_eval, tab_grafik = st.tabs(
    ["🩺 Diagnosis Citra X-Ray", "🔥 Grad-CAM", "📊 Perbandingan 6 Skenario", "🖼️ Grafik Evaluasi"]
)


# ---------- helpers ----------
def preprocess_image(pil_img, img_shape, scaler):
    H, W, C = img_shape
    mode = "L" if C == 1 else "RGB"
    img = pil_img.convert(mode).resize((W, H), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    if C == 1:
        arr = arr[..., np.newaxis]
    flat = arr.reshape(1, -1)
    if scaler is not None:
        scaled = scaler.transform(flat)
    else:
        scaled = flat / 255.0
    return scaled.reshape(1, H, W, C), np.asarray(img)


# =========================
# TAB 1 — DIAGNOSIS
# =========================
with tab_pred:
    col_upload, col_result = st.columns([1, 1.1], gap="large")

    with col_upload:
        st.subheader("1. Unggah Citra Rontgen (Chest X-Ray)")
        uploaded = st.file_uploader("Format didukung: JPG, JPEG, PNG", type=["jpg","jpeg","png"])
        if uploaded is not None:
            pil = Image.open(uploaded).convert("RGB")
            safe_st_image(pil, caption=f"Pratinjau: {uploaded.name}")
            st.caption(f"Resolusi asli: {pil.size[0]}×{pil.size[1]} px → diproses ke "
                       f"{img_shape[0]}×{img_shape[1]} {'grayscale' if img_shape[2]==1 else 'RGB'}")
        else:
            st.info("Silakan unggah citra Chest X-Ray untuk memulai analisis.")

    with col_result:
        st.subheader("2. Hasil Analisis & Diagnosis AI")
        if uploaded is not None:
            if st.button("🔍 Mulai Analisis Citra", type="primary"):
                with st.spinner("Menganalisis citra..."):
                    model_input, _ = preprocess_image(pil, img_shape, scaler)
                    t0 = time.time()
                    prob_pneu = float(model.predict(model_input, verbose=0)[0][0])
                    infer_t = time.time() - t0
                prob_norm = 1.0 - prob_pneu

                st.session_state["last_pil"] = pil
                st.session_state["last_prob"] = prob_pneu

                if prob_pneu >= 0.5:
                    st.markdown(
                        f"""<div class="result-pneu">
                        <h3 style="margin:0;">⚠️ Terdeteksi: PNEUMONIA</h3>
                        <p style="margin:.4rem 0 0 0;">Model mendeteksi indikasi pneumonia dengan tingkat keyakinan <b>{prob_pneu*100:.2f}%</b>.</p>
                        </div>""",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""<div class="result-normal">
                        <h3 style="margin:0;">✅ Hasil: NORMAL</h3>
                        <p style="margin:.4rem 0 0 0;">Citra paru-paru diprediksi normal dengan tingkat keyakinan <b>{prob_norm*100:.2f}%</b>.</p>
                        </div>""",
                        unsafe_allow_html=True,
                    )

                st.write("")
                c1,c2,c3 = st.columns([1.4,1,1])
                c1.metric("Status Prediksi", "PNEUMONIA" if prob_pneu>=0.5 else "NORMAL")
                c2.metric("Tingkat Keyakinan", f"{max(prob_pneu, prob_norm)*100:.2f}%")
                c3.metric("Waktu Inferensi", f"{infer_t:.3f} dtk")

                st.write("**Distribusi Probabilitas Kelas:**")
                st.write(f"• NORMAL: `{prob_norm*100:.2f}%`"); st.progress(prob_norm)
                st.write(f"• PNEUMONIA: `{prob_pneu*100:.2f}%`"); st.progress(prob_pneu)

                st.caption("Catatan: Prototipe akademik UAS Praktikum ML — "
                           "bukan pengganti diagnosis tenaga medis profesional.")
        else:
            st.markdown("""<div class="panel-card">
            <b>Panduan Penggunaan:</b><br>
            1. Pilih model skenario di panel kiri (default: model terbaik otomatis).<br>
            2. Unggah citra Chest X-Ray.<br>
            3. Klik <b>Mulai Analisis Citra</b>.<br>
            4. Buka tab <b>Grad-CAM</b> untuk melihat area yang jadi fokus model.
            </div>""", unsafe_allow_html=True)


# =========================
# TAB 2 — GRAD-CAM
# =========================
with tab_cam:
    st.subheader("Visualisasi Grad-CAM (area paru-paru yang jadi fokus model)")
    st.caption("Grad-CAM menyorot bagian citra yang paling berkontribusi terhadap "
               "keputusan model. Warna merah = pengaruh kuat, biru = pengaruh lemah.")

    if "last_pil" not in st.session_state:
        st.info("Lakukan analisis di tab **Diagnosis Citra X-Ray** terlebih dahulu, "
                "lalu kembali ke tab ini.")
    else:
        pil = st.session_state["last_pil"]
        prob = st.session_state["last_prob"]
        model_input, display_arr = preprocess_image(pil, img_shape, scaler)

        try:
            heatmap = compute_gradcam(model, model_input)
            overlay = overlay_gradcam(display_arr, heatmap, alpha=0.45)

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Citra Asli (preprocessed):**")
                safe_st_image(display_arr, caption="Citra Chest X-Ray (128×128 grayscale)")
            with c2:
                st.markdown(f"**Grad-CAM Overlay** (prob PNEUMONIA = {prob*100:.2f}%):")
                safe_st_image(overlay, caption="Heatmap fokus model pada citra")

            st.caption("Area merah/jingga = region yang paling mempengaruhi "
                       "prediksi model pada layer konvolusi terakhir.")
        except Exception as e:
            st.error(f"Gagal menghitung Grad-CAM: {e}")
            import traceback
            with st.expander("Detail error (untuk debug)"):
                st.code(traceback.format_exc())


# =========================
# TAB 3 — PERBANDINGAN
# =========================
with tab_eval:
    st.subheader("Perbandingan Performa & Waktu Komputasi (Skenario 1 s/d 6)")
    if os.path.exists(RESULTS_CSV):
        df = pd.read_csv(RESULTS_CSV)

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Akurasi Tertinggi", f"{df['Akurasi (%)'].max():.2f}%", "Target > 85%")
        c2.metric("AUC Tertinggi", f"{df['AUC_ROC'].max():.4f}")
        if "F1 (%)" in df.columns:
            c3.metric("F1 Tertinggi", f"{df['F1 (%)'].max():.2f}%")
        else:
            c3.metric("Recall Tertinggi", f"{df['Recall (%)'].max():.2f}%")
        fastest = df.loc[df["Waktu_Training (s)"].idxmin()]
        c4.metric("Training Tercepat", f"{fastest['Waktu_Training (s)']:.2f} dtk",
                  fastest["Skenario"])

        st.write("")
        st.dataframe(df, hide_index=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.write("**Perbandingan Waktu Training (detik):**")
            st.bar_chart(df.set_index("Skenario")[["Waktu_Training (s)"]])
        with col_b:
            metric_cols = [c for c in ["Akurasi (%)","Recall (%)","F1 (%)"] if c in df.columns]
            st.write(f"**Perbandingan {', '.join(metric_cols)}:**")
            st.bar_chart(df.set_index("Skenario")[metric_cols])
    else:
        st.info("File `results/hasil_evaluasi.csv` belum tersedia.")


# =========================
# TAB 4 — GRAFIK EVALUASI
# =========================
with tab_grafik:
    st.subheader("Visualisasi Confusion Matrix & Kurva ROC per Skenario")
    pngs = sorted(glob.glob(os.path.join(RESULTS_DIR, "eval_*.png")))

    if pngs:
        names = [os.path.basename(p) for p in pngs]
        pretty_labels = {
            "eval_skenario_1_baseline.png": "Skenario 1 — Baseline",
            "eval_skenario_2_pca.png": "Skenario 2 — PCA",
            "eval_skenario_3_smote.png": "Skenario 3 — SMOTE",
            "eval_skenario_4_ros.png": "Skenario 4 — ROS",
            "eval_skenario_5_pca_plus_smote.png": "Skenario 5 — PCA + SMOTE ⭐",
            "eval_skenario_6_pca_plus_ros.png": "Skenario 6 — PCA + ROS",
        }

        choice = st.selectbox(
            "Pilih grafik evaluasi:",
            names,
            format_func=lambda n: pretty_labels.get(n, n),
        )

        full_path = os.path.join(RESULTS_DIR, choice)

        if os.path.exists(full_path):
            try:
                img = Image.open(full_path)
                safe_st_image(img, caption=f"Confusion Matrix & ROC Curve — {pretty_labels.get(choice, choice)}")

                if os.path.exists(RESULTS_CSV):
                    df = pd.read_csv(RESULTS_CSV)
                    fname_to_scen = {
                        "eval_skenario_1_baseline.png": "Skenario 1 (Baseline)",
                        "eval_skenario_2_pca.png": "Skenario 2 (PCA)",
                        "eval_skenario_3_smote.png": "Skenario 3 (SMOTE)",
                        "eval_skenario_4_ros.png": "Skenario 4 (ROS)",
                        "eval_skenario_5_pca_plus_smote.png": "Skenario 5 (PCA + SMOTE)",
                        "eval_skenario_6_pca_plus_ros.png": "Skenario 6 (PCA + ROS)",
                    }
                    scen_name = fname_to_scen.get(choice)
                    if scen_name is not None:
                        row = df[df["Skenario"] == scen_name]
                        if len(row) > 0:
                            row = row.iloc[0]
                            st.write("**Ringkasan Metrik:**")
                            m1, m2, m3, m4 = st.columns(4)
                            m1.metric("Akurasi", f"{row['Akurasi (%)']:.2f}%")
                            m2.metric("F1", f"{row['F1 (%)']:.2f}%" if 'F1 (%)' in row else "-")
                            m3.metric("AUC", f"{row['AUC_ROC']:.4f}")
                            m4.metric("Specificity",
                                      f"{row['Specificity (%)']:.2f}%" if 'Specificity (%)' in row else "-")
            except Exception as e:
                st.error(f"Gagal memuat gambar: {e}")
        else:
            st.error(f"File tidak ditemukan: `{full_path}`")
    else:
        st.info("Belum ada grafik evaluasi di folder `results/`.")


# =========================
# FOOTER
# =========================
st.markdown("""<div class="app-footer">
© 2026 <b>PneumoScan AI</b> — Kelompok 3 (Adel, Juanne, Nabila Risha) |
UAS Praktikum Machine Learning
</div>""", unsafe_allow_html=True)
