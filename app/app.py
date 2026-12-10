"""
Aplikasi Streamlit (UI/UX) untuk Klasifikasi Citra Chest X-Ray (NORMAL vs PNEUMONIA)
menggunakan model terbaik dari 6 skenario eksperimen 2D CNN (ResNet).

Cara menjalankan:
    streamlit run app/app.py
"""

import glob
import os
import pickle
import sys
import time
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import tensorflow as tf

st.set_page_config(
    page_title="Deteksi Pneumonia - Chest X-Ray AI",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS ringan untuk tampilan lebih modern & bersih
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0f4c81 0%, #1b7fa7 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero-box h1 {
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
    }
    .hero-box p {
        margin: 0.35rem 0 0 0;
        opacity: 0.92;
        font-size: 0.98rem;
    }
    .result-card-normal {
        background-color: #e8f8f0;
        border-left: 6px solid #1e9e61;
        padding: 1.1rem 1.3rem;
        border-radius: 10px;
        color: #0e4f30;
    }
    .result-card-pneumonia {
        background-color: #fdecea;
        border-left: 6px solid #d93025;
        padding: 1.1rem 1.3rem;
        border-radius: 10px;
        color: #7c1912;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
RESULTS_CSV = os.path.join(RESULTS_DIR, "hasil_evaluasi.csv")
SCALER_PATH = os.path.join(MODELS_DIR, "minmax_scaler.pkl")


@st.cache_resource
def load_keras_model(model_path):
    return tf.keras.models.load_model(model_path)


@st.cache_resource
def load_minmax_scaler():
    if os.path.exists(SCALER_PATH):
        with open(SCALER_PATH, "rb") as f:
            return pickle.load(f)
    data_dir = os.path.join(BASE_DIR, "data", "chest_xray")
    if os.path.exists(data_dir):
        from src.data_loader import load_chest_xray_dataset, split_and_scale

        X, y = load_chest_xray_dataset(data_dir=data_dir, img_size=(64, 64))
        _, _, _, _, _, scaler = split_and_scale(X, y, test_size=0.2)
        return scaler
    return None


# Header Banner
st.markdown(
    """
    <div class="hero-box">
        <h1>🫁 Sistem Deteksi Pneumonia pada Citra Chest X-Ray</h1>
        <p>UAS Praktikum Machine Learning 2026 — Kelompok 3 (2D CNN ResNet + PCA + SMOTE & ROS)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar
with st.sidebar:
    st.header("⚙️ Pengaturan Model")

    model_files = sorted(
        glob.glob(os.path.join(MODELS_DIR, "*.keras"))
        + glob.glob(os.path.join(MODELS_DIR, "*.h5"))
    )

    if not model_files:
        st.warning("Belum ada file model di folder `models/`. Jalankan skenario terlebih dahulu.")
        st.stop()

    model_names = [os.path.basename(m) for m in model_files]
    selected_name = st.selectbox("Pilih Model Skenario:", model_names, index=0)
    selected_path = os.path.join(MODELS_DIR, selected_name)
    model = load_keras_model(selected_path)

    st.success(f"Model aktif: `{selected_name}`")

    st.divider()
    st.subheader("ℹ️ Informasi Pipeline")
    st.markdown(
        """
        - **Arsitektur:** 2D CNN (ResNet)
        - **Ukuran Input:** `64 × 64 × 3` (RGB)
        - **Normalisasi:** MinMax `[0, 1]`
        - **Kelas:** `NORMAL` (0) vs `PNEUMONIA` (1)
        """
    )
    st.divider()
    st.caption("👥 **Kelompok 3:** Adel, Juanne, Nabila Risha")


# Tabs Utama
tab_pred, tab_eval, tab_grafik = st.tabs(
    ["🩺 Prediksi X-Ray", "📊 Perbandingan 6 Skenario", "🖼️ Grafik Evaluasi"]
)

# --- TAB 1: PREDIKSI ---
with tab_pred:
    col_upload, col_result = st.columns([1, 1], gap="large")

    with col_upload:
        st.subheader("1. Upload Citra Chest X-Ray")
        uploaded_file = st.file_uploader(
            "Pilih gambar X-Ray (.jpg, .jpeg, .png)",
            type=["jpg", "jpeg", "png"],
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption=f"File: {uploaded_file.name}", use_container_width=True)
        else:
            st.info("Silakan unggah gambar Chest X-Ray di atas untuk memulai prediksi.")

    with col_result:
        st.subheader("2. Hasil Analisis Model")
        if uploaded_file is not None:
            # Preprocessing sesuai pipeline training (resize 64x64 + MinMaxScaler)
            img_resized = image.resize((64, 64))
            img_array = np.asarray(img_resized, dtype=np.float32)
            scaler = load_minmax_scaler()
            if scaler is not None:
                img_scaled = scaler.transform(img_array.reshape(1, -1)).reshape(1, 64, 64, 3)
            else:
                img_scaled = np.expand_dims(img_array / 255.0, axis=0)

            if st.button("🔍 Analisis Citra Sekarang", type="primary", use_container_width=True):
                start_t = time.time()
                prob_pneumonia = float(model.predict(img_scaled, verbose=0)[0][0])
                infer_time = time.time() - start_t
                prob_normal = 1.0 - prob_pneumonia

                if prob_pneumonia >= 0.5:
                    label = "PNEUMONIA"
                    confidence = prob_pneumonia * 100
                    st.markdown(
                        f"""
                        <div class="result-card-pneumonia">
                            <h3 style="margin:0;">⚠️ Terdeteksi: PNEUMONIA</h3>
                            <p style="margin:0.4rem 0 0 0;">Model memprediksi adanya indikasi pneumonia dengan tingkat keyakinan <b>{confidence:.2f}%</b>.</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    label = "NORMAL"
                    confidence = prob_normal * 100
                    st.markdown(
                        f"""
                        <div class="result-card-normal">
                            <h3 style="margin:0;">✅ Hasil: NORMAL</h3>
                            <p style="margin:0.4rem 0 0 0;">Citra paru-paru diprediksi normal dengan tingkat keyakinan <b>{confidence:.2f}%</b>.</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.write("")
                m1, m2, m3 = st.columns([1.4, 1, 1])
                m1.metric("Prediksi", label)
                m2.metric("Keyakinan", f"{confidence:.2f}%")
                m3.metric("Waktu Prediksi", f"{infer_time:.3f} dtk")

                st.write("**Distribusi Probabilitas:**")
                st.write(f"NORMAL: `{prob_normal * 100:.2f}%`")
                st.progress(prob_normal)
                st.write(f"PNEUMONIA: `{prob_pneumonia * 100:.2f}%`")
                st.progress(prob_pneumonia)
        else:
            st.caption("Hasil diagnosis, tingkat keyakinan, dan waktu prediksi akan tampil di sini.")

# --- TAB 2: PERBANDINGAN SKENARIO ---
with tab_eval:
    st.subheader("Ringkasan Hasil Evaluasi Skenario 1 s/d 6")
    if os.path.exists(RESULTS_CSV):
        df_eval = pd.read_csv(RESULTS_CSV)

        c1, c2, c3 = st.columns(3)
        c1.metric("Akurasi Tertinggi", f"{df_eval['Akurasi (%)'].max():.2f}%")
        c2.metric("AUC / ROC Tertinggi", f"{df_eval['AUC_ROC'].max():.4f}")
        fastest_row = df_eval.loc[df_eval["Waktu_Training (s)"].idxmin()]
        c3.metric(
            "Training Tercepat",
            f"{fastest_row['Waktu_Training (s)']:.2f} dtk",
            delta=fastest_row["Skenario"],
        )

        st.dataframe(df_eval, use_container_width=True, hide_index=True)

        st.write("**Perbandingan Waktu Training Antar Skenario (detik):**")
        chart_df = df_eval.set_index("Skenario")[["Waktu_Training (s)"]]
        st.bar_chart(chart_df)
    else:
        st.info("File `results/hasil_evaluasi.csv` belum tersedia.")

# --- TAB 3: GRAFIK EVALUASI ---
with tab_grafik:
    st.subheader("Confusion Matrix & Kurva ROC")
    png_files = sorted(glob.glob(os.path.join(RESULTS_DIR, "eval_*.png")))
    if png_files:
        png_names = [os.path.basename(p) for p in png_files]
        chosen_png = st.selectbox("Pilih Grafik Skenario:", png_names)
        st.image(
            os.path.join(RESULTS_DIR, chosen_png),
            caption=chosen_png,
            use_container_width=True,
        )
    else:
        st.info("Belum ada grafik evaluasi di folder `results/`.")
