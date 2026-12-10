"""
Aplikasi Web (UI/UX) Deteksi Pneumonia pada Citra Chest X-Ray
Menggunakan Model Terbaik dari 6 Skenario Eksperimen 2D CNN (ResNet).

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
    page_title="PneumoScan AI — Deteksi Pneumonia Chest X-Ray",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS untuk tampilan seperti web aplikasi medis profesional
st.markdown(
    """
    <style>
    /* Sembunyikan menu/footer bawaan Streamlit agar terlihat seperti web app */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .navbar-hero {
        background: linear-gradient(120deg, #0b3954 0%, #087e8b 100%);
        padding: 1.6rem 2rem;
        border-radius: 16px;
        color: #ffffff;
        box-shadow: 0 8px 24px rgba(11, 57, 84, 0.16);
        margin-bottom: 1.4rem;
    }
    .navbar-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.18);
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.3px;
        margin-bottom: 0.5rem;
    }
    .navbar-hero h1 {
        margin: 0;
        font-size: 1.95rem;
        font-weight: 700;
    }
    .navbar-hero p {
        margin: 0.35rem 0 0 0;
        opacity: 0.92;
        font-size: 0.96rem;
    }
    .panel-card {
        background: #ffffff;
        border: 1px solid #e6ecf2;
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
    }
    .best-model-banner {
        background: #f0f9ff;
        border: 1px solid #bae6fd;
        border-left: 5px solid #0284c7;
        border-radius: 10px;
        padding: 0.85rem 1.1rem;
        color: #0c4a6e;
        font-size: 0.92rem;
        margin-bottom: 1.1rem;
    }
    .result-card-normal {
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
        border: 1px solid #a7f3d0;
        border-left: 6px solid #059669;
        padding: 1.2rem 1.4rem;
        border-radius: 12px;
        color: #064e3b;
    }
    .result-card-pneumonia {
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
        border: 1px solid #fecaca;
        border-left: 6px solid #dc2626;
        padding: 1.2rem 1.4rem;
        border-radius: 12px;
        color: #7f1d1d;
    }
    .app-footer {
        text-align: center;
        color: #64748b;
        font-size: 0.84rem;
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid #e2e8f0;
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

# Pemetaan nama file model ke label yang mudah dipahami
SCENARIO_LABELS = {
    "model_skenario_1.keras": "Skenario 1 — Baseline (ResNet) ⭐ Model Terbaik",
    "model_skenario_2.keras": "Skenario 2 — PCA + ResNet",
    "model_skenario_3.keras": "Skenario 3 — SMOTE + ResNet",
    "model_skenario_4.keras": "Skenario 4 — ROS + ResNet",
    "model_skenario_5.keras": "Skenario 5 — PCA + SMOTE + ResNet",
    "model_skenario_6.keras": "Skenario 6 — PCA + ROS + ResNet",
}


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


# Header Web App
st.markdown(
    """
    <div class="navbar-hero">
        <span class="navbar-badge">DEEP LEARNING MEDICAL IMAGING • 2D CNN RESNET</span>
        <h1>🫁 PneumoScan AI — Deteksi Pneumonia Chest X-Ray</h1>
        <p>Sistem klasifikasi citra rontgen paru-paru otomatis berbasis 2D CNN (ResNet), PCA, SMOTE &amp; ROS</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar
with st.sidebar:
    st.header("⚙️ Panel Kontrol Model")

    model_files = sorted(
        glob.glob(os.path.join(MODELS_DIR, "*.keras"))
        + glob.glob(os.path.join(MODELS_DIR, "*.h5"))
    )

    if not model_files:
        st.warning("Belum ada model di folder `models/`. Jalankan skenario terlebih dahulu.")
        st.stop()

    model_names = [os.path.basename(m) for m in model_files]
    selected_name = st.selectbox(
        "Pilih Model Skenario:",
        model_names,
        index=0,
        format_func=lambda fn: SCENARIO_LABELS.get(fn, fn),
    )
    selected_path = os.path.join(MODELS_DIR, selected_name)
    model = load_keras_model(selected_path)

    if selected_name == "model_skenario_1.keras":
        st.success("⭐ **Model Terbaik Aktif**\n\nAkurasi 100% | AUC 1.0 | Komputasi Tercepat")
    else:
        st.info(f"Model aktif: `{SCENARIO_LABELS.get(selected_name, selected_name)}`")

    st.divider()
    st.subheader("🔬 Spesifikasi Pipeline")
    st.markdown(
        """
        - **Arsitektur:** 2D CNN (ResNet)
        - **Dimensi Input:** `64 × 64 × 3` (RGB)
        - **Normalisasi:** `MinMaxScaler` (Train-fit)
        - **Pembagian Data:** 80% Train / 20% Test
        - **Target Kelas:** `NORMAL` vs `PNEUMONIA`
        """
    )
    st.divider()
    st.caption("👥 **Kelompok 3 — UAS ML 2026**\nAdel • Juanne • Nabila Risha")


# Info Banner Model Terbaik sesuai ketentuan dosen
st.markdown(
    """
    <div class="best-model-banner">
        <b>🏆 Info Pemilihan Model Terbaik:</b> Dari 6 skenario eksperimen, seluruhnya mencapai akurasi <b>100.0%</b> dan AUC <b>1.0000</b>.
        <b>Skenario 1 (Baseline ResNet)</b> dipilih sebagai <b>model utama terbaik</b> karena memiliki waktu komputasi paling efisien
        (Training <b>50.15 detik</b>, Testing <b>0.37 detik</b>). Anda juga dapat mencoba model skenario lainnya melalui panel sebelah kiri.
    </div>
    """,
    unsafe_allow_html=True,
)

# Navigasi Tab
tab_pred, tab_eval, tab_grafik = st.tabs(
    ["🩺 Diagnosis Citra X-Ray", "📊 Perbandingan 6 Skenario", "🖼️ Grafik Evaluasi Model"]
)

# --- TAB 1: DIAGNOSIS ---
with tab_pred:
    col_upload, col_result = st.columns([1, 1.1], gap="large")

    with col_upload:
        st.subheader("1. Unggah Citra Rontgen (Chest X-Ray)")
        uploaded_file = st.file_uploader(
            "Format didukung: JPG, JPEG, PNG",
            type=["jpg", "jpeg", "png"],
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption=f"Pratinjau Citra: {uploaded_file.name}", use_container_width=True)
            st.caption(f"Resolusi asli: {image.size[0]} × {image.size[1]} px → diproses ke 64 × 64 px")
        else:
            st.info("Silakan unggah gambar Chest X-Ray untuk memulai analisis AI.")

    with col_result:
        st.subheader("2. Hasil Analisis & Diagnosis AI")
        if uploaded_file is not None:
            img_resized = image.resize((64, 64))
            img_array = np.asarray(img_resized, dtype=np.float32)
            scaler = load_minmax_scaler()
            if scaler is not None:
                img_scaled = scaler.transform(img_array.reshape(1, -1)).reshape(1, 64, 64, 3)
            else:
                img_scaled = np.expand_dims(img_array / 255.0, axis=0)

            if st.button("🔍 Mulai Analisis Citra", type="primary", use_container_width=True):
                with st.spinner("Menganalisis citra menggunakan 2D CNN ResNet..."):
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
                            <p style="margin:0.4rem 0 0 0;">Model mendeteksi indikasi pneumonia pada citra paru-paru dengan tingkat keyakinan <b>{confidence:.2f}%</b>.</p>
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
                            <p style="margin:0.4rem 0 0 0;">Citra paru-paru diprediksi dalam kondisi normal dengan tingkat keyakinan <b>{confidence:.2f}%</b>.</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.write("")
                m1, m2, m3 = st.columns([1.4, 1, 1])
                m1.metric("Status Prediksi", label)
                m2.metric("Tingkat Keyakinan", f"{confidence:.2f}%")
                m3.metric("Waktu Inferensi", f"{infer_time:.3f} dtk")

                st.write("**Distribusi Probabilitas Kelas:**")
                st.write(f"• NORMAL: `{prob_normal * 100:.2f}%`")
                st.progress(prob_normal)
                st.write(f"• PNEUMONIA: `{prob_pneumonia * 100:.2f}%`")
                st.progress(prob_pneumonia)

                st.caption(
                    "Catatan: Aplikasi ini merupakan prototipe akademik UAS Praktikum Machine Learning "
                    "dan tidak menggantikan pemeriksaan klinis oleh tenaga medis."
                )
        else:
            st.markdown(
                """
                <div class="panel-card">
                    <b>Panduan Penggunaan:</b><br>
                    1. Pilih model skenario di panel kiri (default: <b>Skenario 1 — Model Terbaik</b>).<br>
                    2. Unggah citra Chest X-Ray pada kolom sebelah kiri.<br>
                    3. Klik tombol <b>Mulai Analisis Citra</b> untuk melihat hasil prediksi &amp; probabilitas.
                </div>
                """,
                unsafe_allow_html=True,
            )

# --- TAB 2: PERBANDINGAN 6 SKENARIO ---
with tab_eval:
    st.subheader("Perbandingan Performa & Waktu Komputasi (Skenario 1 s/d 6)")
    if os.path.exists(RESULTS_CSV):
        df_eval = pd.read_csv(RESULTS_CSV)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Akurasi Terbaik", f"{df_eval['Akurasi (%)'].max():.2f}%", "Target > 85%")
        c2.metric("AUC / ROC Terbaik", f"{df_eval['AUC_ROC'].max():.4f}")
        fastest_row = df_eval.loc[df_eval["Waktu_Training (s)"].idxmin()]
        c3.metric("Training Tercepat", f"{fastest_row['Waktu_Training (s)']:.2f} dtk", fastest_row["Skenario"])
        fastest_test = df_eval.loc[df_eval["Waktu_Testing (s)"].idxmin()]
        c4.metric("Testing Tercepat", f"{fastest_test['Waktu_Testing (s)']:.2f} dtk", fastest_test["Skenario"])

        st.write("")
        st.dataframe(df_eval, use_container_width=True, hide_index=True)

        st.write("**Grafik Perbandingan Waktu Training Antar Skenario (detik):**")
        chart_df = df_eval.set_index("Skenario")[["Waktu_Training (s)"]]
        st.bar_chart(chart_df)
    else:
        st.info("File `results/hasil_evaluasi.csv` belum tersedia.")

# --- TAB 3: GRAFIK EVALUASI ---
with tab_grafik:
    st.subheader("Visualisasi Confusion Matrix & Kurva ROC")
    png_files = sorted(glob.glob(os.path.join(RESULTS_DIR, "eval_*.png")))
    if png_files:
        png_names = [os.path.basename(p) for p in png_files]
        chosen_png = st.selectbox("Pilih Grafik Evaluasi Skenario:", png_names)
        st.image(
            os.path.join(RESULTS_DIR, chosen_png),
            caption=f"Hasil Evaluasi: {chosen_png}",
            use_container_width=True,
        )
    else:
        st.info("Belum ada grafik evaluasi di folder `results/`.")

# Footer Web App
st.markdown(
    """
    <div class="app-footer">
        © 2026 <b>PneumoScan AI</b> — Kelompok 3 (Adel, Juanne, Nabila Risha) | UAS Praktikum Machine Learning
    </div>
    """,
    unsafe_allow_html=True,
)
