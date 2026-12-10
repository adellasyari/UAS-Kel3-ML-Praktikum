"""
Aplikasi Streamlit untuk Klasifikasi Citra Chest X-Ray (NORMAL vs PNEUMONIA)
menggunakan model terbaik dari 6 skenario eksperimen 2D CNN (ResNet).

Cara menjalankan:
    streamlit run app/app.py
"""

import os
import glob
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import tensorflow as tf

st.set_page_config(
    page_title="Klasifikasi Pneumonia - ResNet 2D CNN",
    page_icon="🫁",
    layout="centered",
)

st.title("🫁 Deteksi Pneumonia pada Citra Chest X-Ray")
st.caption("UAS Praktikum Machine Learning 2026 — Kelompok 3 (2D CNN ResNet + PCA + SMOTE & ROS)")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_CSV = os.path.join(BASE_DIR, "results", "hasil_evaluasi.csv")


@st.cache_resource
def load_keras_model(model_path):
    return tf.keras.models.load_model(model_path)


# Tampilkan tabel perbandingan hasil evaluasi jika sudah ada
if os.path.exists(RESULTS_CSV):
    with st.expander("📊 Tabel Perbandingan Evaluasi Skenario 1 s/d 6", expanded=False):
        df_eval = pd.read_csv(RESULTS_CSV)
        st.dataframe(df_eval, use_container_width=True)

# Cari file model (.keras / .h5) di folder models/
model_files = sorted(
    glob.glob(os.path.join(MODELS_DIR, "*.keras"))
    + glob.glob(os.path.join(MODELS_DIR, "*.h5"))
)

if not model_files:
    st.warning(
        "Belum ada model tersimpan di folder `models/`. "
        "Jalankan notebook skenario terlebih dahulu untuk menyimpan model (`.keras`)."
    )
    st.stop()

model_names = [os.path.basename(m) for m in model_files]
selected_name = st.selectbox("Pilih Model Terbaik:", model_names)
selected_path = os.path.join(MODELS_DIR, selected_name)
model = load_keras_model(selected_path)

st.divider()

# Upload gambar Chest X-Ray
uploaded_file = st.file_uploader(
    "Upload Gambar Chest X-Ray (.jpg, .jpeg, .png)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Citra Chest X-Ray yang Diunggah", use_container_width=True)

    # Preprocessing sesuai pipeline (resize 64x64 + normalisasi 0-1)
    img_resized = image.resize((64, 64))
    img_array = np.asarray(img_resized, dtype=np.float32) / 255.0
    img_batch = np.expand_dims(img_array, axis=0)

    if st.button("🔍 Prediksi Sekarang", type="primary"):
        prob = float(model.predict(img_batch, verbose=0)[0][0])

        if prob >= 0.5:
            label = "PNEUMONIA"
            confidence = prob * 100
            st.error(f"**Hasil Prediksi: {label}** (Keyakinan: {confidence:.2f}%)")
        else:
            label = "NORMAL"
            confidence = (1.0 - prob) * 100
            st.success(f"**Hasil Prediksi: {label}** (Keyakinan: {confidence:.2f}%)")

