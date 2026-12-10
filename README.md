# UAS Praktikum Machine Learning 2026 — Kelompok 3

Proyek Ujian Akhir Semester (UAS) Praktikum Machine Learning Tahun Akademik 2026/2027.

## Anggota Kelompok
- **Juanne**
- **Adel**
- **Risha**

## Spesifikasi Tugas (Bagian 2)
- **Dataset:** [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- **Algoritma Utama:** 2D CNN (ResNet)
- **Ekstraksi Fitur:** Principal Component Analysis (PCA)
- **Penanganan Imbalanced Data:** SMOTE & Random Over-Sampling (ROS)
- **Pembagian Data:** 80% Training, 20% Testing
- **Target Performa:** Akurasi > 85%
- **Metrik Evaluasi:** Akurasi, Presisi, Recall, AUC/ROC, dan Waktu Komputasi (Training & Testing)

## Skenario Eksperimen
1. **Skenario 1 (Baseline):** Cek Missing Value → MinMaxScaler → 2D CNN (ResNet) → Evaluasi
2. **Skenario 2 (Ekstraksi Fitur):** Cek Missing Value → MinMaxScaler → PCA → 2D CNN (ResNet) → Evaluasi
3. **Skenario 3 (Imbalanced 1):** Cek Missing Value → MinMaxScaler → SMOTE → 2D CNN (ResNet) → Evaluasi
4. **Skenario 4 (Imbalanced 2):** Cek Missing Value → MinMaxScaler → ROS → 2D CNN (ResNet) → Evaluasi
5. **Skenario 5 (Fitur + Imbalanced 1):** Cek Missing Value → MinMaxScaler → PCA → SMOTE → 2D CNN (ResNet) → Evaluasi
6. **Skenario 6 (Fitur + Imbalanced 2):** Cek Missing Value → MinMaxScaler → PCA → ROS → 2D CNN (ResNet) → Evaluasi

## Struktur Folder
```text
UAS-Kel3-ML-Praktikum/
├── data/          # Dataset lokal (di-ignore Git, lihat data/README.md)
├── notebooks/     # Notebook eksperimen Skenario 1 s/d 6
├── src/           # Modul Python bersama (preprocessing, PCA, evaluasi)
├── app/           # Antarmuka UI/UX (Streamlit / Flask) untuk model terbaik
├── models/        # Bobot model terbaik (di-ignore jika berukuran besar)
├── results/       # Tabel perbandingan metrik & grafik hasil evaluasi
└── docs/          # Laporan analisis (.pdf)
```

## Cara Setup Lokal
1. **Clone repository:**
   ```bash
   git clone <URL_REPOSITORY_GITHUB>
   cd UAS-Kel3-ML-Praktikum
   ```
2. **Buat virtual environment & install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. **Download dataset:** Ikuti petunjuk di `data/README.md`.

## Aturan Kolaborasi Git Tim
- Selalu jalankan `git pull origin main` sebelum mulai mengerjakan tugas.
- Kerjakan skenario di file notebook masing-masing atau gunakan branch terpisah (`git checkout -b nama-fitur`) agar terhindar dari *merge conflict*.
- Jangan pernah meng-upload dataset gambar ke Git.

