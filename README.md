# UAS Praktikum Machine Learning 2026 — Kelompok 3

Repository resmi Kelompok 3 untuk pengerjaan **Ujian Akhir Semester (UAS) Praktikum Machine Learning Tahun Akademik 2026/2027**.

---

## 1. Anggota Kelompok
- **Adel** (`adellasyari`) — *Git Master*
- **Juanne** (`juannemeilanie`)
- **Nabila Risha** (`nabilarishajuliana`)

---

## 2. Spesifikasi Tugas (Bagian II: Klasifikasi Deep Learning — CNN)
- **Dataset:** [Chest X-Ray Images (Pneumonia) — Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- **Algoritma Utama:** 2D CNN (ResNet)
- **Ekstraksi Fitur:** Principal Component Analysis (PCA)
- **Penanganan Imbalanced Data:** SMOTE & Random Over-Sampling (ROS)

---

## 3. Ketentuan Wajib dari Dosen
Seluruh anggota **wajib** mengikuti standar eksperimen berikut agar hasil antar skenario bisa dibandingkan secara adil:
1. **Pembagian Data (Split):** `80%` Data Training dan `20%` Data Testing untuk **seluruh** skenario.
2. **Target Performa:** Akurasi minimal **> 85%**.
3. **Metrik Evaluasi Klasifikasi (Wajib Dicatat Semua):**
   - Akurasi
   - Presisi
   - Recall
   - AUC / ROC
   - **Waktu Komputasi** (Waktu Training dan Waktu Testing)
4. **Alur 6 Skenario Eksperimen (Wajib Dikerjakan Semua):**
   | Skenario | Tahapan Proses & Evaluasi | File Notebook |
   | :--- | :--- | :--- |
   | **Skenario 1 (Baseline)** | Cek Missing Value → MinMaxScaler → 2D CNN (ResNet) → Evaluasi | `notebooks/01_baseline_resnet.ipynb` |
   | **Skenario 2 (Ekstraksi Fitur)** | Cek Missing Value → MinMaxScaler → **PCA** → 2D CNN (ResNet) → Evaluasi | `notebooks/02_pca_resnet.ipynb` |
   | **Skenario 3 (Imbalanced 1)** | Cek Missing Value → MinMaxScaler → **SMOTE** → 2D CNN (ResNet) → Evaluasi | `notebooks/03_smote_resnet.ipynb` |
   | **Skenario 4 (Imbalanced 2)** | Cek Missing Value → MinMaxScaler → **ROS** → 2D CNN (ResNet) → Evaluasi | `notebooks/04_ros_resnet.ipynb` |
   | **Skenario 5 (Fitur + Imbalanced 1)** | Cek Missing Value → MinMaxScaler → **PCA** → **SMOTE** → 2D CNN (ResNet) → Evaluasi | `notebooks/05_pca_smote_resnet.ipynb` |
   | **Skenario 6 (Fitur + Imbalanced 2)** | Cek Missing Value → MinMaxScaler → **PCA** → **ROS** → 2D CNN (ResNet) → Evaluasi | `notebooks/06_pca_ros_resnet.ipynb` |

---

## 4. Pembagian Tugas Kelompok
Pembagian ini dibuat agar setiap anggota memegang file berbeda dan terhindar dari bentrok (*merge conflict*) saat `git push`:

### 👤 Juanne (`juannemeilanie`)
- **Eksperimen:**
  - Mengerjakan **Skenario 1** (`notebooks/01_baseline_resnet.ipynb`)
  - Mengerjakan **Skenario 2** (`notebooks/02_pca_resnet.ipynb`)
- **Modul Bersama (`src/`):** Menyiapkan fungsi *data loader*, split `80:20`, `MinMaxScaler`, dan arsitektur dasar **2D CNN (ResNet)**.
- **Laporan (`.pdf`):** Menulis bagian Pra-pemrosesan Data, Ekstraksi Fitur (PCA), serta hasil Skenario 1 & 2.

### 👤 Adel (`adellasyari`) — *Git Master*
- **Eksperimen:**
  - Mengerjakan **Skenario 3** (`notebooks/03_smote_resnet.ipynb`)
  - Mengerjakan **Skenario 4** (`notebooks/04_ros_resnet.ipynb`)
- **Modul Bersama (`src/` & `results/`):** Menyiapkan fungsi evaluasi metrik (Akurasi, Presisi, Recall, AUC/ROC, timer training/testing) serta merekap **tabel perbandingan Skenario 1 s/d 6** di `results/`.
- **Laporan (`.pdf`):** Menulis bagian Penanganan Imbalanced Data (SMOTE & ROS), Analisis Perbandingan Antar Skenario, dan Efisiensi Waktu Komputasi.

### 👤 Nabila Risha (`nabilarishajuliana`)
- **Eksperimen:**
  - Mengerjakan **Skenario 5** (`notebooks/05_pca_smote_resnet.ipynb`)
  - Mengerjakan **Skenario 6** (`notebooks/06_pca_ros_resnet.ipynb`)
- **Antarmuka UI/UX (`app/`):** Membangun aplikasi **Streamlit / Flask** menggunakan **model terbaik** dari hasil evaluasi 6 skenario.
- **Laporan (`.pdf`):** Menulis bagian Hyperparameter Tuning, Hasil Antarmuka (UI/UX), dan Kesimpulan akhir.

---

## 5. Luaran Wajib yang Harus Dikumpulkan
1. **File Kode Program (`.ipynb` / `.py`):** Seluruh tahapan pra-pemrosesan, pembangunan model, pengujian 6 skenario, dan pencatatan waktu komputasi.
2. **Antarmuka (UI/UX) (`app/`):** Aplikasi Streamlit / Flask untuk model terbaik dari 6 skenario.
3. **Laporan Analisis (`.pdf`) di `docs/`:** Wajib memuat:
   - Input fitur dan Output fitur
   - Hyperparameter tuning
   - Hasil seluruh tahapan (Pre-processing, Ekstraksi fitur, Training, Testing)
   - Tabel perbandingan hasil evaluasi antar skenario (Skenario 1 s/d 6)
   - Hasil Antarmuka (UI/UX)
   - Analisis pengaruh ekstraksi fitur (PCA), penanganan imbalanced data (SMOTE & ROS), serta efisiensi waktu komputasi.

---

## 6. Cara Setup Pertama Kali di Laptop Masing-Masing
1. **Terima Undangan GitHub:** Cek email / notifikasi GitHub dan klik **Accept invitation**.
2. **Clone Repository:**
   ```powershell
   git clone https://github.com/adellasyari/UAS-Kel3-ML-Praktikum.git
   cd UAS-Kel3-ML-Praktikum
   ```
3. **Buat Virtual Environment & Install Library:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
4. **Siapkan Dataset Lokal:** Download dataset dari Kaggle (lihat `data/README.md`) dan ekstrak ke dalam folder `data/`.
   > ⚠️ **PENTING:** Jangan pernah meng-upload/push gambar dataset ke GitHub! Folder `data/` sudah otomatis di-ignore oleh `.gitignore`.

---

## 7. Aturan Wajib Git Saat Kerja Bareng
1. **Selalu `pull` sebelum mulai ngoding** agar mendapat update terbaru dari teman:
   ```powershell
   git pull origin main
   ```
2. **Kerjakan hanya di file bagianmu** (jangan mengedit file `.ipynb` milik teman secara bersamaan).
3. **Simpan & upload perubahan setelah selesai:**
   ```powershell
   git add .
   git commit -m "Selesai skenario X - [Nama]"
   git push origin main
   ```
4. Jika muncul error saat `git push` (*rejected / non-fast-forward*), jalankan `git pull origin main` terlebih dahulu, baru `git push origin main` lagi.
