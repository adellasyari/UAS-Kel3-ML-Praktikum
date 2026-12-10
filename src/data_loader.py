"""
Modul untuk memuat dataset Chest X-Ray Pneumonia,
cek missing value, split 80:20, dan MinMaxScaler.
"""

import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# Mapping label kelas
LABEL_MAP = {"NORMAL": 0, "PNEUMONIA": 1}


def load_chest_xray_dataset(data_dir="../data/chest_xray", img_size=(64, 64)):
    """
    Memuat seluruh gambar dari folder train/test/val (jika ada),
    sekaligus mengecek file yang rusak/kosong (missing value).
    """
    images = []
    labels = []
    corrupted_files = []

    if not os.path.exists(data_dir):
        raise FileNotFoundError(
            f"Folder dataset '{data_dir}' tidak ditemukan. "
            "Pastikan dataset Kaggle sudah diekstrak ke folder data/."
        )

    # Cari subfolder train, test, val atau langsung folder NORMAL/PNEUMONIA
    subfolders = ["train", "test", "val"]
    search_roots = [
        os.path.join(data_dir, sub)
        for sub in subfolders
        if os.path.isdir(os.path.join(data_dir, sub))
    ]
    if not search_roots:
        search_roots = [data_dir]

    for root in search_roots:
        for class_name, label in LABEL_MAP.items():
            class_dir = os.path.join(root, class_name)
            if not os.path.isdir(class_dir):
                continue

            for fname in os.listdir(class_dir):
                if not fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                    continue

                fpath = os.path.join(class_dir, fname)
                try:
                    with Image.open(fpath) as img:
                        img_rgb = img.convert("RGB").resize(img_size)
                        arr = np.asarray(img_rgb, dtype=np.float32)
                        images.append(arr)
                        labels.append(label)
                except Exception:
                    corrupted_files.append(fpath)

    X = np.array(images, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)

    # Cek missing value (NaN / Inf) pada array gambar
    missing_count = int(np.isnan(X).sum() + np.isinf(X).sum())

    print("=== Ringkasan Dataset ===")
    print(f"Total gambar terbaca : {len(X)}")
    print(f"File rusak/dilewati  : {len(corrupted_files)}")
    print(f"Missing value (NaN)  : {missing_count}")
    print(f"Distribusi kelas     : NORMAL={np.sum(y == 0)}, PNEUMONIA={np.sum(y == 1)}")

    if missing_count > 0:
        X = np.nan_to_num(X, nan=0.0, posinf=255.0, neginf=0.0)
        print("Missing value telah ditangani dengan np.nan_to_num.")

    return X, y


def split_and_scale(X, y, test_size=0.2, random_state=42):
    """
    Membagi data menjadi 80% training & 20% testing (stratified),
    lalu melakukan normalisasi menggunakan MinMaxScaler (fit di data train).
    Mengembalikan data dalam bentuk flat (untuk PCA/SMOTE/ROS) dan shape gambar.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    img_shape = X_train.shape[1:]  # (H, W, C)

    # Flatten ke 2D agar bisa diproses oleh MinMaxScaler, PCA, SMOTE, dan ROS
    X_train_flat = X_train.reshape(len(X_train), -1)
    X_test_flat = X_test.reshape(len(X_test), -1)

    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train_flat)
    X_test_scaled = scaler.transform(X_test_flat)

    print("\n=== Split & MinMaxScaler ===")
    print(f"Data Train (80%) : {X_train_scaled.shape}, NORMAL={np.sum(y_train == 0)}, PNEUMONIA={np.sum(y_train == 1)}")
    print(f"Data Test  (20%) : {X_test_scaled.shape}, NORMAL={np.sum(y_test == 0)}, PNEUMONIA={np.sum(y_test == 1)}")

    return X_train_scaled, X_test_scaled, y_train, y_test, img_shape, scaler

