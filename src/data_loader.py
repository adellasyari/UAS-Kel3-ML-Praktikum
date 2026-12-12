"""
Modul untuk memuat dataset Chest X-Ray Pneumonia (versi UPGRADE).

Perubahan dari versi awal:
- Mendukung dataset Kaggle PENUH (5.856 citra) dengan rasio IMBALANCED asli.
- Image size default 128x128 (standar medical imaging), GRAYSCALE (1 channel).
- Parameter max_normal / max_pneumonia untuk subsample tapi tetap preserve
  rasio imbalanced (default: ambil semua).
- Scaler disimpan ke models/minmax_scaler.pkl supaya app.py tidak perlu
  reload dataset.
"""

import os
import pickle
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

LABEL_MAP = {"NORMAL": 0, "PNEUMONIA": 1}


def load_chest_xray_dataset(
    data_dir="../data/chest_xray",
    img_size=(128, 128),
    grayscale=True,
    max_normal=None,
    max_pneumonia=None,
    random_state=42,
):
    """
    Memuat seluruh gambar dari folder train/test/val digabung menjadi satu.

    Parameters
    ----------
    data_dir : str
        Path ke folder chest_xray (yang berisi sub-folder train/, test/, val/).
    img_size : tuple
        Ukuran target (H, W). Default 128x128.
    grayscale : bool
        True -> 1 channel (hemat memori 3x). False -> 3 channel RGB.
    max_normal, max_pneumonia : int | None
        Batas jumlah citra per kelas. Gunakan untuk "fast mode" di laptop
        yang kurang kuat. None (default) = ambil semua.

    Returns
    -------
    X : np.ndarray shape (N, H, W, C)
    y : np.ndarray shape (N,)
    """
    channels = 1 if grayscale else 3
    rng = np.random.default_rng(random_state)

    if not os.path.exists(data_dir):
        raise FileNotFoundError(
            f"Folder dataset '{data_dir}' tidak ditemukan. "
            "Pastikan dataset Kaggle sudah diekstrak ke folder data/chest_xray/."
        )

    # Kumpulkan path file per kelas, gabungkan train/test/val dulu
    subfolders = ["train", "test", "val"]
    search_roots = [
        os.path.join(data_dir, sub)
        for sub in subfolders
        if os.path.isdir(os.path.join(data_dir, sub))
    ]
    if not search_roots:
        search_roots = [data_dir]

    paths_per_class = {"NORMAL": [], "PNEUMONIA": []}
    for root in search_roots:
        for class_name in LABEL_MAP:
            class_dir = os.path.join(root, class_name)
            if not os.path.isdir(class_dir):
                continue
            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                    paths_per_class[class_name].append(os.path.join(class_dir, fname))

    # Subsample per kelas kalau user minta "fast mode"
    for class_name, limit in [("NORMAL", max_normal), ("PNEUMONIA", max_pneumonia)]:
        paths = paths_per_class[class_name]
        if limit is not None and len(paths) > limit:
            idx = rng.choice(len(paths), size=limit, replace=False)
            paths_per_class[class_name] = [paths[i] for i in idx]

    # Load gambar
    images = []
    labels = []
    corrupted = []
    mode = "L" if grayscale else "RGB"

    for class_name, label in LABEL_MAP.items():
        for fpath in paths_per_class[class_name]:
            try:
                with Image.open(fpath) as img:
                    img_proc = img.convert(mode).resize(img_size, Image.BILINEAR)
                    arr = np.asarray(img_proc, dtype=np.float32)
                    if grayscale:
                        arr = arr[..., np.newaxis]  # (H, W) -> (H, W, 1)
                    images.append(arr)
                    labels.append(label)
            except Exception:
                corrupted.append(fpath)

    X = np.array(images, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)

    # Cek missing value
    missing = int(np.isnan(X).sum() + np.isinf(X).sum())

    n_normal = int(np.sum(y == 0))
    n_pneu = int(np.sum(y == 1))
    ratio = n_pneu / max(n_normal, 1)

    print("=" * 56)
    print("=== Ringkasan Dataset Chest X-Ray ===")
    print(f"Total citra terbaca : {len(X)}")
    print(f"File rusak/dilewati : {len(corrupted)}")
    print(f"Missing value (NaN) : {missing}")
    print(f"Shape per citra     : {X.shape[1:]}  (grayscale={grayscale})")
    print(f"Distribusi kelas    : NORMAL={n_normal}, PNEUMONIA={n_pneu}")
    print(f"Rasio imbalance     : 1 : {ratio:.2f}  (NORMAL : PNEUMONIA)")
    print("=" * 56)

    if missing > 0:
        X = np.nan_to_num(X, nan=0.0, posinf=255.0, neginf=0.0)

    return X, y


def split_and_scale(
    X, y,
    test_size=0.2,
    random_state=42,
    scaler_save_path=None,
):
    """
    Split 80:20 stratified + MinMaxScaler (fit DI DATA TRAINING SAJA).

    Parameters
    ----------
    scaler_save_path : str | None
        Jika diisi, scaler akan disimpan sebagai pickle di path tersebut.
        Diperlukan oleh app Streamlit supaya tidak perlu reload dataset.

    Returns
    -------
    X_train_scaled, X_test_scaled : shape (N, H*W*C)  -- FLAT
    y_train, y_test
    img_shape : tuple (H, W, C)  -- untuk reshape kembali ke tensor citra
    scaler : objek MinMaxScaler yang sudah di-fit
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    img_shape = X_train.shape[1:]

    X_train_flat = X_train.reshape(len(X_train), -1)
    X_test_flat = X_test.reshape(len(X_test), -1)

    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train_flat)
    X_test_scaled = scaler.transform(X_test_flat)

    n_tr_norm = int(np.sum(y_train == 0))
    n_tr_pneu = int(np.sum(y_train == 1))
    n_te_norm = int(np.sum(y_test == 0))
    n_te_pneu = int(np.sum(y_test == 1))

    print("\n=== Split 80:20 + MinMaxScaler (fit on train only) ===")
    print(f"Data Train (80%) : {X_train_scaled.shape}, "
          f"NORMAL={n_tr_norm}, PNEUMONIA={n_tr_pneu}  "
          f"(rasio 1:{n_tr_pneu / max(n_tr_norm,1):.2f})")
    print(f"Data Test  (20%) : {X_test_scaled.shape}, "
          f"NORMAL={n_te_norm}, PNEUMONIA={n_te_pneu}")

    if scaler_save_path is not None:
        os.makedirs(os.path.dirname(scaler_save_path), exist_ok=True)
        with open(scaler_save_path, "wb") as f:
            pickle.dump({"scaler": scaler, "img_shape": img_shape}, f)
        print(f"Scaler disimpan ke : {scaler_save_path}")

    return X_train_scaled, X_test_scaled, y_train, y_test, img_shape, scaler


def compute_class_weight(y_train):
    """
    Hitung class_weight berbanding terbalik dengan frekuensi kelas.
    Dipakai di model.fit(class_weight=...) untuk baseline / PCA tanpa resampling.
    """
    from sklearn.utils.class_weight import compute_class_weight as _cw
    classes = np.unique(y_train)
    weights = _cw(class_weight="balanced", classes=classes, y=y_train)
    cw = {int(c): float(w) for c, w in zip(classes, weights)}
    print(f"Class weight (balanced) : {cw}")
    return cw
