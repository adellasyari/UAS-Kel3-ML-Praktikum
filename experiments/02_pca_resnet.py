"""
Skenario 2 (PCA): Ekstraksi fitur dengan PCA -> rekonstruksi -> 2D CNN ResNet.
Alur: Cek Missing Value -> Split 80:20 -> MinMaxScaler -> PCA -> inverse_transform -> CNN -> Evaluasi.

Catatan versi UPGRADE:
- PCA di sini berfungsi sebagai DIMENSIONALITY REDUCTION + DENOISING FILTER.
  256 komponen dari 16.384 fitur (128x128x1) ~ 1.6% dimensi, tapi menyimpan
  mayoritas variansi (ditampilkan di log).
- Tetap pakai class_weight supaya fair dibandingkan baseline.
"""

import time
import numpy as np
from sklearn.decomposition import PCA

from _common import (
    BASE_DIR, DATA_DIR, RESULTS_DIR, MODELS_DIR, SCALER_PATH,
    IMG_SIZE, GRAYSCALE, INPUT_SHAPE, MAX_NORMAL, MAX_PNEUMONIA,
    EPOCHS, BATCH_SIZE, LEARNING_RATE, PATIENCE, PCA_N_COMPONENTS, SEED,
    set_seed, ensure_dirs, banner,
)
from src.data_loader import load_chest_xray_dataset, split_and_scale, compute_class_weight
from src.model_resnet import build_resnet_2d
from src.evaluation import evaluate_and_save
from src.utils import default_callbacks

SCENARIO_NAME = "Skenario 2 (PCA)"
MODEL_FILE = "model_skenario_2.keras"


def main():
    banner(SCENARIO_NAME)
    set_seed()
    ensure_dirs()

    X, y = load_chest_xray_dataset(
        data_dir=DATA_DIR, img_size=IMG_SIZE, grayscale=GRAYSCALE,
        max_normal=MAX_NORMAL, max_pneumonia=MAX_PNEUMONIA,
    )
    X_train_sc, X_test_sc, y_train, y_test, img_shape, _ = split_and_scale(
        X, y, test_size=0.2, scaler_save_path=SCALER_PATH,
    )

    # 2. PCA: reduksi dimensi + denoising
    pca = PCA(n_components=PCA_N_COMPONENTS, svd_solver="randomized", random_state=SEED)
    X_train_feat = pca.fit_transform(X_train_sc)
    X_test_feat = pca.transform(X_test_sc)
    var_kept = pca.explained_variance_ratio_.sum() * 100
    print(f"\nPCA : {X_train_sc.shape[1]} -> {X_train_feat.shape[1]} fitur "
          f"(variansi terjaga: {var_kept:.2f}%)")

    # Rekonstruksi ke citra 2D untuk input CNN
    X_train_img = np.clip(pca.inverse_transform(X_train_feat), 0.0, 1.0).reshape(-1, *img_shape)
    X_test_img = np.clip(pca.inverse_transform(X_test_feat), 0.0, 1.0).reshape(-1, *img_shape)

    cw = compute_class_weight(y_train)

    model = build_resnet_2d(input_shape=INPUT_SHAPE, learning_rate=LEARNING_RATE)
    cbs = default_callbacks(checkpoint_path=f"{MODELS_DIR}/{MODEL_FILE}", patience=PATIENCE)

    start = time.time()
    model.fit(
        X_train_img, y_train,
        validation_split=0.1, epochs=EPOCHS, batch_size=BATCH_SIZE,
        class_weight=cw, callbacks=cbs, verbose=2,
    )
    train_time = time.time() - start

    evaluate_and_save(
        model=model, X_test=X_test_img, y_test=y_test,
        scenario_name=SCENARIO_NAME,
        train_time_sec=train_time, results_dir=RESULTS_DIR,
    )
    model.save(f"{MODELS_DIR}/{MODEL_FILE}")
    print(f"\nModel disimpan ke: {MODELS_DIR}/{MODEL_FILE}")
    print(f"PCA variansi terjaga: {var_kept:.2f}%")


if __name__ == "__main__":
    main()
