"""
Skenario 6 (PCA + ROS): PCA dulu, ROS di ruang PCA, lalu CNN.
Alur: Cek Missing Value -> Split 80:20 -> MinMaxScaler -> PCA -> ROS -> CNN -> Evaluasi.
"""

import time
import numpy as np
from sklearn.decomposition import PCA
from imblearn.over_sampling import RandomOverSampler

from _common import (
    BASE_DIR, DATA_DIR, RESULTS_DIR, MODELS_DIR, SCALER_PATH,
    IMG_SIZE, GRAYSCALE, INPUT_SHAPE, MAX_NORMAL, MAX_PNEUMONIA,
    EPOCHS, BATCH_SIZE, LEARNING_RATE, PATIENCE, PCA_N_COMPONENTS, SEED,
    set_seed, ensure_dirs, banner,
)
from src.data_loader import load_chest_xray_dataset, split_and_scale
from src.model_resnet import build_resnet_2d
from src.evaluation import evaluate_and_save
from src.utils import default_callbacks

SCENARIO_NAME = "Skenario 6 (PCA + ROS)"
MODEL_FILE = "model_skenario_6.keras"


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

    pca = PCA(n_components=PCA_N_COMPONENTS, svd_solver="randomized", random_state=SEED)
    X_train_feat = pca.fit_transform(X_train_sc)
    X_test_feat = pca.transform(X_test_sc)
    var_kept = pca.explained_variance_ratio_.sum() * 100
    print(f"\nPCA : {X_train_sc.shape[1]} -> {X_train_feat.shape[1]} fitur "
          f"(variansi terjaga: {var_kept:.2f}%)")

    print(f"Sebelum ROS : NORMAL={int(np.sum(y_train==0))}, PNEUMONIA={int(np.sum(y_train==1))}")
    ros = RandomOverSampler(random_state=SEED)
    X_train_res, y_train_res = ros.fit_resample(X_train_feat, y_train)
    print(f"Setelah ROS : NORMAL={int(np.sum(y_train_res==0))}, PNEUMONIA={int(np.sum(y_train_res==1))}")

    X_train_img = np.clip(pca.inverse_transform(X_train_res), 0.0, 1.0).reshape(-1, *img_shape)
    X_test_img = np.clip(pca.inverse_transform(X_test_feat), 0.0, 1.0).reshape(-1, *img_shape)

    model = build_resnet_2d(input_shape=INPUT_SHAPE, learning_rate=LEARNING_RATE)
    cbs = default_callbacks(checkpoint_path=f"{MODELS_DIR}/{MODEL_FILE}", patience=PATIENCE)

    start = time.time()
    model.fit(
        X_train_img, y_train_res,
        validation_split=0.1, epochs=EPOCHS, batch_size=BATCH_SIZE,
        callbacks=cbs, verbose=2,
    )
    train_time = time.time() - start

    evaluate_and_save(
        model=model, X_test=X_test_img, y_test=y_test,
        scenario_name=SCENARIO_NAME,
        train_time_sec=train_time, results_dir=RESULTS_DIR,
    )
    model.save(f"{MODELS_DIR}/{MODEL_FILE}")
    print(f"\nModel disimpan ke: {MODELS_DIR}/{MODEL_FILE}")


if __name__ == "__main__":
    main()
