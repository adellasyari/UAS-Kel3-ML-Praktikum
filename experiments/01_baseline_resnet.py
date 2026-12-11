"""
Skenario 1 (Baseline): 2D CNN ResNet TANPA PCA, TANPA resampling.
Alur: Cek Missing Value -> Split 80:20 -> MinMaxScaler -> 2D CNN (ResNet) -> Evaluasi.

Catatan versi UPGRADE:
- Pakai dataset Kaggle penuh (atau FAST_MODE subset) dengan rasio IMBALANCED asli.
- Pakai class_weight='balanced' supaya baseline punya kesempatan belajar NORMAL.
- Harapan: akurasi tinggi, tapi recall NORMAL mungkin lebih rendah dari skenario
  dengan SMOTE/ROS -> jadi ada kontras nyata untuk analisis.
"""

import time
from _common import (
    BASE_DIR, DATA_DIR, RESULTS_DIR, MODELS_DIR, SCALER_PATH,
    IMG_SIZE, GRAYSCALE, INPUT_SHAPE, MAX_NORMAL, MAX_PNEUMONIA,
    EPOCHS, BATCH_SIZE, LEARNING_RATE, PATIENCE,
    set_seed, ensure_dirs, banner,
)
from src.data_loader import load_chest_xray_dataset, split_and_scale, compute_class_weight
from src.model_resnet import build_resnet_2d
from src.evaluation import evaluate_and_save
from src.utils import default_callbacks

SCENARIO_NAME = "Skenario 1 (Baseline)"
MODEL_FILE = "model_skenario_1.keras"


def main():
    banner(SCENARIO_NAME)
    set_seed()
    ensure_dirs()

    # 1. Load dataset (sekaligus simpan scaler untuk UI)
    X, y = load_chest_xray_dataset(
        data_dir=DATA_DIR, img_size=IMG_SIZE, grayscale=GRAYSCALE,
        max_normal=MAX_NORMAL, max_pneumonia=MAX_PNEUMONIA,
    )
    X_train_sc, X_test_sc, y_train, y_test, img_shape, _ = split_and_scale(
        X, y, test_size=0.2, scaler_save_path=SCALER_PATH,
    )

    X_train_img = X_train_sc.reshape(-1, *img_shape)
    X_test_img = X_test_sc.reshape(-1, *img_shape)

    # 2. Class weight supaya model tidak diam di kelas mayoritas
    cw = compute_class_weight(y_train)

    # 3. Build & train
    model = build_resnet_2d(input_shape=INPUT_SHAPE, learning_rate=LEARNING_RATE)
    model.summary(line_length=100)

    ckpt = f"{MODELS_DIR}/{MODEL_FILE}"
    cbs = default_callbacks(checkpoint_path=ckpt, patience=PATIENCE)

    start = time.time()
    model.fit(
        X_train_img, y_train,
        validation_split=0.1,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=cw,
        callbacks=cbs,
        verbose=2,
    )
    train_time = time.time() - start

    # 4. Evaluasi + simpan model (model terbaik via val_auc sudah dicheckpoint,
    #    tapi kita save juga versi final supaya folder models/ tidak kosong)
    evaluate_and_save(
        model=model,
        X_test=X_test_img,
        y_test=y_test,
        scenario_name=SCENARIO_NAME,
        train_time_sec=train_time,
        results_dir=RESULTS_DIR,
    )
    model.save(f"{MODELS_DIR}/{MODEL_FILE}")
    print(f"\nModel disimpan ke: {MODELS_DIR}/{MODEL_FILE}")


if __name__ == "__main__":
    main()
