"""
Skenario 6: PCA + ROS + 2D CNN ResNet
Alur: Cek Missing Value -> Split 80:20 -> MinMaxScaler -> PCA -> ROS -> 2D CNN (ResNet) -> Evaluasi
"""

import os
import sys
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.decomposition import PCA
from imblearn.over_sampling import RandomOverSampler

# Akses modul di folder src/
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
from src.data_loader import load_chest_xray_dataset, split_and_scale
from src.model_resnet import build_resnet_2d
from src.evaluation import evaluate_and_save


def main():
    np.random.seed(42)
    tf.random.set_seed(42)

    data_dir = os.path.join(BASE_DIR, 'data', 'chest_xray')
    results_dir = os.path.join(BASE_DIR, 'results')
    models_dir = os.path.join(BASE_DIR, 'models')

    # 1. Load dataset, cek missing value, split 80:20 & MinMaxScaler
    X, y = load_chest_xray_dataset(data_dir=data_dir, img_size=(64, 64))
    X_train_sc, X_test_sc, y_train, y_test, img_shape, _ = split_and_scale(X, y, test_size=0.2)

    # 2. Ekstraksi fitur dengan PCA
    pca = PCA(n_components=256, svd_solver='randomized', random_state=42)
    X_train_feat = pca.fit_transform(X_train_sc)
    X_test_feat = pca.transform(X_test_sc)
    print(f'\nPCA: {X_train_sc.shape[1]} -> {X_train_feat.shape[1]} fitur '
          f'(varians terjaga: {pca.explained_variance_ratio_.sum() * 100:.2f}%)')

    # Penanganan imbalanced data dengan Random Over-Sampling (ROS)
    ros = RandomOverSampler(random_state=42)
    X_train_res, y_train_res = ros.fit_resample(X_train_feat, y_train)
    print(f'Setelah ROS -> NORMAL={np.sum(y_train_res == 0)}, PNEUMONIA={np.sum(y_train_res == 1)}')

    # Rekonstruksi dari ruang PCA ke citra 2D (64, 64, 3)
    X_train_img = np.clip(pca.inverse_transform(X_train_res), 0.0, 1.0).reshape(-1, *img_shape)
    X_test_img = np.clip(pca.inverse_transform(X_test_feat), 0.0, 1.0).reshape(-1, *img_shape)

    # Training 2D CNN (ResNet)
    model = build_resnet_2d(input_shape=img_shape, learning_rate=1e-3)
    early_stop = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)

    start_train = time.time()
    model.fit(
        X_train_img, y_train_res,
        validation_split=0.1,
        epochs=25,
        batch_size=16,
        callbacks=[early_stop],
        verbose=1,
    )
    train_time = time.time() - start_train

    # Evaluasi & simpan hasil + model
    evaluate_and_save(
        model=model,
        X_test=X_test_img,
        y_test=y_test,
        scenario_name='Skenario 6 (PCA + ROS)',
        train_time_sec=train_time,
        results_dir=results_dir,
    )

    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, 'model_skenario_6.keras')
    model.save(model_path)
    print(f'Model disimpan ke: {model_path}')


if __name__ == '__main__':
    main()
