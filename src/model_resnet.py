"""
Arsitektur 2D CNN ResNet-style untuk klasifikasi Chest X-Ray Pneumonia.

Perubahan dari versi awal:
- Input shape fleksibel (default 128x128x1 grayscale, bisa dioverride).
- Stem layer lebih besar (Conv 7x7 + MaxPool) seperti ResNet-18 asli.
- 4 tahap Residual Block (32, 64, 128, 256 filter).
- Dropout bertingkat (0.4 di global pooling, 0.3 di dense) buat regularisasi.
- Model relatif ringan supaya laptop mahasiswa sanggup train.
"""

import tensorflow as tf
from tensorflow.keras import layers, models


def residual_block(x, filters, stride=1, bn_momentum=0.9):
    """Residual block: Conv-BN-ReLU-Conv-BN + skip connection."""
    shortcut = x

    x = layers.Conv2D(filters, (3, 3), strides=stride, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum=bn_momentum)(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(filters, (3, 3), strides=1, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum=bn_momentum)(x)

    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(
            filters, (1, 1), strides=stride, padding="same", use_bias=False
        )(shortcut)
        shortcut = layers.BatchNormalization(momentum=bn_momentum)(shortcut)

    x = layers.Add()([x, shortcut])
    x = layers.ReLU()(x)
    return x


def build_resnet_2d(
    input_shape=(128, 128, 1),
    learning_rate=1e-3,
    bn_momentum=0.9,
    dropout_rate=0.4,
):
    """
    Membangun model 2D CNN ResNet-style untuk klasifikasi biner.

    Parameters
    ----------
    input_shape : tuple
        Default (128, 128, 1) grayscale. Bisa (128, 128, 3) RGB kalau grayscale=False
        dipakai di data_loader.
    learning_rate : float
        Default 1e-3 (Adam).
    """
    inputs = layers.Input(shape=input_shape, name="chest_xray_input")

    # Stem (mirip ResNet-18 asli)
    x = layers.Conv2D(32, (7, 7), strides=2, padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization(momentum=bn_momentum)(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((3, 3), strides=2, padding="same")(x)

    # 4 tahap residual block
    x = residual_block(x, filters=32,  stride=1, bn_momentum=bn_momentum)
    x = residual_block(x, filters=64,  stride=2, bn_momentum=bn_momentum)
    x = residual_block(x, filters=128, stride=2, bn_momentum=bn_momentum)
    x = residual_block(x, filters=256, stride=2, bn_momentum=bn_momentum)

    # Classification head
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(dropout_rate * 0.75)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="pneumonia_prob")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="ResNet2D_ChestXRay")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def build_augmentation_layer():
    """
    Layer augmentasi ringan untuk medical imaging (hanya translate + rotate kecil).
    Tidak pakai horizontal flip karena anatomi dada kiri/kanan (jantung) matters.
    """
    return tf.keras.Sequential(
        [
            layers.RandomRotation(factor=0.03),         # ~ +/- 10 derajat
            layers.RandomTranslation(0.05, 0.05),       # 5% horizontal/vertical
            layers.RandomZoom(0.05),                    # +/- 5%
            layers.RandomContrast(0.1),                 # kontras +/- 10%
        ],
        name="chest_xray_augmentation",
    )
