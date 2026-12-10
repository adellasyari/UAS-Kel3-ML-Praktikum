"""
Modul arsitektur 2D CNN (ResNet) ringan untuk klasifikasi citra Chest X-Ray.
Menggunakan Residual Block (Conv2D -> BatchNorm -> ReLU + Skip Connection).
"""

import tensorflow as tf
from tensorflow.keras import layers, models


def residual_block(x, filters, stride=1):
    """Satu blok residual sederhana dengan shortcut connection."""
    shortcut = x

    # Jalur utama
    x = layers.Conv2D(filters, (3, 3), strides=stride, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(filters, (3, 3), strides=1, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)

    # Sesuaikan dimensi shortcut jika stride != 1 atau jumlah filter berubah
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, (1, 1), strides=stride, padding="same", use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization(momentum=0.9)(shortcut)

    x = layers.Add()([x, shortcut])
    x = layers.ReLU()(x)
    return x


def build_resnet_2d(input_shape=(64, 64, 3), learning_rate=1e-3):
    """
    Membangun model 2D CNN ResNet untuk klasifikasi biner (NORMAL vs PNEUMONIA).
    """
    inputs = layers.Input(shape=input_shape)

    # Layer awal
    x = layers.Conv2D(32, (3, 3), strides=1, padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.ReLU()(x)

    # 3 tahap Residual Block
    x = residual_block(x, filters=32, stride=1)
    x = residual_block(x, filters=64, stride=2)
    x = residual_block(x, filters=128, stride=2)

    # Classification head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="ResNet2D_ChestXRay")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model

