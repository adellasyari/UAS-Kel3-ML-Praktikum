"""
Utility: callbacks standar + Grad-CAM untuk visualisasi di UI.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
)


def default_callbacks(checkpoint_path=None, patience=5):
    """
    Set callback standar untuk training medical imaging.
    """
    cbs = [
        EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(2, patience // 2),
            min_lr=1e-6,
            verbose=1,
        ),
    ]
    if checkpoint_path is not None:
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        cbs.append(
            ModelCheckpoint(
                filepath=checkpoint_path,
                monitor="val_auc",
                mode="max",
                save_best_only=True,
                verbose=0,
            )
        )
    return cbs


def compute_gradcam(model, img_array, last_conv_layer_name=None):
    """
    Hitung heatmap Grad-CAM untuk 1 citra.
    """
    if last_conv_layer_name is None:
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer_name = layer.name
                break
        if last_conv_layer_name is None:
            raise ValueError("Tidak ada Conv2D layer di model.")

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(img_array, training=False)
        class_channel = predictions[:, 0]

    grads = tape.gradient(class_channel, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_output = conv_output[0]
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def _get_colormap(name="jet"):
    """
    Kompatibel untuk semua versi matplotlib:
    - matplotlib >= 3.9: cm.get_cmap dihapus, pakai colormaps[]
    - matplotlib < 3.9 : pakai cm.get_cmap
    """
    try:
        import matplotlib
        return matplotlib.colormaps[name]
    except (ImportError, AttributeError, KeyError):
        import matplotlib.cm as cm
        return cm.get_cmap(name)


def overlay_gradcam(original_img, heatmap, alpha=0.4, colormap="jet"):
    """
    Resize heatmap ke ukuran original image & overlay dengan colormap.
    """
    from PIL import Image

    if original_img.dtype != np.uint8:
        if original_img.max() <= 1.0:
            original_img = (original_img * 255).astype(np.uint8)
        else:
            original_img = original_img.astype(np.uint8)

    if original_img.ndim == 2:
        original_img = np.stack([original_img] * 3, axis=-1)
    elif original_img.shape[-1] == 1:
        original_img = np.concatenate([original_img] * 3, axis=-1)

    H, W = original_img.shape[:2]

    hm = Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
        (W, H), Image.BILINEAR
    )
    hm = np.asarray(hm, dtype=np.float32) / 255.0

    cmap = _get_colormap(colormap)
    hm_colored = (cmap(hm)[..., :3] * 255).astype(np.uint8)

    overlay = (original_img * (1 - alpha) + hm_colored * alpha).astype(np.uint8)
    return overlay
