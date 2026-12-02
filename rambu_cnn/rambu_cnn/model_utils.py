"""CNN kecil + Grad-CAM + feature map."""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
import config


def build_model(n_classes):
    inp = layers.Input((config.IMG_SIZE, config.IMG_SIZE, 3))
    x = layers.Conv2D(16, 3, padding="same", activation="relu", name="conv1")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu", name="conv2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu", name="last_conv")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return Model(inp, out, name="cnn_rambu_kecil")


def make_augmenter():
    """Augmentasi. Tanpa flip horizontal: belok kiri != belok kanan."""
    return tf.keras.Sequential([
        layers.RandomRotation(0.04),
        layers.RandomZoom(0.15),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomContrast(0.2),
        layers.RandomBrightness(0.2, value_range=(0, 1)),
    ])


def make_grad_model(model):
    return Model(model.inputs, [model.get_layer("last_conv").output, model.output])


def make_feature_model(model):
    return Model(model.inputs, model.get_layer("conv1").output)


def gradcam(grad_model, x, class_idx=None):
    """Heatmap Grad-CAM (H'xW', 0..1) untuk kelas class_idx (default: prediksi)."""
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(x, training=False)
        if class_idx is None:
            class_idx = int(tf.argmax(preds[0]))
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv_out)
    w = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv_out * w[:, None, None, :], axis=-1))[0].numpy()
    return cam / (cam.max() + 1e-8)
