"""CNN model definition for FER-2013 facial emotion classification."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models

from fer_project.config import CLASS_NAMES, TrainingConfig


def build_augmentation(seed: int) -> tf.keras.Sequential:
    """Create the data-augmentation block described in the project proposal."""

    augmentation_layers: list[tf.keras.layers.Layer] = [
        layers.RandomFlip("horizontal", seed=seed),
        layers.RandomRotation(0.08, seed=seed),
        layers.RandomZoom(0.10, seed=seed),
    ]
    if hasattr(layers, "RandomBrightness"):
        augmentation_layers.append(layers.RandomBrightness(0.10, seed=seed))
    else:
        augmentation_layers.append(layers.RandomContrast(0.10, seed=seed))
    return tf.keras.Sequential(augmentation_layers, name="data_augmentation")


def conv_block(filters: int, dropout_rate: float) -> tf.keras.Sequential:
    """A Conv2D -> BatchNorm -> Conv2D -> BatchNorm -> Pool -> Dropout block."""

    return tf.keras.Sequential(
        [
            layers.Conv2D(filters, kernel_size=3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(filters, kernel_size=3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=2),
            layers.Dropout(dropout_rate),
        ],
        name=f"conv_block_{filters}",
    )


def build_model(config: TrainingConfig) -> tf.keras.Model:
    """Build and compile the baseline deep CNN."""

    inputs = layers.Input(
        shape=(config.image_size[0], config.image_size[1], config.channels),
        name="face_image",
    )
    x = layers.Rescaling(1.0 / 255.0, name="rescale")(inputs)
    if config.use_augmentation:
        x = build_augmentation(config.seed)(x)

    for filters, dropout in ((32, 0.10), (64, 0.15), (128, 0.20), (256, 0.25)):
        x = conv_block(filters, dropout)(x)

    x = layers.Flatten(name="flatten_features")(x)
    x = layers.Dense(512, activation="relu", name="dense_features")(x)
    x = layers.BatchNormalization(name="dense_batch_norm")(x)
    x = layers.Dropout(0.35, name="dense_dropout")(x)
    outputs = layers.Dense(len(CLASS_NAMES), activation="softmax", name="emotion")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="fer2013_baseline_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def count_trainable_parameters(model: tf.keras.Model) -> int:
    """Return the number of trainable parameters in a Keras model."""

    return int(sum(tf.keras.backend.count_params(weight) for weight in model.trainable_weights))
