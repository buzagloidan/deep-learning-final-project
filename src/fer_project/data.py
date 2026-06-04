"""Dataset loading and descriptive statistics helpers."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable

import tensorflow as tf

from fer_project.config import CLASS_NAMES, TrainingConfig


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def _class_dir(root: Path, class_name: str) -> Path:
    return root / class_name


def count_images_by_class(directory: Path) -> dict[str, int]:
    """Count image files in a directory organized as class subdirectories."""

    directory = Path(directory)
    counts: dict[str, int] = {}
    for class_name in CLASS_NAMES:
        class_dir = _class_dir(directory, class_name)
        if not class_dir.exists():
            counts[class_name] = 0
            continue
        counts[class_name] = sum(
            1
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    return counts


def dataset_inventory(data_root: Path) -> dict[str, dict[str, int]]:
    """Return image counts for train/validation/test folders when present."""

    data_root = Path(data_root)
    inventory: dict[str, dict[str, int]] = {}
    for split in ("train", "validation", "val", "test"):
        split_dir = data_root / split
        if split_dir.exists():
            inventory[split] = count_images_by_class(split_dir)
    return inventory


def save_inventory(data_root: Path, output_path: Path) -> dict[str, dict[str, int]]:
    """Write dataset counts as JSON and return them."""

    inventory = dataset_inventory(data_root)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(inventory, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return inventory


def _image_dataset_from_directory(
    directory: Path,
    config: TrainingConfig,
    *,
    shuffle: bool,
    validation_split: float | None = None,
    subset: str | None = None,
) -> tf.data.Dataset:
    kwargs = {
        "directory": str(directory),
        "labels": "inferred",
        "label_mode": "categorical",
        "class_names": list(CLASS_NAMES),
        "color_mode": "grayscale",
        "batch_size": config.batch_size,
        "image_size": config.image_size,
        "shuffle": shuffle,
        "seed": config.seed,
    }
    if validation_split is not None:
        kwargs["validation_split"] = validation_split
        kwargs["subset"] = subset
    return tf.keras.utils.image_dataset_from_directory(**kwargs)


def make_datasets(config: TrainingConfig) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """Create train, validation, and test datasets.

    Expected local layout:

    data/raw/fer2013/
      train/<class>/*.jpg
      validation/<class>/*.jpg  # optional
      test/<class>/*.jpg

    The Kaggle folder version of FER-2013 often includes train/ and test/
    only. In that case, this function splits the test folder 50/50 into
    validation and final test subsets, matching the proposal counts of 3,589
    validation images and 3,589 test images when the full 7,178 test images are
    present.
    """

    data_root = Path(config.data_root)
    train_dir = data_root / "train"
    validation_dir = data_root / "validation"
    val_dir = data_root / "val"
    test_dir = data_root / "test"

    if not train_dir.exists():
        raise FileNotFoundError(
            f"Missing training directory: {train_dir}. "
            "Download FER-2013 or place it under data/raw/fer2013/train."
        )
    if not test_dir.exists():
        raise FileNotFoundError(
            f"Missing test directory: {test_dir}. "
            "Download FER-2013 or place it under data/raw/fer2013/test."
        )

    train_ds = _image_dataset_from_directory(train_dir, config, shuffle=True)

    if validation_dir.exists() or val_dir.exists():
        chosen_validation_dir = validation_dir if validation_dir.exists() else val_dir
        validation_ds = _image_dataset_from_directory(
            chosen_validation_dir,
            config,
            shuffle=False,
        )
        test_ds = _image_dataset_from_directory(test_dir, config, shuffle=False)
    else:
        validation_ds = _image_dataset_from_directory(
            test_dir,
            config,
            shuffle=False,
            validation_split=config.validation_split_from_test,
            subset="training",
        )
        test_ds = _image_dataset_from_directory(
            test_dir,
            config,
            shuffle=False,
            validation_split=config.validation_split_from_test,
            subset="validation",
        )

    autotune = tf.data.AUTOTUNE
    return (
        train_ds.cache().prefetch(autotune),
        validation_ds.cache().prefetch(autotune),
        test_ds.cache().prefetch(autotune),
    )


def class_weights_from_counts(counts: dict[str, int]) -> dict[int, float]:
    """Compute inverse-frequency class weights for Keras training."""

    total = sum(counts.values())
    num_classes = len(CLASS_NAMES)
    weights: dict[int, float] = {}
    for index, class_name in enumerate(CLASS_NAMES):
        count = counts.get(class_name, 0)
        weights[index] = total / (num_classes * count) if count else 1.0
    return weights


def labels_from_dataset(dataset: tf.data.Dataset) -> list[int]:
    """Extract integer labels from a categorical-label TensorFlow dataset."""

    labels: list[int] = []
    for _, batch_labels in dataset:
        labels.extend(tf.argmax(batch_labels, axis=1).numpy().astype(int).tolist())
    return labels


def summarize_labels(labels: Iterable[int]) -> dict[str, int]:
    """Count integer labels and return class-name keys."""

    counter = Counter(labels)
    return {class_name: int(counter.get(index, 0)) for index, class_name in enumerate(CLASS_NAMES)}
