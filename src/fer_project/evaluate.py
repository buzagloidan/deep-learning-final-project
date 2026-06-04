"""Evaluate a trained FER-2013 model on the final test split."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import tensorflow as tf

from fer_project.config import CLASS_NAMES, TrainingConfig, as_path
from fer_project.data import labels_from_dataset, make_datasets
from fer_project.metrics import (
    classification_metrics,
    confusion_matrix,
    save_classification_report,
    save_confusion_matrix,
    save_metrics,
)
from fer_project.plots import plot_confusion_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate FER-2013 trained model")
    parser.add_argument("--data-root", type=str, default=str(TrainingConfig().data_root))
    parser.add_argument("--model-path", type=str, default=str(TrainingConfig().output_dir / "best_model.keras"))
    parser.add_argument("--output-dir", type=str, default=str(TrainingConfig().output_dir))
    parser.add_argument("--batch-size", type=int, default=TrainingConfig().batch_size)
    parser.add_argument("--seed", type=int, default=TrainingConfig().seed)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = replace(
        TrainingConfig(),
        data_root=as_path(args.data_root),
        output_dir=as_path(args.output_dir),
        batch_size=args.batch_size,
        seed=args.seed,
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)

    _, _, test_ds = make_datasets(config)
    model = tf.keras.models.load_model(as_path(args.model_path))

    probabilities = model.predict(test_ds)
    y_pred = np.argmax(probabilities, axis=1)
    y_true = np.array(labels_from_dataset(test_ds))

    matrix = confusion_matrix(y_true, y_pred, len(CLASS_NAMES))
    metrics = classification_metrics(matrix)

    save_metrics(metrics, config.output_dir / "test_metrics.json")
    save_classification_report(metrics, config.output_dir / "classification_report.csv")
    save_confusion_matrix(matrix, config.output_dir / "confusion_matrix.csv")
    plot_confusion_matrix(matrix, config.output_dir / "confusion_matrix.png")

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro precision: {metrics['macro_precision']:.4f}")
    print(f"Macro recall: {metrics['macro_recall']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()

