"""Evaluation metrics without requiring scikit-learn at runtime."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from fer_project.config import CLASS_NAMES


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for true_label, predicted_label in zip(y_true, y_pred, strict=False):
        matrix[int(true_label), int(predicted_label)] += 1
    return matrix


def classification_metrics(matrix: np.ndarray) -> dict[str, object]:
    """Calculate accuracy, precision, recall, and F1 per class and macro average."""

    total = matrix.sum()
    correct = np.trace(matrix)
    accuracy = float(correct / total) if total else 0.0
    rows: list[dict[str, float | str | int]] = []

    precisions = []
    recalls = []
    f1_scores = []
    for index, class_name in enumerate(CLASS_NAMES):
        tp = matrix[index, index]
        fp = matrix[:, index].sum() - tp
        fn = matrix[index, :].sum() - tp
        support = matrix[index, :].sum()
        precision = float(tp / (tp + fp)) if (tp + fp) else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) else 0.0
        f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        rows.append(
            {
                "class": class_name,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": int(support),
            }
        )

    return {
        "accuracy": accuracy,
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1_scores)),
        "per_class": rows,
    }


def save_metrics(metrics: dict[str, object], output_path: Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")


def save_classification_report(metrics: dict[str, object], output_path: Path) -> None:
    rows = metrics["per_class"]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["class", "precision", "recall", "f1", "support"])
        writer.writeheader()
        writer.writerows(rows)


def save_confusion_matrix(matrix: np.ndarray, output_path: Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual/predicted", *CLASS_NAMES])
        for class_name, row in zip(CLASS_NAMES, matrix.tolist(), strict=True):
            writer.writerow([class_name, *row])

