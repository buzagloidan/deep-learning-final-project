"""Train the baseline CNN for FER-2013 emotion recognition."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import tensorflow as tf

from fer_project.config import TrainingConfig, as_path
from fer_project.data import class_weights_from_counts, count_images_by_class, make_datasets, save_inventory
from fer_project.model import build_model, count_trainable_parameters
from fer_project.plots import plot_training_history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train FER-2013 baseline CNN")
    parser.add_argument("--data-root", type=str, default=str(TrainingConfig().data_root))
    parser.add_argument("--output-dir", type=str, default=str(TrainingConfig().output_dir))
    parser.add_argument("--epochs", type=int, default=TrainingConfig().epochs)
    parser.add_argument("--batch-size", type=int, default=TrainingConfig().batch_size)
    parser.add_argument("--learning-rate", type=float, default=TrainingConfig().learning_rate)
    parser.add_argument("--seed", type=int, default=TrainingConfig().seed)
    parser.add_argument(
        "--use-class-weights",
        action="store_true",
        help="Use inverse-frequency class weights during training.",
    )
    parser.add_argument(
        "--no-augmentation",
        action="store_true",
        help="Disable online image augmentation for a faster-learning baseline.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = replace(
        TrainingConfig(),
        data_root=as_path(args.data_root),
        output_dir=as_path(args.output_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        use_augmentation=not args.no_augmentation,
        seed=args.seed,
    )

    tf.keras.utils.set_random_seed(config.seed)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    inventory = save_inventory(config.data_root, config.output_dir / "dataset_inventory.json")
    train_counts = count_images_by_class(config.data_root / "train")
    class_weights = class_weights_from_counts(train_counts) if args.use_class_weights else None

    train_ds, validation_ds, _ = make_datasets(config)
    model = build_model(config)

    with (config.output_dir / "model_summary.txt").open("w", encoding="utf-8") as handle:
        model.summary(print_fn=lambda line: handle.write(line + "\n"))

    metadata = {
        "class_names": list(train_counts.keys()),
        "train_counts": train_counts,
        "inventory": inventory,
        "trainable_parameters": count_trainable_parameters(model),
        "use_class_weights": args.use_class_weights,
        "class_weights": class_weights,
        "use_augmentation": config.use_augmentation,
        "config": {
            "image_size": config.image_size,
            "channels": config.channels,
            "batch_size": config.batch_size,
            "epochs": config.epochs,
            "learning_rate": config.learning_rate,
            "use_augmentation": config.use_augmentation,
            "seed": config.seed,
        },
    }
    (config.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(config.output_dir / "best_model.keras"),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
        ),
        tf.keras.callbacks.CSVLogger(str(config.output_dir / "training_history.csv")),
    ]

    history = model.fit(
        train_ds,
        validation_data=validation_ds,
        epochs=config.epochs,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=2,
    )

    model.save(config.output_dir / "final_model.keras")
    plot_training_history(history.history, config.output_dir / "training_curves.png")


if __name__ == "__main__":
    main()
