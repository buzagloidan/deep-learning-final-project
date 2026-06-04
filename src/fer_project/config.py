"""Shared configuration for the FER-2013 emotion recognition project."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLASS_NAMES = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
)


@dataclass(frozen=True)
class TrainingConfig:
    """Default training configuration.

    The values are deliberately moderate so the first run works on Colab or a
    local laptop. Increase epochs after validating the pipeline.
    """

    data_root: Path = PROJECT_ROOT / "data" / "raw" / "fer2013"
    output_dir: Path = PROJECT_ROOT / "runs" / "baseline_cnn"
    image_size: tuple[int, int] = (48, 48)
    channels: int = 1
    batch_size: int = 64
    epochs: int = 40
    learning_rate: float = 1e-3
    validation_split_from_test: float = 0.5
    use_augmentation: bool = True
    seed: int = 42


def as_path(value: str | Path) -> Path:
    """Return a normalized path without requiring it to exist."""

    return Path(value).expanduser().resolve()
