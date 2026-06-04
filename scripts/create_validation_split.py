"""Create a deterministic FER-2013 train/validation/test folder split.

The Kaggle `msambare/fer2013` download contains train/ and test/ folders. The
course proposal uses 28,709 train, 3,589 validation, and 3,589 test images. This
script preserves the raw folder and builds a processed folder with that layout.
Files are hard-linked when possible, then copied as a fallback.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


CLASS_NAMES = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def image_files(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    try:
        destination.hardlink_to(source)
    except OSError:
        shutil.copy2(source, destination)


def mirror_train(raw_root: Path, output_root: Path) -> int:
    count = 0
    for class_name in CLASS_NAMES:
        for source in image_files(raw_root / "train" / class_name):
            link_or_copy(source, output_root / "train" / class_name / source.name)
            count += 1
    return count


def validation_counts(test_counts: dict[str, int]) -> dict[str, int]:
    """Return per-class validation counts summing to half of all test images."""

    total_validation = sum(test_counts.values()) // 2
    counts = {class_name: count // 2 for class_name, count in test_counts.items()}
    remaining = total_validation - sum(counts.values())

    odd_classes = sorted(
        (class_name for class_name, count in test_counts.items() if count % 2),
        key=lambda class_name: test_counts[class_name],
        reverse=True,
    )
    for class_name in odd_classes[:remaining]:
        counts[class_name] += 1
    return counts


def split_test(raw_root: Path, output_root: Path, seed: int) -> tuple[int, int]:
    rng = random.Random(seed)
    class_files = {class_name: image_files(raw_root / "test" / class_name) for class_name in CLASS_NAMES}
    counts = {class_name: len(files) for class_name, files in class_files.items()}
    val_counts = validation_counts(counts)

    validation_total = 0
    test_total = 0
    for class_name, files in class_files.items():
        shuffled = files[:]
        rng.shuffle(shuffled)
        validation_files = sorted(shuffled[: val_counts[class_name]])
        test_files = sorted(shuffled[val_counts[class_name] :])

        for source in validation_files:
            link_or_copy(source, output_root / "validation" / class_name / source.name)
            validation_total += 1
        for source in test_files:
            link_or_copy(source, output_root / "test" / class_name / source.name)
            test_total += 1

    return validation_total, test_total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create FER-2013 processed validation split")
    parser.add_argument("--raw-root", default="data/raw/fer2013")
    parser.add_argument("--output-root", default="data/processed/fer2013_split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_root = Path(args.raw_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()

    if not (raw_root / "train").exists() or not (raw_root / "test").exists():
        raise SystemExit(f"Expected train/ and test/ under {raw_root}")
    if output_root.exists():
        if not args.overwrite:
            raise SystemExit(f"Output already exists: {output_root}. Use --overwrite to replace it.")
        shutil.rmtree(output_root)

    train_total = mirror_train(raw_root, output_root)
    validation_total, test_total = split_test(raw_root, output_root, args.seed)

    print(f"Created processed split under {output_root}")
    print(f"train={train_total}")
    print(f"validation={validation_total}")
    print(f"test={test_total}")


if __name__ == "__main__":
    main()

