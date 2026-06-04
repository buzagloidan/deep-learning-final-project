"""Create a class-count summary for the local FER-2013 folder."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


CLASS_NAMES = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def count_images(split_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for class_name in CLASS_NAMES:
        class_dir = split_dir / class_name
        counts[class_name] = sum(
            1
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ) if class_dir.exists() else 0
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize FER-2013 local dataset")
    parser.add_argument("--data-root", default="data/raw/fer2013")
    parser.add_argument("--output", default="reports/dataset_summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for split in ("train", "validation", "val", "test"):
        split_dir = data_root / split
        if not split_dir.exists():
            continue
        counts = count_images(split_dir)
        for class_name, count in counts.items():
            rows.append({"split": split, "class": class_name, "count": count})

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split", "class", "count"])
        writer.writeheader()
        writer.writerows(rows)

    total = sum(row["count"] for row in rows)
    print(f"Wrote {output_path} with {total} images counted.")


if __name__ == "__main__":
    main()

