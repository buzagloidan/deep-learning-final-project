"""Download FER-2013 from KaggleHub into data/raw/fer2013.

This script requires:

    pip install kagglehub

The public KaggleHub dataset is expected to resolve to a folder containing
train/ and test/ directories. If Kaggle authentication is required on your
machine, sign in or place the downloaded files manually under data/raw/fer2013.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def copy_tree_contents(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        target = destination / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download FER-2013 via KaggleHub")
    parser.add_argument("--dataset", default="msambare/fer2013")
    parser.add_argument("--output", default="data/raw/fer2013")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import kagglehub
    except ImportError as exc:
        raise SystemExit("Install kagglehub first: pip install kagglehub") from exc

    downloaded_path = Path(kagglehub.dataset_download(args.dataset))
    output_path = Path(args.output).expanduser().resolve()

    if (downloaded_path / "train").exists() and (downloaded_path / "test").exists():
        source = downloaded_path
    else:
        candidates = [
            path for path in downloaded_path.rglob("*")
            if path.is_dir() and (path / "train").exists() and (path / "test").exists()
        ]
        if not candidates:
            raise SystemExit(
                f"Could not find train/ and test/ folders inside downloaded dataset: {downloaded_path}"
            )
        source = candidates[0]

    copy_tree_contents(source, output_path)
    print(f"Copied FER-2013 dataset from {source} to {output_path}")


if __name__ == "__main__":
    main()

