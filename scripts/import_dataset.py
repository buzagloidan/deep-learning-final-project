"""Import a manually downloaded FER-2013 archive or folder.

Usage examples:

    python scripts/import_dataset.py ~/Downloads/archive.zip
    python scripts/import_dataset.py ~/Downloads/fer2013

The source must contain the Kaggle-style train/ and test/ directories either at
the top level or one directory below it.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path


def find_dataset_root(path: Path) -> Path:
    if (path / "train").exists() and (path / "test").exists():
        return path
    candidates = [
        candidate
        for candidate in path.rglob("*")
        if candidate.is_dir() and (candidate / "train").exists() and (candidate / "test").exists()
    ]
    if not candidates:
        raise SystemExit(f"Could not find train/ and test/ directories under {path}")
    return candidates[0]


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
    parser = argparse.ArgumentParser(description="Import a manually downloaded FER-2013 zip/folder")
    parser.add_argument("source", help="Path to a Kaggle zip or extracted FER-2013 folder")
    parser.add_argument("--output", default="data/raw/fer2013")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = Path(args.source).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()

    if not source.exists():
        raise SystemExit(f"Source does not exist: {source}")

    if source.is_file() and source.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory(prefix="fer2013-import-") as temp_dir:
            extract_dir = Path(temp_dir)
            with zipfile.ZipFile(source) as archive:
                archive.extractall(extract_dir)
            dataset_root = find_dataset_root(extract_dir)
            copy_tree_contents(dataset_root, output)
    elif source.is_dir():
        dataset_root = find_dataset_root(source)
        copy_tree_contents(dataset_root, output)
    else:
        raise SystemExit("Source must be a .zip file or directory.")

    print(f"Imported FER-2013 dataset into {output}")


if __name__ == "__main__":
    main()

