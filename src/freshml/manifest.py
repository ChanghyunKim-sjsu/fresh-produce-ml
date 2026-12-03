"""Index the AgriFreshNET images into one CSV row per file.

Labels are encoded in folder names such as ``Semi fresh Orange(9-20)``.
Augmented copies shipped with the dataset are named ``aug_<n>_<original name>``.

Usage:
    python -m freshml.manifest "data/raw/agrifreshnet/extracted/Processed Data" \
        data/processed/manifest.csv
"""

import argparse
import hashlib
import re
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image
from tqdm import tqdm

FOLDER_PATTERN = re.compile(
    r"^(?P<stage>fresh|semi[ _]fresh|rotten)\s+(?P<produce>[a-z]+)\s*"
    r"\(\s*(?P<day_min>\d+)\s*-\s*(?P<day_max>\d+)\s*\)$",
    re.IGNORECASE,
)
AUGMENTED_PATTERN = re.compile(r"^aug_\d+_(?P<source>.+)$", re.IGNORECASE)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def parse_folder(name: str) -> dict:
    """Turn a class folder name into produce, freshness stage and day range."""
    match = FOLDER_PATTERN.match(name.strip())
    if match is None:
        raise ValueError(f"Unrecognised class folder: {name!r}")
    stage = match["stage"].lower().replace(" ", "_")
    return {
        "produce": match["produce"].lower(),
        "freshness": stage,
        "day_min": int(match["day_min"]),
        "day_max": int(match["day_max"]),
    }


def parse_filename(name: str) -> tuple[str, bool]:
    """Return the source photo name and whether the file is an augmented copy."""
    match = AUGMENTED_PATTERN.match(name)
    if match is None:
        return name, False
    return match["source"], True


def build_manifest(root: Path) -> pd.DataFrame:
    """Read every image under ``root`` and describe it."""
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    rows = []
    for path in tqdm(paths, desc="indexing"):
        source, is_augmented = parse_filename(path.name)
        with Image.open(path) as image:
            width, height = image.size
            perceptual_hash = str(imagehash.phash(image))
        rows.append(
            {
                "path": path.relative_to(root).as_posix(),
                **parse_folder(path.parent.name),
                "source": source,
                "is_augmented": is_augmented,
                "width": width,
                "height": height,
                "md5": hashlib.md5(path.read_bytes()).hexdigest(),
                "phash": perceptual_hash,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="folder that holds the class folders")
    parser.add_argument("output", type=Path, help="CSV file to write")
    args = parser.parse_args()

    manifest = build_manifest(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.output, index=False)
    print(f"Wrote {len(manifest)} rows to {args.output}")


if __name__ == "__main__":
    main()
