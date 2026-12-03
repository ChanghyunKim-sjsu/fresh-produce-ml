"""Build the train/val/test split files.

The session split keeps photos that belong together in one part of the split:
only original photos are used, images with two labels are removed, and photos of
one capture session never cross train, val and test. The random split (every
file, augmented copies included) exists only to measure how much leakage
inflates the score.

Usage:
    python -m freshml.split data/processed/manifest.csv data/splits
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from freshml.eda import capture_times

SPLITS = ("train", "val", "test")
FRACTIONS = (0.70, 0.15, 0.15)
SESSION_GAP_SECONDS = 30 * 60
COLUMNS = ["path", "produce", "freshness", "group", "split"]


def clean_originals(manifest: pd.DataFrame) -> pd.DataFrame:
    """Original photos without conflicting labels or byte-identical repeats."""
    labels = manifest.groupby("md5")["freshness"].nunique()
    conflicting = set(labels[labels > 1].index)
    keep = ~manifest["is_augmented"] & ~manifest["md5"].isin(conflicting)
    return manifest[keep].drop_duplicates("md5").reset_index(drop=True)


class UnionFind:
    """Merge items into groups."""

    def __init__(self, size: int):
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union_all(self, items) -> None:
        items = list(items)
        for item in items[1:]:
            self.parent[self.find(item)] = self.find(items[0])


def session_groups(photos: pd.DataFrame, gap_seconds: int = SESSION_GAP_SECONDS) -> pd.Series:
    """Give every photo a group id.

    Photos of the same produce are linked when they are
    (a) taken less than ``gap_seconds`` apart, whatever their freshness label,
    (b) from the same calendar date (covers WhatsApp names, which have no time),
        provided one of them has no capture time,
    (c) part of one numbered name series such as ``Banana (3).jpeg``, or
    (d) identical under perceptual hashing.
    """
    photos = photos.reset_index(drop=True)
    links = UnionFind(len(photos))
    times = capture_times(photos["source"])
    dates = photos["source"].str.extract(r"^IMG[_-](\d{8})")[0]

    for _, group in photos.groupby("produce"):
        timed = times[group.index].dropna().sort_values()
        new_session = timed.diff().dt.total_seconds().fillna(np.inf) > gap_seconds
        for _, session in timed.groupby(new_session.cumsum()):
            links.union_all(session.index)

        for _, same_day in dates[group.index].dropna().groupby(dates):
            untimed = [i for i in same_day.index if pd.isna(times[i])]
            if untimed:
                links.union_all(untimed + [i for i in same_day.index if i not in untimed])

        unnamed = group[dates[group.index].isna()]
        series = unnamed["source"].str.replace(r"\s*(\(\d+\))?\.\w+$", "", regex=True)
        for _, members in unnamed.groupby([unnamed["freshness"], series.str.lower()]):
            links.union_all(members.index)

        for _, members in group.groupby("phash"):
            links.union_all(members.index)

    roots = [links.find(i) for i in range(len(photos))]
    return pd.Series(pd.factorize(np.array(roots))[0], index=photos.index)


def assign_groups(photos: pd.DataFrame, seed: int = 42) -> pd.Series:
    """Put whole groups into train/val/test, close to 70/15/15 in every class.

    Large groups are placed first; each goes to the split that is furthest below
    its target for the classes the group contains.
    """
    counts = pd.crosstab(photos["group"], [photos["produce"], photos["freshness"]])
    matrix = counts.to_numpy(dtype=float)
    target = np.outer(FRACTIONS, matrix.sum(axis=0))
    current = np.zeros_like(target)

    order = np.random.default_rng(seed).permutation(len(matrix))
    order = order[np.argsort(-matrix[order].sum(axis=1), kind="stable")]

    chosen = {}
    for row in order:
        deficit = (target - current) / np.maximum(target, 1)
        scores = deficit @ matrix[row]
        split = int(np.argmax(scores))
        current[split] += matrix[row]
        chosen[counts.index[row]] = SPLITS[split]
    return photos["group"].map(chosen)


def random_file_split(manifest: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Stratified 70/15/15 by file, ignoring that copies share a source photo."""
    rng = np.random.default_rng(seed)
    result = manifest.copy()
    result["group"] = -1
    result["split"] = ""
    for _, members in result.groupby(["produce", "freshness"]):
        shuffled = rng.permutation(members.index.to_numpy())
        cuts = (np.cumsum(FRACTIONS[:2]) * len(shuffled)).round().astype(int)
        for name, part in zip(SPLITS, np.split(shuffled, cuts)):
            result.loc[part, "split"] = name
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path, help="folder for the split CSV files")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    photos = clean_originals(manifest)
    photos["group"] = session_groups(photos)
    photos["split"] = assign_groups(photos, args.seed)

    args.output.mkdir(parents=True, exist_ok=True)
    photos[COLUMNS].to_csv(args.output / "session.csv", index=False)
    random_file_split(manifest, args.seed)[COLUMNS].to_csv(args.output / "random.csv", index=False)

    table = pd.crosstab([photos["produce"], photos["freshness"]], photos["split"])
    sizes = photos["group"].value_counts()
    print(table[list(SPLITS)].to_string())
    print(f"\nphotos {len(photos)}, groups {len(sizes)}, largest group {sizes.max()}")
    print(photos["split"].value_counts(normalize=True).round(3).to_string())
    print("groups per class and split:")
    print(photos.groupby(["produce", "freshness", "split"])["group"].nunique().unstack(fill_value=0)[list(SPLITS)].to_string())


if __name__ == "__main__":
    main()
