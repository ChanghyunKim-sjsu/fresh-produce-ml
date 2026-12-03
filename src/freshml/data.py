"""Dataset that reads a split file."""

from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

FRESHNESS = ("fresh", "semi_fresh", "rotten")
PRODUCE = (
    "banana", "bittermelon", "cucumber", "eggplant",
    "orange", "papaya", "pineapple", "tomato",
)


class ProduceDataset(Dataset):
    """Images of one split, with freshness and produce labels."""

    def __init__(self, split_file: str, image_root: str, split: str, transform):
        table = pd.read_csv(split_file)
        self.table = table[table["split"] == split].reset_index(drop=True)
        if self.table.empty:
            raise ValueError(f"No rows for split {split!r} in {split_file}")
        self.image_root = Path(image_root)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, index: int):
        row = self.table.iloc[index]
        with Image.open(self.image_root / row["path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, FRESHNESS.index(row["freshness"]), PRODUCE.index(row["produce"])
