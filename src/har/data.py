"""Load the UCI HAR dataset from disk."""

from pathlib import Path

import pandas as pd


def _read_table(path: Path) -> pd.DataFrame:
    """Read a whitespace separated text file without header."""
    return pd.read_csv(path, sep=r"\s+", header=None)


def load_dataset(cfg: dict) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return features X, activity labels y and subject ids (train + test merged)."""
    root = Path(cfg["data"]["dir"])
    names = _read_table(root / "features.txt")[1].tolist()
    # feature names repeat in UCI HAR, so prefix each with its index to make them unique
    columns = [f"{i}_{name}" for i, name in enumerate(names)]
    activities = _read_table(root / "activity_labels.txt").set_index(0)[1].to_dict()

    parts_x, parts_y, parts_s = [], [], []
    for split in ("train", "test"):
        x = _read_table(root / split / f"X_{split}.txt")
        x.columns = columns
        parts_x.append(x)
        parts_y.append(_read_table(root / split / f"y_{split}.txt")[0].map(activities))
        parts_s.append(_read_table(root / split / f"subject_{split}.txt")[0])

    X = pd.concat(parts_x, ignore_index=True)
    y = pd.concat(parts_y, ignore_index=True).rename("activity")
    subjects = pd.concat(parts_s, ignore_index=True).rename("subject")
    return X, y, subjects
