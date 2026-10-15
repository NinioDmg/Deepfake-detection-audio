"""Wczytywanie protokołów zbioru ASVspoof 2019 LA."""

from pathlib import Path

import pandas as pd

# podzbiór -> (folder z nagraniami, plik protokołu CM)
SPLITS = {
    "train": ("ASVspoof2019_LA_train", "ASVspoof2019.LA.cm.train.trn.txt"),
    "dev": ("ASVspoof2019_LA_dev", "ASVspoof2019.LA.cm.dev.trl.txt"),
    "eval": ("ASVspoof2019_LA_eval", "ASVspoof2019.LA.cm.eval.trl.txt"),
}

PROTOCOL_DIR = "ASVspoof2019_LA_cm_protocols"
PROTOCOL_COLUMNS = ["speaker", "file", "unused", "attack", "label"]


def audio_dir(root: Path, split: str) -> Path:
    """Zwraca folder z plikami .flac danego podzbioru."""
    return root / SPLITS[split][0] / "flac"


def load_protocol(root: Path, split: str) -> pd.DataFrame:
    """Wczytuje protokół CM jednego podzbioru."""
    protocol_path = root / PROTOCOL_DIR / SPLITS[split][1]
    df = pd.read_csv(protocol_path, sep=r"\s+", names=PROTOCOL_COLUMNS)
    df = df.drop(columns="unused")
    # Nagrania prawdziwe mają w kolumnie ataku "-"
    df["attack"] = df["attack"].replace("-", "bonafide")
    df["split"] = split
    df["path"] = [audio_dir(root, split) / f"{name}.flac" for name in df["file"]]
    return df


def load_all_protocols(root: Path) -> pd.DataFrame:
    """Wczytuje protokoły train, dev i eval do jednej tabeli."""
    return pd.concat([load_protocol(root, split) for split in SPLITS], ignore_index=True)
