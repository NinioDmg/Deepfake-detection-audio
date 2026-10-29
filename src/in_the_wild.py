"""Wczytywanie listy nagrań zbioru In-the-Wild."""

from pathlib import Path

import pandas as pd

METADATA_FILE = "meta.csv"


def load_metadata(root: Path) -> pd.DataFrame:
    """Wczytuje listę nagrań In-the-Wild z mówcą, klasą i ścieżką do pliku."""
    df = pd.read_csv(root / METADATA_FILE)
    # ta sama nazwa klasy co w ASVspoof, żeby działały wspólne funkcje (np. compute_eer)
    df["label"] = df["label"].replace("bona-fide", "bonafide")
    df["path"] = [root / name for name in df["file"]]
    return df
