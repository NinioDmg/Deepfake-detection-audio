"""Analiza zbioru ASVspoof 2019 LA: liczebność podzbiorów, ataki, mówcy i kompletność plików.

Uruchomienie: python -m scripts.analyze_dataset
"""

import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd
import yaml

from src.asvspoof import SPLITS, audio_dir, load_all_protocols


def summarize_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Liczba nagrań w klasach, mówców i ataków w każdym podzbiorze."""
    rows = []
    for split in SPLITS:
        part = df[df["split"] == split]
        bonafide = (part["label"] == "bonafide").sum()
        spoof = (part["label"] == "spoof").sum()
        attacks = sorted(part.loc[part["label"] == "spoof", "attack"].unique())
        rows.append({
            "podzbior": split,
            "prawdziwe": bonafide,
            "falszywe": spoof,
            "falszywe_na_1_prawdziwe": round(spoof / bonafide, 1),
            "mowcy": part["speaker"].nunique(),
            "ataki": f"{attacks[0]}-{attacks[-1]}",
            "liczba_atakow": len(attacks),
        })
    return pd.DataFrame(rows)


def count_per_attack(df: pd.DataFrame) -> pd.DataFrame:
    """Liczba nagrań każdego typu ataku w każdym podzbiorze."""
    return pd.crosstab(df["attack"], df["split"])[list(SPLITS)]


def speaker_overlap(df: pd.DataFrame) -> dict[str, set[str]]:
    """Mówcy występujący jednocześnie w dwóch podzbiorach."""
    speakers = {split: set(df.loc[df["split"] == split, "speaker"]) for split in SPLITS}
    return {f"{a}-{b}": speakers[a] & speakers[b] for a, b in combinations(SPLITS, 2)}


def missing_files(df: pd.DataFrame) -> list[Path]:
    """Pliki z protokołu, których nie ma na dysku."""
    return [path for path in df["path"] if not path.exists()]


def unlisted_files(df: pd.DataFrame, root: Path) -> dict[str, int]:
    """Liczba plików .flac w folderach podzbiorów, których nie ma w protokole CM."""
    result = {}
    for split in SPLITS:
        on_disk = {path.stem for path in audio_dir(root, split).glob("*.flac")}
        listed = set(df.loc[df["split"] == split, "file"])
        result[split] = len(on_disk - listed)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    root = Path(config["asvspoof2019_la"]["root"])
    out_dir = Path(config["output"]["dataset_analysis"])
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_all_protocols(root)

    summary = summarize_splits(df)
    print("Podzbiory:")
    print(summary.to_string(index=False))
    summary.to_csv(out_dir / "podzbiory.csv", index=False)

    attacks = count_per_attack(df)
    print("\nNagrania według ataku:")
    print(attacks.to_string())
    attacks.to_csv(out_dir / "ataki.csv")

    print("\nWspólni mówcy między podzbiorami:")
    for pair, common in speaker_overlap(df).items():
        print(f"  {pair}: {len(common)}")

    missing = missing_files(df)
    print(f"\nBrakujące pliki z protokołu: {len(missing)}")
    for path in missing[:10]:
        print(f"  {path}")

    print("\nPliki spoza protokołu CM:")
    for split, count in unlisted_files(df, root).items():
        print(f"  {split}: {count}")

    print(f"\nTabele zapisane w {out_dir}/")


if __name__ == "__main__":
    main()
