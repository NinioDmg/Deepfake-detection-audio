"""Liczba okien 1 s w zbiorze ASVspoof 2019 LA i analiza pierwszych okien nagrań.

Wymaga wyniku scripts.extract_window_features i metadanych z scripts.build_metadata.
Uruchomienie: python -m scripts.count_windows
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from src.asvspoof import SPLITS

LABELS = {"bonafide": "prawdziwe", "spoof": "fałszywe"}


def count_windows(windows: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """Liczba nagrań i okien w każdym podzbiorze i klasie, w tym okien pomijanych przez model."""
    rows = []
    for split in SPLITS:
        for label, name in LABELS.items():
            recordings = metadata[(metadata["split"] == split) & (metadata["label"] == label)]
            part = windows[(windows["split"] == split) & (windows["label"] == label)]
            skipped = (part["status"] != "ok").sum()
            rows.append({
                "podzbior": split,
                "klasa": name,
                "nagrania": len(recordings),
                "nagrania_bez_okien": (~recordings["file"].isin(part["file"])).sum(),
                "okna": len(part),
                "okna_pominiete": skipped,
                "okna_pominiete_proc": round(100 * skipped / len(part), 1),
                "okna_uzyte": len(part) - skipped,
            })
    return pd.DataFrame(rows)


def describe_first_windows(windows: pd.DataFrame, metadata: pd.DataFrame, silence_s: float) -> pd.DataFrame:
    """Ile pierwszych okien model pomija, ile zachowanych to głównie cisza i jak cisza zmienia ZCR."""
    leading_silence = metadata.set_index("file")["leading_silence_s"]
    rows = []
    for split in SPLITS:
        for label, name in LABELS.items():
            part = windows[(windows["split"] == split) & (windows["label"] == label)]
            first = part[part["window"] == 0]
            first_kept = first[first["status"] == "ok"]
            later_kept = part[(part["window"] > 0) & (part["status"] == "ok")]
            mostly_silence = leading_silence.loc[first_kept["file"]] >= silence_s
            rows.append({
                "podzbior": split,
                "klasa": name,
                "pierwsze_okna": len(first),
                "pominiete_proc": round(100 * (first["status"] != "ok").mean(), 1),
                "zachowane_glownie_cisza_proc": round(100 * mostly_silence.mean(), 1),
                "zcr_mediana_pierwsze": round(first_kept["zcr"].median(), 3),
                "zcr_mediana_kolejne": round(later_kept["zcr"].median(), 3),
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    out_dir = Path(config["output"]["dataset_analysis"])

    columns = ["file", "split", "label", "window", "status", "zcr"]
    windows = pd.read_csv(config["output"]["window_features"], usecols=columns)
    metadata = pd.read_csv(config["output"]["metadata"])

    counts = count_windows(windows, metadata)
    print("Okna w podzbiorach i klasach:")
    print(counts.to_string(index=False))
    counts.to_csv(out_dir / "okna.csv", index=False)

    # "Głównie cisza" oznacza, że cisza na początku nagrania zajmuje co najmniej połowę okna
    silence_s = config["window_features"]["window_s"] / 2
    first = describe_first_windows(windows, metadata, silence_s)
    print(f"\nPierwsze okna (głównie cisza: co najmniej {silence_s} s ciszy na początku):")
    print(first.to_string(index=False))
    first.to_csv(out_dir / "okna_pierwsze.csv", index=False)

    print(f"\nZapisano {out_dir / 'okna.csv'} i {out_dir / 'okna_pierwsze.csv'}")


if __name__ == "__main__":
    main()
