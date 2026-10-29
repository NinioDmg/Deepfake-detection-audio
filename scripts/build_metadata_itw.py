"""Zbiera właściwości wszystkich nagrań In-the-Wild i długość ciszy do pliku CSV.

Uruchomienie: python -m scripts.build_metadata_itw
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml
from tqdm import tqdm

from scripts.build_metadata import describe_recording
from src.in_the_wild import load_metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--limit", type=int, help="przetwórz tylko tyle nagrań (do testów)")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    root = Path(config["in_the_wild"]["root"])
    out_path = Path(config["output"]["metadata_itw"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = load_metadata(root)
    if args.limit:
        df = df.sample(n=args.limit, random_state=0)

    rows = []
    for record in tqdm(df.itertuples(), total=len(df), desc="Nagrania"):
        row = {"file": record.file, "speaker": record.speaker, "label": record.label}
        try:
            # ten sam pomiar co dla ASVspoof 2019 LA, więc wyniki obu zbiorów są porównywalne
            row.update(describe_recording(record.path, config["silence"]))
        except Exception as error:
            row["error"] = str(error)
        rows.append(row)

    metadata = pd.DataFrame(rows)
    metadata.to_csv(out_path, index=False)

    errors = metadata["error"].notna().sum() if "error" in metadata else 0
    print(f"\nNagrania: {len(metadata)}, błędy odczytu: {errors}")
    print("Częstotliwości próbkowania:", metadata["sample_rate"].value_counts().to_dict())
    print("Liczba kanałów:", metadata["channels"].value_counts().to_dict())
    print("\nŚrednie wartości [s]:")
    columns = ["duration_s", "leading_silence_s", "trailing_silence_s"]
    print(metadata.groupby("label")[columns].mean().round(3).to_string())
    print(f"\nZapisano {out_path}")


if __name__ == "__main__":
    main()
