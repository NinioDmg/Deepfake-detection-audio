"""Zbiera właściwości wszystkich nagrań ASVspoof 2019 LA i długość ciszy do pliku CSV.

Uruchomienie: python -m scripts.build_metadata
"""

import argparse
from pathlib import Path

import pandas as pd
import soundfile as sf
import yaml
from tqdm import tqdm

from src.asvspoof import load_all_protocols
from src.silence import measure_silence


def describe_recording(path: Path, silence_params: dict) -> dict:
    """Częstotliwość próbkowania, liczba kanałów, długość i cisza jednego nagrania."""
    signal, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = signal.mean(axis=1)
    leading, trailing = measure_silence(
        mono,
        sample_rate,
        threshold_db=silence_params["threshold_db"],
        frame_ms=silence_params["frame_ms"],
        hop_ms=silence_params["hop_ms"],
    )
    return {
        "sample_rate": sample_rate,
        "channels": signal.shape[1],
        "duration_s": len(mono) / sample_rate,
        "leading_silence_s": leading,
        "trailing_silence_s": trailing,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--limit", type=int, help="przetwórz tylko tyle nagrań (do testów)")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    root = Path(config["asvspoof2019_la"]["root"])
    out_path = Path(config["output"]["metadata"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = load_all_protocols(root)
    if args.limit:
        df = df.sample(n=args.limit, random_state=0)

    rows = []
    for record in tqdm(df.itertuples(), total=len(df), desc="Nagrania"):
        row = {
            "file": record.file,
            "split": record.split,
            "speaker": record.speaker,
            "label": record.label,
            "attack": record.attack,
        }
        try:
            row.update(describe_recording(record.path, config["silence"]))
        except Exception as error:
            # uszkodzony plik nie przerywa całego przebiegu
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
