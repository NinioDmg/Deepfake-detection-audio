"""Liczy 11 cech w każdym oknie 1 s nagrań ASVspoof 2019 LA i zapisuje je do pliku CSV.

Zapisywane są wszystkie okna, także pominięte przez model (status no_f0 albo error).
Z opcją --short przetwarza tylko nagrania krótsze niż okno, każde w całości jako jedno okno.
Uruchomienie: python -m scripts.extract_window_features [--short]
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import soundfile as sf
import yaml
from tqdm import tqdm

from src.asvspoof import load_all_protocols
from src.window_features import extract_window_features, split_into_windows


def process_recording(task: dict) -> list[dict]:
    """Liczy cechy wszystkich okien jednego nagrania; zwraca jeden wiersz na okno."""
    signal, sample_rate = sf.read(task["path"], dtype="float32")
    if task["whole"]:
        windows = [signal]
    else:
        windows = split_into_windows(signal, sample_rate, task["window_s"])

    rows = []
    for index, window in enumerate(windows):
        row = {
            "file": task["file"],
            "split": task["split"],
            "speaker": task["speaker"],
            "label": task["label"],
            "attack": task["attack"],
            "window": index,
        }
        try:
            features = extract_window_features(window, sample_rate, task["f0_min_hz"], task["f0_max_hz"])
        except Exception as error:
            # tak jak w kodzie autorów okno z błędem jest pomijane, ale zapisujemy powód
            row["status"] = "error"
            row["error"] = str(error)
        else:
            row["status"] = "ok" if features["f0_mean"] > 0 else "no_f0"
            row.update(features)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--limit", type=int, help="przetwórz tylko tyle nagrań (do testów)")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="liczba równoległych procesów")
    parser.add_argument("--short", action="store_true", help="tylko nagrania krótsze niż okno, w całości")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    root = Path(config["asvspoof2019_la"]["root"])
    out_path = Path(config["output"]["window_features_short" if args.short else "window_features"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = load_all_protocols(root)
    if args.short:
        metadata = pd.read_csv(config["output"]["metadata"])
        short = metadata.loc[metadata["duration_s"] < config["window_features"]["window_s"], "file"]
        df = df[df["file"].isin(short)]
    if args.limit:
        df = df.sample(n=args.limit, random_state=0)

    # Każde nagranie to osobne zadanie dla jednego z procesów
    tasks = []
    for record in df.itertuples():
        tasks.append(
            {
                "path": record.path,
                "file": record.file,
                "split": record.split,
                "speaker": record.speaker,
                "label": record.label,
                "attack": record.attack,
                "whole": args.short,
                **config["window_features"],
            }
        )

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        results = executor.map(process_recording, tasks, chunksize=32)
        for recording_rows in tqdm(results, total=len(tasks), desc="Nagrania"):
            rows.extend(recording_rows)

    windows = pd.DataFrame(rows)
    windows.to_csv(out_path, index=False)

    print(f"\nNagrania: {len(tasks)}, nagrania bez żadnego okna: {len(tasks) - windows['file'].nunique()}")
    print("Okna według podzbioru, klasy i statusu:")
    print(windows.groupby(["split", "label", "status"]).size().unstack(fill_value=0).to_string())
    print(f"\nZapisano {out_path}")


if __name__ == "__main__":
    main()
