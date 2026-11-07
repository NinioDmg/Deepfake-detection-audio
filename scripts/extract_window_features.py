"""Liczy 11 cech w każdym oknie 1 s nagrań ASVspoof 2019 LA albo In-the-Wild i zapisuje je do pliku CSV.

Zapisywane są wszystkie okna, także pominięte przez model (status no_f0 albo error).
Z opcją --short przetwarza tylko nagrania krótsze niż okno, każde w całości jako jedno okno.
Z opcją --trim najpierw przycina ciszę na początku i końcu nagrania (eksperyment z podrozdziału 6.5).
Z opcją --codec najpierw przepuszcza nagranie przez kanał telefoniczny (4.3); random losuje kodek dla każdego nagrania.
Przy --trim i --codec nagrania krótsze niż okno trafiają w całości do osobnego pliku, jak przy --short.
Uruchomienie: python -m scripts.extract_window_features [--dataset itw] [--short | --trim] [--codec gsm] [--splits eval]
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml
from tqdm import tqdm

from src.asvspoof import load_all_protocols
from src.channel import simulate_channel
from src.in_the_wild import load_metadata
from src.silence import trim_silence
from src.window_features import extract_window_features, split_into_windows

CODECS = ["alaw", "gsm", "opus"]


def load_recordings(config: dict, dataset: str) -> pd.DataFrame:
    """Lista nagrań wybranego zbioru z kolumnami path, file, split, speaker, label i attack."""
    if dataset == "itw":
        df = load_metadata(Path(config["in_the_wild"]["root"]))
        # In-the-Wild nie ma podzbiorów ani oznaczeń ataków
        df["split"] = "itw"
        df["attack"] = ""
        return df
    return load_all_protocols(Path(config["asvspoof2019_la"]["root"]))


def process_recording(task: dict) -> list[dict]:
    """Liczy cechy wszystkich okien jednego nagrania; zwraca jeden wiersz na okno."""
    signal, sample_rate = sf.read(task["path"], dtype="float32")
    whole = task["whole"]
    if task["codec"]:
        # kanał działa na całym nagraniu, razem z ciszą, tak jak w prawdziwej rozmowie
        channel = task["channel"]
        signal = simulate_channel(signal, sample_rate, channel["codecs"][task["codec"]],
                                  tuple(channel["band_hz"]), channel["codec_peak"])
    if task["trim"]:
        signal = trim_silence(signal, sample_rate, **task["silence"])
    # przy przycinaniu albo kanale nagranie krótsze niż okno staje się jednym krótszym oknem
    if (task["trim"] or task["codec"]) and len(signal) < task["window_s"] * sample_rate:
        whole = True
    if whole:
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
            "codec": task["codec"],
            "window": index,
            "short": whole,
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


def output_paths(config: dict, args: argparse.Namespace) -> tuple[Path, Path | None]:
    """Plik z oknami 1 s i (przy --trim albo --codec) plik z nagraniami krótszymi niż okno."""
    if args.codec:
        # kopie po kanale telefonicznym w osobnym folderze, nazwa z kodekiem, np. la2019_gsm_trim
        name = f"{args.dataset}_{args.codec}" + ("_trim" if args.trim else "")
        channel_dir = Path(config["output"]["window_features_channel"])
        return channel_dir / f"{name}_windows.csv", channel_dir / f"{name}_short.csv"

    out_key = "window_features_itw" if args.dataset == "itw" else "window_features"
    if args.trim:
        return Path(config["output"][out_key + "_trim"]), Path(config["output"][out_key + "_short_trim"])
    if args.short:
        return Path(config["output"][out_key + "_short"]), None
    return Path(config["output"][out_key]), None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--dataset", choices=["la2019", "itw"], default="la2019", help="zbiór nagrań")
    parser.add_argument("--limit", type=int, help="przetwórz tylko tyle nagrań (do testów)")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="liczba równoległych procesów")
    parser.add_argument("--short", action="store_true", help="tylko nagrania krótsze niż okno, w całości")
    parser.add_argument("--trim", action="store_true", help="przycięcie ciszy przed podziałem na okna")
    parser.add_argument("--codec", choices=CODECS + ["random"], help="kanał telefoniczny przed liczeniem cech")
    parser.add_argument("--splits", nargs="+", help="tylko wybrane podzbiory, np. eval")
    args = parser.parse_args()
    if args.short and (args.trim or args.codec):
        parser.error("--trim i --codec same obsługują nagrania krótsze niż okno, nie łącz ich z --short")

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    out_path, short_path = output_paths(config, args)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = load_recordings(config, args.dataset)
    if args.splits:
        df = df[df["split"].isin(args.splits)]
    if args.short:
        metadata_key = "metadata_itw" if args.dataset == "itw" else "metadata"
        metadata = pd.read_csv(config["output"][metadata_key])
        short = metadata.loc[metadata["duration_s"] < config["window_features"]["window_s"], "file"]
        df = df[df["file"].isin(short)]
    if args.limit:
        df = df.sample(n=args.limit, random_state=0)

    # przy random każde nagranie dostaje jeden z kodeków; stałe ziarno, więc losowanie da się powtórzyć
    rng = np.random.default_rng(0)

    # Każde nagranie to osobne zadanie dla jednego z procesów
    tasks = []
    for record in df.itertuples():
        codec = args.codec
        if codec == "random":
            codec = str(rng.choice(CODECS))
        tasks.append(
            {
                "path": record.path,
                "file": record.file,
                "split": record.split,
                "speaker": record.speaker,
                "label": record.label,
                "attack": record.attack,
                "whole": args.short,
                "trim": args.trim,
                "codec": codec,
                "silence": config["silence"],
                "channel": config["channel"],
                **config["window_features"],
            }
        )

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        results = executor.map(process_recording, tasks, chunksize=32)
        for recording_rows in tqdm(results, total=len(tasks), desc="Nagrania"):
            rows.extend(recording_rows)

    windows = pd.DataFrame(rows)
    if short_path is not None:
        # dwa pliki jak przy --short: okna 1 s i nagrania krótsze niż okno, każde jako jedno okno
        windows[windows["short"]].to_csv(short_path, index=False)
        print(f"\nNagrania krótsze niż okno: {windows.loc[windows['short'], 'file'].nunique()}, zapisano {short_path}")
        windows = windows[~windows["short"]]
    windows.to_csv(out_path, index=False)

    print(f"\nNagrania: {len(tasks)}, nagrania bez żadnego okna 1 s: {len(tasks) - windows['file'].nunique()}")
    print("Okna według podzbioru, klasy i statusu:")
    print(windows.groupby(["split", "label", "status"]).size().unstack(fill_value=0).to_string())
    print(f"\nZapisano {out_path}")


if __name__ == "__main__":
    main()
