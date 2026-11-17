"""Sprawdza, czy aplikacja przygotowuje nagranie tak samo jak uczenie: te same okna, cechy i decyzje modelu.

Losuje nagrania eval ASVspoof 2019 LA i liczy ich okna ścieżką aplikacji (dekodowanie przez ffmpeg,
przycięcie ciszy, okna 1 s). Porównuje je z plikami cech z przyciętą ciszą (extract_window_features --trim).
Niczego nie zapisuje.
Uruchomienie: python -m scripts.check_app_consistency [--n 200]
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd
import yaml
from tqdm import tqdm

from src.asvspoof import load_all_protocols
from src.preprocessing import SAMPLE_RATE, load_audio, window_bounds, window_rows
from src.window_features import FEATURE_NAMES


def app_windows(sample: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Okna i cechy nagrań policzone tak jak w aplikacji, jeden wiersz na okno."""
    window_config = config["window_features"]
    rows = []
    for record in tqdm(sample.itertuples(), total=len(sample), desc="Nagrania"):
        signal = load_audio(record.path)
        bounds, is_short = window_bounds(signal, SAMPLE_RATE, config["silence"], window_s=window_config["window_s"],
                                         trim=True, whole_if_short=True)
        for row in window_rows(signal, SAMPLE_RATE, bounds, window_config["f0_min_hz"], window_config["f0_max_hz"]):
            row["file"] = record.file
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--n", type=int, default=200, help="liczba losowanych nagrań eval")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    protocols = load_all_protocols(Path(config["asvspoof2019_la"]["root"]))
    sample = protocols[protocols["split"] == "eval"].sample(n=args.n, random_state=0)

    # okna z uczenia: okna 1 s i nagrania krótsze niż okno, oba po przycięciu ciszy;
    # round_trip odczytuje liczby dokładnie tak, jak je zapisano (domyślny odczyt myli ostatnią cyfrę)
    reference = pd.concat([
        pd.read_csv(config["output"]["window_features_trim"], float_precision="round_trip"),
        pd.read_csv(config["output"]["window_features_short_trim"], float_precision="round_trip"),
    ])
    reference = reference[reference["file"].isin(sample["file"])]
    reference = reference.set_index(["file", "window"]).sort_index()
    app = app_windows(sample, config).set_index(["file", "window"]).sort_index()

    print(f"\nNagrania: {len(sample)} (prawdziwe: {(sample['label'] == 'bonafide').sum()}), "
          f"okna w aplikacji: {len(app)}, okna w plikach uczenia: {len(reference)}")
    if not app.index.equals(reference.index):
        print("Okna się różnią (inny podział nagrań na okna), dalsze porównanie nie ma sensu.")
        return
    print("Podział na okna: zgodny")

    same_status = (app["status"] == reference["status"]).sum()
    print(f"Zgodne statusy okien: {same_status} z {len(app)}")

    both_ok = (app["status"] == "ok") & (reference["status"] == "ok")
    print("Największa różnica cech między aplikacją a uczeniem (wartość bezwzględna):")
    for name in FEATURE_NAMES:
        difference = (app.loc[both_ok, name] - reference.loc[both_ok, name]).abs().max()
        print(f"  {name:10s} {difference:.3g}")

    # decyzje modelu końcowego dla tych samych okien: wynik > 0 oznacza okno fałszywe
    model = joblib.load(Path(config["output"]["svm"]) / "svm_trim_kanal.joblib")
    app_fake = model.decision_function(app.loc[both_ok, FEATURE_NAMES]) > 0
    reference_fake = model.decision_function(reference.loc[both_ok, FEATURE_NAMES]) > 0
    print(f"Zgodne decyzje modelu końcowego dla okien: {(app_fake == reference_fake).sum()} z {both_ok.sum()}")


if __name__ == "__main__":
    main()
