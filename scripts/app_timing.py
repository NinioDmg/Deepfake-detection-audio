"""Mierzy czas analizy nagrania w aplikacji dla nagrań różnej długości (do podrozdziału 8.5).

Nagrania testowe powstają ze sklejenia prawdziwych nagrań ASVspoof 2019 LA eval. Mierzona jest cała analiza
(odczyt parametrów, dekodowanie, przycięcie ciszy, cechy okien, SVM, wynik), bez wczytania modelu.
Wynik: figures/app/czasy_analizy.csv.
Uruchomienie: python -m scripts.app_timing [--repeats 5]
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml

from scripts.analyze_recording import analyze_file
from src.asvspoof import load_all_protocols
from src.detectors import load_svm_detector

LENGTHS_S = [10, 60, 300]
SAMPLE_RATE = 16000


def make_recording(paths: list, seconds: float) -> np.ndarray:
    """Skleja kolejne nagrania z listy, aż powstanie nagranie o podanej długości."""
    pieces = []
    total = 0
    for path in paths:
        signal, sample_rate = sf.read(path, dtype="float32")
        pieces.append(signal)
        total += len(signal)
        if total >= seconds * SAMPLE_RATE:
            break
    return np.concatenate(pieces)[: int(seconds * SAMPLE_RATE)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", default="figures/app/czasy_analizy.csv")
    args = parser.parse_args()

    with open("configs/data.yaml", encoding="utf-8") as f:
        data_config = yaml.safe_load(f)
    with open("configs/app.yaml", encoding="utf-8") as f:
        app_config = yaml.safe_load(f)
    detector = load_svm_detector(app_config, data_config)

    protocols = load_all_protocols(Path(data_config["asvspoof2019_la"]["root"]))
    bonafide = protocols[(protocols["split"] == "eval") & (protocols["label"] == "bonafide")]
    # stała kolejność nagrań, więc pomiar da się powtórzyć
    paths = list(bonafide.sample(frac=1, random_state=0)["path"])

    rows = []
    with tempfile.TemporaryDirectory() as folder:
        for seconds in LENGTHS_S:
            path = Path(folder) / f"nagranie_{seconds}s.wav"
            sf.write(path, make_recording(paths, seconds), SAMPLE_RATE)
            # pierwsza analiza rozgrzewa biblioteki i nie jest liczona
            analyze_file(path, detector, app_config)
            times = []
            for repeat in range(args.repeats):
                report = analyze_file(path, detector, app_config)
                times.append(report["processing_time_s"])
            rows.append({
                "dlugosc_s": seconds,
                "okna": len(report["windows"]),
                "okna_z_mowa": report["summary"]["voiced_windows"],
                "czas_mediana_s": round(float(np.median(times)), 2),
                "czas_min_s": min(times),
                "czas_max_s": max(times),
                "ms_na_okno": round(1000 * float(np.median(times)) / len(report["windows"]), 1),
            })
            print(rows[-1])

    table = pd.DataFrame(rows)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_path, index=False)
    print(f"\n{table.to_string(index=False)}\nZapisano {out_path}")


if __name__ == "__main__":
    main()
