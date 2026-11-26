"""Ocena modelu końcowego (wariant B z kanałem) we wszystkich warunkach z rozdziału 8.

Warunki: podzbiór walidacyjny i testowy ASVspoof 2019 LA, podzbiór testowy po kodekach A-law, GSM i Opus
oraz In-the-Wild. Wszystkie nagrania mają przyciętą ciszę, tak jak podczas uczenia modelu końcowego (6.6).
Zapisuje wyniki okien i nagrań (do krzywych DET) oraz tabele: metryki, macierze pomyłek, EER ataków i progi.
Wymaga scripts.extract_window_features --trim (także z --short, --codec ... --splits eval i --dataset itw)
oraz scripts.train_svm --trim --augment.
Uruchomienie: python -m scripts.evaluate_final
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import pandas as pd
import yaml

from scripts.channel_experiment import feature_files
from scripts.evaluate_svm import THRESHOLD, confusion, eer_per_attack, score_windows, summarize
from scripts.extract_window_features import load_recordings
from src.svm_model import combine_recording_scores, recording_scores

MODEL_FILE = "svm_trim_kanal.joblib"
# warunek -> (zbiór, kodek, podzbiór); kodek None oznacza nagrania bez kanału
CONDITIONS = {
    "dev": ("la2019", None, "dev"),
    "eval": ("la2019", None, "eval"),
    "eval_alaw": ("la2019", "alaw", "eval"),
    "eval_gsm": ("la2019", "gsm", "eval"),
    "eval_opus": ("la2019", "opus", "eval"),
    "itw": ("itw", None, "itw"),
}
# progi wyniku s do tabeli; 0,25 i 0,75 to granice przedziałów wyświetlanych w aplikacji (7.5)
TABLE_THRESHOLDS = [0.25, 0.5, 0.75, 1.0]


def score_condition(task: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wyniki okien i nagrań modelu końcowego w jednym warunku (najdłuższy etap, liczony równolegle)."""
    config = task["config"]
    dataset, codec, split = CONDITIONS[task["condition"]]
    model = joblib.load(Path(config["output"]["svm"]) / MODEL_FILE)
    windows_path, short_path = feature_files(config, dataset, codec)
    windows = pd.read_csv(windows_path)
    short = pd.read_csv(short_path)
    windows_scored = score_windows(model, windows[windows["split"] == split])
    short_scored = score_windows(model, short[short["split"] == split])

    # tak samo jak w evaluate_svm: głosowanie okien, krótkie nagranie albo 0,5
    window_votes = recording_scores(windows_scored["file"], windows_scored["score"] > 0)
    short_votes = recording_scores(short_scored["file"], short_scored["score"] > 0)
    recordings_list = load_recordings(config, dataset)
    part = recordings_list[recordings_list["split"] == split]
    recordings = combine_recording_scores(part["file"], window_votes, short_votes)
    recordings = recordings.join(part.set_index("file")[["speaker", "label", "attack"]])
    return windows_scored, recordings


def error_rates(recordings: pd.DataFrame, threshold: float) -> dict:
    """Odsetek prawdziwych nagrań uznanych za fałszywe i odsetek wykrytych podróbek przy danym progu s."""
    is_fake = recordings["label"] == "spoof"
    predicted_fake = recordings["score"] >= threshold
    return {
        "falszywe_alarmy": round(100 * predicted_fake[~is_fake].mean(), 2),
        "wykryte_podrobki": round(100 * predicted_fake[is_fake].mean(), 2),
    }


def eer_threshold(recordings: pd.DataFrame) -> float:
    """Próg s, przy którym odsetek fałszywych alarmów jest najbliższy odsetkowi przeoczonych podróbek."""
    is_fake = recordings["label"] == "spoof"
    best_threshold = THRESHOLD
    best_gap = 1.0
    # wynik s ma niewiele różnych wartości (k/N), więc wystarczy sprawdzić każdą z nich
    for threshold in sorted(recordings["score"].unique()):
        predicted_fake = recordings["score"] >= threshold
        false_alarms = predicted_fake[~is_fake].mean()
        misses = 1 - predicted_fake[is_fake].mean()
        if abs(false_alarms - misses) < best_gap:
            best_gap = abs(false_alarms - misses)
            best_threshold = threshold
    return float(best_threshold)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    scores_dir = Path(config["output"]["final_scores"])
    out_dir = Path(config["output"]["evaluation"])
    scores_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for condition in CONDITIONS:
        tasks.append({"config": config, "condition": condition})
    start = time.time()
    with ProcessPoolExecutor(max_workers=len(tasks)) as executor:
        outputs = list(executor.map(score_condition, tasks))
    print(f"Ocena {len(tasks)} warunków: {time.time() - start:.0f} s")

    summary_rows = []
    confusion_rows = []
    attack_rows = []
    threshold_rows = []
    for condition, (windows_scored, recordings) in zip(CONDITIONS, outputs):
        windows_scored.to_csv(scores_dir / f"wyniki_okien_{condition}.csv", index=False)
        recordings.to_csv(scores_dir / f"wyniki_nagran_{condition}.csv")

        row = summarize(condition, recordings, windows_scored)
        row.update(error_rates(recordings, THRESHOLD))
        summary_rows.append(row)
        confusion_rows.append(confusion(condition, recordings))

        # In-the-Wild nie ma oznaczeń ataków
        if condition != "itw":
            for attack, eer in eer_per_attack(recordings).items():
                attack_rows.append({"atak": attack, "warunek": condition, "eer_nagrania": eer})

        thresholds = TABLE_THRESHOLDS + [eer_threshold(recordings)]
        for i, threshold in enumerate(thresholds):
            threshold_row = {"warunek": condition, "prog": round(threshold, 3), "punkt_eer": i == len(thresholds) - 1}
            threshold_row.update(error_rates(recordings, threshold))
            threshold_rows.append(threshold_row)

    summary = pd.DataFrame(summary_rows).rename(columns={"podzbior": "warunek"})
    confusions = pd.DataFrame(confusion_rows).rename(columns={"podzbior": "warunek"})
    # tabela szeroka: wiersz na atak, kolumna na warunek (A01-A06 tylko w dev, A07-A19 w eval i po kodekach)
    attacks = pd.DataFrame(attack_rows).pivot(index="atak", columns="warunek", values="eer_nagrania")
    attacks = attacks[[condition for condition in CONDITIONS if condition in attacks.columns]]
    thresholds_table = pd.DataFrame(threshold_rows)

    summary.to_csv(out_dir / "wyniki.csv", index=False)
    confusions.to_csv(out_dir / "macierze_pomylek.csv", index=False)
    attacks.to_csv(out_dir / "eer_ataki.csv")
    thresholds_table.to_csv(out_dir / "progi.csv", index=False)

    print("\nWyniki (EER, accuracy, fałszywe alarmy i wykryte podróbki przy progu 0,5 w %):")
    print(summary.to_string(index=False))
    print("\nMacierze pomyłek nagrań (próg 0,5):")
    print(confusions.to_string(index=False))
    print("\nEER nagrań dla ataków [%]:")
    print(attacks.to_string())
    print("\nFałszywe alarmy i wykryte podróbki przy różnych progach s [%]:")
    print(thresholds_table.to_string(index=False))
    print(f"\nZapisano tabele w {out_dir}, a wyniki nagrań i okien w {scores_dir}")


if __name__ == "__main__":
    main()
