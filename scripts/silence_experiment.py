"""Eksperyment z ciszą (6.5): model z nagrań oryginalnych i model z nagrań z przyciętą ciszą, oceniane na obu wersjach.

Dla każdej pary (model, wersja danych) liczy EER okien i nagrań na dev, eval i In-the-Wild oraz EER nagrań dla ataków.
Wymaga scripts.extract_window_features z --trim (dla obu zbiorów) i scripts.train_svm z --trim.
Uruchomienie: python -m scripts.silence_experiment
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from sklearn.metrics import balanced_accuracy_score

from scripts.evaluate_svm import THRESHOLD, eer_per_attack, score_windows
from scripts.extract_window_features import load_recordings
from src.metrics import eer_percent_fake_scores
from src.plots import NEUTRAL_COLOR, REFERENCE_COLOR, style_axes
from src.svm_model import combine_recording_scores, recording_scores

VERSIONS = ["oryginalne", "przyciete"]
MODEL_FILES = {"oryginalne": "svm_final.joblib", "przyciete": "svm_trim.joblib"}
SPLITS = {"la2019": ["dev", "eval"], "itw": ["itw"]}
# klucze w configs/data.yaml: (okna 1 s, nagrania krótsze niż okno)
FEATURE_KEYS = {
    ("la2019", "oryginalne"): ("window_features", "window_features_short"),
    ("la2019", "przyciete"): ("window_features_trim", "window_features_short_trim"),
    ("itw", "oryginalne"): ("window_features_itw", "window_features_itw_short"),
    ("itw", "przyciete"): ("window_features_itw_trim", "window_features_itw_short_trim"),
}
# odcienie szarości, bo niebieski i pomarańczowy oznaczają w pracy klasy nagrań
ORIGINAL_COLOR = "#b5b4af"
TRIMMED_COLOR = "#3d3d3a"


def evaluate_combination(task: dict) -> tuple[list[dict], list[dict]]:
    """Ocena jednego modelu na jednej wersji danych: wiersze tabeli głównej i EER dla ataków."""
    config = task["config"]
    model = joblib.load(Path(config["output"]["svm"]) / MODEL_FILES[task["model"]])
    summary_rows = []
    attack_rows = []
    for dataset, splits in SPLITS.items():
        windows_key, short_key = FEATURE_KEYS[(dataset, task["data"])]
        windows = pd.read_csv(config["output"][windows_key])
        short = pd.read_csv(config["output"][short_key])
        recordings_list = load_recordings(config, dataset)
        for split in splits:
            # tak samo jak w evaluate_svm: głosowanie okien, krótkie nagranie albo 0,5
            windows_scored = score_windows(model, windows[windows["split"] == split])
            short_scored = score_windows(model, short[short["split"] == split])
            window_votes = recording_scores(windows_scored["file"], windows_scored["score"] > 0)
            short_votes = recording_scores(short_scored["file"], short_scored["score"] > 0)
            part = recordings_list[recordings_list["split"] == split]
            recordings = combine_recording_scores(part["file"], window_votes, short_votes)
            recordings = recordings.join(part.set_index("file")[["label", "attack"]])

            is_fake = recordings["label"] == "spoof"
            summary_rows.append({
                "model_uczony_na": task["model"],
                "dane_oceny": task["data"],
                "zbior": split,
                "eer_okna": eer_percent_fake_scores(windows_scored["score"], windows_scored["label"] == "spoof"),
                "eer_nagrania": eer_percent_fake_scores(recordings["score"], is_fake),
                "zrownowazona_accuracy": round(100 * balanced_accuracy_score(is_fake, recordings["score"] >= THRESHOLD), 2),
            })
            if dataset == "la2019":
                for attack, eer in eer_per_attack(recordings).items():
                    attack_rows.append({
                        "model_uczony_na": task["model"],
                        "dane_oceny": task["data"],
                        "podzbior": split,
                        "atak": attack,
                        "eer_nagrania": eer,
                    })
    return summary_rows, attack_rows


def plot_attacks(original: pd.Series, trimmed: pd.Series, out_path: Path) -> None:
    """EER nagrań dla każdego ataku: model i dane oryginalne kontra model i dane z przyciętą ciszą."""
    attacks = list(original.index)
    positions = range(len(attacks))
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for y, attack in zip(positions, attacks):
        ax.plot([original[attack], trimmed[attack]], [y, y], color=NEUTRAL_COLOR, linewidth=2, zorder=1)
    ax.scatter(original.values, positions, color=ORIGINAL_COLOR, s=40, zorder=2, label="nagrania oryginalne")
    ax.scatter(trimmed.values, positions, color=TRIMMED_COLOR, s=40, zorder=3,
               label="nagrania z przyciętą ciszą")
    ax.axvline(50, color=REFERENCE_COLOR, linestyle="--", linewidth=1)
    ax.text(50, -0.9, " zgadywanie (50%)", fontsize=8, color=REFERENCE_COLOR, va="bottom")
    # linia oddziela ataki ocenione na dev (A01-A06) od ataków z eval (A07-A19)
    separator = attacks.index("A06") + 0.5
    ax.axhline(separator, color=NEUTRAL_COLOR, linewidth=1)
    ax.text(60, separator - 0.2, "dev ", ha="right", va="bottom", fontsize=8, color=REFERENCE_COLOR)
    ax.text(60, separator + 0.2, "eval ", ha="right", va="top", fontsize=8, color=REFERENCE_COLOR)
    ax.set_yticks(list(positions))
    ax.set_yticklabels(attacks)
    ax.set_xlim(0, 60)
    ax.invert_yaxis()
    ax.set_xlabel("EER nagrań [%] (im mniej, tym lepiej model wykrywa atak)")
    # legenda pod wykresem, żeby nie zasłaniała punktów ani linii 50%
    fig.legend(loc="lower center", ncol=2, frameon=False, fontsize=8)
    style_axes(ax, categorical_y=True)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    out_dir = Path(config["output"]["model"])

    # 4 kombinacje (model, wersja danych), każda w osobnym procesie
    tasks = []
    for model_version in VERSIONS:
        for data_version in VERSIONS:
            tasks.append({"config": config, "model": model_version, "data": data_version})

    start = time.time()
    summary_rows = []
    attack_rows = []
    with ProcessPoolExecutor(max_workers=len(tasks)) as executor:
        for rows, attacks in executor.map(evaluate_combination, tasks):
            summary_rows.extend(rows)
            attack_rows.extend(attacks)
    print(f"Ocena 4 kombinacji: {time.time() - start:.0f} s")

    summary = pd.DataFrame(summary_rows)
    attacks = pd.DataFrame(attack_rows)
    summary.to_csv(out_dir / "cisza_eksperyment.csv", index=False)
    attacks.to_csv(out_dir / "cisza_eksperyment_ataki.csv", index=False)

    original = attacks[(attacks["model_uczony_na"] == "oryginalne") & (attacks["dane_oceny"] == "oryginalne")]
    trimmed = attacks[(attacks["model_uczony_na"] == "przyciete") & (attacks["dane_oceny"] == "przyciete")]
    plot_attacks(original.set_index("atak")["eer_nagrania"], trimmed.set_index("atak")["eer_nagrania"],
                 out_dir / "cisza_eksperyment_ataki.png")

    print("\nEER nagrań [%] (wiersze: zbiór; kolumny: model uczony na / dane oceny):")
    print(summary.pivot_table(index="zbior", columns=["model_uczony_na", "dane_oceny"], values="eer_nagrania").to_string())
    print("\nEER okien [%]:")
    print(summary.pivot_table(index="zbior", columns=["model_uczony_na", "dane_oceny"], values="eer_okna").to_string())
    print("\nZrównoważona accuracy przy progu 50% [%]:")
    print(summary.pivot_table(index="zbior", columns=["model_uczony_na", "dane_oceny"], values="zrownowazona_accuracy").to_string())
    print(f"\nZapisano wyniki w {out_dir}")


if __name__ == "__main__":
    main()
