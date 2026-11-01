"""Ocena końcowego SVM na dev i eval: EER okien i nagrań, metryki przy progu 50% i EER dla ataków.

Wymaga wyników scripts.extract_window_features (także z opcją --short) i scripts.train_svm.
Uruchomienie: python -m scripts.evaluate_svm
"""

import argparse
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from src.asvspoof import load_all_protocols
from src.metrics import eer_percent_fake_scores
from src.plots import LABEL_COLORS, NEUTRAL_COLOR, REFERENCE_COLOR, style_axes
from src.svm_model import combine_recording_scores, recording_scores
from src.window_features import FEATURE_NAMES

SPLITS = ["dev", "eval"]
# reguła modelu: nagranie jest fałszywe, jeśli co najmniej połowa okien jest fałszywa (remis = podróbka)
THRESHOLD = 0.5


def score_windows(model, windows: pd.DataFrame) -> pd.DataFrame:
    """Wynik SVM dla każdego okna ze statusem ok; wynik dodatni oznacza okno fałszywe."""
    usable = windows[windows["status"] == "ok"].copy()
    usable["score"] = model.decision_function(usable[FEATURE_NAMES])
    return usable[["file", "window", "label", "score"]]


def summarize(split: str, recordings: pd.DataFrame, windows_scored: pd.DataFrame) -> dict:
    """EER okien i nagrań, metryki przy progu 50% i liczba nagrań według sposobu oceny."""
    is_fake = recordings["label"] == "spoof"
    predicted_fake = recordings["score"] >= THRESHOLD
    return {
        "podzbior": split,
        "nagrania": len(recordings),
        "okna": len(windows_scored),
        "eer_okna": eer_percent_fake_scores(windows_scored["score"], windows_scored["label"] == "spoof"),
        "eer_nagrania": eer_percent_fake_scores(recordings["score"], is_fake),
        "accuracy": round(100 * accuracy_score(is_fake, predicted_fake), 2),
        "zrownowazona_accuracy": round(100 * balanced_accuracy_score(is_fake, predicted_fake), 2),
        "f1_falszywe": round(f1_score(is_fake, predicted_fake), 3),
        "f1_prawdziwe": round(f1_score(~is_fake, ~predicted_fake), 3),
        "nagrania_glosowanie": (recordings["source"] == "okna").sum(),
        "nagrania_krotkie": (recordings["source"] == "krotkie").sum(),
        "nagrania_bez_decyzji": (recordings["source"] == "brak").sum(),
    }


def confusion(split: str, recordings: pd.DataFrame) -> dict:
    """Macierz pomyłek nagrań przy progu 50%."""
    is_fake = recordings["label"] == "spoof"
    predicted_fake = recordings["score"] >= THRESHOLD
    matrix = confusion_matrix(is_fake, predicted_fake, labels=[False, True])
    return {
        "podzbior": split,
        "prawdziwe_jako_prawdziwe": matrix[0, 0],
        "prawdziwe_jako_falszywe": matrix[0, 1],
        "falszywe_jako_prawdziwe": matrix[1, 0],
        "falszywe_jako_falszywe": matrix[1, 1],
    }


def eer_per_attack(recordings: pd.DataFrame) -> dict[str, float]:
    """EER nagrań osobno dla każdego ataku: nagrania prawdziwe kontra nagrania danego ataku."""
    bonafide = recordings["label"] == "bonafide"
    result = {}
    for attack in sorted(recordings.loc[~bonafide, "attack"].unique()):
        part = recordings[bonafide | (recordings["attack"] == attack)]
        result[attack] = eer_percent_fake_scores(part["score"], part["label"] == "spoof")
    return result


def plot_attack_eer(attack_eer: pd.Series, out_path: Path) -> None:
    """Wykres EER nagrań dla każdego ataku, w tym samym układzie co dla klasyfikatora ciszy."""
    attacks = list(attack_eer.index)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(attacks, attack_eer.values, color=LABEL_COLORS["spoof"], height=0.7)
    ax.axvline(50, color=REFERENCE_COLOR, linestyle="--", linewidth=1)
    ax.text(50, -0.9, " zgadywanie (50%)", fontsize=8, color=REFERENCE_COLOR, va="bottom")
    # linia oddziela ataki ocenione na dev (A01-A06) od ataków z eval (A07-A19)
    separator = attacks.index("A06") + 0.5
    ax.axhline(separator, color=NEUTRAL_COLOR, linewidth=1)
    x_max = max(60, attack_eer.max() + 5)
    ax.text(x_max, separator - 0.2, "dev ", ha="right", va="bottom", fontsize=8, color=REFERENCE_COLOR)
    ax.text(x_max, separator + 0.2, "eval ", ha="right", va="top", fontsize=8, color=REFERENCE_COLOR)
    ax.set_xlim(0, x_max)
    ax.invert_yaxis()
    ax.set_xlabel("EER nagrań [%] (im mniej, tym lepiej model wykrywa atak)")
    style_axes(ax, categorical_y=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def time_one_window(model, windows: pd.DataFrame, repeats: int = 200) -> float:
    """Średni czas oceny jednego okna w ms, przy osobnym wywołaniu dla każdego okna."""
    sample = windows[FEATURE_NAMES].head(repeats)
    start = time.time()
    for i in range(len(sample)):
        model.decision_function(sample.iloc[[i]])
    return 1000 * (time.time() - start) / len(sample)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    svm_dir = Path(config["output"]["svm"])
    out_dir = Path(config["output"]["model"])

    model = joblib.load(svm_dir / "svm_final.joblib")
    protocols = load_all_protocols(Path(config["asvspoof2019_la"]["root"]))
    windows = pd.read_csv(config["output"]["window_features"])
    short = pd.read_csv(config["output"]["window_features_short"])

    summary_rows = []
    confusion_rows = []
    attack_rows = []
    for split in SPLITS:
        start = time.time()
        windows_scored = score_windows(model, windows[windows["split"] == split])
        short_scored = score_windows(model, short[short["split"] == split])
        print(f"{split}: ocena {len(windows_scored)} okien i {len(short_scored)} krótkich nagrań, {time.time() - start:.0f} s")

        # głosowanie: okno z wynikiem > 0 jest fałszywe
        window_votes = recording_scores(windows_scored["file"], windows_scored["score"] > 0)
        short_votes = recording_scores(short_scored["file"], short_scored["score"] > 0)
        part = protocols[protocols["split"] == split]
        recordings = combine_recording_scores(part["file"], window_votes, short_votes)
        recordings = recordings.join(part.set_index("file")[["label", "attack"]])

        windows_scored.to_csv(svm_dir / f"wyniki_okien_{split}.csv", index=False)
        recordings.to_csv(svm_dir / f"wyniki_nagran_{split}.csv")
        summary_rows.append(summarize(split, recordings, windows_scored))
        confusion_rows.append(confusion(split, recordings))
        for attack, eer in eer_per_attack(recordings).items():
            attack_rows.append({"atak": attack, "podzbior": split, "eer_nagrania": eer})

    summary = pd.DataFrame(summary_rows)
    confusions = pd.DataFrame(confusion_rows)
    # obok EER modelu EER klasyfikatora opartego na ciszy (4.4) dla porównania
    silence = pd.read_csv(Path(config["output"]["dataset_analysis"]) / "cisza_eer_ataki.csv")
    attacks = pd.DataFrame(attack_rows).merge(silence.rename(columns={"EER_%": "eer_cisza"}), on="atak", how="left")

    summary.to_csv(out_dir / "svm_wyniki.csv", index=False)
    confusions.to_csv(out_dir / "svm_macierze_pomylek.csv", index=False)
    attacks.to_csv(out_dir / "svm_eer_ataki.csv", index=False)
    plot_attack_eer(attacks.set_index("atak")["eer_nagrania"], out_dir / "svm_eer_ataki.png")

    print("\nWyniki (EER, accuracy w %):")
    print(summary.to_string(index=False))
    print("\nMacierze pomyłek nagrań (próg 50%):")
    print(confusions.to_string(index=False))
    print("\nEER nagrań dla ataków [%] (obok: klasyfikator ciszy):")
    print(attacks.to_string(index=False))
    print(f"\nCzas oceny jednego okna: {time_one_window(model, windows):.2f} ms")
    print(f"Zapisano wyniki w {out_dir} i {svm_dir}")


if __name__ == "__main__":
    main()
