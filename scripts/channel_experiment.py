"""Ocena modelu końcowego po symulowanym kanale telefonicznym (8.4) i porównanie z modelem uczonym z kanałem (6.3).

Model końcowy jest uczony na nagraniach z przyciętą ciszą (6.6), więc wszystkie dane oceny też mają przyciętą ciszę.
Warunki: eval bez kanału, eval po kodekach A-law, GSM i Opus oraz In-the-Wild.
Model uczony z kanałem (svm_trim_kanal.joblib) jest oceniany tylko wtedy, gdy jego plik istnieje.
Wymaga scripts.extract_window_features --trim (także z --codec ... --splits eval) i scripts.train_svm --trim.
Uruchomienie: python -m scripts.channel_experiment
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import balanced_accuracy_score

from scripts.evaluate_svm import THRESHOLD, score_windows
from scripts.extract_window_features import load_recordings
from src.metrics import eer_percent_fake_scores
from src.plots import REFERENCE_COLOR, style_axes
from src.svm_model import combine_recording_scores, recording_scores

MODELS = {"zwykły": "svm_trim.joblib", "uczony z kanałem": "svm_trim_kanal.joblib"}
# warunek -> (zbiór, kodek); None oznacza nagrania bez kanału
CONDITIONS = {
    "bez kanału": ("la2019", None),
    "A-law": ("la2019", "alaw"),
    "GSM": ("la2019", "gsm"),
    "Opus": ("la2019", "opus"),
    "In-the-Wild": ("itw", None),
}
# jasny szary dla modelu zwykłego, ciemny dla uczonego z kanałem (jak na wykresie z 6.5)
MODEL_COLORS = {"zwykły": "#b5b4af", "uczony z kanałem": "#3d3d3a"}


def feature_files(config: dict, dataset: str, codec: str | None) -> tuple[str, str]:
    """Pliki z cechami okien 1 s i nagrań krótszych niż okno (wszystkie z przyciętą ciszą)."""
    out = config["output"]
    if codec is not None:
        channel_dir = Path(out["window_features_channel"])
        return str(channel_dir / f"la2019_{codec}_trim_windows.csv"), str(channel_dir / f"la2019_{codec}_trim_short.csv")
    if dataset == "itw":
        return out["window_features_itw_trim"], out["window_features_itw_short_trim"]
    return out["window_features_trim"], out["window_features_short_trim"]


def evaluate_condition(task: dict) -> dict:
    """EER, fałszywe alarmy i wykryte podróbki jednego modelu w jednym warunku."""
    config = task["config"]
    dataset, codec = CONDITIONS[task["condition"]]
    split = "itw" if dataset == "itw" else "eval"
    model = joblib.load(Path(config["output"]["svm"]) / MODELS[task["model"]])
    windows_path, short_path = feature_files(config, dataset, codec)
    windows = pd.read_csv(windows_path)
    short = pd.read_csv(short_path)
    windows = windows[windows["split"] == split]
    short = short[short["split"] == split]

    # tak samo jak w evaluate_svm: głosowanie okien, krótkie nagranie albo 0,5
    windows_scored = score_windows(model, windows)
    short_scored = score_windows(model, short)
    window_votes = recording_scores(windows_scored["file"], windows_scored["score"] > 0)
    short_votes = recording_scores(short_scored["file"], short_scored["score"] > 0)
    recordings_list = load_recordings(config, dataset)
    part = recordings_list[recordings_list["split"] == split]
    recordings = combine_recording_scores(part["file"], window_votes, short_votes)
    recordings = recordings.join(part.set_index("file")[["label"]])

    is_fake = recordings["label"] == "spoof"
    predicted_fake = recordings["score"] >= THRESHOLD
    real_windows = windows[(windows["label"] == "bonafide") & (windows["status"] == "ok")]
    return {
        "model": task["model"],
        "warunek": task["condition"],
        "eer_okna": eer_percent_fake_scores(windows_scored["score"], windows_scored["label"] == "spoof"),
        "eer_nagrania": eer_percent_fake_scores(recordings["score"], is_fake),
        "falszywe_alarmy": round(100 * predicted_fake[~is_fake].mean(), 2),
        "wykryte_podrobki": round(100 * predicted_fake[is_fake].mean(), 2),
        "zrownowazona_accuracy": round(100 * balanced_accuracy_score(is_fake, predicted_fake), 2),
        # pokazuje, jak kanał obcina wysokie częstotliwości (cecha zależy od danych, nie od modelu)
        "mediana_rolloff_prawdziwe_hz": round(real_windows["rolloff"].median()),
    }


def plot_results(results: pd.DataFrame, out_path: Path) -> None:
    """EER nagrań i odsetek fałszywych alarmów w każdym warunku, osobno dla każdego modelu."""
    models = list(results["model"].unique())
    conditions = list(CONDITIONS)
    x = np.arange(len(conditions))
    width = 0.8 / len(models)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    panels = [("eer_nagrania", "EER nagrań [%]"), ("falszywe_alarmy", "prawdziwe nagrania uznane\nza fałszywe (próg 50%) [%]")]
    for ax, (column, label) in zip(axes, panels):
        # styl przed podpisami osi x, bo style_axes ustawia format liczbowy, który nadpisałby nazwy warunków
        style_axes(ax)
        for i, model in enumerate(models):
            values = results[results["model"] == model].set_index("warunek").loc[conditions, column]
            positions = x - 0.4 + width * (i + 0.5)
            ax.bar(positions, values, width=width * 0.9, color=MODEL_COLORS[model], label=f"model {model}")
            for position, value in zip(positions, values):
                ax.text(position, value + 1, f"{value:.0f}", ha="center", va="bottom", fontsize=7)
        if column == "eer_nagrania":
            ax.axhline(50, color=REFERENCE_COLOR, linestyle="--", linewidth=1)
            ax.text(len(conditions) - 0.5, 51, "zgadywanie", ha="right", va="bottom", fontsize=7, color=REFERENCE_COLOR)
        ax.set_xticks(x)
        ax.set_xticklabels(conditions, fontsize=8)
        ax.set_ylim(0, 105)
        ax.set_ylabel(label, fontsize=9)
    if len(models) > 1:
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(models), frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    svm_dir = Path(config["output"]["svm"])
    out_dir = Path(config["output"]["model"])

    tasks = []
    for model, filename in MODELS.items():
        if not (svm_dir / filename).exists():
            print(f"Brak pliku {filename}, pomijam model {model}")
            continue
        for condition in CONDITIONS:
            tasks.append({"config": config, "model": model, "condition": condition})

    start = time.time()
    with ProcessPoolExecutor(max_workers=len(tasks)) as executor:
        results = pd.DataFrame(list(executor.map(evaluate_condition, tasks)))
    print(f"Ocena {len(tasks)} kombinacji: {time.time() - start:.0f} s")

    results.to_csv(out_dir / "kanal_wyniki.csv", index=False)
    plot_results(results, out_dir / "kanal_wyniki.png")
    print("\nWyniki (EER, fałszywe alarmy, wykryte podróbki, accuracy w %):")
    print(results.to_string(index=False))
    print(f"\nZapisano {out_dir / 'kanal_wyniki.csv'} i {out_dir / 'kanal_wyniki.png'}")


if __name__ == "__main__":
    main()
