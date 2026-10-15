"""Rysunek kontrolny: przykładowe nagrania z zaznaczoną ciszą na początku i na końcu.

Uruchomienie: python -m scripts.plot_silence_examples (po scripts.build_metadata)
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import yaml
from matplotlib.patches import Patch

from src.asvspoof import audio_dir
from src.plots import LABEL_COLORS, LABEL_NAMES, NEUTRAL_COLOR, decimal_comma, style_axes


def pick_examples(metadata: pd.DataFrame, per_label: int = 2, seed: int = 0) -> pd.DataFrame:
    """Losuje po kilka nagrań każdej klasy z podzbioru treningowego."""
    train = metadata[metadata["split"] == "train"]
    examples = []
    for label in ["bonafide", "spoof"]:
        examples.append(train[train["label"] == label].sample(n=per_label, random_state=seed))
    return pd.concat(examples)


def plot_example(ax: plt.Axes, signal: np.ndarray, sample_rate: int, example: pd.Series) -> None:
    """Rysuje przebieg sygnału i zaznacza ciszę na początku i na końcu."""
    time = np.arange(len(signal)) / sample_rate
    duration = len(signal) / sample_rate
    ax.axvspan(0, example["leading_silence_s"], color=NEUTRAL_COLOR, linewidth=0)
    ax.axvspan(duration - example["trailing_silence_s"], duration, color=NEUTRAL_COLOR, linewidth=0)
    ax.plot(time, signal, color=LABEL_COLORS[example["label"]], linewidth=0.5)

    name = LABEL_NAMES[example["label"]].capitalize()
    if example["label"] == "spoof":
        name += f" ({example['attack']})"
    ax.set_title(
        f"{name}, {example['file']}\n"
        f"cisza: początek {decimal_comma(example['leading_silence_s'])} s, "
        f"koniec {decimal_comma(example['trailing_silence_s'])} s",
        fontsize=9,
        loc="left",
    )
    ax.set_xlim(0, duration)
    ax.set_xlabel("czas [s]")
    ax.set_ylabel("amplituda")
    style_axes(ax)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    root = Path(config["asvspoof2019_la"]["root"])
    out_dir = Path(config["output"]["dataset_analysis"])
    metadata = pd.read_csv(config["output"]["metadata"])

    examples = pick_examples(metadata)
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.5), sharey=True)
    # axes.flat przechodzi po wszystkich czterech wykresach siatki 2x2 po kolei
    for ax, (_, example) in zip(axes.flat, examples.iterrows()):
        path = audio_dir(root, example["split"]) / f"{example['file']}.flac"
        signal, sample_rate = sf.read(path, dtype="float32")
        plot_example(ax, signal, sample_rate, example)

    threshold = config["silence"]["threshold_db"]
    fig.legend(
        handles=[Patch(color=NEUTRAL_COLOR, label=f"cisza (ponad {threshold} dB poniżej maksimum)")],
        loc="lower center",
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out_path = out_dir / "cisza_przyklady.png"
    fig.savefig(out_path, dpi=200)
    print(f"Zapisano {out_path}")


if __name__ == "__main__":
    main()
