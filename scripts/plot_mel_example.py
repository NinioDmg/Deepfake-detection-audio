"""Rysunek do podrozdziału 3.3: spektrogram melowy nagrania prawdziwego i fałszywego tego samego mówcy.

Uruchomienie: python -m scripts.plot_mel_example [--attack A01] (po scripts.build_metadata)
"""

import argparse
from pathlib import Path

import librosa.display
import matplotlib.pyplot as plt
import pandas as pd
import soundfile as sf
import yaml

from src.asvspoof import audio_dir
from src.features import log_mel_spectrogram
from src.plots import LABEL_NAMES, style_axes


def pick_pair(metadata: pd.DataFrame, attack: str, seed: int = 0) -> list[pd.Series]:
    """Losuje mówcę z podzbioru treningowego oraz jego jedno nagranie prawdziwe i jedno fałszywe."""
    train = metadata[metadata["split"] == "train"]
    bonafide = train[train["label"] == "bonafide"]
    spoof = train[train["attack"] == attack]
    # & na zbiorach daje część wspólną, czyli mówców z nagraniami obu rodzajów
    speakers = sorted(set(bonafide["speaker"]) & set(spoof["speaker"]))
    speaker = pd.Series(speakers).sample(n=1, random_state=seed).iloc[0]
    real = bonafide[bonafide["speaker"] == speaker].sample(n=1, random_state=seed).iloc[0]
    fake = spoof[spoof["speaker"] == speaker].sample(n=1, random_state=seed).iloc[0]
    return [real, fake]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--attack", default="A01", help="atak z podzbioru treningowego (A01–A06)")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    root = Path(config["asvspoof2019_la"]["root"])
    out_dir = Path(config["output"]["features"])
    out_dir.mkdir(parents=True, exist_ok=True)
    mel = config["mel_spectrogram"]
    metadata = pd.read_csv(config["output"]["metadata"])

    examples = pick_pair(metadata, args.attack)
    fig, axes = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True, layout="constrained")
    for ax, example in zip(axes, examples):
        path = audio_dir(root, example["split"]) / f"{example['file']}.flac"
        signal, sample_rate = sf.read(path, dtype="float32")
        spectrogram = log_mel_spectrogram(
            signal, sample_rate, mel["n_mels"], mel["frame_ms"], mel["hop_ms"], mel["preemphasis"]
        )
        # vmin i vmax są wspólne, żeby kolory w obu wykresach oznaczały ten sam poziom
        image = librosa.display.specshow(
            spectrogram,
            sr=sample_rate,
            hop_length=int(sample_rate * mel["hop_ms"] / 1000),
            x_axis="time",
            y_axis="mel",
            vmin=-80,
            vmax=0,
            cmap="magma",
            ax=ax,
        )
        name = LABEL_NAMES[example["label"]].capitalize()
        if example["label"] == "spoof":
            name += f" ({example['attack']})"
        ax.set_title(f"{name}, mówca {example['speaker']}, {example['file']}", fontsize=9, loc="left")
        ax.set_xlabel("czas [s]")
        ax.set_ylabel("częstotliwość [Hz]")
        style_axes(ax)
    axes[0].set_xlabel("")

    fig.colorbar(image, ax=axes, label="poziom względem maksimum nagrania [dB]")
    out_path = out_dir / "spektrogram_melowy.png"
    fig.savefig(out_path, dpi=300)
    print(f"Zapisano {out_path}")


if __name__ == "__main__":
    main()
