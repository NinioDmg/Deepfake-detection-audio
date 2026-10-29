"""Rysunek do podrozdziału 4.3: spektrogram nagrania przed i po symulowanym kanale telefonicznym.

Uruchomienie: python -m scripts.plot_channel_example (po scripts.build_metadata)
"""

import argparse
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import yaml

from src.asvspoof import audio_dir
from src.channel import simulate_channel
from src.plots import style_axes

FRAME_MS = 25
HOP_MS = 10


def log_spectrogram(signal: np.ndarray, sample_rate: int) -> np.ndarray:
    """Spektrogram w dB (liniowa oś częstotliwości), gdzie 0 dB to maksimum nagrania."""
    frame_length = int(sample_rate * FRAME_MS / 1000)
    hop_length = int(sample_rate * HOP_MS / 1000)
    n_fft = 2 ** int(np.ceil(np.log2(frame_length)))
    stft = librosa.stft(signal, n_fft=n_fft, win_length=frame_length, hop_length=hop_length, window="hamming")
    return librosa.amplitude_to_db(np.abs(stft), ref=np.max)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--seed", type=int, default=0, help="ziarno losowania nagrania prawdziwego z podzbioru train")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    root = Path(config["asvspoof2019_la"]["root"])
    out_dir = Path(config["output"]["channel"])
    out_dir.mkdir(parents=True, exist_ok=True)
    channel = config["channel"]
    metadata = pd.read_csv(config["output"]["metadata"])

    train = metadata[(metadata["split"] == "train") & (metadata["label"] == "bonafide")]
    example = train.sample(n=1, random_state=args.seed).iloc[0]
    signal, sample_rate = sf.read(audio_dir(root, "train") / f"{example['file']}.flac", dtype="float32")

    # pierwsza wersja to oryginał, kolejne to wyniki kanału dla każdego kodeka
    versions = [("Oryginał, 16 kHz", signal)]
    for codec in channel["codecs"].values():
        result = simulate_channel(signal, sample_rate, codec, tuple(channel["band_hz"]), channel["codec_peak"])
        versions.append((codec["label"], result))

    fig, axes = plt.subplots(2, 2, figsize=(7, 5), sharex=True, sharey=True, layout="constrained")
    for ax, (title, version) in zip(axes.flat, versions):
        image = librosa.display.specshow(
            log_spectrogram(version, sample_rate),
            sr=sample_rate,
            hop_length=int(sample_rate * HOP_MS / 1000),
            x_axis="time",
            y_axis="linear",
            vmin=-80,
            vmax=0,
            cmap="magma",
            ax=ax,
        )
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("")
        ax.set_ylabel("")
        style_axes(ax)
    for ax in axes[1]:
        ax.set_xlabel("czas [s]")
    for ax in axes[:, 0]:
        ax.set_ylabel("częstotliwość [Hz]")

    fig.colorbar(image, ax=axes, label="poziom względem maksimum nagrania [dB]")
    out_path = out_dir / "kanal_spektrogramy.png"
    fig.savefig(out_path, dpi=300)
    print(f"Nagranie: {example['file']} (mówca {example['speaker']})")
    print(f"Zapisano {out_path}")


if __name__ == "__main__":
    main()
