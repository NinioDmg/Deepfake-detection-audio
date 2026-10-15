"""Rozkłady długości nagrań i ciszy: prawdziwe kontra fałszywe oraz według ataku.

Uruchomienie: python -m scripts.plot_distributions (po scripts.build_metadata)
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.asvspoof import SPLITS
from src.plots import LABEL_COLORS, LABEL_NAMES, REFERENCE_COLOR, style_axes

# kolumna -> (opis osi, górna granica osi w sekundach)
FEATURES = {
    "duration_s": ("długość nagrania [s]", 8.0),
    "leading_silence_s": ("cisza na początku [s]", 2.5),
    "trailing_silence_s": ("cisza na końcu [s]", 2.5),
}


def summary_table(metadata: pd.DataFrame) -> pd.DataFrame:
    """Średnia i mediana długości nagrań i ciszy w każdym podzbiorze i klasie."""
    columns = list(FEATURES)
    grouped = metadata.groupby(["split", "label"])[columns]
    table = grouped.agg(["mean", "median"]).round(3)
    return table.reindex(list(SPLITS), level="split")


def attack_order(metadata: pd.DataFrame) -> list[str]:
    """Kolejność grup na wykresie: prawdziwe, a potem ataki A01-A19."""
    attacks = sorted(attack for attack in metadata["attack"].unique() if attack != "bonafide")
    return ["bonafide"] + attacks


def plot_histograms(metadata: pd.DataFrame, out_path: Path) -> None:
    """Histogramy długości i ciszy dla każdego podzbioru (siatka 3 x 3)."""
    fig, axes = plt.subplots(len(SPLITS), len(FEATURES), figsize=(11, 7.5), sharex="col")
    for row, split in enumerate(SPLITS):
        part = metadata[metadata["split"] == split]
        for col, (feature, (axis_label, x_max)) in enumerate(FEATURES.items()):
            ax = axes[row, col]
            bins = np.linspace(0, x_max, 51)
            for label in ["bonafide", "spoof"]:
                values = part.loc[part["label"] == label, feature]
                # density=True: pole pod histogramem = 1, więc klasy o różnej liczebności są porównywalne
                ax.hist(
                    values,
                    bins=bins,
                    density=True,
                    histtype="step",
                    linewidth=1.5,
                    color=LABEL_COLORS[label],
                    label=LABEL_NAMES[label],
                )
            if row == len(SPLITS) - 1:
                ax.set_xlabel(axis_label)
            if col == 0:
                ax.set_ylabel(f"{split}\ngęstość")
            style_axes(ax)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_per_attack(medians: pd.DataFrame, out_path: Path) -> None:
    """Mediana ciszy na początku i na końcu dla nagrań prawdziwych i każdego ataku."""
    groups = list(medians.index)
    names = []
    colors = []
    for group in groups:
        if group == "bonafide":
            names.append(LABEL_NAMES["bonafide"])
            colors.append(LABEL_COLORS["bonafide"])
        else:
            names.append(group)
            colors.append(LABEL_COLORS["spoof"])

    fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharey=True)
    panels = [("leading_silence_s", "mediana ciszy na początku [s]"), ("trailing_silence_s", "mediana ciszy na końcu [s]")]
    for ax, (feature, axis_label) in zip(axes, panels):
        ax.barh(names, medians[feature], color=colors, height=0.7)
        # linia oddziela ataki znane z treningu (A01-A06) od ataków tylko w eval (A07-A19)
        ax.axhline(groups.index("A06") + 0.5, color=REFERENCE_COLOR, linestyle="--", linewidth=1)
        ax.set_xlabel(axis_label)
        style_axes(ax, categorical_y=True)
    axes[0].invert_yaxis()
    axes[1].text(axes[1].get_xlim()[1], groups.index("A06") + 0.3, "train, dev ", ha="right", va="bottom", fontsize=8, color=REFERENCE_COLOR)
    axes[1].text(axes[1].get_xlim()[1], groups.index("A07") - 0.3, "eval ", ha="right", va="top", fontsize=8, color=REFERENCE_COLOR)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    out_dir = Path(config["output"]["dataset_analysis"])
    metadata = pd.read_csv(config["output"]["metadata"])

    summary = summary_table(metadata)
    print("Średnia i mediana [s]:")
    print(summary.to_string())
    summary.to_csv(out_dir / "cisza_statystyki.csv")

    medians = metadata.groupby("attack")[["leading_silence_s", "trailing_silence_s"]].median()
    medians = medians.loc[attack_order(metadata)].round(3)
    print("\nMediana ciszy według ataku [s]:")
    print(medians.to_string())
    medians.to_csv(out_dir / "cisza_ataki.csv")

    print("\nNagrania poza zakresem osi histogramów:")
    for feature, (_, x_max) in FEATURES.items():
        share = (metadata[feature] > x_max).mean() * 100
        print(f"  {feature} > {x_max} s: {share:.2f}%")

    plot_histograms(metadata, out_dir / "rozklady_dlugosci_i_ciszy.png")
    plot_per_attack(medians, out_dir / "cisza_wedlug_ataku.png")
    print(f"\nZapisano wykresy i tabele w {out_dir}/")


if __name__ == "__main__":
    main()
