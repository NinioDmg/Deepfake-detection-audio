"""Analiza In-the-Wild: statystyki, rozkłady długości i ciszy oraz test reguły ciszy z ASVspoof 2019 LA.

Uruchomienie: python -m scripts.analyze_in_the_wild (po scripts.build_metadata i scripts.build_metadata_itw)
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression

from scripts.silence_baseline import VARIANTS, eer_percent
from src.plots import LABEL_COLORS, LABEL_NAMES, style_axes

# kolumna -> (opis osi, górna granica osi w sekundach); cisza w In-the-Wild nie przekracza ok. 0,5 s
FEATURES = {
    "duration_s": ("długość nagrania [s]", 10.0),
    "leading_silence_s": ("cisza na początku [s]", 0.6),
    "trailing_silence_s": ("cisza na końcu [s]", 0.6),
}


def summary_table(metadata: pd.DataFrame) -> pd.DataFrame:
    """Liczba nagrań, godziny, mówcy oraz mediany długości i ciszy dla każdej klasy i razem."""
    groups = [
        ("prawdziwe", metadata[metadata["label"] == "bonafide"]),
        ("fałszywe", metadata[metadata["label"] == "spoof"]),
        ("razem", metadata),
    ]
    rows = []
    for name, part in groups:
        rows.append({
            "klasa": name,
            "nagrania": len(part),
            "godziny": round(part["duration_s"].sum() / 3600, 1),
            "mowcy": part["speaker"].nunique(),
            "mediana_dlugosci_s": round(part["duration_s"].median(), 2),
            "mediana_ciszy_na_poczatku_s": round(part["leading_silence_s"].median(), 2),
            "mediana_ciszy_na_koncu_s": round(part["trailing_silence_s"].median(), 2),
        })
    return pd.DataFrame(rows)


def silence_transfer(asvspoof: pd.DataFrame, itw: pd.DataFrame) -> pd.DataFrame:
    """EER klasyfikatorów ciszy uczonych na ASVspoof 2019 LA train: na ASVspoof eval i na In-the-Wild."""
    train = asvspoof[asvspoof["split"] == "train"]
    evaluation = asvspoof[asvspoof["split"] == "eval"]
    rows = []
    for name, features in VARIANTS.items():
        model = LogisticRegression(class_weight="balanced")
        model.fit(train[features], train["label"] == "bonafide")
        row = {"wariant": name}
        for column, part in [("EER_ASVspoof_eval_%", evaluation), ("EER_In-the-Wild_%", itw)]:
            # wynik = prawdopodobieństwo, że nagranie jest prawdziwe
            scores = pd.Series(model.predict_proba(part[features])[:, 1], index=part.index)
            row[column] = eer_percent(part, scores)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_histograms(metadata: pd.DataFrame, out_path: Path) -> None:
    """Histogramy długości nagrań i ciszy w In-the-Wild: prawdziwe kontra fałszywe."""
    fig, axes = plt.subplots(1, len(FEATURES), figsize=(11, 3.2))
    for ax, (feature, (axis_label, x_max)) in zip(axes, FEATURES.items()):
        bins = np.linspace(0, x_max, 51)
        for label in ["bonafide", "spoof"]:
            values = metadata.loc[metadata["label"] == label, feature]
            ax.hist(
                values,
                bins=bins,
                density=True,
                histtype="step",
                linewidth=1.5,
                color=LABEL_COLORS[label],
                label=LABEL_NAMES[label],
            )
        ax.set_xlabel(axis_label)
        style_axes(ax)
    axes[0].set_ylabel("gęstość")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    out_dir = Path(config["output"]["dataset_analysis"])
    asvspoof = pd.read_csv(config["output"]["metadata"])
    itw = pd.read_csv(config["output"]["metadata_itw"])

    summary = summary_table(itw)
    print("In-the-Wild według klasy:")
    print(summary.to_string(index=False))
    summary.to_csv(out_dir / "itw_statystyki.csv", index=False)

    transfer = silence_transfer(asvspoof, itw)
    print("\nEER klasyfikatorów ciszy uczonych na ASVspoof 2019 LA train:")
    print(transfer.to_string(index=False))
    transfer.to_csv(out_dir / "itw_cisza_eer.csv", index=False)

    print("\nNagrania poza zakresem osi histogramów:")
    for feature, (_, x_max) in FEATURES.items():
        share = (itw[feature] > x_max).mean() * 100
        print(f"  {feature} > {x_max} s: {share:.2f}%")

    plot_histograms(itw, out_dir / "itw_rozklady.png")
    print(f"\nZapisano wykres i tabele w {out_dir}/")


if __name__ == "__main__":
    main()
