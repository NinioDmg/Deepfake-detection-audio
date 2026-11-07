"""Porównanie rozkładów 11 cech okien w ASVspoof 2019 LA (train) i In-the-Wild: które cechy się przesunęły.

Przesunięcia są wyrażone w jednostkach standaryzacji modelu końcowego (odchylenia standardowe z train).
Uruchomienie: python -m scripts.compare_features_itw (po scripts.extract_window_features z --dataset itw)
"""

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.plots import LABEL_COLORS, style_axes
from src.window_features import FEATURE_NAMES

FEATURE_LABELS = {
    "f0_mean": "średnia F$_0$ [Hz]",
    "f0_std": "odchylenie std. F$_0$ [Hz]",
    "f0_range": "zakres F$_0$ [Hz]",
    "jitter": "jitter [%]",
    "shimmer": "shimmer [%]",
    "hnr": "HNR [dB]",
    "centroid": "środek ciężkości widma [Hz]",
    "rolloff": "częstotliwość odcięcia [Hz]",
    "bandwidth": "szerokość pasma [Hz]",
    "flatness": "płaskość widma",
    "zcr": "ZCR",
}
# (zbiór, klasa, opis w legendzie, styl linii)
GROUPS = [
    ("asvspoof", "bonafide", "ASVspoof, prawdziwe", "-"),
    ("asvspoof", "spoof", "ASVspoof, fałszywe", "-"),
    ("itw", "bonafide", "In-the-Wild, prawdziwe", "--"),
    ("itw", "spoof", "In-the-Wild, fałszywe", "--"),
]


def load_windows(config: dict) -> pd.DataFrame:
    """Okna ze statusem ok: podzbiór uczący ASVspoof i całe In-the-Wild, z kolumną dataset."""
    columns = ["split", "label", "status"] + FEATURE_NAMES
    asvspoof = pd.read_csv(config["output"]["window_features"], usecols=columns)
    asvspoof = asvspoof[(asvspoof["split"] == "train") & (asvspoof["status"] == "ok")].copy()
    asvspoof["dataset"] = "asvspoof"
    itw = pd.read_csv(config["output"]["window_features_itw"], usecols=columns)
    itw = itw[itw["status"] == "ok"].copy()
    itw["dataset"] = "itw"
    return pd.concat([asvspoof, itw], ignore_index=True)


def shift_table(windows: pd.DataFrame, scale: pd.Series) -> pd.DataFrame:
    """Mediany cech w czterech grupach oraz przesunięcie i różnica klas w odchyleniach standardowych."""
    rows = []
    for name in FEATURE_NAMES:
        medians = {}
        for dataset, label, _, _ in GROUPS:
            part = windows[(windows["dataset"] == dataset) & (windows["label"] == label)]
            medians[(dataset, label)] = part[name].median()
        shift = (medians[("itw", "bonafide")] - medians[("asvspoof", "bonafide")]) / scale[name]
        class_gap = (medians[("asvspoof", "spoof")] - medians[("asvspoof", "bonafide")]) / scale[name]
        rows.append({
            "cecha": name,
            "mediana_asvspoof_prawdziwe": round(medians[("asvspoof", "bonafide")], 3),
            "mediana_asvspoof_falszywe": round(medians[("asvspoof", "spoof")], 3),
            "mediana_itw_prawdziwe": round(medians[("itw", "bonafide")], 3),
            "mediana_itw_falszywe": round(medians[("itw", "spoof")], 3),
            "przesuniecie_prawdziwych_itw": round(shift, 2),
            "roznica_klas_asvspoof": round(class_gap, 2),
            # ten sam znak: prawdziwe nagrania In-the-Wild przesunęły się w stronę okien fałszywych z ASVspoof
            "w_strone_falszywych": "tak" if shift * class_gap > 0 else "nie",
        })
    return pd.DataFrame(rows)


def plot_distributions(windows: pd.DataFrame, out_path: Path) -> None:
    """Rozkład każdej cechy w czterech grupach: jaki procent okien grupy ma wartość w danym przedziale."""
    fig, axes = plt.subplots(4, 3, figsize=(7, 8.8))
    axes = axes.ravel()
    for i, name in enumerate(FEATURE_NAMES):
        ax = axes[i]
        # wspólny zakres osi dla wszystkich grup, bez 1% skrajnych wartości z każdej strony
        low, high = np.percentile(windows[name], [1, 99])
        bins = np.linspace(low, high, 41)
        centers = (bins[:-1] + bins[1:]) / 2
        for dataset, label, _, style in GROUPS:
            values = windows.loc[(windows["dataset"] == dataset) & (windows["label"] == label), name]
            # każde okno waży 100 / liczba okien grupy, więc suma w przedziale to procent okien tej grupy
            weights = np.full(len(values), 100 / len(values))
            percent, _ = np.histogram(values, bins=bins, weights=weights)
            ax.plot(centers, percent, color=LABEL_COLORS[label], linestyle=style, linewidth=1.3)
        ax.set_title(FEATURE_LABELS[name], fontsize=9)
        ax.set_ylim(bottom=0)
        style_axes(ax)
        ax.tick_params(axis="both", labelsize=7)
        if i % 3 == 0:
            ax.set_ylabel("% okien", fontsize=8)

    legend_ax = axes[-1]
    legend_ax.axis("off")
    for dataset, label, text, style in GROUPS:
        legend_ax.plot([], [], color=LABEL_COLORS[label], linestyle=style, linewidth=1.5, label=text)
    legend_ax.legend(loc="center", frameon=False, fontsize=8)
    legend_ax.text(0.5, 0.12, "oś pozioma: wartość cechy\noś pionowa: procent okien grupy\nz wartością w danym przedziale",
                   ha="center", va="center", fontsize=7.5, color="#52514e", transform=legend_ax.transAxes)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    out_dir = Path(config["output"]["model"])

    windows = load_windows(config)
    # odchylenia standardowe, którymi model dzieli cechy przy standaryzacji
    scaler = joblib.load(Path(config["output"]["svm"]) / "svm_final.joblib")["scaler"]
    scale = pd.Series(scaler.scale_, index=scaler.feature_names_in_)

    table = shift_table(windows, scale)
    table.to_csv(out_dir / "itw_przesuniecie_cech.csv", index=False)
    plot_distributions(windows, out_dir / "itw_rozklady_cech.png")

    print(windows.groupby(["dataset", "label"]).size().to_string())
    print("\nMediany cech i przesunięcia (w odchyleniach standardowych z train):")
    print(table.to_string(index=False))
    print(f"\nZapisano {out_dir / 'itw_przesuniecie_cech.csv'} i {out_dir / 'itw_rozklady_cech.png'}")


if __name__ == "__main__":
    main()
