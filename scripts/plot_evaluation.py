"""Rysunki do rozdziału 8: krzywe DET, EER ataków po kodekach i rozkład wyniku nagrań.

Korzysta wyłącznie z plików zapisanych przez scripts.evaluate_final, więc niczego nie liczy od nowa.
Uruchomienie: python -m scripts.plot_evaluation
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm
from sklearn.metrics import det_curve

from scripts.evaluate_final import error_rates
from scripts.evaluate_svm import THRESHOLD
from src.plots import LABEL_COLORS, LABEL_NAMES, NEUTRAL_COLOR, REFERENCE_COLOR, style_axes

# ten sam warunek ma na wszystkich rysunkach ten sam kolor, styl linii i znacznik
STYLES = {
    "dev": {"color": "#9a9893", "linestyle": "-", "marker": "o"},
    "eval": {"color": "#3d3d3a", "linestyle": "-", "marker": "o"},
    "eval_alaw": {"color": "#6a4ce2", "linestyle": "--", "marker": "^"},
    "eval_gsm": {"color": "#008a17", "linestyle": "-.", "marker": "s"},
    "eval_opus": {"color": "#ec4647", "linestyle": ":", "marker": "D"},
    "itw": {"color": "#d28e05", "linestyle": "--", "marker": "v"},
}
NAMES = {
    "dev": "ASVspoof 2019 LA, dev",
    "eval": "ASVspoof 2019 LA, eval",
    "eval_alaw": "eval po A-law",
    "eval_gsm": "eval po GSM",
    "eval_opus": "eval po Opus",
    "itw": "In-the-Wild",
}
# rodzaj ataku według tabeli 4.2; A16 i A19 to te same algorytmy co A04 i A06
ATTACK_TYPES = {
    "A01": "TTS", "A02": "TTS", "A03": "TTS", "A04": "TTS", "A05": "VC", "A06": "VC",
    "A07": "TTS", "A08": "TTS", "A09": "TTS", "A10": "TTS", "A11": "TTS", "A12": "TTS",
    "A13": "TTS+VC", "A14": "TTS+VC", "A15": "TTS+VC", "A16": "TTS", "A17": "VC", "A18": "VC", "A19": "VC",
}
# podziałka osi DET w ułamkach (na osi opisana w procentach)
DET_TICKS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95]
# wynik nagrania s ma niewiele wartości, więc krzywe obejmują tylko środek wykresu i osie są przybliżone
DET_LIMITS = (0.03, 0.85)
# grupy nagrań według liczby okien uznanych za fałszywe; od „dokładnie połowa” werdykt to „deepfake”
SCORE_GROUPS = ["żadne\n(s = 0)", "mniej niż\npołowa", "dokładnie\npołowa", "więcej niż\npołowa", "wszystkie\n(s = 1)"]


def load_scores(scores_dir: Path, condition: str) -> pd.DataFrame:
    """Wyniki nagrań jednego warunku (kolumny score i label)."""
    return pd.read_csv(scores_dir / f"wyniki_nagran_{condition}.csv")


def probit(rates: np.ndarray) -> np.ndarray:
    """Zamienia odsetki na skalę osi DET (odwrotność dystrybuanty rozkładu normalnego)."""
    return norm.ppf(np.clip(rates, 0.001, 0.999))


def setup_det_axes(ax: plt.Axes, limits: tuple[float, float]) -> None:
    """Osie DET w procentach i przekątna, na której odsetki obu błędów są równe (EER)."""
    tick_values = []
    tick_labels = []
    for value in DET_TICKS:
        if limits[0] <= value <= limits[1]:
            tick_values.append(value)
            tick_labels.append(f"{100 * value:g}")
    ticks = probit(np.array(tick_values))
    low, high = probit(np.array(limits))
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels)
    ax.set_yticks(ticks)
    ax.set_yticklabels(tick_labels)
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal")
    ax.plot([low, high], [low, high], color=NEUTRAL_COLOR, linewidth=1, zorder=0)
    ax.text(high, high, "EER ", ha="right", va="top", fontsize=8, color=REFERENCE_COLOR)
    ax.set_xlabel("prawdziwe nagrania uznane za fałszywe [%]", fontsize=9)
    ax.set_ylabel("fałszywe nagrania uznane za prawdziwe [%]", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)


def plot_det_curve(ax: plt.Axes, scores: pd.DataFrame, color: str, linestyle: str, label: str) -> None:
    """Krzywa DET nagrań dla wyniku s (udział okien uznanych za fałszywe)."""
    is_fake = (scores["label"] == "spoof").astype(int)
    false_alarms, misses, _ = det_curve(is_fake, scores["score"])
    # bez punktów skrajnych „wszystko prawdziwe” i „wszystko fałszywe”: przy wyniku s, który ma niewiele
    # wartości, linia do nich udawałaby punkty pracy, których żaden próg nie daje
    keep = (false_alarms > 0) & (misses > 0)
    ax.plot(probit(false_alarms[keep]), probit(misses[keep]), color=color, linestyle=linestyle, linewidth=1.8,
            label=label)


def mark_operating_point(ax: plt.Axes, recordings: pd.DataFrame, condition: str) -> None:
    """Punkt pracy aplikacji na krzywej nagrań: nagranie fałszywe, gdy s ≥ 0,5."""
    rates = error_rates(recordings, THRESHOLD)
    false_alarm = rates["falszywe_alarmy"] / 100
    miss = 1 - rates["wykryte_podrobki"] / 100
    style = STYLES[condition]
    ax.scatter(probit(false_alarm), probit(miss), color=style["color"], marker=style["marker"], s=55,
               edgecolor="white", linewidth=1, zorder=3)


def plot_det_conditions(scores_dir: Path, conditions: list[str], out_path: Path) -> None:
    """DET nagrań dla wybranych warunków (np. eval bez kanału i po kodekach) z punktami pracy s = 0,5."""
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    setup_det_axes(ax, DET_LIMITS)
    for condition in conditions:
        style = STYLES[condition]
        recordings = load_scores(scores_dir, condition)
        plot_det_curve(ax, recordings, style["color"], style["linestyle"], NAMES[condition])
        mark_operating_point(ax, recordings, condition)
    # pusty znacznik tylko do legendy
    ax.scatter([], [], color=REFERENCE_COLOR, marker="o", s=55, edgecolor="white", label="próg s = 0,5")
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_attack_eer(attacks: pd.DataFrame, out_path: Path) -> None:
    """EER nagrań dla każdego ataku bez kanału i po kodekach, w tym samym układzie co rys. 6.2."""
    attack_names = list(attacks.index)
    positions = np.arange(len(attack_names))
    # bez kanału: A01-A06 występują tylko w dev, A07-A19 tylko w eval
    no_channel = attacks["dev"].fillna(attacks["eval"])
    codecs = ["eval_alaw", "eval_gsm", "eval_opus"]

    fig, ax = plt.subplots(figsize=(7, 6))
    for y, attack in zip(positions, attack_names):
        values = [no_channel[attack]]
        for condition in codecs:
            if not pd.isna(attacks.loc[attack, condition]):
                values.append(attacks.loc[attack, condition])
        ax.plot([min(values), max(values)], [y, y], color=NEUTRAL_COLOR, linewidth=2, zorder=1)
    # biała obwódka oddziela znaczniki, które nachodzą na siebie
    ax.scatter(no_channel, positions, color=STYLES["eval"]["color"], marker="o", s=45, zorder=3,
               edgecolor="white", linewidth=0.8, label="bez kanału")
    for condition in codecs:
        style = STYLES[condition]
        ax.scatter(attacks[condition], positions, color=style["color"], marker=style["marker"], s=36, zorder=2,
                   edgecolor="white", linewidth=0.8, label=NAMES[condition].replace("eval ", ""))

    ax.axvline(50, color=REFERENCE_COLOR, linestyle="--", linewidth=1)
    ax.text(50, -0.9, " zgadywanie (50%)", fontsize=8, color=REFERENCE_COLOR, va="bottom")
    # linia oddziela ataki ocenione na dev (A01-A06) od ataków z eval (A07-A19)
    separator = attack_names.index("A06") + 0.5
    ax.axhline(separator, color=NEUTRAL_COLOR, linewidth=1)
    ax.text(60, separator - 0.2, "dev ", ha="right", va="bottom", fontsize=8, color=REFERENCE_COLOR)
    ax.text(60, separator + 0.2, "eval ", ha="right", va="top", fontsize=8, color=REFERENCE_COLOR)
    tick_labels = []
    for attack in attack_names:
        tick_labels.append(f"{attack} ({ATTACK_TYPES[attack]})")
    ax.set_yticks(positions)
    ax.set_yticklabels(tick_labels, fontsize=9)
    ax.set_xlim(0, 60)
    ax.invert_yaxis()
    ax.set_xlabel("EER nagrań [%] (im mniej, tym lepiej model wykrywa atak)")
    fig.legend(loc="lower center", ncol=4, frameon=False, fontsize=8)
    style_axes(ax, categorical_y=True)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def score_group_shares(scores: pd.Series) -> list[float]:
    """Procent nagrań w każdej z pięciu grup wyniku s (kolejność jak w SCORE_GROUPS)."""
    masks = [
        scores == 0,
        (scores > 0) & (scores < THRESHOLD),
        scores == THRESHOLD,
        (scores > THRESHOLD) & (scores < 1),
        scores == 1,
    ]
    shares = []
    for mask in masks:
        shares.append(100 * mask.mean())
    return shares


def plot_score_distribution(scores_dir: Path, out_path: Path) -> None:
    """Udział nagrań prawdziwych i fałszywych w grupach wyniku s: a) eval, b) In-the-Wild."""
    panels = [("a) ASVspoof 2019 LA, eval", "eval"), ("b) In-the-Wild", "itw")]
    positions = np.arange(len(SCORE_GROUPS))
    bar_width = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (title, condition) in zip(axes, panels):
        # styl przed podpisami osi x, bo style_axes ustawia format liczbowy, który nadpisałby nazwy grup
        style_axes(ax)
        recordings = load_scores(scores_dir, condition)
        for i, label in enumerate(["bonafide", "spoof"]):
            shares = score_group_shares(recordings.loc[recordings["label"] == label, "score"])
            # słupki obu klas obok siebie, z małą przerwą
            offsets = positions + (i - 0.5) * (bar_width + 0.02)
            ax.bar(offsets, shares, width=bar_width, color=LABEL_COLORS[label], label=LABEL_NAMES[label])
        # werdykt „deepfake” zapada od remisu w górę (s ≥ 0,5), więc granica leży przed grupą „dokładnie połowa”
        ax.axvline(1.5, color=REFERENCE_COLOR, linestyle="--", linewidth=1, label="próg s = 0,5")
        ax.text(1.45, 1.0, "← naturalne", transform=ax.get_xaxis_transform(), ha="right", va="bottom", fontsize=8,
                color=REFERENCE_COLOR)
        ax.text(1.55, 1.0, "deepfake →", transform=ax.get_xaxis_transform(), ha="left", va="bottom", fontsize=8,
                color=REFERENCE_COLOR)
        ax.set_xticks(positions)
        ax.set_xticklabels(SCORE_GROUPS, fontsize=8)
        ax.set_xlabel("okna nagrania uznane za fałszywe", fontsize=9)
        ax.set_title(title, loc="left", fontsize=10, pad=16)
    axes[0].set_ylabel("nagrania danej klasy [%]", fontsize=9)
    # legenda pod wykresami, żeby nie zasłaniała słupków ani linii progu
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    scores_dir = Path(config["output"]["final_scores"])
    out_dir = Path(config["output"]["evaluation"])

    plot_det_conditions(scores_dir, ["dev", "eval"], out_dir / "det_asvspoof.png")
    plot_attack_eer(pd.read_csv(out_dir / "eer_ataki.csv", index_col="atak"), out_dir / "eer_ataki.png")
    plot_det_conditions(scores_dir, ["eval", "itw"], out_dir / "det_itw.png")
    plot_det_conditions(scores_dir, ["eval", "eval_alaw", "eval_gsm", "eval_opus"], out_dir / "det_kodeki.png")
    plot_score_distribution(scores_dir, out_dir / "rozklad_wyniku.png")
    print(f"Zapisano 5 rysunków w {out_dir}")


if __name__ == "__main__":
    main()
