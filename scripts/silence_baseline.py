"""Czy sama cisza zdradza podróbkę? EER klasyfikatorów, które widzą wyłącznie długość ciszy.

Uruchomienie: python -m scripts.silence_baseline (po scripts.build_metadata)
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression

from src.asvspoof import SPLITS
from src.metrics import compute_eer
from src.plots import LABEL_COLORS, NEUTRAL_COLOR, REFERENCE_COLOR, style_axes

# nazwa wariantu -> cechy, które widzi klasyfikator
VARIANTS = {
    "cisza na początku": ["leading_silence_s"],
    "cisza na końcu": ["trailing_silence_s"],
    "cisza na początku i na końcu": ["leading_silence_s", "trailing_silence_s"],
}


def eer_percent(part: pd.DataFrame, scores: pd.Series) -> float:
    """EER w procentach dla wyników nagrań z danej tabeli."""
    is_bonafide = part["label"] == "bonafide"
    eer, _ = compute_eer(scores[is_bonafide].to_numpy(), scores[~is_bonafide].to_numpy())
    return round(eer * 100, 2)


def eer_per_attack(part: pd.DataFrame, scores: pd.Series) -> dict[str, float]:
    """EER osobno dla każdego ataku: nagrania prawdziwe kontra nagrania danego ataku."""
    bonafide = part["label"] == "bonafide"
    result = {}
    for attack in sorted(part.loc[~bonafide, "attack"].unique()):
        chosen = bonafide | (part["attack"] == attack)
        result[attack] = eer_percent(part[chosen], scores[chosen])
    return result


def plot_attack_eer(attack_eer: pd.Series, out_path: Path) -> None:
    """Wykres EER klasyfikatora opartego na ciszy dla każdego ataku."""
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
    ax.set_xlabel("EER [%] (im mniej, tym bardziej cisza zdradza atak)")
    style_axes(ax, categorical_y=True)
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
    train = metadata[metadata["split"] == "train"]

    rows = []
    attack_eer = {}
    for name, features in VARIANTS.items():
        # class_weight="balanced": prawdziwych nagrań jest ok. 9 razy mniej, więc ważymy je mocniej
        model = LogisticRegression(class_weight="balanced")
        model.fit(train[features], train["label"] == "bonafide")

        row = {"wariant": name}
        for split in SPLITS:
            part = metadata[metadata["split"] == split]
            # wynik = prawdopodobieństwo, że nagranie jest prawdziwe
            scores = pd.Series(model.predict_proba(part[features])[:, 1], index=part.index)
            row[f"EER_{split}_%"] = eer_percent(part, scores)
            if name == "cisza na początku i na końcu" and split != "train":
                attack_eer.update(eer_per_attack(part, scores))
        rows.append(row)

    results = pd.DataFrame(rows)
    print("EER klasyfikatorów opartych tylko na ciszy (uczonych na train):")
    print(results.to_string(index=False))
    results.to_csv(out_dir / "cisza_eer.csv", index=False)

    attack_eer = pd.Series(attack_eer, name="EER_%")
    print("\nEER według ataku (cisza na początku i na końcu; A01-A06: dev, A07-A19: eval):")
    print(attack_eer.to_string())
    attack_eer.to_csv(out_dir / "cisza_eer_ataki.csv", index_label="atak")
    plot_attack_eer(attack_eer, out_dir / "cisza_eer_ataki.png")
    print(f"\nZapisano wyniki w {out_dir}/")


if __name__ == "__main__":
    main()
