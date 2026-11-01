"""Strojenie C i gamma SVM: uczenie na oknach train, EER na oknach train i dev oraz na nagraniach dev.

Używa tylko okien ze statusem ok (jak model kolegi). EER nagrań liczony jest dla nagrań,
które mają co najmniej jedno takie okno.
Uruchomienie: python -m scripts.tune_svm
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from tqdm import tqdm

from src.metrics import compute_eer
from src.plots import decimal_comma
from src.svm_model import build_model, recording_scores
from src.window_features import FEATURE_NAMES

# skala jednej barwy od jasnej (niski EER) do ciemnej (wysoki EER)
EER_CMAP = LinearSegmentedColormap.from_list("eer", ["#cde2fb", "#6da7ec", "#2a78d6", "#184f95", "#0d366b"])


def eer_percent(fake_scores: np.ndarray, is_fake: np.ndarray) -> float:
    """EER w procentach; wynik modelu rośnie dla podróbek, a compute_eer oczekuje odwrotnie, stąd minus."""
    fake_scores = np.asarray(fake_scores, dtype=float)
    is_fake = np.asarray(is_fake, dtype=bool)
    eer, _ = compute_eer(-fake_scores[~is_fake], -fake_scores[is_fake])
    return round(100 * eer, 2)


def evaluate_point(task: dict) -> dict:
    """Uczy model dla jednej pary (C, gamma) i liczy EER na train i dev."""
    train, dev = task["train"], task["dev"]
    model = build_model(task["C"], task["gamma"], task["cache_mb"])

    start = time.time()
    model.fit(train[FEATURE_NAMES], train["is_fake"])
    fit_seconds = time.time() - start

    train_scores = model.decision_function(train[FEATURE_NAMES])
    dev_scores = model.decision_function(dev[FEATURE_NAMES])

    # głosowanie: okno z wynikiem > 0 jest fałszywe, a wynik nagrania to udział takich okien
    votes = recording_scores(dev["file"], dev_scores > 0)
    labels = dev.groupby("file")["is_fake"].first()

    return {
        "C": task["C"],
        "gamma": task["gamma"],
        "wektory_nosne": int(model["svm"].n_support_.sum()),
        "czas_uczenia_s": round(fit_seconds),
        "eer_okna_train": eer_percent(train_scores, train["is_fake"]),
        "eer_okna_dev": eer_percent(dev_scores, dev["is_fake"]),
        "eer_nagrania_dev": eer_percent(votes.to_numpy(), labels.loc[votes.index].to_numpy()),
    }


def plot_grid(results: pd.DataFrame, out_path: Path) -> None:
    """Mapy ciepła EER okien na train i dev w zależności od C i gamma; ramka oznacza najlepszy punkt na dev."""
    C_values = sorted(results["C"].unique())
    gamma_values = sorted(results["gamma"].unique())
    best = results.loc[results["eer_okna_dev"].idxmin()]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    panels = [("eer_okna_train", "podzbiór uczący (train)"), ("eer_okna_dev", "podzbiór walidacyjny (dev)")]
    for ax, (column, title) in zip(axes, panels):
        grid = results.pivot(index="C", columns="gamma", values=column).loc[C_values, gamma_values]
        mesh = ax.pcolormesh(grid.to_numpy(), cmap=EER_CMAP, edgecolors="white", linewidth=2)
        # ciemny tekst na jasnych komórkach, biały na ciemnych
        low, high = grid.to_numpy().min(), grid.to_numpy().max()
        for row in range(len(C_values)):
            for col in range(len(gamma_values)):
                value = grid.iloc[row, col]
                dark_cell = (value - low) / (high - low + 1e-9) > 0.55
                ax.text(col + 0.5, row + 0.5, decimal_comma(value, 2), ha="center", va="center",
                        fontsize=8, color="white" if dark_cell else "#1f1f1d")
        if column == "eer_okna_dev":
            row, col = C_values.index(best["C"]), gamma_values.index(best["gamma"])
            ax.add_patch(Rectangle((col + 0.04, row + 0.04), 0.92, 0.92, fill=False, edgecolor="#1f1f1d", linewidth=1.5))
        ax.set_xticks(np.arange(len(gamma_values)) + 0.5, [f"{g:g}".replace(".", ",") for g in gamma_values])
        ax.set_yticks(np.arange(len(C_values)) + 0.5, [f"{c:g}".replace(".", ",") for c in C_values])
        ax.set_xlabel("gamma")
        ax.set_ylabel("C")
        ax.set_title(title, fontsize=10)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        colorbar = fig.colorbar(mesh, ax=ax, fraction=0.05, pad=0.03)
        colorbar.set_label("EER okien [%]")
        colorbar.outline.set_visible(False)
        colorbar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")))
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--workers", type=int, default=6, help="liczba modeli uczonych równocześnie")
    parser.add_argument("--sample", type=int, help="użyj tylko tylu okien z train i z dev (do testów)")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    out_dir = Path(config["output"]["model"])
    out_dir.mkdir(parents=True, exist_ok=True)

    windows = pd.read_csv(config["output"]["window_features"])
    windows = windows[windows["status"] == "ok"]
    windows["is_fake"] = windows["label"] == "spoof"
    columns = ["file", "is_fake"] + FEATURE_NAMES
    train = windows.loc[windows["split"] == "train", columns]
    dev = windows.loc[windows["split"] == "dev", columns]
    if args.sample:
        train = train.sample(n=args.sample, random_state=0)
        dev = dev.sample(n=args.sample, random_state=0)
    print(f"Okna train: {len(train)}, okna dev: {len(dev)}, nagrania dev: {dev['file'].nunique()}")

    tasks = []
    for C in config["svm"]["C"]:
        for gamma in config["svm"]["gamma"]:
            tasks.append({"C": C, "gamma": gamma, "cache_mb": config["svm"]["cache_mb"], "train": train, "dev": dev})

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for row in tqdm(executor.map(evaluate_point, tasks), total=len(tasks), desc="Siatka C x gamma"):
            rows.append(row)

    results = pd.DataFrame(rows)
    suffix = f"_proba_{args.sample}" if args.sample else ""
    results.to_csv(out_dir / f"svm_siatka{suffix}.csv", index=False)
    plot_grid(results, out_dir / f"svm_siatka{suffix}.png")

    print("\nWyniki (EER w %):")
    print(results.to_string(index=False))
    best = results.loc[results["eer_okna_dev"].idxmin()]
    print(f"\nNajlepszy punkt na dev (EER okien): C = {best['C']:g}, gamma = {best['gamma']:g}, "
          f"EER okien dev {best['eer_okna_dev']}%, EER nagrań dev {best['eer_nagrania_dev']}%")
    print(f"Zapisano {out_dir / f'svm_siatka{suffix}.csv'} i .png")


if __name__ == "__main__":
    main()
