"""Uczy końcowy SVM (parametry svm.final z konfiguracji) na wszystkich oknach train i zapisuje go do pliku.

Uruchomienie: python -m scripts.train_svm
"""

import argparse
import time
from pathlib import Path

import joblib
import pandas as pd
import yaml

from src.svm_model import build_model
from src.window_features import FEATURE_NAMES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    out_dir = Path(config["output"]["svm"])
    out_dir.mkdir(parents=True, exist_ok=True)
    final = config["svm"]["final"]

    windows = pd.read_csv(config["output"]["window_features"])
    train = windows[(windows["split"] == "train") & (windows["status"] == "ok")]
    print(f"Okna train: {len(train)} (prawdziwe: {(train['label'] == 'bonafide').sum()})")

    model = build_model(final["C"], final["gamma"], config["svm"]["cache_mb"])
    start = time.time()
    model.fit(train[FEATURE_NAMES], train["label"] == "spoof")
    print(f"C = {final['C']}, gamma = {final['gamma']}: uczenie {time.time() - start:.0f} s, "
          f"wektory nośne: {model['svm'].n_support_.sum()}")

    # zapisany jest cały Pipeline, więc razem z SVM zapisuje się standaryzacja z train
    out_path = out_dir / "svm_final.joblib"
    joblib.dump(model, out_path)
    print(f"Zapisano {out_path}")


if __name__ == "__main__":
    main()
