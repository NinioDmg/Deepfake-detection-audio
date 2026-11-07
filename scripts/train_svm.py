"""Uczy końcowy SVM (parametry svm.final z konfiguracji) na wszystkich oknach train i zapisuje go do pliku.

Z opcją --trim uczy go na oknach z nagrań z przyciętą ciszą (eksperyment z podrozdziału 6.5).
Z opcją --augment (razem z --trim) dokłada kopie nagrań uczących po losowo wybranym kodeku (6.3).
Uruchomienie: python -m scripts.train_svm [--trim [--augment]]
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
    parser.add_argument("--trim", action="store_true", help="uczenie na nagraniach z przyciętą ciszą")
    parser.add_argument("--augment", action="store_true", help="dodatkowo kopie po kanale telefonicznym")
    args = parser.parse_args()
    if args.augment and not args.trim:
        parser.error("--augment działa tylko z --trim (model końcowy uczy się na nagraniach z przyciętą ciszą)")

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    out_dir = Path(config["output"]["svm"])
    out_dir.mkdir(parents=True, exist_ok=True)
    final = config["svm"]["final"]

    windows = pd.read_csv(config["output"]["window_features_trim" if args.trim else "window_features"])
    if args.augment:
        # każde nagranie uczące w wersji czystej i w jednej wersji po kanale (kodek losowany w ekstrakcji)
        channel = pd.read_csv(Path(config["output"]["window_features_channel"]) / "la2019_random_trim_windows.csv")
        print("Okna po kanale według kodeka:", channel.loc[channel["status"] == "ok", "codec"].value_counts().to_dict())
        windows = pd.concat([windows, channel], ignore_index=True)
    train = windows[(windows["split"] == "train") & (windows["status"] == "ok")]
    print(f"Okna train: {len(train)} (prawdziwe: {(train['label'] == 'bonafide').sum()})")

    model = build_model(final["C"], final["gamma"], config["svm"]["cache_mb"])
    start = time.time()
    model.fit(train[FEATURE_NAMES], train["label"] == "spoof")
    print(f"C = {final['C']}, gamma = {final['gamma']}: uczenie {time.time() - start:.0f} s, "
          f"wektory nośne: {model['svm'].n_support_.sum()}")

    # zapisany jest cały Pipeline, więc razem z SVM zapisuje się standaryzacja z train
    if args.augment:
        out_path = out_dir / "svm_trim_kanal.joblib"
    elif args.trim:
        out_path = out_dir / "svm_trim.joblib"
    else:
        out_path = out_dir / "svm_final.joblib"
    joblib.dump(model, out_path)
    print(f"Zapisano {out_path}")


if __name__ == "__main__":
    main()
