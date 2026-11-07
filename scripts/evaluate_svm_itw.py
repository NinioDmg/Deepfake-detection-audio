"""Ocena końcowego SVM na zbiorze In-the-Wild: EER okien i nagrań oraz metryki przy progu 50%.

Model jest uczony wyłącznie na ASVspoof 2019 LA i nie jest douczany.
Wymaga scripts.extract_window_features --dataset itw (także z opcją --short) i scripts.train_svm.
Uruchomienie: python -m scripts.evaluate_svm_itw
"""

import argparse
import time
from pathlib import Path

import joblib
import pandas as pd
import yaml

from scripts.evaluate_svm import confusion, score_windows, summarize
from src.in_the_wild import load_metadata
from src.svm_model import combine_recording_scores, recording_scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    svm_dir = Path(config["output"]["svm"])
    out_dir = Path(config["output"]["model"])

    model = joblib.load(svm_dir / "svm_final.joblib")
    metadata = load_metadata(Path(config["in_the_wild"]["root"]))
    windows = pd.read_csv(config["output"]["window_features_itw"])
    short = pd.read_csv(config["output"]["window_features_itw_short"])

    start = time.time()
    windows_scored = score_windows(model, windows)
    short_scored = score_windows(model, short)
    print(f"Ocena {len(windows_scored)} okien i {len(short_scored)} krótkich nagrań, {time.time() - start:.0f} s")

    # głosowanie: okno z wynikiem > 0 jest fałszywe
    window_votes = recording_scores(windows_scored["file"], windows_scored["score"] > 0)
    short_votes = recording_scores(short_scored["file"], short_scored["score"] > 0)
    recordings = combine_recording_scores(metadata["file"], window_votes, short_votes)
    recordings = recordings.join(metadata.set_index("file")[["speaker", "label"]])

    summary = pd.DataFrame([summarize("itw", recordings, windows_scored)])
    confusions = pd.DataFrame([confusion("itw", recordings)])

    windows_scored.to_csv(svm_dir / "wyniki_okien_itw.csv", index=False)
    recordings.to_csv(svm_dir / "wyniki_nagran_itw.csv")
    summary.to_csv(out_dir / "svm_wyniki_itw.csv", index=False)
    confusions.to_csv(out_dir / "svm_macierz_pomylek_itw.csv", index=False)

    print("\nWyniki (EER, accuracy w %):")
    print(summary.to_string(index=False))
    print("\nMacierz pomyłek nagrań (próg 50%):")
    print(confusions.to_string(index=False))

    # porównanie z oceną na ASVspoof eval i z regułą ciszy z podrozdziału 4.4
    asvspoof = pd.read_csv(out_dir / "svm_wyniki.csv").set_index("podzbior")
    silence = pd.read_csv(Path(config["output"]["dataset_analysis"]) / "itw_cisza_eer.csv").set_index("wariant")
    print("\nEER nagrań [%]:")
    print(f"  SVM, ASVspoof 2019 LA eval:     {asvspoof.loc['eval', 'eer_nagrania']}")
    print(f"  SVM, In-the-Wild:               {summary.loc[0, 'eer_nagrania']}")
    print(f"  reguła ciszy, In-the-Wild:      {silence.loc['cisza na początku', 'EER_In-the-Wild_%']}")
    print(f"\nZapisano wyniki w {out_dir} i {svm_dir}")


if __name__ == "__main__":
    main()
