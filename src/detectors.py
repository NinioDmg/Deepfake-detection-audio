"""Detektor podróbek mowy używany w aplikacji: nagranie na wejściu, wyniki okien i całego nagrania na wyjściu.

Kolejny model (np. wav2vec 2.0) byłby osobną klasą z metodą analyze, która zwraca wynik w tej samej postaci.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import window_bounds, window_rows
from src.silence import speech_bounds
from src.window_features import FEATURE_NAMES


class SvmDetector:
    """Model z podrozdziału 3.5: 11 cech w oknach 1 s, SVM z jądrem RBF i głosowanie okien."""

    id = "svm"
    name = "SVM na cechach akustycznych"
    description = "11 cech głosu i widma w oknach 1 s, uczony na ASVspoof 2019 LA z kanałem telefonicznym"

    def __init__(self, model, window_config: dict, silence_config: dict):
        self.model = model
        self.window_config = window_config
        self.silence_config = silence_config

    def analyze(self, signal: np.ndarray, sample_rate: int) -> dict:
        """Przycina ciszę, ocenia każde okno 1 s i liczy udział okien uznanych za fałszywe."""
        silence = self.silence_config
        speech_start, speech_end = speech_bounds(signal, sample_rate, silence["threshold_db"],
                                                 silence["frame_ms"], silence["hop_ms"])
        bounds, is_short = window_bounds(signal, sample_rate, silence, window_s=self.window_config["window_s"],
                                         trim=True, whole_if_short=True)
        rows = window_rows(signal, sample_rate, bounds,
                           self.window_config["f0_min_hz"], self.window_config["f0_max_hz"])

        # SVM ocenia tylko okna z mową dźwięczną (status ok), tak jak przy uczeniu
        voiced_rows = []
        for row in rows:
            if row["status"] == "ok":
                voiced_rows.append(row)
        scores = []
        if len(voiced_rows) > 0:
            scores = self.model.decision_function(pd.DataFrame(voiced_rows)[FEATURE_NAMES])

        windows = []
        fake_windows = 0
        voiced_index = 0
        for row in rows:
            if row["status"] == "ok":
                # wynik dodatni oznacza okno fałszywe
                if scores[voiced_index] > 0:
                    status = "fake"
                    fake_windows += 1
                else:
                    status = "real"
                voiced_index += 1
            elif row["status"] == "no_f0":
                status = "no_voice"
            else:
                status = "error"
            windows.append({"start_s": round(row["start_s"], 3), "end_s": round(row["end_s"], 3), "status": status})

        # wynik nagrania to udział okien fałszywych; bez mowy dźwięcznej nagrania nie da się ocenić
        voiced_windows = len(voiced_rows)
        if voiced_windows == 0:
            score = None
            source = "brak"
        elif is_short:
            score = fake_windows / voiced_windows
            source = "krotkie"
        else:
            score = fake_windows / voiced_windows
            source = "okna"

        return {
            "windows": windows,
            "speech_start_s": round(speech_start / sample_rate, 3),
            "speech_end_s": round(speech_end / sample_rate, 3),
            "fake_windows": fake_windows,
            "voiced_windows": voiced_windows,
            "score": score,
            "source": source,
        }


def load_svm_detector(app_config: dict, data_config: dict) -> SvmDetector:
    """Wczytuje model SVM z pliku podanego w configs/app.yaml."""
    model_path = Path(app_config["models"]["svm"]["path"])
    if not model_path.exists():
        raise FileNotFoundError(
            f"Brak pliku modelu {model_path}. Model jest dostarczany osobno: "
            f"skopiuj go w to miejsce albo zmień ścieżkę w configs/app.yaml."
        )
    model = joblib.load(model_path)
    return SvmDetector(model, data_config["window_features"], data_config["silence"])
