"""Detektory podróbek mowy o wspólnym interfejsie: nagranie na wejściu, wyniki okien i całego nagrania na wyjściu."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import window_bounds, window_rows
from src.silence import speech_bounds
from src.window_features import FEATURE_NAMES


class Detector:
    """Wspólny interfejs detektorów; każdy model w aplikacji to klasa pochodna z własną metodą analyze."""

    id = ""
    name = ""
    description = ""

    def analyze(self, signal: np.ndarray, sample_rate: int) -> dict:
        """Ocenia nagranie mono; zwraca okna z czasem i statusem oraz wynik całego nagrania."""
        raise NotImplementedError


class SvmDetector(Detector):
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
        speech_start, speech_end = speech_bounds(signal, sample_rate, **self.silence_config)
        bounds, is_short = window_bounds(signal, sample_rate, self.window_config["window_s"], trim=True,
                                         whole_if_short=True, silence=self.silence_config)
        rows = window_rows(signal, sample_rate, bounds,
                           self.window_config["f0_min_hz"], self.window_config["f0_max_hz"])

        # SVM ocenia tylko okna z mową dźwięczną (status ok), tak jak przy uczeniu
        voiced_rows = [row for row in rows if row["status"] == "ok"]
        scores = []
        if voiced_rows:
            scores = self.model.decision_function(pd.DataFrame(voiced_rows)[FEATURE_NAMES])

        windows = []
        fake_windows = 0
        voiced_index = 0
        for row in rows:
            if row["status"] == "ok":
                # wynik dodatni oznacza okno fałszywe
                is_fake = scores[voiced_index] > 0
                voiced_index += 1
                if is_fake:
                    status = "fake"
                    fake_windows += 1
                else:
                    status = "real"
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
        else:
            score = fake_windows / voiced_windows
            source = "krotkie" if is_short else "okna"

        return {
            "windows": windows,
            "speech_start_s": round(speech_start / sample_rate, 3),
            "speech_end_s": round(speech_end / sample_rate, 3),
            "fake_windows": fake_windows,
            "voiced_windows": voiced_windows,
            "score": score,
            "source": source,
        }


def svm_model_path(app_config: dict) -> Path:
    """Ścieżka pliku modelu SVM z configs/app.yaml; brak pliku kończy się czytelnym komunikatem."""
    path = Path(app_config["models"]["svm"]["path"])
    if not path.exists():
        raise FileNotFoundError(
            f"Brak pliku modelu {path}. Model jest dostarczany osobno: "
            f"skopiuj go w to miejsce albo zmień ścieżkę w configs/app.yaml."
        )
    return path


def load_detectors(app_config: dict, data_config: dict) -> dict[str, Detector]:
    """Wczytuje modele wymienione w configs/app.yaml; zwraca słownik id -> detektor."""
    model = joblib.load(svm_model_path(app_config))
    svm = SvmDetector(model, data_config["window_features"], data_config["silence"])
    return {svm.id: svm}
