"""Wynik analizy dla użytkownika: przedział słowny, werdykt, parametry sygnału i ostrzeżenia.

Ten sam wynik budują backend aplikacji i skrypt analizy z terminala.
"""

import numpy as np

from src.detectors import Detector
from src.signal_info import estimate_bandwidth, peak_dbfs, waveform_envelope

NOTE = (
    "Wynik jest wskazówką, a nie dowodem. Model uczono na nagraniach studyjnych w języku angielskim "
    "(ASVspoof 2019 LA). Na nagraniach z internetu i z telefonu częściej uznaje prawdziwą mowę za syntetyczną."
)


def score_band(score: float | None, bands: list[float]) -> str | None:
    """Przedział słowny udziału okien uznanych za fałszywe: niski, średni albo wysoki."""
    if score is None:
        return None
    low, high = bands
    if score < low:
        return "niski"
    if score < high:
        return "średni"
    return "wysoki"


def decision(score: float | None, threshold: float) -> str | None:
    """Decyzja według reguły modelu: co najmniej połowa okien fałszywych oznacza podróbkę (remis = podróbka)."""
    if score is None:
        return None
    if score >= threshold:
        return "fake"
    return "real"


def verdict(score: float | None, threshold: float) -> str:
    """Werdykt słowny odpowiadający decyzji modelu."""
    texts = {"fake": "Prawdopodobnie deepfake", "real": "Prawdopodobnie nagranie naturalne", None: "Nie można ocenić"}
    return texts[decision(score, threshold)]


def polish_number(value: float, digits: int = 1) -> str:
    """Liczba z przecinkiem dziesiętnym, np. 3,6."""
    return f"{value:.{digits}f}".replace(".", ",")


def collect_warnings(
    original_rate: int | None, bandwidth_hz: float | None, voiced_windows: int, config: dict
) -> list[str]:
    """Ostrzeżenia o sytuacjach, w których wynik jest mniej wiarygodny."""
    warnings = []
    if bandwidth_hz is not None and bandwidth_hz < config["signal"]["narrowband_hz"]:
        warnings.append(
            f"Nagranie ma wąskie pasmo (ok. {polish_number(bandwidth_hz / 1000)} kHz), typowe dla rozmowy "
            "telefonicznej. Na takich nagraniach model częściej uznaje prawdziwą mowę za syntetyczną."
        )
    elif original_rate is not None and original_rate <= 8000:
        warnings.append(
            f"Nagranie ma częstotliwość próbkowania {original_rate} Hz (jakość telefoniczna). "
            "Na takich nagraniach model częściej uznaje prawdziwą mowę za syntetyczną."
        )

    min_windows = config["result"]["min_voiced_windows"]
    if voiced_windows == 0:
        warnings.append("W nagraniu nie wykryto mowy dźwięcznej, więc model nie może go ocenić.")
    elif voiced_windows < min_windows:
        warnings.append(
            f"W nagraniu jest mało mowy do oceny: {voiced_windows} z zalecanych co najmniej {min_windows} "
            "fragmentów po 1 s. Wynik jest mniej pewny."
        )
    return warnings


def build_report(
    detector: Detector, result: dict, info: dict, signal: np.ndarray, sample_rate: int, config: dict
) -> dict:
    """Składa pełny wynik analizy w postaci wysyłanej do przeglądarki."""
    speech_start = int(result["speech_start_s"] * sample_rate)
    speech_end = int(result["speech_end_s"] * sample_rate)
    bandwidth = estimate_bandwidth(signal, sample_rate, speech_start, speech_end, config["signal"]["bandwidth_drop_db"])
    peak = peak_dbfs(signal)
    score = result["score"]

    return {
        "model": {"id": detector.id, "name": detector.name},
        "recording": {
            "format": info["format"],
            "codec": info["codec"],
            "sample_rate": info["sample_rate"],
            "channels": info["channels"],
            # długość z próbek po dekodowaniu, bo nagrania z przeglądarki często nie mają jej w nagłówku
            "duration_s": round(len(signal) / sample_rate, 3),
            "speech_start_s": result["speech_start_s"],
            "speech_end_s": result["speech_end_s"],
            "bandwidth_hz": None if bandwidth is None else round(bandwidth),
            # + 0.0 zamienia „ujemne zero” po zaokrągleniu (np. -0.00001 -> -0.0) na zwykłe 0.0
            "peak_dbfs": None if peak is None else round(peak, 1) + 0.0,
        },
        "windows": result["windows"],
        "summary": {
            "score": None if score is None else round(score, 3),
            "fake_windows": result["fake_windows"],
            "voiced_windows": result["voiced_windows"],
            "source": result["source"],
            "band": score_band(score, config["result"]["bands"]),
            "decision": decision(score, config["result"]["verdict_threshold"]),
            "verdict": verdict(score, config["result"]["verdict_threshold"]),
        },
        "warnings": collect_warnings(info["sample_rate"], bandwidth, result["voiced_windows"], config),
        "note": NOTE,
        "waveform": waveform_envelope(signal, config["signal"]["waveform_points"]),
    }
