"""Wynik analizy dla użytkownika: przedział słowny, werdykt, parametry sygnału i ostrzeżenia.

Ten sam wynik budują backend aplikacji i skrypt analizy z terminala.
"""

import numpy as np

from src.signal_info import estimate_bandwidth, peak_dbfs, waveform_envelope

NOTE = (
    "Wynik jest wskazówką, a nie dowodem. Model uczono na nagraniach studyjnych w języku angielskim "
    "(ASVspoof 2019 LA). Na nagraniach z internetu i z telefonu częściej uznaje prawdziwą mowę za syntetyczną."
)


def score_band(score, bands: list):
    """Przedział słowny udziału okien uznanych za fałszywe: niski, średni, wysoki albo None bez wyniku."""
    if score is None:
        return None
    low, high = bands
    if score < low:
        return "niski"
    if score < high:
        return "średni"
    return "wysoki"


def decision(score, threshold: float):
    """Decyzja według reguły modelu: co najmniej połowa okien fałszywych oznacza podróbkę (remis = podróbka)."""
    if score is None:
        return None
    if score >= threshold:
        return "fake"
    return "real"


def verdict(score, threshold: float) -> str:
    """Werdykt słowny odpowiadający decyzji modelu."""
    result = decision(score, threshold)
    if result == "fake":
        return "Prawdopodobnie deepfake"
    if result == "real":
        return "Prawdopodobnie nagranie naturalne"
    return "Nie można ocenić"


def collect_warnings(original_rate, bandwidth_hz, voiced_windows: int, config: dict) -> list:
    """Ostrzeżenia o sytuacjach, w których wynik jest mniej wiarygodny."""
    warnings = []
    if bandwidth_hz is not None and bandwidth_hz < config["signal"]["narrowband_hz"]:
        # przecinek dziesiętny, np. 3,8 kHz
        khz = f"{bandwidth_hz / 1000:.1f}".replace(".", ",")
        warnings.append(
            f"Nagranie ma wąskie pasmo (ok. {khz} kHz), typowe dla rozmowy telefonicznej. "
            "Na takich nagraniach model częściej uznaje prawdziwą mowę za syntetyczną."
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


def build_report(detector, result: dict, info: dict, signal: np.ndarray, sample_rate: int, config: dict) -> dict:
    """Składa pełny wynik analizy w postaci wysyłanej do przeglądarki."""
    speech_start = int(result["speech_start_s"] * sample_rate)
    speech_end = int(result["speech_end_s"] * sample_rate)
    bandwidth = estimate_bandwidth(signal[speech_start:speech_end], sample_rate, config["signal"]["bandwidth_drop_db"])
    peak = peak_dbfs(signal)
    score = result["score"]

    # zaokrąglenia do wyświetlenia; brak wartości zostaje jako None
    rounded_bandwidth = None
    if bandwidth is not None:
        rounded_bandwidth = round(bandwidth)
    rounded_peak = None
    if peak is not None:
        # + 0.0 zamienia „ujemne zero” po zaokrągleniu (np. -0.00001 -> -0.0) na zwykłe 0.0
        rounded_peak = round(peak, 1) + 0.0
    rounded_score = None
    if score is not None:
        rounded_score = round(score, 3)

    threshold = config["result"]["verdict_threshold"]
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
            "bandwidth_hz": rounded_bandwidth,
            "peak_dbfs": rounded_peak,
        },
        "windows": result["windows"],
        "summary": {
            "score": rounded_score,
            "fake_windows": result["fake_windows"],
            "voiced_windows": result["voiced_windows"],
            "source": result["source"],
            "band": score_band(score, config["result"]["bands"]),
            "decision": decision(score, threshold),
            "verdict": verdict(score, threshold),
        },
        "warnings": collect_warnings(info["sample_rate"], bandwidth, result["voiced_windows"], config),
        "note": NOTE,
        "waveform": waveform_envelope(signal, config["signal"]["waveform_points"]),
    }
