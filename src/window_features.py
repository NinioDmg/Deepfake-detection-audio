"""Podział nagrania na okna 1 s i 11 cech akustycznych okna (model z podrozdziału 3.5).

Parametry Praat i librosa przeniesiono bez zmian z kodu udostępnionego przez
J. Warzycha i M. Łuczyńskiego, żeby cechy były zgodne z ich modelem.
"""

import librosa
import numpy as np
import parselmouth
from parselmouth.praat import call

FEATURE_NAMES = [
    "f0_mean",
    "f0_std",
    "f0_range",
    "jitter",
    "shimmer",
    "hnr",
    "centroid",
    "rolloff",
    "bandwidth",
    "flatness",
    "zcr",
]


def split_into_windows(signal: np.ndarray, sample_rate: int, window_s: float = 1.0) -> list[np.ndarray]:
    """Dzieli nagranie na okna bez zachodzenia; krótsze ostatnie okno jest pomijane."""
    window_length = int(sample_rate * window_s)
    windows = []
    for start in range(0, len(signal) - window_length + 1, window_length):
        windows.append(signal[start : start + window_length])
    return windows


def extract_window_features(
    window: np.ndarray,
    sample_rate: int,
    f0_min_hz: float = 75,
    f0_max_hz: float = 500,
) -> dict[str, float]:
    """Zwraca 11 cech okna; wartość, której nie da się wyznaczyć (np. F0 w ciszy), jest równa 0."""
    sound = parselmouth.Sound(window, sampling_frequency=sample_rate)

    # F0 metodą autokorelacji; Praat liczy statystyki tylko z ramek dźwięcznych
    pitch = call(sound, "To Pitch", 0.0, f0_min_hz, f0_max_hz)
    f0_mean = call(pitch, "Get mean", 0, 0, "Hertz")
    f0_std = call(pitch, "Get standard deviation", 0, 0, "Hertz")
    f0_min = call(pitch, "Get minimum", 0, 0, "Hertz", "Parabolic")
    f0_max = call(pitch, "Get maximum", 0, 0, "Hertz", "Parabolic")

    # Jitter i shimmer z kolejnych okresów drgań fałdów głosowych, w procentach
    periods = call((sound, pitch), "To PointProcess (cc)")
    jitter = call(periods, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3) * 100
    shimmer = call((sound, periods), "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6) * 100

    harmonicity = call(sound, "To Harmonicity (cc)", 0.01, f0_min_hz, 0.1, 1.0)
    hnr = call(harmonicity, "Get mean", 0, 0)

    # Cechy widmowe uśrednione po wszystkich ramkach okna, także tych z ciszą
    magnitude = np.abs(librosa.stft(window))
    values = {
        "f0_mean": f0_mean,
        "f0_std": f0_std,
        "f0_range": f0_max - f0_min,
        "jitter": jitter,
        "shimmer": shimmer,
        "hnr": hnr,
        "centroid": np.mean(librosa.feature.spectral_centroid(S=magnitude, sr=sample_rate)),
        "rolloff": np.mean(librosa.feature.spectral_rolloff(S=magnitude, sr=sample_rate)),
        "bandwidth": np.mean(librosa.feature.spectral_bandwidth(S=magnitude, sr=sample_rate)),
        "flatness": np.mean(librosa.feature.spectral_flatness(S=magnitude)),
        "zcr": np.mean(librosa.feature.zero_crossing_rate(window)),
    }

    # Praat zwraca NaN, gdy w oknie nie ma ramek dźwięcznych
    features = {}
    for name in FEATURE_NAMES:
        if np.isnan(values[name]):
            features[name] = 0.0
        else:
            features[name] = float(values[name])
    return features
