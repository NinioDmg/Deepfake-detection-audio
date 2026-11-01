import numpy as np
import pytest

from src.window_features import FEATURE_NAMES, extract_window_features, split_into_windows

SAMPLE_RATE = 16000


def voiced(f0: float = 150, seconds: float = 1.0) -> np.ndarray:
    """Sygnał okresowy z 10 harmonicznymi, przypominający samogłoskę."""
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    signal = np.zeros_like(t)
    for k in range(1, 11):
        signal += np.sin(2 * np.pi * f0 * k * t) / k
    return (0.3 * signal).astype("float32")


def test_split_skips_shorter_last_window() -> None:
    windows = split_into_windows(np.zeros(int(2.5 * SAMPLE_RATE)), SAMPLE_RATE)

    assert len(windows) == 2
    assert all(len(window) == SAMPLE_RATE for window in windows)


def test_split_recording_shorter_than_window() -> None:
    assert split_into_windows(np.zeros(int(0.9 * SAMPLE_RATE)), SAMPLE_RATE) == []


def test_features_of_voiced_window() -> None:
    features = extract_window_features(voiced(f0=150), SAMPLE_RATE)

    assert list(features) == FEATURE_NAMES
    assert features["f0_mean"] == pytest.approx(150, abs=1)
    assert features["hnr"] > 20


def test_noise_has_no_f0() -> None:
    rng = np.random.default_rng(0)
    noise = (0.01 * rng.standard_normal(SAMPLE_RATE)).astype("float32")

    features = extract_window_features(noise, SAMPLE_RATE)

    assert features["f0_mean"] == 0.0
    assert features["jitter"] == 0.0


def test_features_do_not_depend_on_level() -> None:
    window = voiced()

    loud = extract_window_features(window, SAMPLE_RATE)
    quiet = extract_window_features(window / 10, SAMPLE_RATE)

    for name in FEATURE_NAMES:
        assert quiet[name] == pytest.approx(loud[name], rel=1e-3, abs=1e-6), name
