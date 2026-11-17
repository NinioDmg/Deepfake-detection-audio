import numpy as np
import pytest

from src.detectors import SvmDetector, load_svm_detector

SAMPLE_RATE = 16000
WINDOW_CONFIG = {"window_s": 1.0, "f0_min_hz": 75, "f0_max_hz": 500}
SILENCE_CONFIG = {"threshold_db": 40, "frame_ms": 25, "hop_ms": 10}


class ConstantModel:
    """Atrapa modelu: każde okno dostaje ten sam wynik funkcji decyzyjnej (dodatni = fałszywe)."""

    def __init__(self, value: float):
        self.value = value

    def decision_function(self, features):
        return np.full(len(features), self.value)


def detector(value: float) -> SvmDetector:
    return SvmDetector(ConstantModel(value), WINDOW_CONFIG, SILENCE_CONFIG)


def voiced(seconds: float, f0: float = 150) -> np.ndarray:
    """Sygnał okresowy z 10 harmonicznymi, przypominający samogłoskę."""
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    signal = np.zeros_like(t)
    for k in range(1, 11):
        signal += np.sin(2 * np.pi * f0 * k * t) / k
    return (0.3 * signal).astype("float32")


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(SAMPLE_RATE * seconds), dtype="float32")


def test_all_windows_fake() -> None:
    signal = np.concatenate([silence(0.5), voiced(3.2), silence(0.5)])

    result = detector(1.0).analyze(signal, SAMPLE_RATE)

    assert [window["status"] for window in result["windows"]] == ["fake", "fake", "fake"]
    assert result["score"] == 1.0
    assert result["fake_windows"] == 3
    assert result["voiced_windows"] == 3
    assert result["source"] == "okna"
    # czasy liczone od początku oryginalnego nagrania, z dokładnością do ramki (25 ms)
    assert result["windows"][0]["start_s"] == pytest.approx(0.5, abs=0.03)
    assert result["speech_end_s"] == pytest.approx(3.7, abs=0.03)


def test_all_windows_real() -> None:
    result = detector(-1.0).analyze(voiced(2.0), SAMPLE_RATE)

    assert [window["status"] for window in result["windows"]] == ["real", "real"]
    assert result["score"] == 0.0


def test_short_speech_is_one_window() -> None:
    signal = np.concatenate([silence(0.5), voiced(0.6), silence(0.5)])

    result = detector(1.0).analyze(signal, SAMPLE_RATE)

    assert len(result["windows"]) == 1
    assert result["source"] == "krotkie"
    assert result["score"] == 1.0


def test_window_without_voice_is_not_counted() -> None:
    rng = np.random.default_rng(0)
    noise = (0.01 * rng.standard_normal(SAMPLE_RATE)).astype("float32")
    signal = np.concatenate([voiced(1.0), noise])

    result = detector(1.0).analyze(signal, SAMPLE_RATE)

    assert [window["status"] for window in result["windows"]] == ["fake", "no_voice"]
    assert result["voiced_windows"] == 1
    assert result["score"] == 1.0


def test_silence_cannot_be_judged() -> None:
    # w cyfrowej ciszy wszystkie ramki są równie głośne, więc trim niczego nie przycina
    result = detector(1.0).analyze(silence(2.0), SAMPLE_RATE)

    assert [window["status"] for window in result["windows"]] == ["no_voice", "no_voice"]
    assert result["voiced_windows"] == 0
    assert result["score"] is None
    assert result["source"] == "brak"


def test_missing_model_file_has_clear_message(tmp_path) -> None:
    app_config = {"models": {"svm": {"path": str(tmp_path / "brak.joblib")}}}
    data_config = {"window_features": WINDOW_CONFIG, "silence": SILENCE_CONFIG}

    with pytest.raises(FileNotFoundError, match="dostarczany osobno"):
        load_svm_detector(app_config, data_config)
