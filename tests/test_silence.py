import librosa
import numpy as np
import pytest

from src.silence import measure_silence, speech_bounds, trim_silence

SAMPLE_RATE = 16000


def tone(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return 0.5 * np.sin(2 * np.pi * 440 * t)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE))


def test_silence_on_both_sides() -> None:
    signal = np.concatenate([silence(0.5), tone(1.0), silence(0.3)])

    leading, trailing = measure_silence(signal, SAMPLE_RATE)

    # dokładność ograniczona długością ramki (25 ms)
    assert leading == pytest.approx(0.5, abs=0.03)
    assert trailing == pytest.approx(0.3, abs=0.03)


def test_no_silence() -> None:
    leading, trailing = measure_silence(tone(1.0), SAMPLE_RATE)

    assert leading == pytest.approx(0.0, abs=0.03)
    assert trailing == pytest.approx(0.0, abs=0.03)


def test_trim_removes_silence_on_both_sides() -> None:
    signal = np.concatenate([silence(0.5), tone(1.0), silence(0.3)])

    trimmed = trim_silence(signal, SAMPLE_RATE)

    # zostaje sam ton, z dokładnością do długości ramki (25 ms)
    assert len(trimmed) / SAMPLE_RATE == pytest.approx(1.0, abs=0.05)


def test_speech_bounds_match_librosa_trim() -> None:
    signal = np.concatenate([silence(0.5), tone(1.0), silence(0.3)])

    start, end = speech_bounds(signal, SAMPLE_RATE)
    # ramka 25 ms i krok 10 ms przy 16 kHz to 400 i 160 próbek
    expected, _ = librosa.effects.trim(signal, top_db=40, frame_length=400, hop_length=160)

    assert np.array_equal(signal[start:end], expected)
    assert np.array_equal(trim_silence(signal, SAMPLE_RATE), expected)
