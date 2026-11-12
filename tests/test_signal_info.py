import librosa
import numpy as np
import pytest

from src.signal_info import estimate_bandwidth, peak_dbfs, waveform_envelope

SAMPLE_RATE = 16000


def white_noise(seconds: float = 2.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (0.1 * rng.standard_normal(int(SAMPLE_RATE * seconds))).astype("float32")


def test_full_band_noise() -> None:
    assert estimate_bandwidth(white_noise(), SAMPLE_RATE) > 7000


def test_noise_after_8khz_sampling_is_narrowband() -> None:
    # przejście przez 8 kHz, jak w telefonii wąskopasmowej, usuwa wszystko powyżej 4 kHz
    narrow = librosa.resample(white_noise(), orig_sr=SAMPLE_RATE, target_sr=8000)
    narrow = librosa.resample(narrow, orig_sr=8000, target_sr=SAMPLE_RATE)

    assert estimate_bandwidth(narrow, SAMPLE_RATE) < 4000


def test_silence_has_no_bandwidth() -> None:
    assert estimate_bandwidth(np.zeros(SAMPLE_RATE), SAMPLE_RATE) is None


def test_peak_dbfs() -> None:
    signal = np.array([0.0, 0.5, -0.25])

    assert peak_dbfs(signal) == pytest.approx(-6.02, abs=0.01)


def test_waveform_envelope() -> None:
    envelope = waveform_envelope(white_noise(), points=600)

    assert len(envelope) == 600
    assert max(envelope) == 1.0
    assert min(envelope) >= 0.0
