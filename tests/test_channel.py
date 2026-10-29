import numpy as np
import pytest

from src.channel import band_limit, encode_decode, simulate_channel

SAMPLE_RATE = 16000
CODECS = {
    "alaw": {"sample_rate": 8000, "format": "WAV", "subtype": "ALAW"},
    "gsm": {"sample_rate": 8000, "format": "WAV", "subtype": "GSM610"},
    "opus": {"sample_rate": 16000, "format": "OGG", "subtype": "OPUS", "compression_level": 0.97},
}


def tone(frequency: float, sample_rate: int = SAMPLE_RATE, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(sample_rate) / sample_rate
    return amplitude * np.sin(2 * np.pi * frequency * t)


def power_db(signal: np.ndarray) -> float:
    return 10 * np.log10(np.mean(signal**2))


def level_at(signal: np.ndarray, frequency: float) -> float:
    """Poziom składowej o danej częstotliwości w dB (1 s sygnału, więc prążki co 1 Hz)."""
    spectrum = np.abs(np.fft.rfft(signal))
    return 20 * np.log10(spectrum[int(frequency)])


@pytest.mark.parametrize("name", list(CODECS))
def test_channel_keeps_length_and_level(name: str) -> None:
    signal = tone(440) + tone(1000, amplitude=0.3)

    result = simulate_channel(signal, SAMPLE_RATE, CODECS[name])

    assert len(result) == len(signal)
    assert np.max(np.abs(result)) == pytest.approx(1.0)


def test_band_limit_removes_low_frequencies() -> None:
    in_band = tone(1000, 8000)
    below_band = tone(100, 8000)

    # w paśmie poziom prawie się nie zmienia, a 100 Hz jest silnie tłumione
    assert power_db(band_limit(in_band, 8000)) - power_db(in_band) > -1
    assert power_db(band_limit(below_band, 8000)) - power_db(below_band) < -20


def test_narrowband_channel_removes_high_frequencies() -> None:
    # 6 kHz leży powyżej pasma telefonicznego, więc po kanale A-law zostaje tylko ton 1 kHz
    signal = tone(1000) + tone(6000)

    result = simulate_channel(signal, SAMPLE_RATE, CODECS["alaw"])

    assert level_at(result, 6000) - level_at(result, 1000) < -40


def test_alaw_quantization_noise() -> None:
    signal = tone(440, 8000)

    decoded = encode_decode(signal, 8000, "WAV", "ALAW")

    # kodowanie A-law daje stosunek sygnału do szumu kwantyzacji ok. 38 dB
    snr = 10 * np.log10(np.sum(signal**2) / np.sum((decoded - signal) ** 2))
    assert snr > 35
