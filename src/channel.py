"""Symulacja kanału telefonicznego: pasmo, częstotliwość próbkowania i kodek mowy."""

import io

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt


def set_peak(signal: np.ndarray, peak: float) -> np.ndarray:
    """Skaluje sygnał tak, żeby jego największa wartość bezwzględna wynosiła peak."""
    current = np.max(np.abs(signal))
    if current == 0:
        return signal
    return signal * (peak / current)


def band_limit(
    signal: np.ndarray, sample_rate: int, low_hz: float = 300, high_hz: float = 3400, order: int = 4
) -> np.ndarray:
    """Przepuszcza tylko pasmo telefoniczne (filtr pasmowy Butterwortha)."""
    sos = butter(order, [low_hz, high_hz], btype="bandpass", fs=sample_rate, output="sos")
    # filtrowanie w przód i w tył nie przesuwa sygnału w czasie
    return sosfiltfilt(sos, signal)


def encode_decode(
    signal: np.ndarray,
    sample_rate: int,
    file_format: str,
    subtype: str,
    compression_level: float | None = None,
) -> np.ndarray:
    """Koduje sygnał kodekiem mowy i od razu dekoduje go z powrotem."""
    # BytesIO to plik w pamięci, więc nic nie trafia na dysk
    buffer = io.BytesIO()
    sf.write(
        buffer, signal, sample_rate, format=file_format, subtype=subtype, compression_level=compression_level
    )
    buffer.seek(0)
    decoded, _ = sf.read(buffer)
    # GSM koduje bloki po 160 próbek, więc ostatni blok jest dopełniany zerami
    return librosa.util.fix_length(decoded, size=len(signal))


def simulate_channel(
    signal: np.ndarray,
    sample_rate: int,
    codec: dict,
    band_hz: tuple[float, float] = (300, 3400),
    codec_peak: float = 0.5,
) -> np.ndarray:
    """Przepuszcza nagranie przez kanał telefoniczny i zwraca je w pierwotnej częstotliwości próbkowania."""
    channel_rate = codec["sample_rate"]
    # zapas przed kodekiem, bo po zmianie częstotliwości próbkowania sygnał może przekroczyć zakres
    channel = set_peak(signal, codec_peak)
    channel = librosa.resample(channel, orig_sr=sample_rate, target_sr=channel_rate)
    # kodeki 8 kHz to telefonia wąskopasmowa, więc dostają też filtr pasma telefonicznego
    if channel_rate == 8000:
        channel = band_limit(channel, channel_rate, band_hz[0], band_hz[1])
    channel = encode_decode(
        channel, channel_rate, codec["format"], codec["subtype"], codec.get("compression_level")
    )
    channel = librosa.resample(channel, orig_sr=channel_rate, target_sr=sample_rate)
    channel = librosa.util.fix_length(channel, size=len(signal))
    # szczyt 1,0 jak w nagraniach ASVspoof 2019 LA
    return set_peak(channel, 1.0).astype(signal.dtype)
