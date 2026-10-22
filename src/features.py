"""Cechy sygnału mowy liczone z widma."""

import librosa
import numpy as np


def log_mel_spectrogram(
    signal: np.ndarray,
    sample_rate: int,
    n_mels: int = 80,
    frame_ms: float = 25,
    hop_ms: float = 10,
    preemphasis: float = 0.97,
) -> np.ndarray:
    """Zwraca spektrogram melowy w dB (pasma x ramki), gdzie 0 dB to maksimum nagrania."""
    if preemphasis > 0:
        signal = librosa.effects.preemphasis(signal, coef=preemphasis)
    frame_length = int(sample_rate * frame_ms / 1000)
    hop_length = int(sample_rate * hop_ms / 1000)
    # FFT działa najszybciej dla długości będącej potęgą dwójki, więc ramka jest dopełniana zerami
    n_fft = 2 ** int(np.ceil(np.log2(frame_length)))
    mel_power = librosa.feature.melspectrogram(
        y=signal,
        sr=sample_rate,
        n_fft=n_fft,
        win_length=frame_length,
        hop_length=hop_length,
        window="hamming",
        n_mels=n_mels,
    )
    return librosa.power_to_db(mel_power, ref=np.max)
