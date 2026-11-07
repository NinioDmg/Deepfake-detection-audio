"""Pomiar ciszy na początku i na końcu nagrania."""

import librosa
import numpy as np


def measure_silence(
    signal: np.ndarray,
    sample_rate: int,
    threshold_db: float = 40,
    frame_ms: float = 25,
    hop_ms: float = 10,
) -> tuple[float, float]:
    """Zwraca długość ciszy na początku i na końcu nagrania w sekundach."""
    frame_length = int(sample_rate * frame_ms / 1000)
    hop_length = int(sample_rate * hop_ms / 1000)
    # trim uznaje za ciszę ramki o threshold_db cichsze od najgłośniejszej ramki nagrania
    _, (start, end) = librosa.effects.trim(
        signal, top_db=threshold_db, frame_length=frame_length, hop_length=hop_length
    )
    leading = start / sample_rate
    trailing = (len(signal) - end) / sample_rate
    return leading, trailing


def trim_silence(
    signal: np.ndarray,
    sample_rate: int,
    threshold_db: float = 40,
    frame_ms: float = 25,
    hop_ms: float = 10,
) -> np.ndarray:
    """Usuwa ciszę z początku i końca nagrania; cisza jest rozumiana tak samo jak w measure_silence."""
    frame_length = int(sample_rate * frame_ms / 1000)
    hop_length = int(sample_rate * hop_ms / 1000)
    trimmed, _ = librosa.effects.trim(
        signal, top_db=threshold_db, frame_length=frame_length, hop_length=hop_length
    )
    return trimmed
