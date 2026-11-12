"""Parametry sygnału pokazywane w aplikacji: pasmo mowy, poziom szczytowy i obwiednia przebiegu."""

import numpy as np
from scipy.signal import welch


def estimate_bandwidth(
    signal: np.ndarray,
    sample_rate: int,
    start: int = 0,
    end: int | None = None,
    drop_db: float = 50,
) -> float | None:
    """Najwyższa częstotliwość, na której długoterminowe widmo mowy jest nie więcej niż drop_db poniżej szczytu."""
    speech = signal[start:end]
    # okno 1024 próbek daje przy 16 kHz rozdzielczość ok. 15,6 Hz
    if len(speech) < 1024:
        return None
    frequencies, power = welch(speech, fs=sample_rate, nperseg=1024)
    if power.max() == 0:
        return None
    # spadek o drop_db decybeli to moc mniejsza 10^(drop_db/10) razy, np. 50 dB = 100 000 razy
    above = power >= power.max() * 10 ** (-drop_db / 10)
    return float(frequencies[above].max())


def peak_dbfs(signal: np.ndarray) -> float | None:
    """Poziom szczytowy nagrania w dBFS (0 dBFS to pełny zakres)."""
    peak = np.max(np.abs(signal))
    if peak == 0:
        return None
    return float(20 * np.log10(peak))


def waveform_envelope(signal: np.ndarray, points: int = 600) -> list[float]:
    """Wartości szczytowe w kolejnych odcinkach nagrania, przeskalowane do zakresu 0-1, do narysowania przebiegu."""
    peaks = []
    for chunk in np.array_split(np.abs(signal), points):
        if len(chunk) == 0:
            peaks.append(0.0)
        else:
            peaks.append(float(chunk.max()))
    top = max(peaks)
    if top == 0:
        return peaks
    envelope = []
    for peak in peaks:
        envelope.append(round(peak / top, 3))
    return envelope
