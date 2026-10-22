import numpy as np

from src.features import log_mel_spectrogram


def test_log_mel_spectrogram_shape() -> None:
    # 1 s przy 16 kHz i przesunięciu 10 ms: 100 przesunięć + ramka startowa = 101 ramek
    rng = np.random.default_rng(0)
    signal = rng.standard_normal(16000).astype("float32")

    spectrogram = log_mel_spectrogram(signal, 16000)

    assert spectrogram.shape == (80, 101)
    assert spectrogram.max() == 0.0
