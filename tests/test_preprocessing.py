import numpy as np
import pytest
import soundfile as sf

from src.preprocessing import AudioError, load_audio, probe_audio, window_bounds, window_rows
from src.window_features import split_into_windows

SAMPLE_RATE = 16000
SILENCE = {"threshold_db": 40, "frame_ms": 25, "hop_ms": 10}


def voiced(seconds: float, f0: float = 150) -> np.ndarray:
    """Sygnał okresowy z 10 harmonicznymi, przypominający samogłoskę."""
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    signal = np.zeros_like(t)
    for k in range(1, 11):
        signal += np.sin(2 * np.pi * f0 * k * t) / k
    return (0.3 * signal).astype("float32")


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(SAMPLE_RATE * seconds), dtype="float32")


def write_stereo_wav(path, seconds: float = 2.0, sample_rate: int = 44100) -> None:
    """Zapisuje plik wav stereo z innym tonem w każdym kanale."""
    t = np.arange(int(sample_rate * seconds)) / sample_rate
    stereo = np.stack([0.3 * np.sin(2 * np.pi * 440 * t), 0.3 * np.sin(2 * np.pi * 660 * t)], axis=1)
    sf.write(path, stereo, sample_rate)


def test_window_times_refer_to_original_recording() -> None:
    signal = np.concatenate([silence(0.5), voiced(2.5), silence(0.3)])

    bounds, is_short = window_bounds(signal, SAMPLE_RATE, SILENCE)

    assert not is_short
    assert len(bounds) == 2
    first_start, first_end = bounds[0]
    # mowa zaczyna się po 0,5 s ciszy, z dokładnością do ramki (25 ms)
    assert first_start / SAMPLE_RATE == pytest.approx(0.5, abs=0.03)
    assert first_end - first_start == SAMPLE_RATE
    assert bounds[1][0] == first_end


def test_speech_shorter_than_window_is_one_window() -> None:
    signal = np.concatenate([silence(0.5), voiced(0.6), silence(0.5)])

    bounds, is_short = window_bounds(signal, SAMPLE_RATE, SILENCE)

    assert is_short
    assert len(bounds) == 1
    start, end = bounds[0]
    assert (end - start) / SAMPLE_RATE == pytest.approx(0.6, abs=0.05)


def test_without_trim_matches_split_into_windows() -> None:
    signal = voiced(2.5)

    bounds, is_short = window_bounds(signal, SAMPLE_RATE, SILENCE, trim=False, whole_if_short=False)
    windows = split_into_windows(signal, SAMPLE_RATE)

    assert not is_short
    assert len(bounds) == len(windows)
    for (start, end), window in zip(bounds, windows):
        assert np.array_equal(signal[start:end], window)


def test_short_recording_skipped_without_whole_if_short() -> None:
    bounds, is_short = window_bounds(voiced(0.6), SAMPLE_RATE, SILENCE, trim=False, whole_if_short=False)

    assert bounds == []


def test_window_rows_status_and_times() -> None:
    rng = np.random.default_rng(0)
    noise = (0.01 * rng.standard_normal(SAMPLE_RATE)).astype("float32")
    signal = np.concatenate([voiced(1.0), noise])

    rows = window_rows(signal, SAMPLE_RATE, [(0, SAMPLE_RATE), (SAMPLE_RATE, 2 * SAMPLE_RATE)])

    assert [row["status"] for row in rows] == ["ok", "no_f0"]
    assert rows[1]["start_s"] == 1.0
    assert rows[1]["end_s"] == 2.0


def test_empty_window_has_error_status() -> None:
    # tak wygląda nagranie z samą ciszą po przycięciu
    rows = window_rows(silence(1.0), SAMPLE_RATE, [(0, 0)])

    assert rows[0]["status"] == "error"


def test_load_audio_converts_to_16k_mono(tmp_path) -> None:
    path = tmp_path / "stereo.wav"
    write_stereo_wav(path, seconds=2.0)

    signal = load_audio(path)

    assert signal.dtype == np.float32
    assert signal.ndim == 1
    assert len(signal) == pytest.approx(2 * SAMPLE_RATE, abs=16)


def test_load_audio_max_seconds(tmp_path) -> None:
    path = tmp_path / "stereo.wav"
    write_stereo_wav(path, seconds=2.0)

    signal = load_audio(path, max_seconds=1)

    assert len(signal) == pytest.approx(SAMPLE_RATE, abs=16)


def test_probe_audio_reads_original_parameters(tmp_path) -> None:
    path = tmp_path / "stereo.wav"
    write_stereo_wav(path, seconds=2.0)

    info = probe_audio(path)

    assert info["format"] == "wav"
    assert info["sample_rate"] == 44100
    assert info["channels"] == 2
    assert info["duration_s"] == pytest.approx(2.0, abs=0.01)


def test_text_file_is_rejected(tmp_path) -> None:
    path = tmp_path / "notatka.txt"
    path.write_text("to nie jest nagranie")

    with pytest.raises(AudioError):
        load_audio(path)
    with pytest.raises(AudioError):
        probe_audio(path)
