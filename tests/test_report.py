import numpy as np
import pytest

from src.detectors import SvmDetector
from src.report import build_report, collect_warnings, score_band, verdict

CONFIG = {
    "result": {"verdict_threshold": 0.5, "bands": [0.25, 0.75], "min_voiced_windows": 3},
    "signal": {"narrowband_hz": 4000, "bandwidth_drop_db": 50, "waveform_points": 600},
}


@pytest.mark.parametrize(
    "score, band",
    [(0.0, "niski"), (0.24, "niski"), (0.25, "średni"), (0.74, "średni"), (0.75, "wysoki"), (1.0, "wysoki"), (None, None)],
)
def test_score_band(score, band) -> None:
    assert score_band(score, [0.25, 0.75]) == band


@pytest.mark.parametrize(
    "score, expected",
    [(0.0, "Prawdopodobnie nagranie naturalne"), (0.49, "Prawdopodobnie nagranie naturalne"),
     (0.5, "Prawdopodobnie deepfake"), (1.0, "Prawdopodobnie deepfake"), (None, "Nie można ocenić")],
)
def test_verdict(score, expected) -> None:
    assert verdict(score, 0.5) == expected


def test_narrowband_warning() -> None:
    warnings = collect_warnings(original_rate=8000, bandwidth_hz=3600, voiced_windows=10, config=CONFIG)

    assert len(warnings) == 1
    assert "wąskie pasmo (ok. 3,6 kHz)" in warnings[0]


def test_wideband_recording_has_no_warnings() -> None:
    assert collect_warnings(original_rate=48000, bandwidth_hz=7600, voiced_windows=10, config=CONFIG) == []


def test_few_windows_warning() -> None:
    warnings = collect_warnings(original_rate=48000, bandwidth_hz=7600, voiced_windows=2, config=CONFIG)

    assert len(warnings) == 1
    assert "mało mowy" in warnings[0]


def test_build_report_structure() -> None:
    sample_rate = 16000
    signal = np.random.default_rng(0).standard_normal(3 * sample_rate).astype("float32") * 0.1
    result = {
        "windows": [{"start_s": 0.0, "end_s": 1.0, "status": "fake"}, {"start_s": 1.0, "end_s": 2.0, "status": "real"}],
        "speech_start_s": 0.0, "speech_end_s": 3.0,
        "fake_windows": 1, "voiced_windows": 2, "score": 0.5, "source": "okna",
    }
    info = {"format": "wav", "codec": "pcm_s16le", "sample_rate": 16000, "channels": 1, "duration_s": 3.0}

    report = build_report(SvmDetector(None, {}, {}), result, info, signal, sample_rate, CONFIG)

    assert set(report) == {"model", "recording", "windows", "summary", "warnings", "note", "waveform"}
    assert report["model"]["id"] == "svm"
    assert report["summary"]["band"] == "średni"
    assert report["summary"]["decision"] == "fake"
    assert report["summary"]["verdict"] == "Prawdopodobnie deepfake"
    assert report["recording"]["duration_s"] == 3.0
    assert len(report["waveform"]) == 600
    # 2 okna z mową to mniej niż zalecane 3
    assert any("mało mowy" in warning for warning in report["warnings"])
