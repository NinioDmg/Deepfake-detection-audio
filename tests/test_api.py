import io
import subprocess
import tempfile

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from backend import main
from src.detectors import SvmDetector

SAMPLE_RATE = 16000
WINDOW_CONFIG = {"window_s": 1.0, "f0_min_hz": 75, "f0_max_hz": 500}
SILENCE_CONFIG = {"threshold_db": 40, "frame_ms": 25, "hop_ms": 10}


class ConstantModel:
    """Atrapa modelu: każde okno dostaje ten sam wynik funkcji decyzyjnej (dodatni = fałszywe)."""

    def __init__(self, value: float):
        self.value = value

    def decision_function(self, features):
        return np.full(len(features), self.value)


def make_client(monkeypatch, max_file_mb: float = 25, max_duration_s: float = 300) -> TestClient:
    """Klient testowy aplikacji z atrapą modelu, która każde okno uznaje za fałszywe."""
    # monkeypatch zmienia wartości tylko na czas jednego testu, a potem przywraca poprzednie
    detector = SvmDetector(ConstantModel(1.0), WINDOW_CONFIG, SILENCE_CONFIG)
    monkeypatch.setitem(main.detectors, "svm", detector)
    monkeypatch.setitem(main.app_config["limits"], "max_file_mb", max_file_mb)
    monkeypatch.setitem(main.app_config["limits"], "max_duration_s", max_duration_s)
    return TestClient(main.app)


def voiced(seconds: float, f0: float = 150) -> np.ndarray:
    """Sygnał okresowy z 10 harmonicznymi, przypominający samogłoskę."""
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    signal = np.zeros_like(t)
    for k in range(1, 11):
        signal += np.sin(2 * np.pi * f0 * k * t) / k
    return (0.3 * signal).astype("float32")


def wav_bytes(seconds: float = 3.2) -> bytes:
    """Nagranie wav w pamięci, gotowe do wysłania."""
    buffer = io.BytesIO()
    sf.write(buffer, voiced(seconds), SAMPLE_RATE, format="WAV")
    return buffer.getvalue()


def webm_bytes_without_duration(seconds: float = 3.2) -> bytes:
    """Nagranie webm/opus zapisane strumieniowo, jak z przeglądarki, więc bez długości w nagłówku."""
    result = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "wav", "-i", "pipe:0", "-c:a", "libopus", "-f", "webm", "pipe:1"],
        input=wav_bytes(seconds), capture_output=True, check=True,
    )
    return result.stdout


def test_models_list(monkeypatch) -> None:
    response = make_client(monkeypatch).get("/api/models")

    assert response.status_code == 200
    body = response.json()
    assert body["models"][0]["id"] == "svm"
    assert body["limits"]["max_duration_s"] == 300


def test_analyze_wav(monkeypatch) -> None:
    client = make_client(monkeypatch)

    response = client.post("/api/analyze", files={"file": ("nagranie.wav", wav_bytes(), "audio/wav")})

    assert response.status_code == 200
    body = response.json()
    assert len(body["windows"]) == 3
    assert body["summary"]["verdict"] == "Prawdopodobnie deepfake"
    assert body["recording"]["sample_rate"] == SAMPLE_RATE
    assert body["processing_time_s"] >= 0


def test_analyze_browser_recording(monkeypatch) -> None:
    client = make_client(monkeypatch)

    response = client.post("/api/analyze", files={"file": ("nagranie.webm", webm_bytes_without_duration(), "audio/webm")})

    assert response.status_code == 200
    assert response.json()["recording"]["codec"] == "opus"


def test_text_file_is_rejected(monkeypatch) -> None:
    client = make_client(monkeypatch)

    response = client.post("/api/analyze", files={"file": ("notatka.txt", b"to nie jest nagranie", "text/plain")})

    assert response.status_code == 400
    assert "Nie udało się odczytać" in response.json()["detail"]


def test_unknown_model_is_rejected(monkeypatch) -> None:
    client = make_client(monkeypatch)

    response = client.post(
        "/api/analyze", files={"file": ("nagranie.wav", wav_bytes(), "audio/wav")}, data={"model": "wav2vec"}
    )

    assert response.status_code == 400


def test_file_too_large(monkeypatch) -> None:
    # 3,2 s wav to ok. 100 KB, a limit w teście to 10 KB
    client = make_client(monkeypatch, max_file_mb=0.01)

    response = client.post("/api/analyze", files={"file": ("nagranie.wav", wav_bytes(), "audio/wav")})

    assert response.status_code == 413


def test_recording_too_long(monkeypatch) -> None:
    client = make_client(monkeypatch, max_duration_s=2)

    response = client.post("/api/analyze", files={"file": ("nagranie.wav", wav_bytes(), "audio/wav")})

    assert response.status_code == 413


def test_recording_too_long_without_duration_in_header(monkeypatch) -> None:
    client = make_client(monkeypatch, max_duration_s=2)

    response = client.post("/api/analyze", files={"file": ("nagranie.webm", webm_bytes_without_duration(), "audio/webm")})

    assert response.status_code == 413


def test_no_files_left_after_analysis(tmp_path, monkeypatch) -> None:
    # pliki tymczasowe trafiają do tmp_path, więc po zapytaniach katalog musi być pusty
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    client = make_client(monkeypatch)

    client.post("/api/analyze", files={"file": ("nagranie.wav", wav_bytes(), "audio/wav")})
    client.post("/api/analyze", files={"file": ("notatka.txt", b"to nie jest nagranie", "text/plain")})

    assert list(tmp_path.iterdir()) == []
