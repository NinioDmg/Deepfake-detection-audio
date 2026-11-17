"""Serwer aplikacji: przyjmuje nagranie, analizuje je wybranym detektorem i zwraca wynik w JSON."""

import shutil
import tempfile
import time
from pathlib import Path

import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from backend.schemas import AnalysisResult, ModelsResponse
from src.preprocessing import SAMPLE_RATE, AudioError, load_audio, probe_audio
from src.report import build_report

FRONTEND_DIR = Path("frontend/dist")

DESCRIPTION = (
    "Ocena, czy nagranie mowy jest naturalne, czy wygenerowane syntetycznie. "
    "Nagranie jest dzielone na okna 1 s, a model ocenia każde okno osobno. "
    "Przesłany plik istnieje na serwerze tylko w czasie analizy."
)


def read_config(path: str) -> dict:
    """Wczytuje plik YAML z konfiguracją."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


app = FastAPI(title="Wykrywanie deepfake audio", description=DESCRIPTION, version="1.0")
app_config = read_config("configs/app.yaml")
# modele (id -> detektor) wczytuje backend/__main__.py przy starcie serwera, a testy wstawiają tu atrapę
detectors = {}


@app.get("/api/models", response_model=ModelsResponse)
def list_models():
    """Lista dostępnych modeli i limity przesyłanych nagrań."""
    models = []
    for detector in detectors.values():
        models.append({"id": detector.id, "name": detector.name, "description": detector.description})
    return {"models": models, "limits": app_config["limits"]}


@app.post("/api/analyze", response_model=AnalysisResult)
def analyze(file: UploadFile = File(...), model: str = Form("svm")):
    """Analizuje przesłane nagranie wybranym modelem; plik jest usuwany zaraz po analizie."""
    limits = app_config["limits"]
    if model not in detectors:
        raise HTTPException(400, f"Nieznany model: {model}.")
    # FastAPI zna rozmiar pliku, bo odebrał już całe zapytanie
    if file.size > limits["max_file_mb"] * 1024 * 1024:
        raise HTTPException(413, f"Plik jest za duży (limit {limits['max_file_mb']} MB).")

    detector = detectors[model]
    max_duration_s = limits["max_duration_s"]
    start = time.time()
    # ffmpeg czyta plik z dysku, więc nagranie trafia na chwilę do pliku tymczasowego;
    # delete=False, bo plik usuwa blok finally, także po błędzie
    temp = tempfile.NamedTemporaryFile(suffix=Path(file.filename).suffix, delete=False)
    temp_path = Path(temp.name)
    try:
        shutil.copyfileobj(file.file, temp)
        temp.close()
        info = probe_audio(temp_path)
        if info["duration_s"] is not None and info["duration_s"] > max_duration_s:
            raise HTTPException(413, f"Nagranie jest za długie (limit {max_duration_s} s).")
        # nagrania z przeglądarki często nie mają długości w nagłówku, więc sprawdzamy ją też po dekodowaniu
        signal = load_audio(temp_path, SAMPLE_RATE, max_seconds=max_duration_s + 1)
        if len(signal) > max_duration_s * SAMPLE_RATE:
            raise HTTPException(413, f"Nagranie jest za długie (limit {max_duration_s} s).")
        result = detector.analyze(signal, SAMPLE_RATE)
        report = build_report(detector, result, info, signal, SAMPLE_RATE, app_config)
    except AudioError as error:
        raise HTTPException(400, str(error))
    finally:
        temp.close()
        temp_path.unlink(missing_ok=True)

    report["processing_time_s"] = round(time.time() - start, 2)
    return report


if FRONTEND_DIR.exists():
    # zbudowany frontend pod adresem głównym; trasy /api zdefiniowano wcześniej, więc mają pierwszeństwo
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
