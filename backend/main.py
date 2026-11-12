"""Serwer aplikacji: przyjmuje nagranie, analizuje je wybranym detektorem i zwraca wynik w JSON."""

import shutil
import tempfile
import time
from pathlib import Path

import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from backend.schemas import AnalysisResult, ModelsResponse
from src.detectors import Detector, load_detectors
from src.preprocessing import SAMPLE_RATE, AudioError, load_audio, probe_audio
from src.report import build_report

APP_CONFIG = "configs/app.yaml"
DATA_CONFIG = "configs/data.yaml"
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


def create_app(detectors: dict[str, Detector] | None = None, app_config: dict | None = None) -> FastAPI:
    """Buduje aplikację; bez argumentów wczytuje konfigurację i modele z plików (tak uruchamia ją serwer)."""
    if app_config is None:
        app_config = read_config(APP_CONFIG)
    if detectors is None:
        detectors = load_detectors(app_config, read_config(DATA_CONFIG))
    max_bytes = app_config["limits"]["max_file_mb"] * 1024 * 1024
    max_duration_s = app_config["limits"]["max_duration_s"]

    app = FastAPI(title="Wykrywanie deepfake audio", description=DESCRIPTION, version="1.0")

    @app.get("/api/models", response_model=ModelsResponse)
    def list_models() -> dict:
        """Lista dostępnych modeli i limity przesyłanych nagrań."""
        models = []
        for detector in detectors.values():
            models.append({"id": detector.id, "name": detector.name, "description": detector.description})
        return {"models": models, "limits": app_config["limits"]}

    @app.post("/api/analyze", response_model=AnalysisResult)
    def analyze(file: UploadFile = File(...), model: str = Form("svm")) -> dict:
        """Analizuje przesłane nagranie wybranym modelem; plik jest usuwany zaraz po analizie."""
        if model not in detectors:
            raise HTTPException(400, f"Nieznany model: {model}.")
        # FastAPI zna rozmiar pliku, bo odebrał już całe zapytanie
        if file.size is not None and file.size > max_bytes:
            raise HTTPException(413, f"Plik jest za duży (limit {app_config['limits']['max_file_mb']} MB).")

        detector = detectors[model]
        start = time.time()
        # ffmpeg czyta plik z dysku, więc nagranie trafia na chwilę do pliku tymczasowego;
        # delete=False, bo usuwa go blok finally, także po błędzie
        suffix = Path(file.filename or "").suffix[:10]
        temp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        temp_path = Path(temp.name)
        try:
            shutil.copyfileobj(file.file, temp)
            temp.close()
            info = probe_audio(temp_path)
            too_long = HTTPException(413, f"Nagranie jest za długie (limit {max_duration_s} s).")
            if info["duration_s"] is not None and info["duration_s"] > max_duration_s:
                raise too_long
            # nagrania z przeglądarki często nie mają długości w nagłówku, więc sprawdzamy ją po dekodowaniu
            signal = load_audio(temp_path, SAMPLE_RATE, max_seconds=max_duration_s + 1)
            if len(signal) > max_duration_s * SAMPLE_RATE:
                raise too_long
            result = detector.analyze(signal, SAMPLE_RATE)
            report = build_report(detector, result, info, signal, SAMPLE_RATE, app_config)
        except AudioError as error:
            raise HTTPException(400, str(error)) from None
        finally:
            temp.close()
            temp_path.unlink(missing_ok=True)

        report["processing_time_s"] = round(time.time() - start, 2)
        return report

    if FRONTEND_DIR.exists():
        # zbudowany frontend pod adresem głównym; trasy /api zdefiniowano wcześniej, więc mają pierwszeństwo
        app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
    return app
