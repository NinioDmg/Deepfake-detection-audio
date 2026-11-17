"""Uruchamia serwer aplikacji pod adresem http://127.0.0.1:8000 (dokumentacja API: /docs).

Uruchomienie z katalogu głównego repozytorium: python -m backend [--port 8000] [--host 127.0.0.1]
"""

import argparse
import shutil
import sys

import numpy as np
import uvicorn

from backend.main import FRONTEND_DIR, app, app_config, detectors, read_config
from src.detectors import load_svm_detector
from src.preprocessing import SAMPLE_RATE


def warmup_signal() -> np.ndarray:
    """Sztuczny dźwięk przypominający samogłoskę (1,5 s, ton 150 Hz z harmonicznymi) do próbnej analizy."""
    t = np.arange(int(1.5 * SAMPLE_RATE)) / SAMPLE_RATE
    signal = np.zeros(len(t))
    for k in range(1, 11):
        signal += np.sin(2 * np.pi * 150 * k * t) / k
    return (0.3 * signal).astype("float32")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    # 127.0.0.1: serwer dostępny tylko z tego komputera; w kontenerze Docker potrzebne jest 0.0.0.0
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    # brak ffmpeg albo modelu zgłaszamy krótkim komunikatem zamiast śladu błędu
    if shutil.which("ffmpeg") is None:
        sys.exit("Nie znaleziono programu ffmpeg. Zainstaluj go, np. poleceniem: brew install ffmpeg")
    try:
        detectors["svm"] = load_svm_detector(app_config, read_config("configs/data.yaml"))
    except FileNotFoundError as error:
        sys.exit(str(error))
    # próbna analiza krótkiego sztucznego sygnału przygotowuje biblioteki, żeby pierwsze nagranie
    # użytkownika nie czekało na ich rozruch (w kontenerze z emulacją trwa to kilka sekund)
    # flush=True wypisuje komunikat od razu (w kontenerze wyjście jest buforowane)
    print("Próbna analiza przy starcie...", flush=True)
    detectors["svm"].analyze(warmup_signal(), SAMPLE_RATE)
    if not FRONTEND_DIR.exists():
        print("Frontend nie jest zbudowany, więc działa tylko API (/docs). "
              "Zbuduj go poleceniem: cd frontend && npm install && npm run build")

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
