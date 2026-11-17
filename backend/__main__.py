"""Uruchamia serwer aplikacji pod adresem http://127.0.0.1:8000 (dokumentacja API: /docs).

Uruchomienie z katalogu głównego repozytorium: python -m backend [--port 8000]
"""

import argparse
import shutil
import sys

import uvicorn

from backend.main import app, app_config, detectors, read_config
from src.detectors import load_svm_detector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    # brak ffmpeg albo modelu zgłaszamy krótkim komunikatem zamiast śladu błędu
    if shutil.which("ffmpeg") is None:
        sys.exit("Nie znaleziono programu ffmpeg. Zainstaluj go, np. poleceniem: brew install ffmpeg")
    try:
        detectors["svm"] = load_svm_detector(app_config, read_config("configs/data.yaml"))
    except FileNotFoundError as error:
        sys.exit(str(error))

    # 127.0.0.1: serwer jest dostępny tylko z tego komputera
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
