"""Uruchamia serwer aplikacji pod adresem http://127.0.0.1:8000 (dokumentacja API: /docs).

Uruchomienie z katalogu głównego repozytorium: python -m backend [--port 8000] [--reload]
"""

import argparse
import sys

import uvicorn

from backend.main import APP_CONFIG, read_config
from src.detectors import svm_model_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="restart serwera po każdej zmianie kodu")
    args = parser.parse_args()

    # brak modelu sprawdzamy przed startem, żeby zamiast śladu błędu wypisać sam komunikat
    try:
        svm_model_path(read_config(APP_CONFIG))
    except FileNotFoundError as error:
        sys.exit(str(error))

    # 127.0.0.1: serwer jest dostępny tylko z tego komputera
    uvicorn.run("backend.main:create_app", factory=True, host="127.0.0.1", port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
