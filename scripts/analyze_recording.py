"""Analizuje jedno nagranie tak jak aplikacja i wypisuje wynik: parametry sygnału, okna, werdykt i ostrzeżenia.

Uruchomienie: python -m scripts.analyze_recording nagranie.mp3 [--json]
"""

import argparse
import json
import time
from pathlib import Path

import yaml

from src.detectors import load_svm_detector
from src.preprocessing import SAMPLE_RATE, load_audio, probe_audio
from src.report import build_report

STATUS_LABELS = {
    "fake": "podobne do mowy syntetycznej",
    "real": "podobne do mowy naturalnej",
    "no_voice": "brak mowy dźwięcznej",
    "error": "nie udało się ocenić",
}


def analyze_file(path: Path, detector, app_config: dict) -> dict:
    """Pełna analiza jednego pliku, tak jak w aplikacji (bez wczytania modelu); wynik razem z czasem analizy."""
    start = time.time()
    info = probe_audio(path)
    signal = load_audio(path, SAMPLE_RATE)
    result = detector.analyze(signal, SAMPLE_RATE)
    report = build_report(detector, result, info, signal, SAMPLE_RATE, app_config)
    report["processing_time_s"] = round(time.time() - start, 2)
    return report


def show(value, unit: str = "") -> str:
    """Wartość do wypisania; brak wartości jako myślnik."""
    if value is None:
        return "-"
    return f"{value}{unit}"


def print_report(report: dict) -> None:
    """Wypisuje wynik analizy w czytelnej postaci."""
    recording = report["recording"]
    summary = report["summary"]
    print(f"Model: {report['model']['name']}")
    print(f"Plik: {recording['format']}, kodek {recording['codec']}, {show(recording['sample_rate'], ' Hz')}, "
          f"kanały: {show(recording['channels'])}")
    print(f"Długość: {recording['duration_s']} s, mowa od {recording['speech_start_s']} do {recording['speech_end_s']} s, "
          f"pasmo ok. {show(recording['bandwidth_hz'], ' Hz')}, szczyt {show(recording['peak_dbfs'], ' dBFS')}")

    print("\nOkna:")
    for window in report["windows"]:
        print(f"  {window['start_s']:7.2f} - {window['end_s']:7.2f} s   {STATUS_LABELS[window['status']]}")

    print()
    if summary["score"] is not None:
        # „z 1 fragmentu”, ale „z 2 fragmentów”, „z 9 fragmentów”
        fragments = "fragmentu" if summary["voiced_windows"] == 1 else "fragmentów"
        print(f"Model uznał {summary['fake_windows']} z {summary['voiced_windows']} {fragments} mowy "
              f"({100 * summary['score']:.0f}%) za podobne do mowy syntetycznej (udział {summary['band']}).")
    print(f"Werdykt: {summary['verdict']}")
    for warning in report["warnings"]:
        print(f"Uwaga: {warning}")
    print(report["note"])
    print(f"\nCzas analizy: {report['processing_time_s']} s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="plik z nagraniem w dowolnym formacie obsługiwanym przez ffmpeg")
    parser.add_argument("--json", action="store_true", help="wypisz pełny wynik w JSON, tak jak dla przeglądarki")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--app-config", default="configs/app.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        data_config = yaml.safe_load(f)
    with open(args.app_config, encoding="utf-8") as f:
        app_config = yaml.safe_load(f)
    detector = load_svm_detector(app_config, data_config)

    # czas analizy bez wczytania modelu, które w aplikacji dzieje się raz przy starcie serwera
    report = analyze_file(args.path, detector, app_config)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_report(report)


if __name__ == "__main__":
    main()
