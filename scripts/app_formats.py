"""Sprawdza, czy wynik aplikacji zależy od formatu pliku: to samo nagranie zapisane w kilku formatach i kodekach.

Każde nagranie jest przekodowane przez ffmpeg do folderu tymczasowego i analizowane tak jak w aplikacji.
Wynik: figures/app/formaty.csv (do podrozdziału 8.5).
Uruchomienie: python -m scripts.app_formats nagranie1.wav [nagranie2.wav ...]
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
import yaml

from scripts.analyze_recording import analyze_file
from src.detectors import load_svm_detector

# nazwa wariantu, rozszerzenie pliku, opcje ffmpeg
FORMATS = [
    ("wav 16 kHz mono", "wav", ["-ar", "16000", "-ac", "1"]),
    ("wav 44,1 kHz stereo", "wav", ["-ar", "44100", "-ac", "2"]),
    ("flac", "flac", []),
    ("mp3 128 kbit/s", "mp3", ["-b:a", "128k"]),
    ("mp3 32 kbit/s", "mp3", ["-b:a", "32k"]),
    ("m4a (AAC) 96 kbit/s", "m4a", ["-c:a", "aac", "-b:a", "96k"]),
    # format wiadomości głosowych w komunikatorach (np. WhatsApp)
    ("ogg (Opus) 24 kbit/s", "ogg", ["-c:a", "libopus", "-b:a", "24k"]),
    ("webm (Opus) 32 kbit/s", "webm", ["-c:a", "libopus", "-b:a", "32k"]),
    ("wav 8 kHz (jak telefon)", "wav", ["-ar", "8000", "-ac", "1"]),
]


def convert(source: Path, target: Path, options: list) -> None:
    """Przekodowuje nagranie przez ffmpeg do podanego pliku."""
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(source)] + options + [str(target)]
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+", help="nagrania do sprawdzenia")
    parser.add_argument("--out", default="figures/app/formaty.csv")
    args = parser.parse_args()

    with open("configs/data.yaml", encoding="utf-8") as f:
        data_config = yaml.safe_load(f)
    with open("configs/app.yaml", encoding="utf-8") as f:
        app_config = yaml.safe_load(f)
    detector = load_svm_detector(app_config, data_config)

    rows = []
    # folder tymczasowy znika razem z przekodowanymi plikami po wyjściu z bloku with
    with tempfile.TemporaryDirectory() as folder:
        for source in args.paths:
            for index in range(len(FORMATS)):
                name, extension, options = FORMATS[index]
                target = Path(folder) / f"wariant_{index}.{extension}"
                convert(source, target, options)
                report = analyze_file(target, detector, app_config)
                summary = report["summary"]
                rows.append({
                    "nagranie": source.name,
                    "wariant": name,
                    "kodek": report["recording"]["codec"],
                    "fs_hz": report["recording"]["sample_rate"],
                    "rozmiar_kb": round(target.stat().st_size / 1024),
                    "pasmo_hz": report["recording"]["bandwidth_hz"],
                    "okna_z_mowa": summary["voiced_windows"],
                    "okna_falszywe": summary["fake_windows"],
                    "udzial_proc": round(100 * summary["score"]),
                    "werdykt": summary["verdict"],
                    "ostrzezenia": len(report["warnings"]),
                })

    table = pd.DataFrame(rows)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_path, index=False)
    print(table.to_string(index=False))
    print(f"\nZapisano {out_path}")


if __name__ == "__main__":
    main()
