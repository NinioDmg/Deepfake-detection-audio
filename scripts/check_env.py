"""Sprawdza środowisko: wersje bibliotek, dostępność GPU (MPS/CUDA) i ffmpeg.

Uruchomienie: python scripts/check_env.py
"""

import platform
import shutil
import subprocess
import sys


def main() -> None:
    if platform.system() == "Darwin":
        system = f"macOS {platform.mac_ver()[0]}"
    else:
        system = f"{platform.system()} {platform.release()}"
    print(f"System:  {system} ({platform.machine()})")
    print(f"Python:  {sys.version.split()[0]}")

    import torch
    import librosa
    import numpy
    import sklearn

    print(f"PyTorch: {torch.__version__}")
    print(f"librosa: {librosa.__version__}")
    print(f"NumPy:   {numpy.__version__}")
    print(f"sklearn: {sklearn.__version__}")

    if torch.cuda.is_available():
        device = f"cuda ({torch.cuda.get_device_name(0)})"
    elif torch.backends.mps.is_available():
        device = "mps (GPU Apple Silicon)"
    else:
        device = "cpu"
    print(f"Urządzenie obliczeniowe: {device}")

    # Krótki test obliczeń na wybranym urządzeniu
    dev = torch.device(device.split()[0])
    x = torch.randn(1024, 1024, device=dev)
    print(f"Test mnożenia macierzy na {dev}: OK, suma = {(x @ x).sum().item():.2f}")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        version = subprocess.run([ffmpeg, "-version"], capture_output=True, text=True).stdout.splitlines()[0]
        print(f"ffmpeg:  {version}")
    else:
        print("ffmpeg:  BRAK (potrzebny do konwersji nagrań i symulacji kodeków)")


if __name__ == "__main__":
    main()
