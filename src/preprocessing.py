"""Przygotowanie nagrania wspólne dla uczenia i aplikacji: dekodowanie, przycięcie ciszy, okna i ich cechy."""

import json
import subprocess
from pathlib import Path

import numpy as np

from src.silence import speech_bounds
from src.window_features import extract_window_features

SAMPLE_RATE = 16000


class AudioError(ValueError):
    """Pliku nie da się odczytać jako nagrania; komunikat jest przeznaczony dla użytkownika aplikacji."""


def run_tool(command: list[str]) -> subprocess.CompletedProcess:
    """Uruchamia ffmpeg albo ffprobe i zwraca wynik razem z wyjściem programu."""
    try:
        return subprocess.run(command, capture_output=True)
    except FileNotFoundError:
        raise RuntimeError(f"Nie znaleziono programu {command[0]}. Zainstaluj ffmpeg.") from None


def load_audio(path: Path, sample_rate: int = SAMPLE_RATE, max_seconds: float | None = None) -> np.ndarray:
    """Dekoduje plik dźwiękowy dowolnego formatu do jednego kanału float32 o podanej częstotliwości próbkowania."""
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(path)]
    if max_seconds is not None:
        command += ["-t", str(max_seconds)]
    # -vn pomija obraz (np. okładkę w mp3), -ac 1 łączy kanały w jeden, -f f32le wysyła surowe próbki na wyjście
    command += ["-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"]
    result = run_tool(command)
    if result.returncode != 0:
        raise AudioError("Nie udało się odczytać pliku jako nagrania dźwiękowego.")
    # frombuffer tylko odczytuje bajty z pamięci, więc copy daje zwykłą tablicę, którą można zmieniać
    signal = np.frombuffer(result.stdout, dtype=np.float32).copy()
    if len(signal) == 0:
        raise AudioError("Plik nie zawiera dźwięku.")
    return signal


def probe_audio(path: Path) -> dict:
    """Odczytuje format pliku i parametry pierwszej ścieżki dźwiękowej przed dekodowaniem."""
    command = [
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=codec_name,sample_rate,channels:format=format_name,duration",
        "-of", "json", str(path),
    ]
    result = run_tool(command)
    if result.returncode != 0:
        raise AudioError("Nie udało się odczytać pliku jako nagrania dźwiękowego.")
    info = json.loads(result.stdout)
    streams = info.get("streams", [])
    if not streams:
        raise AudioError("W pliku nie ma ścieżki dźwiękowej.")
    stream = streams[0]
    file_format = info.get("format", {})

    # nagrania z przeglądarki (webm) często nie mają zapisanej długości, wtedy zostaje None
    duration = file_format.get("duration")
    if duration is not None:
        duration = float(duration)
    sample_rate = stream.get("sample_rate")
    if sample_rate is not None:
        sample_rate = int(sample_rate)
    return {
        "format": file_format.get("format_name"),
        "codec": stream.get("codec_name"),
        "sample_rate": sample_rate,
        "channels": stream.get("channels"),
        "duration_s": duration,
    }


def window_bounds(
    signal: np.ndarray,
    sample_rate: int,
    window_s: float = 1.0,
    trim: bool = True,
    whole_if_short: bool = True,
    silence: dict | None = None,
) -> tuple[list[tuple[int, int]], bool]:
    """Granice okien w próbkach oryginalnego nagrania i informacja, czy mowa jest krótsza niż okno."""
    if silence is None:
        silence = {}
    start, end = 0, len(signal)
    if trim:
        start, end = speech_bounds(signal, sample_rate, **silence)

    window_length = int(sample_rate * window_s)
    if whole_if_short and end - start < window_length:
        # krótka mowa staje się jednym krótszym oknem, zamiast zostać pominięta
        return [(start, end)], True

    # okna bez zachodzenia, krótszy koniec jest pomijany (jak w split_into_windows)
    bounds = []
    for window_start in range(start, end - window_length + 1, window_length):
        bounds.append((window_start, window_start + window_length))
    return bounds, False


def window_rows(
    signal: np.ndarray,
    sample_rate: int,
    bounds: list[tuple[int, int]],
    f0_min_hz: float = 75,
    f0_max_hz: float = 500,
) -> list[dict]:
    """Czas, 11 cech i status każdego okna: ok, no_f0 (brak mowy dźwięcznej) albo error."""
    rows = []
    for index, (start, end) in enumerate(bounds):
        row = {"window": index, "start_s": start / sample_rate, "end_s": end / sample_rate}
        try:
            features = extract_window_features(signal[start:end], sample_rate, f0_min_hz, f0_max_hz)
        except Exception as error:
            # tak jak w kodzie autorów okno z błędem jest pomijane, ale zapisujemy powód
            row["status"] = "error"
            row["error"] = str(error)
        else:
            row["status"] = "ok" if features["f0_mean"] > 0 else "no_f0"
            row.update(features)
        rows.append(row)
    return rows
