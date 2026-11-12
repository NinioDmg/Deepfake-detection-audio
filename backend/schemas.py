"""Kształt odpowiedzi API; opisy pól trafiają do automatycznej dokumentacji pod /docs."""

from typing import Literal

from pydantic import BaseModel, Field


class DetectorInfo(BaseModel):
    id: str = Field(description="Identyfikator modelu podawany w polu model przy analizie")
    name: str = Field(description="Nazwa modelu do wyświetlenia")
    description: str = Field(description="Krótki opis działania modelu")


class Limits(BaseModel):
    max_file_mb: float = Field(description="Największy dopuszczalny rozmiar pliku w MB")
    max_duration_s: float = Field(description="Najdłuższe dopuszczalne nagranie w sekundach")


class ModelsResponse(BaseModel):
    models: list[DetectorInfo]
    limits: Limits


class ModelUsed(BaseModel):
    id: str
    name: str


class Recording(BaseModel):
    format: str | None = Field(description="Format pliku odczytany przez ffprobe, np. wav, mp3, matroska,webm")
    codec: str | None = Field(description="Kodek ścieżki dźwiękowej, np. pcm_s16le, opus, aac")
    sample_rate: int | None = Field(description="Oryginalna częstotliwość próbkowania w Hz (przed konwersją do 16 kHz)")
    channels: int | None = Field(description="Liczba kanałów w oryginalnym pliku")
    duration_s: float = Field(description="Długość nagrania w sekundach")
    speech_start_s: float = Field(description="Początek mowy po przycięciu ciszy (40 dB poniżej najgłośniejszej ramki)")
    speech_end_s: float = Field(description="Koniec mowy po przycięciu ciszy")
    bandwidth_hz: int | None = Field(description="Oszacowane pasmo mowy: najwyższa częstotliwość nie więcej niż 50 dB pod szczytem widma")
    peak_dbfs: float | None = Field(description="Poziom szczytowy nagrania w dBFS")


class Window(BaseModel):
    start_s: float = Field(description="Początek okna w sekundach od początku nagrania")
    end_s: float = Field(description="Koniec okna w sekundach od początku nagrania")
    status: Literal["fake", "real", "no_voice", "error"] = Field(
        description="fake: podobne do mowy syntetycznej, real: podobne do mowy naturalnej, "
                    "no_voice: brak mowy dźwięcznej, error: nie udało się ocenić"
    )


class Summary(BaseModel):
    score: float | None = Field(description="Udział okien uznanych za fałszywe (0-1); brak, gdy nie ma mowy dźwięcznej")
    fake_windows: int = Field(description="Liczba okien uznanych za fałszywe")
    voiced_windows: int = Field(description="Liczba okien z mową dźwięczną, ocenionych przez model")
    source: Literal["okna", "krotkie", "brak"] = Field(
        description="okna: głosowanie okien 1 s, krotkie: mowa krótsza niż 1 s jako jedno okno, brak: brak mowy dźwięcznej"
    )
    band: Literal["niski", "średni", "wysoki"] | None = Field(description="Przedział słowny udziału okien fałszywych")
    decision: Literal["fake", "real"] | None = Field(
        description="Decyzja według reguły modelu: co najmniej połowa okien fałszywych oznacza podróbkę"
    )
    verdict: str = Field(description="Werdykt słowny odpowiadający decyzji, np. Prawdopodobnie deepfake")


class AnalysisResult(BaseModel):
    model: ModelUsed
    recording: Recording
    windows: list[Window]
    summary: Summary
    warnings: list[str] = Field(description="Sytuacje, w których wynik jest mniej wiarygodny (np. wąskie pasmo)")
    note: str = Field(description="Stała uwaga o ograniczeniach modelu")
    waveform: list[float] = Field(description="Obwiednia przebiegu (wartości 0-1) do narysowania osi czasu")
    processing_time_s: float = Field(description="Czas analizy na serwerze w sekundach")
