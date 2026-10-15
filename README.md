# System wykrywania deepfake audio z interfejsem przeglądarkowym

Praca inżynierska. System ocenia, czy nagranie mowy jest naturalne, czy wygenerowane syntetycznie,
z uwzględnieniem nagrań przesyłanych kanałem telefonicznym. Wynik prezentowany jest w aplikacji
dostępnej z poziomu przeglądarki.

## Struktura repozytorium

| Katalog | Zawartość |
|---|---|
| `src/` | kod źródłowy: przetwarzanie sygnału, cechy, modele, uczenie, ewaluacja |
| `configs/` | pliki konfiguracyjne eksperymentów (YAML) |
| `scripts/` | skrypty pomocnicze (przygotowanie danych, sprawdzenie środowiska) |
| `tests/` | testy automatyczne |
| `figures/` | wykresy i rysunki wykorzystywane w pracy |
| `data/` | zbiory danych (poza repozytorium) |
| `experiments/` | wyniki eksperymentów i wagi modeli (poza repozytorium) |

## Uruchomienie środowiska

Wymagania: Python 3.13, ffmpeg.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/check_env.py
```

`requirements.txt` zawiera minimalne wersje bibliotek, a `requirements-lock.txt` dokładne wersje,
na których projekt był uruchamiany.

## Analiza zbioru danych

Zbiór ASVspoof 2019 LA należy rozpakować do `data/raw/LA` (ścieżkę można zmienić w `configs/data.yaml`).

```bash
python -m scripts.analyze_dataset        # liczebność podzbiorów, ataki, mówcy
python -m scripts.build_metadata         # właściwości nagrań i długość ciszy -> data/processed/
python -m scripts.plot_silence_examples  # przykładowe nagrania z zaznaczoną ciszą
python -m scripts.plot_distributions     # rozkłady długości nagrań i ciszy, cisza według ataku
python -m scripts.silence_baseline       # EER klasyfikatora opartego wyłącznie na ciszy
```

## Testy

```bash
python -m pytest
```
