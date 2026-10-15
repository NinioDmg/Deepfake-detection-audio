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
