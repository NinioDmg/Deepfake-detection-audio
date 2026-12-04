# System wykrywania deepfake audio z interfejsem przeglądarkowym

Praca inżynierska. System ocenia, czy nagranie mowy jest naturalne, czy wygenerowane syntetycznie,
z uwzględnieniem nagrań przesyłanych kanałem telefonicznym. Wynik prezentowany jest w aplikacji
dostępnej z poziomu przeglądarki.

## Struktura repozytorium

| Katalog | Zawartość |
|---|---|
| `src/` | kod źródłowy: przetwarzanie sygnału, cechy, model, przygotowanie nagrania wspólne dla uczenia i aplikacji |
| `backend/` | serwer aplikacji (FastAPI) |
| `frontend/` | interfejs aplikacji w przeglądarce (React + Vite) |
| `configs/` | pliki konfiguracyjne eksperymentów i aplikacji (YAML) |
| `scripts/` | skrypty: przygotowanie danych, uczenie, ocena modelu, testy aplikacji |
| `tests/` | testy automatyczne |
| `figures/` | wykresy i rysunki wykorzystywane w pracy |
| `data/` | zbiory danych (poza repozytorium) |
| `experiments/` | wyniki eksperymentów (poza repozytorium); w repozytorium jest tylko plik modelu końcowego `experiments/svm/svm_trim_kanal.joblib` |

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

## Aplikacja

Aplikacja przyjmuje plik z nagraniem (wav, mp3, flac, m4a, ogg, webm), dzieli mowę na okna 1 s
i pokazuje ocenę każdego okna na osi czasu oraz werdykt dla całego nagrania.

Plik modelu końcowego jest w repozytorium: `experiments/svm/svm_trim_kanal.joblib`
(ścieżkę można zmienić w `configs/app.yaml`). Wczytuje się poprawnie tylko z biblioteką scikit-learn 1.9.1,
dlatego aplikacja korzysta z `requirements-app.txt`, w którym wersje bibliotek są przypięte.

### Uruchomienie w Dockerze (zalecane)

Wymagania: Docker z Docker Compose.

```bash
docker compose up --build
```

Aplikacja działa pod adresem http://127.0.0.1:8000, a dokumentacja API pod http://127.0.0.1:8000/docs.
Obraz jest budowany dla procesorów x86_64 (biblioteka praat-parselmouth nie ma gotowych paczek dla Linuksa
na procesorach ARM). Na komputerach z procesorem ARM, np. Mac z Apple Silicon, Docker uruchamia go
przez emulację, więc analiza trwa kilka razy dłużej niż bez Dockera.

### Uruchomienie bez Dockera

Wymagania: Python 3.13, ffmpeg, Node.js 20 lub nowszy.

```bash
pip install -r requirements-app.txt
cd frontend && npm install && npm run build && cd ..
python -m backend
```

Podczas pracy nad interfejsem wygodniej uruchomić dwa serwery: `python -m backend` oraz
`cd frontend && npm run dev` (strona pod http://localhost:5173, zapytania `/api` trafiają do backendu).

### Analiza nagrania z terminala

```bash
python -m scripts.analyze_recording nagranie.mp3          # czytelne podsumowanie
python -m scripts.analyze_recording nagranie.mp3 --json   # pełny wynik, jak dla przeglądarki
```

## Źródła danych i metody

Repozytorium nie zawiera nagrań ze zbiorów danych. Należy je pobrać od ich autorów.

- **Metoda** (okna 1 s, 11 cech głosu i widma, SVM, głosowanie okien): J. Warzych, M. Łuczyński,
  „Wykorzystanie uczenia maszynowego na obiektywnych parametrach akustycznych”, XXI Sympozjum Nowości
  w Technice Audio i Wideo, Wrocław, 2026. Cechy są liczone tak samo jak w kodzie autorów
  (`src/window_features.py`).
- **ASVspoof 2019 LA** (uczenie i ocena): X. Wang i in., „ASVspoof 2019: A large-scale public database
  of synthesized, converted and replayed speech”, Computer Speech & Language, t. 64, 2020.
  Zbiór: https://doi.org/10.7488/ds/2555, licencja Open Data Commons Attribution (ODC-By).
  Model `experiments/svm/svm_trim_kanal.joblib` nauczono na nagraniach z tego zbioru.
- **In-the-Wild** (tylko ocena): N. M. Müller i in., „Does Audio Deepfake Detection Generalize?”,
  Interspeech 2022. Zbiór: https://huggingface.co/datasets/mueller91/In-The-Wild.
