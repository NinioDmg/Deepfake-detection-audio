# Obraz aplikacji: backend FastAPI + zbudowany frontend React + ffmpeg.
# Budowanie i uruchomienie: docker compose up --build (plik modelu podpinany z experiments/svm/)

# Etap 1: zbudowanie frontendu (Node potrzebny tylko tutaj, nie trafia do obrazu końcowego)
FROM node:22-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Etap 2: serwer w Pythonie
FROM python:3.13-slim
# ffmpeg dekoduje przesłane nagrania (wav, mp3, m4a, webm...)
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-app.txt ./
RUN pip install --no-cache-dir -r requirements-app.txt
COPY configs/ configs/
COPY src/ src/
COPY backend/ backend/
COPY --from=frontend /frontend/dist frontend/dist

EXPOSE 8000
# 0.0.0.0, żeby serwer był widoczny spoza kontenera
CMD ["python", "-m", "backend", "--host", "0.0.0.0", "--port", "8000"]
