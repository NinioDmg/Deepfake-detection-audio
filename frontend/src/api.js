// Zapytania do backendu FastAPI (backend/main.py)

const CONNECTION_ERROR = "Nie można połączyć się z serwerem. Uruchom backend poleceniem: python -m backend";

// Wysyła zapytanie i zwraca odpowiedź JSON; błąd serwera zamienia na komunikat z pola detail
async function request(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    // fetch zgłasza błąd tylko wtedy, gdy serwer w ogóle nie odpowiedział
    throw new Error(CONNECTION_ERROR);
  }

  if (!response.ok) {
    let detail = null;
    try {
      const body = await response.json();
      detail = body.detail;
    } catch {
      // odpowiedź bez JSON, np. gdy Vite nie może przekazać zapytania do wyłączonego backendu
    }
    if (typeof detail === "string") {
      throw new Error(detail);
    }
    if (response.status >= 500) {
      throw new Error(CONNECTION_ERROR);
    }
    throw new Error(`Błąd zapytania (kod ${response.status}).`);
  }
  return response.json();
}

// Lista modeli i limity przesyłanych nagrań
export function fetchModels() {
  return request("/api/models");
}

// Wysyła nagranie do analizy wybranym modelem
export function analyzeRecording(file, modelId) {
  const form = new FormData();
  form.append("file", file);
  form.append("model", modelId);
  return request("/api/analyze", { method: "POST", body: form });
}
