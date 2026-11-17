import { useEffect, useRef, useState } from "react";
import { analyzeRecording, fetchModels } from "./api.js";
import FileDrop from "./components/FileDrop.jsx";
import ModelPicker from "./components/ModelPicker.jsx";
import ResultSummary from "./components/ResultSummary.jsx";
import { formatSize } from "./format.js";

export default function App() {
  const [models, setModels] = useState([]);
  const [limits, setLimits] = useState(null);
  const [modelId, setModelId] = useState("svm");
  const [file, setFile] = useState(null);
  // adres, pod którym przeglądarka odtwarza wybrany plik prosto z dysku
  const [audioUrl, setAudioUrl] = useState(null);
  // aktualny czas odtwarzania w sekundach (do kursora na osi czasu)
  const [currentTime, setCurrentTime] = useState(0);
  // stan aplikacji: start, ready (plik wybrany), analyzing, done (wynik), error
  const [status, setStatus] = useState("start");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  // odwołanie do odtwarzacza, żeby oś czasu mogła go przewijać
  const audioRef = useRef(null);

  // lista modeli i limity pobierane raz, przy otwarciu strony
  useEffect(() => {
    fetchModels()
      .then((data) => {
        setModels(data.models);
        setLimits(data.limits);
        if (data.models.length > 0) {
          setModelId(data.models[0].id);
        }
      })
      .catch((err) => {
        setError(err.message);
        setStatus("error");
      });
  }, []);

  // zwalnia adres poprzedniego pliku i ustawia nowy (albo żaden)
  function changeAudio(newFile) {
    if (audioUrl !== null) {
      URL.revokeObjectURL(audioUrl);
    }
    if (newFile === null) {
      setAudioUrl(null);
    } else {
      setAudioUrl(URL.createObjectURL(newFile));
    }
    setCurrentTime(0);
  }

  function chooseFile(newFile) {
    setResult(null);
    // za duży plik odrzucamy od razu, bez wysyłania na serwer
    if (limits !== null && newFile.size > limits.max_file_mb * 1024 * 1024) {
      setFile(null);
      changeAudio(null);
      setError(`Plik jest za duży (limit ${limits.max_file_mb} MB).`);
      setStatus("error");
      return;
    }
    setFile(newFile);
    changeAudio(newFile);
    setError("");
    setStatus("ready");
  }

  async function analyze() {
    setStatus("analyzing");
    setError("");
    try {
      const data = await analyzeRecording(file, modelId);
      setResult(data);
      setStatus("done");
    } catch (err) {
      setError(err.message);
      setStatus("error");
    }
  }

  // odtwarza nagranie od podanej chwili (kliknięcie okna na osi czasu)
  function playFrom(seconds) {
    audioRef.current.currentTime = seconds;
    audioRef.current.play();
  }

  function reset() {
    setFile(null);
    changeAudio(null);
    setResult(null);
    setError("");
    setStatus("start");
  }

  const analyzing = status === "analyzing";
  let maxFileMb = null;
  if (limits !== null) {
    maxFileMb = limits.max_file_mb;
  }

  return (
    <div className="page">
      <header className="header">
        <h1>Wykrywanie deepfake audio</h1>
        <p className="lead">Sprawdź, czy nagranie mowy jest naturalne, czy wygenerowane syntetycznie.</p>
        <ModelPicker models={models} value={modelId} onChange={setModelId} disabled={analyzing} />
      </header>

      <main>
        <section className="card">
          <FileDrop onFile={chooseFile} disabled={analyzing} maxFileMb={maxFileMb} />

          {file !== null && (
            <div className="file-row">
              <span className="file-name">
                {file.name} <span className="muted">({formatSize(file.size)})</span>
              </span>
              <button className="button" onClick={analyze} disabled={analyzing}>
                {analyzing ? "Analiza nagrania…" : "Analizuj"}
              </button>
            </div>
          )}

          {audioUrl !== null && (
            <audio
              ref={audioRef}
              className="player"
              src={audioUrl}
              controls
              onTimeUpdate={(event) => setCurrentTime(event.target.currentTime)}
            />
          )}

          {status === "error" && (
            <p className="error" role="alert">
              {error}
            </p>
          )}
        </section>

        {status === "done" && (
          <ResultSummary result={result} currentTime={currentTime} onSeek={playFrom} onReset={reset} />
        )}
      </main>

      <footer className="footer">
        Nagranie jest analizowane na serwerze i usuwane zaraz po analizie. Nic nie jest zapisywane.
      </footer>
    </div>
  );
}
