import SignalInfo from "./SignalInfo.jsx";
import Timeline from "./Timeline.jsx";

// Wynik analizy: werdykt, udział podejrzanych fragmentów, oś czasu, parametry nagrania i ostrzeżenia
export default function ResultSummary({ result, currentTime, onSeek, onReset }) {
  const summary = result.summary;
  // decision: fake, real albo null (nie można ocenić); od niej zależy kolor werdyktu
  let verdictClass = "verdict verdict--unknown";
  if (summary.decision !== null) {
    verdictClass = "verdict verdict--" + summary.decision;
  }
  let fragments = "fragmentów";
  if (summary.voiced_windows === 1) {
    fragments = "fragmentu";
  }

  return (
    <section className="card result" aria-live="polite">
      <p className={verdictClass}>{summary.verdict}</p>

      {summary.score !== null && (
        <p>
          Model uznał {summary.fake_windows} z {summary.voiced_windows} {fragments} mowy (
          {Math.round(summary.score * 100)}%) za podobne do mowy syntetycznej. Udział podejrzanych fragmentów:{" "}
          {summary.band}.
        </p>
      )}

      <Timeline result={result} currentTime={currentTime} onSeek={onSeek} />

      {result.warnings.length > 0 && (
        <ul className="warnings">
          {result.warnings.map((warning) => (
            <li key={warning}>{warning}</li>
          ))}
        </ul>
      )}

      <SignalInfo result={result} />

      <p className="note">{result.note}</p>

      <button className="button button--secondary" onClick={onReset}>
        Nowe nagranie
      </button>
    </section>
  );
}
