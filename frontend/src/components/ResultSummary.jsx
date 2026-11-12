// Wynik analizy: werdykt, udział podejrzanych fragmentów, ostrzeżenia i uwaga o ograniczeniach modelu
export default function ResultSummary({ result, onReset }) {
  const summary = result.summary;
  // decision: fake, real albo null (nie można ocenić); od niej zależy kolor werdyktu
  const verdictClass = "verdict verdict--" + (summary.decision === null ? "unknown" : summary.decision);

  return (
    <section className="card result" aria-live="polite">
      <p className={verdictClass}>{summary.verdict}</p>

      {summary.score !== null && (
        <p>
          Model uznał {summary.fake_windows} z {summary.voiced_windows}{" "}
          {summary.voiced_windows === 1 ? "fragmentu" : "fragmentów"} mowy ({Math.round(summary.score * 100)}%) za
          podobne do mowy syntetycznej. Udział podejrzanych fragmentów: {summary.band}.
        </p>
      )}

      {result.warnings.length > 0 && (
        <ul className="warnings">
          {result.warnings.map((warning) => (
            <li key={warning}>{warning}</li>
          ))}
        </ul>
      )}

      <p className="note">{result.note}</p>

      <button className="button button--secondary" onClick={onReset}>
        Nowe nagranie
      </button>
    </section>
  );
}
