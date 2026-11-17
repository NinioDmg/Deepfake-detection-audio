import { decimal } from "../format.js";

// Wymiary rysunku w jednostkach SVG; rysunek skaluje się do szerokości strony
const WIDTH = 1000;
const WAVE_TOP = 8;
const WAVE_HEIGHT = 100;
const AXIS_Y = WAVE_TOP + WAVE_HEIGHT;
const HEIGHT = AXIS_Y + 28;

const STATUS_LABELS = {
  fake: "podobne do mowy syntetycznej",
  real: "podobne do mowy naturalnej",
  no_voice: "brak mowy dźwięcznej",
  error: "nie udało się ocenić",
};

// Odstęp między podziałkami osi czasu, zależny od długości nagrania
function tickStep(duration) {
  if (duration <= 10) return 1;
  if (duration <= 30) return 5;
  if (duration <= 120) return 10;
  return 30;
}

// Oś czasu: okna w kolorach według oceny modelu, przebieg sygnału i kursor odtwarzania
export default function Timeline({ result, currentTime, onSeek }) {
  const recording = result.recording;
  const duration = recording.duration_s;

  // położenie na rysunku odpowiadające danej chwili nagrania
  function x(seconds) {
    return (seconds / duration) * WIDTH;
  }

  // przebieg: jedna pionowa kreska na każdą wartość obwiedni, symetrycznie wokół środka
  const middle = WAVE_TOP + WAVE_HEIGHT / 2;
  const bars = [];
  for (let i = 0; i < result.waveform.length; i++) {
    const barX = ((i + 0.5) / result.waveform.length) * WIDTH;
    const half = (result.waveform[i] * WAVE_HEIGHT) / 2;
    bars.push(<line key={i} x1={barX} x2={barX} y1={middle - half} y2={middle + half} className="wave" />);
  }

  // okna oceny; kliknięcie okna odtwarza nagranie od jego początku
  const windows = [];
  for (let i = 0; i < result.windows.length; i++) {
    const w = result.windows[i];
    windows.push(
      <rect
        key={i}
        x={x(w.start_s)}
        y={WAVE_TOP}
        width={x(w.end_s) - x(w.start_s)}
        height={WAVE_HEIGHT}
        className={"window window--" + w.status}
        onClick={() => onSeek(w.start_s)}
      >
        <title>
          {decimal(w.start_s, 2)}–{decimal(w.end_s, 2)} s: {STATUS_LABELS[w.status]}
        </title>
      </rect>
    );
  }

  // podziałka osi czasu
  const ticks = [];
  const step = tickStep(duration);
  for (let t = 0; t <= duration; t += step) {
    // podpisy przy krawędziach wyrównane do brzegu, żeby nie zostały ucięte
    let anchor = "middle";
    if (x(t) < 20) anchor = "start";
    if (x(t) > WIDTH - 20) anchor = "end";
    ticks.push(
      <g key={t}>
        <line x1={x(t)} x2={x(t)} y1={AXIS_Y} y2={AXIS_Y + 6} className="tick" />
        <text x={x(t)} y={AXIS_Y + 20} textAnchor={anchor} className="tick-label">
          {t} s
        </text>
      </g>
    );
  }

  return (
    <div className="timeline">
      {/* na wąskim ekranie oś czasu przewija się w bok wewnątrz tej ramki */}
      <div className="timeline-scroll">
        <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="img" aria-label="Oś czasu nagrania z oceną każdego okna">
          <defs>
            {/* ukośne kreski oznaczające ciszę pominiętą w analizie */}
            <pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <line x1="0" y1="0" x2="0" y2="8" className="hatch-line" />
            </pattern>
          </defs>

          <rect x={0} y={WAVE_TOP} width={x(recording.speech_start_s)} height={WAVE_HEIGHT} fill="url(#hatch)" />
          <rect
            x={x(recording.speech_end_s)}
            y={WAVE_TOP}
            width={WIDTH - x(recording.speech_end_s)}
            height={WAVE_HEIGHT}
            fill="url(#hatch)"
          />
          {windows}
          {bars}
          <line x1={0} x2={WIDTH} y1={AXIS_Y} y2={AXIS_Y} className="axis" />
          {ticks}
          <line x1={x(currentTime)} x2={x(currentTime)} y1={WAVE_TOP - 4} y2={AXIS_Y} className="cursor" />
        </svg>
      </div>

      <ul className="legend">
        <li>
          <span className="swatch swatch--fake" /> podobne do mowy syntetycznej
        </li>
        <li>
          <span className="swatch swatch--real" /> podobne do mowy naturalnej
        </li>
        <li>
          <span className="swatch swatch--no_voice" /> brak mowy dźwięcznej
        </li>
        <li>
          <span className="swatch swatch--silence" /> cisza pominięta w analizie
        </li>
      </ul>
      <p className="hint">Kliknij fragment na osi czasu, aby go odsłuchać.</p>
    </div>
  );
}
