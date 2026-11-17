import { decimal } from "../format.js";

// Czytelniejsze nazwy formatów i kodeków zwracanych przez ffprobe
const FORMAT_NAMES = {
  "matroska,webm": "webm",
  "mov,mp4,m4a,3gp,3g2,mj2": "mp4 / m4a",
};
const CODEC_NAMES = {
  pcm_s16le: "PCM 16 bit",
  pcm_s24le: "PCM 24 bit",
  pcm_f32le: "PCM 32 bit (float)",
  pcm_alaw: "G.711 A-law",
  pcm_mulaw: "G.711 µ-law",
  gsm: "GSM",
  flac: "FLAC",
  mp3: "MP3",
  aac: "AAC",
  opus: "Opus",
  vorbis: "Vorbis",
};

function formatName(format) {
  if (FORMAT_NAMES[format]) return FORMAT_NAMES[format];
  return format;
}

function codecName(codec) {
  if (CODEC_NAMES[codec]) return CODEC_NAMES[codec];
  return codec;
}

function channelsText(channels) {
  if (channels === 1) return "mono";
  if (channels === 2) return "stereo";
  return `${channels} kanałów`;
}

// Parametry nagrania odczytane i zmierzone na serwerze
export default function SignalInfo({ result }) {
  const r = result.recording;

  let sampling = "-";
  if (r.sample_rate !== null) {
    sampling = `${r.sample_rate.toLocaleString("pl-PL")} Hz, ${channelsText(r.channels)}`;
  }
  let bandwidth = "-";
  if (r.bandwidth_hz !== null) {
    bandwidth = `ok. ${decimal(r.bandwidth_hz / 1000, 1)} kHz`;
  }
  let peak = "-";
  if (r.peak_dbfs !== null) {
    peak = `${decimal(r.peak_dbfs, 1)} dBFS`;
  }

  return (
    <div className="signal-info">
      <h2>Parametry nagrania</h2>
      <dl>
        <dt>Format</dt>
        <dd>
          {formatName(r.format)} ({codecName(r.codec)})
        </dd>
        <dt>Próbkowanie</dt>
        <dd>{sampling}</dd>
        <dt>Długość</dt>
        <dd>{decimal(r.duration_s, 1)} s</dd>
        <dt>Mowa po przycięciu ciszy</dt>
        <dd>
          {decimal(r.speech_start_s, 2)}–{decimal(r.speech_end_s, 2)} s
        </dd>
        <dt>Pasmo mowy</dt>
        <dd>{bandwidth}</dd>
        <dt>Poziom szczytowy</dt>
        <dd>{peak}</dd>
        <dt>Czas analizy</dt>
        <dd>{decimal(result.processing_time_s, 2)} s</dd>
      </dl>
    </div>
  );
}
