import { useRef, useState } from "react";

// Formaty audio oraz kontenery, które przeglądarki opisują czasem jako wideo
const ACCEPT = "audio/*,.webm,.mp4,.m4a,.ogg,.opus";

// Pole „przeciągnij plik albo kliknij”; wybrany plik przekazuje do funkcji onFile
export default function FileDrop({ onFile, disabled, maxFileMb }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  function openPicker() {
    if (!disabled) {
      inputRef.current.click();
    }
  }

  function handleKeyDown(event) {
    // pole działa też z klawiatury (Enter albo spacja), jak zwykły przycisk
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      openPicker();
    }
  }

  function handleDragOver(event) {
    // bez preventDefault przeglądarka nie pozwoliłaby upuścić pliku
    event.preventDefault();
    setDragging(true);
  }

  function handleDrop(event) {
    // bez preventDefault przeglądarka otworzyłaby plik w nowej karcie
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer.files[0];
    if (file && !disabled) {
      onFile(file);
    }
  }

  function handleChange(event) {
    const file = event.target.files[0];
    if (file) {
      onFile(file);
    }
    // wyczyszczenie pola pozwala wybrać ten sam plik jeszcze raz
    event.target.value = "";
  }

  let className = "drop";
  if (dragging) className += " drop--active";
  if (disabled) className += " drop--disabled";

  return (
    <div
      className={className}
      role="button"
      tabIndex={0}
      aria-disabled={disabled}
      onClick={openPicker}
      onKeyDown={handleKeyDown}
      onDragOver={handleDragOver}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
    >
      <p className="drop-title">Przeciągnij nagranie tutaj</p>
      <p>albo kliknij, aby wybrać plik</p>
      <p className="hint">
        wav, mp3, flac, m4a, ogg, webm{maxFileMb !== null && ` · do ${maxFileMb} MB`}
      </p>
      <input ref={inputRef} type="file" accept={ACCEPT} onChange={handleChange} hidden />
    </div>
  );
}
