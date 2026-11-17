// Formatowanie liczb do wyświetlenia na stronie (przecinek dziesiętny)

// Liczba z podaną liczbą miejsc po przecinku, np. decimal(3.84, 1) -> "3,8"
export function decimal(value, digits) {
  return value.toFixed(digits).replace(".", ",");
}

// Rozmiar pliku w B, KB albo MB
export function formatSize(bytes) {
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${Math.round(bytes / 1024)} KB`;
  }
  return `${decimal(bytes / 1024 / 1024, 1)} MB`;
}
