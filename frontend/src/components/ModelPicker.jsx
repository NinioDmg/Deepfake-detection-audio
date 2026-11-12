// Model analizy: przy jednym modelu tylko jego nazwa, przy kilku lista wyboru
export default function ModelPicker({ models, value, onChange, disabled }) {
  if (models.length === 0) {
    return null;
  }

  if (models.length === 1) {
    return (
      <p className="model">
        Model: {models[0].name} <span className="muted">· {models[0].description}</span>
      </p>
    );
  }

  return (
    <label className="model">
      Model:{" "}
      <select value={value} onChange={(event) => onChange(event.target.value)} disabled={disabled}>
        {models.map((model) => (
          <option key={model.id} value={model.id}>
            {model.name}
          </option>
        ))}
      </select>
    </label>
  );
}
