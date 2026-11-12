// Punkt wejścia: React rysuje aplikację wewnątrz elementu <div id="root"> z index.html
import { createRoot } from "react-dom/client";
import App from "./App.jsx";
import "./styles.css";

createRoot(document.getElementById("root")).render(<App />);
