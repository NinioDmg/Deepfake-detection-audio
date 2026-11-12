import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Podczas pracy (npm run dev) zapytania /api/... trafiają do backendu FastAPI na porcie 8000
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8000",
    },
  },
});
