import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// /api is proxied to the FastAPI service: uvicorn on :8000 locally, or the "api" container (VITE_API_PROXY).
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": process.env.VITE_API_PROXY || "http://127.0.0.1:8000" } },
  preview: { proxy: { "/api": process.env.VITE_API_PROXY || "http://127.0.0.1:8000" } }
});
