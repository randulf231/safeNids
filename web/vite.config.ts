import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The Python API runs on :8000; the dev server forwards /api there.
// `vite build --mode pages` makes the static GitHub Pages build: served under /safeNids/, and
// .env.pages turns on static mode (data read from public/api-static instead of the API).
export default defineConfig(({ mode }) => ({
  base: mode === "pages" ? "/safeNids/" : "/",
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
}));
