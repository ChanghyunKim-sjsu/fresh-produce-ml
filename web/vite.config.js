import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

// In development the Python server runs on port 8000; in production it serves
// the built files itself, so the page always calls the same origin.
const API = 'http://localhost:8000';

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: Object.fromEntries(
      ['/predict', '/metrics', '/models', '/health', '/figures'].map((path) => [path, API]),
    ),
    fs: { allow: ['..'] }, // the About page reads a file in ../docs
  },
});
