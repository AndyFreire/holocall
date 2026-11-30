import { defineConfig } from 'vite';
import basicSsl from '@vitejs/plugin-basic-ssl';

export default defineConfig(({ mode }) => ({
  // GitHub Pages serves the site from /<repo-name>/; the deploy workflow sets BASE_PATH.
  base: process.env.BASE_PATH || '/',

  // `npm run dev:lan` serves over HTTPS on your Wi-Fi so a phone or a second
  // computer can join (browsers only allow the camera on https:// or localhost).
  plugins: mode === 'lan' ? [basicSsl()] : [],

  server: { port: 5174 },

  worker: { format: 'es' },

  build: {
    target: 'es2022',
    // Three.js and the (optional) ONNX runtime are big. That's expected.
    chunkSizeWarningLimit: 1500,
  },
}));
