import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

const backendTarget = process.env.VITE_BACKEND_URL || 'http://127.0.0.1:8000';

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/status': backendTarget,
      '/history': backendTarget,
      '/settings': backendTarget,
      '/stream': backendTarget,
      '/start-session': backendTarget,
      '/reset-session': backendTarget,
      '/save-session': backendTarget,
      '/health': backendTarget,
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
});
