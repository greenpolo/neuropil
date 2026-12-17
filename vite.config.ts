import { defineConfig } from 'vite';
import pkg from './package.json' with { type: 'json' };

// dist/ holds the demo page, the self-mounting module it loads (named after the package) and
// circuit.bin from public/. The module fetches the circuit from beside itself, so a host page
// only needs those two files. Relative base: dist/ works from any folder.
export default defineConfig({
  base: './',
  build: {
    target: 'es2022',
    assetsDir: '',
    modulePreload: { polyfill: false },
    rollupOptions: { output: { entryFileNames: `${pkg.name}.js` } },
  },
});
