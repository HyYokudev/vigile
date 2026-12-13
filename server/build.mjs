import esbuild from 'esbuild';
import fs from 'node:fs';
import path from 'node:path';

const outDir = path.resolve(process.cwd(), 'dist-server');
fs.mkdirSync(outDir, { recursive: true });

await esbuild.build({
  entryPoints: ['server.ts'],
  bundle: true,
  platform: 'node',
  format: 'esm',
  target: 'node20',
  outfile: path.join(outDir, 'server.mjs'),
  external: ['vite', 'tsx', 'electron', '@tailwindcss/vite', '@vitejs/plugin-react'],
  banner: {
    js: [
      "import { createRequire as __vigileCreateRequire } from 'node:module';",
      'const require = __vigileCreateRequire(import.meta.url);',
    ].join(' '),
  },
  logLevel: 'info',
});
