// Copies MediaPipe's vision WASM runtime from node_modules into public/ so the face
// monitor works offline (no CDN). Runs automatically before `npm run dev` / `build`.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const src = path.join(root, 'node_modules', '@mediapipe', 'tasks-vision', 'wasm');
const dest = path.join(root, 'public', 'mediapipe', 'wasm');

if (!fs.existsSync(src)) {
  console.warn('[mediapipe] @mediapipe/tasks-vision not installed; face landmarks disabled.');
  process.exit(0);
}
fs.mkdirSync(dest, { recursive: true });
let copied = 0;
for (const name of fs.readdirSync(src)) {
  const from = path.join(src, name);
  const to = path.join(dest, name);
  const fresh = fs.existsSync(to) && fs.statSync(to).size === fs.statSync(from).size;
  if (!fresh) {
    fs.copyFileSync(from, to);
    copied++;
  }
}
console.log(`[mediapipe] wasm ready in public/mediapipe/wasm (${copied} file(s) updated)`);
