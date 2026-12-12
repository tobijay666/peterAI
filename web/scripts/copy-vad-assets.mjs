// Copies the voice-activity-detection model, its audio worklet and the ONNX
// runtime wasm into public/vad/ so they are served locally (no CDN at runtime).
import { copyFileSync, mkdirSync, existsSync, rmSync } from 'node:fs';
import { join } from 'node:path';

const out = join('public', 'vad');
mkdirSync(out, { recursive: true });
const files = [
  ['node_modules/@ricky0123/vad-web/dist', 'vad.worklet.bundle.min.js'],
  ['node_modules/@ricky0123/vad-web/dist', 'silero_vad_v5.onnx'],
  ['node_modules/onnxruntime-web/dist', 'ort-wasm-simd-threaded.wasm'],
  ['node_modules/onnxruntime-web/dist', 'ort-wasm-simd-threaded.mjs'],
];
let n = 0;
for (const [dir, f] of files) {
  const src = join(dir, f);
  if (!existsSync(src)) { console.warn(`[vad] missing ${src}`); continue; }
  copyFileSync(src, join(out, f));
  n++;
}
rmSync(join(out, 'silero_vad_legacy.onnx'), { force: true });   // only the v5 model is used
console.log(`[vad] copied ${n}/${files.length} assets to ${out}`);
