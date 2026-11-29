// Runs the AI in a background thread so the page stays smooth.
import * as ort from '../vendor/ort.wasm.min.mjs';
import { detectLandmarks } from './ceph-core.js';

ort.env.wasm.wasmPaths = new URL('../vendor/', import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

let sessions = null;
async function load() {
  if (sessions) return sessions;
  const base = new URL('../models/', import.meta.url).href;
  const opt = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  post('status', 'Loading AI models…');
  const [coarse, refine] = await Promise.all([
    ort.InferenceSession.create(base + 'coarse.onnx', opt),
    ort.InferenceSession.create(base + 'refine.onnx', opt),
  ]);
  sessions = { coarse, refine };
  return sessions;
}
function post(type, data) { self.postMessage({ type, data }); }

self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'warmup') { await load(); post('ready'); return; }
    if (data.type === 'analyse') {
      const s = await load();
      post('status', 'Locating 19 landmarks…');
      const r = await detectLandmarks(ort, s, new Uint8Array(data.gray), data.width, data.height);
      post('result', r);
    }
  } catch (e) { post('error', String(e && e.message || e)); }
};
