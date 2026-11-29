// CephAI core: image preprocessing, model inference and landmark decoding.
// Mirrors dentaldx/landmarks.py exactly (OpenCV INTER_AREA resize + CLAHE) so the
// browser gives the same landmarks as the Python models that were evaluated.

export const LANDMARKS = ['Sella', 'Nasion', 'Orbitale', 'Porion', 'Point A (Subspinale)', 'Point B (Supramentale)',
  'Pogonion', 'Menton', 'Gnathion', 'Gonion', 'Lower incisor tip', 'Upper incisor tip', 'Upper lip', 'Lower lip',
  'Subnasale', 'Soft tissue pogonion', 'PNS', 'ANS', 'Articulare'];
export const SHORT = ['S', 'N', 'Or', 'Po', 'A', 'B', 'Pog', 'Me', 'Gn', 'Go', 'L1', 'U1', 'UL', 'LL', 'Sn', "Pog'", 'PNS', 'ANS', 'Ar'];
const IN_H = 448, IN_W = 352, STRIDE = 2, R_SCALE = 0.5, R_SIZE = 96;

// ---- OpenCV-compatible INTER_AREA downscale (uint8 -> uint8) ----
function areaWeights(srcN, dstN) {
  const scale = srcN / dstN, tabs = [];
  for (let d = 0; d < dstN; d++) {
    const f1 = d * scale, f2 = f1 + scale;
    const s1 = Math.ceil(f1), s2 = Math.floor(f2), list = [];
    const cellW = Math.min(scale, srcN - f1);
    if (s1 - f1 > 1e-3) list.push([s1 - 1, (s1 - f1) / cellW]);
    for (let s = s1; s < s2; s++) list.push([s, 1 / cellW]);
    if (f2 - s2 > 1e-3 && s2 < srcN) list.push([s2, Math.min(Math.min(f2 - s2, 1), cellW) / cellW]);
    tabs.push(list);
  }
  return tabs;
}
export function resizeArea(src, W, H, dw, dh) {
  const wx = areaWeights(W, dw), wy = areaWeights(H, dh);
  const tmp = new Float64Array(dw * H);
  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < dw; x++) { let s = 0; for (const [i, w] of wx[x]) s += src[row + i] * w; tmp[y * dw + x] = s; }
  }
  const out = new Uint8ClampedArray(dw * dh);
  for (let y = 0; y < dh; y++)
    for (let x = 0; x < dw; x++) { let s = 0; for (const [j, w] of wy[y]) s += tmp[j * dw + x] * w; out[y * dw + x] = rne(s); }
  return out;
}

// ---- OpenCV-compatible CLAHE (clipLimit 2.0, 8x8 tiles) ----
export function clahe(src, W, H, clipLimitF = 2.0, tiles = 8) {
  let ext = src, EW = W, EH = H;
  if (W % tiles || H % tiles) {           // pad bottom/right with BORDER_REFLECT_101, like OpenCV
    EW = W + tiles - (W % tiles); EH = H + tiles - (H % tiles);   // OpenCV pads both axes, even an already divisible one
    ext = new Uint8ClampedArray(EW * EH);
    const refl = (i, n) => (i < n ? i : 2 * n - 2 - i);  // BORDER_REFLECT_101
    for (let y = 0; y < EH; y++) for (let x = 0; x < EW; x++) ext[y * EW + x] = src[refl(y, H) * W + refl(x, W)];
  }
  const tw = EW / tiles, th = EH / tiles, total = tw * th;
  const clip = Math.max(1, Math.floor(clipLimitF * total / 256)), lutScale = 255 / total;
  const luts = new Uint8ClampedArray(tiles * tiles * 256);
  for (let ty = 0; ty < tiles; ty++) for (let tx = 0; tx < tiles; tx++) {
    const hist = new Int32Array(256);
    for (let y = ty * th; y < (ty + 1) * th; y++) for (let x = tx * tw; x < (tx + 1) * tw; x++) hist[ext[y * EW + x]]++;
    let clipped = 0;
    for (let i = 0; i < 256; i++) if (hist[i] > clip) { clipped += hist[i] - clip; hist[i] = clip; }
    const batch = Math.floor(clipped / 256); let residual = clipped - batch * 256;
    for (let i = 0; i < 256; i++) hist[i] += batch;
    if (residual) { const step = Math.max(Math.floor(256 / residual), 1); for (let i = 0; i < 256 && residual > 0; i += step, residual--) hist[i]++; }
    let sum = 0; const base = (ty * tiles + tx) * 256;
    for (let i = 0; i < 256; i++) { sum += hist[i]; luts[base + i] = rne(sum * lutScale); }
  }
  const out = new Uint8ClampedArray(W * H), itw = 1 / tw, ith = 1 / th;
  for (let y = 0; y < H; y++) {
    const tyf = y * ith - 0.5; let ty1 = Math.floor(tyf), ty2 = ty1 + 1; const ya = tyf - ty1, ya1 = 1 - ya;
    ty1 = Math.max(ty1, 0); ty2 = Math.min(ty2, tiles - 1);
    for (let x = 0; x < W; x++) {
      const txf = x * itw - 0.5; let tx1 = Math.floor(txf), tx2 = tx1 + 1; const xa = txf - tx1, xa1 = 1 - xa;
      tx1 = Math.max(tx1, 0); tx2 = Math.min(tx2, tiles - 1);
      const v = src[y * W + x];
      const r = (luts[(ty1 * tiles + tx1) * 256 + v] * xa1 + luts[(ty1 * tiles + tx2) * 256 + v] * xa) * ya1 +
                (luts[(ty2 * tiles + tx1) * 256 + v] * xa1 + luts[(ty2 * tiles + tx2) * 256 + v] * xa) * ya;
      out[y * W + x] = rne(r);
    }
  }
  return out;
}

const rne = v => { const f = Math.floor(v), d = v - f; return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1); };
const norm = v => (v / 255 - 0.45) / 0.25;

// heatmaps: Float32Array (n * h * w) for one item, channel k -> [x, y] sub-pixel in input px, peak
function decodeOne(hm, off, h, w) {
  let best = -Infinity, idx = 0;
  for (let i = 0; i < h * w; i++) if (hm[off + i] > best) { best = hm[off + i]; idx = i; }
  const y0 = Math.floor(idx / w), x0 = idx % w;
  let s = 0, sx = 0, sy = 0;
  for (let y = Math.max(0, y0 - 2); y < Math.min(h, y0 + 3); y++)
    for (let x = Math.max(0, x0 - 2); x < Math.min(w, x0 + 3); x++) {
      const p = Math.max(0, hm[off + y * w + x]); s += p; sx += p * x; sy += p * y;
    }
  const px = s > 0 ? sx / s : x0, py = s > 0 ? sy / s : y0;
  return [[(px + 0.5) * STRIDE - 0.5, (py + 0.5) * STRIDE - 0.5], best];
}

const pyRound = v => { const r = Math.round(v); return (Math.abs(v % 1) === 0.5 && r % 2 !== 0) ? r - 1 : r; };

/**
 * gray: Uint8 grayscale full-size image (W*H). ort: onnxruntime-web module. sessions: {coarse, refine}.
 * Returns {points: [[x,y]...] in original pixels, confidence: [..], coarseConfidence: [..]}.
 */
export async function detectLandmarks(ort, sessions, gray, W, H) {
  // stage 1
  const { coarse, cconf } = await coarseStage(ort, sessions, gray, W, H);
  return refineStage(ort, sessions, gray, W, H, coarse, cconf);
}

async function coarseStage(ort, sessions, gray, W, H) {
  const small = clahe(resizeArea(gray, W, H, IN_W, IN_H), IN_W, IN_H);
  const x = new Float32Array(3 * IN_H * IN_W);
  for (let i = 0; i < IN_H * IN_W; i++) { const v = norm(small[i]); x[i] = v; x[i + IN_H * IN_W] = v; x[i + 2 * IN_H * IN_W] = v; }
  const o1 = await sessions.coarse.run({ x: new ort.Tensor('float32', x, [1, 3, IN_H, IN_W]) });
  const hm = o1.hm.data, h = IN_H / STRIDE, w = IN_W / STRIDE, n = 19;
  const sx = W / IN_W, sy = H / IN_H, coarse = [], cconf = [];
  for (let k = 0; k < n; k++) { const [p, pk] = decodeOne(hm, k * h * w, h, w); coarse.push([p[0] * sx, p[1] * sy]); cconf.push(pk); }
  return { coarse, cconf };
}

async function refineStage(ort, sessions, gray, W, H, coarse, cconf) {
  const n = 19;
  // stage 2: refine each point on a 96x96 patch at half resolution
  const RW = Math.floor(W * R_SCALE), RH = Math.floor(H * R_SCALE);
  const r = clahe(resizeArea(gray, W, H, RW, RH), RW, RH);
  const P = new Float32Array(n * 3 * R_SIZE * R_SIZE), corners = [];
  for (let k = 0; k < n; k++) {
    const x0 = pyRound(coarse[k][0] * R_SCALE) - R_SIZE / 2, y0 = pyRound(coarse[k][1] * R_SCALE) - R_SIZE / 2;
    corners.push([x0, y0]);
    const base = k * 3 * R_SIZE * R_SIZE;
    for (let yy = 0; yy < R_SIZE; yy++) for (let xx = 0; xx < R_SIZE; xx++) {
      const X = x0 + xx, Y = y0 + yy;
      const v = (X >= 0 && Y >= 0 && X < RW && Y < RH) ? norm(r[Y * RW + X]) : (0 - 0.45) / 0.25;
      const i = yy * R_SIZE + xx;
      P[base + i] = v; P[base + R_SIZE * R_SIZE + i] = v; P[base + 2 * R_SIZE * R_SIZE + i] = v;
    }
  }
  const o2 = await sessions.refine.run({ x: new ort.Tensor('float32', P, [n, 3, R_SIZE, R_SIZE]) });
  const hm2 = o2.hm.data, h2 = R_SIZE / 2, per = n * h2 * h2, points = [], conf = [];
  for (let k = 0; k < n; k++) {
    const [p, pk] = decodeOne(hm2, k * per + k * h2 * h2, h2, h2);
    points.push([(corners[k][0] + p[0]) / R_SCALE, (corners[k][1] + p[1]) / R_SCALE]); conf.push(pk);
  }
  return { points, confidence: conf, coarseConfidence: cconf, coarsePoints: coarse };
}

const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
function variant(gray, W, H, flip, invert) {
  if (!flip && !invert) return gray;
  const out = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const v = gray[y * W + (flip ? W - 1 - x : x)]; out[y * W + x] = invert ? 255 - v : v;
  }
  return out;
}

/**
 * Real-world X-rays come facing left or right, and sometimes as negatives (bone dark).
 * Try each orientation/polarity with the fast first stage, keep the one the model is most
 * confident about, then refine. Points are returned in the ORIGINAL image's coordinates.
 */
export async function detectBest(ort, sessions, gray, W, H, onStatus) {
  const variants = [[false, false], [true, false], [false, true], [true, true]];
  let best = null;
  for (const [flip, invert] of variants) {
    const g = variant(gray, W, H, flip, invert);
    const { coarse, cconf } = await coarseStage(ort, sessions, g, W, H);
    const score = mean(cconf);
    if (!best || score > best.score) best = { flip, invert, g, coarse, cconf, score };
    if (score > 0.6) break;                 // clearly a good read: no need to try the rest
  }
  onStatus && onStatus('Refining landmarks…');
  const r = await refineStage(ort, sessions, best.g, W, H, best.coarse, best.cconf);
  if (best.flip) for (const arr of [r.points, r.coarsePoints]) for (const p of arr) p[0] = W - 1 - p[0];
  return { ...r, flipped: best.flip, inverted: best.invert, score: best.score };
}
