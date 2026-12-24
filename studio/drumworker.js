/* The AI drum split (DrumSep, a Hybrid Demucs): STFT (JS) -> network (onnxruntime-web) -> iSTFT (JS), one 10 s chunk at a
   time. The maths follows demucs/hdemucs.py (_spec / _ispec: Hann window, n_fft 4096, hop 1024, normalised). */
'use strict';
const N = 4096, HOP = 1024, BINS = N / 2, CHUNK = 441000, FRAMES = Math.ceil(CHUNK / HOP), PAD = HOP / 2 * 3, SOURCES = 4;
const cos = new Float64Array(N / 2), sin = new Float64Array(N / 2), rev = new Uint16Array(N), win = new Float64Array(N);
for (let i = 0; i < N / 2; i++) { cos[i] = Math.cos(2 * Math.PI * i / N); sin[i] = Math.sin(2 * Math.PI * i / N); }
for (let i = 1; i < N; i++) rev[i] = (rev[i >> 1] >> 1) | ((i & 1) * (N >> 1));
for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N);
function fft(re, im, sign) {
  for (let i = 0; i < N; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
  for (let size = 2; size <= N; size *= 2) {
    const half = size / 2, step = N / size;
    for (let k = 0, at = 0; k < half; k++, at += step) {
      const wr = cos[at], wi = sign * sin[at];
      for (let j = k; j < N; j += size) {
        const l = j + half, xr = re[l] * wr - im[l] * wi, xi = re[l] * wi + im[l] * wr;
        re[l] = re[j] - xr; im[l] = im[j] - xi; re[j] += xr; im[j] += xi;
      }
    }
  }
}
const re = new Float64Array(N), im = new Float64Array(N);
/* reflect a signal by `left` and `right` samples (as torch does) */
function reflect(x, left, right) {
  const n = x.length, out = new Float32Array(left + n + right);
  out.set(x, left);
  for (let i = 1; i <= left; i++) out[left - i] = x[i];
  for (let i = 1; i <= right; i++) out[left + n - 1 + i] = x[n - 1 - i];
  return out;
}
function spec(x) {                    // x: (2, CHUNK) flat -> [L_re, L_im, R_re, R_im][bin][frame]
  const prepare = (c) => reflect(reflect(x.subarray(c * CHUNK, (c + 1) * CHUNK), PAD, PAD + FRAMES * HOP - CHUNK), N / 2, N / 2);
  const L = prepare(0), R = prepare(1), P = BINS * FRAMES, out = new Float32Array(4 * P), s = 1 / Math.sqrt(N);
  for (let t = 0; t < FRAMES; t++) {
    const at0 = (t + 2) * HOP;                          // the first and last two frames are dropped
    for (let i = 0; i < N; i++) { re[i] = win[i] * L[at0 + i]; im[i] = win[i] * R[at0 + i]; }
    fft(re, im, -1);
    for (let k = 0; k < BINS; k++) {
      const m = (N - k) % N, at = k * FRAMES + t;
      out[at] = 0.5 * s * (re[k] + re[m]);
      out[P + at] = 0.5 * s * (im[k] - im[m]);
      out[2 * P + at] = 0.5 * s * (im[k] + im[m]);
      out[3 * P + at] = 0.5 * s * (re[m] - re[k]);
    }
  }
  return out;
}
const total = N + (FRAMES + 3) * HOP, norm = new Float64Array(total);
for (let t = 0; t < FRAMES + 4; t++) for (let i = 0; i < N; i++) norm[t * HOP + i] += win[i] * win[i];
function ispec(z, wave) {             // z: (SOURCES, 4, BINS, FRAMES), wave: (SOURCES, 2, CHUNK) added in place
  const P = BINS * FRAMES, s = 1 / Math.sqrt(N), L = new Float64Array(total), R = new Float64Array(total);
  for (let src = 0; src < SOURCES; src++) {
    L.fill(0); R.fill(0);
    const b = src * 4 * P;
    for (let t = 0; t < FRAMES; t++) {
      re.fill(0); im.fill(0);
      for (let k = 0; k < BINS; k++) {
        const at = b + k * FRAMES + t, edge = k === 0;
        const lr = z[at], li = edge ? 0 : z[at + P], rr = z[at + 2 * P], ri = edge ? 0 : z[at + 3 * P];
        re[k] = lr - ri; im[k] = li + rr;
        if (!edge) { re[N - k] = lr + ri; im[N - k] = rr - li; }
      }
      fft(re, im, 1);
      const to = (t + 2) * HOP;
      for (let i = 0; i < N; i++) { L[to + i] += s * win[i] * re[i]; R[to + i] += s * win[i] * im[i]; }
    }
    const from = N / 2 + PAD;
    for (let i = 0; i < CHUNK; i++) {
      wave[src * 2 * CHUNK + i] += L[from + i] / norm[from + i];
      wave[(src * 2 + 1) * CHUNK + i] += R[from + i] / norm[from + i];
    }
  }
}
let session = null;
async function selfContained(url) {                 // as in lstm.js: WebKit starts nested workers without the headers
  const res = await fetch(url);
  if (!res.ok) throw new Error('Could not load ' + url + ' (HTTP ' + res.status + ')');
  return URL.createObjectURL(new Blob([await res.text()], { type: 'text/javascript' }));
}
onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.op === 'init') {
      importScripts(m.base + 'vendor/ort/ort.wasm.min.js');
      const dir = m.base + 'vendor/ort/';
      const threads = typeof Worker === 'function' && self.crossOriginIsolated ? m.threads : 1;
      ort.env.wasm.wasmPaths = threads > 1 ? { mjs: await selfContained(dir + 'ort-wasm-simd-threaded.mjs'), wasm: dir + 'ort-wasm-simd-threaded.wasm' } : dir;
      ort.env.wasm.numThreads = threads;
      session = await ort.InferenceSession.create(new Uint8Array(m.model), { executionProviders: ['wasm'], graphOptimizationLevel: 'all', enableCpuMemArena: false, enableMemPattern: false });
      postMessage({ op: 'ready', threads });
    } else if (m.op === 'chunk') {
      const feeds = { mag: new ort.Tensor('float32', spec(m.x), [1, 4, BINS, FRAMES]), mix: new ort.Tensor('float32', m.x, [1, 2, CHUNK]) };
      const res = await session.run(feeds);
      const y = new Float32Array(res.wave.data);
      ispec(res.spec.data, y);
      postMessage({ op: 'chunk', id: m.id, y }, [y.buffer]);
    }
  } catch (err) { postMessage({ op: 'error', message: String((err && err.message) || err) }); }
};
