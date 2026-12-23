/* One SCNet worker: STFT (JS) -> network (onnxruntime-web + our LSTM kernel) -> iSTFT (JS), for one chunk at a time.
   The maths matches app/scnet.py: rectangular window, n_fft 4096, hop 1024, centred (reflect), normalised. */
'use strict';
const N_FFT = 4096, HOP = 1024, BINS = N_FFT / 2 + 1, CHUNK = 11 * 44100;
let pad = HOP - (CHUNK % HOP);
if (((CHUNK + pad) / HOP) % 2 === 0) pad += HOP;
const LEN = CHUNK + pad, FRAMES = LEN / HOP + 1, SRC = 4;
const cos = new Float64Array(N_FFT / 2), sin = new Float64Array(N_FFT / 2), rev = new Uint16Array(N_FFT);
for (let i = 0; i < N_FFT / 2; i++) { cos[i] = Math.cos(2 * Math.PI * i / N_FFT); sin[i] = Math.sin(2 * Math.PI * i / N_FFT); }
for (let i = 1; i < N_FFT; i++) rev[i] = (rev[i >> 1] >> 1) | ((i & 1) * (N_FFT >> 1));

function fft(re, im, sign) {          // in place, radix 2; sign -1 = forward, +1 = inverse (unscaled)
  for (let i = 0; i < N_FFT; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
  for (let size = 2; size <= N_FFT; size *= 2) {
    const half = size / 2, step = N_FFT / size;
    for (let i = 0; i < N_FFT; i += size) {
      for (let j = i, k = 0; j < i + half; j++, k += step) {
        const l = j + half, wr = cos[k], wi = sign * sin[k];
        const xr = re[l] * wr - im[l] * wi, xi = re[l] * wi + im[l] * wr;
        re[l] = re[j] - xr; im[l] = im[j] - xi; re[j] += xr; im[j] += xi;
      }
    }
  }
}
const re = new Float64Array(N_FFT), im = new Float64Array(N_FFT);

function reflect(ch) {                // (CHUNK) -> pad to LEN with zeros, then reflect n_fft/2 on both sides
  const h = N_FFT / 2, out = new Float32Array(LEN + N_FFT);
  out.set(ch, h);
  for (let i = 1; i <= h; i++) { out[h - i] = out[h + i]; out[h + LEN - 1 + i] = out[h + LEN - 1 - i]; }
  return out;
}
/* two real signals per complex FFT (left + right) */
function stft(x) {                    // x: (2, CHUNK) flat -> [L_re, L_im, R_re, R_im][bin][frame]
  const L = reflect(x.subarray(0, CHUNK)), R = reflect(x.subarray(CHUNK));
  const out = new Float32Array(4 * BINS * FRAMES), s = 1 / Math.sqrt(N_FFT);
  for (let t = 0; t < FRAMES; t++) {
    for (let i = 0; i < N_FFT; i++) { re[i] = L[t * HOP + i]; im[i] = R[t * HOP + i]; }
    fft(re, im, -1);
    for (let k = 0; k < BINS; k++) {
      const m = (N_FFT - k) % N_FFT, at = k * FRAMES + t;
      out[at] = 0.5 * s * (re[k] + re[m]);
      out[BINS * FRAMES + at] = 0.5 * s * (im[k] - im[m]);
      out[2 * BINS * FRAMES + at] = 0.5 * s * (im[k] + im[m]);
      out[3 * BINS * FRAMES + at] = 0.5 * s * (re[m] - re[k]);
    }
  }
  return out;
}
function istft(y) {                   // y: (SRC*4, BINS, FRAMES) -> (SRC, 2, CHUNK) flat
  const out = new Float32Array(SRC * 2 * CHUNK), total = (FRAMES - 1) * HOP + N_FFT, h = N_FFT / 2;
  const count = new Float64Array(total);
  for (let t = 0; t < FRAMES; t++) for (let i = 0; i < N_FFT; i++) count[t * HOP + i] += 1;
  const s = 1 / Math.sqrt(N_FFT);     // ortho inverse: sqrt(N) * (1/N) * sum
  const P = BINS * FRAMES;
  const L = new Float64Array(total), R = new Float64Array(total);
  for (let src = 0; src < SRC; src++) {
    L.fill(0); R.fill(0);
    const b = src * 4 * P;
    for (let t = 0; t < FRAMES; t++) {
      for (let k = 0; k < BINS; k++) {
        const at = b + k * FRAMES + t, edge = k === 0 || k === h;
        const lr = y[at], li = edge ? 0 : y[at + P], rr = y[at + 2 * P], ri = edge ? 0 : y[at + 3 * P];
        re[k] = lr - ri; im[k] = li + rr;
        if (!edge) { re[N_FFT - k] = lr + ri; im[N_FFT - k] = rr - li; }
      }
      fft(re, im, 1);
      for (let i = 0; i < N_FFT; i++) { L[t * HOP + i] += s * re[i]; R[t * HOP + i] += s * im[i]; }
    }
    for (let i = 0; i < CHUNK; i++) {
      out[src * 2 * CHUNK + i] = L[h + i] / count[h + i];
      out[(src * 2 + 1) * CHUNK + i] = R[h + i] / count[h + i];
    }
  }
  return out;
}

/* The network is cut at its LSTM layers (web/split_onnx.py): the pieces between run in onnxruntime-web, the LSTMs in
   our own kernel, which uses the threads far better. */
/* give a large buffer back now: left to the garbage collector, they pile up by hundreds of MB */
const sink = new MessageChannel().port1;
function release(a) {
  try { if (a.buffer.transfer) a.buffer.transfer(0); else sink.postMessage(null, [a.buffer]); } catch (e) { /* not ours to free */ }
}
let parts = null, lstm = null, header = null, needed = null;
async function load(m) {
  importScripts(m.base + 'vendor/ort/ort.wasm.min.js', m.base + 'lstm.js');
  const ortDir = m.base + 'vendor/ort/';
  ort.env.wasm.wasmPaths = m.threads > 1 ? { mjs: await selfContained(ortDir + 'ort-wasm-simd-threaded.mjs'), wasm: ortDir + 'ort-wasm-simd-threaded.wasm' } : ortDir;
  if (typeof Worker !== 'function') m.threads = 1;               // no workers inside workers (old Safari)
  ort.env.wasm.numThreads = m.threads;
  const size = new DataView(m.model).getUint32(0, true);
  header = JSON.parse(new TextDecoder().decode(new Uint8Array(m.model, 4, size)));
  const blob = new Uint8Array(m.model, 4 + size);
  parts = [];
  for (const p of header.parts) {
    parts.push(await ort.InferenceSession.create(blob.subarray(p.at[0], p.at[0] + p.at[1]),
      { executionProviders: ['wasm'], graphOptimizationLevel: 'all', enableCpuMemArena: false, enableMemPattern: false, extra: { session: { intra_op: { allow_spinning: '0' }, inter_op: { allow_spinning: '0' } } } }));
  }
  lstm = await createLstm(m.base, header.lstm, blob, m.threads);
  release(new Uint8Array(m.model));                             // both have their own copies of the weights
  /* what is still needed after each step, so that everything else can be dropped at once */
  const steps = header.parts.flatMap((p, i) => (i < header.lstm.length ? [p.inputs, [header.lstm[i].x]] : [p.inputs]));
  needed = steps.map((_, i) => new Set(steps.slice(i + 1).flat().concat('y')));
}
async function network(spec) {
  const values = new Map([['x', new ort.Tensor('float32', spec, [1, 4, BINS, FRAMES])]]);
  let step = 0;
  const drop = () => {
    const keep = needed[step++];
    for (const [k, t] of values) if (!keep.has(k)) { values.delete(k); release(t.data); }
  };
  for (let i = 0; i < parts.length; i++) {
    const p = header.parts[i], feeds = {};
    for (const name of p.inputs) feeds[name] = values.get(name);
    const res = await parts[i].run(feeds);
    for (const name of p.outputs) values.set(name, res[name]);
    drop();
    if (i === header.lstm.length) break;
    const l = header.lstm[i], x = values.get(l.x), [T, B] = x.dims;
    values.set(l.y, new ort.Tensor('float32', lstm.run(i, x.data, T, B), [T, 2, B, l.H]));
    drop();
  }
  return values.get('y').data;
}
onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.op === 'init') {
      await load(m);
      postMessage({ op: 'ready', kernel: lstm.kind, threads: lstm.threads });
    } else if (m.op === 'chunk') {
      const spec = stft(m.x);
      release(m.x);
      const raw = await network(spec);                 // the inverse STFT is another worker's job: it overlaps with
      postMessage({ op: 'raw', id: m.id, raw }, [raw.buffer]);                                      // the next chunk
    } else if (m.op === 'istft') {
      const y = istft(m.raw);
      release(m.raw);
      postMessage({ op: 'chunk', id: m.id, y }, [y.buffer]);
    }
  } catch (err) { postMessage({ op: 'error', message: String((err && err.message) || err) }); }
};
