/* The LSTM layers of SCNet (web/kernel/lstm.c), run by the separation worker and its helper threads. */
'use strict';
/* WebKit starts a worker from inside a worker without going through the service worker, so that the file lacks the
   headers a shared-memory page demands and is refused. A blob: address inherits them. */
async function selfContained(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error('Could not load ' + url + ' (HTTP ' + res.status + ')');
  return URL.createObjectURL(new Blob([await res.text()], { type: 'text/javascript' }));
}
async function createLstm(base, layers, blob, threads) {
  const shared = threads > 1 && self.crossOriginIsolated === true && typeof Worker === 'function';
  if (!shared) threads = 1;
  const get = async (kind) => (await fetch(`${base}kernel/lstm-${kind}${shared ? '-shared' : ''}.wasm`)).arrayBuffer();
  let code = await get('relaxed'), kind = 'relaxed';
  if (!WebAssembly.validate(code)) { code = await get('simd'); kind = 'simd'; }     // Safari has no relaxed SIMD yet
  const module = await WebAssembly.compile(code);
  /* 128 MB holds the small network's layers; the large one (High quality) grows it */
  const big = layers.some((l) => l.H > 128);
  const memory = new WebAssembly.Memory({ initial: 2048, maximum: big ? 16384 : 2048, shared });
  const wasm = (await WebAssembly.instantiate(module, { env: { memory } })).exports;

  let top = (wasm.__heap_base.value + 15) & ~15;
  const alloc = (bytes) => {
    const at = top;
    top = (top + bytes + 63) & ~63;
    const short = top - memory.buffer.byteLength;
    if (short > 0) {
      try { memory.grow(Math.ceil(short / 65536)); } catch (e) { throw new Error('out of memory in the LSTM kernel'); }
    }
    return at;
  };
  const floats = (at, n) => new Float32Array(memory.buffer, at, n);
  /* weights, packed once */
  const packed = layers.map((l) => {
    const rows = 4 * l.H, cols = l.I + l.H, at = alloc(2 * (rows * cols + rows) * 4), mark = top;
    const ptr = ['W', 'R', 'B'].map((k) => { const [off, len] = l[k], p = alloc(len); new Uint8Array(memory.buffer, p, len).set(new Uint8Array(blob.buffer, blob.byteOffset + off, len)); return p; });
    wasm.lstm_pack(ptr[0], ptr[1], ptr[2], at, l.I, l.H);
    top = mark;
    return at;
  });
  const maxH = Math.max(...layers.map((l) => l.H)), maxI = Math.max(...layers.map((l) => l.I));
  const scratchBytes = (maxI + maxH + 5 * maxH) * 8 * 4;                     // xh, g, c for 8 sequences
  const scratch = [...Array(threads)].map(() => alloc(scratchBytes));
  const stacks = [...Array(threads - 1)].map(() => alloc(65536) + 65536);
  const job = alloc(64), io = top;

  let control = null;
  const helpers = [];
  if (threads > 1) {
    control = new Int32Array(new SharedArrayBuffer(8));                      // [generation, helpers done]
    const script = await selfContained(base + 'lstmworker.js');
    await Promise.all(stacks.map((sp, i) => new Promise((ok, fail) => {
      const w = new Worker(script);
      helpers.push(w);
      w.onmessage = ok; w.onerror = (e) => fail(new Error('LSTM thread did not start ' + (e.message || '')));
      w.postMessage({ module, memory, control, sp, scratch: scratch[i + 1], job });
    })));
  }
  return {
    kind, threads,
    /* x: Float32Array (T, B, I) -> Float32Array (T, 2, B, H) */
    run(n, x, T, B) {
      const { I, H } = layers[n];
      top = io;
      const at = alloc(T * B * I * 4), out = alloc(T * 2 * B * H * 4);
      floats(at, x.length).set(x);
      wasm.lstm_job(job, at, out, packed[n], T, B, I, H);
      if (control) { Atomics.store(control, 1, 0); Atomics.add(control, 0, 1); Atomics.notify(control, 0); }
      wasm.lstm_work(job, scratch[0]);
      if (control) {
        for (let done; (done = Atomics.load(control, 1)) < helpers.length;) {
          if (Atomics.wait(control, 1, done, 60000) === 'timed-out') throw new Error('an LSTM thread stopped');
        }
      }
      return floats(out, T * 2 * B * H).slice();
    },
  };
}
