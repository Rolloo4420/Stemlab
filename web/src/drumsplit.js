/* The page's side of the AI drum split: runs src/drumworker.js over the drums stem in overlapping chunks. Finished
   stretches leave memory as Blobs, so that a whole song never sits here four times over. */
'use strict';
(function () {
  const SR = 44100, CHUNK = 441000, STRIDE = Math.floor(CHUNK * 0.75), BASE = new URL('.', document.currentScript.src).href;
  const PARTS = ['kick', 'snare', 'cymbals', 'toms'];          // the model's bombo, redoblante, platillos, toms
  function starts(n) {
    if (n <= CHUNK) return [0];
    const list = [];
    for (let a = 0; a < n - CHUNK; a += STRIDE) list.push(a);
    list.push(n - CHUNK);
    return list;
  }
  /* channels: [left, right] of the drums stem; model: the ONNX bytes. -> { done: Promise, stop() } */
  window.STEMLAB_DRUMS = function (channels, model, threads, progress) {
    const [L, R] = channels, n = L.length, list = starts(n), length = Math.min(n, CHUNK);
    let worker = null, fail = null;
    const done = new Promise((resolve, reject) => {
      fail = reject;
      let mean = 0, sq = 0;
      for (let i = 0; i < n; i++) mean += (L[i] + R[i]) / 2;
      mean /= n;
      for (let i = 0; i < n; i++) { const v = (L[i] + R[i]) / 2 - mean; sq += v * v; }
      const sd = Math.sqrt(sq / n) || 1;
      /* triangular crossfade, as demucs/apply.py */
      const tri = new Float32Array(CHUNK);
      for (let i = 0; i < CHUNK; i++) tri[i] = (i < CHUNK / 2 ? i + 1 : CHUNK - i) / (CHUNK / 2);
      const sum = PARTS.map(() => [new Float32Array(CHUNK), new Float32Array(CHUNK)]);      // samples from `base` on
      const weight = new Float32Array(CHUNK), blobs = PARTS.map(() => [[], []]);
      let base = 0, peak = 0;
      const flush = (upTo) => {                            // samples before upTo get no more chunks
        const k = upTo - base;
        if (k <= 0) return;
        sum.forEach((both, s) => both.forEach((ch, c) => {
          const out = new Float32Array(k);
          for (let i = 0; i < k; i++) { const v = (ch[i] / weight[i]) * sd + mean; out[i] = v; if (Math.abs(v) > peak) peak = Math.abs(v); }
          blobs[s][c].push(new Blob([out]));
          ch.copyWithin(0, k); ch.fill(0, CHUNK - k);
        }));
        weight.copyWithin(0, k); weight.fill(0, CHUNK - k);
        base = upTo;
      };
      const send = (i) => {
        const a = list[i], x = new Float32Array(2 * CHUNK);
        for (let k = 0; k < length; k++) { x[k] = (L[a + k] - mean) / sd; x[CHUNK + k] = (R[a + k] - mean) / sd; }
        worker.postMessage({ op: 'chunk', id: i, x }, [x.buffer]);
      };
      worker = new Worker(BASE + 'drumworker.js');
      worker.onerror = (e) => reject(new Error('Ran out of memory while splitting the drums. Close other tabs and apps and try again. ' + (e.message || '')));
      let began = 0;
      worker.onmessage = (e) => {
        const m = e.data;
        if (m.op === 'error') return reject(new Error(m.message));
        if (m.op === 'ready') { began = performance.now(); progress(0, null); return send(0); }
        const a = list[m.id];
        flush(a);
        for (let s = 0; s < PARTS.length; s++) for (let c = 0; c < 2; c++) {
          const src = m.y.subarray((s * 2 + c) * CHUNK, (s * 2 + c) * CHUNK + length), dst = sum[s][c];
          for (let k = 0; k < length; k++) dst[k] += src[k] * tri[k];
        }
        for (let k = 0; k < length; k++) weight[k] += tri[k];
        const q = (m.id + 1) / list.length;
        progress(q, ((performance.now() - began) / 1000) * (1 - q) / q);
        if (m.id + 1 < list.length) return send(m.id + 1);
        flush(n);
        resolve({ ids: PARTS, peak, length: n, blobs: Object.fromEntries(PARTS.map((p, s) => [p, blobs[s].map((b) => new Blob(b))])) });
      };
      worker.postMessage({ op: 'init', base: BASE, model, threads }, [model]);
    }).finally(() => { if (worker) worker.terminate(); worker = null; });
    return { done, stop: () => fail(new Error('cancelled')) };
  };
})();
