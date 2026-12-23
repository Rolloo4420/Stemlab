/* The stretching half of app/pitch.py's shift_vocoder (one phase trajectory from the mid signal, identity phase locking,
   the same rotation for every channel), written as plain loops: the NumPy version takes 25 s per stem in Pyodide and
   keeps the spectrogram of the whole song in memory. Here only two analysis frames exist at a time. */
'use strict';
(function () {
  const N = 4096, HOP = 1024, BINS = N / 2 + 1;
  const cos = new Float64Array(N / 2), sin = new Float64Array(N / 2), rev = new Uint16Array(N), win = new Float64Array(N);
  for (let i = 0; i < N / 2; i++) { cos[i] = Math.cos(2 * Math.PI * i / N); sin[i] = Math.sin(2 * Math.PI * i / N); }
  for (let i = 1; i < N; i++) rev[i] = (rev[i >> 1] >> 1) | ((i & 1) * (N >> 1));
  for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N);          // periodic Hann, as librosa's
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
  /* x, y: (channels, samples) flat Float32 views. steps: analysis position (in frames) of every output frame.
     y has HOP * (steps.length - 1) samples per channel. */
  self.stretch = function (x, y, channels, n, steps) {
    const frames = 1 + Math.floor(n / HOP), out = HOP * (steps.length - 1), total = N + out;
    const re = new Float64Array(N), im = new Float64Array(N);
    const make = () => ({
      t: -1,
      xr: Array.from({ length: channels }, () => new Float64Array(BINS)), xi: Array.from({ length: channels }, () => new Float64Array(BINS)),
      mag: Array.from({ length: channels }, () => new Float64Array(BINS)), mm: new Float64Array(BINS), ang: new Float64Array(BINS),
    });
    const sample = (c, i) => (i >= 0 && i < n ? x[c * n + i] : 0);
    function analyse(f, t) {                   // librosa.stft(center=True, zero padding), two real channels per FFT
      const at = t * HOP - N / 2;
      for (let c = 0; c < channels; c += 2) {
        const two = c + 1 < channels;
        for (let i = 0; i < N; i++) { re[i] = win[i] * sample(c, at + i); im[i] = two ? win[i] * sample(c + 1, at + i) : 0; }
        fft(re, im, -1);
        for (let k = 0; k < BINS; k++) {
          const m = (N - k) % N;
          f.xr[c][k] = 0.5 * (re[k] + re[m]); f.xi[c][k] = 0.5 * (im[k] - im[m]);
          if (two) { f.xr[c + 1][k] = 0.5 * (im[k] + im[m]); f.xi[c + 1][k] = 0.5 * (re[m] - re[k]); }
        }
      }
      for (let k = 0; k < BINS; k++) {
        let mr = 0, mi = 0;
        for (let c = 0; c < channels; c++) { const a = f.xr[c][k], b = f.xi[c][k]; mr += a; mi += b; f.mag[c][k] = Math.sqrt(a * a + b * b); }
        f.mm[k] = Math.sqrt(mr * mr + mi * mi); f.ang[k] = Math.atan2(mi, mr);
      }
      f.t = t;
    }
    let a = make(), b = make();                // the frames at i and i + 1
    const need = (i, j) => {
      if (a.t !== i) { if (b.t === i) { const s = a; a = b; b = s; } else analyse(a, i); }
      if (b.t !== j) analyse(b, j);
    };
    const phi = new Float64Array(BINS), mg = new Float64Array(BINS), rr = new Float64Array(BINS), ri = new Float64Array(BINS);
    const peaks = new Int32Array(BINS), TWO_PI = 2 * Math.PI;
    const acc = Array.from({ length: channels }, () => new Float64Array(total)), wsum = new Float64Array(total);
    const spec = Array.from({ length: channels }, () => [new Float64Array(BINS), new Float64Array(BINS)]);
    for (let j = 0; j < steps.length; j++) {
      const s = steps[j], i = Math.floor(s), frac = s - i, i1 = Math.min(i + 1, frames - 1);
      need(i, i1);
      if (j === 0) phi.set(a.ang);
      else {
        for (let k = 0; k < BINS; k++) {
          const omega = TWO_PI * HOP * k / N;
          let dev = b.ang[k] - a.ang[k] - omega;
          dev -= TWO_PI * Math.round(dev / TWO_PI);
          phi[k] += omega + dev;
        }
      }
      let count = 0;
      for (let k = 0; k < BINS; k++) mg[k] = a.mm[k] * (1 - frac) + b.mm[k] * frac;
      for (let k = 1; k < BINS - 1; k++) if (mg[k] > mg[k - 1] && mg[k] >= mg[k + 1]) peaks[count++] = k;
      for (let p = 0, from = 0; p <= count; p++) {          // each bin takes the rotation of its peak
        const peak = count ? peaks[Math.min(p, count - 1)] : 0;
        const to = p < count - 1 ? Math.floor((peaks[p] + peaks[p + 1]) / 2) + 1 : BINS;
        if (from >= to) break;
        const angle = count ? phi[peak] - a.ang[peak] : null;
        if (count) { const cr = Math.cos(angle), ci = Math.sin(angle); for (let k = from; k < to; k++) { rr[k] = cr; ri[k] = ci; } }
        else for (let k = from; k < to; k++) { const d = phi[0] - a.ang[0]; rr[k] = Math.cos(d); ri[k] = Math.sin(d); }
        from = to;
      }
      for (let c = 0; c < channels; c++) {
        const [sr, si] = spec[c], xr = a.xr[c], xi = a.xi[c], m0 = a.mag[c], m1 = b.mag[c];
        for (let k = 0; k < BINS; k++) {
          const mag = m0[k] * (1 - frac) + m1[k] * frac, was = m0[k];
          const ur = was > 0 ? xr[k] / was : 1, ui = was > 0 ? xi[k] / was : 0;
          sr[k] = mag * (ur * rr[k] - ui * ri[k]); si[k] = mag * (ur * ri[k] + ui * rr[k]);
        }
      }
      const at = j * HOP;
      for (let k = 0; k < N; k++) wsum[at + k] += win[k] * win[k];
      for (let c = 0; c < channels; c += 2) {
        const two = c + 1 < channels, [pr, pi] = spec[c], [qr, qi] = two ? spec[c + 1] : [null, null];
        for (let k = 0; k < BINS; k++) {
          const edge = k === 0 || k === N / 2;
          const lr = pr[k], li = edge ? 0 : pi[k], r = two ? qr[k] : 0, q = two && !edge ? qi[k] : 0;
          re[k] = lr - q; im[k] = li + r;
          if (!edge) { re[N - k] = lr + q; im[N - k] = r - li; }
        }
        fft(re, im, 1);
        for (let k = 0; k < N; k++) acc[c][at + k] += win[k] * re[k] / N;
        if (two) for (let k = 0; k < N; k++) acc[c + 1][at + k] += win[k] * im[k] / N;
      }
    }
    for (let c = 0; c < channels; c++) {
      for (let k = 0; k < out; k++) { const w = wsum[N / 2 + k]; y[c * out + k] = w > 1e-12 ? acc[c][N / 2 + k] / w : acc[c][N / 2 + k]; }
      acc[c] = null;
    }
  };
})();
