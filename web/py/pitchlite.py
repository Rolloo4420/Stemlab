"""app/pitch.py's attack alignment and level measurement, block by block (the originals keep several whole-song work
arrays, which is gigabytes in Pyodide). Same results; web/test/pitch_check.py compares."""
import numpy as np
import scipy.fft
import scipy.ndimage as ndi
import scipy.signal


def envelope(a, sr, sm_ms):
    """pitch.attack_delay's rising-edge envelope, block by block."""
    n, step, pad = a.shape[0], 1 << 17, 1 << 13
    out = np.zeros(n, np.float32)
    w1, w2 = max(1, int(sm_ms / 1000 * sr)), max(1, int(0.003 * sr))
    for s in range(0, n, step):
        lo, hi = max(0, s - pad), min(n, s + step + pad)
        m = a[lo:hi].mean(axis=1, dtype=np.float32)
        size = scipy.fft.next_fast_len(m.size + pad)
        X = -1j * scipy.fft.rfft(m, size)                  # the Hilbert transform: two real FFTs in single precision
        X[0] = 0
        if size % 2 == 0:
            X[-1] = 0
        q = scipy.fft.irfft(X, size)[: m.size]
        e = ndi.uniform_filter1d(np.sqrt(m * m + q * q), w1)
        d = np.maximum(np.diff(e, prepend=e[0]), 0.0)
        out[s:min(n, s + step)] = ndi.uniform_filter1d(d, w2)[s - lo: s - lo + min(step, n - s)]
    return out


def attack_delay(out, ref, sr, max_ms=40.0, sm_ms=6.0):
    a, b = envelope(ref, sr, sm_ms), envelope(out, sr, sm_ms)
    if a.max() <= 0 or b.max() <= 0:
        return 0.0
    w, step = int(max_ms / 1000 * sr), 1 << 18
    wide = np.zeros(b.size + 2 * w, np.float32)
    wide[w:-w] = b
    seg = np.zeros(2 * w + 1)
    for s in range(0, a.size, step):
        part = a[s:s + step]
        seg += scipy.signal.fftconvolve(wide[s: s + part.size + 2 * w].astype(np.float64), part[::-1].astype(np.float64), "valid")
    i = int(np.argmax(seg))
    if 0 < i < len(seg) - 1:
        y0, y1, y2 = seg[i - 1], seg[i], seg[i + 1]
        den = y0 - 2 * y1 + y2
        i = i + (0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0)
    return float((i - w) / sr * 1000)


def rms(y):
    if not y.size:
        return 0.0
    step = 1 << 18
    return float(np.sqrt(sum(float(np.sum(np.square(y[i:i + step], dtype=np.float64))) for i in range(0, len(y), step)) / y.size))
