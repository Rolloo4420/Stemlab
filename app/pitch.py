"""Stereo-coherent pitch shifting for exported stems.

Shifting each channel on its own (librosa.effects.pitch_shift per channel) gives every channel a different phase
evolution, which destroys the stereo image (L/R correlation 0.94 -> 0.01) and costs level. Two coherent methods:

1. ffmpeg `rubberband` filter with channels=together (when the ffmpeg binary was built with librubberband).
2. Our own phase vocoder: the phase advance is computed ONCE from the mid (L+R) signal, with identity phase locking,
   and the same phase correction is applied to every channel, so inter-channel phase relations survive. The stretched
   result is resampled back to the original length.

Either way the output RMS is matched to the input RMS (one common gain for all channels).
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from . import media

_RB: Optional[bool] = None


def rubberband_available() -> bool:
    """True when the ffmpeg binary StemLab uses has the `rubberband` filter (probed once)."""
    global _RB
    if _RB is None:
        try:
            r = subprocess.run([media.ffmpeg_exe(), "-hide_banner", "-filters"], capture_output=True, text=True, timeout=30)
            _RB = " rubberband " in r.stdout
        except Exception:
            _RB = False
    return _RB


def _rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y.astype(np.float64))))) if y.size else 0.0


def match_level(out: np.ndarray, ref: np.ndarray, ceiling: float = 0.99) -> np.ndarray:
    """Scale `out` so its overall RMS equals `ref`'s (same gain on all channels); never push the peak past `ceiling`."""
    ro, rr = _rms(out), _rms(ref)
    if ro < 1e-9 or rr < 1e-9:
        return out
    g = rr / ro
    pk = float(np.abs(out).max()) * g
    if pk > ceiling and float(np.abs(ref).max()) <= ceiling:
        g *= ceiling / pk
    return (out * g).astype(np.float32)


def _fit(y: np.ndarray, n: int) -> np.ndarray:
    if y.shape[0] >= n:
        return y[:n]
    return np.concatenate([y, np.zeros((n - y.shape[0], y.shape[1]), dtype=y.dtype)], axis=0)


# ------------------------------------------------------------------ timing
def attack_delay(out: np.ndarray, ref: np.ndarray, sr: int, max_ms: float = 40.0, sm_ms: float = 6.0) -> float:
    """How late (ms, positive = `out` is late) the note attacks of `out` are compared with `ref`: cross-correlation of the
    rising edges of the amplitude envelopes (parabolic peak interpolation). Pitch shifters smear and delay attacks a few
    ms; this keeps a transposed stem on the same time grid as the untouched stems."""
    from scipy.signal import fftconvolve, hilbert
    import scipy.ndimage as ndi

    def att(a):
        e = ndi.uniform_filter1d(np.abs(hilbert(a.mean(axis=1))), max(1, int(sm_ms / 1000 * sr)))
        d = np.maximum(np.diff(e, prepend=e[0]), 0.0)
        return ndi.uniform_filter1d(d, max(1, int(0.003 * sr)))
    a, b = att(ref), att(out)
    if a.max() <= 0 or b.max() <= 0:
        return 0.0
    xc = fftconvolve(b, a[::-1], "full")
    mid, w = len(a) - 1, int(max_ms / 1000 * sr)
    seg = xc[mid - w: mid + w + 1]
    i = int(np.argmax(seg))
    if 0 < i < len(seg) - 1:
        y0, y1, y2 = seg[i - 1], seg[i], seg[i + 1]
        den = y0 - 2 * y1 + y2
        i = i + (0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0)
    return float((i - w) / sr * 1000)


def _advance(y: np.ndarray, ms: float, sr: int) -> np.ndarray:
    """Move the signal earlier by `ms` (negative = later), keeping the length."""
    n = int(round(ms / 1000 * sr))
    if n == 0:
        return y
    if n > 0:
        return np.concatenate([y[n:], np.zeros((n, y.shape[1]), dtype=y.dtype)], axis=0)
    return np.concatenate([np.zeros((-n, y.shape[1]), dtype=y.dtype), y[:n]], axis=0)


# ------------------------------------------------------------------ method 1: ffmpeg rubberband
def shift_rubberband(y: np.ndarray, sr: int, n_steps: float) -> np.ndarray:
    """y: (frames, channels) float32."""
    ratio = 2.0 ** (n_steps / 12.0)
    with tempfile.TemporaryDirectory() as td:
        a, b = Path(td) / "in.wav", Path(td) / "out.wav"
        sf.write(str(a), y, sr, subtype="FLOAT")
        r = subprocess.run([media.ffmpeg_exe(), "-v", "error", "-y", "-i", str(a), "-af",
                            f"rubberband=pitch={ratio:.8f}:tempo=1:channels=together:transients=smooth:pitchq=quality:window=long",
                            "-c:a", "pcm_f32le", str(b)], capture_output=True, text=True)
        if r.returncode != 0 or not b.exists():
            raise RuntimeError("ffmpeg rubberband failed: " + r.stderr.strip()[-300:])
        out, _ = sf.read(str(b), dtype="float32", always_2d=True)
    return _fit(out, y.shape[0])


# ------------------------------------------------------------------ method 2: stereo-coherent phase vocoder
def _peak_regions(mag: np.ndarray) -> np.ndarray:
    """For every bin the index of its nearest spectral peak (identity phase locking regions). mag: (bins,)"""
    nb = mag.shape[0]
    pk = np.nonzero((mag[1:-1] > mag[:-2]) & (mag[1:-1] >= mag[2:]))[0] + 1
    if pk.size == 0:
        return np.zeros(nb, dtype=np.int64)
    edges = (pk[:-1] + pk[1:]) // 2 + 1                  # first bin that belongs to the next peak
    return pk[np.searchsorted(edges, np.arange(nb), side="right")]


def shift_vocoder(y: np.ndarray, sr: int, n_steps: float, n_fft: int = 4096, hop: int = 1024) -> np.ndarray:
    """y: (frames, channels). Phase vocoder with one shared phase trajectory (from the mid signal)."""
    import librosa
    n_in = y.shape[0]
    ratio = 2.0 ** (n_steps / 12.0)
    x = y.T.astype(np.float32)                                              # (ch, n)
    X = np.stack([librosa.stft(c, n_fft=n_fft, hop_length=hop, window="hann") for c in x])   # (ch, bins, frames)
    nb, nf = X.shape[1], X.shape[2]
    M = X.sum(axis=0)                                                       # STFT of the mono sum (linear)
    mag_all = np.abs(X)
    ang_M = np.angle(M)
    omega = 2 * np.pi * hop * np.arange(nb) / n_fft
    # stretch by `ratio` (then resample to shorten again -> pitch goes up by `ratio`)
    steps = np.arange(0, nf - 1, 1.0 / ratio)
    out = np.zeros((X.shape[0], nb, len(steps)), dtype=np.complex64)
    phi = ang_M[:, 0].copy()
    for j, s in enumerate(steps):
        i = int(s)
        frac = s - i
        if j > 0:
            # advance the synthesis phase using the analysis phase difference around the current analysis position
            d = ang_M[:, min(i + 1, nf - 1)] - ang_M[:, i]
            dev = d - omega
            dev -= 2 * np.pi * np.round(dev / (2 * np.pi))
            inst = omega + dev
            phi = phi + inst
        # identity phase locking: bins follow their peak's synthesis phase
        mg = np.abs(M[:, i]) * (1 - frac) + np.abs(M[:, min(i + 1, nf - 1)]) * frac
        reg = _peak_regions(mg)
        ref_syn = phi[reg] + (ang_M[:, i] - ang_M[reg, i])
        rot = np.exp(1j * (ref_syn - ang_M[:, i]))                          # same correction for every channel
        mag = mag_all[:, :, i] * (1 - frac) + mag_all[:, :, min(i + 1, nf - 1)] * frac
        ph = np.angle(X[:, :, i])
        out[:, :, j] = mag * np.exp(1j * ph) * rot[None, :]
    res = np.stack([librosa.istft(out[c], hop_length=hop, n_fft=n_fft, window="hann") for c in range(X.shape[0])])
    res = np.stack([librosa.resample(c, orig_sr=sr * ratio, target_sr=sr, res_type="soxr_hq") for c in res])
    return _fit(res.T.astype(np.float32), n_in)


# ------------------------------------------------------------------ public entry point
def pitch_shift_stereo(y: np.ndarray, sr: int, n_steps: float, method: Optional[str] = None) -> np.ndarray:
    """y: (frames, channels) float32 -> same shape, shifted by n_steps semitones, stereo-coherent, RMS-matched, attacks
    kept on the original time grid.

    method: "vocoder" (default: identical on every OS, +-1 cent, L/R correlation preserved) or "rubberband" (ffmpeg's
    rubberband filter when the binary has it; set STEMLAB_PITCH=rubberband to make it the default). Rubberband's timing
    scatters by several ms with low bass notes, which is why it is not the default."""
    import os
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        y = y[:, None]
    if not n_steps or _rms(y) < 1e-9:
        return y
    method = method or os.environ.get("STEMLAB_PITCH") or "vocoder"
    out = None
    if method == "rubberband" and rubberband_available():
        try:
            out = shift_rubberband(y, sr, n_steps)
        except Exception:
            out = None
    if out is None:
        out = shift_vocoder(y, sr, n_steps)
    try:
        out = _advance(out, attack_delay(out, y, sr), sr)
    except Exception:
        pass
    return match_level(out, y)


def which_method() -> str:
    import os
    m = os.environ.get("STEMLAB_PITCH") or "vocoder"
    return "ffmpeg rubberband" if m == "rubberband" and rubberband_available() else "built-in phase vocoder"
