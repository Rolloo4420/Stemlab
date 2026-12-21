"""Audio -> notes with Spotify's Basic Pitch model (Apache-2.0), run through onnxruntime.

Why not `pip install basic-pitch`: on Python 3.12 its dependency list pulls TensorFlow (tensorflow / tensorflow-macos),
coremltools and an old resampy. Only the 230 KB ONNX model + a few lines of windowing/decoding are needed, so the model
(app/models/basic_pitch/nmp.onnx, with its LICENSE + NOTICE) ships with StemLab and the only new dependency is
`onnxruntime` (wheels for Windows, macOS arm64/x86_64, Linux). The decoding below follows the published Basic Pitch
algorithm (onset peaks -> follow the frame activation until it dies out), re-implemented compactly.

Everything is optional: `available()` is False when onnxruntime or the model cannot be loaded and the caller falls back to
the CQT transcriber in analysis.py.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

MODEL_PATH = Path(os.environ.get("STEMLAB_BASICPITCH_MODEL") or (Path(__file__).resolve().parent / "models" / "basic_pitch" / "nmp.onnx"))
SR = 22050
FFT_HOP = 256
FPS = SR / FFT_HOP                      # 86.13 model frames per second
N_SAMPLES = SR * 2 - FFT_HOP            # 43844 samples per model window
OVERLAP_FRAMES = 30
OVERLAP = OVERLAP_FRAMES * FFT_HOP      # 7680
HOP = N_SAMPLES - OVERLAP               # 36164
MIDI0 = 21                              # lowest model pitch (A0); 88 pitch bins
N_PITCH = 88

_lock = threading.Lock()
_session = None
_error: Optional[str] = None


def _load():
    global _session, _error
    with _lock:
        if _session is not None or _error is not None:
            return _session
        try:
            import onnxruntime as ort
            if not MODEL_PATH.exists():
                raise FileNotFoundError(f"model file missing: {MODEL_PATH}")
            so = ort.SessionOptions()
            so.log_severity_level = 3
            _session = ort.InferenceSession(str(MODEL_PATH), sess_options=so, providers=["CPUExecutionProvider"])
        except Exception as e:                                           # missing package, bad wheel, missing/corrupt model
            _error = f"{type(e).__name__}: {e}"
            _session = None
        return _session


def available() -> bool:
    return _load() is not None


def unavailable_reason() -> Optional[str]:
    _load()
    return _error


def reset() -> None:
    """Forget a cached load failure (tests)."""
    global _session, _error
    with _lock:
        _session, _error = None, None


def predict(y22: np.ndarray, batch: int = 8) -> Dict[str, np.ndarray]:
    """y22: mono float32 at 22.05 kHz. Returns {"note","onset"}: (frames, 88) activations on a global grid of
    256-sample frames (frame i is centred at i*256/22050 s)."""
    sess = _load()
    if sess is None:
        raise RuntimeError("Basic Pitch is not available: " + (_error or "unknown"))
    y = np.asarray(y22, dtype=np.float32)
    n = len(y)
    padded = np.concatenate([np.zeros(OVERLAP // 2, np.float32), y])
    starts = list(range(0, len(padded), HOP))
    wins = []
    for s in starts:
        w = padded[s:s + N_SAMPLES]
        if len(w) < N_SAMPLES:
            w = np.pad(w, (0, N_SAMPLES - len(w)))
        wins.append(w)
    n_frames = int(np.ceil(n / FFT_HOP)) + 2
    note = np.zeros((n_frames, N_PITCH), np.float32)
    onset = np.zeros((n_frames, N_PITCH), np.float32)
    names = ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"]
    for b in range(0, len(wins), batch):
        x = np.stack(wins[b:b + batch])[:, :, None]
        o_note, o_onset = sess.run(names, {"serving_default_input_2:0": x})
        for k in range(x.shape[0]):
            w = b + k
            # the central frames of each window; window w starts at padded sample w*HOP (= original sample w*HOP - OVERLAP/2)
            f_lo, f_hi = OVERLAP_FRAMES // 2, o_note.shape[1] - OVERLAP_FRAMES // 2
            g = np.rint((w * HOP - OVERLAP // 2 + np.arange(f_lo, f_hi) * FFT_HOP) / FFT_HOP).astype(int)
            ok = (g >= 0) & (g < n_frames)
            note[g[ok]] = o_note[k, f_lo:f_hi][ok]
            onset[g[ok]] = o_onset[k, f_lo:f_hi][ok]
    return {"note": note, "onset": onset}


def _onset_boost(onset: np.ndarray, frames: np.ndarray, n_diff: int = 2) -> np.ndarray:
    """Add onsets inferred from sharp rises of the frame activation (as in Basic Pitch's `infer_onsets`)."""
    diffs = []
    for k in range(1, n_diff + 1):
        pad = np.concatenate([np.zeros((k, frames.shape[1])), frames])
        diffs.append(pad[k:] - pad[:-k])
    d = np.min(diffs, axis=0)
    d[d < 0] = 0
    d[:n_diff] = 0
    if d.max() <= 0 or onset.max() <= 0:
        return onset
    return np.maximum(onset, onset.max() * d / d.max())


def decode(note: np.ndarray, onset: np.ndarray, lo_midi: int = 24, hi_midi: int = 96, onset_thresh: float = 0.5,
           frame_thresh: float = 0.3, min_frames: int = 5, energy_tol: int = 11, melodia: bool = True) -> List[dict]:
    """Activations -> note events [{start,end,midi,vel,energy}] (seconds), pitch range [lo_midi, hi_midi)."""
    from scipy.signal import argrelmax
    frames = note.copy()
    ons = onset.copy()
    a, b = max(0, lo_midi - MIDI0), min(N_PITCH, hi_midi - MIDI0)
    ons[:, :a] = 0; ons[:, b:] = 0
    frames[:, :a] = 0; frames[:, b:] = 0
    ons = _onset_boost(ons, frames)
    nT = frames.shape[0]
    peaks = np.zeros_like(ons)
    pk = argrelmax(ons, axis=0)
    peaks[pk] = ons[pk]
    ti, fi = np.where(peaks >= onset_thresh)
    order = np.argsort(-ti, kind="stable")                                 # backwards in time, like the reference decoder
    remaining = frames.copy()
    out: List[tuple] = []
    for idx in order:
        t0, f = int(ti[idx]), int(fi[idx])
        if t0 >= nT - 1:
            continue
        i, k = t0 + 1, 0
        while i < nT - 1 and k < energy_tol:
            k = k + 1 if remaining[i, f] < frame_thresh else 0
            i += 1
        i -= k
        if i - t0 <= min_frames:
            continue
        remaining[t0:i, f] = 0
        if f < N_PITCH - 1:
            remaining[t0:i, f + 1] = 0
        if f > 0:
            remaining[t0:i, f - 1] = 0
        out.append((t0, i, f, float(np.mean(frames[t0:i, f]))))
    if melodia:                                                            # notes whose onset the model missed
        guard = 0
        while remaining.max() > frame_thresh and guard < 20000:
            guard += 1
            im, f = np.unravel_index(int(np.argmax(remaining)), remaining.shape)
            remaining[im, f] = 0
            i, k = im + 1, 0
            while i < nT - 1 and k < energy_tol:
                k = k + 1 if remaining[i, f] < frame_thresh else 0
                remaining[i, f] = 0
                if f < N_PITCH - 1:
                    remaining[i, f + 1] = 0
                if f > 0:
                    remaining[i, f - 1] = 0
                i += 1
            i_end = i - 1 - k
            i, k = im - 1, 0
            while i > 0 and k < energy_tol:
                k = k + 1 if remaining[i, f] < frame_thresh else 0
                remaining[i, f] = 0
                if f < N_PITCH - 1:
                    remaining[i, f + 1] = 0
                if f > 0:
                    remaining[i, f - 1] = 0
                i -= 1
            i_start = i + 1 + k
            if i_end - i_start <= min_frames:
                continue
            out.append((i_start, i_end, f, float(np.mean(frames[i_start:i_end, f]))))
    ev = []
    for s, e, f, amp in out:
        ev.append({"start": round(s / FPS, 3), "end": round(e / FPS, 3), "midi": int(f + MIDI0),
                   "vel": int(np.clip(30 + 90 * min(amp, 1.0), 30, 120)), "energy": float(amp)})
    ev.sort(key=lambda e: (e["start"], e["midi"]))
    return ev


def make_mono(events: List[dict]) -> List[dict]:
    """Monophonic stems: keep one note at a time. Where notes overlap, the one with more (energy x length) wins and the other
    is trimmed or dropped."""
    ev = sorted(events, key=lambda e: e["start"])
    kept: List[dict] = []
    for e in sorted(ev, key=lambda e: -(e["end"] - e["start"]) * e["energy"]):
        clash = [k for k in kept if k["start"] < e["end"] - 0.03 and e["start"] < k["end"] - 0.03]
        if clash:
            continue
        kept.append(dict(e))
    kept.sort(key=lambda e: e["start"])
    for a, b in zip(kept, kept[1:]):
        if a["end"] > b["start"]:
            a["end"] = b["start"]
    return [e for e in kept if e["end"] - e["start"] >= 0.03]


def limit_poly(events: List[dict], poly: int) -> List[dict]:
    """At most `poly` simultaneous notes: drop the weakest notes that start while `poly` notes already sound."""
    ev = sorted(events, key=lambda e: e["start"])
    out: List[dict] = []
    for e in ev:
        active = [k for k in out if k["start"] <= e["start"] < k["end"] - 0.03]
        if len(active) >= poly:
            weakest = min(active, key=lambda k: k["energy"])
            if weakest["energy"] >= e["energy"]:
                continue
            out.remove(weakest)
        out.append(e)
    return sorted(out, key=lambda e: (e["start"], e["midi"]))


def transcribe(y22: np.ndarray, lo: int, hi: int, poly: int) -> List[dict]:
    """Notes of a (mono, 22.05 kHz) stem within MIDI range [lo, hi). Raises when the model is unavailable."""
    p = predict(y22)
    ev = decode(p["note"], p["onset"], lo, hi)
    if poly == 1:
        ev = make_mono(ev)
    else:
        ev = limit_poly(ev, poly)
    return ev
