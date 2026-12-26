"""StemLab analysis: BPM, key, per-stem notes, MIDI transcription, waveform peaks."""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import librosa
from scipy import fft as sp_fft
import scipy.ndimage as ndi
import soundfile as sf
import mido

from . import perf, scales
from .separation import STEMS, LEGACY_STEMS, STEM_FILES, SILENT_DB, SUB_STEMS, BAND_SUB_IDS, VOCAL_SUBS, SUB_PARENT, present_stems

ASR = 22050
AHOP = 512
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
MAJOR_STEPS = [0, 2, 4, 5, 7, 9, 11]
MINOR_STEPS = [0, 2, 3, 5, 7, 8, 10]

CQT_FMIN = librosa.note_to_hz("C1")
CQT_BINS = 85            # C1 .. C8
CQT_MIDI0 = 24          # MIDI number of C1
USED_THRESHOLD = 0.08   # pitch class weight relative to max
MIN_NOTE_SEC = 0.06

# per-stem MIDI ranges for the transcription (inclusive low, exclusive high) and polyphony
STEM_RANGE = {
    "bass": (24, 55, 1), "midbass": (36, 69, 1), "melody": (48, 93, 1),
    "vocals": (40, 96, 1), "pad": (36, 96, 4), "chords": (36, 96, 4), "guitar": (40, 88, 4), "piano": (28, 100, 6),
    "sfx": (36, 108, 4),
}


def note_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


# ---------------------------------------------------------------- tempo / key
class _A22(np.ndarray):
    """Marker: a mono 22.05 kHz signal. _mono22() passes these through, so each stem is resampled once per job and the
    key / chord / tempo / transcription stages share it (resampling is linear: sums of marked arrays stay valid)."""


def mark22(y: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(y, dtype=np.float32).view(_A22)


def _mono22(y: np.ndarray) -> np.ndarray:
    if isinstance(y, _A22):
        return y
    m = y.mean(axis=0) if y.ndim == 2 else y
    return librosa.resample(m.astype(np.float32), orig_sr=44100, target_sr=ASR)


def fold_bpm(b: float, lo: float = 70.0, hi: float = 180.0) -> float:
    if not np.isfinite(b) or b <= 0:
        return 120.0                  # silence / no beats: the loop below would never end
    while b < lo:
        b *= 2
    while b > hi:
        b /= 2
    return b


def refine_bpm(oenv: np.ndarray, bpm: float) -> float:
    """Fine comb-filter search around a coarse estimate (+-4%), 0.1 BPM steps."""
    fps = ASR / AHOP
    x = np.arange(len(oenv))
    best, best_s = bpm, -1.0
    for cand in np.arange(bpm * 0.96, bpm * 1.04, 0.1):
        period = 60.0 / cand * fps
        n_beats = int((len(oenv) - 1) / period)
        if n_beats < 4:
            continue
        sc = 0.0
        for ph in np.linspace(0, period, 24, endpoint=False):
            pos = ph + period * np.arange(n_beats)
            sc = max(sc, float(np.interp(pos, x, oenv).mean()))
        if sc > best_s:
            best, best_s = float(cand), sc
    return best


TEMPO_RELATIVES = (1.0, 2 / 3, 1.5, 0.5, 2.0, 0.75, 4 / 3)
TEMPO_SUPPORT = ((1, 1.0), (2, 1.0), (4, 2.0), (8, 1.0))   # (beats, weight): the bar counts most
TEMPO_PRIOR_BPM, TEMPO_PRIOR_OCTAVES = 115.0, 1.2
TEMPO_KEEP = 1.2            # another candidate must score this much better than the first reading to replace it
TEMPO_KEEP_AGREED = 1.1     # ... or this much when the beat tracker, a second opinion, is within 4 % of that candidate


def choose_tempo(oenv: np.ndarray, beat_bpm: float) -> float:
    """Pick between the beat tracker, the tempogram peak and their 2:3, 3:2, 3:4, 4:3 and octave relatives.

    The highest autocorrelation peak alone is not the tempo: off-beat hats make 1.5 beats look as periodic as one beat
    (120 BPM then reads as 80). Each candidate is scored by how well the onsets repeat after 1, 2, 4 and 8 of its beats,
    with a mild preference for tempos around 115."""
    base = fold_bpm(beat_bpm)
    n = len(oenv)
    x = np.asarray(oenv, dtype=float) - float(np.mean(oenv))
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n] / np.arange(n, 0, -1)          # unbiased: long lags are not penalised
    if ac[0] <= 0:
        return base
    ac = ac / ac[0]
    tg = librosa.feature.tempogram(onset_envelope=oenv, sr=ASR, hop_length=AHOP).mean(axis=1)
    bpms = librosa.tempo_frequencies(len(tg), sr=ASR, hop_length=AHOP)
    valid = (bpms >= 70) & (bpms <= 180)
    peak = float(bpms[valid][np.argmax(tg[valid])])
    # the first reading: the beat tracker, unless the tempogram peak is no octave of it
    first = base if any(abs(base * m - peak) / peak <= 0.03 for m in (0.5, 1, 2)) else peak
    cands = [first]
    for c0 in (base, peak):
        for m in TEMPO_RELATIVES:
            c = c0 * m
            if 70 <= c <= 180 and not any(abs(c / d - 1) < 0.03 for d in cands):
                cands.append(c)

    def score(c: float) -> float:
        total = 0.0
        for beats, weight in TEMPO_SUPPORT:
            lag = 60.0 / c * ASR / AHOP * beats
            lo, hi = int(lag * 0.97), int(np.ceil(lag * 1.03)) + 1
            if hi < n:
                total += weight * max(0.0, float(ac[lo:hi].max()))
        return total * float(np.exp(-0.5 * (np.log2(c / TEMPO_PRIOR_BPM) / TEMPO_PRIOR_OCTAVES) ** 2))

    scores = [score(c) for c in cands]
    best = int(np.argmax(scores))
    keep = TEMPO_KEEP_AGREED if abs(cands[best] / base - 1) < 0.04 else TEMPO_KEEP
    return cands[best] if scores[best] > keep * scores[0] else first


def grid_phase(oenv: np.ndarray, bpm: float) -> float:
    """Phase (seconds, 0..period) of the beat grid that best lines up with the onset envelope."""
    fps = ASR / AHOP
    period = 60.0 / bpm * fps
    x = np.arange(len(oenv))
    best, best_s = 0.0, -1.0
    for ph in np.linspace(0, period, 96, endpoint=False):
        pos = ph + period * np.arange(int((len(oenv) - 1 - ph) / period) + 1)
        sc = float(np.interp(pos, x, oenv).mean())
        if sc > best_s:
            best, best_s = ph, sc
    return float(best / fps)


KICK_BAND_HZ = 150.0
ONSET_SMOOTH_S = 0.003


def amp_onsets(y22: np.ndarray, band_hz: Optional[float] = KICK_BAND_HZ, min_gap: float = 0.08,
               detect_s: Optional[float] = None, rel: float = 0.25):
    """Onset times (s) and strengths from the rising edge of the amplitude envelope (Hilbert magnitude, optional
    low-pass = kick band). Time resolution is one sample (sub-frame), unlike 23 ms onset-strength frames.
    `detect_s`: smoothing used to FIND onsets (use ~1/lowest-pitch for bass so the pitch ripple of the envelope is not
    taken for onsets); each onset is then located with a short 3 ms smoothing."""
    from scipy.signal import butter, sosfiltfilt, hilbert, find_peaks
    x = y22.astype(np.float64)
    if band_hz:
        x = sosfiltfilt(butter(4, band_hz, btype="low", fs=ASR, output="sos"), x)
    env = np.abs(hilbert(x))
    w_fine = max(1, int(round(ONSET_SMOOTH_S * ASR)))
    w_det = max(w_fine, int(round((detect_s or ONSET_SMOOTH_S) * ASR)))

    def rise(width):
        e = ndi.uniform_filter1d(env, width, mode="nearest")
        d = np.maximum(np.diff(e, prepend=e[0]), 0.0)
        return ndi.uniform_filter1d(d, max(1, width // 2), mode="nearest")

    d_det = rise(w_det)
    if d_det.max() <= 0:
        return np.array([]), np.array([])
    ref = float(np.percentile(d_det, 99.5))
    pk, _ = find_peaks(d_det, height=rel * ref, distance=max(1, int(min_gap * ASR)))
    if w_det == w_fine:
        return pk / ASR, d_det[pk]
    d_fine = rise(w_fine)
    half = int(0.7 * w_det)
    out_t, out_w = [], []
    for p in pk:
        a, b = max(0, p - half), min(len(d_fine), p + half + 1)
        q = a + int(np.argmax(d_fine[a:b]))
        out_t.append(q / ASR); out_w.append(float(d_det[p]))
    return np.array(out_t), np.array(out_w)


def fit_grid_to_onsets(times: np.ndarray, weights: np.ndarray, period: float, dur: float) -> Optional[dict]:
    """Phase (+ small period correction) of a beat grid fitted to hit times by weighted least squares.
    The phase comes from a circular mean (no beat-assignment ambiguity), then an iterative regression on the hits
    that sit close to the grid refines phase and period."""
    if len(times) < 4:
        return None
    wts = weights / weights.max()
    z = np.sum(wts * np.exp(-2j * np.pi * times / period))
    conc = float(abs(z) / wts.sum())
    t0 = float((-np.angle(z) / (2 * np.pi)) * period % period)
    P = period
    tol = min(period / 6, 0.05)
    used = 0
    for _ in range(6):
        k = np.round((times - t0) / P)
        r = times - (t0 + k * P)
        sel = np.abs(r) < tol
        if sel.sum() < 4:
            break
        kk, tt, ww = k[sel], times[sel], wts[sel]
        if kk.max() - kk.min() >= 8:
            A = np.stack([np.ones_like(kk), kk], axis=1) * np.sqrt(ww)[:, None]
            sol, *_ = np.linalg.lstsq(A, tt * np.sqrt(ww), rcond=None)
            t0n, Pn = float(sol[0]), float(sol[1])
            if abs(Pn / period - 1) > 0.003:                # period must stay close to the tempo estimate
                Pn = P
                t0n = float(np.average(tt - kk * Pn, weights=ww))
        else:
            t0n, Pn = float(np.average(tt - kk * P, weights=ww)), P
        t0, P = t0n, Pn
        used = int(sel.sum())
        tol = max(0.012, tol * 0.6)
    k = np.round((times - t0) / P)
    r = times - (t0 + k * P)
    good = np.abs(r) < 0.02
    t0 = t0 % P
    return {"t0": t0, "period": P, "hits": int(good.sum()), "used": used, "concentration": round(conc, 3),
            "spread_ms": round(float(np.sqrt(np.mean(r[good] ** 2)) * 1000), 2) if good.any() else None}


def analyze_tempo(drums: np.ndarray, mix: np.ndarray, rms_drums_db: float) -> dict:
    src = drums if rms_drums_db > SILENT_DB else mix
    y = _mono22(src)
    oenv = librosa.onset.onset_strength(y=y, sr=ASR, hop_length=AHOP)
    tempo, beats = librosa.beat.beat_track(onset_envelope=oenv, sr=ASR, hop_length=AHOP, start_bpm=120)
    bpm = float(np.atleast_1d(tempo)[0])
    bpm = choose_tempo(oenv, bpm)
    bpm = refine_bpm(oenv, bpm)
    period = 60.0 / bpm
    t0 = grid_phase(oenv, bpm)                     # coarse (23 ms frames, biased by the analysis window)
    dur = len(y) / ASR
    fit = None
    for band in (KICK_BAND_HZ, None):              # kick band first; full band when the kick band has too few hits
        try:
            ot, ow = amp_onsets(y, band)
            fit = fit_grid_to_onsets(ot, ow, period, dur)
        except Exception:
            fit = None
        if fit and fit["hits"] >= 8 and fit["concentration"] > 0.35:
            fit["band"] = "kick band" if band else "full band"
            break
        fit = None
    grid = {"t0": round(t0, 4), "period": round(period, 5), "downbeat": 0, "beats_per_bar": 4,
            "fit": {"method": "coarse beat tracker"}}
    if fit:
        coarse = t0
        t0, period = fit["t0"], fit["period"]
        grid = {"t0": round(t0, 4), "period": round(period, 6), "downbeat": 0, "beats_per_bar": 4,
                "fit": {"method": "onset fit (" + fit["band"] + ")", "hits": fit["hits"], "spread_ms": fit["spread_ms"],
                        "coarse_t0": round(coarse, 4)}}
        bpm = 60.0 / period
    grid_beats = t0 + period * np.arange(int((dur - t0) / period) + 1)
    return {
        "bpm": round(bpm, 1), "bpm_exact": round(60.0 / period, 4), "half": round(bpm / 2, 1), "double": round(bpm * 2, 1),
        "beats": [round(float(t), 3) for t in grid_beats[:3000]],
        "grid": grid,
        "source": "drums stem" if src is drums else "full mix",
    }


PAD_TOLERANCE_S = 0.08      # a first downbeat up to this far before 0:00 is handled by padding, not by trimming a whole bar


def first_downbeat(grid: dict) -> float:
    """Time (s) of the first bar line that is not earlier than -PAD_TOLERANCE_S (may be slightly negative: pad)."""
    P, bpb = grid["period"], grid.get("beats_per_bar", 4)
    base = grid["t0"] + grid.get("downbeat", 0) * P
    bar = P * bpb
    k = np.ceil((-PAD_TOLERANCE_S - base) / bar - 1e-9)
    return float(base + k * bar)


TEMPO_SCALES = (0.5, 1.0, 2.0)


def effective_tempo(tempo: dict, settings: Optional[dict]) -> dict:
    """The working tempo/grid: detected values with the user's tempo scale (1/2x, 2x) and grid nudge (ms) applied.
    The effective grid is anchored on the (nudged) first downbeat, so downbeat = 0 and t0 = start of bar 1."""
    st = settings or {}
    scale = float(st.get("tempo_scale", 1.0))
    if scale not in TEMPO_SCALES:
        scale = 1.0
    nudge = float(st.get("grid_nudge_ms", 0.0)) / 1000.0
    g = tempo["grid"]
    fd = g.get("first_downbeat_s")
    if fd is None:
        fd = first_downbeat(g)
    exact = float(tempo.get("bpm_exact") or tempo["bpm"])
    period = g["period"] / scale
    out = dict(tempo)
    out["detected"] = {"bpm": tempo["bpm"], "bpm_exact": exact, "t0": g["t0"], "period": g["period"],
                       "first_downbeat_s": round(fd, 4)}
    out["scale"] = scale
    out["nudge_ms"] = round(nudge * 1000, 1)
    out["bpm"] = round(exact * scale, 1)
    out["bpm_exact"] = round(exact * scale, 4)
    out["half"] = round(exact / 2, 1)                  # the chips always offer the readings relative to the detected tempo
    out["double"] = round(exact * 2, 1)
    out["grid"] = {"t0": round(fd + nudge, 4), "period": round(period, 6), "downbeat": 0,
                   "beats_per_bar": g.get("beats_per_bar", 4), "first_downbeat_s": round(fd + nudge, 4),
                   "fit": g.get("fit")}
    out.pop("beats", None)
    return out


def camelot(pc: int, minor: bool) -> str:
    major_pc = (pc + 3) % 12 if minor else pc
    n = (8 + 7 * major_pc) % 12 or 12
    return f"{n}{'A' if minor else 'B'}"


def camelot_names() -> Dict[str, str]:
    out = {}
    for pc in range(12):
        for minor in (False, True):
            out[camelot(pc, minor)] = f"{NOTE_NAMES[pc]} {'minor' if minor else 'major'}"
    return out


def compatible_keys(code: str) -> List[dict]:
    """Camelot neighbours: same number +-1 (same letter) and the relative key (same number, other letter)."""
    names = camelot_names()
    n, letter = int(code[:-1]), code[-1]
    other = "B" if letter == "A" else "A"
    cands = [(f"{(n - 2) % 12 + 1}{letter}", "one step down (subdominant side)"),
             (f"{n % 12 + 1}{letter}", "one step up (dominant side)"),
             (f"{n}{other}", "relative " + ("major" if letter == "A" else "minor"))]
    return [{"camelot": c, "name": names[c], "relation": r} for c, r in cands]


def scale_pcs(pc: int, minor: bool) -> List[int]:
    return [(pc + s) % 12 for s in (MINOR_STEPS if minor else MAJOR_STEPS)]


KEY_REL_GAP = 0.12      # best key within this correlation of its relative major/minor -> "not sure"
KEY_RUNNER_GAP = 0.03   # ... or within this of any other key


def key_name(pc: int, minor: bool) -> str:
    return f"{NOTE_NAMES[pc]} {'minor' if minor else 'major'}"


def parse_key(name) -> Optional[tuple]:
    """'C minor' / 'D# major' -> (pc, minor); None if it is not a valid key name."""
    try:
        t, m = str(name).strip().split()
        if t in NOTE_NAMES and m in ("major", "minor"):
            return NOTE_NAMES.index(t), m == "minor"
    except Exception:
        pass
    return None


def key_info(pc: int, minor: bool) -> dict:
    return {
        "name": key_name(pc, minor), "tonic": NOTE_NAMES[pc], "mode": "minor" if minor else "major", "pc": pc,
        "camelot": camelot(pc, minor),
        "relative": key_name((pc + 3) % 12 if minor else (pc + 9) % 12, not minor),
        "scale_notes": [NOTE_NAMES[p] for p in scale_pcs(pc, minor)],
        "scale_pcs": scale_pcs(pc, minor),
        "compatible": compatible_keys(camelot(pc, minor)),
    }


def match_key(chroma: np.ndarray) -> dict:
    """chroma: 12 vector (weights). Returns key info using Krumhansl-Kessler profiles, plus how sure we are:
    `margin` (best minus runner-up), `uncertain` (relative key or another key is almost as good) and `candidates`."""
    c = np.asarray(chroma, dtype=float)
    if c.std() < 1e-12:
        return {"name": "unknown", "confidence": 0.0, "uncertain": True, "candidates": []}
    scores = []
    for pc in range(12):
        for minor, prof in ((False, MAJOR_PROFILE), (True, MINOR_PROFILE)):
            r = np.corrcoef(c, np.roll(prof, pc))[0, 1]
            scores.append((float(r), pc, minor))
    scores.sort(reverse=True)
    best, second = scores[0], scores[1]
    pc, minor = best[1], best[2]
    rel_pc = (pc + 3) % 12 if minor else (pc + 9) % 12
    rel_r = next(r for r, p, m in scores if p == rel_pc and m == (not minor))
    gap = best[0] - second[0]
    uncertain = bool(best[0] - rel_r < KEY_REL_GAP or gap < KEY_RUNNER_GAP)
    conf = float(np.clip(best[0] * 0.7 + gap * 3.0, 0, 1))
    if uncertain:
        conf = min(conf, 0.45)
    cands = [{"name": key_name(p, m), "tonic": NOTE_NAMES[p], "mode": "minor" if m else "major", "pc": p,
              "correlation": round(r, 3)} for r, p, m in scores[:4]]
    if not any(x["pc"] == rel_pc and x["mode"] == ("major" if minor else "minor") for x in cands):
        cands[-1] = {"name": key_name(rel_pc, not minor), "tonic": NOTE_NAMES[rel_pc], "mode": "major" if minor else "minor",
                     "pc": rel_pc, "correlation": round(rel_r, 3)}
    out = key_info(pc, minor)
    out.update({"correlation": round(best[0], 3), "confidence": round(conf, 2), "margin": round(gap, 3),
                "relative_gap": round(best[0] - rel_r, 3), "uncertain": uncertain,
                "runner_up": key_name(second[1], second[2]), "runner_up_correlation": round(second[0], 3),
                "candidates": cands})
    return out


TONIC_EVIDENCE_DECISIVE = 0.35
KEY_CORR_WEIGHT = 2.0


def tonic_evidence(pc: int, minor: bool, bass_hist: Optional[List[float]], chords: Optional[dict]) -> float:
    """How strongly the bass and the chord roots point at `pc` as the tonic of a major/minor key:
    share of bass energy on the tonic, time share of tonic chords of the matching mode, first/last chord."""
    score = 0.0
    if bass_hist and sum(bass_hist) > 0:
        score += float(bass_hist[pc]) / float(sum(bass_hist))
    segs = [sg for sg in (chords or {}).get("segments", []) if sg.get("chord") not in (None, "N")]
    if segs:
        tot = sum(sg["end"] - sg["start"] for sg in segs) or 1.0

        def root_minor(name):
            r = name[:2] if len(name) > 1 and name[1] == "#" else name[:1]
            return NOTE_NAMES.index(r), (name[len(r):].startswith("m") and not name[len(r):].startswith("maj"))
        share = 0.0
        for sg in segs:
            r, mn = root_minor(sg["chord"])
            if r == pc:
                share += (sg["end"] - sg["start"]) * (1.0 if mn == minor else 0.5)
        score += share / tot
        for sg in (segs[0], segs[-1]):
            r, mn = root_minor(sg["chord"])
            if r == pc:
                score += 0.2 if mn == minor else 0.1
    return score


def resolve_key(key: dict, bass_hist: Optional[List[float]], chords: Optional[dict]) -> dict:
    """The chroma match alone cannot tell a key from its relative major/minor. Weigh the top candidates (best, relative,
    runner-up) by tonic evidence from the bass pitch histogram and the chord roots (tonic chord share, first / last
    chord) on top of their chroma correlation. If the evidence overturns the chroma pick, or the chroma was close
    already, the result is flagged `uncertain` ("not sure") and both readings stay in `candidates` for the menu."""
    if not key.get("candidates"):
        return key
    cands = key["candidates"][:3]
    top_r = cands[0]["correlation"]
    ev = []
    for i, cd in enumerate(cands):
        e = tonic_evidence(cd["pc"], cd["mode"] == "minor", bass_hist, chords) + KEY_CORR_WEIGHT * (cd["correlation"] - top_r)
        ev.append((e, i, cd))
    ev.sort(key=lambda t: (-t[0], t[1]))
    top, nxt = ev[0], ev[1]
    changed = top[2]["name"] != key["name"]
    decisive = (top[0] - nxt[0]) >= TONIC_EVIDENCE_DECISIVE
    uncertain = bool(key.get("uncertain") or changed) and not (decisive and not changed and not key.get("uncertain"))
    if not changed and not uncertain:
        return key
    cd = top[2]
    new = key_info(cd["pc"], cd["mode"] == "minor")
    new.update({k: v for k, v in key.items() if k not in new and k not in ("runner_up", "runner_up_correlation")})
    new["correlation"] = cd["correlation"]
    new["uncertain"] = uncertain
    new["confidence"] = round(min(0.45, key["confidence"]) if uncertain else key["confidence"], 2)
    others = [e for e in ev if e[2]["name"] != new["name"]]
    new["runner_up"] = others[0][2]["name"]
    new["runner_up_correlation"] = others[0][2]["correlation"]
    new["candidates"] = [cd] + [e[2] for e in ev[1:]] + key["candidates"][3:]
    new["evidence"] = {"picked_by": "bass + chord roots", "scores": {e[2]["name"]: round(e[0], 2) for e in ev},
                       "chroma_pick": key["name"]}
    return new


def key_from_user(name: str, auto: Optional[dict]) -> dict:
    """The key the user picked from the menu (settings['key']); everything key-dependent is rebuilt from it."""
    pc, minor = parse_key(name)
    k = key_info(pc, minor)
    k.update({"confidence": 1.0, "uncertain": False, "user_set": True, "margin": None,
              "candidates": (auto or {}).get("candidates", []), "auto_name": (auto or {}).get("name"),
              "runner_up": (auto or {}).get("name") if (auto or {}).get("name") != k["name"] else (auto or {}).get("runner_up"),
              "correlation": (auto or {}).get("correlation"), "tuning_cents": (auto or {}).get("tuning_cents")})
    return k


# ---- key: templates-v2 ------------------------------------------------------------------------
# Major/minor chroma templates (index 0 = tonic) and a bias for minor, learned by logistic regression on the features of
# key_features(): GiantSteps key (200 EDM previews) + GTZAN (837 clips, Lerch key labels). 5-fold cross-validated MIREX
# score (unseen tracks): EDM 0.684 (60 % exact), GTZAN 0.727 (66 % exact). See research/key/README.md.
# The features must stay exactly as in the training run: any change to key_features() needs new templates.
KEY_TEMPLATES = {
    "major": np.array([1.62721, -0.85901, 0.3418, -0.70929, 1.04766, -0.13621,
                      -0.94914, 1.3475, -0.29143, -0.02102, -1.43855, 0.04048]),
    "minor": np.array([1.08697, -0.30926, -0.25906, 0.40866, -0.00545, -0.45897,
                      -0.2477, 0.97236, -0.41104, -0.67854, 0.18711, -0.28508]),
    "minor_bias": 3.73954,
}
KEY_SR = 11025
KEY_HOP = 1024
KEY_UNSURE_PROB = 0.45      # top probability below this -> "not sure"
KEY_UNSURE_GAP = 0.10       # ... or the runner-up is this close


def key_features(y22: np.ndarray) -> tuple:
    """(chroma12, tuning_cents) of a mono 22.05 kHz signal: log-compressed, spectrally whitened, tuning-aligned chroma of
    the harmonic part. chroma12 sums to 1 (all zeros for silence)."""
    y = np.asarray(y22, dtype=np.float32)
    if y.size == 0 or float(np.abs(y).max()) < 1e-5:
        return np.zeros(12), 0.0
    y = librosa.resample(y, orig_sr=ASR, target_sr=KEY_SR, res_type="soxr_hq")
    y = librosa.effects.harmonic(y, margin=2.0)
    X = np.abs(librosa.cqt(y, sr=KEY_SR, hop_length=KEY_HOP, fmin=librosa.note_to_hz("C1"), n_bins=252,
                           bins_per_octave=36))
    X = X[36:]                                                  # C2 .. B7
    X = np.log1p(1000 * X / (X.max() + 1e-9))
    X = np.maximum(X - ndi.uniform_filter1d(X, 36, axis=0), 0)  # whiten: keep what stands above its surroundings
    sub = X.sum(1).reshape(-1, 3).sum(0)                        # energy per third of a semitone
    k = int(np.argmax(sub))
    X = np.roll(X, 2 if k == 2 else 1 - k, axis=0)          # centre sub-bin = in tune; k=2 is 33 c flat of the next note
    c = X.reshape(-1, 12, 3, X.shape[1]).sum(0).sum(1)          # (12, frames)
    c = (c * c.sum(0)).sum(1)                                   # loud, tonal frames count most
    lo, mid, hi = float(sub[(k - 1) % 3]), float(sub[k]), float(sub[(k + 1) % 3])
    curve = lo - 2 * mid + hi
    frac = 0.5 * (lo - hi) / curve if curve < 0 else 0.0        # parabolic peak between the three thirds
    cents = ((k + frac) * 100 / 3 + 50) % 100 - 50
    return c / (c.sum() + 1e-9), float(np.clip(cents, -50, 50))


def analyze_key(mix: np.ndarray) -> dict:
    """Key of a mix: a mark22() signal, or raw 44.1 kHz audio (as for every analyze_*). The harmonic part is extracted
    here. `confidence` is the probability of the best of the 24 keys."""
    chroma, cents = key_features(_mono22(mix))
    if chroma.std() < 1e-12:
        return {"name": "unknown", "confidence": 0.0, "uncertain": True, "candidates": []}
    rot = np.stack([np.roll(chroma, -pc) for pc in range(12)])
    rot = (rot - rot.mean(-1, keepdims=True)) / (rot.std(-1, keepdims=True) + 1e-9)
    s = np.concatenate([rot @ KEY_TEMPLATES["major"], rot @ KEY_TEMPLATES["minor"] + KEY_TEMPLATES["minor_bias"]])
    prob = np.exp(s - s.max())
    prob /= prob.sum()                                          # 0..11 major C..B, 12..23 minor
    order = [int(i) for i in np.argsort(-prob)]

    def cand(i: int) -> dict:
        pc, minor, p = i % 12, i >= 12, round(float(prob[i]), 3)
        return {"name": key_name(pc, minor), "tonic": NOTE_NAMES[pc], "mode": "minor" if minor else "major", "pc": pc,
                "correlation": p, "probability": p}

    best, second = order[0], order[1]
    pc, minor = best % 12, best >= 12
    rel = (pc + 3) % 12 if minor else (pc + 9) % 12 + 12
    p1, p2 = float(prob[best]), float(prob[second])
    cands = [cand(i) for i in order[:4]]
    if rel not in order[:4]:
        cands[-1] = cand(rel)
    out = key_info(pc, minor)
    out.update({"correlation": round(p1, 3), "confidence": round(p1, 2), "margin": round(p1 - p2, 3),
                "relative_gap": round(p1 - float(prob[rel]), 3),
                "uncertain": bool(p1 < KEY_UNSURE_PROB or p1 - p2 < KEY_UNSURE_GAP),
                "runner_up": key_name(second % 12, second >= 12), "runner_up_correlation": round(p2, 3),
                "candidates": cands, "tuning_cents": round(cents, 1), "method": "templates-v2"})
    return out


# ---------------------------------------------------------------- transcription
def _cqt_mag(y22: np.ndarray) -> np.ndarray:
    C = librosa.cqt(y22, sr=ASR, hop_length=AHOP, fmin=CQT_FMIN, n_bins=CQT_BINS, bins_per_octave=12,
                    filter_scale=1.0, res_type="soxr_hq")
    return np.abs(C)


def _suppress_harmonics(cands: List[int], mag_col: np.ndarray) -> List[int]:
    kept: List[int] = []
    for c in sorted(cands, key=lambda i: -mag_col[i]):
        harmonic = any((c - k) in (12, 19, 24, 28) and mag_col[c] < 0.9 * mag_col[k] for k in kept)
        if not harmonic:
            kept.append(c)
    return kept


def transcribe(mag: np.ndarray, lo: int, hi: int, poly: int) -> List[dict]:
    """mag: (bins, frames). Returns events [{start,end,midi,vel,energy}]."""
    nb, nt = mag.shape
    b_lo, b_hi = max(0, lo - CQT_MIDI0), min(nb, hi - CQT_MIDI0)
    sub = mag[b_lo:b_hi]
    frame_max = sub.max(axis=0)
    ref = float(np.percentile(frame_max, 95)) + 1e-9
    gate = 0.12 * ref
    local = sub == ndi.maximum_filter(sub, size=(3, 1), mode="nearest")
    active = np.zeros((sub.shape[0], nt), dtype=bool)
    for t in range(nt):
        if frame_max[t] < gate:
            continue
        col = sub[:, t]
        rel = 0.30 if poly == 1 else 0.25
        cands = [int(i) for i in np.nonzero(local[:, t] & (col >= rel * frame_max[t]) & (col >= gate))[0]]
        cands = _suppress_harmonics(cands, col)[:poly]
        for c in cands:
            active[c, t] = True
    # close short gaps (<=2 frames) and drop very short notes
    min_frames = max(2, int(round(MIN_NOTE_SEC * ASR / AHOP)))
    events = []
    for i in range(active.shape[0]):
        row = ndi.binary_closing(active[i], structure=np.ones(3), border_value=0) | active[i]
        if not row.any():
            continue
        lab, n = ndi.label(row)
        for k in range(1, n + 1):
            idx = np.nonzero(lab == k)[0]
            if len(idx) < min_frames:
                continue
            s, e = idx[0], idx[-1] + 1
            energy = float(sub[i, s:e].mean() / ref)
            events.append({
                "start": round(s * AHOP / ASR, 3), "end": round(e * AHOP / ASR, 3),
                "midi": int(i + b_lo + CQT_MIDI0), "vel": int(np.clip(30 + 90 * min(energy, 1.0), 30, 120)),
                "energy": energy,
            })
    events.sort(key=lambda ev: (ev["start"], ev["midi"]))
    return events


def transcriber_mode() -> str:
    """STEMLAB_TRANSCRIBER: "auto" (default: Basic Pitch when it loads, else CQT), "basicpitch" or "cqt"."""
    m = (os.environ.get("STEMLAB_TRANSCRIBER") or "auto").strip().lower()
    return m if m in ("auto", "basicpitch", "cqt") else "auto"


BP_MIN_SHARE = 0.30     # Basic Pitch finding fewer than this share of the CQT transcriber's notes counts as a failed run


def transcribe_stem(y22: np.ndarray, lo: int, hi: int, poly: int, warn=None, label: str = "a stem",
                    default: str = "auto") -> tuple:
    """Raw note events for one pitched stem: Basic Pitch (ONNX) when available, else the CQT method (with a visible warning
    through `warn`). Returns (events, transcriber_id). refine_events() (onset snap, octave smoothing, ...) runs afterwards
    on either result."""
    mode = transcriber_mode()
    if mode == "auto":
        mode = default                      # "cqt" = the fast path (Fast quality / over the time budget)
    cqt = lambda: transcribe(_cqt_mag(y22), lo, hi, poly)
    if mode != "cqt":
        try:
            from . import bpitch
            if not bpitch.available():
                raise RuntimeError(bpitch.unavailable_reason() or "not available")
            ev = bpitch.transcribe(y22, lo, hi, poly)
            ref = cqt()
            if len(ref) >= 8 and len(ev) < BP_MIN_SHARE * len(ref):
                if warn:
                    warn(f"Basic Pitch found far fewer notes than the CQT method on {label} (typical for pure sub-bass tones); used the CQT result for it.")
                return ref, "cqt"
            return ev, "basic-pitch"
        except Exception as e:
            if warn:
                warn("Basic Pitch audio-to-MIDI is unavailable (" + str(e)[:160] + "); notes/MIDI come from the older CQT method (less accurate).")
    return cqt(), "cqt"


def summarize_events(events: List[dict], key: dict) -> dict:
    if not events:
        return {"pitch_classes": [], "used_notes": [], "notes": [], "in_key": {}, "stem_key": None}
    pcw = np.zeros(12)
    midiw: Dict[int, float] = {}
    for ev in events:
        w = (ev["end"] - ev["start"]) * ev["energy"]
        pcw[ev["midi"] % 12] += w
        midiw[ev["midi"]] = midiw.get(ev["midi"], 0.0) + w
    mx = pcw.max()
    share = pcw / pcw.sum()
    pcs = [{"note": NOTE_NAMES[i], "pc": i, "weight": round(float(pcw[i] / mx), 3), "share": round(float(share[i]), 3)}
           for i in range(12)]
    used = [p for p in sorted(pcs, key=lambda p: -p["weight"]) if p["weight"] >= USED_THRESHOLD]
    scale = set(key.get("scale_pcs", []))
    in_key = {p["note"]: (p["pc"] in scale) for p in used} if scale else {}
    mmx = max(midiw.values())
    notes = [{"note": note_name(m), "midi": m, "weight": round(w / mmx, 3)}
             for m, w in sorted(midiw.items()) if w / mmx >= 0.05]
    stem_key = match_key(pcw) if len(used) >= 3 else None
    if stem_key:
        stem_key = {k: stem_key[k] for k in ("name", "camelot", "confidence", "correlation")}
    return {"pitch_classes": pcs, "used_notes": used, "notes": notes, "in_key": in_key, "stem_key": stem_key}


# ---- note timing: onset snapping, octave smoothing, quantize -----------------------------------
SNAP_WINDOW_S = 0.030          # note starts snap to the nearest detected onset within this distance
SPLIT_GUARD_S = 0.06           # a fresh attack this far inside a note splits it (repeated same-pitch notes)
SPLIT_RATIO = 3.0              # ... if the note's own fundamental rises by this factor after dipping
OCTAVE_BLIP_S = 0.20           # short notes jumping +-12 from both neighbours are octave errors


def stem_onsets(y22: np.ndarray, fmax_hz: Optional[float] = None):
    """Onset times (s) and strengths of a stem from log-magnitude spectral flux at a 5.8 ms hop (STFT frames of 46 ms
    are centred, so a rising edge shows up within a few ms of where it really starts)."""
    hop, nfft = 128, 1024
    S = np.abs(librosa.stft(y22.astype(np.float32), n_fft=nfft, hop_length=hop))
    if fmax_hz:
        S = S[: int(fmax_hz / (ASR / nfft)) + 1]
    L = np.log1p(200.0 * S)
    flux = np.maximum(L[:, 2:] - L[:, :-2], 0).sum(axis=0)
    flux = np.concatenate([[0, 0], flux])
    flux = ndi.uniform_filter1d(flux, 3, mode="nearest")
    if flux.max() <= 0:
        return np.array([]), np.array([])
    pk = librosa.util.peak_pick(flux, pre_max=6, post_max=6, pre_avg=12, post_avg=12, delta=0.12 * float(flux.max()), wait=8)
    # the flux of a rising edge peaks about when the window has absorbed half of it: report the frame time
    return pk * hop / ASR, flux[pk]


def snap_starts(events: List[dict], on_t: np.ndarray, window: float = SNAP_WINDOW_S) -> List[dict]:
    """Move each note start to the nearest detected onset within `window` seconds (end unchanged)."""
    if len(on_t) == 0:
        return events
    for ev in events:
        i = int(np.argmin(np.abs(on_t - ev["start"])))
        if abs(on_t[i] - ev["start"]) <= window and ev["end"] - on_t[i] >= 0.03:
            ev["start"] = round(float(on_t[i]), 4)
    return events


PITCH_SNAP_BEFORE_S = 0.08     # search window for a note's attack: this much before / after the transcribed start
PITCH_SNAP_AFTER_S = 0.05
PITCH_BAND = (0.75, 1.45)       # band around the fundamental (x f0) whose envelope defines the attack
ATTACK_RATIO = 2.0             # the note's own fundamental must rise by at least this factor across the attack


def pitch_aware_start(y22: np.ndarray, start: float, end: float, midi: int, floor: float) -> Optional[float]:
    """Attack time of a note near its transcribed start, from the amplitude envelope of a band around ITS fundamental
    (so neighbouring notes / harmonics of other pitches do not create false attacks). None when there is no clear attack
    (legato note): the caller keeps the transcribed start."""
    from scipy.signal import butter, sosfiltfilt, hilbert
    f0 = float(librosa.midi_to_hz(midi))
    a = max(0, int((start - PITCH_SNAP_BEFORE_S - 0.15) * ASR))
    b = min(len(y22), int((start + PITCH_SNAP_AFTER_S + 0.1) * ASR))
    if b - a < 0.2 * ASR:
        return None
    lo, hi = f0 * PITCH_BAND[0], min(f0 * PITCH_BAND[1], ASR / 2 * 0.9)
    seg = sosfiltfilt(butter(3, [lo, hi], btype="band", fs=ASR, output="sos"), y22[a:b].astype(np.float64))
    env = np.abs(hilbert(seg))
    sm = max(int(ASR * 1.2 / f0), int(0.004 * ASR))
    e_s = ndi.uniform_filter1d(env, sm, mode="nearest")
    t = (np.arange(len(e_s)) + a) / ASR
    w = (t >= start - PITCH_SNAP_BEFORE_S) & (t <= start + PITCH_SNAP_AFTER_S) & (np.arange(len(e_s)) > int(0.12 * ASR))
    if not w.any():
        return None
    d = np.diff(e_s, prepend=e_s[0])
    d = ndi.uniform_filter1d(d, max(1, sm // 2), mode="nearest")
    idx = np.nonzero(w)[0]
    k = idx[int(np.argmax(d[idx]))]
    pre = e_s[max(0, k - int(0.045 * ASR)): max(1, k - int(0.012 * ASR))]
    post = e_s[min(len(e_s) - 1, k + int(0.012 * ASR)): min(len(e_s), k + int(0.05 * ASR))]
    if pre.size == 0 or post.size == 0:
        return None
    if post.max() < max(ATTACK_RATIO * (pre.min() + 1e-9), floor):
        return None
    # the rise itself (3 ms smoothing) gives the sample-accurate time
    f_s = ndi.uniform_filter1d(env, max(1, int(0.003 * ASR)), mode="nearest")
    df = np.diff(f_s, prepend=f_s[0])
    lo_i, hi_i = max(0, k - int(0.02 * ASR)), min(len(df), k + int(0.02 * ASR))
    q = lo_i + int(np.argmax(df[lo_i:hi_i]))
    return float((q + a) / ASR)


def snap_starts_pitch(events: List[dict], y22: np.ndarray) -> List[dict]:
    floor = 0.02 * float(np.abs(y22).max() + 1e-9)
    for ev in events:
        try:
            t = pitch_aware_start(y22, ev["start"], ev["end"], ev["midi"], floor)
        except Exception:
            t = None
        ev["_att"] = t is not None
        if t is not None and ev["end"] - t >= 0.03:
            ev["start"] = round(t, 4)
    return events


def merge_pitch_flutter(events: List[dict], gap: float = 0.04) -> List[dict]:
    """Monophonic stems: the pitch tracker flaps between neighbouring semitones inside one sustained note. Join
    consecutive notes (<= 1 semitone apart, touching) when the second has no fresh attack of its own."""
    out: List[dict] = []
    for e in sorted(events, key=lambda x: x["start"]):
        if out and not e.get("_att", True) and abs(out[-1]["midi"] - e["midi"]) <= 1 and e["start"] - out[-1]["end"] < gap:
            p = out[-1]
            if (e["end"] - e["start"]) > (p["end"] - p["start"]):
                p["midi"] = e["midi"]
            p["end"] = max(p["end"], e["end"]); p["energy"] = max(p["energy"], e["energy"])
        else:
            out.append(e)
    return out


def inner_attacks(y22: np.ndarray, ev: dict) -> List[float]:
    """Times of fresh attacks of the note's own fundamental inside a long note (same pitch struck again): the band
    envelope must dip and then rise again by ATTACK_RATIO."""
    from scipy.signal import butter, sosfiltfilt, hilbert, find_peaks
    if ev["end"] - ev["start"] < 2 * SPLIT_GUARD_S + 0.05:
        return []
    f0 = float(librosa.midi_to_hz(ev["midi"]))
    a = max(0, int((ev["start"] - 0.1) * ASR)); b = min(len(y22), int((ev["end"] + 0.1) * ASR))
    lo, hi = f0 * PITCH_BAND[0], min(f0 * PITCH_BAND[1], ASR / 2 * 0.9)
    seg = sosfiltfilt(butter(3, [lo, hi], btype="band", fs=ASR, output="sos"), y22[a:b].astype(np.float64))
    env = np.abs(hilbert(seg))
    sm = max(int(ASR * 1.2 / f0), int(0.004 * ASR))
    e_s = ndi.uniform_filter1d(env, sm, mode="nearest")
    d = ndi.uniform_filter1d(np.diff(e_s, prepend=e_s[0]), max(1, sm // 2), mode="nearest")
    pk, _ = find_peaks(d, height=0.0, distance=int(0.05 * ASR))
    f_s = ndi.uniform_filter1d(env, max(1, int(0.003 * ASR)), mode="nearest")
    df = np.diff(f_s, prepend=f_s[0])
    out = []
    for k in pk:
        t = (k + a) / ASR
        if not (ev["start"] + SPLIT_GUARD_S < t < ev["end"] - SPLIT_GUARD_S):
            continue
        pre = e_s[max(0, k - int(0.045 * ASR)): max(1, k - int(0.012 * ASR))]
        post = e_s[k + int(0.012 * ASR): min(len(e_s), k + int(0.05 * ASR))]
        if pre.size == 0 or post.size == 0:
            continue
        if post.max() >= SPLIT_RATIO * (pre.min() + 1e-9) and post.max() > 0.15 * e_s.max():
            lo_i, hi_i = max(0, k - int(0.02 * ASR)), min(len(df), k + int(0.02 * ASR))
            out.append((lo_i + int(np.argmax(df[lo_i:hi_i])) + a) / ASR)
    return out


def split_repeated(events: List[dict], y22: np.ndarray) -> List[dict]:
    """Monophonic stems: split a note where its own fundamental is struck again."""
    out = []
    for ev in events:
        try:
            cuts = inner_attacks(y22, ev)
        except Exception:
            cuts = []
        a = ev["start"]
        for c in cuts:
            out.append({**ev, "start": round(a, 4), "end": round(c, 4)})
            a = c
        out.append({**ev, "start": round(a, 4)})
    return out


def smooth_octaves(events: List[dict]) -> List[dict]:
    """Monophonic stems: a short note that sits exactly an octave (or two) away from BOTH neighbours, while the
    neighbours agree with each other, is an octave error of the pitch tracker -> fold it onto the neighbours' octave.
    Sustained notes (or runs of notes) at the new octave are left alone, so real octave leaps survive."""
    ev = sorted(events, key=lambda e: e["start"])
    for _ in range(2):
        for i in range(1, len(ev) - 1):
            a, b, c = ev[i - 1], ev[i], ev[i + 1]
            dur = b["end"] - b["start"]
            if abs(a["midi"] - c["midi"]) > 2 or dur >= OCTAVE_BLIP_S:
                continue
            ref = (a["midi"] + c["midi"]) / 2.0
            d = b["midi"] - ref
            if abs(d) >= 10:
                shift = -12 * int(round(d / 12.0))
                if shift and abs(b["midi"] + shift - ref) < abs(d):
                    b["midi"] = int(b["midi"] + shift)
    return ev


def refine_events(events: List[dict], y22: np.ndarray, poly: int, fmax_hz: Optional[float] = None) -> List[dict]:
    """Timing/octave clean-up applied after transcribe(): onset-aligned starts, repeated-note splits and octave-error
    smoothing (monophonic stems)."""
    if not events:
        return events
    if poly == 1:
        events = smooth_octaves(events)
        events = _merge_same(events)
        events = snap_starts_pitch(events, y22)
        events = merge_pitch_flutter(events)
        events = split_repeated(events, y22)
    else:
        try:
            on_t, _ = stem_onsets(y22, fmax_hz)
        except Exception:
            on_t = np.array([])
        events = snap_starts(events, on_t)
    if poly == 1:                                   # no overlaps in a monophonic line
        events.sort(key=lambda e: e["start"])
        for a, b in zip(events, events[1:]):
            if a["end"] > b["start"]:
                a["end"] = max(a["start"] + 0.02, b["start"])
    for e in events:
        e.pop("_att", None)
    return sorted(events, key=lambda e: (e["start"], e["midi"]))


def _merge_same(events: List[dict], gap: float = 0.05) -> List[dict]:
    """After octave folding, neighbouring fragments of the same pitch (gap < `gap`) are one note again."""
    out: List[dict] = []
    for e in sorted(events, key=lambda x: x["start"]):
        if out and out[-1]["midi"] == e["midi"] and e["start"] - out[-1]["end"] < gap:
            out[-1]["end"] = max(out[-1]["end"], e["end"])
            out[-1]["energy"] = max(out[-1]["energy"], e["energy"])
        else:
            out.append(dict(e))
    return out


def grid_times(grid: dict, step_div: int, t_max: float) -> np.ndarray:
    """Grid positions (s) every period/step_div, from before 0 to t_max."""
    step = grid["period"] / step_div
    k0 = int(np.floor((0 - grid["t0"]) / step)) - 1
    k1 = int(np.ceil((t_max - grid["t0"]) / step)) + 1
    return grid["t0"] + step * np.arange(k0, k1 + 1)


def quantize_time(t: float, grid: dict, step_div: int, strength: float) -> float:
    step = grid["period"] / step_div
    q = grid["t0"] + round((t - grid["t0"]) / step) * step
    return t + strength * (q - t)


QUANT_DIV = {"off": 0, "1/16": 4, "1/8": 2}


def write_midi(events: List[dict], bpm: float, path: Path, name: str, offset_s: float = 0.0) -> None:
    """events: dicts with start/end (s), midi, vel. `offset_s` is subtracted from every time (notes that end before 0
    are dropped, notes crossing 0 are cut). The file's tempo is `bpm`, so a clip dropped at bar 1 follows the grid."""
    tpb = 480
    mid = mido.MidiFile(ticks_per_beat=tpb)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("track_name", name=name, time=0))
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(max(1.0, bpm)), time=0))
    tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    msgs = []
    for ev in events:
        a, b = ev["start"] - offset_s, ev["end"] - offset_s
        if b <= 0.001:
            continue
        a = max(a, 0.0)
        s = int(round(a * bpm / 60 * tpb))
        e = max(s + 1, int(round(b * bpm / 60 * tpb)))
        msgs.append((s, 1, "note_on", ev["midi"], ev["vel"]))
        msgs.append((e, 0, "note_off", ev["midi"], 0))
    msgs.sort(key=lambda m: (m[0], m[1]))
    last = 0
    for t, _, kind, note, vel in msgs:
        tr.append(mido.Message(kind, note=int(note), velocity=int(vel), time=t - last))
        last = t
    tr.append(mido.MetaMessage("end_of_track", time=0))
    mid.save(str(path))


def read_midi_events(path: Path) -> tuple:
    """(events [{start,end,midi,vel,energy}] in seconds, track name, tempo bpm) of a single-track file StemLab wrote."""
    mid = mido.MidiFile(str(path))
    tempo, name, t, open_, evs = 500000, "", 0.0, {}, []
    tpb = mid.ticks_per_beat
    for msg in mid.tracks[0]:
        t += mido.tick2second(msg.time, tpb, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "track_name":
            name = msg.name
        elif msg.type == "note_on" and msg.velocity > 0:
            open_.setdefault(msg.note, []).append((t, msg.velocity))
        elif msg.type in ("note_off", "note_on") and msg.note in open_ and open_[msg.note]:
            a, v = open_[msg.note].pop(0)
            evs.append({"start": a, "end": t, "midi": msg.note, "vel": v, "energy": 1.0})
    return sorted(evs, key=lambda e: (e["start"], e["midi"])), name, mido.tempo2bpm(tempo)


def rewrite_midi(src: Path, dst: Path, bpm: float, offset_s: float = 0.0, shift_notes: int = 0,
                 nudge_s: float = 0.0, quant: str = "off", strength: float = 1.0, grid: Optional[dict] = None,
                 quantize: bool = True) -> None:
    """Export-time rewrite of a StemLab MIDI file: tempo = the working BPM, `nudge_s` moves the notes with the grid,
    `offset_s` makes bar 1 beat 1 = tick 0, optional transpose and quantize (starts snap to the working grid,
    `strength` 0..1; note lengths are kept)."""
    evs, name, _ = read_midi_events(src)
    div = QUANT_DIV.get(quant, 0)
    for e in evs:
        e["start"] += nudge_s; e["end"] += nudge_s
        if div and quantize and grid and strength > 0:
            d = quantize_time(e["start"], grid, div, strength) - e["start"]
            e["start"] += d; e["end"] += d
        e["midi"] = int(np.clip(e["midi"] + shift_notes, 0, 127))
    write_midi(evs, bpm, dst, name, offset_s)


# ---------------------------------------------------------------- chords
CHORD_TYPES = {  # suffix: (intervals, template weights, complexity penalty)
    "": ([0, 4, 7], [1.0, 0.85, 0.9], 0.0),
    "m": ([0, 3, 7], [1.0, 0.85, 0.9], 0.0),
    "7": ([0, 4, 7, 10], [1.0, 0.85, 0.9, 0.55], 0.05),
    "m7": ([0, 3, 7, 10], [1.0, 0.85, 0.9, 0.55], 0.05),
    "maj7": ([0, 4, 7, 11], [1.0, 0.85, 0.9, 0.55], 0.06),
    "sus2": ([0, 2, 7], [1.0, 0.8, 0.9], 0.07),
    "sus4": ([0, 5, 7], [1.0, 0.8, 0.9], 0.07),
}
BASS_BONUS = 0.30         # bass root on a chord's root (per beat, bass+midbass stems)
BASS_MISS = 0.12          # ... minus this when the strongest bass note is not in the chord at all
SELF_TRANSITION = 0.55    # Viterbi stay probability per beat (was 0.8: whole tracks collapsed into one chord)
CHORD_SILENT_REL = 0.12   # a beat whose harmonic RMS is below this x the loud-beat RMS is "N" (drum-only bars)
CHORD_SILENT_DB = -48.0


def _chord_states():
    names, roots, tmpl, pen = [], [], [], []
    for suf, (iv, w, pn) in CHORD_TYPES.items():
        for r in range(12):
            t = np.zeros(12)
            for i, wt in zip(iv, w):
                t[(r + i) % 12] = wt
            names.append(NOTE_NAMES[r] + suf); roots.append(r); tmpl.append(t / np.linalg.norm(t)); pen.append(pn)
    return names, np.array(roots), np.array(tmpl), np.array(pen)


def _chord_pcs(name: str) -> List[int]:
    root = 1 if len(name) > 1 and name[1] == "#" else 0
    r = NOTE_NAMES.index(name[:root + 1])
    return [(r + i) % 12 for i in CHORD_TYPES[name[root + 1:]][0]]


def _beat_sync(chroma: np.ndarray, bounds_frames: np.ndarray) -> np.ndarray:
    out = np.zeros((12, len(bounds_frames) - 1))
    for i in range(len(bounds_frames) - 1):
        a, b = bounds_frames[i], max(bounds_frames[i + 1], bounds_frames[i] + 1)
        pad = int((b - a) * 0.12)                       # skip the transition edges of each beat
        seg = chroma[:, a + pad: max(a + pad + 1, b - pad)]
        if seg.shape[1] == 0:
            seg = chroma[:, min(a, chroma.shape[1] - 1): min(a, chroma.shape[1] - 1) + 1]
        out[:, i] = seg.mean(axis=1)
    return out


def progression_text(segments: List[dict]):
    """Chord names with consecutive repeats collapsed; if the sequence is a repeating loop, return just the loop."""
    seq = []
    for sg in segments:
        if sg["chord"] != "N" and (not seq or seq[-1] != sg["chord"]):
            seq.append(sg["chord"])
    if not seq:
        return [], ""
    best = seq
    for L in range(1, len(seq) // 2 + 1):
        if all(seq[i] == seq[i % L] for i in range(len(seq))) and len(seq) >= 2 * L:
            best = seq[:L]
            break
    else:
        best = seq[:8]
    return best, " \u2013 ".join(best)


def analyze_chords(harm: np.ndarray, bass: np.ndarray, grid: dict, duration: float) -> dict:
    """Beat-synchronous chroma (harm = mix minus drums & vocals) -> template scores (+ bass-note bonus)
    -> Viterbi smoothing -> merged segments. Also finds the bar line phase from chroma novelty."""
    y = _mono22(harm)
    hop = AHOP * 2
    chroma = librosa.feature.chroma_cqt(y=y, sr=ASR, hop_length=hop, n_octaves=6, fmin=librosa.note_to_hz("C2"))
    chroma = chroma ** 1.0
    ybass = _mono22(bass)
    bchroma = librosa.feature.chroma_cqt(y=ybass, sr=ASR, hop_length=hop, n_octaves=4, fmin=librosa.note_to_hz("C1"))
    t0, period = grid["t0"], grid["period"]
    nb = max(2, int((duration - t0) / period))
    bt = t0 + period * np.arange(nb + 1)
    bounds = np.clip(np.round(bt * ASR / hop).astype(int), 0, chroma.shape[1])
    C = _beat_sync(chroma, bounds)
    B = _beat_sync(bchroma, bounds)
    energy = C.sum(axis=0)
    brms = np.array([float(np.sqrt(np.mean(y[int(bt[i] * ASR): max(int(bt[i + 1] * ASR), int(bt[i] * ASR) + 1)] ** 2) + 1e-20))
                     for i in range(nb)])
    names, roots, tmpl, pen = _chord_states()
    live = brms > CHORD_SILENT_REL * np.percentile(brms, 90)
    live &= 20 * np.log10(brms + 1e-12) > CHORD_SILENT_DB
    Cn = C / (np.linalg.norm(C, axis=0) + 1e-9)
    Bn = B / (B.max(axis=0) + 1e-9)
    sc = tmpl @ Cn                                              # (states, beats) cosine similarity
    bass_top = B.argmax(axis=0)
    ivs = [set(CHORD_TYPES[nm[2 if len(nm) > 1 and nm[1] == "#" else 1:]][0]) for nm in names]
    in_chord = np.array([[1.0 if (int(bt_) - int(r)) % 12 in iv else 0.0 for bt_ in bass_top] for iv, r in zip(ivs, roots)])
    sc = sc + BASS_BONUS * Bn[roots, :] - BASS_MISS * (1.0 - in_chord) * (B.max(axis=0) > 0)[None, :] - pen[:, None]
    n_states = len(names) + 1
    emis = np.zeros((n_states, nb))
    emis[:-1] = sc
    silent = ~live
    emis[-1] = np.where(silent, 1.5, 0.2)                       # "N" (no chord)
    emis[:-1][:, silent] -= 1.0
    prob = np.exp(emis * 9.0)
    prob /= prob.sum(axis=0, keepdims=True)
    trans = librosa.sequence.transition_loop(n_states, SELF_TRANSITION)
    path = librosa.sequence.viterbi(prob, trans)
    # bar phase: chord/chroma novelty is strongest on bar starts
    cos_prev = (Cn[:, 1:] * Cn[:, :-1]).sum(axis=0)
    nov = np.concatenate([[0.0], 1.0 - cos_prev])
    bpb = grid.get("beats_per_bar", 4)
    means = [float(nov[k::bpb][1 if k == 0 else 0:].mean()) if len(nov[k::bpb]) > 1 else 0.0 for k in range(bpb)]
    downbeat = int(np.argmax(means))
    segs = []
    for i, st in enumerate(path):
        name = "N" if st == n_states - 1 else names[st]
        if segs and segs[-1]["chord"] == name:
            segs[-1]["end"] = round(float(bt[i + 1]), 3)
        else:
            segs.append({"start": round(float(bt[i]), 3), "end": round(float(bt[i + 1]), 3), "chord": name})
    segs[0]["start"] = 0.0
    segs[-1]["end"] = round(duration, 3)
    for sg in segs:
        sg["pcs"] = [] if sg["chord"] == "N" else _chord_pcs(sg["chord"])
        bi = int(round((sg["start"] - t0) / period))
        sg["bar"] = (bi - downbeat) // bpb + 1
    loop, text = progression_text(segs)
    bass_hist = [round(float(v), 4) for v in (B * live[None, :]).sum(axis=1)]
    return {"segments": segs, "progression": text, "loop": loop, "downbeat": downbeat, "midi": None, "bass_pcs": bass_hist}


def write_chord_midi(segs: List[dict], bpm: float, path: Path) -> bool:
    events = []
    for sg in segs:
        if sg["chord"] == "N" or not sg["pcs"]:
            continue
        root = sg["pcs"][0]
        base = 48 + root                                         # root in octave 3 (C3..B3)
        for j, pc in enumerate(sg["pcs"]):
            m = 48 + 12 + pc if j else base
            if j and m <= base:
                m += 12
            events.append({"start": sg["start"], "end": sg["end"], "midi": int(m), "vel": 85, "energy": 1.0})
        events.append({"start": sg["start"], "end": sg["end"], "midi": int(base - 12), "vel": 70, "energy": 1.0})
    if not events:
        return False
    write_midi(events, bpm, path, "Chords")
    return True


# ---------------------------------------------------------------- energy
def analyze_energy(mix: np.ndarray) -> dict:
    y = _mono22(mix)
    dur = len(y) / ASR
    rms_db = float(20 * np.log10(np.sqrt(np.mean(y.astype(np.float64) ** 2)) + 1e-9))
    on = librosa.onset.onset_detect(y=y, sr=ASR, hop_length=AHOP)
    density = len(on) / max(dur, 1e-6)
    cent = float(np.median(librosa.feature.spectral_centroid(y=y, sr=ASR, hop_length=AHOP * 2)))
    score = (0.45 * np.clip((rms_db + 30) / 22, 0, 1) + 0.30 * np.clip((density - 0.5) / 6.5, 0, 1)
             + 0.25 * np.clip((cent - 800) / 3200, 0, 1))
    return {"level": int(1 + round(9 * float(score))), "loudness_db": round(rms_db, 1),
            "onset_density": round(density, 2), "centroid_hz": round(cent)}

# ---------------------------------------------------------------- drums
KICK_TAIL_MIN = 0.05     # tail (100..250 ms) RMS relative to the hit's peak RMS needed to measure a pitch


def kick_tuning(kick: np.ndarray) -> Optional[dict]:
    """Fundamental of the kick's settled tone. A kick sweeps down to its fundamental, so the pitch is read from the
    tail (100..250 ms after the hit): instantaneous frequency (analytic signal of the <120 Hz band), amplitude
    weighted median over strong hits. Returns None when the stem has no tonal tail (e.g. Quick engine, where the
    percussive mask removes it) instead of guessing."""
    from scipy.signal import butter, sosfiltfilt, hilbert
    y = _mono22(kick)
    sos = butter(4, 120, btype="low", fs=ASR, output="sos")
    low = sosfiltfilt(sos, y)
    on = librosa.onset.onset_detect(y=y, sr=ASR, hop_length=AHOP // 2, units="samples")
    a0n, a1n = int(0.10 * ASR), int(0.25 * ASR)
    hits = []
    for o in on:
        o = int(o)
        if o + a1n + 64 > len(low):
            continue
        peak = float(np.sqrt(np.mean(low[o: o + int(0.05 * ASR)] ** 2))) + 1e-12
        tail = low[o + a0n - 32: o + a1n + 32]
        hits.append((peak, float(np.sqrt(np.mean(tail[32:-32] ** 2))), tail))
    if not hits:
        return None
    pmax = max(h[0] for h in hits)
    freqs, weights = [], []
    for peak, trms, tail in hits:
        if peak < 0.5 * pmax or trms < KICK_TAIL_MIN * peak:
            continue
        ph = np.unwrap(np.angle(hilbert(tail)))
        inst = np.diff(ph) * ASR / (2 * np.pi)
        inst = inst[32:-32]
        amp = np.abs(hilbert(tail))[33:-32]
        f = float(np.median(inst[amp >= 0.3 * amp.max()])) if (amp >= 0.3 * amp.max()).any() else float("nan")
        if 25 <= f <= 130:
            freqs.append(f); weights.append(trms)
    if not freqs:
        return None
    hz = float(np.median(freqs))
    m = int(round(float(librosa.hz_to_midi(hz))))
    return {"note": note_name(m), "midi": m, "hz": round(hz, 1)}


def analyze_drums(drums: np.ndarray, duration: float, kick: Optional[np.ndarray] = None) -> dict:
    y = _mono22(drums)
    onsets = librosa.onset.onset_detect(y=y, sr=ASR, hop_length=AHOP, backtrack=False)
    out = {"kind": "drums", "hits": int(len(onsets)), "density": round(len(onsets) / max(duration, 1e-6), 2),
           "kick_pitch": None, "notes": [], "used_notes": []}
    if len(onsets) == 0:
        return out
    out["kick_pitch"] = kick_tuning(kick if kick is not None else drums)
    return out


# ---------------------------------------------------------------- orchestration
STEM_COLORS = {"drums": "#ff5d5d", "bass": "#ff9f43", "midbass": "#f6d743", "pad": "#4cd68a", "chords": "#2fbf9b",
               "guitar": "#c9a227", "piano": "#7a8cff",
               "melody": "#3fb8ff", "vocals": "#b57bff", "sfx": "#ff6fb5"}


def waveform_peaks(y: np.ndarray, n: int = 1000) -> List[List[float]]:
    m = y.mean(axis=0)
    edges = np.linspace(0, len(m), n + 1).astype(int)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = m[a:max(b, a + 1)]
        out.append([round(float(seg.min()), 4), round(float(seg.max()), 4)])
    return out


QUIET_DB = -45.0          # stems quieter than this (RMS dBFS) ...
QUIET_MIX_SHARE = 0.01    # ... or carrying less than this share of the summed stem energy get a "quiet" badge (no notes)
SUB_HEAVY_HZ = 120.0
SUB_HEAVY_SHARE = 0.80


def sub_share(y: np.ndarray, sr: int = 44100) -> float:
    """Share (0..1) of a stem's energy below SUB_HEAVY_HZ. In blocks: one FFT of a whole song took seconds per stem."""
    m = y.astype(np.float32).mean(axis=0)
    n = min(len(m), 1 << 18)
    f = np.fft.rfftfreq(n, 1.0 / sr)
    low = tot = 0.0
    for i in range(0, len(m), n):
        spec = np.abs(sp_fft.rfft(m[i:i + n], n)) ** 2
        tot += float(spec.sum(dtype=np.float64))
        low += float(spec[f < SUB_HEAVY_HZ].sum(dtype=np.float64))
    return low / tot if tot > 0 else 0.0


def sub_stem_entries(stem_dir: Optional[Path], sub_levels: Optional[dict] = None) -> list:
    """Nested rows under a stem (drum parts under Drums, Lead / Backing under Vocals): whatever part files exist on disk
    (they are made on demand, by the Split buttons)."""
    subs = []
    for sid, label in list(SUB_STEMS) + list(VOCAL_SUBS):
        parent = SUB_PARENT[sid]
        f = stem_dir / parent / f"{sid}.wav" if stem_dir is not None else None
        if not (f and f.exists()):
            continue
        d, _ = sf.read(str(f), dtype="float32", always_2d=True)
        db = (sub_levels or {}).get(f"sub_{sid}")
        if db is None:
            db = 20 * np.log10(float(np.sqrt(np.mean(np.square(d, dtype=np.float64)) + 1e-20)) + 1e-12)
        subs.append({"id": sid, "label": label, "parent": parent, "file": f"{parent}/{sid}.wav", "color": STEM_COLORS[parent],
                     "peaks": waveform_peaks(d.T, 600), "rms_db": round(float(db), 1)})
    return subs


def stem_row(sid: str, y: np.ndarray, level: float) -> dict:
    """UI row of one stem (needs only that stem in memory)."""
    return {"id": sid, "label": dict(STEMS)[sid], "file": STEM_FILES[sid], "color": STEM_COLORS[sid],
            "rms_db": round(float(level), 1), "sub_share": sub_share(y), "peaks": waveform_peaks(y), "pending": True,
            "_energy": float(np.mean(np.square(y), dtype=np.float64)), "_level": float(level)}


def finish_rows(rows: List[dict], duration: float, stem_dir: Optional[Path] = None, sub_levels: Optional[dict] = None) -> dict:
    """Numbering (fixed) and the quiet / sub-heavy flags, once every stem's energy is known."""
    tot = sum(r["_energy"] for r in rows) or 1e-20
    for k, r in enumerate(rows):
        share = r.pop("_energy") / tot
        quiet = bool(r.pop("_level") < QUIET_DB or share < QUIET_MIX_SHARE)
        r.update({"quiet": quiet, "mix_share": round(share, 4), "index": k + 1,
                  "sub_heavy": bool(not quiet and r.pop("sub_share") > SUB_HEAVY_SHARE)})
        r.pop("sub_share", None)
    return {"duration": round(duration, 2), "stems": rows, "sub_stems": sub_stem_entries(stem_dir, sub_levels)}


def base_stem_reports(stems: Dict[str, np.ndarray], levels: Dict[str, float], sub_levels: Optional[dict] = None,
                      stem_dir: Optional[Path] = None) -> dict:
    """What the UI needs as soon as separation is finished (before any analysis). All 8 stems are always listed;
    quiet ones are flagged, never hidden."""
    rows = [stem_row(sid, stems[sid], levels[sid]) for sid, _ in present_stems(stems)]
    return finish_rows(rows, stems["drums"].shape[-1] / 44100, stem_dir, sub_levels)


def _write_json(path: Path, obj) -> None:
    from .fsutil import write_json
    write_json(path, obj)


TIME_BUDGET_S = 180.0            # the whole job should be done within this
BP_SPEED_GUESS = 0.08            # Basic Pitch, seconds of work per second of audio, until the first stem has been timed
FAST_NOTES_MSG = "Fast notes used to stay under 3 minutes."


def analyze_job(mix: np.ndarray, stems: Dict[str, np.ndarray], levels: Dict[str, float], job_dir: Path,
                progress, engine: str, warnings: List[str], title: str, on_info=None, base: Optional[dict] = None,
                transcriber: str = "auto", deadline: Optional[float] = None, early: Optional[dict] = None) -> dict:
    """Runs all analyses; report.json is rewritten after every step (complete=false) so the UI can fill in live.
    `stems` / `mix` may already be mono 22.05 kHz (mark22) - then `base` must be given (low-memory worker).
    `transcriber` "cqt" is the fast path; `deadline` (time.time()) switches Basic Pitch back to it when it would not fit."""
    base = base or base_stem_reports(stems, levels)
    duration = base["duration"]
    report = {"title": title, "duration": duration, "engine": engine, "warnings": warnings,
              "complete": False, "stems": [dict(r) for r in base["stems"]], **(early or {})}
    rp = job_dir / "report.json"
    warn_once = lambda m: warnings.append(m) if m not in warnings else None

    def flush():
        _write_json(rp, report)

    flush()
    # one resample per stem (in threads), shared by every stage below
    names = [r["id"] for r in base["stems"]]
    low = perf.low_memory()
    signals = [stems[k] for k in names] + [mix]
    mm = [mark22(_mono22(a)) for a in signals] if low else perf.pmap(lambda a: mark22(_mono22(a)), signals)
    y22 = dict(zip(names + ["mix"], mm))
    quiet_ids = {r["id"] for r in base["stems"] if r["quiet"]}
    zero22 = mark22(np.zeros_like(y22["bass"]))
    pick22 = lambda k: zero22 if k in quiet_ids else y22[k]
    workers = 2 if low else perf.physical_cores()
    pitched = [sid for sid in names if sid != "drums" and sid not in quiet_ids]
    bp_times: List[float] = []
    lock = threading.Lock()
    left = [len(pitched)]

    # transcription of every pitched stem starts now, in parallel, while tempo / key / chords run on this thread
    def transcribe_one(sid: str):
        lo, hi, poly = STEM_RANGE[sid]
        label = dict(STEMS)[sid]
        mode = transcriber
        if deadline is not None and mode != "cqt" and transcriber_mode() == "auto":
            with lock:
                per = max(bp_times) if bp_times else duration * BP_SPEED_GUESS
                need = per * np.ceil(left[0] / workers)
            if time.time() + need > deadline:
                mode = "cqt"
                warn_once(FAST_NOTES_MSG)
        t = time.time()
        events, tr = transcribe_stem(y22[sid], lo, hi, poly, warn_once, label, mode)
        with lock:
            left[0] -= 1
            if tr == "basic-pitch":
                bp_times.append(time.time() - t)
        events = refine_events(events, y22[sid], poly, 1500.0 if sid in ("bass", "midbass") else None)
        return events, tr


    progress(0.0, "Analyzing tempo")
    f_energy = perf.stem_pool().submit(analyze_energy, y22["mix"])
    f_key = perf.stem_pool().submit(analyze_key, y22["mix"])          # from the mix: same result as the first look
    notes_pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="stemlab-notes")
    futs = {sid: notes_pool.submit(transcribe_one, sid) for sid in pitched}
    notes_pool.shutdown(wait=False)
    tempo = analyze_tempo(y22["drums"], y22["mix"], levels["drums"])
    bpm = tempo["bpm"]
    bpm_x = tempo.get("bpm_exact") or bpm                  # exact tempo of the fitted grid: used for MIDI tick conversion
    report["tempo"] = tempo
    flush()
    if on_info:
        on_info({"bpm": bpm})
    progress(0.08, "Analyzing key")
    key = f_key.result()
    report["key"] = key
    report["energy"] = f_energy.result()
    flush()
    if on_info:
        on_info({"bpm": bpm, "key": key.get("name"), "camelot": key.get("camelot"), "energy": report["energy"]["level"]})

    progress(0.14, "Detecting chords")
    midi_dir = job_dir / "midi"
    midi_dir.mkdir(parents=True, exist_ok=True)
    chord_src = mark22(sum(pick22(k) for k in names if k not in ("drums", "vocals", "sfx")))    # mix minus drums, vocals, sfx
    chords = analyze_chords(chord_src, mark22(pick22("bass") + pick22("midbass")), tempo["grid"], duration)
    if write_chord_midi(chords["segments"], bpm_x, midi_dir / "chord_progression.mid"):
        chords["midi"] = "chord_progression.mid"
    tempo["grid"]["downbeat"] = chords["downbeat"]
    tempo["grid"]["first_downbeat_s"] = round(first_downbeat(tempo["grid"]), 4)
    report["chords"] = chords
    flush()

    sub_kick = None
    kp = job_dir / "stems" / "drums" / "kick.wav"
    if kp.exists():
        d, _ = sf.read(str(kp), dtype="float32", always_2d=True)
        sub_kick = d.T
    scale_events: Dict[str, List[dict]] = {}
    for i, (sid, label) in enumerate([(r["id"], r["label"]) for r in base["stems"]]):
        progress(0.2 + 0.78 * i / len(names), f"Analyzing notes: {label}")
        rep = report["stems"][i]
        rep.update({"peaks": base["stems"][i]["peaks"], "midi": None, "events": []})
        if sid == "drums":
            rep.update(analyze_drums(stems[sid], duration, sub_kick) if not rep["quiet"] else {"kind": "drums", "hits": 0})
        elif rep["quiet"]:
            rep.update({"kind": "pitched", "pitch_classes": [], "used_notes": [], "notes": [], "in_key": {},
                        "stem_key": None})
        else:
            events, tr = futs[sid].result()
            summ = summarize_events(events, key)
            rep.update({"kind": "pitched", "transcriber": tr, **summ})
            if sid == "sfx":
                rep["note_caveat"] = "SFX are mostly noisy/unpitched; detected notes are approximate."
            if events:
                write_midi(events, bpm_x, midi_dir / f"{sid}.mid", label)
                rep["midi"] = f"{sid}.mid"
            rep["events"] = [[e["start"], e["end"], e["midi"], e["vel"]] for e in events[:3000]]
            if sid in scales.PITCHED_STEMS:
                scale_events[sid] = events
        rep["pending"] = False
        flush()
    progress(0.99, "Detecting scale")
    try:
        g = tempo.get("grid") or {}
        bar_s = float(g.get("period", 0.5)) * int(g.get("beats_per_bar", 4) or 4)
        sc = scales.detect_scale(scale_events, {r["id"]: r.get("rms_db") for r in base["stems"] if not r["quiet"]}, chords,
                                 chords.get("bass_pcs"), bar_s=bar_s if 0.5 < bar_s < 8 else 2.0, key=key)
        if sc:
            report["scale"] = sc
            pset = set(sc["pcs"])
            for st in report["stems"]:                       # in/out-of-key colouring follows the scale, not just major/minor
                if st.get("used_notes"):
                    st["in_key"] = {u["note"]: u["pc"] in pset for u in st["used_notes"]}
    except Exception as ex:                                   # scale is an extra: never fail the job because of it
        warn_once(f"Scale detection failed: {ex}")
    progress(1.0, "Done")
    report["complete"] = True
    flush()
    return report


def load_stems(stem_dir: Path) -> Dict[str, np.ndarray]:
    out = {}
    for sid, _ in STEMS:
        f = stem_dir / STEM_FILES[sid]
        if not f.exists():                       # guitar / piano are only written by the Demucs engine
            continue
        d, _sr = sf.read(str(f), dtype="float32", always_2d=True)
        out[sid] = d.T
    return out
