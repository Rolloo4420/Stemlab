"""StemLab separation: up to 10 stems (drums, bass, mid bass, pad, chords, melody, guitar, piano, vocals, sfx);
guitar / piano exist only with the Demucs engine (htdemucs_6s) and empty stems are hidden by the UI.

Engine A: Demucs htdemucs_6s + DSP derivation of the 7 stems.
Engine B ("quick"): DSP only (HPSS + centre-channel), lower quality.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import soundfile as sf
import librosa
import scipy.ndimage as ndi

from . import perf

SR = 44100
N_FFT = 4096
HOP = 1024

# ---- tunable constants -------------------------------------------------
QUICK_BASS_CUTOFF_HZ = 200.0   # quick engine only: harmonic content below this = Bass, 200..320 Hz = Mid bass
MIDBASS_LOW_HZ = 80.0          # harmonic music band 80..320 goes to mid bass
UPPER_CUTOFF_HZ = 320.0        # harmonic music above this -> pad / chords / melody
CROSSOVER_WIDTH = 0.20         # linear ramp over +-20% of the cutoff
HPSS_MARGIN = 2.0              # music: harmonic/percussive separation margin
QUICK_DRUM_MARGIN = 4.0        # quick engine: strong percussive margin
PAD_KERNEL_SECONDS = 1.5       # sustained-component median kernel (time)
PAD_FREQ_KERNEL_HZ = 350.0     # median kernel along frequency
PAD_TIME_POOL = 4              # time pooling factor to speed up median filter
VOCAL_BAND_HZ = (200.0, 5000.0)
SILENT_DB = -55.0              # stems below this RMS are "empty"

STEMS = [
    ("drums", "Drums"), ("bass", "Bass"), ("midbass", "Mid bass"), ("pad", "Pad"), ("chords", "Chords"),
    ("melody", "Melody"), ("guitar", "Guitar"), ("piano", "Piano"), ("vocals", "Vocals"), ("sfx", "SFX"),
]
OPTIONAL_STEMS = ("guitar", "piano")        # only produced by htdemucs_6s (not by the Quick engine)
STEM_FILES = {sid: f"{i + 1:02d}_{sid}.wav" for i, (sid, _) in enumerate(STEMS)}

Progress = Callable[[float, str], None]


class DemucsUnavailable(RuntimeError):
    pass


class Cancelled(BaseException):
    """Raised from the progress callback when the user cancels a job. A BaseException on purpose: the engine fallbacks
    (`except Exception`) must not swallow it and carry on with the Quick engine."""


# ---- audio I/O ---------------------------------------------------------
def load_audio(path: Path) -> np.ndarray:
    """Return float32 array (2, N) at 44.1 kHz."""
    path = Path(path)
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        y = data.T
    except Exception:
        from . import media
        try:
            y, sr = media.decode_with_ffmpeg(path, SR), SR      # m4a / aac / aif / anything ffmpeg reads
        except Exception:
            y, sr = librosa.load(str(path), sr=None, mono=False)
            y = np.atleast_2d(y).astype(np.float32)
    if y.shape[0] == 1:
        y = np.vstack([y, y])
    elif y.shape[0] > 2:
        y = y[:2]
    if sr != SR:
        y = np.stack([librosa.resample(c, orig_sr=sr, target_sr=SR) for c in y])
    return np.ascontiguousarray(y.astype(np.float32))


def present_stems(stems: dict) -> list:
    """The master STEMS entries (id, label) that exist in `stems`, in order."""
    return [(sid, label) for sid, label in STEMS if sid in stems]


def write_stems(stems: Dict[str, np.ndarray], out_dir: Path) -> Dict[str, float]:
    """Write 24-bit WAVs; returns RMS dBFS per stem. Common gain applied only if clipping."""
    out_dir.mkdir(parents=True, exist_ok=True)
    peak = max(float(np.abs(s).max()) for s in stems.values())
    g = 0.98 / peak if peak > 0.98 else 1.0
    def one(item):
        sid, y = item
        y = y * g
        sf.write(str(out_dir / STEM_FILES[sid]), y.T, SR, subtype="PCM_24")
        rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2) + 1e-20))
        return sid, float(20 * np.log10(rms + 1e-12))
    return dict(perf.pmap(one, list(stems.items())))      # libsndfile releases the GIL: stems are written in parallel


# ---- STFT helpers ------------------------------------------------------
def _stft(x: np.ndarray) -> np.ndarray:
    return np.stack(perf.pmap(lambda c: librosa.stft(c, n_fft=N_FFT, hop_length=HOP, dtype=np.complex64), list(x)))


def _istft(S: np.ndarray, length: int) -> np.ndarray:
    return np.stack(perf.pmap(lambda c: librosa.istft(c, hop_length=HOP, length=length), list(S))).astype(np.float32)


def _freqs() -> np.ndarray:
    return librosa.fft_frequencies(sr=SR, n_fft=N_FFT)


def _hp_mask(fc: float) -> np.ndarray:
    """Smooth high-pass mask (F,1); complementary low-pass = 1 - hp."""
    f = _freqs()
    w = fc * CROSSOVER_WIDTH
    return np.clip((f - (fc - w)) / (2 * w), 0.0, 1.0)[:, None].astype(np.float32)


def _mono_mag(S: np.ndarray) -> np.ndarray:
    return np.abs(S).mean(axis=0)


def _soft(a: np.ndarray, b: np.ndarray, power: float = 2.0) -> np.ndarray:
    """Wiener-style soft mask of a against b."""
    ap, bp = a ** power, b ** power
    return (ap / (ap + bp + 1e-10)).astype(np.float32)


def fast_hpss(mag: np.ndarray, margin: float, kernel: int = 31):
    """librosa.decompose.hpss(mag, margin=margin) (same maths, same result) with the two median filters run in
    threads (they are ~75% of Quick-engine time)."""
    harm = perf.pmedian(mag, (1, kernel))
    perc = perf.pmedian(mag, (kernel, 1))
    split = margin == 1
    mh = librosa.util.softmask(harm, perc if margin == 1 else perc * margin, power=2.0, split_zeros=split)
    mp = 1.0 - mh if split else librosa.util.softmask(perc, harm if margin == 1 else harm * margin, power=2.0, split_zeros=split)
    return mag * mh, mag * mp


def _hpss_masks(mag: np.ndarray, margin: float) -> Tuple[np.ndarray, np.ndarray]:
    H, P = fast_hpss(mag, margin)
    mp = _soft(P, H)
    return 1.0 - mp, mp


def _pool_time(x: np.ndarray, k: int) -> np.ndarray:
    T = x.shape[1]
    pad = (-T) % k
    xp = np.pad(x, ((0, 0), (0, pad)), mode="edge")
    return xp.reshape(x.shape[0], -1, k).mean(axis=2)


def _split_pads(mag: np.ndarray) -> np.ndarray:
    """Return pad mask (F,T): sustained (time-median) vs. non-sustained (freq-median)."""
    T = mag.shape[1]
    k = PAD_TIME_POOL
    pooled = _pool_time(mag, k)
    frames_per_sec = SR / HOP / k
    tk = max(3, int(PAD_KERNEL_SECONDS * frames_per_sec) | 1)
    fk = max(3, int(PAD_FREQ_KERNEL_HZ / (SR / N_FFT)) | 1)
    sus = perf.pmedian(pooled, (1, tk), "nearest")
    var = perf.pmedian(pooled, (fk, 1), "nearest")
    m = _soft(sus, var)
    m = np.repeat(m, k, axis=1)[:, :T]
    return m.astype(np.float32)


CHORD_PC_REL = 0.4             # a pitch class counts as "sounding" when it has >= this share of the frame's strongest one
CHORD_MIN_PCS = 2              # one or two pitch classes = single line (melody); three or more = chord
TONAL_KERNEL_BINS = 41           # median along frequency (~440 Hz) = the noise floor a note's peak has to stand out of
TONAL_MARGIN = 3.0
CHORD_SMOOTH_S = 0.12          # smoothing of the chord-ness over time


def _chord_mask(res_mag: np.ndarray) -> np.ndarray:
    """(F,T) 0..1: how chord-like (several pitch classes at once) each frame of the non-sustained harmonic residual is.
    Simple polyphony count on a folded (12 pitch class) spectrum - an approximation, not a transcriber."""
    f = _freqs()
    ok = (f >= 130.0) & (f <= 4200.0)
    pc = np.zeros(len(f), dtype=int)
    pc[ok] = np.round(12 * np.log2(f[ok] / 261.6256)).astype(int) % 12
    chroma = np.zeros((12, res_mag.shape[1]), dtype=np.float32)
    for k in range(12):
        sel = ok & (pc == k)
        if sel.any():
            chroma[k] = res_mag[sel].sum(axis=0)
    mx = chroma.max(axis=0, keepdims=True) + 1e-9
    n = (chroma >= CHORD_PC_REL * mx).sum(axis=0).astype(np.float32)
    n[mx[0] < 1e-3 * (mx.max() + 1e-9)] = 0.0              # near-silent frames: nothing to call a chord
    c = np.clip(n - CHORD_MIN_PCS, 0.0, 1.0)
    k = max(3, int(CHORD_SMOOTH_S * SR / HOP) | 1)
    c = ndi.uniform_filter1d(c, size=k, mode="nearest")
    return np.broadcast_to(np.clip(c, 0, 1)[None, :], res_mag.shape).astype(np.float32)


# ---- derive stems ------------------------------------------------------
def derive_stems(drums: np.ndarray, bass: Optional[np.ndarray], music: np.ndarray,
                 vocals: np.ndarray, progress: Progress,
                 extras: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, np.ndarray]:
    """drums/bass/music/vocals are (2,N). If bass is None the bass is taken from `music` (quick engine).
    `extras` = {"guitar": .., "piano": ..} from htdemucs_6s: they are stems of their own and are NOT part of `music`."""
    n = music.shape[1]
    progress(0.0, "Splitting pads / chords / melody")
    M = _stft(music)
    mag = _mono_mag(M)
    mH, mP = _hpss_masks(mag, HPSS_MARGIN)
    progress(0.2, "Splitting pads / chords / melody")

    hp_up = _hp_mask(UPPER_CUTOFF_HZ)
    hp_lo = _hp_mask(MIDBASS_LOW_HZ)
    below = 1.0 - hp_lo                      # <80 Hz  -> bass
    mid = hp_lo * (1.0 - hp_up)              # 80-320  -> mid bass
    upper = hp_up                            # >320    -> pad / chords / melody

    harm = M * mH
    sfx_S = M * mP
    up_S = harm * upper
    pad_mask = _split_pads(mag * mH * upper[:, :1])
    progress(0.6, "Splitting pads / chords / melody")
    pad_S = up_S * pad_mask                                   # sustained notes / texture -> Pad
    res_S = up_S * (1.0 - pad_mask)                           # harmonic but not sustained: chord hits vs single lines
    # Short chord stabs are "percussive" to HPSS (they last < ~0.7 s) and would end up in SFX: rescue the tonal ones
    # (narrow spectral peaks, unlike noise / drum residue) when they are chord-like, i.e. several notes at once.
    mag_p = mag * (1.0 - mH) * upper[:, 0:1]
    floor = perf.pmedian(mag_p, (TONAL_KERNEL_BINS, 1), "nearest")
    tm = _soft(mag_p, floor * TONAL_MARGIN)
    cm = _chord_mask(mag * upper[:, 0:1] * (mH * (1.0 - pad_mask) + (1.0 - mH) * tm))
    moved_S = sfx_S * upper * (tm * cm)
    sfx_S = sfx_S - moved_S
    chords_S = res_S * cm + moved_S                           # several notes at once, short -> Chords
    mel_S = res_S * (1.0 - cm)
    mid_S = harm * mid
    sub_S = harm * below

    if bass is None:
        # quick: no bass stem exists -> Bass = all harmonic music below ~200 Hz (fundamentals + low harmonics),
        # Mid bass = the harmonic 200-320 Hz band
        hp_b = _hp_mask(QUICK_BASS_CUTOFF_HZ)
        bass_S = sub_S + mid_S * (1.0 - hp_b)
        midbass_S = mid_S * hp_b
    else:
        # demucs: Bass = the complete Demucs bassline (sub + upper harmonics) + harmonic content below 80 Hz;
        # Mid bass = 80-320 Hz harmonic content of the other instruments only
        bass_S = _stft(bass) + sub_S
        midbass_S = mid_S

    out = {
        "drums": drums,
        "bass": _istft(bass_S, n),
        "midbass": _istft(midbass_S, n),
        "pad": _istft(pad_S, n),
        "chords": _istft(chords_S, n),
        "melody": _istft(mel_S, n),
        "vocals": vocals,
        "sfx": _istft(sfx_S, n),
    }
    for k in OPTIONAL_STEMS:
        if extras and k in extras:
            out[k] = extras[k]
    progress(1.0, "Splitting pads / chords / melody")
    return out


# ---- Engine B: quick ---------------------------------------------------------
def separate_quick(y: np.ndarray, progress: Progress) -> Dict[str, np.ndarray]:
    n = y.shape[1]
    progress(0.02, "Quick separation: drums")
    S = _stft(y)
    mag = _mono_mag(S)
    mH, mP = _hpss_masks(mag, QUICK_DRUM_MARGIN)
    drums_S = S * mP
    rest_S = S - drums_S
    progress(0.12, "Quick separation: vocals")

    # centre-channel vocals in 200 Hz..5 kHz, harmonic only
    mid_c = (rest_S[0] + rest_S[1]) / 2
    side_c = (rest_S[0] - rest_S[1]) / 2
    centre = _soft(np.abs(mid_c), np.abs(side_c))
    f = _freqs()
    band = np.clip(np.minimum((f - VOCAL_BAND_HZ[0] * 0.8) / (VOCAL_BAND_HZ[0] * 0.4),
                              (VOCAL_BAND_HZ[1] * 1.2 - f) / (VOCAL_BAND_HZ[1] * 0.4)), 0, 1)[:, None]
    Hm, Pm = fast_hpss(np.abs(mid_c), 3.0)
    harm_m = _soft(Hm, Pm)
    voc_mask = (centre ** 6) * band * harm_m
    vocals_S = rest_S * voc_mask.astype(np.float32)
    music_S = rest_S - vocals_S
    progress(0.25, "Quick separation: vocals")

    drums = _istft(drums_S, n)
    vocals = _istft(vocals_S, n)
    music = _istft(music_S, n)
    return derive_stems(drums, None, music, vocals,
                        lambda p, s: progress(0.25 + 0.7 * p, s))


# ---- Engine A: demucs ------------------------------------------------------------
_demucs_lock = threading.Lock()


def demucs_available() -> bool:
    try:
        import torch  # noqa: F401
        import demucs.pretrained  # noqa: F401
        import demucs.apply  # noqa: F401
        return True
    except Exception:
        return False


# overlap: Standard/Best 0.1 (Demucs' own default is 0.25; measured ~15-20% less work, seams are crossfaded either way);
# High keeps 0.25 (it is the "quality first" option). shifts stays 1 for Standard.
QUALITY = {"standard": {"shifts": 1, "ft": False, "overlap": 0.1}, "high": {"shifts": 2, "ft": True, "overlap": 0.25},
           "best": {"shifts": 1, "ft": False, "roformer": True, "overlap": 0.1}}
FT_STEMS = ("drums", "bass", "vocals")          # taken from htdemucs_ft in High quality


LAST_DEVICE = "cpu"          # device the last Demucs run actually used (shown in the UI)
LAST_INFO: Dict[str, Optional[str]] = {"drum_method": "band", "vocal_model": None}   # what the last separate() really used


DEVICE_LABELS = {"cuda": "GPU (CUDA)", "mps": "Apple Silicon GPU (MPS)", "cpu": "CPU"}


def device_info() -> dict:
    d = pick_device()
    return {"device": d, "label": DEVICE_LABELS[d]}


MIN_CUDA_FREE_MB = 3000     # htdemucs at its native 7.8 s segment needs roughly this much; below it (e.g. a 2 GB MX350) CPU is used
# (A smaller `segment` does NOT shrink memory or time: the model pads every chunk back to its 7.8 s training length. Measured 2x slower.)


def pick_device() -> str:
    """cuda (only with enough free VRAM) > mps (Apple Silicon) > cpu. MPS/CUDA are only *tried*: any failure falls back to CPU."""
    try:
        import torch
        if torch.cuda.is_available():
            try:
                free, _tot = torch.cuda.mem_get_info()
                if free / 2 ** 20 >= MIN_CUDA_FREE_MB:
                    return "cuda"
            except Exception:
                return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available() and mps.is_built():
            return "mps"
    except Exception:
        pass
    return "cpu"


def cuda_skipped_reason() -> Optional[str]:
    """Why a visible CUDA GPU is not used (too little free memory), else None."""
    try:
        import torch
        if torch.cuda.is_available() and pick_device() != "cuda":
            free, tot = torch.cuda.mem_get_info()
            return f"{torch.cuda.get_device_name(0)} has only {free // 2 ** 20} MB free (Demucs needs ~{MIN_CUDA_FREE_MB} MB); using the CPU."
    except Exception:
        pass
    return None


def _demucs_run(model_name: str, wav, shifts: int, progress: Progress, lo: float, hi: float,
                warn: Optional[Callable[[str], None]] = None, overlap: float = 0.25):
    """Run one Demucs model on a normalised (2,N) torch tensor; returns {source: np.ndarray}. Progress lo..hi."""
    import torch
    import demucs.apply as dapply
    from demucs.pretrained import get_model

    progress(lo, f"Loading {model_name} (downloads on first run)")
    try:
        model = get_model(model_name)
    except Exception as e:
        raise DemucsUnavailable(f"Could not load {model_name} model (download blocked/offline?): {e}")
    model.eval()

    class _Shim:                      # demucs wraps its futures in tqdm.tqdm(...) when progress=True
        @staticmethod
        def tqdm(iterable, **kw):
            items = list(iterable)
            total = max(1, len(items))
            for i, it in enumerate(items):
                progress(lo + (hi - lo) * i / total, f"Separating ({model_name}) {int(100 * i / total)}%")
                yield it
            progress(hi, f"Separating ({model_name}) 100%")

    with _demucs_lock:
        orig = dapply.tqdm
        dapply.tqdm = _Shim
        global LAST_DEVICE
        try:
            dev = pick_device()
            out = None
            if dev != "cpu":
                try:
                    with torch.inference_mode():
                        out = dapply.apply_model(model, wav[None], device=dev, shifts=shifts, split=True,
                                                 overlap=overlap, progress=True, num_workers=0)[0]
                    LAST_DEVICE = dev
                except Exception as e:           # MPS/CUDA op missing, out of memory ... -> CPU
                    if warn:
                        warn(f"{DEVICE_LABELS[dev]} failed ({type(e).__name__}: {str(e)[:120]}); continuing on CPU (slower).")
                    model.cpu()
                    out = None
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
            if out is None:
                with torch.inference_mode():
                    out = dapply.apply_model(model, wav[None], device="cpu", shifts=shifts, split=True,
                                             overlap=overlap, progress=True, num_workers=0)[0]
                LAST_DEVICE = "cpu"
        finally:
            dapply.tqdm = orig
    return {name: out[i].numpy().astype(np.float32) for i, name in enumerate(model.sources)}


def separate_demucs(y: np.ndarray, progress: Progress, quality: str = "standard",
                    warn: Optional[Callable[[str], None]] = None) -> Dict[str, np.ndarray]:
    """Standard: htdemucs_6s, shifts=1.  High: htdemucs_6s shifts=2, then htdemucs_ft replaces drums/bass/vocals
    (and the harmonic 'music' becomes mix - drums - bass - vocals so nothing is counted twice)."""
    try:
        import torch
    except Exception as e:  # pragma: no cover
        raise DemucsUnavailable(f"Demucs/torch not importable: {e}")
    cfg = QUALITY.get(quality, QUALITY["standard"])
    from . import perf
    torch.set_num_threads(perf.physical_cores())      # logical (SMT) threads oversubscribe the cores: measured 1.5x slower
    skip = cuda_skipped_reason()
    if skip and warn:
        warn("GPU not used: " + skip)

    wav = torch.from_numpy(y.copy())
    ref = wav.mean(0)
    mu, sd = float(ref.mean()), float(ref.std()) + 1e-8
    wav = (wav - mu) / sd
    hi6 = 0.40 if cfg["ft"] else (0.30 if cfg.get("roformer") else 0.65)
    src = _demucs_run("htdemucs_6s", wav, cfg["shifts"], progress, 0.02, hi6, warn, cfg["overlap"])
    src = {k: v * sd + mu for k, v in src.items()}
    drums, bass, vocals = src["drums"], src["bass"], src["vocals"]
    extras = {k: src[k] for k in OPTIONAL_STEMS if k in src}
    music = src["other"]
    if cfg["ft"]:
        try:
            ft = _demucs_run("htdemucs_ft", wav, 1, progress, hi6, 0.65, warn, cfg["overlap"])
            ft = {k: v * sd + mu for k, v in ft.items()}
            drums, bass, vocals = ft["drums"], ft["bass"], ft["vocals"]
            music = (y - drums - bass - vocals - sum(extras.values())).astype(np.float32)
        except Exception as e:
            if warn:
                warn(f"High quality: htdemucs_ft unavailable ({e}); drums/bass/vocals come from htdemucs_6s instead.")
    if cfg.get("roformer"):
        try:
            from . import neural
            vocals = neural.vocals(y, progress, hi6, 0.65)
            music = (y - drums - bass - vocals - sum(extras.values())).astype(np.float32)
            LAST_INFO["vocal_model"] = neural.MODEL_INFO[neural.VOCAL_MODEL]["label"]
        except Exception as e:
            if warn:
                warn(f"Best quality: the RoFormer vocal model is unavailable ({str(e)[:220]}); vocals come from htdemucs_6s instead "
                     "(same as Standard quality).")
    return derive_stems(drums, bass, music, vocals, lambda p, s: progress(0.65 + 0.3 * p, s), extras)


# ---- drum sub-stems (band + transient masks) ------------------------------------
SUB_STEMS = [("kick", "Kick"), ("snare", "Snare / clap"), ("hats", "Hats / perc"), ("toms", "Toms"),
             ("cymbals", "Cymbals (ride + crash)")]
BAND_SUB_IDS = ("kick", "snare", "hats")            # what the band split produces; the DrumSep model adds toms + cymbals
KICK_MAX_HZ = 150.0
HATS_MIN_HZ = 6500.0


def drum_substems(drums: np.ndarray) -> Dict[str, np.ndarray]:
    """kick = low band, snare = mid band (transient-gated), hats/perc = high band. Complementary soft crossovers;
    the mid/high bands are multiplied by the percussive (HPSS) mask so sustained residue stays out of them."""
    n = drums.shape[1]
    S = _stft(drums)
    mag = _mono_mag(S)
    _, mP = _hpss_masks(mag, 2.0)
    hp_k = _hp_mask(KICK_MAX_HZ)
    hp_h = _hp_mask(HATS_MIN_HZ)
    low = 1.0 - hp_k
    mid = hp_k * (1.0 - hp_h)
    high = hp_h
    kick_S = S * low
    snare_S = S * mid * mP
    hats_S = S * high * mP
    return {"kick": _istft(kick_S, n), "snare": _istft(snare_S, n), "hats": _istft(hats_S, n)}


VOCAL_SUBS = [("lead", "Lead vocal"), ("backing", "Backing vocals")]
SUB_PARENT = {**{sid: "drums" for sid, _ in SUB_STEMS}, **{sid: "vocals" for sid, _ in VOCAL_SUBS}}
ALL_SUBS = SUB_STEMS + VOCAL_SUBS
VOCAL_CENTRE_POWER = 3.0       # approximate lead/backing: how hard "centred" is separated from "wide"


def vocal_parts_approx(vocals: np.ndarray) -> Dict[str, np.ndarray]:
    """Approximate lead / backing without a model: lead = what is centred in the stereo image, backing = what is wide.
    A soft per-bin mask on mid vs side, so lead + backing == vocals exactly. Mono vocals -> everything is 'lead'."""
    n = vocals.shape[1]
    S = _stft(vocals)
    mid, side = (S[0] + S[1]) / 2, (S[0] - S[1]) / 2
    m = _soft(np.abs(mid), np.abs(side), VOCAL_CENTRE_POWER)
    m = ndi.uniform_filter(m, size=(3, 5), mode="nearest")
    lead_S = S * m
    return {"lead": _istft(lead_S, n), "backing": (vocals - _istft(lead_S, n)).astype(np.float32)}


def vocal_parts(vocals: np.ndarray, progress: Progress, warn: Callable[[str], None]) -> Tuple[Dict[str, np.ndarray], str]:
    """Lead / backing: the karaoke RoFormer (audio-separator) when it loads, else the approximate mid/side split.
    Returns (parts, method) with method "model" or "approx"."""
    try:
        from . import neural
        if not neural.package_available():
            raise neural.NeuralUnavailable("the audio-separator package is not installed - re-run setup to add it")
        return neural.karaoke(vocals, progress, 0.0, 0.95), "model"
    except Cancelled:
        raise
    except Exception as e:
        warn("The AI lead / backing model is unavailable (" + str(e)[:200] + "); using the approximate centre / sides split instead.")
        progress(0.95, "Approximate lead / backing")
        return vocal_parts_approx(vocals), "approx"


def write_substems(subs: Dict[str, np.ndarray], out_dir: Path) -> Dict[str, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    def one(item):
        sid, y = item
        pk = float(np.abs(y).max())
        yy = y * (0.98 / pk) if pk > 0.98 else y
        sf.write(str(out_dir / f"{sid}.wav"), yy.T, SR, subtype="PCM_24")
        return sid, float(20 * np.log10(np.sqrt(np.mean(yy.astype(np.float64) ** 2) + 1e-20) + 1e-12))
    return dict(perf.pmap(one, list(subs.items())))


def drum_parts(drums: np.ndarray, mode: str, engine: str, progress: Progress,
               warn: Callable[[str], None]) -> Tuple[Dict[str, np.ndarray], str]:
    """Drum parts: the DrumSep model (kick / snare / toms / hats / cymbals) when `mode` allows it and it loads, else the
    band split (kick / snare / hats). `mode`: "auto" (model if audio-separator is installed), "model", "band".
    Returns (parts, method) with method "model" or "band"."""
    want_model = mode != "band" and engine == "demucs"
    if want_model:
        try:
            from . import neural
            if not neural.package_available():
                raise neural.NeuralUnavailable("the audio-separator package is not installed - re-run setup to add it")
            parts = neural.drum_parts(drums, progress, 0.0, 1.0)
            return parts, "model"
        except Exception as e:
            warn("AI drum parts (DrumSep) are unavailable (" + str(e)[:220] + "); drum parts use the frequency-band split instead "
                 "(kick / snare / hats only, no toms or cymbals).")
    return drum_substems(drums), "band"


def separate(path: Path, out_dir: Path, engine: str, progress: Progress,
             warn: Callable[[str], None], quality: str = "standard", drum_mode: str = "band"
             ) -> Tuple[Dict[str, float], str, np.ndarray]:
    """Returns (rms levels dB, engine actually used, mix array)."""
    progress(0.0, "Loading")
    y = load_audio(path)
    if y.shape[1] < SR:
        raise ValueError("Audio is shorter than 1 second")
    global LAST_DEVICE
    used = engine
    stems = None
    LAST_DEVICE = "cpu"
    LAST_INFO.update({"drum_method": "band", "vocal_model": None})
    want_model = drum_mode != "band" and engine == "demucs"
    scale = 0.65 if want_model else 1.0              # the drum-parts model gets the rest of the bar
    pg = lambda p, s_: progress(p * scale, s_)
    if engine == "demucs":
        try:
            stems = separate_demucs(y, pg, quality, warn)
        except Exception as e:
            warn(f"Demucs engine failed, fell back to Quick (DSP) engine, lower quality. Reason: {e}")
            used = "quick"
    if stems is None:
        stems = separate_quick(y, pg)
        used = "quick"
    progress(0.95 * scale, "Writing stems")
    levels = write_stems(stems, out_dir)
    parts, LAST_INFO["drum_method"] = drum_parts(stems["drums"], drum_mode, used,
                                                  lambda p, s_: progress(scale * 0.95 + (0.99 - scale * 0.95) * p, s_), warn)
    sub_levels = write_substems(parts, out_dir / "drums")
    levels.update({f"sub_{k}": v for k, v in sub_levels.items()})
    return levels, used, y
