"""StemLab separation: always the same 8 stems (drums, bass, mid bass, pad, chords, melody, vocals, sfx).

Engine A: SCNet (Fast: small, High: large; htdemucs if it cannot be loaded) + DSP derivation of the other stems.
Engine B ("quick"): DSP only (HPSS + centre-channel), lower quality.
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import soundfile as sf
import librosa
import scipy.ndimage as ndi

from . import audiofmt, perf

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
    ("melody", "Melody"), ("vocals", "Vocals"), ("sfx", "SFX"),
]
STEM_FILES = {sid: f"{i + 1:02d}_{sid}.wav" for i, (sid, _) in enumerate(STEMS)}
# v1.2 jobs also had these two (and numbered their files differently: the server takes file names from stems.json)
LEGACY_STEMS = [("guitar", "Guitar"), ("piano", "Piano")]

BLOCK_S = (60.0, 20.0)        # DSP block length (normal, low-memory): the STFT work arrays never cover more than this + context
CONTEXT_S = 4.0               # context on both sides of a block (longer than every smoothing / median kernel used)
LOW_MEM_BLOCKS = 2            # DSP blocks processed at once
MAX_BLOCKS = 4
CHUNK_OVER_S = 8 * 60.0       # low-memory mode: tracks longer than this go through Demucs in chunks
CHUNK_S = 60.0
CHUNK_XFADE_S = 2.0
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
    """The STEMS entries (id, label) that exist in `stems`, in order."""
    return [(sid, label) for sid, label in STEMS if sid in stems]


def _peak(y: np.ndarray) -> float:
    return float(max(y.max(), -y.min())) if y.size else 0.0


def rms_db(y: np.ndarray) -> float:
    """RMS dBFS, computed in slices so a long stem is never copied to float64 as a whole."""
    step = 1 << 20
    tot = sum(float(np.sum(np.square(y[..., i:i + step], dtype=np.float64))) for i in range(0, y.shape[-1], step))
    return float(20 * np.log10(np.sqrt(tot / max(1, y.size) + 1e-20) + 1e-12))


def write_stems(stems: Dict[str, np.ndarray], out_dir: Path, fmt: Optional[dict] = None,
                on_stem: Optional[Callable] = None) -> Dict[str, float]:
    """Write the stem WAVs in the job's format; returns RMS dBFS per stem. One common gain (never per stem) only if any
    stem would clip. `on_stem(sid, audio_as_written, level)` sees each stem, so nothing has to be read back from disk."""
    out_dir.mkdir(parents=True, exist_ok=True)
    peak = max(_peak(s) for s in stems.values())
    g = np.float32(0.98 / peak if peak > 0.98 else 1.0)

    def one(item):
        sid, y = item
        y = audiofmt.shape_for(y, fmt)
        if g != 1.0:
            y = y * g
        audiofmt.write_wav(out_dir / STEM_FILES[sid], y, fmt)
        level = rms_db(y)
        if on_stem:
            on_stem(sid, y, level)
        return sid, level
    with ThreadPoolExecutor(max_workers=2 if perf.low_memory() else perf.physical_cores()) as ex:
        return dict(ex.map(one, list(stems.items())))      # libsndfile releases the GIL: stems are written in parallel


def blockwise(fn: Callable, arrays: list, progress: Optional[Progress] = None, label: str = "") -> Dict[str, np.ndarray]:
    """Run `fn(*arrays)` (each (2,N) or None -> dict of (2,N)) in blocks with context on both sides and stitch the
    central parts together. Keeps the STFT work arrays small (a 5 min track needed ~5 GB when processed in one piece)."""
    n = next(a.shape[1] for a in arrays if a is not None)
    block = int(BLOCK_S[1 if perf.low_memory() else 0] * SR) // HOP * HOP
    ctx = int(CONTEXT_S * SR) // HOP * HOP
    if n <= block + ctx:
        return fn(*arrays)
    out: Dict[str, np.ndarray] = {}
    starts = list(range(0, n, block))
    lock = threading.Lock()

    def one(a):
        s, e, end = max(0, a - ctx), min(n, a + block + ctx), min(n, a + block)
        res = fn(*[None if x is None else x[:, s:e] for x in arrays])
        with lock:
            for k, v in res.items():
                if k not in out:
                    out[k] = np.zeros((2, n), np.float32)
                out[k][:, a:end] = v[:, a - s:end - s]

    # blocks are independent: several at once (bit-identical to one after the other, ~2.5x faster)
    ex = ThreadPoolExecutor(max_workers=min(perf.physical_cores(), LOW_MEM_BLOCKS if perf.low_memory() else MAX_BLOCKS),
                            thread_name_prefix="stemlab-block")
    try:
        for i, f in enumerate(as_completed([ex.submit(one, a) for a in starts])):
            f.result()
            if progress:
                progress((i + 1) / len(starts), label)
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
    return out


def stem_path(job_dir: Path, sid: str) -> Path:
    """File of a stem or part of a job. The name comes from stems.json, so jobs of older versions (10 stems, other numbers)
    keep working."""
    if sid in SUB_PARENT:
        return job_dir / "stems" / SUB_PARENT[sid] / f"{sid}.wav"
    try:
        from .fsutil import read_json
        for st in read_json(job_dir / "stems.json").get("stems", []):
            if st["id"] == sid:
                return job_dir / "stems" / Path(st["file"]).name
    except Exception:
        pass
    return job_dir / "stems" / STEM_FILES.get(sid, f"{sid}.wav")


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
                 vocals: np.ndarray, progress: Progress) -> Dict[str, np.ndarray]:
    """drums/bass/music/vocals are (2,N). If bass is None the bass is taken from `music` (quick engine).
    `music` is everything else (with htdemucs_6s: other + guitar + piano)."""
    label = "Splitting pads / chords / melody"
    progress(0.0, label)
    out = blockwise(lambda b_, m_: _derive_block(b_, m_), [bass, music], progress, label)
    out = {"drums": drums, "vocals": vocals, **out}
    progress(1.0, label)
    return {sid: out[sid] for sid, _ in STEMS}


def _derive_block(bass: Optional[np.ndarray], music: np.ndarray) -> Dict[str, np.ndarray]:
    n = music.shape[1]
    M = _stft(music)
    mag = _mono_mag(M)
    mH, mP = _hpss_masks(mag, HPSS_MARGIN)

    hp_up = _hp_mask(UPPER_CUTOFF_HZ)
    hp_lo = _hp_mask(MIDBASS_LOW_HZ)
    below = 1.0 - hp_lo                      # <80 Hz  -> bass
    mid = hp_lo * (1.0 - hp_up)              # 80-320  -> mid bass
    upper = hp_up                            # >320    -> pad / chords / melody

    harm = M * mH
    sfx_S = M * mP
    up_S = harm * upper
    pad_mask = _split_pads(mag * mH * upper[:, :1])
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

    del M, harm, up_S, res_S, moved_S, mag, mag_p, floor, tm, cm, mH, mP, pad_mask
    specs = {"bass": bass_S, "midbass": midbass_S, "pad": pad_S, "chords": chords_S, "melody": mel_S, "sfx": sfx_S}
    del bass_S, midbass_S, mid_S, sub_S, pad_S, chords_S, mel_S, sfx_S
    out = {}
    for name in list(specs):
        out[name] = _istft(specs.pop(name), n)          # each spectrogram is freed as soon as it is audio again
    return out


# ---- Engine B: quick ---------------------------------------------------------
def separate_quick(y: np.ndarray, progress: Progress) -> Dict[str, np.ndarray]:
    progress(0.02, "Quick separation: drums and vocals")
    base = blockwise(_quick_block, [y], lambda p, s_: progress(0.02 + 0.23 * p, s_), "Quick separation: drums and vocals")
    return derive_stems(base["drums"], None, base["music"], base["vocals"],
                        lambda p, s_: progress(0.25 + 0.7 * p, s_))


def _quick_block(y: np.ndarray) -> Dict[str, np.ndarray]:
    n = y.shape[1]
    S = _stft(y)
    mag = _mono_mag(S)
    mH, mP = _hpss_masks(mag, QUICK_DRUM_MARGIN)
    drums_S = S * mP
    rest_S = S - drums_S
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
    del S, rest_S
    return {"drums": _istft(drums_S, n), "vocals": _istft(vocals_S, n), "music": _istft(music_S, n)}


# ---- Engine A: demucs ------------------------------------------------------------
_demucs_lock = threading.Lock()


def demucs_available() -> bool:
    """Is the AI engine usable (SCNet and htdemucs both need torch)? The name is part of the API."""
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


# Fast (default): SCNet small. High (opt-in, several times slower): SCNet large. htdemucs is the fallback for both.
# "best" (RoFormer vocals) is only reachable through the API; "standard" is the old name of Fast.
QUALITY = {"fast": {"scnet": "small", "model": "htdemucs", "shifts": 1, "overlap": 0.1},
           "high": {"scnet": "large", "model": "htdemucs", "shifts": 1, "overlap": 0.25},
           "best": {"scnet": "large", "model": "htdemucs", "shifts": 1, "overlap": 0.25, "roformer": True}}
QUALITY["standard"] = QUALITY["fast"]


LAST_DEVICE = "cpu"          # device the last Demucs run actually used (shown in the UI)
LAST_INFO: Dict[str, Optional[str]] = {"drum_method": "band", "vocal_model": None, "model": None}   # what the last separate() really used


DEVICE_LABELS = {"cuda": "GPU (CUDA)", "mps": "Apple Silicon GPU (MPS)", "cpu": "CPU"}


def device_info() -> dict:
    d = pick_device()
    return {"device": d, "label": DEVICE_LABELS[d]}


MIN_CUDA_FREE_MB = 3000     # htdemucs at its native 7.8 s segment needs roughly this much; below it (e.g. a 2 GB MX350) CPU is used
# (A smaller `segment` does NOT shrink memory or time: the model pads every chunk back to its 7.8 s training length. Measured 2x slower.)


def pick_device() -> str:
    """cuda (only with enough free VRAM) > mps (Apple Silicon) > cpu. MPS/CUDA are only *tried*: any failure falls back to CPU.
    STEMLAB_DEVICE=cpu forces the CPU."""
    if os.environ.get("STEMLAB_DEVICE") == "cpu":
        return "cpu"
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
            return f"{torch.cuda.get_device_name(0)} has only {free // 2 ** 20} MB free (the AI model needs ~{MIN_CUDA_FREE_MB} MB); using the CPU."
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

    def apply(dev, x, cb_overlap=overlap):
        with torch.inference_mode():
            return dapply.apply_model(model, x[None], device=dev, shifts=shifts, split=True,
                                      overlap=cb_overlap, progress=True, num_workers=0)[0]

    n = wav.shape[1]
    chunked = perf.low_memory() and n > CHUNK_OVER_S * SR

    def run(dev):
        nonlocal lo, hi
        if not chunked:
            out = apply(dev, wav)
            return {name: out[i].numpy().astype(np.float32, copy=False) for i, name in enumerate(model.sources)}
        step, fade = int(CHUNK_S * SR), int(CHUNK_XFADE_S * SR)
        res = {name: np.zeros((2, n), np.float32) for name in model.sources}
        starts = list(range(0, max(1, n - fade), step))
        lo0, hi0 = lo, hi
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        for k, a in enumerate(starts):
            lo, hi = lo0 + (hi0 - lo0) * k / len(starts), lo0 + (hi0 - lo0) * (k + 1) / len(starts)
            e = min(n, a + step + fade)
            out = apply(dev, wav[:, a:e])
            for i, name in enumerate(model.sources):
                seg = out[i].numpy().astype(np.float32, copy=True)
                m = min(fade, e - a)
                if a:
                    seg[:, :m] *= ramp[:m]
                if e < n:
                    seg[:, -fade:] *= ramp[::-1]
                res[name][:, a:e] += seg
            del out
            perf.free_memory()
        return res

    with _demucs_lock:
        orig = dapply.tqdm
        dapply.tqdm = _Shim
        global LAST_DEVICE
        try:
            dev = pick_device()
            res = None
            if dev != "cpu":
                try:
                    res = run(dev)
                    LAST_DEVICE = dev
                except Exception as e:           # MPS/CUDA op missing, out of GPU memory ... -> CPU
                    if warn:
                        warn(f"{DEVICE_LABELS[dev]} failed ({type(e).__name__}: {str(e)[:120]}); continuing on CPU (slower).")
                    model.cpu()
                    res = None
                    perf.free_memory()
            if res is None:
                try:
                    res = run("cpu")
                except RuntimeError as e:
                    if any(x in str(e).lower() for x in ("not enough memory", "can't allocate", "out of memory")):
                        raise MemoryError(str(e)[:200])
                    raise
                LAST_DEVICE = "cpu"
        finally:
            dapply.tqdm = orig
    del model
    perf.free_memory()
    return res


def _is_oom(e: BaseException) -> bool:
    return any(x in str(e).lower() for x in ("not enough memory", "can't allocate", "out of memory"))


def _scnet_run(size: str, y: np.ndarray, progress: Progress, lo: float, hi: float,
               warn: Optional[Callable[[str], None]] = None) -> Dict[str, np.ndarray]:
    """SCNet on the GPU when there is one (any failure falls back to the CPU), else on the CPU."""
    from . import scnet
    global LAST_DEVICE
    progress(lo, f"Separating: loading {scnet.MODELS[size]['label']}")
    model = scnet.load(size, lambda s: progress(lo, "Separating: " + s))
    dev = pick_device()
    if dev != "cpu":
        try:
            res = scnet.separate(y, size, progress, lo, hi, dev, model)
            LAST_DEVICE = dev
            return res
        except Exception as e:
            if warn:
                warn(f"{DEVICE_LABELS[dev]} failed ({type(e).__name__}: {str(e)[:120]}); continuing on CPU (slower).")
            perf.free_memory()
    try:
        res = scnet.separate(y, size, progress, lo, hi, "cpu", model)
    except RuntimeError as e:
        if _is_oom(e):
            raise MemoryError(str(e)[:200])
        raise
    LAST_DEVICE = "cpu"
    return res


def _htdemucs(y: np.ndarray, progress: Progress, cfg: dict, lo: float, hi: float,
              warn: Optional[Callable[[str], None]]) -> Dict[str, np.ndarray]:
    import torch
    torch.set_num_threads(perf.physical_cores())      # logical (SMT) threads oversubscribe the cores: measured 1.5x slower
    ref = torch.from_numpy(y).mean(0)
    mu, sd = float(ref.mean()), float(ref.std()) + 1e-8
    del ref
    wav = (torch.from_numpy(y) - mu) / sd
    src = _demucs_run(cfg["model"], wav, cfg["shifts"], progress, lo, hi, warn, cfg["overlap"])
    for v in src.values():                  # in place: no second copy of the sources
        v *= np.float32(sd)
        v += np.float32(mu)
    return src


def separate_ai(y: np.ndarray, progress: Progress, quality: str = "fast",
                warn: Optional[Callable[[str], None]] = None) -> Dict[str, np.ndarray]:
    """SCNet (Fast: small, High: large), htdemucs if SCNet cannot be loaded or fails; then the DSP stems."""
    try:
        import torch  # noqa: F401
    except Exception as e:  # pragma: no cover
        raise DemucsUnavailable(f"torch not importable: {e}")
    cfg = QUALITY.get(quality, QUALITY["fast"])
    skip = cuda_skipped_reason()
    if skip and warn:
        warn("GPU not used: " + skip)
    hi = 0.40 if cfg.get("roformer") else 0.65
    try:
        src = _scnet_run(cfg["scnet"], y, progress, 0.02, hi, warn)
        LAST_INFO["model"] = "scnet-" + cfg["scnet"]
    except MemoryError:
        raise
    except Exception as e:
        if warn:
            warn(f"The SCNet model is unavailable ({str(e)[:220]}); htdemucs was used instead (slower).")
        perf.free_memory()
        src = _htdemucs(y, progress, cfg, 0.02, hi, warn)
        LAST_INFO["model"] = cfg["model"]
    drums, bass, vocals, music = src["drums"], src["bass"], src["vocals"], src["other"]
    del src
    perf.free_memory()
    if cfg.get("roformer"):
        try:
            from . import neural
            vocals = neural.vocals(y, progress, hi, 0.65)
            music = (y - drums - bass - vocals).astype(np.float32)
            LAST_INFO["vocal_model"] = neural.MODEL_INFO[neural.VOCAL_MODEL]["label"]
        except Exception as e:
            if warn:
                warn(f"Best quality: the RoFormer vocal model is unavailable ({str(e)[:220]}); vocals come from the main model instead.")
    perf.free_memory()
    return derive_stems(drums, bass, music, vocals, lambda p, s: progress(0.65 + 0.3 * p, s))


# ---- drum sub-stems (frequency bands) ------------------------------------
SUB_STEMS = [("kick", "Kick"), ("snare", "Snare / clap"), ("hats", "Hats / perc"), ("toms", "Toms"),
             ("cymbals", "Cymbals (ride + crash)")]
BAND_SUB_IDS = ("kick", "snare", "hats")            # what the band split produces; the DrumSep model adds toms + cymbals
KICK_MAX_HZ = 150.0
HATS_MIN_HZ = 6500.0


def drum_substems(drums: np.ndarray) -> Dict[str, np.ndarray]:
    return blockwise(_drum_block, [drums])


def _drum_block(drums: np.ndarray) -> Dict[str, np.ndarray]:
    """kick = low band, snare = mid band, hats/perc = high band: complementary soft crossovers, nothing gated or removed,
    so kick + snare + hats is the drums stem (hats is what the other two leave)."""
    n = drums.shape[1]
    S = _stft(drums)
    hp_k = _hp_mask(KICK_MAX_HZ)
    hp_h = _hp_mask(HATS_MIN_HZ)
    kick = _istft(S * (1.0 - hp_k), n)
    snare = _istft(S * (hp_k * (1.0 - hp_h)), n)
    return {"kick": kick, "snare": snare, "hats": (drums - kick - snare).astype(np.float32)}


VOCAL_SUBS = [("lead", "Lead vocal"), ("backing", "Backing vocals")]
SUB_PARENT = {**{sid: "drums" for sid, _ in SUB_STEMS}, **{sid: "vocals" for sid, _ in VOCAL_SUBS}}
ALL_SUBS = SUB_STEMS + VOCAL_SUBS
VOCAL_CENTRE_POWER = 3.0       # approximate lead/backing: how hard "centred" is separated from "wide"


def vocal_parts_approx(vocals: np.ndarray) -> Dict[str, np.ndarray]:
    return blockwise(_vocal_block, [vocals])


def _vocal_block(vocals: np.ndarray) -> Dict[str, np.ndarray]:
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


def write_substems(subs: Dict[str, np.ndarray], out_dir: Path, fmt: Optional[dict] = None) -> Dict[str, float]:
    """Parts keep their balance: one common gain for all of them, and only if one would clip."""
    out_dir.mkdir(parents=True, exist_ok=True)
    peak = max(_peak(y) for y in subs.values())
    g = np.float32(0.98 / peak if peak > 0.98 else 1.0)

    def one(item):
        sid, y = item
        y = audiofmt.shape_for(y, fmt)
        if g != 1.0:
            y = y * g
        audiofmt.write_wav(out_dir / f"{sid}.wav", y, fmt)
        return sid, rms_db(y)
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
             warn: Callable[[str], None], quality: str = "fast", y: Optional[np.ndarray] = None,
             fmt: Optional[dict] = None, on_stem: Optional[Callable] = None
             ) -> Tuple[Dict[str, float], str, Optional[np.ndarray]]:
    """The main job: the 8 stems. (Drum parts and lead / backing vocals are made on demand only.)
    Returns (rms levels dB, engine actually used, mix array)."""
    progress(0.0, "Loading")
    if y is None:
        y = load_audio(path)
    if y.shape[1] < SR:
        raise ValueError("Audio is shorter than 1 second")
    global LAST_DEVICE
    used = engine
    stems = None
    LAST_DEVICE = "cpu"
    LAST_INFO.update({"drum_method": "band", "vocal_model": None, "model": None})
    if fmt is None:
        fmt = audiofmt.detect(path, y)
    if engine == "demucs":
        try:
            stems = separate_ai(y, progress, quality, warn)
        except MemoryError:
            raise
        except Exception as e:
            warn(f"The AI engine failed, fell back to Quick (DSP) engine, lower quality. Reason: {e}")
            used = "quick"
    if stems is None:
        perf.free_memory()
        stems = separate_quick(y, progress)
        used = "quick"
    progress(0.95, "Writing stems")
    levels = write_stems(stems, out_dir, fmt, on_stem)
    del stems
    perf.free_memory()
    return levels, used, y
