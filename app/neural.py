"""Optional neural models run through the `audio-separator` package (MIT): a drum-parts model and a vocal RoFormer.

  DrumSep   MDX23C-DrumSep-aufr33-jarredou.ckpt  (~438 MB)  kick / snare / toms / hh / ride / crash
  RoFormer  vocals_mel_band_roformer.ckpt        (~913 MB)  Mel-Band RoFormer vocals (Kimberley Jensen)
  Karaoke   mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt (~913 MB)  lead vs backing vocals (on demand)

Hosts (checked): both files come from GitHub releases, `github.com/nomadkaraoke/python-audio-separator/releases/download/
model-configs/` (audio-separator's own mirror) with `github.com/TRvlvr/model_repo/releases/...` as its second choice for files
that mirror lacks. No Hugging Face. They download on first use into <StemLab>/models (or $STEMLAB_MODELS_DIR) and stay there.

Everything is optional and guarded: if the package or a model cannot be loaded, the functions raise NeuralUnavailable and
the caller keeps the older method (band split for drum parts, htdemucs vocals) and shows a warning.
"""
from __future__ import annotations

import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
import soundfile as sf

SR = 44100
ROOT = Path(__file__).resolve().parent.parent
DRUMSEP_MODEL = "MDX23C-DrumSep-aufr33-jarredou.ckpt"
VOCAL_MODEL = "vocals_mel_band_roformer.ckpt"
KARAOKE_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
MODEL_INFO = {
    DRUMSEP_MODEL: {"label": "DrumSep (MDX23C, aufr33 + jarredou)", "size_mb": 438},
    VOCAL_MODEL: {"label": "Mel-Band RoFormer vocals (Kimberley Jensen)", "size_mb": 913},
    KARAOKE_MODEL: {"label": "Mel-Band RoFormer karaoke (aufr33 + viperx)", "size_mb": 913},
}
Progress = Callable[[float, str], None]
_lock = threading.Lock()                 # one neural job at a time (they are memory hungry)


class NeuralUnavailable(RuntimeError):
    pass


def models_dir() -> Path:
    d = Path(os.environ.get("STEMLAB_MODELS_DIR") or (ROOT / "models"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def package_available() -> bool:
    """True when audio-separator and the helper packages the RoFormer / MDX23C code imports can be imported."""
    try:
        from .ffsetup import ensure_ffmpeg
        ensure_ffmpeg()
        import audio_separator.separator  # noqa: F401
        import audio_separator.separator.architectures.mdxc_separator  # noqa: F401
        return True
    except Exception:
        return False


def package_error() -> str:
    try:
        import audio_separator.separator  # noqa: F401
        import audio_separator.separator.architectures.mdxc_separator  # noqa: F401
        return ""
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def model_present(name: str) -> bool:
    p = models_dir() / name
    return p.exists() and p.stat().st_size > 1_000_000


def status() -> dict:
    return {"package": package_available(),
            "drumsep": {"file": DRUMSEP_MODEL, "downloaded": model_present(DRUMSEP_MODEL), **MODEL_INFO[DRUMSEP_MODEL]},
            "roformer": {"file": VOCAL_MODEL, "downloaded": model_present(VOCAL_MODEL), **MODEL_INFO[VOCAL_MODEL]},
            "karaoke": {"file": KARAOKE_MODEL, "downloaded": model_present(KARAOKE_MODEL), **MODEL_INFO[KARAOKE_MODEL]},
            "models_dir": str(models_dir())}


def _run(model: str, audio: np.ndarray, progress: Progress, lo: float, hi: float, label: str) -> Dict[str, np.ndarray]:
    """Run one audio-separator model on a (2,N) float32 array; returns {stem name: (2,N) float32}."""
    if not package_available():
        raise NeuralUnavailable("the audio-separator package is not installed (" + (package_error() or "import failed") + ")")
    from audio_separator.separator import Separator
    n = audio.shape[1]
    with _lock, tempfile.TemporaryDirectory(prefix="stemlab_neural_") as td:
        td = Path(td)
        src = td / "in.wav"
        sf.write(str(src), audio.T, SR, subtype="PCM_24")         # outputs follow the input bit depth
        first = not model_present(model)
        progress(lo, f"Loading {label}" + (f" (first use: downloading ~{MODEL_INFO[model]['size_mb']} MB from GitHub)" if first else ""))
        try:
            sep = Separator(output_dir=str(td / "out"), model_file_dir=str(models_dir()), output_format="WAV",
                            normalization_threshold=0.99, log_level=40)
            sep.load_model(model_filename=model)
        except Exception as e:
            raise NeuralUnavailable(f"could not load {label}: {type(e).__name__}: {str(e)[:200]}")
        try:                                                      # real progress from the model's own chunk loop
            import audio_separator.separator.architectures.mdxc_separator as m

            def shim(iterable, *a, **kw):
                items = list(iterable)
                for i, it in enumerate(items):
                    progress(lo + (hi - lo) * i / max(1, len(items)), f"{label}: {int(100 * i / max(1, len(items)))}%")
                    yield it
            m.tqdm = shim
        except Exception:
            pass
        progress(lo, f"{label}: separating")
        try:
            files = sep.separate(str(src))
        except Exception as e:
            raise NeuralUnavailable(f"{label} failed while separating: {type(e).__name__}: {str(e)[:200]}")
        out: Dict[str, np.ndarray] = {}
        for f in files:
            f = Path(f)
            p = f if f.is_absolute() else (td / "out" / f.name)
            if not p.exists():
                p = td / "out" / f.name
            mt = re.search(r"\(([^)]+)\)", f.name)
            if not mt or not p.exists():
                continue
            y, sr = sf.read(str(p), dtype="float32", always_2d=True)
            y = y.T
            if sr != SR:
                import librosa
                y = np.stack([librosa.resample(c, orig_sr=sr, target_sr=SR) for c in y])
            if y.shape[1] < n:
                y = np.pad(y, ((0, 0), (0, n - y.shape[1])))
            out[mt.group(1).lower()] = np.ascontiguousarray(y[:, :n])
        progress(hi, f"{label}: done")
        if not out:
            raise NeuralUnavailable(f"{label} produced no output files")
        return out


def drum_parts(drums: np.ndarray, progress: Progress, lo: float = 0.0, hi: float = 1.0) -> Dict[str, np.ndarray]:
    """DrumSep on the drums stem -> {"kick","snare","toms","hats","cymbals"} (hats = hh; cymbals = ride + crash)."""
    r = _run(DRUMSEP_MODEL, drums, progress, lo, hi, "Drum parts (DrumSep)")
    need = ("kick", "snare", "toms", "hh", "ride", "crash")
    if any(k not in r for k in need):
        raise NeuralUnavailable("DrumSep output is missing parts: " + ", ".join(sorted(set(need) - set(r))))
    return {"kick": r["kick"], "snare": r["snare"], "toms": r["toms"], "hats": r["hh"], "cymbals": r["ride"] + r["crash"]}


def vocals(mix: np.ndarray, progress: Progress, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    """Mel-Band RoFormer vocals of the full mix -> (2,N)."""
    r = _run(VOCAL_MODEL, mix, progress, lo, hi, "Vocals (RoFormer)")
    v = r.get("vocals")
    if v is None:
        raise NeuralUnavailable("RoFormer output has no vocals file")
    return v


def karaoke(vocals_stem: np.ndarray, progress: Progress, lo: float = 0.0, hi: float = 1.0) -> Dict[str, np.ndarray]:
    """Karaoke model on the vocals stem -> {"lead", "backing"}. The model's "vocals" output is the lead voice; backing is
    defined as vocals - lead so that lead + backing is exactly the vocals stem."""
    r = _run(KARAOKE_MODEL, vocals_stem, progress, lo, hi, "Lead / backing vocals (karaoke model)")
    lead = r.get("vocals")
    if lead is None:
        raise NeuralUnavailable("karaoke model output has no vocals file")
    return {"lead": lead, "backing": (vocals_stem - lead).astype(np.float32)}
