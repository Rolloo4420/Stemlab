"""One place that decides and writes the audio format of stems: as deep and as wide as the uploaded song, never more.

16-bit, 8-bit and lossy (mp3 / m4a / ogg ...) uploads give 16-bit stems with TPDF dither; 24-bit, 32-bit and float uploads
give 24-bit stems. A mono upload (or one with two identical channels) gives mono stems. Jobs made before this existed have
no stored format and stay 24-bit stereo."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

SR = 44100
BLOCK = 1 << 18
LEGACY = {"bits": 24, "channels": 2}
_DEEP = {"PCM_24", "PCM_32", "FLOAT", "DOUBLE", "ALAC_20", "ALAC_24", "ALAC_32"}


def source_bits(path: Path) -> int:
    """16 or 24: the depth the stems of this upload are written with."""
    try:
        return 24 if sf.info(str(path)).subtype in _DEEP else 16
    except Exception:
        pass
    try:                                   # containers libsndfile cannot open (m4a): only lossless ALAC / PCM can be deeper
        from . import media
        txt = subprocess.run([media.ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
        line = next((ln for ln in txt.splitlines() if "Audio:" in ln), "")
        if re.search(r"Audio: (alac|flac).*(\(24 bit\)|\(32 bit\))|Audio: pcm_(s24|s32|f32|f64)", line):
            return 24
    except Exception:
        pass
    return 16


def detect(path: Path, y: np.ndarray) -> dict:
    """y is the decoded (2, N) audio; a mono file arrives here as two identical channels."""
    return {"bits": source_bits(path), "channels": 1 if np.array_equal(y[0], y[1]) else 2}


def job_format(job_dir: Path) -> dict:
    try:
        from .fsutil import read_json
        fmt = read_json(Path(job_dir) / "job.json").get("audio_format")
        if fmt and fmt.get("bits") in (16, 24):
            return fmt
    except Exception:
        pass
    return dict(LEGACY)


def shape_for(y: np.ndarray, fmt: Optional[dict]) -> np.ndarray:
    """(C, N) with the number of channels the format asks for (a mono job: the average of the two)."""
    if (fmt or LEGACY)["channels"] == 1 and y.shape[0] == 2:
        return ((y[0] + y[1]) * np.float32(0.5))[None]
    return y


def write_wav(path: Path, y: np.ndarray, fmt: Optional[dict] = None) -> None:
    """Write float (C, N) audio as WAV or FLAC (from the suffix) in the job's format. 16-bit gets TPDF dither; samples that
    are exactly zero stay zero. Written block by block, so no second full-length copy is held."""
    fmt = fmt or LEGACY
    y = shape_for(y, fmt)
    rng = np.random.default_rng()
    with sf.SoundFile(str(path), "w", SR, y.shape[0], subtype="PCM_16" if fmt["bits"] == 16 else "PCM_24") as f:
        for i in range(0, y.shape[1], BLOCK):
            x = np.clip(y[:, i:i + BLOCK].T, -1.0, 1.0).astype(np.float32)
            if fmt["bits"] == 16:
                d = rng.random(x.shape, dtype=np.float32) - rng.random(x.shape, dtype=np.float32)
                d[x == 0] = 0.0
                x = np.clip(np.floor(x * np.float32(32768.0) + d + np.float32(0.5)), -32768, 32767).astype(np.int16)
            f.write(x)


def copy_audio(src: Path, dst: Path, offset_s: float = 0.0) -> None:
    """Same samples in another container (WAV -> FLAC) and / or moved in time, without any re-quantisation: positive offset
    trims the start, negative pads silence."""
    info = sf.info(str(src))
    data, sr = sf.read(str(src), dtype="int16" if info.subtype == "PCM_16" else "int32", always_2d=True)
    n = int(round(offset_s * sr))
    if n > 0:
        data = data[n:]
    elif n < 0:
        data = np.concatenate([np.zeros((-n, data.shape[1]), dtype=data.dtype), data], axis=0)
    sf.write(str(dst), data, sr, subtype=info.subtype)
