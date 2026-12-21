"""ffmpeg helpers: decoding of any input format, MP3 encoding. Uses the imageio-ffmpeg bundled binary."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".aif", ".aiff"}


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
        raise RuntimeError("No ffmpeg available (pip install imageio-ffmpeg)")


def decode_with_ffmpeg(path: Path, sr: int = 44100) -> np.ndarray:
    """Decode any audio file to float32 (2, N) at `sr` through ffmpeg."""
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "dec.wav"
        r = subprocess.run([ffmpeg_exe(), "-v", "error", "-y", "-i", str(path), "-vn", "-ac", "2", "-ar", str(sr),
                            "-c:a", "pcm_f32le", str(out)], capture_output=True, text=True)
        if r.returncode != 0 or not out.exists():
            raise ValueError(f"ffmpeg could not decode this file: {r.stderr.strip()[-300:]}")
        data, _ = sf.read(str(out), dtype="float32", always_2d=True)
    return np.ascontiguousarray(data.T)


def encode_mp3(wav_path: Path, mp3_path: Path, bitrate: str = "256k") -> None:
    r = subprocess.run([ffmpeg_exe(), "-v", "error", "-y", "-i", str(wav_path), "-vn", "-c:a", "libmp3lame",
                        "-b:a", bitrate, str(mp3_path)], capture_output=True, text=True)
    if r.returncode != 0 or not mp3_path.exists():
        raise RuntimeError(f"mp3 encoding failed: {r.stderr.strip()[-300:]}")


def encode_preview(wav_path: Path, mp3_path: Path, bitrate: str = "192k") -> None:
    """Small MP3 for in-browser playback (192 kbps CBR, ~1.4 MB/min instead of 15 MB/min for 24-bit WAV). Written through a temp
    name so a half-written file is never served. Downloads and exports always use the lossless WAV."""
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = mp3_path.with_suffix(f".{os.getpid()}-{threading.get_ident()}.tmp.mp3")
    r = subprocess.run([ffmpeg_exe(), "-v", "error", "-y", "-i", str(wav_path), "-vn", "-ac", "2", "-ar", "44100",
                        "-c:a", "libmp3lame", "-b:a", bitrate, "-write_xing", "1", str(tmp)], capture_output=True, text=True)
    if r.returncode != 0 or not tmp.exists():
        raise RuntimeError(f"preview encoding failed (ffmpeg exit {r.returncode}, {wav_path}): {r.stderr.strip()[-300:]}")
    tmp.replace(mp3_path)
