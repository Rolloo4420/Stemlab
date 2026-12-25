"""One place that decides and writes the audio format of stems: as deep and as wide as the uploaded song, never more.

Exports default to the upload's own kind (export like the source): WAV / AIFF -> WAV, FLAC (and ALAC) -> FLAC, both at the
upload's own sample rate and length; lossy uploads -> MP3 at no more than the upload's average bitrate. Separation, the
stored stems and playback stay at 44.1 kHz (so a 96 kHz export holds nothing above 22 kHz); the rate is converted only
when a file is exported.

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
MP3_RATES = (32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256)      # standard constant bitrates, kbit/s
LOSSY_EXTS = {".mp3", ".aac", ".ogg"}
_PCM = {"PCM_S8", "PCM_U8", "PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"}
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


def _ffmpeg_source(path: Path) -> tuple:
    """(container, rate, frames) of a file libsndfile cannot open (m4a / aac). Only ALAC is lossless there."""
    from . import media
    txt = subprocess.run([media.ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    line = next((ln for ln in txt.splitlines() if "Audio:" in ln), "")
    m = re.search(r"(\d+) Hz", line)
    rate = int(m.group(1)) if m else SR
    if "Audio: alac" not in line:
        return "mp3", rate, None
    # the exact length: decode once, at the file's own rate, and count (nothing is kept)
    p = subprocess.Popen([media.ffmpeg_exe(), "-v", "error", "-i", str(path), "-map", "a:0", "-ac", "1", "-f", "s16le", "-"],
                         stdout=subprocess.PIPE)
    n = 0
    while chunk := p.stdout.read(1 << 20):
        n += len(chunk)
    if p.wait() or not n:
        return "mp3", rate, None
    return "flac", rate, n // 2


def source_info(path: Path) -> tuple:
    """(container, rate, frames): the export format that matches this upload ("wav" | "flac" | "mp3"), its sample rate
    and its own length (None when unknown)."""
    try:
        i = sf.info(str(path))
    except Exception:
        try:
            return _ffmpeg_source(path)
        except Exception:
            return "mp3", SR, None
    if i.format == "FLAC":
        return "flac", i.samplerate, i.frames
    # compressed audio inside a WAV (ADPCM, u-law, MP3) counts as lossy: a PCM copy would be far bigger than the upload
    if i.format in ("WAV", "WAVEX", "RF64", "W64", "AIFF") and i.subtype in _PCM:
        return "wav", i.samplerate, i.frames
    return "mp3", i.samplerate, i.frames


def _padded16(path: Path) -> bool:
    """A "24-bit" FLAC whose lowest 8 bits are always zero: 16-bit audio. FLAC stores those zeros for free, so stems with
    real 24-bit values would be almost twice as large as the song."""
    try:
        with sf.SoundFile(str(path)) as f:
            return f.subtype == "PCM_24" and not any((x & 0xFFFF).any() for x in f.blocks(BLOCK, dtype="int32", always_2d=True))
    except Exception:
        return False


def fit_flac(path: Path, fmt: dict) -> None:
    """FLAC packs a stem about as tightly as the song, but a loud stem can come out a few per cent larger. A 24-bit one is
    then rounded to 22 or 20 bits (still a 24-bit file; the change is below -120 dB). 16-bit stems are left alone: there the
    sound matters more than those few per cent."""
    limit = fmt.get("bytes") or 0
    if fmt.get("container") != "flac" or not limit or sf.info(str(path)).subtype != "PCM_24":
        return
    for bits in (22, 20):
        if path.stat().st_size <= limit:
            return
        data, sr = sf.read(str(path), dtype="int32", always_2d=True)
        step = 1 << (32 - bits)
        data = (np.minimum(data, 0x7FFFFFFF - step) + (step >> 1)) & -step
        sf.write(str(path), data, sr, subtype="PCM_24")


def detect(path: Path, y: np.ndarray, size: Optional[int] = None, alac: Optional[dict] = None) -> dict:
    """y is the decoded (2, N) audio at 44.1 kHz; a mono file arrives here as two identical channels. `size` is given by
    the web version for lossy uploads: what `path` holds there is the browser's decoded copy, not the uploaded file.
    `alac` ({"bits", "rate"}) says that such an upload was Apple Lossless after all."""
    path = Path(path)
    fmt = {"bits": source_bits(path), "channels": 1 if np.array_equal(y[0], y[1]) else 2}
    container, rate, frames = ("mp3", SR, None) if size or path.suffix.lower() in LOSSY_EXTS else source_info(path)
    if container == "flac" and fmt["bits"] == 24 and _padded16(path):
        fmt["bits"] = 16
    if alac:
        container, rate, fmt["bits"] = "flac", alac["rate"], alac["bits"]
    size = int(size or path.stat().st_size)
    fmt.update(container=container, rate=int(rate), bytes=size,
               frames=int(frames) if frames and container != "mp3" else int(round(y.shape[1] * rate / SR)))
    if container == "mp3":
        fmt["kbps"] = round(size * 8 / (y.shape[1] / SR) / 1000, 2)
    return fmt


def default_format(fmt: Optional[dict]) -> str:
    """Jobs made before the upload's format was stored: WAV, as then."""
    return (fmt or {}).get("container") or "wav"


def export_rate(fmt: Optional[dict], out: str = "wav") -> int:
    """Sample rate of an exported `out` file: the upload's own for WAV / FLAC of a lossless upload, else 44.1 kHz."""
    f = fmt or {}
    return int(f.get("rate") or SR) if out != "mp3" and f.get("container") in ("wav", "flac") else SR


def mp3_kbps(fmt: Optional[dict]) -> int:
    """The largest standard bitrate that is not above the upload's average (256 at most, 32 at least)."""
    f = fmt or {}
    avg = f.get("kbps")
    if not avg and f.get("bytes") and f.get("frames"):
        avg = f["bytes"] * 8 * f["rate"] / f["frames"] / 1000
    if not avg:
        return MP3_RATES[-1]
    return max([r for r in MP3_RATES if r <= avg + 0.1] or MP3_RATES[:1])    # + 0.1: a 128k file may average 127.99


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


def _quantise(x: np.ndarray, bits: int, rng) -> np.ndarray:
    """(N, C) float -> what goes into the file: clipped, and for 16-bit TPDF dithered (exact zeros stay zero)."""
    x = np.clip(x, -1.0, 1.0).astype(np.float32)
    if bits == 16:
        d = rng.random(x.shape, dtype=np.float32) - rng.random(x.shape, dtype=np.float32)
        d[x == 0] = 0.0
        x = np.clip(np.floor(x * np.float32(32768.0) + d + np.float32(0.5)), -32768, 32767).astype(np.int16)
    return x


def _open_out(path: Path, rate: int, channels: int, bits: int) -> sf.SoundFile:
    return sf.SoundFile(str(path), "w", rate, channels, subtype="PCM_16" if bits == 16 else "PCM_24")


def write_wav(path: Path, y: np.ndarray, fmt: Optional[dict] = None, rate: int = SR) -> None:
    """Write float (C, N) audio as WAV or FLAC (from the suffix) in the job's format. 16-bit gets TPDF dither; samples that
    are exactly zero stay zero. Written block by block, so no second full-length copy is held."""
    fmt = fmt or LEGACY
    y = shape_for(y, fmt)
    rng = np.random.default_rng()
    with _open_out(path, rate, y.shape[0], fmt["bits"]) as f:
        for i in range(0, y.shape[1], BLOCK):
            f.write(_quantise(y[:, i:i + BLOCK].T, fmt["bits"], rng))


def _channels(src) -> int:
    return src.shape[1] if isinstance(src, np.ndarray) else sf.info(str(src)).channels


def _resampled(src, rate: int):
    """Blocks (n, C) of a 44.1 kHz stem (a file, or an (N, C) array) at `rate`, streamed through soxr (very high quality),
    so that no whole song at the new rate is ever held."""
    import soxr
    ch = _channels(src)
    stream = soxr.ResampleStream(SR, rate, ch, dtype="float32", quality="VHQ")

    def blocks():
        if isinstance(src, np.ndarray):
            for i in range(0, len(src), BLOCK):
                yield np.ascontiguousarray(src[i:i + BLOCK], dtype=np.float32)
        else:
            with sf.SoundFile(str(src)) as f:
                yield from f.blocks(BLOCK, dtype="float32", always_2d=True)
    for x in blocks():
        yield stream.resample_chunk(x).reshape(-1, ch)
    yield stream.resample_chunk(np.zeros((0, ch), np.float32), last=True).reshape(-1, ch)


def resampled_peak(src, rate: int) -> float:
    return max((float(np.abs(x).max()) for x in _resampled(src, rate) if x.size), default=0.0)


def convert(src, dst: Path, fmt: dict, rate: int, frames: int, gain: float = 1.0, shift: int = 0) -> None:
    """A stored 44.1 kHz stem as WAV / FLAC at `rate`, exactly `frames` long (the few samples that two conversions differ
    by are padded or cut). `shift` moves it in time: positive trims the start; negative pads silence there and cuts as much
    from the end, so that the file never grows."""
    rng, ch = np.random.default_rng(), _channels(src)
    skip = max(0, shift)
    left = max(0, frames - skip)                      # samples still to write
    with _open_out(dst, rate, ch, fmt["bits"]) as f:
        def put(x):
            nonlocal left
            x = x[:left]
            if len(x):
                f.write(_quantise(x * np.float32(gain) if gain != 1.0 else x, fmt["bits"], rng))
                left -= len(x)

        def silence(n):
            while n > 0 and left:
                put(np.zeros((min(n, BLOCK), ch), np.float32))
                n -= BLOCK
        silence(-shift)
        for x in _resampled(src, rate):
            cut = min(skip, len(x))
            skip -= cut
            put(x[cut:])
        silence(left)


def copy_audio(src: Path, dst: Path, offset_s: float = 0.0) -> None:
    """Same samples in another container (WAV -> FLAC) and / or moved in time, without any re-quantisation: positive offset
    trims the start; negative pads silence and cuts as much from the end, so that the file does not grow."""
    info = sf.info(str(src))
    data, sr = sf.read(str(src), dtype="int16" if info.subtype == "PCM_16" else "int32", always_2d=True)
    n = int(round(offset_s * sr))
    if n > 0:
        data = data[n:]
    elif n < 0:
        data = np.concatenate([np.zeros((-n, data.shape[1]), dtype=data.dtype), data], axis=0)[:len(data)]
    sf.write(str(dst), data, sr, subtype=info.subtype)
