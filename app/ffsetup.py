"""Make an `ffmpeg` executable available on PATH (audio-separator and pydub shell out to it by that name).
Uses the binary bundled with imageio-ffmpeg (its filename is versioned, so a copy/hard link called ffmpeg[.exe] is made in
<StemLab>/bin, or in <workspace>/bin when the app folder is read-only). Safe to call repeatedly."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
_done: Optional[str] = None


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        tmp.unlink()
    except OSError:
        pass
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copy2(src, tmp)
    os.chmod(tmp, 0o755)
    os.replace(tmp, dst)


def ensure_ffmpeg() -> Optional[str]:
    """Returns the path of the `ffmpeg` shim (or None if no bundled binary), and puts its folder first on PATH."""
    global _done
    if _done:
        return _done
    try:
        import imageio_ffmpeg
        src = Path(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        return shutil.which("ffmpeg")
    name = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    ws = Path(os.environ.get("STEMLAB_WORKSPACE") or (ROOT / "workspace"))
    exe = src if src.name == name else None          # already called ffmpeg (conda): a copy would lose its libraries
    folders = (ws / "bin",) if getattr(sys, "frozen", False) else (ROOT / "bin", ws / "bin")     # never write into the app
    for folder in (() if exe else folders):
        try:
            folder.mkdir(parents=True, exist_ok=True)
            _link_or_copy(src, folder / name)
            exe = folder / name
            break
        except Exception:
            continue
    if exe is None:                      # nowhere writable: use the versioned binary's own folder
        exe = src
    d = str(exe.parent)
    parts = os.environ.get("PATH", "").split(os.pathsep)
    if not parts or parts[0] != d:
        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    try:                                 # pydub (used by audio-separator) looks at this attribute
        from pydub import AudioSegment
        AudioSegment.converter = str(exe)
    except Exception:
        pass
    _done = str(exe)
    return _done
