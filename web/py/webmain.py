"""Runs the desktop app's server.py inside Pyodide: stand-ins for what a browser has no use for (web server, torch,
threads, ffmpeg), and calls for the page's workers. app/*.py is used unchanged."""
from __future__ import annotations

import concurrent.futures as cf
import copy
import functools
import json
import os
import re
import shutil
import sys
import threading
import types
import urllib.parse
import uuid

import js
import numpy as np
from pyodide.ffi import create_proxy
import scipy.signal
from scipy import sparse

sys.path.insert(0, "/site/stubs")
os.environ.update(STEMLAB_WORKSPACE="/work", STEMLAB_LOW_MEM="1", STEMLAB_THREADS="1", STEMLAB_TRANSCRIBER="cqt")


# ---- no threads in Pyodide: run pool tasks and threads where they are started --------------------------------------------
class _SyncPool:
    def __init__(self, *a, **k):
        pass

    def submit(self, fn, *a, **k):
        f = cf.Future()
        try:
            f.set_result(fn(*a, **k))
        except BaseException as e:
            f.set_exception(e)
        return f

    def map(self, fn, *its):
        return [fn(*a) for a in zip(*its)]

    def shutdown(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


cf.ThreadPoolExecutor = _SyncPool


def _start(self):
    # not the queue worker / warm-up (the page drives the queue), nor run_job's "first look": without a second thread it
    # would only repeat the tempo and key analysis
    if self.name not in ("stemlab-worker", "stemlab-warmup") and getattr(self._target, "__name__", "") != "first_look":
        self.run()


threading.Thread.start = _start
threading.Thread.join = lambda self, timeout=None: None

# ---- torch is only asked whether there is a GPU; SCNet itself runs in the page's workers ---------------------------------
torch = types.ModuleType("torch")
torch.Tensor = type("Tensor", (), {})
torch.cuda = types.SimpleNamespace(is_available=lambda: False)
torch.backends = types.SimpleNamespace(mps=None)
sys.modules["torch"] = torch
ffsetup = types.ModuleType("app.ffsetup")
ffsetup.ensure_ffmpeg = lambda: None
sys.modules["app.ffsetup"] = ffsetup

import fastapi                                                   # noqa: E402  (the stand-in in stubs/)
import librosa.core.spectrum                                    # noqa: E402
from app import analysis, audiofmt, jobrunner, perf, separation, server  # noqa: E402

import librosa.util                                             # noqa: E402
from numpy.lib.stride_tricks import as_strided                  # noqa: E402


def _frame(x, *, frame_length, hop_length, axis=-1, writeable=False, subok=False):
    """librosa.util.frame without its intermediate hop-1 view, which is too big to describe on 32-bit (same result)."""
    x = np.array(x, copy=False, subok=subok)
    before = axis < 0                                # librosa: (.., frame_length, n, ..) for axis=-1, (.., n, frame_length, ..) for 0
    axis %= x.ndim
    n = 1 + (x.shape[axis] - frame_length) // hop_length
    if n < 1 or hop_length < 1:
        raise librosa.util.exceptions.ParameterError(f"Input is too short (n={x.shape[axis]}) for frame_length={frame_length}")
    pair = [(frame_length, x.strides[axis]), (n, x.strides[axis] * hop_length)]
    if not before:
        pair.reverse()
    shape = x.shape[:axis] + tuple(p[0] for p in pair) + x.shape[axis + 1:]
    strides = x.strides[:axis] + tuple(p[1] for p in pair) + x.strides[axis + 1:]
    return as_strided(x, shape=shape, strides=strides, subok=subok, writeable=writeable)


librosa.util.frame = _frame

LOSSY: set = set()                  # uploads the browser decoded: their stems are 16-bit, as in the desktop app
_bits = audiofmt.source_bits
audiofmt.source_bits = lambda p: 16 if str(p) in LOSSY else _bits(p)

SOURCES: dict = {}
CACHE: dict = {}
NAMES = ("drums", "bass", "other", "vocals")


def _sources(size, y, progress, lo, hi, warn=None):
    if PRE:                                      # the DSP split was made while the network ran: bass / other are used up
        SOURCES.setdefault("bass", None)
        SOURCES.setdefault("other", None)
    out = {k: SOURCES.pop(k) for k in list(SOURCES)}
    if len(out) != 4 or out["drums"].shape != y.shape:
        raise MemoryError("separation result missing")
    return out


separation._scnet_run = _sources
_load_audio = separation.load_audio
separation.load_audio = lambda p: CACHE[str(p)] if str(p) in CACHE else _load_audio(p)


# ---- work done while the separation is still running ----------------------------------------------------------------
# Tempo / key / energy need only the mix, and the DSP split (pads, chords, melody, ...) needs only the bass and "other"
# sources of the stretch it is working on. The DSP results go back to the page, which keeps them as Blobs: they do not
# sit in Python's memory (which can only grow).
PRE: dict = {}                                   # {"peak": float} once the split of this job was made this way
MEMO: list = []                                  # (function name, input, result): analysis of the mix, made only once


def _memo(name):
    fn = getattr(analysis, name)

    def run(x):
        for n, seen, res in MEMO:
            if n == name and seen.shape == x.shape and np.array_equal(seen, x):
                return copy.deepcopy(res)
        res = fn(x)
        MEMO.append((name, x, res))
        return copy.deepcopy(res)

    setattr(analysis, name, run)


_memo("analyze_key")
_memo("analyze_energy")


def first_look(job_id):
    """Tempo, key and energy from the original mix (jobrunner does this in a second thread on the desktop)."""
    path = server._load_job(job_id)["input"]
    m = analysis.mark22(analysis._mono22(CACHE[path]))
    key = analysis.analyze_key(m)
    energy = analysis.analyze_energy(m)
    tempo = analysis.analyze_tempo(m, m, -999.0)
    return json.dumps({"bpm": tempo["bpm"], "key": key.get("name"), "camelot": key.get("camelot"), "energy": energy["level"]})


def dsp_plan(n):
    """The blocks of separation.blockwise() for a song of n samples: [start, end, keep from, keep to]."""
    block = int(separation.BLOCK_S[1 if perf.low_memory() else 0] * separation.SR) // separation.HOP * separation.HOP
    ctx = int(separation.CONTEXT_S * separation.SR) // separation.HOP * separation.HOP
    if n <= block + ctx:
        return json.dumps([[0, n, 0, n]])
    return json.dumps([[max(0, a - ctx), min(n, a + block + ctx), a, min(n, a + block)] for a in range(0, n, block)])


def dsp_block(bass, other, keep_from, keep_to):
    """One block of the DSP split. bass / other: float32 (2, len) as JS arrays. Returns {stem id: (2, kept)}."""
    n = bass.length // 2
    b, m = np.empty((2, n), np.float32), np.empty((2, n), np.float32)
    bass.assign_to(b)
    other.assign_to(m)
    res = separation._derive_block(b, m)
    return {k: np.ascontiguousarray(v[:, keep_from:keep_to], dtype=np.float32) for k, v in res.items()}


_derive = separation.derive_stems


def _derive_stems(drums, bass, music, vocals, progress):
    if not PRE:
        return _derive(drums, bass, music, vocals, progress)
    return {sid: {"drums": drums, "vocals": vocals}.get(sid) for sid, _ in separation.STEMS}     # None: still in the page


separation.derive_stems = _derive_stems


# ---- stem files are made by the page (16 / 24 bit WAV as Blobs), one stem in Python at a time ----------------------------
def _write_stems(stems, out_dir, fmt=None, on_stem=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    peak = max([separation._peak(s) for s in stems.values() if s is not None] + ([PRE["peak"]] if PRE else []))
    g = np.float32(0.98 / peak if peak > 0.98 else 1.0)
    levels = {}
    for sid in list(stems):
        y = stems.pop(sid)
        if y is None:
            y = np.empty((2, js.stemLength(sid)), np.float32)
            for c in range(2):
                js.stemData(sid, c).assign_to(y[c])
        y = audiofmt.shape_for(y, fmt)
        if g != 1.0:
            y = y * g
        flat = np.ascontiguousarray(y, dtype=np.float32)
        proxy = create_proxy(flat)
        buf = proxy.getBuffer("f32")
        js.writeStem(sid, buf.data, flat.shape[0], (fmt or audiofmt.LEGACY)["bits"])
        buf.release()
        proxy.destroy()
        levels[sid] = separation.rms_db(y)
        if on_stem:
            on_stem(sid, y, levels[sid])
        del y, flat
    return levels


separation.write_stems = _write_stems


# ---- the same numbers, faster than what Pyodide's NumPy / librosa without numba do ------------------------------------
_einsum = np.einsum


def _fast_einsum(*args, **kw):
    """librosa's mel filter bank product: the bank is almost all zeros, and einsum has no BLAS to use here."""
    if len(args) == 3 and isinstance(args[0], str) and args[0] == "...ft,mf->...mt" and args[1].ndim == 2:
        S, bank = args[1], args[2]
        return np.asarray(sparse.csr_matrix(bank) @ S, dtype=np.result_type(S, bank))
    return _einsum(*args, **kw)


np.einsum = _fast_einsum


def _overlap_add(y, ytmp, hop_length):
    n_fft, frames, total = ytmp.shape[-2], ytmp.shape[-1], y.shape[-1]
    step = -(-n_fft // hop_length)                        # frames this far apart do not touch each other
    full = max(0, min(frames, (total - n_fft) // hop_length + 1)) if total >= n_fft else 0
    for r in range(step):
        idx = range(r, full, step)
        if not len(idx):
            continue
        span = step * hop_length
        for j, t in enumerate(idx) if span != n_fft else ():
            y[..., t * hop_length: t * hop_length + n_fft] += ytmp[..., :, t]
        if span == n_fft:
            at = r * hop_length
            seg = np.moveaxis(ytmp[..., :, r:full:step], -1, -2)
            y[..., at: at + len(idx) * n_fft] += seg.reshape(seg.shape[:-2] + (-1,))
    for t in range(full, frames):                         # the last frames stick out
        at = t * hop_length
        n = min(n_fft, total - at)
        if n > 0:
            y[..., at: at + n] += ytmp[..., :n, t]


librosa.core.spectrum.__dict__["__overlap_add"] = _overlap_add

# the note timing designs the same few band filters thousands of times
_frozen = lambda v: tuple(v) if isinstance(v, (list, tuple)) else v


def _cached_butter(*args, **kw):
    out = _design(tuple(map(_frozen, args)), tuple(sorted((k, _frozen(v)) for k, v in kw.items())))
    return tuple(a.copy() for a in out) if isinstance(out, tuple) else out.copy()


_real_butter = scipy.signal.butter
_design = functools.lru_cache(maxsize=512)(lambda args, kw: _real_butter(*args, **dict(kw)))
scipy.signal.butter = _cached_butter


def _in_process(kind, payload, on_state, cancelled, hook=None):
    final = {}

    def post(tag, state):
        if tag == "end":
            final.update(state)
            return
        on_state(state)
        if kind == "job":
            js.emit("state", json.dumps(server._public(server.JOBS[payload["job"]["id"]])))

    stop = types.SimpleNamespace(is_set=lambda: False)
    {"job": jobrunner.run_job, "split": jobrunner.run_split}[kind](payload, post, stop)
    return final


jobrunner.run_in_worker = _in_process


def low_memory_blocks():
    """Shorter DSP blocks than the desktop's low-memory ones: this worker runs beside the network. The blocks have 4 s of
    context on both sides, longer than every kernel, so the result is the same."""
    separation.BLOCK_S = (separation.BLOCK_S[0], 10.0)


low_memory_blocks()


def load(job_id):
    """The decoded mix (2, N) of a job, kept for the run that follows."""
    PRE.clear()
    MEMO.clear()
    path = server._load_job(job_id)["input"]
    y = _load_audio(__import__("pathlib").Path(path))
    if y.shape[1] < separation.SR:
        raise ValueError("Audio is shorter than 1 second")
    CACHE[path] = y
    return y


def source(name, n):
    SOURCES[name] = np.empty((2, n), np.float32)
    return SOURCES[name]


def precomputed(peak):
    """The DSP split of this job was made block by block while the network ran (dsp_block)."""
    PRE["peak"] = peak


def run(job_id):
    server._run_job(job_id)
    job = server.JOBS[job_id]
    server._save(job)
    CACHE.clear()
    SOURCES.clear()
    PRE.clear()
    MEMO.clear()
    import gc
    gc.collect()
    return json.dumps(server._public(job))


def dump(job_id):
    """The job's files (the stems are already in the page), so that the page can end this worker (and give its memory
    back) and restore them later. Returns {relative path: path}; the upload itself stays with the page."""
    d = server.WORKSPACE / job_id
    out = {}
    for f in d.rglob("*"):
        rel = f.relative_to(d).as_posix()
        if f.is_file() and not rel.startswith(("input.", "cache/")) and not re.fullmatch(r"stems/[^/]+\.wav", rel):
            out[rel] = str(f)
    return json.dumps(out)


def forget_one(job_id):
    server.JOBS.pop(job_id, None)
    server._forget_splits(job_id)
    shutil.rmtree(server.WORKSPACE / job_id, ignore_errors=True)


def forget(keep):
    """Only one finished job is held in this worker at a time."""
    for d in server.WORKSPACE.iterdir():
        if d.name != keep:
            forget_one(d.name)


def cleanup(path):
    fastapi.run_background(path)


def request(method, url, body, upload_name, lossy, job_id=""):
    u = urllib.parse.urlsplit(url)
    query = dict(urllib.parse.parse_qsl(u.query))
    if job_id:                                        # "Retry": the page uploads the file again under the same job id
        forget_one(job_id)
        server.uuid = types.SimpleNamespace(uuid4=lambda: types.SimpleNamespace(hex=job_id))
    else:
        server.uuid = uuid
    try:
        files = None
        if upload_name:
            files = [fastapi.UploadFile("/tmp/upload", upload_name)]
        res = fastapi.dispatch(server.app, method, u.path, query, body, files)
        if upload_name:
            os.unlink("/tmp/upload")
            if lossy:
                for j in res["jobs"]:
                    LOSSY.add(server.JOBS[j["id"]]["input"])
    except fastapi.HTTPException as e:
        return json.dumps({"status": e.status_code, "text": json.dumps({"detail": e.detail})})
    if isinstance(res, fastapi.FileResponse):
        return json.dumps({"status": 200, "file": str(res.path), "type": res.media_type,
                           "filename": res.filename or os.path.basename(res.path)})
    return json.dumps({"status": 200, "text": json.dumps(res)})
