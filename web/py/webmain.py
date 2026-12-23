"""Runs the desktop app's server.py inside Pyodide: stand-ins for what a browser has no use for (web server, torch,
threads, ffmpeg), and calls for the page's workers. app/*.py is used unchanged."""
from __future__ import annotations

import concurrent.futures as cf
import inspect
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
from app import audiofmt, jobrunner, separation, server          # noqa: E402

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

# app/analysis.py: fold_bpm(0), which a silent file produces, never returns
from app import analysis                                         # noqa: E402
_fold = analysis.fold_bpm
analysis.fold_bpm = lambda b, *a, **k: _fold(b if b > 0 else 120.0, *a, **k)

LOSSY: set = set()                  # uploads the browser decoded: their stems are 16-bit, as in the desktop app
_bits = audiofmt.source_bits
audiofmt.source_bits = lambda p: 16 if str(p) in LOSSY else _bits(p)

SOURCES: dict = {}
CACHE: dict = {}


def _sources(size, y, progress, lo, hi, warn=None):
    out = {k: SOURCES.pop(k) for k in list(SOURCES)}
    if len(out) != 4 or out["drums"].shape != y.shape:
        raise MemoryError("separation result missing")
    return out


separation._scnet_run = _sources
_load_audio = separation.load_audio
separation.load_audio = lambda p: CACHE.pop(str(p)) if str(p) in CACHE else _load_audio(p)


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


def load(job_id):
    """The decoded mix (2, N) of a job, kept for the run that follows."""
    path = server._load_job(job_id)["input"]
    y = _load_audio(__import__("pathlib").Path(path))
    if y.shape[1] < separation.SR:
        raise ValueError("Audio is shorter than 1 second")
    CACHE[path] = y
    return y


def source(name, n):
    SOURCES[name] = np.empty((2, n), np.float32)
    return SOURCES[name]


def run(job_id):
    server._run_job(job_id)
    job = server.JOBS[job_id]
    server._save(job)
    CACHE.clear()
    SOURCES.clear()
    import gc
    gc.collect()
    return json.dumps(server._public(job))


MAIN_STEMS = {separation.STEM_FILES[s]: s for s, _ in separation.STEMS}


def dump(job_id):
    """The finished job's files, so that the page can end this worker (and give its memory back) and restore them later.
    Returns {"stems": {stem id: path}, "files": {relative path: path}}; the upload itself stays with the page."""
    d = server.WORKSPACE / job_id
    out = {"stems": {}, "files": {}}
    for f in d.rglob("*"):
        rel = f.relative_to(d).as_posix()
        if not f.is_file() or rel.startswith(("input.", "cache/")):
            continue
        if f.parent.name == "stems" and f.name in MAIN_STEMS:
            out["stems"][MAIN_STEMS[f.name]] = str(f)
        else:
            out["files"][rel] = str(f)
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
