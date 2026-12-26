"""Runs the desktop app's server.py inside Pyodide: stand-ins for what a browser has no use for (web server, torch,
threads, ffmpeg), and calls for the page's workers. app/*.py is used unchanged."""
from __future__ import annotations

import concurrent.futures as cf
import copy
import functools
import hashlib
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
import scipy.signal
import soundfile as sf
from pathlib import Path
from pyodide.ffi import create_proxy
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
import fastlib                                                    # noqa: E402
import pitchlite                                                  # noqa: E402
import librosa.core.spectrum                                    # noqa: E402
from app import analysis, audiofmt, bpitch, jobrunner, media, perf, pitch, separation, server  # noqa: E402
from app.fsutil import read_json, write_json                  # noqa: E402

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
fastlib.install()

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


# ---- exports and splits with one stem in Python at a time --------------------------------------------------------------
# The stems stay in the page as Blobs. A stem file appears here when app/*.py asks for its path, the export's zip is put
# together by the page from Blobs (app/server.py's own export code decides what goes in), and results leave at once.
_stem_path = separation.stem_path


def _stem_on_demand(job_dir, sid):
    p = _stem_path(job_dir, sid)
    if not p.exists() and js.hasStem(sid):
        p.parent.mkdir(parents=True, exist_ok=True)
        js.loadStem(sid, str(p))
    return p


separation.stem_path = _stem_on_demand


class _Ref:
    """A stem file of an export, held by the page."""

    def __init__(self, key, size, samplerate, frames):
        self.key, self.size = key, size
        self.info = types.SimpleNamespace(samplerate=samplerate, frames=frames, duration=frames / samplerate)

    def __str__(self):
        return "ref:" + self.key

    def stat(self):
        return types.SimpleNamespace(st_size=self.size)


REFS: dict = {}
_sf_info = sf.info
sf.info = lambda f, *a, **k: REFS[f[4:]].info if isinstance(f, str) and f.startswith("ref:") else _sf_info(f, *a, **k)
_stem_file = server._export_stem_file


DIRECT = [False]                                     # a single stem download: a real file, not an entry of a zip


def _release(path):
    """A stem measured for the export's common gain leaves Python again: one at a time."""
    if server.WORKSPACE in path.parents and js.hasStem(path.stem.split("_", 1)[-1]):     # a stem (01_drums) or part (kick)
        path.unlink(missing_ok=True)


server._release = _release


def _export_stem_file(d, sid, fmt, n, work, offset_s=0.0):
    if DIRECT[0]:
        _stem_on_demand(d, sid)
        return _stem_file(d, sid, fmt, n, work, offset_s)
    shift = bool(n and sid != "drums" and separation.SUB_PARENT.get(sid) != "drums")
    as_stored = fmt == "wav" and audiofmt.export_rate(audiofmt.job_format(d)) == separation.SR
    if as_stored and not shift and not offset_s and js.hasStem(sid):             # the stem as it is: no copy at all
        size, sr, frames = js.stemInfo(sid)
        ref = REFS[f"s{len(REFS)}"] = _Ref(f"s{len(REFS)}", size, sr, frames)
        js.refStem(ref.key, sid)
        return ref
    out = _stem_file(d, sid, fmt, n, work, offset_s)
    src = _stem_path(d, sid)
    size = out.stat().st_size
    info = _sf_info(str(out)) if fmt != "mp3" else types.SimpleNamespace(samplerate=44100, frames=0)
    ref = REFS[f"f{len(REFS)}"] = _Ref(f"f{len(REFS)}", size, info.samplerate, info.frames)
    js.refFile(ref.key, str(out))                                                # takes the file out of Python
    for f in (out, work / f"{sid}_t.wav", src):
        f.unlink(missing_ok=True)
    return ref


server._export_stem_file = _export_stem_file
ZIPPED = [False]


def _encode_mp3(wav_path, mp3_path, bitrate="256k", tag=True):                   # LAME never adds a tag here
    """media.encode_mp3 without ffmpeg: LAME in WebAssembly, run by the page (src/mp3.js)."""
    y, _ = sf.read(str(wav_path), dtype="float32", always_2d=True)
    _lend(js.writeMp3, str(mp3_path), y.T, y.shape[1], int(bitrate.rstrip("k")))


media.encode_mp3 = _encode_mp3


class _Zip:
    """zipfile.ZipFile as app/server.py's exports use it: the page puts the entries together."""

    def __init__(self, path, mode="w", compression=0):
        Path(path).touch()
        ZIPPED[0] = True

    def write(self, f, arcname):
        if isinstance(f, _Ref):
            js.zipRef(arcname, f.key)
        else:
            js.zipFile(arcname, str(f))

    def writestr(self, arcname, data):
        js.zipText(arcname, data)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


server.zipfile = types.SimpleNamespace(ZipFile=_Zip, ZIP_STORED=0)
# "Export to folder": app/server.py writes into its export folder; here its copies become entries the page writes out
EXPORTS = Path("/export")


def _copy_out(src, dst, **kw):
    if Path(dst).parent.parent != EXPORTS:
        return shutil.copyfile(src, dst, **kw)
    if isinstance(src, _Ref):
        js.zipRef(Path(dst).name, src.key)
    else:
        js.zipFile(Path(dst).name, str(src))


server.shutil = types.SimpleNamespace(**{**vars(shutil), "copyfile": _copy_out})
server.export_root = lambda: EXPORTS


def audio_files(job_id):
    """Every audio file now in Python's memory: {stem or part id: path}. The page takes the new ones and all are removed."""
    return json.dumps({f.stem.split("_", 1)[-1] if re.match(r"\d\d_", f.stem) else f.stem: str(f)
                       for f in (server.WORKSPACE / job_id / "stems").rglob("*.wav")})


# ---- the transposed export: the same method as app/pitch.py, without whole-song work arrays -----------------------------
def _shift_vocoder(y, sr, n_steps, n_fft=4096, hop=1024):
    n_in, ch = y.shape[0], y.shape[1]
    ratio = 2.0 ** (n_steps / 12.0)
    steps = np.arange(0, n_in // hop, 1.0 / ratio)          # nf - 1 = n_in // hop
    x = np.ascontiguousarray(y.T, dtype=np.float32)
    res = np.empty((ch, hop * (len(steps) - 1)), np.float32)
    proxies = [create_proxy(a) for a in (x, res, steps)]
    bufs = [proxies[0].getBuffer("f32"), proxies[1].getBuffer("f32"), proxies[2].getBuffer("f64")]
    js.stretch(bufs[0].data, bufs[1].data, ch, n_in, bufs[2].data)
    for b, p in zip(bufs, proxies):
        b.release()
        p.destroy()
    del x
    out = np.empty((n_in, ch), np.float32)
    for c in range(ch):
        out[:, c] = pitch._fit(librosa.resample(res[c], orig_sr=sr * ratio, target_sr=sr, res_type="soxr_hq")[:, None], n_in)[:, 0]
    return out


pitch.shift_vocoder = _shift_vocoder
pitch.attack_delay = pitchlite.attack_delay
pitch._rms = pitchlite.rms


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


# ---- "Split drums" / "Split vocals" block by block: the same blocks as separation.blockwise(), the parts kept by the page ----
def _lend(send, sid, a, *more):
    """Hand a float32 array to the page without copying it."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    proxy = create_proxy(a)
    buf = proxy.getBuffer("f32")
    send(sid, buf.data, *more)
    buf.release()
    proxy.destroy()


def _write_parts(d, part, made, peak, n, method):
    """The parts (float, held by the page) as WAVs in the job's format, and their rows in stems.json."""
    fmt = audiofmt.job_format(d)
    gain = np.float32(0.98 / peak if peak > 0.98 else 1.0)
    rows = []
    for sid, label in separation.ALL_SUBS:
        if sid not in made:
            continue
        y = np.empty((2, n), np.float32)
        for c in range(2):
            js.partRead(sid, c).assign_to(y[c])
        y = audiofmt.shape_for(y, fmt)
        if gain != 1.0:
            y = y * gain
        _lend(js.writePart, sid, y, y.shape[0], fmt["bits"])
        db = 20 * np.log10(float(np.sqrt(np.mean(np.square(y, dtype=np.float64)) + 1e-20)) + 1e-12)
        rows.append({"id": sid, "label": label, "parent": part, "file": f"{part}/{sid}.wav", "color": analysis.STEM_COLORS[part],
                     "peaks": analysis.waveform_peaks(y, 600), "rms_db": round(db, 1)})
        del y
    (d / "stems" / part).mkdir(parents=True, exist_ok=True)
    write_json(d / "stems" / part / "meta.json", {"method": method})
    info = read_json(d / "stems.json")
    info["sub_stems"] = [x for x in info.get("sub_stems", []) if x.get("parent") != part] + rows
    info["vocal_split_method" if part == "vocals" else "sub_method"] = method
    write_json(d / "stems.json", info)


def finish_parts(job_id, part, method, ids, n, peak):
    """Parts that the page made with a model of its own (the AI drum split)."""
    d = server.WORKSPACE / job_id
    _write_parts(d, part, set(json.loads(ids)), float(peak), n, method)


def _split(payload, post, stop):
    d, part = Path(payload["dir"]), payload["part"]
    st = {"progress": 0.02, "stage": "Splitting " + part, "warnings": []}
    post("state", dict(st))
    try:
        src = separation.stem_path(d, part)
        n = _sf_info(str(src)).frames
        fn, method = (separation._drum_block, "band") if part == "drums" else (separation._vocal_block, "approx")
        peak, made = 0.0, set()
        for start, end, a, b in json.loads(dsp_plan(n)):
            y, _ = sf.read(str(src), start=start, stop=end, dtype="float32", always_2d=True)
            y = np.repeat(y, 2, axis=1) if y.shape[1] == 1 else y
            for sid, v in fn(np.ascontiguousarray(y.T)).items():
                v = np.ascontiguousarray(v[:, a - start:b - start], dtype=np.float32)
                peak = max(peak, separation._peak(v))
                _lend(js.partAppend, sid, v)
                made.add(sid)
        _write_parts(d, part, made, peak, n, method)
        st.update(status="done", progress=1.0, stage="Done", method=method)
    except Exception as e:
        import traceback
        traceback.print_exc()
        st.update(status="error", stage="Failed", error=f"{type(e).__name__}: {e}")
    post("end", st)


def _parts_of(d, part):
    try:
        return [x for x in read_json(d / "stems.json").get("sub_stems", []) if x.get("parent") == part]
    except Exception:
        return []


server._sub_info = _parts_of                     # the part files live in the page, their rows in stems.json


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
    {"job": jobrunner.run_job, "split": _split}[kind](payload, post, stop)
    return final


jobrunner.run_in_worker = _in_process


def load(job_id):
    """The decoded mix (2, N) of a job, kept for the run that follows."""
    PRE.clear()
    MEMO.clear()
    path = server._load_job(job_id)["input"]
    y = _load_audio(Path(path))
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


# ---- "Better notes": Basic Pitch as in the desktop app's High mode ---------------------------------------------------------
# onnxruntime-web runs in JavaScript and only answers later, so the analysis is put off: the job runs up to it, the page runs
# the network on the windows that app/bpitch.py asks for, and then app/analysis.py's analyze_job runs with those answers.
BETTER = [False]
DEFER: list = []
_analyze_job = analysis.analyze_job


def _analyze_or_defer(*a, **k):
    if BETTER[0]:
        DEFER.append((a, k))
        return {}
    return _analyze_job(*a, **k)


analysis.analyze_job = _analyze_or_defer
ANSWERS: dict = {}               # hash of a batch of windows -> (note, onset) activations
ASKED: list = []                 # the batches of the stem being worked on


class _Collect:                  # stands in for the onnxruntime session while the windows are being listed
    def run(self, names, feed):
        x = next(iter(feed.values()))
        ASKED.append(np.ascontiguousarray(x, dtype=np.float32))
        return [np.zeros((x.shape[0], 172, 88), np.float32) for _ in names]


class _Replay:
    def run(self, names, feed):
        x = np.ascontiguousarray(next(iter(feed.values())), dtype=np.float32)
        return ANSWERS[hashlib.sha1(x.tobytes()).digest()]


def notes_plan():
    """The stems whose notes Basic Pitch will be asked for (none when the job did not get that far)."""
    if not DEFER:
        return json.dumps([])
    base = DEFER[0][1]["base"]
    return json.dumps([r["id"] for r in base["stems"] if r["id"] != "drums" and not r["quiet"]])


def notes_windows(sid):
    """-> the number of batches of model windows for this stem."""
    stems = DEFER[0][0][1]
    ASKED.clear()
    bpitch._session, bpitch._error = _Collect(), None
    bpitch.predict(analysis._mono22(stems[sid]))
    return len(ASKED)


def notes_batch(i):
    return ASKED[i]                                                  # float32 (batch, samples, 1)


def notes_result(i, note, onset):
    x = ASKED[i]
    shape = (x.shape[0], note.length // x.shape[0] // 88, 88)
    out = []
    for js_array in (note, onset):
        a = np.empty(js_array.length, np.float32)
        js_array.assign_to(a)
        out.append(a.reshape(shape))
    ANSWERS[hashlib.sha1(x.tobytes()).digest()] = out


def notes_finish(job_id):
    a, k = DEFER.pop()
    ASKED.clear()
    k.update(transcriber="auto", deadline=None)                      # what High quality passes
    job = server.JOBS[job_id]
    bpitch._session, bpitch._error = _Replay(), None
    os.environ["STEMLAB_TRANSCRIBER"] = "auto"
    try:
        _analyze_job(*a, **k)
    finally:
        os.environ["STEMLAB_TRANSCRIBER"] = "cqt"
        bpitch.reset()
        ANSWERS.clear()
    job.update(stage="Done", progress=1.0)
    return _finish(job)


def _finish(job):
    server._save(job)
    CACHE.clear()
    SOURCES.clear()
    PRE.clear()
    MEMO.clear()
    DEFER.clear()
    import gc
    gc.collect()
    return json.dumps(server._public(job))


def run(job_id, warnings="[]", better=False):
    BETTER[0] = bool(better)
    DEFER.clear()
    server.JOBS[job_id]["warnings"] = list(server.JOBS[job_id].get("warnings") or []) + json.loads(warnings)
    server._run_job(job_id)
    job = server.JOBS[job_id]
    BETTER[0] = False
    if DEFER and job["status"] == "done":
        return json.dumps({"status": "notes"})
    return _finish(job)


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


def request(method, url, body, upload_name, lossy, job_id="", upload_size=0, alac="null"):
    ZIPPED[0] = False
    REFS.clear()
    u = urllib.parse.urlsplit(url)
    DIRECT[0] = u.path.endswith("/download")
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
                    job = server.JOBS[j["id"]]
                    LOSSY.add(job["input"])
                    job["upload_bytes"] = int(upload_size)    # of the real file: "input" holds the browser's decoded copy
                    if json.loads(alac):                      # Apple Lossless: {"bits", "rate"} from the page
                        job["upload_alac"] = json.loads(alac)
                    server._save(job)
    except fastapi.HTTPException as e:
        return json.dumps({"status": e.status_code, "text": json.dumps({"detail": e.detail})})
    if u.path.endswith("/export-to-folder") and isinstance(res, dict):
        folder = Path(res["folder"])
        if (folder / "report.json").exists():
            js.zipText("report.json", (folder / "report.json").read_text(encoding="utf-8"))
        shutil.rmtree(EXPORTS, ignore_errors=True)
        return json.dumps({"status": 200, "folder": folder.name, "files": res["files"]})
    if isinstance(res, fastapi.FileResponse) and ZIPPED[0]:
        cleanup(str(res.path))
        return json.dumps({"status": 200, "zip": True, "type": res.media_type, "filename": res.filename})
    if isinstance(res, fastapi.FileResponse):
        return json.dumps({"status": 200, "file": str(res.path), "type": res.media_type,
                           "filename": res.filename or os.path.basename(res.path)})
    return json.dumps({"status": 200, "text": json.dumps(res)})
