"""StemLab FastAPI server. One job at a time, background worker thread."""
from __future__ import annotations

import json
import queue
import re
import shutil
import threading
import time
import traceback
import uuid
import tempfile
import zipfile
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from starlette.background import BackgroundTask
from starlette.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles

from .ffsetup import ensure_ffmpeg
ensure_ffmpeg()          # ffmpeg on PATH before audio-separator / pydub are ever imported
from .fsutil import read_json, write_json
from . import als, analysis, eta, media, perf, pitch, scales, separation

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
import os
import subprocess
import sys
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # let unsupported MPS ops run on CPU instead of failing
WORKSPACE = Path(os.environ.get("STEMLAB_WORKSPACE") or (ROOT / "workspace")) / "jobs"
WORKSPACE.mkdir(parents=True, exist_ok=True)

ID_RE = re.compile(r"^[0-9a-f]{12}$")
STEM_IDS = [s for s, _ in separation.STEMS]

app = FastAPI(title="StemLab")


class SelectiveGZip(GZipMiddleware):
    """gzip for JSON / HTML / JS / CSS only: audio, zips and downloads are already compressed (or must stay byte-exact)."""
    SKIP = ("/stems/", "/original", "/zip", "/export", "/midi/", "/als")

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] == "http" and (path == "/" or path.startswith("/static/") or
                                        (path.startswith("/api/") and not any(k in path for k in self.SKIP))):
            return await super().__call__(scope, receive, send)
        await self.app(scope, receive, send)


app.add_middleware(SelectiveGZip, minimum_size=600, compresslevel=5)
JOBS: dict = {}
JOBS_LOCK = threading.Lock()
Q: "queue.Queue[str]" = queue.Queue()


def _job_dir(job_id: str) -> Path:
    if not ID_RE.match(job_id):
        raise HTTPException(404, "Unknown job")
    d = WORKSPACE / job_id
    if not d.is_dir():
        raise HTTPException(404, "Unknown job")
    return d


def _save(job: dict) -> None:
    d = WORKSPACE / job["id"]
    write_json(d / "job.json", {k: v for k, v in job.items() if k != "report"})


def _load_job(job_id: str) -> dict:
    with JOBS_LOCK:
        if job_id in JOBS:
            return JOBS[job_id]
    d = _job_dir(job_id)
    try:
        job = read_json(d / "job.json")
    except Exception:
        raise HTTPException(404, "Unknown job")
    if job.get("status") in ("queued", "running"):   # server restarted mid-job
        job["status"], job["stage"], job["error"] = "error", "Interrupted", "Server restarted during this job."
    return job


# ---- per-job working settings: tempo scale (1/2x, 2x) and grid nudge ----------------------------------
class JobSettings(BaseModel):
    tempo_scale: Optional[float] = None
    grid_nudge_ms: Optional[float] = None
    key: Optional[str] = None            # "C minor" ... or "auto" to go back to the detected key
    scale: Optional[str] = None          # "D# lydian" ... or "auto" to go back to the detected scale


def _read_settings(d: Path) -> dict:
    try:
        raw = read_json(d / "settings.json")
    except Exception:
        raw = {}
    scale = float(raw.get("tempo_scale", 1.0))
    return {"tempo_scale": scale if scale in analysis.TEMPO_SCALES else 1.0,
            "grid_nudge_ms": float(np_clip(raw.get("grid_nudge_ms", 0.0), -500.0, 500.0)),
            "key": raw.get("key") if analysis.parse_key(raw.get("key")) else None,
            "scale": raw.get("scale") if scales.parse_scale(raw.get("scale")) else None}


def np_clip(x, lo, hi):
    return max(lo, min(hi, float(x)))


def _effective_report(rep: dict, settings: dict) -> dict:
    """Report as the UI / exports should see it: working tempo + grid, chords moved with the nudged grid."""
    rep = dict(rep)
    if settings.get("key") and rep.get("key") is not None:           # key chosen by the user: everything key-dependent follows
        auto = rep["key"]
        rep["key"] = analysis.key_from_user(settings["key"], auto)
        scale = set(rep["key"]["scale_pcs"])
        rep["stems"] = [dict(st, in_key={u["note"]: u["pc"] in scale for u in st["used_notes"]}) if st.get("used_notes") else st
                        for st in rep.get("stems", [])]
    auto_sc = rep.get("scale")
    if auto_sc:                                                       # effective scale: user's pick > scale of the user's key > detected
        eff_sc = None
        if settings.get("scale"):
            eff_sc = scales.from_user(settings["scale"], auto_sc)
        elif settings.get("key"):
            eff_sc = scales.from_key(rep["key"], auto_sc)
            if eff_sc:
                eff_sc["from_key"] = True
        if eff_sc:
            rep["scale"] = eff_sc
        if eff_sc or not settings.get("key"):
            pset = set(rep["scale"]["pcs"])
            rep["stems"] = [dict(st, in_key={u["note"]: u["pc"] in pset for u in st["used_notes"]}) if st.get("used_notes") else st
                            for st in rep.get("stems", [])]
    if not rep.get("tempo") or not rep["tempo"].get("grid"):
        return rep
    rep["tempo"] = analysis.effective_tempo(rep["tempo"], settings)
    nudge = settings.get("grid_nudge_ms", 0.0) / 1000.0
    ch = rep.get("chords")
    if ch and nudge:
        ch = dict(ch)
        dur = rep.get("duration") or 0
        segs = []
        for i, sg in enumerate(ch.get("segments", [])):
            sg = dict(sg)
            if i:
                sg["start"] = round(max(0.0, sg["start"] + nudge), 3)
            if i < len(ch["segments"]) - 1:
                sg["end"] = round(max(0.0, sg["end"] + nudge), 3)
            segs.append(sg)
        ch["segments"] = segs
        rep["chords"] = ch
    rep["settings"] = settings
    return rep


PUBLIC_KEYS = ("id", "name", "filename", "status", "progress", "stage", "engine", "engine_used", "quality", "warnings",
               "error", "created", "stems_ready", "duration", "bpm", "key", "camelot", "energy", "device", "drum_parts", "drum_method", "vocal_model")


def _public(job: dict, with_report: bool = True) -> dict:
    out = {k: job.get(k) for k in PUBLIC_KEYS}
    out["warnings"] = out["warnings"] or []
    out["stems_ready"] = bool(out["stems_ready"])
    eta_s = eta_seconds(job) if job.get("status") in ("queued", "running") else None
    out["eta_s"] = None if eta_s is None else round(eta_s, 1)
    out["has_original"] = bool(job.get("input")) and Path(job["input"]).exists()
    if with_report:
        d = WORKSPACE / job["id"]
        sp = d / "stems.json"
        if job.get("stems_ready") and sp.exists():
            out["stems_info"] = read_json(sp)     # waveforms etc., available before analysis
        rp = d / "report.json"
        if rp.exists():
            try:
                rep = read_json(rp)
                for st in rep.get("stems", []):
                    st.pop("peaks", None)                                      # peaks are served via stems_info
                out["report"] = _effective_report(rep, _read_settings(d))
                if out["report"].get("tempo"):
                    out["bpm"] = out["report"]["tempo"].get("bpm", out.get("bpm"))
            except Exception:
                pass                                                           # being rewritten; next poll gets it
    return out


def _set(job: dict, **kw) -> None:
    job.update(kw)
    _save(job)


# ---- time estimate: per stage (app/eta.py), speeds measured on THIS machine (persisted), refined while the job runs ---------
SPEED_FILE = WORKSPACE.parent / "speed.json"
CANCEL: set = set()


ESTIMATE_JOBS = {
    "quick": {"engine": "quick"},
    "standard": {"engine": "demucs", "quality": "standard", "drum_parts": "band"},
    "high": {"engine": "demucs", "quality": "high", "drum_parts": "band"},
    "best": {"engine": "demucs", "quality": "best", "drum_parts": "band"},
    "standard+ai_drums": {"engine": "demucs", "quality": "standard", "drum_parts": "auto"},
}


def _read_speeds() -> dict:
    try:
        return read_json(SPEED_FILE)
    except Exception:
        return {}


def speed_factor(job: dict) -> float:
    """Seconds of work per second of audio for this kind of job (sum of its stage speeds)."""
    dev = separation.pick_device()
    sp = _read_speeds()
    return sum(eta.stage_speed(s, dev, sp, job) for s in eta.plan(job))


def record_stage_speeds(job: dict, stage_secs: dict) -> None:
    """Persist measured per-stage speeds (moving average, newest run counts half)."""
    dur = job.get("duration") or 0
    if dur < 5 or job.get("engine_used") != job.get("engine"):
        return
    dev = job.get("device") or separation.pick_device()
    sp = _read_speeds()
    for st, secs in stage_secs.items():
        if st not in eta.DEFAULT_CPU or secs <= 0:
            continue
        if st == "drumsep" and job.get("drum_method") != "model":
            continue                                   # fell back to the band split: that is not DrumSep's speed
        if st == "roformer" and not job.get("vocal_model"):
            continue
        f = secs / dur
        if st == "demucs" and job.get("quality") == "high":
            f /= 2.0
        k = eta.speed_key(st, dev)
        sp[k] = round(0.5 * sp[k] + 0.5 * f if k in sp else f, 4)
    try:
        write_json(SPEED_FILE, sp)
    except Exception:
        pass


def estimate_total(job: dict) -> Optional[float]:
    """Expected total processing seconds of a job (prediction from stage speeds; while running: time so far + remaining)."""
    if not job.get("duration"):
        return None
    dev = separation.pick_device()
    if job.get("status") == "running" and job.get("started"):
        rem = eta.remaining(job, dev, _read_speeds())
        return None if rem is None else (time.time() - job["started"]) + rem
    return eta.total(job, dev, _read_speeds())


def eta_seconds(job: dict) -> Optional[float]:
    """Estimated seconds until this job is finished (queued jobs include the work queued ahead of them)."""
    if job.get("status") == "running":
        if not job.get("duration"):
            return None
        return eta.remaining(job, separation.pick_device(), _read_speeds())
    if job.get("status") != "queued":
        return None
    ahead = 0.0
    with JOBS_LOCK:
        others = [j for j in JOBS.values() if j["id"] != job["id"] and j.get("status") in ("queued", "running") and j.get("created", 0) < job.get("created", 0)]
    for o in others:
        e = eta_seconds(o)
        if e is None:
            return None
        ahead += e
    own = estimate_total(job)
    return None if own is None else ahead + own


def _audio_duration(path: Path) -> Optional[float]:
    try:
        import soundfile as sf
        return float(sf.info(str(path)).duration)
    except Exception:
        pass
    try:
        import librosa
        return float(librosa.get_duration(path=str(path)))
    except Exception:
        return None


def _preview_path(d: Path, sid: str) -> Path:
    if sid in SUB_IDS:
        return d / "previews" / f"{separation.SUB_PARENT[sid]}_{sid}.mp3"
    return d / "previews" / (Path(separation.STEM_FILES[sid]).stem + ".mp3")


def make_previews(d: Path, ids: Optional[List[str]] = None) -> None:
    """Compressed playback copies of the stems (previews/NN_id.mp3). Failures are not fatal: the player falls back to the WAV."""
    out = d / "previews"

    def one(sid: str):
        src = _stem_path(d, sid)
        dst = _preview_path(d, sid)
        out.mkdir(exist_ok=True)
        if src.exists() and not dst.exists():
            try:
                media.encode_preview(src, dst)
            except Exception:
                traceback.print_exc()
    perf.pmap(one, list(ids or STEM_IDS))


def _worker() -> None:
    while True:
        job_id = Q.get()
        job = JOBS[job_id]
        d = WORKSPACE / job_id
        if job["status"] == "cancelled":                  # cancelled while it was waiting in the queue
            Q.task_done()
            continue

        def progress(p: float, stage: str) -> None:
            if job_id in CANCEL:                           # cooperative cancel: checked at every chunk / stage update
                raise separation.Cancelled()
            job["progress"] = round(max(0.0, min(1.0, p)), 3)
            job["stage"] = stage
            eta.track(job, stage)

        def warn(msg: str) -> None:
            job["warnings"].append(msg)

        try:
            job["status"], job["started"] = "running", time.time()
            job["stage_secs"], job["cur_stage"], job["cur_t0"] = {}, "load", job["started"]
            _save(job)
            # separation owns 0..0.7 of the bar, analysis 0.7..1
            levels, used, mix = separation.separate(
                Path(job["input"]), d / "stems", job["engine"],
                lambda p, s: progress(0.7 * p, s), warn, job.get("quality", "standard"), job.get("drum_parts", "auto"))
            job["engine_used"] = used
            job["drum_method"] = separation.LAST_INFO.get("drum_method")
            job["vocal_model"] = separation.LAST_INFO.get("vocal_model")
            job["device"] = separation.LAST_DEVICE if used == "demucs" else "cpu"
            stems = analysis.load_stems(d / "stems")
            sub_levels = {k: v for k, v in levels.items() if k.startswith("sub_")}
            info = analysis.base_stem_reports(stems, levels, sub_levels, d / "stems")
            info["sub_method"] = job["drum_method"]
            write_json(d / "stems.json", info)
            job["stage"] = "Making preview audio"
            eta.track(job, job["stage"])
            make_previews(d)                                     # small MP3s for the browser player (parallel ffmpeg)
            _set(job, stems_ready=True)                         # stems are playable/downloadable from here on
            progress(0.7, "Stems ready - analyzing")

            def on_info(kv: dict) -> None:
                job.update(kv)
                _save(job)

            analysis.analyze_job(mix, stems, levels, d, lambda p, s: progress(0.7 + 0.3 * p, s),
                                 used, job["warnings"], job["name"], on_info, base=info)
            job["status"], job["stage"], job["progress"] = "done", "Done", 1.0
            record_stage_speeds(job, eta.finish(job))
        except separation.Cancelled:
            job["status"], job["stage"], job["error"], job["stems_ready"] = "cancelled", "Cancelled", None, False
            shutil.rmtree(d / "stems", ignore_errors=True)
            for f in ("stems.json", "report.json"):
                (d / f).unlink(missing_ok=True)
        except Exception as e:
            traceback.print_exc()
            job["status"], job["stage"], job["error"] = "error", "Failed", f"{type(e).__name__}: {e}"
        finally:
            CANCEL.discard(job_id)
            _save(job)
            Q.task_done()


threading.Thread(target=_worker, daemon=True, name="stemlab-worker").start()


@app.get("/api/engines")
def engines():
    plat = "mac" if sys.platform == "darwin" else "win" if os.name == "nt" else "other"
    from . import neural, bpitch
    return {"demucs": separation.demucs_available(), "quick": True, **separation.device_info(),
            "neural": neural.status(), "basic_pitch": bpitch.available(),
            "platform": plat, "export_dir": str(export_root())}


@app.post("/api/jobs")
async def create_job(files: List[UploadFile] = File(default=[]), file: Optional[UploadFile] = File(default=None),
                     engine: str = Form("demucs"), quality: str = Form("standard"),
                     drum_parts: str = Form("band")):
    """One or more audio files (field `files`, or a single `file`): one queued job per file."""
    if engine not in ("demucs", "quick"):
        raise HTTPException(400, "engine must be 'demucs' or 'quick'")
    if quality not in separation.QUALITY:
        raise HTTPException(400, "quality must be 'standard', 'high' or 'best'")
    if drum_parts not in ("auto", "model", "band"):
        raise HTTPException(400, "drum_parts must be 'auto', 'model' or 'band'")
    uploads = list(files) + ([file] if file is not None else [])
    if not uploads:
        raise HTTPException(400, "No file uploaded")
    for u in uploads:
        ext = Path(u.filename or "").suffix.lower()
        if ext not in media.AUDIO_EXTS:
            raise HTTPException(400, f"Unsupported file type '{ext}' ({u.filename}). Use: " + ", ".join(sorted(media.AUDIO_EXTS)))
    jobs = []
    for u in uploads:
        job_id = uuid.uuid4().hex[:12]
        d = WORKSPACE / job_id
        d.mkdir(parents=True)
        suffix = Path(u.filename).suffix.lower()
        inp = d / f"input{suffix}"
        with open(inp, "wb") as f:
            while chunk := await u.read(1 << 20):
                f.write(chunk)
        job = {"id": job_id, "name": Path(u.filename).stem, "filename": Path(u.filename).name, "status": "queued",
               "progress": 0.0, "stage": "Queued", "engine": engine, "quality": quality, "drum_parts": drum_parts, "engine_used": None,
               "warnings": [], "error": None, "created": time.time(), "input": str(inp), "stems_ready": False,
               "duration": _audio_duration(inp)}
        with JOBS_LOCK:
            JOBS[job_id] = job
        _save(job)
        Q.put(job_id)
        jobs.append(_public(job, with_report=False))
    return {"jobs": jobs}


@app.get("/api/jobs")
def list_jobs():
    items = []
    for d in WORKSPACE.iterdir():
        if d.is_dir() and ID_RE.match(d.name):
            try:
                items.append(_public(_load_job(d.name), with_report=False))
            except HTTPException:
                continue
    items.sort(key=lambda j: j.get("created") or 0, reverse=True)
    return items[:30]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    _job_dir(job_id)
    return _public(_load_job(job_id))


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    """Stop a queued or running job cleanly. A running job stops at its next chunk / stage; the queue carries on."""
    _job_dir(job_id)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None or job.get("status") not in ("queued", "running"):
        raise HTTPException(409, "Job is not running")
    if job["status"] == "queued":
        _set(job, status="cancelled", stage="Cancelled")
    else:
        CANCEL.add(job_id)
        job["stage"] = "Cancelling…"
    return {"ok": True, "status": job["status"]}


@app.get("/api/jobs/{job_id}/original.wav")
def get_original(job_id: str):
    """The uploaded track itself (wav as is, anything else converted once to wav), playable before separation finishes."""
    d = _job_dir(job_id)
    job = _load_job(job_id)
    src = Path(job.get("input") or "")
    if not src.exists():
        raise HTTPException(404, "Original not available")
    if src.suffix.lower() == ".wav":
        return FileResponse(src, media_type="audio/wav")
    cache = d / "cache"
    cache.mkdir(exist_ok=True)
    out = cache / "original.wav"
    if not out.exists():
        tmp = cache / "original.tmp.wav"
        r = subprocess.run([media.ffmpeg_exe(), "-v", "error", "-y", "-i", str(src), "-vn", "-ac", "2", "-ar", "44100",
                            "-c:a", "pcm_s16le", str(tmp)], capture_output=True, text=True)
        if r.returncode != 0 or not tmp.exists():
            raise HTTPException(500, "Could not decode the original: " + r.stderr.strip()[-200:])
        tmp.replace(out)
    return FileResponse(out, media_type="audio/wav")


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    d = _job_dir(job_id)
    job = _load_job(job_id)
    if job.get("status") in ("queued", "running"):
        raise HTTPException(409, "Job is running")
    with JOBS_LOCK:
        JOBS.pop(job_id, None)
    shutil.rmtree(d, ignore_errors=True)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/settings")
def set_settings(job_id: str, req: JobSettings):
    """Working tempo (1/2x, 1x, 2x of the detected tempo) and grid nudge (ms, 1 ms steps). Saved per job. Grid, click,
    chord strip, MIDI tempo, export names and the export start offset all follow."""
    d = _job_dir(job_id)
    cur = _read_settings(d)
    if req.tempo_scale is not None:
        if req.tempo_scale not in analysis.TEMPO_SCALES:
            raise HTTPException(400, "tempo_scale must be 0.5, 1 or 2")
        cur["tempo_scale"] = req.tempo_scale
    if req.grid_nudge_ms is not None:
        if not -500 <= req.grid_nudge_ms <= 500:
            raise HTTPException(400, "grid_nudge_ms must be between -500 and 500")
        cur["grid_nudge_ms"] = float(round(req.grid_nudge_ms))
    if req.key is not None:
        if req.key == "auto":
            cur["key"] = None
        elif analysis.parse_key(req.key):
            cur["key"] = req.key
        else:
            raise HTTPException(400, "key must be 'auto' or like 'C minor' / 'D# major'")
    if req.scale is not None:
        if req.scale == "auto":
            cur["scale"] = None
        elif scales.parse_scale(req.scale):
            cur["scale"] = req.scale
        else:
            raise HTTPException(400, "scale must be 'auto' or like 'D# lydian' / 'A natural minor' / 'E minor pentatonic'")
    write_json(d / "settings.json", cur)
    out = {"settings": cur}
    rp = d / "report.json"
    if rp.exists():
        rep = _effective_report(read_json(rp), cur)
        out["tempo"], out["chords"] = rep.get("tempo"), rep.get("chords")
        out["key"] = rep.get("key")
        out["scale"] = rep.get("scale")
        out["in_key"] = {st["id"]: st.get("in_key", {}) for st in rep.get("stems", [])}
        if rep.get("tempo") or rep.get("key"):
            job = _load_job(job_id)
            if rep.get("tempo"):
                job["bpm"] = rep["tempo"]["bpm"]
            if rep.get("key"):
                job["key"], job["camelot"] = rep["key"].get("name"), rep["key"].get("camelot")
            with JOBS_LOCK:
                if job_id in JOBS:
                    JOBS[job_id].update({k: job[k] for k in ("bpm", "key", "camelot") if k in job})
            _save(job)
    return out


SUB_IDS = [sid for sid, _ in separation.ALL_SUBS]      # drum parts + lead / backing vocals (nested rows)


def _default_export_ids(d: Path) -> List[str]:
    """All stems except the ones flagged empty in this track (nothing useful to drop into a DAW)."""
    empty = set()
    info = {}
    try:
        info = read_json(d / "stems.json")
        empty = {st["id"] for st in info.get("stems", []) if st.get("empty")}
    except Exception:
        pass
    present = set(st["id"] for st in info.get("stems", [])) if info else set(STEM_IDS)
    return [x for x in STEM_IDS if x not in empty and x in present]


def _stem_id(name: str, allow_sub: bool = False) -> str:
    sid = re.sub(r"\.(wav|mp3|mid)$", "", name)
    sid = re.sub(r"^\d\d_", "", sid)
    if sid not in STEM_IDS and not (allow_sub and sid in SUB_IDS):
        raise HTTPException(404, "Unknown stem")
    return sid


def _stem_path(d: Path, sid: str) -> Path:
    return d / "stems" / (f"{separation.SUB_PARENT[sid]}/{sid}.wav" if sid in SUB_IDS else separation.STEM_FILES[sid])


def _index_map(d: Path) -> dict:
    """Stem id -> the number shown in the app (dynamic: stems that are really in the track first). Falls back to the fixed order."""
    try:
        return {st["id"]: st["index"] for st in read_json(d / "stems.json").get("stems", [])}
    except Exception:
        return {sid: i + 1 for i, sid in enumerate(STEM_IDS)}


def _label(d: Path, sid: str, idx: dict) -> str:
    """File label of a stem or part in exports: `04_pad`, `01_drums_kick`."""
    if sid in STEM_IDS:
        return f"{idx.get(sid, STEM_IDS.index(sid) + 1):02d}_{sid}"
    par = separation.SUB_PARENT[sid]
    return f"{idx.get(par, 1):02d}_{par}_{sid}"


def _nice_name(sid: str, idx: dict) -> tuple:
    """(number, human label) of a stem or part for names like `04 Pad - track - 120bpm - Am.wav`."""
    labels = dict(separation.STEMS)
    if sid in STEM_IDS:
        return idx.get(sid, STEM_IDS.index(sid) + 1), labels[sid]
    par = separation.SUB_PARENT[sid]
    sl = dict(separation.ALL_SUBS)[sid].split(" / ")[0].split(" (")[0]
    return idx.get(par, 1), f"{labels[par]} {sl}"


@app.get("/api/jobs/{job_id}/stems/{name}")
def get_stem(job_id: str, name: str):
    d = _job_dir(job_id)
    if name.endswith(".preview.mp3"):
        sid = _stem_id(name[:-len(".preview.mp3")], allow_sub=True)
        mp = _preview_path(d, sid)
        if not mp.exists():
            if not _stem_path(d, sid).exists():
                raise HTTPException(404, "Stem not ready")
            make_previews(d, [sid])                           # parts and jobs split before this version: made on first request, then cached
        if not mp.exists():
            raise HTTPException(404, "No preview")
        return FileResponse(mp, media_type="audio/mpeg", headers={"Cache-Control": "private, max-age=31536000, immutable"})
    sid = _stem_id(name, allow_sub=True)
    p = _stem_path(d, sid)
    if not p.exists():
        raise HTTPException(404, "Stem not ready")
    track = _load_job(job_id).get("name", "track")
    if name.endswith(".mp3"):
        cache = d / "cache"
        cache.mkdir(exist_ok=True)
        mp = cache / (p.stem + ".mp3")
        if not mp.exists():
            tmp = mp.with_suffix(".tmp.mp3")
            media.encode_mp3(p, tmp)
            tmp.replace(mp)
        return FileResponse(mp, media_type="audio/mpeg", filename=f"{track}_{sid}.mp3")
    return FileResponse(p, media_type="audio/wav", filename=f"{track}_{sid}.wav")


# ---- Vocals "Split" (lead / backing): on demand, own progress + cancel, cached on disk ----------------------------
SPLITS: dict = {}                 # job_id -> {"status": running|done|error|cancelled, "progress", "stage", "method", "error", "warnings"}
SPLIT_LOCK = threading.Lock()


def _vocal_sub_info(d: Path) -> list:
    return [x for x in analysis.sub_stem_entries(d / "stems") if x["parent"] == "vocals"]


def _split_state(job_id: str, d: Path) -> dict:
    st = SPLITS.get(job_id)
    if st and st["status"] == "running":
        return dict(st)
    meta = d / "stems" / "vocals" / "meta.json"
    if (d / "stems" / "vocals" / "lead.wav").exists() and (d / "stems" / "vocals" / "backing.wav").exists():
        try:
            method = read_json(meta).get("method")
        except Exception:
            method = "approx"
        return {"status": "done", "progress": 1.0, "stage": "Done", "method": method, "parts": _vocal_sub_info(d),
                "warnings": (st or {}).get("warnings", [])}
    return dict(st) if st else {"status": "idle"}


def _run_vocal_split(job_id: str, d: Path) -> None:
    st = SPLITS[job_id]
    cancel_key = "split:" + job_id

    def progress(p: float, stage: str) -> None:
        if cancel_key in CANCEL:
            raise separation.Cancelled()
        st["progress"], st["stage"] = round(max(0.0, min(1.0, p)), 3), stage

    try:
        import soundfile as sf
        y, _ = sf.read(str(d / "stems" / separation.STEM_FILES["vocals"]), dtype="float32", always_2d=True)
        parts, method = separation.vocal_parts(y.T, progress, lambda m: st["warnings"].append(m))
        vd = d / "stems" / "vocals"
        levels = separation.write_substems(parts, vd)
        write_json(vd / "meta.json", {"method": method})
        info = read_json(d / "stems.json")
        info["sub_stems"] = [x for x in info.get("sub_stems", []) if x.get("parent") != "vocals"] + _vocal_sub_info(d)
        info["vocal_split_method"] = method
        write_json(d / "stems.json", info)
        (d / "all_stems.zip").unlink(missing_ok=True)
        st.update(status="done", progress=1.0, stage="Done", method=method, parts=_vocal_sub_info(d))
    except separation.Cancelled:
        shutil.rmtree(d / "stems" / "vocals", ignore_errors=True)
        st.update(status="cancelled", stage="Cancelled")
    except Exception as e:
        traceback.print_exc()
        st.update(status="error", stage="Failed", error=f"{type(e).__name__}: {e}")
    finally:
        CANCEL.discard(cancel_key)


@app.post("/api/jobs/{job_id}/split/vocals")
def split_vocals(job_id: str):
    d = _job_dir(job_id)
    if not _load_job(job_id).get("stems_ready"):
        raise HTTPException(409, "Stems are not ready yet")
    with SPLIT_LOCK:
        cur = _split_state(job_id, d)
        if cur["status"] in ("running", "done"):
            return cur
        SPLITS[job_id] = {"status": "running", "progress": 0.0, "stage": "Starting", "method": None, "warnings": []}
        threading.Thread(target=_run_vocal_split, args=(job_id, d), daemon=True, name="stemlab-vsplit").start()
    return dict(SPLITS[job_id])


@app.get("/api/jobs/{job_id}/split/vocals")
def split_vocals_status(job_id: str):
    return _split_state(job_id, _job_dir(job_id))


@app.post("/api/jobs/{job_id}/split/vocals/cancel")
def split_vocals_cancel(job_id: str):
    _job_dir(job_id)
    st = SPLITS.get(job_id)
    if not st or st["status"] != "running":
        raise HTTPException(409, "No split is running")
    CANCEL.add("split:" + job_id)
    st["stage"] = "Cancelling…"
    return {"ok": True}


@app.get("/api/jobs/{job_id}/midi/{name}")
def get_midi(job_id: str, name: str):
    sid = re.sub(r"\.mid$", "", name)
    sid = _stem_id(name) if sid != "chord_progression" else "chord_progression"
    p = _job_dir(job_id) / "midi" / f"{sid}.mid"
    if not p.exists():
        raise HTTPException(404, "No MIDI for this stem")
    return FileResponse(p, media_type="audio/midi", filename=f"{_load_job(job_id).get('name', 'track')}_{sid}.mid")


def _transpose_midi(src: Path, n: int, dst: Path) -> None:
    import mido
    m = mido.MidiFile(str(src))
    for tr in m.tracks:
        for msg in tr:
            if msg.type in ("note_on", "note_off"):
                msg.note = max(0, min(127, msg.note + n))
    m.save(str(dst))


def _transpose_report(rep: dict, n: int) -> dict:
    """Key, chords and progression move with the export; per-stem note lists stay at the original pitch (flagged)."""
    names = analysis.NOTE_NAMES
    rep = json.loads(json.dumps(rep))
    rep.pop("export_note", None)
    for st in rep.get("stems", []):
        st.pop("peaks", None)
    key = rep.get("key") or {}
    if key.get("tonic"):
        pc = (names.index(key["tonic"]) + n) % 12
        minor = key["mode"] == "minor"
        def sh_key(nm):
            t, m = nm.split()
            return f"{names[(names.index(t) + n) % 12]} {m}"
        old = dict(key)
        key.update(analysis.key_info(pc, minor))
        for fld in ("runner_up", "auto_name"):
            if old.get(fld):
                key[fld] = sh_key(old[fld])
        key["candidates"] = [dict(c, name=sh_key(c["name"]), tonic=names[(names.index(c["tonic"]) + n) % 12],
                                  pc=(c["pc"] + n) % 12) for c in old.get("candidates", [])]
    if rep.get("scale"):
        rep["scale"] = scales.shift(rep["scale"], n)
    ch = rep.get("chords") or {}
    def shift(name: str) -> str:
        if name == "N":
            return name
        root = name[:2] if len(name) > 1 and name[1] == "#" else name[:1]
        return names[(names.index(root) + n) % 12] + name[len(root):]
    for sg in ch.get("segments", []):
        sg["chord"] = shift(sg["chord"]); sg["pcs"] = [(p + n) % 12 for p in sg["pcs"]]
    if ch:
        ch["loop"] = [shift(c) for c in ch.get("loop", [])]
        ch["progression"] = " \u2013 ".join(ch["loop"])
    rep["export_note"] = (f"Transposed {n:+d} semitones: stems (except drums), MIDI, key and chords are shifted; "
                          "per-stem note lists and note events in this report are at the ORIGINAL pitch.")
    rep["export_transpose"] = n
    return rep


def np_profile(pc: int, minor: bool):
    import numpy as np
    return np.roll(analysis.MINOR_PROFILE if minor else analysis.MAJOR_PROFILE, pc)


def _shift_start(y, sr: int, offset_s: float):
    """Make `offset_s` the new time zero: trim that much from the start (positive) or pad silence (negative)."""
    import numpy as np
    n = int(round(offset_s * sr))
    if n > 0:
        return y[n:]
    if n < 0:
        return np.concatenate([np.zeros((-n, y.shape[1]), dtype=y.dtype), y], axis=0)
    return y


QUANT_MODES = ("off", "1/16", "1/8")


def _export_ctx(d: Path, transpose: int, start_downbeat: bool, quantize: str, quant_strength: int) -> dict:
    """Everything the exporters share: working tempo/grid (with the job's tempo scale + nudge), the start offset that
    puts bar 1 beat 1 at sample 0 (stems + MIDI identically), and quantize options."""
    if quantize not in QUANT_MODES:
        raise HTTPException(400, "quantize must be off, 1/16 or 1/8")
    if not 0 <= quant_strength <= 100:
        raise HTTPException(400, "quant_strength must be between 0 and 100")
    rep = None
    if (d / "report.json").exists():
        try:
            rep = read_json(d / "report.json")
        except Exception:
            rep = None
    settings = _read_settings(d)
    eff = _effective_report(rep, settings) if rep else None
    tempo = (eff or {}).get("tempo") or {}
    grid = tempo.get("grid")
    offset = float(grid["first_downbeat_s"]) if (start_downbeat and grid) else 0.0
    return {"rep": eff, "tempo": tempo, "grid": grid, "bpm": tempo.get("bpm_exact") or tempo.get("bpm"),
            "offset": offset, "nudge": settings["grid_nudge_ms"] / 1000.0,
            "quant": quantize, "strength": quant_strength / 100.0, "settings": settings}


def _export_stem_file(d: Path, sid: str, fmt: str, n: int, work: Path, offset_s: float = 0.0) -> Path:
    """Source wav for a stem, transposed if requested (drums and drum parts are never pitch-shifted; stereo-coherent
    shift, level matched), moved so the first downbeat is at 0 if requested, encoded to mp3 if requested."""
    src = _stem_path(d, sid)
    if not src.exists():
        raise HTTPException(404, f"Stem {sid} not ready")
    wav = src
    shift = bool(n and sid != "drums" and separation.SUB_PARENT.get(sid) != "drums")
    if shift or offset_s:
        import soundfile as sf
        y, sr = sf.read(str(src), dtype="float32", always_2d=True)
        if shift:
            y = pitch.pitch_shift_stereo(y, sr, n)
        if offset_s:
            y = _shift_start(y, sr, offset_s)
        wav = work / f"{sid}_t.wav"
        sf.write(str(wav), y, sr, subtype="PCM_24")
    if fmt == "mp3":
        out = work / f"{sid}.mp3"
        media.encode_mp3(wav, out)
        return out
    return wav


def _export_midi(f: Path, ctx: dict, transpose: int, work: Path) -> Path:
    """MIDI file for export: working tempo, bar 1 at tick 0, optional transpose / quantize."""
    dst = work / f"m_{f.name}"
    if not ctx["bpm"]:
        if transpose:
            _transpose_midi(f, transpose, dst)
            return dst
        return f
    chords = f.stem == "chord_progression"
    analysis.rewrite_midi(f, dst, float(ctx["bpm"]), offset_s=ctx["offset"], shift_notes=transpose, nudge_s=ctx["nudge"] if chords else 0.0,
                          quant=ctx["quant"], strength=ctx["strength"], grid=ctx["grid"], quantize=not chords)
    return dst


def _export_report(ctx: dict, transpose: int) -> dict:
    rep = json.loads(json.dumps(ctx["rep"]))
    for st in rep.get("stems", []):
        st.pop("peaks", None)
    if transpose:
        rep = _transpose_report(rep, transpose)
    rep["export_alignment"] = {"start_on_first_downbeat": bool(ctx["offset"]), "start_offset_s": round(ctx["offset"], 4),
                               "working_bpm": ctx["bpm"], "quantize": ctx["quant"], "quantize_strength": ctx["strength"],
                               "note": "All stems and MIDI were shifted by start_offset_s (positive = trimmed, negative = padded "
                                       "with silence) so bar 1 beat 1 is at 0:00." if ctx["offset"] else
                                       "Stems and MIDI keep the original timeline (no start offset)."}
    return rep


@app.get("/api/jobs/{job_id}/export")
def export(job_id: str, stems: str = "", fmt: str = "wav", midi: int = 1, report: int = 1, transpose: int = 0,
           start_downbeat: int = 0, quantize: str = "off", quant_strength: int = 100):
    d = _job_dir(job_id)
    job = _load_job(job_id)
    if not job.get("stems_ready"):
        raise HTTPException(409, "Stems are not ready yet")
    if fmt not in ("wav", "mp3"):
        raise HTTPException(400, "fmt must be wav or mp3")
    if not -12 <= transpose <= 12:
        raise HTTPException(400, "transpose must be between -12 and 12 semitones")
    ids = [x for x in stems.split(",") if x] or _default_export_ids(d)
    for x in ids:
        if x not in STEM_IDS and x not in SUB_IDS:
            raise HTTPException(400, f"Unknown stem '{x}'")
    ctx = _export_ctx(d, transpose, bool(start_downbeat), quantize, quant_strength)
    work = Path(tempfile.mkdtemp(prefix="stemlab_export_"))
    try:
        track = job.get("name", "track")
        idx = _index_map(d)
        zpath = work / "export.zip"
        sfx = f"_{transpose:+d}st" if transpose else ""
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as zf:
            for sid in ids:
                f = _export_stem_file(d, sid, fmt, transpose, work, ctx["offset"])
                label = _label(d, sid, idx)
                zf.write(f, f"stems/{label}{sfx}.{fmt}")
            if midi:
                for f in sorted((d / "midi").glob("*.mid")):
                    if f.stem != "chord_progression" and f.stem not in ids:
                        continue
                    zf.write(_export_midi(f, ctx, transpose, work), f"midi/{f.stem}{sfx}.mid")
            if report and ctx["rep"] is not None:
                zf.writestr("report.json", json.dumps(_export_report(ctx, transpose), indent=1))
    except HTTPException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    except Exception as e:
        shutil.rmtree(work, ignore_errors=True)
        raise HTTPException(500, f"Export failed: {e}")
    return FileResponse(zpath, media_type="application/zip", filename=f"{track}_stemlab_export{sfx}.zip",
                        background=BackgroundTask(shutil.rmtree, work, True))


@app.get("/api/jobs/{job_id}/export-als")
def export_als(job_id: str, stems: str = "", midi: int = 1, transpose: int = 0, start_downbeat: int = 1,
               quantize: str = "off", quant_strength: int = 100):
    """EXPERIMENTAL: a zip with an Ableton project folder: `<track> Project/<track>.als` + Samples/Imported/*.wav. Not tested in Live."""
    d = _job_dir(job_id)
    job = _load_job(job_id)
    if not job.get("stems_ready"):
        raise HTTPException(409, "Stems are not ready yet")
    if not -12 <= transpose <= 12:
        raise HTTPException(400, "transpose must be between -12 and 12 semitones")
    ids = [x for x in stems.split(",") if x] or _default_export_ids(d)
    for x in ids:
        if x not in STEM_IDS and x not in SUB_IDS:
            raise HTTPException(400, f"Unknown stem '{x}'")
    ctx = _export_ctx(d, transpose, bool(start_downbeat), quantize, quant_strength)
    if not ctx["bpm"]:
        raise HTTPException(409, "The tempo is not analysed yet - wait for the analysis to finish")
    bpm = float(ctx["bpm"])
    track = job.get("name", "track")
    proj = f"{_safe_name(track)} Project"
    labels = dict(separation.STEMS)
    idx = _index_map(d)
    work = Path(tempfile.mkdtemp(prefix="stemlab_als_"))
    try:
        import soundfile as sf
        audio, midi_tracks, files, longest = [], [], [], 0.0
        for sid in ids:
            f = _export_stem_file(d, sid, "wav", transpose, work, ctx["offset"])
            n_, l_ = _nice_name(sid, idx)
            nm = f"{n_:02d} {l_}"
            rel = f"Samples/Imported/{_safe_name(nm)}.wav"
            info = sf.info(str(f))
            longest = max(longest, info.duration)
            audio.append({"name": nm, "path": rel, "size": f.stat().st_size, "sr": info.samplerate, "frames": info.frames})
            files.append((f, f"{proj}/{rel}"))
        if midi:
            for f in sorted((d / "midi").glob("*.mid")):
                if f.stem != "chord_progression" and f.stem not in ids:
                    continue
                notes = als.midi_notes(_export_midi(f, ctx, transpose, work))
                if notes:
                    nm = "Chord progression MIDI" if f.stem == "chord_progression" else f"{labels[f.stem]} MIDI"
                    midi_tracks.append({"name": nm, "notes": notes})
        xml = als.build_als_xml(bpm, audio, midi_tracks, longest * bpm / 60.0)
        alsf = work / "project.als"
        als.write_als(alsf, xml)
        zpath = work / "als.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as zf:
            zf.write(alsf, f"{proj}/{_safe_name(track)}.als")
            for f, arc in files:
                zf.write(f, arc)
            zf.writestr(f"{proj}/README.txt", "Experimental StemLab project file - not tested in Ableton Live.\n"
                        "Open the .als in Live. If Live reports a problem, ignore the .als and drag the WAV files from "
                        "Samples/Imported into a new set at bar 1 and set the tempo to %.2f BPM.\n" % bpm)
    except HTTPException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    except Exception as e:
        shutil.rmtree(work, ignore_errors=True)
        raise HTTPException(500, f"Ableton project export failed: {e}")
    return FileResponse(zpath, media_type="application/zip", filename=f"{_safe_name(track)}_ableton_project_EXPERIMENTAL.zip",
                        background=BackgroundTask(shutil.rmtree, work, True))


# ---- Ableton workflow: open the stems folder / export straight into ~/Music/StemLab -----------------
def _open_folder(path: Path) -> None:
    """Show a folder in Finder / Explorer / the Linux file manager. Module-level so tests can replace it."""
    if sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    elif os.name == "nt":
        os.startfile(str(path))          # type: ignore[attr-defined]
    else:
        subprocess.Popen(["xdg-open", str(path)])


def export_root() -> Path:
    return Path(os.environ.get("STEMLAB_EXPORT_DIR") or (Path.home() / "Music" / "StemLab"))


def _safe_name(s: str) -> str:
    s = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", s).strip(" .")
    return s[:120] or "track"


def _short_key(key: dict, n: int = 0, scale: Optional[dict] = None) -> str:
    if scale and scale.get("scale") and (scale.get("user_set") or scale.get("confidence") != "Not sure"):
        return scales.short_tag(scale, n)                        # modes: "D#Lydian" (Ableton shows the key by its notes)
    if not key or not key.get("tonic"):
        return ""
    pc = (analysis.NOTE_NAMES.index(key["tonic"]) + n) % 12
    return analysis.NOTE_NAMES[pc] + ("m" if key.get("mode") == "minor" else "")


def export_filename(index: int, label: str, track: str, bpm, key: str, ext: str) -> str:
    """`01 Drums - <track> - 120bpm - Am.wav` (bpm / key parts are left out when unknown)."""
    parts = [f"{index:02d} {label}", _safe_name(track)]
    if bpm:
        parts.append(f"{round(float(bpm))}bpm")
    if key:
        parts.append(key)
    return _safe_name(" - ".join(parts)) + "." + ext


@app.post("/api/jobs/{job_id}/reveal")
def reveal(job_id: str):
    d = _job_dir(job_id)
    folder = d / "stems"
    if not folder.is_dir():
        raise HTTPException(409, "Stems are not ready yet")
    try:
        _open_folder(folder)
    except Exception as e:
        raise HTTPException(500, f"Could not open the folder: {e}")
    return {"ok": True, "folder": str(folder)}


@app.post("/api/jobs/{job_id}/reveal-export")
def reveal_export(job_id: str):
    _job_dir(job_id)
    dest = export_root() / _safe_name(_load_job(job_id).get("name", "track"))
    if not dest.is_dir():
        raise HTTPException(404, "Nothing exported for this job yet")
    try:
        _open_folder(dest)
    except Exception as e:
        raise HTTPException(500, f"Could not open the folder: {e}")
    return {"ok": True, "folder": str(dest)}


class FolderExport(BaseModel):
    stems: List[str] = []
    fmt: str = "wav"
    midi: bool = True
    report: bool = True
    transpose: int = 0
    reveal: bool = True
    start_downbeat: bool = False
    quantize: str = "off"
    quant_strength: int = 100


@app.post("/api/jobs/{job_id}/export-to-folder")
def export_to_folder(job_id: str, req: FolderExport):
    d = _job_dir(job_id)
    job = _load_job(job_id)
    if not job.get("stems_ready"):
        raise HTTPException(409, "Stems are not ready yet")
    if req.fmt not in ("wav", "mp3"):
        raise HTTPException(400, "fmt must be wav or mp3")
    if not -12 <= req.transpose <= 12:
        raise HTTPException(400, "transpose must be between -12 and 12 semitones")
    ids = req.stems or _default_export_ids(d)
    for x in ids:
        if x not in STEM_IDS and x not in SUB_IDS:
            raise HTTPException(400, f"Unknown stem '{x}'")
    track = job.get("name", "track")
    ctx = _export_ctx(d, req.transpose, req.start_downbeat, req.quantize, req.quant_strength)
    rep = ctx["rep"]
    bpm = (rep or {}).get("tempo", {}).get("bpm") if rep else None
    key = _short_key((rep or {}).get("key") or {}, req.transpose, (rep or {}).get("scale"))
    dest = export_root() / _safe_name(track)
    dest.mkdir(parents=True, exist_ok=True)
    labels = dict(separation.STEMS)
    idx = _index_map(d)
    work = Path(tempfile.mkdtemp(prefix="stemlab_export_"))
    written = []
    try:
        for sid in ids:
            f = _export_stem_file(d, sid, req.fmt, req.transpose, work, ctx["offset"])
            n_, label = _nice_name(sid, idx)
            name = export_filename(n_, label, track, bpm, key, req.fmt)
            shutil.copyfile(f, dest / name)
            written.append(name)
        if req.midi:
            for f in sorted((d / "midi").glob("*.mid")):
                if f.stem != "chord_progression" and f.stem not in ids:
                    continue
                src = _export_midi(f, ctx, req.transpose, work)
                if f.stem == "chord_progression":
                    name = export_filename(len(idx) + 1, "Chord progression", track, bpm, key, "mid")
                else:
                    name = export_filename(_nice_name(f.stem, idx)[0], labels[f.stem] + " MIDI", track, bpm, key, "mid")
                shutil.copyfile(src, dest / name)
                written.append(name)
        if req.report and rep is not None:
            (dest / "report.json").write_text(json.dumps(_export_report(ctx, req.transpose), indent=1), encoding="utf-8")
            written.append("report.json")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Export failed: {e}")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    opened = False
    if req.reveal:
        try:
            _open_folder(dest)
            opened = True
        except Exception:
            opened = False
    return {"ok": True, "folder": str(dest), "files": written, "revealed": opened}


@app.get("/api/jobs/{job_id}/zip")
def get_zip(job_id: str):
    d = _job_dir(job_id)
    if _load_job(job_id).get("status") != "done":
        raise HTTPException(409, "Job not finished")
    z = d / "all_stems.zip"
    if not z.exists():
        tmp = d / "all_stems.zip.tmp"
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as zf:
            for f in sorted((d / "stems").glob("*.wav")):
                zf.write(f, f"stems/{f.name}")
            for f in sorted((d / "stems").glob("*/*.wav")):                       # drum parts, lead / backing vocals
                zf.write(f, f"stems/{f.parent.name}/{f.name}")
            for f in sorted((d / "midi").glob("*.mid")):
                zf.write(f, f"midi/{f.name}")
            zf.write(d / "report.json", "report.json")
        tmp.replace(z)
    return FileResponse(z, media_type="application/zip", filename=f"{_load_job(job_id).get('name', 'track')}_stemlab.zip")


_ASSET_VER: dict = {}


def asset_version() -> str:
    """Short hash of the static files' size + mtime: appended as ?v= so browsers keep them for a year yet pick up every update."""
    import hashlib
    sig = tuple((f.name, f.stat().st_size, int(f.stat().st_mtime)) for f in sorted(STATIC.iterdir()) if f.is_file())
    if _ASSET_VER.get("sig") != sig:
        _ASSET_VER.update(sig=sig, v=hashlib.md5(repr(sig).encode()).hexdigest()[:10])
    return _ASSET_VER["v"]


@app.get("/")
def index():
    from fastapi.responses import HTMLResponse
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    v = asset_version()
    html = re.sub(r'((?:src|href)="/static/[^"?]+)"', lambda m: f'{m.group(1)}?v={v}"', html)
    return HTMLResponse(html, headers={"Cache-Control": "no-cache"})


class VersionedStatic(StaticFiles):
    """Long-cache static files when requested with ?v=<hash> (the index adds it); otherwise revalidate every time."""
    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        if resp.status_code == 200:
            versioned = b"v=" in (scope.get("query_string") or b"")
            resp.headers["Cache-Control"] = "public, max-age=31536000, immutable" if versioned else "no-cache"
        return resp


app.mount("/static", VersionedStatic(directory=STATIC), name="static")


@app.get("/api/estimate")
def estimate(duration: float):
    """Expected processing time (seconds) of each option for audio of `duration` seconds, from this computer's measured speed."""
    out = {}
    for key, job in ESTIMATE_JOBS.items():
        out[key] = round(max(5.0, duration * speed_factor(job) + 4.0), 0)
    return {"seconds": out, "device": separation.pick_device(), "measured": bool(_read_speeds())}


def _warmup() -> None:
    """Pay the one-time costs (numba JIT of librosa's beat/onset code, onnxruntime session, FFT plans) while the user is still
    choosing a file, so the first real job does not spend ~4 s on them."""
    try:
        import numpy as np
        from . import bpitch
        rng = np.random.default_rng(0)
        y = (rng.standard_normal((2, 44100 * 6)) * 0.1).astype("float32")
        perf.physical_cores()
        t = analysis.analyze_tempo(y, y, -20.0)
        analysis.analyze_key(y)
        analysis.analyze_energy(y)
        if bpitch.available():
            bpitch.transcribe(analysis._mono22(y), 30, 100, 1)
    except Exception:
        pass


threading.Thread(target=_warmup, daemon=True, name="stemlab-warmup").start()
