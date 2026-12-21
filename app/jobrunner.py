"""The heavy work of a job, run in its own process (multiprocessing spawn). An out-of-memory kill or a native crash then
fails that one job with a readable message instead of taking the server down, and all of its memory is given back.

Parent side: `run_in_worker()`. Child side: `_child_main()` -> `run_job()` / `run_split()`. Messages over a pipe:
("state", dict) while running, ("end", dict) once. This module must not import app.server."""
from __future__ import annotations

import importlib
import multiprocessing as mp
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Callable, List, Optional

from .fsutil import read_json, write_json
from . import eta, media, perf

OOM_MSG = "Ran out of memory — try Fast mode and close other apps, then press Retry."
CRASH_MSG = "The analysis process stopped unexpectedly (most likely out of memory). Try Fast mode and close other apps, then press Retry."
CANCEL_KILL_S = 15.0             # a cancelled worker that has not stopped by itself by then is terminated


def is_oom(e: BaseException) -> bool:
    s = str(e).lower()
    return isinstance(e, MemoryError) or any(x in s for x in ("not enough memory", "can't allocate", "cannot allocate memory", "out of memory"))


# ---- parent ------------------------------------------------------------------------------------------------------------
def run_in_worker(kind: str, payload: dict, on_state: Callable[[dict], None], cancelled: Callable[[], bool],
                  hook: Optional[str] = None) -> dict:
    """Run one task in a fresh process. Returns the final state dict ("status": done | error | cancelled)."""
    ctx = mp.get_context("spawn")
    recv, send = ctx.Pipe(duplex=False)
    stop = ctx.Event()
    proc = ctx.Process(target=_child_main, args=(kind, payload, send, stop, hook), daemon=True, name=f"stemlab-{kind}")
    proc.start()
    send.close()                     # so that recv() raises EOFError when the child is gone
    final, cancel_t = None, None
    try:
        while final is None:
            if cancelled():
                if cancel_t is None:
                    cancel_t = time.time()
                    stop.set()
                elif time.time() - cancel_t > CANCEL_KILL_S:
                    break
            try:
                if not recv.poll(0.2):
                    if proc.is_alive() or recv.poll(0):
                        continue
                    break
                tag, state = recv.recv()
            except (EOFError, OSError):
                break
            if tag == "end":
                final = state
            else:
                on_state(state)
    finally:
        proc.join(10)
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
            if proc.is_alive():
                proc.kill()
        recv.close()
    if final is None:
        if cancel_t is not None:
            return {"status": "cancelled"}
        code = proc.exitcode
        return {"status": "error", "error": f"{CRASH_MSG} (worker exit code {code})"}
    return final


# ---- child -------------------------------------------------------------------------------------------------------------
def _child_main(kind: str, payload: dict, send, stop, hook: Optional[str]) -> None:
    lock = threading.Lock()

    def post(tag: str, state: dict) -> None:
        with lock:
            try:
                send.send((tag, state))
            except (OSError, BrokenPipeError):       # the server is gone: nothing left to do
                stop.set()

    try:
        if hook:                                     # "module:function" - used by the tests to stub models / simulate crashes
            mod, _, fn = hook.partition(":")
            getattr(importlib.import_module(mod), fn)()
        {"job": run_job, "split": run_split}[kind](payload, post, stop)
    except BaseException as e:                       # anything that escaped the task's own handling
        traceback.print_exc()
        post("end", {"status": "error", "stage": "Failed", "error": OOM_MSG if is_oom(e) else f"{type(e).__name__}: {e}"})


def make_previews(d: Path, ids: List[str]) -> None:
    """Compressed playback copies of the stems (previews/NN_id.mp3). Failures are not fatal: the player uses the WAV."""
    from . import separation

    def one(sid: str):
        src = separation.stem_path(d, sid)
        dst = separation.preview_path(d, sid)
        if src.exists() and not dst.exists():
            try:
                media.encode_preview(src, dst)
            except Exception:
                traceback.print_exc()
    if perf.low_memory():
        for sid in ids:
            one(sid)
    else:
        perf.pmap(one, list(ids))


def run_job(payload: dict, post, stop) -> None:
    from . import analysis, separation
    job, d = dict(payload["job"]), Path(payload["dir"])
    job.setdefault("started", time.time())
    job["warnings"] = list(job.get("warnings") or [])
    job["stage_secs"], job["cur_stage"], job["cur_t0"] = {}, "load", job["started"]
    peaks: dict = {}
    state_lock = threading.Lock()

    def send() -> None:
        post("state", {k: job[k] for k in job if k not in ("id", "input", "status")})

    def progress(p: float, stage: str) -> None:
        if stop.is_set():
            raise separation.Cancelled()
        with state_lock:
            job["progress"] = round(max(0.0, min(1.0, p)), 3)
            job["stage"] = stage
            before = job.get("cur_stage")
            eta.track(job, stage)
            if job.get("cur_stage") != before and before:
                peaks[before] = perf.peak_rss_mb()
            send()

    def warn(msg: str) -> None:
        if msg not in job["warnings"]:
            job["warnings"].append(msg)

    early: dict = {}
    mix22: list = []

    def first_look(y) -> None:
        """Tempo, key, energy from the original mix, in parallel with the separation: shown within seconds."""
        try:
            m = analysis.mark22(analysis._mono22(y))
            mix22.append(m)
            tempo = analysis.analyze_tempo(m, m, -999.0)
            key = analysis.analyze_key(m)
            energy = analysis.analyze_energy(m)
            early.update({"tempo": tempo, "key": key, "energy": energy})
            sc = analysis.scales.from_key(key, None)
            if sc:
                sc.update({"confidence": "Not sure", "user_set": False, "from_key": False, "fit": 0, "preliminary": True,
                           "deciding_text": "", "safe_notes": []})
                early["scale"] = sc
            write_json(d / "report.json", {"title": job["name"], "duration": job.get("duration"), "warnings": [],
                                           "complete": False, "preliminary": True, "stems": [], **early})
            with state_lock:
                job.update(bpm=tempo["bpm"], key=key.get("name"), camelot=key.get("camelot"), energy=energy["level"])
                send()
        except Exception:
            traceback.print_exc()                    # only a head start: the full analysis follows anyway

    try:
        progress(0.0, "Loading")
        y = separation.load_audio(Path(job["input"]))
        job["duration"] = y.shape[1] / separation.SR
        head = threading.Thread(target=first_look, args=(y,), daemon=True)
        head.start()
        levels, used, _ = separation.separate(Path(job["input"]), d / "stems", job["engine"],
                                              lambda p, s: progress(0.7 * p, s), warn, job.get("quality", "fast"), y=y)
        job["engine_used"] = used
        job["device"] = separation.LAST_DEVICE if used == "demucs" else "cpu"
        job["vocal_model"] = separation.LAST_INFO.get("vocal_model")
        head.join()
        if not mix22:
            mix22.append(analysis.mark22(analysis._mono22(y)))
        del y
        perf.free_memory()

        # one stem in memory at a time: row for the UI + the mono 22.05 kHz copy that every analysis shares
        import soundfile as sf
        progress(0.68, "Writing stems")
        rows, mono = [], {}
        for sid, _ in separation.STEMS:
            data, _sr = sf.read(str(d / "stems" / separation.STEM_FILES[sid]), dtype="float32", always_2d=True)
            rows.append(analysis.stem_row(sid, data.T, levels[sid]))
            mono[sid] = analysis.mark22(analysis._mono22(data.T))
            del data
        info = analysis.finish_rows(rows, job["duration"], d / "stems")
        write_json(d / "stems.json", info)
        job["stems_ready"] = True                    # playable / downloadable from here on
        progress(0.7, "Stems ready - analyzing")
        ids = [r["id"] for r in info["stems"]]
        previews = threading.Thread(target=make_previews, args=(d, ids), daemon=True)
        previews.start()

        def on_info(kv: dict) -> None:
            with state_lock:
                job.update(kv)
                send()

        analysis.analyze_job(mix22[0], mono, levels, d, lambda p, s: progress(0.7 + 0.29 * p, s), used, job["warnings"],
                             job["name"], on_info, base=info,
                             transcriber="auto" if job.get("quality") == "high" else "cqt",
                             deadline=job["started"] + analysis.TIME_BUDGET_S, early=early)
        progress(0.99, "Preview audio")
        previews.join()
        secs = eta.finish(job)
        peaks["analyze"] = peaks["previews"] = perf.peak_rss_mb()
        try:
            write_json(d / "speed.json", {"total_s": round(time.time() - job["started"], 1),
                                          "stage_secs": {k: round(v, 2) for k, v in secs.items()}, "peak_rss_mb": peaks,
                                          "low_memory": perf.low_memory(), "threads": perf.physical_cores(),
                                          "device": job["device"], "quality": job.get("quality")})
        except Exception:
            traceback.print_exc()
        job.update(status="done", stage="Done", progress=1.0)
    except separation.Cancelled:
        job.update(status="cancelled", stage="Cancelled", error=None, stems_ready=False)
    except Exception as e:
        traceback.print_exc()
        job.update(status="error", stage="Failed", error=OOM_MSG if is_oom(e) else f"{type(e).__name__}: {e}")
    post("end", {k: v for k, v in job.items() if k not in ("id", "input")})


def run_split(payload: dict, post, stop) -> None:
    """On demand only: drum parts (band split, or the DrumSep model) / lead + backing vocals."""
    from . import analysis, separation
    d, part, method = Path(payload["dir"]), payload["part"], payload.get("method") or "band"
    st = {"progress": 0.0, "stage": "Starting", "warnings": []}

    def progress(p: float, stage: str) -> None:
        if stop.is_set():
            raise separation.Cancelled()
        st["progress"], st["stage"] = round(max(0.0, min(1.0, p)), 3), stage
        post("state", dict(st))

    def warn(msg: str) -> None:
        st["warnings"].append(msg)

    try:
        import soundfile as sf
        y, _ = sf.read(str(separation.stem_path(d, part)), dtype="float32", always_2d=True)
        progress(0.02, "Splitting " + part)
        if part == "drums":
            parts, used = separation.drum_parts(y.T, method, "demucs", progress, warn)
        else:
            parts, used = separation.vocal_parts(y.T, progress, warn)
        vd = d / "stems" / part
        shutil.rmtree(vd, ignore_errors=True)
        separation.write_substems(parts, vd)
        write_json(vd / "meta.json", {"method": used})
        for sid in parts:                                       # stale previews of an earlier split, then fresh ones
            separation.preview_path(d, sid).unlink(missing_ok=True)
        make_previews(d, list(parts))
        info = read_json(d / "stems.json")
        info["sub_stems"] = [x for x in info.get("sub_stems", []) if x.get("parent") != part] + \
            [x for x in analysis.sub_stem_entries(d / "stems") if x["parent"] == part]
        info["vocal_split_method" if part == "vocals" else "sub_method"] = used
        write_json(d / "stems.json", info)
        (d / "all_stems.zip").unlink(missing_ok=True)
        st.update(status="done", progress=1.0, stage="Done", method=used)
    except separation.Cancelled:
        shutil.rmtree(d / "stems" / part, ignore_errors=True)
        st.update(status="cancelled", stage="Cancelled")
    except Exception as e:
        traceback.print_exc()
        st.update(status="error", stage="Failed", error=OOM_MSG if is_oom(e) else f"{type(e).__name__}: {e}")
    post("end", st)
