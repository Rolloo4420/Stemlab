"""Per-stage time estimates. Every stage has a speed (processing seconds per second of audio). Defaults are calibrated on a
typical Windows laptop CPU (measured: htdemucs_6s 1.3x, pads/melody DSP 0.65x, AI drum parts 9x); the real speeds are measured
on every job, persisted per machine (speed.json) and used from then on. While a job runs, stages that finished slower or faster
than predicted scale the stages still to come."""
from __future__ import annotations

import re
import time
from typing import Dict, List, Optional

# seconds of work per second of audio, on CPU
DEFAULT_CPU = {"load": 0.03, "demucs": 1.3, "demucs_ft": 3.9, "roformer": 4.0, "quick": 0.25, "dsp": 0.65,
               "write": 0.06, "drumsep": 9.0, "previews": 0.04, "analyze": 2.5}
DEVICE_MULT = {"cuda": 0.2, "mps": 0.45}
DEVICE_STAGES = ("demucs", "demucs_ft", "roformer", "drumsep")      # stages that use the GPU when there is one
LABELS = {"load": "Loading", "demucs": "Separating", "demucs_ft": "Separating (high quality)", "roformer": "Vocal model",
          "quick": "Quick separation", "dsp": "Splitting pads / chords / melody", "write": "Writing stems", "drumsep": "AI drum parts",
          "previews": "Preview audio", "analyze": "Analysis"}


def stage_key_of(text: str) -> str:
    """Which stage a progress message belongs to."""
    t = (text or "").lower()
    if "drumsep" in t or "drum parts" in t:
        return "drumsep"
    if "roformer" in t:
        return "roformer"
    if "htdemucs_ft" in t:
        return "demucs_ft"
    if "demucs" in t:
        return "demucs"
    if t.startswith("quick separation"):
        return "quick"
    if "pads / chords / melody" in t or "pads / melody" in t:
        return "dsp"
    if t.startswith("writing stems"):
        return "write"
    if "preview" in t:
        return "previews"
    if t.startswith("loading") or t == "queued":
        return "load"
    return "analyze"


def plan(job: dict) -> List[str]:
    """The stages this job will run, in order."""
    if job.get("engine") == "quick":
        p = ["load", "quick", "dsp"]
    else:
        p = ["load", "demucs"]
        if job.get("quality") == "high":
            p.append("demucs_ft")
        if job.get("quality") == "best":
            p.append("roformer")
        p.append("dsp")
    p.append("write")
    if job.get("engine") != "quick" and job.get("drum_parts") not in (None, "band"):
        p.append("drumsep")
    return p + ["previews", "analyze"]


def speed_key(stage: str, device: str) -> str:
    return f"stage:{stage}:{device}" if stage in DEVICE_STAGES else f"stage:{stage}"


def default_speed(stage: str, device: str, job: Optional[dict] = None) -> float:
    s = DEFAULT_CPU[stage]
    if stage in DEVICE_STAGES and device != "cpu":
        s *= DEVICE_MULT.get(device, 1.0)
    if stage == "demucs" and job and job.get("quality") == "high":
        s *= 2.0                                                      # shifts=2
    return s


def stage_speed(stage: str, device: str, speeds: Dict[str, float], job: Optional[dict] = None) -> float:
    m = speeds.get(speed_key(stage, device))
    if m and not (stage == "demucs" and job and job.get("quality") == "high"):
        return float(m)
    if m:                                                             # measured at standard shifts: high quality doubles it
        return float(m) * 2.0
    return default_speed(stage, device, job)


def plan_seconds(job: dict, device: str, speeds: Dict[str, float]) -> Dict[str, float]:
    dur = job.get("duration") or 0.0
    return {s: dur * stage_speed(s, device, speeds, job) for s in plan(job)}


def total(job: dict, device: str, speeds: Dict[str, float]) -> Optional[float]:
    if not job.get("duration"):
        return None
    return sum(plan_seconds(job, device, speeds).values())


def track(job: dict, text: str, now: Optional[float] = None) -> None:
    """Called on every progress update: accumulates wall-clock seconds per stage into job['stage_secs']."""
    now = now or time.time()
    key = stage_key_of(text)
    cur = job.get("cur_stage")
    if cur != key:
        if cur is not None and job.get("cur_t0") is not None:
            ss = job.setdefault("stage_secs", {})
            ss[cur] = ss.get(cur, 0.0) + (now - job["cur_t0"])
        job["cur_stage"], job["cur_t0"] = key, now


def finish(job: dict, now: Optional[float] = None) -> Dict[str, float]:
    """Closes the current stage and returns the stage_secs."""
    now = now or time.time()
    cur = job.get("cur_stage")
    ss = job.setdefault("stage_secs", {})
    if cur is not None and job.get("cur_t0") is not None:
        ss[cur] = ss.get(cur, 0.0) + (now - job["cur_t0"])
    job["cur_stage"], job["cur_t0"] = None, None
    return ss


def remaining(job: dict, device: str, speeds: Dict[str, float], now: Optional[float] = None) -> Optional[float]:
    """Seconds left for a running job."""
    if not job.get("duration"):
        return None
    now = now or time.time()
    est = plan_seconds(job, device, speeds)
    order = list(est)
    done = dict(job.get("stage_secs") or {})
    cur = job.get("cur_stage")
    if cur is not None and cur not in est:
        est[cur] = job["duration"] * default_speed(cur, device, job)
        order.append(cur)
    # how much slower/faster than predicted the finished heavy stages ran -> scales the stages still to come
    pred = sum(est[s] for s in done if s in est and s != cur and est[s] >= 15)
    got = sum(v for s, v in done.items() if s in est and s != cur and est[s] >= 15)
    r = min(3.0, max(0.4, got / pred)) if pred > 0 else 1.0
    left = 0.0
    seen_cur = False
    for s in order:
        if s == cur:
            seen_cur = True
            e = est[s] * (r if s not in done else 1.0)
            el = max(0.0, now - (job.get("cur_t0") or now)) + done.get(s, 0.0) * 0
            m = re.search(r"(\d{1,3})%", job.get("stage") or "")
            pct = int(m.group(1)) / 100 if m else None
            if pct is not None and 0.03 <= pct < 1.0:
                rem = el * (1 - pct) / pct
                w = min(1.0, pct / 0.4)
                rem = (1 - w) * max(e - el, 0.1 * e) + w * rem
            else:
                rem = e - el if el < e else 0.25 * max(e, 8.0)
                rem = max(rem, 0.1 * e)
            left += rem
        elif seen_cur or (cur is None and s not in done):
            left += est[s] * r
    return left
