"""v1.3 tests: always the same 8 stems, Fast / High models, worker-process crashes, low-memory mode, MPS selection, time
budget, block-wise DSP, chunked separation, older 10-stem jobs. Run: python tests/test_v13.py"""
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
FAILS = []
SR = 44100
EIGHT = ["drums", "bass", "midbass", "pad", "chords", "melody", "vocals", "sfx"]


def check(c, m):
    print(("PASS " if c else "FAIL ") + m)
    if not c:
        FAILS.append(m)


def test_low_memory():
    from app import perf
    os.environ.pop("STEMLAB_LOW_MEM", None)
    check(perf.total_ram_bytes() > 1 << 28, f"total RAM detected: {perf.total_ram_bytes() / 2 ** 30:.1f} GB")
    real = perf.total_ram_bytes
    try:
        for gb, want in ((8, True), (7.7, True), (16, False), (0, False)):
            perf.total_ram_bytes = lambda: int(gb * 2 ** 30)
            check(perf.low_memory() is want, f"{gb} GB -> low-memory mode {want}")
        perf.total_ram_bytes, old = (lambda: 8 * 2 ** 30), perf._cores
        perf._cores = None
        check(perf.physical_cores() <= 4, f"threads capped at 4 on 8 GB ({perf.physical_cores()})")
        perf._cores = old
    finally:
        perf.total_ram_bytes = real
    check(perf.peak_rss_mb() > 10, f"peak RSS readable ({perf.peak_rss_mb()} MB)")


def test_device():
    import torch
    from app import separation
    mps = torch.backends.mps
    real = (mps.is_available, mps.is_built, torch.cuda.is_available)
    try:
        torch.cuda.is_available = lambda: False
        mps.is_available = mps.is_built = lambda: True
        check(separation.pick_device() == "mps", "MPS picked when available (macOS 12.3+ on Apple Silicon)")
        mps.is_available = lambda: False
        check(separation.pick_device() == "cpu", "CPU when MPS is not available (Big Sur)")
    finally:
        mps.is_available, mps.is_built, torch.cuda.is_available = real


def test_stems_and_models(tmp):
    from app import analysis, separation
    seen = []
    real = separation._demucs_run

    def fake(model, wav, shifts, progress, lo, hi, warn=None, overlap=0.25):
        seen.append((model, shifts, overlap))
        yy = wav.numpy()
        src = {"drums": 0.6 * yy, "bass": 0.4 * yy, "other": 0 * yy, "vocals": 0 * yy}
        if model == "htdemucs_6s":
            src.update(guitar=0 * yy, piano=0 * yy)
        return {k: v.astype(np.float32) for k, v in src.items()}
    separation._demucs_run = fake
    try:
        src = tmp / "tone.wav"
        t = np.arange(4 * SR) / SR
        sf.write(str(src), np.stack([np.sin(2 * np.pi * 55 * t) * 0.4] * 2).T, SR)
        for q in ("fast", "high"):
            levels, used, _ = separation.separate(src, tmp / q, "demucs", lambda p, s: None, lambda m: None, q)
            names = sorted(p.name for p in (tmp / q).glob("*.wav"))
            check(used == "demucs" and names == [separation.STEM_FILES[s] for s in EIGHT], f"{q}: exactly the 8 stems are written")
        check(seen[0] == ("htdemucs", 1, 0.1), f"Fast = htdemucs, shifts 1, overlap 0.1: {seen[0]}")
        check([s[0] for s in seen[1:]] == ["htdemucs_6s", "htdemucs_ft"] and seen[1][1] == 2, f"High = htdemucs_6s x2 + htdemucs_ft: {seen[1:]}")
        check(not (tmp / "fast" / "drums").exists(), "drum parts are not made during the main job")
        info = analysis.base_stem_reports(analysis.load_stems(tmp / "fast"), levels, {}, tmp / "fast")
        check([r["id"] for r in info["stems"]] == EIGHT and [r["index"] for r in info["stems"]] == list(range(1, 9)),
              "8 stems listed in fixed order, quiet ones included")
        q = {r["id"] for r in info["stems"] if r["quiet"]}
        check({"vocals", "sfx", "melody"} <= q and "bass" not in q, f"quiet stems carry the badge flag: {sorted(q)}")
    finally:
        separation._demucs_run = real


def test_blockwise():
    from app import separation
    rng = np.random.default_rng(3)
    n = 50 * SR
    t = np.arange(n) / SR
    music = (np.stack([np.sin(2 * np.pi * 440 * t) * 0.2 + np.sin(2 * np.pi * 180 * t) * 0.2] * 2) + rng.standard_normal((2, n)) * 0.02).astype(np.float32)
    z = np.zeros_like(music)
    old = separation.BLOCK_S
    try:
        separation.BLOCK_S = (1000.0, 1000.0)
        whole = separation.derive_stems(z, None, music, z, lambda p, s: None)
        separation.BLOCK_S = (15.0, 15.0)
        parts = separation.derive_stems(z, None, music, z, lambda p, s: None)
    finally:
        separation.BLOCK_S = old
    for k in ("bass", "midbass", "pad", "melody", "sfx"):
        err = float(np.sqrt(np.mean((whole[k] - parts[k]) ** 2)))
        ref = float(np.sqrt(np.mean(whole[k] ** 2))) + 1e-4
        check(err < 0.05 * ref + 2e-4, f"block-wise DSP equals the one-piece result for {k} (error {err:.1e}, level {ref:.1e})")


def test_chunked(tmp):
    """Low-memory mode, > 8 min: Demucs runs on 60 s chunks with a 2 s crossfade (identity model -> output == input)."""
    import torch
    import demucs.apply
    import demucs.pretrained
    from app import separation

    class Ident:
        sources = ["drums", "other"]

        def eval(self):
            return self

        def cpu(self):
            return self
    sizes = []

    def apply_model(model, mix, **kw):
        sizes.append(mix.shape[-1])
        return torch.stack([mix[0], mix[0] * 0.5])[None]
    real = (demucs.apply.apply_model, demucs.pretrained.get_model, separation.pick_device)
    demucs.apply.apply_model, demucs.pretrained.get_model = apply_model, lambda name: Ident()
    separation.pick_device = lambda: "cpu"
    old = separation.CHUNK_OVER_S, separation.CHUNK_S
    os.environ["STEMLAB_LOW_MEM"] = "1"
    try:
        separation.CHUNK_OVER_S, separation.CHUNK_S = 10.0, 5.0
        x = torch.from_numpy(np.random.default_rng(0).standard_normal((2, 23 * SR)).astype(np.float32))
        out = separation._demucs_run("htdemucs", x, 1, lambda p, s: None, 0.0, 1.0)
        check(len(sizes) == 5 and max(sizes) <= 7 * SR, f"processed in chunks ({[round(s / SR, 1) for s in sizes]} s)")
        err = float(np.abs(out["drums"] - x.numpy()).max())
        check(err < 1e-4 and np.abs(out["other"] - 0.5 * x.numpy()).max() < 1e-4, f"crossfaded chunks add up to the input (max error {err:.1e})")
    finally:
        os.environ.pop("STEMLAB_LOW_MEM", None)
        demucs.apply.apply_model, demucs.pretrained.get_model, separation.pick_device = real
        separation.CHUNK_OVER_S, separation.CHUNK_S = old


def test_time_budget(tmp):
    from app import analysis
    from synth import make_track
    from app import separation
    wav = make_track(tmp / "tb.wav", dur=12.0)
    levels, used, mix = separation.separate(wav, tmp / "tb", "quick", lambda p, s: None, lambda m: None)
    stems = analysis.load_stems(tmp / "tb")
    for name, deadline, want in (("over", time.time() - 1, True), ("within", time.time() + 600, False)):
        warns = []
        d = tmp / name
        d.mkdir()
        rep = analysis.analyze_job(mix, stems, levels, d, lambda p, s: None, used, warns, "t", deadline=deadline)
        tr = {s.get("transcriber") for s in rep["stems"] if s.get("transcriber")}
        if want:
            check(tr == {"cqt"} and analysis.FAST_NOTES_MSG in warns, f"over the 3-minute budget: fast notes, and it says so ({tr}, {warns})")
        else:
            check("basic-pitch" in tr and analysis.FAST_NOTES_MSG not in warns, f"within budget: Basic Pitch kept ({tr})")


def test_server(tmp):
    import requests
    import uvicorn
    from app import server, separation
    from synth import make_track
    wav = make_track(tmp / "s.wav", dur=12.0)
    port = 8803
    srv = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    time.sleep(1.5)
    base = f"http://127.0.0.1:{port}"

    def wait(jid):
        for _ in range(600):
            j = requests.get(f"{base}/api/jobs/{jid}").json()
            if j["status"] in ("done", "error", "cancelled"):
                return j
            time.sleep(0.25)
        return j

    def submit(**data):
        return requests.post(base + "/api/jobs", files={"files": ("s.wav", wav.read_bytes())}, data=data).json()["jobs"][0]["id"]

    for hook, want in (("hooks:hard_crash", "stopped unexpectedly"), ("hooks:memory_error", "Ran out of memory")):
        server.WORKER_HOOK = hook
        jid = submit(engine="demucs")
        j = wait(jid)
        check(j["status"] == "error" and want in (j["error"] or ""), f"{hook}: job fails readably: {j['error']!r}")
        check(requests.get(base + "/api/engines").status_code == 200, "the server is still alive")
        check(json.loads((server.WORKSPACE / jid / "job.json").read_text())["status"] == "error", "job.json records the error")
    server.WORKER_HOOK = "hooks:stub_demucs"
    r = requests.post(f"{base}/api/jobs/{jid}/retry")
    j = wait(jid)
    check(r.status_code == 200 and j["status"] == "done" and j["quality"] == "fast", f"Retry runs the failed job again: {j['status']} {j.get('error')}")
    check([s["id"] for s in j["stems_info"]["stems"]] == EIGHT and len(j["report"]["stems"]) == 8, "8 stems in stems_info and report")
    check(any("stub model htdemucs " in w for w in j["warnings"]), "the Fast job used htdemucs")
    sp = json.loads((server.WORKSPACE / jid / "speed.json").read_text())
    check(sp["peak_rss_mb"] and all(v > 0 for v in sp["peak_rss_mb"].values()) and "demucs" in sp["peak_rss_mb"], f"speed.json logs peak RSS per stage: {sp['peak_rss_mb']}")
    check(requests.post(f"{base}/api/jobs/{jid}/retry").status_code == 409, "a finished job cannot be retried")
    check(all(requests.get(f"{base}/api/jobs/{jid}/stems/{s}.preview.mp3").status_code == 200 for s in EIGHT), "previews for all 8 stems")
    # split drums: on demand only
    check(requests.get(f"{base}/api/jobs/{jid}/split/drums").json()["status"] == "idle", "no drum parts until asked")
    r = requests.post(f"{base}/api/jobs/{jid}/split/drums").json()
    for _ in range(200):
        if r["status"] != "running":
            break
        time.sleep(0.25)
        r = requests.get(f"{base}/api/jobs/{jid}/split/drums").json()
    check(r["status"] == "done" and r["method"] == "band" and [p["id"] for p in r["parts"]] == ["kick", "snare", "hats"], f"Split drums on demand: {r.get('status')} {r.get('error')}")

    # a job made by v1.2 (10 stems, other file numbers) still opens and exports
    old = "c" * 12
    d = server.WORKSPACE / old
    (d / "stems").mkdir(parents=True)
    ids = ["drums", "bass", "midbass", "pad", "chords", "melody", "guitar", "piano", "vocals", "sfx"]
    rows = []
    for i, sid in enumerate(ids):
        f = f"{i + 1:02d}_{sid}.wav"
        sf.write(str(d / "stems" / f), np.zeros((SR, 2)), SR, subtype="PCM_24")
        rows.append({"id": sid, "label": sid, "file": f, "index": i + 1, "empty": sid == "piano", "peaks": [], "rms_db": -20})
    (d / "stems.json").write_text(json.dumps({"duration": 1.0, "stems": rows, "sub_stems": []}))
    (d / "job.json").write_text(json.dumps({"id": old, "name": "old", "status": "done", "stems_ready": True, "created": 1}))
    j = requests.get(f"{base}/api/jobs/{old}").json()
    check(len(j["stems_info"]["stems"]) == 10, "old job: all stems listed in stems.json are served")
    check(all(requests.get(f"{base}/api/jobs/{old}/stems/{s}.wav").status_code == 200 for s in ids), "old job: every stem downloads (guitar, piano, 09_vocals)")
    r = requests.get(f"{base}/api/jobs/{old}/export?report=0")
    import io
    import zipfile
    names = zipfile.ZipFile(io.BytesIO(r.content)).namelist()
    check("stems/07_guitar.wav" in names and "stems/09_vocals.wav" in names and "stems/08_piano.wav" not in names, f"old job export keeps its numbering: {names}")
    server.WORKER_HOOK = None
    srv.should_exit = True


def main():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        os.environ["STEMLAB_WORKSPACE"] = str(tmp / "ws")
        os.environ["STEMLAB_EXPORT_DIR"] = str(tmp / "exports")
        test_low_memory()
        test_device()
        test_stems_and_models(tmp)
        test_blockwise()
        test_chunked(tmp)
        test_time_budget(tmp)
        test_server(tmp)
    print("\nFAILURES:" if FAILS else "\nALL PASSED", *FAILS, sep="\n")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
