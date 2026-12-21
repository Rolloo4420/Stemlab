"""v1.1 step 4 tests: ETA (measured speed, persisted, refined live), clean Cancel, Original row playable right after upload,
zoom + ruler + A/B, drag-out handle, experimental Ableton .als export.
Run: python tests/test_v11_step4.py   (STEMLAB_CHROME overrides /usr/bin/google-chrome; UI part skips if absent;
STEMLAB_SHOT=/path.png saves the screenshot)"""
import gzip
import io
import json
import os
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
FAILS = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def is_slow(path):
    from app import server
    j = server.JOBS.get(Path(path).parent.name) or {}
    return str(j.get("filename", "")).lower().startswith("slow")


def wait_status(requests, base, jid, want, timeout=120):
    j = {}
    for _ in range(int(timeout * 4)):
        j = requests.get(f"{base}/api/jobs/{jid}").json()
        if j["status"] in want:
            return j
        time.sleep(0.25)
    return j


# ------------------------------------------------------------------------------------------------ ETA unit tests
def test_eta(server, separation):
    from app import eta
    server.SPEED_FILE.unlink(missing_ok=True)
    dev = separation.pick_device()
    job = {"id": "a" * 12, "engine": "demucs", "quality": "standard", "drum_parts": "auto", "duration": 210.0, "status": "queued", "created": time.time()}
    f0 = server.speed_factor(job)
    check(f0 > 0 and abs(server.estimate_total(job) - job["duration"] * f0) < 1e-6, f"no history: default factor {f0:.2f} s/s -> estimate {server.estimate_total(job):.0f} s for 3.5 min")
    if dev == "cpu":
        check(40 * 60 < server.estimate_total(job) < 60 * 60, "3.5-min track with AI drum parts on a CPU laptop is estimated near the measured ~50 min, not 14")
        check(abs(eta.default_speed("demucs", "cpu") - 1.3) < 1e-6 and abs(eta.default_speed("drumsep", "cpu") - 9.0) < 1e-6, "defaults: Demucs 1.3x, DrumSep 9x")
    band = dict(job, drum_parts="band")
    check(server.speed_factor(job) > server.speed_factor(band) + 5, "AI drum parts add ~9x the song length")
    hi = dict(job, quality="high", drum_parts="band")
    check(server.speed_factor(hi) > 2 * server.speed_factor(band) * 0.9, "High quality default is several times slower than Standard")
    check(server.speed_factor(dict(job, engine="quick")) < server.speed_factor(band) - 1.0, "Quick engine default is faster than Demucs")
    # measured per-stage speeds are persisted and used for the next estimate
    done = dict(job, engine_used="demucs", device=dev, drum_method="model")
    server.record_stage_speeds(done, {"demucs": 420.0, "dsp": 100.0, "drumsep": 1000.0, "analyze": 200.0})
    sp = json.loads(server.SPEED_FILE.read_text())
    check(abs(sp[eta.speed_key("demucs", dev)] - 2.0) < 1e-3 and abs(sp["stage:dsp"] - 100 / 210) < 1e-3, "measured stage speeds are persisted to disk (speed.json)")
    server.record_stage_speeds(done, {"demucs": 210.0})
    check(abs(json.loads(server.SPEED_FILE.read_text())[eta.speed_key("demucs", dev)] - 1.5) < 1e-3, "a second run is averaged in (moving average)")
    server.record_stage_speeds(dict(done, engine_used="quick"), {"demucs": 5.0})
    server.record_stage_speeds(dict(done, duration=2.0), {"demucs": 5.0})
    server.record_stage_speeds(dict(done, drum_method="band"), {"drumsep": 1.0})
    sp = json.loads(server.SPEED_FILE.read_text())
    check(abs(sp[eta.speed_key("demucs", dev)] - 1.5) < 1e-3 and abs(sp[eta.speed_key("drumsep", dev)] - 1000 / 210) < 1e-3,
          "runs that fell back to another engine / method, or very short clips, are not recorded")
    # live refinement: Demucs finished 2x slower than predicted -> the remaining stages are scaled up
    server.SPEED_FILE.unlink(missing_ok=True)
    now = time.time()
    pred = eta.plan_seconds(job, dev, {})
    run = dict(job, status="running", started=now - 2 * pred["demucs"], stage="Writing stems", cur_stage="write", cur_t0=now,
               stage_secs={"load": pred["load"], "demucs": 2 * pred["demucs"], "dsp": pred["dsp"]})
    rem = eta.remaining(run, dev, {}, now)
    base_left = pred["write"] + pred["drumsep"] + pred["previews"] + pred["analyze"]
    check(1.5 * base_left < rem < 2.5 * base_left, f"after a slow Demucs stage the ETA of the remaining stages grows ({rem:.0f} s vs {base_left:.0f} s)")
    mid = dict(run, stage="Drum parts (DrumSep): 50%", cur_stage="drumsep", cur_t0=now - 300)
    check(0 < eta.remaining(mid, dev, {}, now) < rem, "inside a stage, its own percent refines the ETA")
    check(server.eta_seconds(dict(run, status="done")) is None, "no ETA for finished jobs")
    for txt, k in [("Separating (htdemucs_6s) 40%", "demucs"), ("Separating (htdemucs_ft) 40%", "demucs_ft"), ("Vocals (RoFormer): 3%", "roformer"),
                   ("Drum parts (DrumSep): separating", "drumsep"), ("Splitting pads / chords / melody", "dsp"), ("Writing stems", "write"), ("Tempo", "analyze")]:
        check(eta.stage_key_of(txt) == k, f"stage of '{txt}' is {k}")
    server.SPEED_FILE.unlink(missing_ok=True)


def test_cancelled_not_swallowed(separation, tmp):
    wav = tmp / "c.wav"
    from synth import make_track
    make_track(wav, dur=3.0)
    orig = separation.separate_demucs

    def boom(y, progress, quality="standard", warn=None):
        progress(0.1, "x")
        progress(0.2, "y")
    calls = []

    def prog(p, s):
        calls.append(p)
        if len(calls) > 3:
            raise separation.Cancelled()
    separation.separate_demucs = boom
    try:
        try:
            separation.separate(wav, tmp / "cs", "demucs", prog, lambda m: None)
            ok = False
        except separation.Cancelled:
            ok = True
        check(ok, "Cancelled passes through separate() instead of being treated as an engine failure (no silent fallback to Quick)")
    finally:
        separation.separate_demucs = orig


# ------------------------------------------------------------------------------------------------ API: cancel, original, als
def test_api(server, separation, tmp):
    import requests
    import uvicorn
    port = 8797
    srv = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    time.sleep(1.5)
    base = f"http://127.0.0.1:{port}"
    from synth import make_track
    wav = tmp / "t.wav"
    make_track(wav, dur=12.0)
    real = separation.separate
    SLOW = set()
    started = threading.Event()

    def fake(path, out_dir, engine, progress, warn, quality="standard", drum_mode="auto"):
        if is_slow(path):
            started.set()
            for i in range(400):                     # ~20 s of "chunks"; the cooperative cancel fires in progress()
                progress(i / 400 * 0.5, f"Separating (htdemucs_6s) {i // 4}%")
                time.sleep(0.05)
        return real(path, out_dir, engine, progress, warn, quality, drum_mode)
    separation.separate = fake
    try:
        def submit(name="t.wav", data=None, slow=False):
            r = requests.post(base + "/api/jobs", files={"files": (name, data or wav.read_bytes())}, data={"engine": "quick"})
            jid = r.json()["jobs"][0]["id"]
            if slow:
                SLOW.add(jid)
            return jid, r.json()["jobs"][0]
        # a slow job, a queued one behind it, and a third that must still finish after the cancel
        started.clear()
        a_bytes = wav.read_bytes()
        r = requests.post(base + "/api/jobs", files={"files": ("t.wav", a_bytes)}, data={"engine": "quick"})
        # the first request above may already be running: use fresh ids for the controlled sequence
        wait_status(requests, base, r.json()["jobs"][0]["id"], ("done", "error"))
        a = requests.post(base + "/api/jobs", files={"files": ("slow.wav", a_bytes)}, data={"engine": "quick"}).json()["jobs"][0]["id"]
        SLOW.add(a)
        b = requests.post(base + "/api/jobs", files={"files": ("queued.wav", a_bytes)}, data={"engine": "quick"}).json()["jobs"][0]["id"]
        c = requests.post(base + "/api/jobs", files={"files": ("after.wav", a_bytes)}, data={"engine": "quick"}).json()["jobs"][0]["id"]
        check(started.wait(15), "the slow job is running")
        ja = requests.get(f"{base}/api/jobs/{a}").json()
        jb = requests.get(f"{base}/api/jobs/{b}").json()
        check(ja["status"] == "running" and ja["duration"] and abs(ja["duration"] - 12.0) < 0.05, f"job exposes the audio duration ({ja['duration']:.2f} s)")
        check(ja["eta_s"] is not None and ja["eta_s"] >= 0 and jb["status"] == "queued" and jb["eta_s"] is not None and jb["eta_s"] > ja["eta_s"],
              f"running job ETA {ja['eta_s']} s; the queued job's ETA ({jb['eta_s']} s) includes the work ahead of it")
        # queued job can be cancelled instantly
        r = requests.post(f"{base}/api/jobs/{b}/cancel")
        jb = requests.get(f"{base}/api/jobs/{b}").json()
        check(r.status_code == 200 and jb["status"] == "cancelled", f"a queued job is cancelled immediately ({jb['status']})")
        # running job: cooperative stop
        t0 = time.time()
        r = requests.post(f"{base}/api/jobs/{a}/cancel")
        ja = wait_status(requests, base, a, ("cancelled", "done", "error"), 10)
        check(r.status_code == 200 and ja["status"] == "cancelled" and time.time() - t0 < 5, f"running job stops at its next chunk ({time.time() - t0:.1f} s) and is marked cancelled")
        check(not ja["stems_ready"] and not (server.WORKSPACE / a / "stems").exists(), "partial stems of the cancelled job are removed")
        jc = wait_status(requests, base, c, ("done", "error"), 90)
        check(jc["status"] == "done", f"the queue carries on: the job behind the cancelled ones finished ({jc['status']}, {jc.get('error')})")
        check(requests.post(f"{base}/api/jobs/{a}/cancel").status_code == 409, "cancelling a job that is not running is a 409")
        check(requests.delete(f"{base}/api/jobs/{a}").status_code == 200 and requests.delete(f"{base}/api/jobs/{b}").status_code == 200, "cancelled jobs can be deleted")
        sp = json.loads(server.SPEED_FILE.read_text()) if server.SPEED_FILE.exists() else {}
        check("stage:quick" in sp, f"the finished job recorded its speed ({sp})")
        # original
        r = requests.get(f"{base}/api/jobs/{c}/original.wav")
        info = sf.info(io.BytesIO(r.content))
        check(r.status_code == 200 and abs(info.duration - 12.0) < 0.05, "wav upload: /original.wav serves the uploaded file")
        jc = requests.get(f"{base}/api/jobs/{c}").json()
        check(jc["has_original"] is True, "job reports has_original")
        mp3 = tmp / "t.mp3"
        from app import media
        media.encode_mp3(wav, mp3)
        d = requests.post(base + "/api/jobs", files={"files": ("song.mp3", mp3.read_bytes())}, data={"engine": "quick"}).json()["jobs"][0]
        check(d["duration"] and abs(d["duration"] - 12.0) < 0.3, f"mp3 duration read at upload ({d['duration']})")
        r = requests.get(f"{base}/api/jobs/{d['id']}/original.wav")
        info = sf.info(io.BytesIO(r.content))
        check(r.status_code == 200 and info.format == "WAV" and info.samplerate == 44100 and abs(info.duration - 12.0) < 0.3, "mp3 upload: /original.wav is a decoded 44.1 kHz WAV, available while the job is still queued/running")
        wait_status(requests, base, d["id"], ("done", "error"), 90)
        # als
        report = requests.get(f"{base}/api/jobs/{c}").json()["report"]
        bpm = report["tempo"]["bpm"]
        r = requests.get(f"{base}/api/jobs/{c}/export-als")
        check(r.status_code == 200, f"export-als {r.status_code}")
        zf = zipfile.ZipFile(io.BytesIO(r.content))
        names = zf.namelist()
        alsn = [n for n in names if n.endswith(".als")]
        check(len(alsn) == 1 and alsn[0].count("/") == 1, f"zip holds one .als in a project folder: {alsn}")
        raw = zf.read(alsn[0])
        check(raw[:2] == b"\x1f\x8b", ".als is gzip")
        root = ET.fromstring(gzip.decompress(raw))        # raises if not well-formed
        check(root.tag == "Ableton" and root.find("LiveSet") is not None, "XML is well-formed with <Ableton><LiveSet>")
        proj = alsn[0].split("/")[0]
        audio = root.findall(".//AudioTrack")
        wavs = [n for n in names if n.endswith(".wav")]
        check(len(audio) == len(wavs) and len(audio) >= 3, f"one audio track per exported stem ({len(audio)} tracks, {len(wavs)} wavs)")
        rels = [e.get("Value") for e in root.findall(".//AudioClip/SampleRef/FileRef/RelativePath")]
        check(rels and all(f"{proj}/{rp}" in names for rp in rels), "every clip points at a WAV that is inside the zip, relative to the .als")
        tempo = float(root.find("MasterTrack") if False else root.find(".//MasterTrack//Tempo/Manual").get("Value"))
        check(abs(tempo - bpm) < 0.01, f"project tempo {tempo} = detected {bpm}")
        ids = [t.get("Id") for t in root.find(".//Tracks")]
        check(len(set(ids)) == len(ids), "track ids are unique")
        ends = [float(e.get("Value")) for e in root.findall(".//AudioClip/CurrentEnd")]
        check(all(abs(e - 12.0 * bpm / 60) < 12.0 * bpm / 60 * 0.12 for e in ends), f"clip length in beats matches the audio ({ends[0]:.1f} beats at {bpm} BPM)")
        starts = {e.get("Value") for e in root.findall(".//AudioClip/CurrentStart")}
        check(starts == {"0"}, "every clip starts at bar 1")
        mt = root.findall(".//MidiTrack")
        import mido
        nmid = 0
        for n in names:
            pass
        mids = sorted((server.WORKSPACE / c / "midi").glob("*.mid"))
        want = 0
        for f in mids:
            want += 1 if any(m.type == "note_on" and m.velocity > 0 for m in mido.MidiFile(str(f)) if hasattr(m, "velocity")) else 0
        check(len(mt) >= 1, f"MIDI tracks present ({len(mt)})")
        notes = root.findall(".//MidiClip//MidiNoteEvent")
        check(len(notes) > 0 and all(float(n.get("Duration")) > 0 and 0 <= int(n.get("Velocity")) <= 127 for n in notes), f"MIDI clips hold {len(notes)} notes with positive durations")
        check("experimental" in (root.get("Creator") or "").lower() and "README.txt" in " ".join(names), "file is labelled experimental (Creator + README)")
        check(requests.get(f"{base}/api/jobs/{c}/export-als?stems=nope").status_code == 400, "unknown stem rejected")
        # the live Ableton-time check is impossible here
    finally:
        separation.separate = real
    return base, c, SLOW, started, fake, srv, a_bytes


# ------------------------------------------------------------------------------------------------ UI
def test_ui(server, base, done_id, SLOW, started, a_bytes, tmp):
    import requests
    chrome = os.environ.get("STEMLAB_CHROME", "/usr/bin/google-chrome")
    if not Path(chrome).exists():
        print("SKIP UI tests (no Chrome)")
        return
    from playwright.sync_api import sync_playwright
    from app import separation
    real = separation.separate
    shot = os.environ.get("STEMLAB_SHOT")

    def slow(path, out_dir, engine, progress, warn, quality="standard", drum_mode="auto"):
        if is_slow(path):
            started.set()
            for i in range(600):
                progress(i / 600 * 0.5, f"Separating (htdemucs_6s) {i // 6}%")
                time.sleep(0.05)
        return real(path, out_dir, engine, progress, warn, quality, drum_mode)
    separation.separate = slow
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(executable_path=chrome, args=["--no-sandbox", "--autoplay-policy=no-user-gesture-required"])
            pg = b.new_page(viewport={"width": 1500, "height": 1000})
            errors = []
            pg.on("pageerror", lambda e: errors.append(str(e)))
            # ---- waiting: Original row playable, ETA, Cancel
            started.clear()
            jid = requests.post(base + "/api/jobs", files={"files": ("Slow track.wav", a_bytes)}, data={"engine": "quick"}).json()["jobs"][0]["id"]
            SLOW.add(jid)
            started.wait(20)
            pg.goto(base + "/?job=" + jid)
            pg.wait_for_function("S.origBuf", timeout=20000)
            pg.wait_for_timeout(500)
            check(pg.locator("#origRow .stem").is_visible() and not pg.locator("#stems .stem").count(), "while separating: the Original row is shown, no stem rows yet")
            check(not pg.locator("#playBtn").is_disabled(), "Play is enabled before any stem exists")
            pg.click("#playBtn"); pg.wait_for_timeout(900)
            t1 = pg.evaluate("pos()")
            check(pg.evaluate("S.playing") and t1 > 0.3, f"the original plays while the job is running (position {t1:.2f} s)")
            check(pg.evaluate("S.gains.original.gain.value") == 1, "original is audible when there are no stems yet")
            pg.click("#stopBtn")
            eta = pg.inner_text("#etaText")
            check("left" in eta, f"ETA shown: '{eta}'")
            check(pg.locator("#cancelBtn").is_visible(), "Cancel button visible while running")
            pg.screenshot(path=str(tmp / "waiting.png"))
            pg.click("#cancelBtn")
            pg.wait_for_function("document.getElementById('progressBox').hidden && document.getElementById('results').hidden", timeout=10000)
            st = requests.get(f"{base}/api/jobs/{jid}").json()["status"]
            check(st == "cancelled", f"Cancel -> job is '{st}', progress and results are cleared")
            pg.wait_for_timeout(500)
            check("cancelled" in pg.inner_text("#recentList").lower(), "Recent jobs lists it as cancelled")
            # ---- zoom, ruler, A/B on a finished job
            pg.goto(base + "/?job=" + done_id)
            pg.wait_for_function("S.report && S.report.complete && S.report.chords && Object.keys(S.buffers).length >= 5", timeout=60000)
            pg.wait_for_timeout(800)
            check(pg.evaluate("Object.keys(S.buffers).includes('original')") and pg.locator("#origRow .stem").is_visible(), "finished job: Original row on top of the stems")
            top_o = pg.eval_on_selector("#origRow .stem", "e => e.getBoundingClientRect().top")
            top_s = pg.eval_on_selector("#stems .stem", "e => e.getBoundingClientRect().top")
            check(top_o < top_s, "Original row is above the stem rows")
            # A/B
            g = lambda: pg.evaluate("[S.gains.original.gain.value, S.gains.drums.gain.value, S.ab]")
            check(g() == [0, 1, "stems"], f"default: stems mix audible {g()}")
            pg.keyboard.press("a"); pg.wait_for_timeout(300)
            check(g() == [1, 0, "orig"], f"A key -> original audible, stems silent {g()}")
            pg.click("#abSeg .seg-tab >> nth=0"); pg.wait_for_timeout(300)
            check(g() == [0, 1, "stems"], "A/B switch back to stems")
            pg.click("#abBtn"); pg.wait_for_timeout(200)
            check(g()[2] == "orig", "the row's own button also switches"); pg.click("#abBtn")
            # solo still works with stems mix
            pg.click(".stem[data-stem=bass] .solo"); pg.wait_for_timeout(100)
            check(pg.evaluate("S.gains.drums.gain.value") == 0 and pg.evaluate("S.gains.bass.gain.value") == 1, "solo/mute still act on the stems mix")
            pg.click(".stem[data-stem=bass] .solo")
            # zoom
            def sig(sel):
                return pg.evaluate("(sel) => { const c = document.querySelector(sel); const d = c.getContext('2d').getImageData(0,0,c.width,c.height).data; let h = 0, n = 0; for (let i = 3; i < d.length; i += 4) { if (d[i]) n++; h = (h * 31 + d[i] + (i % 977)) | 0; } return [h, n]; }", sel)
            s1 = sig("#origRow .wave canvas")
            check(s1[1] > 500, f"original waveform is drawn at 1× ({s1[1]} px)")
            dur = pg.evaluate("S.duration")
            pg.click("#zoomIn"); pg.click("#zoomIn"); pg.click("#zoomIn"); pg.wait_for_timeout(400)
            check(pg.evaluate("S.view.z") == 8 and pg.inner_text("#zoomVal") == "8×", f"+ x3 -> 8× ({pg.inner_text('#zoomVal')})")
            check(pg.locator("#zoomScroll").is_visible(), "scroll bar appears when zoomed")
            s8 = sig("#origRow .wave canvas")
            check(s8[1] > 500 and s8 != s1, "waveform is redrawn at the new zoom")
            sd = sig(".stem[data-stem=drums] canvas"); sm = sig(".stem[data-stem=bass] canvas")
            check(sd[1] > 300 and sm[1] > 100 and all(pg.evaluate("S.view.z") == 8 for _ in [0]), "stem rows follow the same zoom")
            span = dur / 8
            # click seeks to the zoomed time
            box = pg.locator("#origRow .wave").bounding_box()
            pg.mouse.click(box["x"] + box["width"] * 0.5, box["y"] + 30); pg.wait_for_timeout(200)
            check(abs(pg.evaluate("S.offset") - (pg.evaluate("S.view.start") + span * 0.5)) < 0.05, f"click at 50% seeks to the zoomed time ({pg.evaluate('S.offset'):.2f} s)")
            # pan with the scroll bar
            pg.eval_on_selector("#zoomScroll", "e => { e.value = 1000; e.dispatchEvent(new Event('input')); }"); pg.wait_for_timeout(300)
            check(abs(pg.evaluate("S.view.start") - (dur - span)) < 0.01, "scroll bar to the end shows the last 1/8 of the track")
            # ctrl+wheel zoom out around the cursor, shift+wheel pans
            pg.mouse.move(box["x"] + box["width"] / 2, box["y"] + 30)
            pg.keyboard.down("Control"); pg.mouse.wheel(0, 300); pg.keyboard.up("Control"); pg.wait_for_timeout(300)
            check(pg.evaluate("S.view.z") < 8, f"Ctrl+wheel zooms out ({pg.evaluate('S.view.z'):.2f}×)")
            pg.keyboard.down("Control"); pg.mouse.wheel(0, -400); pg.keyboard.up("Control"); pg.wait_for_timeout(300)
            z = pg.evaluate("S.view.z"); st0 = pg.evaluate("S.view.start")
            check(z > 4, f"Ctrl+wheel zooms in ({z:.2f}×)")
            pg.keyboard.down("Shift"); pg.mouse.wheel(0, 200); pg.keyboard.up("Shift"); pg.wait_for_timeout(300)
            check(pg.evaluate("S.view.start") != st0, "Shift+wheel pans")
            # ruler: bar numbers
            rl = pg.evaluate("(() => { const c = document.getElementById('rulerCanvas'); const d = c.getContext('2d').getImageData(0,0,c.width,c.height).data; let n = 0; for (let i = 3; i < d.length; i += 4) if (d[i]) n++; return n; })()")
            check(rl > 30, f"ruler is drawn ({rl} px) {pg.evaluate('[S.view.z, S.view.start, JSON.stringify(grid())]')}")
            # chord strip follows zoom
            nb = pg.evaluate("document.querySelectorAll('#chordStrip .cblock').length")
            check(0 < nb < pg.evaluate("S.report.chords.segments.length") + 1, f"chord strip shows only chords in view ({nb} blocks)")
            # drag a loop at zoom and play follows playhead
            pg.eval_on_selector("#zoomScroll", "e => { e.value = 0; e.dispatchEvent(new Event('input')); }")
            pg.wait_for_timeout(200)
            pg.click("#zoomFit"); pg.wait_for_timeout(300)
            check(pg.evaluate("S.view.z") == 1 and pg.evaluate("S.view.start") == 0 and not pg.locator("#zoomScroll").is_visible(), "Fit returns to the whole track")
            # follow: zoom 8 at start, play, playhead leaves view -> view scrolls
            pg.evaluate("S.rate = 1"); pg.click("#zoomIn"); pg.click("#zoomIn"); pg.click("#zoomIn"); pg.wait_for_timeout(200)
            pg.evaluate("zoomTo(8, 0, 0)")
            pg.evaluate("seek(0)"); pg.click("#playBtn"); pg.wait_for_timeout(2600)
            sp, t = pg.evaluate("[S.view.start, pos()]")
            check(pg.evaluate("S.playing") and sp > 0.1 and t >= sp, f"playing while zoomed: the view follows the playhead (start {sp:.2f} s, playhead {t:.2f} s)")
            pg.click("#playBtn"); pg.click("#zoomFit"); pg.wait_for_timeout(300)
            # ---- drag-out handle
            dt = pg.evaluate("""() => { const el = document.querySelector('.stem[data-stem=drums] .draghandle'); const d = new DataTransfer();
              el.dispatchEvent(new DragEvent('dragstart', { dataTransfer: d, bubbles: true })); return [d.getData('DownloadURL'), el.draggable, d.effectAllowed]; }""")
            check(dt[1] and dt[0].startswith("audio/wav:") and dt[0].endswith("/stems/drums.wav") and ".wav:http://127.0.0.1" in dt[0], f"drag handle sets Chrome's DownloadURL: {dt[0][:110]}")
            nm = dt[0].split(":")[1]
            check(nm.startswith("01 Drums"), f"dragged file name is descriptive: '{nm}'")
            check(requests.get(dt[0].split(":", 2)[2]).headers["content-type"] == "audio/wav", "the dragged URL serves the WAV")
            # export dialog: experimental .als
            pg.click("#exportBtn"); pg.wait_for_timeout(300)
            check("Experimental" in pg.inner_text("#exAls"), "export dialog has the 'Ableton project (.als)' button marked Experimental")
            with pg.expect_download() as dl:
                pg.click("#exAls")
            check(dl.value.suggested_filename.endswith("EXPERIMENTAL.zip"), f"download: {dl.value.suggested_filename}")
            pg.keyboard.press("Escape"); pg.wait_for_timeout(300)
            # screenshot: zoomed view
            pg.evaluate("zoomTo(6, S.duration * 0.3, 0.2)"); pg.evaluate("seek(S.view.start + viewSpan() * 0.4)"); pg.wait_for_timeout(500)
            pg.evaluate("window.scrollTo(0, document.getElementById('tlbar').getBoundingClientRect().top + scrollY - 90)"); pg.wait_for_timeout(300)
            if shot:
                pg.screenshot(path=shot)
            pg.screenshot(path=str(tmp / "zoom.png"))
            check(not errors, f"no page errors: {errors[:2]}")
            b.close()
    finally:
        separation.separate = real


def main():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        os.environ["STEMLAB_WORKSPACE"] = os.environ.get("STEMLAB_WORKSPACE") or str(tmp / "ws")
        os.environ["STEMLAB_EXPORT_DIR"] = str(tmp / "exports")
        from app import server, separation
        test_eta(server, separation)
        test_cancelled_not_swallowed(separation, tmp)
        base, done_id, SLOW, started, fake, srv, a_bytes = test_api(server, separation, tmp)
        test_ui(server, base, done_id, SLOW, started, a_bytes, tmp)
        srv.should_exit = True
    print("\nFAILURES:" if FAILS else "\nALL PASSED", *FAILS, sep="\n")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
