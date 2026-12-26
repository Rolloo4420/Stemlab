"""Hear a chord: a click on a chord block while paused sounds it and lights its keys; never while the song plays."""
import os, sys, tempfile, threading, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
FAILS = []
def check(c, m):
    print(("PASS " if c else "FAIL ") + m)
    if not c: FAILS.append(m)

# loudest sample of the chord's own output (tapped off its gain node)
TAP = "(() => { const c = S.chordNow; window.__an = c.ctx.createAnalyser(); c.out.connect(window.__an); })()"
PEAK = "(() => { const d = new Float32Array(window.__an.fftSize); window.__an.getFloatTimeDomainData(d); return d.reduce((m, v) => Math.max(m, Math.abs(v)), 0); })()"

def main():
    chrome = os.environ.get("STEMLAB_CHROME", "/usr/bin/google-chrome")
    if not Path(chrome).exists():
        print("SKIP (no Chrome)"); return
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        os.environ["STEMLAB_WORKSPACE"] = os.environ.get("STEMLAB_WORKSPACE") or str(tmp / "ws")
        os.environ["STEMLAB_EXPORT_DIR"] = str(tmp / "exports")
        import requests, uvicorn
        from app import server
        from synth import make_track
        port = 8797
        srv = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="warning"))
        threading.Thread(target=srv.run, daemon=True).start(); time.sleep(1.5)
        base = f"http://127.0.0.1:{port}"
        wav = tmp / "t.wav"; make_track(wav, dur=20.0)
        jid = requests.post(base + "/api/jobs", files={"files": ("t.wav", wav.read_bytes())}, data={"engine": "quick"}).json()["jobs"][0]["id"]
        for _ in range(480):
            if requests.get(f"{base}/api/jobs/{jid}").json()["status"] in ("done", "error"): break
            time.sleep(0.25)
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            b = p.chromium.launch(executable_path=chrome, args=["--no-sandbox", "--autoplay-policy=no-user-gesture-required"])
            pg = b.new_page(viewport={"width": 1400, "height": 1000}, device_scale_factor=2)
            errs = []; pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.on("console", lambda m: m.type == "error" and errs.append(m.text))
            def ready():
                pg.wait_for_function("S.report && S.report.complete && S.stemsAllLoaded && S.origBuf && !document.querySelector('#playBtn').disabled", timeout=60000)
                pg.wait_for_timeout(800)
            pg.goto(base + "/?job=" + jid); ready()
            plays = lambda: pg.evaluate("S.chordPlays || 0")
            label = pg.locator("#chordKeysLbl")
            block = lambda i: pg.locator("#chordStrip .cblock").nth(i)
            keys = lambda: pg.locator("#scalePiano").inner_html()
            check(pg.locator("#chordSoundSeg .seg-tab").all_inner_texts() == ["Piano", "Pad", "Pluck"], "chord sound: Piano / Pad / Pluck")
            check(pg.locator("#chordVol").is_visible() and pg.locator("#chordVol").input_value() == "0.6", "chord volume slider, default 0.6")
            check(not label.is_visible() and plays() == 0, "nothing shown or played before a click")
            normal = keys()

            check(block(1).inner_text().strip() == "F", f"second block is F ({block(1).inner_text()})")
            block(1).click()
            pg.evaluate(TAP); pg.wait_for_timeout(150)
            check(pg.evaluate(PEAK) > 0.02, "the chord makes sound")
            check(plays() == 1, f"paused click plays once ({plays()})")
            v = pg.evaluate("S.chordVoicing")
            check({m % 12 for m in v} == {5, 9, 0} and min(v) == 41 and max(v) <= 71, f"F A C voicing with bass root ({v})")
            check(label.is_visible() and "F A C" in label.inner_text().replace("\n", " ") and keys() != normal, f"keys and label shown ({label.inner_text() if label.is_visible() else ''})")
            check(pg.evaluate("!S.playing"), "still paused")

            shot = os.environ.get("STEMLAB_SHOT")
            if shot:
                pg.wait_for_timeout(500)
                pg.evaluate("document.querySelector('#hero').scrollIntoView()"); pg.wait_for_timeout(400)
                a, z = pg.locator("#hero").bounding_box(), pg.locator("#harmony").bounding_box()
                pg.screenshot(path=shot, clip={"x": 0, "y": max(0, a["y"] - 12), "width": 1400, "height": z["y"] + z["height"] - a["y"] + 24})

            bb = block(2).bounding_box()
            pg.mouse.move(bb["x"] + 5, bb["y"] + bb["height"] / 2); pg.mouse.down()
            pg.mouse.move(bb["x"] + bb["width"] - 5, bb["y"] + bb["height"] / 2, steps=5); pg.mouse.up()
            check(plays() == 1, "a drag sets the loop without playing a chord")
            pg.locator("#loopClear").click()

            pg.locator("#chordSoundSeg .seg-tab", has_text="Pad").click()
            pg.reload(); ready()
            sel = pg.locator('#chordSoundSeg .seg-tab[aria-selected="true"]').inner_text()
            check(sel == "Pad" and pg.evaluate("S.chordSound") == "pad", f"Pad still selected after reload ({sel})")
            pg.locator("#chordVol").fill("0.3")
            check(pg.evaluate("localStorage.getItem('stemlab.chordvol')") == "0.3", "volume saved")
            for sound in ("Pad", "Pluck", "Piano"):
                pg.locator("#chordSoundSeg .seg-tab", has_text=sound).click()
                n = plays(); block(1).click()
                pg.evaluate(TAP); pg.wait_for_timeout(250)
                check(plays() == n + 1 and pg.evaluate(PEAK) > 0.005, f"{sound} sounds")

            check(label.is_visible(), "chord shown before playing")
            pg.locator("#playBtn").click(); pg.wait_for_timeout(500)
            check(not label.is_visible() and pg.evaluate("S.playing && S.chordNow === null"), "playing: chord stopped, label hidden")
            check(keys() == normal, "playing: the scale keyboard is back")
            n = plays(); block(1).click(); pg.wait_for_timeout(300)
            check(plays() == n and not label.is_visible() and pg.evaluate("S.playing"), "click while playing only seeks, no chord")
            pg.locator("#playBtn").click()
            check(not errs, f"no page errors {errs}")
            b.close()
        srv.should_exit = True
    print("ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)

if __name__ == "__main__":
    main()
