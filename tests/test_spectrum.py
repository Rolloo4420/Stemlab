"""Spectrum analyser on the Original mix row: follows what is heard (solo, mute, A/B), can be hidden, choice persists."""
import os, sys, tempfile, threading, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
FAILS = []
def check(c, m):
    print(("PASS " if c else "FAIL ") + m)
    if not c: FAILS.append(m)

# loudest FFT bin right now (dB); silence is -inf, reported as -999
LEVEL = "(() => { const d = new Float32Array(S.analyser.frequencyBinCount); S.analyser.getFloatFrequencyData(d); return Math.max(-999, d.reduce((m, v) => Math.max(m, v), -999)); })()"
# canvas pixels that are clearly drawn: the curve's line and fill (the grid and labels alone cover far fewer)
INK = "(() => { const c = S.spec.canvas, d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0; for (let i = 3; i < d.length; i += 4) if (d[i]) n++; return n / (c.width * c.height); })()"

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
        port = 8799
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
            pg = b.new_page(viewport={"width": 1400, "height": 1000})
            errs = []; pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.on("console", lambda m: m.type == "error" and errs.append(m.text))
            def ready():
                pg.wait_for_function("S.report && S.report.complete && S.stemsAllLoaded && S.origBuf && !document.querySelector('#playBtn').disabled", timeout=60000)
                pg.wait_for_timeout(500)
            pg.goto(base + "/?job=" + jid); ready()
            canvas = pg.locator("#origRow #spectrum canvas")
            label = lambda: pg.locator("#spectrumLabel").inner_text()
            check(canvas.is_visible() and canvas.bounding_box()["height"] >= 60, "spectrum strip is shown in the Original row")
            idle = pg.evaluate(INK)
            check(0 < idle < 0.05 and label() == "Stems mix", f"before playing: grid only ({idle:.3f}), label Stems mix")
            pg.locator("#playBtn").click(); pg.wait_for_timeout(1500)
            playing = pg.evaluate(INK)
            check(playing > 0.1, f"playing: curve drawn ({playing:.3f})")
            mix = pg.evaluate(LEVEL)
            check(mix > -60, f"playing: analyser has signal ({mix:.1f} dB)")

            sb = lambda k: pg.locator(f'#stems .stem[data-stem="{k}"] .btn.solo')
            mb = lambda k: pg.locator(f'#stems .stem[data-stem="{k}"] .btn.mute')
            sb("bass").click(); pg.wait_for_timeout(1000)
            check(label() == "Solo: Bass", f"solo label ({label()})")
            lv = pg.evaluate(LEVEL)
            check(lv > -60, f"soloed stem reaches the analyser ({lv:.1f} dB)")
            sb("drums").click(modifiers=["Control"]); pg.wait_for_timeout(300)
            check(label() == "Solo: Drums + Bass", f"two solos ({label()})")
            sb("drums").click(modifiers=["Control"])

            mb("bass").click(); pg.wait_for_timeout(2500)
            lv = pg.evaluate(LEVEL); shown = pg.evaluate("Math.max(...S.spec.level)")
            check(lv < -90 and shown <= -89, f"soloed + muted: silence ({lv:.1f} dB, shown {shown:.1f})")
            mb("bass").click(); pg.wait_for_timeout(600)
            check(pg.evaluate(LEVEL) > -60, "unmuted: signal back")
            pg.evaluate("S.ui.bass.vol = 0; applyGains()"); pg.wait_for_timeout(2000)
            check(pg.evaluate(LEVEL) < -90, "volume 0 on the soloed stem: silence")
            pg.evaluate("S.ui.bass.vol = 1; applyGains()")

            pg.keyboard.press("a"); pg.wait_for_timeout(1000)
            check(label() == "Original" and pg.evaluate(LEVEL) > -60, f"A/B: Original ({label()})")
            pg.keyboard.press("a"); pg.wait_for_timeout(300)
            check(label() == "Solo: Bass", f"back to the stems mix keeps the solo label ({label()})")
            sb("bass").click()
            check(label() == "Stems mix", "solo off: Stems mix")

            pg.evaluate("S.metro.gain.gain.value = 1; for (const k in S.ui) if (k !== 'original') S.ui[k].mute = true; applyGains(); S.metro.on = true; metroStart()")
            pg.wait_for_timeout(2000)
            check(pg.evaluate(LEVEL) < -90, "everything muted, metronome on: the click is not in the spectrum")
            pg.evaluate("S.metro.on = false; metroStop(); for (const k in S.ui) S.ui[k].mute = false; applyGains()")

            pg.wait_for_timeout(500)
            pg.locator("#playBtn").click(); pg.wait_for_timeout(9000)
            check(pg.evaluate("S.spec.active") is False and pg.evaluate(INK) < 0.05, "paused: decays to an empty grid")
            pg.evaluate("() => { window.__n = 0; const g = HTMLCanvasElement.prototype.getContext; HTMLCanvasElement.prototype.getContext = function (...a) { if (this === S.spec.canvas) window.__n++; return g.apply(this, a); }; }")
            pg.wait_for_timeout(500)
            check(pg.evaluate("window.__n") == 0, "paused: stops redrawing")

            # a new audio context (another song / reload of the audio) gets its own analyser
            pg.evaluate("loadAudio(S.info)"); ready()
            pg.locator("#playBtn").click(); pg.wait_for_timeout(1200)
            check(pg.evaluate(INK) > 0.1 and pg.evaluate("S.spec.analyser === S.analyser"), "after initCtx runs again the new analyser is drawn")
            pg.locator("#playBtn").click()

            btn = pg.locator("#spectrumBtn")
            check("on" in btn.get_attribute("class").split(), "Spectrum button is on by default")
            btn.click()
            check(not canvas.is_visible() and btn.get_attribute("aria-pressed") == "false", "button hides the strip")
            pg.reload(); ready()
            check(not canvas.is_visible() and pg.evaluate("localStorage.getItem('stemlab.spectrum')") == "0", "hidden setting survives a reload")
            btn.click()
            check(canvas.is_visible() and pg.evaluate(INK) >= 0, "button shows it again")
            check(not errs, f"no page errors {errs}")
            b.close()
        srv.should_exit = True
    print("ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)

if __name__ == "__main__":
    main()
