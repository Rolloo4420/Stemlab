"""Notes legend "?" button: toggles inline legend (aria-expanded, Esc closes); chord strip has one too. Screenshot -> STEMLAB_SHOT or default."""
import os, sys, tempfile, threading, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
FAILS = []
def check(c, m):
    print(("PASS " if c else "FAIL ") + m)
    if not c: FAILS.append(m)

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
        wav = tmp / "t.wav"; make_track(wav, dur=12.0)
        jid = requests.post(base + "/api/jobs", files={"files": ("t.wav", wav.read_bytes())}, data={"engine": "quick"}).json()["jobs"][0]["id"]
        for _ in range(480):
            if requests.get(f"{base}/api/jobs/{jid}").json()["status"] in ("done", "error"): break
            time.sleep(0.25)
        from playwright.sync_api import sync_playwright
        shot = os.environ.get("STEMLAB_SHOT") or "/mnt/project-files/stemlab/screenshot_legend.png"
        with sync_playwright() as p:
            b = p.chromium.launch(executable_path=chrome, args=["--no-sandbox"])
            pg = b.new_page(viewport={"width": 1400, "height": 1000})
            errs = []; pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(base + "/?job=" + jid)
            pg.wait_for_selector(".summary .help-btn", timeout=30000)
            btn = pg.locator(".summary .help-btn").first
            lg = pg.locator("#" + btn.get_attribute("aria-controls"))
            check(btn.get_attribute("aria-expanded") == "false" and not lg.is_visible(), "legend closed by default")
            btn.click()
            check(btn.get_attribute("aria-expanded") == "true" and lg.is_visible(), "click opens legend")
            txt = lg.inner_text()
            check("Note chips" in txt and "Amber" in txt and "MIDI" in txt, "legend has the explanation text")
            check(pg.locator(".legend").count() == 0, "old duplicate one-line legend removed")
            pg.screenshot(path=shot)
            pg.keyboard.press("Escape")
            check(btn.get_attribute("aria-expanded") == "false" and not lg.is_visible(), "Esc closes legend")
            btn.click(); btn.click()
            check(not lg.is_visible(), "button toggles closed")
            cb = pg.locator("#chordHelpBtn")
            check(cb.count() == 1, "chord strip has a ? button")
            cb.click()
            check(pg.locator("#chordHelp").is_visible() and "bar numbers" in pg.inner_text("#chordHelp"), "chord hint opens")
            check(not errs, f"no page errors {errs}")
            b.close()
        srv.should_exit = True
    print("\nFAILURES:" if FAILS else "\nALL PASSED", *FAILS, sep="\n")
    sys.exit(1 if FAILS else 0)
if __name__ == "__main__":
    main()
