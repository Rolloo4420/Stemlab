"""Solo: exclusive, Ctrl/Cmd+click adds, solo/mute from Original mode returns to stems, old jobs (no original) can't pick Original."""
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
        port = 8798
        srv = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="warning"))
        threading.Thread(target=srv.run, daemon=True).start(); time.sleep(1.5)
        base = f"http://127.0.0.1:{port}"
        wav = tmp / "t.wav"; make_track(wav, dur=12.0)
        ids = []
        for _ in range(2):
            ids.append(requests.post(base + "/api/jobs", files={"files": ("t.wav", wav.read_bytes())}, data={"engine": "quick"}).json()["jobs"][0]["id"])
        for jid in ids:
            for _ in range(480):
                if requests.get(f"{base}/api/jobs/{jid}").json()["status"] in ("done", "error"): break
                time.sleep(0.25)
        jid, old = ids
        # simulate a pre-v1.1 job: the uploaded file is gone
        Path(server.JOBS[old]["input"]).unlink()
        check(requests.get(f"{base}/api/jobs/{old}").json()["has_original"] is False, "old job reports has_original false")
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            b = p.chromium.launch(executable_path=chrome, args=["--no-sandbox"])
            pg = b.new_page(viewport={"width": 1400, "height": 1000})
            errs = []; pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(base + "/?job=" + jid)
            pg.wait_for_function("S.report && S.report.complete && Object.keys(S.buffers).length >= 5", timeout=60000)
            pg.wait_for_timeout(500)
            sts = pg.evaluate("Object.keys(S.ui).filter(k => k !== 'original' && document.querySelector(`#stems .stem[data-stem='${k}'] .btn.solo`))")
            a, c = sts[0], sts[1]
            gv = lambda k: pg.evaluate(f"S.gains['{k}'].gain.value")
            sb = lambda k: pg.locator(f'#stems .stem[data-stem="{k}"] .btn.solo')
            check("Ctrl+click" in sb(a).get_attribute("title"), "S tooltip explains Ctrl/Cmd+click")
            sb(a).click(); sb(c).click()
            check(gv(a) == 0 and gv(c) > 0 and all(gv(k) == 0 for k in sts if k != c), "solo is exclusive: second S replaces the first")
            check("on" not in (sb(a).get_attribute("class") or "").split() and "on" in sb(c).get_attribute("class").split(), "S button lights follow")
            sb(a).click(modifiers=["Control"])
            check(gv(a) > 0 and gv(c) > 0 and all(gv(k) == 0 for k in sts if k not in (a, c)), "Ctrl+click adds to the solo set")
            sb(a).click(modifiers=["Control"])
            check(gv(a) == 0 and gv(c) > 0, "Ctrl+click on a soloed track removes it")
            sb(c).click()
            check(all(gv(k) > 0 for k in sts if pg.evaluate(f"!S.ui['{k}'].mute")), "clicking the only active S turns solo off")
            # from Original mode
            pg.keyboard.press("a"); pg.wait_for_timeout(200)
            check(pg.evaluate("S.ab") == "orig" and gv("original") == 1, "A switches to Original")
            sb(a).click(); pg.wait_for_timeout(200)
            check(pg.evaluate("S.ab") == "stems" and gv("original") == 0 and gv(a) > 0 and gv(c) == 0, "solo from Original -> stems mix, only that track")
            check(pg.locator("#abSeg .seg-tab[aria-selected=true]").inner_text() == "Stems mix", "segmented control shows Stems mix")
            pg.keyboard.press("a"); pg.wait_for_timeout(200)
            pg.locator(f'#stems .stem[data-stem="{c}"] .btn.mute').click(); pg.wait_for_timeout(200)
            check(pg.evaluate("S.ab") == "stems" and gv("original") == 0, "mute from Original -> stems mix")
            # old job
            pg.goto(base + "/?job=" + old)
            pg.wait_for_function("S.report && S.report.complete && Object.keys(S.buffers).length >= 5 && S.hasOrig === false", timeout=60000)
            pg.wait_for_timeout(400)
            tab = pg.locator("#abSeg .seg-tab").nth(1)
            check(tab.is_disabled() and "split again" in (tab.get_attribute("data-tip") or ""), "old job: Original option disabled with tooltip")
            pg.keyboard.press("a"); pg.wait_for_timeout(200)
            sts2 = pg.evaluate("Object.keys(S.gains)")
            check(pg.evaluate("S.ab") == "stems" and any(pg.evaluate(f"S.gains['{k}'].gain.value") > 0 for k in sts2), "old job: A key does nothing, stems stay audible")
            pg.evaluate("S.ab='orig'; applyGains()")
            check(any(pg.evaluate(f"S.gains['{k}'].gain.value") > 0 for k in sts2), "old job: even forced 'orig' never plays silence")
            check(not errs, f"no page errors {errs}")
            b.close()
        srv.should_exit = True
    print("\nFAILURES:" if FAILS else "\nALL PASSED", *FAILS, sep="\n")
    sys.exit(1 if FAILS else 0)
if __name__ == "__main__":
    main()
