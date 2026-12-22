"""v1.2 tests (updated for v1.3): Pad vs Chords, fixed list of 8 stems, drum split rows,
vocals Lead / Backing (approximate fallback sums to the vocals), solo / mute on nested parts.
Run: python tests/test_v12.py   (STEMLAB_CHROME overrides /usr/bin/google-chrome; UI tests skip if absent;
STEMLAB_SCREENSHOT=<png> saves a screenshot of the stem list with the drums split open)"""
import io
import os
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
FAILS = []
SR = 44100


def check(c, m):
    print(("PASS " if c else "FAIL ") + m)
    if not c:
        FAILS.append(m)


def corr(a, b):
    a = a.astype(np.float64) - a.mean()
    b = b.astype(np.float64) - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-20))


def tone(f, n, amp=1.0):
    t = np.arange(n) / SR
    return amp * (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * 2 * f * t))


# ------------------------------------------------------------------------------------------------ Pad vs Chords
def test_pad_chords(separation):
    dur = 12.0
    n = int(dur * SR)
    pad = np.zeros(n)
    for f in (329.6, 415.3, 493.9):                       # E4 G#4 B4 held for the whole track
        pad += tone(f, n, 0.12)
    stabs = np.zeros(n)
    L = int(0.18 * SR)
    env = np.exp(-np.arange(L) / SR * 18)
    for k in range(int(dur / 0.5) - 1):                   # A major stab every half second
        i = int(k * 0.5 * SR) + 2000
        for f in (440.0, 554.4, 659.3):
            stabs[i:i + L] += tone(f, L, 0.25) * env
    z = np.zeros((2, n), np.float32)
    music = np.stack([pad + stabs] * 2).astype(np.float32)
    out = separation.derive_stems(z, z, music, z, lambda p, s: None)
    check(set(out) == {"drums", "bass", "midbass", "pad", "chords", "melody", "vocals", "sfx"}, f"derive_stems keys without guitar/piano: {sorted(out)}")
    cp, cc = corr(out["pad"][0], pad), corr(out["chords"][0], stabs)
    check(cp > 0.7, f"Pad follows the sustained notes (correlation {cp:.2f})")
    check(cc > 0.7, f"Chords follow the stabs (correlation {cc:.2f})")
    check(corr(out["pad"][0], stabs) < 0.5 and corr(out["chords"][0], pad) < 0.5, "Pad does not carry the stabs, Chords not the pad")
    en = lambda a: float(np.mean(a.astype(np.float64) ** 2))
    check(en(out["pad"]) > en(out["melody"]), "sustained energy lands in Pad, not Melody")


# ------------------------------------------------------------------------------------------------ list: always 8 stems
def test_fixed_list(analysis):
    n = 4 * SR
    rng = np.random.default_rng(1)
    loud = lambda: (rng.standard_normal((2, n)) * 0.1).astype(np.float32)
    stems = {sid: loud() for sid in ("drums", "bass", "pad", "melody", "vocals")}
    for sid in ("chords", "midbass", "sfx"):
        stems[sid] = np.zeros((2, n), np.float32)
    levels = {k: float(20 * np.log10(np.sqrt(np.mean(v.astype(np.float64) ** 2)) + 1e-12)) for k, v in stems.items()}
    rep = analysis.base_stem_reports(stems, levels)
    ids = [r["id"] for r in rep["stems"]]
    check(ids == ["drums", "bass", "midbass", "pad", "chords", "melody", "vocals", "sfx"], f"all 8 stems, fixed order: {ids}")
    quiet = {r["id"] for r in rep["stems"] if r["quiet"]}
    check(quiet == {"chords", "midbass", "sfx"}, f"silent stems are flagged quiet, not hidden: {sorted(quiet)}")
    check([r["index"] for r in rep["stems"]] == list(range(1, 9)), "numbering is fixed (1..8)")


# ------------------------------------------------------------------------------------------------ vocals fallback
def test_vocal_approx(separation):
    n = 6 * SR
    centre = tone(440.0, n, 0.25)
    wide = tone(660.0, n, 0.2)
    v = np.stack([centre + wide, centre - wide]).astype(np.float32)
    parts = separation.vocal_parts_approx(v)
    err = float(np.abs(parts["lead"] + parts["backing"] - v).max())
    check(err < 1e-4, f"approximate Lead + Backing == Vocals (max error {err:.1e})")
    cl, cb = corr(parts["lead"][0], centre), corr(parts["backing"][0], wide)
    check(cl > 0.9 and cb > 0.8, f"lead = centred voice ({cl:.2f}), backing = wide one ({cb:.2f})")


# ------------------------------------------------------------------------------------------------ stubbed Demucs
def fake_demucs_factory(y):
    n = y.shape[1]
    t = np.arange(n) / SR
    c = 0.25 * np.sin(2 * np.pi * 440 * t)
    w = 0.2 * np.sin(2 * np.pi * 660 * t)

    def fake(model_name, wav, shifts, progress, lo, hi, warn=None, overlap=0.25):
        yy = wav.numpy()
        progress(hi, "stub")
        src = {"drums": 0.5 * yy, "bass": 0.2 * yy, "other": 0.3 * yy, "vocals": np.stack([c + w, c - w]),
               "guitar": np.stack([0.2 * np.sin(2 * np.pi * 330 * t)] * 2), "piano": 1e-5 * yy}      # guitar present, piano silent
        return {k: v.astype(np.float32) for k, v in src.items()}
    return fake


def main():
    from app import analysis, separation
    test_pad_chords(separation)
    test_fixed_list(analysis)
    test_vocal_approx(separation)
    chrome = os.environ.get("STEMLAB_CHROME", "/usr/bin/google-chrome")
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        os.environ["STEMLAB_WORKSPACE"] = str(tmp / "ws")
        os.environ["STEMLAB_EXPORT_DIR"] = str(tmp / "exports")
        import requests, uvicorn
        from app import neural, server
        from synth import make_track
        wav = tmp / "t.wav"
        make_track(wav, dur=12.0)
        y = separation.load_audio(wav)
        fake = fake_demucs_factory(y)
        separation._scnet_run = lambda size, mix, progress, lo, hi, warn=None: fake("htdemucs", __import__("torch").from_numpy(mix), 1, progress, lo, hi)
        server.WORKER_HOOK = "hooks:stub_demucs"                          # the server's jobs run in their own process
        neural.package_available = lambda: False                          # vocals split: approximate fallback, no download
        out = tmp / "stems"
        levels, used, _ = separation.separate(wav, out, "demucs", lambda p, s: None, lambda m: None, "fast")
        check(used == "demucs" and (out / "07_vocals.wav").exists() and len(list(out.glob("*.wav"))) == 8, "Demucs run writes the 8 stems, no guitar / piano")
        stems = analysis.load_stems(out)
        rep = analysis.base_stem_reports(stems, levels, {}, out)
        by = {r["id"]: r for r in rep["stems"]}
        check(by["pad"]["file"] == "04_pad.wav" and by["chords"]["file"] == "05_chords.wav", "pad / chords files")
        o2 = tmp / "stems_q"
        separation.separate(wav, o2, "quick", lambda p, s: None, lambda m: None)
        check(len(analysis.load_stems(o2)) == 8, "Quick engine: the same 8 stems")
        if not Path(chrome).exists():
            print("SKIP UI (no Chrome)")
            finish()
            return
        port = 8801
        srv = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="warning"))
        threading.Thread(target=srv.run, daemon=True).start()
        time.sleep(1.5)
        base = f"http://127.0.0.1:{port}"
        jid = requests.post(base + "/api/jobs", files={"files": ("t.wav", wav.read_bytes())}, data={"engine": "demucs", "drum_parts": "band"}).json()["jobs"][0]["id"]
        for _ in range(900):
            j = requests.get(f"{base}/api/jobs/{jid}").json()
            if j["status"] in ("done", "error"):
                break
            time.sleep(0.25)
        check(j["status"] == "done", f"stubbed Demucs job finishes: {j['status']} {j.get('error')}")
        info = j["stems_info"]
        live = [s["id"] for s in info["stems"]]
        check(live == ["drums", "bass", "midbass", "pad", "chords", "melody", "vocals", "sfx"], f"stems_info: the 8 stems ({live})")
        r = requests.post(f"{base}/api/jobs/{jid}/split/vocals").json()
        for _ in range(300):
            if r["status"] != "running":
                break
            time.sleep(0.2)
            r = requests.get(f"{base}/api/jobs/{jid}/split/vocals").json()
        check(r["status"] == "done" and r["method"] == "approx", f"vocal split falls back to the approximate method: {r['status']} / {r.get('method')}")
        d = server.WORKSPACE / jid / "stems"
        v, _ = sf.read(str(d / separation.STEM_FILES["vocals"]), dtype="float32", always_2d=True)
        a, _ = sf.read(str(d / "vocals" / "lead.wav"), dtype="float32", always_2d=True)
        b, _ = sf.read(str(d / "vocals" / "backing.wav"), dtype="float32", always_2d=True)
        check(float(np.abs(a + b - v).max()) < 1e-4, "Lead + Backing files sum to the vocals stem on disk")
        info2 = requests.get(f"{base}/api/jobs/{jid}").json()["stems_info"]
        check({x["id"] for x in info2["sub_stems"] if x["parent"] == "vocals"} == {"lead", "backing"}, "stems_info lists Lead + Backing under vocals (cached)")
        check(requests.post(f"{base}/api/jobs/{jid}/split/vocals").json()["status"] == "done", "second click is served from the cache")
        check(requests.get(f"{base}/api/jobs/{jid}/stems/lead.wav").status_code == 200, "lead.wav downloadable")
        z = requests.get(f"{base}/api/jobs/{jid}/export?stems=pad,lead&midi=0&report=0")
        names = zipfile.ZipFile(io.BytesIO(z.content)).namelist()
        check(any("pad" in n for n in names) and any("vocals_lead" in n for n in names), f"export follows the new ids: {names}")
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            br = p.chromium.launch(executable_path=chrome, args=["--no-sandbox"])
            pg = br.new_page(viewport={"width": 1300, "height": 1500})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(base + "/?job=" + jid)
            pg.wait_for_function("S.report && S.report.complete && Object.keys(S.buffers).length >= 5", timeout=90000)
            pg.wait_for_timeout(500)
            rows = pg.evaluate("[...document.querySelectorAll('#stems > .stem')].map(e => e.dataset.stem)")
            check(rows == live, f"stem list shows all 8 stems: {rows}")
            btn = pg.locator('#stems .stem[data-stem="drums"] .split-btn')
            check(btn.inner_text() == "Split drums", "drums button says 'Split drums'")
            btn.click()                                                   # on demand: the split runs now
            pg.wait_for_function("['kick','snare','hats'].every(k => S.buffers[k])", timeout=20000)
            check(btn.inner_text() == "Hide parts", "button turns into 'Hide parts'")
            kid = pg.locator('#stems .stem.kid[data-stem="kick"]')
            check(kid.locator(".btn.mute").count() == 1 and kid.locator(".btn.solo").count() == 1 and kid.locator("input[type=range]").count() == 1
                  and kid.locator("a[download]").count() == 1 and kid.locator(".draghandle").count() == 1, "drum part rows are full rows (M / S / volume / WAV / drag)")
            gv = lambda k: pg.evaluate(f"S.gains['{k}'].gain.value")
            check(gv("drums") == 0 and gv("kick") > 0 and gv("snare") > 0, "parts replace the Drums row in playback (no doubling)")
            kid.locator(".btn.solo").click()
            check(gv("kick") > 0 and gv("snare") == 0 and gv("hats") == 0 and gv("drums") == 0 and gv("bass") == 0, "solo on Kick plays only the kick")
            kid.locator(".btn.solo").click()
            head = '#stems .stem[data-stem="drums"] > .stem-head '
            pg.locator(head + ".btn.solo").click()
            check(gv("kick") > 0 and gv("hats") > 0 and gv("bass") == 0, "solo on Drums plays all its parts")
            pg.locator(head + ".btn.solo").click()
            pg.locator(head + ".btn.mute").click()
            check(gv("kick") == 0 and gv("snare") == 0, "mute on Drums mutes its parts")
            pg.locator(head + ".btn.mute").click()
            vb = pg.locator('#stems .stem[data-stem="vocals"] .split-btn')
            check(vb.inner_text() == "Split vocals", "vocals button says 'Split vocals' (cached parts open instantly)")
            vb.click()
            pg.wait_for_function("['lead','backing'].every(k => S.buffers[k])", timeout=20000)
            check("APPROXIMATE" in pg.locator('#stems .stem[data-stem="vocals"] .kids-note').inner_text(), "approximate split is clearly labelled")
            check(gv("vocals") == 0 and gv("lead") > 0 and gv("backing") > 0, "Lead + Backing replace Vocals in playback")
            vb.click()
            pg.wait_for_timeout(200)
            check(gv("vocals") > 0 and pg.locator('#stems .stem.kid[data-stem="lead"]').count() == 0, "hiding the parts restores the Vocals row")
            vb.click()
            pg.wait_for_function("['lead','backing'].every(k => S.buffers[k])", timeout=20000)
            check(not errs, f"no page errors {errs}")
            shot = os.environ.get("STEMLAB_SCREENSHOT")
            if shot:
                pg.evaluate("window.scrollTo(0, document.querySelector('#stems').getBoundingClientRect().top + window.scrollY - 60)")
                pg.wait_for_timeout(600)
                pg.screenshot(path=shot, full_page=False)
            br.close()
        srv.should_exit = True
    finish()


def finish():
    print("\nFAILURES:" if FAILS else "\nALL PASSED", *FAILS, sep="\n")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
