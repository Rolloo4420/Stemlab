"""Scale detection (v1.1): synthetic tracks with known scales, overtone suppression, confidence labels, deciding notes,
settings override, export naming + transpose, and the scale tile in the browser. Prints the accuracy table."""
import os, sys, tempfile, threading, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from app import scales

FAILS = []
def check(c, m):
    print(("PASS " if c else "FAIL ") + m)
    if not c: FAILS.append(m)

def ev(s, e, midi, w): return {"start": s, "end": e, "midi": midi, "energy": w, "vel": int(w * 127)}

def make_events(tonic, sid, bars=16, overtones=False, quiet=(), drop=()):
    """bass on the tonic (5th every 4th bar), pad triads, melody that walks the whole scale each bar.
    quiet: scale degrees (indices) played at ~1% volume; drop: degrees never played."""
    pcs = scales.scale_pcs(tonic, sid); n = len(pcs)
    out = {"bass": [], "pad": [], "melody": []}
    for b in range(bars):
        t = b * 2.0
        r = pcs[0] if b % 4 != 3 else pcs[4 if n > 4 else 3]
        m = 36 + r % 12
        out["bass"].append(ev(t, t + 1.9, m, 0.8))
        if overtones:                                   # fundamentals are in the scale; overtones are not
            for gap, w in ((19, 0.22), (28, 0.17), (34, 0.12)):
                out["bass"].append(ev(t, t + 1.9, m + gap, w))
        degs = (0, 2, 4) if b % 4 != 3 else ((4, 6, 1) if n > 6 else (3, 4, 0))
        for d in degs:
            if d % n in drop: continue
            out["pad"].append(ev(t, t + 2, 60 + pcs[d % n], 0.5))
        for k, d in enumerate(list(range(n)) + [0] * (8 - n if n < 8 else 0)):
            if d in drop: continue
            w = 0.01 if d in quiet else 0.6
            out["melody"].append(ev(t + k * 0.25, t + k * 0.25 + 0.2, 72 + pcs[d], w))
    if quiet or drop:                                   # quiet/dropped degrees also leave the bass + pads
        pass
    return out

CASES = [("C", "major", 0), ("A", "minor", 9), ("D", "dorian", 2), ("F", "lydian", 5), ("G", "mixolydian", 7),
         ("A", "harmonic", 9), ("E", "minpent", 4)]

def main():
    rows = []
    for name, sid, pc in CASES:
        r = scales.detect_scale(make_events(pc, sid))
        want = scales.scale_label(pc, sid)
        ok = bool(r) and r["name"] == want
        rows.append((want, r["name"] if r else None, r["fit"] if r else None, r["confidence"] if r else None, ok))
        check(ok, f"{want} detected as {r and r['name']} (fit {r and r['fit']}%, {r and r['confidence']})")
        check(r["tonic"] == name, f"{want}: tonic {r['tonic']}")
        check(len(r["notes"]) == len(scales.SCALES[sid]["steps"]) and r["notes"][0] == name, f"{want}: scale notes {r['notes']}")
        check(r["confidence"] in ("Confirmed", "Likely"), f"{want}: confidence sane ({r['confidence']})")
        if r["confidence"] == "Confirmed":
            check(r["deciding_text"] == "", f"{want}: Confirmed has no deciding text")
    print("\nAccuracy table")
    print(f"{'truth':22} {'detected':22} {'fit':>4}  confidence   ok")
    for t, d, f, c, ok in rows:
        print(f"{t:22} {str(d):22} {str(f):>3}%  {c:10}   {'yes' if ok else 'NO'}")
    print(f"{sum(r[4] for r in rows)}/{len(rows)} correct\n")
    check(all(r[4] for r in rows), "all known scales detected")

    # all 12 tonics for the 7-note scales (transposition invariance)
    bad = []
    for sid in ("major", "minor", "dorian", "lydian", "mixolydian", "phrygian"):
        for pc in range(12):
            r = scales.detect_scale(make_events(pc, sid))
            if r["name"] != scales.scale_label(pc, sid): bad.append((scales.scale_label(pc, sid), r["name"]))
    check(not bad, f"72 tonic/scale combinations all right {bad[:4]}")

    # overtones: strong partials of the bass outside the scale must not change the answer
    plain = scales.detect_scale(make_events(0, "major"))
    over = scales.detect_scale(make_events(0, "major", overtones=True))
    check(over["name"] == "C major" and over["fit"] >= plain["fit"] - 4, f"bass overtones suppressed ({over['name']} fit {over['fit']} vs {plain['fit']})")
    raw = scales.build_profile(make_events(0, "major", overtones=True))["profile"]
    nosup = [0.0] * 12
    for e in make_events(0, "major", overtones=True)["bass"]:
        nosup[e["midi"] % 12] += (e["end"] - e["start"]) * e["energy"]
    check(sum(raw[i] for i in (1, 3, 6, 8, 10)) < 0.03, "profile has <3% energy outside C major after suppression")
    check(sum(nosup[i] for i in (1, 3, 6, 8, 10)) / sum(nosup) > 0.05, "(fixture really has overtones outside the scale)")

    # confidence: deciding notes quiet -> not Confirmed, with plain-text deciding line (the DMX Krew situation)
    q = scales.detect_scale(make_events(3, "lydian", quiet=(3,)))          # the raised 4th (A) is almost inaudible
    check(q["confidence"] != "Confirmed", f"quiet deciding note -> {q['confidence']}")
    check("\u2192" in q["deciding_text"] and "D# major" in q["deciding_text"], f"deciding text: {q['deciding_text']!r}")
    check(len(q["safe_notes"]) >= 4 and "A" not in q["safe_notes"], f"safe notes exclude the doubtful note {q['safe_notes']}")
    full = scales.detect_scale(make_events(3, "lydian"))
    check(full["name"] == "D# Lydian" and full["confidence"] == "Confirmed", f"clear Lydian -> {full['name']} {full['confidence']}")
    # relative keys share all notes: tonic evidence has to decide, and a weak tonic is never "Confirmed"
    weak = make_events(0, "major"); weak["bass"] = [ev(b * 2.0, b * 2.0 + 1.9, 36 + (0 if b % 2 else 9), 0.8) for b in range(16)]
    w = scales.detect_scale(weak)
    check(w["confidence"] != "Confirmed", f"C vs A tonic tie not Confirmed ({w['name']}, {w['confidence']})")
    check("same notes as" in w["deciding_text"], f"tie explained: {w['deciding_text']!r}")
    # pentatonic never "Confirmed", and a 7-note scale beats pentatonic when 7 notes are used
    check(scales.detect_scale(make_events(4, "minpent"))["confidence"] != "Confirmed", "pentatonic not Confirmed")
    check(scales.detect_scale(make_events(4, "minor"))["scale"] == "minor", "7 notes used -> not pentatonic")
    # drums / sfx / empty are ignored, near-silent stems too
    ev3 = make_events(0, "major"); ev3["sfx"] = [ev(0, 30, 61, 1.0)]; ev3["drums"] = [ev(0, 30, 66, 1.0)]
    check(scales.detect_scale(ev3)["name"] == "C major", "sfx / drums events ignored")
    ev4 = make_events(0, "major"); ev4["vocals"] = [ev(0, 30, 66, 1.0)]
    check(scales.detect_scale(ev4, {"bass": -12, "pad": -14, "melody": -15, "vocals": -70})["name"] == "C major", "near-silent stem ignored")
    check(scales.detect_scale({}) is None and scales.detect_scale({"bass": [ev(0, 1, 40, .5)]}) is None, "nothing to go on -> None")
    # report rows [start,end,midi,vel] work too
    rows_in = {k: [[e["start"], e["end"], e["midi"], e["vel"]] for e in v] for k, v in make_events(2, "dorian").items()}
    check(scales.detect_scale(rows_in)["name"] == "D Dorian", "report event rows accepted")

    # user choice / parsing / shift
    check(scales.parse_scale("d# Lydian") == (3, "lydian") and scales.parse_scale("A natural minor") == (9, "minor")
          and scales.parse_scale("E minor pentatonic") == (4, "minpent") and scales.parse_scale("H lydian") is None, "parse_scale")
    u = scales.from_user("D# lydian", full)
    check(u["name"] == "D# Lydian" and u["user_set"] and u["fit"] == full["fit"], "from_user keeps the measured fit")
    u2 = scales.from_user("D# major", q)
    check(u2["fit"] < 100 and "outside" in u2["deciding_text"] or u2["fit"] >= 90, f"from_user reports outside notes ({u2['fit']}%, {u2['deciding_text']!r})")
    sh = scales.shift(full, 2)
    check(sh["name"] == "F Lydian" and sh["notes"][0] == "F" and sh["parent_key"]["name"] == "C major", f"shift +2 -> {sh['name']}")
    check(scales.short_tag(full) == "D#Lydian" and scales.short_tag(scales.detect_scale(make_events(9, "minor"))) == "Am", "export tags")

    api_and_ui()
    print("\nFAILURES:" if FAILS else "\nALL PASSED", *FAILS, sep="\n")
    sys.exit(1 if FAILS else 0)

def api_and_ui():
    chrome = os.environ.get("STEMLAB_CHROME", "/usr/bin/google-chrome")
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
        wav = tmp / "t.wav"; make_track(wav, dur=16.0)
        jid = requests.post(base + "/api/jobs", files={"files": ("t.wav", wav.read_bytes())}, data={"engine": "quick"}).json()["jobs"][0]["id"]
        for _ in range(600):
            if requests.get(f"{base}/api/jobs/{jid}").json()["status"] in ("done", "error"): break
            time.sleep(0.25)
        rep = requests.get(f"{base}/api/jobs/{jid}").json()["report"]
        sc = rep.get("scale")
        check(bool(sc), f"report.json has a scale: {sc and (sc['name'], sc['fit'], sc['confidence'])}")
        check(sc and set(sc["pcs"]) == set(scales.scale_pcs(0, "major")), f"synthetic Am-F-C-G track: notes of C major / A minor (got {sc and sc['name']})")
        check(sc and rep["key"]["name"] == "C major" and sc["name"] == "C major", f"... and the key finder's tonic (C major here, A minor second) tips the tie to C major ({sc and sc['name']})")
        check(sc and all(k in sc for k in ("notes", "fit", "confidence", "deciding_text", "safe_notes", "runner_ups", "parent_key", "profile")), "scale report has all fields")
        r = requests.post(f"{base}/api/jobs/{jid}/settings", json={"scale": "D# lydian"}).json()
        check(r["scale"]["name"] == "D# Lydian" and r["scale"]["user_set"], "settings: scale override")
        stem = next(s for s in requests.get(f"{base}/api/jobs/{jid}").json()["report"]["stems"] if s.get("used_notes"))
        inkey = r["in_key"][stem["id"]]
        pcs = set(r["scale"]["pcs"])
        check(all(v == (scales.NOTE_NAMES.index(n) in pcs) for n, v in inkey.items()), "in/out-of-scale colouring follows the chosen scale")
        check(requests.post(f"{base}/api/jobs/{jid}/settings", json={"scale": "nonsense"}).status_code == 400, "bad scale rejected")
        r = requests.post(f"{base}/api/jobs/{jid}/settings", json={"scale": "auto"}).json()
        check(r["scale"]["name"] == sc["name"] and not r["scale"]["user_set"], "scale 'auto' restores detection")
        r = requests.post(f"{base}/api/jobs/{jid}/settings", json={"key": "C major"}).json()
        check(r["scale"]["name"] == "C major" and r["scale"].get("from_key"), "choosing a key makes the scale follow it")
        requests.post(f"{base}/api/jobs/{jid}/settings", json={"key": "auto"})
        requests.post(f"{base}/api/jobs/{jid}/settings", json={"scale": "A dorian"})
        import json as _j
        eff = server._effective_report(_j.loads((server._job_dir(jid) / "report.json").read_text()), server._read_settings(server._job_dir(jid)))
        check(server._short_key(eff["key"], 0, eff["scale"]) == "ADorian" and server._short_key(eff["key"], 2, eff["scale"]) == "BDorian", "export key tag uses the mode")
        tr = server._transpose_report(eff, 2)
        check(tr["scale"]["name"] == "B Dorian", "transposed report shifts the scale")
        requests.post(f"{base}/api/jobs/{jid}/settings", json={"scale": "auto"})
        if not Path(chrome).exists():
            print("SKIP UI (no Chrome)"); srv.should_exit = True; return
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            b = p.chromium.launch(executable_path=chrome, args=["--no-sandbox"])
            for w, shot in ((1440, os.environ.get("STEMLAB_SHOT")), (1280, os.environ.get("STEMLAB_SHOT_1280"))):
                pg = b.new_page(viewport={"width": w, "height": 900})
                errs = []; pg.on("pageerror", lambda e: errs.append(str(e)))
                pg.goto(base + "/?job=" + jid)
                pg.wait_for_selector("#tileScale.is-revealed", timeout=30000)
                check(pg.evaluate("document.getElementById('scaleBig').dataset.v") == sc["name"], f"{w}px: tile shows '{sc['name']}'")
                check(pg.locator("#scaleChips .nchip").count() == len(sc["notes"]), f"{w}px: {len(sc['notes'])} note chips")
                check(pg.locator("#scaleChips .nchip.root").count() == 1, f"{w}px: tonic chip highlighted")
                check(pg.inner_text("#scaleBadge").strip() != "", f"{w}px: badge '{pg.inner_text('#scaleBadge').strip()}'")
                box = pg.locator("#tileScale").bounding_box(); kb = pg.locator("#tileBpm").bounding_box()
                check(box["y"] < kb["y"] and box["width"] > w * 0.8, f"{w}px: scale strip is above the other tiles and full width")
                check(pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), f"{w}px: no horizontal overflow")
                pg.click("#scaleHelpBtn")
                check("Stay on these notes" in pg.inner_text("#scaleHelp"), f"{w}px: ? explains the scale")
                pg.click("#scalePick")
                check(pg.locator("#scaleMenu").is_visible() and pg.locator("#scaleMenu .sm-scales button").count() == 12, f"{w}px: pick menu with 12 scales")
                pg.click("#scaleMenu .km-k[data-t='D']"); pg.click("#scaleMenu .sm-scales button[data-scale='dorian']")
                pg.wait_for_function("document.getElementById('scaleBig').dataset.v === 'D Dorian'", timeout=8000)
                check(True, f"{w}px: picked D Dorian -> tile shows D Dorian")
                check("Set by you" in pg.inner_text("#scaleBadge"), f"{w}px: badge says Set by you")
                if shot:
                    pg.click("#scalePick"); pg.click("#scaleMenu .km-auto")
                    pg.wait_for_function("!document.getElementById('scaleBadge').textContent.includes('Set by you')", timeout=8000)
                    pg.click("#scaleHelpBtn")                        # help closed again for the picture
                    pg.evaluate("document.getElementById('hero').scrollIntoView({block:'start'}); window.scrollBy(0,-70)")
                    time.sleep(0.8); pg.screenshot(path=shot)
                check(not errs, f"{w}px: no page errors {errs}")
                requests.post(f"{base}/api/jobs/{jid}/settings", json={"scale": "auto"})
                pg.close()
            b.close()
        srv.should_exit = True

if __name__ == "__main__":
    main()
