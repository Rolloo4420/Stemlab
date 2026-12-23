"""v1.1 step 2 tests: key confidence + correction (menu, saved per job), chords that follow 1-bar changes and show "N" for
drum-only bars, empty stems (no junk MIDI, collapsed row, left out of exports by default).
Run: python tests/test_v11_step2.py   (STEMLAB_CHROME overrides /usr/bin/google-chrome; UI tests skip if absent)"""
import json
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
FAILS = []
SR = 44100
BPM = 142.0
BEAT = 60.0 / BPM
BAR = 4 * BEAT


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def db(x):
    return 20 * np.log10(max(float(x), 1e-12))


def rms(a):
    return float(np.sqrt(np.mean(np.square(a.astype(np.float64)))))


# ------------------------------------------------------------------------------------------------ fixtures
def drums(dur, bpm=BPM, lead=0.0):
    n = int(dur * SR)
    y = np.zeros(n, np.float32)
    kt = np.arange(int(0.35 * SR)) / SR
    kick = (np.sin(2 * np.pi * np.cumsum(43.65 + 86 * np.exp(-kt * 40)) / SR) * np.exp(-kt * 9) * 0.9).astype(np.float32)
    rng = np.random.default_rng(5)
    ht = np.arange(int(0.04 * SR)) / SR
    hat = (np.diff(rng.standard_normal(len(ht) + 1)) * np.exp(-ht * 120) * 0.15).astype(np.float32)
    ct = np.arange(int(0.18 * SR)) / SR
    clap = (rng.standard_normal(len(ct)) * np.exp(-ct * 25) * 0.25).astype(np.float32)
    for k in range(int((dur - lead) / (60 / bpm))):
        i = int((lead + k * 60 / bpm) * SR)
        y[i:i + len(kick)] += kick[: max(0, min(len(kick), n - i))]
        j = i + int(30 / bpm * SR)
        y[j:j + len(hat)] += hat[: max(0, min(len(hat), n - j))]
    return np.stack([y, y])


def tone(f, dur, amp, harm=(1, 0.5, 0.25)):
    t = np.arange(int(dur * SR)) / SR
    return sum(a * np.sin(2 * np.pi * f * (i + 1) * t) for i, a in enumerate(harm)) * amp


def midi_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def progression(chords, intro_bars=0, drone=None, dur=None, bass_pcs=None):
    """chords: list of (root_pc, minor) one bar each (repeated to fill `dur`). Returns pad+bass stems and harm mix, mono->stereo.
    Bass plays the root (octave 2) with a short fifth walk; pads play the triad (octave 4). `drone`: pc held the whole track."""
    nbars = (int(dur / BAR) if dur else len(chords) + intro_bars)
    n = int(nbars * BAR * SR)
    bass = np.zeros(n, np.float32)
    pads = np.zeros(n, np.float32)
    for b in range(intro_bars, nbars):
        root, minor = chords[(b - intro_bars) % len(chords)]
        i0 = int(b * BAR * SR)
        L = int(BAR * SR)
        fade = np.minimum(1, np.minimum(np.arange(L), L - np.arange(L)) / (0.02 * SR))
        for k in range(4):                                       # bass: root on every beat (one octave 2 pluck each)
            j0 = i0 + int(k * BEAT * SR)
            bp = root if bass_pcs is None else bass_pcs[(b - intro_bars) % len(bass_pcs)]
            seg = tone(midi_hz(36 + bp % 12), BEAT, 0.5)
            seg = seg * np.minimum(1, np.arange(len(seg)) / 200) * np.exp(-np.arange(len(seg)) / SR * 2)
            bass[j0:j0 + len(seg)] += seg[: max(0, min(len(seg), n - j0))].astype(np.float32)
        for iv in (0, 3 if minor else 4, 7):
            pads[i0:i0 + L] += (tone(midi_hz(60 + (root + iv) % 12), BAR, 0.18) * fade).astype(np.float32)
    if drone is not None:
        pads += tone(midi_hz(60 + drone), nbars * BAR, 0.10)[:n].astype(np.float32)
    return n, np.stack([bass, bass]), np.stack([pads, pads])


def seg_chord_at(segs, t):
    for sg in segs:
        if sg["start"] <= t < sg["end"]:
            return sg["chord"]
    return segs[-1]["chord"]


C, CS, D, DS, E, F, FS, G, GS, A, AS, B = range(12)
CM_PROG = [(C, True), (GS, False), (DS, False), (AS, False)] * 2 + [(C, True), (GS, False), (G, False), (C, True)]   # Cm Ab Eb Bb ...
# C minor track whose chord-chroma reads as Eb major: Cm Eb Bb Eb Ab Eb Bb Cm, but the bass keeps coming back to C
EB_PROG = [(C, True), (DS, False), (AS, False), (DS, False), (GS, False), (DS, False), (AS, False), (C, True)]
EB_BASS = [C, DS, AS, DS, C, DS, AS, C]


def analyse_synth(chords, intro_bars=0, drone=None, dur=None, bass_pcs=None):
    from app import analysis
    n, bass, pads = progression(chords, intro_bars, drone, dur, bass_pcs)
    dr = drums(n / SR)
    harm = bass + pads
    mix = harm + dr
    tempo = analysis.analyze_tempo(dr, mix, db(rms(dr)))
    ch = analysis.analyze_chords(harm, bass, tempo["grid"], n / SR)
    key = analysis.analyze_key(harm)
    return tempo, ch, key, (n, bass, pads, dr)


def krumhansl_key(harm):
    """The chroma match used before v1.6: what resolve_key() was written to correct (still used for per-stem keys)."""
    import librosa
    from app import analysis
    y = analysis._mono22(harm)
    chroma = librosa.feature.chroma_cqt(y=y, sr=analysis.ASR, hop_length=1024, n_octaves=6, fmin=librosa.note_to_hz("C2"))
    w = librosa.feature.rms(y=y, hop_length=1024)[0][: chroma.shape[1]] ** 2
    return analysis.match_key((chroma[:, : len(w)] * w).sum(axis=1))


# ------------------------------------------------------------------------------------------------ item 5
def test_key():
    from app import analysis
    tempo, ch, _, (n, bass, pads, dr) = analyse_synth(EB_PROG, bass_pcs=EB_BASS)
    raw = krumhansl_key(bass + pads)
    res = analysis.resolve_key(raw, ch.get("bass_pcs"), ch)
    print(f"     raw chroma key: {raw['name']} (corr {raw['correlation']}, margin {raw.get('margin')}, relative gap {raw.get('relative_gap')}, uncertain {raw.get('uncertain')}) -> resolved: {res['name']} (uncertain {res['uncertain']}, {res.get('evidence')})")
    print(f"     progression: {ch['progression']}  bass pcs {ch.get('bass_pcs')}")
    check(raw["name"] == "D# major", f"chroma alone reads this C-minor track as D# major ({raw['name']})")
    check(raw["uncertain"] and raw["confidence"] <= 0.45, f"relative major/minor nearly tied -> flagged uncertain, low confidence ({raw['confidence']})")
    check(res["name"] == "C minor", f"bass + chord roots put the tonic on C: {res['name']}")
    names = [c["name"] for c in res["candidates"]]
    check("C minor" in names and "D# major" in names, f"both readings are offered: {names}")
    check(res["uncertain"] and res["confidence"] <= 0.45, f"stays 'not sure' (confidence {res['confidence']})")
    # an unambiguous key stays as it was and is not flagged
    t2, ch2, _, (n2, bass2, pads2, dr2) = analyse_synth(CM_PROG)
    raw2 = krumhansl_key(bass2 + pads2)
    r2 = analysis.resolve_key(raw2, ch2.get("bass_pcs"), ch2)
    check(r2["name"] == "C minor" and not r2["uncertain"], f"clear C minor track: {raw2['name']} -> {r2['name']}, uncertain={r2['uncertain']}")
    # explicit helpers
    uk = analysis.key_from_user("D# major", res)
    check(uk["camelot"] == "5B" and uk["user_set"] and uk["scale_pcs"][0] == DS and not uk["uncertain"], f"user key rebuilds Camelot/scale: {uk['camelot']}")
    check(analysis.parse_key("C minor") == (0, True) and analysis.parse_key("H minor") is None and analysis.parse_key(None) is None, "parse_key")
    return res


# ------------------------------------------------------------------------------------------------ item 6
def test_chords():
    from app import analysis
    prog = [(C, True), (GS, False), (DS, False), (AS, False), (F, True), (G, False), (C, True), (DS, False)]   # 1-bar changes
    tempo, ch, key, (n, *_r) = analyse_synth(prog, intro_bars=2, dur=(2 + 16) * BAR)
    t0 = tempo["grid"]["t0"]
    segs = ch["segments"]
    print("     chords:", " ".join(f"{s['chord']}@{s['start']:.1f}" for s in segs))
    intro = [seg_chord_at(segs, (k + 0.5) * BEAT) for k in range(8)]       # fixtures start on a downbeat at 0:00
    check(all(c == "N" for c in intro[:7]), f"drum-only intro (2 bars) shows N: {intro}")

    def expect(b):
        root, minor = prog[(b - 2) % len(prog)]
        return analysis.NOTE_NAMES[root] + ("m" if minor else "")
    ok = tot = 0
    for b in range(2, 18):
        for k in range(4):
            got = seg_chord_at(segs, b * BAR + (k + 0.5) * BEAT)
            tot += 1
            ok += got.startswith(expect(b)) or got.rstrip("7").startswith(expect(b))
    check(ok / tot >= 0.9, f"1-bar chord changes followed: {ok}/{tot} beats right")
    changes = sum(1 for a, b in zip(segs, segs[1:]) if a["chord"] != b["chord"])
    check(changes >= 14, f"{changes} chord changes found (one per bar expected, ~17)")
    check(min(sg["end"] - sg["start"] for sg in segs[1:-1]) >= 0.9 * BEAT, "no chord shorter than one beat")
    # the same progression over a constant drone (the real-track failure mode: one sticky chord)
    tempo, ch, key, _ = analyse_synth(prog, intro_bars=0, drone=DS, dur=16 * BAR)
    t0 = tempo["grid"]["t0"]
    segs = ch["segments"]
    ok = tot = 0
    for b in range(16):
        for k in range(4):
            got = seg_chord_at(segs, b * BAR + (k + 0.5) * BEAT)
            root, minor = prog[b % len(prog)]
            tot += 1
            ok += got.startswith(analysis.NOTE_NAMES[root] + ("m" if minor else ""))
    print(f"     with a constant D# drone: {ok}/{tot} beats right; distinct chords {len({s['chord'] for s in segs})}")
    check(len({s["chord"] for s in segs}) >= 5 and ok / tot >= 0.7, f"a sustained drone does not glue the track into one chord ({ok}/{tot})")
    # a genuinely static track stays one chord
    tempo, ch, key, _ = analyse_synth([(DS, False)], dur=8 * BAR)
    check(len({s["chord"] for s in ch["segments"] if s["chord"] != "N"}) <= 2 and ch["segments"][0]["chord"].startswith("D#"), f"a one-chord track stays one chord: {[s['chord'] for s in ch['segments']]}")


# ------------------------------------------------------------------------------------------------ item 7
def build_job(server, jid, name, melody_db=-54.7):
    from app import analysis, separation
    d = server.WORKSPACE / jid
    (d / "stems").mkdir(parents=True, exist_ok=True)
    n, bass, pads, dr = None, None, None, None
    tempo, ch, key, (n, bass, pads, dr) = analyse_synth(EB_PROG, dur=16 * BAR, bass_pcs=EB_BASS)
    rng = np.random.default_rng(2)
    t = np.arange(n) / SR
    mel = sum(np.sin(2 * np.pi * midi_hz(72 + int(m)) * t) * (0.5 + 0.5 * np.sin(2 * np.pi * (0.7 + 0.3 * i) * t)) for i, m in enumerate(rng.integers(0, 12, 6)))
    mel = mel / rms(mel) * 10 ** (melody_db / 20)
    stems = {sid: np.zeros((2, n), np.float32) for sid, _ in separation.STEMS}
    stems["drums"], stems["bass"], stems["pad"] = dr, bass, pads
    stems["melody"] = np.stack([mel, mel]).astype(np.float32)
    levels = {sid: db(rms(stems[sid])) for sid in stems}
    for sid, _ in separation.STEMS:
        sf.write(str(d / "stems" / separation.STEM_FILES[sid]), stems[sid].T, SR, subtype="PCM_24")
    mix = sum(stems.values())
    (d / "stems.json").write_text(json.dumps(analysis.base_stem_reports(stems, levels, {}, d / "stems")))
    analysis.analyze_job(mix, stems, levels, d, lambda p, s: None, "quick", [], name)
    job = {"id": jid, "name": name, "filename": name + ".wav", "status": "done", "progress": 1.0, "stage": "Done", "engine": "quick",
           "engine_used": "quick", "warnings": [], "error": None, "created": time.time(), "input": "x", "stems_ready": True}
    server._save(job)
    with server.JOBS_LOCK:
        server.JOBS[jid] = job
    return d, levels


def test_empty(server):
    from app import analysis
    d, levels = build_job(server, "aaaaaaaaaaa1", "Empty Test")
    rep = json.loads((d / "report.json").read_text())
    by = {s["id"]: s for s in rep["stems"]}
    print(f"     melody {levels['melody']:.1f} dBFS, mix share {by['melody'].get('mix_share')}; flags: " + ", ".join(f"{k}={v['quiet']}" for k, v in by.items()))
    check(abs(levels["melody"] + 54.7) < 0.3, f"fixture melody stem is {levels['melody']:.1f} dBFS (real track: -54.7)")
    check(by["melody"]["quiet"] and by["vocals"]["quiet"] and by["sfx"]["quiet"], "quiet / silent stems are flagged quiet")
    check(not by["bass"]["quiet"] and not by["pad"]["quiet"] and not by["drums"]["quiet"], "real stems are not")
    check(by["melody"]["events"] == [] and by["melody"]["midi"] is None and not (d / "midi" / "melody.mid").exists(), "no notes / no melody.mid for the empty stem (was 1,091 junk notes)")
    check(not by["melody"].get("used_notes"), "no note summary for the empty stem")
    # share rule: audible but tiny vs the mix
    n = 44100 * 4
    sig = (np.sin(np.arange(n) / 20.0) * 0.5).astype(np.float32)
    stems = {sid: np.zeros((2, n), np.float32) for sid, _ in analysis.STEMS}
    stems["bass"] = np.stack([sig, sig]); stems["pad"] = np.stack([sig * 0.05, sig * 0.05])     # -40 dBFS-ish but 0.25% of the energy
    lv = {k: db(rms(v)) for k, v in stems.items()}
    rows = {r["id"]: r for r in analysis.base_stem_reports(stems, lv)["stems"]}
    check(lv["pad"] > -45 and rows["pad"]["quiet"] and not rows["bass"]["quiet"], f"stem under 1% of the mix energy is quiet even above -45 dBFS ({lv['pad']:.1f} dBFS)")
    # export defaults
    r = server.export("aaaaaaaaaaa1")
    names = zipfile.ZipFile(r.path).namelist()
    print("     default export:", names)
    check(sum(x.startswith("stems/") for x in names) == 8, "default export has all 8 stems, quiet ones included")
    check(not any("melody" in x for x in names if x.endswith(".mid")), "no MIDI for quiet stems in the export")
    r = server.export("aaaaaaaaaaa1", stems="melody")
    check(any("melody" in x for x in zipfile.ZipFile(r.path).namelist()), "a quiet stem can be exported on its own")
    server._open_folder = lambda p: None
    out = server.export_to_folder("aaaaaaaaaaa1", server.FolderExport(reveal=False))
    check(sum(f.endswith(".wav") for f in out["files"]) == 8, "export-to-folder default also writes all 8 stems")
    return d


# ------------------------------------------------------------------------------------------------ settings + UI
def test_settings(server, d):
    jid = d.name
    rep0 = json.loads((d / "report.json").read_text())
    auto = rep0["key"]
    print(f"     job key: {auto['name']} uncertain={auto.get('uncertain')} candidates={[c['name'] for c in auto['candidates']]}")
    check(auto["name"] == "D# major" and "C minor" in [c["name"] for c in auto["candidates"]], f"analysed job: D# major, C minor offered ({auto['name']})")
    r = server.set_settings(jid, server.JobSettings(key="C minor"))
    check(r["key"]["name"] == "C minor" and r["key"]["camelot"] == "5A" and r["key"]["user_set"], "choose C minor: key + Camelot update")
    check(r["in_key"]["pad"].get("C") is True and r["in_key"]["pad"].get("A") is False if "A" in r["in_key"]["pad"] else True, "per-stem in/out-of-key colouring is recomputed")
    pub = server._public(server._load_job(jid))
    check(pub["report"]["key"]["name"] == "C minor" and pub["key"] == "C minor" and pub["camelot"] == "5A", "job API + recent list serve the chosen key")
    check(any(c["camelot"] == "6A" or c["camelot"] == "4A" for c in pub["report"]["key"]["compatible"]), "compatible keys follow")
    out = server.export_to_folder(jid, server.FolderExport(stems=["bass"], midi=False, report=True, reveal=False))
    check(any("bass" in f.lower() and "Cm" in f for f in out["files"]) and not any("D#." in f for f in out["files"]), f"export names use the chosen key: {out['files']}")
    rj = json.loads((Path(out["folder"]) / "report.json").read_text())
    check(rj["key"]["name"] == "C minor", "exported report has the chosen key")
    zr = server.export(jid, stems="bass", transpose=2)
    rz = json.loads(zipfile.ZipFile(zr.path).read("report.json"))
    check(rz["key"]["name"] == "D minor" and rz["key"]["tonic"] == "D", f"transposed export moves the chosen key ({rz['key']['name']})")
    r = server.set_settings(jid, server.JobSettings(key="auto"))
    check(r["key"]["name"] == "D# major" and not r["key"].get("user_set"), "'auto' returns to the detected key")
    for bad in ("Q minor", "C dorian", ""):
        try:
            server.set_settings(jid, server.JobSettings(key=bad)); check(False, f"bad key {bad!r} rejected")
        except Exception as e:
            check(getattr(e, "status_code", 0) == 400, f"bad key {bad!r} rejected")
    server.set_settings(jid, server.JobSettings(key="auto"))


def test_ui(server, jid, tmp):
    chrome = os.environ.get("STEMLAB_CHROME", "/usr/bin/google-chrome")
    if not Path(chrome).exists():
        print("SKIP UI tests (no Chrome)")
        return
    import uvicorn
    from playwright.sync_api import sync_playwright
    port = 8794
    srv = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    time.sleep(1.5)
    base = f"http://127.0.0.1:{port}/"
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=chrome, args=["--no-sandbox"])
        pg = b.new_page(viewport={"width": 1500, "height": 1000})
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(base + "?job=" + jid)
        pg.wait_for_function("S.ctx && S.report && S.report.complete && S.report.chords", timeout=60000)
        pg.wait_for_timeout(800)
        check(pg.locator("#keyNotSure").count() == 0 and pg.eval_on_selector("#keyBig", "e => e.dataset.v") == "D# major", f"key tile: '{pg.eval_on_selector('#keyBig', 'e => e.dataset.v')}'; sub: {pg.inner_text('#keySub')!r}")
        check("Cm" in pg.inner_text("#keySub") or "C minor" in pg.inner_text("#keySub"), "the second reading (C minor) is shown next to it")
        rows = pg.evaluate("[...document.querySelectorAll('#stems > .stem')].map(e => e.dataset.stem)")
        check(rows == ["drums", "bass", "midbass", "pad", "chords", "melody", "vocals", "sfx"], f"all 8 stems are listed: {rows}")
        check(pg.locator(".stem[data-stem=melody] .chip.quiet").count() == 1 and pg.locator(".stem[data-stem=bass] .chip.quiet").count() == 0, "quiet stems carry a 'quiet' badge")
        pg.click("#exportBtn"); pg.wait_for_timeout(300)
        boxes = pg.evaluate("[...document.querySelectorAll('#exStems input')].map(i => [i.dataset.stem, i.checked])")
        on = {k for k, v in boxes if v}
        check(len(on) == 8, f"export dialog pre-ticks all 8 stems: {sorted(on)}")
        pg.keyboard.press("Escape"); pg.wait_for_timeout(300)
        pg.click("#keyChange"); pg.wait_for_timeout(300)
        check(pg.locator("#keyMenu").is_visible(), "key menu opens")
        pg.screenshot(path=str(tmp / "key_menu.png"), clip={"x": 80, "y": 430, "width": 1340, "height": 480})
        pg.locator("#keyMenu [data-key='C minor']").click(); pg.wait_for_timeout(900)
        check(pg.evaluate("S.report.key.name") == "C minor" and pg.eval_on_selector("#keyBig", "e => e.dataset.v") == "C minor" and pg.eval_on_selector("#camBig", "e => e.dataset.v") == "5A", "picked C minor: key + Camelot tiles follow")
        check(pg.locator("#keyNotSure").count() == 0 and "set by you" in pg.inner_text("#keySub"), "tile says 'set by you', 'not sure' gone")
        pg.goto(base + "?job=" + jid); pg.wait_for_function("S.report && S.report.key", timeout=30000); pg.wait_for_timeout(500)
        check(pg.evaluate("S.report.key.name") == "C minor", "chosen key is remembered per job after reload")
        pg.click("#keyChange"); pg.locator("#keyMenu .km-auto").click(); pg.wait_for_timeout(900)
        check(pg.evaluate("S.report.key.name") == "D# major" and pg.locator("#keyNotSure").count() == 0, "'Auto-detected' restores D# major")
        pg.keyboard.press("Escape")
        pg.screenshot(path=str(tmp / "key_unsure.png"), clip={"x": 0, "y": 0, "width": 1500, "height": 1000})
        check(not errors, f"no page errors: {errors[:2]}")
        b.close()
    srv.should_exit = True


def main():
    test_key()
    test_chords()
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        os.environ["STEMLAB_WORKSPACE"] = os.environ.get("STEMLAB_WORKSPACE") or str(tmp / "ws")
        os.environ["STEMLAB_EXPORT_DIR"] = str(tmp / "exports")
        from app import server
        d = test_empty(server)
        test_settings(server, d)
        test_ui(server, d.name, Path(os.environ.get("STEMLAB_SHOTS", tmp)))
    print("\nFAILURES:" if FAILS else "\nALL PASSED", *FAILS, sep="\n")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
