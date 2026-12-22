"""v3 tests: radius guard, colour contrast, reveal endpoint (opener mocked), export-to-folder naming, JS syntax,
device selection. Run: python tests/test_v3.py"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
STATIC = ROOT / "app" / "static"
FAILS = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def test_radius_guard():
    """No literal px radius outside tokens.css (nested-corner-radii: one shared helper)."""
    bad = []
    for i, line in enumerate((STATIC / "app.css").read_text(encoding="utf-8").splitlines(), 1):
        for m in re.finditer(r"border-radius\s*:\s*([^;}]*)", line):
            if re.search(r"\d+(\.\d+)?(px|rem|em|%)", m.group(1)) and "var(" not in m.group(1):
                bad.append((i, m.group(0)))
    check(not bad, f"app.css has no literal border-radius values {bad[:3]}")
    tok = (STATIC / "tokens.css").read_text(encoding="utf-8")
    check(tok.count("max(calc(var(--r-") >= 3 and "--r-key" in tok, "tokens.css defines the nested inner-radius formula per level")
    js = (STATIC / "piano.js").read_text(encoding="utf-8")
    check(not re.search(r"rx:\s*\d", js), "piano.js keys take their radius from --r-key (no literal rx)")


def _lum(h):
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def _cr(a, b):
    x, y = sorted([_lum(a), _lum(b)], reverse=True)
    return (x + 0.05) / (y + 0.05)


def test_contrast():
    tok = (STATIC / "tokens.css").read_text(encoding="utf-8")
    for theme, sel in (("dark", r":root, :root\[data-theme=\"dark\"\] \{"), ("light", r":root\[data-theme=\"light\"\] \{")):
        block = re.search(sel + r"(.*?)\n\}", tok, re.S).group(1)
        v = dict(re.findall(r"--([a-z0-9-]+):\s*(#[0-9a-fA-F]{6})", block))
        worst = 99
        for surf in ("surface", "surface-2", "surface-3", "wave-bg"):
            for fg in ["text", "text-2", "accent", "ok", "warn", "bad"] + [k for k in v if k.startswith("stem-")]:
                if surf == "wave-bg" and fg not in [k for k in v if k.startswith("stem-")]:
                    continue
                worst = min(worst, _cr(v[fg], v[surf]))
        check(worst >= 4.5, f"{theme}: text/stem colours >= 4.5:1 on every surface (worst {worst:.2f})")
        check(_cr(v["accent-ink"], v["accent"]) >= 4.5, f"{theme}: text on accent buttons >= 4.5:1")


def test_piano_key_contrast():
    tok = (STATIC / "tokens.css").read_text(encoding="utf-8")
    keys = dict(re.findall(r"--key-([a-z0-9]+):\s*(#[0-9a-fA-F]{6})", tok))
    check(len(keys) >= 7, f"piano key colours defined ({len(keys)})")
    worst = min(_cr(c, "#ffffff") for c in keys.values())
    print(f"  worst used-key vs unused white key: {worst:.2f}:1")
    check(worst >= 3.0, f"every used-key fill >= 3:1 vs unused white key (worst {worst:.2f})")
    js = (STATIC / "piano.js").read_text(encoding="utf-8")
    check("fill: col, 'fill-opacity'" not in js and "fill: blk, 'fill-opacity'" not in js and "fillFor" not in js, "piano.js: weight is never shown via opacity")


def test_js_syntax():
    node = shutil.which("node")
    if not node:
        print("SKIP node not installed")
        return
    for f in ("app.js", "piano.js"):
        r = subprocess.run([node, "--check", str(STATIC / f)], capture_output=True, text=True)
        check(r.returncode == 0, f"node --check {f} {r.stderr[:200]}")


def test_device_selection():
    from app import separation
    d = separation.pick_device()
    check(d in ("cpu", "cuda", "mps"), f"pick_device() -> {d}")
    check(separation.device_info()["label"], "device_info has a label")


def test_server_features(tmp):
    os.environ["STEMLAB_WORKSPACE"] = str(tmp / "ws")
    os.environ["STEMLAB_EXPORT_DIR"] = str(tmp / "exports")
    from tests.synth import make_track
    from app import analysis, separation, server
    wav = make_track(tmp / "t.wav")
    jid = "0123456789ab"
    d = server.WORKSPACE / jid
    d.mkdir(parents=True)
    levels, used, mix = separation.separate(wav, d / "stems", "quick", lambda p, s: None, print)
    stems = analysis.load_stems(d / "stems")
    separation.write_substems(separation.drum_substems(stems["drums"]), d / "stems" / "drums")     # "Split drums"
    sub = {k: v for k, v in levels.items() if k.startswith("sub_")}
    (d / "stems.json").write_text(json.dumps(analysis.base_stem_reports(stems, levels, sub, d / "stems")))
    analysis.analyze_job(mix, stems, levels, d, lambda p, s: None, used, [], "My: Track")
    job = {"id": jid, "name": "My: Track", "filename": "x.wav", "status": "done", "progress": 1.0, "stage": "Done", "engine": "quick",
           "engine_used": "quick", "warnings": [], "error": None, "created": 1.0, "input": str(wav), "stems_ready": True}
    server._save(job)
    with server.JOBS_LOCK:
        server.JOBS[jid] = job

    opened = []
    server._open_folder = lambda p: opened.append(Path(p))          # mock the Finder / Explorer opener
    r = server.reveal(jid)
    check(opened == [d / "stems"] and r["ok"], f"reveal opens the job's stems folder: {opened}")
    try:
        server.reveal("ffffffffffff")
        check(False, "reveal on unknown job -> 404")
    except Exception as e:
        check(getattr(e, "status_code", 0) == 404, "reveal on unknown job -> 404")

    opened.clear()
    out = server.export_to_folder(jid, server.FolderExport(stems=["drums", "bass", "kick"], midi=True, report=True, reveal=True))
    folder = Path(out["folder"])
    names = sorted(p.name for p in folder.iterdir())
    print("     exported:", names)
    rep = json.loads((d / "report.json").read_text())
    bpm, key = round(rep["tempo"]["bpm"]), server._short_key(rep["key"])
    check(folder == tmp / "exports" / "My_ Track", f"export folder = <export dir>/<sanitised track name>: {folder.name}")
    check(f"01 Drums - My_ Track - {bpm}bpm - {key}.wav" in names, f"drums named '01 Drums - <track> - {bpm}bpm - {key}.wav'")
    check(f"02 Bass - My_ Track - {bpm}bpm - {key}.wav" in names, "bass named with index 02")
    check(any(n.startswith("01 Drums Kick - ") for n in names), "drum part named '01 Drums Kick - ...'")
    check(any(n.startswith("02 Bass MIDI - ") and n.endswith(".mid") for n in names) and any(" Chord progression - " in n and n.endswith(".mid") for n in names), "MIDI + chords MIDI exported")
    check("report.json" in names and not any(n.startswith("03 ") for n in names), "report.json written, unselected stems skipped")
    check(opened == [folder] and out["revealed"], "export-to-folder reveals the folder")
    import soundfile as sf
    info = sf.info(str(folder / f"01 Drums - My_ Track - {bpm}bpm - {key}.wav"))
    check(info.subtype == "PCM_16" and abs(info.frames - mix.shape[1]) <= 2, f"exported WAV has the upload's 16 bits and full length ({info.frames} frames)")
    out2 = server.export_to_folder(jid, server.FolderExport(stems=["bass"], midi=False, report=False, transpose=3, reveal=False))
    k3 = server._short_key(rep["key"], 3)
    check(any(f"{bpm}bpm - {k3}.wav" in n for n in out2["files"]) and k3 != key, f"transposed export renames the key ({key} -> {k3})")
    try:
        server.export_to_folder(jid, server.FolderExport(stems=["../x"]))
        check(False, "bad stem id rejected")
    except Exception as e:
        check(getattr(e, "status_code", 0) == 400, "bad stem id rejected")
    eng = server.engines()
    check(eng["platform"] in ("mac", "win", "other") and "device" in eng and eng["export_dir"], f"/api/engines reports platform/device: {eng}")


def test_bass_and_sub_heavy():
    import numpy as np
    from app import separation, analysis
    sr = separation.SR
    n = sr * 6
    t = np.arange(n) / sr
    # bass instrument: 55 Hz fundamental + 220 Hz and 330 Hz harmonics; "music": 150 Hz synth body + 1 kHz pad
    bass = (0.3 * np.sin(2 * np.pi * 55 * t) + 0.15 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
    music = (0.2 * np.sin(2 * np.pi * 150 * t) + 0.2 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    st = lambda x: np.stack([x, x])
    zero = np.zeros((2, n), np.float32)
    out = separation.derive_stems(zero, st(bass), st(music), zero, lambda p, s: None)

    def band(y, lo, hi):
        sp = np.abs(np.fft.rfft(y[0])) ** 2
        f = np.fft.rfftfreq(y.shape[1], 1 / sr)
        return float(sp[(f >= lo) & (f < hi)].sum() / (sp.sum() + 1e-12))
    check(band(out["bass"], 40, 70) > 0.5, "Bass keeps its 55 Hz fundamental")
    check(band(out["bass"], 200, 400) > 0.05, f"Bass keeps the bass instrument's harmonics above 140 Hz ({band(out['bass'], 200, 400):.2f})")
    check(band(out["midbass"], 130, 170) > 0.8 and band(out["midbass"], 200, 400) < 0.05,
          "Mid bass holds only the other instruments' 80-320 Hz content, not the bass harmonics")
    check(band(out["pad"], 0, 140) < 0.1 and band(out["melody"], 0, 140) < 0.1, "bass range stays out of pads/melody")
    out_q = separation.derive_stems(zero, None, st(bass + music), zero, lambda p, s: None)
    check(band(out_q["bass"], 40, 70) > 0.3 and band(out_q["midbass"], 40, 70) < 0.05, "quick engine: low content goes to Bass")
    stems = {sid: zero for sid, _ in separation.STEMS}
    stems["bass"] = st(0.3 * np.sin(2 * np.pi * 50 * t).astype(np.float32))
    stems["melody"] = st(0.3 * np.sin(2 * np.pi * 1000 * t).astype(np.float32))
    levels = {sid: (-20.0 if sid in ("bass", "melody") else -90.0) for sid, _ in separation.STEMS}
    rows = {r["id"]: r for r in analysis.base_stem_reports(stems, levels)["stems"]}
    check(rows["bass"]["sub_heavy"] is True, "pure 50 Hz bass is flagged sub_heavy")
    check(rows["melody"]["sub_heavy"] is False and rows["drums"]["sub_heavy"] is False, "melody / silent stems are not sub_heavy")
    stems["bass"] = st((0.3 * np.sin(2 * np.pi * 50 * t) + 0.3 * np.sin(2 * np.pi * 400 * t)).astype(np.float32))
    rows = {r["id"]: r for r in analysis.base_stem_reports(stems, levels)["stems"]}
    check(rows["bass"]["sub_heavy"] is False, "bass with strong harmonics is not sub_heavy")
    html = (STATIC / "index.html").read_text(encoding="utf-8"); js = (STATIC / "app.js").read_text(encoding="utf-8")
    check('id="subBtn"' in html and "stemlab.submonitor" in js and "140 Hz" not in js, "Sub monitor toggle present, persisted; no stale '140 Hz' text")


if __name__ == "__main__":
    test_bass_and_sub_heavy()
    test_radius_guard()
    test_contrast()
    test_piano_key_contrast()
    test_js_syntax()
    test_device_selection()
    with tempfile.TemporaryDirectory() as t:
        test_server_features(Path(t))
    print("\nFAILURES:" if FAILS else "\nALL PASSED", *FAILS, sep="\n")
    sys.exit(1 if FAILS else 0)
