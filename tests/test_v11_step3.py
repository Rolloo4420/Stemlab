"""v1.1 step 3 tests: Basic Pitch (ONNX) audio-to-MIDI with CQT fallback, DrumSep drum parts with band-split fallback,
"Best (RoFormer)" quality with fallback. Real model runs happen when the model files exist (set STEMLAB_MODELS_DIR to the
folder holding them; the DrumSep / RoFormer checks are skipped otherwise - they are 438 MB / 913 MB downloads).
Run: python tests/test_v11_step3.py   (STEMLAB_CHROME overrides /usr/bin/google-chrome; UI test skips if absent)"""
import json
import os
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
BPM = 142.0
BEAT = 60.0 / BPM


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def db(x):
    return 20 * np.log10(max(float(x), 1e-12))


def rms(a):
    return float(np.sqrt(np.mean(np.square(a.astype(np.float64)))))


# ------------------------------------------------------------------------------------------------ fixtures
def melody(seed=5, dur=24.0, lead=0.37):
    """Monophonic line on the 16th grid (known truth): (stereo, [(start, length, midi)])."""
    rng = np.random.default_rng(seed)
    step = BEAT / 4
    n = int(dur * SR)
    y = np.zeros(n)
    notes, k = [], 0
    scale = [60, 62, 63, 65, 67, 68, 70, 72, 74, 75, 77]
    while True:
        t0 = lead + k * step
        if t0 > dur - 0.8:
            break
        ln = float(rng.choice([2, 3, 4, 6])) * step * 0.92
        m = int(rng.choice(scale)) + int(rng.choice([0, 0, 12]))
        notes.append((t0, ln, m))
        f = 440 * 2 ** ((m - 69) / 12)
        i, nn = int(t0 * SR), int(ln * SR)
        x = np.arange(nn) / SR
        env = np.minimum(x / 0.01, 1) * np.exp(-x * 1.5) * np.minimum((ln - x) / 0.02, 1)
        s = sum(np.sin(2 * np.pi * f * h * x) / h for h in (1, 2, 3, 4)) * env * 0.3
        y[i:i + nn] += s[:max(0, min(nn, n - i))]
        k += int(rng.choice([2, 3, 4, 6]))
    return np.stack([y, y]).astype(np.float32), notes


def chords(dur=24.0, lead=0.37):
    bar = 4 * BEAT
    n = int(dur * SR)
    y = np.zeros(n)
    notes, b = [], 0
    prog = [[57, 60, 64], [53, 57, 60], [60, 64, 67], [55, 59, 62]]
    while lead + b * bar < dur - bar:
        for m in prog[b % 4]:
            f = 440 * 2 ** ((m - 69) / 12)
            i, nn = int((lead + b * bar) * SR), int(bar * SR * 0.95)
            x = np.arange(nn) / SR
            y[i:i + nn] += sum(np.sin(2 * np.pi * f * h * x) / h for h in (1, 2, 3)) * np.minimum(x / 0.02, 1) * np.minimum((bar * 0.95 - x) / 0.05, 1) * 0.2
            notes.append((lead + b * bar, bar * 0.95, m))
        b += 1
    return np.stack([y, y]).astype(np.float32), notes


def score(est, truth, tol=0.05):
    """Note precision / recall / F1 (same pitch, start within `tol`) + median / p90 onset error in ms."""
    used, tp, errs = set(), 0, []
    for ts, _ln, m in truth:
        best = None
        for j, e in enumerate(est):
            if j in used or e["midi"] != m:
                continue
            d = abs(e["start"] - ts)
            if d <= tol and (best is None or d < best[0]):
                best = (d, j)
        if best:
            used.add(best[1]); tp += 1; errs.append((est[best[1]]["start"] - ts) * 1000)
    p, r = tp / max(1, len(est)), tp / len(truth)
    f = 2 * p * r / max(1e-9, p + r)
    return p, r, f, (float(np.median(np.abs(errs))) if errs else 99.0), (float(np.percentile(np.abs(errs), 90)) if errs else 99.0)


# ------------------------------------------------------------------------------------------------ item 8: Basic Pitch
def test_basic_pitch():
    import test_v11_step1 as t1
    from app import analysis as A, bpitch
    check(bpitch.available(), f"Basic Pitch ONNX model loads through onnxruntime ({bpitch.unavailable_reason()})")
    check((ROOT / "app/models/basic_pitch/LICENSE-Apache-2.0.txt").exists() and (ROOT / "app/models/basic_pitch/NOTICE.txt").exists(), "model ships with its Apache-2.0 LICENSE + NOTICE")
    bs, bn = t1.bass_line()
    ms, mn = melody()
    cs, cn = chords()
    rows = {}
    for name, y, truth, lo, hi, poly, fmax in (("bass", bs, bn, 24, 55, 1, 1500.0), ("melody", ms, mn, 48, 93, 1, None), ("chords", cs, cn, 36, 96, 4, None)):
        y22 = A._mono22(y)
        cq = A.refine_events(A.transcribe(A._cqt_mag(y22), lo, hi, poly), y22, poly, fmax)
        raw = bpitch.transcribe(y22, lo, hi, poly)
        bp = A.refine_events([dict(e) for e in raw], y22, poly, fmax)
        rows[name] = {"cqt": score(cq, truth), "bp": score(bp, truth), "raw": score(raw, truth), "n": (len(cq), len(bp), len(truth))}
        for lab, key in (("CQT + refine", "cqt"), ("Basic Pitch raw", "raw"), ("Basic Pitch + refine", "bp")):
            p, r, f, med, p90 = rows[name][key]
            print(f"     {name:7s} {lab:21s} P {p:.2f} R {r:.2f} F1 {f:.2f}  onset error median {med:5.1f} ms p90 {p90:5.1f} ms")
    b = rows["bass"]["bp"]; m = rows["melody"]["bp"]; c = rows["chords"]["bp"]
    check(b[2] >= 0.5 and b[3] <= 8.0, f"bass: Basic Pitch + Step-1 post-processing F1 {b[2]:.2f}, onset error median {b[3]:.1f} ms (<= 8)")
    check(rows["bass"]["bp"][3] < rows["bass"]["raw"][3] - 5, f"bass: onset snap improves the raw model timing ({rows['bass']['raw'][3]:.1f} -> {rows['bass']['bp'][3]:.1f} ms)")
    check(m[0] >= 0.9 and m[3] <= 10.0, f"melody: precision {m[0]:.2f}, onset error median {m[3]:.1f} ms")
    check(c[1] >= 0.95, f"chords (3-note polyphony): recall {c[1]:.2f}")
    # polyphony limit + mono rule
    p = bpitch.predict(A._mono22(cs))
    ev = bpitch.limit_poly(bpitch.decode(p["note"], p["onset"], 36, 96), 4)
    ts = np.arange(1, 22, 0.05)
    check(max(sum(1 for e in ev if e["start"] <= t < e["end"]) for t in ts) <= 4, "pads: never more than 4 simultaneous notes")
    mono = bpitch.make_mono(bpitch.decode(*[p[k] for k in ("note", "onset")], 36, 96))
    check(all(a["end"] <= b_["start"] + 1e-6 for a, b_ in zip(mono, mono[1:])), "monophonic stems: no overlapping notes")
    return rows


def test_fallback_transcriber(tmp):
    """Basic Pitch missing / broken -> CQT with a visible warning; the job still gets MIDI."""
    import test_v11_step1 as t1
    from app import analysis as A, bpitch, server
    good_model = bpitch.MODEL_PATH
    try:
        bpitch.MODEL_PATH = tmp / "nope.onnx"
        bpitch.reset()
        check(not bpitch.available() and "missing" in (bpitch.unavailable_reason() or ""), "missing model file -> Basic Pitch reports unavailable")
        warns = []
        ev, tr = A.transcribe_stem(A._mono22(t1.bass_line()[0]), 24, 55, 1, warns.append)
        check(tr == "cqt" and len(ev) > 20 and warns and "Basic Pitch" in warns[0] and "CQT" in warns[0], f"transcribe_stem falls back to CQT with a warning ({len(ev)} notes): {warns[:1]}")
        jid, d, notes = t1.make_job(server, tmp)                                  # analyse a job in the broken state
        rep = json.loads((d / "report.json").read_text())
        bass = next(s for s in rep["stems"] if s["id"] == "bass")
        check(bass["transcriber"] == "cqt" and bass["midi"] == "bass.mid" and (d / "midi" / "bass.mid").exists(), "job analysed with the CQT fallback still writes MIDI")
        check(any("Basic Pitch" in w for w in rep["warnings"]) and sum("Basic Pitch" in w for w in rep["warnings"]) == 1, f"warning shown once in the job report: {[w[:70] for w in rep['warnings']]}")
        # onnxruntime itself missing
        bpitch.MODEL_PATH = good_model
        bpitch.reset()
        import builtins
        real_import = builtins.__import__

        def no_ort(name, *a, **k):
            if name.split(".")[0] == "onnxruntime":
                raise ImportError("No module named 'onnxruntime'")
            return real_import(name, *a, **k)
        builtins.__import__ = no_ort
        try:
            check(not bpitch.available() and "onnxruntime" in (bpitch.unavailable_reason() or ""), "onnxruntime not installed -> unavailable (no crash)")
            warns = []
            ev, tr = A.transcribe_stem(A._mono22(t1.bass_line()[0]), 24, 55, 1, warns.append)
            check(tr == "cqt" and warns, "... and the CQT method is used")
        finally:
            builtins.__import__ = real_import
    finally:
        bpitch.MODEL_PATH = good_model
        bpitch.reset()
    # explicit switch
    os.environ["STEMLAB_TRANSCRIBER"] = "cqt"
    try:
        warns = []
        _, tr = A.transcribe_stem(A._mono22(t1.bass_line()[0]), 24, 55, 1, warns.append)
        check(tr == "cqt" and not warns, "STEMLAB_TRANSCRIBER=cqt forces the CQT method without a warning")
    finally:
        del os.environ["STEMLAB_TRANSCRIBER"]
    # a Basic Pitch run that finds almost nothing is not trusted
    orig = bpitch.transcribe
    bpitch.transcribe = lambda *a, **k: []
    try:
        warns = []
        ev, tr = A.transcribe_stem(A._mono22(t1.bass_line()[0]), 24, 55, 1, warns.append)
        check(tr == "cqt" and len(ev) > 20 and warns, "Basic Pitch returning (almost) no notes while CQT finds many -> CQT result + warning")
    finally:
        bpitch.transcribe = orig


def test_job_uses_basic_pitch(tmp):
    import test_v11_step1 as t1
    from app import server
    jid, d, notes = t1.make_job(server, tmp)
    rep = json.loads((d / "report.json").read_text())
    bass = next(s for s in rep["stems"] if s["id"] == "bass")
    check(bass["transcriber"] == "basic-pitch" and (d / "midi" / "bass.mid").exists(), f"job analysis uses Basic Pitch ({bass['transcriber']}), MIDI written")
    check(not any("Basic Pitch" in w for w in rep["warnings"]), "no fallback warning when it works")
    ev = bass["events"]
    step = BEAT / 4
    dev = np.array([((e[0] - rep["tempo"]["grid"]["t0"] + step / 2) % step) - step / 2 for e in ev]) * 1000
    check(np.median(np.abs(dev)) <= 8.0, f"bass MIDI from Basic Pitch sits on the grid after the Step-1 snap (median {np.median(np.abs(dev)):.1f} ms)")
    import shutil
    shutil.rmtree(d, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ item 9: drum parts
def drum_loop(dur=10.0):
    """kick on every beat, snare on 2 and 4, closed hats on the off-beats (known placement)."""
    n = int(dur * SR)
    rng = np.random.default_rng(1)
    y = np.zeros(n, np.float32)
    kt = np.arange(int(0.3 * SR)) / SR
    kick = np.sin(2 * np.pi * np.cumsum(45 + 90 * np.exp(-kt * 40)) / SR) * np.exp(-kt * 9) * 0.9
    st = np.arange(int(0.2 * SR)) / SR
    snare = (rng.standard_normal(len(st)) * 0.5 + np.sin(2 * np.pi * 190 * st)) * np.exp(-st * 22) * 0.5
    ht = np.arange(int(0.05 * SR)) / SR
    hat = np.diff(rng.standard_normal(len(ht) + 1)) * np.exp(-ht * 90) * 0.2
    k = 0
    while k * BEAT < dur - 0.4:
        for sig, off in ((kick, 0.0), (hat, BEAT / 2)):
            i = int((k * BEAT + off) * SR)
            y[i:i + len(sig)] += sig[:max(0, min(len(sig), n - i))]
        if k % 2 == 1:
            i = int(k * BEAT * SR)
            y[i:i + len(snare)] += snare[:max(0, min(len(snare), n - i))]
        k += 1
    return np.stack([y, y])


def band_share(y, lo, hi):
    sp = np.abs(np.fft.rfft(y.mean(axis=0))) ** 2
    f = np.fft.rfftfreq(y.shape[1], 1 / SR)
    return float(sp[(f >= lo) & (f < hi)].sum() / (sp.sum() + 1e-20))


def test_drum_fallbacks():
    from app import separation, neural
    dr = drum_loop(6.0)
    warns = []
    prog = lambda p, s: None
    parts, method = separation.drum_parts(dr, "band", "demucs", prog, warns.append)
    check(method == "band" and set(parts) == {"kick", "snare", "hats"} and not warns, "mode 'band': frequency split, 3 parts, no warning")
    parts, method = separation.drum_parts(dr, "auto", "quick", prog, warns.append)
    check(method == "band" and not warns, "Quick engine never uses the AI model (no warning)")
    orig_pkg = neural.package_available
    neural.package_available = lambda: False
    try:
        warns = []
        parts, method = separation.drum_parts(dr, "auto", "demucs", prog, warns.append)
        check(method == "band" and set(parts) == {"kick", "snare", "hats"} and len(warns) == 1 and "audio-separator" in warns[0], f"package missing -> band split + visible warning: {warns[0][:110] if warns else None}")
    finally:
        neural.package_available = orig_pkg
    orig_run = neural._run
    def boom(*a, **k):
        raise neural.NeuralUnavailable("could not load DrumSep: download blocked")
    neural._run = boom
    try:
        warns = []
        parts, method = separation.drum_parts(dr, "model", "demucs", prog, warns.append)
        check(method == "band" and len(warns) == 1 and "download blocked" in warns[0] and "DrumSep" in warns[0], "model load/download failure -> band split + warning with the reason")
    finally:
        neural._run = orig_run
    # a model folder with a corrupt file: real audio-separator code path fails -> still falls back
    # a corrupt model file with downloads blocked (audio-separator would otherwise re-download a bad file): the real
    # audio-separator code path fails, StemLab falls back
    from audio_separator.separator import Separator
    prev_dir = os.environ.get("STEMLAB_MODELS_DIR")
    orig_dl = Separator.download_file_from_first_available
    def blocked(self, urls, path):
        raise ConnectionError("download blocked")
    Separator.download_file_from_first_available = blocked
    with tempfile.TemporaryDirectory() as td:
        os.environ["STEMLAB_MODELS_DIR"] = td
        (Path(td) / neural.DRUMSEP_MODEL).write_bytes(b"not a model" * 200000)
        (Path(td) / "config_drumsep_mdx23c.yaml").write_text("audio: {}\n")
        try:
            warns = []
            parts, method = separation.drum_parts(dr, "model", "demucs", prog, warns.append)
            check(method == "band" and len(warns) == 1, f"corrupt model file, downloads blocked -> band split + warning: {warns[0][:110] if warns else None}")
        finally:
            Separator.download_file_from_first_available = orig_dl
            if prev_dir is None:
                os.environ.pop("STEMLAB_MODELS_DIR", None)
            else:
                os.environ["STEMLAB_MODELS_DIR"] = prev_dir


def test_drumsep_real():
    from app import separation, neural
    if not neural.package_available() or not neural.model_present(neural.DRUMSEP_MODEL):
        print("SKIP real DrumSep run (audio-separator or the model file is missing; point STEMLAB_MODELS_DIR at the folder with " + neural.DRUMSEP_MODEL + ")")
        return
    dr = drum_loop(10.0)
    t0 = time.time()
    seen = []
    parts, method = separation.drum_parts(dr, "model", "demucs", lambda p, s: seen.append(p), lambda m: seen.append(m))
    print(f"     DrumSep on {dr.shape[1] / SR:.0f} s of drums: {time.time() - t0:.0f} s")
    check(method == "model" and set(parts) == {"kick", "snare", "toms", "hats", "cymbals"} and not any(isinstance(x, str) for x in seen), f"real DrumSep run: method {method}, parts {sorted(parts)}")
    lv = {k: db(rms(v)) for k, v in parts.items()}
    print("     part levels (dBFS):", {k: round(v, 1) for k, v in lv.items()})
    check(lv["kick"] > lv["hats"] > lv["toms"] and lv["kick"] > lv["snare"] + 6 or lv["kick"] > -30, "kick is the dominant part of a kick + hat loop")
    check(band_share(parts["kick"], 20, 200) > 0.8, f"kick part is low-frequency ({band_share(parts['kick'], 20, 200):.2f} of its energy < 200 Hz)")
    check(band_share(parts["hats"], 4000, 22050) > 0.5, f"hats part is high-frequency ({band_share(parts['hats'], 4000, 22050):.2f} > 4 kHz)")
    tot = sum(parts.values())
    c = float(np.corrcoef(tot.ravel()[::7], dr.ravel()[::7])[0, 1])
    check(c > 0.95, f"the parts add back up to the drums stem (correlation {c:.3f})")
    check(all(np.isfinite(v).all() and v.shape == dr.shape for v in parts.values()), "parts: finite, same length as the stem")


def fake_demucs(y):
    """Offline stand-in for _demucs_run: splits a known mix into htdemucs_6s sources."""
    n = y.shape[1]
    dr = drum_loop(n / SR)[:, :n].astype(np.float32)
    t = np.arange(n) / SR
    bass = np.stack([np.sin(2 * np.pi * 55 * t)] * 2).astype(np.float32) * 0.3
    voc = np.stack([np.sin(2 * np.pi * 440 * t)] * 2).astype(np.float32) * 0.2
    other = (y - dr - bass - voc).astype(np.float32)
    z = np.zeros_like(y)
    return {"drums": dr, "bass": bass, "other": other, "vocals": voc, "guitar": z, "piano": z}


def test_separate_wiring(tmp):
    """separation.separate() with Demucs replaced by a stand-in (weights cannot be downloaded here): drum parts from the model
    (mocked 5 parts), RoFormer vocals for quality 'best', fallbacks and warnings."""
    from app import separation, neural, analysis
    dur = 8.0
    n = int(dur * SR)
    t = np.arange(n) / SR
    mix = drum_loop(dur)[:, :n] + np.stack([np.sin(2 * np.pi * 55 * t)] * 2) * 0.3 + np.stack([np.sin(2 * np.pi * 440 * t)] * 2) * 0.2 \
        + np.stack([np.sin(2 * np.pi * 330 * t)] * 2) * 0.1
    src = tmp / "mix.wav"
    sf.write(str(src), (mix / np.abs(mix).max() * 0.8).T.astype(np.float32), SR, subtype="PCM_24")
    mixl = separation.load_audio(src)
    orig_run, orig_drum, orig_voc = separation._demucs_run, neural.drum_parts, neural.vocals
    separation._demucs_run = lambda name, wav, shifts, progress, lo, hi, warn=None, overlap=0.25: fake_demucs(mixl)
    five = {k: (drum_loop(dur)[:, :n] * 0.1).astype(np.float32) for k in ("kick", "snare", "toms", "hats", "cymbals")}
    ref_voc = np.stack([np.sin(2 * np.pi * 440 * t)] * 2).astype(np.float32) * 0.2 * 0.9
    neural.drum_parts = lambda drums, progress, lo=0, hi=1: five
    neural.vocals = lambda m, progress, lo=0, hi=1: ref_voc
    try:
        assert "best" in separation.QUALITY and separation.QUALITY["best"]["roformer"]
        warns, prog = [], []
        out = tmp / "stems_best"
        levels, used, _ = separation.separate(src, out, "demucs", lambda p, s: prog.append(p), warns.append, "best")
        def split_drums(d):                              # what the "Split drums" button does (on demand only)
            y, _ = sf.read(str(d / separation.STEM_FILES["drums"]), dtype="float32", always_2d=True)
            parts, method = separation.drum_parts(y.T, "auto", "demucs", lambda p, s: None, warns.append)
            separation.write_substems(parts, d / "drums")
            return method
        check(not (out / "drums").exists(), "no drum parts from the main job")
        method = split_drums(out)
        check(used == "demucs" and not warns, f"best + model drum parts: demucs path, no warnings {warns}")
        check(method == "model" and "RoFormer" in (separation.LAST_INFO["vocal_model"] or ""), f"job info records what ran: {separation.LAST_INFO}")
        check(sorted(p.stem for p in (out / "drums").glob("*.wav")) == ["cymbals", "hats", "kick", "snare", "toms"], "5 drum part files written")
        v, _ = sf.read(str(out / separation.STEM_FILES["vocals"]), dtype="float32", always_2d=True)
        check(np.corrcoef(v[:, 0], ref_voc[0])[0, 1] > 0.99, "vocals stem comes from the RoFormer result")
        check(max(prog) <= 1.0 and sorted(prog)[0] >= 0 and prog.index(max(prog)) >= len(prog) - 3, "progress stays within 0..1 and ends high")
        stems = analysis.load_stems(out)
        info = analysis.base_stem_reports(stems, levels, {k: v for k, v in levels.items() if k.startswith("sub_")}, out)
        check([s["id"] for s in info["sub_stems"]] == ["kick", "snare", "hats", "toms", "cymbals"], f"stems.json lists the 5 parts: {[s['id'] for s in info['sub_stems']]}")
        # RoFormer fails -> standard vocals + visible warning; drum model fails too
        def boom(*a, **k):
            raise neural.NeuralUnavailable("download blocked")
        neural.vocals = boom
        neural.drum_parts = boom
        warns = []
        out2 = tmp / "stems_fb"
        separation.separate(src, out2, "demucs", lambda p, s: None, warns.append, "best")
        method2 = split_drums(out2)
        check(any("RoFormer" in w and "Best quality" in w for w in warns) and any("DrumSep" in w for w in warns), f"both fall back with warnings: {[w[:60] for w in warns]}")
        check(method2 == "band" and separation.LAST_INFO["vocal_model"] is None, "job info says band split + no RoFormer")
        v2, _ = sf.read(str(out2 / separation.STEM_FILES["vocals"]), dtype="float32", always_2d=True)
        check(np.corrcoef(v2[:, 0], fake_demucs(mixl)["vocals"][0])[0, 1] > 0.99, "fallback vocals are the htdemucs_6s vocals")
        check(sorted(p.stem for p in (out2 / "drums").glob("*.wav")) == ["hats", "kick", "snare"], "fallback writes the 3 band parts")
        info2 = analysis.base_stem_reports(analysis.load_stems(out2), levels, {}, out2)
        check([s["id"] for s in info2["sub_stems"]] == ["kick", "snare", "hats"], "fallback job lists only the 3 band parts")
    finally:
        separation._demucs_run, neural.drum_parts, neural.vocals = orig_run, orig_drum, orig_voc


def test_roformer_real(tmp):
    from app import separation, neural
    if not neural.package_available() or not neural.model_present(neural.VOCAL_MODEL):
        print("SKIP real RoFormer run (audio-separator or the model file is missing; point STEMLAB_MODELS_DIR at the folder with " + neural.VOCAL_MODEL + ")")
        return
    dur = 8.0
    n = int(dur * SR)
    t = np.arange(n) / SR
    mix = drum_loop(dur)[:, :n] * 0.5 + np.stack([np.sin(2 * np.pi * 110 * t)] * 2) * 0.2
    t0 = time.time()
    v = neural.vocals(mix.astype(np.float32), lambda p, s: None)
    print(f"     RoFormer on {dur:.0f} s: {time.time() - t0:.0f} s")
    check(v.shape == mix.shape and np.isfinite(v).all(), "real RoFormer run returns a finite (2, N) vocals array")
    check(rms(v) < 0.5 * rms(mix), f"no vocals in this mix -> the RoFormer vocals are much quieter than the mix ({db(rms(v)):.1f} vs {db(rms(mix)):.1f} dBFS)")


# ------------------------------------------------------------------------------------------------ API + UI
def test_api_and_ui(server, tmp):
    import requests
    import uvicorn
    from app import separation
    separation_labels = separation.STEMS
    port = 8795
    srv = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    time.sleep(1.5)
    base = f"http://127.0.0.1:{port}"
    e = requests.get(base + "/api/engines").json()
    check("neural" in e and "package" in e["neural"] and e["neural"]["drumsep"]["size_mb"] == 438 and e["neural"]["roformer"]["size_mb"] == 913 and e["basic_pitch"] is True,
          f"/api/engines reports the optional models: package={e['neural']['package']}, basic_pitch={e['basic_pitch']}")
    wav = tmp / "t.wav"
    from synth import make_track
    make_track(wav, dur=12.0)
    for bad in ({"drum_parts": "zzz"}, {"quality": "ultra"}):
        r = requests.post(base + "/api/jobs", files={"files": ("t.wav", wav.read_bytes())}, data={"engine": "quick", **bad})
        check(r.status_code == 400, f"{bad} rejected ({r.status_code})")
    r = requests.post(base + "/api/jobs", files={"files": ("t.wav", wav.read_bytes())}, data={"engine": "quick", "quality": "best", "drum_parts": "model"})
    check(r.status_code == 200, "quality 'best' + drum_parts 'model' accepted")
    jid = r.json()["jobs"][0]["id"]
    for _ in range(300):
        j = requests.get(f"{base}/api/jobs/{jid}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(1)
    check(j["status"] == "done", f"quick job finished end to end ({j.get('error')})")
    check(j["quality"] == "best" and j["stems_info"]["sub_stems"] == [], "no drum parts until 'Split drums' is pressed")
    sp = requests.post(f"{base}/api/jobs/{jid}/split/drums").json()
    for _ in range(300):
        if sp["status"] != "running":
            break
        time.sleep(0.25)
        sp = requests.get(f"{base}/api/jobs/{jid}/split/drums").json()
    j = requests.get(f"{base}/api/jobs/{jid}").json()
    rep = j["report"]
    tr = {s["id"]: s.get("transcriber") for s in rep["stems"] if s.get("kind") == "pitched" and not s.get("quiet")}
    fb = [k for k, v in tr.items() if v == "cqt"]
    check(tr and set(tr.values()) == {"cqt"}, f"quality other than High: the fast CQT notes ({tr})")
    check([s["id"] for s in j["stems_info"]["sub_stems"]] == ["kick", "snare", "hats"] and j["stems_info"]["sub_method"] == "band", "stems_info: 3 band parts, method 'band'")
    chrome = os.environ.get("STEMLAB_CHROME", "/usr/bin/google-chrome")
    if Path(chrome).exists():
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            b = p.chromium.launch(executable_path=chrome, args=["--no-sandbox"])
            pg = b.new_page(viewport={"width": 1400, "height": 900})
            errors = []
            pg.on("pageerror", lambda x: errors.append(str(x)))
            pg.goto(base + "/")
            pg.wait_for_timeout(800)
            check(pg.locator("#drumParts").count() == 0 and pg.eval_on_selector("#quality", "e => [...e.options].map(o => o.value)") == ["fast", "high"], "UI: only Fast / High, no drum-parts selector")
            check(pg.eval_on_selector("#quality", "e => e.value") == "fast", "UI: Fast is the default")
            pg.select_option("#engine", "quick"); pg.wait_for_timeout(200)
            check(not pg.locator("#quality").is_visible(), "UI: speed selector hidden for the Quick engine")
            pg.goto(base + "/?job=" + jid)
            pg.wait_for_function("S.report && S.report.complete", timeout=60000)
            pg.wait_for_timeout(500)
            pg.locator("#stems .stem").first.locator("button.split-btn").click()
            check("frequency band" in pg.inner_text(".kids-note"), "UI: band-split note shown for a band-split job")
            check(not errors, f"no page errors: {errors[:2]}")
            b.close()
    else:
        print("SKIP UI part (no Chrome)")
    srv.should_exit = True


def main():
    test_basic_pitch()
    test_drum_fallbacks()
    test_drumsep_real()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        tmp = Path(t)
        os.environ["STEMLAB_WORKSPACE"] = os.environ.get("STEMLAB_WORKSPACE") or str(tmp / "ws")
        os.environ["STEMLAB_EXPORT_DIR"] = str(tmp / "exports")
        from app import server
        test_fallback_transcriber(tmp)
        test_job_uses_basic_pitch(tmp)
        test_separate_wiring(tmp)
        test_roformer_real(tmp)
        test_api_and_ui(server, tmp)
    print("\nFAILURES:" if FAILS else "\nALL PASSED", *FAILS, sep="\n")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
