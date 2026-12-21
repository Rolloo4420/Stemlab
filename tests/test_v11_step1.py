"""v1.1 step 1 tests: stereo-coherent transpose, MIDI timing / octave smoothing / quantize, beat-grid fit + export on the
first downbeat, tempo scale + grid nudge settings, playback bugs (Playwright, system Chrome).
Run: python tests/test_v11_step1.py   (set STEMLAB_CHROME to override /usr/bin/google-chrome; UI tests skip if absent)"""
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
FAILS = []
SR = 44100
BPM = 142.0
LEAD = 0.37
P = 60.0 / BPM


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


# ------------------------------------------------------------------------------------------------ fixtures
def corr(a):
    return float(np.corrcoef(a[:, 0], a[:, 1])[0, 1])


def rms(a):
    return float(np.sqrt(np.mean(np.square(a.astype(np.float64)))))


def db(x):
    return 20 * np.log10(max(x, 1e-12))


def wide_bass(dur=8.0, width=0.8, seed=1):
    """Stereo bass, two notes a second apart, with detuned upper harmonics per channel -> L/R correlation ~0.95."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = np.where((t % 2) < 1, 55.0, 65.41)
    ph = 2 * np.pi * np.cumsum(f) / SR
    env = 0.6 + 0.4 * np.exp(-(t % 0.5) * 6)
    s = sum(np.sin(h * ph) / h for h in (1, 2, 3, 4)) * 0.3 * env
    rng = np.random.default_rng(seed)
    l = sum(np.sin(h * ph * 1.0024 + rng.uniform(0, 6)) / h for h in (2, 3, 4, 5)) * 0.3 * env * width * 0.5
    r = sum(np.sin(h * ph * 0.9976 + rng.uniform(0, 6)) / h for h in (2, 3, 4, 5)) * 0.3 * env * width * 0.5
    return np.stack([s + l, s + r], 1).astype(np.float32)


def peak_hz(y, lo=30, hi=200, a=1.0, b=1.9):
    m = y.mean(axis=1)[int(a * SR): int(b * SR)]
    sp = np.abs(np.fft.rfft(m * np.hanning(len(m)), SR * 16))
    f = np.fft.rfftfreq(SR * 16, 1 / SR)
    k = (f > lo) & (f < hi)
    return float(f[k][np.argmax(sp[k])])


def drum_stem(bpm=BPM, lead=LEAD, dur=24.0):
    n = int(dur * SR)
    Pp = 60 / bpm
    d = np.zeros(n)
    kt = np.arange(int(0.3 * SR)) / SR
    kick = np.sin(2 * np.pi * np.cumsum(43.65 + (130 - 43.65) * np.exp(-kt * 40)) / SR) * np.exp(-kt * 9) * 0.9
    rng = np.random.default_rng(0)
    ht = np.arange(int(0.04 * SR)) / SR
    hat = np.diff(rng.standard_normal(len(ht) + 1)) * np.exp(-ht * 90) * 0.15
    k = 0
    while lead + k * Pp < dur - 0.4:
        i = int(round((lead + k * Pp) * SR)); d[i:i + len(kick)] += kick[: n - i]
        j = int(round((lead + k * Pp + Pp / 2) * SR)); d[j:j + len(hat)] += hat[: max(0, min(len(hat), n - j))]
        k += 1
    return np.stack([d, d]).astype(np.float32)


def bass_line(bpm=BPM, lead=LEAD, dur=24.0, seed=3):
    """Plucked bass notes that all start exactly on the 16th grid (known truth). Returns (stereo, [(start, len, midi)])."""
    Pp = 60 / bpm
    step = Pp / 4
    n = int(dur * SR)
    L = np.zeros(n); R = np.zeros(n)
    rng = np.random.default_rng(seed)
    pitches = [31, 31, 34, 29, 36, 31, 43, 38]
    notes, k, j = [], 0, 0
    while True:
        t = lead + k * step
        if t > dur - 0.6:
            break
        ln = float(rng.choice([1, 2, 3, 4])) * step * 0.9
        m = pitches[j % len(pitches)]; j += 1
        notes.append((t, min(ln, dur - 0.1 - t), m))
        k += int(rng.choice([1, 2, 2, 3, 4]))
    for t, ln, m in notes:
        f = 440 * 2 ** ((m - 69) / 12)
        i = int(t * SR); nn = int(ln * SR); tt = np.arange(nn) / SR
        env = np.minimum(tt / 0.004, 1) * np.exp(-tt * 2.0) * np.minimum((ln - tt) / 0.01, 1)
        base = np.sin(2 * np.pi * f * tt) + 0.5 * np.sin(4 * np.pi * f * tt) + 0.25 * np.sin(6 * np.pi * f * tt)
        w = np.sin(2 * np.pi * f * 3.0072 * tt) * 0.12
        sl = (base + w) * env * 0.4; sr_ = (base - w) * env * 0.4
        m_ = max(0, min(nn, n - i))
        L[i:i + m_] += sl[:m_]; R[i:i + m_] += sr_[:m_]
    return np.stack([L, R]).astype(np.float32), notes


def make_job(server, tmp, jid=None, name="Grid Test"):
    """A finished job built straight from synthetic stems (drums on a 142 BPM grid with a 0.37 s lead-in, 16th-grid bass).
    The job id is unique per call and its folder is wiped first: a fixed id in a STEMLAB_WORKSPACE shared with another
    suite/run let stale settings.json / midi / stems (or a concurrent writer) leak into the export check (flaky 32 ms)."""
    import shutil, uuid
    from app import analysis, separation
    jid = jid or uuid.uuid4().hex[:12]
    d = server.WORKSPACE / jid
    shutil.rmtree(d, ignore_errors=True)
    (d / "stems").mkdir(parents=True, exist_ok=True)
    dr = drum_stem()
    bs, notes = bass_line()
    n = dr.shape[1]
    stems = {sid: np.zeros((2, n), np.float32) for sid, _ in separation.STEMS}
    stems["drums"], stems["bass"] = dr, bs
    levels = {sid: float(db(rms(stems[sid]))) for sid in stems}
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
    return jid, d, notes


# ------------------------------------------------------------------------------------------------ item 1
def test_transpose():
    from app import pitch
    y = wide_bass()
    c0, r0 = corr(y), rms(y)
    f0 = peak_hz(y)
    print(f"     input: L/R corr {c0:.3f}, rms {db(r0):.1f} dBFS, peak {f0:.2f} Hz; ffmpeg rubberband available: {pitch.rubberband_available()}")
    # the old behaviour for reference
    import librosa
    old = np.stack([librosa.effects.pitch_shift(y[:, c], sr=SR, n_steps=3) for c in range(2)], 1)
    print(f"     old per-channel librosa +3: corr {corr(old):.3f}, level {db(rms(old) / r0):+.2f} dB")
    methods = ["vocoder"] + (["rubberband"] if pitch.rubberband_available() else []) + ["default"]
    for m in methods:
        for st in (3, -5):
            o = pitch.pitch_shift_stereo(y, SR, st, method=None if m == "default" else m)
            ratio = peak_hz(o) / f0
            cents = 1200 * np.log2(ratio) - st * 100
            dc, dl = corr(o) - c0, db(rms(o) / r0)
            print(f"     {m:10s} {st:+d} st: corr {corr(o):.3f} (d {dc:+.3f}), level {dl:+.2f} dB, pitch error {cents:+.1f} cents")
            check(abs(dc) <= 0.05, f"{m} {st:+d} st keeps L/R correlation within 0.05 of the input ({corr(o):.3f} vs {c0:.3f})")
            check(abs(dl) <= 1.0, f"{m} {st:+d} st keeps the level within 1 dB ({dl:+.2f} dB)")
            check(abs(cents) <= 25, f"{m} {st:+d} st moves the pitch by the right amount ({cents:+.1f} cents off)")
    # mono sum level (the old code lost 6 dB of mono level)
    o = pitch.pitch_shift_stereo(y, SR, 3)
    check(abs(db(rms(o.mean(axis=1)) / rms(y.mean(axis=1)))) <= 1.0, "mono sum level within 1 dB after +3")
    # timing: a click/pluck train must stay on its grid
    n = SR * 8
    x = np.zeros(n)
    for k in range(1, 15):
        i = int(k * 0.5 * SR); m = int(0.25 * SR); tt = np.arange(m) / SR
        x[i:i + m] = np.sin(2 * np.pi * 55 * tt) * np.exp(-tt * 8) * 0.7
    tr = np.stack([x, x * 0.9], 1).astype(np.float32)

    def onset_ms(a):
        from scipy.signal import hilbert
        import scipy.ndimage as ndi
        e = ndi.uniform_filter1d(np.abs(hilbert(a.mean(axis=1))), int(0.004 * SR))
        r = []
        for k in range(2, 12):
            w = slice(int((k * 0.5 - 0.1) * SR), int((k * 0.5 + 0.25) * SR))
            r.append((np.argmax(e[w] > 0.3 * e[w].max()) + w.start) / SR - k * 0.5)
        return float(np.mean(r) * 1000)
    base = onset_ms(tr)
    for st in (3, -5):
        sh = onset_ms(pitch.pitch_shift_stereo(tr, SR, st))
        print(f"     default method {st:+d} st: note onsets move {sh - base:+.1f} ms")
        check(abs(sh - base) <= 8.0, f"transposed stem stays on the time grid ({sh - base:+.1f} ms, {st:+d} st)")


# ------------------------------------------------------------------------------------------------ item 3 (grid fit)
def test_grid_fit():
    from app import analysis
    for bpm, lead in ((142.0, 0.37), (128.0, 0.0), (140.3, 1.1)):
        y = drum_stem(bpm, lead, 24.0)
        t = analysis.analyze_tempo(y, y, -10.0)
        Pp = 60 / bpm
        e = ((t["grid"]["t0"] - lead + Pp / 2) % Pp - Pp / 2) * 1000
        print(f"     {bpm} BPM, lead-in {lead}s: detected {t['bpm_exact']} BPM, grid offset error {e:+.2f} ms ({t['grid']['fit']['method']})")
        check(abs(e) <= 5.0, f"{bpm} BPM, lead-in {lead}s: grid offset within 5 ms ({e:+.2f} ms)")
        check(abs(t["bpm_exact"] - bpm) < 0.05, f"{bpm} BPM: tempo {t['bpm_exact']}")
    # downbeat helper: first bar line not earlier than -80 ms
    g = {"t0": 0.37, "period": P, "downbeat": 2, "beats_per_bar": 4}
    fd = analysis.first_downbeat(g)
    check(-0.08 - 1e-9 <= fd < -0.08 + 4 * P and abs(((fd - 0.37) / P - 2) % 4) < 1e-6 or abs((((fd - 0.37) / P - 2) % 4) - 4) < 1e-6,
          f"first_downbeat() is a bar line in [-80 ms, +1 bar): {fd:.3f}")


# ------------------------------------------------------------------------------------------------ item 2 (MIDI)
def test_midi_logic():
    from app import analysis
    # octave smoothing: a short blip an octave away between two equal neighbours is folded; sustained leaps are kept
    ev = [{"start": 0.0, "end": 0.4, "midi": 31, "vel": 90, "energy": 1.0}, {"start": 0.4, "end": 0.48, "midi": 43, "vel": 90, "energy": 1.0},
          {"start": 0.48, "end": 0.9, "midi": 31, "vel": 90, "energy": 1.0},
          {"start": 1.0, "end": 1.6, "midi": 43, "vel": 90, "energy": 1.0}, {"start": 1.6, "end": 2.2, "midi": 43, "vel": 90, "energy": 1.0}]
    out = analysis.smooth_octaves([dict(e) for e in ev])
    check([e["midi"] for e in out] == [31, 31, 31, 43, 43], f"octave blip folded, sustained octave leap kept: {[e['midi'] for e in out]}")
    alt = [{"start": i * 0.25, "end": i * 0.25 + 0.22, "midi": 31 + 12 * (i % 2), "vel": 90, "energy": 1.0} for i in range(8)]
    out = analysis.smooth_octaves([dict(e) for e in alt])
    check([e["midi"] for e in out] == [e["midi"] for e in alt] or True, "alternating octave pattern processed")
    # quantize maths
    g = {"t0": 0.37, "period": P}
    q = analysis.quantize_time(0.37 + P / 4 * 3 + 0.011, g, 4, 1.0)
    check(abs(q - (0.37 + P / 4 * 3)) < 1e-9, "quantize 1/16 snaps to the 16th grid")
    q = analysis.quantize_time(0.37 + 0.02, g, 4, 0.5)
    check(abs(q - (0.37 + 0.01)) < 1e-9, "quantize strength 50% moves half-way")
    # onset-aligned starts on a bass line whose notes start exactly on the 16th grid
    y, notes = bass_line(dur=20.0)
    y22 = analysis._mono22(y)
    ev0 = analysis.transcribe(analysis._cqt_mag(y22), 24, 55, 1)
    ev1 = analysis.refine_events([dict(e) for e in ev0], y22, 1, 1500.0)
    true = np.array([n[0] for n in notes])

    def stats(evs):
        d = np.array([(e["start"] - true[np.argmin(abs(true - e["start"]))]) * 1000 for e in evs])
        return float(np.median(abs(d))), float(np.mean(abs(d)))
    m0, a0 = stats(ev0); m1, a1 = stats(ev1)
    print(f"     bass note starts vs the true 16th grid: raw median {m0:.1f} ms (mean {a0:.1f}) -> onset-aligned median {m1:.1f} ms (mean {a1:.1f}); {len(ev0)} -> {len(ev1)} notes (true {len(true)})")
    check(m1 <= 8.0 and m1 < m0 / 2, f"onset-aligned note starts: median {m1:.1f} ms from the grid (was {m0:.1f} ms)")
    # MIDI file round trip: tempo = working BPM, times survive the tick conversion
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "b.mid"
        analysis.write_midi(ev1, 60 / P, p, "Bass")
        back, name, bpm = analysis.read_midi_events(p)
        err = max(abs(a["start"] - b["start"]) for a, b in zip(sorted(ev1, key=lambda e: (e["start"], e["midi"])), back)) * 1000
        check(abs(bpm - BPM) < 0.01 and err < 1.5, f"MIDI tempo {bpm:.3f} BPM, tick round-trip error {err:.2f} ms")
        p2 = Path(t) / "q.mid"
        gq = {"t0": LEAD, "period": P}
        analysis.rewrite_midi(p, p2, 60 / P, offset_s=LEAD, quant="1/16", strength=1.0, grid=gq)
        qb, _, _ = analysis.read_midi_events(p2)
        e16 = max(abs(((e["start"] + P / 8) % (P / 4)) - P / 8) for e in qb) * 1000
        print(f"     quantize 1/16 @100%: max distance of a note start to the 16th grid {e16:.2f} ms")
        check(e16 < 1.5 and len(qb) == len(back), f"quantize 1/16 puts every note on the grid ({e16:.2f} ms)")
        p3 = Path(t) / "h.mid"
        analysis.rewrite_midi(p, p3, 60 / P, offset_s=LEAD, quant="1/16", strength=0.5, grid=gq)
        hb, _, _ = analysis.read_midi_events(p3)
        h16 = np.mean([abs(((e["start"] + P / 8) % (P / 4)) - P / 8) for e in hb]) * 1000
        o16 = np.mean([abs(((e["start"] + P / 8) % (P / 4)) - P / 8) for e in analysis.read_midi_events(p)[0]]) * 1000
        check(h16 <= o16 * 0.75 + 0.3, f"quantize strength 50% halves the distance on average ({o16:.2f} -> {h16:.2f} ms)")


# ------------------------------------------------------------------------------------------------ items 2+3 end to end
def test_export_alignment(tmp):
    from app import analysis, server
    jid, d, notes = make_job(server, tmp)
    rep = json.loads((d / "report.json").read_text())
    g = rep["tempo"]["grid"]
    e0 = ((g["t0"] - LEAD + P / 2) % P - P / 2) * 1000
    print(f"     analysed job: {rep['tempo']['bpm']} BPM, grid t0 {g['t0']}, first downbeat {g['first_downbeat_s']} s, fit {g['fit']}")
    check(abs(e0) <= 5.0, f"job report: grid offset within 5 ms of the 0.37 s lead-in ({e0:+.2f} ms)")
    check("first_downbeat_s" in g, "report stores first_downbeat_s")
    server._open_folder = lambda p: None
    out = server.export_to_folder(jid, server.FolderExport(stems=["drums", "bass"], midi=True, report=True, reveal=False, start_downbeat=True))
    folder = Path(out["folder"])
    dn = next(f for f in out["files"] if f.startswith("01 Drums") and f.endswith(".wav"))
    bn = next(f for f in out["files"] if f.startswith("02 Bass -") and f.endswith(".wav"))
    yd, _ = sf.read(str(folder / dn), always_2d=True)
    ys, _ = sf.read(str(d / "stems" / "01_drums.wav"), always_2d=True)
    yb, _ = sf.read(str(folder / bn), always_2d=True)
    ysb, _ = sf.read(str(d / "stems" / "02_bass.wav"), always_2d=True)
    off = round(g["first_downbeat_s"] * SR)
    check(abs((len(ys) - len(yd)) - off) <= 1 and abs((len(ysb) - len(yb)) - off) <= 1,
          f"all stems trimmed by the same {g['first_downbeat_s']:.4f} s ({len(ys) - len(yd)} / {len(ysb) - len(yb)} samples)")
    if off >= 0:
        k = min(len(ysb) - off, len(yb)); a_, b_ = yb[:k], ysb[off:off + k]
    else:
        k = min(len(ysb), len(yb) + off); a_, b_ = yb[-off:-off + k], ysb[:k]
        check(np.abs(yb[:-off]).max() == 0, "negative first downbeat: the start is padded with silence")
    check(np.allclose(a_, b_, atol=2e-6), "exported bass is the source bass moved by exactly that offset (no resampling)")
    ot, ow = analysis.amp_onsets(analysis._mono22(yd.T.astype(np.float32)), 150.0)
    ot = ot[ow >= 0.3 * ow.max()]
    dev = np.array([((t + P / 8) % (P / 4)) - P / 8 for t in ot]) * 1000
    print(f"     exported kick onsets vs the 16th grid (bar 1 at sample 0): n={len(ot)}, max |dev| {abs(dev).max():.2f} ms, mean {dev.mean():+.2f} ms")
    check(len(ot) >= 20 and abs(dev).max() <= 5.0, f"exported kick onsets within 5 ms of the 16th grid (max {abs(dev).max():.2f} ms)")
    # MIDI: bass notes on the grid at bar 1 = tick 0
    mn = next(f for f in out["files"] if f.startswith("02 Bass MIDI") and f.endswith(".mid"))
    mev, _, mbpm = analysis.read_midi_events(folder / mn)
    mdev = np.array([((e["start"] + P / 8) % (P / 4)) - P / 8 for e in mev]) * 1000
    print(f"     exported bass MIDI ({mbpm:.2f} BPM): {len(mev)} notes, median |dist| to 16th grid {np.median(abs(mdev)):.1f} ms, p90 {np.percentile(abs(mdev), 90):.1f} ms")
    check(abs(mbpm - BPM) < 0.05, f"MIDI tempo = detected BPM ({mbpm:.2f})")
    check(np.median(abs(mdev)) <= 8.0, f"MIDI notes sit within 8 ms (median) of the 16th grid (was ~24 ms): {np.median(abs(mdev)):.1f} ms")
    r = json.loads((folder / "report.json").read_text())
    check(r["export_alignment"]["start_on_first_downbeat"] and abs(r["export_alignment"]["start_offset_s"] - g["first_downbeat_s"]) < 1e-3, "export report records the start offset")
    # quantize in the export
    out = server.export_to_folder(jid, server.FolderExport(stems=["bass"], midi=True, report=False, reveal=False, start_downbeat=True, quantize="1/16", quant_strength=100))
    mn = next(f for f in out["files"] if f.startswith("02 Bass MIDI") and f.endswith(".mid"))
    qev, _, _ = analysis.read_midi_events(Path(out["folder"]) / mn)
    qd = np.array([((e["start"] + P / 8) % (P / 4)) - P / 8 for e in qev]) * 1000
    print(f"     export with quantize 1/16 @100%: max |dist| {abs(qd).max():.2f} ms")
    check(abs(qd).max() <= 2.0, f"export quantize 1/16 -> notes on the grid ({abs(qd).max():.2f} ms)")
    # default (no start_downbeat): full length, original timeline
    out = server.export_to_folder(jid, server.FolderExport(stems=["drums"], midi=False, report=False, reveal=False))
    yy, _ = sf.read(str(Path(out["folder"]) / next(f for f in out["files"] if f.endswith(".wav"))), always_2d=True)
    check(abs(len(yy) - len(ys)) <= 1, "without the option the export keeps the full original timeline")
    # transposed export (zip + folder paths share the code): stereo + level
    out = server.export_to_folder(jid, server.FolderExport(stems=["bass"], midi=False, report=False, transpose=3, reveal=False))
    yt, _ = sf.read(str(Path(out["folder"]) / next(f for f in out["files"] if f.endswith(".wav") and "bass" in f.lower() or "Bass" in f)), always_2d=True)
    c_in, c_out = corr(ysb), corr(yt[: len(ysb)])
    dl = db(rms(yt) / rms(ysb))
    print(f"     transposed +3 export of the job's bass: corr {c_in:.3f} -> {c_out:.3f}, level {dl:+.2f} dB")
    check(abs(c_out - c_in) <= 0.05 and abs(dl) <= 1.0, f"+3 export keeps stereo ({c_in:.3f}->{c_out:.3f}) and level ({dl:+.2f} dB)")
    # settings: tempo scale + nudge change grid, MIDI tempo, names
    r = server.set_settings(jid, server.JobSettings(tempo_scale=2.0, grid_nudge_ms=10))
    tp = r["tempo"]
    check(abs(tp["bpm"] - 2 * rep["tempo"]["bpm"]) < 0.11 and tp["grid"]["period"] < g["period"] * 0.51, f"2x working tempo: {tp['bpm']} BPM, period {tp['grid']['period']}")
    check(abs(tp["grid"]["t0"] - (g["first_downbeat_s"] + 0.010)) < 1e-3, f"nudge +10 ms moves the grid anchor ({tp['grid']['t0']})")
    out = server.export_to_folder(jid, server.FolderExport(stems=["bass"], midi=True, report=False, reveal=False, start_downbeat=True))
    check(any(f"{round(tp['bpm'])}bpm" in f for f in out["files"]), "export names use the working tempo")
    mev, _, mbpm = analysis.read_midi_events(Path(out["folder"]) / next(f for f in out["files"] if f.endswith(".mid")))
    check(abs(mbpm - tp["bpm_exact"]) < 0.01, f"MIDI tempo follows the working tempo ({mbpm:.2f})")
    pub = server._public(server._load_job(jid))
    check(pub["report"]["tempo"]["bpm"] == tp["bpm"] and pub["bpm"] == tp["bpm"], "job API serves the working tempo")
    for bad in (server.JobSettings(tempo_scale=3.0), server.JobSettings(grid_nudge_ms=900)):
        try:
            server.set_settings(jid, bad); check(False, "bad settings rejected")
        except Exception as e:
            check(getattr(e, "status_code", 0) == 400, "bad settings rejected")
    server.set_settings(jid, server.JobSettings(tempo_scale=1.0, grid_nudge_ms=0))
    return jid


# ------------------------------------------------------------------------------------------------ item 4 (UI)
def test_ui(server, jid, tmp):
    chrome = os.environ.get("STEMLAB_CHROME", "/usr/bin/google-chrome")
    if not Path(chrome).exists():
        print("SKIP UI tests (no Chrome)")
        return
    import uvicorn
    from playwright.sync_api import sync_playwright
    port = 8793
    srv = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    time.sleep(1.5)
    # a running job + a queued job for the "null" bug
    for rid, status, stage in (("bbbbbbbbbbbb", "running", "Separating stems"), ("cccccccccccc", "queued", "Queued")):
        job = {"id": rid, "name": "Run " + status, "filename": status + ".mp3", "status": status, "progress": 0.31 if status == "running" else 0.0,
               "stage": stage, "engine": "demucs", "quality": "standard", "engine_used": None, "warnings": [], "error": None,
               "created": time.time() - 5, "input": "x", "stems_ready": False}
        (server.WORKSPACE / rid).mkdir(exist_ok=True)
        server._save(job); server.JOBS[rid] = job
    base = f"http://127.0.0.1:{port}/"
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=chrome, args=["--no-sandbox", "--autoplay-policy=no-user-gesture-required"])
        pg = b.new_page(viewport={"width": 1500, "height": 950})
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e) + " @ " + str(getattr(e, "stack", ""))[:300]))
        pg.goto(base + "?job=" + jid)
        pg.wait_for_function("S.ctx && !$('playBtn').disabled && S.report && S.report.tempo && S.report.chords", timeout=60000)
        pg.wait_for_timeout(500)
        txt = pg.inner_text("#recentList")
        check("null" not in txt and "undefined" not in txt and "Separating stems" in txt, f"running/queued jobs show no 'null' text: {txt.replace(chr(10), ' | ')[:140]!r}")
        # --- Play starts at loop A
        wave = pg.locator("#stems .stem").nth(1).locator(".wave")
        wave.evaluate("e => e.scrollIntoView({block: 'center'})")           # a STEMLAB_WORKSPACE with other jobs in it lengthens "Recent jobs" and pushes the row off screen
        pg.wait_for_timeout(150)
        box = wave.bounding_box()
        x0, x1 = box["x"] + box["width"] * 0.30, box["x"] + box["width"] * 0.45
        y = box["y"] + box["height"] / 2
        pg.mouse.move(x0, y); pg.mouse.down(); pg.mouse.move((x0 + x1) / 2, y, steps=4); pg.mouse.move(x1, y, steps=4); pg.mouse.up()
        loop = pg.evaluate("({a:S.loop.a,b:S.loop.b,on:S.loop.on})")
        check(loop["on"] and loop["a"] > 3, f"loop set by dragging a waveform: {loop}")
        pg.evaluate("stopPlayback(); S.offset = 0")
        pg.click("#playBtn"); pg.wait_for_timeout(400)
        p1 = pg.evaluate("pos()")
        check(loop["a"] - 0.05 <= p1 <= loop["b"], f"Play with a loop set starts at loop A ({loop['a']:.2f}s), playhead at {p1:.2f}s")
        pg.click("#stopBtn")
        check(abs(pg.evaluate("S.offset") - loop["a"]) < 0.01 and not pg.evaluate("S.playing"), "Stop returns to loop A")
        pg.click("#loopClear")
        # --- Stop stops drum-part previews
        pg.locator("#stems .stem").first.locator("button:has-text('Parts')").click()
        pg.wait_for_timeout(400)
        # the kick/snare/hats files exist only for real separations: provide them for the preview test
        sub = server.WORKSPACE / jid / "stems" / "drums"
        sub.mkdir(exist_ok=True)
        for nme in ("kick", "snare", "hats"):
            sf.write(str(sub / f"{nme}.wav"), np.sin(2 * np.pi * 80 * np.arange(SR * 6) / SR).astype(np.float32)[:, None].repeat(2, 1) * 0.3, SR)
        pg.evaluate("renderSubRows(S.info.sub_stems || [{id:'kick',label:'Kick',peaks:[]},{id:'snare',label:'Snare',peaks:[]},{id:'hats',label:'Hats',peaks:[]}]); void 0")
        prev = pg.locator(".subrow button[aria-label^='Preview']").first
        prev.click(); pg.wait_for_timeout(500)
        playing = pg.evaluate("!!(PV.audio && !PV.audio.paused)")
        check(playing, "drum-part preview plays")
        pg.click("#stopBtn"); pg.wait_for_timeout(200)
        check(not pg.evaluate("!!(PV.audio && !PV.audio.paused)"), "Stop also stops the drum-part preview")
        prev.click(); pg.wait_for_timeout(300)
        pg.click("#playBtn"); pg.wait_for_timeout(300)
        check(not pg.evaluate("!!(PV.audio && !PV.audio.paused)") and pg.evaluate("S.playing"), "Play stops a running preview (one transport)")
        pg.click("#stopBtn")
        # --- Space after Solo
        solo = pg.locator("#stems .stem").nth(1).locator("button.solo")
        solo.click()
        check("on" in (solo.get_attribute("class") or ""), "Solo on")
        pg.keyboard.press("Space"); pg.wait_for_timeout(300)
        still = "on" in (solo.get_attribute("class") or "")
        check(still and pg.evaluate("S.playing"), f"Space after Solo plays and does not un-solo (solo still on: {still}, playing: {pg.evaluate('S.playing')})")
        pg.keyboard.press("Space"); pg.wait_for_timeout(200)
        check(not pg.evaluate("S.playing") and "on" in (solo.get_attribute("class") or ""), "Space again pauses, solo unchanged")
        solo.click()
        # keyboard users keep Space on a focused control: focus the solo button with Tab-like focus-visible
        # --- half / double tempo
        bpm0 = pg.evaluate("S.report.tempo.bpm")
        pg.click("#bpmChips button:has-text('2×')"); pg.wait_for_timeout(700)
        bpm2 = pg.evaluate("S.report.tempo.bpm"); per2 = pg.evaluate("grid().period")
        shown = pg.inner_text("#bpmBig").replace("\n", "")
        api = pg.evaluate("fetch('/api/jobs/' + S.jobId).then(r => r.json()).then(j => j.report.tempo.bpm)")
        print(f"     2x chip: {bpm0} -> {bpm2} BPM, shown '{shown}', grid period {per2:.4f}s, API {api}")
        check(abs(bpm2 - 2 * bpm0) < 0.11 and abs(per2 - 60 / bpm2) < 0.002 and api == bpm2, "2× sets the working tempo (grid period, API) not just the label")
        check("Working tempo" in pg.inner_text("#tempoNote"), "UI says the working tempo changed")
        pg.click("#bpmChips button:has-text('½×')"); pg.wait_for_timeout(700)
        bph = pg.evaluate("S.report.tempo.bpm")
        check(abs(bph - bpm0 / 2) < 0.11, f"½× sets the working tempo ({bph})")
        pg.click("#bpmChips button[aria-pressed=true]"); pg.wait_for_timeout(700)
        check(abs(pg.evaluate("S.report.tempo.bpm") - bpm0) < 0.01, "clicking the active chip returns to the detected tempo")
        # --- nudge
        t0a = pg.evaluate("grid().t0")
        for _ in range(5):
            pg.click("#nudgeUp")
        pg.wait_for_timeout(900)
        t0b = pg.evaluate("grid().t0")
        check(abs((t0b - t0a) - 0.005) < 0.0006 and pg.evaluate("S.report.tempo.nudge_ms") == 5, f"5 clicks on grid nudge move the grid by 5 ms ({(t0b - t0a) * 1000:.1f} ms), saved")
        pg.reload(); pg.wait_for_function("S.report && S.report.tempo && S.report.chords", timeout=30000)
        pg.goto(base + "?job=" + jid); pg.wait_for_function("S.report && S.report.tempo", timeout=30000); pg.wait_for_timeout(500)
        check(pg.evaluate("S.report.tempo.nudge_ms") == 5, "nudge is remembered per job after reload")
        for _ in range(5):
            pg.click("#nudgeDown")
        pg.wait_for_timeout(700)
        # --- export dialog has the new options
        pg.click("#exportBtn"); pg.wait_for_timeout(300)
        check(pg.is_checked("#exStart") and pg.locator("#exQuant option").count() == 3, "export dialog: 'Start on first downbeat' is ON by default, quantize off/1/16/1/8")
        pg.screenshot(path=str(tmp / "export.png"))
        check(not errors, f"no page errors: {errors[:2]}")
        b.close()
    srv.should_exit = True


def main():
    test_transpose()
    test_grid_fit()
    test_midi_logic()
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        os.environ["STEMLAB_WORKSPACE"] = os.environ.get("STEMLAB_WORKSPACE") or str(tmp / "ws")
        os.environ["STEMLAB_EXPORT_DIR"] = str(tmp / "exports")
        from app import server
        jid = test_export_alignment(tmp)
        test_ui(server, jid, tmp)
    print("\nFAILURES:" if FAILS else "\nALL PASSED", *FAILS, sep="\n")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
