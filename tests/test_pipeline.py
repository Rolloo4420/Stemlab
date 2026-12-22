"""End-to-end test with a synthetic 20 s track (120 BPM, A minor). Run: python tests/test_pipeline.py"""
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import mido
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tests.synth import make_track  # noqa: E402
from app import analysis, separation  # noqa: E402

EXPECTED_MELODY = {"A", "B", "C", "E"}
EXPECTED_CHORDS = ["Am", "F", "C", "G"]      # tests/synth.py: one chord per 2 s bar, repeating
FAILS = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def verify_report(rep, stem_dir, midi_dir, n_samples):
    for sid, _ in separation.STEMS:
        p = stem_dir / separation.STEM_FILES[sid]
        check(p.exists(), f"stem file {p.name} exists")
        if p.exists():
            info = sf.info(str(p))
            check(info.subtype == "PCM_16" and info.channels == 2 and info.samplerate == 44100 and abs(info.frames - n_samples) <= 2,
                  f"{p.name}: 16-bit like the upload, stereo 44.1k, length {info.frames}")
    bpm = rep["tempo"]["bpm"]
    ok = any(abs(bpm * m - 120) <= 2 for m in (1, 0.5, 2))
    check(ok, f"BPM {bpm} within 2 of 120 (or half/double)")
    check(abs(bpm - 120) <= 2, f"BPM {bpm} is directly ~120 (strict)")
    key = rep["key"]["name"]
    if key == "A minor":
        check(True, f"key == A minor ({rep['key']['camelot']}, conf {rep['key']['confidence']})")
    else:
        check(key == "C major", f"key {key} (relative of A minor accepted) WARNING: not exactly A minor")
    mel = next(s for s in rep["stems"] if s["id"] == "melody")
    used = {u["note"] for u in mel["used_notes"]}
    hit = used & EXPECTED_MELODY
    print("     melody used notes:", [(u["note"], u["weight"]) for u in mel["used_notes"]])
    check(len(hit) >= 3, f"melody contains >=3 of {sorted(EXPECTED_MELODY)}: {sorted(hit)}")
    check(len(used - EXPECTED_MELODY) <= 2, f"melody has <=2 unexpected notes: {sorted(used - EXPECTED_MELODY)}")
    bass = next(s for s in rep["stems"] if s["id"] == "bass")
    bu = {u["note"] for u in bass["used_notes"]}
    check({"A", "F", "C", "G"} <= bu, f"bass roots A,F,C,G detected: {sorted(bu)}")
    drums = next(s for s in rep["stems"] if s["id"] == "drums")
    check(drums["hits"] > 30, f"drum hits {drums['hits']}, kick pitch {drums.get('kick_pitch')}")
    for sid in ("kick", "snare", "hats"):
        p = stem_dir / "drums" / f"{sid}.wav"
        info = sf.info(str(p)) if p.exists() else None
        check(info is not None and info.channels == 2 and abs(info.frames - n_samples) <= 2, f"drum sub-stem {sid}.wav exists")
    # --- chords
    ch = rep["chords"]
    segs = ch["segments"]
    print("     chords:", ch["progression"], [(s_["chord"], s_["start"]) for s_ in segs[:6]])
    check(ch["progression"] == "Am \u2013 F \u2013 C \u2013 G", f"chord progression text == 'Am – F – C – G': {ch['progression']!r}")
    seq = [s_["chord"] for s_ in segs]
    check(seq[:8] == EXPECTED_CHORDS * 2, f"first 8 chord segments follow Am F C G x2: {seq[:8]}")
    check(all(abs(s_["start"] - 2.0 * i) < 0.15 for i, s_ in enumerate(segs[:9])), "chord segment starts within 0.15 s of the 2 s bars")
    check(ch["midi"] == "chord_progression.mid" and (midi_dir / "chord_progression.mid").exists(), "chord_progression.mid written")
    cm = mido.MidiFile(str(midi_dir / "chord_progression.mid"))
    check(sum(1 for tr in cm.tracks for m_ in tr if m_.type == "note_on") >= 8 * 3, "chord_progression.mid has chord notes")
    check(1 <= rep["energy"]["level"] <= 10, f"energy level {rep['energy']}")
    comp = {c["camelot"] for c in rep["key"]["compatible"]}
    check(len(comp) == 3 and rep["key"]["camelot"] not in comp, f"compatible keys {sorted(comp)} for {rep['key']['camelot']}")
    for s in rep["stems"]:
        if s.get("midi"):
            m = mido.MidiFile(str(midi_dir / s["midi"]))
            nn = sum(1 for tr in m.tracks for msg in tr if msg.type == "note_on")
            check(nn > 0, f"MIDI {s['midi']} parses, {nn} notes")
        check(len(s["peaks"]) == 1000, f"{s['id']} has 1000 peak pairs")


def test_direct(tmp):
    wav = make_track(tmp / "t.wav")
    t = time.time()
    levels, used, mix = separation.separate(wav, tmp / "stems", "quick", lambda p, s: None, print)
    print(f"     separation {time.time() - t:.1f}s, engine={used}")
    stems = analysis.load_stems(tmp / "stems")
    separation.write_substems(separation.drum_substems(stems["drums"]), tmp / "stems" / "drums")     # "Split drums"
    rep = analysis.analyze_job(mix, stems, levels, tmp, lambda p, s: None, used, [], "t")
    print("     BPM", rep["tempo"]["bpm"], "KEY", rep["key"]["name"], rep["key"]["camelot"])
    for s in rep["stems"]:
        print("    ", s["id"], s["rms_db"], [u["note"] for u in s.get("used_notes", [])], s.get("kick_pitch", ""))
    verify_report(rep, tmp / "stems", tmp / "midi", mix.shape[1])


def test_demucs_fallback(tmp):
    """Whatever is installed, a failing Demucs engine must fall back to quick with a warning (Demucs is forced to fail)."""
    wav = tmp / "t.wav"
    orig = separation.separate_ai

    def broken(*a, **kw):
        raise separation.DemucsUnavailable("forced failure for this test")
    separation.separate_ai = broken
    try:
        for q in ("standard", "high"):
            warns = []
            _, used, _ = separation.separate(wav, tmp / f"stems_fb_{q}", "demucs", lambda p, s: None, warns.append, q)
            check(used == "quick" and warns, f"demucs ({q}) failure falls back to quick with warning: {warns[:1]}")
    finally:
        separation.separate_ai = orig


def test_kick_tuning_and_formats(tmp):
    import numpy as np
    SR = 44100
    kt = np.arange(int(0.35 * SR)) / SR
    f = 43.65 + (130 - 43.65) * np.exp(-kt * 40)
    kick = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-kt * 9) * 0.9
    y = np.zeros(SR * 10)
    for k in range(20):
        y[int(k * 0.5 * SR): int(k * 0.5 * SR) + len(kick)] += kick
    kp = analysis.kick_tuning(np.stack([y, y]))
    check(kp is not None and kp["note"] == "F1", f"kick tuning of an F1 (43.65 Hz) kick: {kp}")
    # decoding of formats soundfile cannot read (m4a/aac/aif via ffmpeg)
    from app import media
    for ext, args in ((".m4a", []), (".aac", []), (".aiff", [])):
        out = tmp / f"fmt{ext}"
        subprocess.run([media.ffmpeg_exe(), "-v", "error", "-y", "-i", str(tmp / "t.wav"), "-t", "3", *args, str(out)], check=True)
        a = separation.load_audio(out)
        check(a.shape[0] == 2 and abs(a.shape[1] - 3 * 44100) < 4000, f"load_audio decodes {ext}: {a.shape}")


def _post(base, paths, engine="quick", quality="fast"):
    cmd = ["curl", "-s"]
    for p in paths:
        cmd += ["-F", f"files=@{p}"]
    cmd += ["-F", f"engine={engine}", "-F", f"quality={quality}", base + "/api/jobs"]
    return json.loads(subprocess.run(cmd, capture_output=True, text=True).stdout)


def test_server(tmp):
    from app import media
    m4a = tmp / "t2.m4a"
    subprocess.run([media.ffmpeg_exe(), "-v", "error", "-y", "-i", str(tmp / "t.wav"), "-t", "12", str(m4a)], check=True)
    port = 8799
    import os
    env = dict(os.environ, STEMLAB_WORKSPACE=str(tmp / "server_ws"))
    logf = open(tmp / "server.log", "wb")                  # never a PIPE nobody reads: a full pipe hangs the server on Windows
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.server:app", "--host", "127.0.0.1", "--port", str(port)],
                            cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT, env=env)
    base = f"http://127.0.0.1:{port}"
    get = lambda path: urllib.request.urlopen(base + path).read()
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(base + "/api/engines", timeout=1); break
            except Exception:
                time.sleep(0.5)
        html = get("/").decode()
        check("StemLab" in html, "GET / serves the UI")
        resp = _post(base, [tmp / "t.wav", m4a])               # batch of 2 (wav + m4a), one job each
        jobs = resp["jobs"]
        check(len(jobs) == 2 and jobs[0]["id"] != jobs[1]["id"], f"batch upload created 2 jobs: {[j['id'] for j in jobs]}")
        jid, jid2 = jobs[0]["id"], jobs[1]["id"]
        bad = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "-F", f"files=@{ROOT / 'README.md'}", base + "/api/jobs"],
                             capture_output=True, text=True).stdout
        check(bad == "400", f"unsupported extension rejected (HTTP {bad})")
        saw_progressive = False
        for _ in range(300):
            j = json.loads(get(f"/api/jobs/{jid}"))
            if j["stems_ready"] and j["status"] != "done":
                saw_progressive = True
                if not FAILS_SEEN.get("prog"):
                    FAILS_SEEN["prog"] = True
                    check(urllib.request.urlopen(f"{base}/api/jobs/{jid}/stems/bass.wav").status == 200 and "stems_info" in j,
                          f"stems downloadable while status={j['status']} stage={j['stage']!r}; report keys so far {sorted(j.get('report', {}))}")
            if j["status"] in ("done", "error"):
                break
            time.sleep(0.25)
        check(saw_progressive, "stems_ready observed before the job was done (progressive results)")
        check(j["status"] == "done", f"job finished: {j['status']} {j.get('error')}")
        rep = j["report"]
        check(len(rep["stems"]) == 8 and rep["complete"], "report has the 8 stems and is complete")
        check(len(j["stems_info"]["stems"][0]["peaks"]) == 1000 and j["stems_info"]["sub_stems"] == [], "stems_info has peaks; no drum parts until 'Split drums'")
        subprocess.run(["curl", "-s", "-X", "POST", f"{base}/api/jobs/{jid}/split/drums"], capture_output=True)
        for _ in range(200):
            sp = json.loads(get(f"/api/jobs/{jid}/split/drums"))
            if sp["status"] != "running":
                break
            time.sleep(0.25)
        check(sp["status"] == "done" and len(sp["parts"]) == 3, f"Split drums makes 3 parts: {sp['status']}")
        lst = json.loads(get("/api/jobs"))
        row = next(x for x in lst if x["id"] == jid)
        check(row["filename"] == "t.wav" and row["bpm"] and row["key"] and row["camelot"], f"job list row: {row['filename']} {row['bpm']} {row['key']} {row['camelot']} energy {row['energy']}")
        # second (m4a) job
        for _ in range(300):
            j2 = json.loads(get(f"/api/jobs/{jid2}"))
            if j2["status"] in ("done", "error"):
                break
            time.sleep(0.5)
        check(j2["status"] == "done", f"m4a job finished: {j2['status']} {j2.get('error')}; BPM {j2.get('bpm')} key {j2.get('key')}")
        wav = get(f"/api/jobs/{jid}/stems/melody.wav")
        check(wav[:4] == b"RIFF", f"stem download ok ({len(wav)} bytes)")
        check(get(f"/api/jobs/{jid}/stems/kick.wav")[:4] == b"RIFF", "drum sub-stem kick.wav downloadable")
        check(get(f"/api/jobs/{jid}/stems/melody.mp3")[:3] in (b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"), "on-demand mp3 stem")
        check(get(f"/api/jobs/{jid}/midi/bass.mid")[:4] == b"MThd" and get(f"/api/jobs/{jid}/midi/chord_progression.mid")[:4] == b"MThd", "midi + chords midi download ok")
        z = tmp / "all.zip"
        z.write_bytes(get(f"/api/jobs/{jid}/zip"))
        names = zipfile.ZipFile(z).namelist()
        check(sum(n.endswith(".wav") and n.count("/") == 1 for n in names) == 8 and sum(n.startswith("stems/drums/") for n in names) == 3 and "report.json" in names, f"zip contains 8 stem wavs + 3 drum parts + report: {len(names)} files")
        # export: mp3 + transpose +3, bass+melody+kick+drums
        ez = tmp / "exp.zip"
        ez.write_bytes(get(f"/api/jobs/{jid}/export?stems=bass,melody,drums,kick&fmt=mp3&midi=1&transpose=3"))
        zf = zipfile.ZipFile(ez)
        en = zf.namelist()
        print("     export zip:", en)
        check(sum(n.endswith(".mp3") for n in en) == 4 and not any(n.endswith(".wav") for n in en), "export has 4 mp3 stems, no wav")
        check(any(n.startswith("midi/chord_progression") for n in en) and any(n.startswith("midi/melody") for n in en) and "report.json" in en, "export has midi + chords midi + report")
        mel_mid = next(n for n in en if n.startswith("midi/melody"))
        import io
        tm = mido.MidiFile(file=io.BytesIO(zf.read(mel_mid)))
        om = mido.MidiFile(file=io.BytesIO(get(f"/api/jobs/{jid}/midi/melody.mid")))
        tn = [m_.note for tr in tm.tracks for m_ in tr if m_.type == "note_on"]
        on = [m_.note for tr in om.tracks for m_ in tr if m_.type == "note_on"]
        check(len(tn) == len(on) and all(a - b == 3 for a, b in zip(tn, on)), f"exported melody MIDI is +3 semitones ({len(tn)} notes)")
        rj = json.loads(zf.read("report.json"))
        print("     exported key:", rj["key"]["name"], "chords:", rj["chords"]["progression"])
        check(rj["chords"]["progression"] == "Cm \u2013 G# \u2013 D# \u2013 A#", f"exported chords transposed +3: {rj['chords']['progression']}")
        mp3 = tmp / "bass.mp3"
        mp3.write_bytes(zf.read(next(n for n in en if "bass" in n and n.endswith(".mp3"))))
        import librosa
        yb, _ = librosa.load(str(mp3), sr=22050, mono=True)
        ob, _ = librosa.load(str(tmp / "stems" / "02_bass.wav"), sr=22050, mono=True)
        import numpy as np
        def chroma_vec(y):
            return librosa.feature.chroma_cqt(y=y, sr=22050, fmin=librosa.note_to_hz("C1"), n_octaves=4).sum(axis=1)
        co, ct = chroma_vec(ob), chroma_vec(yb)
        corr = [float(np.corrcoef(np.roll(co, k), ct)[0, 1]) for k in range(12)]
        check(int(np.argmax(corr)) == 3, f"transposed bass chroma is the original rotated by +3 (best shift {int(np.argmax(corr))}, r={max(corr):.2f})")
        wz = get(f"/api/jobs/{jid}/export?stems=bass&fmt=wav&midi=0&transpose=0&report=0")
        check(zipfile.ZipFile(io.BytesIO(wz)).namelist() == ["stems/02_bass.wav"], "plain wav export of one stem")
        try:
            urllib.request.urlopen(f"{base}/api/jobs/{jid}/export?transpose=40")
            check(False, "transpose out of range rejected")
        except Exception:
            check(True, "transpose out of range rejected")
        try:
            urllib.request.urlopen(f"{base}/api/jobs/..%2f..%2fetc/stems/x.wav")
            check(False, "path traversal rejected")
        except Exception:
            check(True, "bad job id rejected")
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except Exception:
            proc.kill()
        logf.close()


FAILS_SEEN = {}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_direct(tmp)
        test_demucs_fallback(tmp)
        test_kick_tuning_and_formats(tmp)
        test_server(tmp)
    print("\nFAILURES:" if FAILS else "\nALL PASSED", *FAILS, sep="\n")
    sys.exit(1 if FAILS else 0)
