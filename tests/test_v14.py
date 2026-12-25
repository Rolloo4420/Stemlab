"""v1.4 tests: stems never deeper / wider than the upload, dither, drum parts that add up, lossless export formats, SCNet
chunking (and the real weights when they are in STEMLAB_MODELS_DIR), fallbacks, old jobs. Run: python tests/test_v14.py"""
import io
import json
import os
import subprocess
import sys
import tempfile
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


def db(x):
    return 10 * np.log10(float(np.mean(np.square(x, dtype=np.float64))) + 1e-30)


def stub(separation):
    real = separation._scnet_run
    separation._scnet_run = lambda size, y, progress, lo, hi, warn=None: {
        k: (f * y).astype(np.float32) for k, f in (("drums", 0.5), ("bass", 0.2), ("other", 0.2), ("vocals", 0.1))}
    return real


def music(seconds, sr):
    rng = np.random.default_rng(1)
    t = np.arange(int(seconds * sr)) / sr
    a = 0.3 * np.sin(2 * np.pi * 110 * t) + 0.05 * rng.standard_normal(len(t))
    b = 0.3 * np.sin(2 * np.pi * 165 * t) + 0.05 * rng.standard_normal(len(t))
    return np.stack([a, b], axis=1).astype(np.float32)


def test_sizes(tmp):
    from app import media, separation
    real = stub(separation)
    st = music(6, SR)
    cases = [("16-bit 44.1k stereo wav", "a.wav", st, SR, "PCM_16", 16, 2),
             ("16-bit 44.1k mono wav", "b.wav", st[:, :1], SR, "PCM_16", 16, 1),
             ("16-bit two identical channels", "c.wav", np.repeat(st[:, :1], 2, 1), SR, "PCM_16", 16, 1),
             ("24-bit 44.1k stereo wav", "d.wav", st, SR, "PCM_24", 24, 2),
             ("16-bit 48k stereo wav", "e.wav", music(6, 48000), 48000, "PCM_16", 16, 2),
             ("32-bit float wav", "f.wav", st, SR, "FLOAT", 24, 2),
             ("24-bit flac", "g.flac", st, SR, "PCM_24", 24, 2),
             ("8-bit wav", "h.wav", st, SR, "PCM_U8", 16, 2)]
    try:
        files = []
        for name, fn, data, sr, sub, bits, ch in cases:
            sf.write(str(tmp / fn), data, sr, subtype=sub)
            files.append((name, tmp / fn, bits, ch))
        sf.write(str(tmp / "src.wav"), st, SR, subtype="PCM_16")
        for name, ext, extra in (("mp3 320k", "mp3", ["-b:a", "320k"]), ("m4a (AAC)", "m4a", ["-c:a", "aac"]),
                                 ("m4a (ALAC 24-bit)", "alac.m4a", ["-c:a", "alac", "-sample_fmt", "s32p"])):
            src = tmp / "src.wav"
            if "ALAC" in name:
                src = tmp / "d.wav"
            out = tmp / f"x.{ext}"
            subprocess.run([media.ffmpeg_exe(), "-v", "error", "-y", "-i", str(src), *extra, str(out)], check=True)
            files.append((name, out, 24 if "ALAC" in name else 16, 2))
        print("      upload                              upload bytes   stem bytes   stem format")
        for name, path, bits, ch in files:
            out = tmp / ("out_" + path.name)
            separation.separate(path, out, "demucs", lambda p, s: None, lambda m: None)
            stem = out / "01_drums.wav"
            i = sf.info(str(stem))
            up, down = path.stat().st_size, stem.stat().st_size
            print(f"      {name:34s} {up:12d} {down:12d}   {i.subtype} {i.channels}ch {i.samplerate}")
            check(i.subtype == f"PCM_{bits}" and i.channels == ch and i.samplerate == SR, f"{name}: stems are {bits}-bit, {ch} channel(s)")
            if name.startswith("16-bit 44.1k") or name.startswith("24-bit 44.1k"):
                check(abs(down - up) <= 0.01 * up, f"{name}: stem size equals the upload's (within 1%)")
            elif "mp3" not in name and "m4a" not in name and "flac" not in name and "8-bit" not in name:
                check(down <= up * 1.01, f"{name}: stem is not bigger than the upload")
    finally:
        separation._scnet_run = real


def test_writer(tmp):
    from app import audiofmt
    x = np.zeros((2, SR), np.float32)
    x[:, SR // 2:] = music(0.5, SR).T
    audiofmt.write_wav(tmp / "w.wav", x, {"bits": 16, "channels": 2})
    d, _ = sf.read(str(tmp / "w.wav"), dtype="int16", always_2d=True)
    check(not d[:SR // 2].any(), "16-bit: exact digital silence stays silent")
    err = d[SR // 2:].astype(np.float64) - x.T[SR // 2:] * 32768.0
    check(np.abs(err).max() <= 1.5 and abs(err.mean()) < 0.02 and 0.4 < err.std() < 0.6, f"TPDF dither: error max {np.abs(err).max():.2f} LSB, std {err.std():.2f}")
    loud = np.full((2, 100), 1.5, np.float32)
    for bits in (16, 24):
        audiofmt.write_wav(tmp / "l.wav", loud, {"bits": bits, "channels": 2})
        check(sf.read(str(tmp / "l.wav"))[0].min() > 0.99, f"{bits}-bit: overs are clipped, never wrapped")
    check(audiofmt.job_format(tmp) == {"bits": 24, "channels": 2}, "a job without a stored format stays 24-bit stereo")


def test_drum_parts(tmp):
    from app import audiofmt, separation
    from synth import make_track
    y = separation.load_audio(make_track(tmp / "dr.wav", dur=30.0))
    for bits in (16, 24):
        fmt = {"bits": bits, "channels": 2}
        audiofmt.write_wav(tmp / "drums.wav", y, fmt)
        dr = sf.read(str(tmp / "drums.wav"), dtype="float32", always_2d=True)[0].T
        parts = separation.drum_substems(dr)
        separation.write_substems(parts, tmp / f"p{bits}", fmt)
        tot = sum(sf.read(str(tmp / f"p{bits}" / f"{s}.wav"), dtype="float32", always_2d=True)[0] for s in ("kick", "snare", "hats"))
        r = db(tot - dr.T) - db(dr)
        check(r < -60, f"{bits}-bit: kick + snare + hats = drums, residual {r:.1f} dB")
    hot = {"kick": y * 2.0, "snare": y * 0.1, "hats": y * 0.1}
    separation.write_substems(hot, tmp / "hot")
    k = sf.read(str(tmp / "hot" / "kick.wav"))[0]
    s = sf.read(str(tmp / "hot" / "snare.wav"))[0]
    check(abs(np.abs(k).max() - 0.98) < 0.01 and abs(np.abs(k).max() / np.abs(s).max() - 20) < 0.2, "a clipping part turns all parts down by the same gain")


def test_export(tmp):
    from app import server, separation
    real = stub(separation)
    try:
        jid = "d" * 12
        d = server.WORKSPACE / jid
        d.mkdir(parents=True)
        sf.write(str(d / "input.wav"), music(8, SR)[:, :1], SR, subtype="PCM_16")
        separation.separate(d / "input.wav", d / "stems", "demucs", lambda p, s: None, lambda m: None)
        (d / "job.json").write_text(json.dumps({"id": jid, "name": "t", "status": "done", "stems_ready": True, "created": 1,
                                                "audio_format": {"bits": 16, "channels": 1}}))
        orig = sf.read(str(d / "stems" / "01_drums.wav"), dtype="int16")[0]
        work = tmp / "w"
        work.mkdir()
        f = server._export_stem_file(d, "drums", "flac", 0, work)
        i = sf.info(str(f))
        check(i.format == "FLAC" and i.subtype == "PCM_16" and i.channels == 1 and np.array_equal(sf.read(str(f), dtype="int16")[0], orig)
              and f.stat().st_size < len(orig) * 2, f"FLAC export: same samples, smaller ({f.stat().st_size} vs {len(orig) * 2} bytes)")
        f = server._export_stem_file(d, "drums", "wav", 0, work, 0.5)
        check(np.array_equal(sf.read(str(f), dtype="int16")[0], orig[SR // 2:]), "start offset trims without re-quantising")
        f = server._export_stem_file(d, "bass", "wav", 0, work, -0.5)
        o = sf.read(str(f), dtype="int16")[0]
        bass = sf.read(str(d / "stems" / "02_bass.wav"), dtype="int16")[0]
        check(not o[:SR // 2].any() and len(o) == len(orig) and np.array_equal(o[SR // 2:], bass[:-(SR // 2)]),
              "negative offset pads exact silence and cuts as much from the end")
        for n, off in ((3, 0.0), (-2, 0.25)):
            f = server._export_stem_file(d, "bass", "wav", n, work, off)
            i = sf.info(str(f))
            check(i.subtype == "PCM_16" and i.channels == 1, f"transposed {n:+d} export keeps 16-bit mono")
        f = server._export_stem_file(d, "bass", "mp3", 0, work)
        check(f.suffix == ".mp3" and f.stat().st_size > 10000, "MP3 export of a mono stem")
    finally:
        separation._scnet_run = real


def test_chunks():
    from app import scnet
    for n in (10, SR // 2, scnet.CHUNK - 1, scnet.CHUNK, scnet.CHUNK + 1, 3 * scnet.CHUNK + 12345):
        starts, length = scnet.chunk_starts(n), min(n, scnet.CHUNK)
        w = np.zeros(n)
        for a in starts:
            w[a:a + length] += scnet.chunk_window(a, length, n)
        check(starts[-1] + length == n and w.min() > 0.05, f"{n} samples: {len(starts)} chunk(s) cover the track to its last sample")


def test_scnet_stub_and_fallback(tmp):
    import torch
    from app import neural, scnet, separation

    class Stub(torch.nn.Module):                     # each source = a quarter of the input
        def forward(self, x):
            return torch.stack([x * 0.25] * 4, dim=1)
    for n in (SR // 3, 25 * SR + 77):
        x = music(n / SR, SR).T.copy()[:, :n]
        seen = []
        out = scnet.separate(x, "small", lambda p, s: seen.append(p), model=Stub())
        r = db(sum(out.values()) - (x - x.mean())) - db(x)
        check(all(v.shape == x.shape for v in out.values()) and r < -90, f"{n} samples: chunks are crossfaded back without seams ({r:.0f} dB)")
    check(not any(v.any() for v in scnet.separate(np.zeros((2, SR), np.float32), "small", lambda p, s: None, model=Stub()).values()), "silence in, silence out")

    class Cancel(BaseException):
        pass

    def prog(p, s):
        if "%" in s and not s.endswith(" 0%"):
            raise Cancel()
    try:
        scnet.separate(music(60, SR).T.copy(), "small", prog, model=Stub())
        check(False, "cancel")
    except Cancel:
        check(True, "cancel inside the separation is passed through")
    old = os.environ.get("STEMLAB_MODELS_DIR")
    os.environ["STEMLAB_MODELS_DIR"] = str(tmp / "nomodels")
    url = scnet.MODELS["small"]["url"]
    scnet.MODELS["small"]["url"] = (tmp / "bad.bin").as_uri()
    (tmp / "bad.bin").write_bytes(b"not a checkpoint")
    real = separation._demucs_run
    separation._demucs_run = lambda name, wav, shifts, progress, lo, hi, warn=None, overlap=0.25: {
        k: (wav.numpy() * 0.25).astype(np.float32) for k in ("drums", "bass", "other", "vocals")}
    try:
        warns = []
        sf.write(str(tmp / "fb.wav"), music(3, SR), SR)
        _, used, _ = separation.separate(tmp / "fb.wav", tmp / "fb", "demucs", lambda p, s: None, warns.append)
        check(used == "demucs" and separation.LAST_INFO["model"] == "htdemucs" and any("checksum" in w and "htdemucs" in w for w in warns),
              f"a damaged model download falls back to htdemucs, with a warning: {warns}")
        check(not list((tmp / "nomodels").iterdir()), "nothing damaged is left in the models folder")
    finally:
        scnet.MODELS["small"]["url"], separation._demucs_run = url, real
        if old is None:
            os.environ.pop("STEMLAB_MODELS_DIR", None)
        else:
            os.environ["STEMLAB_MODELS_DIR"] = old


def test_scnet_real(tmp):
    from app import scnet
    from synth import make_track
    if not (scnet.models_dir() / scnet.MODELS["small"]["file"]).exists():
        print("SKIP real SCNet weights (point STEMLAB_MODELS_DIR at the folder with " + scnet.MODELS["small"]["file"] + ")")
        return
    y = sf.read(str(make_track(tmp / "real.wav", dur=26.0)), dtype="float32", always_2d=True)[0].T.copy()
    model = scnet.load("small")
    for x, label in ((y, "26 s"), (y[:, :SR // 2], "0.5 s"), (y[:, :scnet.CHUNK + 1000], "one chunk + a short tail")):
        out = scnet.separate(x, "small", lambda p, s: None, model=model)
        tot = sum(out.values())
        r = db(tot - x) - db(x)
        check(all(v.shape == x.shape and np.isfinite(v).all() for v in out.values()) and r < -12, f"{label}: the 4 sources add up to the mix within {r:.1f} dB")
        check(db((tot - x)[:, -SR // 10:]) - db(x) < -10, f"{label}: the tail is separated too")
        if len(scnet.chunk_starts(x.shape[1])) > 1:
            d = np.abs(np.diff(out["drums"].mean(0)))
            edges = [e for a in scnet.chunk_starts(x.shape[1]) for e in (a, a + scnet.FADE, a + scnet.CHUNK) if 10 < e < len(d) - 10]
            jump = max(d[e - 2:e + 2].max() for e in edges)
            check(jump <= np.quantile(d, 0.9999) * 1.05, f"{label}: no click at the chunk borders ({jump:.3f})")


def test_server_guards(tmp):
    from fastapi import HTTPException
    from app import server
    jid = "e" * 12
    d = server.WORKSPACE / jid
    d.mkdir(parents=True)
    (d / "job.json").write_text(json.dumps({"id": jid, "name": "g", "status": "done", "stems_ready": True, "created": 1}))
    server.SPLITS[(jid, "drums")] = {"status": "running"}
    try:
        server.delete_job(jid)
        check(False, "delete while splitting")
    except HTTPException as e:
        check(e.status_code == 409, "a job cannot be deleted while its split is running")
    server.SPLITS[(jid, "drums")] = {"status": "done"}
    check(server._split_state(jid, d, "drums") == {"status": "idle"}, "a finished split whose files are gone can be made again")
    server.delete_job(jid)
    check(not d.exists() and (jid, "drums") not in server.SPLITS, "deleting a job forgets its splits")


def main():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        os.environ["STEMLAB_WORKSPACE"] = str(tmp / "ws")
        os.environ["STEMLAB_EXPORT_DIR"] = str(tmp / "exports")
        for name in ("test_sizes", "test_writer", "test_drum_parts", "test_export", "test_scnet_stub_and_fallback", "test_scnet_real", "test_server_guards"):
            sub = tmp / name
            sub.mkdir()
            globals()[name](sub)
        test_chunks()
    print("\nFAILURES:" if FAILS else "\nALL PASSED", *FAILS, sep="\n")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
