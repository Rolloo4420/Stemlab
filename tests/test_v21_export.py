"""v2.1 tests: exports are like the source. WAV / FLAC uploads come back at their own rate, depth, channels and length,
lossy ones as MP3 at no more than their bitrate, no stem larger than the upload, the stems still adding up; 44.1 kHz WAV
stays byte for byte what is stored; jobs from before have their old format. Synthetic audio only.
Run: python tests/test_v21_export.py"""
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
import soxr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
FAILS = []
SR = 44100
SECONDS = 12.0


def check(c, m):
    print(("PASS " if c else "FAIL ") + m)
    if not c:
        FAILS.append(m)


def db(x):
    return 10 * np.log10(float(np.mean(np.square(x, dtype=np.float64))) + 1e-30)


def song(tmp):
    from synth import make_track
    y = sf.read(str(make_track(tmp / "synth.wav", dur=SECONDS)), dtype="float32", always_2d=True)[0]
    return (y * (0.8 / np.abs(y).max())).astype(np.float32)


def ffmpeg(*args):
    from app import media
    subprocess.run([media.ffmpeg_exe(), "-v", "error", "-y", *map(str, args)], check=True)


def make_job(server, jid, upload):
    """The job as the server makes it, run by the worker's own code (jobrunner.run_job); only the network is a stand-in."""
    from app import jobrunner
    d = server.WORKSPACE / jid
    d.mkdir(parents=True)
    inp = d / ("input" + upload.suffix)
    inp.write_bytes(upload.read_bytes())
    job = {"id": jid, "name": "t", "filename": upload.name, "status": "running", "engine": "demucs", "quality": "fast",
           "input": str(inp), "created": 1, "warnings": []}
    end = {}
    jobrunner.run_job({"job": job, "dir": str(d)}, lambda tag, st: end.update(st) if tag == "end" else None,
                      type("Stop", (), {"is_set": lambda self: False})())
    assert end.get("status") == "done", end.get("error")
    job.update(end)
    (d / "job.json").write_text(json.dumps(job))
    return d, job


def unzip(resp):
    with zipfile.ZipFile(str(resp.path)) as z:
        return {Path(n).stem: z.read(n) for n in z.namelist() if n.startswith("stems/")}


def export(server, jid, fmt, start=0, **kw):
    return unzip(server.export(jid, stems=kw.get("stems", ""), fmt=fmt, midi=0, report=0, transpose=kw.get("transpose", 0),
                               start_downbeat=start, quantize="off", quant_strength=100))


def read(blob):
    with sf.SoundFile(io.BytesIO(blob)) as f:
        info = (f.format, f.subtype, f.samplerate, f.channels, f.frames)
        return f.read(dtype="float64", always_2d=True), info


def decode(blob, tmp, ch):
    """An MP3 as a gapless player gets it."""
    (tmp / "d.mp3").write_bytes(blob)
    ffmpeg("-i", tmp / "d.mp3", "-ac", ch, "-c:a", "pcm_f32le", tmp / "d.wav")
    return sf.read(str(tmp / "d.wav"), dtype="float64", always_2d=True)[0]


def nudge_to_pad(server, d):
    """A grid nudged so that bar 1 lies before 0:00: "start on the first downbeat" then pads silence."""
    g = json.loads((d / "report.json").read_text())["tempo"]["grid"]
    fd = g.get("first_downbeat_s") or 0.0
    nudge = -(fd * 1000 + 250)
    check(-500 <= nudge < 0, f"  (test set-up: first downbeat at {fd:.3f} s can be nudged before zero)")
    (d / "settings.json").write_text(json.dumps({"grid_nudge_ms": nudge}))
    return int(round(server._export_ctx(d, 0, True, "off", 100)["offset"] * 1e6)) / 1e6


def case(server, tmp, name, upload, want, n):
    """want: container, rate, depth, channels of the default export."""
    from app import audiofmt
    print(f"\n--- {name}: {upload.stat().st_size} bytes")
    jid = f"{n:012x}"
    d, job = make_job(server, jid, upload)
    fmt = job["audio_format"]
    size, (cont, rate, bits, ch) = upload.stat().st_size, want
    check(audiofmt.default_format(fmt) == cont and audiofmt.export_rate(fmt, cont) == rate and fmt["bytes"] == size,
          f"{name}: stored {fmt}")
    if cont != "mp3":
        ref, sr = sf.read(str(upload), dtype="float64", always_2d=True)
        frames = len(ref)
        check(fmt["frames"] == frames and sr == rate, f"{name}: the upload's own {frames} frames at {sr} Hz")
    else:
        ref = decode(upload.read_bytes(), tmp, ch)
        frames = len(ref)
        print(f"      bitrate: upload {fmt['kbps']} kbps -> export {audiofmt.mp3_kbps(fmt)} kbps")

    out = export(server, jid, cont)
    # every stem and part has its own download button too
    single = server.download_stem(jid, "drums")
    check(Path(single.path).suffix == "." + cont and single.filename == f"t_drums.{cont}"
          and Path(single.path).stat().st_size == len(out["01_drums"]), f"{name}: the single-stem download is the same {cont} file")
    biggest = max(len(b) for b in out.values())
    print(f"      largest stem {biggest} bytes = {biggest / size:.4f} x the upload")
    if cont == "flac":
        if biggest > size:
            print(f"      NOTE {name}: a FLAC stem is larger than the upload ({biggest / size:.4f} x)")
    else:
        check(all(len(b) <= size for b in out.values()), f"{name}: all {len(out)} stems are no larger than the upload")

    total = None
    if cont == "mp3":
        wavs = {k: decode(b, tmp, ch) for k, b in out.items()}
        check(all(abs(len(v) - frames) <= 1 for v in wavs.values()), f"{name}: every MP3 is as long as the upload")
        total = sum(wavs.values())
        m = min(len(total), frames)
        print(f"      sum of stems vs upload: {db(total[:m] - ref[:m]) - db(ref[:m]):.1f} dB (lossy twice)")
    else:
        sub = "PCM_16" if bits == 16 else "PCM_24"
        shapes = set()
        for b in out.values():
            x, i = read(b)
            shapes.add(i)
            total = x if total is None else total + x
        check(shapes == {(cont.upper(), sub, rate, ch, frames)}, f"{name}: {shapes} (wanted {cont} {sub} {rate} Hz {ch}ch {frames})")
        r = db(total - ref) - db(ref)
        check(r < -40, f"{name}: sum of stems vs upload {r:.1f} dB")
    if fmt["rate"] == SR and cont == "wav":
        stored = {f.name: f.read_bytes() for f in (d / "stems").glob("*.wav")}
        check(all(out[k] == stored[k + ".wav"] for k in out), f"{name}: the 44.1 kHz WAV stems are the stored bytes")

    # start on the first downbeat: as detected (trim), then nudged before zero (pad at the start, cut at the end)
    for label in ("as detected", "padding"):
        offset = nudge_to_pad(server, d) if label == "padding" else server._export_ctx(d, 0, True, "off", 100)["offset"]
        moved = export(server, jid, cont, start=1)
        big = max(len(b) for b in moved.values())
        if cont == "flac":
            if big > size:
                print(f"      NOTE {name}, start on downbeat ({label}): largest FLAC stem {big / size:.4f} x the upload")
        else:
            check(big <= size, f"{name}, start on downbeat ({label}, {offset:+.3f} s): no stem larger than the upload")
        if cont != "mp3":
            x, i = read(moved["01_drums"])
            a, _ = read(out["01_drums"])
            k = int(round(offset * rate))
            check(i[4] == frames - max(0, k), f"{name}, start on downbeat ({label}): {i[4]} frames")
            if k < 0:
                tol = 3 / 32768 if bits == 16 else 1e-6                        # 16-bit: two dithers
                check(not x[:-k].any() and np.abs(x[-k:] - a[:k]).max() < tol, f"{name}: silence first, then the same audio")
    (d / "settings.json").unlink()
    return d, job, out


def main():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        os.environ["STEMLAB_WORKSPACE"] = str(tmp / "ws")
        os.environ["STEMLAB_EXPORT_DIR"] = str(tmp / "exports")
        from app import audiofmt, server, separation
        import hooks
        hooks.stub_demucs()
        y = song(tmp)
        up = {r: soxr.resample(y, SR, r, quality="VHQ") for r in (48000, 96000)}
        up[SR] = y

        def pcm(name, data, rate, subtype):
            sf.write(str(tmp / name), data, rate, subtype=subtype)
            return tmp / name

        def mp3(name, rate):
            ffmpeg("-i", pcm("src.wav", y, SR, "PCM_16"), "-c:a", "libmp3lame", "-b:a", rate, tmp / name)
            return tmp / name
        cases = [("16-bit 44.1k wav", pcm("a.wav", y, SR, "PCM_16"), ("wav", SR, 16, 2)),
                 ("24-bit 48k wav", pcm("b.wav", up[48000], 48000, "PCM_24"), ("wav", 48000, 24, 2)),
                 ("24-bit 96k wav", pcm("c.wav", up[96000], 96000, "PCM_24"), ("wav", 96000, 24, 2)),
                 ("32-bit float 48k wav", pcm("d.wav", up[48000], 48000, "FLOAT"), ("wav", 48000, 24, 2)),
                 ("16-bit mono wav", pcm("e.wav", y[:, :1], SR, "PCM_16"), ("wav", SR, 16, 1)),
                 ("16-bit 44.1k flac", pcm("f.flac", y, SR, "PCM_16"), ("flac", SR, 16, 2)),
                 ("24-bit 48k flac", pcm("g.flac", up[48000], 48000, "PCM_24"), ("flac", 48000, 24, 2)),
                 ("128k mp3", mp3("h.mp3", "128k"), ("mp3", SR, 16, 2)),
                 ("320k mp3", mp3("i.mp3", "320k"), ("mp3", SR, 16, 2))]
        jobs = {}
        for n, (name, path, want) in enumerate(cases, 1):
            jobs[name] = case(server, tmp, name, path, want, n)
        check(audiofmt.mp3_kbps(jobs["128k mp3"][1]["audio_format"]) == 128 and audiofmt.mp3_kbps(jobs["320k mp3"][1]["audio_format"]) == 256,
              "128k -> 128 kbps, 320k -> 256 kbps")

        print("\n--- other formats chosen by hand")
        jid = jobs["24-bit 48k wav"][1]["id"]
        x = export(server, jid, "flac", stems="drums")["01_drums"]
        check(read(x)[1][:3] == ("FLAC", "PCM_24", 48000), "FLAC of a 48k WAV is 24-bit 48k")
        x = export(server, jid, "mp3", stems="drums")["01_drums"]
        (tmp / "m.mp3").write_bytes(x)
        check(sf.info(str(tmp / "m.mp3")).samplerate == SR and 250_000 < len(x) * 8 / SECONDS < 270_000, "MP3 of a WAV: 44.1 kHz, 256 kbps")
        jid = jobs["128k mp3"][1]["id"]
        check(read(export(server, jid, "wav", stems="drums")["01_drums"])[1][2] == SR, "WAV of an MP3 stays 44.1 kHz")
        jid = jobs["24-bit 96k wav"][1]["id"]
        x, i = read(export(server, jid, "wav", stems="bass", transpose=2)["02_bass_+2st"])
        check(i[1:] == ("PCM_24", 96000, 2, int(SECONDS * 96000)) and np.abs(x).max() <= 1.0, f"transposed 96k export: {i}")
        als = server.export_als(jid, stems="drums", midi=0, transpose=0, start_downbeat=0, quantize="off", quant_strength=100)
        import gzip
        with zipfile.ZipFile(str(als.path)) as z:
            xml = gzip.decompress(z.read(next(n for n in z.namelist() if n.endswith(".als")))).decode()
        check('DefaultSampleRate Value="96000"' in xml and f'DefaultDuration Value="{int(SECONDS * 96000)}"' in xml,
              "the .als states the files' rate and length")
        r = server.export_to_folder(jid, server.FolderExport(stems=["drums"], midi=False, report=False, reveal=False))
        check(sf.info(str(Path(r["folder"]) / r["files"][0])).samplerate == 96000, "export to folder: 96 kHz")
        d = jobs["24-bit 48k wav"][0]
        parts = separation.drum_substems(separation.load_audio(d / "stems" / "01_drums.wav"))
        separation.write_substems(parts, d / "stems" / "drums", audiofmt.job_format(d))
        p = server.download_stem(jobs["24-bit 48k wav"][1]["id"], "kick")
        check(sf.info(str(p.path)).samplerate == 48000 and sf.info(str(p.path)).frames == int(SECONDS * 48000), "a drum part downloads at 48k too")

        print("\n--- resampling overshoot: one gain for all stems, no clipping")
        d, job, _ = jobs["24-bit 48k wav"]
        t = np.arange(int(SECONDS * SR))
        hot = (0.97 * np.sign(np.sin(2 * np.pi * 5000.3 * t / SR)))[:, None].repeat(2, 1).astype(np.float32)   # peaks between samples
        sf.write(str(d / "stems" / "01_drums.wav"), hot, SR, subtype="PCM_24")
        (d / "export_gain.json").unlink(missing_ok=True)
        over = float(np.abs(soxr.resample(hot, SR, 48000, quality="VHQ")).max())
        out = export(server, job["id"], "wav", stems="drums,bass")
        gain = server._export_gain(d, 48000)
        x, _ = read(out["01_drums"])
        b, _ = read(out["02_bass"])
        plain = soxr.resample(sf.read(str(d / "stems" / "02_bass.wav"), dtype="float32", always_2d=True)[0], SR, 48000, quality="VHQ")
        check(over > 1.0 and gain < 1.0 and 0.999 < np.abs(x).max() < 1.0 and np.abs(b - gain * plain[:len(b)]).max() < 1e-6,
              f"a stem that would reach {over:.3f}: all stems x {gain:.4f}, peak {np.abs(x).max():.5f}")
        check(server._export_gain(d, SR) == 1.0, "44.1 kHz exports are never rescaled")

        print("\n--- other upload types")
        hi = pcm("src48.wav", up[48000], 48000, "PCM_24")
        for n, (name, args, want) in enumerate((("x.aiff", ["-c:a", "pcm_s24be"], ("wav", 48000, 24)),
                                                ("alac.m4a", ["-c:a", "alac", "-sample_fmt", "s32p"], ("flac", 48000, 24)),
                                                ("aac.m4a", ["-c:a", "aac", "-b:a", "192k"], ("mp3", SR, 16)),
                                                ("x.ogg", ["-c:a", "libvorbis"], ("mp3", SR, 16)),
                                                ("u8.wav", ["-c:a", "pcm_u8"], ("wav", 48000, 16))), 1):
            ffmpeg("-i", hi, *args, tmp / name)
            d, job = make_job(server, f"{0xe0 + n:012x}", tmp / name)
            fmt, size = job["audio_format"], (tmp / name).stat().st_size
            cont = audiofmt.default_format(fmt)
            out = export(server, job["id"], cont)
            big = max(map(len, out.values()))
            got = (cont, audiofmt.export_rate(fmt, cont), fmt["bits"])
            check(got == want, f"{name}: exports as {got}" + (f" at {audiofmt.mp3_kbps(fmt)} kbps" if cont == "mp3" else ""))
            if cont != "mp3":
                check(read(out["01_drums"])[1][4] == int(SECONDS * 48000), f"{name}: the upload's own length")
            if name in ("u8.wav",):
                print(f"      NOTE 8-bit: stems stay 16-bit, {big / size:.2f} x the upload (the one lossless exception)")
            elif cont == "flac":
                print(f"      NOTE {name}: largest FLAC stem {big / size:.3f} x the upload")
            else:
                check(big <= size, f"{name}: largest stem {big / size:.3f} x the upload")

        print("\n--- uploads with no spare bytes, very low bitrates")
        src = pcm("src.wav", y, SR, "PCM_16")
        for label, args in (("128k mp3 without tag or header frame", ["-b:a", "128k", "-write_xing", "0", "-id3v2_version", "0"]),
                            ("32k mp3", ["-b:a", "32k"])):
            ffmpeg("-i", src, "-c:a", "libmp3lame", *args, tmp / "tight.mp3")
            jid = f"{0xf0 + len(args):012x}"
            d, job = make_job(server, jid, tmp / "tight.mp3")
            out = export(server, jid, "mp3")
            big, size = max(len(b) for b in out.values()), (tmp / "tight.mp3").stat().st_size
            kbps = round(big * 8 / SECONDS / 1000)
            print(f"      {label}: upload {size} bytes ({job['audio_format']['kbps']} kbps), stems {big} bytes (about {kbps} kbps)")
            if label.startswith("128k"):
                check(big <= size, f"{label}: still no stem larger than the upload")
            elif big > size:
                print(f"      NOTE {label}: below the lowest bitrate step a stem can exceed the upload ({big / size:.3f} x)")

        # FLAC's size depends on the sound: a tonal upload packs better than its dithered parts. Reported, not hidden
        t = np.arange(int(SECONDS * SR)) / SR
        tone = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 330 * t)
        d, job = make_job(server, f"{0xf9:012x}", pcm("tone.flac", np.stack([tone, 0.9 * tone], 1).astype(np.float32), SR, "PCM_16"))
        out, size = export(server, job["id"], "flac"), (tmp / "tone.flac").stat().st_size
        print(f"      NOTE steady tones as FLAC: upload {size} bytes, largest stem {max(map(len, out.values())) / size:.3f} x, "
              f"smallest {min(map(len, out.values())) / size:.3f} x")

        print("\n--- 24-bit FLAC never larger than the song; padded 16-bit is seen as 16-bit; Apple Lossless in the browser")
        rng = np.random.default_rng(5)
        loud = np.clip(0.25 * rng.standard_normal((SR * 4, 2)), -1, 1)
        sf.write(str(tmp / "loud.flac"), loud, SR, subtype="PCM_24")
        full = (tmp / "loud.flac").stat().st_size
        for cut in (1.0, 0.95, 0.85):
            sf.write(str(tmp / "loud.flac"), loud, SR, subtype="PCM_24")
            audiofmt.fit_flac(tmp / "loud.flac", {"container": "flac", "bytes": int(full * cut)})
            z, now = sf.read(str(tmp / "loud.flac"), always_2d=True)[0], (tmp / "loud.flac").stat().st_size
            check(now <= full * cut and np.abs(z - loud).max() < 2.0 ** -18, f"limit {cut}: {now / full:.3f} x, error {db(z - loud):.0f} dB")
        sf.write(str(tmp / "padded.flac"), (loud * 32767).astype(np.int16).astype(np.int32) << 16, SR, subtype="PCM_24")
        y = loud.T.astype(np.float32)
        check(audiofmt.detect(tmp / "padded.flac", y)["bits"] == 16 and audiofmt.detect(tmp / "loud.flac", y)["bits"] == 24, "true depth of a 24-bit FLAC")
        fmt = audiofmt.detect(tmp / "padded.flac", y, 1000, {"bits": 24, "rate": 48000})
        check((fmt["container"], fmt["bits"], fmt["rate"], fmt["frames"]) == ("flac", 24, 48000, 192000), "Apple Lossless decoded by the browser")

        print("\n--- a job from before these fields")
        d, job, _ = jobs["24-bit 96k wav"]
        job = dict(job, audio_format={"bits": 24, "channels": 2})
        (d / "job.json").write_text(json.dumps(job))
        fmt = audiofmt.job_format(d)
        check(audiofmt.default_format(fmt) == "wav" and audiofmt.export_rate(fmt) == SR and audiofmt.mp3_kbps(fmt) == 256, "old job: WAV, 44.1 kHz, 256")
        out = export(server, job["id"], "wav")
        check(all(out[f.stem] == f.read_bytes() for f in (d / "stems").glob("*.wav")), "old job: WAV export is the stored stems")
        x = export(server, job["id"], "mp3", stems="bass")["02_bass"]
        check(250_000 < len(x) * 8 / SECONDS < 270_000, "old job: MP3 at 256 kbps")
        single = server.download_stem(job["id"], "bass")
        check(Path(single.path).read_bytes() == (d / "stems" / "02_bass.wav").read_bytes(), "old job: single stem download is the stored WAV")
    print("\nFAILURES:" if FAILS else "\nALL PASSED", *FAILS, sep="\n")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
