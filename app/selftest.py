"""End-to-end check of the built desktop app, run by the app itself: `StemLab --selftest` and `StemLab --windowtest DIR`.
Only synthetic audio (synth.py, bundled from tests/) is used."""
from __future__ import annotations

import base64
import io
import json
import os
import socket
import subprocess
import tempfile
import time
import traceback
import urllib.request
import uuid
import zipfile
from pathlib import Path

from . import __version__, perf

_LOCAL = ("127.", "::1", "localhost")


def block_network() -> None:
    """Refuse every connection that leaves this computer (also run inside each worker process)."""
    connect, getaddrinfo = socket.socket.connect, socket.getaddrinfo

    def guard(sock, address):
        if isinstance(address, tuple) and not str(address[0]).startswith(_LOCAL):
            raise OSError(f"self-test: network blocked ({address[0]})")
        return connect(sock, address)

    def lookup(host, *a, **kw):
        if host and not str(host).startswith(_LOCAL):
            raise socket.gaierror(f"self-test: network blocked ({host})")
        return getaddrinfo(host, *a, **kw)
    socket.socket.connect, socket.getaddrinfo = guard, lookup


class Client:
    def __init__(self, base: str):
        self.base = base

    def raw(self, path: str, data: bytes = None, headers: dict = None, method: str = None, timeout: float = 600) -> bytes:
        req = urllib.request.Request(self.base + path, data=data, headers=headers or {}, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()

    def json(self, path: str, body=None, method: str = None):
        data = None if body is None else json.dumps(body).encode()
        return json.loads(self.raw(path, data, {"Content-Type": "application/json"} if data else None, method))

    def upload(self, path: Path, **fields) -> str:
        b = uuid.uuid4().hex
        out = io.BytesIO()
        for k, v in fields.items():
            out.write(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        out.write(f'--{b}\r\nContent-Disposition: form-data; name="files"; filename="{path.name}"\r\n'
                  'Content-Type: application/octet-stream\r\n\r\n'.encode())
        out.write(path.read_bytes())
        out.write(f"\r\n--{b}--\r\n".encode())
        res = self.raw("/api/jobs", out.getvalue(), {"Content-Type": f"multipart/form-data; boundary={b}"}, "POST")
        return json.loads(res)["jobs"][0]["id"]

    def wait(self, job_id: str, limit: float = 1800) -> dict:
        end = time.time() + limit
        while time.time() < end:
            j = self.json(f"/api/jobs/{job_id}")
            if j["status"] not in ("queued", "running"):
                return j
            time.sleep(0.5)
        raise TimeoutError("the job did not finish")

    def split(self, job_id: str, part: str, method: str, limit: float = 1500) -> dict:
        st = self.json(f"/api/jobs/{job_id}/split/{part}?method={method}", method="POST")
        end = time.time() + limit
        while st["status"] == "running" and time.time() < end:
            time.sleep(1)
            st = self.json(f"/api/jobs/{job_id}/split/{part}")
        return st


def run(engine, report_path, addons: bool = False, minutes: float = 0.0) -> int:
    result = {"version": __version__, "ok": False, "checks": []}
    t_start = time.time()

    def check(name, fn):
        t0 = time.time()
        try:
            detail, ok = fn(), True
        except BaseException as e:
            traceback.print_exc()
            detail, ok = f"{type(e).__name__}: {e}", False
        row = {"check": name, "ok": ok, "seconds": round(time.time() - t0, 1), "detail": detail}
        result["checks"].append(row)
        print("SELFTEST", json.dumps(row), flush=True)
        _write(report_path, result)
        return ok

    try:
        os.environ["STEMLAB_DEVICE"] = "cpu"          # what an M1 on macOS 11 (no GPU support) and this build's Windows torch use
        os.environ["STEMLAB_LOW_MEM"] = "1"           # behave like the 8 GB machine
        if not addons:
            block_network()
        url = engine.start()
        server = engine.module
        if not addons:
            server.WORKER_HOOK = "app.selftest:block_network"
        c = Client(url)
        from . import media, scnet, separation
        import soundfile as sf
        import synth
        tmp = Path(tempfile.mkdtemp(prefix="stemlab_st_"))
        song = tmp / "selftest song.wav"
        synth.make_track(song, 20.0)
        state = {}

        def page():
            html = c.raw("/").decode()
            assert "/static/app.js" in html
            assert len(c.raw("/static/app.js")) > 50_000
            e = c.json("/api/engines")
            assert e["demucs"] and e["basic_pitch"] and e["desktop"], e
            return {"device": e["device"], "neural_package": e["neural"]["package"]}
        check("page and engine", page)

        def window_libs():
            import webview
            if os.name == "nt":
                import clr  # noqa: F401
                import webview.platforms.edgechromium  # noqa: F401
                import webview.platforms.winforms  # noqa: F401
            elif os.uname().sysname == "Darwin":
                import webview.platforms.cocoa  # noqa: F401
            else:
                return "no window toolkit checked on this system"
            return "window toolkit loads"
        check("window toolkit", window_libs)

        def bundled_model():
            p = scnet.weights("small")
            assert "app" in p.parts and "scnet" in p.parts, f"not the bundled copy: {p}"
            return f"bundled, {p.stat().st_size >> 20} MB, checksum verified"
        check("bundled SCNet weights", bundled_model)

        def split_song():
            jid = c.upload(song, engine="demucs", quality="fast")
            j = c.wait(jid)
            assert j["status"] == "done", j.get("error")
            assert j["engine_used"] == "demucs" and j["model"] == "scnet-small", (j["engine_used"], j["model"], j["warnings"])
            stems = j["stems_info"]["stems"]
            assert len(stems) == 8, [s["id"] for s in stems]
            notes = {s["id"]: len(s.get("events") or []) for s in j["report"]["stems"]}
            midi = sorted(p.name for p in (server.WORKSPACE / jid / "midi").glob("*.mid"))
            assert midi, "no MIDI written"
            assert abs(j["bpm"] - 120) <= 2, f"tempo: {j['bpm']} BPM for the 120 BPM test song"
            state["job"] = jid
            sp = json.loads((server.WORKSPACE / jid / "speed.json").read_text())
            return {"device": j["device"], "bpm": j["bpm"], "key": j["key"], "midi": midi, "notes": sum(notes.values()),
                    "worker_seconds": sp["total_s"], "worker_peak_mb": max(sp["peak_rss_mb"].values()), "stages": sp["stage_secs"]}
        check("split 20 s song (spawned worker): 8 stems, notes, MIDI", split_song)

        def drum_split():
            st = c.split(state["job"], "drums", "band")
            assert st["status"] == "done", st
            return [p["id"] for p in st["parts"]]
        check("split drums", drum_split)

        if not addons:
            def vocal_split():
                st = c.split(state["job"], "vocals", "band")
                assert st["status"] == "done", st
                return {"method": st["method"]}
            check("split vocals without internet", vocal_split)

        def exports():
            jid = state["job"]
            wav = c.raw(f"/api/jobs/{jid}/stems/vocals.wav")
            assert wav[:4] == b"RIFF"
            mp3 = c.raw(f"/api/jobs/{jid}/stems/vocals.mp3")
            assert len(mp3) > 10_000
            z = zipfile.ZipFile(io.BytesIO(c.raw(f"/api/jobs/{jid}/zip")))
            assert z.testzip() is None and sum(n.startswith("stems/") and n.count("/") == 1 for n in z.namelist()) == 8
            for fmt in ("wav", "flac", "mp3"):
                zz = zipfile.ZipFile(io.BytesIO(c.raw(f"/api/jobs/{jid}/export?fmt={fmt}&transpose={2 if fmt == 'mp3' else 0}")))
                assert zz.testzip() is None and any(n.endswith("." + fmt) for n in zz.namelist())
            assert zipfile.ZipFile(io.BytesIO(c.raw(f"/api/jobs/{jid}/export-als"))).testzip() is None
            os.environ["STEMLAB_EXPORT_DIR"] = str(tmp / "Music")
            res = c.json(f"/api/jobs/{jid}/export-to-folder", {"reveal": False, "fmt": "wav"})
            assert len(res["files"]) >= 9 and Path(res["folder"], res["files"][0]).exists()
            return {"folder_files": len(res["files"])}
        check("WAV download, zip, WAV/FLAC/MP3 export, Ableton project, export to folder", exports)

        def decoding():
            sizes = {}
            for ext, codec in (("m4a", "aac"), ("mp3", "libmp3lame")):
                f = tmp / f"in.{ext}"
                r = subprocess.run([media.ffmpeg_exe(), "-v", "error", "-y", "-i", str(song), "-c:a", codec, str(f)],
                                   capture_output=True, text=True)
                assert r.returncode == 0, r.stderr[-400:]
                y = separation.load_audio(f)
                assert 19 * 44100 < y.shape[1] < 21 * 44100
                sizes[ext] = f.stat().st_size
            return sizes
        check("ffmpeg: m4a and mp3 input", decoding)

        if addons:
            def ai_drums():
                st = c.split(state["job"], "drums", "model")
                assert st["status"] == "done" and st["method"] == "model", st
                return [p["id"] for p in st["parts"]]
            check("add-on: DrumSep AI drum model", ai_drums)

            def ai_vocals():
                st = c.split(state["job"], "vocals", "band")
                assert st["status"] == "done" and st["method"] == "model", st
                return "karaoke model ran"
            check("add-on: AI lead / backing model", ai_vocals)

        if minutes:
            def long_track():
                f = tmp / "long.wav"
                synth.make_track(f, minutes * 60.0)
                t0 = time.time()
                jid = c.upload(f, engine="demucs", quality="fast")
                j = c.wait(jid, 3600)
                assert j["status"] == "done", j.get("error")
                sp = json.loads((server.WORKSPACE / jid / "speed.json").read_text())
                assert abs(j["bpm"] - 120) <= 2, f"tempo: {j['bpm']} BPM for the 120 BPM test song"
                return {"minutes": minutes, "wall_seconds": round(time.time() - t0, 1), "stages": sp["stage_secs"],
                        "worker_peak_mb": max(sp["peak_rss_mb"].values()), "warnings": j["warnings"]}
            check(f"{minutes:g} minute track, Fast mode", long_track)

        result["app_process_peak_mb"] = perf.peak_rss_mb()
        result["total_seconds"] = round(time.time() - t_start, 1)
        result["ok"] = all(r["ok"] for r in result["checks"])
    except BaseException as e:
        traceback.print_exc()
        result["error"] = f"{type(e).__name__}: {e}"
    finally:
        engine.stop()
    _write(report_path, result)
    print("SELFTEST RESULT", "PASS" if result["ok"] else "FAIL", flush=True)
    return 0 if result["ok"] else 1


def _write(path, obj) -> None:
    if path:
        Path(path).write_text(json.dumps(obj, indent=1), encoding="utf-8")


# ---- the real window --------------------------------------------------------------------------------------------------
def window_test(window, engine, out: Path, download: bool) -> None:
    """Drive the window's own page: upload through the page's code, wait for the 8 stem rows, then let the build take a
    screenshot (ready.json -> go) and close the window the way a user would."""
    out.mkdir(parents=True, exist_ok=True)
    res = {"ok": False}

    def until(expr: str, limit: float):
        end, last = time.time() + limit, None
        while time.time() < end:
            try:
                last = window.evaluate_js(expr)
                if last:
                    return last
            except Exception:
                traceback.print_exc()
            time.sleep(1)
        raise TimeoutError(f"{expr} (last: {last!r})")

    try:
        until("typeof setFiles === 'function' && document.readyState === 'complete'", 120)
        rows = "document.querySelectorAll('#stems .stem').length === 8"
        if download:
            jid = next(j["id"] for j in Client(engine.url).json("/api/jobs") if j["status"] == "done")
            window.load_url(f"{engine.url}/?job={jid}")
            time.sleep(3)
            until(rows, 120)
            window.evaluate_js("document.querySelector('#stems .stem a[download]').click()")
        else:
            import synth
            with tempfile.TemporaryDirectory() as td:
                f = Path(td) / "w.wav"
                synth.make_track(f, 12.0)
                b64 = base64.b64encode(f.read_bytes()).decode()
            window.evaluate_js("(() => { window.__errors = []; window.addEventListener('error', (e) => window.__errors.push(e.message));"
                               f"const raw = atob('{b64}'); const u = new Uint8Array(raw.length);"
                               "for (let i = 0; i < raw.length; i++) u[i] = raw.charCodeAt(i);"
                               "setFiles([new File([u], 'window test.wav', {type: 'audio/wav'})]); document.getElementById('startBtn').click(); })()")
            until(rows, 600)
            until("!document.getElementById('exportBtn').disabled", 60)
            time.sleep(8)
            res.update(json.loads(window.evaluate_js(
                "JSON.stringify({userAgent: navigator.userAgent, errors: window.__errors, stemRows: "
                "document.querySelectorAll('#stems .stem .nm').length, names: [...document.querySelectorAll('#stems .stem .nm')].map((e) => e.textContent),"
                "errorBox: document.getElementById('errorBox').hidden ? '' : document.getElementById('errorBox').textContent,"
                "size: [innerWidth, innerHeight], canPlay: !document.getElementById('playBtn').disabled})")))
            assert not res["errors"] and res["canPlay"], res
        res["ok"] = True
    except BaseException as e:
        traceback.print_exc()
        res["error"] = f"{type(e).__name__}: {e}"
    time.sleep(2)
    (out / "ready.json").write_text(json.dumps(res), encoding="utf-8")
    end = time.time() + 120
    while time.time() < end and not (out / "go").exists():
        time.sleep(0.5)
    if not download:
        window.destroy()
