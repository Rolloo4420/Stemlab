"""v1.1.1 fix tests: ffmpeg shim on a PATH without ffmpeg, atomic JSON writes under concurrent readers, ETA recalibration."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FAILS = []


def check(c, m):
    print(("PASS " if c else "FAIL ") + m)
    if not c:
        FAILS.append(m)


def test_ffmpeg(tmp):
    code = r'''
import os, shutil, sys
sys.path.insert(0, %r)
assert shutil.which("ffmpeg") is None, "ffmpeg already on PATH in the test shell"
from app.ffsetup import ensure_ffmpeg
exe = ensure_ffmpeg()
import subprocess
w = shutil.which("ffmpeg")
r = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
from pydub import AudioSegment
print(exe, w, r.returncode, r.stdout.splitlines()[0][:20], AudioSegment.converter)
from app import neural
print("PKG", neural.package_available(), neural.package_error())
''' % str(ROOT)
    env = {k: v for k, v in os.environ.items() if k != "PATH"}
    env["PATH"] = os.path.dirname(sys.executable)          # python only: no ffmpeg
    env["STEMLAB_WORKSPACE"] = str(tmp / "ws")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(tmp))
    print(r.stdout, r.stderr[-600:])
    lines = r.stdout.splitlines()
    ok = r.returncode == 0 and lines and lines[0].split()[2] == "0"
    check(ok, "with a PATH lacking ffmpeg, `ffmpeg -version` works after ensure_ffmpeg() (shim on PATH)")
    if ok:
        exe = Path(lines[0].split()[0])
        check(exe.name in ("ffmpeg", "ffmpeg.exe") and exe.parent.name == "bin", f"shim is named {exe.name} inside a bin/ folder")
        check(lines[0].split()[-1] == str(exe), "pydub AudioSegment.converter points at the shim")
    check(any(l.startswith("PKG True") for l in lines) or any(l.startswith("PKG False") and "ffmpeg" not in l for l in lines),
          "audio-separator import does not complain about ffmpeg")


def test_atomic(tmp):
    from app import fsutil
    p = tmp / "report.json"
    fsutil.write_json(p, {"n": 0})
    stop = threading.Event()
    errs = {"w": 0, "r": 0, "reads": 0, "writes": 0}

    def writer():
        i = 0
        while not stop.is_set():
            i += 1
            try:
                fsutil.write_json(p, {"n": i, "pad": "x" * 20000})
                errs["writes"] += 1
            except Exception:
                errs["w"] += 1

    def reader():
        while not stop.is_set():
            try:
                d = fsutil.read_json(p)
                assert "n" in d
                errs["reads"] += 1
            except Exception:
                errs["r"] += 1

    ts = [threading.Thread(target=writer)] + [threading.Thread(target=reader) for _ in range(3)]
    [t.start() for t in ts]
    time.sleep(3)
    stop.set()
    [t.join() for t in ts]
    check(errs["w"] == 0 and errs["r"] == 0 and errs["writes"] > 100, f"concurrent atomic write/read stress: {errs}")
    check(not [f for f in os.listdir(tmp) if f.endswith(".tmp")], "no temp files left behind")
    # retry on PermissionError: first 3 os.replace calls fail
    real, calls = os.replace, {"n": 0}

    def flaky(a, b):
        calls["n"] += 1
        if calls["n"] <= 3:
            raise PermissionError("Access is denied")
        return real(a, b)
    os.replace = flaky
    try:
        fsutil.write_json(p, {"n": -1})
    finally:
        os.replace = real
    check(calls["n"] == 4 and fsutil.read_json(p)["n"] == -1, "os.replace PermissionError is retried with back-off")
    p.write_text("{half", encoding="utf-8")
    threading.Timer(0.2, lambda: p.write_text('{"ok": 1}', encoding="utf-8")).start()
    check(fsutil.read_json(p) == {"ok": 1}, "reader retries on a JSON decode error (half-written file)")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        test_ffmpeg(Path(d))
        test_atomic(Path(d))
    print("\nFAILURES:" if FAILS else "\nALL PASSED", *FAILS, sep="\n")
    sys.exit(1 if FAILS else 0)
