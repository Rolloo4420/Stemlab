#!/usr/bin/env python3
"""Builds the browser version of StemLab into web/dist/ (a static site: any web server will do).

The page is app/static, unchanged, plus web/src; the Python it runs is app/*.py, unchanged, plus web/py.
Third-party files are not in the repository: they are downloaded once into web/.cache, checked against
web/vendor.lock.json, and copied into dist/ so that the site is self-hosted.
usage: python web/build.py [--cache DIR] [--onnx scnet.onnx]      (the ONNX export needs torch and onnx)"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
DIST = WEB / "dist"
# Pyodide packages (from its release) in load order, then the three wheels from PyPI
PYODIDE_PKGS = ["numpy", "scipy", "pycparser", "cffi", "soundfile", "soxr", "decorator", "joblib", "lazy-loader", "msgpack",
                "typing-extensions", "platformdirs", "packaging"]
WHEELS = ["pooch-1.9.0-py3-none-any.whl", "mido-1.3.3-py3-none-any.whl", "librosa-1.1.0-py3-none-any.whl"]
PYODIDE_CORE = ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"]
ORT = ["ort.wasm.min.js", "ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]


# wording in app.js that only fits the installed app
WORDING = [
    ("'The AI model is downloaded on first use (internet needed once, about 42 MB; High about 169 MB). If anything fails StemLab falls back to a simpler engine, with a warning.'",
     "'Everything runs in this browser: your audio is never uploaded. The first visit downloads about ' + window.STEMLAB_WEB.firstVisitMB + ' MB.'"),
    ("'Split into Lead and Backing vocals. Uses the karaoke AI model when available (first use downloads ~913 MB from GitHub), otherwise an approximate centre / sides split.'",
     "'Split into Lead and Backing vocals: an approximate centre / sides split.'"),
    ("(the AI karaoke model could not be loaded)", "(the browser version has no AI karaoke model)"),
    ("'DrumSep: kick, snare, toms, hats, cymbals. Downloads about 438 MB the first time and can take many minutes.'",
     "'DrumSep: kick, snare, toms, cymbals (with the hi-hat). Downloads about 170 MB the first time; you see how long it will take before it starts.'"),
    ("`) and opens it in ${FOLDER_APP[S.platform]}, ready to drag into Ableton. `", "`), ready to drag into Ableton. `"),
    ("(kick, snare, toms, hats, ride + crash as cymbals)", "(kick, snare, toms, and cymbals including the hi-hat)"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(cache: Path, name: str, info: dict) -> Path:
    p = cache / name
    if not (p.exists() and sha256(p) == info["sha256"]):
        print("downloading", name)
        tmp = p.with_name(name + ".part")
        with urllib.request.urlopen(info["url"]) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        if sha256(tmp) != info["sha256"]:
            sys.exit(f"checksum mismatch: {name}")
        tmp.replace(p)
    return p


PART = 90 * 1000 * 1000       # GitHub refuses files over 100 MB: large models are served in pieces


def pieces(model: Path) -> dict:
    """model -> model.0, model.1, ... and what the page needs to fetch and check them."""
    data = model.read_bytes()
    parts = []
    for i, at in enumerate(range(0, len(data), PART)):
        p = model.with_name(f"{model.name}.{i}")
        p.write_bytes(data[at:at + PART])
        parts.append({"file": p.relative_to(DIST).as_posix(), "size": p.stat().st_size, "sha256": sha256(p)})
    model.unlink()
    return {"size": len(data), "parts": parts}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(WEB / ".cache"))
    ap.add_argument("--onnx", help="an already exported scnet.onnx")
    ap.add_argument("--ai-drums", action="store_true", help="include the DrumSep model: its weights have no licence statement, "
                    "so leave it out of a public site unless their author agrees")
    a = ap.parse_args()
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    lock = json.loads((WEB / "vendor.lock.json").read_text())

    shutil.rmtree(DIST, ignore_errors=True)
    for d in ("static", "vendor/ort", "vendor/pyodide", "vendor/wheels", "vendor/lame", "model"):
        (DIST / d).mkdir(parents=True)

    # Python runtime + packages
    with tarfile.open(fetch(cache, "pyodide-314.0.8.tar.bz2", lock["pyodide-314.0.8.tar.bz2"])) as tar:
        member = lambda n: tar.extractfile("pyodide/" + n).read()
        packages = json.loads(member("pyodide-lock.json"))["packages"]
        for n in PYODIDE_CORE + [packages[p]["file_name"] for p in PYODIDE_PKGS]:
            (DIST / "vendor/pyodide" / n).write_bytes(member(n))
    for w in WHEELS:
        shutil.copy(fetch(cache, w, lock[w]), DIST / "vendor/wheels" / w)
    with tarfile.open(fetch(cache, "ort.tgz", lock["ort.tgz"])) as tar:
        for n in ORT:
            (DIST / "vendor/ort" / n).write_bytes(tar.extractfile("package/dist/" + n).read())

    with tarfile.open(fetch(cache, "lame.tgz", lock["lame.tgz"])) as tar:        # MP3 export
        for n in ("dist/umd/WasmMediaEncoder.min.js", "wasm/mp3.wasm"):
            (DIST / "vendor/lame" / Path(n).name).write_bytes(tar.extractfile("package/" + n).read())
    for f in (WEB / "licenses").glob("*"):
        shutil.copy(f, DIST / "vendor/lame" / f.name)

    shutil.copytree(ROOT / "app/models/basic_pitch", DIST / "model/basic_pitch")             # "Better notes"

    # the model
    onnx = Path(a.onnx) if a.onnx else cache / "scnet.built.onnx"
    if not a.onnx:
        ck = "scnet_checkpoint_musdb18.ckpt"
        subprocess.run([sys.executable, str(WEB / "export_onnx.py"), str(fetch(cache, ck, lock[ck])), str(onnx)], check=True)
    model = DIST / "model/scnet.bin"
    subprocess.run([sys.executable, str(WEB / "split_onnx.py"), str(onnx), str(model)], check=True)
    ck = "SCNet-large_starrytong_fixed.ckpt"                                  # High quality: fetched only when chosen
    large = cache / "scnet_large.built.onnx"
    if not large.exists():
        subprocess.run([sys.executable, str(WEB / "export_onnx.py"), str(fetch(cache, ck, lock[ck])), str(large), "large"], check=True)
    subprocess.run([sys.executable, str(WEB / "split_onnx.py"), str(large), str(DIST / "model/scnet_large.bin")], check=True)
    high = pieces(DIST / "model/scnet_large.bin")
    drumsep = None
    if a.ai_drums:                                                             # AI drum split: fetched only when chosen
        ck = "model_drumsep.th"
        drums = cache / "drumsep.built.onnx"
        if not drums.exists():
            subprocess.run([sys.executable, str(WEB / "export_drumsep.py"), str(fetch(cache, ck, lock[ck])), str(drums)], check=True)
        shutil.copy(drums, DIST / "model/drumsep.onnx")
        drumsep = pieces(DIST / "model/drumsep.onnx")
    shutil.copytree(WEB / "kernel", DIST / "kernel", ignore=shutil.ignore_patterns("*.c", "*.sh"))

    # our own code
    with zipfile.ZipFile(DIST / "py.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((ROOT / "app").glob("*.py")):
            z.write(f, f"app/{f.name}")
        for f in sorted((WEB / "py").rglob("*.py")):
            z.write(f, str(f.relative_to(WEB / "py")))
    for f in (ROOT / "app/static").iterdir():
        shutil.copy(f, DIST / "static" / f.name)
    js = (DIST / "static/app.js").read_text(encoding="utf-8")
    for old, new in WORDING:
        if old not in js:
            print("warning: app.js wording changed, not replaced:", old[:60])
        js = js.replace(old, new)
    (DIST / "static/app.js").write_text(js, encoding="utf-8")
    for f in (WEB / "src").iterdir():
        shutil.copy(f, DIST / f.name)
    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    if not drumsep:
        notices = "".join(x for x in notices.splitlines(True) if "model/drumsep.onnx" not in x)
        with open(DIST / "web.css", "a", encoding="utf-8") as f:
            f.write("/* built without the AI drum model */\n#aiDrumsBtn { display: none !important; }\n")
    (DIST / "THIRD_PARTY_NOTICES.md").write_text(notices, encoding="utf-8")

    size = lambda p: p.stat().st_size
    later = {p["file"] for p in high["parts"] + (drumsep["parts"] if drumsep else [])}                                # not part of the first visit
    first = sum(size(f) for f in DIST.rglob("*") if f.is_file() and f.relative_to(DIST).as_posix() not in later)
    cfg = {"model": {"file": "model/scnet.bin", "size": size(model), "sha256": sha256(model)}, "packages": PYODIDE_PKGS + WHEELS,
           "firstVisitMB": round(first / 1e6 / 5) * 5, "models": {"high": high, "drumsep": drumsep}}
    ver = hashlib.sha256(b"".join(f.read_bytes() for f in sorted(DIST.glob("*.*")) + sorted((DIST / "static").iterdir())
                                  if f.is_file())).hexdigest()[:10]
    html = (ROOT / "app/static/index.html").read_text(encoding="utf-8")
    html = re.sub(r'"/static/([^"]+)"', lambda m: f'"static/{m.group(1)}?v={ver}"', html)
    head = f'<link rel="stylesheet" href="web.css?v={ver}">\n</head>'
    boot = (f'<script>window.STEMLAB_WEB = {json.dumps(cfg)};</script>\n<script src="library.js?v={ver}"></script>\n<script src="drumsplit.js?v={ver}"></script>\n<script src="web.js?v={ver}"></script>\n'
            f'<script src="static/piano.js?v={ver}"></script>')
    html = html.replace("</head>", head, 1)
    html, n = re.subn(r'<script src="static/piano\.js[^"]*"></script>', lambda m: boot, html)
    if n != 1:
        sys.exit("index.html changed: the piano.js script tag was not found")
    (DIST / "index.html").write_text(html, encoding="utf-8")
    (DIST / ".nojekyll").write_text("")
    total = sum(size(f) for f in DIST.rglob("*") if f.is_file())
    print(f"built {DIST}  ({total / 1e6:.0f} MB, largest file {max(size(f) for f in DIST.rglob('*') if f.is_file()) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
