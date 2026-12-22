# PyInstaller: one folder (Windows) / StemLab.app (Mac). Build from the repo root:  pyinstaller packaging/StemLab.spec
# The SCNet small weights must be in app/models/scnet/ first (the build downloads them with their pinned SHA-256).
import os
import shutil
import sys

from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

ROOT = os.path.dirname(SPECPATH)
sys.path.insert(0, ROOT)
from app import __version__  # noqa: E402

MAC = sys.platform == "darwin"
weights = os.path.join(ROOT, "app", "models", "scnet", "scnet_checkpoint_musdb18.ckpt")
if not os.path.isfile(weights):
    raise SystemExit("SCNet weights missing: " + weights)

datas = [(os.path.join(ROOT, "app", "static"), "app/static"), (os.path.join(ROOT, "app", "models"), "app/models"),
         (os.path.join(ROOT, "THIRD_PARTY_NOTICES.md"), ".")]
binaries, hidden = [], ["synth", "multipart", "certifi"]
hidden += collect_submodules("app") + collect_submodules("uvicorn")
for package in ("librosa", "demucs", "audio_separator"):
    d, b, h = collect_all(package)
    datas += d
    binaries += b
    hidden += h
for dist in ("audio-separator", "demucs"):
    datas += copy_metadata(dist)
if os.name != "nt":                                    # the conda-forge ffmpeg; on Windows imageio-ffmpeg brings its own
    ff = os.path.join(sys.prefix, "bin", "ffmpeg")
    ff = ff if os.path.isfile(ff) else shutil.which("ffmpeg")
    if ff:
        binaries.append((ff, "ffmpeg_bin"))

a = Analysis([os.path.join(ROOT, "desktop.py")], pathex=[ROOT, os.path.join(ROOT, "tests")], binaries=binaries, datas=datas,
             hiddenimports=hidden, excludes=["tkinter", "matplotlib", "IPython", "pytest", "playwright", "PyInstaller"], noarchive=False)


def wanted(entry):
    """Leave out what only a compiler or a test run needs."""
    name = entry[0].replace("\\", "/")
    return not (name.startswith(("torch/include/", "torch/test/", "torch/share/", "torchaudio/include/"))
                or (name.startswith("torch/") and name.endswith((".lib", ".h", ".hpp", ".cmake"))))


a.datas = [e for e in a.datas if wanted(e)]
a.binaries = [e for e in a.binaries if wanted(e)]
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="StemLab", console=False, upx=False,
          icon=os.path.join(SPECPATH, "icon.icns" if MAC else "icon.ico"),
          target_arch="arm64" if MAC else None)
coll = COLLECT(exe, a.binaries, a.datas, upx=False, name="StemLab")
if MAC:
    app = BUNDLE(coll, name="StemLab.app", icon=os.path.join(SPECPATH, "icon.icns"), bundle_identifier="io.github.rolloo4420.stemlab",
                 version=__version__, info_plist={
                     "CFBundleDisplayName": "StemLab", "CFBundleShortVersionString": __version__, "CFBundleVersion": __version__,
                     "LSMinimumSystemVersion": "11.3", "NSHighResolutionCapable": True,
                     "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True}})
