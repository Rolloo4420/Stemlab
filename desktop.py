"""StemLab desktop app (Windows / macOS): the same local engine as the browser version, shown in its own window.

    StemLab                          open the window
    StemLab --selftest [...]         run the built app end to end without a window (see app/selftest.py)
    StemLab --windowtest DIR         open the real window, run one job through its own UI (used by the build)

Everything at module level also runs in the spawned worker processes, before freeze_support() takes over."""
from __future__ import annotations

import multiprocessing
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

APP = "StemLab"
FROZEN = bool(getattr(sys, "frozen", False))
WIN, MAC = os.name == "nt", sys.platform == "darwin"
BUNDLE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
PORT = 47615                 # fixed when free: the page's saved settings (theme, note names) belong to one address
MUTEX = "StemLabDesktopMutex"           # the installer uses the same name to notice a running StemLab
WEBVIEW2_URL = "https://go.microsoft.com/fwlink/p/?LinkId=2124703"


def data_dir() -> Path:
    if os.environ.get("STEMLAB_DATA_DIR"):
        return Path(os.environ["STEMLAB_DATA_DIR"])
    if WIN:
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / APP
    if MAC:
        return Path.home() / "Library" / "Application Support" / APP
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / APP


def music_dir() -> Path:
    if WIN:                       # the real Music folder (it may be moved, for example into OneDrive)
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders") as k:
                return Path(os.path.expandvars(winreg.QueryValueEx(k, "My Music")[0]))
        except OSError:
            pass
    return Path.home() / "Music"


def setup_env() -> None:
    """Nothing is ever written inside the app: jobs, models, caches and logs live in the user's data folder."""
    d = data_dir()
    (d / "logs").mkdir(parents=True, exist_ok=True)
    env = os.environ
    env["STEMLAB_DESKTOP"] = "1"
    env.setdefault("STEMLAB_WORKSPACE", str(d))
    env.setdefault("STEMLAB_MODELS_DIR", str(d / "models"))
    env.setdefault("STEMLAB_EXPORT_DIR", str(music_dir() / APP))
    env.setdefault("TORCH_HOME", str(d / "models" / "torch"))
    env.setdefault("NUMBA_CACHE_DIR", str(d / "cache" / "numba"))
    env.setdefault("MPLCONFIGDIR", str(d / "cache" / "matplotlib"))
    if FROZEN:
        ff = BUNDLE / "ffmpeg_bin" / "ffmpeg"              # Mac: the conda-forge ffmpeg (Windows: imageio-ffmpeg's own)
        if ff.exists():
            env["IMAGEIO_FFMPEG_EXE"] = str(ff)
        if MAC:                                            # a bundled Python has no certificates of its own
            try:
                import certifi
                env.setdefault("SSL_CERT_FILE", certifi.where())
            except ImportError:
                pass


def log_path() -> Path:
    return data_dir() / "logs" / "stemlab.log"


def redirect_output() -> None:
    """A windowed app has no console (on Windows sys.stdout is None): everything printed goes to the log file."""
    if not FROZEN and sys.stdout is not None:
        return
    p = log_path()
    try:
        if multiprocessing.current_process().name == "MainProcess" and p.exists() and p.stat().st_size > 2_000_000:
            os.replace(p, p.with_suffix(".old.log"))
        f = open(p, "a", encoding="utf-8", errors="replace", buffering=1)
    except OSError:
        f = open(os.devnull, "w")
    sys.stdout = sys.stderr = f


def hide_consoles() -> None:
    """Windows: ffmpeg and other helpers must not flash a console window."""
    if not WIN:
        return
    original = subprocess.Popen.__init__

    def init(self, *args, **kw):
        kw["creationflags"] = kw.get("creationflags", 0) | 0x08000000          # CREATE_NO_WINDOW
        original(self, *args, **kw)
    subprocess.Popen.__init__ = init


if __name__ in ("__main__", "__mp_main__"):
    if "--selftest" in sys.argv:                  # before anything reads the data folder; workers inherit it
        os.environ.setdefault("STEMLAB_DATA_DIR", tempfile.mkdtemp(prefix="stemlab_selftest_"))
    setup_env()
    redirect_output()
    hide_consoles()


# ---- the local engine -------------------------------------------------------------------------------------------------
def free_port() -> int:
    for port in (PORT, 0):
        s = socket.socket()
        try:
            if not WIN:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", port))
            return s.getsockname()[1]
        except OSError:
            continue
        finally:
            s.close()
    raise RuntimeError("No free local port")


class Engine:
    """app.server under uvicorn, in a thread of this process."""

    def __init__(self):
        self.url = None
        self.module = None
        self._server = None

    def start(self, timeout: float = 180.0) -> str:
        import uvicorn
        from app import server
        self.module = server
        port = free_port()
        self._server = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=port, log_config=None, access_log=False))
        thread = threading.Thread(target=self._server.run, daemon=True, name="stemlab-http")
        thread.start()
        end = time.time() + timeout
        while not self._server.started:
            if not thread.is_alive() or time.time() > end:
                raise RuntimeError("The local engine did not start")
            time.sleep(0.05)
        self.url = f"http://127.0.0.1:{port}"
        return self.url

    def stop(self) -> None:
        """Cancel whatever is running and end every process this app started."""
        if self.module is not None:
            self.module.CANCEL.update(j for j, v in list(self.module.JOBS.items()) if v.get("status") in ("queued", "running"))
        if self._server is not None:
            self._server.should_exit = True
        for p in multiprocessing.active_children():
            p.terminate()
            p.join(3)
            if p.is_alive():
                p.kill()


# ---- window -----------------------------------------------------------------------------------------------------------
_PAGE = """<!doctype html><meta charset="utf-8"><title>StemLab</title><style>
html,body{height:100%;margin:0}body{display:grid;place-items:center;background:#0b0d14;color:#eef1fa;
font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;text-align:center}
h1{font-size:34px;margin:0 0 8px}h1 b{color:#4cc3ff}p{color:#a9b0c3;margin:6px 24px;max-width:620px}
.s{width:34px;height:34px;margin:22px auto;border:4px solid #2a3148;border-top-color:#4cc3ff;border-radius:50%;animation:r 1s linear infinite}
@keyframes r{to{transform:rotate(360deg)}}code{user-select:all;color:#eef1fa;word-break:break-all}</style><div>__BODY__</div>"""
LOADING = _PAGE.replace("__BODY__", "<h1>Stem<b>Lab</b></h1><div class='s'></div><p>Starting… the first start can take a minute.</p>")


def error_page(message: str) -> str:
    import html
    return _PAGE.replace("__BODY__", "<h1>StemLab could not start</h1><p>Close this window and open StemLab again. "
                         "If it happens again, send this file to the developer:</p><p><code>" + html.escape(str(log_path())) +
                         "</code></p><p>" + html.escape(message[:400]) + "</p>")


def native_alert(message: str) -> None:
    """For failures where no StemLab window can be shown."""
    try:
        if WIN:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, APP, 0x10)
        elif MAC:
            subprocess.run(["/usr/bin/osascript", "-e", "on run a", "-e", 'display alert "StemLab" message (item 1 of a)',
                            "-e", "end run", message], check=False)
    except Exception:
        traceback.print_exc()


def webview2_installed() -> bool:
    import winreg
    guid = r"\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
    for root, key in ((winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node" + guid), (winreg.HKEY_LOCAL_MACHINE, "SOFTWARE" + guid),
                      (winreg.HKEY_CURRENT_USER, "Software" + guid)):
        try:
            with winreg.OpenKey(root, key) as k:
                if winreg.QueryValueEx(k, "pv")[0] not in ("", "0.0.0.0"):
                    return True
        except OSError:
            pass
    return False


def single_instance():
    """A handle to keep while running, or None when StemLab is already open."""
    if WIN:
        import ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = k32.CreateMutexW(None, False, MUTEX)
        return None if ctypes.get_last_error() == 183 else handle          # ERROR_ALREADY_EXISTS
    import fcntl
    f = open(data_dir() / "instance.lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return None
    return f


def show_running_instance() -> None:
    import urllib.request
    try:
        url = (data_dir() / "instance.url").read_text().strip()
        urllib.request.urlopen(urllib.request.Request(url + "/api/focus", data=b"", method="POST"), timeout=3)
    except Exception:
        traceback.print_exc()


def window_size(webview) -> tuple:
    """1280 x 860, smaller on a small or scaled-up laptop screen (room is left for the taskbar / menu bar and Dock)."""
    try:
        screen = webview.screens[0]
        return max(800, min(1280, screen.width - 40)), max(520, min(860, screen.height - 110))
    except Exception:
        traceback.print_exc()
        return 1100, 700


def run_window(test_dir=None, test_download: bool = False) -> int:
    lock = single_instance()
    if lock is None:
        show_running_instance()
        return 0
    if WIN and not webview2_installed():
        native_alert("StemLab needs Microsoft's free WebView2 component, which is missing on this computer.\n\n"
                     "Your browser will now download it. Run the downloaded file, then open StemLab again.")
        os.startfile(WEBVIEW2_URL)                                          # type: ignore[attr-defined]
        return 1
    import webview
    webview.settings["ALLOW_DOWNLOADS"] = True                              # WAV / MIDI / zip links open a Save dialog
    width, height = window_size(webview)
    window = webview.create_window(APP, html=LOADING, width=width, height=height, min_size=(min(900, width), min(560, height)),
                                   background_color="#0b0d14", text_select=True, zoomable=True,
                                   maximized=width < 1280 or height < 860)          # small screen: use all of it
    engine = Engine()

    def focus() -> None:
        window.restore()
        window.show()

    def boot() -> None:
        try:
            url = engine.start()
            engine.module.FOCUS_HOOK = focus
            (data_dir() / "instance.url").write_text(url)
            window.load_url(url)
        except Exception as e:
            traceback.print_exc()
            window.load_html(error_page(f"{type(e).__name__}: {e}"))
            return
        if test_dir:
            from app import selftest
            selftest.window_test(window, engine, Path(test_dir), test_download)

    window.events.closed += engine.stop
    webview.start(boot, private_mode=False, storage_path=str(data_dir() / "webview"), gui="edgechromium" if WIN else None)
    engine.stop()
    return 0


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(prog=APP)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--report", help="self-test: write the JSON result here")
    ap.add_argument("--addons", action="store_true", help="self-test: also the downloadable AI drum / vocal models")
    ap.add_argument("--minutes", type=float, default=0.0, help="self-test: also time a track of this length")
    ap.add_argument("--windowtest", metavar="DIR")
    ap.add_argument("--download", action="store_true", help="window test: open the Save dialog of a stem")
    args, _unknown = ap.parse_known_args()
    if args.selftest:
        from app import selftest
        return selftest.run(Engine(), args.report, args.addons, args.minutes)
    try:
        return run_window(args.windowtest, args.download)
    except Exception as e:
        traceback.print_exc()
        native_alert(f"StemLab could not open its window.\n\n{type(e).__name__}: {str(e)[:300]}\n\nDetails: {log_path()}")
        return 1


if __name__ == "__main__":
    multiprocessing.freeze_support()          # a spawned worker does its task here and exits
    code = main()
    sys.stdout.flush()
    os._exit(code)                            # background threads and helper processes must not keep the app alive
