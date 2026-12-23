# StemLab in the browser

A static site that does what the app does, on the visitor's own computer: nothing to install, nothing uploaded.

## Build and run
    pip install torch numpy onnx           # only for the model export
    python web/build.py                    # -> web/dist/ (about 92 MB; downloads pinned files into web/.cache)
    node web/test/serve.js 8000            # http://127.0.0.1:8000/stemlab/
Any static server works (`python -m http.server -d web/dist`). It must be `localhost` or HTTPS: the page uses a service
worker to get several CPU cores.

## How it fits together
- `app/*.py` and `app/static/*` are used unchanged (a few wording replacements in `build.py`).
- `src/web.js` answers the page's `/api/...` calls. `src/sepworker.js` runs SCNet (onnxruntime-web, STFT in JavaScript).
- `src/pyworker.js` + `py/webmain.py` run `app/server.py` in Pyodide. `py/stubs/` stands in for FastAPI and numba.
- `export_onnx.py` converts the SCNet checkpoint.

## Test
    node web/test/e2e.js song.wav outdir   # needs playwright with Chromium

## Not in the browser version
High quality mode, AI drum and karaoke models, Basic Pitch notes, MP3 export, export to a folder / open folder, drag a
stem out of the window, a job history that survives a reload.
