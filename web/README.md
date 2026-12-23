# StemLab in the browser

A static site that does what the app does, on the visitor's own computer: nothing to install, nothing uploaded.

## Build and run
    pip install torch numpy scipy onnx     # only for the model export
    python web/build.py                    # -> web/dist/ (about 96 MB; downloads pinned files into web/.cache)
    node web/test/serve.js 8000            # http://127.0.0.1:8000/stemlab/
Any static server works (`python -m http.server -d web/dist`). It must be `localhost` or HTTPS: the page uses a service
worker to get several CPU cores.

## How it fits together
- `app/*.py` and `app/static/*` are used unchanged (a few wording replacements in `build.py`).
- `src/web.js` answers the page's `/api/...` calls.
- Separation: `src/sepworker.js` does the STFT / iSTFT in JavaScript and runs SCNet. `split_onnx.py` cuts the network at
  its 12 LSTM layers: onnxruntime-web runs the pieces, `kernel/lstm.c` (WebAssembly SIMD, relaxed SIMD where the browser
  has it, several threads) runs the LSTMs, which was about half of the time. The built `.wasm` files are committed;
  `sh kernel/build.sh` (clang, wasm-ld) rebuilds them after a change.
- `src/pyworker.js` + `py/webmain.py` run `app/server.py` in Pyodide. `py/stubs/` stands in for FastAPI and numba.
  While the network runs, Python already works out tempo / key / energy and splits the finished stretches into pads,
  chords, melody and so on (`app/separation.py`'s own blocks, so the result is the same).
- Large results (the split, the stem WAVs) go to the browser's private disk storage (`src/store.js`), or stay in memory
  where there is none (private windows).
- `export_onnx.py` converts the SCNet checkpoint (the fusion layers' doubled input is folded into their weights).
- `py/fastlib.py`: the librosa loops that numba would compile, as array code (`web/test/fastlib_check.py` compares).

## Test
    node web/test/synth.js 300 song.wav
    node web/test/e2e.js song.wav outdir        # needs playwright; --browser=firefox|webkit|msedge, --private, --no-sw
    node web/test/edge.js DIR_WITH_TEST_FILES

## Browsers
Needs WebAssembly SIMD (Firefox, Chrome, Safari 16.4 or newer). `.github/workflows/web.yml` runs the end-to-end test in
Chromium, Firefox and WebKit on Linux (with a silent sound card) and in Edge on Windows. Playwright's WebKit is not
the Safari of an older macOS: that one is untested.

## Speed
Two copies of the network work on different chunks (threads inside each where the service worker gives shared memory).
After the first chunks the page measures the pace; a song that would take over 3 minutes gets less overlap between the
remaining chunks (1.1 s to 0.25 s) and says how long it will take. `?limit=SECONDS` forces that for testing.

## Not in the browser version
High quality mode, AI drum and karaoke models, Basic Pitch notes, MP3 export, export to a folder / open folder, drag a
stem out of the window, a job history that survives a reload.
