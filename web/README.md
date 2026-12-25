# StemLab in the browser

A static site that does what the app does, on the visitor's own computer: nothing to install, nothing uploaded.

## Build and run
    pip install torch numpy scipy onnx einops julius tqdm     # only for the model export
    pip install --no-deps demucs==4.1.0
    python web/build.py                    # -> web/dist/ (about 432 MB; downloads pinned files into web/.cache)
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
    # more of e2e.js: --like-source (a WAV, FLAC or MP3 upload) --quick --no-extras --notes=bp --high --ai-drums --heavy --no-storage
    python web/test/pitch_check.py              # the browser's transposing against app/pitch.py
    node web/test/edge.js DIR_WITH_TEST_FILES

## Browsers
Needs WebAssembly SIMD (Firefox, Chrome, Safari 16.4 or newer). `.github/workflows/web.yml` runs the end-to-end test in
Chromium, Firefox and WebKit on Linux (with a silent sound card) and in Edge on Windows. Playwright's WebKit is not
the Safari of an older macOS: that one is untested.

## Speed
Two copies of the network work on different chunks (threads inside each where the service worker gives shared memory).
After the first chunks the page measures the pace; a song that would take over 3 minutes gets less overlap between the
remaining chunks (1.1 s to 0.25 s) and says how long it will take. `?limit=SECONDS` forces that for testing.

## Saved songs, exports
- Finished songs are kept in the browser's private storage (`src/library.js`) and listed under Recent jobs. Default limit
  3 GB (`localStorage` `stemlab.web.limit`, in GB): the oldest go first and the page says so. Private windows cannot save.
  Browsers may clear this storage (clearing site data, a full disk), so it is not a backup.
- Exports are like the source: a WAV or AIFF upload comes back as WAV, FLAC as FLAC, both at the upload's own sample
  rate, depth and length (8-bit: 16-bit), a lossy upload as MP3 at no more than its average bitrate. Separation and
  playback are at 44.1 kHz (nothing above 22 kHz in a 96 kHz export); the rate is converted at export.
- WAV, FLAC and MP3 stay selectable (LAME, `src/mp3.js`). The page holds one stem in Python at a time and builds the ZIP from
  Blobs (`src/zip.js`). Transposing runs in `src/vocoder.js`.
- "Export to folder" shows where the browser has the File System Access API (Chrome, Edge).

## Optional models
None of these is downloaded unless chosen. Files over 90 MB are served in pieces, each checked by SHA-256, then cached.
- Better notes: Basic Pitch (ONNX, from `app/models/basic_pitch`), the desktop app's High-mode notes. It is part of the site.
- High quality: SCNet large, 168 MB, plus Basic Pitch. About 14 minutes and 3.4 GB of memory for a 5 minute song on 4
  cores (the page shows its own estimate first).
- AI drum split (only with `build.py --ai-drums`, not on the public site: its weights have no licence statement): DrumSep (a Hybrid Demucs), 168 MB, run in 10 s pieces. About 3 minutes for a 5 minute song on 4 cores.
  Playback pauses meanwhile; memory 2.6 GB right after analysis, up to 4 GB after many exports in one session.

## Licences
See `THIRD_PARTY_NOTICES.md`. LAME (LGPL) is a separate file (`vendor/lame`). No licence statement was found for the
DrumSep weights.

## Not in the browser version
The karaoke model (too large to serve), open folder, dragging a stem out of the window.
