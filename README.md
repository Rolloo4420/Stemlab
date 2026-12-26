# StemLab

**Split any song into 8 stems and see exactly what it plays — free, on your own laptop, nothing uploaded.**

![StemLab](docs/screenshot.png)

StemLab splits every track into the same **8 stems**: **Drums, Bass, Mid bass, Pad, Chords, Melody, Vocals and SFX** (quiet ones are marked, never hidden). It detects the **BPM, key, scale and chords**, shows the **notes each stem plays on a piano**, writes **MIDI**, and exports **Ableton-ready** files. **Split drums** and **Split vocals** run only when clicked. It runs offline on your computer (the AI models download once).

Fast mode aims to finish the whole job in **3 minutes or less** for a 5-minute track. That target has not yet been measured on an Apple M1.

## Download (version 1.5, a normal app)
* **[StemLab for Windows](https://github.com/Rolloo4420/Stemlab/releases/latest/download/StemLab-Windows-Setup.exe)** (Windows 10/11, 64-bit)
* **[StemLab for Mac](https://github.com/Rolloo4420/Stemlab/releases/latest/download/StemLab-Mac.dmg)** (Apple Silicon, macOS 11.3 or newer) (not released yet: until then use the v1.4 zip below)

Download, install, double-click the icon. StemLab opens in its own window: no Python, Terminal or browser needed, and the Fast AI model is included. Guide (PDF): **[docs/StemLab-Guide.pdf](docs/StemLab-Guide.pdf)**

**First time only** (the app is not code-signed, which costs money):
* Windows: "Windows protected your PC" → **More info** → **Run anyway**.
* Mac: open the disk image, drag StemLab to Applications, then **right-click StemLab → Open → Open**.

Saved jobs and models are in `%LOCALAPPDATA%\StemLab` (Windows) or `~/Library/Application Support/StemLab` (Mac); exports go to `Music/StemLab`.

## Run from source (browser version)
Intel Macs and developers: use the v1.4 zips ([Windows](docs/downloads/StemLab-v1.4-windows.zip), [Mac](docs/downloads/StemLab-v1.4-mac.zip)) with their `setup` files, or `pip install -r requirements.txt` then `python -m uvicorn app.server:app --port 8765` and open <http://127.0.0.1:8765>. The sections below about installing with Python apply to this route only.

## Building the desktop app
`.github/workflows/desktop.yml` builds both installers, installs them and tests the installed app on every push to `desktop-app`; a tag `v*` publishes them as a release. The pieces are in `desktop.py`, `app/selftest.py` and `packaging/`.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the open-source components and model download sources.

---

## Details

### Fixes after real Windows testing
- AI drum parts (DrumSep) and the Best (RoFormer) vocal model need an `ffmpeg` command; StemLab now provides one automatically (a copy of the bundled binary in `bin/`, added to PATH at start-up).
- JSON files (report, job, stems, settings) are written atomically and read with retries, fixing random "Access is denied" errors on Windows.
- Time estimates are per stage (separation, pad/melody split, AI drum parts, vocals, analysis), calibrated on a laptop CPU, and refined from the speeds measured on your machine (`workspace/speed.json`) and while the job runs.
- Chord-strip bar numbers thin out so they stay readable; the WAV button in drum-part rows no longer wraps.


## Install — macOS (Apple Silicon or Intel)
**M1/M2/M3 Mac on macOS 11 Big Sur:** skip step 1. Setup installs its own Python automatically (Miniforge), with a larger download; you don't need to install Python yourself.

1. Install **Python 3.12** from https://www.python.org/downloads/macos/ (the "macOS 64-bit universal2 installer"; see the table below for other versions). Then open Applications > Python 3.x and double-click **Install Certificates.command** (lets Python download the AI models).
2. Unzip `StemLab-mac.zip`. **First run only:** right-click `setup.command` > **Open** > Open (Gatekeeper warns about files from the internet). If macOS still blocks it: System Settings > Privacy & Security > "Open Anyway", or run `xattr -dr com.apple.quarantine <the StemLab folder>` in Terminal.
3. `setup.command` creates `.venv` and installs the packages (several minutes). Then double-click `StemLab.command` (right-click > Open the first time) — it starts the server and opens http://127.0.0.1:8765 in your browser. Close the Terminal window to stop.
4. `setup.command` looks at your Mac, picks a suitable Python that is already installed, and installs **ready-made packages only** (`pip --only-binary=:all:`). It never compiles anything, so it never needs Apple's Command Line Developer Tools. **Never install the Command Line Developer Tools for StemLab; if macOS shows that popup, press Stop.** If no suitable Python is installed it tells you exactly which one to download. Two Pythons can be installed side by side.
5. Separation uses the Apple Silicon GPU (MPS) when available and automatically falls back to the CPU if MPS fails; the header shows which device is used. (MPS support could not be tested where this was developed.)

### Which Python for which Mac
| Mac | Python that works | Libraries installed |
|---|---|---|
| Apple Silicon, macOS 14+ | 3.10–3.14 (3.13 or 3.12 best) | current (torch 2.16, numpy 2.5, scipy 1.18) |
| Apple Silicon, macOS 13 | 3.10–3.13 | current (torch 2.11) |
| Apple Silicon, macOS 12 | 3.10–3.12 | current (torch 2.11) |
| Apple Silicon, macOS 11 (Big Sur) | **none needed**: setup installs its own Python (Miniforge, into the StemLab folder; larger download, about 0.4 GB, 5–20 min) | conda-forge set in `environment-mac11.yml`: torch 2.5.1 (CPU), numpy 2.1, scipy 1.18, demucs 4.1.0 |
| Intel Mac, macOS 11+ | 3.10–3.12 (3.12 best); **3.13/3.14 do not work** | pinned older set in `constraints-mac-intel.txt`: torch 2.2.2, numpy 1.26, demucs 4.0.1 (PyTorch has no newer Intel-Mac builds) |

If an install ever fails, setup prints what is missing and which Python to install; it does not need the developer tools.

## Install — Windows x64
1. Install Python 3.10–3.14 (3.12 or 3.13 recommended) from https://www.python.org/downloads/ (tick "Add python.exe to PATH").
2. Double-click `setup.bat` (creates `.venv`, installs torch/demucs/etc.; several minutes).
3. Double-click `StemLab.bat` — opens http://127.0.0.1:8765.

## Using the stems in Ableton
- **Open in Finder / Explorer** (transport bar) opens the job's stems folder so you can drag the WAVs into Ableton.
- **Export… > Export to folder** writes the chosen stems (WAV in your song's quality by default, FLAC or MP3 optional) plus MIDI and the report into `~/Music/StemLab/<track name>/` with names like `01 Drums - My Track - 120bpm - Am.wav`, then opens that folder. (Override the location with the env var `STEMLAB_EXPORT_DIR`.)
- Every stem starts at sample 0 and is full length, so drop them on separate tracks at bar 1, set the project to the detected BPM and they line up.

## Use
Drop one or **several** audio files (wav, mp3, flac, ogg, m4a, aac, aif/aiff — anything soundfile can't read is decoded with the bundled ffmpeg from `imageio-ffmpeg`), choose an engine (and Speed for the AI engine), press **Split & analyze**: one job per file, queued one after another.

Results appear progressively: as soon as separation finishes the stems can be played/downloaded; BPM, key, energy, chords and per-stem notes fill in while analysis continues.
- **Scale** (top strip): `app/scales.py` scores 12 scales (major, natural/harmonic/melodic minor, Dorian, Phrygian, Lydian, Mixolydian, Locrian, major/minor pentatonic, blues) on every tonic from the note *events* of the pitched stems (bass, mid bass, pad, chords, melody, guitar, piano, vocals; bass overtones discounted), plus tonic evidence from bass, chords and the key finder. Reports fit %, runner-ups, deciding notes, safe notes and a confidence label (Confirmed only when the notes that separate it from the runner-up are clearly played). Stored under `scale` in report.json; `POST /api/jobs/{id}/settings {"scale":"D# lydian"|"auto"}` overrides it. In/out-of-key colouring, the scale piano and export file names (`...-D#Lydian`) follow the effective scale.
- **Key detection**: from the harmonic part of the original mix (so the first reading and the final one are the same): a tuning-corrected, whitened chroma is matched against major / minor templates learned from labelled tracks. On tracks not used for training it names the exact key about 59 % of the time on EDM and 63 % on GTZAN (details in `research/key/`). The percentage is the model's probability for that key, "not sure" marks close calls, and the key menu lists the next most likely keys. A tuning offset of 10 cents or more is shown under the key.
- **Overview**: BPM (½×/2× chips), key + Camelot, **compatible keys** (Camelot neighbours ±1 and relative), **energy 1–10**, scale piano.
- **Chords**: beat-synchronous chroma (mix minus drums/vocals/SFX) matched against major / minor / 7 / m7 / maj7 / sus2 / sus4 templates, Viterbi-smoothed. Shows the progression ("Am – F – C – G"), a bar-aligned chord strip, the current chord big during playback, and a **chords MIDI** download.
- **Notes per stem** with chips and a mini piano: only used keys are coloured (stronger = used more); mini pianos show the used range padded to whole octaves (max 3, pitch-class view 2); **Enlarge** shows the full used range (or all 88 keys). Yellow keys = sounding at the playhead (also when paused).
- **Player**: mute/solo/volume per stem; **drag on any waveform or the chord strip** to set an A–B loop (snaps to bars of the beat grid; click = seek); **speed 50–150 %** (pitch follows); **metronome click** on the detected beat grid with its own volume. Space = play/pause.
- **Split drums**: kick / snare / hats (and, with the DrumSep model, toms / cymbals) as rows of their own, made when you click.
- **Export…**: pick stems (and drum parts), WAV, FLAC or MP3, include MIDI + report, **transpose ±12 semitones** (stems except drums via `librosa.effects.pitch_shift`, MIDI, chords and the report's key are shifted). API: `GET /api/jobs/{id}/export?stems=bass,melody&fmt=mp3&midi=1&report=1&transpose=3`.
- **Names** control (top right): sharps / flats / Camelot, applied across the UI. Light/dark theme button next to it (follows the system by default).
- UI: hero strip with the key figures (BPM, key + confidence, Camelot, Energy /10, current chord); sticky transport bar; each stem = header strip + full-width waveform + notes accordion. On phones/narrow windows the transport hides speed/click (use a wider window for those).
Keyboard: Space play/pause; in the enlarged piano Esc closes and ←/→ shift the octave window.
Jobs are stored in `workspace/` (override with env `STEMLAB_WORKSPACE`) and listed under Recent jobs with file name, date, BPM, key, Camelot, energy and status. `?job=<id>` opens a stored job.

## v1.4: files that match your song, cleaner drums, faster
- **Stems are never deeper or wider than your song.** 16-bit, 8-bit and lossy uploads (mp3, m4a, ogg) give 16-bit WAV stems (TPDF dither); 24-bit, 32-bit and float give 24-bit; a mono song gives mono stems. A 16-bit 44.1 kHz stereo song gives stems of the same size as the song. An mp3 or m4a upload is compressed, so its WAV stems are necessarily bigger than it.
- **Export** as WAV (same quality as your song, the default), FLAC (same sound, smaller) or MP3 256 kbps. The dialog shows the size.
- **New separation model:** Fast = **SCNet** (small), High = **SCNet large**; `htdemucs` if SCNet cannot be loaded. Published Multisong SDR (ZFTurbo model zoo): htdemucs 9.16 average / 10.88 drums, SCNet small 8.87 / 10.79, SCNet large 9.28 / 11.23. So Fast is about as good as before and faster; High is the better-sounding one.
- **Playback is the stem files themselves**: no MP3 preview step.
- **Kick + snare + hats add up to the Drums stem**: nothing is gated or removed, and no part gets its own gain.
- Updating from v1.3: replace the `app` folder. Python packages and launchers are unchanged.

## v1.3: 8 stems, faster, no crashes on 8 GB
- **Fixed 8 stems.** Guitar and piano are part of the pool that Pad / Chords / Melody are derived from. Jobs made with v1.2 still open and export.
- **Fast** (default) with fast (CQT) notes; **High** with Basic Pitch notes, several times slower (v1.4 changed the models, see above).
- Tempo, key, energy and a first scale come from the original mix while separation runs. Stems are playable before the notes finish; (v1.4 removed the MP3 previews.)
- **3-minute budget:** if note detection would not fit, the remaining stems use the fast method and the job says so. Separation itself cannot be shortened: on a slow computer a long track can take longer.
- **Crash-proofing:** every job and split runs in its own process. An out-of-memory kill or native crash fails that job with a message and a **Retry** button; the server keeps running.
- **Low-memory mode** (8 GB RAM or less; `STEMLAB_LOW_MEM=1/0` overrides): at most 4 threads, 2 note workers, 3 separation workers, 2 DSP blocks at once. The pad / chord DSP runs in short blocks on every machine. Each job logs time and peak memory per stage in its `speed.json`.
- **Split drums** is now on demand (band split; "Use the AI drum model" for DrumSep).
- Apple Silicon GPU (MPS) is used on macOS 12.3+; macOS 11 uses the CPU.

## v1.2.2
- **Apple Silicon on macOS 11 (Big Sur)**: setup installs its own Python and libraries from conda-forge (Miniforge route; `environment-mac11.yml` + `requirements-conda-pip.txt`) inside the StemLab folder. No Python install, no admin password, no developer tools. The old Rosetta/Intel route is removed. `STEMLAB_USE_CONDA=1 ./setup.command` forces this route on any Apple Silicon Mac. `StemLab.command` runs `.cenv/bin/python`; macOS 11 has no GPU (MPS) support in PyTorch, so the CPU is used automatically.

## v1.2.1
- Mac setup never builds from source: it detects chip + macOS, picks the right installed Python, installs binary packages only, and supports macOS 11+ and Intel Macs (older pinned libraries). Windows setup is binary-only too.
- Python 3.14 is now supported (setup picks 3.13, 3.12, 3.14, 3.11, 3.10 in that order). An existing `.venv` made with an unsupported Python is recreated automatically.

## Workflow features (v1.1)
- **Original row + A/B**: the uploaded track gets its own row at the top, playable **right after upload** (before the stems exist). The *Listen to* switch (or the **A** key) flips between the stems mix (with your mute/solo/volume) and the untouched original.
- **Waveform zoom**: `+` / `−` / *Fit* buttons, **Ctrl/⌘ + mouse wheel** (or pinch) zooms around the pointer, **Shift + wheel** or the scroll bar pans. Every waveform, the bar-number ruler and the chord strip zoom together; the view follows the playhead during playback. Waveforms are drawn from the decoded audio, so they stay sharp at any zoom.
- **Waiting**: the progress bar shows the stage and an **estimated time left**: per-stage speeds (first guesses) replaced by speeds measured on previous jobs on this computer (kept in `workspace/speed.json`), refined live from the real progress. **Cancel** stops a running job at its next chunk (cooperatively, nothing is killed), removes its partial stems and marks it *cancelled*; the queue carries on. Queued jobs can be cancelled too (also from Recent jobs).
- **Drag out**: each stem row has a ⠿ handle. Drag it to Finder / Explorer / the desktop (Chrome and Edge save the WAV where you drop it). Dropping straight onto an Ableton track may or may not work, depending on browser and OS. The dragged file is the full-length stem; use Export for the start-on-downbeat / transposed versions.
- **Ableton project (.als) — Experimental, not yet tested in Live.** *Export… > Ableton project (.als)* downloads a zip with `<track> Project/<track>.als` plus the WAVs: one audio track per selected stem at the detected tempo, one MIDI track per MIDI file, everything starting at bar 1. The `.als` (gzipped XML) is written from a small template of our own and checked for being well-formed and consistent, but it has **never been opened in Ableton Live** (none was available). If Live reports a problem, use the WAV + MIDI export instead. API: `GET /api/jobs/{id}/export-als`.

## Engines
- **AI**: the first run downloads the SCNet model (Fast 42 MB, High 169 MB) from the GitHub releases of `ZFTurbo/Music-Source-Separation-Training` into `models/`, checked against a pinned SHA-256. If it cannot be loaded, `htdemucs` is used; if that fails too, Quick; each step shows a warning. On the CPU several 11 s chunks are processed at once (one at a time for High). The SCNet GPU path (CUDA / Apple MPS) has not been tested on real hardware.
- **Quick (DSP only)**: fast, noticeably lower quality (HPSS for drums, centre-channel for vocals).

### AI add-ons (v1.1 step 3)
All optional and guarded: if a package or model cannot load, StemLab keeps the older method and shows a **warning** in the job.
- **Audio-to-MIDI: Spotify Basic Pitch** (Apache-2.0). Used for every pitched stem, then the same timing clean-up as before (onset snap, octave smoothing, quantize). The 230 KB ONNX model ships inside StemLab (`app/models/basic_pitch/`, with its LICENSE + NOTICE) and runs on `onnxruntime` — **no TensorFlow**. (The `basic-pitch` pip package would pull TensorFlow on Python 3.12, so it is not installed.) If `onnxruntime` or the model is missing, the CQT method is used. If Basic Pitch finds under 30 % of the notes the CQT method finds on a stem (typical for pure sine sub-bass), that stem uses CQT and a warning names it. `STEMLAB_TRANSCRIBER=cqt` forces the old method; each stem's report says which one made its MIDI.
- **Drum parts: DrumSep** (~438 MB, via `audio-separator`): only through *Split drums > Use the AI drum model*. Many times slower than the band split.
- **Where things download from** (internet needed once per model): both model files and their configs come from **GitHub releases only** — `github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/` (the package's own mirror), falling back to `github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/`. Config data comes from `raw.githubusercontent.com/TRvlvr/application_data`. Nothing is fetched from Hugging Face by these add-ons (the htdemucs fallback weights come from `dl.fbaipublicfiles.com`). Files are stored in `StemLab/models/` (override: env `STEMLAB_MODELS_DIR`) and are checked with SHA-256 by audio-separator.
- **Install**: `requirements.txt` adds `onnxruntime`; `requirements-extras.txt` is installed by setup with `pip install --no-deps -r requirements-extras.txt` (audio-separator's own dependency list pulls `onnx-weekly`, `diffq` — which needs a compiler on macOS — and other packages StemLab never uses; the pure-Python ones it needs are listed explicitly). If that step fails, everything else still works.

## How the stems are derived
The AI model gives drums, bass, other, vocals. Then (STFT soft masks, stereo kept):
- Drums = the model's drums. Vocals = the model's vocals. No EQ, compression or limiting is applied.
- Bass = the complete model bassline (sub and its upper harmonics) + harmonic content below 80 Hz. Quick engine: all harmonic content below ~200 Hz.
- Mid bass = harmonic 80–320 Hz of "other" only; in Quick, the harmonic 200–320 Hz band.
- Stems flagged **Sub-heavy** (>80% of energy below 120 Hz) are hard to hear on laptop speakers; use headphones or the **Sub monitor** switch in the transport (playback only, never changes exports).
- SFX = percussive part (HPSS) of the music: risers, impacts, noise.
- Pad / Chords / Melody / Mid bass / SFX are all derived from "other".
- Pad = sustained part (long time-median) of harmonic music above 320 Hz. Chords = the non-sustained part where several notes sound at once (a pitch-class count - stabs, plucked / strummed chords; tonal short hits that HPSS calls percussive are rescued from SFX). Melody = the single-line rest. Approximate: Pad + Chords + Melody + SFX still add up to the music.
- All 8 stems are always listed; a nearly silent one gets a "quiet" badge and no notes. The chord-progression MIDI is now `chord_progression.mid` (`chords.mid` is the Chords stem).
Cutoffs/kernel sizes are constants at the top of `app/separation.py`.

## Licence note
The UI motion is adapted from the transitions.dev recipes (using them inside an app is allowed); the transitions.dev collection itself is not redistributed here.

## Limitations
- Pad/chords/melody/mid-bass/SFX are DSP splits on top of the AI model: approximate, with some bleed.
- Note detection is approximate (harmonics can add spurious notes, SFX are mostly noise). Key detection is wrong for a good share of tracks (often the relative or a fifth away): check the menu's other likely keys.
- Browser playback decodes all stems in memory (about 900 MB for a 5-minute stereo song).
- Drums have no MIDI. Kick tuning is read from the kick's tonal tail (verified on synthetic F1/G1/A1 kicks); the Quick engine's drums stem has no tail, so it reports "not measurable".
- Chord detection is approximate (templates on chroma): inversions, extended/altered chords and dense mixes can be misread; chord-change phase relies on the beat grid.
- Exports with transpose or MP3 take a while on long tracks (pitch-shifting is done server-side).
