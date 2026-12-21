# StemLab

**Split any song into as many stems as it has and see exactly what it plays — free, on your own laptop, nothing uploaded.**

![StemLab](docs/screenshot.png)

StemLab splits a track into **as many stems as it has**: **Drums, Bass, Mid bass, Pad, Chords, Melody, Guitar, Piano, Vocals and SFX** (stems that are not in your track are hidden under "Not in this track"; Guitar and Piano come from the AI 6-stem model, so not with the Quick engine). **Split drums** shows kick / snare / hats (toms / cymbals with the AI drum model) as full rows under Drums; **Split vocals** makes Lead / Backing, detects the **BPM, key, scale and chords**, shows the **notes each stem plays on a piano**, writes **MIDI**, and exports **Ableton-ready** files. It runs entirely offline on your computer (the AI models download once).

## Download
Download **[StemLab-v1.2.2-windows.zip](https://github.com/Rolloo4420/Stemlab/raw/main/docs/downloads/StemLab-v1.2.2-windows.zip)** or **[StemLab-v1.2.2-mac.zip](https://github.com/Rolloo4420/Stemlab/raw/main/docs/downloads/StemLab-v1.2.2-mac.zip)**, or use the download page: https://rolloo4420.github.io/Stemlab/
Guide (PDF): **[docs/StemLab-Guide.pdf](docs/StemLab-Guide.pdf)**

## Requirements
- Windows 10/11 (x64) or macOS 11 or newer (Apple Silicon or Intel; Apple Silicon on macOS 12+ is best)
- **Python 3.10–3.14** from [python.org](https://www.python.org/downloads/) (Windows: tick "Add python.exe to PATH"; Mac: after installing, run "Install Certificates.command" from Applications > Python 3.x). **Python 3.12 works everywhere; on a Mac choose it unless you know better** (see the Mac table below).
- About **3 GB** of free disk space (Python packages + AI models) and an internet connection for the first install
- A song to try. A 3.5-minute track takes a few minutes on a normal laptop CPU; AI drum parts add roughly 10 minutes more. The app shows a time estimate that learns your machine.

## Quick start
**Windows:** unzip → double-click `setup.bat` (once, several minutes) → double-click `StemLab.bat`. Keep the black window open.

**Mac:** unzip → right-click `setup.command` → **Open** (once) → double-click `StemLab.command`. Keep the Terminal window open.

The app opens at <http://127.0.0.1:8765>. Drop in a song and press **Split & analyze**.

Run from source instead: `python3.13 -m venv .venv`, activate it, `pip install -r requirements.txt`, then `python -m uvicorn app.server:app --port 8765`.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the open-source components and model download sources.

---

## Details

### Fixes after real Windows testing
- AI drum parts (DrumSep) and the Best (RoFormer) vocal model need an `ffmpeg` command; StemLab now provides one automatically (a copy of the bundled binary in `bin/`, added to PATH at start-up).
- JSON files (report, job, stems, settings) are written atomically and read with retries, fixing random "Access is denied" errors on Windows.
- Time estimates are per stage (Demucs, pad/melody split, AI drum parts, vocals, analysis), calibrated on a laptop CPU, and refined from the speeds measured on your machine (`workspace/speed.json`) and while the job runs.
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
- **Export… > Export to folder** writes the chosen stems (24-bit WAV by default, MP3 optional) plus MIDI and the report into `~/Music/StemLab/<track name>/` with names like `01 Drums - My Track - 120bpm - Am.wav`, then opens that folder. (Override the location with the env var `STEMLAB_EXPORT_DIR`.)
- Every stem starts at sample 0 and is full length, so drop them on separate tracks at bar 1, set the project to the detected BPM and they line up.

## Use
Drop one or **several** audio files (wav, mp3, flac, ogg, m4a, aac, aif/aiff — anything soundfile can't read is decoded with the bundled ffmpeg from `imageio-ffmpeg`), choose an engine (and Quality for Demucs), press **Split & analyze**: one job per file, queued one after another.

Results appear progressively: as soon as separation finishes the stems can be played/downloaded; BPM, key, energy, chords and per-stem notes fill in while analysis continues.
- **Scale** (top strip): `app/scales.py` scores 12 scales (major, natural/harmonic/melodic minor, Dorian, Phrygian, Lydian, Mixolydian, Locrian, major/minor pentatonic, blues) on every tonic from the note *events* of the pitched stems (bass, mid bass, pad, chords, melody, guitar, piano, vocals; bass overtones discounted), plus tonic evidence from bass, chords and the key finder. Reports fit %, runner-ups, deciding notes, safe notes and a confidence label (Confirmed only when the notes that separate it from the runner-up are clearly played). Stored under `scale` in report.json; `POST /api/jobs/{id}/settings {"scale":"D# lydian"|"auto"}` overrides it. In/out-of-key colouring, the scale piano and export file names (`...-D#Lydian`) follow the effective scale.
- **Overview**: BPM (½×/2× chips), key + Camelot, **compatible keys** (Camelot neighbours ±1 and relative), **energy 1–10**, scale piano.
- **Chords**: beat-synchronous chroma (mix minus drums/vocals/SFX) matched against major / minor / 7 / m7 / maj7 / sus2 / sus4 templates, Viterbi-smoothed. Shows the progression ("Am – F – C – G"), a bar-aligned chord strip, the current chord big during playback, and a **chords MIDI** download.
- **Notes per stem** with chips and a mini piano: only used keys are coloured (stronger = used more); mini pianos show the used range padded to whole octaves (max 3, pitch-class view 2); **Enlarge** shows the full used range (or all 88 keys). Yellow keys = sounding at the playhead (also when paused).
- **Player**: mute/solo/volume per stem; **drag on any waveform or the chord strip** to set an A–B loop (snaps to bars of the beat grid; click = seek); **speed 50–150 %** (pitch follows); **metronome click** on the detected beat grid with its own volume. Space = play/pause.
- **Drums ▸ Parts**: kick / snare / hats (and, with the DrumSep model, toms / cymbals) as optional WAV downloads (with a solo preview).
- **Export…**: pick stems (and drum parts), WAV or MP3, include MIDI + report, **transpose ±12 semitones** (stems except drums via `librosa.effects.pitch_shift`, MIDI, chords and the report's key are shifted). API: `GET /api/jobs/{id}/export?stems=bass,melody&fmt=mp3&midi=1&report=1&transpose=3`.
- **Names** control (top right): sharps / flats / Camelot, applied across the UI. Light/dark theme button next to it (follows the system by default).
- UI: hero strip with the key figures (BPM, key + confidence, Camelot, Energy /10, current chord); sticky transport bar; each stem = header strip + full-width waveform + notes accordion. On phones/narrow windows the transport hides speed/click (use a wider window for those).
Keyboard: Space play/pause; in the enlarged piano Esc closes and ←/→ shift the octave window.
Jobs are stored in `workspace/` (override with env `STEMLAB_WORKSPACE`) and listed under Recent jobs with file name, date, BPM, key, Camelot, energy and status. `?job=<id>` opens a stored job.

## v1.2.2
- **Apple Silicon on macOS 11 (Big Sur)**: setup installs its own Python and libraries from conda-forge (Miniforge route; `environment-mac11.yml` + `requirements-conda-pip.txt`) inside the StemLab folder. No Python install, no admin password, no developer tools. The old Rosetta/Intel route is removed. `STEMLAB_USE_CONDA=1 ./setup.command` forces this route on any Apple Silicon Mac. `StemLab.command` runs `.cenv/bin/python`; macOS 11 has no GPU (MPS) support in PyTorch, so the CPU is used automatically.

## v1.2.1
- Mac setup never builds from source: it detects chip + macOS, picks the right installed Python, installs binary packages only, and supports macOS 11+ and Intel Macs (older pinned libraries). Windows setup is binary-only too.
- Python 3.14 is now supported (setup picks 3.13, 3.12, 3.14, 3.11, 3.10 in that order). An existing `.venv` made with an unsupported Python is recreated automatically.

## v1.2: as many stems as the track has
- **Dynamic stem list**: Drums, Bass, Mid bass, Pad, Chords, Melody, Guitar, Piano, Vocals, SFX - only what is in the track. Empty ones are hidden; numbering, exports, zip, `.als` and report follow.
- **Split drums / Hide parts**: kick, snare, hats (+ toms, cymbals with the AI drum model) as full rows (M / S / volume / WAV / drag). While shown they replace the Drums row in playback; M / S / volume on Drums act on all parts.
- **Split vocals**: Lead / Backing, on demand, with progress and Cancel, cached in `stems/vocals/`. Uses the `mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt` model (audio-separator, ~913 MB, downloaded from GitHub on first use) and falls back to an **approximate** centre / sides split (clearly labelled) when it is unavailable. Lead + Backing = Vocals. API: `POST/GET /api/jobs/{id}/split/vocals`, `POST .../split/vocals/cancel`.
- Jobs split with v1.1 (stem id `pads`) are not opened by v1.2: split them again.

## Workflow features (v1.1)
- **Original row + A/B**: the uploaded track gets its own row at the top, playable **right after upload** (before the stems exist). The *Listen to* switch (or the **A** key) flips between the stems mix (with your mute/solo/volume) and the untouched original.
- **Waveform zoom**: `+` / `−` / *Fit* buttons, **Ctrl/⌘ + mouse wheel** (or pinch) zooms around the pointer, **Shift + wheel** or the scroll bar pans. Every waveform, the bar-number ruler and the chord strip zoom together; the view follows the playhead during playback. Waveforms are drawn from the decoded audio, so they stay sharp at any zoom.
- **Waiting**: the progress bar shows the stage and an **estimated time left**: per-stage speeds (defaults calibrated on a laptop CPU: Demucs ≈1.3× the song length, pad/melody split ≈0.65×, AI drum parts ≈9×, RoFormer ≈4×) replaced by speeds measured on previous jobs on this computer (kept in `workspace/speed.json`), refined live from the real progress. **Cancel** stops a running job at its next chunk (cooperatively, nothing is killed), removes its partial stems and marks it *cancelled*; the queue carries on. Queued jobs can be cancelled too (also from Recent jobs).
- **Drag out**: each stem row has a ⠿ handle. Drag it to Finder / Explorer / the desktop (Chrome and Edge save the WAV where you drop it). Dropping straight onto an Ableton track may or may not work, depending on browser and OS. The dragged file is the full-length stem; use Export for the start-on-downbeat / transposed versions.
- **Ableton project (.als) — Experimental, not yet tested in Live.** *Export… > Ableton project (.als)* downloads a zip with `<track> Project/<track>.als` plus the WAVs: one audio track per selected stem at the detected tempo, one MIDI track per MIDI file, everything starting at bar 1. The `.als` (gzipped XML) is written from a small template of our own and checked for being well-formed and consistent, but it has **never been opened in Ableton Live** (none was available). If Live reports a problem, use the WAV + MIDI export instead. API: `GET /api/jobs/{id}/export-als`.

## Performance (v1.1.1)
Measured on a 4-core Linux box with a synthetic track (Quick engine, 60 s of audio: 31 s -> 13 s warm; 4-min track: stems playable after 42 s instead of 92 s; browser audio download 424 MB -> 33 MB).
- **Threads**: StemLab now uses the *physical* core count (`psutil`; override with env `STEMLAB_THREADS`) for torch and for its own filters. Using every logical (hyper-threaded) core made Demucs about 1.5x slower in a test. The heavy median filters of the HPSS / pad split run in parallel and give bit-identical results.
- **Demucs**: `torch.inference_mode()` plus *overlap 0.1* for Standard/Best (High keeps 0.25) - about 20 % less time for the same model (measured with the real htdemucs architecture on random weights; the real weights could not be downloaded here, so the absolute minutes on your PC are not verified). `shifts` stays 1 for Standard. Demucs' `segment` is left at the model's own value: the model pads every chunk back to 7.8 s, so a smaller segment is *slower* (measured 2x) and does not save memory.
- **GPU**: CUDA is used only when it has about 3 GB free (a 2 GB MX350 is not used - it would run out of memory - and the job says so in a warning); Apple Silicon uses MPS. Any GPU failure falls back to the CPU. Note: a plain `pip install torch` on Windows installs the CPU-only build; a CUDA build only helps on GPUs with 4 GB or more.
- **Not run unless chosen**: DrumSep (AI drum parts) and the RoFormer vocal model. The default *Drum parts* choice is now the instant band split; pick "AI model" to get toms / cymbals (adds roughly 10 min on a slow laptop).
- **There is no faster 4-stem Demucs**: `htdemucs` and `htdemucs_6s` have the same size and speed (measured), so a "Fast" option based on it would not save time. Use the **Quick** engine when speed matters most.
- **Analysis**: each stem is resampled once; transcription of all pitched stems runs in parallel with tempo / key / chords; one-time JIT start-up costs (numba, onnxruntime) are paid in the background when the server starts.
- **Browser**: stems are played from 192 kbps MP3 previews (made right after separation; WAV downloads/exports stay lossless), fetched and decoded 3 at a time, silent stems are not decoded at all, and the waveforms are drawn from the stored peaks until the audio is ready. JSON is gzip-compressed and the static files are cached for a year under versioned URLs (`?v=<hash>`).
- **Progressive**: the stems are playable as soon as separation (and the previews) finish; BPM, key, chords and notes fill in afterwards.
- **Time hints**: every Engine / Quality / Drum-parts option shows an estimated time for the files you picked (or per 3.5-minute song), from this computer's measured speed (`GET /api/estimate?duration=<s>`).

## Engines
- **Demucs** (`htdemucs_6s`): first run downloads the model (~55 MB) to the torch cache; needs internet once. CPU separation takes a few minutes per song. Any failure falls back to Quick and shows a warning in the UI. **Quality**: *Standard* = htdemucs_6s, shifts=1; *High* = htdemucs_6s with shifts=2, then `htdemucs_ft` (4-model bag, another download) replaces drums/bass/vocals (roughly 4× slower). If htdemucs_ft cannot be loaded, High keeps the 6s result and warns. (These Demucs paths could not be run end to end where this was developed — weights were not downloadable — only the fallback was tested.)
- **Quick (DSP only)**: fast, noticeably lower quality (HPSS for drums, centre-channel for vocals).

### AI add-ons (v1.1 step 3)
All optional and guarded: if a package or model cannot load, StemLab keeps the older method and shows a **warning** in the job.
- **Audio-to-MIDI: Spotify Basic Pitch** (Apache-2.0). Used for every pitched stem, then the same timing clean-up as before (onset snap, octave smoothing, quantize). The 230 KB ONNX model ships inside StemLab (`app/models/basic_pitch/`, with its LICENSE + NOTICE) and runs on `onnxruntime` — **no TensorFlow**. (The `basic-pitch` pip package would pull TensorFlow on Python 3.12, so it is not installed.) If `onnxruntime` or the model is missing, the CQT method is used. If Basic Pitch finds under 30 % of the notes the CQT method finds on a stem (typical for pure sine sub-bass), that stem uses CQT and a warning names it. `STEMLAB_TRANSCRIBER=cqt` forces the old method; each stem's report says which one made its MIDI.
- **Drum parts: DrumSep** (`MDX23C-DrumSep-aufr33-jarredou.ckpt`, ~438 MB) via the `audio-separator` package (MIT). Splits the drums stem into kick / snare / toms / hats / cymbals (ride + crash); `Drum parts` selector next to Quality (default: AI model, band split if it cannot load; Quick engine always uses the band split). About 3× the audio length on a CPU.
- **Best (RoFormer) quality**: Standard + vocals from a Mel-Band RoFormer (`vocals_mel_band_roformer.ckpt`, Kimberley Jensen, ~913 MB), also via `audio-separator`; drums/bass/other still come from htdemucs_6s, and the other-instrument stems are derived from mix − drums − bass − RoFormer vocals. Adds about 3× the audio length on a CPU (≈ 10 min for a 3½-minute track on a 4-core PC; faster with a GPU).
- **Where things download from** (internet needed once per model): both model files and their configs come from **GitHub releases only** — `github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/` (the package's own mirror), falling back to `github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/`. Config data comes from `raw.githubusercontent.com/TRvlvr/application_data`. Nothing is fetched from Hugging Face by these add-ons (Demucs weights still come from `dl.fbaipublicfiles.com`). Files are stored in `StemLab/models/` (override: env `STEMLAB_MODELS_DIR`) and are checked with SHA-256 by audio-separator.
- **Install**: `requirements.txt` adds `onnxruntime`; `requirements-extras.txt` is installed by setup with `pip install --no-deps -r requirements-extras.txt` (audio-separator's own dependency list pulls `onnx-weekly`, `diffq` — which needs a compiler on macOS — and other packages StemLab never uses; the pure-Python ones it needs are listed explicitly). If that step fails, everything else still works.

## How the stems are derived
Demucs gives drums, bass, other, vocals, guitar, piano. Then (STFT soft masks, stereo kept):
- Drums = Demucs drums. Vocals = Demucs vocals.
- Bass = the complete Demucs bassline (sub and its upper harmonics) + harmonic content below 80 Hz. Quick engine: all harmonic content below ~200 Hz.
- Mid bass = harmonic 80–320 Hz of the "music" (other+guitar+piano) only; in Quick, the harmonic 200–320 Hz band.
- Stems flagged **Sub-heavy** (>80% of energy below 120 Hz) are hard to hear on laptop speakers; use headphones or the **Sub monitor** switch in the transport (playback only, never changes exports).
- SFX = percussive part (HPSS) of the music: risers, impacts, noise.
- Guitar and Piano are taken straight from htdemucs_6s (no longer merged into the music); Pad / Chords / Melody / Mid bass / SFX are derived from "other" only.
- Pad = sustained part (long time-median) of harmonic music above 320 Hz. Chords = the non-sustained part where several notes sound at once (a pitch-class count - stabs, plucked / strummed chords; tonal short hits that HPSS calls percussive are rescued from SFX). Melody = the single-line rest. Approximate: Pad + Chords + Melody + SFX still add up to the music.
- Stems that are empty in a track are hidden (a "Not in this track" line); numbers and export names follow the stems that are there. The chord-progression MIDI is now `chord_progression.mid` (`chords.mid` is the Chords stem).
Cutoffs/kernel sizes are constants at the top of `app/separation.py`.

## Licence note
The UI motion is adapted from the transitions.dev recipes (using them inside an app is allowed); the transitions.dev collection itself is not redistributed here.

## Limitations
- Pad/chords/melody/mid-bass/SFX are DSP splits on top of the AI model: approximate, with some bleed.
- Note detection is approximate (harmonics can add spurious notes, SFX are mostly noise). Key detection can pick the relative major/minor; both are shown.
- Browser playback decodes all stems in memory (long tracks use a lot of RAM).
- Drums have no MIDI. Kick tuning is read from the kick's tonal tail (verified on synthetic F1/G1/A1 kicks); the Quick engine's drums stem has no tail, so it reports "not measurable".
- Chord detection is approximate (templates on chroma): inversions, extended/altered chords and dense mixes can be misread; chord-change phase relies on the beat grid.
- Exports with transpose or MP3 take a while on long tracks (pitch-shifting is done server-side).
