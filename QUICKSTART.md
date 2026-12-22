# StemLab v1.4 — Quick start

Splits a song into 8 stems (Drums, Bass, Mid bass, Pad, Chords, Melody, Vocals, SFX - quiet ones are marked, never hidden), shows BPM, key (Camelot),
chords and the notes each stem plays on a piano, and exports WAV/FLAC/MP3 + MIDI for Ableton.

## Mac (Ableton laptop)
**M1/M2/M3 Mac on macOS 11 (Big Sur)?** Skip this step: setup installs its own Python automatically (Miniforge), with a larger download (about 0.4 GB, 5-20 min). You do not need to install Python.

1. Install **Python 3.12** from https://www.python.org/downloads/macos/ ("macOS 64-bit universal2 installer"; it works on every Mac from macOS 11. Intel Macs must use 3.10–3.12; Apple Silicon on macOS 14+ can also use 3.13/3.14). Your other Python can stay installed. Then open Applications > Python 3.x and double-click `Install Certificates.command`.
2. Unzip **StemLab-v1.4-mac.zip**. Right-click `setup.command` > Open (first time only, Gatekeeper), wait for it to finish.
3. Never install "Command Line Developer Tools" for StemLab: if macOS offers them, press Stop. Setup needs no compiler; if it says a Python is missing it tells you which one to install.
4. Double-click `StemLab.command`. The app opens in your browser at http://127.0.0.1:8765. Keep the Terminal window open.

## Windows
1. Install Python 3.10–3.14 (3.12 recommended) from https://www.python.org/downloads/ (tick "Add python.exe to PATH").
2. Unzip **StemLab-v1.4-windows.zip**, double-click `setup.bat` once (several minutes), then `StemLab.bat`.
   Keep the black window open while you use it. (Updating from v1.3, on Mac or Windows: close StemLab and replace the `app` folder. No setup needed.)

## Using it
- Drop songs in, keep AI + **Fast** and press **Split & analyze**. You see the stage and **time left**; **Cancel** stops it cleanly.
- The **Original** row at the top is playable right after upload. **Listen to: Stems mix / Original** (key **A**) compares them.
- **Zoom** with + / − / Fit or Ctrl/⌘ + mouse wheel; Shift + wheel scrolls. Bar numbers are on the ruler.
- Mute / Solo / volume per stem, loop (drag on a waveform), speed, metronome click, **Sub monitor** for sub bass on laptop speakers.
- **Scale** (strip at the very top): which scale the song follows, e.g. *D# Lydian*, with its notes and a badge — **Confirmed** / **Likely** / **Not sure**. If not confirmed it lists the *deciding notes* (e.g. `G# → D# major · A → D# Lydian`) and the *safe notes* that fit every likely scale. **Pick scale** lets you choose; colours, scale piano and export names follow. Stay on these notes so new parts fit the track.
- **Key**: if the tile says "not sure", press **Pick key** and choose. **Nudge** moves the beat grid in 1 ms steps.
- **Notes** on each stem: the notes used, in/out of key, piano; **Enlarge** for the big keyboard. A stem with very little in it shows a **quiet** badge. **Split drums** (runs only when you click) opens kick / snare / hats as rows of their own, with an optional slow AI drum model; **Split vocals** makes Lead / Backing (AI karaoke model, ~913 MB first-time download, or an approximate centre / sides split).
- **Drag the ⠿ handle** of a stem out of the browser into Finder / Explorer (dropping into Ableton may vary).
- **Export…**: WAV (same quality as your song) / FLAC / MP3 + MIDI, transpose, "Start on first downbeat", MIDI quantize, **Export to folder** (Music/StemLab/<song>/) for Ableton.
  **Ableton project (.als)** is *Experimental — not yet tested in Live*; if it fails use the WAV + MIDI files.

## Good to know
- The first split downloads the AI model (needs internet once).
- **Fast** (default) aims to finish a 5-minute track within 3 minutes; tempo, key and scale appear after a few seconds and stems are playable before the notes are done. How long it really takes depends on your computer. **High** is several times slower.
- On 8 GB computers StemLab turns on a low-memory mode by itself. If a job still fails ("Ran out of memory"), close other apps and press **Retry**; the app itself keeps running.
- Key detection can confuse a minor key with its relative major; trust your ears, or pick the key yourself.
- Pad / Chords / Melody / Mid bass / SFX are split from the AI's "other" stem with signal processing, so they're approximate.
