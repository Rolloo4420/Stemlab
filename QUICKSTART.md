# StemLab v1.2.2 — Quick start

Splits a song into as many stems as it has (Drums, Bass, Mid bass, Pad, Chords, Melody, Guitar, Piano, Vocals, SFX - stems that are not in your song are hidden), shows BPM, key (Camelot),
chords and the notes each stem plays on a piano, and exports WAV/MP3 + MIDI for Ableton.

## Mac (Ableton laptop)
**M1/M2/M3 Mac on macOS 11 (Big Sur)?** Skip this step: setup installs its own Python automatically (Miniforge), with a larger download (about 0.4 GB, 5-20 min). You do not need to install Python.

1. Install **Python 3.12** from https://www.python.org/downloads/macos/ ("macOS 64-bit universal2 installer"; it works on every Mac from macOS 11. Intel Macs must use 3.10–3.12; Apple Silicon on macOS 14+ can also use 3.13/3.14). Your other Python can stay installed. Then open Applications > Python 3.x and double-click `Install Certificates.command`.
2. Unzip **StemLab-v1.2.2-mac.zip**. Right-click `setup.command` > Open (first time only, Gatekeeper), wait for it to finish.
3. Never install "Command Line Developer Tools" for StemLab: if macOS offers them, press Stop. Setup needs no compiler; if it says a Python is missing it tells you which one to install.
4. Double-click `StemLab.command`. The app opens in your browser at http://127.0.0.1:8765. Keep the Terminal window open.

## Windows
1. Install Python 3.10–3.14 (3.12 recommended) from https://www.python.org/downloads/ (tick "Add python.exe to PATH").
2. Unzip **StemLab-v1.2.2-windows.zip**, double-click `setup.bat` once (several minutes), then `StemLab.bat`.
   Keep the black window open while you use it. (An existing install: just copy the new files over it.)

## Using it
- Drop songs in, choose Demucs (best) and press **Split & analyze**. You see the stage and **time left**; **Cancel** stops it cleanly.
- The **Original** row at the top is playable right after upload. **Listen to: Stems mix / Original** (key **A**) compares them.
- **Zoom** with + / − / Fit or Ctrl/⌘ + mouse wheel; Shift + wheel scrolls. Bar numbers are on the ruler.
- Mute / Solo / volume per stem, loop (drag on a waveform), speed, metronome click, **Sub monitor** for sub bass on laptop speakers.
- **Scale** (strip at the very top): which scale the song follows, e.g. *D# Lydian*, with its notes and a badge — **Confirmed** / **Likely** / **Not sure**. If not confirmed it lists the *deciding notes* (e.g. `G# → D# major · A → D# Lydian`) and the *safe notes* that fit every likely scale. **Pick scale** lets you choose; colours, scale piano and export names follow. Stay on these notes so new parts fit the track.
- **Key**: if the tile says "not sure", press **Pick key** and choose. **Nudge** moves the beat grid in 1 ms steps.
- **Notes** on each stem: the notes used, in/out of key, piano; **Enlarge** for the big keyboard. Stems that are not in the track are listed in one "Not in this track" line. **Split drums** opens kick / snare / hats as rows of their own; **Split vocals** makes Lead / Backing (AI karaoke model, ~913 MB first-time download, or an approximate centre / sides split).
- **Parts** on the Drums row: kick / snare / toms / hats / cymbals (AI model if installed, else frequency bands).
- **Drag the ⠿ handle** of a stem out of the browser into Finder / Explorer (dropping into Ableton may vary).
- **Export…**: WAV/MP3 + MIDI, transpose, "Start on first downbeat", MIDI quantize, **Export to folder** (Music/StemLab/<song>/) for Ableton.
  **Ableton project (.als)** is *Experimental — not yet tested in Live*; if it fails use the WAV + MIDI files.

## Good to know
- The first split downloads the AI model (needs internet once). "Best" and AI drum parts download one more model each (~0.4-0.9 GB).
- A 3.5 minute song took about 9 minutes on one laptop CPU with v1.1; v1.1.1 is roughly 20-30 % faster and each option shows an estimated time that learns your machine. Want it faster? Choose the **Quick** engine, keep *Drum parts* on "Frequency bands" and leave Quality on Standard. Drums, bass and the rest become playable as soon as separation is done, while key/chords/notes keep filling in.
- Key detection can confuse a minor key with its relative major; trust your ears, or pick the key yourself.
- Pad / Chords / Melody / Mid bass / SFX are split from the AI's "other" stem with signal processing, so they're approximate.
