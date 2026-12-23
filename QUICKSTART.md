# StemLab v1.5 — Quick start

Splits a song into 8 stems (Drums, Bass, Mid bass, Pad, Chords, Melody, Vocals, SFX - quiet ones are marked, never hidden), shows BPM, key (Camelot),
chords and the notes each stem plays on a piano, and exports WAV/FLAC/MP3 + MIDI for Ableton.

## Mac (Apple Silicon, macOS 11.3 or newer)
*The Mac app is not released yet. Until then use the v1.4 zip from the download page.*
1. Download **StemLab-Mac.dmg**, open it and drag **StemLab** onto **Applications**.
2. First time only: in Applications, right-click **StemLab** > **Open** > **Open**.
3. From then on, double-click StemLab. Closing its window quits it.

## Windows 10/11
1. Download and open **StemLab-Windows-Setup.exe**. On "Windows protected your PC": **More info** > **Run anyway**.
2. Double-click the **StemLab** desktop icon. Closing its window quits it.

Nothing else to install. If you used v1.4, you can delete its folder once you have copied anything you want from its `workspace` folder.

## Using it
- Drop songs in, keep AI + **Fast** and press **Split & analyze**. You see the stage and **time left**; **Cancel** stops it cleanly.
- The **Original** row at the top is playable right after upload. **Listen to: Stems mix / Original** (key **A**) compares them.
- **Zoom** with + / − / Fit or Ctrl/⌘ + mouse wheel; Shift + wheel scrolls. Bar numbers are on the ruler.
- Mute / Solo / volume per stem, loop (drag on a waveform), speed, metronome click, **Sub monitor** for sub bass on laptop speakers.
- **Scale** (strip at the very top): which scale the song follows, e.g. *D# Lydian*, with its notes and a badge — **Confirmed** / **Likely** / **Not sure**. If not confirmed it lists the *deciding notes* (e.g. `G# → D# major · A → D# Lydian`) and the *safe notes* that fit every likely scale. **Pick scale** lets you choose; colours, scale piano and export names follow. Stay on these notes so new parts fit the track.
- **Key**: if the tile says "not sure", press **Pick key** and choose. **Nudge** moves the beat grid in 1 ms steps.
- **Notes** on each stem: the notes used, in/out of key, piano; **Enlarge** for the big keyboard. A stem with very little in it shows a **quiet** badge. **Split drums** (runs only when you click) opens kick / snare / hats as rows of their own, with an optional slow AI drum model; **Split vocals** makes Lead / Backing (AI karaoke model, ~913 MB first-time download, or an approximate centre / sides split).
- **WAV** on a stem row saves that stem (a Save window opens); **Open in Finder / Explorer** shows all of them.
- **Export…**: WAV (same quality as your song) / FLAC / MP3 + MIDI, transpose, "Start on first downbeat", MIDI quantize, **Export to folder** (Music/StemLab/<song>/) for Ableton.
  **Ableton project (.als)** is *Experimental — not yet tested in Live*; if it fails use the WAV + MIDI files.

## Good to know
- The Fast AI model is included, so splitting works without internet. **High** and the optional AI drum / vocal models download the first time.
- **Fast** (default) aims to finish a 5-minute track within 3 minutes; tempo, key and scale appear after a few seconds and stems are playable before the notes are done. How long it really takes depends on your computer. **High** is several times slower.
- On 8 GB computers StemLab turns on a low-memory mode by itself. If a job still fails ("Ran out of memory"), close other apps and press **Retry**; the app itself keeps running.
- Key detection can confuse a minor key with its relative major; trust your ears, or pick the key yourself.
- Pad / Chords / Melody / Mid bass / SFX are split from the AI's "other" stem with signal processing, so they're approximate.
