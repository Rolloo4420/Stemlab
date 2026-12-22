"""Writes docs/StemLab-Guide.pdf (needs reportlab). Run after changing the text."""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, ListFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
ss = getSampleStyleSheet()
H1, H2, H3, P = ss["Title"], ss["Heading2"], ss["Heading3"], ss["BodyText"]
P.fontSize, P.leading = 10.5, 15
story = []


def h(text, style=H2):
    story.append(Paragraph(text, style))


def p(text):
    story.append(Paragraph(text, P))
    story.append(Spacer(1, 5))


def steps(*items):
    story.append(ListFlowable([Paragraph(t, P) for t in items], bulletType="1"))
    story.append(Spacer(1, 6))


def bullets(*items):
    story.append(ListFlowable([Paragraph(t, P) for t in items], bulletType="bullet", start="•"))
    story.append(Spacer(1, 6))


def table(rows, widths=(38 * mm, 132 * mm)):
    t = Table([[Paragraph(c, P) for c in r] for r in rows], colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef8")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(t)
    story.append(Spacer(1, 8))


h("StemLab: Install &amp; User Guide", H1)
p("Version 1.5 for Mac and Windows. Split any song into 8 stems: Drums, Bass, Mid bass, Pad, Chords, Melody, Vocals and SFX. "
  "See the BPM, key, chords and the notes each stem plays, and export WAV/FLAC/MP3 and MIDI files for Ableton. Free; your music never leaves your computer.")
shot = ROOT / "docs" / "screenshot.png"
if shot.exists():
    story.append(Image(str(shot), width=170 * mm, height=170 * mm * 900 / 1280))
h("1. What you need")
table([["Computer", "A Mac with Apple Silicon (M1 or newer) on macOS 11.3 or newer, or a Windows 10/11 laptop (64-bit). Intel Macs: use the v1.4 zip on the download page."],
       ["Internet", "For the download. Fast mode then works offline. High mode and the optional AI drum and vocal models download the first time you use them."],
       ["Free space", "About 2 GB (the optional AI models add about 1.6 GB)."]], (30 * mm, 140 * mm))
h("2. Install on a Mac")
steps("Download <b>StemLab-Mac.dmg</b> from the download page.", "Open it and drag <b>StemLab</b> onto <b>Applications</b>.",
      "In Applications, <b>right-click</b> StemLab, choose <b>Open</b>, then <b>Open</b> again (first time only).")
p("StemLab is not notarised by Apple (that costs money), so a normal double-click the first time says the developer cannot be verified. "
  "If there is no Open button: System Preferences &gt; Security &amp; Privacy &gt; <b>Open Anyway</b>.")
h("3. Install on Windows")
steps("Download <b>StemLab-Windows-Setup.exe</b> (if the browser asks, choose Keep).",
      "Open it. On <b>Windows protected your PC</b> click <b>More info</b>, then <b>Run anyway</b>. Click through the installer; no administrator password is needed.",
      "Double-click the <b>StemLab</b> icon on the desktop.")
p("If Windows 11 has Smart App Control switched on, it can block unsigned apps with no Run anyway button.")
h("4. Split your first song")
steps("Drag one or more songs into the <b>Drop audio files here</b> box, or click <b>browse</b> (WAV, MP3, FLAC, M4A and more).",
      "Keep Engine <b>AI</b> and Speed <b>Fast</b>. High sounds a little better and is several times slower.",
      "Click <b>Split &amp; analyze</b>. The app shows the stage and the time left; <b>Cancel</b> stops it.")
p("Closing the window quits StemLab, also in the middle of a song. The song stays under Recent jobs, where you can run it again.")
h("5. The results")
table([["Card", "What it tells you"], ["Tempo", "Beats per minute. If it looks half or double, click ½× or 2×. Nudge moves the beat grid."],
       ["Scale", "The scale the song follows, its notes, and how sure StemLab is. Pick scale lets you choose."],
       ["Key and Camelot", "The key, its Camelot code and compatible keys. If it says not sure, press Pick key."],
       ["Energy", "1 to 10."], ["Chords", "The chord now, the next one, and the whole progression."]])
table([["Stem", "What is in it"], ["Drums", "The drum kit. Split drums gives kick, snare and hats; the AI drum model adds toms and cymbals (slow)."],
       ["Bass", "The bassline, deep sub and upper tones."], ["Mid bass", "Low-mid sounds of the other instruments."],
       ["Pad", "Long, sustained sounds."], ["Chords", "Short or rhythmic chord hits."], ["Melody", "Single-note tunes and leads."],
       ["Vocals", "Voice. Split vocals gives Lead and Backing (about 913 MB model the first time, or an approximate split)."],
       ["SFX", "Risers, impacts, noise."]])
p("Pad, Chords, Melody, Mid bass and SFX are cut from the AI's \"other\" sound with signal processing, so they are approximate. "
  "<b>Notes</b> on a stem shows the notes it plays on a piano.")
h("6. The player")
table([["Control", "What it does"], ["Play / Space", "Start and stop."], ["M / S", "Mute or solo a stem."], ["Loop", "Drag across a waveform."],
       ["Speed", "50 to 150 percent (pitch follows)."], ["Click", "Metronome on the detected beat."], ["Sub monitor", "Hear sub bass on small speakers (playback only)."],
       ["A", "Switch between your stems mix and the original."]])
h("7. Save and export")
bullets("<b>WAV</b> on a stem row saves that one stem: a Save window opens.",
        "<b>Open in Finder / Explorer</b> shows the stem files, ready to drag into Ableton.",
        "<b>Export</b> &gt; <b>Export to folder</b> saves the chosen stems and MIDI into Music/StemLab/&lt;song&gt;/. You can transpose, start on the first downbeat and quantize MIDI.",
        "<b>Ableton project (.als)</b> is experimental and has not been opened in Live yet.")
p("Set Ableton's tempo to the BPM StemLab shows and put each stem on its own track at bar 1.")
h("8. If something goes wrong")
table([["Problem", "What to do"], ["Ran out of memory", "Close other apps and press Retry."], ["Splitting is slow", "Normal on a laptop. Use Fast and close other apps."],
       ["StemLab could not start", "Close it and open it again. If it repeats, send the log file the message names."],
       ["Where is my data?", "Windows: %LOCALAPPDATA%\\StemLab. Mac: ~/Library/Application Support/StemLab. Deleting a job in Recent jobs frees its space."],
       ["Remove StemLab", "Windows: Settings &gt; Apps (it asks whether to delete saved jobs). Mac: move StemLab to the Bin."]])


def footer(canvas, doc):
    canvas.setFont("Helvetica", 8)
    canvas.drawString(20 * mm, 10 * mm, "StemLab 1.5: Install & User Guide")
    canvas.drawRightString(190 * mm, 10 * mm, f"Page {doc.page}")


SimpleDocTemplate(str(ROOT / "docs" / "StemLab-Guide.pdf"), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                  title="StemLab guide").build(story, onFirstPage=footer, onLaterPages=footer)
