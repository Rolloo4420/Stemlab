"""EXPERIMENTAL Ableton Live project (.als) writer. An .als is gzipped XML. This builds a minimal Live-11-style set from a
small template written here (no Ableton code or sample project is used): one audio track per stem with a single clip at
bar 1, one MIDI track per MIDI file with the notes inside a clip, the detected tempo, and a locator at bar 1.
It has NOT been tested in Ableton Live (none was available when it was written); the XML is checked for being well-formed
and consistent, nothing more. If Live refuses it, use the stems + MIDI export instead - they are the reliable path."""
from __future__ import annotations

import gzip
from pathlib import Path
from typing import Dict, List, Optional
from xml.sax.saxutils import quoteattr

COLORS = [69, 13, 25, 57, 3, 61, 40, 6, 17]      # Live's colour indices, cycled over tracks


def _v(name: str, value, ind: str = "") -> str:
    return f'{ind}<{name} Value={quoteattr(str(value))} />\n'


class _Ids:
    def __init__(self) -> None:
        self.n = 1

    def next(self) -> int:
        self.n += 1
        return self.n


def _mixer(ids: _Ids, tempo: Optional[float] = None) -> str:
    def param(name: str, val, lo=None, hi=None) -> str:
        return (f'<{name}>\n<LomId Value="0" />\n<Manual Value="{val}" />\n'
                f'<AutomationTarget Id="{ids.next()}"><LockEnvelope Value="0" /></AutomationTarget>\n</{name}>\n')
    out = "<Mixer>\n<LomId Value=\"0\" />\n<LomIdView Value=\"0\" />\n<IsExpanded Value=\"true\" />\n"
    out += '<On>\n<LomId Value="0" />\n<Manual Value="true" />\n' \
           f'<AutomationTarget Id="{ids.next()}"><LockEnvelope Value="0" /></AutomationTarget>\n</On>\n'
    out += "<ModulationSourceCount Value=\"0\" />\n<ParametersListWrapper LomId=\"0\" />\n<Pointee Id=\"%d\" />\n" % ids.next()
    out += '<LastSelectedTimeableIndex Value="0" />\n<LastSelectedClipEnvelopeIndex Value="0" />\n<LastPresetRef><Value /></LastPresetRef>\n'
    out += '<LockedScripts />\n<IsFolded Value="false" />\n<ShouldShowPresetName Value="false" />\n<UserName Value="" />\n<Annotation Value="" />\n<SourceContext><Value /></SourceContext>\n'
    out += '<Sends />\n<Speaker>\n<LomId Value="0" />\n<Manual Value="true" />\n' \
           f'<AutomationTarget Id="{ids.next()}"><LockEnvelope Value="0" /></AutomationTarget>\n</Speaker>\n'
    out += param("Volume", 1) + param("Pan", 0)
    if tempo is not None:
        out += param("Tempo", f"{tempo:.6f}")
    out += "</Mixer>\n"
    return out


def _device_chain(ids: _Ids, clips_xml: str, kind: str) -> str:
    """kind "audio" -> clips live in an <Events> list; "midi" likewise (the clip element differs)."""
    return ("<DeviceChain>\n" + _mixer(ids) +
            "<MainSequencer>\n<LomId Value=\"0\" />\n<ClipTimeable>\n<ArrangerAutomation>\n<Events>\n" + clips_xml +
            "</Events>\n<AutomationTransformViewState><IsTransformPending Value=\"false\" /><TimeAndValueTransforms /></AutomationTransformViewState>\n"
            "</ArrangerAutomation>\n</ClipTimeable>\n<Sample>\n<ArrangerAutomation>\n<Events />\n</ArrangerAutomation>\n</Sample>\n</MainSequencer>\n"
            "<DeviceChain>\n<Devices />\n</DeviceChain>\n</DeviceChain>\n")


def _audio_clip(ids: _Ids, name: str, rel_path: str, length_beats: float, size: int, sr: int, frames: int, color: int) -> str:
    return (f'<AudioClip Id="0" Time="0">\n<LomId Value="0" />\n<CurrentStart Value="0" />\n<CurrentEnd Value="{length_beats:.6f}" />\n'
            f'<Loop>\n<LoopStart Value="0" />\n<LoopEnd Value="{length_beats:.6f}" />\n<StartRelative Value="0" />\n<LoopOn Value="false" />\n'
            '<OutMarker Value="%.6f" />\n<HiddenLoopStart Value="0" />\n<HiddenLoopEnd Value="%.6f" />\n</Loop>\n' % (length_beats, length_beats) +
            f'<Name Value={quoteattr(name)} />\n<Annotation Value="" />\n<Color Value="{color}" />\n<Disabled Value="false" />\n'
            '<WarpMode Value="0" />\n<IsWarped Value="false" />\n<Fade Value="true" />\n'
            f'<SampleRef>\n<FileRef>\n<RelativePathType Value="3" />\n<RelativePath Value={quoteattr(rel_path)} />\n<Path Value={quoteattr(rel_path)} />\n'
            f'<Type Value="1" />\n<LivePackName Value="" />\n<LivePackId Value="" />\n<OriginalFileSize Value="{size}" />\n<OriginalCrc Value="0" />\n</FileRef>\n'
            f'<LastModDate Value="0" />\n<SourceContext />\n<SampleUsageHint Value="0" />\n<DefaultDuration Value="{frames}" />\n<DefaultSampleRate Value="{sr}" />\n</SampleRef>\n'
            '</AudioClip>\n')


def _midi_clip(name: str, notes: List[dict], length_beats: float, color: int) -> str:
    by_key: Dict[int, List[dict]] = {}
    for n in notes:
        by_key.setdefault(n["key"], []).append(n)
    keys = ""
    for i, (k, ns) in enumerate(sorted(by_key.items())):
        evs = "".join(f'<MidiNoteEvent Time="{n["time"]:.6f}" Duration="{n["dur"]:.6f}" Velocity="{n["vel"]}" OffVelocity="64" NoteId="{j + 1}" />\n'
                      for j, n in enumerate(sorted(ns, key=lambda x: x["time"])))
        keys += f'<KeyTrack Id="{i}">\n<Notes>\n{evs}</Notes>\n<MidiKey Value="{k}" />\n</KeyTrack>\n'
    return (f'<MidiClip Id="0" Time="0">\n<LomId Value="0" />\n<CurrentStart Value="0" />\n<CurrentEnd Value="{length_beats:.6f}" />\n'
            f'<Loop>\n<LoopStart Value="0" />\n<LoopEnd Value="{length_beats:.6f}" />\n<StartRelative Value="0" />\n<LoopOn Value="false" />\n'
            f'<OutMarker Value="{length_beats:.6f}" />\n<HiddenLoopStart Value="0" />\n<HiddenLoopEnd Value="{length_beats:.6f}" />\n</Loop>\n'
            f'<Name Value={quoteattr(name)} />\n<Annotation Value="" />\n<Color Value="{color}" />\n<Disabled Value="false" />\n'
            f'<Notes>\n<KeyTracks>\n{keys}</KeyTracks>\n</Notes>\n</MidiClip>\n')


def build_als_xml(bpm: float, audio: List[dict], midi: List[dict], length_beats: float, bar_beats: int = 4) -> str:
    """audio: [{name, path (relative to the .als), size, sr, frames}], midi: [{name, notes:[{key,time,dur,vel}]}].
    Times and lengths are in beats (quarter notes) from bar 1."""
    ids = _Ids()
    tracks = ""
    for i, a in enumerate(audio):
        color = COLORS[i % len(COLORS)]
        clip = _audio_clip(ids, a["name"], a["path"], length_beats, a["size"], a["sr"], a["frames"], color)
        tracks += (f'<AudioTrack Id="{i}">\n<LomId Value="0" />\n<LomIdView Value="0" />\n<IsContentSelectedInDocument Value="false" />\n'
                   f'<PreferredContentViewMode Value="0" />\n<TrackDelay><Value Value="0" /><IsValueSampleBased Value="false" /></TrackDelay>\n'
                   f'<Name><EffectiveName Value={quoteattr(a["name"])} /><UserName Value={quoteattr(a["name"])} /><Annotation Value="" /><MemorizedFirstClipName Value="" /></Name>\n'
                   f'<Color Value="{color}" />\n<AutomationEnvelopes><Envelopes /></AutomationEnvelopes>\n<TrackGroupId Value="-1" />\n<TrackUnfolded Value="true" />\n'
                   + _device_chain(ids, clip, "audio") + "<FreezeStart Value=\"0\" />\n<FreezeEnd Value=\"0\" />\n</AudioTrack>\n")
    for j, m in enumerate(midi):
        idx = len(audio) + j
        color = COLORS[idx % len(COLORS)]
        clip = _midi_clip(m["name"], m["notes"], length_beats, color)
        tracks += (f'<MidiTrack Id="{idx}">\n<LomId Value="0" />\n<LomIdView Value="0" />\n<IsContentSelectedInDocument Value="false" />\n'
                   f'<PreferredContentViewMode Value="0" />\n<TrackDelay><Value Value="0" /><IsValueSampleBased Value="false" /></TrackDelay>\n'
                   f'<Name><EffectiveName Value={quoteattr(m["name"])} /><UserName Value={quoteattr(m["name"])} /><Annotation Value="" /><MemorizedFirstClipName Value="" /></Name>\n'
                   f'<Color Value="{color}" />\n<AutomationEnvelopes><Envelopes /></AutomationEnvelopes>\n<TrackGroupId Value="-1" />\n<TrackUnfolded Value="true" />\n'
                   + _device_chain(ids, clip, "midi") + "</MidiTrack>\n")
    master = ("<MasterTrack>\n<LomId Value=\"0\" />\n<Name><EffectiveName Value=\"Master\" /><UserName Value=\"\" /></Name>\n<DeviceChain>\n"
              + _mixer(ids, tempo=bpm) + "<DeviceChain>\n<Devices />\n</DeviceChain>\n</DeviceChain>\n</MasterTrack>\n")
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<Ableton MajorVersion="5" MinorVersion="11.0_11300" SchemaChangeCount="3" Creator="StemLab (experimental)" Revision="">\n'
            '<LiveSet>\n<NextPointeeId Value="%d" />\n<OverwriteProtectionNumber Value="2819" />\n<LomId Value="0" />\n<LomIdView Value="0" />\n' % (ids.n + 1000) +
            f'<Tracks>\n{tracks}</Tracks>\n{master}'
            f'<Locators>\n<Locators>\n<Locator Id="0">\n<LomId Value="0" />\n<Time Value="0" />\n<Name Value="Bar 1 (StemLab)" />\n<Annotation Value="" />\n<IsSongStart Value="false" />\n</Locator>\n</Locators>\n</Locators>\n'
            '<TimeSelection><AnchorTime Value="0" /><OtherTime Value="0" /></TimeSelection>\n'
            f'<SongMasterValues />\n<Transport>\n<LoopOn Value="false" />\n<LoopStart Value="0" />\n<LoopLength Value="{bar_beats * 4}" />\n</Transport>\n'
            '<Scale><RootNote Value="0" /><Name Value="Major" /></Scale>\n</LiveSet>\n</Ableton>\n')


def write_als(path: Path, xml: str) -> None:
    with gzip.GzipFile(str(path), "wb", mtime=0) as f:
        f.write(xml.encode("utf-8"))


def midi_notes(path: Path) -> List[dict]:
    """Notes of a StemLab MIDI file as beats from bar 1 (the export rewrites the file at the working tempo, so ticks map 1:1 to beats)."""
    import mido
    m = mido.MidiFile(str(path))
    tpb = m.ticks_per_beat
    out, active = [], {}
    for tr in m.tracks:
        t = 0
        for msg in tr:
            t += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                active.setdefault(msg.note, []).append((t, msg.velocity))
            elif msg.type in ("note_off", "note_on") and active.get(msg.note):
                t0, vel = active[msg.note].pop(0)
                out.append({"key": msg.note, "time": t0 / tpb, "dur": max(1 / 64, (t - t0) / tpb), "vel": int(vel)})
    return out
