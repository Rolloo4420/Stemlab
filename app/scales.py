"""Scale detection: which scale (tonic + mode) the pitched stems follow.

Works on note EVENTS (duration x velocity) of the pitched stems, not on raw chroma; harmonic partials of louder lower
notes are discounted first (bass overtones would otherwise "play" notes that are not in the song)."""
from __future__ import annotations

import bisect
import re
from typing import Dict, Iterable, List, Optional

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# id -> (display name, semitone steps, prior, parent-major offset (tonic minus parent tonic) or None)
SCALES: Dict[str, dict] = {
    "major":      {"name": "major",            "steps": [0, 2, 4, 5, 7, 9, 11], "prior": 0.030, "parent": 0},
    "minor":      {"name": "natural minor",    "steps": [0, 2, 3, 5, 7, 8, 10], "prior": 0.030, "parent": 9},
    "harmonic":   {"name": "harmonic minor",   "steps": [0, 2, 3, 5, 7, 8, 11], "prior": -0.030, "parent": None},
    "melodic":    {"name": "melodic minor",    "steps": [0, 2, 3, 5, 7, 9, 11], "prior": -0.040, "parent": None},
    "dorian":     {"name": "Dorian",           "steps": [0, 2, 3, 5, 7, 9, 10], "prior": 0.000, "parent": 2},
    "phrygian":   {"name": "Phrygian",         "steps": [0, 1, 3, 5, 7, 8, 10], "prior": -0.005, "parent": 4},
    "lydian":     {"name": "Lydian",           "steps": [0, 2, 4, 6, 7, 9, 11], "prior": -0.005, "parent": 5},
    "mixolydian": {"name": "Mixolydian",       "steps": [0, 2, 4, 5, 7, 9, 10], "prior": 0.000, "parent": 7},
    "locrian":    {"name": "Locrian",          "steps": [0, 1, 3, 5, 6, 8, 10], "prior": -0.060, "parent": 11},
    "majpent":    {"name": "major pentatonic", "steps": [0, 2, 4, 7, 9],        "prior": 0.000, "parent": 0},
    "minpent":    {"name": "minor pentatonic", "steps": [0, 3, 5, 7, 10],       "prior": 0.000, "parent": 9},
    "blues":      {"name": "blues",            "steps": [0, 3, 5, 6, 7, 10],    "prior": -0.040, "parent": 9},
}
ALIASES = {"ionian": "major", "aeolian": "minor", "natural minor": "minor", "harmonic minor": "harmonic",
           "melodic minor": "melodic", "major pentatonic": "majpent", "minor pentatonic": "minpent",
           "minor blues": "blues", "blues minor": "blues", "min": "minor", "maj": "major"}
PITCHED_STEMS = ("bass", "midbass", "pad", "chords", "melody", "guitar", "piano", "vocals")
STEM_WEIGHT = {"bass": 1.2, "midbass": 1.0, "pad": 0.6, "chords": 0.6, "melody": 0.9, "guitar": 0.9, "piano": 0.9, "vocals": 0.7}

MIN_NOTE_S = 0.06
PRESENT = 0.03              # a note counts as "clearly played" at this share of the whole profile
USED = 0.03                 # ... and as "used" (safe note) at this share
NOISE = 0.02                # below this a note is treated as absent
QUIET_DB = 30.0             # stems this far below the loudest pitched stem are ignored
OVERTONE_GAPS = (19, 28, 31, 34)    # octave+fifth, octave+major-third (2 oct + 3rd), 2oct+fifth, 2oct+minor-7th
FIT_CONFIRMED = 0.92
FIT_LIKELY = 0.80


def parse_scale(name) -> Optional[tuple]:
    """'D# lydian' / 'A natural minor' / 'E minor pentatonic' -> (pc, scale id); None if invalid."""
    try:
        s = re.sub(r"\s+", " ", str(name).strip().lower())
        m = re.match(r"^([a-g]#?) (.+)$", s)
        if not m:
            return None
        t = m.group(1).upper()
        sid = ALIASES.get(m.group(2), m.group(2))
        if t in NOTE_NAMES and sid in SCALES:
            return NOTE_NAMES.index(t), sid
        for k, v in SCALES.items():
            if v["name"].lower() == m.group(2):
                return NOTE_NAMES.index(t), k
    except Exception:
        pass
    return None


def scale_label(pc: int, sid: str) -> str:
    return f"{NOTE_NAMES[pc]} {SCALES[sid]['name']}"


def scale_pcs(pc: int, sid: str) -> List[int]:
    return [(pc + s) % 12 for s in SCALES[sid]["steps"]]


def all_scale_options() -> List[dict]:
    return [{"id": k, "name": v["name"], "notes": len(v["steps"])} for k, v in SCALES.items()]


def _camelot(pc: int, minor: bool) -> str:
    major_pc = (pc + 3) % 12 if minor else pc
    n = (8 + 7 * major_pc) % 12 or 12
    return f"{n}{'A' if minor else 'B'}"


def parent_key(pc: int, sid: str) -> dict:
    """The major/minor key that has the same notes (for Camelot / DAW key fields)."""
    off = SCALES[sid]["parent"]
    if off is None:                                    # harmonic / melodic minor: nearest is the minor key on the tonic
        minor, ppc, exact = True, pc, False
    elif sid in ("minor", "minpent", "blues"):
        minor, ppc, exact = True, pc, True
    else:
        minor, ppc, exact = False, (pc - off) % 12, True
    return {"name": f"{NOTE_NAMES[ppc]} {'minor' if minor else 'major'}", "tonic": NOTE_NAMES[ppc], "pc": ppc,
            "mode": "minor" if minor else "major", "camelot": _camelot(ppc, minor), "exact": exact}


# ---------------------------------------------------------------- profile from events
def _norm_events(events: Iterable) -> List[tuple]:
    """-> [(start, end, midi, weight)] from analysis dicts or report rows [start, end, midi, vel]."""
    out = []
    for e in events or []:
        if isinstance(e, dict):
            s, en, m = float(e["start"]), float(e["end"]), int(e["midi"])
            w = float(e.get("energy", e.get("vel", 1.0)) or 0.0)
        else:
            s, en, m, w = float(e[0]), float(e[1]), int(e[2]), float(e[3])
        if en - s >= MIN_NOTE_S and w > 0:
            out.append((s, en, m, w))
    return sorted(out)


def suppress_overtones(evs: List[tuple], strong: bool) -> List[tuple]:
    """Discount an event that sits an octave+fifth / octave+third / ... above a louder, simultaneous lower note of the
    same stem: that is a harmonic partial of the lower note, not a played note. Returns [(start, end, midi, weight)]."""
    if not evs:
        return evs
    starts = [e[0] for e in evs]
    longest = max(e[1] - e[0] for e in evs)
    out = []
    for e in evs:
        s, en, m, w = e
        dur = en - s
        f = 1.0
        lo = bisect.bisect_left(starts, s - longest)
        hi = bisect.bisect_right(starts, en)
        for g in evs[lo:hi]:
            if g is e or g[2] >= m or (m - g[2]) not in OVERTONE_GAPS:
                continue
            ov = min(en, g[1]) - max(s, g[0])
            if ov < 0.5 * dur:
                continue
            if g[3] > w * (1.0 if strong else 2.0):
                f = min(f, 0.08 if strong else 0.4)
        out.append((s, en, m, w * f))
    return out


def build_profile(stem_events: Dict[str, Iterable], stem_db: Optional[Dict[str, float]] = None,
                  bar_s: float = 2.0) -> dict:
    """Pitch-class profile (shares, sum 1) over the usable pitched stems + per-pc presence (stems / bars)."""
    stem_db = stem_db or {}
    loud = max([stem_db[k] for k in PITCHED_STEMS if k in stem_db and stem_db[k] is not None] or [0.0])
    prof = [0.0] * 12
    bass = [0.0] * 12
    per_stem: Dict[str, List[float]] = {}
    bars = [set() for _ in range(12)]
    used = []
    for sid in PITCHED_STEMS:
        evs = _norm_events(stem_events.get(sid))
        if not evs:
            continue
        db = stem_db.get(sid)
        if db is not None and db < loud - QUIET_DB:
            continue
        evs = suppress_overtones(evs, strong=sid in ("bass", "midbass"))
        p = [0.0] * 12
        for s, en, m, w in evs:
            p[m % 12] += (en - s) * w
            for b in range(int(s // bar_s), int(max(s, en - 1e-6) // bar_s) + 1):
                bars[m % 12].add(b)
        tot = sum(p)
        if tot <= 0:
            continue
        p = [x / tot for x in p]
        per_stem[sid] = p
        used.append(sid)
        wgt = STEM_WEIGHT[sid]
        for i in range(12):
            prof[i] += wgt * p[i]
            if sid in ("bass", "midbass"):
                bass[i] += p[i]
    tot = sum(prof)
    if tot <= 0:
        return {"profile": [0.0] * 12, "bass": [0.0] * 12, "stems": [], "stems_with": [0] * 12, "bars_with": [0] * 12}
    prof = [x / tot for x in prof]
    bt = sum(bass)
    bass = [x / bt for x in bass] if bt > 0 else [0.0] * 12
    stems_with = [sum(1 for sid in used if per_stem[sid][i] >= 0.02) for i in range(12)]
    return {"profile": prof, "bass": bass, "stems": used, "stems_with": stems_with,
            "bars_with": [len(b) for b in bars]}


# ---------------------------------------------------------------- scoring
def _chord_evidence(pc: int, minor: bool, chords: Optional[dict]) -> float:
    """Chord-root evidence for `pc` as tonic (time share of tonic chords + first / last chord), 0..1."""
    segs = [sg for sg in (chords or {}).get("segments", []) if sg.get("chord") not in (None, "N")]
    if not segs:
        return 0.0
    tot = sum(sg["end"] - sg["start"] for sg in segs) or 1.0
    score = 0.0

    def rm(name):
        r = name[:2] if len(name) > 1 and name[1] == "#" else name[:1]
        return NOTE_NAMES.index(r), (name[len(r):].startswith("m") and not name[len(r):].startswith("maj"))
    for sg in segs:
        r, mn = rm(sg["chord"])
        if r == pc:
            score += (sg["end"] - sg["start"]) / tot * (1.0 if mn == minor else 0.5)
    for sg in (segs[0], segs[-1]):
        r, mn = rm(sg["chord"])
        if r == pc:
            score += 0.15 if mn == minor else 0.07
    return min(1.0, score)


def _score_all(info: dict, chords: Optional[dict], bass_hist: Optional[List[float]], key: Optional[dict] = None) -> List[dict]:
    p = info["profile"]
    bass = info["bass"]
    if bass_hist and sum(bass_hist) > 0 and not any(bass):          # no bass events: fall back to the chord bass histogram
        t = float(sum(bass_hist))
        bass = [x / t for x in bass_hist]
    nused = sum(1 for x in p if x >= USED)
    res = []
    for sid, sc in SCALES.items():
        minorish = 3 in sc["steps"]
        for pc in range(12):
            pcs = [(pc + s) % 12 for s in sc["steps"]]
            inside = sum(p[i] for i in pcs)
            outside = 1.0 - inside
            unused = sum(1 for i in pcs if p[i] < NOISE)
            tonic_ev = 0.5 * bass[pc] + 0.3 * p[pc] + 0.2 * _chord_evidence(pc, minorish, chords)
            if key and key.get("tonic") == NOTE_NAMES[pc] and (key.get("mode") == "minor") == minorish:
                tonic_ev += 0.12 if not key.get("uncertain") else 0.05      # the key finder's own tonic evidence
            score = inside - 1.5 * outside - 0.025 * unused + sc["prior"] + 0.5 * tonic_ev
            if len(pcs) <= 6 and nused >= 7 and sc["steps"] in ([0, 2, 4, 7, 9], [0, 3, 5, 7, 10], [0, 3, 5, 6, 7, 10]):
                score -= 0.1
            res.append({"pc": pc, "id": sid, "pcs": pcs, "fit": inside, "score": score, "tonic_ev": tonic_ev})
    res.sort(key=lambda r: -r["score"])
    return res


def _cand(r: dict) -> dict:
    return {"name": scale_label(r["pc"], r["id"]), "tonic": NOTE_NAMES[r["pc"]], "pc": r["pc"], "scale": r["id"],
            "fit": round(100 * r["fit"]), "notes": [NOTE_NAMES[i] for i in r["pcs"]]}


def _describe(info: dict, best: dict, ranked: List[dict]) -> dict:
    p = info["profile"]
    pc, sid = best["pc"], best["id"]
    pcs = best["pcs"]
    nm = lambda i: NOTE_NAMES[i]
    runners = []
    for r in ranked:
        if (r["pc"], r["id"]) == (pc, sid):
            continue
        if len(runners) >= 4:
            break
        runners.append(r)
    # the closest rival that has DIFFERENT notes decides how sure we can be
    rival = next((r for r in runners if set(r["pcs"]) != set(pcs)), None)
    same = next((r for r in runners if set(r["pcs"]) == set(pcs) and r["pc"] != pc), None)
    present = lambda i: p[i] >= PRESENT and (info["stems_with"][i] >= 2 or info["bars_with"][i] >= 4)
    deciding: List[dict] = []
    clear = True
    if rival is not None:
        mine = [i for i in pcs if i not in rival["pcs"]]
        theirs = [i for i in rival["pcs"] if i not in pcs]
        for i in sorted(mine, key=lambda i: -p[i]):
            deciding.append({"note": nm(i), "supports": scale_label(pc, sid), "share": round(p[i], 3), "clear": bool(present(i))})
        for i in sorted(theirs, key=lambda i: -p[i]):
            deciding.append({"note": nm(i), "supports": scale_label(rival["pc"], rival["id"]), "share": round(p[i], 3),
                             "clear": bool(present(i))})
        win_ok = all(present(i) for i in mine) if mine else None          # None: winner is a subset of the rival
        rival_gone = all(p[i] < NOISE for i in theirs)
        clear = bool(win_ok and rival_gone)
        if win_ok is None:
            clear = False                                                 # "never played" is weaker than "played"
    tonic_share = p[pc]
    ambiguous_tonic = False
    if same is not None:
        ambiguous_tonic = not (best["tonic_ev"] >= 1.5 * same["tonic_ev"] and tonic_share >= 0.15)
    subset = rival is not None and set(pcs) < set(rival["pcs"])
    margin = best["score"] - (rival["score"] if rival else -9)
    fit = best["fit"]
    if fit < FIT_LIKELY or (fit < 0.9 and margin < 0.02) or (rival is not None and margin < 0.012 and not subset):
        conf = "Not sure"
    elif fit >= FIT_CONFIRMED and clear and not ambiguous_tonic and tonic_share >= 0.12 and sid not in ("majpent", "minpent", "blues"):
        conf = "Confirmed"
    else:
        conf = "Likely"
    dtext = ""
    if conf != "Confirmed":
        parts = [f"{d['note']} \u2192 {d['supports']}" for d in deciding[:4]]
        if rival is not None and parts:
            dtext = " \u00b7 ".join(parts)
            quiet = [d["note"] for d in deciding if not d["clear"] and d["share"] >= NOISE and d["supports"] == deciding[0]["supports"]]
            if quiet:
                dtext += " (" + ", ".join(quiet) + " too quiet or too rare to settle it)"
        if ambiguous_tonic and same is not None:
            extra = f"same notes as {scale_label(same['pc'], same['id'])} \u2014 home note {nm(pc)} vs {nm(same['pc'])}"
            dtext = (dtext + " \u00b7 " if dtext else "") + extra
        if not dtext and rival is None:
            dtext = ""
    safe_pool = [best] + [r for r in ranked[:8] if r["score"] >= best["score"] - 0.12 and (r["pc"], r["id"]) != (pc, sid)][:3]
    safe = [i for i in sorted(range(12), key=lambda i: -p[i]) if p[i] >= USED and all(i in r["pcs"] for r in safe_pool)]
    par = parent_key(pc, sid)
    return {
        "tonic": nm(pc), "tonic_pc": pc, "scale": sid, "scale_name": SCALES[sid]["name"], "name": scale_label(pc, sid),
        "notes": [nm(i) for i in pcs], "pcs": pcs, "fit": round(100 * fit), "confidence": conf,
        "tonic_share": round(100 * tonic_share), "deciding": deciding[:6], "deciding_text": dtext,
        "safe_notes": [nm(i) for i in safe], "parent_key": par,
        "runner_ups": [_cand(r) for r in runners[:3]], "candidates": [_cand(r) for r in ranked[:8]],
        "profile": [round(x, 4) for x in p], "stems_used": info["stems"], "user_set": False,
    }


def detect_scale(stem_events: Dict[str, Iterable], stem_db: Optional[Dict[str, float]] = None, chords: Optional[dict] = None,
                 bass_hist: Optional[List[float]] = None, bar_s: float = 2.0, key: Optional[dict] = None) -> Optional[dict]:
    """stem_events: {stem id: events} (analysis dicts or report rows). Returns None if there is nothing pitched to go on."""
    info = build_profile(stem_events, stem_db, bar_s)
    if sum(info["profile"]) <= 0 or sum(1 for x in info["profile"] if x >= NOISE) < 3:
        return None
    ranked = _score_all(info, chords, bass_hist, key)
    best = ranked[0]
    if key and key.get("tonic") in NOTE_NAMES and best["id"] in ("major", "minor"):
        # The key finder and the scale can name the same seven notes from different home notes (C major vs A natural
        # minor). The key finder's tonic is the better measured of the two (research/key/README.md), so when the scale
        # is the key's relative, the key's reading wins and the scale's own reading stays among the candidates.
        kid = "minor" if key.get("mode") == "minor" else "major"
        kpc = NOTE_NAMES.index(key["tonic"])
        if (best["pc"], best["id"]) != (kpc, kid):
            match = next((r for r in ranked if (r["pc"], r["id"]) == (kpc, kid) and set(r["pcs"]) == set(best["pcs"])), None)
            if match is not None:
                ranked = [match] + [r for r in ranked if r is not match]
                best = match
    return _describe(info, best, ranked)


def from_user(name: str, auto: Optional[dict]) -> Optional[dict]:
    """The scale the user picked (settings['scale']); fit is measured on the stored profile."""
    ps = parse_scale(name)
    if not ps:
        return None
    pc, sid = ps
    pcs = scale_pcs(pc, sid)
    prof = (auto or {}).get("profile") or [0.0] * 12
    fit = sum(prof[i] for i in pcs)
    rep = {"tonic": NOTE_NAMES[pc], "tonic_pc": pc, "scale": sid, "scale_name": SCALES[sid]["name"],
           "name": scale_label(pc, sid), "notes": [NOTE_NAMES[i] for i in pcs], "pcs": pcs, "fit": round(100 * fit),
           "confidence": "Set by you", "tonic_share": round(100 * prof[pc]), "deciding": [], "deciding_text": "",
           "safe_notes": [NOTE_NAMES[i] for i in sorted(range(12), key=lambda i: -prof[i]) if prof[i] >= USED and i in pcs],
           "parent_key": parent_key(pc, sid), "runner_ups": [], "candidates": (auto or {}).get("candidates", []),
           "profile": prof, "stems_used": (auto or {}).get("stems_used", []), "user_set": True,
           "auto_name": (auto or {}).get("name")}
    outside = [NOTE_NAMES[i] for i in sorted(range(12), key=lambda i: -prof[i]) if prof[i] >= USED and i not in pcs]
    if outside:
        rep["deciding_text"] = "Track also plays " + ", ".join(outside) + " (outside this scale)"
    return rep


def from_key(key: dict, auto: Optional[dict]) -> Optional[dict]:
    """Scale implied by a key the user chose (major / minor on that tonic)."""
    return from_user(f"{key['tonic']} {key['mode']}", auto) if key and key.get("tonic") else None


def shift(scale: Optional[dict], n: int) -> Optional[dict]:
    """The scale after transposing the export by n semitones (names, notes, deciding text, candidates)."""
    if not scale:
        return scale
    def nn(i): return NOTE_NAMES[(i + n) % 12]
    def sn(x): return NOTE_NAMES[(NOTE_NAMES.index(x) + n) % 12]
    def sname(x):
        t, rest = x.split(" ", 1)
        return f"{sn(t)} {rest}"
    s = dict(scale)
    pc = (scale["tonic_pc"] + n) % 12
    s.update({"tonic": NOTE_NAMES[pc], "tonic_pc": pc, "name": scale_label(pc, scale["scale"]),
              "notes": [sn(x) for x in scale["notes"]], "pcs": [(i + n) % 12 for i in scale["pcs"]],
              "safe_notes": [sn(x) for x in scale.get("safe_notes", [])], "parent_key": parent_key(pc, scale["scale"]),
              "profile": [scale["profile"][(i - n) % 12] for i in range(12)] if scale.get("profile") else scale.get("profile")})
    s["deciding"] = [dict(d, note=sn(d["note"]), supports=sname(d["supports"])) for d in scale.get("deciding", [])]
    s["deciding_text"] = " \u00b7 ".join(f"{d['note']} \u2192 {d['supports']}" for d in s["deciding"][:4]) if scale.get("deciding") else scale.get("deciding_text", "")
    for fld in ("runner_ups", "candidates"):
        s[fld] = [dict(c, name=sname(c["name"]), tonic=sn(c["tonic"]), pc=(c["pc"] + n) % 12, notes=[sn(x) for x in c["notes"]])
                  for c in scale.get(fld, [])]
    if scale.get("auto_name"):
        s["auto_name"] = sname(scale["auto_name"])
    return s


def short_tag(scale: dict, n: int = 0) -> str:
    """For export file names: 'Am' style for major/minor, 'D#Lydian' for modes."""
    pc = (scale["tonic_pc"] + n) % 12
    sid = scale["scale"]
    if sid == "major":
        return NOTE_NAMES[pc]
    if sid == "minor":
        return NOTE_NAMES[pc] + "m"
    return NOTE_NAMES[pc] + SCALES[sid]["name"].title().replace(" ", "")
