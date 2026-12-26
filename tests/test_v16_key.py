"""v1.6 key detection (chroma templates) on synthetic audio. Run: python tests/test_v16_key.py  (or with pytest)."""
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import analysis, separation  # noqa: E402

SR = 44100
C, D, E, F, G, A = 0, 2, 4, 5, 7, 9
MAJ, MIN = (0, 4, 7), (0, 3, 7)
A_MINOR = [(A, MIN), (D, MIN), (E, MIN), (A, MIN)] * 2
C_MAJOR = [(C, MAJ), (F, MAJ), (G, MAJ), (C, MAJ)] * 2


def tone(midi, t, harmonics=4):
    f = 440.0 * 2 ** ((midi - 69) / 12)
    return sum(np.sin(2 * np.pi * f * h * t) / h ** 1.5 for h in range(1, harmonics + 1))


def progression(chords, shift=0, bar=2.0, detune_cents=0.0):
    """Stereo 44.1 kHz: a triad per bar with its root in the bass, re-struck every beat."""
    t = np.arange(int(bar * SR)) / SR
    env = np.minimum(1.0, (t % 0.5) / 0.01) * np.exp(-(t % 0.5) * 2.0)
    out = []
    for root, shape in chords:
        d = shift + detune_cents / 100.0
        x = sum(tone(60 + root + i + d, t) for i in shape) + 1.5 * tone(36 + root + d, t)
        out.append(x * env)
    y = np.concatenate(out)
    y = (0.5 * y / np.abs(y).max()).astype(np.float32)
    return np.stack([y, y])


def test_minor_and_major():
    assert analysis.analyze_key(progression(A_MINOR))["name"] == "A minor"
    assert analysis.analyze_key(progression(C_MAJOR))["name"] == "C major"


def test_transposition_moves_the_key():
    assert analysis.analyze_key(progression(A_MINOR, shift=5))["name"] == "D minor"
    assert analysis.analyze_key(progression(C_MAJOR, shift=5))["name"] == "F major"


def test_report_fields():
    k = analysis.analyze_key(progression(A_MINOR))
    assert k["method"] == "templates-v2"
    assert 0.0 <= k["confidence"] <= 1.0 and k["confidence"] == round(k["correlation"], 2)
    assert k["margin"] >= 0 and isinstance(k["uncertain"], bool)
    assert -50 <= k["tuning_cents"] <= 50 and abs(k["tuning_cents"]) < 10
    names = [c["name"] for c in k["candidates"]]
    assert len(names) == 4 and names[0] == k["name"] and k["relative"] in names
    assert all(0.0 <= c["probability"] <= 1.0 and c["correlation"] == c["probability"] for c in k["candidates"])
    assert k["runner_up"] != k["name"] and k["camelot"] == "8A"


def test_tuning_is_reported():
    k = analysis.analyze_key(progression(A_MINOR, detune_cents=25))
    assert k["name"] == "A minor" and 15 <= k["tuning_cents"] <= 35, k["tuning_cents"]
    assert analysis.key_from_user("C major", k)["tuning_cents"] == k["tuning_cents"]


def test_silence_is_unknown():
    k = analysis.analyze_key(np.zeros((2, SR * 3), np.float32))
    assert k["name"] == "unknown" and k["confidence"] == 0.0 and k["uncertain"] and k["candidates"] == []


def test_four_minutes_is_quick():
    y = analysis.mark22(analysis._mono22(np.tile(progression(A_MINOR), 15)))     # 15 x 16 s
    analysis.analyze_key(y[: 22050 * 5])                                          # one-time JIT / FFT plans
    t = time.time()
    assert analysis.analyze_key(y)["name"] == "A minor"
    took = time.time() - t
    print(f"     analyze_key on 4 minutes: {took:.1f} s")
    assert took < 10, took


def test_job_key_is_the_mix_key():
    """The job's final key is the first-look key: taken from the mix, not from the stems or the bass/chord resolver."""
    mix = progression(A_MINOR)
    stems = {sid: np.zeros_like(mix) for sid, _ in separation.STEMS}
    stems["pad"] = progression(C_MAJOR)                  # deliberately unlike the mix
    levels = {sid: (-12.0 if sid == "pad" else -120.0) for sid in stems}
    with tempfile.TemporaryDirectory() as d:
        rep = analysis.analyze_job(mix, stems, levels, Path(d), lambda p, s: None, "quick", [], "t", transcriber="cqt")
    assert rep["key"] == analysis.analyze_key(mix)
    assert rep["key"]["name"] == "A minor"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS " + name)


def test_scale_follows_key_on_relative_tie():
    """A natural minor notes with A in the bass would read as A natural minor; a C major key makes it C major, with
    A natural minor kept among the candidates (key and scale never contradict each other on the same seven notes)."""
    sys.path.insert(0, str(ROOT / "tests"))
    from app import scales
    from test_v11_scale import make_events
    ev = make_events(9, "minor")
    assert scales.detect_scale(ev)["name"] == "A natural minor"
    key = analysis.key_info(0, False)
    sc = scales.detect_scale(ev, key=key)
    assert sc["name"] == "C major"
    assert "A natural minor" in [c["name"] for c in sc["candidates"]]
    key_m = analysis.key_info(9, True)
    assert scales.detect_scale(make_events(0, "major"), key=key_m)["name"] == "A natural minor"
    assert scales.detect_scale(make_events(2, "dorian"), key=key)["name"] == "D Dorian"   # modes are left alone
