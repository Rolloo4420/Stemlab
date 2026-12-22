"""Tempo detector on synthetic drum patterns with a known tempo. Run: python tests/test_tempo.py"""
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import analysis, separation  # noqa: E402
from tests.drum_patterns import STYLES, TEMPOS, pattern  # noqa: E402
from tests.synth import make_track  # noqa: E402


def detect(case):
    style, bpm = case
    y = np.stack([pattern(style, bpm)] * 2)
    return case, analysis.analyze_tempo(y, y, -10.0)["bpm"]


def main():
    fails = []

    def check(cond, msg):
        print(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    cases = [(s, b) for s in STYLES for b in TEMPOS]
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(detect, cases))
    exact = sum(abs(d / b - 1) < 0.02 for (_, b), d in res.items())
    ratio32 = [(s, b, d) for (s, b), d in res.items() if any(abs(d / b - r) < 0.02 for r in (1.5, 2 / 3, 4 / 3, 0.75))]
    check(exact >= 66, f"{exact} of {len(cases)} patterns read exactly")
    check(not ratio32, f"no 3:2 or 4:3 errors {ratio32}")
    for s, b in (("off-beat hats", 120), ("off-beat hats", 128), ("four on the floor", 120), ("slow ballad", 80)):
        if (s, b) == ("slow ballad", 80):
            check(abs(res[s, b] - 80) < 2 or abs(res[s, b] - 160) < 3, f"{s} {b}: {res[s, b]} (octave at worst)")
        else:
            check(abs(res[s, b] - b) < 1, f"{s} {b}: {res[s, b]}")
    with tempfile.TemporaryDirectory() as td:
        y = separation.load_audio(make_track(Path(td) / "t.wav", 20.0))
        bpm = analysis.analyze_tempo(y, y, -10.0)["bpm"]
    check(abs(bpm - 120) <= 1, f"the 120 BPM test song: {bpm}")
    print("FAILED" if fails else "ALL PASSED", len(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
