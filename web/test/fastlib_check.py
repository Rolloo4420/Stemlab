"""web/py/fastlib.py against librosa's compiled kernels (needs librosa with numba). usage: python web/test/fastlib_check.py"""
import sys
from pathlib import Path

import numpy as np
import librosa

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "py"))
import fastlib  # noqa: E402

rng = np.random.default_rng(1)


def cases():
    for seed in range(40):
        n = int(rng.integers(40, 4000))
        x = np.maximum(0, rng.standard_normal(n)).astype(np.float32 if seed % 2 else np.float64)      # many ties at 0
        yield "localmax", librosa.util.localmax(x), x
        yield "localmin", librosa.util.localmin(x), x
        yield "peaks", librosa.util.peak_pick(x, pre_max=6, post_max=6, pre_avg=12, post_avg=12, delta=0.12, wait=8), x
        yield "peaks1", librosa.util.peak_pick(x, pre_max=1, post_max=1, pre_avg=1, post_avg=1, delta=0.0, wait=0), x
        yield "onsets", librosa.onset.onset_detect(onset_envelope=x, sr=22050, units="frames"), x
        for bpm in (61.5, 120.0, 178.2):
            yield f"beats{bpm}", np.concatenate([np.atleast_1d(v).ravel() for v in librosa.beat.beat_track(onset_envelope=x, sr=22050, bpm=bpm)]), x
    for _ in range(20):
        states, steps = int(rng.integers(2, 30)), int(rng.integers(2, 600))
        prob = rng.random((states, steps))
        prob /= prob.sum(axis=0)
        trans = librosa.sequence.transition_loop(states, 0.8)
        yield "viterbi", np.concatenate([np.atleast_1d(v).ravel() for v in librosa.sequence.viterbi(prob, trans, return_logp=True)]), prob
        yield "viterbi_d", librosa.sequence.viterbi_discriminative(prob, trans), prob


before = [(n, np.array(r)) for n, r, _ in cases()]
rng = np.random.default_rng(1)
fastlib.install()
after = [(n, np.array(r)) for n, r, _ in cases()]
bad = [n for (n, a), (_, b) in zip(before, after) if a.shape != b.shape or not np.array_equal(a, b)]
print(len(before), "cases,", "all equal" if not bad else f"DIFFERENT: {sorted(set(bad))} ({len(bad)})")
sys.exit(1 if bad else 0)
