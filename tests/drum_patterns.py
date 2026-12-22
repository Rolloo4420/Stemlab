"""Synthetic drum patterns with a known tempo, for the tempo detector. All audio is generated here."""
import numpy as np

SR = 44100
TEMPOS = (72, 80, 86, 92, 100, 110, 120, 128, 140, 150, 160, 175)
STYLES = ("four on the floor", "off-beat hats", "breakbeat", "electro", "half-time / trap", "swing / shuffle", "slow ballad")


def _voices(rng):
    def t(d):
        return np.arange(int(d * SR)) / SR
    kt = t(0.3)
    kick = np.sin(2 * np.pi * np.cumsum(45 + 90 * np.exp(-kt * 40)) / SR) * np.exp(-kt * 11) * 0.9
    ct = t(0.18)
    snare = (rng.standard_normal(len(ct)) * 0.3 + np.sin(2 * np.pi * 190 * ct) * 0.3) * np.exp(-ct * 25)
    ht = t(0.05)
    hat = np.diff(rng.standard_normal(len(ht) + 1)) * np.exp(-ht * 90) * 0.12
    return {"k": kick, "s": snare, "h": hat}


def pattern(style: str, bpm: float, dur: float = 24.0, seed: int = 0) -> np.ndarray:
    """Mono float32 at 44.1 kHz. Steps are 16ths of a 4/4 bar (swing: 8th-note triplets, 12 per bar)."""
    rng = np.random.default_rng(seed)
    v = _voices(rng)
    every = lambda n: list(range(0, 16, n))
    steps = 16
    if style == "four on the floor":
        bar = {"k": every(4), "s": [4, 12], "h": every(2)}
    elif style == "off-beat hats":
        bar = {"k": every(4), "s": [4, 12], "h": [2, 6, 10, 14]}
    elif style == "breakbeat":
        bar = {"k": [0, 2, 10, 11], "s": [4, 7, 9, 12, 15], "h": every(2)}
    elif style == "electro":
        bar = {"k": [0, 6, 10], "s": [4, 12], "h": every(1)}
    elif style == "half-time / trap":
        bar = {"k": [0, 7, 10], "s": [8], "h": every(2)}
    elif style == "swing / shuffle":
        steps = 12
        bar = {"k": [0, 6], "s": [3, 9], "h": [0, 2, 3, 5, 6, 8, 9, 11]}
    elif style == "slow ballad":
        bar = {"k": [0, 8, 10], "s": [4, 12], "h": every(2)}
    else:
        raise ValueError(style)
    n = int(dur * SR)
    y = np.zeros(n)
    step = 240.0 / bpm / steps
    for b in range(int(dur / (240.0 / bpm)) + 1):
        for voice, hits in bar.items():
            for s in hits:
                i = int((b * steps + s) * step * SR)
                if i < n:
                    sig = v[voice][: n - i]
                    y[i:i + len(sig)] += sig * (1.0 if s % 4 == 0 else 0.8)
    return (y / np.abs(y).max() * 0.8).astype(np.float32)
