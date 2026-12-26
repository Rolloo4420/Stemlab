"""The browser's transposing (src/vocoder.js + py/pitchlite.py) against app/pitch.py.  usage: python web/test/pitch_check.py"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np

WEB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WEB.parent), str(WEB / "py")]
import pitchlite                                                 # noqa: E402
from app import pitch                                            # noqa: E402

NODE = """const fs = require('fs'); global.self = global; require(process.argv[1]);
const [x, out, ch, n, steps] = process.argv.slice(2), load = (f) => new Uint8Array(fs.readFileSync(f)).buffer;
const s = new Float64Array(load(steps)), y = new Float32Array(+ch * 1024 * (s.length - 1));
stretch(new Float32Array(load(x)), y, +ch, +n, s); fs.writeFileSync(out, Buffer.from(y.buffer));"""


def browser(y, sr, n_steps):
    n, ch = y.shape
    ratio = 2.0 ** (n_steps / 12.0)
    steps = np.arange(0, n // 1024, 1.0 / ratio)
    with tempfile.TemporaryDirectory() as td:
        a, b, c = (os.path.join(td, f) for f in ("x", "y", "s"))
        np.ascontiguousarray(y.T, np.float32).tofile(a)
        steps.tofile(c)
        subprocess.run(["node", "-e", NODE, "--", str(WEB / "src/vocoder.js"), a, b, str(ch), str(n), c], check=True)
        res = np.fromfile(b, np.float32).reshape(ch, -1)
    return np.stack([pitch._fit(librosa.resample(r, orig_sr=sr * ratio, target_sr=sr, res_type="soxr_hq")[:, None], n)[:, 0]
                     for r in res], axis=1)


def main():
    sr, rng = 44100, np.random.default_rng(1)
    t = np.arange(sr * 12) / sr
    beat = np.exp(-((t * 2) % 1) * 6)
    left = 0.3 * beat * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 331 * t) + 0.01 * rng.standard_normal(t.size)
    right = 0.3 * beat * np.sin(2 * np.pi * 220 * t + 1) + 0.1 * np.sin(2 * np.pi * 55 * t)
    bad = []
    for ch in (2, 1):
        y = np.stack([left, right], axis=1)[:, :ch].astype(np.float32)
        for n_steps in (2, -5):
            desk, web = pitch.shift_vocoder(y, sr, n_steps), browser(y, sr, n_steps)
            err = 10 * np.log10(np.sum((desk - web) ** 2) / np.sum(desk ** 2) + 1e-20)
            d1, d2 = pitch.attack_delay(desk, y, sr), pitchlite.attack_delay(desk, y, sr)
            r1, r2 = pitch._rms(y), pitchlite.rms(y)
            print(f"{ch} ch, {n_steps:+d} st: vocoder difference {err:.1f} dB; attack delay {d1:.4f} / {d2:.4f} ms")
            if err > -40 or abs(d1 - d2) > 0.05 or abs(r1 - r2) > 1e-9:
                bad.append((ch, n_steps))
    sys.exit(f"FAIL: {bad}" if bad else 0)


if __name__ == "__main__":
    main()
