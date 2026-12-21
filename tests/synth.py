"""Synthetic 20 s test track: 120 BPM, A minor."""
import numpy as np
import soundfile as sf

SR = 44100


def make_track(path, dur=20.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    L = np.zeros(n)
    R = np.zeros(n)
    beat = 0.5
    bar = 2.0

    def add(buf, sig, start):
        i = int(start * SR)
        j = min(n, i + len(sig))
        if j > i:
            buf[i:j] += sig[: j - i]

    # drums (centre)
    kt = np.arange(int(0.35 * SR)) / SR
    f = 43.65 + (130 - 43.65) * np.exp(-kt * 40)
    kick = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-kt * 9) * 0.9
    ht = np.arange(int(0.05 * SR)) / SR
    hat = np.diff(rng.standard_normal(len(ht) + 1)) * np.exp(-ht * 90) * 0.12
    ct = np.arange(int(0.18 * SR)) / SR
    clap = rng.standard_normal(len(ct)) * np.exp(-ct * 25) * 0.25
    for k in range(int(dur / beat)):
        add(L, kick, k * beat); add(R, kick, k * beat)
        add(L, hat, k * beat + beat / 2); add(R, hat, k * beat + beat / 2)
        if k % 2 == 1:
            add(L, clap, k * beat); add(R, clap, k * beat)
    # bass (centre): A1 F1 C2 G1 per bar, plucked per beat
    bass_f = [55.0, 43.65, 65.41, 49.0]
    for b in range(int(dur / bar)):
        fr = bass_f[b % 4]
        for k in range(4):
            st = b * bar + k * beat
            tt = np.arange(int(beat * SR)) / SR
            s = np.sin(2 * np.pi * fr * tt) * (0.5 + 0.5 * np.exp(-tt * 6)) * 0.45
            add(L, s, st); add(R, s, st)
    # pads (wide)
    chords = [[220.0, 261.63, 329.63], [174.61, 220.0, 261.63], [261.63, 329.63, 392.0], [196.0, 246.94, 293.66]]
    for b in range(int(dur / bar)):
        tt = np.arange(int(bar * SR)) / SR
        env = np.minimum(tt / 0.5, 1) * np.minimum((bar - tt) / 0.3, 1)
        sl = np.zeros_like(tt); sr_ = np.zeros_like(tt)
        for fr in chords[b % 4]:
            for h in range(1, 5):
                sl += np.sin(2 * np.pi * fr * 0.997 * h * tt + rng.uniform(0, 6.28)) / h
                sr_ += np.sin(2 * np.pi * fr * 1.003 * h * tt + rng.uniform(0, 6.28)) / h
        add(L, sl * env * 0.07, b * bar); add(R, sr_ * env * 0.07, b * bar)
    # melody: A4 B4 C5 E5, square, R delayed (stereo spread)
    mel = [440.0, 493.88, 523.25, 659.25]
    d = int(0.009 * SR)
    for b in range(2, int(dur / bar)):
        for k in range(4):
            st = b * bar + k * beat
            tt = np.arange(int(0.4 * SR)) / SR
            s = np.zeros_like(tt)
            for h in (1, 3, 5, 7):
                s += np.sin(2 * np.pi * mel[k] * h * tt) / h
            s *= np.exp(-tt * 4) * np.minimum(tt / 0.01, 1) * 0.6    # was 0.16: that left the melody stem at -45 dBFS, on the v1.1 "empty" line (< -45 dBFS or < 1% of the mix energy)
            add(L, s, st)
            sd = np.concatenate([np.zeros(d), s])[: len(s)]
            add(R, 0.45 * sd, st)
    # riser: noise sweep bars 7-8 (14..16 s)
    rl = int(2 * SR)
    rn = rng.standard_normal(rl)
    sweep = np.sin(2 * np.pi * np.cumsum(np.linspace(300, 6000, rl)) / SR)
    riser = (rn * 0.5 + sweep * 0.5) * np.linspace(0, 1, rl) ** 2 * 0.2
    add(L, riser, 14.0); add(R, np.roll(riser, 200), 14.0)
    y = np.stack([L, R])
    y = y / np.abs(y).max() * 0.8
    sf.write(str(path), y.T.astype(np.float32), SR, subtype="PCM_16")
    return path
