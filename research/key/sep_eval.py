"""sep_eval.py variant [size] -> SDR per source on 6 MUSDB test songs (60 s from 0:45)."""
import sys, os, time, json, glob, numpy as np
sys.path.insert(0, '/home/user/eval'); from common import load44
from app import scnet
SONGS = sorted(d for d in glob.glob('/home/user/data/musdb/songs/*') if len(os.listdir(d)) == 5)
def sdr(ref, est):
    num = np.sum(ref ** 2) + 1e-9; den = np.sum((ref - est) ** 2) + 1e-9
    return 10 * np.log10(num / den)
def chunk_sdr(ref, est, win=44100):     # musdb-style median of 1 s frames
    v = []
    for a in range(0, ref.shape[1] - win, win):
        r, e = ref[:, a:a+win], est[:, a:a+win]
        if np.sum(r**2) > 1e-6: v.append(sdr(r, e))
    return float(np.median(v)) if v else float('nan')
def load_song(d, off=45, dur=60):
    a, b = int(off*44100), int((off+dur)*44100)
    return {k: load44(f'{d}/{k}.wav')[:, a:b] for k in ('mixture','drums','bass','other','vocals')}
VARIANTS = {}
def variant(f): VARIANTS[f.__name__] = f; return f
_models = {}
def model(size):
    if size not in _models: _models[size] = scnet.load(size)
    return _models[size]
def run(y, size): return scnet.separate(y, size, lambda *a: None, model=model(size))
@variant
def base(y, size): return run(y, size)
@variant
def tta_flip(y, size):          # average with channel-swapped and polarity-inverted passes
    a = run(y, size); b = run(y[::-1].copy(), size); c = run(-y, size)
    return {k: (a[k] + b[k][::-1] - c[k]) / 3 for k in a}
@variant
def tta_swap(y, size):
    a = run(y, size); b = run(y[::-1].copy(), size)
    return {k: (a[k] + b[k][::-1]) / 2 for k in a}
@variant
def resid(y, size):       # hand the unexplained remainder (mix - sum of sources) back in proportion to each source's energy (STFT)
    import librosa
    a = run(y, size); ks = list(a)
    S = {k: librosa.stft(a[k], n_fft=4096, hop_length=1024) for k in ks}
    M = librosa.stft(y, n_fft=4096, hop_length=1024)
    P = {k: np.abs(S[k])**2 for k in ks}; tot = sum(P.values()) + 1e-10
    R = M - sum(S.values())
    return {k: librosa.istft(S[k] + R * P[k]/tot, hop_length=1024, length=y.shape[1]) for k in ks}
@variant
def wiener(y, size):      # one-iteration soft-mask re-estimate from the model's own estimates (Open-Unmix style, power 2)
    import librosa
    a = run(y, size); ks = list(a)
    M = librosa.stft(y, n_fft=4096, hop_length=1024)
    P = {k: np.abs(librosa.stft(a[k], n_fft=4096, hop_length=1024))**2 for k in ks}; tot = sum(P.values()) + 1e-10
    return {k: librosa.istft(M * P[k]/tot, hop_length=1024, length=y.shape[1]) for k in ks}
@variant
def ens(y, size):
    a = run(y, 'small'); b = run(y, 'large'); return {k: (a[k] + b[k]) / 2 for k in a}
@variant
def pick(y, size):
    a = run(y, 'small'); b = run(y, 'large'); o = dict(b); o['bass'] = a['bass']
    o['other'] = b['other'] + (b['bass'] - a['bass'])   # keep the sum equal to the large model's sum
    return o
@variant
def ov50(y, size):
    f = scnet.CHUNK // 2
    scnet.chunk_starts.__defaults__ = (scnet.CHUNK, f); scnet.chunk_window.__defaults__ = (f,)
    return run(y, size)
if __name__ == '__main__':
    v = sys.argv[1]; size = sys.argv[2] if len(sys.argv) > 2 else 'small'
    res = []
    for d in SONGS:
        s = load_song(d); t = time.time()
        est = VARIANTS[v](s['mixture'], size); el = time.time() - t
        r = {k: round(chunk_sdr(s[k], est[k]), 2) for k in ('drums','bass','other','vocals')}
        r['secs'] = round(el, 1); res.append(r); print(os.path.basename(d), r, flush=True)
    print('MEAN', v, size, {k: round(float(np.nanmean([r[k] for r in res])), 2) for k in res[0]})
