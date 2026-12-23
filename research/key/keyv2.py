"""Prototype of the new key detector (what the app will ship)."""
import json, numpy as np, librosa
from scipy.ndimage import uniform_filter1d
TPL = json.load(open('/home/user/eval/key_templates.json'))
NOTES = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
def zs(x): return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-9)
def chroma_v2(y22, hpss=False):
    if hpss: y22 = librosa.effects.harmonic(y22, margin=2.0)
    X = np.abs(librosa.cqt(y22, sr=22050, hop_length=2048, fmin=librosa.note_to_hz('C1'), n_bins=252, bins_per_octave=36))
    X = X[36:]                                             # C2 .. B7
    X = np.log1p(1000 * X / (X.max() + 1e-9))
    X = np.maximum(X - uniform_filter1d(X, 36, axis=0), 0)
    k = int(np.argmax(X.sum(1).reshape(-1, 3).sum(0)))
    X = np.roll(X, 1 - k, axis=0)
    c = X.reshape(-1, 12, 3, X.shape[1]).sum(0).sum(1)
    w = c.sum(0)
    c = (c * w).sum(1)
    return c / (c.sum() + 1e-9)
def scores(c):
    R = zs(np.stack([np.roll(c, -k) for k in range(12)]))
    return np.concatenate([R @ np.array(TPL['major']), R @ np.array(TPL['minor']) + TPL['minor_bias']])
def key_v2(y22, hpss=False):
    s = scores(chroma_v2(y22, hpss)); i = int(np.argmax(s))
    return NOTES[i % 12] + (' minor' if i >= 12 else ' major'), s
