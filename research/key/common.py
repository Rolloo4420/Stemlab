import sys, os, numpy as np, soundfile as sf, librosa
sys.path.insert(0, os.environ.get('STEMLAB', '/home/user/stemlab'))
NOTES = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
ENH = {'Db':'C#','Eb':'D#','Gb':'F#','Ab':'G#','Bb':'A#','Cb':'B','Fb':'E','E#':'F','B#':'C'}
def parse(lbl):
    lbl = lbl.strip().replace('\t',' ')
    t, m = lbl.split()[:2]
    t = ENH.get(t, t)
    return NOTES.index(t), m.lower().startswith('min')
def mirex(est, ref):
    (p, mi), (q, mr) = est, ref
    if est == ref: return 1.0, 'correct'
    if mi == mr and ((p - q) % 12 in (5, 7)): return 0.5, 'fifth'
    if mi != mr:
        if mr and not mi and (p - q) % 12 == 3: return 0.3, 'relative'
        if not mr and mi and (q - p) % 12 == 3: return 0.3, 'relative'
        if p == q: return 0.2, 'parallel'
    return 0.0, 'other'
def load44(path, maxs=None):
    y, sr = sf.read(path, dtype='float32', always_2d=True)
    y = y.T
    if y.shape[0] == 1: y = np.vstack([y, y])
    if sr != 44100: y = librosa.resample(y, orig_sr=sr, target_sr=44100)
    if maxs: y = y[:, :int(maxs*44100)]
    return y
