"""Usage: run_eval.py gs|gtzan out.tsv [limit]  -- runs StemLab's key + tempo analysis on full mixes."""
import sys, os, time, json
sys.path.insert(0, '/home/user/eval')
from common import *
from concurrent.futures import ProcessPoolExecutor
D = '/home/user/data'
def items(ds):
    out = []
    if ds == 'gs':
        for line in open(f'{D}/gs_labels.tsv'):
            n, l = line.rstrip('\n').split('\t'); out.append((f'{D}/gsaudio/{n}', l, None))
    else:
        for g in sorted(os.listdir(f'{D}/genres')):
            for f in sorted(os.listdir(f'{D}/genres/{g}')):
                b = f[:-4]
                kf = f'{D}/gtzan_key/gtzan_key/genres/{g}/{b}.lerch.txt'
                tf = f'{D}/gtzan_tempo_beat/tempo/gtzan_{g}_{b.split(".")[1]}.bpm'
                k = int(open(kf).read().strip()) if os.path.exists(kf) else -1
                lbl = None
                if k >= 0:
                    names = ['A','A#','B','C','C#','D','D#','E','F','F#','G','G#']
                    lbl = names[k % 12] + (' minor' if k >= 12 else ' major')
                t = float(open(tf).read().split()[0]) if os.path.exists(tf) else None
                out.append((f'{D}/genres/{g}/{f}', lbl, t))
    return out
def one(it):
    import numpy as np
    from app import analysis as A
    path, lbl, tref = it
    try:
        y = load44(path)
    except Exception as e:
        return dict(path=path, err=str(e))
    t = time.time()
    y22 = A.mark22(A._mono22(y))
    res = dict(path=path, ref=lbl, tref=tref)
    tempo = A.analyze_tempo(y22, y22, 0.0)
    res['bpm'] = tempo['bpm']
    key = A.analyze_key(y22)
    res['key_chroma'] = key['name']
    try:
        bass = A.mark22(librosa.effects.preemphasis(y22, coef=0) if False else y22)
        import scipy.signal as ss
        sos = ss.butter(4, 250, 'low', fs=22050, output='sos')
        bass = A.mark22(ss.sosfilt(sos, y22).astype(np.float32))
        ch = A.analyze_chords(y22, bass, tempo['grid'], len(y22)/22050)
        k2 = A.resolve_key(key, ch.get('bass_pcs'), ch)
        res['key'] = k2['name']
    except Exception as e:
        res['key'] = key['name']; res['chord_err'] = str(e)[:200]
    res['secs'] = round(time.time() - t, 1)
    return res
if __name__ == '__main__':
    ds, out = sys.argv[1], sys.argv[2]
    its = items(ds)
    if len(sys.argv) > 3: its = its[:: max(1, len(its)//int(sys.argv[3]))]
    with ProcessPoolExecutor(int(os.environ.get("NW","3"))) as ex, open(out, 'w') as f:
        for r in ex.map(one, its):
            f.write(json.dumps(r) + '\n'); f.flush()
