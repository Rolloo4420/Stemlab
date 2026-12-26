"""Cache CQT (36 bins/oct, C1.., 7 oct, hop 2048 @22.05k) of mix and of HPSS-harmonic mix."""
import sys, os, numpy as np, librosa, json
sys.path.insert(0,'/home/user/eval'); from common import *
from concurrent.futures import ProcessPoolExecutor
import run_eval
OUT='/home/user/data/feat11'; os.makedirs(OUT, exist_ok=True)
def one(it):
    path, lbl, t = it
    name = path.replace('/home/user/data/','').replace('/','_')
    fn = f'{OUT}/{name}.npz'
    if os.path.exists(fn): return
    try: y = load44(path).mean(0)
    except Exception: return
    y = y; y = librosa.resample(librosa.resample(y, orig_sr=44100, target_sr=22050), orig_sr=22050, target_sr=11025, res_type='soxr_hq')
    yh = librosa.effects.harmonic(y, margin=2.0)
    kw = dict(sr=11025, hop_length=1024, fmin=librosa.note_to_hz('C1'), n_bins=36*7, bins_per_octave=36)
    H = np.abs(librosa.cqt(yh, **kw)).astype(np.float16)
    np.savez(fn, H=H, ref=lbl or '', tref=t or 0)
if __name__=='__main__':
    its = run_eval.items(sys.argv[1])
    with ProcessPoolExecutor(int(os.environ.get('NW','2'))) as ex: list(ex.map(one, its))
