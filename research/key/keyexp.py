import sys, glob, numpy as np, itertools
sys.path.insert(0,'/home/user/eval'); from common import parse, mirex
P = {
 'krum': ([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88],[6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17]),
 'temp': ([5.0,2.0,3.5,2.0,4.5,4.0,2.0,4.5,2.0,3.5,1.5,4.0],[5.0,2.0,3.5,4.5,2.0,4.0,2.0,4.5,3.5,2.0,1.5,4.0]),
 't05': ([0.748,0.060,0.488,0.082,0.67,0.46,0.096,0.715,0.104,0.366,0.057,0.4],[0.712,0.084,0.474,0.618,0.049,0.46,0.105,0.747,0.404,0.067,0.133,0.33]),
 'shaath': ([6.6,2.0,3.5,2.3,4.6,4.0,2.5,5.2,2.4,3.7,2.3,3.4],[6.5,2.7,3.5,5.4,2.6,3.5,2.5,5.2,4.0,2.7,4.3,3.2]),
 'edma': ([1.00,0.29,0.50,0.40,0.60,0.56,0.32,0.80,0.31,0.45,0.42,0.39],[1.00,0.31,0.44,0.58,0.33,0.49,0.29,0.78,0.43,0.29,0.53,0.32]),
 'bgate': ([1.00,0.00,0.42,0.00,0.53,0.37,0.00,0.77,0.00,0.38,0.21,0.30],[1.00,0.00,0.36,0.39,0.00,0.38,0.00,0.74,0.27,0.00,0.42,0.23]),
 'edmm': ([0.083]*12,[0.17235348,0.04,0.0761009,0.12,0.05621498,0.08527853,0.0497915,0.13451001,0.07458916,0.05003023,0.09187879,0.05545106]),
}
def load(pat):
    out=[]
    for f in sorted(glob.glob(pat)):
        z=np.load(f); r=str(z['ref'])
        if r: out.append((f, z['C'].astype(np.float32), z['H'].astype(np.float32), parse(r)))
    return out
def chroma(X, lo_oct=1, hi_oct=7, comp=None, whiten=False, frame_norm=False, tune=True, wpow=2.0):
    X = X[lo_oct*36:hi_oct*36]
    if comp: X = np.log1p(comp * X / (X.max()+1e-9))
    if whiten:
        from scipy.ndimage import uniform_filter1d
        X = np.maximum(X - uniform_filter1d(X, 36, axis=0), 0)
    if tune:
        s = X.sum(1).reshape(-1,3).sum(0); k = int(np.argmax(s))   # sub-bin with most energy = tuning
        X = np.roll(X, 2 if k == 2 else 1 - k, axis=0)
    c = X.reshape(-1, 12, 3, X.shape[1]).sum(axis=(0)) [:,1,:] if False else X.reshape(-1,12,3,X.shape[1]).sum(0).sum(1)
    if frame_norm:
        e = c.sum(0); keep = e > np.percentile(e, 10)
        c = c[:, keep] / (c[:, keep].max(0, keepdims=True) + 1e-9); return c.mean(1)
    w = c.sum(0) ** (wpow-1) if wpow != 1 else 1
    return (c * w).sum(1)
def keyscores(c, prof, method='corr'):
    M, m = (np.array(p, float) for p in P[prof])
    s = np.zeros(24)
    for pc in range(12):
        for j,(pr) in enumerate((M, m)):
            r = np.roll(pr, pc)
            s[pc + 12*j] = np.corrcoef(c, r)[0,1] if method=='corr' else c @ r / (np.linalg.norm(c)*np.linalg.norm(r))
    return s
def best(s): i=int(np.argmax(s)); return (i%12, i>=12)
def evaluate(data, fn):
    sc=[mirex(fn(d), d[3])[0] for d in data]; return np.mean(sc), np.mean([mirex(fn(d), d[3])[1]=='correct' for d in data])
if __name__=='__main__':
    data = load(sys.argv[1])
    print('n', len(data))
    for src in ('C','H'):
        for prof in P:
            for cfg in ({}, {'comp':100}, {'comp':100,'whiten':True}, {'frame_norm':True}, {'comp':1000,'whiten':True,'frame_norm':True}, {'lo_oct':2,'comp':100,'whiten':True}):
                fn = lambda d: best(keyscores(chroma(d[1] if src=='C' else d[2], **cfg), prof))
                m, a = evaluate(data, fn)
                print(src, prof, cfg, 'mirex %.3f acc %.3f'%(m,a), flush=True)
