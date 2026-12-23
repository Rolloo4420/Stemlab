import sys, glob, numpy as np
sys.path.insert(0,'/home/user/eval'); from common import parse, mirex
from keyexp import P, chroma
from scipy.ndimage import uniform_filter1d
def feats(X, cfg):
    t = chroma(X, lo_oct=cfg.get('tlo',1), hi_oct=7, comp=cfg.get('comp',100), whiten=True, wpow=cfg.get('wpow',2.0))
    b = chroma(X, lo_oct=0, hi_oct=cfg.get('bhi',2), comp=cfg.get('comp',100), whiten=False, wpow=cfg.get('wpow',2.0))
    return t/ (t.sum()+1e-9), b/(b.sum()+1e-9)
def load(pat, src='H', cfg={}):
    T,B,Y,names=[],[],[],[]
    for f in sorted(glob.glob(pat)):
        z=np.load(f); r=str(z['ref'])
        if not r: continue
        t,b=feats(z[src].astype(np.float32), cfg); T.append(t);B.append(b);Y.append(parse(r));names.append(f)
    return np.array(T),np.array(B),Y,names
def rot(x):   # (n,12) -> (n,12 tonics,12): x rolled so that index 0 = candidate tonic
    return np.stack([np.roll(x, -k, axis=1) for k in range(12)], axis=1)
def zs(x): return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True)+1e-9)
def score_profile(T,B,prof,lam=0.0,bprof=None):
    M,m=(zs(np.array(p,float)) for p in P[prof]); R=zs(rot(T)); s=np.concatenate([R@M/12, R@m/12],1)
    if lam:
        Rb=rot(B)
        if bprof is None: bt = Rb[:,:,0]   # bass share on tonic
        else: bt = None
        s = s + lam*np.concatenate([Rb@bprof[0], Rb@bprof[1]],1)
    return s
def pick(s): i=s.argmax(1); return [(int(k%12), bool(k>=12)) for k in i]
def ev(est, Y): sc=[mirex(e,y) for e,y in zip(est,Y)]; return np.mean([a for a,_ in sc]), np.mean([c=='correct' for _,c in sc]), {c:sum(1 for _,cc in sc if cc==c) for c in ('relative','parallel','fifth','other')}
# learned templates: s_k = Wt[mode]·rot(T)[tonic] + Wb[mode]·rot(B)[tonic]
def train(T,B,Y,l2=1e-3,iters=600,lr=0.5):
    RT,RB=zs(rot(T)),zs(rot(B)); n=len(Y)
    y=np.array([pc+12*mn for pc,mn in Y])
    W=np.zeros((2,2,12)); W[0,0]=zs(np.array(P['temp'][0]));W[1,0]=zs(np.array(P['temp'][1]))
    W*=0.1; bias=np.zeros(2)
    for it in range(iters):
        s=np.concatenate([RT@W[0,0]+RB@W[0,1]+bias[0], RT@W[1,0]+RB@W[1,1]+bias[1]],1)
        s-=s.max(1,keepdims=True); p=np.exp(s); p/=p.sum(1,keepdims=True)
        g=p.copy(); g[np.arange(n),y]-=1; g/=n
        gW=np.zeros_like(W)
        for md in (0,1):
            gg=g[:,12*md:12*md+12]
            gW[md,0]=np.einsum('nk,nkj->j',gg,RT); gW[md,1]=np.einsum('nk,nkj->j',gg,RB)
            bias[md]-=lr*gg.sum()
        W-=lr*(gW+l2*W)
    return W,bias
def apply(W,bias,T,B):
    RT,RB=zs(rot(T)),zs(rot(B))
    return np.concatenate([RT@W[0,0]+RB@W[0,1]+bias[0], RT@W[1,0]+RB@W[1,1]+bias[1]],1)
if __name__=='__main__':
    for src in ('H','C'):
      for cfg in ({}, {'tlo':2}, {'bhi':3}, {'comp':1000}):
        G=load('/home/user/data/feat/gsaudio_*.npz',src,cfg); Z=load('/home/user/data/feat/genres_*.npz',src,cfg)
        out=[]
        for prof in ('temp','shaath','edma','bgate','krum'):
            for lam in (0,):
                out.append((prof, ev(pick(score_profile(G[0],G[1],prof)),G[2])[0], ev(pick(score_profile(Z[0],Z[1],prof)),Z[2])[0]))
        W,b=train(Z[0],Z[1],Z[2]); a=ev(pick(apply(W,b,G[0],G[1])),G[2])
        W2,b2=train(G[0],G[1],G[2]); c=ev(pick(apply(W2,b2,Z[0],Z[1])),Z[2])
        # pooled 5-fold
        T=np.concatenate([G[0],Z[0]]);B=np.concatenate([G[1],Z[1]]);Y=G[2]+Z[2]; ng=len(G[2])
        rng=np.random.default_rng(0); fold=rng.integers(0,5,len(Y)); est=[None]*len(Y)
        for f in range(5):
            tr=fold!=f; W3,b3=train(T[tr],B[tr],[Y[i] for i in np.where(tr)[0]])
            for i,e in zip(np.where(~tr)[0], pick(apply(W3,b3,T[~tr],B[~tr]))): est[i]=e
        cvg=ev(est[:ng],Y[:ng]); cvz=ev(est[ng:],Y[ng:])
        print(src,cfg,'profiles(gs,gtzan):',[(p,round(x,3),round(y,3)) for p,x,y in out])
        print('   learned gtzan->gs %.3f acc %.3f %s | gs->gtzan %.3f | pooledCV gs %.3f acc %.3f %s gtzan %.3f acc %.3f'%(a[0],a[1],a[2],c[0],cvg[0],cvg[1],cvg[2],cvz[0],cvz[1]), flush=True)
