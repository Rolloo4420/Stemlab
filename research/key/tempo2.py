import sys, pickle, json, numpy as np
data = pickle.load(open('/home/user/data/tempofeat.pkl','rb'))
base = {r['path']: r['bpm'] for r in map(json.loads, open('/home/user/eval/base_gtzan.jsonl')) if 'bpm' in r}
FPS = 22050/512
def acf(o):
    x = o - o.mean(); n=len(x); f=np.fft.rfft(x,2*n); ac=np.fft.irfft(f*np.conj(f))[:n]/np.arange(n,0,-1); return ac/ac[0]
def at(ac, bpm, beats):
    lag = 60/bpm*FPS*beats; lo,hi=int(lag*0.97),int(np.ceil(lag*1.03))+1
    return float(ac[lo:hi].max()) if hi < len(ac) else 0.0
def feats(o, lo, c):
    a, al = acf(o), acf(lo)
    f=[np.log2(c/115), (np.log2(c/115))**2]
    for ac in (a, al):
        f += [at(ac,c,0.5), at(ac,c,1), at(ac,c,2), at(ac,c,4), at(ac,c,1.5)]
    peaks = (np.diff(np.sign(np.diff(o)))<0).sum()/ (len(o)/FPS)
    f += [np.log(peaks+1e-3), np.log((lo**2).mean()/((o**2).mean()+1e-9)+1e-9)]
    return f
X=[];Y=[];C=[];T=[]
for p,t,o,lo,bt in data:
    c = base[p]
    cands = [c/2, c, c*2]
    lab = [abs(x/t-1)<=0.04 for x in cands]
    for j,x in enumerate(cands):
        X.append(feats(o,lo,x)+[j==0, j==2]); Y.append(lab[j])
    C.append(cands); T.append(t)
X=np.array(X,float); Y=np.array(Y,float); n=len(T)
X=(X-X.mean(0))/(X.std(0)+1e-9)
def fit(X,Y,l2=1e-2,it=2000,lr=0.3):
    w=np.zeros(X.shape[1]+1); Xb=np.c_[X,np.ones(len(X))]
    for _ in range(it):
        p=1/(1+np.exp(-Xb@w)); w-=lr*(Xb.T@(p-Y)/len(Y)+l2*np.r_[w[:-1],0])
    return w
rng=np.random.default_rng(1); fold=rng.integers(0,5,n); hit=0; d=h=0
for f in range(5):
    tr=np.repeat(fold!=f,3); w=fit(X[tr],Y[tr])
    for i in np.where(fold==f)[0]:
        s=np.c_[X[3*i:3*i+3],np.ones(3)]@w; b=C[i][int(np.argmax(s))]
        hit+=abs(b/T[i]-1)<=0.04; d+=abs(b/T[i]-2)<=0.08; h+=abs(b/T[i]-0.5)<=0.02
print('CV acc1 %.3f doubled %d halved %d'%(hit/n,d,h), 'baseline', np.mean([abs(C[i][1]/T[i]-1)<=0.04 for i in range(n)]))
w=fit(X,Y); print('weights', np.round(w,2).tolist())
