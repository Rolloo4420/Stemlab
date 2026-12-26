import sys, numpy as np
sys.path.insert(0,'/home/user/eval'); import keyexp2 as K
cfg={'comp':1000}
G=K.load('/home/user/data/feat11/gsaudio_*.npz','H',cfg); Z=K.load('/home/user/data/feat11/genres_*.npz','H',cfg)
T=np.concatenate([G[0],Z[0]]);Y=G[2]+Z[2]; B=np.ones_like(T)/12+1e-6*np.random.default_rng(0).random(T.shape)
rng=np.random.default_rng(0); fold=rng.integers(0,5,len(Y)); P=np.zeros((len(Y),24))
for f in range(5):
    tr=fold!=f; W,b=K.train(T[tr],B[tr],[Y[i] for i in np.where(tr)[0]])
    s=K.apply(W,b,T[~tr],B[~tr]); s-=s.max(1,keepdims=True); p=np.exp(s); p/=p.sum(1,keepdims=True); P[~tr]=p
y=np.array([pc+12*m for pc,m in Y]); top=P.max(1); ok=P.argmax(1)==y
for lo,hi in ((0,.2),(.2,.3),(.3,.4),(.4,.5),(.5,.6),(.6,.8),(.8,1.01)):
    s=(top>=lo)&(top<hi); print('p in [%.1f,%.1f): n=%d acc=%.2f'%(lo,hi,s.sum(),ok[s].mean() if s.any() else 0))
# is the truth in the top 3?
r=np.argsort(-P,1); print('top2 %.3f top3 %.3f'%(np.mean([y[i] in r[i,:2] for i in range(len(y))]),np.mean([y[i] in r[i,:3] for i in range(len(y))])))
