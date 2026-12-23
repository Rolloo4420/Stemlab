import sys, numpy as np
sys.path.insert(0,'/home/user/eval'); import keyexp2 as K
cfg={'comp':1000}
G=K.load('/home/user/data/feat11/gsaudio_*.npz','H',cfg); Z=K.load('/home/user/data/feat11/genres_*.npz','H',cfg)
T=np.concatenate([G[0],Z[0]]);B=np.concatenate([G[1],Z[1]]);Y=G[2]+Z[2]; ng=len(G[2])
for name,Bv,nobias in (('treble+bass',B,False),('treble only',np.ones_like(B)/12+1e-6*np.random.default_rng(0).random(B.shape),False),('treble+bass, no mode bias',B,True)):
    rng=np.random.default_rng(0); fold=rng.integers(0,5,len(Y)); est=[None]*len(Y)
    for f in range(5):
        tr=fold!=f; W,b=K.train(T[tr],Bv[tr],[Y[i] for i in np.where(tr)[0]])
        if nobias: b=b*0
        for i,e in zip(np.where(~tr)[0], K.pick(K.apply(W,b,T[~tr],Bv[~tr]))): est[i]=e
    g=K.ev(est[:ng],Y[:ng]); z=K.ev(est[ng:],Y[ng:])
    print(name,'GS %.3f acc %.3f'%g[:2], g[2],'GTZAN %.3f acc %.3f'%z[:2], z[2], 'pred minor share GTZAN %.2f (true %.2f)'%(np.mean([e[1] for e in est[ng:]]),np.mean([y[1] for y in Y[ng:]])))
