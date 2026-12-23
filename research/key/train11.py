import sys, json, numpy as np
sys.path.insert(0,'/home/user/eval'); import keyexp2 as K
cfg={'comp':1000}
G=K.load('/home/user/data/feat11/gsaudio_*.npz','H',cfg); Z=K.load('/home/user/data/feat11/genres_*.npz','H',cfg)
T=np.concatenate([G[0],Z[0]]);Y=G[2]+Z[2]; B=np.ones_like(T)/12+1e-6*np.random.default_rng(0).random(T.shape)
W,b=K.train(T,B,Y)
json.dump({'major':W[0,0].round(5).tolist(),'minor':W[1,0].round(5).tolist(),'minor_bias':round(float(b[1]-b[0]),5),
 'trained_on':'GiantSteps key (200 EDM previews) + GTZAN (837 clips, Lerch key labels)','cv_mirex':'see research/key/README.md'}, open('key_templates11.json','w'))
print(open('key_templates11.json').read())
