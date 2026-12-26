import sys, pickle, numpy as np, itertools
sys.path.insert(0,'/home/user/stemlab')
from app import analysis as A
data = pickle.load(open('/home/user/data/tempofeat.pkl','rb'))
def acc(b, t): return abs(b/t-1) <= 0.04
def run(params, idx=None):
    ok=[];dbl=0;half=0
    for i,(p,t,o,lo,bt) in enumerate(data):
        if idx is not None and i not in idx: continue
        A.TEMPO_PRIOR_BPM, A.TEMPO_PRIOR_OCTAVES, A.TEMPO_KEEP = params[:3]
        env = o if params[3]==0 else (o/(o.max()+1e-9) + params[3]*lo/(lo.max()+1e-9))
        b = A.choose_tempo(env, bt)
        ok.append(acc(b,t)); dbl+=acc(b,2*t); half+=acc(b,t/2)
    return np.mean(ok), dbl, half
print('baseline', run((115.0,1.2,1.2,0)))
res=[]
for c in (95,105,115,125):
  for w in (0.6,0.9,1.2):
    for k in (1.0,1.2):
      for a in (0, 0.5, 1.0):
        r=run((c,w,k,a)); res.append((r[0],(c,w,k,a),r)); print((c,w,k,a), r, flush=True)
res.sort(reverse=True); print('BEST', res[:5])
