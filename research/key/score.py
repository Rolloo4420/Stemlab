import sys, json
sys.path.insert(0,'/home/user/eval')
from common import parse, mirex
from collections import Counter
for fn in sys.argv[1:]:
    rows=[json.loads(l) for l in open(fn)]
    for field in ('key_chroma','key'):
        sc=[];cats=Counter()
        for r in rows:
            if not r.get('ref') or not r.get(field) or r[field]=='unknown': continue
            s,c=mirex(parse(r[field]),parse(r['ref'])); sc.append(s); cats[c]+=1
        if sc: print(fn, field, 'n=%d mirex=%.3f'%(len(sc),sum(sc)/len(sc)), dict(cats))
    t=[r for r in rows if r.get('tref') and r.get('bpm')]
    if t:
        a1=sum(abs(r['bpm']/r['tref']-1)<=0.04 for r in t)/len(t)
        a2=sum(any(abs(r['bpm']/(r['tref']*m)-1)<=0.04 for m in (1,2,0.5,3,1/3)) for r in t)/len(t)
        dbl=sum(abs(r['bpm']/(r['tref']*2)-1)<=0.04 for r in t); half=sum(abs(r['bpm']/(r['tref']/2)-1)<=0.04 for r in t)
        print(fn,'tempo n=%d acc1=%.3f acc2=%.3f doubled=%d halved=%d'%(len(t),a1,a2,dbl,half))
    print(fn,'avg secs', sum(r.get('secs',0) for r in rows)/max(1,len(rows)))
