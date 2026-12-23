import sys, json; sys.path.insert(0,'/home/user/eval'); from common import parse, mirex; from collections import Counter
for fn in sys.argv[1:]:
    rows=[json.loads(l) for l in open(fn)]
    for k in ('old_chroma','old','new','new_hpss','new_mixhpss','new_resolve'):
        sc=[mirex(parse(r[k]),parse(r['ref'])) for r in rows]
        print(fn,k,'n=%d mirex=%.3f correct=%.3f'%(len(sc),sum(a for a,_ in sc)/len(sc),sum(c=='correct' for _,c in sc)/len(sc)), dict(Counter(c for _,c in sc)))
