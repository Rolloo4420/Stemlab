import sys, os, json, time, numpy as np
sys.path.insert(0,'/home/user/eval'); from common import *; import run_eval, keyv2
from app import analysis as A, scnet
ds, out, step = sys.argv[1], sys.argv[2], int(sys.argv[3])
its = [i for i in run_eval.items(ds) if i[1]][::step]
model = scnet.load('small')
done = {json.loads(l)['path'] for l in open(out)} if os.path.exists(out) else set()
f = open(out, 'a')
for path, lbl, _ in its:
    if path in done: continue
    try: y = load44(path)
    except Exception: continue
    st = scnet.separate(y, 'small', lambda *a: None, model=model)
    m = lambda a: A.mark22(A._mono22(a))
    harm = m(st['bass'] + st['other'] + st['vocals']); drums = m(st['drums']); bass = m(st['bass'])
    chord_src = m(st['bass'] + st['other']); mix = m(y)
    r = {'path': path, 'ref': lbl}
    old = A.analyze_key(harm); tempo = A.analyze_tempo(drums, mix, 0.0)
    ch = A.analyze_chords(chord_src, bass, tempo['grid'], len(mix)/22050)
    r['old_chroma'] = old['name']; r['old'] = A.resolve_key(old, ch.get('bass_pcs'), ch)['name']
    t = time.time(); r['new'], s = keyv2.key_v2(harm); r['new_secs'] = round(time.time()-t, 2)
    r['new_hpss'], _ = keyv2.key_v2(harm, True)
    r['new_mixhpss'], _ = keyv2.key_v2(mix, True)
    # new + the existing bass/chord-root resolver
    A_cands = sorted(range(24), key=lambda i: -s[i])[:4]
    k = A.key_info(A_cands[0] % 12, A_cands[0] >= 12)
    k['candidates'] = [{'name': A.key_name(i % 12, i >= 12), 'tonic': A.NOTE_NAMES[i % 12], 'mode': 'minor' if i >= 12 else 'major', 'pc': i % 12, 'correlation': round(float(s[i]) / 10, 3)} for i in A_cands]
    k['uncertain'] = bool(s[A_cands[0]] - s[A_cands[1]] < 1.0); k['confidence'] = 0.5
    r['new_resolve'] = A.resolve_key(k, ch.get('bass_pcs'), ch)['name']
    f.write(json.dumps(r) + '\n'); f.flush()
