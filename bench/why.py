"""Why the benchmark warns or not: for each hidden person, how far each step of the chain gets.
python bench/why.py"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); import av2_bench as B

steps = dict(events=0, hidden_stretch=0, shadow_near=0, marked_hidden=0, pixel_mover=0, walker=0, mirror_shadow=0)
dist = []
for w in B.windows():
    if w['track'] is None: continue
    out = [json.loads(l) for l in open(f"{B.OUT}/replay/{w['log'][:8]}_{w['appear_ns']}.jsonl")]
    ann = pd.read_feather(f"{B.ROOT}/{w['log']}/annotations.feather"); cams = B.cameras(w['log'])
    mine = ann[ann.track_uuid == w['track']].sort_values('timestamp_ns'); steps['events'] += 1
    got = dict.fromkeys(('hidden_stretch', 'shadow_near', 'marked_hidden', 'pixel_mover', 'walker', 'mirror_shadow'), False)
    for f in reversed([f for f in out if f['t'] < w['appear_ns']]):
        a = mine.iloc[(mine.timestamp_ns - f['t']).abs().argmin()]
        fr = ann[ann.timestamp_ns == a.timestamp_ns]
        block = [r for r in fr.itertuples() if r.category in B.VEHICLES]
        if 'visible' in [B.visibility(c, a, block) for c in cams.values()]: break
        got['hidden_stretch'] = True; dist.append(np.hypot(a.tx_m, a.ty_m))
        for s in f['shadows']:
            p = np.array(s['points'])
            got['mirror_shadow'] |= bool(np.hypot(p[:, 0] - a.tx_m, p[:, 1] + a.ty_m).min() < B.MATCH_M)
            if np.hypot(p[:, 0] - a.tx_m, p[:, 1] - a.ty_m).min() < B.MATCH_M:
                got['shadow_near'] = True; got['marked_hidden'] |= s['hidden']; got['pixel_mover'] |= s['mover']
        got['walker'] |= any(t['walker'] and np.hypot(t['y'] - a.tx_m, -t['x'] - a.ty_m) < B.MATCH_M for t in f['tracks'])
    for k, v in got.items(): steps[k] += v
print(steps); print('distance while hidden: median %.0f m, 10-90%% %.0f-%.0f m' % (np.median(dist), *np.percentile(dist, [10, 90])))
