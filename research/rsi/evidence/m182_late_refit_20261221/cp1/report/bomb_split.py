#!/usr/bin/env python3
"""M182 CP1, POST HOC report (written after the verdict was read; no criterion): are the fewer hits of MOVE paid for with Bombs cast before a hit?

Reads the collected CP1 games only. saved = Bomb accepted in the death-bomb window (window_anatomy); proactive = every other confirmed Bomb. Usage: python3 bomb_split.py > bomb_split.json"""
import collections
import json
import math
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1] / 'cp2'
t, won = collections.defaultdict(collections.Counter), {}
for f in sorted(ROOT.glob('*/*/learned/*.json')):
    if not re.fullmatch(r'\d+', f.stem):
        continue
    e, w = json.loads(f.read_text()), json.loads(f.with_suffix('.win.json').read_text())
    arm, p = e['cand'].split('_')[1], e['cand'].split('_')[-1]
    saved = sum(1 for a in e['window_anatomy'] if a['saved'])
    if len(w['bombs']) != e['report']['bombs_used'] or saved != e['bombs_accepted_window']:
        raise SystemExit(f'Bomb records disagree: {f}')
    x = {'games': 1, 'clears': int(e['cleared']), 'alive': e['report']['alive_frames'], 'hits': len(e['killers']), 'lives_lost': e['report']['deaths'], 'bombs': len(w['bombs']), 'death_bombs': saved}
    for k in ('all', e['row'], p):
        t[(k, arm)].update(x)
    won[(e['row'], arm, p, e['seed'])] = bool(e['cleared'] and e['genuine'])
out = {}
for (k, arm), c in sorted(t.items()):
    pro, al = c['bombs'] - c['death_bombs'], c['alive'] / 1000
    out.setdefault(k, {})[arm] = {**c, 'proactive_bombs': pro, 'per_1000_alive': {'hits': round(c['hits'] / al, 4), 'proactive_bombs': round(pro / al, 4), 'hits_plus_proactive': round((c['hits'] + pro) / al, 4),
                                                                                    'bombs': round(c['bombs'] / al, 4), 'lives_lost': round(c['lives_lost'] / al, 4)}}
paired = {}
for g in ('s4l', 's5n', 's5h', 's6e', 'all'):
    ks = [(r, p, s) for r, a, p, s in won if a == 'move' and g in ('all', r)]
    a = sum(won[(r, 'move', p, s)] and not won[(r, 'base', p, s)] for r, p, s in ks)
    b = sum(won[(r, 'base', p, s)] and not won[(r, 'move', p, s)] for r, p, s in ks)
    n = a + b
    paired[g] = {'only_move': a, 'only_base': b, 'sign_test_p': round(min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n), 5) if n else None}
print(json.dumps({'post_hoc': True, 'split': out, 'paired': paired, 's6e_move_clears': sorted([p, s] for (r, a, p, s), x in won.items() if (r, a) == ('s6e', 'move') and x)}, indent=1))
