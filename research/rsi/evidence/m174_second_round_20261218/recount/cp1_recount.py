#!/usr/bin/env python3
"""Separate raw recount of M174 CP1 (no project imports): hits = committed life losses (bomb/phase<j>.json), alive = steps with alive true
(steps/phase<j>.steps.jsonl.gz), pooled over the three lineages; ARM = M174's phases 240..251, REF = SAFE-215's phases 204..215; also per 12 phases
and the death-bomb requests per 12 phases (db/phase<j>.json). Run from research/rsi: python3 evidence/m174_second_round_20261218/recount/cp1_recount.py"""
import gzip
import json
import pathlib

R = pathlib.Path('fanout/results')
P = (48500, 48600, 48700)


def chain(job, p, who):
    return R / job / f'train-safe-{p}' / f'{who}_safe_of_{p}'


def phase(c, j):
    alive = sum(1 for line in gzip.open(c / 'steps' / f'phase{j}.steps.jsonl.gz', 'rt') if json.loads(line)['alive'])
    hits = len(json.loads((c / 'bomb' / f'phase{j}.json').read_text()).get('life_losses', []))
    db = json.loads((c / 'db' / f'phase{j}.json').read_text())
    return alive, hits, db


def pooled(job, who, js):
    a = h = 0
    for p in P:
        for j in js:
            x, y, _ = phase(chain(job, p, who), j)
            a, h = a + x, h + y
    return {'alive': a, 'hits': h, 'per_1000': round(1000 * h / a, 6)}


arm = pooled('m174-train-20261218', 'm174', range(240, 252))
ref = pooled('m169-train-20261218', 'm169', range(204, 216))
out = {'arm_240_251': arm, 'ref_204_215': ref, 'ratio': round(arm['per_1000'] / ref['per_1000'], 6), 'bar_per_1000': round(0.95 * ref['per_1000'], 6),
       'pass_rate_part': arm['per_1000'] <= 0.95 * ref['per_1000'], 'by_12': {}}
for lo in (216, 228, 240):
    js = range(lo, lo + 12)
    d = pooled('m174-train-20261218', 'm174', js)
    req = sum(len(phase(chain('m174-train-20261218', p, 'm174'), j)[2]['requests']) for p in P for j in js)
    out['by_12'][f'{lo}-{lo + 11}'] = dict(d, death_bomb_requests=req)
print(json.dumps(out, indent=1))
