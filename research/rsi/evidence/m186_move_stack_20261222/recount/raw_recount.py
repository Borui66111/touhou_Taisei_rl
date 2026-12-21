#!/usr/bin/env python3
"""M186: a separate recount of the gate and the final from the raw committed episode records (stdlib only, no project imports). Committed before the first counted game.

 gate   <evidence>/gate/<row>/m186_move_move_of_<p>/bomb/<seed>.json, rows S6H 182496-182511, S6L 182512-182527 (cap 40,000), against M173's committed SAFE-215
        games on the same seeds (evidence/m173_stack_base_20261218/cp1/<row>/m173_safe_safe215_of_<p>/bomb/<seed>.json).
 final  <evidence>/final/<row>/m186_{safe_safe215,move_move}_of_<p>/bomb/<seed>.json, S6H 182856-182879, S6L 182880-182903 (40,000), S5L 182904-182911,
        S5H 182912-182919 (30,000).
clear = the report's `cleared` (the driver also requires every clear to be genuine); value = the record's value20 (cap if cleared, else alive frames).
D = MOVE - SAFE clears on the primary rows; R = mean over the primary rows of (sum MOVE values / sum SAFE values); guard D on S5L + S5H; D by lineage.
gate PASS iff D >= 5 and R >= 1; final SUPPORTED iff D >= 12, R >= 1.03, guard D >= -3, every lineage D >= -3 (replays and genuineness are not part of this
recount); FALSIFIED iff D <= 0 or R < 1. Usage: python3 raw_recount.py gate|final [--evidence DIR] [--m173 DIR]"""
import argparse
import json
import pathlib
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve()
P = (48500, 48600, 48700)
GATE = {'s6h': range(182496, 182512), 's6l': range(182512, 182528)}
FINAL = {'s6h': range(182856, 182880), 's6l': range(182880, 182904), 's5l': range(182904, 182912), 's5h': range(182912, 182920)}
CAP = {'s6h': 40000, 's6l': 40000, 's5l': 30000, 's5h': 30000}
PRE = {'move': 'm186_move_move_of_', 'safe': 'm186_safe_safe215_of_', 'm173': 'm173_safe_safe215_of_'}


def one(root, pre, g, p, s, task):
    f = root / g / f'{pre}{p}' / 'bomb' / f'{s}.json'
    e = json.loads(f.read_text())
    if e['seed'] != s or e['cand'] != f'{pre}{p}' or e['task'] != task or e['cap'] != CAP[g]:
        raise SystemExit(f'record mismatch: {f}')
    return bool(e['report']['cleared']), int(e['value20'])


def contrast(a, b, rows):
    """a / b = {(row, lineage, seed): (clear, value)}."""
    out = {}
    for g in rows:
        ks = sorted(k for k in a if k[0] == g)
        out[g] = {'D': sum(a[k][0] for k in ks) - sum(b[k][0] for k in ks), 'ratio': Fraction(sum(a[k][1] for k in ks), sum(b[k][1] for k in ks)),
                  'clears': [sum(a[k][0] for k in ks), sum(b[k][0] for k in ks)]}
    d = sum(x['D'] for x in out.values())
    r = sum((x['ratio'] for x in out.values()), Fraction(0)) / len(out)
    lin = {str(p): sum(a[k][0] - b[k][0] for k in a if k[0] in rows and k[1] == p) for p in P}
    return {'D': d, 'R': float(r), 'R_exact': str(r), 'rows': {g: {**x, 'ratio': float(x['ratio'])} for g, x in out.items()}, 'D_by_lineage': lin}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['gate', 'final'])
    ap.add_argument('--evidence', default=str(HERE.parents[1]))
    ap.add_argument('--m173', default=str(HERE.parents[2] / 'm173_stack_base_20261218' / 'cp1'))
    a = ap.parse_args()
    ev = pathlib.Path(a.evidence)
    if a.what == 'gate':
        mv = {(g, p, s): one(ev / 'gate', PRE['move'], g, p, s, 'M186') for g, ss in GATE.items() for p in P for s in ss}
        sf = {(g, p, s): one(pathlib.Path(a.m173), PRE['m173'], g, p, s, 'M173') for g, ss in GATE.items() for p in P for s in ss}
        m = contrast(mv, sf, list(GATE))
        m['verdict'] = 'PASS' if m['D'] >= 5 and Fraction(m['R_exact']) >= 1 else 'MISS'
    else:
        mv = {(g, p, s): one(ev / 'final', PRE['move'], g, p, s, 'M186') for g, ss in FINAL.items() for p in P for s in ss}
        sf = {(g, p, s): one(ev / 'final', PRE['safe'], g, p, s, 'M186') for g, ss in FINAL.items() for p in P for s in ss}
        m = contrast(mv, sf, ['s6h', 's6l'])
        m['guard'] = contrast(mv, sf, ['s5l', 's5h'])
        r = Fraction(m['R_exact'])
        ok = m['D'] >= 12 and r >= Fraction(103, 100) and m['guard']['D'] >= -3 and all(x >= -3 for x in m['D_by_lineage'].values())
        m['verdict'] = 'FALSIFIED' if m['D'] <= 0 or r < 1 else 'SUPPORTED (replays and genuineness not checked here)' if ok else 'INDETERMINATE'
    print(json.dumps(m, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
