#!/usr/bin/env python3
"""M189: a separate recount from the raw committed episode records (stdlib only, no project imports). Committed before the first counted game.

 HYB-STACK  <evidence>/final/<row>/m189_hyb_hybm_of_<p>/bomb/<seed>.json
 MOVE-stack and SAFE-stack (M186's committed games)  <m186>/final/<row>/m186_{move_move,safe_safe215}_of_<p>/bomb/<seed>.json
 rows S6H 182856-182879, S6L 182880-182903 (40,000), S5L 182904-182911, S5H 182912-182919 (30,000).
clear = the report's `cleared` (the driver also requires every clear to be genuine); value = the record's value20 (cap if cleared, else alive frames).
D = HYB - MOVE clears on the primary rows; R = mean over the primary rows of (sum HYB values / sum MOVE values); guard D on S5L + S5H; D by lineage (primary).
SUPPORTED iff D >= 10, R >= 1.02, guard D >= -3, every lineage D >= -3 (replays and genuineness are not part of this recount); FALSIFIED iff D <= 0 or R < 1.
Report: the same against SAFE. Usage: python3 raw_recount.py [--evidence DIR] [--m186 DIR]"""
import argparse
import json
import pathlib
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve()
P = (48500, 48600, 48700)
FINAL = {'s6h': range(182856, 182880), 's6l': range(182880, 182904), 's5l': range(182904, 182912), 's5h': range(182912, 182920)}
CAP = {'s6h': 40000, 's6l': 40000, 's5l': 30000, 's5h': 30000}
PRE = {'hyb': ('m189_hyb_hybm_of_', 'M189'), 'move': ('m186_move_move_of_', 'M186'), 'safe': ('m186_safe_safe215_of_', 'M186')}


def one(root, w, g, p, s):
    pre, task = PRE[w]
    f = root / 'final' / g / f'{pre}{p}' / 'bomb' / f'{s}.json'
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
    ap.add_argument('--evidence', default=str(HERE.parents[1]))
    ap.add_argument('--m186', default=str(HERE.parents[2] / 'm186_move_stack_20261222'))
    a = ap.parse_args()
    roots = {'hyb': pathlib.Path(a.evidence), 'move': pathlib.Path(a.m186), 'safe': pathlib.Path(a.m186)}
    g = {w: {(r, p, s): one(roots[w], w, r, p, s) for r, ss in FINAL.items() for p in P for s in ss} for w in PRE}
    m = contrast(g['hyb'], g['move'], ['s6h', 's6l'])
    m['guard'] = contrast(g['hyb'], g['move'], ['s5l', 's5h'])
    r = Fraction(m['R_exact'])
    ok = m['D'] >= 10 and r >= Fraction(102, 100) and m['guard']['D'] >= -3 and all(x >= -3 for x in m['D_by_lineage'].values())
    m['verdict'] = 'FALSIFIED' if m['D'] <= 0 or r < 1 else 'SUPPORTED (replays and genuineness not checked here)' if ok else 'INDETERMINATE'
    m['report_v_safe'] = {**contrast(g['hyb'], g['safe'], ['s6h', 's6l']), 'guard': contrast(g['hyb'], g['safe'], ['s5l', 's5h'])}
    m['clears'] = {w: sum(x[0] for x in v.values()) for w, v in g.items()}
    print(json.dumps(m, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
