#!/usr/bin/env python3
"""M193: a separate recount from the raw committed episode records (stdlib only, no project imports). Committed before the first counted game.

 M193 arms (HYB-M in the stack with layers switched off)
      CP0 (S6H, three arms)       <evidence>/cp0/s6h/m193_<arm>_hybm_of_<p>/bomb/<seed>.json      arm = nodb | noh1 | nob
      CP1 (the chosen arm)        <evidence>/cp1/<row>/m193_<arm>_hybm_of_<p>/bomb/<seed>.json    rows S6L, S5L, S5H (S6H = that arm's CP0 games)
 comparators (never replayed)
      MOVE-stack, SAFE-stack      <m186>/final/<row>/m186_{move_move,safe_safe215}_of_<p>/bomb/<seed>.json
      HYB-stack, all layers on    <m189>/final/<row>/m189_hyb_hybm_of_<p>/bomb/<seed>.json
 rows S6H 182856-182879, S6L 182880-182903 (40,000), S5L 182904-182911, S5H 182912-182919 (30,000).
clear = the report's `cleared` (the driver also requires every clear to be genuine); value = the record's value20 (cap if cleared, else alive frames).
cp0: PASS for an arm iff its S6H clears >= MOVE's and its S6H value ratio >= 0.98; the chosen arm = most clears, then larger ratio, then nodb / noh1 / nob.
cp1: D = arm - MOVE clears on S6H + S6L; R = mean over those rows of (sum arm values / sum MOVE values); guard D on S5L + S5H; D by lineage (primary rows).
     SUPPORTED iff D >= 10, R >= 1.02, guard D >= -2, every lineage D >= -3 (replays and genuineness are not part of this recount);
     FALSIFIED iff D <= 0 or R < 1.  Report: the same against HYB and SAFE, and the S6L row alone.
Usage: python3 raw_recount.py cp0|cp1 [--evidence DIR] [--m186 DIR] [--m189 DIR] [--arm ARM]"""
import argparse
import json
import pathlib
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve()
P = (48500, 48600, 48700)
FINAL = {'s6h': range(182856, 182880), 's6l': range(182880, 182904), 's5l': range(182904, 182912), 's5h': range(182912, 182920)}
CAP = {'s6h': 40000, 's6l': 40000, 's5l': 30000, 's5h': 30000}
ARMS = ('nodb', 'noh1', 'nob')
PRE = {**{w: (f'm193_{w}_hybm_of_', 'M193') for w in ARMS}, 'move': ('m186_move_move_of_', 'M186'), 'safe': ('m186_safe_safe215_of_', 'M186'),
       'hyb': ('m189_hyb_hybm_of_', 'M189')}
PRIMARY, GUARDS, SCREEN = ['s6h', 's6l'], ['s5l', 's5h'], ['s6h']


def one(root, w, g, p, s, phase):
    pre, task = PRE[w]
    f = root / phase / g / f'{pre}{p}' / 'bomb' / f'{s}.json'
    e = json.loads(f.read_text())
    if e['seed'] != s or e['cand'] != f'{pre}{p}' or e['task'] != task or e['cap'] != CAP[g]:
        raise SystemExit(f'record mismatch: {f}')
    return bool(e['report']['cleared']), int(e['value20'])


def games(root, w, rows, phase_of):
    return {(g, p, s): one(root, w, g, p, s, phase_of(g)) for g in rows for p in P for s in FINAL[g]}


def contrast(a, b, rows):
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
    ap.add_argument('phase', choices=('cp0', 'cp1'))
    ap.add_argument('--evidence', default=str(HERE.parents[1]))
    ap.add_argument('--m186', default=str(HERE.parents[2] / 'm186_move_stack_20261222'))
    ap.add_argument('--m189', default=str(HERE.parents[2] / 'm189_hyb_stack_20261222'))
    ap.add_argument('--arm', choices=ARMS)
    a = ap.parse_args()
    ev, r86, r89 = pathlib.Path(a.evidence), pathlib.Path(a.m186), pathlib.Path(a.m189)
    if a.phase == 'cp0':
        ref = {w: games(r86 if w != 'hyb' else r89, w, SCREEN, lambda g: 'final') for w in ('move', 'safe', 'hyb')}
        out, per = {'checkpoint': 'CP0'}, {}
        for w in ARMS:
            g = games(ev, w, SCREEN, lambda g: 'cp0')
            m = contrast(g, ref['move'], SCREEN)
            r = Fraction(m['R_exact'])
            per[w] = {**m, 'clears': sum(x[0] for x in g.values()), 'move_clears': sum(x[0] for x in ref['move'].values()),
                      'pass': sum(x[0] for x in g.values()) >= sum(x[0] for x in ref['move'].values()) and r >= Fraction(98, 100),
                      'v_hyb': contrast(g, ref['hyb'], SCREEN)['D'], 'v_safe': contrast(g, ref['safe'], SCREEN)['D']}
        ok = [w for w in ARMS if per[w]['pass']]
        out['per_arm'], out['passed'] = per, ok
        out['chosen_arm'] = max(ok, key=lambda w: (per[w]['clears'], Fraction(per[w]['R_exact']), -ARMS.index(w))) if ok else None
        out['verdict'] = 'PASS' if ok else 'MISS (H193 FALSIFIED at CP0)'
        print(json.dumps(out, indent=1, sort_keys=True))
        return
    w = a.arm
    if w is None:
        raise SystemExit('cp1 needs --arm')
    rows = PRIMARY + GUARDS
    g = games(ev, w, rows, lambda g: 'cp0' if g in SCREEN else 'cp1')
    ref = {k: games(r86 if k != 'hyb' else r89, k, rows, lambda g: 'final') for k in ('move', 'safe', 'hyb')}
    m = contrast(g, ref['move'], PRIMARY)
    m['guard'] = contrast(g, ref['move'], GUARDS)
    r = Fraction(m['R_exact'])
    ok = m['D'] >= 10 and r >= Fraction(102, 100) and m['guard']['D'] >= -2 and all(x >= -3 for x in m['D_by_lineage'].values())
    m.update(checkpoint='CP1', arm=w, verdict='FALSIFIED' if m['D'] <= 0 or r < 1 else 'SUPPORTED (replays and genuineness not checked here)' if ok else 'INDETERMINATE',
             report_v_hyb={**contrast(g, ref['hyb'], PRIMARY), 'guard': contrast(g, ref['hyb'], GUARDS)},
             report_v_safe={**contrast(g, ref['safe'], PRIMARY), 'guard': contrast(g, ref['safe'], GUARDS)},
             report_s6l_only=contrast(g, ref['move'], ['s6l']),
             clears={**{w: sum(x[0] for x in g.values())}, **{k: sum(x[0] for x in v.values()) for k, v in ref.items()}})
    print(json.dumps(m, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
