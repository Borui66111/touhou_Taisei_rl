#!/usr/bin/env python3
"""M194: a separate recount from the raw committed episode records (stdlib only, no project imports). Committed before the first counted game.

 M194 arms (M186's MOVE stack, the pinned hold layer off, the new threshold guard under it)
      CP0 (S6H, both arms)        <evidence>/cp0/s6h/m194_<arm>_move_of_<p>/bomb/<seed>.json      arm = hold2 (threshold 2) | dbonly (cancel always)
      CP1 (the chosen arm)        <evidence>/cp1/<row>/m194_<arm>_move_of_<p>/bomb/<seed>.json    rows S6L, S5L, S5H (S6H = that arm's CP0 games)
 comparators (never replayed)
      MOVE-stack, SAFE-stack      <m186>/final/<row>/m186_{move_move,safe_safe215}_of_<p>/bomb/<seed>.json
 rows S6H 182856-182879, S6L 182880-182903 (40,000), S5L 182904-182911, S5H 182912-182919 (30,000); 3 lineages.
clear = the report's `cleared` (the driver also requires every clear to be genuine); value = the record's value20 (cap if cleared, else alive frames).
cp0: PASS for an arm iff its S6H genuine clears >= 66 of 72 AND its S6H value ratio >= 1.01 v MOVE; chosen arm = most clears, then larger ratio, then hold2.
cp1: D = arm - MOVE clears on S6H + S6L; R = mean over those rows of (sum arm values / sum MOVE values); guard D on S5L + S5H; D by lineage (primary rows).
     SUPPORTED iff D >= 8, R >= 1.02, guard D >= -2, every lineage D >= -3, and S6L alone does not go the other way (its D <= 0 or ratio < 1.00 ->
     INDETERMINATE whatever the pooled number does); replays and genuineness are not part of this recount.  FALSIFIED iff D <= 0 or R < 1.
 It also prints the hold curve on the S6H row: cancel nothing (M193's noh1, 18 of 72, quoted) -> stock 1 (M186's shipped HOLD1) -> this task's thresholds.
Usage: python3 raw_recount.py cp0|cp1 [--evidence DIR] [--m186 DIR] [--arm ARM]"""
import argparse
import json
import pathlib
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve()
P = (48500, 48600, 48700)
FINAL = {'s6h': range(182856, 182880), 's6l': range(182880, 182904), 's5l': range(182904, 182912), 's5h': range(182912, 182920)}
CAP = {'s6h': 40000, 's6l': 40000, 's5l': 30000, 's5h': 30000}
ARMS = ('hold2', 'dbonly')
THRESH = {'hold2': 2, 'dbonly': None}
PRE = {**{w: (f'm194_{w}_move_of_', 'M194') for w in ARMS}, 'move': ('m186_move_move_of_', 'M186'), 'safe': ('m186_safe_safe215_of_', 'M186')}
PRIMARY, GUARDS, SCREEN = ['s6h', 's6l'], ['s5l', 's5h'], ['s6h']
CP0_CLEARS, CP0_R = 66, Fraction(101, 100)
M193_CANCEL_NOTHING = 18                                                        # M193's noh1 on this row (T-20261128-646), quoted for the curve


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
    ap.add_argument('--arm', choices=ARMS)
    a = ap.parse_args()
    ev, r86 = pathlib.Path(a.evidence), pathlib.Path(a.m186)
    if a.phase == 'cp0':
        ref = {w: games(r86, w, SCREEN, lambda g: 'final') for w in ('move', 'safe')}
        out, per, clears = {'checkpoint': 'CP0'}, {}, {}
        for w in ARMS:
            g = games(ev, w, SCREEN, lambda g: 'cp0')
            m = contrast(g, ref['move'], SCREEN)
            r = Fraction(m['R_exact'])
            n = sum(x[0] for x in g.values())
            clears[w] = n
            per[w] = {**m, 'clears': n, 'move_clears': sum(x[0] for x in ref['move'].values()), 'threshold': THRESH[w],
                      'conditions': {'clears': n >= CP0_CLEARS, 'R': r >= CP0_R}, 'pass': n >= CP0_CLEARS and r >= CP0_R,
                      'v_safe': contrast(g, ref['safe'], SCREEN)['D']}
        ok = [w for w in ARMS if per[w]['pass']]
        clears['move'], clears['safe'] = (sum(x[0] for x in ref[k].values()) for k in ('move', 'safe'))
        out['per_arm'], out['passed'], out['clears'] = per, ok, clears
        out['chosen_arm'] = max(ok, key=lambda w: (per[w]['clears'], Fraction(per[w]['R_exact']), -ARMS.index(w))) if ok else None
        out['verdict'] = 'PASS' if ok else 'MISS (H194 FALSIFIED at CP0)'
        out['curve_s6h'] = {'cancel_nothing_m193_noh1': M193_CANCEL_NOTHING, 'stock_1_hold1_m186': clears['move'],
                            **{f'threshold_{THRESH[w]}': clears[w] for w in ARMS}}
        out['bars'] = {'clears_at_least': CP0_CLEARS, 'of': len(P) * len(FINAL['s6h']), 'R_at_least': float(CP0_R)}
        print(json.dumps(out, indent=1, sort_keys=True))
        return
    w = a.arm
    if w is None:
        raise SystemExit('cp1 needs --arm')
    rows = PRIMARY + GUARDS
    g = games(ev, w, rows, lambda g: 'cp0' if g in SCREEN else 'cp1')
    ref = {k: games(r86, k, rows, lambda g: 'final') for k in ('move', 'safe')}
    m = contrast(g, ref['move'], PRIMARY)
    m['guard'] = contrast(g, ref['move'], GUARDS)
    s6l = contrast(g, ref['move'], ['s6l'])
    r = Fraction(m['R_exact'])
    contra = s6l['D'] <= 0 or Fraction(s6l['R_exact']) < 1
    ok = m['D'] >= 8 and r >= Fraction(102, 100) and m['guard']['D'] >= -2 and all(x >= -3 for x in m['D_by_lineage'].values()) and not contra
    m.update(checkpoint='CP1', arm=w, threshold=THRESH[w], s6l_contradicts=contra,
             verdict='FALSIFIED' if m['D'] <= 0 or r < 1 else 'SUPPORTED (replays and genuineness not checked here)' if ok else 'INDETERMINATE',
             report_v_safe={**contrast(g, ref['safe'], PRIMARY), 'guard': contrast(g, ref['safe'], GUARDS)},
             report_s6l_only=s6l,
             bars={'D_at_least': 8, 'R_at_least': 1.02, 'guard_D_at_least': -2, 'lineage_D_at_least': -3,
                   's6l_alone': 'D <= 0 or ratio < 1.00 -> INDETERMINATE whatever the pooled number does'},
             clears={**{w: sum(x[0] for x in g.values())}, **{k: sum(x[0] for x in v.values()) for k, v in ref.items()}})
    print(json.dumps(m, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
