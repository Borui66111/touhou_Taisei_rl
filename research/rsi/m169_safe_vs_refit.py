#!/usr/bin/env python3
"""M169, REPORT ONLY (supervisor Cycle 124 addition): SAFE-215 (trained, CP2 games) v the SAFE+SKIP refit (CP1 games) on the 144 games both have played.

The 144 shared games = CP1's rows and seeds (S3H 175360-375, S4H 175400-415 at 20,000, S5E 175420-435 at 30,000) x three lineages; CP2 plays M163's whole
CP2 block, which contains them. No rule, no verdict, no gate: this table decides nothing. `m169_safe_eval.py` stays frozen (lane A imports it by sha);
this script only imports it and reads its committed episodes through its own loader (`load`), so the same identity checks hold.
Also shown on the same games: CE (CP1), OWN-215 (M165's CP2 games).
Usage: python3 research/rsi/m169_safe_vs_refit.py [--check]   (writes evidence/m169_safe_refit_20261218/safe215_v_refit.json; --check recomputes and compares)
"""
from __future__ import annotations

import argparse
import json
import sys


def compare(eps1, eps2, rows, parents, seeds, ev):
    """eps1 = CP1 episodes {(row, who, p, seed): e}, eps2 = CP2 episodes; ev = m169_safe_eval (rules and names only)."""
    pool = {**{k: e for k, e in eps1.items() if k[1] in (ev.SKIP, ev.CE)}, **{k: e for k, e in eps2.items() if k[0] in rows and k[1] in (ev.SAFE, ev.OWN)}}
    ks = [(p, i) for p in parents for i in range(16)]
    who = (ev.SKIP, ev.SAFE, ev.CE, ev.OWN)
    at = lambda g, w, p, i: pool[(g, w, p, seeds[g][i])]  # noqa: E731
    for g in rows:
        for w in who:
            for p, i in ks:
                at(g, w, p, i)                                     # every shared game is there, or KeyError
    v = {g: {w: [at(g, w, p, i)['value'] for p, i in ks] for w in who} for g in rows}
    won = {g: {w: {(p, i): bool(at(g, w, p, i)['cleared'] and at(g, w, p, i)['genuine']) for p, i in ks} for w in who} for g in rows}
    c = {g: {w: sum(won[g][w].values()) for w in who} for g in rows}
    sub = lambda w, g=None, p=None: [e for k, e in pool.items() if k[1] == w and g in (None, k[0]) and p in (None, k[2])]  # noqa: E731
    m = ev.ev65.measures(v, c, rows, ev.SAFE, ev.SKIP)
    q = lambda **kw: ev.hit_ratio(ev.rate(sub(ev.SAFE, **kw)), ev.rate(sub(ev.SKIP, **kw)))  # noqa: E731
    cells = {(g, i): tuple(ev.rate([at(g, w, p, i) for p in parents]) for w in (ev.SAFE, ev.SKIP)) for g in rows for i in range(16)}
    return {
        'report_only': True, 'arm': ev.SAFE, 'ref': ev.SKIP, 'games_per_arm': len(ks) * len(rows),
        'D': m['D'], 'R': m['R'], 'per_row': m['per_row'], 'hit_ratio': q(), 'hit_ratio_by_row': {g: q(g=g) for g in rows},
        'hit_ratio_by_lineage': {str(p): q(p=p) for p in parents}, 'hit_ratio_seeds_resampled': ev.resampled_ratio(cells),
        'paired_safe215_only_refit_only_both': {g: ev.ev.paired(won[g][ev.SAFE], won[g][ev.SKIP]) for g in rows},
        'clears': {w: {'all': sum(c[g][w] for g in rows), **{g: c[g][w] for g in rows}} for w in who},
        'clears_by_lineage': {w: {str(p): sum(won[g][w][(p, i)] for g in rows for i in range(16)) for p in parents} for w in who},
        'table': {w: ev.side_table(sub(w)) for w in who},
        'not_genuine': [list(k) for k, e in pool.items() if e['cleared'] and not e['genuine']],
    }


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument('--check', action='store_true')
    a = a.parse_args(argv)
    import m169_safe_eval as ev
    rows = ev.ROWS['cp1']
    if any(ev.SEEDS['cp2'][g] != ev.SEEDS['cp1'][g] for g in rows):
        sys.exit('CP1 seeds are not in CP2')
    r = ev.ev.jsonable(compare(ev.load('cp1'), ev.load('cp2'), rows, ev.PARENTS, ev.SEEDS['cp1'], ev))
    out = ev.OUT_DIR / 'safe215_v_refit.json'
    if a.check:
        same = json.loads(out.read_text()) == r
        print(json.dumps({'recompute_equal': same}))
        return 0 if same else 1
    ev._wj(out, r)
    print(json.dumps({k: r[k] for k in ('D', 'R', 'hit_ratio', 'hit_ratio_by_row', 'hit_ratio_seeds_resampled', 'clears', 'clears_by_lineage', 'not_genuine')}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
