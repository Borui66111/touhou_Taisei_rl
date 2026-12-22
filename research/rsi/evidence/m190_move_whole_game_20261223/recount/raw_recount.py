#!/usr/bin/env python3
"""M190 separate raw recount (stdlib only, no project import; committed before any counted game). Reads the raw game records: MOVE's from M190's runner folders
(fanout/results/m190-main-20261223/*/main/move/games, m190-rest-20261223/*/rest/move/games) and SAFE-215's from M178's evidence (cp1/safe/games), Lunatic games
173192-173287 (first seeds step 6) x lineages 48500 / 48600 / 48700. Lives lost = the game's own death counter (last stage end - first stage start).
Prints L (MOVE / SAFE), D (one-credit clears; genuineness is the driver's), per lineage, and the paired bootstrap (10,000, random.Random(176), 97.5th / 2.5th)."""
import glob
import json
import pathlib
import random
import sys
from fractions import Fraction

RSI = pathlib.Path(__file__).resolve().parents[3]
FIRST = list(range(173192, 173288, 6))
PARENTS = (48500, 48600, 48700)


def games(pattern):
    out = {}
    for f in glob.glob(str(RSI / pattern)):
        p, x = (int(v) for v in pathlib.Path(f).stem.split('_'))
        if (p, x) in out:
            sys.exit(f'game delivered twice: {p}_{x}')
        out[(p, x)] = json.loads(pathlib.Path(f).read_text())
    return out


def deaths(g):
    return int(g['stages'][-1]['end']['deaths']) - int(g['stages'][0]['start']['deaths'])


def main():
    mv = {**games('fanout/results/m190-main-20261223/*/main/move/games/*_*.json')}
    for k, v in games('fanout/results/m190-rest-20261223/*/rest/move/games/*_*.json').items():
        if k in mv:
            sys.exit(f'game delivered twice: {k}')
        mv[k] = v
    sf = games('evidence/m178_safe_base_fresh_20261219/cp1/safe/games/*_*.json')
    keys = [(p, x) for x in FIRST for p in PARENTS]
    miss = [k for k in keys if k not in mv]
    if miss:
        print(json.dumps({'verdict_by_numbers': 'INCOMPLETE', 'missing': len(miss)}))
        return 1
    pairs = [(deaths(mv[k]), deaths(sf[k])) for k in keys]
    ls, lr = sum(a for a, _ in pairs), sum(b for _, b in pairs)
    rng, rs = random.Random(176), []
    for _ in range(10_000):
        s = [pairs[rng.randrange(len(pairs))] for _ in range(len(pairs))]
        b = sum(x[1] for x in s)
        rs.append(Fraction(sum(x[0] for x in s), b) if b else Fraction(10 ** 9))
    rs.sort()
    cl = {w: sum(bool(d[k]['one_credit_clear']) for k in keys) for w, d in (('move', mv), ('safe', sf))}
    per = {str(p): {w: sum(bool(d[(p, x)]['one_credit_clear']) for x in FIRST) for w, d in (('move', mv), ('safe', sf))} for p in PARENTS}
    lost = {str(p): [sum(deaths(mv[(p, x)]) for x in FIRST), sum(deaths(sf[(p, x)]) for x in FIRST)] for p in PARENTS}
    ratio = Fraction(ls, lr)
    d = cl['move'] - cl['safe']
    guard = all(v['move'] - v['safe'] >= -2 for v in per.values())
    v = 'FALSIFIED' if ratio >= 1 or d <= -3 else 'SUPPORTED-if-genuine-and-replay' if ratio <= Fraction(93, 100) and d >= 0 and rs[9750] < 1 and guard else 'INDETERMINATE'
    print(json.dumps({'games': len(keys), 'lives_lost': {'move': ls, 'safe': lr}, 'L': str(ratio), 'L_float': round(float(ratio), 6),
                      'bootstrap95': [round(float(rs[250]), 6), round(float(rs[9750]), 6)], 'clears': cl, 'D': d, 'per_lineage_clears': per,
                      'per_lineage_lives_lost': lost, 'guard_ok': guard, 'decisions_move': sum(mv[k]['decisions'] for k in keys), 'verdict_by_numbers': v}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
