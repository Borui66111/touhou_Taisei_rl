#!/usr/bin/env python3
"""M176 separate raw recount (no project imports; written before any counted game was read). From the raw game records only: SAFE = this task's
cp1/games/*.json, REF = M167's committed cp1/games/*.json on the same seeds. Lives lost = last stage's end deaths - first stage's start deaths; clears = the
game record's one_credit_clear; ratio of sums; the paired bootstrap as preregistered (10,000 resamples, random.Random(176), 97.5th / 2.5th percentile)."""
import json
import pathlib
import random
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
SAFE = HERE.parent / 'cp1' / 'games'
REF = HERE.parents[1] / 'm167_hard_one_credit_20261218' / 'cp1' / 'games'
PARENTS = (48500, 48600, 48700)
FIRST = {'h': range(175500, 175596, 6), 'l': range(175600, 175696, 6)}


def load(d, p, x):
    return json.loads((d / f'{p}_{x}.json').read_text())


def deaths(g):
    return g['stages'][-1]['end']['deaths'] - g['stages'][0]['start']['deaths']


def main():
    pairs, per, clears, out = [], {str(p): [0, 0] for p in PARENTS}, [0, 0], {}
    for d, xs in FIRST.items():
        ls, lr, cs, cr = 0, 0, 0, 0
        for x in xs:
            for p in PARENTS:
                s, r = load(SAFE, p, x), load(REF, p, x)
                pairs.append((deaths(s), deaths(r)))
                ls, lr = ls + deaths(s), lr + deaths(r)
                cs, cr = cs + bool(s['one_credit_clear']), cr + bool(r['one_credit_clear'])
                per[str(p)][0] += bool(s['one_credit_clear'])
                per[str(p)][1] += bool(r['one_credit_clear'])
        out[d] = {'lives_lost': [ls, lr], 'clears': [cs, cr]}
        clears = [clears[0] + cs, clears[1] + cr]
    rng, k, rs = random.Random(176), len(pairs), []
    for _ in range(10_000):
        q = [pairs[rng.randrange(k)] for _ in range(k)]
        b = sum(x[1] for x in q)
        rs.append(Fraction(sum(x[0] for x in q), b) if b else Fraction(10 ** 9))
    rs.sort()
    L = [sum(x[0] for x in pairs), sum(x[1] for x in pairs)]
    res = {'per_difficulty_[safe,ref]': out, 'lives_lost_[safe,ref]': L, 'ratio': str(Fraction(L[0], L[1])), 'ratio_float': L[0] / L[1],
           'bootstrap95': [float(rs[250]), float(rs[9750])], 'clears_[safe,ref]': clears, 'D': clears[0] - clears[1], 'per_lineage_[safe,ref]': per}
    print(json.dumps(res, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
