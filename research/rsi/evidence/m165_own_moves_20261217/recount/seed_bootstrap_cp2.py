"""M163 / M165 CP2, report only (written after the results): resample the 16 seeds of each row (all three lineages together), 10,000 times, seed 0."""
import sys, json
sys.path[:0] = ['research/rsi', 'my_test']
import numpy as np
import m165_own_eval as e
eps, rng, R = e.load('cp2', False), np.random.default_rng(0), e.ROWS['cp2']


def ci(a, b):
    v = {}
    for g in R:
        for w in (a, b):
            v[g, w] = np.array([[[eps[(g, w, p, s)]['value'], float(eps[(g, w, p, s)]['cleared'] and eps[(g, w, p, s)]['genuine'])] for p in e.PARENTS] for s in e.SEEDS['cp2'][g]])
    D, Q = [], []
    for _ in range(10_000):
        d, r = 0, []
        for g in R:
            i = rng.integers(0, 16, 16)
            x, y = v[g, a][i], v[g, b][i]
            d += y[..., 1].sum() - x[..., 1].sum()
            r.append(y[..., 0].mean() / x[..., 0].mean())
        D.append(d), Q.append(np.mean(r))
    return {'D_95': np.percentile(D, [2.5, 97.5]).tolist(), 'R_95': np.percentile(Q, [2.5, 97.5]).round(4).tolist()}


print(json.dumps({f'{b} v {a}': ci(a, b) for a, b in (('dbt179', 'dbs215'), ('dbs215', 'own215'), ('dbt179', 'own215'))}, indent=1))
