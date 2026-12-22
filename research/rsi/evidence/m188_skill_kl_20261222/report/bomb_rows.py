#!/usr/bin/env python3
"""M188 G0, POST HOC report (decides nothing; written after G0 was read): on M182's held-out alive rows, the Bomb-head preference (skill logit Bomb > none) of
LATE-251, MOVE (M182's committed held_move.npz) and MOVE-K (M188's held_movek.npz): agreement with LATE-251 and the number of rows that prefer a Bomb.
Also checks that the base's answers in M188's fit jobs equal M182's committed ones on these rows. Usage: python3 report/bomb_rows.py (from research/rsi)."""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3]))
import m188_skill_kl as f  # noqa: E402

m82 = f.m82
out = {'note': 'post hoc, report only; written after G0 was read'}
for p in f.PARENTS:
    a, b = np.load(m82.fit_dir(p) / 'held_base.npz'), np.load(m82.fit_dir(p) / 'held_move.npz')
    k, kb = np.load(f.fit_dir(p) / 'held_movek.npz'), np.load(f.fit_dir(p) / 'held_base.npz')
    n = agm = agk = nl = nm = nk = 0
    same_base = True
    for g, s, held, pre, e in m82.games_of(p):
        if not held:
            continue
        al = np.load(f'{pre}.late.npz')['alive'].astype(bool)
        x, y, z, zb = (d[f'bomb_{s}'][al] for d in (a, b, k, kb))
        same_base = same_base and bool((x == zb).all())
        n, agm, agk = n + len(x), agm + int((x == y).sum()), agk + int((x == z).sum())
        nl, nm, nk = nl + int(x.sum()), nm + int(y.sum()), nk + int(z.sum())
    out[str(p)] = {'alive_rows': n, 'bomb_preference_agreement_with_late': {'move': agm / n, 'movek': agk / n},
                   'rows_preferring_a_bomb': {'late': nl, 'move': nm, 'movek': nk}, 'base_answers_equal_m182s': same_base}
print(json.dumps(out, indent=1, sort_keys=True))
