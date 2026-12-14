"""M121 combined fork (brief claude/taisei-rsi-worker-brief-20261213-b.md, lane B, task M121) -- opt-in, pure,
observation-only. A thin combiner over two committed, pinned forks; neither is edited:
  tti_fork2.py      (M119, sha256 3e2597d1...): fork v2, member fd2_m0 = mode 'fd2', margin 0 (enemy projectiles
                    extrapolated from their own observed per-frame displacement and second difference; active lasers
                    and everything else = v1);
  tti_fork_tele.py  (M120, sha256 93599bb2...): telegraph fork, member tele_r6 = radius 6 (v1 UNCHANGED, i.e. enemy
                    projectiles at their EXPORTED constant velocity and active lasers, PLUS every not-yet-active laser's
                    telegraph as a hazard, capsule radius 6 px or motion-line crossing).
COMBINED (the brief, verbatim: "the shield's per-action TTI = min(fork2 TTI, tele_r6 TTI)"): per movement action,
  first = min(first_fork2, first_tele) over the frames that predict a hit (0 = no hit within the horizon; a 0 never wins
  over a hit), i.e. the first frame at which ANY hazard of either fork is touched = the union of both forks' hazard sets.
  Disclosed consequence of the verbatim rule: tele_r6's hazard set contains v1's constant-velocity projectiles, so the
  union holds every enemy projectile under BOTH position models (fd2 from history AND exported constant velocity), plus
  active lasers (identical in both forks: obs_tskill3 laser_segments 'visual') and the telegraphs.
  'fork2_only' (tele=False) returns fork2's frames unchanged (the wrapper-equivalence check F2CHK in step 0).
Decoding / substitution: tti_fork2.decode / substitute_tti (identical to tti_fork_tele's; TTI offset 552, encode_tti).
This module imports only numpy, tti_fork2 and tti_fork_tele; it reads only the snapshot and the observed-history object
passed to it (no environment object, no future state; test_tti_fork_comb.py checks that by AST).
"""
from __future__ import annotations

import numpy as np

import tti_fork2 as f2
import tti_fork_tele as ft

FORK2 = ('fd2', 0.0)
FORK2_NAME = 'fd2_m0'
TELE_R = 6.0
TELE_NAME = 'tele_r6'
NAME = 'comb_fd2m0_r6'
HORIZON = f2.HORIZON
N_ACTIONS = f2.N_ACTIONS


def combine(a, b):
    """Elementwise first-hit union of two first-hit arrays (0 = none): both > 0 -> min, else the non-zero one."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    if a.shape != b.shape:
        raise ValueError('first-hit arrays differ in shape')
    return np.where((a > 0) & (b > 0), np.minimum(a, b), np.maximum(a, b)).astype(np.int64)


def first_hit(snapshot, history, horizon=HORIZON, actions=None, tele=True):
    """(combined first-hit frames, info). info: fork2's n_proj / n_fd1 / n_fd2, tele's n_tele_lasers / n_tele_segments,
    'tele_changed' = actions whose combined frame differs from fork2's, and the two component arrays."""
    a, i2 = f2.first_hit(snapshot, history, FORK2[0], FORK2[1], horizon=horizon, actions=actions)
    info = {'n_proj': i2['n_proj'], 'n_fd1': i2['n_fd1'], 'n_fd2': i2['n_fd2'], 'n_tele_lasers': 0,
            'n_tele_segments': 0, 'tele_changed': 0, 'first_fork2': [int(v) for v in a], 'first_tele': None}
    if not tele:
        return np.asarray(a, dtype=np.int64), info
    b, it = ft.first_hit(snapshot, TELE_R, horizon=horizon, actions=actions)
    c = combine(a, b)
    info.update(n_tele_lasers=int(it['n_tele_lasers']), n_tele_segments=int(it['n_tele_segments']),
                tele_changed=int((c != np.asarray(a)).sum()), first_tele=[int(v) for v in b])
    return c, info


decode = f2.decode
substitute_tti = f2.substitute_tti
