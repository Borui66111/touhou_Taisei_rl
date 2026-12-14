"""M127 graze-margin fork (brief claude/taisei-rsi-worker-brief-20261214.md section 2, task M127) -- opt-in, pure,
observation-only. A thin layer over the committed, pinned combined fork; none of these is edited:
  tti_fork_comb.py  (M121, sha256 6711c4e3...): per action first = min(fork2 fd2_m0, tele_r6) (union of hazards);
  tti_fork2.py      (M119, sha256 3e2597d1...): fd2 projectile extrapolation from observed history;
  tti_fork_tele.py  (M120, sha256 93599bb2...): v1 + laser telegraphs (radius 6).

WHY (M124, T-20261128-411): under the combined fork, 21 of the 32 'unseen' (U) Stage 6 Easy life losses are linear
projectiles that only GRAZE the fork's zero-margin hitbox (contact metric at death 0.22-0.38 against the 0.25 ellipse
threshold). H127: a small extra radius applied ONLY to FD-extrapolated LINEAR projectiles in the comb fork's contact
test turns those grazes into predicted hits without the alarm cost of a global margin (fd2_m1, global +1 px: 4.7 %).

MARGIN FORK (this module), margin m px (declared family {0.5, 1.0, 1.5}; 0 = the combined fork exactly):
  fork2 part: tti_fork2's fd2 trajectories (unchanged), lasers / geometry / player paths / horizon = tti_fork2's; the
    ellipse semi-axes of every projectile that is FD-EXTRAPOLATED AND LINEAR grow by m (axes + 2 m, tti_fork2's margin
    convention); every other projectile and every laser unchanged.
      FD-extrapolated = the projectile (same spawn_id) is in the observed history at frame f - 1 (tti_fork2 'fd1' or
        'fd2'); projectiles without history fall back to v1 in tti_fork2 and get NO margin.
      LINEAR = seen at f - 1 only (FD1: a constant-velocity extrapolation by construction), or seen at f - 1 and f - 2
        with observed second difference |a| = |p0 - 2 p1 + p2| <= A_TOL = 2 / 55 px / frame^2 (Euclidean). A_TOL is the
        acceleration whose 10-frame drift a t (t + 1) / 2 at t = 10 is 2 px = M118's / M122's 'nonlinear' threshold
        (> 2 px over k-10..k), the classification behind M124's 'linear' killers.
  tele part: tti_fork_tele radius 6 UNCHANGED (its v1 constant-velocity projectiles get no margin: they are not
    FD-extrapolated).
  combined: tti_fork_comb.combine(fork2_margin, tele) (the pinned union rule).
  m = 0 returns tti_fork_comb.first_hit's frames exactly (identity tested).
info also carries the UNMARGINED fork2 frames ('first_fork2', = tti_fork_comb's info, so a caller that reads fork2
for another purpose -- M121's guard-difference record, M126's rule view -- keeps reading the plain fork2) and the
unmargined comb frames ('first_comb', report: 'margin_changed' = actions whose frame the margin changed).
Known (run-25 auditor note, not fixed here by design: identity with comb is required): tti_fork_tele's
telegraph_hit_mask flags an exactly collinear but disjoint move segment as a crossing (conservative false alarm).
This module imports only math, numpy, tti_fork2, tti_fork_tele, tti_fork_comb and native_rl.obs_tskill3 (pure helpers);
it reads only the snapshot and the observed-history object passed to it (test_tti_fork_margin.py checks that by AST).
"""
from __future__ import annotations

import math

import numpy as np

from native_rl import obs_tskill3 as t3
import tti_fork2 as f2
import tti_fork_comb as fc
import tti_fork_tele as ft

MARGINS = (0.5, 1.0, 1.5)
A_TOL = 2.0 / 55.0
HORIZON = fc.HORIZON
N_ACTIONS = fc.N_ACTIONS


def name_of(margin):
    return 'comb' if not margin else f'margin_{float(margin):g}'


def fd_linear(rows, history, frame, a_tol=A_TOL):
    """bool per projectile row: FD-extrapolated (seen at f - 1) AND linear (FD1, or FD2 with |a| <= a_tol)."""
    if history is None or history.latest_frame() != frame:
        raise RuntimeError('fork margin: history does not end at the current snapshot (fail closed)')
    p1, p2 = history.at(frame - 1) or {}, history.at(frame - 2) or {}
    out = np.zeros(len(rows), dtype=bool)
    for i, r in enumerate(rows):
        q1 = p1.get(r[0])
        if q1 is None:
            continue
        q2 = p2.get(r[0])
        if q2 is None:
            out[i] = True
            continue
        out[i] = math.hypot(r[1] - 2.0 * q1[0] + q2[0], r[2] - 2.0 * q1[1] + q2[1]) <= a_tol
    return out


def fork2_first_hit(snapshot, history, margin, horizon=HORIZON, actions=None):
    """tti_fork2.first_hit(snapshot, history, 'fd2', 0.0) with the semi-axes of FD-linear projectiles grown by
    `margin` -> (first, {'n_proj', 'n_fd1', 'n_fd2', 'n_linear'})."""
    margin = float(margin)
    if margin < 0:
        raise ValueError('margin must be >= 0')
    st, arrays = snapshot
    px, py = st.player.position.x, st.player.position.y
    paths = t3.player_paths(px, py, horizon)
    if actions is not None:
        paths = paths[list(actions)]
    rows = f2.projectile_rows(snapshot)
    hit = np.zeros(paths.shape[:2], dtype=bool)
    n1 = n2 = nl = 0
    if rows:
        frame = f2.snapshot_frame(snapshot)
        bpos, n1, n2 = f2.trajectories(rows, history, 'fd2', frame, horizon)
        lin = fd_linear(rows, history, frame)
        nl = int(lin.sum())
        a = np.asarray([r[5:8] for r in rows], dtype=np.float64).reshape(-1, 3)
        axes = a[:, 0:2] + (2.0 * margin) * lin[:, None] if margin else a[:, 0:2]
        hit |= f2._bullet_hits(paths, bpos, axes, a[:, 2])
    segs = t3.laser_segments(arrays, laser_radius='visual')
    if segs:
        empty = {'pos': np.zeros((0, 2)), 'vel': np.zeros((0, 2)), 'axes': np.zeros((0, 2)), 'angle': np.zeros(0)}
        fl = t3.first_hit_frames(paths, empty, geometry='true', lasers=segs)
        T = paths.shape[1]
        hit |= (fl[:, None] > 0) & (np.arange(1, T + 1)[None, :] >= fl[:, None])
    first = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, 0).astype(np.int64)
    return first, {'n_proj': len(rows), 'n_fd1': n1, 'n_fd2': n2, 'n_linear': nl}


def first_hit(snapshot, history, margin, horizon=HORIZON, actions=None, tele=True):
    """(margin-fork first-hit frames, info). info: tti_fork_comb's keys ('first_fork2' = UNMARGINED fork2 frames,
    'first_tele', 'tele_changed' vs the margined fork2, n_* counts) + 'n_linear', 'first_fork2_margin',
    'first_comb' (unmargined comb) and 'margin_changed' (actions whose frame differs from the unmargined comb)."""
    a0, i2 = f2.first_hit(snapshot, history, 'fd2', 0.0, horizon=horizon, actions=actions)
    a0 = np.asarray(a0, dtype=np.int64)
    if margin:
        am, im = fork2_first_hit(snapshot, history, margin, horizon=horizon, actions=actions)
        n_lin = im['n_linear']
    else:
        am = a0
        rows = f2.projectile_rows(snapshot)
        n_lin = int(fd_linear(rows, history, f2.snapshot_frame(snapshot)).sum()) if rows else 0
    info = {'n_proj': i2['n_proj'], 'n_fd1': i2['n_fd1'], 'n_fd2': i2['n_fd2'], 'n_linear': n_lin,
            'margin': float(margin), 'n_tele_lasers': 0, 'n_tele_segments': 0, 'tele_changed': 0, 'margin_changed': 0,
            'first_fork2': [int(v) for v in a0], 'first_fork2_margin': [int(v) for v in am], 'first_tele': None,
            'first_comb': None}
    if not tele:
        info['margin_changed'] = int((am != a0).sum())
        return np.asarray(am, dtype=np.int64), info
    b, it = ft.first_hit(snapshot, fc.TELE_R, horizon=horizon, actions=actions)
    c0 = fc.combine(a0, b)
    c = fc.combine(am, b)
    info.update(n_tele_lasers=int(it['n_tele_lasers']), n_tele_segments=int(it['n_tele_segments']),
                tele_changed=int((c != am).sum()), margin_changed=int((c != c0).sum()),
                first_tele=[int(v) for v in b], first_comb=[int(v) for v in c0])
    return c, info


decode = f2.decode
substitute_tti = f2.substitute_tti
