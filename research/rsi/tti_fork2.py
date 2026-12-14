"""M119 kinematic fork v2 (brief claude/taisei-rsi-worker-brief-20261212-f.md, lane A, task M119) -- opt-in, pure,
observation-only. tti_shield.py, tti_shield_ext.py (4690b012...), obs_tskill3.py, oracle_lookahead.py (558d2791...) and
tti_shield_bomb.py (c3c14a5b...) are NOT edited; this module only computes an alternative set of the 18 per-action
predicted first-hit frames that a caller may feed to the unchanged shield rule.

THE v1 FORK (what the S30F shield and the M98 Bomb rule read; obs_tskill3.tskill3_block, schema tskill3_v1): from ONE
native snapshot, every enemy projectile moves at its EXPORTED velocity (constant) for t = 1..60 frames; Taisei's
rotated-ellipse geometry ('true': contact iff (u/ax)^2 + (w/ay)^2 <= 0.25 with axes = collision_size); collision-active
laser segments STATIC with the visual half-width; the player point follows each of the 18 movement actions HELD,
clamped to the play field. first-hit frame t = first frame inside any hazard (0 = none).

FORK v2 (this module) replaces ONLY the enemy-projectile position model; lasers, geometry, player paths, horizon and
encoding are v1's, unchanged:
  history   ProjectileHistory keeps, per decision already observed, the positions of the enemy projectiles of that
            decision's native snapshot keyed by spawn_id (the native entity id). push() accepts non-decreasing
            logical frames only (a decision whose frame did not advance replaces that frame's entry; an earlier frame
            is refused), keeps the last DEPTH = 3 frames, and the fork reads only entries at frames f, f-1, f-2 of the
            CURRENT snapshot's frame f (states at or before the decision; no engine fork, no RNG, no future spawn).
  'v1'      p(t) = p0 + v_exp * t (exactly obs_tskill3's expression; with margin 0 this module reproduces v1).
  'fd1'     a projectile also seen at frame f-1 (same spawn_id): v = p0 - p1 (observed per-frame displacement),
            p(t) = p0 + v * t. Otherwise (< 2 observed snapshots): v1.
  'fd2'     seen at f-1 AND f-2: v = p0 - p1, a = p0 - 2 p1 + p2 (second difference, held constant over the horizon),
            p(t) = p0 + v t + a t (t + 1) / 2 (per-frame velocity v + a s at frame s). Seen at f-1 only: fd1. Else v1.
  margin    hitbox margin m in px (declared family {0, +1}): every enemy projectile's ellipse semi-axes grow by m (axes
            + 2 m); lasers unchanged.
Decoding: as tti_shield.predicted_first_hit (t in 1..59; t = 60 or none within 60 -> None). substitute_tti() writes the
encoded v2 values (obs_tskill3.encode_tti) into a copy of the policy's observation vector at the TSKILL3 v1 TTI offset,
so the unchanged shield rule decodes exactly these frames.
This module imports only math, numpy and native_rl.obs_tskill3 (pure helpers); it never sees an environment object
(test_tti_fork2.py checks that by AST and checks the history's frame discipline).
"""
from __future__ import annotations

import math

import numpy as np

from native_rl import obs_tskill3 as t3

MODES = ('v1', 'fd1', 'fd2')
DEPTH = 3
TTI_OFFSET = 552            # = tti_shield.TTI_OFFSET (N_BASE 546 + 4 walls + 2 velocity)
N_ACTIONS = 18
HORIZON = t3.TTI_HORIZON    # 60


def projectile_rows(snapshot):
    """Enemy projectiles of a native snapshot, in snapshot order (= obs_tskill3.bullet_arrays 'exported' order):
    [(spawn_id, x, y, vx_exported, vy_exported, axis_x, axis_y, angle)]."""
    _st, arrays = snapshot
    return [(int(z.spawn_id), z.position.x, z.position.y, z.velocity.x, z.velocity.y, z.collision_size.x,
             z.collision_size.y, z.angle) for z in arrays['projectiles'] if z.category == t3.PROJECTILE_ENEMY]


def snapshot_frame(snapshot):
    return int(snapshot[0].logical_frame)


class ProjectileHistory:
    """Positions of enemy projectiles at the decisions observed so far (one entry per decision snapshot)."""

    def __init__(self, depth=DEPTH):
        self.depth = int(depth)
        self.entries = []           # [(frame, {spawn_id: (x, y)})], frames strictly increasing

    def push(self, snapshot):
        f = snapshot_frame(snapshot)
        if self.entries and f < self.entries[-1][0]:
            raise ValueError(f'history: frame {f} before {self.entries[-1][0]} (observed states only, in order)')
        if self.entries and f == self.entries[-1][0]:
            self.entries.pop()      # a decision whose logical frame did not advance: keep the latest observation
        self.entries.append((f, {r[0]: (r[1], r[2]) for r in projectile_rows(snapshot)}))
        del self.entries[:-self.depth]

    def latest_frame(self):
        return self.entries[-1][0] if self.entries else None

    def at(self, frame):
        for f, pos in self.entries:
            if f == frame:
                return pos
        return None


def trajectories(rows, history, mode, frame, horizon=HORIZON):
    """(bpos (T, B, 2) float64, n_fd1, n_fd2): projectile centres at t = 1..horizon under `mode`; history must end at
    `frame` (the current snapshot, already pushed) -- fail closed otherwise."""
    if mode not in MODES:
        raise ValueError(f'unknown fork mode {mode!r}')
    a = np.asarray([r[1:8] for r in rows], dtype=np.float64).reshape(-1, 7)
    t = np.arange(1, horizon + 1, dtype=np.float64)[:, None, None]
    pos, vel = a[:, 0:2], a[:, 2:4]
    if mode == 'v1' or not len(rows):
        return pos[None] + vel[None] * t, 0, 0
    if history is None or history.latest_frame() != frame:
        raise RuntimeError('fork2: history does not end at the current snapshot (fail closed)')
    p1, p2 = history.at(frame - 1) or {}, history.at(frame - 2) or {}
    v = vel.copy()
    acc = np.zeros_like(v)
    n1 = n2 = 0
    for i, r in enumerate(rows):
        q1 = p1.get(r[0])
        if q1 is None:
            continue
        v[i, 0], v[i, 1] = r[1] - q1[0], r[2] - q1[1]
        q2 = p2.get(r[0]) if mode == 'fd2' else None
        if q2 is None:
            n1 += 1
            continue
        acc[i, 0], acc[i, 1] = r[1] - 2.0 * q1[0] + q2[0], r[2] - 2.0 * q1[1] + q2[1]
        n2 += 1
    bpos = pos[None] + v[None] * t + acc[None] * (t * (t + 1.0) / 2.0)
    return bpos, n1, n2


def _bullet_hits(paths, bpos, axes, angle):
    """(A, T) bool: path point inside a projectile ellipse at frame t (obs_tskill3.first_hit_frames 'true' math)."""
    rel = paths[:, :, None, :] - bpos[None]                           # (A,T,B,2)
    ang = angle + math.pi / 2
    cx, cy = np.cos(ang), np.sin(ang)
    u = rel[..., 0] * cx + rel[..., 1] * cy
    w = rel[..., 0] * cy - rel[..., 1] * cx
    ax, ay = axes[:, 0], axes[:, 1]
    with np.errstate(divide='ignore', invalid='ignore'):
        terms = (u * u) / (ax * ax) + (w * w) / (ay * ay)
    inside = np.nan_to_num(terms, nan=np.inf, posinf=np.inf) <= 0.25
    return inside.any(axis=2)


def first_hit(snapshot, history, mode, margin=0.0, horizon=HORIZON, actions=None):
    """First-hit frames (int array, 0 = none within `horizon`) for the 18 held movement actions (or the listed ones)
    -> (first, info {'n_proj', 'n_fd1', 'n_fd2'})."""
    st, arrays = snapshot
    px, py = st.player.position.x, st.player.position.y
    paths = t3.player_paths(px, py, horizon)
    if actions is not None:
        paths = paths[list(actions)]
    rows = projectile_rows(snapshot)
    hit = np.zeros(paths.shape[:2], dtype=bool)
    n1 = n2 = 0
    if rows:
        bpos, n1, n2 = trajectories(rows, history, mode, snapshot_frame(snapshot), horizon)
        a = np.asarray([r[5:8] for r in rows], dtype=np.float64).reshape(-1, 3)
        axes = a[:, 0:2] + 2.0 * float(margin) if margin else a[:, 0:2]
        hit |= _bullet_hits(paths, bpos, axes, a[:, 2])
    segs = t3.laser_segments(arrays, laser_radius='visual')
    if segs:
        empty = {'pos': np.zeros((0, 2)), 'vel': np.zeros((0, 2)), 'axes': np.zeros((0, 2)), 'angle': np.zeros(0)}
        fl = t3.first_hit_frames(paths, empty, geometry='true', lasers=segs)
        T = paths.shape[1]
        hit |= (fl[:, None] > 0) & (np.arange(1, T + 1)[None, :] >= fl[:, None])
    first = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, 0).astype(np.int64)
    return first, {'n_proj': len(rows), 'n_fd1': n1, 'n_fd2': n2}


def decode(first):
    """tti_shield decoding of first-hit frames: 1..59 -> t, 0 or 60 -> None."""
    return [None if int(f) <= 0 or int(f) >= HORIZON else int(f) for f in first]


def predicted_first_hit(snapshot, history, mode, margin=0.0):
    """18 decoded predicted first-hit frames under the fork (as tti_shield.predicted_first_hit of the encoded vector)."""
    first, info = first_hit(snapshot, history, mode, margin)
    return decode(first), info


def substitute_tti(x, first):
    """Copy of the observation vector x with the 18 TSKILL3 TTI entries replaced by encode_tti(first)."""
    y = list(x)
    if len(first) != N_ACTIONS:
        raise ValueError('need 18 first-hit frames')
    y[TTI_OFFSET:TTI_OFFSET + N_ACTIONS] = t3.encode_tti([int(f) for f in first])
    return y
