"""M155 swept-contact fork (brief claude/taisei-rsi-worker-brief-20261216-g.md, lane A 1) -- opt-in, pure, observation-only.
tti_fork_comb.py (6711c4e3...), tti_fork2.py, tti_fork_tele.py and obs_tskill3.py are NOT edited; this module adds contacts to
the combined fork's 18 per-action predicted first-hit frames.

WHAT THE GAME TESTS (Taisei 5668c41b, the locked upstream commit; quoted in the M155 README):
  src/projectile.c calc_projectile_collision: e_proj.axes = collision_size, e_proj.angle = p->angle + pi/2;
    seg.a = plr.pos - plr.velocity - p->prevpos;  seg.b = plr.pos - p->pos;  hit iff lineseg_ellipse_intersect(seg, e_proj).
    plr.velocity is the player's displacement in this frame, so seg runs from (player - projectile) at the previous frame to
    (player - projectile) at this frame. There is NO special case for very long segments: the 30 px branch only writes a log
    line in DEBUG builds. A projectile with PFLAG_NOCOLLISION is never tested.
  src/util/geometry.c lineseg_ellipse_intersect: after a bounding-box test (a necessary condition, so it changes nothing),
    rotate by -angle, scale the second axis so that the ellipse becomes a circle of radius axes.x / 2, and compare the distance
    from the origin to the segment with that radius (<=).
  src/enemy.c process_enemies: |enemy.pos - plr.pos| < hurt_radius (0 for EFLAG_NO_HURT), at the frame end only, not swept.
  src/boss.c process_boss: |boss.pos - plr.pos| < BOSS_HURT_RADIUS (16) while an attack that is not a Move is active.
THE OLD FORKS test a projectile only at each frame's end point.

ARMS
  SWEPT       an enemy projectile hits at frame t (1..60) iff the segment from (player - projectile) at t - 1 to the same at t touches
              its ellipse; t = 0 is the current snapshot. Applied to both position models of the combined fork (fork2 fd2 and the exported
              constant velocity). Lasers and telegraphs: the combined fork's, unchanged. The swept set contains every end-point contact,
              hence first = combine(combined fork, swept projectiles) and no predicted hit ever moves later.
  SWEPT+BODY  SWEPT plus enemy bodies and the boss's body: exported position and hurt radius (boss 16), moved at the displacement observed
              between the last two frames (exported velocity when the body was not seen one frame earlier), the game's point test.
  No margin, no parameter. A projectile with PFLAG_NOCOLLISION stays a hazard, as in the old forks (it may become live later).
This module imports only math, numpy, tti_fork2, tti_fork_comb and native_rl.obs_tskill3 (pure helpers); it reads only the snapshots
passed to it (no environment object, no future state; test_m155_swept_contact.py checks that by AST).
"""
from __future__ import annotations

import math

import numpy as np

import tti_fork2 as f2
import tti_fork_comb as fc
from native_rl import obs_tskill3 as t3

HORIZON, N_ACTIONS = f2.HORIZON, f2.N_ACTIONS
BOSS_HURT_RADIUS = 16.0                      # src/boss.h:22
PHASE_NONE, PHASE_MOVE, PHASE_SURVIVAL = 0, 2, 4    # exported phase_type = AttackType + 1 (src/boss.h:42)
BOSS_KEY = ('boss', 0)


def segment_touches(u0, w0, u1, w1):
    """The segment (u0, w0) -> (u1, w1), coordinates already divided by the ellipse's full axes, touches the ellipse: least squared
    distance to the origin <= 0.25 (geometry.c lineseg_closest_factor_impl + lineseg_circle_intersect_fallback, scaled by 1 / axes.x)."""
    mu, mw = u1 - u0, w1 - w0
    m2 = mu * mu + mw * mw
    f = np.where(m2 > 0, np.clip(-(u0 * mu + w0 * mw) / np.where(m2 > 0, m2, 1.0), 0.0, 1.0), 0.0)
    du, dw = u0 + f * mu, w0 + f * mw
    return du * du + dw * dw <= 0.25


def to_ellipse(rel, axes, angle):
    """rel (..., B, 2) -> (u / ax, w / ay) in the projectiles' ellipse frames (angle + pi / 2)."""
    ang = angle + math.pi / 2
    cx, cy = np.cos(ang), np.sin(ang)
    return (rel[..., 0] * cx + rel[..., 1] * cy) / axes[:, 0], (rel[..., 0] * cy - rel[..., 1] * cx) / axes[:, 1]


def swept_hits(paths, p0, pos0, bpos, axes, angle):
    """(A, T) bool. paths (A, T, 2) = player at t = 1..T, p0 = player at t = 0; pos0 (B, 2) and bpos (T, B, 2) = projectiles likewise.
    Only pairs that can touch are evaluated. Exact: if the segment of frame t touches the ellipse, some point of it is within max(axes) / 2 of the
    origin, so at the frame's end the two are at most (player's step + projectile's step + max(axes) / 2) apart on each axis."""
    A, T, _ = paths.shape
    out = np.zeros((A, T), dtype=bool)
    if not len(pos0):
        return out
    p0, axes = np.asarray(p0, dtype=np.float64), np.asarray(axes, dtype=np.float64)
    allb = np.concatenate((pos0[None], bpos))                                     # (T + 1, B, 2)
    full = np.concatenate((np.broadcast_to(p0, (A, 1, 2)), paths), axis=1)        # (A, T + 1, 2)
    near = np.abs(np.diff(allb, axis=0)).max(axis=2) + 0.5 * axes.max(axis=1) + np.abs(np.diff(full, axis=1)).max() + 1.0      # (T, B)
    reach = np.abs(paths - p0).max(axis=(0, 2))[:, None]                          # the farthest any of the A paths gets by frame t
    keep = np.nonzero((np.abs(bpos - p0).max(axis=2) <= reach + near).any(axis=0) & (axes > 0).all(axis=1))[0]
    if not len(keep):
        return out
    # coarse pass in float32 (its rounding stays inside the 1 px of slack, also for extrapolations far off screen); the test itself is float64
    q, b, lim = paths.astype(np.float32), bpos[:, keep].astype(np.float32), near[:, keep].astype(np.float32)[None]
    d = np.abs(q[:, :, 0, None] - b[None, :, :, 0]) <= lim
    d &= np.abs(q[:, :, 1, None] - b[None, :, :, 1]) <= lim
    ai, ti, bi = np.nonzero(d)
    bi = keep[bi]
    ax, ang = axes[bi], np.asarray(angle, dtype=np.float64)[bi]
    u0, w0 = to_ellipse(full[ai, ti] - allb[ti, bi], ax, ang)
    u1, w1 = to_ellipse(full[ai, ti + 1] - allb[ti + 1, bi], ax, ang)
    h = segment_touches(u0, w0, u1, w1)
    out[ai[h], ti[h]] = True
    return out


# ------------------------------------------------------------------ bodies
def body_rows(snapshot):
    """[(key, x, y, vx, vy, radius, first frame offset at which it can hurt)] of the bodies that can hurt the player."""
    st, arrays = snapshot
    out = [(('enemy', int(e.spawn_id)), e.position.x, e.position.y, e.velocity.x, e.velocity.y, float(e.hurt_radius), 1)
           for e in arrays['enemies'] if e.harmful and e.hurt_radius > 0]
    b = st.boss
    ty = int(b.phase_type)
    if b.active and ty not in (PHASE_NONE, PHASE_MOVE) and (not b.invulnerable or ty == PHASE_SURVIVAL) and int(b.phase_end_frame) == 0:
        out.append((BOSS_KEY, b.position.x, b.position.y, b.velocity.x, b.velocity.y, BOSS_HURT_RADIUS,
                    max(1, int(b.phase_start_frame) - int(st.logical_frame))))
    return out


class BodyHistory:
    """Body positions of the last two frames seen (the same discipline as tti_fork2.ProjectileHistory)."""

    def __init__(self):
        self.entries = []

    def push(self, snapshot):
        st, arrays = snapshot
        f = int(st.logical_frame)
        if self.entries and f < self.entries[-1][0]:
            raise ValueError(f'body history: frame {f} before {self.entries[-1][0]} (observed states only, in order)')
        if self.entries and f == self.entries[-1][0]:
            self.entries.pop()
        pos = {('enemy', int(e.spawn_id)): (e.position.x, e.position.y) for e in arrays['enemies']}
        if st.boss.active:
            pos[BOSS_KEY] = (st.boss.position.x, st.boss.position.y)
        self.entries.append((f, pos))
        del self.entries[:-2]

    def previous(self, frame):
        if not self.entries or self.entries[-1][0] != frame:
            raise RuntimeError('body history does not end at the current snapshot (fail closed)')
        return self.entries[0][1] if len(self.entries) == 2 and self.entries[0][0] == frame - 1 else {}


def body_hits(paths, snapshot, bodies):
    """(A, T) bool: the game's point test against every body moved at its observed displacement."""
    A, T, _ = paths.shape
    hit, rows = np.zeros((A, T), dtype=bool), body_rows(snapshot)
    if not rows:
        return hit, 0
    prev, t = bodies.previous(int(snapshot[0].logical_frame)), np.arange(1, T + 1, dtype=np.float64)
    for key, x, y, vx, vy, r, start in rows:
        q = prev.get(key)
        if q is not None:
            vx, vy = x - q[0], y - q[1]
        dx, dy = paths[..., 0] - (x + vx * t), paths[..., 1] - (y + vy * t)
        hit |= (dx * dx + dy * dy < r * r) & (t >= start)[None]
    return hit, len(rows)


# ------------------------------------------------------------------ the forks
def first_of(hit):
    return np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, 0).astype(np.int64)


def swept_projectiles(snapshot, history, paths):
    """(A, T) bool over both position models of the combined fork (fork2 fd2 with margin 0; exported constant velocity)."""
    st, _ = snapshot
    rows, p0 = f2.projectile_rows(snapshot), (st.player.position.x, st.player.position.y)
    hit = np.zeros(paths.shape[:2], dtype=bool)
    if not rows:
        return hit
    a = np.asarray([r[1:8] for r in rows], dtype=np.float64)
    T = paths.shape[1]
    for mode in (fc.FORK2[0], 'v1'):
        bpos = f2.trajectories(rows, history, mode, f2.snapshot_frame(snapshot), T)[0]
        hit |= swept_hits(paths, p0, a[:, 0:2], bpos, a[:, 4:6], a[:, 6])
    return hit


def first_hit(snapshot, history, bodies=None, old=None, horizon=HORIZON, actions=None):
    """(first, info) of the SWEPT arm (bodies None) or SWEPT+BODY (bodies = BodyHistory that ends at this snapshot). old = the combined fork's
    frames for the same arguments (computed here if not given)."""
    st, _ = snapshot
    if old is None:
        old = fc.first_hit(snapshot, history, horizon=horizon, actions=actions)[0]
    paths = t3.player_paths(st.player.position.x, st.player.position.y, horizon)
    if actions is not None:
        paths = paths[list(actions)]
    sw = first_of(swept_projectiles(snapshot, history, paths))
    first, info = fc.combine(old, sw), {'n_bodies': 0, 'first_old': [int(v) for v in old], 'first_swept': [int(v) for v in sw], 'first_body': None}
    if bodies is not None:
        bh, info['n_bodies'] = body_hits(paths, snapshot, bodies)
        fb = first_of(bh)
        first, info['first_body'] = fc.combine(first, fb), [int(v) for v in fb]
    return first, info
