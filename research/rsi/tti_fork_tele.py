"""M120 telegraph fork (brief claude/taisei-rsi-worker-brief-20261213.md = brief 20261212-f "M120", lane B, task M120)
-- opt-in, pure, observation-only. tti_shield.py, tti_shield_ext.py (4690b012...), obs_tskill3.py, oracle_lookahead.py
(558d2791...), tti_shield_bomb.py (c3c14a5b...) and lane A's tti_fork2.py are NOT edited or used; this module only
computes an alternative set of the 18 per-action predicted first-hit frames that a caller may feed to the unchanged
shield rule.

THE v1 FORK (what the S30F shield and the M98 Bomb rule read; obs_tskill3.tskill3_block, schema tskill3_v1): from ONE
native snapshot, enemy projectiles move at their EXPORTED velocity; Taisei's rotated-ellipse geometry; COLLISION-ACTIVE
laser segments static with the visual half-width; the player point follows each of the 18 movement actions HELD,
clamped to the play field; first-hit frame t = first frame inside any hazard (0 = none). A laser whose
collision_active flag is 0 is ignored by v1 (M118: S6 class A = 23 lasers that became collision-active at the fatal
step; S5 A 17 lasers).

TELEGRAPH FORK (this module) = v1 UNCHANGED (projectiles and active lasers, computed by obs_tskill3's own functions)
PLUS the visible telegraph of every not-yet-active laser as a hazard:
  Taisei (src/lasers/laser.c at the locked upstream commit): a laser's collision_active is set only by create_laser
  (true) and by the laser_charge task (create_laserline*): width ramps up during the charge; collision_active =
  (width > 0.6 * target width); from t >= deathtime - 20 the width shrinks again and collision_active turns 0 once
  t >= deathtime - 12. The charge delay and target width are task arguments, NOT exported (the native laser state has
  spawn_id, origin, age_frames, width, speed, timespan, death_time, time_shift, collision_active, unclearable,
  clear_flags and its polyline points), so NO warm-up timer is observable.
  ACTIVATION RULE (declared; brief: "if no timer is observable -> treat as active over the whole horizon"):
    telegraph   a laser with collision_active == 0, age_frames < death_time - DISCHARGE_START (20; i.e. not yet
                discharging, which also excludes cleared lasers: deathtime is set to 0 on clear) and >= 2 points;
    hazard      its exported polyline segments, STATIC (as v1's lasers), at every frame t = 1..horizon with
                age_frames + t < death_time - DISCHARGE_OFF (12) (the laser's own remaining active life);
    contact     path point within radius R of a segment (capsule), OR the player's per-frame motion segment
                p(t-1) -> p(t) (p(0) = the player's position) crosses the laser segment -- Taisei's laser_collision
                also hits a moving player whose motion line crosses the beam ("prevent phasing through laser beams").
  R (px) is the declared member parameter: family R in {2, 4, 6} (2 = Taisei's minimum laser collision radius
  max(w/2 - 4, 2); 4 / 6 = larger stand-ins for the unknown target width). Mode 'v1' (R None) = v1 exactly.
Decoding: as tti_shield.predicted_first_hit (t in 1..59; t = 60 or none within 60 -> None). substitute_tti() writes the
encoded values (obs_tskill3.encode_tti) into a copy of the policy's observation vector at the TSKILL3 v1 TTI offset, so
the unchanged shield rule decodes exactly these frames.
This module imports only math, numpy and native_rl.obs_tskill3 (pure helpers); it reads only the snapshot passed to it
(no environment object, no history, no future state; test_tti_fork_tele.py checks that by AST).
"""
from __future__ import annotations

import math

import numpy as np

from native_rl import obs_tskill3 as t3

RADII = (2.0, 4.0, 6.0)
DISCHARGE_START = 20.0
DISCHARGE_OFF = 12.0
TTI_OFFSET = 552            # = tti_shield.TTI_OFFSET (N_BASE 546 + 4 walls + 2 velocity)
N_ACTIONS = 18
HORIZON = t3.TTI_HORIZON    # 60


def mname(radius):
    return 'v1' if radius is None else f'tele_r{int(radius)}'


def telegraph_segments(arrays):
    """[(ax, ay, bx, by, life)] of every telegraph (see the module docstring); life = the number of frames t >= 1 with
    age_frames + t < death_time - DISCHARGE_OFF (hazard for t <= life)."""
    out = []
    pts = arrays['laser_points']
    for las in arrays['lasers']:
        if las.collision_active:
            continue
        age, dt = float(las.age_frames), float(las.death_time)
        if not age < dt - DISCHARGE_START or las.point_count < 2:
            continue
        life = int(math.ceil(dt - DISCHARGE_OFF - age)) - 1
        if life < 1:
            continue
        seg = pts[las.first_point:las.first_point + las.point_count]
        for p, q in zip(seg[:-1], seg[1:]):
            out.append((p.position.x, p.position.y, q.position.x, q.position.y, life))
    return out


def _cross(ox, oy, ax, ay, bx, by):
    return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox)


def telegraph_hit_mask(paths, p0, segs, radius):
    """(A, T) bool: frame t of action a touches a telegraph segment (capsule radius R or motion-line crossing) while the
    segment's hazard window lasts (t <= life)."""
    A, T, _ = paths.shape
    hit = np.zeros((A, T), dtype=bool)
    if not segs:
        return hit
    prev = np.concatenate((np.broadcast_to(np.asarray(p0, dtype=np.float64), (A, 1, 2)), paths[:, :-1]), axis=1)
    tt = np.arange(1, T + 1)
    r2 = float(radius) * float(radius)
    for (ax, ay, bx, by, life) in segs:
        win = tt <= life
        if not win.any():
            continue
        sx, sy = bx - ax, by - ay
        L2 = sx * sx + sy * sy
        qx, qy = paths[..., 0] - ax, paths[..., 1] - ay
        s = np.clip((qx * sx + qy * sy) / L2, 0.0, 1.0) if L2 > 0 else np.zeros_like(qx)
        dx, dy = qx - s * sx, qy - s * sy
        h = (dx * dx + dy * dy) <= r2
        if L2 > 0:
            # proper or touching intersection of p(t-1)->p(t) with a->b (both non-degenerate)
            d1 = _cross(prev[..., 0], prev[..., 1], paths[..., 0], paths[..., 1], ax, ay)
            d2 = _cross(prev[..., 0], prev[..., 1], paths[..., 0], paths[..., 1], bx, by)
            d3 = _cross(ax, ay, bx, by, prev[..., 0], prev[..., 1])
            d4 = _cross(ax, ay, bx, by, paths[..., 0], paths[..., 1])
            moved = (paths[..., 0] != prev[..., 0]) | (paths[..., 1] != prev[..., 1])
            h |= moved & (d1 * d2 <= 0) & (d3 * d4 <= 0)
        hit |= h & win[None, :]
    return hit


def first_hit(snapshot, radius, horizon=HORIZON, actions=None):
    """First-hit frames (int array, 0 = none within `horizon`) for the 18 held movement actions (or the listed ones)
    -> (first, info {'n_tele_lasers', 'n_tele_segments', 'tele_only_hits'}). radius None = v1 exactly."""
    st, arrays = snapshot
    px, py = st.player.position.x, st.player.position.y
    paths = t3.player_paths(px, py, horizon)
    if actions is not None:
        paths = paths[list(actions)]
    b = t3.bullet_arrays(arrays['projectiles'], velocity_mode='exported')
    first = t3.first_hit_frames(paths, b, geometry='true', lasers=t3.laser_segments(arrays, laser_radius='visual'))
    info = {'n_tele_lasers': 0, 'n_tele_segments': 0, 'tele_only_hits': 0}
    if radius is None:
        return first.astype(np.int64), info
    segs = telegraph_segments(arrays)
    info['n_tele_segments'] = len(segs)
    info['n_tele_lasers'] = sum(1 for las in arrays['lasers'] if not las.collision_active
                                and float(las.age_frames) < float(las.death_time) - DISCHARGE_START
                                and las.point_count >= 2)
    hm = telegraph_hit_mask(paths, (px, py), segs, radius)
    ft = np.where(hm.any(axis=1), hm.argmax(axis=1) + 1, 0)
    both = np.where((first > 0) & (ft > 0), np.minimum(first, ft), np.maximum(first, ft)).astype(np.int64)
    info['tele_only_hits'] = int(((both > 0) & (both != first)).sum())
    return both, info


def decode(first):
    """tti_shield decoding of first-hit frames: 1..59 -> t, 0 or 60 -> None."""
    return [None if int(f) <= 0 or int(f) >= HORIZON else int(f) for f in first]


def predicted_first_hit(snapshot, radius):
    first, info = first_hit(snapshot, radius)
    return decode(first), info


def substitute_tti(x, first):
    """Copy of the observation vector x with the 18 TSKILL3 TTI entries replaced by encode_tti(first)."""
    y = list(x)
    if len(first) != N_ACTIONS:
        raise ValueError('need 18 first-hit frames')
    y[TTI_OFFSET:TTI_OFFSET + N_ACTIONS] = t3.encode_tti([int(f) for f in first])
    return y
