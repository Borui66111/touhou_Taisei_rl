"""TSKILL3 observation schema v1 (brief 2026-11-30-c, M34) and function-preserving input expansion.

Opt-in only: nothing in env.py / torch_ppo.py changes, so the 546-feature TSKILL2 path
(`torch_ppo.skill_features`) is bit-identical. TSKILL3 = the 546 TSKILL2 features unchanged as a prefix,
followed by a 66-feature block computed from the raw simulator snapshot (`TaiseiEnv.prev`):

  index    n   field
  546-549  4   wall distances, playable bounds x 16..464, y 16..544 (src/player.c cwclamp,
               PLR_MIN_BORDER_DIST 16): (x-16)/448, (464-x)/448, (y-16)/528, (544-y)/528
  550-551  2   player velocity (px/frame) / 5.625 (Reimu unfocused speed)
  552-569  18  time-to-impact per movement action a = 0..17 (ppo_v2.DIRECTIONS[a % 9]; speed 5.625 for
               a < 9, focused 2.5 for a >= 9; diagonals normalised to the same speed, src/player.c:1350):
               the first frame t in 1..60 at which the linearly extrapolated player point (clamped to the
               playable bounds) is inside any enemy bullet's true collision ellipse (all bullets, no 64 cap;
               bullets extrapolated linearly; ellipse semi-axes 0.5 * collision_size, rotated by
               angle + pi/2, src/projectile.c calc_projectile_collision + util/geometry.c point_in_ellipse)
               or within a collision-active laser segment's half-width (lasers static over the horizon);
               encoded 1 - t/60, 0 = no impact within 60 frames
  570-609  40  nearest 8 items by distance (Taisei item.h enum): [dx/480, dy/560, power, point, other];
               power = {POWER_MINI 3, POWER 4}, point = {PIV 1, POINTS 2}, other = the rest; empty slot = 0s
  610-611  2   enemy bullets within 64 px and within 128 px (centre distance), each min(n, 64) / 64

Schema tskill3_v1.1 (M50, brief 2026-11-30-g; opt-in via schema=SCHEMA_V11, v1 stays the default): same 612
features in the same order; only the 18 time-to-impact values change: (i) bullets with PFLAG_NOMOVE (1 << 8) use
velocity = position - previous_position instead of the exported (zero) velocity; (ii) laser segments use Taisei's
collision radius max(hw - 4, 2) instead of the visual half-width hw (src/lasers/laser.c:706, QA-13).

Schema tskill3_v1.2 (M77, brief 2026-12-09; opt-in via schema=SCHEMA_V12 plus the previous decision's snapshot,
v1 / v1.1 unchanged): v1.1 plus laser motion -- each collision-active laser segment's endpoints move over the
horizon by their finite-difference velocity (current - previous decision's position of the same point; segments
matched by laser spawn_id and segment index among all lasers of the previous snapshot; an unmatched segment, or no
previous snapshot, stays static). Same 612 features in the same order; only the 18 time-to-impact values can differ.

Schema tskill3_v1.3 (M79, brief 2026-12-09-c; opt-in via schema=SCHEMA_V13, older schemas unchanged): v1.1 plus
laser motion by physical correspondence. The exported point .time is relative to the laser's age: a point of relative
time tau now sits where the previous decision's polyline had tau - speed (measured on M77's committed states), so most
collision-active lasers are a window of length timespan sliding along a fixed path: the point with tau = 0 trails
(expires first) and the point with tau = -timespan leads (advances into new territory). v1.3 keeps every existing
segment in place but present only for frames t <= -tau_lo (tau_lo = the segment's older endpoint), and adds an
extension at the leading point along its last segment's direction (d px per unit tau) covering
[E + d max(0, t - timespan), E + d t] at frame t (radius from the leading point). No previous snapshot is needed.
Same 612 features in the same order; only the 18 time-to-impact values can differ.

Deviations from the brief's wording are listed in the M34 README. `expand_input(model, n_new)` wraps the
first Linear layer so that new input columns start at exactly zero weight: the old columns are applied by
the unchanged Linear on x[..., :n_old], the new ones by a separate zero-initialised weight on x[..., n_old:],
and their sum equals the old output bit for bit (y + 0.0 == y), while the new weights are trainable.
"""
from __future__ import annotations

import math

import numpy as np

SCHEMA = 'tskill3_v1'
SCHEMA_V11 = 'tskill3_v1.1'   # M50 (brief 2026-11-30-g), opt-in; SCHEMA (v1) stays the default and bit-identical
PFLAG_NOMOVE = 1 << 8         # Taisei 5668c41b src/projectile.h:73; task-moved bullets, exported velocity is 0
LASER_RADIUS_OFFSET, LASER_RADIUS_MIN = 4.0, 2.0   # src/lasers/laser.c:706 .radius = max(width * 0.5 - 4, 2)
VELOCITY_MODES = ('exported', 'fd_nomove')
LASER_RADII = ('visual', 'collision')
SCHEMA_V12 = 'tskill3_v1.2'   # M77 (brief 2026-12-09), opt-in; laser endpoints extrapolated by finite differences
SCHEMA_OPTIONS = {SCHEMA: {'velocity_mode': 'exported', 'laser_radius': 'visual'},
                  SCHEMA_V11: {'velocity_mode': 'fd_nomove', 'laser_radius': 'collision'},
                  SCHEMA_V12: {'velocity_mode': 'fd_nomove', 'laser_radius': 'collision'}}
SCHEMA_V13 = 'tskill3_v1.3'   # M79 (brief 2026-12-09-c), opt-in; sliding-window laser hazards (point .time)
SCHEMA_OPTIONS[SCHEMA_V13] = {'velocity_mode': 'fd_nomove', 'laser_radius': 'collision'}
LASER_MOTION = {SCHEMA: 'static', SCHEMA_V11: 'static', SCHEMA_V12: 'fd', SCHEMA_V13: 'sliding'}
N_BASE = 546
N_NEW = 66
N_TOTAL = N_BASE + N_NEW
X_MIN, X_MAX, Y_MIN, Y_MAX = 16.0, 464.0, 16.0, 544.0
SPEED_UNFOCUSED, SPEED_FOCUSED = 5.625, 2.5
TTI_HORIZON = 60
N_ITEMS = 8
PROJECTILE_ENEMY = 1
ITEM_POWER = {3, 4}
ITEM_POINT = {1, 2}
# ppo_v2.DIRECTIONS (index 0 stay, then the 8 directions); duplicated here only for the pure path and
# checked against ppo_v2 in the tests.
DIRECTIONS = ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (1, -1), (-1, 1), (1, 1))

FIELDS = (['wall_left', 'wall_right', 'wall_top', 'wall_bottom', 'vel_x', 'vel_y'] +
          [f'tti_a{a}' for a in range(18)] +
          [f'item{k}_{f}' for k in range(N_ITEMS) for f in ('dx', 'dy', 'power', 'point', 'other')] +
          ['bullets_within_64', 'bullets_within_128'])
assert len(FIELDS) == N_NEW


def action_velocity(a):
    """Per-frame displacement of movement action a (0..17)."""
    dx, dy = DIRECTIONS[int(a) % 9]
    sp = SPEED_FOCUSED if int(a) >= 9 else SPEED_UNFOCUSED
    if dx and dy:
        sp = sp / math.sqrt(2.0)
    return dx * sp, dy * sp


def player_paths(px, py, horizon=TTI_HORIZON):
    """(18, horizon, 2) clamped player positions at t = 1..horizon for every held action."""
    t = np.arange(1, horizon + 1, dtype=np.float64)
    out = np.empty((18, horizon, 2))
    for a in range(18):
        vx, vy = action_velocity(a)
        out[a, :, 0] = np.clip(px + vx * t, X_MIN, X_MAX)
        out[a, :, 1] = np.clip(py + vy * t, Y_MIN, Y_MAX)
    return out


def bullet_arrays(projectiles, velocity_mode='exported'):
    """Enemy bullets of a raw snapshot -> dict of float64 arrays (pos, vel, axes, angle).

    velocity_mode 'exported' (v1): the exported velocity. 'fd_nomove' (v1.1, M50): bullets whose flags contain
    PFLAG_NOMOVE use the finite-difference velocity position - previous_position (exact for them, M48:
    229,309 / 229,309 pairs); every other bullet keeps the exported velocity (its previous_position equals
    its position at snapshot time)."""
    if velocity_mode not in VELOCITY_MODES:
        raise ValueError(f'unknown velocity_mode {velocity_mode!r}')
    if velocity_mode == 'exported':
        rows = [(z.position.x, z.position.y, z.velocity.x, z.velocity.y, z.collision_size.x, z.collision_size.y,
                 z.angle) for z in projectiles if z.category == PROJECTILE_ENEMY]
    else:
        rows = []
        for z in projectiles:
            if z.category != PROJECTILE_ENEMY:
                continue
            if int(z.flags) & PFLAG_NOMOVE:
                vx, vy = z.position.x - z.previous_position.x, z.position.y - z.previous_position.y
            else:
                vx, vy = z.velocity.x, z.velocity.y
            rows.append((z.position.x, z.position.y, vx, vy, z.collision_size.x, z.collision_size.y, z.angle))
    a = np.asarray(rows, dtype=np.float64).reshape(-1, 7)
    return {'pos': a[:, 0:2], 'vel': a[:, 2:4], 'axes': a[:, 4:6], 'angle': a[:, 6]}


def first_hit_frames(paths, bullets, geometry='true', lasers=None):
    """paths (A, T, 2); bullets from bullet_arrays. Returns int array (A,) of the first frame 1..T inside a
    hazard, 0 = none. geometry 'true' = rotated ellipse (Taisei); 'e2' = the E2 teacher's disc of radius
    6 + max(collision_size) around the centre (QA-10 reference)."""
    A, T, _ = paths.shape
    hit = np.zeros((A, T), dtype=bool)
    n = len(bullets['pos'])
    if n:
        t = np.arange(1, T + 1, dtype=np.float64)[:, None, None]          # (T,1,1)
        bpos = bullets['pos'][None] + bullets['vel'][None] * t            # (T,B,2)
        rel = paths[:, :, None, :] - bpos[None]                           # (A,T,B,2)
        if geometry == 'true':
            ang = bullets['angle'] + math.pi / 2
            cx, cy = np.cos(ang), np.sin(ang)
            u = rel[..., 0] * cx + rel[..., 1] * cy
            w = rel[..., 0] * cy - rel[..., 1] * cx
            ax, ay = bullets['axes'][:, 0], bullets['axes'][:, 1]
            with np.errstate(divide='ignore', invalid='ignore'):
                terms = (u * u) / (ax * ax) + (w * w) / (ay * ay)
            inside = np.nan_to_num(terms, nan=np.inf, posinf=np.inf) <= 0.25
        elif geometry == 'e2':
            r = 6.0 + np.max(bullets['axes'], axis=1)
            inside = (rel[..., 0] ** 2 + rel[..., 1] ** 2) <= r * r
        else:
            raise ValueError(geometry)
        hit |= inside.any(axis=2)
    if lasers:
        for seg in lasers:
            if len(seg) == 9:                       # v1.2 moving segment (endpoint velocities in px/frame)
                hit |= _moving_segment_hit(paths, seg)
                continue
            (ax_, ay_, bx_, by_, hw) = seg
            sx, sy = bx_ - ax_, by_ - ay_
            L2 = sx * sx + sy * sy
            qx, qy = paths[..., 0] - ax_, paths[..., 1] - ay_
            s = np.clip((qx * sx + qy * sy) / L2, 0.0, 1.0) if L2 > 0 else np.zeros_like(qx)
            dx, dy = qx - s * sx, qy - s * sy
            hit |= (dx * dx + dy * dy) <= hw * hw
    first = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, 0)
    return first.astype(np.int64)


def _moving_segment_hit(paths, seg):
    """(A, T) bool: path point at frame t within radius of the segment whose endpoints are a + va t, b + vb t."""
    ax_, ay_, bx_, by_, r, vax, vay, vbx, vby = seg
    T = paths.shape[1]
    t = np.arange(1, T + 1, dtype=np.float64)
    axt, ayt = ax_ + vax * t, ay_ + vay * t            # (T,)
    bxt, byt = bx_ + vbx * t, by_ + vby * t
    sx, sy = bxt - axt, byt - ayt
    L2 = sx * sx + sy * sy
    qx, qy = paths[..., 0] - axt[None, :], paths[..., 1] - ayt[None, :]    # (A, T)
    with np.errstate(divide='ignore', invalid='ignore'):
        s = np.where(L2[None, :] > 0, np.clip((qx * sx[None, :] + qy * sy[None, :]) / np.where(L2 > 0, L2, 1.0)[None, :],
                                              0.0, 1.0), 0.0)
    dx, dy = qx - s * sx[None, :], qy - s * sy[None, :]
    return (dx * dx + dy * dy) <= r * r


def moving_laser_segments(arrays, prev_arrays, laser_radius='collision'):
    """v1.2: the collision-active segments of laser_segments(arrays, laser_radius) in the same order; a segment whose
    (spawn_id, segment index) exists in prev_arrays (any laser) becomes (ax, ay, bx, by, r, vax, vay, vbx, vby) with
    va = a - a_prev, vb = b - b_prev (px per decision = per frame); unmatched segments stay static 5-tuples."""
    static = laser_segments(arrays, laser_radius=laser_radius)
    if prev_arrays is None:
        return static
    prev = {}
    ppts = prev_arrays['laser_points']
    for las in prev_arrays['lasers']:
        seg = ppts[las.first_point:las.first_point + las.point_count]
        for k, (p, q) in enumerate(zip(seg[:-1], seg[1:])):
            prev[(int(las.spawn_id), k)] = (p.position.x, p.position.y, q.position.x, q.position.y)
    keys = []
    pts = arrays['laser_points']
    for las in arrays['lasers']:
        if not las.collision_active:
            continue
        for k in range(max(int(las.point_count) - 1, 0)):
            keys.append((int(las.spawn_id), k))
    if len(keys) != len(static):
        raise AssertionError('segment bookkeeping mismatch')
    out = []
    for key, seg in zip(keys, static):
        pv = prev.get(key)
        if pv is None:
            out.append(seg)
            continue
        ax_, ay_, bx_, by_, r = seg
        out.append((ax_, ay_, bx_, by_, r, ax_ - pv[0], ay_ - pv[1], bx_ - pv[2], by_ - pv[3]))
    return out


def sliding_laser_hazard(arrays, laser_radius='collision', horizon=TTI_HORIZON):
    """v1.3: time-indexed hazard segments for frames 1..horizon -> dict of ax, ay, bx, by (S, T), r (S,),
    present (S, T) bool, or None when there is no collision-active segment (see the module docstring)."""
    t = np.arange(1, horizon + 1, dtype=np.float64)
    ones = np.ones(horizon, dtype=bool)
    AX, AY, BX, BY, R, PR = [], [], [], [], [], []
    pts_all = arrays['laser_points']
    for las in arrays['lasers']:
        if not las.collision_active:
            continue
        pts = pts_all[las.first_point:las.first_point + las.point_count]
        for p, q in zip(pts[:-1], pts[1:]):
            r = collision_radius(max(p.half_width, q.half_width), laser_radius)
            AX.append(np.full(horizon, p.position.x, dtype=np.float64))
            AY.append(np.full(horizon, p.position.y, dtype=np.float64))
            BX.append(np.full(horizon, q.position.x, dtype=np.float64))
            BY.append(np.full(horizon, q.position.y, dtype=np.float64))
            R.append(r)
            PR.append(t <= -min(float(p.time), float(q.time)))
        if len(pts) >= 2:
            i = min(range(len(pts)), key=lambda k: float(pts[k].time))
            j = i + 1 if i + 1 < len(pts) else i - 1
            e, n = pts[i], pts[j]
            dt = abs(float(e.time) - float(n.time))
            if dt > 1e-9:
                dx, dy = (e.position.x - n.position.x) / dt, (e.position.y - n.position.y) / dt
                s0 = np.maximum(0.0, t - float(las.timespan))
                AX.append(e.position.x + dx * s0)
                AY.append(e.position.y + dy * s0)
                BX.append(e.position.x + dx * t)
                BY.append(e.position.y + dy * t)
                R.append(collision_radius(e.half_width, laser_radius))
                PR.append(ones)
    if not AX:
        return None
    return {'ax': np.stack(AX), 'ay': np.stack(AY), 'bx': np.stack(BX), 'by': np.stack(BY),
            'r': np.asarray(R, dtype=np.float64), 'present': np.stack(PR)}


def hazard_hit_mask(paths, hazard):
    """(A, T) bool: path point at frame t within r of a present time-indexed segment."""
    if hazard is None:
        return np.zeros(paths.shape[:2], dtype=bool)
    px, py = paths[..., 0][:, :, None], paths[..., 1][:, :, None]
    ax, ay = hazard['ax'].T[None], hazard['ay'].T[None]
    sx, sy = hazard['bx'].T[None] - ax, hazard['by'].T[None] - ay
    L2 = sx * sx + sy * sy
    qx, qy = px - ax, py - ay
    with np.errstate(divide='ignore', invalid='ignore'):
        s = np.where(L2 > 0, np.clip((qx * sx + qy * sy) / np.where(L2 > 0, L2, 1.0), 0.0, 1.0), 0.0)
    dx, dy = qx - s * sx, qy - s * sy
    inside = (dx * dx + dy * dy) <= (hazard['r'] ** 2)[None, None, :]
    inside &= hazard['present'].T[None]
    return inside.any(axis=2)


def first_hit_frames_v13(paths, bullets, hazard, geometry='true'):
    """v1.3 first-hit frames: min over the bullet first hit (first_hit_frames, no lasers) and the sliding-laser hazard."""
    fb = first_hit_frames(paths, bullets, geometry=geometry, lasers=None)
    hit = hazard_hit_mask(paths, hazard)
    fl = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, 0)
    both = np.where((fb > 0) & (fl > 0), np.minimum(fb, fl), np.maximum(fb, fl))
    return both.astype(np.int64)


def collision_radius(half_width, laser_radius='visual'):
    """v1 'visual': the exported visual half-width; v1.1 'collision': Taisei's max(half_width - 4, 2)."""
    if laser_radius == 'visual':
        return half_width
    if laser_radius == 'collision':
        return max(half_width - LASER_RADIUS_OFFSET, LASER_RADIUS_MIN)
    raise ValueError(f'unknown laser_radius {laser_radius!r}')


def laser_segments(arrays, laser_radius='visual'):
    """Collision-active laser polyline segments [(ax, ay, bx, by, radius)]; radius from the max of the endpoint
    half-widths (v1: the visual half-width itself; v1.1: max(hw - 4, 2), QA-13)."""
    if laser_radius == 'visual':
        return _laser_segments_v1(arrays)
    out = []
    for (ax_, ay_, bx_, by_, hw) in _laser_segments_v1(arrays):
        out.append((ax_, ay_, bx_, by_, collision_radius(hw, laser_radius)))
    return out


def _laser_segments_v1(arrays):
    out = []
    pts = arrays['laser_points']
    for las in arrays['lasers']:
        if not las.collision_active:
            continue
        seg = pts[las.first_point:las.first_point + las.point_count]
        for p, q in zip(seg[:-1], seg[1:]):
            out.append((p.position.x, p.position.y, q.position.x, q.position.y, max(p.half_width, q.half_width)))
    return out


def encode_tti(first, horizon=TTI_HORIZON):
    return [0.0 if t <= 0 else 1.0 - t / horizon for t in first]


def item_block(items, px, py):
    rows = []
    for it in items:
        dx, dy = it.position.x - px, it.position.y - py
        ty = int(it.item_type)
        rows.append((dx * dx + dy * dy, dx / 480.0, dy / 560.0, float(ty in ITEM_POWER), float(ty in ITEM_POINT),
                     float(ty not in ITEM_POWER and ty not in ITEM_POINT)))
    rows.sort(key=lambda r: r[0])
    out = []
    for r in rows[:N_ITEMS]:
        out += list(r[1:])
    out += [0.0] * (5 * N_ITEMS - len(out))
    return out


def schema_options(schema=SCHEMA, velocity_mode=None, laser_radius=None):
    """Resolve (velocity_mode, laser_radius) for a schema; explicit arguments override (M50 attribution arms)."""
    if schema not in SCHEMA_OPTIONS:
        raise ValueError(f'unknown TSKILL3 schema {schema!r}')
    o = SCHEMA_OPTIONS[schema]
    vm = o['velocity_mode'] if velocity_mode is None else velocity_mode
    lr = o['laser_radius'] if laser_radius is None else laser_radius
    if vm not in VELOCITY_MODES or lr not in LASER_RADII:
        raise ValueError((vm, lr))
    return vm, lr


def tskill3_block(snapshot, geometry='true', schema=SCHEMA, velocity_mode=None, laser_radius=None, prev_snapshot=None):
    """The 66 new features from a raw snapshot (state, arrays). schema SCHEMA (v1, default), SCHEMA_V11, SCHEMA_V12
    (needs prev_snapshot = the previous decision's snapshot for laser motion; None -> static lasers) or SCHEMA_V13
    (sliding-window lasers from point .time; no previous snapshot); only the 18 time-to-impact values can differ
    between them. prev_snapshot is ignored by v1 / v1.1 / v1.3."""
    vm, lr = schema_options(schema, velocity_mode, laser_radius)
    st, arrays = snapshot
    p = st.player
    px, py = p.position.x, p.position.y
    b = bullet_arrays(arrays['projectiles'], velocity_mode=vm)
    if LASER_MOTION[schema] == 'sliding':
        first = first_hit_frames_v13(player_paths(px, py), b, sliding_laser_hazard(arrays, laser_radius=lr),
                                     geometry=geometry)
    else:
        if LASER_MOTION[schema] == 'fd':
            segs = moving_laser_segments(arrays, None if prev_snapshot is None else prev_snapshot[1], laser_radius=lr)
        else:
            segs = laser_segments(arrays, laser_radius=lr)
        first = first_hit_frames(player_paths(px, py), b, geometry=geometry, lasers=segs)
    walls = [(px - X_MIN) / (X_MAX - X_MIN), (X_MAX - px) / (X_MAX - X_MIN),
             (py - Y_MIN) / (Y_MAX - Y_MIN), (Y_MAX - py) / (Y_MAX - Y_MIN)]
    vel = [p.velocity.x / SPEED_UNFOCUSED, p.velocity.y / SPEED_UNFOCUSED]
    if len(b['pos']):
        d2 = ((b['pos'] - np.array([px, py])) ** 2).sum(axis=1)
        n64, n128 = int((d2 <= 64 * 64).sum()), int((d2 <= 128 * 128).sum())
    else:
        n64 = n128 = 0
    out = walls + vel + encode_tti(first) + item_block(arrays['items'], px, py) + [min(n64, 64) / 64, min(n128, 64) / 64]
    if len(out) != N_NEW:
        raise AssertionError(len(out))
    return out


def tskill3_features(obs, snapshot, schema=SCHEMA, prev_snapshot=None):
    """float32 vector of N_TOTAL = TSKILL2 skill_features(obs) (unchanged) + tskill3_block(snapshot, schema)."""
    from .torch_ppo import skill_features
    base = skill_features(obs)
    if base.shape != (N_BASE,):
        raise AssertionError(base.shape)
    return np.concatenate((base, np.asarray(tskill3_block(snapshot, schema=schema, prev_snapshot=prev_snapshot), dtype=np.float32)))


# ------------------------------------------------------------------ function-preserving warm start
def expand_input(model, n_new):
    """Replace model.base[0] (Linear n_old -> width) by ExpandedInput(n_old + n_new); returns the model.
    New input columns start at exactly zero weight, so logits and values are unchanged bit for bit on any
    input whose first n_old entries equal the old input (and whose new entries are finite)."""
    import torch
    from torch import nn

    class ExpandedInput(nn.Module):
        def __init__(self, old, n):
            super().__init__()
            self.old = old
            self.n_old = old.in_features
            self.w_new = nn.Parameter(torch.zeros(old.out_features, n, dtype=old.weight.dtype))
            self.in_features = old.in_features + n
            self.out_features = old.out_features

        def forward(self, x):
            return self.old(x[..., :self.n_old]) + nn.functional.linear(x[..., self.n_old:], self.w_new)

    first = model.base[0]
    if not isinstance(first, nn.Linear):
        raise TypeError('expected model.base[0] to be nn.Linear')
    model.base[0] = ExpandedInput(first, int(n_new))
    return model
