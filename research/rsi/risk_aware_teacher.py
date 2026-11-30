"""E2 native-Ta​​isei risk-aware *baseline* controller, not a trained policy.

Uses only observations returned by the real Taisei native environment.
Prediction is locally linear, therefore not a collision oracle. We must compare
it to the existing geometric heuristic on identical *native* game seeds before
using it for imitation learning or calling it an improvement.

Collision geometry (documented 2026-11-30, auditor finding QA-10; behaviour
unchanged): ``effective_radius = 6 + 30 * max(|b[4]|, |b[5]|)`` is a 6 px
margin plus the bullet's *full* collision axis, treated as a circle on the
major axis. In Taisei 5668c41b the player is a point (swept segment) and an
enemy bullet hits inside an ellipse with semi-axes 0.5 * collision_size,
rotated by angle + pi/2 (src/projectile.c, src/util/geometry.c). For Stage 1's
dominant (6, 12) bullet the zero-clearance disc here is 18 px vs a true 3 x 6
px ellipse. The bullet angle is not in the 546-feature observation. This is a
deliberate-looking but undocumented safety margin of the GPT-era teacher; a
true-geometry variant is a teacher-v3 candidate, scored with the simulator
oracle (brief 2026-11-30-c, M36), never by tuning on dev seeds.
"""
from __future__ import annotations

import math

# Same movement index contract as native_rl.env.DIRECTIONS: still, U, D, L, R,
# UL, UR, DL, DR; indices 9-17 repeat those directions in Focus mode.
DIRECTIONS = ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0),
              (-1, -1), (1, -1), (-1, 1), (1, 1))
WIDTH, HEIGHT = 480.0, 560.0
LEFT, RIGHT, TOP, BOTTOM = 16.0, 464.0, 16.0, 544.0
PFLAG_NOMOVE = 1 << 8   # Taisei 5668c41b src/projectile.h:73 ("don't call move_update"); used only by M49's opt-in mode


def _risk_for_bullet(b, vx, vy, horizon):
    if len(b) < 7 or not b[6]:
        return 0.0
    dx, dy = float(b[0]) * WIDTH, float(b[1]) * HEIGHT
    rvx, rvy = float(b[2]) * 20.0 - vx, float(b[3]) * 20.0 - vy
    relative_speed2 = rvx * rvx + rvy * rvy
    if relative_speed2 > 1e-10:
        t = max(0.0, min(float(horizon), -(dx * rvx + dy * rvy) / relative_speed2))
    else:
        t = 0.0
    sep = math.hypot(dx + rvx * t, dy + rvy * t)
    effective_radius = 6.0 + 30.0 * max(abs(float(b[4])), abs(float(b[5])))
    clearance = max(0.0, sep - effective_radius)
    # Earlier risk is weighted more heavily. This proxy does not handle
    # non-linear bullets, complex laser geometry, or invulnerability.
    return 110.0 * math.exp(-clearance / 14.0) / (1.0 + t / 18.0)


def _wall_penalty(px, py, nx, ny, vx, vy):
    # Penalize projected border proximity as well as repeatedly commanding
    # motion *toward* an already reached edge. Raw projected position is not
    # clamped when scoring, to avoid hiding movement saturation.
    margin = 36.0
    proximity = (
        max(0.0, LEFT + margin - nx) ** 2
        + max(0.0, nx - (RIGHT - margin)) ** 2
        + max(0.0, TOP + margin - ny) ** 2
        + max(0.0, ny - (BOTTOM - margin)) ** 2
    )
    penalty = 35.0 * proximity / (margin * margin)
    if px < LEFT + 12.0 and vx < 0:
        penalty += 65.0
    if px > RIGHT - 12.0 and vx > 0:
        penalty += 65.0
    if py < TOP + 12.0 and vy < 0:
        penalty += 65.0
    if py > BOTTOM - 12.0 and vy > 0:
        penalty += 65.0
    return penalty


def risk_aware_scores(obs, horizon=18):
    """Return the 18 movement-action scores (higher is better) used by the teacher.

    Index i is the score of movement action i (same contract as DIRECTIONS; 9-17 are
    Focus). risk_aware_action is the first maximum of this list. Exposed for imitation
    diagnostics (regret, top-2 margin) and soft-target training; the arithmetic is the
    unchanged E2 teacher.
    """
    if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= 60:
        raise ValueError("Horizon must be an integer in 1..60")
    p = obs["player"]
    px, py = float(p[0]) * WIDTH, float(p[1]) * HEIGHT
    boss = obs["boss"]
    target_x = max(LEFT, min(RIGHT, px + float(boss[1]) * WIDTH)) if boss[0] else WIDTH / 2.0
    target_y = 480.0
    scores = []
    for action in range(18):
        dx, dy = DIRECTIONS[action % 9]
        norm = math.hypot(dx, dy) or 1.0
        speed = 2.5 if action >= 9 else 5.5
        vx, vy = speed * dx / norm, speed * dy / norm
        nx, ny = px + vx * horizon, py + vy * horizon
        wall_cost = _wall_penalty(px, py, nx, ny, vx, vy)
        position_cost = .022 * abs(max(LEFT, min(RIGHT, nx)) - target_x) + .016 * abs(
            max(TOP, min(BOTTOM, ny)) - target_y)
        risk = sum(_risk_for_bullet(b, vx, vy, horizon) for b in obs["bullets"])
        # No simulated trajectories are invented here. Laser point samples in
        # the actual observation have no velocity, so penalize conservatively.
        for z in obs["lasers"]:
            if len(z) < 4 or not z[3]:
                continue
            lx, ly = float(z[0]) * WIDTH, float(z[1]) * HEIGHT
            t = min(horizon, 8)
            sep = math.hypot(lx - vx * t, ly - vy * t)
            clearance = max(0.0, sep - 30.0 * abs(float(z[2])) - 6.0)
            risk += 60.0 * math.exp(-clearance / 16.0)
        # Tiny preference for staying/focused maneuvering if all else equal.
        motion_cost = .04 * (abs(dx) + abs(dy))
        scores.append(-risk - wall_cost - position_cost - motion_cost)
    return scores


def risk_aware_action(obs, horizon=18):
    """Choose 0..17 movement action; shooting remains automatic in TaiseiEnv.

    Deterministic and stateless, so it is a transparent teacher candidate,
    not a learned or provably safe shield. This version is fixed before native
    E2 evaluation; do not tune against the final sealed seeds. Ties go to the
    lowest action index (first maximum), as in the original loop.
    """
    scores = risk_aware_scores(obs, horizon)
    best_action, best_score = 0, float("-inf")
    for action, score in enumerate(scores):
        if score > best_score:
            best_score = score
            best_action = action
    return best_action


# --------------------------------------------------------------------------------------------
# M36 (brief 2026-11-30-c): opt-in teacher-v3 candidate with the true Taisei collision geometry.
# The E2 functions above are unchanged (bit-identical; test_m36_teacher_geom.py fuzzes them
# against a frozen copy). Only the per-bullet clearance differs from E2.

def ellipse_distance(u, v, a, b, iterations=100):
    """Euclidean distance from points (u, v) (ellipse frame) to the solid ellipse with semi-axes a (along
    u) and b (along v); 0 inside or on the boundary. Vectorised (numpy, imported lazily so the E2 path
    keeps its pure-python dependency set). Eberly's bisection on the Lagrange root, fixed iteration count
    (deterministic). Degenerate axes: b = 0 (or a = 0) is a segment, a = b = 0 a point."""
    import numpy as np
    u, v = np.abs(np.asarray(u, dtype=np.float64)), np.abs(np.asarray(v, dtype=np.float64))
    a, b = np.broadcast_to(np.asarray(a, dtype=np.float64), u.shape), np.broadcast_to(np.asarray(b, dtype=np.float64), u.shape)
    swap = a < b
    e0, e1 = np.where(swap, b, a), np.where(swap, a, b)       # e0 >= e1 >= 0
    y0, y1 = np.where(swap, v, u), np.where(swap, u, v)
    seg = e1 <= 1e-12
    e1s = np.where(seg, 1.0, e1)
    e0s = np.where(e0 <= 1e-12, 1.0, e0)
    z0, z1 = y0 / e0s, y1 / e1s
    g = z0 * z0 + z1 * z1 - 1.0
    r0 = (e0s / e1s) ** 2
    n0 = r0 * z0
    lo = np.maximum(0.0, z1 - 1.0)
    hi = np.maximum(lo, np.hypot(n0, z1) - 1.0)
    for _ in range(int(iterations)):
        s = 0.5 * (lo + hi)
        f = (n0 / (s + r0)) ** 2 + (z1 / (s + 1.0)) ** 2 - 1.0
        pos = f > 0
        lo, hi = np.where(pos, s, lo), np.where(pos, hi, s)
    s = 0.5 * (lo + hi)
    x0, x1 = r0 * y0 / (s + r0), y1 / (s + 1.0)
    d = np.hypot(x0 - y0, x1 - y1)
    d = np.where(g <= 0.0, 0.0, d)
    dseg = np.hypot(np.maximum(y0 - e0, 0.0), y1)               # segment along axis 0 (or a point)
    return np.where(seg, dseg, d)


def risk_aware_scores_geom(obs, raw_bullets, margin, horizon=18, velocity_mode='exported'):
    """M36 teacher-v3 candidate: E2 scoring (risk_aware_scores) with ONLY the per-bullet clearance changed.

    raw_bullets: one (angle_rad, collision_size_x_px, collision_size_y_px) per *active* obs bullet slot, in
    obs['bullets'] order (from the raw FFI snapshot; see m36_teacher_geom.raw_enemy_bullets). The clearance
    of a bullet is the distance from the player point to the bullet's collision ellipse at E2's closest-
    approach time t (Taisei 5668c41b src/projectile.c calc_projectile_collision: Ellipse axes =
    collision_size as full lengths, i.e. semi-axes 0.5 * collision_size, rotated by angle + pi/2;
    src/util/geometry.c point_in_ellipse), minus `margin` px, clamped at 0 as in E2. t, the risk formula
    (110 * exp(-clearance / 14) / (1 + t / 18)), walls, position, lasers, motion cost and speeds
    (5.5 / 2.5 px) are E2's, unchanged.

    M49 (brief 2026-11-30-f/-g, teacher v3.1), opt-in: velocity_mode='fd_nomove' replaces the exported
    velocity of every bullet whose Taisei flags contain PFLAG_NOMOVE (1 << 8, src/projectile.h:73) by the
    finite-difference velocity v_eff = position - previous_position. Then each raw_bullets entry must be
    (angle, cs_x, cs_y, flags, fd_x, fd_y) (see m49_teacher_v31.raw_enemy_bullets_v31); fd_x/fd_y None means
    "no previous position" and keeps the exported velocity. Bullets without PFLAG_NOMOVE always keep the
    exported velocity (their previous_position equals position at snapshot time). The default
    velocity_mode='exported' is the v3-m3 path, bit-identical (test_m49_teacher_v31.py fuzzes it against a
    frozen copy)."""
    import numpy as np
    if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= 60:
        raise ValueError("Horizon must be an integer in 1..60")
    if velocity_mode not in ('exported', 'fd_nomove'):
        raise ValueError(f"unknown velocity_mode {velocity_mode!r}")
    active = [b for b in obs["bullets"] if len(b) >= 7 and b[6]]
    if len(active) != len(raw_bullets):
        raise ValueError(f"raw_bullets ({len(raw_bullets)}) must align with the active obs bullets ({len(active)})")
    p = obs["player"]
    px, py = float(p[0]) * WIDTH, float(p[1]) * HEIGHT
    boss = obs["boss"]
    target_x = max(LEFT, min(RIGHT, px + float(boss[1]) * WIDTH)) if boss[0] else WIDTH / 2.0
    target_y = 480.0
    n = len(active)
    if n:
        bdx = np.array([float(b[0]) * WIDTH for b in active])
        bdy = np.array([float(b[1]) * HEIGHT for b in active])
        bvx = np.array([float(b[2]) * 20.0 for b in active])
        bvy = np.array([float(b[3]) * 20.0 for b in active])
        if velocity_mode == 'fd_nomove':
            for i, r in enumerate(raw_bullets):
                if len(r) != 6:
                    raise ValueError("velocity_mode='fd_nomove' needs (angle, cs_x, cs_y, flags, fd_x, fd_y) entries")
                if (int(r[3]) & PFLAG_NOMOVE) and r[4] is not None and r[5] is not None:
                    bvx[i], bvy[i] = float(r[4]), float(r[5])
        th = np.array([float(r[0]) for r in raw_bullets]) + math.pi / 2.0
        ca, sa = np.cos(th), np.sin(th)
        semi_a = 0.5 * np.abs(np.array([float(r[1]) for r in raw_bullets]))
        semi_b = 0.5 * np.abs(np.array([float(r[2]) for r in raw_bullets]))
    moves = []
    for action in range(18):
        dx, dy = DIRECTIONS[action % 9]
        norm = math.hypot(dx, dy) or 1.0
        speed = 2.5 if action >= 9 else 5.5
        moves.append((dx, dy, speed * dx / norm, speed * dy / norm))
    risks = [0.0] * 18
    if n:
        vx = np.array([m[2] for m in moves])[:, None]
        vy = np.array([m[3] for m in moves])[:, None]
        rvx = bvx[None, :] - vx
        rvy = bvy[None, :] - vy
        rs2 = rvx * rvx + rvy * rvy
        with np.errstate(divide='ignore', invalid='ignore'):
            tt = np.where(rs2 > 1e-10, np.clip(-(bdx[None, :] * rvx + bdy[None, :] * rvy) / np.where(rs2 > 1e-10, rs2, 1.0),
                                               0.0, float(horizon)), 0.0)
        qx, qy = bdx[None, :] + rvx * tt, bdy[None, :] + rvy * tt      # bullet centre relative to the player at t
        uu = qx * ca[None, :] + qy * sa[None, :]                         # cdot(q, dir)
        vv = qx * sa[None, :] - qy * ca[None, :]                         # ccross(q, dir) (sign irrelevant)
        dist = ellipse_distance(uu, vv, np.broadcast_to(semi_a, uu.shape), np.broadcast_to(semi_b, uu.shape))
        clearance = np.maximum(0.0, dist - float(margin))
        r = 110.0 * np.exp(-clearance / 14.0) / (1.0 + tt / 18.0)
        risks = [float(x) for x in r.sum(axis=1)]
    scores = []
    for action in range(18):
        dx, dy, vx_, vy_ = moves[action]
        nx, ny = px + vx_ * horizon, py + vy_ * horizon
        wall_cost = _wall_penalty(px, py, nx, ny, vx_, vy_)
        position_cost = .022 * abs(max(LEFT, min(RIGHT, nx)) - target_x) + .016 * abs(
            max(TOP, min(BOTTOM, ny)) - target_y)
        risk = risks[action]
        for z in obs["lasers"]:
            if len(z) < 4 or not z[3]:
                continue
            lx, ly = float(z[0]) * WIDTH, float(z[1]) * HEIGHT
            t = min(horizon, 8)
            sep = math.hypot(lx - vx_ * t, ly - vy_ * t)
            clearance = max(0.0, sep - 30.0 * abs(float(z[2])) - 6.0)
            risk += 60.0 * math.exp(-clearance / 16.0)
        motion_cost = .04 * (abs(dx) + abs(dy))
        scores.append(-risk - wall_cost - position_cost - motion_cost)
    return scores


def first_max(scores):
    """Index of the first maximum (risk_aware_action's tie rule)."""
    best_action, best_score = 0, float("-inf")
    for action, score in enumerate(scores):
        if score > best_score:
            best_score = score
            best_action = action
    return best_action
