"""M164 one-turn plans for the shield's fallback (brief claude/taisei-rsi-worker-brief-20261217-d.md, lane B 1) -- opt-in, pure, observation-only.
tti_shield_ext.py, tti_fork_swept.py, tti_fork_comb.py, tti_fork2.py, tti_fork_tele.py and obs_tskill3.py are NOT edited.

THE PINNED SHIELD asks one question: "what if I hold ONE movement action for the whole horizon?". Where the policy's action is hit within 30 frames and no
valid held action is free for 30 (reason `fallback`) it plays the held action with the latest predicted hit, and the M98 rule spends a Bomb if that hit comes
within 10 frames.

RULE PLAN (fixed in the brief; nothing is tuned). It is asked only at a `fallback` decision.
  candidates  every valid held action (the pinned shield's own predicted frames)
              + every plan (a1, k, a2): a1 (valid under the wall mask) for k frames, then a2 (any of the 18) to the horizon, k in K
              + the rest of the plan followed at the previous decision, if there is one: (a1, k - 1, a2), or a2 held once k is used up.
                It is dropped when its next action is masked, when a held action was chosen, or when the shield's reason was not `fallback` in between.
  paths       obs_tskill3.player_paths' speeds and field clamp; a plan's second part starts at its (clamped) position after k frames.
  hazards     exactly those of M155's `body` arm (tti_fork_swept on tti_fork_comb) on those paths: enemy projectiles at each frame's end and on the segment
              swept between two frames, under both position models; collision-active lasers; telegraphs while they last; bodies. Horizon 60.
  choice      the candidate with the LATEST first hit, decoded as the shield decodes it (frames 1..59; 60 or none = no hit = latest). Ties: the plan being
              followed, then a held action, then the higher policy logit of the first action, then the smaller k, then the lower indices (a1, a2).
  A plan with a2 = a1 is the held action and is not listed twice. A plan whose first part is already hit is never later than its held first action.
first_frames() walks the frames 1..59 with the plans still alive, so the result is that of the full evaluation on every path (tested against
m155_contact_check.fork_masks). This module imports only math, numpy and the pinned pure modules; it reads only the snapshots passed to it (no environment object, no future
state; test_m164_plan_shield.py checks that by AST).
"""
from __future__ import annotations

import math

import numpy as np

import tti_fork2 as f2
import tti_fork_comb as fc
import tti_fork_swept as fs
import tti_fork_tele as ft
from native_rl import obs_tskill3 as t3

HORIZON, N_ACTIONS = f2.HORIZON, f2.N_ACTIONS
FREE = 30                                                  # = tti_shield_bomb.H: "free for 30 frames" is no fallback
K = (1, 2, 3, 4, 6, 8, 10, 12, 16, 20)
LAST = HORIZON - 1                                         # the latest frame the shield can decode as a hit
VEL = np.asarray([t3.action_velocity(a) for a in range(N_ACTIONS)], dtype=np.float64)
LO, HI = np.array([t3.X_MIN, t3.Y_MIN]), np.array([t3.X_MAX, t3.Y_MAX])
STEP = float(np.abs(VEL).max())


def later(first):
    """First-hit frame (0 = none) -> the order of the shield: 1..59 as they are, 60 or none = 61."""
    first = np.asarray(first)
    return np.where((first <= 0) | (first > LAST), HORIZON + 1, first)


def pairs(p, x0, x1, y0, y1):
    """Indices (point, box) of all points (N, 2) inside the boxes."""
    order = np.argsort(p[:, 0], kind='stable')
    xs = p[order, 0]
    lo = np.searchsorted(xs, x0, 'left')
    n = np.maximum(np.searchsorted(xs, x1, 'right') - lo, 0)
    tot = int(n.sum())
    if not tot:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    bi = np.repeat(np.arange(len(n)), n)
    pi = order[np.arange(tot) - np.repeat(np.cumsum(n) - n, n) + np.repeat(lo, n)]
    y = p[pi, 1]
    ok = (y >= y0[bi]) & (y <= y1[bi])
    return pi[ok], bi[ok]


class Hazards:
    """Everything the `body` arm tests, for player steps prev -> cur that end at frame t (1..60) after this snapshot."""

    def __init__(self, snapshot, history, bodies, horizon=HORIZON):
        st, arrays = snapshot
        self.p0 = np.array([st.player.position.x, st.player.position.y], dtype=np.float64)
        self.step = STEP + float(np.abs(self.p0 - np.clip(self.p0, LO, HI)).max())      # the longest step per axis (the first one may enter the field)
        rows, self.models = f2.projectile_rows(snapshot), []
        if rows:
            a = np.asarray([r[1:8] for r in rows], dtype=np.float64)
            on = (a[:, 4:6] > 0).all(axis=1)
            ang = a[on, 6] + math.pi / 2
            self.axes, self.cx, self.cy = a[on, 4:6], np.cos(ang), np.sin(ang)
            for mode in (fc.FORK2[0], 'v1'):
                b = np.concatenate((a[None, on, 0:2], f2.trajectories(rows, history, mode, f2.snapshot_frame(snapshot), horizon)[0][:, on]))
                reach = np.abs(np.diff(b, axis=0)).max(axis=2) + 0.5 * self.axes.max(axis=1) + self.step + 1.0       # (T, B): as tti_fork_swept.swept_hits
                self.models.append((b, reach))
        self.active = self._segments(t3.laser_segments(arrays, laser_radius='visual'))
        self.tele = self._segments(ft.telegraph_segments(arrays))
        self.bodies = []
        prev = None
        for key, x, y, vx, vy, r, start in fs.body_rows(snapshot):
            prev = bodies.previous(int(st.logical_frame)) if prev is None else prev
            q = prev.get(key)
            if q is not None:
                vx, vy = x - q[0], y - q[1]
            self.bodies.append((x, y, vx, vy, r, start))

    @staticmethod
    def _segments(segs):
        return np.asarray(segs, dtype=np.float64).reshape(-1, 5) if segs else None

    def hit(self, t, prev, cur):
        """(N,) bool: the step prev -> cur (N, 2 each) that ends at frame t touches a hazard."""
        out = np.zeros(len(cur), dtype=bool)
        if not len(cur):
            return out
        for b, reach in self.models:
            p, r = b[t], reach[t - 1]
            pi, bi = pairs(cur, p[:, 0] - r, p[:, 0] + r, p[:, 1] - r, p[:, 1] + r)
            if not len(pi):
                continue
            ax, ay, cx, cy = self.axes[bi, 0], self.axes[bi, 1], self.cx[bi], self.cy[bi]
            r1, r0 = cur[pi] - p[bi], prev[pi] - b[t - 1][bi]
            u, w = r1[:, 0] * cx + r1[:, 1] * cy, r1[:, 0] * cy - r1[:, 1] * cx
            u0, w0 = r0[:, 0] * cx + r0[:, 1] * cy, r0[:, 0] * cy - r0[:, 1] * cx
            h = (u * u) / (ax * ax) + (w * w) / (ay * ay) <= 0.25                       # the end-point test (tti_fork2._bullet_hits)
            h |= fs.segment_touches(u0 / ax, w0 / ay, u / ax, w / ay)                   # the swept test (tti_fork_swept.swept_hits)
            out[pi[h]] = True
        if self.active is not None:
            out |= self._near_segment(self.active, cur, self.active[:, 4])
        if self.tele is not None:
            z = self.tele[self.tele[:, 4] >= t]
            if len(z):
                out |= self._near_segment(z, cur, np.full(len(z), fc.TELE_R), prev, self.step)
        for x, y, vx, vy, r, start in self.bodies:
            if t >= start:
                dx, dy = cur[:, 0] - (x + vx * t), cur[:, 1] - (y + vy * t)
                out |= dx * dx + dy * dy < r * r
        return out

    @staticmethod
    def _near_segment(z, cur, radius, prev=None, step=0.0):
        """Within `radius` of a segment (obs_tskill3.first_hit_frames); with prev also the motion-line crossing of tti_fork_tele.telegraph_hit_mask."""
        out, m = np.zeros(len(cur), dtype=bool), radius + 1.0 + step
        pi, si = pairs(cur, np.minimum(z[:, 0], z[:, 2]) - m, np.maximum(z[:, 0], z[:, 2]) + m, np.minimum(z[:, 1], z[:, 3]) - m, np.maximum(z[:, 1], z[:, 3]) + m)
        if not len(pi):
            return out
        ax, ay, bx, by, r = z[si, 0], z[si, 1], z[si, 2], z[si, 3], radius[si]
        px, py, sx, sy = cur[pi, 0], cur[pi, 1], bx - ax, by - ay
        l2, qx, qy = sx * sx + sy * sy, px - ax, py - ay
        s = np.where(l2 > 0, np.clip((qx * sx + qy * sy) / np.where(l2 > 0, l2, 1.0), 0.0, 1.0), 0.0)
        dx, dy = qx - s * sx, qy - s * sy
        h = dx * dx + dy * dy <= r * r
        if prev is not None:
            ox, oy = prev[pi, 0], prev[pi, 1]
            d1, d2 = ft._cross(ox, oy, px, py, ax, ay), ft._cross(ox, oy, px, py, bx, by)
            d3, d4 = ft._cross(ax, ay, bx, by, ox, oy), ft._cross(ax, ay, bx, by, px, py)
            h |= (l2 > 0) & ((px != ox) | (py != oy)) & (d1 * d2 <= 0) & (d3 * d4 <= 0)
        out[pi[h]] = True
        return out


def plan_position(p0, a1, k, a2, t):
    """(N, 2) clamped positions of the plans (arrays a1, k, a2) at frame t (0 = now)."""
    first = np.minimum(k, t)[:, None]
    at = np.clip(p0 + VEL[a1] * first, LO, HI)
    return np.where(t <= k[:, None], at, np.clip(at + VEL[a2] * (t - first), LO, HI))


def plan_paths(p0, a1, k, a2, horizon=HORIZON):
    """(N, T, 2): the same positions for t = 1..horizon (used by the tests and the step-0 checks)."""
    return np.stack([plan_position(np.asarray(p0, dtype=np.float64), np.asarray(a1), np.asarray(k), np.asarray(a2), t) for t in range(1, horizon + 1)], axis=1)


def held_frames(hz, horizon=HORIZON):
    """The 18 held actions with this module's code: must equal the pinned `body` frames (0 = none within the horizon)."""
    a, first = np.arange(N_ACTIONS), np.zeros(N_ACTIONS, dtype=np.int64)
    k, prev = np.full(N_ACTIONS, horizon), np.broadcast_to(hz.p0, (N_ACTIONS, 2))
    for t in range(1, horizon + 1):
        cur = plan_position(hz.p0, a, k, a, t)
        first[(first == 0) & hz.hit(t, prev, cur)] = t
        prev = cur
        if (first > 0).all():
            break
    return first


def first_frames(hz, held, a1, k, a2):
    """First hit (1..59, 0 = none) of each plan; held = the 18 frames of the held actions (they decide the first k frames)."""
    a1, k, a2 = (np.asarray(v, dtype=np.int64) for v in (a1, k, a2))
    h = np.asarray(held)[a1]
    first = np.where((h > 0) & (h <= np.minimum(k, LAST)), h, 0)
    alive = np.nonzero(first == 0)[0]
    for t in range(1, LAST + 1):
        if not len(alive):
            break
        on = alive[k[alive] < t]
        if not len(on):
            continue
        q = a1[on], k[on], a2[on]
        dead = on[hz.hit(t, plan_position(hz.p0, *q, t - 1), plan_position(hz.p0, *q, t))]
        if len(dead):
            first[dead] = t
            alive = alive[first[alive] == 0]
    return first


def plan_list(valid):
    """(a1, k, a2) of every plan whose first action is valid, in the order of the tie rule's indices."""
    q = [(a, k, b) for a in valid for k in K for b in range(N_ACTIONS) if b != a]
    return tuple(np.asarray(v, dtype=np.int64) for v in zip(*q)) if q else tuple(np.zeros(0, dtype=np.int64) for _ in range(3))


def rest_of(plan):
    """The plan after one more frame: (a1, k - 1, a2); k = 0 = a2 held from now on."""
    a1, k, a2 = plan
    return (a1, k - 1, a2) if k > 0 else (a1, 0, a2)


def next_action(plan):
    return int(plan[0] if plan[1] > 0 else plan[2])


def choose(hz, held, logits, rest=None):
    """One `fallback` decision. held = the pinned 18 frames, logits = the policy's masked movement logits (-inf = masked), rest = what is left of the plan
    followed at the previous decision. -> {'action', 'first' (1..59 or None), 'kind' held / plan / rest, 'plan' (a1, k, a2) or None, 'n_free' (plans free for 30
    frames), 'best_plan' (the latest decoded first hit of any plan, None = no hit)}."""
    lg = [float(v) for v in logits]
    valid = [a for a in range(N_ACTIONS) if lg[a] != -math.inf]
    hl = later(held)
    b = min(valid, key=lambda a: (-hl[a], -lg[a], a))
    best = ((-int(hl[b]), 1), {'action': b, 'kind': 'held', 'plan': None, 'later': int(hl[b])})
    a1, k, a2 = plan_list(valid)
    fl = later(first_frames(hz, held, a1, k, a2))
    if len(fl):
        top = np.nonzero(fl == fl.max())[0]
        i = min(top, key=lambda j: (-lg[a1[j]], k[j], a1[j], a2[j]))
        best = min(best, ((-int(fl[i]), 2), {'action': int(a1[i]), 'kind': 'plan', 'plan': (int(a1[i]), int(k[i]), int(a2[i])), 'later': int(fl[i])}), key=lambda q: q[0])
    if rest is not None and next_action(rest) in valid:
        r1, rk, r2 = (int(v) for v in rest)
        rl = int(hl[r2]) if rk == 0 else int(later(first_frames(hz, held, [r1], [rk], [r2]))[0])
        best = min(best, ((-rl, 0), {'action': next_action(rest), 'kind': 'rest', 'plan': (r1, rk, r2), 'later': rl}), key=lambda q: q[0])
    out = best[1]
    out['first'] = None if out['later'] > LAST else out['later']
    out['n_free'] = int((fl > FREE).sum())
    out['best_plan'] = None if not len(fl) or fl.max() > LAST else int(fl.max())
    return out
