"""M160 moving-laser fork (brief claude/taisei-rsi-worker-brief-20261217-b.md, lane A 1) -- opt-in, pure, observation-only.
tti_fork_swept.py (1cef4bff..., M155's SWEPT+BODY arm), tti_fork_lasermo.py (03ba8315..., M129) and the forks under them are NOT edited; this module adds
the contacts of moving lasers to the 18 per-action predicted first-hit frames of the `body` arm: first = combine(body arm, moving lasers), so no predicted hit
ever moves later. The static laser hazard and the telegraphs of the combined fork stay as they are.

FIRST CANDIDATES (both missed the step-0 gate; kept for the record)
  lmv  tti_fork_lasermo FD1, margin 0, as M129 has it: points matched by index, hazard radius = the larger half-width of a segment's two ends (what is drawn).
  lmc  the same motion, radius = the game's own laser collision radius, max(half-width - 4, 2) (src/lasers/laser.c laser_collision).
CORRECTED MOTION MODEL (the one correction the brief allows; from the pinned source, src/lasers/laser.c laser_prepare_sampling_params / fill_samples /
calc_sample_width / laser_charge): a laser is the window [tail, head] of a curve C(u) in laser time u, with
      head = (age - 1) * speed + time_shift, at most death_time + time_shift;   tail = max(0, (age - 1) * speed + time_shift - timespan)
  (the exported age_frames is one frame ahead of the frame in which the points were sampled). What the index-matched model got wrong: it compared the i-th points
  of two frames, which are different points of the curve, and it had no hazard where the laser has not been yet.
  1. MATCH BY LASER TIME. v(u) = C now(u) - C one frame earlier(u): the motion of the curve itself (0 for most lasers; a sweeping beam or arc has v != 0).
  2. GROWING HEAD. The head moves on by `speed` per frame: C beyond the head continues with the turn rate and the speed change of its last two chords (exact for
     a line, an accelerated line and an arc). A piece is a hazard from the frame in which the head has passed it until the tail has.
  3. JUST ACTIVE. The history holds every laser, so a laser is extrapolated from its first active frame on; a laser that is not active yet is extrapolated too
     (the combined fork already treats its telegraph as a hazard from now on).
  Width along the window: the game's formula on the exported width where it reproduces the exported half-widths, else the exported half-widths.
  ltv  corrected motion, visual half-width.      ltc  corrected motion, the game's collision radius.
A segment at rest adds nothing (the static hazard holds it). With no such laser the result is the `body` arm exactly. No margin, no parameter was tuned.
This module imports only numpy, tti_fork2, tti_fork_comb, tti_fork_lasermo, tti_fork_swept and native_rl.obs_tskill3 (pure helpers); it reads only the snapshots
passed to it (no environment object, no future state; test_m160_moving_lasers.py checks that by AST).
"""
from __future__ import annotations

import math

import numpy as np

import tti_fork2 as f2
import tti_fork_comb as fc
import tti_fork_lasermo as fl
import tti_fork_swept as fs
from native_rl import obs_tskill3 as t3

HORIZON = fs.HORIZON
LMV, LMC, LTV, LTC = 'lmv', 'lmc', 'ltv', 'ltc'
INDEX_MEMBERS, MEMBERS = (LMV, LMC), (LTV, LTC)
SEG_START = 1                                                                 # sim/taisei_sim.h: this point starts a new piece (not joined to the one before)
STILL, SUB = 1e-3, 4                                                          # px / frame; integration steps per frame


def collision_radius(hw):
    """src/lasers/laser.c: radius = max(width * 0.5 - 4, 2); the exported half_width is width * 0.5."""
    return np.maximum(np.asarray(hw, dtype=np.float64) - 4.0, 2.0)


def game_half_width(width, span, u):
    """calc_sample_width * 0.5 with width_exponent 1, at the offset u from the window's start."""
    mid, tail = 0.5 * span, 0.625 * span
    return np.maximum(-0.375 * width / (tail * tail) * (u - mid - tail) * (u - mid + tail), 0.0)


class Curve:
    """One laser of one snapshot in laser time."""
    __slots__ = ('u', 'p', 'hw', 'joined', 'head', 'raw_tail', 'end', 'speed', 'span', 'width', 'active', 'has_head')

    def __init__(self, las, pts):
        seg = pts[las.first_point:las.first_point + las.point_count]
        self.speed, self.span, self.width, self.active = float(las.speed), float(las.timespan), float(las.width), bool(las.collision_active)
        raw = (las.age_frames - 1) * self.speed + float(las.time_shift)
        self.end = float(las.death_time) + float(las.time_shift)
        self.head, self.raw_tail = min(raw, self.end), raw - self.span
        t0 = max(0.0, self.raw_tail)
        self.p = np.asarray([(q.position.x, q.position.y) for q in seg], dtype=np.float64).reshape(-1, 2)
        self.hw = np.asarray([q.half_width for q in seg], dtype=np.float64)
        u = t0 - np.asarray([q.time for q in seg], dtype=np.float64)
        self.has_head = len(u) > 0 and u[-1] >= t0 + self.span - 1e-3         # the game labels the last sample with the window's end, wherever it is
        if self.has_head:
            u[-1] = max(self.head, u[-2] if len(u) > 1 else self.head)
        self.u = u
        self.joined = np.asarray([not int(q.flags) & SEG_START for q in seg[1:]], dtype=bool)

    def at(self, u):
        """Points of the curve at laser times u (clamped to the exported part)."""
        return np.stack([np.interp(u, self.u, self.p[:, i]) for i in (0, 1)], axis=1)


def curves(snapshot):
    _st, arrays = snapshot
    pts = arrays['laser_points']
    out = {}
    for las in arrays['lasers']:
        if las.point_count >= 2 and not int(las.clear_flags):
            c = Curve(las, pts)
            if np.all(np.diff(c.u) >= 0) and c.u[-1] > c.u[0]:
                out[int(las.spawn_id)] = c
    return out


class LaserHistory:
    """The index-matched members' history and the curves of the last two frames (the discipline of tti_fork2.ProjectileHistory)."""

    def __init__(self):
        self.index, self.entries = fl.LaserHistory(), []

    def push(self, snapshot):
        self.index.push(snapshot)
        f = f2.snapshot_frame(snapshot)
        if self.entries and f == self.entries[-1][0]:
            self.entries.pop()
        self.entries.append((f, curves(snapshot)))
        del self.entries[:-2]

    def now_and_before(self, frame):
        if not self.entries or self.entries[-1][0] != frame:
            raise RuntimeError('moving-laser fork: history does not end at the current snapshot (fail closed)')
        return self.entries[-1][1], (self.entries[0][1] if len(self.entries) == 2 and self.entries[0][0] == frame - 1 else {})


def ahead(c, steps):
    """(steps, 2): the curve at head + speed * 1..steps: from the last two chords (the newest point and the ones >= 1 and >= 2 units of laser time before it),
    constant turn rate and linearly changing speed. Exact for a line, an accelerated line and an arc."""
    h, n, p0, s = c.u[-1], len(c.u), c.p[-1], c.speed * np.arange(0, steps + 1, dtype=np.float64)
    i = next((k for k in range(n - 2, -1, -1) if h - c.u[k] >= 1.0 - 1e-6), 0)
    j = next((k for k in range(i - 1, -1, -1) if h - c.u[k] >= 2.0 - 1e-6), None)
    a, w2 = h - c.u[i], p0 - c.p[i]
    if a <= 0 or not np.any(w2):
        return np.repeat(p0[None], steps, axis=0)
    if j is None or not c.joined[j:].all():
        return p0 + (w2 / a) * s[1:, None]
    b, w1 = c.u[i] - c.u[j], c.p[i] - c.p[j]
    if not np.any(w1):
        return p0 + (w2 / a) * s[1:, None]
    gap = 0.5 * (a + b)                                                        # laser time between the two chords' middles
    om = math.atan2(w1[0] * w2[1] - w1[1] * w2[0], w1[0] * w2[0] + w1[1] * w2[1]) / gap

    def arc(chord, du):                                                        # mean speed on an arc, from its chord
        x = 0.5 * om * du
        return math.hypot(*chord) / du * (1.0 if abs(x) < 1e-6 else x / math.sin(x))
    v1, v2 = arc(w1, b), arc(w2, a)
    acc, th = (v2 - v1) / gap, math.atan2(w2[1], w2[0])
    m = s[:-1, None] + c.speed * (np.arange(SUB) + 0.5) / SUB                    # midpoint rule, SUB pieces per frame
    q, f = np.maximum(v2 + acc * (m + 0.5 * a), 0.0), th + om * (m + 0.5 * a)
    d = np.stack(((q * np.cos(f)).sum(axis=1), (q * np.sin(f)).sum(axis=1)), axis=1) * (c.speed / SUB)
    return p0 + np.cumsum(d, axis=0)


def turned(u, v, m, at):
    """The curve's own motion at the laser times `at` beyond u[m], the last one where it is known: v[m], turning on at the rate between u[m] - 1 and u[m] (0 for a
    curve that moves as a whole; the turn rate of the arc for an arc whose radius changes)."""
    v1, i = v[m], next((k for k in range(m - 1, -1, -1) if u[m] - u[k] >= 1.0 - 1e-6), None)
    if i is None or math.hypot(*v1) <= STILL or math.hypot(*v[i]) <= STILL:
        return np.repeat(v1[None], len(at), axis=0)
    v0 = v[i]
    f = math.atan2(v0[0] * v1[1] - v0[1] * v1[0], v0[0] * v1[0] + v0[1] * v1[1]) / (u[m] - u[i]) * (np.asarray(at) - u[m])
    return np.stack((v1[0] * np.cos(f) - v1[1] * np.sin(f), v1[0] * np.sin(f) + v1[1] * np.cos(f)), axis=1)


def corrected_segments(snapshot, lasers, member, horizon=HORIZON):
    """(segments, counts). Segments = (A0, VA, B0, VB, R (S, T), P (S, T)): end points at frame t = A0 + VA t, B0 + VB t; radius; present."""
    now, before = lasers.now_and_before(f2.snapshot_frame(snapshot))
    T = np.arange(1, horizon + 1, dtype=np.float64)
    out, n = [[] for _ in range(6)], {'n_lasers': len(now), 'n_moving': 0, 'n_growing': 0}

    def add(a0, va, b0, vb, ra, rb, present):
        if len(a0):
            for o, x in zip(out, (a0, va, b0, vb, np.maximum(ra, rb), present)):
                o.append(x)
    for sid, c in now.items():
        q = before.get(sid)
        v, m = np.zeros_like(c.p), len(c.u) - 1                                # m = the last point at which the curve's own motion is known
        if q is not None:
            known = np.nonzero((c.u <= q.u[-1]) & (c.u >= q.u[0]))[0]
            if len(known):
                lo, m = int(known[0]), int(known[-1])
                v[lo:m + 1] = (c.p - q.at(c.u))[lo:m + 1]
                v[:lo] = v[lo]
                v[m + 1:] = turned(c.u, v, m, c.u[m + 1:])
        exact = np.abs(game_half_width(c.width, c.span, c.u[:-1] - max(0.0, c.raw_tail)) - c.hw[:-1]).max() < 0.05
        tail = np.maximum(0.0, c.raw_tail + c.speed * T)                       # (T,)

        def radius(u, own):
            hw = game_half_width(c.width, c.span, np.asarray(u)[:, None] - tail[None]) if exact else np.repeat(np.asarray(own, dtype=np.float64)[:, None], horizon, axis=1)
            return collision_radius(hw) if member == LTC else hw
        moving = c.joined & (np.abs(v).max(axis=1)[:-1] + np.abs(v).max(axis=1)[1:] > STILL)
        if moving.any():
            n['n_moving'] += 1
            i = np.nonzero(moving)[0]
            r = radius(c.u, c.hw)
            add(c.p[i], v[i], c.p[i + 1], v[i + 1], r[i], r[i + 1], c.u[i + 1][:, None] > tail[None])
        steps = 0 if c.speed <= 0 or not c.has_head else min(horizon, int(math.ceil((c.end - c.head) / c.speed - 1e-6)))
        if steps > 0:
            n['n_growing'] += 1
            e = np.concatenate((c.p[-1:], ahead(c, steps)))
            u = np.minimum(c.head + c.speed * np.arange(steps + 1, dtype=np.float64), c.end)
            w = turned(c.u, v, m, np.concatenate((c.u[-1:], u[1:])))
            r = radius(u, np.full(steps + 1, c.hw.max()))
            add(e[:-1], w[:-1], e[1:], w[1:], r[:-1], r[1:], (T[None] >= np.arange(1, steps + 1)[:, None]) & (u[1:, None] > tail[None]))
    return (None if not out[0] else tuple(np.concatenate(o) for o in out)), n


def segment_hits(paths, segs):
    """(A, T) bool: the player's point within R of a present segment at the end of frame t. Only (segment, frame) pairs that can touch are evaluated."""
    A, T, _ = paths.shape
    hit = np.zeros((A, T), dtype=bool)
    if segs is None:
        return hit
    a0, va, b0, vb, r, present = segs
    t = np.arange(1, T + 1, dtype=np.float64)
    a = a0[:, None] + va[:, None] * t[None, :, None]                           # (S, T, 2)
    b = b0[:, None] + vb[:, None] * t[None, :, None]
    lo, hi = paths.min(axis=0)[None], paths.max(axis=0)[None]                   # (1, T, 2): the box that holds every path at frame t
    rr = r[:, :T, None]
    near = present[:, :T] & ((np.minimum(a, b) - rr <= hi) & (np.maximum(a, b) + rr >= lo)).all(axis=2)
    si, ti = np.nonzero(near)
    if not len(si):
        return hit
    a, b, rr = a[si, ti], b[si, ti], r[si, ti]
    d = b - a
    L2 = (d * d).sum(axis=1)
    q = paths[:, ti] - a[None]                                                # (A, N, 2)
    s = np.clip((q * d[None]).sum(axis=2) / np.where(L2 > 0, L2, 1.0)[None], 0.0, 1.0)
    e = q - s[..., None] * d[None]
    h = (e * e).sum(axis=2) <= (rr * rr)[None]
    ai, ni = np.nonzero(h)
    hit[ai, ti[ni]] = True
    return hit


def moving_hits(paths, snapshot, lasers, member):
    """(A, T) bool on any player paths (A, T, 2), and counts."""
    if member in MEMBERS:
        segs, n = corrected_segments(snapshot, lasers, member, paths.shape[1])
        return segment_hits(paths, segs), n
    if member not in INDEX_MEMBERS:
        raise ValueError(f'unknown member {member!r}')
    moving, n = fl.motion(snapshot, lasers.index, 'fd1')
    if member == LMC:
        moving = [(p, collision_radius(hw), v, a) for p, hw, v, a in moving]
    return t3.hazard_hit_mask(paths, fl.hazard(moving, 0.0, paths.shape[1])), n


def first_hit(snapshot, history, bodies, lasers, member, old=None, horizon=HORIZON, actions=None):
    """(first, info): the `body` arm's frames combined with the member's. bodies / lasers = histories that end at this snapshot. old = the combined
    fork's frames for the same arguments (computed there if not given)."""
    body, info = fs.first_hit(snapshot, history, bodies, old=old, horizon=horizon, actions=actions)
    st, _ = snapshot
    paths = t3.player_paths(st.player.position.x, st.player.position.y, horizon)
    if actions is not None:
        paths = paths[list(actions)]
    hit, n = moving_hits(paths, snapshot, lasers, member)
    lm = fs.first_of(hit)
    info = {**info, **n, 'first_bodyarm': [int(v) for v in body], 'first_moving': [int(v) for v in lm]}
    return fc.combine(body, lm), info
