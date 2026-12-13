"""M129 laser-motion fork (brief claude/taisei-rsi-worker-brief-20261214-b.md, lane B section 2, task M129) -- opt-in,
pure, observation-only. A layer over the committed, pinned combined fork; none of these is edited:
  tti_fork_comb.py  (M121, sha256 6711c4e3...): per action first = min(fork2 fd2_m0, tele_r6) (union of hazards);
  tti_fork2.py      (M119, sha256 3e2597d1...); tti_fork_tele.py (M120, sha256 93599bb2...).

WHY (M128, T-20261128-425): under the combined fork, 35 of 67 Stage 5 Easy life losses (52 %) are U / E-sel deaths
whose killer is a collision-active laser whose exported points moved >= 2 px over the last 10 frames (spawn_id
match). Every current fork treats collision-active lasers as STATIC segments at their current exported position
(obs_tskill3 v1 'visual' half-width). Note (obs_tskill3 v1.3 docstring, M79): most collision-active lasers are a window
of points sliding along a path, so index-matched point motion covers both a sweeping / rotating laser and a laser whose
head advances along its path.

LASER-MOTION HAZARDS (this module), member (mode, margin), mode in {'fd1', 'fd2'}, margin in {0, 1} px:
  history   LaserHistory keeps, per decision already observed, every COLLISION-ACTIVE laser of that decision's native
            snapshot keyed by spawn_id: its exported points (laser_points[first_point : first_point + point_count]
            positions) and half-widths. Frame discipline = tti_fork2.ProjectileHistory's (non-decreasing logical frames;
            a decision whose frame did not advance replaces that frame's entry; DEPTH 3; reads only f, f-1, f-2).
  matching  a laser of the current snapshot (frame f) is EXTRAPOLATED iff the same spawn_id was collision-active at
            f - 1; points are matched by index over the COMMON PREFIX m = min(point counts) (M128's laser_moving rule;
            a growing laser keeps its earlier points' indices), m >= 2; only the matched prefix p0[:m] gets a motion
            hazard, every other point / laser gets none (the comb fork keeps all of them static, as now).
  'fd1'     per matched point v = p0 - p1; p(t) = p0 + v t.
  'fd2'     if also active at f - 2: prefix m = min over the three counts, a = p0 - 2 p1 + p2,
            p(t) = p0 + v t + a t (t + 1) / 2 (tti_fork2's convention); else fd1.
  moving    only lasers with some point v != 0 or a != 0 get a hazard (a static laser adds nothing: the comb fork already
            holds it), so with no moving laser the result is tti_fork_comb.first_hit EXACTLY (identity tested).
  hazard    at frame t = 1..horizon, every segment between consecutive extrapolated points, capsule radius = max of its
            endpoints' half-widths (v1 'visual', as every current fork's lasers) + margin; contact iff the held
            player point (obs_tskill3.player_paths, clamped) is within the radius (obs_tskill3.hazard_hit_mask),
            sampled once per frame like every other fork (no swept area between frames).
  combined  tti_fork_comb.combine(comb, lasermo) per action (the pinned union rule): first frame at which ANY hazard of
            the comb fork or of the moving-laser extrapolation is touched.
This module imports only numpy, native_rl.obs_tskill3 (pure helpers), tti_fork2 (snapshot_frame, decode,
substitute_tti) and tti_fork_comb; it reads only the snapshot and the two observed-history objects passed to it (no
environment object, no future state; test_tti_fork_lasermo.py checks that by AST).
"""
from __future__ import annotations

import numpy as np

from native_rl import obs_tskill3 as t3
import tti_fork2 as f2
import tti_fork_comb as fc

MODES = ('fd1', 'fd2')
MARGINS = (0.0, 1.0)
MEMBERS = tuple((m, g) for m in MODES for g in MARGINS)
DEPTH = 3
HORIZON = fc.HORIZON
N_ACTIONS = fc.N_ACTIONS


def name_of(mode, margin):
    return f'lm_{mode}_m{int(margin)}'


def active_lasers(snapshot):
    """{spawn_id: (points (n, 2) float64, half_widths (n,) float64)} of the collision-active lasers."""
    _st, arrays = snapshot
    pts = arrays['laser_points']
    out = {}
    for las in arrays['lasers']:
        if not las.collision_active:
            continue
        seg = pts[las.first_point:las.first_point + las.point_count]
        out[int(las.spawn_id)] = (np.asarray([(q.position.x, q.position.y) for q in seg], dtype=np.float64)
                                  .reshape(-1, 2),
                                  np.asarray([q.half_width for q in seg], dtype=np.float64))
    return out


class LaserHistory:
    """Collision-active lasers at the decisions observed so far (one entry per decision snapshot)."""

    def __init__(self, depth=DEPTH):
        self.depth = int(depth)
        self.entries = []           # [(frame, {spawn_id: points (n, 2)})], frames strictly increasing

    def push(self, snapshot):
        f = f2.snapshot_frame(snapshot)
        if self.entries and f < self.entries[-1][0]:
            raise ValueError(f'laser history: frame {f} before {self.entries[-1][0]} (observed states only, in order)')
        if self.entries and f == self.entries[-1][0]:
            self.entries.pop()
        self.entries.append((f, {k: v[0] for k, v in active_lasers(snapshot).items()}))
        del self.entries[:-self.depth]

    def latest_frame(self):
        return self.entries[-1][0] if self.entries else None

    def at(self, frame):
        for f, las in self.entries:
            if f == frame:
                return las
        return None


def motion(snapshot, history, mode):
    """[(points0 (n,2), half_widths (n,), v (n,2), a (n,2))] for the MOVING collision-active lasers, and counts."""
    if mode not in MODES:
        raise ValueError(f'unknown laser-motion mode {mode!r}')
    frame = f2.snapshot_frame(snapshot)
    if history is None or history.latest_frame() != frame:
        raise RuntimeError('laser-motion fork: history does not end at the current snapshot (fail closed)')
    p1, p2 = history.at(frame - 1) or {}, history.at(frame - 2) or {}
    out = []
    n = {'n_lasers': 0, 'n_matched': 0, 'n_fd2': 0, 'n_moving': 0}
    for sid, (p0, hw) in active_lasers(snapshot).items():
        n['n_lasers'] += 1
        q1 = p1.get(sid)
        q2 = p2.get(sid) if mode == 'fd2' else None
        m = min(len(p0), len(q1)) if q1 is not None else 0
        if q2 is not None and min(m, len(q2)) >= 2:
            m = min(m, len(q2))
        else:
            q2 = None
        if m < 2:
            continue
        n['n_matched'] += 1
        v = p0[:m] - q1[:m]
        a = np.zeros_like(v)
        if q2 is not None:
            a = p0[:m] - 2.0 * q1[:m] + q2[:m]
            n['n_fd2'] += 1
        if not (np.any(v != 0.0) or np.any(a != 0.0)):
            continue
        n['n_moving'] += 1
        out.append((p0[:m], hw[:m], v, a))
    return out, n


def hazard(moving, margin, horizon=HORIZON):
    """obs_tskill3.hazard_hit_mask input: segments (S, T) of the extrapolated moving lasers, or None."""
    if not moving:
        return None
    t = np.arange(1, horizon + 1, dtype=np.float64)[:, None, None]       # (T,1,1)
    AX, AY, BX, BY, R = [], [], [], [], []
    for p0, hw, v, a in moving:
        P = p0[None] + v[None] * t + a[None] * (t * (t + 1.0) / 2.0)       # (T, n, 2)
        AX.append(P[:, :-1, 0].T)
        AY.append(P[:, :-1, 1].T)
        BX.append(P[:, 1:, 0].T)
        BY.append(P[:, 1:, 1].T)
        R.append(np.maximum(hw[:-1], hw[1:]) + float(margin))
    ax = np.concatenate(AX)
    return {'ax': ax, 'ay': np.concatenate(AY), 'bx': np.concatenate(BX), 'by': np.concatenate(BY),
            'r': np.concatenate(R), 'present': np.ones(ax.shape, dtype=bool)}


def lasermo_first_hit(snapshot, history, mode, margin, horizon=HORIZON, actions=None):
    """First-hit frames (0 = none) of the moving-laser hazards alone -> (first, counts)."""
    if float(margin) < 0:
        raise ValueError('margin must be >= 0')
    st, _arrays = snapshot
    paths = t3.player_paths(st.player.position.x, st.player.position.y, horizon)
    if actions is not None:
        paths = paths[list(actions)]
    moving, n = motion(snapshot, history, mode)
    hz = hazard(moving, margin, horizon)
    n['n_segments'] = 0 if hz is None else int(len(hz['r']))
    hit = t3.hazard_hit_mask(paths, hz)
    return np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, 0).astype(np.int64), n


def first_hit(snapshot, history, laser_history, mode, margin, horizon=HORIZON, actions=None, tele=True):
    """(combined first-hit frames, info): tti_fork_comb.combine(comb, moving-laser hazards). info = tti_fork_comb's
    info + 'first_comb' (comb frames), 'first_lasermo', the laser counts and 'lasermo_changed' (actions whose frame
    differs from comb)."""
    c0, info = fc.first_hit(snapshot, history, horizon=horizon, actions=actions, tele=tele)
    lm, n = lasermo_first_hit(snapshot, laser_history, mode, margin, horizon=horizon, actions=actions)
    c = fc.combine(c0, lm)
    info = dict(info)
    info.update(n, mode=mode, margin=float(margin), first_comb=[int(v) for v in c0],
                first_lasermo=[int(v) for v in lm], lasermo_changed=int((c != np.asarray(c0)).sum()))
    return c, info


decode = f2.decode
substitute_tti = f2.substitute_tti
