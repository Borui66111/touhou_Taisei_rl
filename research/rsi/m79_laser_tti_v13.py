#!/usr/bin/env python3
"""M79 (G6 LONG, lane B): TSKILL3 schema v1.3 -- laser motion by physical correspondence.

claude/taisei-rsi-worker-brief-20261209-c.md task M79 (rank 3, supervisor Cycle 47).
H79 (brief): laser hazards move mostly by their sampling window sliding along a parametric path (and by path motion),
so matching segment *index* across frames mis-states motion (M77: false alarms from frame 1). Extrapolating with
correspondence by the laser's curve parameter/time, with v1.1 static fallback where the match is inconsistent, cuts
misses without inflating false alarms.

Development (brief: "only on M77's committed CP1 states and labels (112000-112019)"): `dev-dump` re-simulates M77's
committed rollouts (every digest_after checked; no new seed, no fork, no new label) and stores the laser / bullet
geometry of each selected state and of the previous decision; `dev-eval` scores <= 3 v1.3 variants against M77's
committed hold-60 ground truth (pure; recomputes M77's committed v1.1 / v1.2 first-hit frames exactly as a check).
CP1 = M77 CP1 machinery on the fresh block 114000-114019 (default_rng(7900)) with v1.3 predictions added.

Modes: dev-dump / dev-eval / checks / cp1 / recompute; children: dump-child / rollout / label / fresh.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import pathlib
import pickle
import sys
import time
import types
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m77_laser_tti as m77  # noqa: E402

NS = types.SimpleNamespace
TASK_ID, EXPERIMENT = 'M79', 'E42'
PREREG_MARK = 'M79 preregistration'
PREREGISTRATION = 'T-20261128-2xx'
EVIDENCE = HERE / 'evidence'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = EVIDENCE / 'm79_laser_tti_v13_20261209'
M77_DIR = EVIDENCE / 'm77_laser_tti_20261209'
DEV_SEEDS = list(range(112000, 112020))       # M77's committed CP1 block (development only)
CP1_SEEDS = list(range(114000, 114020))       # brief: fresh block
CHECK_SEED = 114500
SELECT_RNG = 7900
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ geometry dump (pure containers)
def dump_snapshot(snapshot):
    """Compact, picklable copy of what the TTI needs: player, bullet arrays (fd_nomove), lasers with every point."""
    from native_rl import obs_tskill3 as T
    st, arrays = snapshot
    p = st.player
    b = T.bullet_arrays(arrays['projectiles'], velocity_mode='fd_nomove')
    pts = arrays['laser_points']
    lasers = []
    for las in arrays['lasers']:
        seg = pts[las.first_point:las.first_point + las.point_count]
        lasers.append({'spawn_id': int(las.spawn_id), 'collision_active': int(las.collision_active),
                       'age_frames': int(las.age_frames), 'width': float(las.width), 'speed': float(las.speed),
                       'timespan': float(las.timespan), 'death_time': float(las.death_time),
                       'time_shift': float(las.time_shift), 'origin': (float(las.origin.x), float(las.origin.y)),
                       'points': [(float(q.position.x), float(q.position.y), float(q.half_width), float(q.time),
                                   int(q.flags)) for q in seg]})
    return {'frame': int(st.logical_frame), 'px': float(p.position.x), 'py': float(p.position.y),
            'bullets': {k: v.tolist() for k, v in b.items()}, 'lasers': lasers}


def arrays_of(d):
    """Rebuild a laser 'arrays' view (attribute access as taisei_ffi) from a dump."""
    lasers, pts = [], []
    for L in d['lasers']:
        lasers.append(NS(spawn_id=L['spawn_id'], collision_active=L['collision_active'], first_point=len(pts),
                         point_count=len(L['points']), timespan=L['timespan'], age_frames=L['age_frames'],
                         speed=L['speed']))
        pts += [NS(position=NS(x=x, y=y), half_width=hw, time=t, flags=fl) for (x, y, hw, t, fl) in L['points']]
    return {'lasers': lasers, 'laser_points': pts}


def bullets_of(d):
    import numpy as np
    b = d['bullets']
    return {'pos': np.asarray(b['pos'], dtype=np.float64).reshape(-1, 2), 'vel': np.asarray(b['vel'], dtype=np.float64).reshape(-1, 2),
            'axes': np.asarray(b['axes'], dtype=np.float64).reshape(-1, 2), 'angle': np.asarray(b['angle'], dtype=np.float64)}


# ------------------------------------------------------------------ v1.3 candidate correspondences (pure)
def _polyline(L):
    return [(x, y, t) for (x, y, hw, t, fl) in L['points']]


def pos_at_time(prev_pts, tau, tol=1e-3):
    """Position on the previous polyline whose curve parameter equals tau (linear in time along a segment); None when
    tau lies outside every segment's time range (beyond tol)."""
    for (x0, y0, t0), (x1, y1, t1) in zip(prev_pts[:-1], prev_pts[1:]):
        lo, hi = min(t0, t1), max(t0, t1)
        if lo - tol <= tau <= hi + tol:
            if hi - lo < 1e-9:
                return (x0, y0)
            f = min(max((tau - t0) / (t1 - t0), 0.0), 1.0)
            return (x0 + f * (x1 - x0), y0 + f * (y1 - y0))
    return None


def nearest_on_polyline(prev_pts, x, y):
    best, bp = None, None
    for (x0, y0, _), (x1, y1, _) in zip(prev_pts[:-1], prev_pts[1:]):
        sx, sy = x1 - x0, y1 - y0
        L2 = sx * sx + sy * sy
        s = 0.0 if L2 <= 0 else min(max(((x - x0) * sx + (y - y0) * sy) / L2, 0.0), 1.0)
        qx, qy = x0 + s * sx, y0 + s * sy
        d2 = (x - qx) ** 2 + (y - qy) ** 2
        if best is None or d2 < best:
            best, bp = d2, (qx, qy)
    return bp, (math.sqrt(best) if best is not None else None)


VARIANTS = ('time', 'nearest', 'time_consistent')
VMAX = 8.0          # px per frame: larger point velocities are treated as inconsistent (static fallback)
NEAR_MAX = 12.0     # px: nearest-point matches farther than this are inconsistent (static fallback)


def moving_segments_v13(cur, prev, variant, laser_radius='collision'):
    """Collision-active segments of `cur` (dump) as static 5-tuples or moving 9-tuples (endpoint velocities per frame),
    with correspondence by `variant`:
      time            -- the same curve parameter (point .time) on the previous polyline of the same spawn_id
      nearest         -- the nearest point of the previous polyline of the same spawn_id (normal motion only),
                         static if farther than NEAR_MAX
      time_consistent -- time, but static unless both endpoint velocities are <= VMAX and agree within VMAX / 2
    Unmatched segments (new laser, parameter outside the previous range, no previous snapshot) stay static."""
    from native_rl import obs_tskill3 as T
    static = T.laser_segments(arrays_of(cur), laser_radius=laser_radius)
    if prev is None:
        return static
    pmap = {}
    for L in prev['lasers']:
        pmap.setdefault(L['spawn_id'], []).append(_polyline(L))
    out, n = [], 0
    for L in cur['lasers']:
        if not L['collision_active']:
            continue
        P = L['points']
        for (a, b) in zip(P[:-1], P[1:]):
            seg = static[n]
            n += 1
            prevs = pmap.get(L['spawn_id'])
            if not prevs:
                out.append(seg)
                continue
            va = vb = None
            if variant in ('time', 'time_consistent'):
                for pl in prevs:
                    pa, pb = pos_at_time(pl, a[3]), pos_at_time(pl, b[3])
                    if pa is not None and pb is not None:
                        va, vb = (a[0] - pa[0], a[1] - pa[1]), (b[0] - pb[0], b[1] - pb[1])
                        break
                if va is not None and variant == 'time_consistent':
                    ma, mb = math.hypot(*va), math.hypot(*vb)
                    if ma > VMAX or mb > VMAX or math.hypot(va[0] - vb[0], va[1] - vb[1]) > VMAX / 2:
                        va = vb = None
            elif variant == 'nearest':
                best = None
                for pl in prevs:
                    (qa, da), (qb, db) = nearest_on_polyline(pl, a[0], a[1]), nearest_on_polyline(pl, b[0], b[1])
                    if qa is None or qb is None:
                        continue
                    if best is None or da + db < best[0]:
                        best = (da + db, qa, qb, da, db)
                if best is not None and best[3] <= NEAR_MAX and best[4] <= NEAR_MAX:
                    va, vb = (a[0] - best[1][0], a[1] - best[1][1]), (b[0] - best[2][0], b[1] - best[2][1])
            else:
                raise ValueError(variant)
            if va is None or (va == (0.0, 0.0) and vb == (0.0, 0.0)):
                out.append(seg)
            else:
                out.append(tuple(seg) + (va[0], va[1], vb[0], vb[1]))
    if n != len(static):
        raise AssertionError('segment bookkeeping mismatch')
    return out


# ---- physical correspondence (found on the development dumps, see dev/explore.json): the exported point .time is
# relative to the laser's age; a point of relative time tau now sits where the previous decision's polyline had
# relative time tau - speed * (age_now - age_prev). Under it ~95 % of collision-active points are fixed in space:
# the hazard window slides along a fixed path (leading end at tau = -timespan advances into new territory, trailing
# end at tau = 0 expires), and a minority of lasers really move.
CANDIDATES = ('phys_fd', 'snake', 'snake_move', 'snake_quad')
QUAD_SPAN, EXT_PIECES = 6.0, 4


def phys_velocity(L, P, tau):
    """Velocity (px / frame) of the physical point with relative time tau of laser L, from the previous polyline P of
    the same spawn_id; None if tau - shift is outside P's time range."""
    d = (L['age_frames'] - P['age_frames']) * L['speed']
    if d <= 0:
        return None
    q = pos_at_time(_polyline(P), tau - d)
    return None if q is None else q


def segments_v13(cur, prev, variant, T=60, laser_radius='collision'):
    """Time-indexed hazard segments for frames 1..T: arrays ax, ay, bx, by (S, T), r (S,), present (S, T).
      phys_fd    -- every segment of the current polyline, endpoints moved linearly by their physical velocity
                    (correspondence above; unmatched / |v| > VMAX -> static); always present (v1.1 window)
      snake      -- static path, sliding window: segment present at frame t while its newer end tau_hi satisfies
                    t <= -tau_lo (the segment has not fully expired); plus an extension at the leading end
                    (tau = -timespan) along the last segment's direction, d px per unit tau, covering
                    [E + d max(0, t - timespan), E + d t] at frame t
      snake_move -- snake, with each existing segment also moved by its physical velocity (as phys_fd)."""
    import numpy as np
    from native_rl import obs_tskill3 as T3
    t = np.arange(1, T + 1, dtype=np.float64)
    pmap = {}
    if prev is not None:
        for P in prev['lasers']:
            pmap.setdefault(P['spawn_id'], P)
    AX, AY, BX, BY, R, PR = [], [], [], [], [], []

    def add(ax, ay, bx, by, r, pres):
        AX.append(ax); AY.append(ay); BX.append(bx); BY.append(by); R.append(r); PR.append(pres)
    ones = np.ones(T, dtype=bool)
    for L in cur['lasers']:
        if not L['collision_active']:
            continue
        pts = L['points']
        P = pmap.get(L['spawn_id'])
        vel = []
        for (x, y, hw, tau, fl) in pts:
            v = None
            if P is not None and variant in ('phys_fd', 'snake_move'):
                q = phys_velocity(L, P, tau)
                if q is not None:
                    vx, vy = x - q[0], y - q[1]
                    v = (vx, vy) if math.hypot(vx, vy) <= VMAX else None
            vel.append(v or (0.0, 0.0))
        for k, ((x0, y0, h0, t0, _), (x1, y1, h1, t1, _)) in enumerate(zip(pts[:-1], pts[1:])):
            r = T3.collision_radius(max(h0, h1), laser_radius)
            (v0x, v0y), (v1x, v1y) = vel[k], vel[k + 1]
            pres = ones if variant == 'phys_fd' else (t <= -min(t0, t1))
            if variant == 'snake_quad':
                v0x = v0y = v1x = v1y = 0.0
            add(x0 + v0x * t, y0 + v0y * t, x1 + v1x * t, y1 + v1y * t, r, pres)
        if variant == 'snake_quad' and len(pts) >= 3:
            # leading end extended along a quadratic in tau fitted to the leading QUAD_SPAN units of the polyline
            order = sorted(range(len(pts)), key=lambda i: pts[i][3])
            e_tau = pts[order[0]][3]
            use = [i for i in order if pts[i][3] <= e_tau + QUAD_SPAN]
            taus = np.asarray([pts[i][3] for i in use])
            if len(use) >= 3 and np.ptp(taus) > 1e-6:
                cx = np.polyfit(taus - e_tau, [pts[i][0] for i in use], 2)
                cy = np.polyfit(taus - e_tau, [pts[i][1] for i in use], 2)
                r = T3.collision_radius(pts[order[0]][2], laser_radius)
                span = L['timespan']
                # piecewise: the extension at frame t covers tau in [-t, -max(0, t - span)] relative to e_tau,
                # sampled as EXT_PIECES straight pieces per frame (fixed count; endpoints on the quadratic)
                for q in range(EXT_PIECES):
                    u0 = -(np.maximum(0.0, t - span) + (t - np.maximum(0.0, t - span)) * q / EXT_PIECES)
                    u1 = -(np.maximum(0.0, t - span) + (t - np.maximum(0.0, t - span)) * (q + 1) / EXT_PIECES)
                    add(np.polyval(cx, u0), np.polyval(cy, u0), np.polyval(cx, u1), np.polyval(cy, u1), r, ones)
        if variant in ('snake', 'snake_move') and len(pts) >= 2:
            i_lead = min(range(len(pts)), key=lambda i: pts[i][3])
            j = i_lead + 1 if i_lead + 1 < len(pts) else i_lead - 1
            (ex, ey, eh, et, _), (nx, ny, nh, nt, _) = pts[i_lead], pts[j]
            if abs(et - nt) > 1e-9:
                dx, dy = (ex - nx) / abs(et - nt), (ey - ny) / abs(et - nt)
                span = L['timespan']
                s0 = np.maximum(0.0, t - span)
                r = T3.collision_radius(eh, laser_radius)
                vx, vy = vel[i_lead]
                add(ex + dx * s0 + vx * t, ey + dy * s0 + vy * t, ex + dx * t + vx * t, ey + dy * t + vy * t, r, ones)
    if not AX:
        return None
    return {'ax': np.stack(AX), 'ay': np.stack(AY), 'bx': np.stack(BX), 'by': np.stack(BY),
            'r': np.asarray(R, dtype=np.float64), 'present': np.stack(PR)}


def hazard_hit_mask(paths, H):
    """(A, T) bool: path point at frame t within r of a present segment (time-indexed endpoints)."""
    import numpy as np
    if H is None:
        return np.zeros(paths.shape[:2], dtype=bool)
    px, py = paths[..., 0][:, :, None], paths[..., 1][:, :, None]          # (A, T, 1)
    ax, ay = H['ax'].T[None], H['ay'].T[None]                               # (1, T, S)
    sx, sy = H['bx'].T[None] - ax, H['by'].T[None] - ay
    L2 = sx * sx + sy * sy
    qx, qy = px - ax, py - ay
    with np.errstate(divide='ignore', invalid='ignore'):
        s = np.where(L2 > 0, np.clip((qx * sx + qy * sy) / np.where(L2 > 0, L2, 1.0), 0.0, 1.0), 0.0)
    dx, dy = qx - s * sx, qy - s * sy
    inside = (dx * dx + dy * dy) <= (H['r'] ** 2)[None, None, :]
    inside &= H['present'].T[None]
    return inside.any(axis=2)


def first_hits_v13(cur, prev, variant):
    import numpy as np
    from native_rl import obs_tskill3 as T3
    paths = T3.player_paths(cur['px'], cur['py'])
    hit = hazard_hit_mask(paths, segments_v13(cur, prev, variant))
    fb = T3.first_hit_frames(paths, bullets_of(cur), lasers=None)          # bullets only (frames, 0 = none)
    T = paths.shape[1]
    for a_ in range(paths.shape[0]):
        if fb[a_] > 0:
            hit[a_, fb[a_] - 1:] |= False
            hit[a_, fb[a_] - 1] = True
    first = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, 0)
    return [int(x) for x in first]


def first_hits(cur, prev, mode):
    """18 first-hit frames (0 = none) from a dump: mode 'v11' (static), 'v12' (index FD, M77) or a v1.3 variant."""
    from native_rl import obs_tskill3 as T
    b = bullets_of(cur)
    paths = T.player_paths(cur['px'], cur['py'])
    if mode == 'v11':
        segs = T.laser_segments(arrays_of(cur), laser_radius='collision')
    elif mode in CANDIDATES:
        return first_hits_v13(cur, prev, mode)
    elif mode == 'v12':
        segs = T.moving_laser_segments(arrays_of(cur), None if prev is None else arrays_of(prev), laser_radius='collision')
    else:
        segs = moving_segments_v13(cur, prev, mode)
    return [int(x) for x in T.first_hit_frames(paths, b, lasers=segs)]


# ------------------------------------------------------------------ dev: dump child (replay of a committed M77 rollout)
def cmd_dump_child(a):
    from native_rl.env import EnvConfig, TaiseiEnv, REWARD_PRESETS
    from m58_oracle_relabel import read_gz
    seed = int(a.seed)
    if seed not in DEV_SEEDS:
        sys.exit('development dumps use M77 committed CP1 states only')
    steps = read_gz(M77_DIR / 'cp1' / 'rollouts' / f's3_{seed}.steps.jsonl.gz')
    sel = json.loads((M77_DIR / 'cp1' / 'selection.json').read_text())
    ks = sorted(k for s, k in sel['states'] if s == seed)
    if not ks:                                       # no selected state on this seed: nothing to replay
        print(json.dumps({'seed': seed, 'states': 0, 'replayed': 0}))
        sys.stdout.flush()
        os._exit(0)
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=3, difficulty=1, practice=False,
                    max_frames=m77.S3_CAP, **REWARD_PRESETS['v2.1'])
    import numpy as np
    from native_rl import obs_tskill3 as T3
    want, out, prev2, prev1 = set(ks), {}, None, None
    pend = {}                                       # k -> (paths, hit mask (A, T)) for the future-laser oracle
    last = ks[-1] + (T3.TTI_HORIZON if a.oracle else 0)
    with TaiseiEnv(cfg) as env:
        obs, _ = env.reset(seed=seed)
        for k in range(min(last, len(steps) - 1) + 1):
            snap = env.prev
            if a.oracle and pend:                     # future-laser oracle: the rollout's actual laser geometry
                segs = T3.laser_segments(snap[1], laser_radius='collision')
                sids = [int(las.spawn_id) for las in snap[1]['lasers'] if las.collision_active
                        for _ in range(max(int(las.point_count) - 1, 0))]
                for k0 in list(pend):
                    h = k - k0
                    paths, hit, hit_old, old_ids = pend[k0]
                    if segs:
                        pts = paths[:, h - 1, :]
                        for sid, (ax_, ay_, bx_, by_, r) in zip(sids, segs):
                            sx, sy = bx_ - ax_, by_ - ay_
                            L2 = sx * sx + sy * sy
                            qx, qy = pts[:, 0] - ax_, pts[:, 1] - ay_
                            sc = np.clip((qx * sx + qy * sy) / L2, 0.0, 1.0) if L2 > 0 else np.zeros_like(qx)
                            dx, dy = qx - sc * sx, qy - sc * sy
                            inside = (dx * dx + dy * dy) <= r * r
                            hit[:, h - 1] |= inside
                            if sid in old_ids:
                                hit_old[:, h - 1] |= inside
                    if h >= T3.TTI_HORIZON:
                        out[k0]['oracle_laser_hit'] = hit.tolist()
                        out[k0]['oracle_laser_hit_existing'] = hit_old.tolist()
                        del pend[k0]
            if k > ks[-1] and not pend:
                break
            cur = dump_snapshot(snap) if (k in want or (k + 1) in want or (k + 2) in want) else None
            if k in want:
                out[k] = {'cur': cur, 'prev': prev1, 'prev2': prev2}
                if a.oracle:
                    pend[k] = (T3.player_paths(cur['px'], cur['py']),
                               np.zeros((len(T3.DIRECTIONS) * 2, T3.TTI_HORIZON), dtype=bool),
                               np.zeros((len(T3.DIRECTIONS) * 2, T3.TTI_HORIZON), dtype=bool),
                               {L['spawn_id'] for L in cur['lasers']})
            prev2, prev1 = prev1, cur
            r = steps[k]
            obs, _, term, trunc, info = env.step((r['move'], r['skill']))
            if int(info['digest']) != r['digest_after']:
                raise RuntimeError(f'replay digest mismatch at decision {k}')
            if term or trunc:
                break
    for k0, (paths, hit, hit_old, _) in pend.items():   # episode ended inside the horizon: partial oracle
        out[k0]['oracle_laser_hit'] = hit.tolist()
        out[k0]['oracle_laser_hit_existing'] = hit_old.tolist()
    with gzip.open(a.out, 'wb') as f:
        pickle.dump({'seed': seed, 'ks': ks, 'states': out}, f, protocol=4)
    print(json.dumps({'seed': seed, 'states': len(out), 'replayed': k + 1}))
    sys.stdout.flush()
    os._exit(0)


def cmd_dev_dump(a):
    import m72_s1_pickup_ppo as m72
    import m58_oracle_relabel as m58
    d = pathlib.Path(a.dump_dir)
    d.mkdir(parents=True, exist_ok=True)
    res = {}

    def job(s):
        q = d / f's3_{s}.dump.pkl.gz'
        if q.exists():
            return
        rc, wall = m58._run(ME + ['dump-child', '--library', a.library, '--resource-path', a.resource_path,
                                  '--seed', str(s), '--out', str(q), '--oracle'], str(d / f's3_{s}.log'), env=m58._env(None),
                            timeout=3600)
        res[s] = rc
    sel = json.loads((M77_DIR / 'cp1' / 'selection.json').read_text())
    m72.Pool(a.nproc).run([lambda s=s: job(s) for s in DEV_SEEDS if any(ss == s for ss, _ in sel['states'])])
    replayed = 0
    for s in DEV_SEEDS:
        lg = d / f's3_{s}.log'
        j = [l for l in lg.read_text().splitlines() if l.startswith('{')] if lg.exists() else []
        replayed += json.loads(j[-1])['replayed'] if j else 0
    _w(pathlib.Path(a.out_dir) / 'dev' / 'dump_budget.json', {'replayed_decisions': replayed, 'rc': res,
                                                              'note': 're-simulation of M77 committed rollouts '
                                                                      '(digest-checked); no new seed / fork / label'})
    print(json.dumps({'replayed': replayed}))
    return 0


def _w(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + '\n')


def load_dev(dump_dir):
    from m58_oracle_relabel import read_gz
    rows = []
    for s in DEV_SEEDS:
        q = pathlib.Path(dump_dir) / f's3_{s}.dump.pkl.gz'
        lab = M77_DIR / 'cp1' / 'labels' / f's3_{s}.labels.jsonl.gz'
        if not lab.exists():
            continue
        with gzip.open(q, 'rb') as f:
            dd = pickle.load(f)
        for r in read_gz(lab):
            st = dd['states'][r['k']]
            rows.append({'seed': s, 'k': r['k'], 'true': r['true'], 'f11': r['f11'], 'f12': r['f12'], **st})
    return rows


def evaluate(rows, modes):
    res = {}
    tr = [x for r in rows for x in r['true']]
    for m in modes:
        f = [x for r in rows for x in first_hits(r['cur'], r['prev'], m)]
        c = m77.confusion(f, tr)
        e = [abs(pf - tf) for pf, tf in zip(f, tr) if tf is not None and pf > 0]
        c['misses_plus_false_alarms'] = c['misses'] + c['false_alarms']
        c['mean_abs_frame_error_on_true_hits'] = (sum(e) / len(e)) if e else None
        res[m] = c
    return res


FINAL_CANDIDATES = ('phys_fd', 'snake', 'snake_move')
EXPLORED = VARIANTS + ('snake_quad',)


def select_variant(res, cands=FINAL_CANDIDATES):
    """Prereg rule (fixed before any CP1 data): among the <= 3 final candidates with false alarms <= 1.0 x v1.1 on the
    development states, the one with the fewest misses + false alarms (ties: candidate order); None if none
    qualifies."""
    ok = [v for v in cands if res[v]['false_alarms'] <= res['v11']['false_alarms']]
    if not ok:
        return None
    return min(ok, key=lambda v: (res[v]['misses_plus_false_alarms'], cands.index(v)))


def oracle_bound(rows, key='oracle_laser_hit'):
    """Report-only upper bound: v1.1 bullets + the rollout's ACTUAL future laser geometry (re-simulated committed
    rollout, frames k+1..k+60; the rollout's moves, not the held action, drive the game)."""
    import numpy as np
    from native_rl import obs_tskill3 as T
    tr, f = [], []
    for r in rows:
        if key not in r:
            return None
        paths = T.player_paths(r['cur']['px'], r['cur']['py'])
        fb = T.first_hit_frames(paths, bullets_of(r['cur']), lasers=None)
        hit = np.asarray(r[key])
        for a_ in range(18):
            hl = int(hit[a_].argmax() + 1) if hit[a_].any() else 0
            c = [x for x in (hl, int(fb[a_])) if x > 0]
            f.append(min(c) if c else 0)
        tr += r['true']
    return m77.confusion(f, tr)


def cmd_dev_eval(a):
    rows = load_dev(a.dump_dir)
    check = {'v11': all(first_hits(r['cur'], r['prev'], 'v11') == r['f11'] for r in rows),
             'v12': all(first_hits(r['cur'], r['prev'], 'v12') == r['f12'] for r in rows)}
    res = evaluate(rows, ('v11', 'v12') + EXPLORED + ('phys_fd', 'snake', 'snake_move'))
    out = {'states': len(rows), 'pairs': 18 * len(rows), 'recomputed_equals_m77_committed': check, 'results': res,
           'explored_first': list(EXPLORED), 'final_candidates': list(FINAL_CANDIDATES),
           'selected': select_variant(res), 'rule': select_variant.__doc__, 'VMAX': VMAX, 'NEAR_MAX': NEAR_MAX,
           'QUAD_SPAN': QUAD_SPAN, 'EXT_PIECES': EXT_PIECES,
           'oracle_bound_all_lasers': oracle_bound(rows), 'oracle_bound_existing_lasers': oracle_bound(rows, 'oracle_laser_hit_existing')}
    _w(pathlib.Path(a.out_dir) / 'dev' / 'dev_eval.json', out)
    print(json.dumps(out, indent=1))
    return 0


# ------------------------------------------------------------------ v1.3 synthetic checks (pure)
def sliding_spec(x_trail=100.0, n=21, dx=2.0, y=300.0, hw=9.0, player=(200.0, 300.0), timespan=20.0):
    """Straight laser along +x: trailing point (tau 0) at x_trail, leading point (tau -timespan) at x_trail + dx * 20,
    one point per unit tau (dx px apart) -> under v1.3 the leading end advances dx px / frame."""
    pts = [NS(position=NS(x=x_trail + dx * i, y=y), half_width=hw, time=-float(i), flags=0) for i in range(n)]
    las = NS(collision_active=1, spawn_id=1, first_point=0, point_count=n, timespan=timespan, age_frames=50, speed=1.0)
    st = NS(player=NS(position=NS(x=player[0], y=player[1]), velocity=NS(x=0.0, y=0.0)))
    return st, {'projectiles': [], 'lasers': [las], 'laser_points': pts, 'items': []}


def synthetic_v13():
    """(a) advancing straight laser, player 60 px ahead of the leading end on its line: v1.3 first frame
    ceil((60 - r) / 2) with r = max(9 - 4, 2) = 5 -> 28; v1.1 none. (b) player on the trailing segment (tau 0..-1,
    x 100..102): present for t <= 1 -> v1.3 first frame 1 = v1.1. (c) player behind the trailing end at x 96 (4 px
    from it, inside the radius): v1.1 frame 1; v1.3 frame 1 (t = 1 <= 1). Rotating lasers are path motion: v1.3 has
    no path-motion term (the brief's rotating / sliding-window-static expectations assumed index-free static hazards;
    measured lasers slide, see the README)."""
    from native_rl import obs_tskill3 as T
    res = {}
    cases = {'advancing': (sliding_spec(player=(200.0, 300.0)), 28, 0),
             'on_trailing_segment': (sliding_spec(player=(101.0, 300.0)), 1, 1),
             'behind_trailing_end': (sliding_spec(player=(96.0, 300.0)), 1, 1)}
    for name, (snap, exp13, exp11) in cases.items():
        st, arr = snap
        paths = T.player_paths(st.player.position.x, st.player.position.y)
        b = T.bullet_arrays([], 'fd_nomove')
        f13 = int(T.first_hit_frames_v13(paths, b, T.sliding_laser_hazard(arr))[0])
        f11 = int(T.first_hit_frames(paths, b, lasers=T.laser_segments(arr, 'collision'))[0])
        blk = T.tskill3_block(snap, schema=T.SCHEMA_V13)
        res[name] = {'v13_first': f13, 'v11_first': f11, 'expected_v13': exp13, 'expected_v11': exp11,
                     'block_matches': bool(blk[6] == T.encode_tti([f13])[0])}
    res['pass'] = all(r['v13_first'] == r['expected_v13'] and r['v11_first'] == r['expected_v11'] and r['block_matches']
                      for r in res.values())
    return res


def fixture_v12_check(path):
    from native_rl import obs_tskill3 as T
    f = json.loads(pathlib.Path(path).read_text())
    src = json.loads((ROOT / f['source_fixture']).read_text())
    n = sum(m77.block_repr(T.tskill3_block(m77.snapshot_from_spec(sp), schema=T.SCHEMA_V12,
                                           prev_snapshot=m77.snapshot_from_spec(src['specs'][i - 1]))) == b
            for i, (sp, b) in enumerate(zip(src['specs'], f['v12_with_prev'])))
    return {'n': f['n'], 'generated_with_obs_tskill3_sha256': f['obs_tskill3_sha256'], 'v12_identical': n,
            'pass': n == f['n']}


def dev_core_equal(dump_dir):
    """The core module's v1.3 (obs_tskill3.sliding_laser_hazard) equals the development 'snake' candidate on every
    development state (18 first-hit frames each)."""
    from native_rl import obs_tskill3 as T
    rows = load_dev(dump_dir)
    eq = 0
    for r in rows:
        paths = T.player_paths(r['cur']['px'], r['cur']['py'])
        core = [int(x) for x in T.first_hit_frames_v13(paths, bullets_of(r['cur']), T.sliding_laser_hazard(arrays_of(r['cur'])))]
        eq += core == first_hits(r['cur'], r['prev'], 'snake')
    return {'states': len(rows), 'equal': eq, 'pass': eq == len(rows) == 400}


# ------------------------------------------------------------------ CP1 = M77 CP1 machinery on 114000-114019
def predictions79(snapshot, prev_snapshot):
    """M77's v1.1 / v1.2 predictions (unchanged; checked against tskill3_block) plus v1.3 (checked likewise)."""
    from native_rl import obs_tskill3 as T
    f11, f12, segs = _M77_PREDICTIONS(snapshot, prev_snapshot)
    st, arrays = snapshot
    paths = T.player_paths(st.player.position.x, st.player.position.y)
    b = T.bullet_arrays(arrays['projectiles'], velocity_mode='fd_nomove')
    f13 = [int(x) for x in T.first_hit_frames_v13(paths, b, T.sliding_laser_hazard(arrays, laser_radius='collision'))]
    if T.encode_tti(f13) != T.tskill3_block(snapshot, schema=T.SCHEMA_V13)[6:24]:
        raise AssertionError('v1.3 predictions differ from tskill3_block')
    return f11, f12, dict(segs, f13=f13)


_M77_PREDICTIONS = m77.predictions
_M77_SELECT = m77.select_states


def bind77():
    """Point M77's committed driver at M79's block, rng, mark, entry point and predictions (nothing else changes)."""
    m77.STATE_SEEDS = list(CP1_SEEDS)
    m77.STATE_BLOCK = (114000, 114999)
    m77.CHECK_SEED = CHECK_SEED
    m77.SELECT_SEED = SELECT_RNG
    m77.PREREG_MARK = PREREG_MARK
    m77.TASK_ID = TASK_ID
    m77.ME = list(ME)
    m77.OUT_DIR = OUT_DIR
    m77.predictions = predictions79
    m77.select_states = lambda rows, n=m77.N_STATES, seed=SELECT_RNG: _M77_SELECT(rows, n=n, seed=seed)
    m77.seed_scan = seed_scan79


def seed_scan79():
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    import m74_gate_teacher as m74
    vals, files = m72.evidence_seed_values(skip_prefix='m79_')
    evs = [json.loads(l) for l in LEDGER.read_text().splitlines()]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    blk = (114000, 114999)
    hits = [[f, v] for f, v in vals if blk[0] <= v <= blk[1]]
    lh = [[i, v] for i, v in led if blk[0] <= v <= blk[1]]
    used = m77.used_ranges() + [(112000, 112999), (113000, 113999)]
    uo = [u for u in used if m74.overlaps(u, blk)]
    return {'block': list(blk), 'evidence_overlaps': len(hits), 'first': hits[:5], 'files_scanned': files,
            'seed_integers_scanned': len(vals), 'ledger_seed_key_hits': lh[:5], 'used_or_forbidden_overlaps': uo,
            'in_lane_b': 110000 <= blk[0] and blk[1] <= 119999, 'free': not hits and not lh and not uo}


def cp1_compute79(out):
    from m58_oracle_relabel import read_gz
    out = pathlib.Path(out)
    sel = json.loads((out / 'cp1' / 'selection.json').read_text())
    rows = []
    for s in CP1_SEEDS:
        ks = [k for ss, k in sel['states'] if ss == s]
        if not ks:
            continue
        q = out / 'cp1' / 'labels' / f's3_{s}.labels.jsonl.gz'
        if not q.exists():
            return None, {'pass': False, 'reason': f'incomplete (labels of {s} missing)'}
        got = read_gz(q)
        if [r['k'] for r in got] != ks:
            return None, {'pass': False, 'reason': f'labels of {s} do not match the selection'}
        rows += got
    if len(rows) != m77.N_STATES:
        return None, {'pass': False, 'reason': 'incomplete'}
    tr = [x for r in rows for x in r['true']]
    f11 = [x for r in rows for x in r['f11']]
    f12 = [x for r in rows for x in r['f12']]
    f13 = [x for r in rows for x in r['f13']]
    c11, c12, c13 = m77.confusion(f11, tr), m77.confusion(f12, tr), m77.confusion(f13, tr)
    g = m77.cp1_pass(c11, c13)                 # brief: v1.3 misses <= 0.5 x v1.1; false alarms <= 1.10 x v1.1
    g['v13'] = g.pop('v12')
    err = {}
    for name, f in (('v11', f11), ('v12', f12), ('v13', f13)):
        e = [abs(pf - tf) for pf, tf in zip(f, tr) if tf is not None and pf > 0]
        err[name] = {'n': len(e), 'mean_abs_frame_error': (sum(e) / len(e)) if e else None}
    g['report'] = {'true_hits': sum(1 for x in tr if x is not None), 'pairs': len(tr), 'v12_report_only': c12,
                   'first_hit_frame_error_on_true_hits': err}
    return rows, g


def cmd_cp1(a):
    if not m77.preregistered():
        sys.exit('CP1 needs the M79 preregistration')
    m77.cmd_cp1(a)                              # rollouts, selection (rng 7900), labels (v1.1 / v1.2 / v1.3, forks)
    out = pathlib.Path(a.out_dir)
    sp = out / 'cp1' / 'selection.json'
    sel = json.loads(sp.read_text())
    sel['rng'] = f'numpy default_rng({SELECT_RNG})'
    sel['rule'] = _M77_SELECT.__doc__.replace('7700', str(SELECT_RNG))   # the rebinding lambda has no docstring
    _w(sp, sel)
    rows, g = cp1_compute79(out)
    res = json.loads((out / 'cp1' / 'cp1.json').read_text())
    res['m77_driver_cp1_v12_vs_v11_report_only'] = res.pop('cp1')
    res.update(task=TASK_ID, checkpoint='CP1', preregistration=PREREGISTRATION, cp1=g)
    _w(out / 'cp1' / 'cp1.json', res)
    print(json.dumps({'cp1': g, 'decisions_cp1': res.get('decisions_cp1')}, indent=1, default=float))
    return 0


def cmd_checks(a):
    """Pre-prereg checks: v1 / v1.1 (M77 fixture) and v1.2 (fixture generated with the pre-change module) bit-identical,
    v1.3 synthetic cases, core v1.3 == development candidate on 400 / 400 states, seed scan of 114000-114999, then
    M77's pipeline check (rollout, 2 labelled states, fresh-process fidelity) on CHECK_SEED 114500."""
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'fixture_v1_v11': m77.fixture_check(), 'fixture_v12': fixture_v12_check(out / 'fixture_v12.json'),
           'synthetic_v13': synthetic_v13(), 'dev_core_equal': dev_core_equal(a.dump_dir), 'seed_scan': seed_scan79(),
           'obs_tskill3_sha256': sha256(ROOT / 'my_test' / 'native_rl' / 'obs_tskill3.py')}
    res['static_ok'] = bool(all(res[k]['pass'] for k in ('fixture_v1_v11', 'fixture_v12', 'synthetic_v13', 'dev_core_equal'))
                            and res['seed_scan']['free'] and res['seed_scan']['in_lane_b'])
    _w(out / 'v13_checks.json', res)
    if not res['static_ok']:
        print(json.dumps(res, indent=1, default=str)[:4000])
        return 1
    return m77.cmd_checks(a)                   # M77 static checks + pipeline on 114500 (writes checks/checks.json)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('dump-child')
    for k in ('library', 'resource-path', 'out'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--oracle', action='store_true')
    s.add_argument('--seed', type=int, required=True)
    s = sub.add_parser('dev-dump')
    for k in ('library', 'resource-path', 'dump-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('dev-eval')
    s.add_argument('--dump-dir', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    for name in ('checks', 'cp1'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--nothreads-shim', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--dump-dir', default=str(OUT_DIR / 'dev' / 'dumps'))
        s.add_argument('--nproc', type=int, default=2)
    if argv and argv[0] in ('rollout', 'label', 'fresh'):
        bind77()
        return m77.main(argv)
    a = ap.parse_args(argv)
    if a.mode in ('checks', 'cp1'):
        bind77()
    return {'dump-child': cmd_dump_child, 'dev-dump': cmd_dev_dump, 'dev-eval': cmd_dev_eval, 'checks': cmd_checks,
            'cp1': cmd_cp1}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
