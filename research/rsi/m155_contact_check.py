#!/usr/bin/env python3
"""M155 step 0 (a) + (b) (lane A; brief claude/taisei-rsi-worker-brief-20261216-g.md 1): is the contact model right, and what do the forks see?

MEASUREMENT ONLY: no agent plays here and nothing in this file is used by an arm. Each committed M150 DB episode is re-simulated open loop (executed
movement actions + Bomb steps) in a fresh process; the replay must end in the committed digest. Every decision's native snapshot before and after the
step is compared with the engine's own contact rules.

(a) GROUND TRUTH PER STEP (Taisei 5668c41b; frame order in src/stage.c stage_comain: input -> boss -> enemies -> projectiles -> lasers -> other tasks)
  player      p1 = exported position after the step, p0 = p1 - exported velocity (src/player.c player_move: velocity = displacement of this frame).
  projectile  every PROJ_ENEMY of the snapshot before without PFLAG_NOCOLLISION. Its position when it was tested = position + velocity of the snapshot
              before (move_update adds the exported velocity; PFLAG_NOMOVE: unchanged). Segment (p0 - previous_position before) -> (p1 - tested position).
              Ellipse angle: the exported one after the step; if gone, the direction of its displacement (PFLAG_MANUALANGLE: the exported angle before).
              CORRECTED ONCE (attempt 1 failed on S6E): attempt 1 took the tested position of a surviving projectile from previous_position after the
              step (src/projectile.c sets prevpos = pos right after the test). Stage scripts that run later in the same frame may overwrite both
              (stages/stage6/spells/toe.c:192 wrap_around + "don't lerp"; ricci.c:222, 252), so that field is not where the game tested.
              END = tested position inside the ellipse (what the old forks test); SWEPT = the segment touches it (what the game tests).
  body        enemy: |position + velocity - p1| < hurt_radius if harmful; boss: < 16 while a non-Move attack is active.
  laser       src/lasers/laser.c laser_collision on the segments exported after the step (the collision geometry of this frame), active before the step.
  vulnerable  not exported.invulnerable before the step and no Bomb active after it.
  GATE (brief): SWEPT + body + laser explain >= 90 % of all hits AND SWEPT contacts of a vulnerable player without a hit <= 1 per 10 real projectile hits.
  Killer of a hit = the first explanation in the engine's order: body, projectile (END before SWEPT-only when both occur), laser; else unknown.
(b) FORKS (tti_fork_comb = old, tti_fork_swept SWEPT, SWEPT+BODY), from the snapshots seen up to decision j = k - d + 1 (hit in step k; d = 1, 5, 15):
  held        the executed action of decision j, held: first predicted hit <= d + 2;   path: the positions the player really took: predicted hit <= d.
  new alarms  alive decisions at which the arm predicts a hit within 30 frames for the policy's own action and the old fork does not, per 1,000.
Modes: run (orchestrator), diag (one episode, child), compute.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import os
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import tti_fork2 as f2  # noqa: E402
import tti_fork_comb as fc  # noqa: E402
import tti_fork_swept as fs  # noqa: E402
import tti_fork_tele as ft  # noqa: E402
from native_rl import obs_tskill3 as t3  # noqa: E402

NOMOVE, NOCOLLISION, MANUALANGLE = 1 << 8, 1 << 12, 1 << 14                    # src/projectile.h:73-79
SEG_END, SEG_START = 2, 1                                                      # sim/taisei_sim.h:190
D_SET, TOL, ALARM_H = (1, 5, 15), 2, 30
GATE_EXPLAINED, GATE_FALSE = 0.90, 0.10
SEEDS = {'s3l': (180200, 180201), 's4l': (175200, 175201), 's5n': (185100, 185101), 's6e': (185200, 185201)}


# ------------------------------------------------------------------ the engine's rules on two snapshots (tested)
def capsule_dist(p, a, b, ra, rb):
    """src/util/geometry.c ucapsule_dist_from_point (requires rb >= ra)."""
    if rb < ra:
        a, b, ra, rb = b, a, rb, ra
    px, py, bx, by = p[0] - a[0], p[1] - a[1], b[0] - a[0], b[1] - a[1]
    h = bx * bx + by * by
    if h == 0:
        return math.hypot(px, py) - rb
    qx, qy = abs((px * by - py * bx) / h), (px * bx + py * by) / h
    d = ra - rb
    if h - d * d <= 0:
        return min(math.hypot(px, py) - ra, math.hypot(px - bx, py - by) - rb)
    cx, cy = math.sqrt(h - d * d), d
    k, m, n = cx * qy - cy * qx, cx * qx + cy * qy, qx * qx + qy * qy
    if k < 0:
        return math.sqrt(h * n) - ra
    if k > cx:
        return math.sqrt(h * (n + 1 - 2 * qy)) - rb
    return m - ra


def segments_cross(a0, a1, b0, b1):
    """src/util/geometry.c lineseg_lineseg_intersection."""
    s1x, s1y, s2x, s2y = a1[0] - a0[0], a1[1] - a0[1], b1[0] - b0[0], b1[1] - b0[1]
    d = -s2x * s1y + s1x * s2y
    if d == 0:
        return False
    s = (-s1y * (a0[0] - b0[0]) + s1x * (a0[1] - b0[1])) / d
    t = (s2x * (a0[1] - b0[1]) - s2y * (a0[0] - b0[0])) / d
    return 0 <= s <= 1 and 0 <= t <= 1


def projectile_contacts(before, after):
    """[{id, kind END / SWEPT, gone, metric_before, metric_after, ...}] of one step + (n tested, largest displacement by a script after the test)."""
    sb, ab = before
    sa, aa = after
    p1 = np.array([sa.player.position.x, sa.player.position.y])
    p0 = p1 - np.array([sa.player.velocity.x, sa.player.velocity.y])
    post = {int(z.spawn_id): z for z in aa['projectiles']}
    rows, err = [], 0.0
    for z in ab['projectiles']:
        if z.category != t3.PROJECTILE_ENEMY or int(z.flags) & NOCOLLISION:
            continue
        still = bool(int(z.flags) & NOMOVE)
        ex, ey = (z.position.x, z.position.y) if still else (z.position.x + z.velocity.x, z.position.y + z.velocity.y)
        q = post.get(int(z.spawn_id))
        if q is not None:
            ang = q.angle
            err = max(err, math.hypot(q.previous_position.x - ex, q.previous_position.y - ey))     # > 0: a script moved it after the test
        else:
            ang = z.angle
            dx, dy = ex - z.previous_position.x, ey - z.previous_position.y
            if not int(z.flags) & MANUALANGLE and (dx or dy):
                ang = math.atan2(dy, dx)
        rows.append((int(z.spawn_id), z.previous_position.x, z.previous_position.y, ex, ey, ang, z.collision_size.x, z.collision_size.y, q is None,
                     int(z.flags), int(z.age_frames)))
    if not rows:
        return [], 0, err
    a = np.asarray([r[1:8] for r in rows], dtype=np.float64)
    ok = (a[:, 5:7] > 0).all(axis=1)
    axes = np.where(a[:, 5:7] > 0, a[:, 5:7], 1.0)
    u0, w0 = fs.to_ellipse(p0 - a[:, 0:2], axes, a[:, 4])
    u1, w1 = fs.to_ellipse(p1 - a[:, 2:4], axes, a[:, 4])
    m0, m1, sw = u0 * u0 + w0 * w0, u1 * u1 + w1 * w1, fs.segment_touches(u0, w0, u1, w1) & ok
    return [{'id': rows[i][0], 'kind': 'END' if m1[i] <= 0.25 else 'SWEPT', 'gone': rows[i][8], 'metric_before': round(float(m0[i]), 3),
             'metric_after': round(float(m1[i]), 3), 'flags': rows[i][9], 'age': rows[i][10],
             'step_px': round(math.hypot(a[i, 2] - a[i, 0], a[i, 3] - a[i, 1]), 2), 'axes': [round(float(v), 2) for v in a[i, 5:7]]}
            for i in np.nonzero(sw)[0]], len(rows), err


def body_contacts(before, after):
    sb, ab = before
    p = after[0].player.position
    out = [{'id': int(e.spawn_id), 'kind': 'enemy'} for e in ab['enemies'] if e.harmful and
           math.hypot(e.position.x + e.velocity.x - p.x, e.position.y + e.velocity.y - p.y) < e.hurt_radius]
    b = sb.boss
    on = any(x.active and int(x.phase_type) not in (fs.PHASE_NONE, fs.PHASE_MOVE) and (not x.invulnerable or int(x.phase_type) == fs.PHASE_SURVIVAL)
             for x in (b, after[0].boss))
    if b.active and on and math.hypot(b.position.x + b.velocity.x - p.x, b.position.y + b.velocity.y - p.y) < fs.BOSS_HURT_RADIUS:
        out.append({'id': 0, 'kind': 'boss'})
    return out


def laser_contacts(before, after):
    act = {int(z.spawn_id): (bool(z.collision_active), int(z.clear_flags)) for z in before[1]['lasers']}
    sa, aa = after
    p1 = (sa.player.position.x, sa.player.position.y)
    v = (sa.player.velocity.x, sa.player.velocity.y)
    p0, pts, out = (p1[0] - v[0], p1[1] - v[1]), aa['laser_points'], []
    for z in aa['lasers']:
        on, cleared = act.get(int(z.spawn_id), (bool(z.collision_active), 0))
        if not on or cleared & 2:
            continue
        seg = pts[z.first_point:z.first_point + z.point_count]
        for a, b in zip(seg[:-1], seg[1:]):
            if int(b.flags) & SEG_START or not int(b.flags) & SEG_END:
                continue
            qa, qb = (a.position.x, a.position.y), (b.position.x, b.position.y)
            if ((v[0] or v[1]) and segments_cross(p0, p1, qa, qb)) or \
                    capsule_dist(p1, qa, qb, max(a.half_width - 4, 2), max(b.half_width - 4, 2)) < 0:
                out.append({'id': int(z.spawn_id), 'kind': 'laser'})
                break
    return out


def killer(pc, bc, lc):
    if bc:
        return 'body'
    if pc:
        return 'projectile_end' if any(x['kind'] == 'END' for x in pc) else 'projectile_swept_only'
    return 'laser' if lc else 'unknown'


# ------------------------------------------------------------------ the three forks on any path (tested against the pinned fork)
def fork_masks(snapshot, history, bodies, paths):
    """{old, swept, body}: (A, T) bool contact masks on arbitrary player paths; on the held paths `old` is tti_fork_comb."""
    st, arrays = snapshot
    T, p0 = paths.shape[1], (st.player.position.x, st.player.position.y)
    rows, old = f2.projectile_rows(snapshot), np.zeros(paths.shape[:2], dtype=bool)
    if rows:
        a = np.asarray([r[5:8] for r in rows], dtype=np.float64)
        for mode in (fc.FORK2[0], 'v1'):
            old |= f2._bullet_hits(paths, f2.trajectories(rows, history, mode, f2.snapshot_frame(snapshot), T)[0], a[:, 0:2], a[:, 2])
    for (ax, ay, bx, by, hw) in t3.laser_segments(arrays, laser_radius='visual'):
        sx, sy = bx - ax, by - ay
        L2 = sx * sx + sy * sy
        qx, qy = paths[..., 0] - ax, paths[..., 1] - ay
        s = np.clip((qx * sx + qy * sy) / L2, 0.0, 1.0) if L2 > 0 else np.zeros_like(qx)
        old |= (qx - s * sx) ** 2 + (qy - s * sy) ** 2 <= hw * hw
    old |= ft.telegraph_hit_mask(paths, p0, ft.telegraph_segments(arrays), fc.TELE_R)
    sw = old | fs.swept_projectiles(snapshot, history, paths)
    return {'old': old, 'swept': sw, 'body': sw | fs.body_hits(paths, snapshot, bodies)[0]}


# ------------------------------------------------------------------ child
def read_gz(p):
    with gzip.open(p, 'rt') as f:
        return [json.loads(x) for x in f]


def cmd_diag(a):
    from native_rl.env import EnvConfig, REWARD_PRESETS, TaiseiEnv
    pre = pathlib.Path(a.episode_prefix)
    ep, trace = json.loads(pathlib.Path(f'{pre}.json').read_text()), read_gz(f'{pre}.trace.jsonl.gz')
    shield, bomb = read_gz(f'{pre}.shield.jsonl.gz'), json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
    bs, t0 = set(int(s) for s in bomb['bomb_steps']), time.time()
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=int(ep['stage']), difficulty=int(ep['difficulty']), practice=False,
                    max_frames=int(ep['cap']), **REWARD_PRESETS['v2.1'])
    hist, bodies, ring, hits, false = f2.ProjectileHistory(), fs.BodyHistory(), [], [], []
    n = {k: 0 for k in ('steps', 'alive', 'vulnerable', 'alarm_old', 'alarm_swept', 'alarm_body', 'new_swept', 'new_body', 'policy_tti_mismatch',
                        'swept_false', 'end_false', 'body_false', 'laser_false', 'nocollision_rows', 'enemy_rows', 'fast_rows')}
    err_max = 0.0
    with TaiseiEnv(cfg) as env:
        obs, info = env.reset(seed=int(ep['seed']))
        for i, row in enumerate(trace):
            before = env.prev
            hist.push(before)
            bodies.push(before)
            st, alive = before[0], bool(before[0].player.alive)
            ring.append((i, before, copy.deepcopy(hist), copy.deepcopy(bodies), (st.player.position.x, st.player.position.y), alive))
            del ring[:-max(D_SET)]
            if alive:
                move = int(shield[i][0])
                held = t3.player_paths(st.player.position.x, st.player.position.y)[[move]]
                mk = fork_masks(before, hist, bodies, held)
                f = {k: int(fs.first_of(v)[0]) for k, v in mk.items()}
                want = shield[i][3]
                n['policy_tti_mismatch'] += int((None if f['old'] in (0, 60) else f['old']) != want)
                al = {k: 0 < v <= ALARM_H for k, v in f.items()}
                n['alive'] += 1
                for k in al:
                    n[f'alarm_{k}'] += int(al[k])
                n['new_swept'] += int(al['swept'] and not al['old'])
                n['new_body'] += int(al['body'] and not al['old'])
            obs, _, term, trunc, info = env.step((int(row[0]), 1 if i in bs else 0))
            after = env.prev
            n['steps'] += 1
            hit = alive and not after[0].player.alive
            vul = alive and not st.player.invulnerable and not after[0].player.bomb_active
            if vul or hit:
                pc, _, err = projectile_contacts(before, after)
                bc, lc = body_contacts(before, after), laser_contacts(before, after)
                err_max = max(err_max, err if not hit else 0.0)
                n['vulnerable'] += 1
                if hit:
                    h = {'step': i, 'killer': killer(pc, bc, lc), 'projectiles': pc, 'bodies': bc, 'lasers': len(lc), 'stock': int(st.player.bombs),
                         'boss': int(st.boss.active), 'phase': int(st.boss.phase_index), 'forks': {}}
                    real = [r[4] for r in ring[1:]] + [(after[0].player.position.x, after[0].player.position.y)]
                    for d in D_SET:
                        if len(ring) < d or not ring[-d][5]:
                            continue
                        j, snap, hj, bj, pj, _ = ring[-d]
                        held = t3.player_paths(*pj)[[int(trace[j][0])]]
                        path = np.asarray(real[len(real) - d:], dtype=np.float64).reshape(1, d, 2)
                        mh, mp = fork_masks(snap, hj, bj, held), fork_masks(snap, hj, bj, path)
                        h['forks'][str(d)] = {k: [bool(0 < int(fs.first_of(mh[k])[0]) <= d + TOL), bool(mp[k].any())] for k in mh}
                    hits.append(h)
                else:
                    n['swept_false'] += int(bool(pc))
                    n['end_false'] += int(any(x['kind'] == 'END' for x in pc))
                    n['body_false'] += int(bool(bc))
                    n['laser_false'] += int(bool(lc))
                    if pc or bc:
                        false.append({'step': i, 'projectiles': pc[:3], 'bodies': bc[:3]})
            for z in before[1]['projectiles']:
                if z.category == t3.PROJECTILE_ENEMY:
                    n['enemy_rows'] += 1
                    n['nocollision_rows'] += int(bool(int(z.flags) & NOCOLLISION))
            if term or trunc:
                break
    committed = [int(q['step']) for q in bomb['life_losses']]
    res = {'episode': str(pre.relative_to(HERE)), 'seed': ep['seed'], 'cand': ep['cand'], 'decisions': n['steps'], 'counts': n, 'hits': hits, 'false': false[:200],
           'max_position_error_px': err_max, 'digest_equal': str(int(info['digest'])) == str(ep['report'].get('digest')),
           'hits_equal_committed': [h['step'] for h in hits] == committed, 'wall_s': round(time.time() - t0, 1)}
    res['pass'] = bool(res['digest_equal'] and res['hits_equal_committed'] and n['steps'] == len(trace))
    pathlib.Path(f'{a.out_prefix}.json').write_text(json.dumps(res, sort_keys=True) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'digest_equal', 'hits_equal_committed', 'counts', 'max_position_error_px', 'wall_s')}))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ compute (tested)
def summarize(per):
    """per = {row: [episode results]} -> tables + the gate."""
    out, every = {'rows': {}}, []
    for g, rs in per.items():
        hs = [h for r in rs for h in r['hits']]
        every += [(g, h) for h in hs]
        n = {k: sum(r['counts'][k] for r in rs) for k in rs[0]['counts']}
        kinds = {}
        for h in hs:
            kinds[h['killer']] = kinds.get(h['killer'], 0) + 1
        rec = {}
        for d in D_SET:
            q = [h['forks'][str(d)] for h in hs if str(d) in h['forks']]
            rec[str(d)] = {'hits': len(q), **{k: {'held': sum(x[k][0] for x in q), 'path': sum(x[k][1] for x in q)} for k in ('old', 'swept', 'body')}}
        out['rows'][g] = {'episodes': len(rs), 'hits': len(hs), 'killers': dict(sorted(kinds.items())), 'recall': rec, 'counts': n,
                          'alarms_per_1000_alive': {k: round(1000 * n[f'alarm_{k}'] / n['alive'], 2) for k in ('old', 'swept', 'body')},
                          'new_alarms_per_1000_alive': {k: round(1000 * n[f'new_{k}'] / n['alive'], 2) for k in ('swept', 'body')},
                          'replays_ok': all(r['pass'] for r in rs)}
    hs = [h for _, h in every]
    kinds = {}
    for h in hs:
        kinds[h['killer']] = kinds.get(h['killer'], 0) + 1
    proj = kinds.get('projectile_end', 0) + kinds.get('projectile_swept_only', 0)
    false = sum(r['counts']['swept_false'] for rs in per.values() for r in rs)
    ex = 1 - kinds.get('unknown', 0) / len(hs) if hs else 0.0
    out.update(hits=len(hs), killers=dict(sorted(kinds.items())), explained_share=ex, swept_contacts_without_hit=false, projectile_hits=proj,
               end_contacts_without_hit=sum(r['counts']['end_false'] for rs in per.values() for r in rs), replays_ok=all(r['pass'] for rs in per.values() for r in rs),
               recall={str(d): {'hits': sum(str(d) in h['forks'] for h in hs), **{k: {w: sum(h['forks'][str(d)][k][j] for h in hs if str(d) in h['forks'])
                                                                                       for j, w in enumerate(('held', 'path'))} for k in ('old', 'swept', 'body')}} for d in D_SET},
               max_position_error_px=max(r['max_position_error_px'] for rs in per.values() for r in rs))
    out['gate'] = {'explained': ex >= GATE_EXPLAINED, 'false_contacts': proj > 0 and false <= GATE_FALSE * proj, 'replays': out['replays_ok']}
    out['gate']['pass'] = all(out['gate'].values())
    return out


def load_per(out_dir):
    d = pathlib.Path(out_dir) / 'checks' / 'contact'
    return {g: [json.loads(f.read_text()) for f in sorted((d / g).glob('*.json'))] for g in SEEDS}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('diag')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    a = ap.parse_args(argv)
    return {'diag': cmd_diag}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
