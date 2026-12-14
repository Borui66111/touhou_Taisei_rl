#!/usr/bin/env python3
"""M118 (lane B): S5/S6 oracle-fidelity diagnosis on SPENT VAL logs (no training, no counted episode, no dev seed).

Brief claude/taisei-rsi-worker-brief-20261212-e.md task M118 (rank 2, lane B; supervisor Cycle 79). This file and its
declaration (`declare` mode -> declaration.json) are committed BEFORE any classification is computed.

Question: for each Stage 5 / Stage 6 life loss in spent val BOMB logs, why did the shield's time-to-impact (TTI) fork not
see it coming (M108: the played action is almost never predicted hit within 10 frames before S5/S6 deaths)?

THE FORK (read only, unchanged): the S30F shield (tti_shield_ext.py 4690b012..., over tti_shield.py) and the M98 Bomb
rule read `tti_shield.predicted_first_hit(x)` of the policy's TSKILL3 v1 observation, i.e. obs_tskill3.tskill3_block
(schema tskill3_v1: enemy bullets extrapolated at their EXPORTED velocity (constant), rotated-ellipse 'true' geometry,
STATIC laser segments with the visual half-width; player path = every movement action HELD for 1..60 frames). It is an
analytic extrapolation of one native snapshot, not an engine fork. (oracle_lookahead.py 558d2791... is the engine-fork
labeller of M13; it is not what the shield reads, and is not used here.) Re-simulation recomputes it exactly (checked
against the logged shield rows, below).
  const fork  t_const(j) = the fork's first-hit frame for the PLAYED movement action at decision j (held), 1..59 / None.
  exact fork  t_exact(j) = NEW read-only predictor: the same snapshot, bullet / laser model and geometry, but the player
              path follows the ACTUALLY PLAYED action sequence a_j, a_{j+1}, ... (per-step displacement of each action,
              clamped to the play field per step), horizon min(60, d + 2).

PIPELINE (one episode per process; open-loop re-simulation from the committed actions; replay stops after the last
life-loss step + 1):
  BOMB logs: step i plays (trace col 0, Bomb if i in bomb.json bomb_steps) (= the committed replay child's input). Fidelity
    (fail closed per episode -> skipped and counted): trace col 3 (pre-alive) == native player.alive before every step;
    at every window decision and every 10th decision the recomputed fork equals the logged shield row (t of trace col 1
    == row col 3; if the row overrode / fell back, t of row col 1 == row col 4) -- M108's check.
  Learned-only logs (S1 control): step i plays (movement_action, skill_action) of trace row i. Fidelity: before every
    step the env observation's logical_frame, deaths, alive (skill_state[0]), player[0], player[1] equal the trace row's
    `pre` values exactly.
LIFE LOSS at decision k: pre-alive 1 and post-alive 0 at step k (BOMB: trace cols 3 / 4; learned: pre.alive / post.alive).
  Snapshots S_j = the native pre-step state before step j; S_{k+1} = the state after the fatal step.
KILLER (from native state, before any fork result is looked at): over enemy projectiles (category 1), collision-active
  laser segments and harmful enemies, the object of minimal contact metric m (contact iff m <= 0.25):
    projectile: (u/ax)^2 + (w/ay)^2 in the bullet's rotated frame (axes = collision_size; Taisei's ellipse, as the
      fork), min over (a) S_k bullet vs S_k player, (b) S_k bullet + exported velocity vs S_k player + the played
      action's displacement, (c) S_{k+1} bullet (same spawn_id, if present) vs S_{k+1} player;
    laser segment: 0.25 (dist / r)^2, r = max(half_width - 4, 2) (Taisei's collision radius), S_k and S_{k+1};
    enemy (harmful != 0, hit_radius > 0): 0.25 (dist / hit_radius)^2, S_k and S_{k+1}.
  Identified iff m <= 1.0 (within 2x the contact distance); else 'unidentified'.
CLASS of a death (primary = the reference fork j0 = max(0, k - 10), d0 = k - j0 + 1 frames to the fatal post-state;
  "predicts the death" = predicted first hit t <= d + 2, any object), first match in this order:
    D  killer is an enemy body or unidentified ("contact with enemy / boss body or other");
    S  the const fork at j0 predicts the death (the fork saw it; added class: the brief's A-C assume it was unseen);
    A  the killer object (spawn_id) did not exist in S_{j0} (spawned later);
    B  the killer existed, the exact fork at j0 predicts the death, the const fork does not (action-hold approximation);
    C  the killer existed and even the exact fork at j0 predicts no hit within d0 + 2 (fork fidelity gap); entity type =
       'laser' or 'projectile/<nonlinear|linear>' (nonlinear iff the killer's S_k position differs from its S_{j0}
       position + exported velocity x (k - j0) by > 2 px), plus flags / damage_type / collision size (report).
  Report (secondary): the same classes with ANY of the 10 forks j = k-10..k-1 (S if any const fork predicts; A if the
  killer is in none of S_j; B if an exact fork predicts at a j where the killer exists; else C); per offset 1..10 the
  share of deaths whose const / exact fork predicts and whose killer exists; killer-only first hits; S5 and S1 tables.
DECISION RULE (preregistered by the brief, on the PRIMARY classes of the S6 life losses in the sample; every rule that
  holds is reported, the verdict is the first in this order):
    C >= 30 % of S6 deaths -> "fork fidelity gap on S5/S6" (names the modal C entity type);
    B >= 30 %              -> "action-hold blind spot";
    A >= 50 %              -> "reaction-horizon limit";
    otherwise              -> "mix" (report the mix).
SAMPLE (val only; lineage-stratified; declared here, before any classification):
  S6: M115 CP1 s6e seeds 141100-141101 (B89 m106_bomb_of_<p>, LATE m111_late_of_<p>) + M112 CP1 s6e seeds
      129100-129101 (REF m75_arm_of_<p>, B89 m106_bomb_of_<p>), lineages 48500 / 48600 / 48700 -> 24 episodes;
  S5: the same with s5e seeds 141000-141001 / 129000-129001 -> 24 episodes;
  quotas >= 60 S6 / >= 40 S5 classified life losses; if short, add the next seed of each source (141102 / 129102, ...)
  for every lineage and arm, round by round. (Sizing only, before declaring: these 24 + 24 episodes hold 77 S6 / 82 S5
  life losses by their committed traces.)
  S1 Easy control: ALL spent learned-only S1 Easy VAL logs (val_phase*/<mode>/s1e under fanout/results of M92, M106,
  M109 (cp1 + ctrl), M110, M111; 144 episodes, 38 life losses; no dev logs; lane A's live M114 not used). The brief asks
  40; 38 is every spent S1 Easy val death available (disclosed). No BOMB-stack S1 Easy val log exists; the control is
  learned-only (same fork code, no shield).
BUDGET: <= 1.5M decisions (re-simulation steps; forks are analytic, 0 decisions), hard stop 2.0M; expected ~1.01M.
Modes: declare | diag (child, one episode) | run | compute
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
RES = HERE / 'fanout' / 'results'
OUT = HERE / 'evidence' / 'm118_fork_fidelity_20261212'
TASK_ID = 'M118'
PIN = {'tti_shield_ext.py': '4690b012', 'tti_shield.py': None, 'tti_shield_bomb.py': 'c3c14a5b'}
PARENTS = (48500, 48600, 48700)
WINDOW = 10
TOL = 2
IDENT_MAX = 1.0
CONTACT = 0.25
NONLINEAR_PX = 2.0
CHECK_EVERY = 10
QUOTA = {'s6e': 60, 's5e': 40, 's1e': 40}
BUDGET, HARD_STOP = 1_500_000, 2_000_000
SRC = {'m115': ('m115-cp1-20261212', ('m106_bomb_of', 'm111_late_of')),
       'm112': ('m112-cp1-20261212', ('m75_arm_of', 'm106_bomb_of'))}
SEEDS = {'s6e': {'m115': 141100, 'm112': 129100}, 's5e': {'m115': 141000, 'm112': 129000}}
S1_SOURCES = ('m92-cp1-20261210', 'm106-cp1-20261211', 'm109-cp1-20261211', 'm109-ctrl-20261211', 'm110-cp1-20261212',
              'm111-cp1-20261212')
CLASSES = ('D', 'S', 'A', 'B', 'C')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read_gz(p):
    with gzip.open(p, 'rt') as f:
        return [json.loads(line) for line in f]


# ------------------------------------------------------------------ sample (declared)
def bomb_round(g, r):
    """Episode prefixes (relative to fanout/results) of extension round r (0, 1 = the base sample) for group g."""
    out = []
    for src, (job, arms) in SRC.items():
        seed = SEEDS[g][src] + r
        for p in PARENTS:
            for arm in arms:
                out.append(f'{job}/cp1-{p}/cp1/{g}/{arm}_{p}/bomb/{seed}')
    return out


def s1_sample():
    out = []
    for job in S1_SOURCES:
        fs = glob.glob(str(RES / job / '*' / '*' / 'val_phase*' / '*' / 's1e' / '*.report.jsonl.gz')) + \
            glob.glob(str(RES / job / '*' / '*' / 'val_phase*' / 's1e' / '*.report.jsonl.gz'))      # M92: no mode level
        for f in sorted(fs):
            out.append(str(pathlib.Path(f).relative_to(RES))[:-len('.report.jsonl.gz')])
    return out


def base_sample():
    return {'s6e': bomb_round('s6e', 0) + bomb_round('s6e', 1), 's5e': bomb_round('s5e', 0) + bomb_round('s5e', 1),
            's1e': s1_sample()}


# ------------------------------------------------------------------ pure geometry / classification (tested)
def ellipse_metric(px, py, bx, by, ax, ay, angle):
    """Taisei's rotated-ellipse metric (as obs_tskill3.first_hit_frames 'true'): contact iff <= 0.25."""
    a = angle + math.pi / 2
    cx, cy = math.cos(a), math.sin(a)
    rx, ry = px - bx, py - by
    u = rx * cx + ry * cy
    w = rx * cy - ry * cx
    if ax <= 0 or ay <= 0:
        return math.inf
    return (u * u) / (ax * ax) + (w * w) / (ay * ay)


def seg_dist(px, py, ax, ay, bx, by):
    sx, sy = bx - ax, by - ay
    L2 = sx * sx + sy * sy
    s = 0.0 if L2 <= 0 else min(1.0, max(0.0, ((px - ax) * sx + (py - ay) * sy) / L2))
    dx, dy = px - ax - s * sx, py - ay - s * sy
    return math.sqrt(dx * dx + dy * dy)


def exact_path(px, py, actions, horizon):
    """Player positions after t = 1..horizon steps following `actions` (held last when exhausted), per-step clamp."""
    from native_rl import obs_tskill3 as t3
    out, x, y = [], px, py
    for t in range(horizon):
        a = actions[min(t, len(actions) - 1)]
        vx, vy = t3.action_velocity(a)
        x = min(max(x + vx, t3.X_MIN), t3.X_MAX)
        y = min(max(y + vy, t3.Y_MIN), t3.Y_MAX)
        out.append((x, y))
    return out


def predicts(t, d):
    return t is not None and int(t) <= d + TOL


def classify(killer, ref):
    """killer: {'kind': projectile|laser|enemy|unidentified, 'id': ...}; ref: the reference-fork record
    {'d', 't_const', 't_exact', 'killer_present'} -> class letter (first match D, S, A, B, C)."""
    if killer['kind'] in ('enemy', 'unidentified'):
        return 'D'
    if predicts(ref['t_const'], ref['d']):
        return 'S'
    if not ref['killer_present']:
        return 'A'
    if predicts(ref['t_exact'], ref['d']):
        return 'B'
    return 'C'


def classify_any(killer, forks):
    """Secondary: the same classes over any of the forks."""
    if killer['kind'] in ('enemy', 'unidentified'):
        return 'D'
    if any(predicts(f['t_const'], f['d']) for f in forks):
        return 'S'
    if not any(f['killer_present'] for f in forks):
        return 'A'
    if any(f['killer_present'] and predicts(f['t_exact'], f['d']) for f in forks):
        return 'B'
    return 'C'


def decision_rule(counts):
    """counts {class: n} of the S6 primary classes -> {'verdict', 'triggered', 'shares'}."""
    n = sum(counts.get(c, 0) for c in CLASSES)
    sh = {c: (counts.get(c, 0) / n if n else 0.0) for c in CLASSES}
    trig = []
    if n and sh['C'] >= 0.30:
        trig.append('fork fidelity gap on S5/S6')
    if n and sh['B'] >= 0.30:
        trig.append('action-hold blind spot')
    if n and sh['A'] >= 0.50:
        trig.append('reaction-horizon limit')
    return {'verdict': trig[0] if trig else 'mix', 'triggered': trig, 'shares': sh, 'n': n}


# ------------------------------------------------------------------ native snapshot extraction (read only)
def extract(prev):
    """Light copy of a native snapshot (state, arrays): player, enemy projectiles, laser segments, harmful enemies."""
    from native_rl import obs_tskill3 as t3
    st, arr = prev
    p = st.player
    proj = [(int(z.spawn_id), z.position.x, z.position.y, z.velocity.x, z.velocity.y, z.collision_size.x,
             z.collision_size.y, float(z.angle), int(z.flags), int(z.damage_type), int(z.age_frames))
            for z in arr['projectiles'] if z.category == t3.PROJECTILE_ENEMY]
    segs, pts = [], arr['laser_points']
    for las in arr['lasers']:
        if not las.collision_active:
            continue
        seg = pts[las.first_point:las.first_point + las.point_count]
        for q0, q1 in zip(seg[:-1], seg[1:]):
            segs.append((int(las.spawn_id), q0.position.x, q0.position.y, q1.position.x, q1.position.y,
                         max(q0.half_width, q1.half_width)))
    ens = [(int(e.spawn_id), e.position.x, e.position.y, float(e.hit_radius)) for e in arr['enemies']
           if int(e.harmful) and float(e.hit_radius) > 0]
    return {'px': p.position.x, 'py': p.position.y, 'alive': int(p.alive), 'inv': int(p.invulnerable),
            'bomb_active': int(p.bomb_active), 'boss_active': int(st.boss.active),
            'boss_phase': int(st.boss.phase_index), 'proj': proj, 'segs': segs, 'enemies': ens,
            'frame': int(st.logical_frame)}


def find_killer(sk, sk1, a_k):
    """Killer at the fatal step from S_k (pre) and S_{k+1} (post); see the module docstring."""
    from native_rl import obs_tskill3 as t3
    vx, vy = t3.action_velocity(a_k)
    pkx = min(max(sk['px'] + vx, t3.X_MIN), t3.X_MAX)
    pky = min(max(sk['py'] + vy, t3.Y_MIN), t3.Y_MAX)
    best = (math.inf, None)
    post = {z[0]: z for z in (sk1['proj'] if sk1 else [])}
    for z in sk['proj']:
        sid, bx, by, bvx, bvy, ax, ay, ang = z[:8]
        m = min(ellipse_metric(sk['px'], sk['py'], bx, by, ax, ay, ang),
                ellipse_metric(pkx, pky, bx + bvx, by + bvy, ax, ay, ang))
        if sid in post and sk1:
            q = post[sid]
            m = min(m, ellipse_metric(sk1['px'], sk1['py'], q[1], q[2], q[5], q[6], q[7]))
        if m < best[0]:
            best = (m, {'kind': 'projectile', 'id': sid, 'flags': z[8], 'damage_type': z[9], 'age': z[10],
                        'size': [round(ax, 2), round(ay, 2)], 'speed': round(math.hypot(bvx, bvy), 3)})
    for snap in (sk, sk1):
        if not snap:
            continue
        for sid, ax_, ay_, bx_, by_, hw in snap['segs']:
            r = max(hw - 4.0, 2.0)
            m = CONTACT * (seg_dist(snap['px'], snap['py'], ax_, ay_, bx_, by_) / r) ** 2
            if m < best[0]:
                best = (m, {'kind': 'laser', 'id': sid})
        for sid, ex, ey, hr in snap['enemies']:
            m = CONTACT * (math.hypot(snap['px'] - ex, snap['py'] - ey) / hr) ** 2
            if m < best[0]:
                best = (m, {'kind': 'enemy', 'id': sid})
    if best[1] is None or best[0] > IDENT_MAX:
        return {'kind': 'unidentified', 'id': None, 'metric': None if best[1] is None else round(best[0], 4),
                'nearest': best[1]}
    k = dict(best[1])
    k['metric'] = round(best[0], 4)
    return k


def killer_present(killer, snap):
    if killer['kind'] == 'projectile':
        return any(z[0] == killer['id'] for z in snap['proj'])
    if killer['kind'] == 'laser':
        return any(s[0] == killer['id'] for s in snap['segs'])
    return False


def fork_exact(snap_prev, actions, horizon, only=None):
    """First hit (1..horizon) of the exact-sequence path under the fork's v1 bullet / laser model, or None; `only` =
    restrict to one killer object (report)."""
    import numpy as np
    from native_rl import obs_tskill3 as t3
    st_arr = snap_prev
    path = exact_path(st_arr['px'], st_arr['py'], actions, horizon)
    paths = np.asarray([path], dtype=np.float64)
    pr = st_arr['proj'] if only is None or only['kind'] != 'projectile' else \
        [z for z in st_arr['proj'] if z[0] == only['id']]
    if only is not None and only['kind'] == 'laser':
        pr = []
    a = np.asarray([(z[1], z[2], z[3], z[4], z[5], z[6], z[7]) for z in pr], dtype=np.float64).reshape(-1, 7)
    bullets = {'pos': a[:, 0:2], 'vel': a[:, 2:4], 'axes': a[:, 4:6], 'angle': a[:, 6]}
    segs = [s[1:] for s in st_arr['segs'] if only is None or (only['kind'] == 'laser' and s[0] == only['id'])]
    f = int(t3.first_hit_frames(paths, bullets, geometry='true', lasers=segs or None)[0])
    return f if f > 0 else None


def fork_const_only(snap, a, only):
    """Report: the const fork (played action held, 60 frames) restricted to the killer object."""
    from native_rl import obs_tskill3 as t3
    return fork_exact(snap, [a], t3.TTI_HORIZON, only=only)


# ------------------------------------------------------------------ child: one episode
def load_episode(rel):
    pre = RES / rel
    if pathlib.Path(f'{pre}.json').exists() and pathlib.Path(f'{pre}.bomb.json').exists():
        ep = json.loads(pathlib.Path(f'{pre}.json').read_text())
        tr = read_gz(f'{pre}.trace.jsonl.gz')
        rows = read_gz(f'{pre}.shield.jsonl.gz')
        bomb = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
        if len(tr) != len(rows) or len(tr) != ep['decisions'] or ep['arm'] != 'bomb':
            raise RuntimeError(f'integrity failure {pre}')
        bs = set(int(s) for s in bomb['bomb_steps'])
        acts = [(int(r[0]), 1 if i in bs else 0) for i, r in enumerate(tr)]
        fatal = [i for i, r in enumerate(tr) if int(r[3]) == 1 and int(r[4]) == 0]
        return {'fmt': 'bomb', 'stage': int(ep['stage']), 'difficulty': int(ep['difficulty']), 'cap': int(ep['cap']),
                'seed': int(ep['seed']), 'acts': acts, 'fatal': fatal, 'trace': tr, 'rows': rows,
                'deaths': int(ep['report']['deaths']), 'cand': ep['cand']}
    tr = read_gz(f'{pre}.trace.jsonl.gz')
    rep = read_gz(f'{pre}.report.jsonl.gz')[0]
    sp, dp = pathlib.Path(f'{pre}.stage.json'), pathlib.Path(f'{pre}.difficulty.json')
    if '/s1e/' not in str(pre):
        raise RuntimeError(f'learned-only logs: S1 Easy only ({pre})')
    stage = json.loads(sp.read_text())['stage'] if sp.exists() else 1            # M92 logs: no stage.json -> s1e
    diff = json.loads(dp.read_text())['configured_difficulty'] if dp.exists() else 1
    if (int(stage), int(diff)) != (1, 1):
        raise RuntimeError(f'not Stage 1 Easy: {pre}')
    acts = [(int(r['movement_action']), int(r['skill_action'] or 0)) for r in tr]
    fatal = [i for i, r in enumerate(tr) if r['pre']['alive'] and not r['post']['alive']]
    return {'fmt': 'learned', 'stage': int(stage), 'difficulty': int(diff),
            'cap': 30000, 'seed': int(rep['seed']), 'acts': acts, 'fatal': fatal, 'trace': tr, 'rows': None,
            'deaths': int(rep['deaths']), 'cand': rel.split('/')[2]}


def cmd_diag(a):
    import tti_shield
    from native_rl.env import EnvConfig, REWARD_PRESETS, TaiseiEnv
    from native_rl import obs_tskill3 as t3
    if t3.SCHEMA != 'tskill3_v1':
        raise SystemExit('unexpected TSKILL3 schema')
    e = load_episode(a.episode)
    out = OUT / 'diag' / a.episode.replace('/', '__')
    out.parent.mkdir(parents=True, exist_ok=True)
    res = {'episode': a.episode, 'fmt': e['fmt'], 'stage': e['stage'], 'difficulty': e['difficulty'], 'seed': e['seed'],
           'cand': e['cand'], 'fatal_steps': e['fatal'], 'committed_deaths': e['deaths']}
    if not e['fatal']:
        res.update(steps=0, pass_=True, deaths=[])
        pathlib.Path(f'{out}.json').write_text(json.dumps(res, sort_keys=True) + '\n')
        print(json.dumps({'episode': a.episode, 'steps': 0}))
        sys.stdout.flush()
        os._exit(0)
    last = max(e['fatal'])
    need = set()
    for k in e['fatal']:
        need |= set(range(max(0, k - WINDOW), k + 2))
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=e['stage'],
                    difficulty=e['difficulty'], practice=False, max_frames=e['cap'], **REWARD_PRESETS['v2.1'])
    snaps, tconst, mism, tti_checked = {}, {}, [], 0
    t0 = time.time()
    steps = 0
    with TaiseiEnv(cfg) as env:
        obs, info = env.reset(seed=e['seed'])
        for i in range(last + 1):
            st = env.prev[0]
            if e['fmt'] == 'bomb':
                if int(e['trace'][i][3]) != int(st.player.alive):
                    mism.append([i, 'pre_alive'])
            else:
                pre = e['trace'][i]['pre']
                pl = obs.get('player', [])
                got = [int(obs.get('logical_frame', 0)), int(obs.get('deaths', 0)), bool(obs.get('skill_state', [0])[0]),
                       float(pl[0]), float(pl[1])]
                want = [pre['logical_frame'], pre['deaths'], pre['alive'], pre['player_x'], pre['player_y']]
                if got != want:
                    mism.append([i, 'pre_state'])
            if i in need:
                snaps[i] = extract(env.prev)
            if i in need or (e['fmt'] == 'bomb' and i % CHECK_EVERY == 0):
                blk = t3.tskill3_block(env.prev)
                t = tti_shield.predicted_first_hit([0.0] * tti_shield.TTI_OFFSET + list(blk[6:24]))
                tconst[i] = t[e['acts'][i][0]]
                if e['fmt'] == 'bomb':
                    r, row = e['trace'][i], e['rows'][i]
                    tti_checked += 1
                    if t[int(r[1])] != row[3] or ((int(row[2]) or int(row[5])) and t[int(row[1])] != row[4]):
                        mism.append([i, 'tti'])
            if mism:
                break
            obs, _, term, trunc, info = env.step(e['acts'][i])
            steps += 1
            if i + 1 in need:
                snaps[i + 1] = extract(env.prev)
            if term or trunc:
                break
    res.update(steps=steps, tti_checked=tti_checked, mismatches=mism[:5], wall_s=round(time.time() - t0, 1))
    res['pass_'] = not mism and steps == last + 1
    deaths = []
    if res['pass_']:
        for k in e['fatal']:
            sk, sk1 = snaps[k], snaps.get(k + 1)
            killer = find_killer(sk, sk1, e['acts'][k][0])
            forks = []
            for j in range(max(0, k - WINDOW), k):
                d = k - j + 1
                hz = min(t3.TTI_HORIZON, d + TOL)
                seq = [x[0] for x in e['acts'][j:j + hz]]
                pres = killer_present(killer, snaps[j])
                f = {'j': j, 'offset': k - j, 'd': d, 't_const': tconst[j], 't_exact': fork_exact(snaps[j], seq, hz),
                     'killer_present': pres}
                if pres:
                    f['t_const_killer'] = fork_const_only(snaps[j], e['acts'][j][0], killer)
                    f['t_exact_killer'] = fork_exact(snaps[j], seq, hz, only=killer)
                forks.append(f)
            ref = forks[0] if forks else {'d': 1, 't_const': None, 't_exact': None, 'killer_present': False}
            motion = None
            if killer['kind'] == 'projectile' and forks and ref['killer_present']:
                z0 = [z for z in snaps[ref['j']]['proj'] if z[0] == killer['id']][0]
                zk = [z for z in sk['proj'] if z[0] == killer['id']]
                if zk:
                    n = k - ref['j']
                    motion = round(math.hypot(zk[0][1] - (z0[1] + z0[3] * n), zk[0][2] - (z0[2] + z0[4] * n)), 3)
            cls = classify(killer, ref)
            ent = None
            if killer['kind'] == 'laser':
                ent = 'laser'
            elif killer['kind'] == 'projectile':
                ent = 'projectile/' + ('nonlinear' if motion is not None and motion > NONLINEAR_PX else 'linear')
            deaths.append({'k': k, 'killer': killer, 'class': cls, 'class_any': classify_any(killer, forks),
                           'entity_type': ent, 'motion_error_px': motion, 'forks': forks,
                           'boss_active': sk['boss_active'], 'boss_phase': sk['boss_phase'],
                           'bomb_active_before': sk['bomb_active'], 'frame': sk['frame']})
    res['deaths'] = deaths
    pathlib.Path(f'{out}.json').write_text(json.dumps(res, sort_keys=True) + '\n')
    print(json.dumps({'episode': a.episode, 'steps': steps, 'pass': res['pass_'], 'deaths': len(deaths)}))
    sys.stdout.flush()
    os._exit(0)


def replay_cost(rel):
    e = load_episode(rel)
    return (max(e['fatal']) + 1) if e['fatal'] else 0


# ------------------------------------------------------------------ declaration / runner / compute
def cmd_declare(a):
    OUT.mkdir(parents=True, exist_ok=True)
    smp = base_sample()
    dec = {'task': TASK_ID, 'script': 'research/rsi/m118_fork_fidelity.py', 'script_sha256': sha256(__file__),
           'pins': {f: sha256(HERE / f) for f in PIN}, 'obs_tskill3_sha256': sha256(ROOT / 'my_test' / 'native_rl' /
                                                                                    'obs_tskill3.py'),
           'window': WINDOW, 'tolerance_frames': TOL, 'identify_max_metric': IDENT_MAX, 'contact_metric': CONTACT,
           'nonlinear_px': NONLINEAR_PX, 'check_every': CHECK_EVERY, 'quotas': QUOTA, 'budget': BUDGET,
           'hard_stop': HARD_STOP, 'class_order': list(CLASSES),
           'decision_rule': 'S6 primary classes: C >= 30% -> fork fidelity gap on S5/S6; B >= 30% -> action-hold blind '
                            'spot; A >= 50% -> reaction-horizon limit; else mix (first triggered = verdict)',
           'sample': smp, 'sample_sizes': {g: len(v) for g, v in smp.items()},
           'doc': __doc__}
    (OUT / 'declaration.json').write_text(json.dumps(dec, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: dec[k] for k in ('script_sha256', 'pins', 'sample_sizes')}))
    return 0


def cmd_run(a):
    dec = json.loads((OUT / 'declaration.json').read_text())
    if dec['script_sha256'] != sha256(__file__):
        sys.exit('script changed after the declaration')
    me = [sys.executable, str(pathlib.Path(__file__).resolve()), 'diag', '--library', a.library, '--resource-path',
          a.resource_path]
    used = {'decisions': 0, 'episodes': []}
    bpath = OUT / 'budget.json'
    if bpath.exists():
        used = json.loads(bpath.read_text())

    def run_list(eps):
        todo = [x for x in eps if not (OUT / 'diag' / f"{x.replace('/', '__')}.json").exists()]
        cost = sum(replay_cost(x) for x in todo)
        if used['decisions'] + cost > HARD_STOP:
            sys.exit(f'hard stop: {used["decisions"]} + {cost} > {HARD_STOP}')

        def one(x):
            r = subprocess.run(me + ['--episode', x], capture_output=True, text=True)
            return x, r.returncode, (r.stdout.strip().splitlines()[-1:] or [r.stderr[-800:]])[0]
        with ThreadPoolExecutor(a.nproc) as ex:
            res = list(ex.map(one, todo))
        for x, rc, msg in res:
            j = OUT / 'diag' / f"{x.replace('/', '__')}.json"
            used['decisions'] += json.loads(j.read_text())['steps'] if (rc == 0 and j.exists()) else replay_cost(x)
            used['episodes'].append([x, rc])
        bpath.write_text(json.dumps(used, indent=1) + '\n')
        return [r for r in res if r[1] != 0]

    bad = []
    for g in ('s6e', 's5e'):
        bad += run_list(dec['sample'][g])
        r = 2
        while count_classified(dec['sample'][g] + [x for rr in range(2, r) for x in bomb_round(g, rr)]) < QUOTA[g] \
                and r < 6:
            extra = bomb_round(g, r)
            bad += run_list(extra)
            r += 1
    bad += run_list(dec['sample']['s1e'])
    print(json.dumps({'decisions': used['decisions'], 'failed': bad}))
    return 1 if bad else 0


def count_classified(eps):
    n = 0
    for x in eps:
        j = OUT / 'diag' / f"{x.replace('/', '__')}.json"
        if j.exists():
            d = json.loads(j.read_text())
            if d.get('pass_'):
                n += len(d['deaths'])
    return n


def cmd_compute(a):
    files = sorted((OUT / 'diag').glob('*.json'))
    by = {'s5e': [], 's6e': [], 's1e': []}
    skipped = {'s5e': [], 's6e': [], 's1e': []}
    for f in files:
        d = json.loads(f.read_text())
        g = '/s6e/' if '/s6e/' in d['episode'] else ('/s5e/' if '/s5e/' in d['episode'] else '/s1e/')
        g = g.strip('/')
        if not d.get('pass_'):
            skipped[g].append(d['episode'])
            continue
        for x in d['deaths']:
            x = dict(x, episode=d['episode'], cand=d['cand'])
            by[g].append(x)
    out = {}
    for g, ds in by.items():
        cnt = {c: sum(1 for x in ds if x['class'] == c) for c in CLASSES}
        cnt_any = {c: sum(1 for x in ds if x['class_any'] == c) for c in CLASSES}
        per_off = {}
        for off in range(1, WINDOW + 1):
            fs = [f for x in ds for f in x['forks'] if f['offset'] == off]
            per_off[off] = {'n': len(fs), 'const_predicts': sum(predicts(f['t_const'], f['d']) for f in fs),
                            'exact_predicts': sum(predicts(f['t_exact'], f['d']) for f in fs),
                            'killer_present': sum(bool(f['killer_present']) for f in fs)}
        ents = {}
        for x in ds:
            if x['class'] == 'C':
                ents[x['entity_type']] = ents.get(x['entity_type'], 0) + 1
        kinds = {}
        for x in ds:
            kinds[x['killer']['kind']] = kinds.get(x['killer']['kind'], 0) + 1
        lin = {}
        for x in ds:
            p = next((q for q in PARENTS if str(q) in x['cand']), None)
            lin.setdefault(str(p), {c: 0 for c in CLASSES})[x['class']] += 1
        out[g] = {'life_losses': len(ds), 'skipped_episodes': skipped[g], 'classes': cnt, 'classes_any_fork': cnt_any,
                  'rule': decision_rule(cnt), 'c_entity_types': dict(sorted(ents.items(), key=lambda kv: -kv[1])),
                  'killer_kinds': kinds, 'per_lineage': lin, 'per_offset': per_off,
                  'killer_flags_C': sorted({(x['killer'].get('flags'), x['killer'].get('damage_type'))
                                            for x in ds if x['class'] == 'C' and x['killer']['kind'] == 'projectile'}),
                  'motion_error_px_C': sorted(x['motion_error_px'] for x in ds if x['class'] == 'C'
                                              and x['motion_error_px'] is not None),
                  'boss_active_share': (sum(x['boss_active'] for x in ds) / len(ds)) if ds else None}
    s6 = out['s6e']['rule']
    modal = next(iter(out['s6e']['c_entity_types']), None)
    finding = s6['verdict'] + (f' (modal C entity type: {modal})' if s6['verdict'].startswith('fork fidelity') else '')
    bud = json.loads((OUT / 'budget.json').read_text())
    res = {'task': TASK_ID, 'finding': finding, 'verdict_rule': s6, 'groups': out, 'decisions': bud['decisions'],
           'quotas_met': {g: out[g]['life_losses'] >= QUOTA[g] for g in out}}
    (OUT / 'result.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({'finding': finding, 'shares': s6['shares'], 'n': {g: out[g]['life_losses'] for g in out},
                      'classes': {g: out[g]['classes'] for g in out}, 'decisions': bud['decisions']}, default=str))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    sub.add_parser('declare')
    s = sub.add_parser('diag')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--episode', required=True)
    s = sub.add_parser('run')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--nproc', type=int, default=2)
    sub.add_parser('compute')
    a = ap.parse_args(argv)
    return {'declare': cmd_declare, 'diag': cmd_diag, 'run': cmd_run, 'compute': cmd_compute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
