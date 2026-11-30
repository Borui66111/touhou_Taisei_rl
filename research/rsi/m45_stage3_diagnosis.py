#!/usr/bin/env python3
"""M45 (brief 2026-11-30-e): why does the v3-m3 teacher die at decision 635 on Stage 3 Easy?

Diagnosis only: no training, `risk_aware_scores_geom` unchanged. Preregistration: the ledger
experiment_plan event citing M45 (PREREGISTRATION below).

Policy under test: v3-m3 = first argmax of risk_aware_scores_geom(obs, m36.raw_enemy_bullets(env, obs), 3)
(M36/M37 plumbing, reused unchanged), wall mask OFF, skills NONE, Reimu A, Easy, Stage 3 (stage_id 3),
1-frame actions, through native_rl.torch_ppo.evaluate exactly as M37's s3_m3 episodes.

Part a (0 decisions): committed M37 traces eval/s3_m3 and eval/s3_e2 on dev seeds 42152-42159. For
  decisions 515-647 per seed: the action sequence, stay share, the trace's nearest-projectile centre
  separation and its collision size (E2-audit geometry as recorded; true geometry comes from part b),
  the projectile count, the share of decisions where v3-m3's action differs from E2's (first argmax of
  the recorded E2 risk_scores at the same state), and whether all 8 seeds share an identical prefix
  (actions + post positions + alive/deaths) up to the first hit (F2; identical -> n_eff = 1 for the event).
Part b (native; Stage 3 Easy training seeds 47900-47903, never dev / sealed):
  b1  rollout of v3-m3 per seed (max_frames 1,500) with a read-only spy: per decision the move, E2's
      action, the v3-m3 scores, alive / invulnerable / deaths, the digest, the enemy-bullet count, and a
      rolling buffer of the full enemy-bullet snapshot (spawn_id, position, velocity, angle, collision
      size, flags, age) that is dumped around the first hit (60 decisions before to 1 after). First-hit
      index per seed (an index that differs from the dev 635 is reported).
  b2  linear-extrapolation check: for every enemy bullet within 48 px (centre distance) of the player at
      any pre-step state t in the 60 decisions before the first hit, residual(k) = |pos(t+k) - (pos(t) +
      k * vel(t))| for k = 1..min(30, hit-t), using only states up to the pre-step state of the hit
      decision (Taisei clears enemy bullets on a hit, so the hit state has none); max residual per bullet
      and per collision-size class. A "hitting bullet" is an enemy bullet of the pre-step state of the hit
      decision, advanced one frame by its exported velocity, whose true collision ellipse (semi-axes
      0.5 * collision_size, rotated by angle + pi/2; risk_aware_teacher.ellipse_distance) is within 0.5 px of
      the player's swept segment pre -> post position (if none, the bullet with the smallest such distance
      is used and flagged).
  b3  oracle check on seeds 47900 and 47901 (the second is dropped first under the budget): at the 20
      decisions before the first hit (stride 1), all 18 actions with M25_BESTOF_H120 (hold 8 frames, then
      continuations {E2 teacher, E13 ORACLE-48500 student}, H = 120, lazy, early stop at the first hit:
      m33_stay_oracle_audit.label_state unchanged) + a K = 0 reference (the v3-m3 policy itself from t = 1).
      Records v3-m3's action, E2's action, the safe set, and the v3-m3 score terms (bullet risk, wall,
      position, motion, laser; recomputed with risk_aware_teacher's own helpers, sum checked against the
      score). Replay digests are checked at every decision (fail closed); 1 thread at every fork.
  b4  fork-vs-fresh fidelity spot-check of 4 continuations (fresh normal process replays and reruns).
Preregistered classification (first rule that matches, in order; evaluated on every oracle seed with
  20/20 probed decisions; the second seed only if it was probed completely):
  1 TRAPPED    the oracle safe set is empty at >= 10/20 probed decisions on every probed seed.
  2 NONLINEAR  some hitting bullet (on any part-b seed) has max residual > 3 px within k <= 30.
  3 SCORING    on every probed seed a safe action exists at >= 10/20 decisions AND v3-m3's action is
               oracle-fatal at >= 5/20 decisions; report the dominant score term at those states (the term
               with the largest share of S(m3 action) - S(best oracle-safe action) in v3-m3's favour).
  4 MIXED      otherwise; report the counts.
  Invalid run (replay digest / fidelity mismatch, no first hit on an oracle seed, incomplete part a) ->
  INCONCLUSIVE (infrastructure failures are not evidence).
Budget: hard stop 120,000 simulator decisions (pipeline check, rollouts, replays, lookahead, fidelity).
  The b3 job of seed 47901 is capped at the remaining budget; if it cannot probe all 20 decisions it is
  reported as dropped.

Modes: partA (pure) / pipecheck / rollout / label / fresh (children) / run / finalize / recompute.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

TASK_ID = 'M45'
PREREGISTRATION = 'T-20261128-146'
M37_EVAL = 'research/rsi/evidence/m37_teacher_policy_20261130/eval'
DEV_SEEDS = tuple(range(42152, 42160))
TRAIN_SEEDS = (47900, 47901, 47902, 47903)
ORACLE_SEEDS = (47900, 47901)
PIPECHECK_SEED = 42152
SMOKE_SEED = 47950                         # engineering smoke only (disclosed; not part of the design)
SEALED = set(range(43000, 43100))
DEV_ALL = set(range(42152, 42168))
WIN_A = (515, 647)
ROLLOUT_CAP = 1500
N_PROBE = 20
WINDOW = 60
NEAR_PX = 48.0
HIT_NEAR_PX = 24.0
K_MAX = 30
RESID_PX = 3.0
HIT_TOL_PX = 0.5
MARGIN = 3.0
HARD_STOP = 120_000
TASK = dict(stage_id=3, difficulty=1, practice=False, frames_per_action=1)


# ------------------------------------------------------------------ io
def write_gz(path, rows):
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + '\n')


def read_gz(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def read_dump(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return json.loads(f.read())


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def is_stay(a):
    return int(a) % 9 == 0


def first_argmax(xs):
    best = 0
    for i, x in enumerate(xs):
        if x > xs[best]:
            best = i
    return best


def rate(n, d):
    return n / d if d else None


# ------------------------------------------------------------------ part a (pure)
def first_hit_trace(rows):
    for r in rows:
        if r['pre']['alive'] and not r['post']['alive']:
            return r['action_index']
    return None


def part_a(root=ROOT):
    out = {'window': list(WIN_A), 'seeds': {}, 'source': M37_EVAL}
    prefixes = {}
    for v in ('s3_m3', 's3_e2'):
        per = {}
        for s in DEV_SEEDS:
            rows = read_gz(root / M37_EVAL / v / f'{s}.trace.jsonl.gz')
            hit = first_hit_trace(rows)
            win = [r for r in rows if WIN_A[0] <= r['action_index'] <= WIN_A[1]]
            acts = [r['movement_action'] for r in win]
            e2 = [first_argmax(r['pre']['risk_scores']) for r in win if r['pre'].get('risk_scores')]
            diff = sum(1 for r in win if r['pre'].get('risk_scores')
                       and r['movement_action'] != first_argmax(r['pre']['risk_scores']))
            near = [r['pre']['nearest_projectile'] for r in win]
            rec = {'first_hit': hit, 'n_window': len(win), 'actions': acts,
                   'stay_share': rate(sum(is_stay(a) for a in acts), len(acts)),
                   'differs_from_e2': diff, 'differs_from_e2_share': rate(diff, len(e2)),
                   'projectile_count': [r['pre']['projectile_count'] for r in win],
                   'nearest_centre_sep_px': [None if n is None else round(n['current_separation_px'], 3) for n in near],
                   'nearest_collision_wh_px': [None if n is None else [n['collision_width_px'], n['collision_height_px']]
                                               for n in near]}
            if hit is not None:
                hr = rows[hit]
                n = hr['pre']['nearest_projectile']
                rec['at_hit'] = {'projectile_count': hr['pre']['projectile_count'], 'move': hr['movement_action'],
                                 'nearest_centre_sep_px': n and n['current_separation_px'],
                                 'nearest_collision_wh_px': n and [n['collision_width_px'], n['collision_height_px']],
                                 'player_px': [hr['pre']['player_x'] * 480, hr['pre']['player_y'] * 560]}
                # longest identical-action streak ending at the hit
                streak, a0 = 0, hr['movement_action']
                for r in reversed(rows[:hit + 1]):
                    if r['movement_action'] != a0:
                        break
                    streak += 1
                rec['at_hit']['identical_action_streak_to_hit'] = streak
            pre = rows[:hit + 1] if hit is not None else rows
            prefixes[(v, s)] = [(r['movement_action'], r['post']['player_x'], r['post']['player_y'],
                                 r['post']['alive'], r['post']['deaths']) for r in pre]
            per[str(s)] = rec
        hits = [per[str(s)]['first_hit'] for s in DEV_SEEDS]
        ref = prefixes[(v, DEV_SEEDS[0])]
        same = [prefixes[(v, s)] == ref for s in DEV_SEEDS]
        out['seeds'][v] = per
        out[v] = {'first_hits': hits, 'identical_prefix_to_first_hit_all_seeds': all(same),
                  'identical_prefix_seeds': sum(same), 'n_eff_first_hit_event': 1 if all(same) else None,
                  'mean_stay_share': rate(math.fsum(per[str(s)]['stay_share'] for s in DEV_SEEDS), len(DEV_SEEDS)),
                  'mean_differs_from_e2_share': rate(math.fsum(per[str(s)]['differs_from_e2_share'] for s in DEV_SEEDS),
                                                     len(DEV_SEEDS))}
    out['complete'] = all(out['seeds'][v][str(s)]['n_window'] > 0 for v in ('s3_m3', 's3_e2') for s in DEV_SEEDS)
    return out


# ------------------------------------------------------------------ geometry / residuals (pure)
def true_distance(px, py, b):
    """Distance from the player point to bullet b's collision ellipse (0 inside)."""
    from risk_aware_teacher import ellipse_distance
    qx, qy = b['x'] - px, b['y'] - py
    th = b['angle'] + math.pi / 2.0
    ca, sa = math.cos(th), math.sin(th)
    u, v = qx * ca + qy * sa, qx * sa - qy * ca
    return float(ellipse_distance(u, v, 0.5 * abs(b['sx']), 0.5 * abs(b['sy'])))


def segment_distance(p0, p1, b, n=9):
    return min(true_distance(p0[0] + (p1[0] - p0[0]) * j / (n - 1), p0[1] + (p1[1] - p0[1]) * j / (n - 1), b)
               for j in range(n))


def size_class(b):
    return f"{round(abs(b['sx']), 1)}x{round(abs(b['sy']), 1)}"


def residuals(snaps, hit_pos, window=WINDOW, near=NEAR_PX, k_max=K_MAX):
    """snaps: list of pre-step states S[t] (t = decision index) with 'player' [x, y] and 'bullets' (dicts
    with spawn_id, x, y, vx, vy, ...), ending with the hit state (post-step of the hit decision) at index
    hit_pos (the last state used; t + k <= hit_pos). Returns {spawn_id: {'max_residual_px', 'k_at_max', 'size', 'n_starts'}}."""
    by_t = [{b['spawn_id']: b for b in s['bullets']} for s in snaps]
    out = {}
    for t in range(max(0, hit_pos - window), hit_pos + 1):
        px, py = snaps[t]['player']
        for sid, b in by_t[t].items():
            if math.hypot(b['x'] - px, b['y'] - py) > near:
                continue
            rec = out.setdefault(sid, {'max_residual_px': 0.0, 'k_at_max': None, 'size': size_class(b), 'n_starts': 0})
            rec['n_starts'] += 1
            for k in range(1, min(k_max, hit_pos - t) + 1):
                c = by_t[t + k].get(sid)
                if c is None:
                    break
                r = math.hypot(c['x'] - (b['x'] + k * b['vx']), c['y'] - (b['y'] + k * b['vy']))
                if r > rec['max_residual_px']:
                    rec['max_residual_px'], rec['k_at_max'] = r, k
    return out


def hitting_bullets(pre_state, post_player):
    """Taisei clears enemy bullets when the player is hit, so the hit state (post-step snapshot of the hit
    decision) has none. Candidates are the bullets of the pre-step state of the hit decision advanced by one
    frame of their exported velocity; a hitting bullet's true ellipse is within HIT_TOL_PX of the player's
    swept segment pre -> post position. Returns (spawn_ids, (closest_distance, spawn_id), fallback_used)."""
    p0 = pre_state['player']
    d = sorted(((segment_distance(p0, post_player, dict(b, x=b['x'] + b['vx'], y=b['y'] + b['vy'])), b['spawn_id'])
                for b in pre_state['bullets']), key=lambda x: x)
    hits = [sid for dist, sid in d if dist <= HIT_TOL_PX]
    return hits, (d[0] if d else None), not hits


def velocity_export_check(states, hp, tol=0.5):
    """POST HOC, report only (added after the classification was known; does not enter it): over the
    enemy bullets present in both the pre-step state of the hit decision and the state before it, how many
    have exported velocity (0, 0) while their actual one-frame displacement is > tol px, and how often the
    exported previous_position gives the actual displacement (|(pos - prev_pos) - disp| <= 1e-3 px)."""
    prev = {b['spawn_id']: b for b in states[hp - 1]['bullets']}
    n = zero = zero_moving = prev_ok = exp_ok = 0
    for b in states[hp]['bullets']:
        a = prev.get(b['spawn_id'])
        if a is None:
            continue
        n += 1
        dx, dy = b['x'] - a['x'], b['y'] - a['y']
        if b['vx'] == 0 and b['vy'] == 0:
            zero += 1
            zero_moving += math.hypot(dx, dy) > tol
        prev_ok += math.hypot((b['x'] - b['px']) - dx, (b['y'] - b['py']) - dy) <= 1e-3
        exp_ok += math.hypot(a['vx'] - dx, a['vy'] - dy) <= 1e-3
    return {'n_bullets': n, 'zero_exported_velocity': zero, 'zero_velocity_but_moving': zero_moving,
            'pos_minus_previous_position_equals_displacement': prev_ok,
            'exported_velocity_t_minus_1_equals_displacement': exp_ok}


# ------------------------------------------------------------------ classification (pure)
def classify(probes, hitting_resid, n_probe=N_PROBE):
    """probes: {seed: [row, ...]} for the oracle seeds; each row has 'safe' (list of safe actions), 'm3',
    'm3_fatal'. Seeds with fewer than n_probe rows are not 'probed completely' and are ignored (reported).
    hitting_resid: list of max residuals of hitting bullets (all part-b seeds)."""
    complete = {s: rows for s, rows in probes.items() if len(rows) == n_probe}
    counts = {}
    for s, rows in probes.items():
        counts[str(s)] = {'probed': len(rows), 'empty_safe_set': sum(1 for r in rows if not r['safe']),
                          'safe_exists': sum(1 for r in rows if r['safe']),
                          'm3_fatal': sum(1 for r in rows if r['m3_fatal']),
                          'm3_fatal_while_safe_exists': sum(1 for r in rows if r['m3_fatal'] and r['safe']),
                          'e2_fatal': sum(1 for r in rows if r.get('e2_fatal')),
                          'complete': len(rows) == n_probe}
    if not complete:
        return 'INCONCLUSIVE', 'no oracle seed probed completely', counts
    if all(counts[str(s)]['empty_safe_set'] >= 10 for s in complete):
        return 'TRAPPED', 'oracle safe set empty at >= 10/20 probed decisions on every probed seed', counts
    nonlin = [r for r in hitting_resid if r is not None and r > RESID_PX]
    if nonlin:
        return 'NONLINEAR', f'hitting bullet max residual {max(nonlin):.3f} px > {RESID_PX} px within k <= {K_MAX}', counts
    if all(counts[str(s)]['safe_exists'] >= 10 and counts[str(s)]['m3_fatal'] >= 5 for s in complete):
        return 'SCORING', 'safe action at >= 10/20 and v3-m3 oracle-fatal at >= 5/20 on every probed seed', counts
    return 'MIXED', 'no rule matched', counts


TERMS = ('bullet_risk', 'laser_risk', 'wall', 'position', 'motion')


def dominant_term(terms_chosen, terms_alt):
    """terms are costs (score = -sum). Favour of the chosen action over the alternative per term =
    cost(alt) - cost(chosen); returns the term with the largest positive favour (None if none)."""
    fav = {k: terms_alt[k] - terms_chosen[k] for k in TERMS}
    pos = {k: v for k, v in fav.items() if v > 0}
    return (max(pos, key=pos.get) if pos else None), fav


# ------------------------------------------------------------------ native helpers
def score_terms(obs, raw, action, horizon=18):
    """v3-m3 cost terms for one action, recomputed with risk_aware_teacher's own helpers and constants
    (bullet risk = -score - other terms; checked >= -1e-6 by the caller)."""
    import risk_aware_teacher as rt
    from risk_aware_teacher import risk_aware_scores_geom
    s = risk_aware_scores_geom(obs, raw, MARGIN)[action]
    p = obs['player']
    px, py = float(p[0]) * rt.WIDTH, float(p[1]) * rt.HEIGHT
    boss = obs['boss']
    target_x = max(rt.LEFT, min(rt.RIGHT, px + float(boss[1]) * rt.WIDTH)) if boss[0] else rt.WIDTH / 2.0
    dx, dy = rt.DIRECTIONS[action % 9]
    norm = math.hypot(dx, dy) or 1.0
    speed = 2.5 if action >= 9 else 5.5
    vx, vy = speed * dx / norm, speed * dy / norm
    nx, ny = px + vx * horizon, py + vy * horizon
    wall = rt._wall_penalty(px, py, nx, ny, vx, vy)
    position = .022 * abs(max(rt.LEFT, min(rt.RIGHT, nx)) - target_x) + .016 * abs(max(rt.TOP, min(rt.BOTTOM, ny)) - 480.0)
    laser = 0.0
    for z in obs['lasers']:
        if len(z) < 4 or not z[3]:
            continue
        lx, ly = float(z[0]) * rt.WIDTH, float(z[1]) * rt.HEIGHT
        t = min(horizon, 8)
        sep = math.hypot(lx - vx * t, ly - vy * t)
        laser += 60.0 * math.exp(-max(0.0, sep - 30.0 * abs(float(z[2])) - 6.0) / 16.0)
    motion = .04 * (abs(dx) + abs(dy))
    bullet = -float(s) - wall - position - motion - laser
    return {'score': float(s), 'bullet_risk': bullet, 'laser_risk': laser, 'wall': wall,
            'position': position, 'motion': motion}


def snapshot_bullets(env):
    from native_rl.taisei_ffi import PROJECTILE_ENEMY
    st, arrays = env.prev
    p = st.player
    bl = [{'spawn_id': int(z.spawn_id), 'x': float(z.position.x), 'y': float(z.position.y),
           'px': float(z.previous_position.x), 'py': float(z.previous_position.y),
           'vx': float(z.velocity.x), 'vy': float(z.velocity.y), 'angle': float(z.angle),
           'sx': float(z.collision_size.x), 'sy': float(z.collision_size.y), 'flags': int(z.flags),
           'age': int(z.age_frames)} for z in arrays['projectiles'] if z.category == PROJECTILE_ENEMY]
    return {'frame': int(st.logical_frame), 'player': [float(p.position.x), float(p.position.y)],
            'alive': None, 'bullets': bl}


def m3_policy(env):
    import m36_teacher_geom as m36
    from risk_aware_teacher import risk_aware_scores_geom

    def pol(obs):
        return first_argmax([float(x) for x in risk_aware_scores_geom(obs, m36.raw_enemy_bullets(env, obs), MARGIN)])
    return pol


def make_env(a, max_frames):
    from native_rl.env import EnvConfig, TaiseiEnv
    return TaiseiEnv(EnvConfig(library_path=a.library, resource_path=a.resource_path, max_frames=max_frames, **TASK))


def check_seed(seed, allow_pipecheck=False):
    if allow_pipecheck and seed == PIPECHECK_SEED:
        return
    if seed in SEALED or seed in DEV_ALL or seed not in TRAIN_SEEDS + (SMOKE_SEED,):
        sys.exit(f'seed {seed} is not an M45 training seed')


# ------------------------------------------------------------------ child: rollout
def cmd_rollout(a):
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    import m36_teacher_geom as m36
    from risk_aware_teacher import risk_aware_scores, risk_aware_scores_geom
    check_seed(a.seed, allow_pipecheck=a.pipecheck)
    steps, buf, dump, holder = [], [], {}, {}
    state = {'hit': None}

    class SpyEnv(torch_ppo.TaiseiEnv):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            holder['env'] = self

        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            self._spy = obs
            buf.append(snapshot_bullets(self))
            return obs, info

        def step(self, action):
            obs = self._spy
            raw = m36.raw_enemy_bullets(self, obs)
            sc = [float(v) for v in risk_aware_scores_geom(obs, raw, MARGIN)]
            e2 = first_argmax([float(v) for v in risk_aware_scores(obs)])
            legacy = not isinstance(action, (tuple, list))
            move, skill = (int(action), 0) if legacy else (int(action[0]), int(action[1]))
            out = super().step(action)
            o2, info = out[0], out[4]
            i = len(steps)
            pre_alive, post_alive = bool(obs['skill_state'][0]), bool(o2['skill_state'][0])
            steps.append({'i': i, 'move': move, 'skill': skill, 'legacy': legacy, 'e2': e2, 'm3': first_argmax(sc),
                          'alive': pre_alive, 'post_alive': post_alive, 'invulnerable': bool(obs['player'][7]),
                          'pre_deaths': int(obs['deaths']), 'post_deaths': int(o2['deaths']),
                          'logical_frame': int(obs['logical_frame']), 'digest_after': int(info['digest']),
                          'scores': [round(v, 4) for v in sc], 'n_obs_active': len(raw),
                          'n_enemy': len(buf[-1]['bullets'])})
            buf.append(snapshot_bullets(self))
            if len(buf) > WINDOW + 3 and state['hit'] is None:
                buf.pop(0)
            if state['hit'] is None and pre_alive and not post_alive:
                state['hit'] = i
                dump['first_hit'] = i
                dump['states'] = list(buf)            # pre-step states i-60..i and the hit state (post of i)
                dump['first_index'] = i + 1 - (len(buf) - 1)
            self._spy = o2
            return out

    torch_ppo.TaiseiEnv = SpyEnv
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, max_frames=ROLLOUT_CAP, **TASK)
    reports = torch_ppo.evaluate(cfg, None, episodes=1, seed=a.seed, planner=m3_policy_lazy(holder))
    write_gz(a.out, steps)
    write_gz(a.report_out, reports)
    with gzip.open(a.dump_out, 'wt', encoding='utf-8') as f:
        f.write(json.dumps(dump, sort_keys=True))
    print(json.dumps({'seed': a.seed, 'decisions': len(steps), 'first_hit': state['hit'],
                      'alive_frames': reports[0]['alive_frames'], 'deaths': reports[0]['deaths']}))
    sys.stdout.flush()
    os._exit(0)


def m3_policy_lazy(holder):
    import m36_teacher_geom as m36
    from risk_aware_teacher import risk_aware_scores_geom

    def pol(obs):
        sc = risk_aware_scores_geom(obs, m36.raw_enemy_bullets(holder['env'], obs), MARGIN)
        return m36.label_of([float(x) for x in sc])
    return pol


def _act(r):
    return r['move'] if r.get('legacy') else (r['move'], r['skill'])


# ------------------------------------------------------------------ child: label (oracle)
def _policies(env):
    import m25_best_of_continuation as m25
    from risk_aware_teacher import risk_aware_action
    return {'teacher': risk_aware_action, 'student': m25.StudentPolicy(), 'k0': m3_policy(env)}


def cmd_label(a):
    import oracle_lookahead as ol
    import m33_stay_oracle_audit as m33
    import m36_teacher_geom as m36
    from risk_aware_teacher import risk_aware_scores_geom
    check_seed(a.seed)
    steps = read_gz(a.rollout)
    hit = next(r['i'] for r in steps if r['alive'] and not r['post_alive'])
    probe = set(range(hit - N_PROBE, hit))
    env = make_env(a, ROLLOUT_CAP)
    pol = _policies(env)
    obs, _ = env.reset(seed=a.seed)
    threads = ol.thread_count()
    rows, frames, cpu, stopped, replayed = [], 0, 0.0, False, 0
    worst = m33.WORST_PER_STATE
    for r in steps[:hit]:
        i = r['i']
        if i in probe and not stopped:
            if frames + worst > a.cap:
                stopped = True
            else:
                raw = m36.raw_enemy_bullets(env, obs)
                sc = [round(float(v), 4) for v in risk_aware_scores_geom(obs, raw, MARGIN)]
                if sc != r['scores'] or r['move'] != r['m3']:
                    raise RuntimeError(f'v3-m3 scores / move differ from the rollout at {i}')
                terms = {str(k): score_terms(obs, raw, k) for k in range(18)}
                oc, k0, fr, c = m33.label_state(env, obs, pol)
                frames += fr; cpu += c
                safe = [k for k in range(18) if oc[str(k)]['alive']]
                rows.append({'seed': a.seed, 'i': i, 'to_hit': hit - i, 'm3': r['m3'], 'e2': r['e2'],
                             'move': r['move'], 'safe': safe, 'm3_fatal': not oc[str(r['m3'])]['alive'],
                             'e2_fatal': not oc[str(r['e2'])]['alive'], 'outcomes': oc, 'k0': k0,
                             'terms': terms, 'scores': sc, 'lookahead_frames': fr})
        obs, _, _, _, info = env.step(_act(r))
        replayed += 1
        if int(info['digest']) != r['digest_after']:
            raise RuntimeError(f'replay digest mismatch after decision {i}')
    write_gz(a.out, rows)
    pathlib.Path(a.meta_out).write_text(json.dumps({
        'seed': a.seed, 'first_hit': hit, 'replayed_decisions': replayed, 'lookahead_frames': frames,
        'probed': len(rows), 'cap': a.cap, 'cap_hit': stopped, 'digests_match_rollout': True,
        'threads_at_start': threads, 'threads_after_policy_load': ol.thread_count(),
        'child_cpu_s': round(cpu, 2)}, sort_keys=True))
    print(json.dumps({'seed': a.seed, 'probed': len(rows), 'lookahead_frames': frames, 'cap_hit': stopped}))
    sys.stdout.flush()
    os._exit(0)


def cmd_fresh(a):
    import m33_stay_oracle_audit as m33
    check_seed(a.seed)
    steps = read_gz(a.rollout)
    env = make_env(a, ROLLOUT_CAP)
    pol = _policies(env)
    obs, _ = env.reset(seed=a.seed)
    for r in steps[:a.index]:
        obs, _, _, _, info = env.step(_act(r))
        if int(info['digest']) != r['digest_after']:
            raise RuntimeError('fresh replay digest mismatch')
    d0 = int(obs['deaths'])
    if a.continuation == 'k0':
        out = m33.continuation_early(env, obs, 0, d0, pol['k0'], k_hold=0)
    else:
        out = m33.continuation_early(env, obs, int(a.action), d0, pol[a.continuation])
    out.update({'seed': a.seed, 'i': a.index, 'continuation': a.continuation, 'action': a.action})
    with open(a.out, 'x', encoding='utf-8') as f:
        f.write(json.dumps(out, sort_keys=True)); f.flush(); os.fsync(f.fileno())
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def _run(cmd, log, env=None):
    t0 = time.time()
    with open(log, 'w') as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    return rc, round(time.time() - t0, 1)


def _nothreads_env(a):
    e = dict(os.environ)
    e['TAISEI_LOG_ASYNC'] = '0'
    e['LD_PRELOAD'] = a.nothreads
    return e


def cmd_pipecheck(a):
    out = pathlib.Path(a.out_dir) / 'pipecheck'
    out.mkdir(parents=True, exist_ok=False)
    pre = out / f'm3_{PIPECHECK_SEED}'
    rc, wall = _run([sys.executable, __file__, 'rollout', '--seed', str(PIPECHECK_SEED), '--pipecheck',
                     '--out', f'{pre}.steps.jsonl.gz', '--report-out', f'{pre}.report.jsonl.gz',
                     '--dump-out', f'{pre}.dump.json.gz'] + _lib(a), f'{pre}.log')
    rec = {'rc': rc, 'wall_s': wall, 'seed': PIPECHECK_SEED, 'cap': ROLLOUT_CAP}
    if rc == 0:
        mine = read_gz(f'{pre}.steps.jsonl.gz')
        ref = read_gz(ROOT / M37_EVAL / 's3_m3' / f'{PIPECHECK_SEED}.trace.jsonl.gz')[:len(mine)]
        rec.update(decisions=len(mine), first_hit=read_dump(f'{pre}.dump.json.gz').get('first_hit'),
                   ref_first_hit=first_hit_trace(ref),
                   actions_identical=[r['move'] for r in mine] == [r['movement_action'] for r in ref],
                   alive_identical=[r['post_alive'] for r in mine] == [r['post']['alive'] for r in ref],
                   e2_label_identical=[r['e2'] for r in mine] == [first_argmax(r['pre']['risk_scores']) for r in ref])
        rec['reproduced'] = bool(rec['actions_identical'] and rec['alive_identical'] and rec['e2_label_identical']
                                 and rec['first_hit'] == rec['ref_first_hit'])
    res = {'library_sha256': sha256(a.library), 'check': rec, 'reproduced': rec.get('reproduced', False),
           'decisions': rec.get('decisions', 0)}
    (out / 'pipecheck.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    print(json.dumps(res))


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    for d in ('rollouts', 'labels', 'fidelity'):
        (out / d).mkdir(parents=True, exist_ok=True)
    spent = json.loads((out / 'pipecheck' / 'pipecheck.json').read_text())['decisions']
    jobs = []
    # b1 rollouts (4 seeds, 2 in parallel)
    procs = []
    for s in TRAIN_SEEDS:
        pre = out / 'rollouts' / str(s)
        cmd = [sys.executable, __file__, 'rollout', '--seed', str(s), '--out', f'{pre}.steps.jsonl.gz',
               '--report-out', f'{pre}.report.jsonl.gz', '--dump-out', f'{pre}.dump.json.gz'] + _lib(a)
        procs.append((s, pre, cmd))
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(lambda p: (p[0], _run(p[2], f'{p[1]}.log')), procs))
    for s, (rc, wall) in res:
        n = len(read_gz(out / 'rollouts' / f'{s}.steps.jsonl.gz')) if rc == 0 else ROLLOUT_CAP
        spent += n
        jobs.append({'stage': 'rollout', 'seed': s, 'rc': rc, 'wall_s': wall, 'decisions': n})
    # b3 oracle labels: seed 47900 first, then 47901 capped at the remaining budget
    for s in ORACLE_SEEDS:
        steps_p = out / 'rollouts' / f'{s}.steps.jsonl.gz'
        steps = read_gz(steps_p)
        hit = next((r['i'] for r in steps if r['alive'] and not r['post_alive']), None)
        if hit is None:
            jobs.append({'stage': 'label', 'seed': s, 'skipped': 'no first hit'})
            continue
        cap = HARD_STOP - spent - hit - 4 * 1000   # reserve the replay and the fidelity budget
        if cap < 4440:
            jobs.append({'stage': 'label', 'seed': s, 'skipped': 'budget', 'cap': cap})
            continue
        pre = out / 'labels' / str(s)
        rc, wall = _run([sys.executable, __file__, 'label', '--seed', str(s), '--rollout', str(steps_p),
                         '--cap', str(cap), '--out', f'{pre}.labels.jsonl.gz', '--meta-out', f'{pre}.meta.json']
                        + _lib(a), f'{pre}.log', env=_nothreads_env(a))
        meta = json.loads(pathlib.Path(f'{pre}.meta.json').read_text()) if rc == 0 else {}
        n = meta.get('replayed_decisions', hit) + meta.get('lookahead_frames', 0)
        spent += n
        jobs.append({'stage': 'label', 'seed': s, 'rc': rc, 'wall_s': wall, 'cap': cap, 'decisions': n, **meta})
    # b4 fidelity: 4 continuations on seed 47900's probed states (fixed picks)
    lab = read_gz(out / 'labels' / '47900.labels.jsonl.gz')
    picks = []
    if lab:
        r0, r1 = lab[0], lab[-1]
        stu = next(((r, k) for r in reversed(lab) for k in range(18) if r['outcomes'][str(k)]['student'] is not None),
                   None)
        picks = [(r0, 'teacher', r0['m3']), (r1, 'teacher', r1['e2']), (r1, 'k0', 0)]
        picks.append((stu[0], 'student', stu[1]) if stu else (r0, 'teacher', r0['e2']))
    fid = []
    for j, (row, cont, act) in enumerate(picks):
        p = out / 'fidelity' / f'{j}_{cont}_{row["i"]}_{act}.json'
        rc, wall = _run([sys.executable, __file__, 'fresh', '--seed', '47900', '--rollout',
                         str(out / 'rollouts' / '47900.steps.jsonl.gz'), '--index', str(row['i']),
                         '--continuation', cont, '--action', str(act), '--out', str(p)] + _lib(a), f'{p}.log')
        ok = None
        if rc == 0:
            fr = json.loads(p.read_text())
            ref = row['k0'] if cont == 'k0' else row['outcomes'][str(act)][cont]
            ok = ref is not None and all(fr[k] == ref[k] for k in ('alive', 'death_frame', 'frames', 'digest_end',
                                                                   'digest_seq_sha256'))
            spent += row['i'] + fr['frames']
        fid.append({'i': row['i'], 'continuation': cont, 'action': act, 'rc': rc, 'agree': ok})
    (out / 'jobs.json').write_text(json.dumps({'jobs': jobs, 'fidelity': fid, 'spent': spent}, indent=2) + '\n')
    finalize(out)


def finalize(out, write=True):
    out = pathlib.Path(out)
    J = json.loads((out / 'jobs.json').read_text())
    pc = json.loads((out / 'pipecheck' / 'pipecheck.json').read_text())
    pa = part_a()
    seeds = {}
    hit_resid = []
    resid_by_class = {}
    for s in TRAIN_SEEDS:
        steps = read_gz(out / 'rollouts' / f'{s}.steps.jsonl.gz')
        rep = read_gz(out / 'rollouts' / f'{s}.report.jsonl.gz')[0]
        dump = read_dump(out / 'rollouts' / f'{s}.dump.json.gz')
        hit = dump.get('first_hit')
        rec = {'decisions': len(steps), 'first_hit': hit, 'alive_frames': rep['alive_frames'], 'deaths': rep['deaths']}
        if hit is not None:
            states = dump['states']
            hp = len(states) - 2                  # pre-step state of the hit decision (the hit state has 0 bullets)
            r_all = residuals(states, hp)
            hb, closest, fallback = hitting_bullets(states[hp], states[hp + 1]['player'])
            if fallback and closest:
                hb = [closest[1]]
            win = [r for r in steps if hit - WINDOW <= r['i'] <= hit]
            hs = states[hp]
            near24 = [b for b in hs['bullets'] if math.hypot(b['x'] - hs['player'][0], b['y'] - hs['player'][1]) <= HIT_NEAR_PX]
            rec.update({
                'hit_state_enemy_bullets': len(states[hp + 1]['bullets']),
                'pre_hit_player_px': hs['player'], 'post_hit_player_px': states[hp + 1]['player'],
                'n_enemy_bullets_at_hit_decision': len(hs['bullets']),
                'n_obs_active_slots_at_hit_decision': steps[hit]['n_obs_active'],
                'hitting_bullets': [{'spawn_id': sid, 'size': next(size_class(b) for b in hs['bullets'] if b['spawn_id'] == sid),
                                     'flags': next(b['flags'] for b in hs['bullets'] if b['spawn_id'] == sid),
                                     'max_residual_px': (r_all.get(sid) or {}).get('max_residual_px'),
                                     'k_at_max': (r_all.get(sid) or {}).get('k_at_max'),
                                     'in_near_set': sid in r_all} for sid in hb],
                'hitting_fallback_closest': fallback, 'closest_true_distance_px': closest[0] if closest else None,
                'bullets_within_24px_at_hit_decision': [
                    {'spawn_id': b['spawn_id'], 'size': size_class(b), 'flags': b['flags'], 'age': b['age'],
                     'speed_px': math.hypot(b['vx'], b['vy']),
                     'true_distance_px': true_distance(hs['player'][0], hs['player'][1], b)} for b in near24],
                'pre_hit_true_clearance_px': [round(min((true_distance(st['player'][0], st['player'][1], b)
                                                         for b in st['bullets']), default=float('inf')), 3)
                                              for st in states[max(0, hp - 20):hp + 1]],
                'stay_share_60': rate(sum(is_stay(r['move']) for r in win), len(win)),
                'differs_from_e2_60': rate(sum(r['move'] != r['e2'] for r in win), len(win)),
                'actions_60': [r['move'] for r in win],
                'n_near_bullets': len(r_all),
                'max_residual_near_px': max((v['max_residual_px'] for v in r_all.values()), default=None),
            })
            rec['velocity_export_check_post_hoc'] = velocity_export_check(states, hp)
            for v in r_all.values():
                c = resid_by_class.setdefault(v['size'], {'n': 0, 'max_residual_px': 0.0, 'n_over_3px': 0})
                c['n'] += 1
                c['max_residual_px'] = max(c['max_residual_px'], v['max_residual_px'])
                c['n_over_3px'] += v['max_residual_px'] > RESID_PX
            hit_resid += [h['max_residual_px'] for h in rec['hitting_bullets']]
        seeds[str(s)] = rec
    # prefix identity across part-b seeds and vs dev part a
    pref = {s: [(r['move'], r['post_alive']) for r in read_gz(out / 'rollouts' / f'{s}.steps.jsonl.gz')
                [:(seeds[str(s)]['first_hit'] or 0) + 1]] for s in TRAIN_SEEDS}
    devref = read_gz(ROOT / M37_EVAL / 's3_m3' / f'{DEV_SEEDS[0]}.trace.jsonl.gz')
    dev_pref = [(r['movement_action'], r['post']['alive']) for r in devref[:first_hit_trace(devref) + 1]]
    probes, dom, dom_detail = {}, {}, []
    for s in ORACLE_SEEDS:
        p = out / 'labels' / f'{s}.labels.jsonl.gz'
        rows = read_gz(p) if p.exists() else []
        probes[s] = rows
        for r in rows:
            if r['m3_fatal'] and r['safe']:
                tc = r['terms'][str(r['m3'])]
                alt = max(r['safe'], key=lambda k: r['terms'][str(k)]['score'])
                term, fav = dominant_term(tc, r['terms'][str(alt)])
                dom[term] = dom.get(term, 0) + 1
                dom_detail.append({'seed': s, 'i': r['i'], 'to_hit': r['to_hit'], 'm3': r['m3'], 'best_safe': alt,
                                   'score_gap': tc['score'] - r['terms'][str(alt)]['score'], 'favour': fav,
                                   'dominant': term})
    cls, why, counts = classify(probes, hit_resid)
    fid = J['fidelity']
    valid = bool(pc['reproduced'] and pa['complete'] and all(f['agree'] for f in fid) and fid
                 and all(j.get('rc', 0) == 0 for j in J['jobs'] if 'skipped' not in j))
    if not valid:
        cls, why = 'INCONCLUSIVE', 'validity check failed (pipeline / fidelity / job rc)'
    probe_tbl = {str(s): [{'i': r['i'], 'to_hit': r['to_hit'], 'm3': r['m3'], 'e2': r['e2'], 'safe': r['safe'],
                           'm3_fatal': r['m3_fatal'], 'e2_fatal': r['e2_fatal'],
                           'k0_v3m3_hit': not r['k0']['alive'], 'k0_death_frame': r['k0']['death_frame'],
                           'lookahead_frames': r['lookahead_frames']} for r in rows] for s, rows in probes.items()}
    result = {
        'task': TASK_ID, 'preregistration': PREREGISTRATION, 'classification': cls, 'reason': why,
        'counts': counts, 'valid': valid, 'pipecheck': pc, 'part_a': pa, 'part_b': seeds,
        'residuals_by_size_class': resid_by_class, 'hitting_bullet_max_residuals_px': hit_resid,
        'prefix_identical_part_b_seeds': all(pref[s] == pref[TRAIN_SEEDS[0]] for s in TRAIN_SEEDS),
        'prefix_identical_part_b_vs_dev': pref[TRAIN_SEEDS[0]] == dev_pref,
        'probes': probe_tbl, 'scoring_dominant_terms': dom, 'scoring_detail': dom_detail,
        'rule3_scoring_conditions_also_met': bool(probes) and all(
            counts[str(s)]['safe_exists'] >= 10 and counts[str(s)]['m3_fatal'] >= 5
            for s in probes if counts[str(s)]['complete']),
        'fidelity': fid, 'jobs': J['jobs'], 'decisions_total': J['spent'], 'hard_stop': HARD_STOP,
    }
    if write:
        (out / 'result.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    return result


def cmd_recompute(a):
    out = pathlib.Path(a.out_dir)
    old = json.loads((out / 'result.json').read_text())
    new = json.loads(json.dumps(finalize(out, write=False), sort_keys=True))
    print(json.dumps({'recompute_identical': old == new}))
    return 0 if old == new else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('pipecheck', 'rollout', 'label', 'fresh', 'run'):
        p = sub.add_parser(name)
        p.add_argument('--library', required=True)
        p.add_argument('--resource-path')
        if name in ('pipecheck', 'run'):
            p.add_argument('--out-dir', required=True)
        if name == 'run':
            p.add_argument('--nothreads', required=True)
            p.add_argument('--jobs', type=int, default=2)
        if name in ('rollout', 'label', 'fresh'):
            p.add_argument('--seed', type=int, required=True)
        if name == 'rollout':
            p.add_argument('--pipecheck', action='store_true')
            p.add_argument('--out', required=True); p.add_argument('--report-out', required=True)
            p.add_argument('--dump-out', required=True)
        if name == 'label':
            p.add_argument('--rollout', required=True); p.add_argument('--cap', type=int, required=True)
            p.add_argument('--out', required=True); p.add_argument('--meta-out', required=True)
        if name == 'fresh':
            p.add_argument('--rollout', required=True); p.add_argument('--index', type=int, required=True)
            p.add_argument('--continuation', required=True); p.add_argument('--action', type=int, required=True)
            p.add_argument('--out', required=True)
    for name in ('finalize', 'recompute'):
        p = sub.add_parser(name)
        p.add_argument('--out-dir', required=True)
    p = sub.add_parser('partA')
    a = ap.parse_args(argv)
    if a.cmd == 'partA':
        print(json.dumps({k: v for k, v in part_a().items() if k != 'seeds'}, indent=2))
        return 0
    if a.cmd == 'finalize':
        finalize(a.out_dir)
        return 0
    return {'pipecheck': cmd_pipecheck, 'rollout': cmd_rollout, 'label': cmd_label, 'fresh': cmd_fresh,
            'run': cmd_run, 'recompute': cmd_recompute}[a.cmd](a) or 0


if __name__ == '__main__':
    sys.exit(main())
