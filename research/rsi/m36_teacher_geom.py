#!/usr/bin/env python3
"""M36 (brief 2026-11-30-c): teacher v3 candidate -- true collision geometry, scored by the oracle.

Measurement only (no training). Teacher variants (labels = first maximum of the 18 scores):
  e2   the E2 risk teacher (risk_aware_teacher.risk_aware_scores, unchanged);
  m0 / m3 / m6   risk_aware_teacher.risk_aware_scores_geom with margin 0 / 3 / 6 px: E2 scoring with only
       the per-bullet clearance changed to the distance from the player point to the bullet's true
       collision ellipse (semi-axes 0.5 * collision_size, rotated by angle + pi/2; raw FFI snapshot) minus
       the margin. PRIMARY = m3 (fixed a priori); m0 and m6 are report-only.
Oracle: M25_BESTOF_H120 (K = 8 hold, H = 120, continuations {E2 teacher, E13 ORACLE-48500 student masked
argmax}, hit = alive_drop). The oracle's safe set does not depend on the teacher variant being scored.

Set A: M16's 200 audit states (training seeds 47000-47003, E8 child-48600 rollouts replayed single-threaded,
       every digest and E2 score checked against M16 pass 1). Outcomes: committed M19 teacher-continuation +
       M25 student-continuation H = 120 outcomes (no new lookahead). K = 0 E2 reference = committed M19.
Set B: held-out, 200 states by the M16 protocol (oracle_lookahead.select_states, anchor 'hit', 100 pre-hit +
       100 uniform vulnerable) on TEACHER-driven (E2, mask off) pass-1 rollouts of seeds 47004-47007 (brief);
       full 18-action best-of outcomes: BOTH continuations for all 18 actions (not lazy), each stopping at its
       first hit (alive / death_frame unchanged by the early stop; m33.continuation_early).
K = 0 reference (both sets): each variant acting as the policy from t = 1 for 120 frames (not alive at
       H = 120 counts as hit, as M19/M25's committed E2 reference).
Report-only: the m3 teacher as a policy on dev seeds 42152-42159 (deterministic, mask off), mean alive
       frames vs E2's committed 6978.125 (E11 references, T-20261128-83). Never used to choose anything.

Preregistered criteria (primary m3; rates over states with a non-empty best-of safe set):
  SUPPORTED  on BOTH sets: prehit_fatal(m3) <= 0.75 * prehit_fatal(e2) AND uniform_fatal(m3) <=
             uniform_fatal(e2) + 0.02 AND k0_prehit_hit(m3) <= k0_prehit_hit(e2).
  FALSIFIED  on set B: prehit_fatal(m3) >= prehit_fatal(e2).
  otherwise INDETERMINATE; any validity failure (replay / score / fidelity / identity mismatch, incomplete
  states, hard stop) -> INDETERMINATE. m0 / m6 passing where m3 does not is reported as post-hoc only.

Modes: run / precheck (orchestration), rollout_b / label_a / label_b / fresh / forkcheck / devref (children),
finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
import oracle_lookahead as ol  # noqa: E402
import m19_oracle_horizon as m19  # noqa: E402
import m25_best_of_continuation as m25  # noqa: E402
import m33_stay_oracle_audit as m33  # noqa: E402

TASK_ID = 'M36'
PREREGISTRATION = 'T-20261128-132'
CONFIG_NAME = m25.FUTURE_CONFIG   # 'M25_BESTOF_H120'
REF16, REF19 = m25.REF16, m25.REF19
REF25 = 'research/rsi/evidence/m25_best_of_continuation_20261130'
H, K_HOLD, HIT_RULE = m25.H, m25.K_HOLD, m25.HIT_RULE      # 120, 8, alive_drop
VARIANTS = ('e2', 'm0', 'm3', 'm6')
MARGINS = {'m0': 0.0, 'm3': 3.0, 'm6': 6.0}
PRIMARY = 'm3'
SEEDS_A = tuple(ol.TRAIN_SEEDS)                 # 47000-47003
SEEDS_B = (47004, 47005, 47006, 47007)
DEV_SEEDS = tuple(range(42152, 42160))           # report-only m3 reference
E2_DEV_MEAN = 6978.125                           # E11 references (T-20261128-83; e15_ppo_action_repeat.py)
SEALED = set(range(43000, 43100))
DEV_ALL = set(range(42152, 42168))
SELECT_SEED_B = 3636
FIDELITY_SEED = 3637
N_FID_EACH = 4                                   # teacher / student / k0_m3 continuations
N_FID_B = 6                                      # post-run set-B fork-vs-fresh pairs (2 teacher, 2 student, 2 k0_m3)
N_IDENTITY_STATES, IDENTITY_SEED = 2, 3638       # precheck: fork outcomes == committed M19 / M25 outcomes
HARD_STOP = 1_500_000
ATTEMPT1_BOUND = 50_000          # failed attempt 1 (double-rounding bug in the E2 score check, aborted after 5.2 s): upper bound charged
SUPPORT_RATIO, UNIFORM_SLACK = 0.75, 0.02
FID_KEYS = m33.FID_KEYS
MAX_EPISODE = ol.TASK['max_frames']


# ------------------------------------------------------------------ pure helpers (tested)
def check_seed(seed, allowed):
    if seed in SEALED or (seed in DEV_ALL and allowed != DEV_SEEDS) or seed not in allowed:
        raise SystemExit(f'seed {seed} not allowed here')


def label_of(scores):
    return ol.first_argmax(scores)


def rate(n, d):
    return ol.rate(n, d)


def variant_metrics(states, v):
    """states: dicts with 'stratum', 'safe' (best-of safe set), 'labels' {v: a}, 'k0_hit' {v: bool}."""
    out = {}
    for name, sel in (('pre_hit', [s for s in states if s['stratum'] == 'pre_hit']),
                      ('uniform', [s for s in states if s['stratum'] == 'uniform']), ('all', states)):
        den = [s for s in sel if s['safe']]
        fatal = [s for s in den if s['labels'][v] not in s['safe']]
        out[name] = {'states': len(sel), 'nonempty_safe_set': len(den), 'label_oracle_fatal': len(fatal),
                     'label_oracle_fatal_rate': rate(len(fatal), len(den)),
                     'fatal_labels_that_are_stays': sum(ol.is_stay(s['labels'][v]) for s in fatal),
                     'k0_hit': sum(bool(s['k0_hit'][v]) for s in sel), 'k0_hit_rate': rate(sum(bool(s['k0_hit'][v]) for s in sel), len(sel)),
                     'label_stay_share': rate(sum(ol.is_stay(s['labels'][v]) for s in sel), len(sel)),
                     'label_change_vs_e2': sum(s['labels'][v] != s['labels']['e2'] for s in sel),
                     'label_change_rate_vs_e2': rate(sum(s['labels'][v] != s['labels']['e2'] for s in sel), len(sel)),
                     'label_is_oracle_label': sum(s['labels'][v] == s['oracle_label'] for s in sel)}
    return out


def set_metrics(states):
    m = {v: variant_metrics(states, v) for v in VARIANTS}
    m['_set'] = {'states': len(states), 'empty_safe_set': sum(not s['safe'] for s in states),
                 'empty_safe_set_pre_hit': sum(not s['safe'] for s in states if s['stratum'] == 'pre_hit'),
                 'mean_safe_set_size': rate(sum(len(s['safe']) for s in states), len(states))}
    return m


def passes_support(m, v, ref='e2'):
    a, b = m[v], m[ref]
    pf, pe = a['pre_hit']['label_oracle_fatal_rate'], b['pre_hit']['label_oracle_fatal_rate']
    uf, ue = a['uniform']['label_oracle_fatal_rate'], b['uniform']['label_oracle_fatal_rate']
    kf, ke = a['pre_hit']['k0_hit_rate'], b['pre_hit']['k0_hit_rate']
    if None in (pf, pe, uf, ue, kf, ke):
        return None
    return {'prehit_fatal': pf <= SUPPORT_RATIO * pe, 'uniform_fatal': uf <= ue + UNIFORM_SLACK,
            'k0_prehit': kf <= ke}


def h36_verdict(ma, mb, valid, v=PRIMARY):
    if not valid:
        return 'INDETERMINATE'
    pa, pb = passes_support(ma, v), passes_support(mb, v)
    if pa is None or pb is None:
        return 'INDETERMINATE'
    if all(pa.values()) and all(pb.values()):
        return 'SUPPORTED'
    if mb[v]['pre_hit']['label_oracle_fatal_rate'] >= mb['e2']['pre_hit']['label_oracle_fatal_rate']:
        return 'FALSIFIED'
    return 'INDETERMINATE'


def worst_case(n_a_replay, n_b_states=200, n_a_states=200, fid_prefix=0):
    """Preregistered worst case (decisions = simulator frames, incl. lookahead and fresh replays)."""
    return {'set_a_replay': n_a_replay, 'set_a_k0': n_a_states * 3 * H,
            'set_b_pass1': len(SEEDS_B) * MAX_EPISODE, 'set_b_replay': len(SEEDS_B) * MAX_EPISODE,
            'set_b_lookahead': n_b_states * 18 * 2 * H, 'set_b_k0': n_b_states * 4 * H,
            'dev_reference_m3': len(DEV_SEEDS) * MAX_EPISODE, 'fidelity_b_fresh': N_FID_B * (MAX_EPISODE + H),
            'precheck_before_prereg': fid_prefix}


# ------------------------------------------------------------------ native helpers
def raw_enemy_bullets(env, obs):
    """(angle, collision_size.x, collision_size.y) of the enemy bullets in obs['bullets'] order, from the
    raw FFI snapshot env.prev, replicating TaiseiEnv._observe's selection/sort exactly; fail closed if the
    relative positions do not equal the obs slots bit for bit."""
    from native_rl.taisei_ffi import PROJECTILE_ENEMY
    st, arrays = env.prev
    p = st.player
    px, py = p.position.x, p.position.y
    threats = []
    for z in arrays["projectiles"]:
        if z.category != PROJECTILE_ENEMY:
            continue
        dx, dy = z.position.x - px, z.position.y - py
        vx, vy = z.velocity.x - p.velocity.x, z.velocity.y - p.velocity.y
        v2 = vx * vx + vy * vy
        t = min(30.0, max(0.0, -(dx * vx + dy * vy) / v2)) if v2 > 1e-9 else 0.0
        threats.append((math.hypot(dx + vx * t, dy + vy * t), math.hypot(dx, dy), z))
    threats.sort(key=lambda x: (x[0], x[1]))
    raw = []
    for k, (_, __, z) in enumerate(threats[:env.cfg.max_projectiles]):
        b = obs['bullets'][k]
        if b[0] != (z.position.x - px) / 480 or b[1] != (z.position.y - py) / 560 or not b[6]:
            raise RuntimeError('raw snapshot does not align with obs bullets')
        raw.append((float(z.angle), float(z.collision_size.x), float(z.collision_size.y)))
    if sum(1 for b in obs['bullets'] if len(b) >= 7 and b[6]) != len(raw):
        raise RuntimeError('active obs bullet count differs from the raw selection')
    return raw


def variant_scores(env, obs, v):
    from risk_aware_teacher import risk_aware_scores, risk_aware_scores_geom
    if v == 'e2':
        return [float(x) for x in risk_aware_scores(obs)]
    return [float(x) for x in risk_aware_scores_geom(obs, raw_enemy_bullets(env, obs), MARGINS[v])]


class VariantPolicy:
    """Teacher variant as a policy (first maximum); geometry variants read env.prev (same env object)."""

    def __init__(self, env, v):
        self.env, self.v = env, v

    def __call__(self, obs):
        return label_of(variant_scores(self.env, obs, self.v))


def run_spec(env, obs, spec, student):
    """One continuation in the current process (call inside a fork child or a fresh process)."""
    from risk_aware_teacher import risk_aware_action
    d0 = int(obs['deaths'])
    c = spec['continuation']
    if c == 'teacher':
        return m33.continuation_early(env, obs, int(spec['action']), d0, risk_aware_action)
    if c == 'student':
        return m33.continuation_early(env, obs, int(spec['action']), d0, student)
    if c.startswith('k0_'):
        return m33.continuation_early(env, obs, 0, d0, VariantPolicy(env, c[3:]), k_hold=0)
    raise ValueError(c)


def fork_spec(env, obs, spec, student):
    return m33.fork_one(env, obs, lambda e, o: run_spec(e, o, spec, student))


def state_scores(env, obs):
    sc = {v: variant_scores(env, obs, v) for v in VARIANTS}
    e2_check = [round(x, 4) for x in sc['e2']]   # pass-1 rounding applied to the UNROUNDED scores (attempt-1 fix)
    return {'scores': {v: [round(x, 6) for x in sc[v]] for v in VARIANTS}, 'labels': {v: label_of(sc[v]) for v in VARIANTS},
            '_e2_check': e2_check}


# ------------------------------------------------------------------ child modes
def cmd_label_a(a):
    """Set A: replay M16 pass 1 (digests + E2 scores checked), geometry labels + K0 m0/m3/m6 by fork."""
    check_seed(a.seed, SEEDS_A)
    steps = ol.read_gz(ROOT / REF16 / f'rollouts/{a.seed}.steps.jsonl.gz')
    audit = {r['i']: r for r in ol.read_gz(ROOT / REF16 / f'labels/{a.seed}.audit.jsonl.gz')}
    env = ol.make_env(a)
    obs, _ = env.reset(seed=a.seed)
    threads = ol.thread_count()
    rows, frames, cpu = [], 0, 0.0
    for r in steps:
        i = r['i']
        if i in audit:
            ss = state_scores(env, obs)
            if ss.pop('_e2_check') != r['scores'] or ss['labels']['e2'] != audit[i]['teacher']:
                raise RuntimeError(f'E2 scores/label differ from M16 pass 1 at {i}')
            k0 = {}
            for v in ('m0', 'm3', 'm6'):
                o, c = fork_spec(env, obs, {'continuation': f'k0_{v}', 'action': 0}, None)
                k0[v] = o; frames += o['frames']; cpu += c
            rows.append({'set': 'A', 'seed': a.seed, 'i': i, **ss, 'k0': k0})
        obs, _, _, _, info = env.step((r['move'], r['skill']))
        if int(info['digest']) != r['digest_after']:
            raise RuntimeError(f'replay mismatch: digest after decision {i}')
    ol.write_gz(a.out, rows)
    pathlib.Path(a.meta_out).write_text(json.dumps({
        'seed': a.seed, 'replayed_decisions': len(steps), 'lookahead_frames': frames, 'labelled': len(rows),
        'digests_match_m16_pass1': True, 'e2_scores_match_m16': True, 'threads_at_start': threads,
        'threads_end': ol.thread_count(), 'child_cpu_s': round(cpu, 2)}, sort_keys=True))
    print(json.dumps({'set': 'A', 'seed': a.seed, 'labelled': len(rows), 'lookahead_frames': frames}))


def cmd_rollout_b(a):
    """Set B pass 1: the E2 teacher (deterministic, unmasked, skill NONE) from reset, max 10,000 frames."""
    from native_rl.taisei_ffi import STATUS_RUNNING
    from risk_aware_teacher import risk_aware_scores
    check_seed(a.seed, SEEDS_B)
    env = ol.make_env(a)
    obs, _ = env.reset(seed=a.seed)
    steps, alive_frames = [], 0
    while True:
        sc = [float(v) for v in risk_aware_scores(obs)]
        move = label_of(sc)
        p = obs['player']
        o2, _, term, trunc, info = env.step((move, 0))
        steps.append({'i': len(steps), 'move': move, 'skill': 0, 'alive': bool(obs['skill_state'][0]),
                      'invulnerable': bool(p[7]), 'pre_deaths': int(obs['deaths']), 'post_deaths': int(o2['deaths']),
                      'logical_frame': int(obs['logical_frame']), 'scores': [round(v, 4) for v in sc],
                      'teacher': move, 'digest_after': int(info['digest'])})
        alive_frames += int(bool(o2['skill_state'][0]))
        obs = o2
        if term or trunc or info['status'] != STATUS_RUNNING:
            break
    ol.write_gz(a.out, steps)
    rep = {'seed': a.seed, 'decisions': len(steps), 'alive_frames': alive_frames, 'deaths': int(obs['deaths']),
           'status': int(obs['status']), 'hits': len(ol.hit_decisions(steps, 'hit'))}
    pathlib.Path(a.report_out).write_text(json.dumps(rep, sort_keys=True))
    print(json.dumps(rep))


def cmd_label_b(a):
    """Set B: replay pass 1 (digests checked), at selected states variant labels, full 18-action outcomes for
    both continuations (fork per continuation) and K0 for all four variants."""
    check_seed(a.seed, SEEDS_B)
    steps = ol.read_gz(a.rollout)
    sel = {d['i']: d for d in json.loads(pathlib.Path(a.states).read_text()) if d['seed'] == a.seed}
    student = m25.StudentPolicy()
    env = ol.make_env(a)
    obs, _ = env.reset(seed=a.seed)
    threads = ol.thread_count()
    rows, frames, cpu, t0 = [], 0, 0.0, time.time()
    for r in steps:
        i = r['i']
        if i in sel:
            ss = state_scores(env, obs)
            if ss.pop('_e2_check') != r['scores']:
                raise RuntimeError(f'E2 scores differ from pass 1 at {i}')
            outcomes = {}
            for act in range(18):
                t, c1 = fork_spec(env, obs, {'continuation': 'teacher', 'action': act}, student)
                s, c2 = fork_spec(env, obs, {'continuation': 'student', 'action': act}, student)
                b = m25.best_of(t, s)
                outcomes[str(act)] = {'alive': b['alive'], 'death_frame': b['death_frame'], 'witness': b['witness'],
                                      'teacher': t, 'student': s}
                frames += t['frames'] + s['frames']; cpu += c1 + c2
            k0 = {}
            for v in VARIANTS:
                o, c = fork_spec(env, obs, {'continuation': f'k0_{v}', 'action': 0}, student)
                k0[v] = o; frames += o['frames']; cpu += c
            rows.append({'set': 'B', 'seed': a.seed, 'i': i, 'stratum': sel[i]['stratum'],
                         'pre_hit': sel[i]['in_pre_hit_window'], **ss, 'outcomes': outcomes, 'k0': k0})
        obs, _, _, _, info = env.step((r['move'], r['skill']))
        if int(info['digest']) != r['digest_after']:
            raise RuntimeError(f'replay mismatch: digest after decision {i}')
    ol.write_gz(a.out, rows)
    pathlib.Path(a.meta_out).write_text(json.dumps({
        'seed': a.seed, 'replayed_decisions': len(steps), 'lookahead_frames': frames, 'selected': len(sel),
        'labelled': len(rows), 'digests_match_pass1': True, 'threads_at_start': threads,
        'threads_after_student_load': ol.thread_count(), 'child_cpu_s': round(cpu, 2),
        'wall_s': round(time.time() - t0, 1)}, sort_keys=True))
    print(json.dumps({'set': 'B', 'seed': a.seed, 'labelled': len(rows), 'lookahead_frames': frames}))


def _steps_for(set_name, seed, out=None):
    if set_name == 'A':
        return ol.read_gz(ROOT / REF16 / f'rollouts/{seed}.steps.jsonl.gz')
    return ol.read_gz(pathlib.Path(out) / f'rollouts/{seed}.steps.jsonl.gz')


def cmd_forkcheck(a):
    """Precheck child (single-threaded): fork the given specs at set-A states (one seed)."""
    specs = [s for s in json.loads(pathlib.Path(a.specs).read_text()) if s['seed'] == a.seed]
    steps = _steps_for('A', a.seed)
    student = m25.StudentPolicy()
    env = ol.make_env(a)
    obs, _ = env.reset(seed=a.seed)
    want = {}
    for s in specs:
        want.setdefault(s['i'], []).append(s)
    res, frames = [], 0
    for r in steps:
        for s in want.get(r['i'], []):
            o, _ = fork_spec(env, obs, s, student)
            frames += o['frames']
            res.append({**s, 'fork': o})
        obs, _, _, _, info = env.step((r['move'], r['skill']))
        if int(info['digest']) != r['digest_after']:
            raise RuntimeError('replay mismatch')
    pathlib.Path(a.out).write_text(json.dumps({'rows': res, 'replayed': len(steps), 'frames': frames,
                                               'threads': ol.thread_count()}, sort_keys=True))


def cmd_fresh(a):
    """Fresh normal (multi-threaded) process: replay to (set, seed, i) and run one continuation."""
    steps = _steps_for(a.set, a.seed, a.out_dir)
    student = m25.StudentPolicy() if a.continuation == 'student' else None
    env = ol.make_env(a)
    obs = ol.replay_to(env, a.seed, steps, a.index)
    out = run_spec(env, obs, {'continuation': a.continuation, 'action': a.action}, student)
    out.update({'set': a.set, 'seed': a.seed, 'i': a.index, 'continuation': a.continuation, 'action': a.action})
    with open(a.out, 'x', encoding='utf-8') as f:
        f.write(json.dumps(out, sort_keys=True))
        f.flush()
        os.fsync(f.fileno())
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)  # as oracle_lookahead.cmd_fidelity: skip the racy multi-threaded native teardown


def cmd_devref(a):
    """Report only: a teacher variant as the policy on one dev seed (deterministic, mask off, skill NONE)."""
    from native_rl.taisei_ffi import STATUS_RUNNING
    check_seed(a.seed, DEV_SEEDS)
    env = ol.make_env(a)
    obs, _ = env.reset(seed=a.seed)
    pol = VariantPolicy(env, a.variant)
    frames = alive = 0
    while True:
        obs, _, term, trunc, info = env.step((pol(obs), 0))
        frames += 1
        alive += int(bool(obs['skill_state'][0]))
        if term or trunc or info['status'] != STATUS_RUNNING:
            break
    rep = {'variant': a.variant, 'seed': a.seed, 'frames': frames, 'alive_frames': alive,
           'deaths': int(obs['deaths']), 'status': int(obs['status']), 'bombs_used': int(obs['bombs_used'])}
    pathlib.Path(a.out).write_text(json.dumps(rep, sort_keys=True))
    print(json.dumps(rep))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def m16_audit():
    return [r for s in SEEDS_A for r in ol.read_gz(ROOT / REF16 / f'labels/{s}.audit.jsonl.gz')]


def select_precheck(rng_seed=FIDELITY_SEED):
    """12 fork-vs-fresh specs on set-A states (4 teacher, 4 student, 4 k0_m3) + identity states."""
    rng = random.Random(rng_seed)
    keys = sorted((d['seed'], d['i']) for d in m16_audit())
    pick = rng.sample(keys, 3 * N_FID_EACH)
    specs = []
    for n, (s, i) in enumerate(pick):
        c = ('teacher', 'student', 'k0_m3')[n // N_FID_EACH]
        specs.append({'set': 'A', 'seed': s, 'i': i, 'continuation': c, 'action': 0 if c == 'k0_m3' else rng.randrange(18)})
    ident = random.Random(IDENTITY_SEED).sample(keys, N_IDENTITY_STATES)
    for s, i in sorted(ident):
        for act in range(18):
            specs.append({'set': 'A', 'seed': s, 'i': i, 'continuation': 'teacher', 'action': act, 'identity': True})
            specs.append({'set': 'A', 'seed': s, 'i': i, 'continuation': 'student', 'action': act, 'identity': True})
    return specs


def committed_outcome(seed, i, cont, act):
    if cont == 'teacher':
        rows = ol.read_gz(ROOT / REF19 / f'labels/{seed}.h120.jsonl.gz')
        return next(r for r in rows if r['i'] == i)['outcomes_h120'][str(act)]
    rows = ol.read_gz(ROOT / REF25 / f'labels/{seed}.student_h120.jsonl.gz')
    return next(r for r in rows if r['i'] == i)['student_h120'][str(act)]


def cmd_precheck(a):
    """Engineering checks before preregistration: (1) 12 fork-vs-fresh pairs on set-A states; (2) identity of
    the early-stop fork continuations with committed M19 / M25 H = 120 outcomes (alive, death_frame) on 2
    states x 18 actions x 2 continuations."""
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    specs = select_precheck()
    (out / 'precheck_specs.json').write_text(json.dumps(specs, indent=1, sort_keys=True))
    meta = {'jobs': []}
    ol.run_jobs([(f'forkcheck_{s}', [sys.executable, __file__, 'forkcheck', '--seed', str(s), '--specs',
                                     str(out / 'precheck_specs.json'), '--out', str(out / f'fork_{s}.json')] + _lib(a))
                 for s in sorted({x['seed'] for x in specs})], os.cpu_count() or 1, meta, extra_env=ol.label_env(a))
    fork = {}
    for s in sorted({x['seed'] for x in specs}):
        d = json.loads((out / f'fork_{s}.json').read_text())
        if d['threads'] != 1:
            raise RuntimeError('fork parent not single-threaded')
        for r in d['rows']:
            fork[(r['seed'], r['i'], r['continuation'], r['action'], bool(r.get('identity')))] = r['fork']
    rows, dec = [], sum(json.loads((out / f'fork_{s}.json').read_text())['replayed'] for s in {x['seed'] for x in specs})
    dec += sum(v['frames'] for v in fork.values())
    fjobs = []
    for f in [s for s in specs if not s.get('identity')]:
        name = f"{f['seed']}_{f['i']}_{f['continuation']}{f['action']}"
        fjobs.append((f'fresh_{name}', [sys.executable, __file__, 'fresh', '--set', 'A', '--seed', str(f['seed']),
                                         '--index', str(f['i']), '--continuation', f['continuation'],
                                         '--action', str(f['action']), '--out', str(out / f'fresh_{name}.json')] + _lib(a)))
    ol.run_jobs(fjobs, os.cpu_count() or 1, meta)
    for f in [s for s in specs if not s.get('identity')]:
        name = f"{f['seed']}_{f['i']}_{f['continuation']}{f['action']}"
        fr = json.loads((out / f'fresh_{name}.json').read_text())
        fk = fork[(f['seed'], f['i'], f['continuation'], f['action'], False)]
        dec += f['i'] + fr['frames']
        rows.append({**f, 'match': all(fk[k] == fr[k] for k in FID_KEYS), 'fork': {k: fk[k] for k in FID_KEYS},
                     'fresh': {k: fr[k] for k in FID_KEYS}})
    ident = []
    for f in [s for s in specs if s.get('identity')]:
        fk = fork[(f['seed'], f['i'], f['continuation'], f['action'], True)]
        cm = committed_outcome(f['seed'], f['i'], f['continuation'], f['action'])
        ident.append({**f, 'match': fk['alive'] == cm['alive'] and fk['death_frame'] == cm['death_frame']})
    res = {'fidelity': {'pairs': len(rows), 'mismatches': sum(not r['match'] for r in rows),
                        'pass': len(rows) == 3 * N_FID_EACH and all(r['match'] for r in rows), 'rows': rows},
           'identity': {'outcomes': len(ident), 'mismatches': sum(not r['match'] for r in ident),
                        'pass': bool(ident) and all(r['match'] for r in ident)},
           'decisions': dec, 'jobs': meta['jobs']}
    (out / 'precheck.json').write_text(json.dumps(res, indent=1, sort_keys=True))
    ol.write_manifest(out)
    print(json.dumps({k: (v['pass'] if isinstance(v, dict) and 'pass' in v else v) for k, v in res.items() if k != 'jobs'}))


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    pre = json.loads((out / 'checks/precheck.json').read_text())   # engineering checks, before preregistration
    if not (pre['fidelity']['pass'] and pre['identity']['pass']):
        raise SystemExit('precheck failed: do not run')
    for d in ('labels_a', 'rollouts', 'labels_b', 'devref', 'fidelity_b'):
        (out / d).mkdir()
    nproc = os.cpu_count() or 1
    base = [sys.executable, __file__]
    lib = _lib(a)
    n_a_replay = sum(len(_steps_for('A', s)) for s in SEEDS_A)
    wc = worst_case(n_a_replay, fid_prefix=pre['decisions'])
    wc['failed_attempt1_upper_bound'] = ATTEMPT1_BOUND
    meta = {'provenance': provenance(a), 'jobs': [], 'nproc': nproc, 'worst_case': wc,
            'worst_case_total': sum(wc.values()), 'hard_stop': HARD_STOP,
            'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    try:
        if meta['worst_case_total'] > HARD_STOP:
            raise RuntimeError('worst case exceeds the preregistered hard stop')
        ol.run_jobs([(f'label_a_{s}', base + ['label_a', '--seed', str(s), '--out', str(out / f'labels_a/{s}.jsonl.gz'),
                                              '--meta-out', str(out / f'labels_a/{s}.meta.json')] + lib) for s in SEEDS_A] +
                    [(f'rollout_b_{s}', base + ['rollout_b', '--seed', str(s), '--out', str(out / f'rollouts/{s}.steps.jsonl.gz'),
                                                '--report-out', str(out / f'rollouts/{s}.report.json')] + lib) for s in SEEDS_B],
                    nproc, meta, extra_env=ol.label_env(a))
        rolls = {s: ol.read_gz(out / f'rollouts/{s}.steps.jsonl.gz') for s in SEEDS_B}
        sel = ol.select_states(rolls, rng_seed=SELECT_SEED_B, anchor='hit', n_bench=0)
        (out / 'selection_b.json').write_text(json.dumps(sel, indent=1, sort_keys=True))
        (out / 'states_b.json').write_text(json.dumps(sel['audit'], sort_keys=True))
        ol.run_jobs([(f'label_b_{s}', base + ['label_b', '--seed', str(s), '--rollout', str(out / f'rollouts/{s}.steps.jsonl.gz'),
                                              '--states', str(out / 'states_b.json'), '--out', str(out / f'labels_b/{s}.jsonl.gz'),
                                              '--meta-out', str(out / f'labels_b/{s}.meta.json')] + lib) for s in SEEDS_B],
                    nproc, meta, extra_env=ol.label_env(a))
        fsel = fidelity_selection_b(sel['audit'])
        (out / 'fidelity_b_selection.json').write_text(json.dumps(fsel, indent=1, sort_keys=True))
        ol.run_jobs([(f'fresh_b_{fid_name(f)}', base + ['fresh', '--set', 'B', '--seed', str(f['seed']), '--index', str(f['i']),
                                                     '--continuation', f['continuation'], '--action', str(f['action']),
                                                     '--out-dir', str(out), '--out', str(out / f'fidelity_b/{fid_name(f)}.json')] + lib)
                     for f in fsel], nproc, meta)
        ol.run_jobs([(f'devref_{PRIMARY}_{s}', base + ['devref', '--seed', str(s), '--variant', PRIMARY,
                                                       '--out', str(out / f'devref/{PRIMARY}_{s}.json')] + lib) for s in DEV_SEEDS],
                    nproc, meta)
        meta['status'] = 'completed'
    except Exception as exc:  # noqa: BLE001
        meta['status'] = 'failed'
        meta['error'] = repr(exc)
        raise
    finally:
        meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        (out / 'jobs.json').write_text(json.dumps(meta, indent=1, sort_keys=True))
    finalize(out)


def provenance(a):
    import torch
    import numpy
    p = {'library': a.library, 'library_sha256': ol.sha256(a.library), 'nothreads_shim': a.nothreads_shim,
         'nothreads_shim_sha256': ol.sha256(a.nothreads_shim), 'torch': torch.__version__, 'numpy': numpy.__version__,
         'python': sys.version.split()[0], 'student_continuation': m25.STUDENT_CKPT, 'student_sha256': m25.STUDENT_SHA256}
    try:
        p['code_commit'] = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True,
                                          text=True).stdout.strip()
    except OSError:
        p['code_commit'] = None
    return p


# ------------------------------------------------------------------ finalize (pure)
def build_set_a(out):
    m25states = {(r['seed'], r['i']): r for r in ol.read_gz(ROOT / REF25 / 'oracle_labels_bestof_h120.jsonl.gz')}
    t19 = {(r['seed'], r['i']): r['outcomes_h120'] for s in SEEDS_A for r in ol.read_gz(ROOT / REF19 / f'labels/{s}.h120.jsonl.gz')}
    s25 = {(r['seed'], r['i']): r['student_h120'] for s in SEEDS_A for r in ol.read_gz(ROOT / REF25 / f'labels/{s}.student_h120.jsonl.gz')}
    new = {(r['seed'], r['i']): r for s in SEEDS_A for r in ol.read_gz(out / f'labels_a/{s}.jsonl.gz')}
    if not set(new) == set(m25states) == set(t19) == set(s25) or len(new) != 200:
        raise RuntimeError('set A does not cover exactly the 200 M16/M19/M25 audit states')
    states, bestof_mismatch = [], 0
    for key in sorted(new):
        n, m = new[key], m25states[key]
        ob = {a: m25.best_of(t19[key][str(a)], s25[key][str(a)]) for a in range(18)}
        safe = sorted(a for a in range(18) if ob[a]['alive'])
        bestof_mismatch += safe != m['safe_bestof']
        lab = m['oracle_bestof']
        states.append({'set': 'A', 'seed': key[0], 'i': key[1], 'stratum': m['stratum'], 'pre_hit': m['pre_hit'],
                       'safe': safe, 'oracle_label': lab, 'labels': n['labels'], 'scores': n['scores'],
                       'k0_hit': {'e2': not t19[key]['k0']['alive'], **{v: not n['k0'][v]['alive'] for v in ('m0', 'm3', 'm6')}},
                       'k0_death_frame': {'e2': t19[key]['k0']['death_frame'], **{v: n['k0'][v]['death_frame'] for v in ('m0', 'm3', 'm6')}}})
    return states, {'bestof_recomputed_vs_m25_mismatches': bestof_mismatch,
                    'e2_label_vs_m16_teacher_mismatches': sum(s['labels']['e2'] != m25states[(s['seed'], s['i'])]['teacher'] for s in states)}


def build_set_b(out):
    rows = [r for s in SEEDS_B for r in ol.read_gz(out / f'labels_b/{s}.jsonl.gz')]
    sel = json.loads((out / 'states_b.json').read_text())
    if sorted((r['seed'], r['i']) for r in rows) != sorted((d['seed'], d['i']) for d in sel) or len(rows) != 200:
        raise RuntimeError('set B labels do not cover exactly the selected states')
    states = []
    for r in sorted(rows, key=lambda r: (r['seed'], r['i'])):
        oc = {int(a): v for a, v in r['outcomes'].items()}
        safe = sorted(a for a in range(18) if oc[a]['alive'])
        lab, _ = ol.oracle_label(r['scores']['e2'], {a: {'alive': oc[a]['alive'], 'death_frame': oc[a]['death_frame']} for a in range(18)})
        states.append({'set': 'B', 'seed': r['seed'], 'i': r['i'], 'stratum': r['stratum'], 'pre_hit': r['pre_hit'],
                       'safe': safe, 'oracle_label': lab, 'labels': r['labels'], 'scores': r['scores'],
                       'safe_teacher_cont': sorted(a for a in range(18) if oc[a]['teacher']['alive']),
                       'safe_student_cont': sorted(a for a in range(18) if oc[a]['student']['alive']),
                       'k0_hit': {v: not r['k0'][v]['alive'] for v in VARIANTS},
                       'k0_death_frame': {v: r['k0'][v]['death_frame'] for v in VARIANTS}})
    return states


def fid_name(f):
    return f"{f['seed']}_{f['i']}_{f['continuation']}{f['action']}"


def fork_value_b(rows, f):
    r = next(r for r in rows if (r['seed'], r['i']) == (f['seed'], f['i']))
    if f['continuation'].startswith('k0_'):
        return r['k0'][f['continuation'][3:]]
    return r['outcomes'][str(f['action'])][f['continuation']]


def check_fidelity_b(out):
    out = pathlib.Path(out)
    fsel = json.loads((out / 'fidelity_b_selection.json').read_text())
    rows = [r for s in SEEDS_B for r in ol.read_gz(out / f'labels_b/{s}.jsonl.gz')]
    res, dec = [], 0
    for f in fsel:
        fr = json.loads((out / f'fidelity_b/{fid_name(f)}.json').read_text())
        fk = fork_value_b(rows, f)
        dec += f['i'] + fr['frames']
        res.append({**f, 'match': all(fk[k] == fr[k] for k in FID_KEYS), 'fork': {k: fk[k] for k in FID_KEYS},
                    'fresh': {k: fr[k] for k in FID_KEYS}})
    ok = fsel == fidelity_selection_b(json.loads((out / 'states_b.json').read_text())) and len(res) == N_FID_B
    return {'pairs': len(res), 'mismatches': sum(not r['match'] for r in res),
            'pass': ok and all(r['match'] for r in res), 'rows': res}, dec


def fidelity_selection_b(states, rng_seed=FIDELITY_SEED + 10):
    """Post-run fidelity on set B (report in validity): 2 teacher + 2 student + 2 k0_m3 fork-vs-fresh."""
    rng = random.Random(rng_seed)
    keys = sorted((s['seed'], s['i']) for s in states)
    pick = rng.sample(keys, N_FID_B)
    return [{'set': 'B', 'seed': s, 'i': i, 'continuation': ('teacher', 'student', 'k0_m3')[n // 2],
             'action': 0 if n >= 4 else rng.randrange(18)} for n, (s, i) in enumerate(pick)]


def finalize(out, write=True):
    out = pathlib.Path(out)
    sa, a_checks = build_set_a(out)
    sb = build_set_b(out)
    ma, mb = set_metrics(sa), set_metrics(sb)
    meta_a = {s: json.loads((out / f'labels_a/{s}.meta.json').read_text()) for s in SEEDS_A}
    meta_b = {s: json.loads((out / f'labels_b/{s}.meta.json').read_text()) for s in SEEDS_B}
    rep_b = {s: json.loads((out / f'rollouts/{s}.report.json').read_text()) for s in SEEDS_B}
    pre = json.loads((out / 'checks/precheck.json').read_text())
    devref = [json.loads((out / f'devref/{PRIMARY}_{s}.json').read_text()) for s in DEV_SEEDS]
    single = all(m['threads_at_start'] == 1 for m in list(meta_a.values()) + list(meta_b.values())) and \
        all(m['threads_after_student_load'] == 1 for m in meta_b.values())
    fid_b, fid_b_dec = check_fidelity_b(out)
    valid_parts = {'precheck_fidelity': pre['fidelity']['pass'], 'precheck_identity': pre['identity']['pass'],
                   'set_b_fidelity': fid_b['pass'],
                   'set_a_complete': len(sa) == 200, 'set_b_complete': len(sb) == 200,
                   'set_a_bestof_equals_m25': a_checks['bestof_recomputed_vs_m25_mismatches'] == 0,
                   'set_a_e2_label_equals_m16': a_checks['e2_label_vs_m16_teacher_mismatches'] == 0,
                   'single_thread_forks': single}
    decisions = {'set_a_replay': sum(m['replayed_decisions'] for m in meta_a.values()),
                 'set_a_k0': sum(m['lookahead_frames'] for m in meta_a.values()),
                 'set_b_pass1': sum(r['decisions'] for r in rep_b.values()),
                 'set_b_replay': sum(m['replayed_decisions'] for m in meta_b.values()),
                 'set_b_lookahead_and_k0': sum(m['lookahead_frames'] for m in meta_b.values()),
                 'dev_reference_m3': sum(d['frames'] for d in devref),
                 'set_b_fidelity_fresh': fid_b_dec,
                 'precheck_before_prereg': pre['decisions'],
                 'failed_attempt1_upper_bound': ATTEMPT1_BOUND}
    decisions['total'] = sum(decisions.values())
    valid_parts['within_hard_stop'] = decisions['total'] <= HARD_STOP
    valid = all(valid_parts.values())
    verdict = h36_verdict(ma, mb, valid)
    posthoc = {v: {'set_a': passes_support(ma, v), 'set_b': passes_support(mb, v),
                   'would_support': (lambda pa, pb: None if pa is None or pb is None else all(pa.values()) and all(pb.values()))(
                       passes_support(ma, v), passes_support(mb, v))} for v in ('m0', 'm3', 'm6')}
    dmean = math.fsum(d['alive_frames'] for d in devref) / len(devref)
    result = {
        'task': TASK_ID, 'preregistration': PREREGISTRATION, 'oracle_config': CONFIG_NAME,
        'config': {'H': H, 'K_hold': K_HOLD, 'hit_rule': HIT_RULE, 'variants': VARIANTS, 'margins_px': MARGINS,
                   'primary': PRIMARY, 'seeds_a': SEEDS_A, 'seeds_b': SEEDS_B, 'select_seed_b': SELECT_SEED_B,
                   'set_b_pass1_policy': 'E2 teacher (risk_aware_action), unmasked, skill NONE',
                   'set_b_outcomes': 'both continuations for all 18 actions (not lazy), early stop at first hit',
                   'support_ratio': SUPPORT_RATIO, 'uniform_slack': UNIFORM_SLACK, 'hard_stop': HARD_STOP},
        'validity': {**valid_parts, 'valid': valid, 'set_a_checks': a_checks,
                     'precheck': {'fidelity_pairs': pre['fidelity']['pairs'], 'fidelity_mismatches': pre['fidelity']['mismatches'],
                                  'identity_outcomes': pre['identity']['outcomes'], 'identity_mismatches': pre['identity']['mismatches']},
                     'set_b_fidelity': fid_b},
        'set_a': ma, 'set_b': mb,
        'set_b_pass1': {'reports': rep_b, 'pool_sizes': json.loads((out / 'selection_b.json').read_text())['pool_sizes']},
        'set_b_continuation_safe_sets': {
            'mean_size_teacher_cont': rate(sum(len(s['safe_teacher_cont']) for s in sb), len(sb)),
            'mean_size_student_cont': rate(sum(len(s['safe_student_cont']) for s in sb), len(sb)),
            'mean_size_bestof': rate(sum(len(s['safe']) for s in sb), len(sb))},
        'h36': {'verdict': verdict, 'primary': PRIMARY, 'set_a_checks': passes_support(ma, PRIMARY),
                'set_b_checks': passes_support(mb, PRIMARY), 'post_hoc_other_margins': posthoc,
                'note': 'm0/m6 are report-only; a margin passing where m3 does not is post-hoc and not adopted without replication'},
        'dev_reference_report_only': {'variant': PRIMARY, 'seeds': list(DEV_SEEDS), 'per_seed': devref,
                                      'mean_alive_frames': dmean, 'e2_committed_mean': E2_DEV_MEAN,
                                      'ratio_vs_e2': dmean / E2_DEV_MEAN,
                                      'bombs_used': sum(d['bombs_used'] for d in devref)},
        'headline': {f'{s}_{v}': {'prehit_fatal': m[v]['pre_hit']['label_oracle_fatal_rate'],
                                  'uniform_fatal': m[v]['uniform']['label_oracle_fatal_rate'],
                                  'k0_prehit_hit': m[v]['pre_hit']['k0_hit_rate'],
                                  'stay_share': m[v]['all']['label_stay_share'],
                                  'change_vs_e2': m[v]['all']['label_change_rate_vs_e2']}
                     for s, m in (('A', ma), ('B', mb)) for v in VARIANTS},
        'decisions': decisions, 'sealed_final_seeds_used': 0, 'dev_eval_seeds_used': 'report-only m3 policy reference (42152-42159)',
    }
    states = sa + sb
    card = dataset_card(sb, result)
    if write:
        (out / 'result.json').write_text(json.dumps(result, indent=1, sort_keys=True))
        (out / 'oracle_labels_teacher_variants.jsonl.gz').unlink(missing_ok=True)
        ol.write_gz(out / 'oracle_labels_teacher_variants.jsonl.gz', states)
        (out / 'DATASET_CARD.json').write_text(json.dumps(card, indent=1, sort_keys=True))
        ol.write_manifest(out)
    return result, states, card


def dataset_card(sb, result):
    hist = {v: [0] * 18 for v in VARIANTS}
    for s in sb:
        for v in VARIANTS:
            hist[v][s['labels'][v]] += 1
    mb = result['set_b']
    return {
        'name': 'm36_set_b_teacher_variant_labels', 'file': 'oracle_labels_teacher_variants.jsonl.gz (rows with set = B)',
        'task': TASK_ID, 'preregistration': PREREGISTRATION,
        'source_policy': 'E2 risk teacher (pass-1 state distribution, unmasked, skill NONE)',
        'labels': 'teacher-variant labels e2 / m0 / m3 / m6 (first maximum of 18 scores); oracle: M25_BESTOF_H120 '
                  '(K = 8 hold, H = 120, best of {E2 teacher, E13 ORACLE-48500 student}), both continuations x 18 actions',
        'continuation_checkpoint_sha256': m25.STUDENT_SHA256,
        'game_seeds': {'train': list(SEEDS_B), 'dev_eval_used': [], 'sealed_used': []},
        'episodes': len(SEEDS_B), 'states': len(sb),
        'strata': {'pre_hit': sum(s['stratum'] == 'pre_hit' for s in sb), 'uniform': sum(s['stratum'] == 'uniform' for s in sb)},
        'label_histograms': hist,
        'stay_share': {v: mb[v]['all']['label_stay_share'] for v in VARIANTS},
        'oracle_fatal_label_rate': {v: mb[v]['all']['label_oracle_fatal_rate'] for v in VARIANTS},
        'oracle_fatal_label_rate_pre_hit': {v: mb[v]['pre_hit']['label_oracle_fatal_rate'] for v in VARIANTS},
        'empty_safe_set': mb['_set']['empty_safe_set'],
        'share_within_120_decisions_before_a_hit_of_the_labelling_policy': rate(sum(s['pre_hit'] for s in sb), len(sb)),
        'known_defects': [
            'Stratified sample (100 pre-hit + 100 uniform): rates are not population rates.',
            '"Safe" = some continuation in {E2 teacher, one student} survives; safe sets are lower bounds of true '
            'survivability. "Fatal" is not proven fatal.',
            f'Horizon {H} frames: deaths later than {H} frames are not seen.',
            m19.HOLD_CAVEAT,
            'Pre-hit windows are anchored on hits of the E2 teacher (the pass-1 policy), unlike set A (E8 child-48600).',
            'The geometry teacher extrapolates bullets linearly at their current angle (no curving / accelerating bullets).',
        ],
    }


def cmd_recompute(a):
    out = pathlib.Path(a.out_dir)
    result, states, card = finalize(out, write=False)
    ok = (json.loads(json.dumps(result)) == json.loads((out / 'result.json').read_text())
          and json.loads(json.dumps(states)) == ol.read_gz(out / 'oracle_labels_teacher_variants.jsonl.gz')
          and json.loads(json.dumps(card)) == json.loads((out / 'DATASET_CARD.json').read_text()))
    bad = [l for l in (out / 'SHA256SUMS').read_text().splitlines()
           if ol.sha256(out / l.split('  ', 1)[1]) != l.split('  ', 1)[0]]
    print(json.dumps({'recompute_identical': ok, 'manifest_mismatches': bad, 'h36': result['h36']['verdict']}))
    return 0 if ok and not bad else 1


def main(argv=None):
    p0 = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sp = p0.add_subparsers(dest='cmd', required=True)

    def lib(p):
        p.add_argument('--library', required=True)
        p.add_argument('--resource-path')
    p = sp.add_parser('run'); lib(p); p.add_argument('--out-dir', required=True); p.add_argument('--nothreads-shim', required=True)
    p = sp.add_parser('precheck'); lib(p); p.add_argument('--out-dir', required=True); p.add_argument('--nothreads-shim', required=True)
    p = sp.add_parser('label_a'); lib(p); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--out', required=True); p.add_argument('--meta-out', required=True)
    p = sp.add_parser('rollout_b'); lib(p); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--out', required=True); p.add_argument('--report-out', required=True)
    p = sp.add_parser('label_b'); lib(p); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--rollout', required=True); p.add_argument('--states', required=True)
    p.add_argument('--out', required=True); p.add_argument('--meta-out', required=True)
    p = sp.add_parser('forkcheck'); lib(p); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--specs', required=True); p.add_argument('--out', required=True)
    p = sp.add_parser('fresh'); lib(p); p.add_argument('--set', choices=('A', 'B'), required=True)
    p.add_argument('--seed', type=int, required=True); p.add_argument('--index', type=int, required=True)
    p.add_argument('--continuation', required=True); p.add_argument('--action', type=int, required=True)
    p.add_argument('--out', required=True); p.add_argument('--out-dir')
    p = sp.add_parser('devref'); lib(p); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--variant', choices=VARIANTS, required=True); p.add_argument('--out', required=True)
    p = sp.add_parser('finalize'); p.add_argument('--out-dir', required=True)
    p = sp.add_parser('recompute'); p.add_argument('--out-dir', required=True)
    a = p0.parse_args(argv)
    if a.cmd == 'finalize':
        finalize(a.out_dir)
        return 0
    return {'run': cmd_run, 'precheck': cmd_precheck, 'label_a': cmd_label_a, 'rollout_b': cmd_rollout_b,
            'label_b': cmd_label_b, 'forkcheck': cmd_forkcheck, 'fresh': cmd_fresh, 'devref': cmd_devref,
            'recompute': cmd_recompute}[a.cmd](a) or 0


if __name__ == '__main__':
    sys.exit(main())
