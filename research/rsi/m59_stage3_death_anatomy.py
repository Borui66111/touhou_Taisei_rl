#!/usr/bin/env python3
"""M59 (brief 2026-12-01-c rank 3): Stage 3 death anatomy — dodging errors or nowhere to hide? Measurement only
(no training, no tuning; dev-seed episodes 42152-42159 are only REPLAYED; no sealed seeds).

Method = M57 (research/rsi/m57_death_anatomy.py) applied to Stage 3 Easy; the pure state plan, replay checker, best-of
rule and fork path are imported from m57 / m25 unchanged. Changes vs M57 (stated as the brief asks):
  * states: every hit (pre alive -> post not alive at one decision; the alive-flag rule, independent of the damage
    source, so laser and bullet deaths count alike) in the M54 E24 children's Stage 3 evaluations
    `m54_stage3_curriculum_20261201/e24_s3cur_of_<p>/eval_s3/s3_<seed>.trace.jsonl.gz` (3 candidates x 8 dev seeds
    42152-42159; 72 hits); offsets k = 1 / 15 / 60 with M57's skip rules (before frame 0; before the previous hit's
    respawn end);
  * environment: the M54 Stage 3 evaluation environment (EnvConfig stage 3, difficulty 1 = Easy, practice off,
    max_frames 10,000, reward preset v2.1 (report only), TSKILL3 v1 installed via m54._install()); every replayed row
    is checked against the committed trace (pre and post: logical frame, player x/y, alive, deaths; fail closed);
  * continuation set = {v3.1 teacher (first argmax of risk_aware_scores_geom(obs, raw, margin 3,
    velocity_mode='fd_nomove') with M49's raw plumbing m49.raw_enemy_bullets_v31 — the M54 label rule; unmasked),
    the student under test (its committed M54 model.pt, sha256-checked against the M54 SHA256SUMS, TSKILL3 v1, wall
    mask on, deterministic argmax, skill NONE)}; hold K = 8 then the continuation up to H = 120 frames
    (m25.continuation_policy unchanged, hit rule 'alive_drop'). An action is SAFE if any continuation survives H.
    Short-circuit as M57 (exact for the safe set): the student continuation runs only on teacher-fatal actions.
  * report-only teacher hits: the v3.1 teacher's own M49 phase-2 Stage 3 hits (committed traces
    `m49_teacher_v31_20261201/eval/p2_s3_v31/<seed>.trace.jsonl.gz`, dev 42152-42159), replayed in M49's environment
    (EnvConfig stage 3, difficulty 1, max_frames 10,000, no TSKILL3), continuation set {v3.1} only (a lower bound on
    its safe sets).

Per hit (fixed now, all report-only): safe-set size and avoidable error (executed action fatal under the best-of while
the safe set is non-empty) at k = 1/15/60; candidate; segment: m51.segment_labels on the M54 observer boss rows
(opening gap / midboss / post_midboss / boss), with the opening gap split at logical frame 1179 (M7: the first Stage 3
Easy laser frame) into 'opening' (< 1179) and 'pre_midboss' (>= 1179);
laser-proximate as in M54 = the committed m7.classify_fatal class of that fatal transition (nearest laser point
clearance < 24 px); natively at the pre-step state of the hit decision: laser_within_48 = a collision-active laser
segment (polyline of laser points) whose distance to the player minus the segment's visual half-width is <= 48 px,
nomove_within_48 = an enemy PFLAG_NOMOVE (1 << 8), collidable bullet whose centre is within 48 px of the player.

Verdict (preregistered, k = 15, pooled over the student hits with k = 15 not skipped; p_trap = share with an empty safe
set): DODGE-LIMITED (H59 SUPPORTED) iff p_trap <= 0.10; SKILL-NEEDED (H59 FALSIFIED) iff p_trap >= 0.30; else MIXED.
Any failed or missing student episode job -> INDETERMINATE.

Pipeline checks before preregistration: (1) replay of e24_s3cur_of_48500 / 42152 reproduces the committed trace on
every row up to and including its first hit, and the student policy as reconstructed here reproduces the committed
executed action on every one of those decisions; (2) fork-vs-fresh fidelity on >= 20 (state, action, policy) pairs of
that episode plus >= 5 pairs on collision-active-laser states of the first (candidate, seed) episode in plan order
whose planned states have a collision-active laser on screen (the check episode has none).

Modes: replaycheck / episode / fresh (native children) / checks / run (orchestration) / finalize / recompute.
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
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
import m51_stage1_clears as m51  # noqa: E402  (pure at import)
import m57_death_anatomy as m57  # noqa: E402  (pure at import)

TASK_ID = 'M59'
OFFSETS = m57.OFFSETS
VERDICT_K = m57.VERDICT_K
K_HOLD, H = m57.K_HOLD, m57.H
MARGIN = 3.0
P_SUPPORT, P_FALSIFY = 0.10, 0.30
HARD_STOP = 2_500_000
JOB_TIMEOUT_S = 2 * 3600
M54_DIR = HERE / 'evidence' / 'm54_stage3_curriculum_20261201'
M49_DIR = HERE / 'evidence' / 'm49_teacher_v31_20261201'
PARENTS = [48500, 48600, 48700]
CANDS = [f'e24_s3cur_of_{p}' for p in PARENTS]
SEEDS = list(range(42152, 42160))
SEALED = set(range(43000, 43100))
TEACHER = 'v31'
CAP = 10_000
CHECK_EPISODE = ('e24_s3cur_of_48500', 42152)
N_FIDELITY, FIDELITY_SEED = 20, 5959
N_FIDELITY_LASER = 6
FIRST_LASER_FRAME = 1179          # M7: first Stage 3 Easy laser frame
LASER_CLEARANCE_PX = 24.0         # m7.LASER_CLEARANCE_PX (M54's laser-proximate rule)
NEAR_PX = 48.0
PFLAG_NOMOVE = 1 << 8           # src/projectile.h:73 (NOCOLLISION from m49 at runtime)
FIDELITY_KEYS = m57.FIDELITY_KEYS

read_gz, write_gz, sha256 = m57.read_gz, m57.write_gz, m57.sha256
hits, state_plan, wilson, best_of_safe, share = m57.hits, m57.state_plan, m57.wilson, m57.best_of_safe, m57.share


# ------------------------------------------------------------------ pure: files, states, labels, verdicts
def trace_path(cand, seed):
    if cand == TEACHER:
        return M49_DIR / 'eval' / 'p2_s3_v31' / f'{seed}.trace.jsonl.gz'
    return M54_DIR / cand / 'eval_s3' / f's3_{seed}.trace.jsonl.gz'


def eval_prefix(cand, seed):
    return M54_DIR / cand / 'eval_s3' / f's3_{seed}'


def committed_model_sha(cand):
    for line in (M54_DIR / 'SHA256SUMS').read_text().splitlines():
        digest, _, rel = line.partition('  ')
        if rel.strip() == f'{cand}/model.pt':
            return digest
    raise KeyError(f'{cand}/model.pt not in M54 SHA256SUMS')


def verdict(p_trap):
    if p_trap is None:
        return 'INDETERMINATE'
    if p_trap <= P_SUPPORT:
        return 'DODGE-LIMITED (H59 SUPPORTED)'
    if p_trap >= P_FALSIFY:
        return 'SKILL-NEEDED (H59 FALSIFIED)'
    return 'MIXED'


def stage3_segments(boss, frames):
    """m51.segment_labels on the boss rows; the opening gap split at FIRST_LASER_FRAME (pre-step logical frames)."""
    lab = m51.segment_labels(boss)
    return [('opening' if f < FIRST_LASER_FRAME else 'pre_midboss') if x == 'opening' else x
            for x, f in zip(lab, frames)]


def seg_rollup(label):
    return m51.rollup(label)


def laser_lookup(laser_rows):
    """{logical_frame: active collision lasers} from a committed M54 lasers log ([frame, count, active])."""
    return {int(r[0]): int(r[2]) for r in laser_rows}


def aggregate(per_hit, teacher_rows=None, complete=True):
    """per_hit rows: 'safe_n' {k: int|None}, 'avoidable' {k: bool|None}, 'cand', 'segment', 'laser_proximate_m54',
    'laser_within_48', 'nomove_within_48'."""
    def at(k):
        return [r for r in per_hit if r['safe_n'][str(k)] is not None]

    def trap15(r):
        return r['safe_n'][str(VERDICT_K)] == 0
    res = {'hits': len(per_hit), 'offsets': {}}
    for k in OFFSETS:
        rows = at(k)
        res['offsets'][str(k)] = {
            'evaluable': len(rows), 'skipped': len(per_hit) - len(rows),
            'trap': share(rows, lambda r: r['safe_n'][str(k)] == 0),
            'avoidable_error': share(rows, lambda r: bool(r['avoidable'][str(k)])),
            'safe_n_hist': {str(v): sum(1 for r in rows if r['safe_n'][str(k)] == v)
                            for v in sorted({r['safe_n'][str(k)] for r in rows})}}
    v = at(VERDICT_K)
    p = res['offsets'][str(VERDICT_K)]['trap']['p']
    res['p_trap'] = p
    res['complete'] = bool(complete)
    res['verdict'] = verdict(p) if complete else 'INDETERMINATE'
    res['by_candidate'] = {c: share([r for r in v if r['cand'] == c], trap15) for c in sorted({r['cand'] for r in per_hit})}
    res['by_segment'] = {sg: share([r for r in v if seg_rollup(r['segment']) == sg], trap15)
                         for sg in sorted({seg_rollup(r['segment']) for r in per_hit})}
    res['by_segment_hits'] = {sg: sum(1 for r in per_hit if seg_rollup(r['segment']) == sg)
                              for sg in sorted({seg_rollup(r['segment']) for r in per_hit})}
    for key in ('laser_proximate_m54', 'laser_within_48', 'nomove_within_48'):
        res[f'by_{key}'] = {str(b): share([r for r in v if bool(r.get(key)) == b], trap15) for b in (True, False)}
        res[f'hits_{key}'] = sum(1 for r in per_hit if r.get(key))
    both = [r for r in per_hit if r['safe_n']['1'] is not None and r['safe_n']['15'] is not None]
    res['late_recoverability'] = share([r for r in both if r['safe_n']['1'] == 0], lambda r: r['safe_n']['15'] > 0)
    res['late_recoverability_of_all'] = share(both, lambda r: r['safe_n']['1'] == 0 and r['safe_n']['15'] > 0)
    res['avoidable_by_k'] = {str(k): res['offsets'][str(k)]['avoidable_error']['p'] for k in OFFSETS}
    if teacher_rows is not None:
        res['teacher_m49_report_only'] = aggregate(teacher_rows)
    return res


def planned_episodes(include_teacher=True):
    eps = []
    for c in CANDS + ([TEACHER] if include_teacher else []):
        for s in SEEDS:
            rows = read_gz(trace_path(c, s))
            hs = hits(rows)
            plan = [p for p in state_plan(rows) if p['s'] is not None]
            if hs:
                eps.append({'cand': c, 'seed': s, 'states': len({p['s'] for p in plan}),
                            'replay_to': max([p['s'] for p in plan] + hs)})
    return eps


def worst_case(eps):
    """Replay decisions + 18 x 2 x (K + H) per state (teacher-only episodes: 18 x 1 x 128)."""
    return sum(e['replay_to'] + 1 + e['states'] * 18 * (K_HOLD + H) * (1 if e['cand'] == TEACHER else 2) for e in eps)


def laser_episode():
    """First (cand, seed) in plan order whose planned states have a collision-active laser on screen (committed M54
    lasers log), with those states."""
    for c in CANDS:
        for s in SEEDS:
            rows = read_gz(trace_path(c, s))
            las = laser_lookup(read_gz(str(eval_prefix(c, s)) + '.lasers.jsonl.gz'))
            plan = sorted({p['s'] for p in state_plan(rows) if p['s'] is not None})
            lz = [x for x in plan if las.get(int(rows[x]['pre']['logical_frame']), 0) > 0]
            if lz:
                return c, s, lz
    return None


def select_pairs(fork_rows, n, seed, states=None):
    """n (state, action, policy) pairs from fork outputs (restricted to `states` if given): student pairs where
    they exist (teacher-fatal actions), about 1/3 student."""
    rng = random.Random(seed)
    fr = [r for r in fork_rows if states is None or r['s'] in states]
    t_pairs = sorted((r['s'], int(x), 'teacher') for r in fr for x in r['teacher'])
    s_pairs = sorted((r['s'], int(x), 'student') for r in fr for x in r['student'])
    ns = min(len(s_pairs), n // 3)
    return sorted(rng.sample(s_pairs, ns) + rng.sample(t_pairs, n - ns))


# ------------------------------------------------------------------ native: env, policies, proximity
def _env_and_policies(a, cand, need_student):
    import torch
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if a.seed in SEALED or a.seed not in SEEDS:
        sys.exit('development evaluation seeds 42152-42159 only (replay)')
    import m36_teacher_geom as m36
    import m49_teacher_v31 as m49
    from risk_aware_teacher import risk_aware_scores_geom
    from native_rl.env import EnvConfig
    if cand == TEACHER:
        cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=3, difficulty=1,
                        practice=False, max_frames=CAP)                                       # = M49 cmd_episode
    else:
        import m54_stage3_curriculum as m54
        m54._install()
        from native_rl.env import REWARD_PRESETS
        cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=3, difficulty=1,
                        practice=False, max_frames=CAP, **REWARD_PRESETS['v2.1'])           # = M54 cmd_episode
    if int(cfg.difficulty) != 1 or int(cfg.stage_id) != 3:
        sys.exit('Stage 3 Easy only')
    env = torch_ppo.TaiseiEnv(cfg)
    holder = {'env': env}

    def teacher(obs):
        raw = m49.raw_enemy_bullets_v31(holder['env'], obs)
        sc = risk_aware_scores_geom(obs, [r[:6] for r in raw], MARGIN, velocity_mode='fd_nomove')
        return m36.label_of([float(x) for x in sc])
    pols = {'teacher': teacher}
    if need_student and cand != TEACHER:
        from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
        path = M54_DIR / cand / 'model.pt'
        if sha256(path) != committed_model_sha(cand):
            sys.exit('student model sha256 mismatch')
        model, _ = torch_ppo.load_policy(str(path), 'cpu')
        model.eval()

        def student(obs):
            with torch.no_grad():
                x = torch.as_tensor(torch_ppo.skill_features(obs), dtype=torch.float32).unsqueeze(0)
                logits = model(x)[0]
                logits = apply_movement_mask(logits, [movement_action_mask(obs)])
                return int(logits.argmax(dim=1).item())
        pols['student'] = student
    return env, pols


def _seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 <= 1e-12 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def proximity(env):
    """At the current snapshot: active collision lasers, min (centre-line distance - visual half-width) to a
    collision-active laser segment, min centre distance to a collidable enemy PFLAG_NOMOVE bullet."""
    from native_rl.taisei_ffi import PROJECTILE_ENEMY
    from native_rl import obs_tskill3 as t3
    import m49_teacher_v31 as m49
    st, arr = env.prev
    px, py = float(st.player.position.x), float(st.player.position.y)
    segs = t3._laser_segments_v1(arr) if st.laser_count else []
    lz = min((_seg_dist(px, py, ax, ay, bx, by) - hw for (ax, ay, bx, by, hw) in segs), default=None)
    nm = None
    for z in arr['projectiles']:
        if z.category != PROJECTILE_ENEMY or not (int(z.flags) & PFLAG_NOMOVE) or (int(z.flags) & m49.PFLAG_NOCOLLISION):
            continue
        d = math.hypot(float(z.position.x) - px, float(z.position.y) - py)
        nm = d if nm is None or d < nm else nm
    active = sum(1 for l in arr['lasers'] if l.collision_active) if st.laser_count else 0
    return {'active_lasers': active, 'laser_clearance_px': lz, 'nomove_min_dist_px': nm,
            'laser_within_48': lz is not None and lz <= NEAR_PX, 'nomove_within_48': nm is not None and nm <= NEAR_PX}


# ------------------------------------------------------------------ native children
def cmd_replaycheck(a):
    """Replay through this module's path reproduces the committed trace on every row up to and including the first
    hit, and the reconstructed student policy reproduces every committed executed action on those decisions."""
    rows = read_gz(trace_path(a.cand, a.seed))
    h = hits(rows)
    upto = h[0] + 1 if h else len(rows) - 1
    env, pols = _env_and_policies(a, a.cand, need_student=a.cand != TEACHER)
    mism = []

    def on_state(i, obs):
        if i < upto and 'student' in pols:
            act = pols['student'](obs)
            if act != int(rows[i]['movement_action']):
                mism.append([i, act, int(rows[i]['movement_action'])])
    with env:
        m57.replay(env, a.seed, rows, upto, on_state)
    print(json.dumps({'cand': a.cand, 'seed': a.seed, 'rows_checked': upto + 1, 'first_hit': h[0] if h else None,
                      'keys': m57.ROW_KEYS, 'student_actions_checked': upto if 'student' in pols else 0,
                      'student_action_mismatches': mism[:20], 'n_student_action_mismatches': len(mism),
                      'pass': not mism}))
    sys.stdout.flush()
    os._exit(0)


def cmd_episode(a):
    import m25_best_of_continuation as m25
    rows = read_gz(trace_path(a.cand, a.seed))
    plan = state_plan(rows)
    hs = hits(rows)
    states = sorted({p['s'] for p in plan if p['s'] is not None})
    if a.only_states:
        states = sorted(int(x) for x in a.only_states.split(','))
    probe = set(hs) if not a.only_states else set()
    out_rows, hit_rows, cost = [], [], {'replay': 0, 'oracle_frames': 0}
    env, pols = _env_and_policies(a, a.cand, need_student=a.cand != TEACHER)
    t0 = time.time()

    def on_state(i, obs):
        if i in probe:
            hit_rows.append({'cand': a.cand, 'seed': a.seed, 'hit': i, 'logical_frame': int(obs['logical_frame']),
                             **proximity(holder_env[0])})
        if i not in states:
            return
        prox = proximity(holder_env[0])
        jobs = [(f't{x}', 'teacher', x) for x in range(18)]
        res_t, _, _ = m25.fork_jobs(env, obs, jobs, 1, pols)
        teach = {str(x): res_t[f't{x}'] for x in range(18)}
        stud = {}
        if 'student' in pols:
            fatal = [x for x in range(18) if not teach[str(x)]['alive']]
            res_s, _, _ = m25.fork_jobs(env, obs, [(f's{x}', 'student', x) for x in fatal], 1, pols)
            stud = {str(x): res_s[f's{x}'] for x in fatal}
        safe, wit = best_of_safe(teach, stud)
        cost['oracle_frames'] += sum(o['frames'] for o in teach.values()) + sum(o['frames'] for o in stud.values())
        slim = lambda o: {k: o[k] for k in ('alive', 'death_frame', 'frames', 'digest_end', 'digest_seq_sha256')}  # noqa: E731
        out_rows.append({'cand': a.cand, 'seed': a.seed, 's': i, 'logical_frame': int(obs['logical_frame']),
                         'executed': int(rows[i]['movement_action']), 'safe': safe,
                         'witness': {str(k): v for k, v in wit.items()}, 'active_lasers': prox['active_lasers'],
                         'teacher': {k: slim(v) for k, v in teach.items()},
                         'student': {k: slim(v) for k, v in stud.items()}})
    holder_env = [env]
    upto = max(states + sorted(probe))
    with env:
        m57.replay(env, a.seed, rows, upto, on_state)
    cost['replay'] = upto + 1
    write_gz(a.out, out_rows)
    if not a.only_states:
        write_gz(str(a.out).replace('.jsonl.gz', '.hits.jsonl.gz'), hit_rows)
    print(json.dumps({'cand': a.cand, 'seed': a.seed, 'states': len(out_rows), 'hits_probed': len(hit_rows),
                      'cost': cost, 'wall_s': round(time.time() - t0, 1)}))
    sys.stdout.flush()
    os._exit(0)


def cmd_fresh(a):
    """Fidelity: a normal (multi-threaded, no shim, no fork) process replays to state s and runs the continuation
    in-process; must equal the fork child's outcome."""
    import m25_best_of_continuation as m25
    rows = read_gz(trace_path(a.cand, a.seed))
    env, pols = _env_and_policies(a, a.cand, need_student=a.policy == 'student')
    with env:
        obs = m57.replay(env, a.seed, rows, a.s)
        out = m25.continuation_policy(env, obs, int(a.action), int(obs['deaths']), pols[a.policy])
    print(json.dumps({k: out[k] for k in FIDELITY_KEYS}))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library, '--resource-path', a.resource_path]


def _run(cmd, env, timeout=JOB_TIMEOUT_S):
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f'{cmd[2:6]} rc={p.returncode}: {p.stderr[-1500:]}')
    return json.loads(p.stdout.strip().splitlines()[-1])


def shim_env(a):
    pre = os.environ.get('LD_PRELOAD', '')
    return {**os.environ, 'TAISEI_LOG_ASYNC': '0', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
            'LD_PRELOAD': a.nothreads_shim + (':' + pre if pre else '')}


def plain_env():
    return {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}


def _fidelity(a, cand, seed, pairs, fork_rows):
    by = {r['s']: r for r in fork_rows}
    out = []
    for (st, act, pol) in pairs:
        fresh = _run([sys.executable, __file__, 'fresh', *_lib(a), '--cand', cand, '--seed', str(seed), '--s', str(st),
                      '--action', str(act), '--policy', pol], plain_env())
        forked = by[st][pol][str(act)]
        out.append({'cand': cand, 'seed': seed, 's': st, 'action': act, 'policy': pol, 'fresh': fresh,
                    'active_lasers': by[st]['active_lasers'],
                    'equal': all(fresh[k] == forked[k] for k in FIDELITY_KEYS)})
    return out


def cmd_checks(a):
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    c, s = CHECK_EPISODE
    res = {'replaycheck': _run([sys.executable, __file__, 'replaycheck', *_lib(a), '--cand', c, '--seed', str(s)],
                               shim_env(a))}
    fork_out = out / f'{c}_{s}.fork.jsonl.gz'
    res['fork_episode'] = _run([sys.executable, __file__, 'episode', *_lib(a), '--cand', c, '--seed', str(s),
                                '--out', str(fork_out)], shim_env(a))
    fork_rows = read_gz(fork_out)
    fid = _fidelity(a, c, s, select_pairs(fork_rows, N_FIDELITY, FIDELITY_SEED), fork_rows)
    le = laser_episode()
    res['laser_episode'] = None if le is None else {'cand': le[0], 'seed': le[1], 'laser_states': le[2]}
    if le is not None:
        lc, ls, lstates = le
        lout = out / f'{lc}_{ls}.laserfork.jsonl.gz'
        res['laser_fork'] = _run([sys.executable, __file__, 'episode', *_lib(a), '--cand', lc, '--seed', str(ls),
                                  '--out', str(lout), '--only-states', ','.join(map(str, lstates))], shim_env(a))
        lrows = read_gz(lout)
        res['laser_states_native_active'] = {str(r['s']): r['active_lasers'] for r in lrows}
        fid += _fidelity(a, lc, ls, select_pairs(lrows, N_FIDELITY_LASER, FIDELITY_SEED + 1), lrows)
    n_laser = sum(1 for f in fid if f['active_lasers'] > 0)
    res['fidelity'] = {'pairs': len(fid), 'equal': sum(f['equal'] for f in fid), 'laser_pairs': n_laser,
                       'student_pairs': sum(f['policy'] == 'student' for f in fid), 'rows': fid}
    res['pass'] = bool(res['replaycheck']['pass'] and res['fidelity']['equal'] == len(fid)
                       and len(fid) >= N_FIDELITY and (le is None or n_laser >= 5))
    (out / 'checks.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'fidelity'} |
                     {'fidelity': {k: v for k, v in res['fidelity'].items() if k != 'rows'}}))


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    (out / 'states').mkdir(parents=True, exist_ok=True)
    eps = planned_episodes()
    wc = worst_case(eps)
    if wc + a.spent > HARD_STOP:
        sys.exit(f'worst case {wc} + spent {a.spent} exceeds the hard stop {HARD_STOP}')
    jobs_path = out / 'jobs.json'
    jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else {}
    pending = [e for e in sorted(eps, key=lambda e: -e['replay_to'])
               if not (out / 'states' / f"{e['cand']}_{e['seed']}.jsonl.gz").exists()]
    running = []
    env = shim_env(a)
    while pending or running:
        while pending and len(running) < a.nproc:
            e = pending.pop(0)
            dst = out / 'states' / f"{e['cand']}_{e['seed']}.jsonl.gz"
            cmd = [sys.executable, __file__, 'episode', *_lib(a), '--cand', e['cand'], '--seed', str(e['seed']),
                   '--out', str(dst)]
            errf = open(out / 'states' / f"{e['cand']}_{e['seed']}.stderr.txt", 'w')
            p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=errf, text=True)
            running.append((e, p, time.time(), errf))
        time.sleep(1.0)
        for item in list(running):
            e, p, t0, errf = item
            if p.poll() is None:
                if time.time() - t0 > JOB_TIMEOUT_S:
                    p.kill()
                continue
            running.remove(item)
            errf.close()
            outp = p.stdout.read()
            key = f"{e['cand']}_{e['seed']}"
            jobs[key] = {'rc': p.returncode, 'wall_s': round(time.time() - t0, 1),
                         'summary': json.loads(outp.strip().splitlines()[-1]) if p.returncode == 0 and outp.strip() else None}
            jobs_path.write_text(json.dumps(jobs, indent=1, sort_keys=True) + '\n')
            if p.returncode != 0:
                print(f'FAILED {key}', file=sys.stderr)
    print(json.dumps({'episodes': len(eps), 'failed': [k for k, v in jobs.items() if v['rc'] != 0]}))


# ------------------------------------------------------------------ finalize (pure)
def per_hit_rows(state_dir, cand, seed):
    rows = read_gz(trace_path(cand, seed))
    hs = hits(rows)
    if not hs:
        return []
    plan = state_plan(rows)
    sd = pathlib.Path(state_dir)
    got = {r['s']: r for r in read_gz(sd / f'{cand}_{seed}.jsonl.gz')}
    prox = {r['hit']: r for r in read_gz(sd / f'{cand}_{seed}.hits.jsonl.gz')}
    if cand == TEACHER:
        seg, lp = None, {}
    else:
        pre = eval_prefix(cand, seed)
        obs = read_gz(str(pre) + '.obs.jsonl.gz')
        seg = stage3_segments([o['boss'] for o in obs], [int(r['pre']['logical_frame']) for r in rows])
        fat = json.loads(pathlib.Path(str(pre) + '.fatal.json').read_text())
        lp = {int(e['action_index']): e for e in fat['events']}
    out = []
    for h in hs:
        ai = int(rows[h]['action_index'])
        ev = lp.get(ai)
        r = {'cand': cand, 'seed': seed, 'hit': h, 'logical_frame': int(rows[h]['pre']['logical_frame']),
             'segment': seg[h] if seg else 'n/a',
             'laser_proximate_m54': (ev['class'] in ('laser_proximate', 'both')) if ev else None,
             'm54_fatal_class': ev['class'] if ev else None,
             'laser_within_48': prox[h]['laser_within_48'], 'nomove_within_48': prox[h]['nomove_within_48'],
             'laser_clearance_px': prox[h]['laser_clearance_px'], 'nomove_min_dist_px': prox[h]['nomove_min_dist_px'],
             'active_lasers': prox[h]['active_lasers'],
             'safe_n': {}, 'avoidable': {}, 'safe': {}, 'executed': {}}
        for p in (p for p in plan if p['hit'] == h):
            k = str(p['k'])
            if p['s'] is None:
                r['safe_n'][k] = r['avoidable'][k] = r['safe'][k] = r['executed'][k] = None
                r.setdefault('skips', {})[k] = p['skip']
                continue
            st = got[p['s']]
            r['safe'][k] = st['safe']
            r['safe_n'][k] = len(st['safe'])
            r['executed'][k] = st['executed']
            r['avoidable'][k] = bool(st['safe']) and st['executed'] not in st['safe']
        out.append(r)
    return out


def finalize(out_dir, write=True):
    d = pathlib.Path(out_dir)
    jobs = json.loads((d / 'jobs.json').read_text()) if (d / 'jobs.json').exists() else {}
    per, tch, missing = [], [], []
    for c in CANDS + [TEACHER]:
        for s in SEEDS:
            if not hits(read_gz(trace_path(c, s))):
                continue
            key = f'{c}_{s}'
            if jobs.get(key, {}).get('rc') != 0 or not (d / 'states' / f'{key}.jsonl.gz').exists():
                missing.append(key)
                continue
            (tch if c == TEACHER else per).extend(per_hit_rows(d / 'states', c, s))
    complete = not any(not m.startswith(TEACHER) for m in missing)
    agg = aggregate(per, tch, complete=complete)
    cost = {'replay': 0, 'oracle_frames': 0}
    for f in sorted((d / 'states').glob('*.jsonl.gz')):
        if f.name.endswith('.hits.jsonl.gz'):
            continue
        for r in read_gz(f):
            cost['oracle_frames'] += sum(o['frames'] for o in r['teacher'].values()) + \
                sum(o['frames'] for o in r['student'].values())
    for k, v in sorted(jobs.items()):
        if v.get('rc') == 0 and v.get('summary'):
            cost['replay'] += v['summary']['cost']['replay']
    res = {'task': TASK_ID, 'aggregate': agg, 'missing_or_failed_jobs': missing,
           'decisions_states_and_replay': cost,
           'continuation_set': ['v3.1 teacher (unmasked first argmax, margin 3, velocity_mode fd_nomove)',
                                'student under test (TSKILL3 v1, mask on, deterministic argmax)'],
           'offsets': list(OFFSETS), 'k_hold': K_HOLD, 'horizon': H}
    if write:
        write_gz(d / 'per_hit.jsonl.gz', per + tch)
        (d / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    return res


def cmd_finalize(a):
    r = finalize(a.out_dir)
    print(json.dumps({'verdict': r['aggregate']['verdict'], 'p_trap': r['aggregate']['p_trap'],
                      'hits': r['aggregate']['hits'], 'missing': r['missing_or_failed_jobs']}))


def cmd_recompute(a):
    d = pathlib.Path(a.out_dir)
    committed = json.loads((d / 'result.json').read_text())
    r = finalize(d, write=False)
    ok = r == committed
    print(json.dumps({'result_reproduced': ok, 'verdict': r['aggregate']['verdict']}))
    if not ok:
        sys.exit(1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    for name in ('replaycheck', 'episode', 'fresh', 'checks', 'run'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        if name in ('replaycheck', 'episode', 'fresh'):
            s.add_argument('--cand', choices=CANDS + [TEACHER], required=True)
            s.add_argument('--seed', type=int, required=True)
        if name == 'episode':
            s.add_argument('--out', required=True)
            s.add_argument('--only-states')
        if name == 'fresh':
            s.add_argument('--s', type=int, required=True)
            s.add_argument('--action', type=int, required=True)
            s.add_argument('--policy', choices=['teacher', 'student'], required=True)
        if name in ('checks', 'run'):
            s.add_argument('--out-dir', required=True)
            s.add_argument('--nothreads-shim', required=True)
        if name == 'run':
            s.add_argument('--nproc', type=int, default=os.cpu_count() or 1)
            s.add_argument('--spent', type=int, default=0)
    for name in ('finalize', 'recompute'):
        s = sub.add_parser(name)
        s.add_argument('out_dir')
    a = p.parse_args(argv)
    {'replaycheck': cmd_replaycheck, 'episode': cmd_episode, 'fresh': cmd_fresh, 'checks': cmd_checks,
     'run': cmd_run, 'finalize': cmd_finalize, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    main()
