#!/usr/bin/env python3
"""M57 (brief 2026-12-01-b): death anatomy of the TSKILL3 students on Stage 1 Easy — avoidable dodging errors or
"nowhere to hide"? Measurement only (no training, no tuning; dev-seed episodes are only REPLAYED).

States: every hit (alive -> not-alive transition, pre alive and post not alive at one decision) in the six M51
primary (mask-on) episode sets (`m51_stage1_clears_20261201/maskon/<cand>/eval_<seed>.trace.jsonl.gz`, 152 hits).
For each hit decision h and k in {1, 15, 60} the state is the pre-step state of decision s = h - k. The offset is
SKIPPED (counted) if s < 0, or if the episode had an earlier hit h' and s is before that hit's respawn end
(the first decision j > h' whose pre-state is alive and not invulnerable; if there is none, skipped too).

Reconstruction: one process per episode replays the committed movement actions (skill NONE) through the M51
primary environment (E17 eval EnvConfig with the 20k cap, the family's TSKILL3 install as in M51), checks every
replayed row against the committed trace (pre and post: logical frame, player x/y, alive, deaths; fail closed),
and forks at each planned state. Labelling processes run single-threaded Taisei (oracle_nothreads.c shim,
TAISEI_LOG_ASYNC=0, 1 torch thread; m25.fork_jobs asserts 1 thread before every fork).

Oracle (M25 best-of code path, continuation set swapped): for each of the 18 movement actions, hold it K = 8
frames, then follow a continuation policy up to H = 120 frames (m25.continuation_policy, unchanged; hit =
'alive_drop': alive flag drop, deaths counter or LOST). Continuation set = {v3-m3 teacher (first argmax of
risk_aware_scores_geom(obs, raw bullets, margin 3), unmasked, as M37), the student under test (its committed
model.pt, sha256-checked, wall mask on, deterministic argmax, skill NONE)}. An action is SAFE if any continuation
survives H. Short-circuit (exact for the safe set): the student continuation is run only for actions whose
teacher continuation dies; per-action witnesses are therefore 'teacher' first.

Per hit: safe-set size at k = 1/15/60; avoidable error at k = the student's executed action at s is fatal under
the best-of while the safe set is non-empty; segment (m51.segment_labels on the M51 observer boss rows at the hit
decision: opening / midboss / post_midboss / boss phase a0-a3); family.

Verdict (preregistered, k = 15, pooled over hits with k = 15 not skipped): p_trap = share with an empty safe set.
  DODGE-LIMITED (H57 SUPPORTED) iff p_trap <= 0.10; SKILL-NEEDED (H57 FALSIFIED) iff p_trap >= 0.30; else MIXED.
Report only: p_trap per family and for boss-fight hits (Wilson 95% intervals); late recoverability = share of hits
with an empty safe set at k = 1 but not at k = 15; the same table for the v3-m3 teacher's own M37 Stage 1 hits
(committed s1_m3 traces, 16 dev seeds) with the continuation set {v3-m3} only (no student continuation: a lower
bound on its safe sets).

Modes: replaycheck / episode / fresh (native children) / fidelity / run (orchestration) / finalize / recompute.
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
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

TASK_ID = 'M57'
OFFSETS = (1, 15, 60)
VERDICT_K = 15
K_HOLD, H, H_PREFIX = 8, 120, 60
MARGIN = 3.0
P_SUPPORT, P_FALSIFY = 0.10, 0.30
HARD_STOP = 4_000_000
JOB_TIMEOUT_S = 2 * 3600
M51_DIR = HERE / 'evidence' / 'm51_stage1_clears_20261201'
M37_DIR = HERE / 'evidence' / 'm37_teacher_policy_20261130'
CANDS = list(m51.PRIMARY)
SEEDS = list(m51.EVAL_SEEDS)
SEALED = m51.SEALED
TEACHER = 'v3m3'
CHECK_EPISODE = ('e23_48500', 42152)
N_FIDELITY, FIDELITY_SEED = 20, 5757
ROW_KEYS = ('logical_frame', 'player_x', 'player_y', 'alive', 'deaths')
FIDELITY_KEYS = ('digest_end', 'digest_seq_sha256', 'alive', 'death_frame', 'frames')


def read_gz(p):
    with gzip.open(p, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_gz(p, rows):
    with gzip.GzipFile(p, 'wb', mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r, sort_keys=True) + '\n').encode())


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


# ------------------------------------------------------------------ pure: states, verdicts
def hits(rows):
    return [i for i, r in enumerate(rows) if r['pre']['alive'] and not r['post']['alive']]


def respawn_end(rows, h):
    return next((j for j in range(h + 1, len(rows)) if rows[j]['pre']['alive'] and not rows[j]['pre']['invulnerable']),
                None)


def state_plan(rows):
    """[{'hit': h, 'hit_n': n, 'k': k, 's': s or None, 'skip': reason or None}] for every hit and offset."""
    hs = hits(rows)
    out = []
    for n, h in enumerate(hs):
        floor = 0
        if n > 0:
            re = respawn_end(rows, hs[n - 1])
            floor = re if re is not None else h + 1
        for k in OFFSETS:
            s = h - k
            skip = 'before_frame0' if s < 0 else ('before_previous_respawn_end' if s < floor else None)
            out.append({'hit': h, 'hit_n': n, 'k': k, 's': None if skip else s, 'skip': skip})
    return out


def wilson(x, n, z=1.96):
    if not n:
        return None
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - w, 4), round(c + w, 4)]


def verdict(p_trap):
    if p_trap is None:
        return 'INDETERMINATE'
    if p_trap <= P_SUPPORT:
        return 'DODGE-LIMITED (H57 SUPPORTED)'
    if p_trap >= P_FALSIFY:
        return 'SKILL-NEEDED (H57 FALSIFIED)'
    return 'MIXED'


def best_of_safe(teacher, student):
    """teacher: {a: outcome}; student: {a: outcome} for teacher-fatal actions only. -> (safe list, witness map)."""
    safe, wit = [], {}
    for a in range(18):
        if teacher[str(a)]['alive']:
            safe.append(a)
            wit[a] = 'teacher'
        elif str(a) in student and student[str(a)]['alive']:
            safe.append(a)
            wit[a] = 'student'
    return safe, wit


def share(rows, pred):
    n = len(rows)
    x = sum(1 for r in rows if pred(r))
    return {'n': n, 'x': x, 'p': round(x / n, 4) if n else None, 'wilson95': wilson(x, n)}


def is_boss_fight(seg):
    return seg.startswith('boss')


def aggregate(per_hit, teacher_rows=None):
    """per_hit: one row per hit with 'safe_n' {k: int|None} (None = skipped), 'avoidable' {k: bool|None},
    'family', 'segment'."""
    def at(k):
        return [r for r in per_hit if r['safe_n'][str(k)] is not None]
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
    res['verdict'] = verdict(p)
    res['by_family'] = {f: share([r for r in v if r['family'] == f], lambda r: r['safe_n'][str(VERDICT_K)] == 0)
                        for f in sorted({r['family'] for r in per_hit})}
    res['boss_fight'] = share([r for r in v if is_boss_fight(r['segment'])], lambda r: r['safe_n'][str(VERDICT_K)] == 0)
    res['by_segment'] = {sg: share([r for r in v if m51.rollup(r['segment']) == sg],
                                   lambda r: r['safe_n'][str(VERDICT_K)] == 0)
                         for sg in sorted({m51.rollup(r['segment']) for r in per_hit})}
    both = [r for r in per_hit if r['safe_n']['1'] is not None and r['safe_n']['15'] is not None]
    res['late_recoverability'] = share([r for r in both if r['safe_n']['1'] == 0],
                                       lambda r: r['safe_n']['15'] > 0)
    res['late_recoverability_of_all'] = share(both, lambda r: r['safe_n']['1'] == 0 and r['safe_n']['15'] > 0)
    if teacher_rows is not None:
        res['teacher_m37_report_only'] = aggregate(teacher_rows)
    return res


def m51_hit_table():
    """{cand: {seed: [hit decisions]}} from the committed M51 primary traces (pure)."""
    out = {}
    for c in CANDS:
        out[c] = {}
        for s in SEEDS:
            out[c][s] = hits(read_gz(M51_DIR / 'maskon' / c / f'eval_{s}.trace.jsonl.gz'))
    return out


def m37_trace(seed):
    return M37_DIR / 'eval' / 's1_m3' / f'{seed}.trace.jsonl.gz'


def planned_episodes(include_teacher=True):
    eps = []
    for c in CANDS:
        for s in SEEDS:
            rows = read_gz(M51_DIR / 'maskon' / c / f'eval_{s}.trace.jsonl.gz')
            plan = [p for p in state_plan(rows) if p['s'] is not None]
            if plan:
                eps.append({'cand': c, 'seed': s, 'states': len({p['s'] for p in plan}),
                            'replay_to': max(p['s'] for p in plan)})
    if include_teacher:
        for s in SEEDS:
            rows = read_gz(m37_trace(s))
            plan = [p for p in state_plan(rows) if p['s'] is not None]
            if plan:
                eps.append({'cand': TEACHER, 'seed': s, 'states': len({p['s'] for p in plan}),
                            'replay_to': max(p['s'] for p in plan)})
    return eps


def worst_case(eps):
    """Replay decisions + 18 x 2 x (K + H) per state (teacher-only episodes: 18 x 1 x 128)."""
    tot = 0
    for e in eps:
        per = 18 * (K_HOLD + H) * (1 if e['cand'] == TEACHER else 2)
        tot += e['replay_to'] + 1 + e['states'] * per
    return tot


# ------------------------------------------------------------------ native: env, policies, replay
def _env_and_policies(a, cand, need_student):
    import torch
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if a.seed in SEALED or a.seed not in SEEDS:
        sys.exit('development evaluation seeds 42152-42167 only (replay)')
    import e17_ppo_aux_oracle as e17
    import m36_teacher_geom as m36
    from risk_aware_teacher import risk_aware_scores_geom
    if cand == TEACHER:
        from native_rl.env import EnvConfig
        cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=1, difficulty=1,
                        practice=False, max_frames=20_000)
    else:
        m51._install(cand)
        ns = argparse.Namespace(library=a.library, resource_path=a.resource_path)
        cfg = dataclasses.replace(e17._cfg(ns), max_frames=m51.CAP)
    if int(cfg.difficulty) != 1 or int(cfg.stage_id) != 1:
        sys.exit('Stage 1 Easy only')
    env = torch_ppo.TaiseiEnv(cfg)
    holder = {'env': env}

    def teacher(obs):
        sc = risk_aware_scores_geom(obs, m36.raw_enemy_bullets(holder['env'], obs), MARGIN)
        return m36.label_of([float(x) for x in sc])
    pols = {'teacher': teacher}
    if need_student and cand != TEACHER:
        from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
        path = m51.model_path(cand)
        if sha256(path) != m51.committed_sha(cand):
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


def _trace(cand, seed):
    return read_gz(m37_trace(seed) if cand == TEACHER else M51_DIR / 'maskon' / cand / f'eval_{seed}.trace.jsonl.gz')


def _row_view(obs):
    p = obs['player']
    return {'logical_frame': int(obs['logical_frame']), 'player_x': float(p[0]), 'player_y': float(p[1]),
            'alive': bool(obs['skill_state'][0]), 'deaths': int(obs['deaths'])}


def _check(view, ref, where):
    for k in ROW_KEYS:
        if view[k] != ref[k]:
            raise RuntimeError(f'replay mismatch at {where}: {k} {view[k]!r} != {ref[k]!r}')


def replay(env, seed, rows, upto, on_state=None):
    """Reset, then step the committed movement actions of decisions 0..upto-1, checking pre/post rows; calls
    on_state(i, obs) before stepping decision i for i in the on_state keys. Returns obs at decision `upto`."""
    obs, _ = env.reset(seed=seed)
    for i in range(upto + 1):
        _check(_row_view(obs), rows[i]['pre'], f'decision {i} pre')
        if on_state is not None:
            on_state(i, obs)
        if i == upto:
            return obs
        obs, _, term, trunc, info = env.step((int(rows[i]['movement_action']), 0))
        _check(_row_view(obs), rows[i]['post'], f'decision {i} post')
        if (term or trunc) and i + 1 <= upto:
            raise RuntimeError(f'episode ended at decision {i} before {upto}')
    return obs


# ------------------------------------------------------------------ native children
def cmd_replaycheck(a):
    """Pipeline check: replay through this module's path reproduces the committed trace on every row up to the
    first hit (pre and post rows); in the labelling (shim) process."""
    rows = _trace(a.cand, a.seed)
    h = hits(rows)
    upto = h[0] + 1 if h else len(rows) - 1
    env, _ = _env_and_policies(a, a.cand, need_student=False)
    with env:
        replay(env, a.seed, rows, upto)
    print(json.dumps({'cand': a.cand, 'seed': a.seed, 'rows_checked': upto + 1, 'first_hit': h[0] if h else None,
                      'keys': ROW_KEYS, 'pass': True}))
    sys.stdout.flush()
    os._exit(0)


def cmd_episode(a):
    import m25_best_of_continuation as m25
    rows = _trace(a.cand, a.seed)
    plan = state_plan(rows)
    states = sorted({p['s'] for p in plan if p['s'] is not None})
    if a.only_states:
        states = sorted(int(x) for x in a.only_states.split(','))
    out_rows, cost = [], {'replay': 0, 'oracle_frames': 0}
    env, pols = _env_and_policies(a, a.cand, need_student=a.cand != TEACHER)
    t0 = time.time()

    def on_state(i, obs):
        if i not in states:
            return
        jobs = [(f't{x}', 'teacher', x) for x in range(18)]
        res_t, cpu1, _ = m25.fork_jobs(env, obs, jobs, 1, pols)
        teach = {str(x): res_t[f't{x}'] for x in range(18)}
        stud = {}
        if 'student' in pols:
            fatal = [x for x in range(18) if not teach[str(x)]['alive']]
            res_s, cpu2, _ = m25.fork_jobs(env, obs, [(f's{x}', 'student', x) for x in fatal], 1, pols)
            stud = {str(x): res_s[f's{x}'] for x in fatal}
        safe, wit = best_of_safe(teach, stud)
        cost['oracle_frames'] += sum(o['frames'] for o in teach.values()) + sum(o['frames'] for o in stud.values())
        slim = lambda o: {k: o[k] for k in ('alive', 'death_frame', 'frames', 'digest_end', 'digest_seq_sha256')}  # noqa: E731
        out_rows.append({'cand': a.cand, 'seed': a.seed, 's': i, 'logical_frame': int(obs['logical_frame']),
                         'executed': int(rows[i]['movement_action']), 'safe': safe,
                         'witness': {str(k): v for k, v in wit.items()},
                         'teacher': {k: slim(v) for k, v in teach.items()},
                         'student': {k: slim(v) for k, v in stud.items()}})
    with env:
        replay(env, a.seed, rows, max(states), on_state)
    cost['replay'] = max(states) + 1
    write_gz(a.out, out_rows)
    print(json.dumps({'cand': a.cand, 'seed': a.seed, 'states': len(out_rows), 'cost': cost,
                      'wall_s': round(time.time() - t0, 1)}))
    sys.stdout.flush()
    os._exit(0)


def cmd_fresh(a):
    """Fidelity: a normal (multi-threaded, no shim, no fork) process replays to state s and runs the continuation
    in-process; must equal the fork child's outcome."""
    import m25_best_of_continuation as m25
    rows = _trace(a.cand, a.seed)
    env, pols = _env_and_policies(a, a.cand, need_student=a.policy == 'student')
    with env:
        obs = replay(env, a.seed, rows, a.s)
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


def select_fidelity(fork_rows, n=N_FIDELITY, seed=FIDELITY_SEED):
    """n (state, action, policy) pairs from the check episode's fork outputs: student pairs only where they exist
    (teacher-fatal actions); 2/3 teacher, 1/3 student when possible."""
    rng = random.Random(seed)
    t_pairs = [(r['s'], int(x), 'teacher') for r in fork_rows for x in r['teacher']]
    s_pairs = [(r['s'], int(x), 'student') for r in fork_rows for x in r['student']]
    ns = min(len(s_pairs), n // 3)
    pick = rng.sample(sorted(s_pairs), ns) + rng.sample(sorted(t_pairs), n - ns)
    return sorted(pick)


def cmd_checks(a):
    """Before preregistration: (1) replay of the check episode reproduces the committed trace up to its first hit
    (shim process); (2) fork-vs-fresh fidelity on >= 20 (state, action, policy) pairs of the check episode."""
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    c, s = CHECK_EPISODE
    res = {'replaycheck': _run([sys.executable, __file__, 'replaycheck', *_lib(a), '--cand', c, '--seed', str(s)],
                               shim_env(a))}
    fork_out = out / f'{c}_{s}.fork.jsonl.gz'
    res['fork_episode'] = _run([sys.executable, __file__, 'episode', *_lib(a), '--cand', c, '--seed', str(s),
                                '--out', str(fork_out)], shim_env(a))
    fork_rows = read_gz(fork_out)
    pairs = select_fidelity(fork_rows)
    by = {r['s']: r for r in fork_rows}
    fid = []
    for (st, act, pol) in pairs:
        fresh = _run([sys.executable, __file__, 'fresh', *_lib(a), '--cand', c, '--seed', str(s), '--s', str(st),
                      '--action', str(act), '--policy', pol], plain_env())
        forked = by[st][pol][str(act)]
        fid.append({'s': st, 'action': act, 'policy': pol, 'fresh': fresh,
                    'equal': all(fresh[k] == forked[k] for k in FIDELITY_KEYS)})
    res['fidelity'] = {'pairs': len(fid), 'states': len({f['s'] for f in fid}), 'equal': sum(f['equal'] for f in fid),
                       'student_pairs': sum(f['policy'] == 'student' for f in fid), 'rows': fid}
    res['pass'] = bool(res['replaycheck']['pass'] and res['fidelity']['equal'] == len(fid) and len(fid) >= N_FIDELITY)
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
    rows = _trace(cand, seed)
    plan = state_plan(rows)
    got = {r['s']: r for r in read_gz(pathlib.Path(state_dir) / f'{cand}_{seed}.jsonl.gz')} if plan else {}
    if cand == TEACHER:
        seg = None
    else:
        obs = read_gz(M51_DIR / 'maskon' / cand / f'eval_{seed}.obs.jsonl.gz')
        seg = m51.segment_labels([o['boss'] for o in obs])
    out = []
    for h in hits(rows):
        r = {'cand': cand, 'seed': seed, 'hit': h, 'family': 'teacher' if cand == TEACHER else m51.MODELS[cand][2],
             'segment': seg[h] if seg else 'n/a', 'safe_n': {}, 'avoidable': {}, 'safe': {}, 'executed': {}}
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
    per, tch = [], []
    for c in CANDS:
        for s in SEEDS:
            per += per_hit_rows(d / 'states', c, s)
    for s in SEEDS:
        tch += per_hit_rows(d / 'states', TEACHER, s)
    agg = aggregate(per, tch)
    cost = {'replay': 0, 'oracle_frames': 0}
    for f in sorted((d / 'states').glob('*.jsonl.gz')):
        for r in read_gz(f):
            cost['oracle_frames'] += sum(o['frames'] for o in r['teacher'].values()) + \
                sum(o['frames'] for o in r['student'].values())
    for e in planned_episodes():
        cost['replay'] += e['replay_to'] + 1
    res = {'task': TASK_ID, 'aggregate': agg, 'decisions_states_and_replay': cost,
           'continuation_set': ['v3-m3 teacher (unmasked first argmax, margin 3)',
                                'student under test (mask on, deterministic argmax)'],
           'offsets': list(OFFSETS), 'k_hold': K_HOLD, 'horizon': H}
    if write:
        write_gz(d / 'per_hit.jsonl.gz', per + tch)
        (d / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    return res


def cmd_finalize(a):
    r = finalize(a.out_dir)
    print(json.dumps({'verdict': r['aggregate']['verdict'], 'p_trap': r['aggregate']['p_trap'],
                      'hits': r['aggregate']['hits']}))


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
