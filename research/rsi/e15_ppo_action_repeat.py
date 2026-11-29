#!/usr/bin/env python3
"""M18 / E15: PPO action repeat (frame-skip) k = 4 as the anti-dither fix
(claude/taisei-rsi-worker-brief-20261129-h.md, task M18).

Preregistration: ledger PREREGISTRATION below. Rebuilt simulator (public Taisei 5668c41b + patch),
Stage 1 Easy, Reimu A, one-frame env steps, 10k-frame episode cap. One process per training run and
per evaluation episode; independent jobs run in parallel up to nproc (strategy §7).

Hypothesis H18: PPO v2.1 deciding every k = 4 frames learns better survival and passes the jitter
rule more often than PPO v2.1 deciding every frame, at a matched budget of environment frames.

Arm k4 (new): torch_ppo.train(action_repeat=4): one decision holds its movement action for 4
  one-frame env steps (early stop at a terminal / truncation); decision reward sum_i 0.999**i r_i,
  decision discount 0.999**frames_held in GAE (lambda 0.95 per decision), so the v2.1 potential
  shaping telescopes exactly to 0.999**k Phi(s') - Phi(s). Wall mask evaluated at the decision
  state. Reward REWARD_PRESETS['v2.1'] (T-20261128-95), shared trunk SkillActorCritic, E14's other
  settings unchanged (lr 3e-4, rollout 512 DECISIONS, 4 epochs, batch 64, clip 0.2, vf 0.5,
  entropy 0.01, global grad-norm 0.5, skills forced NONE, gamma 0.999 per frame), training seeds
  48800 / 48900 / 49000 (= torch seed), training game seeds 47000+ (cycled in 47000-47999, as E14),
  1,000,000 ENV FRAMES per candidate (~250k decisions). QA-2 grad-norm telemetry on (report only).
Control: E14 `shared_48800/48900/49000` (T-20261128-94; 1585.25 / 2012.875 / 2689.875 on
  42152-42159), valid only because the determinism check passed before this preregistration
  (`detcheck`: E14 shared_48800 re-trained for its first 40 rollouts = 20,480 decisions with the
  current code; every log row identical to the committed train.jsonl). If it had failed the control
  would be run fresh (`--fresh-control`, 3 x 1M decisions).
Reference (report only): the E2 risk-aware teacher at k = 4 (decides on every 4th frame, holds).
Evaluation: deterministic argmax, same k, skills NONE, wall mask ON, no noise, dev seeds
  42152-42159, 10k cap, per-frame traces with risk scores and the pre-mask argmax (QA-5).
  FREEZE gate v2 on the per-frame action sequence (idle_audit.analyze_v2, movement_mask=True);
  per-decision freeze metrics reported as well.
Budget: <= 1,200,000 env frames per candidate incl. failed attempts (1M + 8 x <= 10k); every job
  <= 2 h (timeout = failure, not evidence).

Preregistered criteria (brief M18, unchanged):
  SUPPORTED   k4 > control on 3/3 seeds AND mean(k4) >= 1.3 x mean(control) AND k4 PASSES FREEZE gate
              v2 on >= 2/3 AND Bombs = 0.
  FALSIFIED   mean(k4) <= 1.05 x mean(control) OR k4 loses (k4 < control) on >= 2/3.
  otherwise INDETERMINATE; any incomplete candidate -> INDETERMINATE.
Mechanism (reported regardless): jitter per frame and per decision; unjustified-stay rate; EV
  curve; last-25% slope; QA-2 grad norms + clip factor; QA-5 mask-intervention rate.

Modes: detcheck / run (parent) / train / episode (children) / finalize / recompute (pure).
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

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import idle_audit  # noqa: E402
import survival_dodge_audit  # noqa: E402

PREREGISTRATION = 'T-20261128-98'
TASK_ID = 'M18'
STAGE, EASY = 1, 1
TRAIN_SEEDS = [48800, 48900, 49000]
K = 4
EVAL_SEEDS = list(range(42152, 42160))
SEALED = set(range(43000, 43100))
DEV = set(range(42152, 42168))
GAME_SEED_BASE = 47000
FRAME_BUDGET = 1_000_000
ROLLOUT = 512
CAP = 1_200_000
MAX_EPISODE = 10_000
JOB_TIMEOUT_S = 2 * 3600
GAMMA, ENTROPY = 0.999, 0.01
E14_DIR = HERE / 'evidence' / 'e14_ppo_core_20261129'
DETCHECK_ROLLOUTS = 40           # 40 x 512 = 20,480 decisions (brief: first 20k decisions)
HEURISTIC_42152_42159 = 1654.75  # T-66 reference
TEACHER_K1_42152_42159 = 6978.125  # E11 references (T-83)
SUPPORT_RATIO, FALSIFY_RATIO, MIN_GATE_PASS = 1.3, 1.05, 2


def v21_env():
    from native_rl.env import REWARD_PRESETS
    return dict(REWARD_PRESETS['v2.1'])


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_gz(path, rows):
    with gzip.GzipFile(path, 'wb', mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r) + '\n').encode())


def read_gz(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def read_jsonl(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text().splitlines() if line.strip()]


# ------------------------------------------------------------------ pure (tested)
def verdict(k4, control, gates, bombs, complete):
    """k4/control: {seed: mean alive frames on 42152-42159}; gates: {seed: k4 FREEZE gate v2}."""
    if not complete:
        return 'INDETERMINATE', 'incomplete candidate (failed/timeout job or budget skip)'
    a = [k4[s] for s in TRAIN_SEEDS]
    c = [control[s] for s in TRAIN_SEEDS]
    mk, mc = math.fsum(a) / 3, math.fsum(c) / 3
    wins = sum(x > y for x, y in zip(a, c))
    losses = sum(x < y for x, y in zip(a, c))
    ratio = mk / mc if mc else float('inf')
    passes = sum(gates[s] == 'PASS' for s in TRAIN_SEEDS)
    if wins == 3 and mk >= SUPPORT_RATIO * mc and passes >= MIN_GATE_PASS and bombs == 0:
        return 'SUPPORTED', f'k4 wins 3/3, ratio {ratio:.3f} >= 1.3, gate v2 PASS {passes}/3, Bombs 0'
    if mk <= FALSIFY_RATIO * mc or losses >= 2:
        return 'FALSIFIED', f'ratio {ratio:.3f} (<= 1.05?) ; k4 loses {losses}/3'
    return 'INDETERMINATE', f'ratio {ratio:.3f}, k4 wins {wins}/3, gate v2 PASS {passes}/3, Bombs {bombs}'


def detcheck_compare(new_rows, committed_rows, n=DETCHECK_ROLLOUTS):
    """Exact comparison of the first n train-log rows (every key, every value)."""
    if len(new_rows) < n or len(committed_rows) < n:
        return {'identical': False, 'reason': f'too few rows ({len(new_rows)} new, {len(committed_rows)} committed)'}
    for i in range(n):
        if new_rows[i] != committed_rows[i]:
            keys = sorted(k for k in set(new_rows[i]) | set(committed_rows[i])
                          if new_rows[i].get(k) != committed_rows[i].get(k))
            return {'identical': False, 'first_mismatch_row': i + 1, 'mismatch_keys': keys}
    return {'identical': True, 'rows_compared': n, 'decisions_compared': new_rows[n - 1]['steps']}


def decision_rows(rows):
    """Per-decision view of a per-frame action-repeat trace: the first frame of each decision, with
    action_index renumbered to the decision index (so idle_audit's consecutive-pair logic applies
    to consecutive decisions)."""
    out = []
    for r in rows:
        if r.get('repeat_index', 0) == 0:
            q = dict(r)
            q['action_index'] = r.get('decision_index', r['action_index'])
            out.append(q)
    return out


def mask_intervention(rows):
    d = [r for r in decision_rows(rows) if r.get('mask_intervened') is not None]
    n = len(d)
    hit = sum(bool(r['mask_intervened']) for r in d)
    return {'decisions': n, 'intervened': hit, 'rate': hit / n if n else None}


def ols_slope(points):
    pts = [(float(x), float(y)) for x, y in points if y is not None]
    if len(pts) < 2:
        return None
    mx = math.fsum(x for x, _ in pts) / len(pts)
    my = math.fsum(y for _, y in pts) / len(pts)
    sxx = math.fsum((x - mx) ** 2 for x, _ in pts)
    if sxx == 0:
        return None
    return math.fsum((x - mx) * (y - my) for x, y in pts) / sxx


def last_quarter_slope(rows, total=FRAME_BUDGET, key='frames'):
    """Slope (alive frames per 100k env frames) of mean finished-episode alive frames over the
    rollouts whose end (in env frames) is >= 75% of the budget."""
    pts = [(r[key] / 100_000, r.get('mean_finished_episode_alive_frames')) for r in rows
           if r[key] >= 0.75 * total]
    return ols_slope(pts)


def shaping_share(components):
    keys = ('survival', 'death', 'bomb', 'graze', 'damage', 'win', 'shaping', 'stay')
    denom = math.fsum(abs(components.get(k, 0.0)) for k in keys)
    return abs(components.get('shaping', 0.0)) / denom if denom else 0.0


def _mean(v):
    v = [x for x in v if x is not None]
    return math.fsum(v) / len(v) if v else None


def grad_summary(rows):
    g = [r['grad_telemetry'] for r in rows if r.get('grad_telemetry')]
    if not g:
        return None
    n = len(g)
    first, last = g[:max(1, n // 10)], g[-max(1, n // 10):]
    keys = ('actor_norm_mean', 'critic_norm_mean', 'shared_norm_mean', 'total_norm_mean',
            'clip_factor_mean', 'clipped_share')
    return {'updates': n,
            'all': {k: _mean([x[k] for x in g]) for k in keys},
            'first_10pct': {k: _mean([x[k] for x in first]) for k in keys},
            'last_10pct': {k: _mean([x[k] for x in last]) for k in keys},
            'clip_factor_min': min(x['clip_factor_min'] for x in g),
            'critic_over_actor_norm_ratio_mean': _mean([x['critic_norm_mean'] / x['actor_norm_mean']
                                                       for x in g if x['actor_norm_mean'] > 0])}


# ------------------------------------------------------------------ native children
def _cfg(a):
    from native_rl.env import EnvConfig
    return EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=STAGE, difficulty=EASY,
                     practice=False, max_frames=MAX_EPISODE, **v21_env())


def cmd_train(a):
    import torch
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    common = dict(rollout_steps=ROLLOUT, learning_rate=3e-4, seed=a.seed, gamma=GAMMA, log_path=a.log,
                  policy_type='skill', skill_action_mask=True, entropy_coef=ENTROPY, movement_mask=True,
                  force_skill_none=True, game_seed_base=a.game_seed_base, architecture='shared',
                  legacy_stale_mask_obs=True)  # W-1: reproduce the committed E15 run
    if a.arm == 'k4':
        budget = a.frame_budget or FRAME_BUDGET
        torch_ppo.train(_cfg(a), outfile=a.out, total_steps=budget, action_repeat=K, frame_budget=budget,
                        grad_telemetry=True, **common)
    elif a.arm == 'control':     # fresh E14-shared control (only if the determinism check fails)
        torch_ppo.train(_cfg(a), outfile=a.out, total_steps=FRAME_BUDGET, **common)
    elif a.arm == 'detcheck':    # E14 shared_48800, first 40 rollouts, current code, k = 1
        torch_ppo.train(_cfg(a), outfile=a.out, total_steps=DETCHECK_ROLLOUTS * ROLLOUT, **common)
    else:
        raise SystemExit('unknown arm')


def cmd_episode(a):
    import torch
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    if a.eval_seed in SEALED or a.eval_seed not in EVAL_SEEDS:
        sys.exit('development evaluation seeds 42152-42159 only')
    trace = []
    if a.arm == 'teacher_k4':
        from risk_aware_teacher import risk_aware_action
        reports = torch_ppo.evaluate(_cfg(a), None, episodes=1, seed=a.eval_seed, planner=risk_aware_action,
                                     trace_callback=trace.append, trace_scores=True, action_repeat=K)
    else:
        k = K if a.arm == 'k4' else 1
        reports = torch_ppo.evaluate(_cfg(a), a.model, episodes=1, seed=a.eval_seed, sampled=False,
                                     trace_callback=trace.append, force_skill_none=True,
                                     movement_mask=True, trace_scores=True, action_repeat=k,
                                     trace_unmasked_argmax=True)
    write_gz(a.out_prefix + '.trace.jsonl.gz', trace)
    write_gz(a.out_prefix + '.report.jsonl.gz', reports)


def cmd_detcheck(a):
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = out / 'detcheck_shared_48800.train.jsonl'
    if log.exists():
        log.unlink()
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    t0 = time.time()
    rc = subprocess.run([sys.executable, __file__, 'train', '--arm', 'detcheck', '--seed', '48800',
                         '--out', str(out / 'detcheck_model.pt'), '--log', str(log)] + _lib(a),
                        stdout=subprocess.DEVNULL, env=env).returncode
    res = {'rc': rc, 'wall_s': round(time.time() - t0, 1),
           'committed_log': str((E14_DIR / 'shared_48800' / 'train.jsonl').relative_to(ROOT)),
           'committed_log_sha256': sha256(E14_DIR / 'shared_48800' / 'train.jsonl'),
           'library_sha256': sha256(a.library)}
    if rc == 0:
        res.update(detcheck_compare(read_jsonl(log), read_jsonl(E14_DIR / 'shared_48800' / 'train.jsonl')))
        res['new_log_sha256'] = sha256(log)
    else:
        res['identical'] = False
    (out / 'detcheck.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    (out / 'detcheck_model.pt').unlink(missing_ok=True)
    print(json.dumps(res))
    return 0 if res.get('identical') else 1


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def run_parallel(specs, nproc, jobs, jobs_path):
    pending, running = list(specs), []
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    while pending or running:
        while pending and len(running) < nproc:
            sp = pending.pop(0)
            errf = open(sp['err'], 'w')
            p = subprocess.Popen(sp['cmd'], stdout=subprocess.DEVNULL, stderr=errf, env=env)
            running.append((sp, p, time.time(), errf))
        time.sleep(1.0)
        for item in list(running):
            sp, p, t0, errf = item
            rc = p.poll()
            if rc is None and time.time() - t0 > JOB_TIMEOUT_S:
                p.kill()
                p.wait()
                rc = 'timeout'
            if rc is None:
                continue
            errf.close()
            running.remove(item)
            rec = {'candidate': sp['candidate'], 'job': sp['job'], 'rc': rc, 'wall_s': round(time.time() - t0, 1)}
            rec.update(sp['after'](rc))
            if rc == 0 and pathlib.Path(sp['err']).stat().st_size == 0:
                pathlib.Path(sp['err']).unlink()
            jobs.append(rec)
            jobs_path.write_text(json.dumps(jobs, indent=1) + '\n')
            print(json.dumps(rec), flush=True)


def _train_frames(log):
    rows = read_jsonl(log) if pathlib.Path(log).exists() else []
    return rows[-1].get('frames', rows[-1]['steps']) if rows else None


def candidates(fresh_control):
    c = [f'k4_{s}' for s in TRAIN_SEEDS]
    if fresh_control:
        c += [f'control_{s}' for s in TRAIN_SEEDS]
    return c


def cmd_run(a):
    import torch
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs_path = out / 'jobs.json'
    jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else []
    nproc = os.cpu_count() or 1
    prov = {'library_sha256': sha256(a.library), 'preregistration': PREREGISTRATION, 'torch': torch.__version__,
            'torch_threads_per_process': 1, 'nproc': nproc, 'python': sys.version.split()[0],
            'fresh_control': bool(a.fresh_control), 'action_repeat': K, 'reward_preset': v21_env(),
            'repo_head_at_run': subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                                               capture_output=True, text=True).stdout.strip()}
    (out / 'provenance.json').write_text(json.dumps(prov, indent=1) + '\n')
    done = {(j['candidate'], j['job']) for j in jobs}
    train_specs = []
    for c in candidates(a.fresh_control):
        arm, seed = c.split('_')
        d = out / c
        d.mkdir(exist_ok=True)
        if (c, 'train') in done:
            continue
        log = d / 'train.jsonl'
        train_specs.append({'candidate': c, 'job': 'train', 'err': str(d / 'train.stderr.txt'),
                            'cmd': [sys.executable, __file__, 'train', '--arm', arm, '--seed', seed,
                                    '--out', str(d / 'model.pt'), '--log', str(log)] + _lib(a),
                            'after': lambda rc, log=log: {'decisions': _train_frames(log) if rc == 0 else CAP,
                                                          'unit': 'env_frames'}})
    run_parallel(train_specs, nproc, jobs, jobs_path)
    eval_specs = []
    evals = [(c, c.split('_')[0]) for c in candidates(a.fresh_control)] + [('teacher_k4', 'teacher_k4')]
    for c, arm in evals:
        d = out / c
        d.mkdir(exist_ok=True)
        if arm != 'teacher_k4' and not any(j['candidate'] == c and j['job'] == 'train' and j['rc'] == 0 for j in jobs):
            continue
        spent = sum(j.get('decisions') or 0 for j in jobs if j['candidate'] == c)
        for es in EVAL_SEEDS:
            if (c, f'eval_{es}') in done:
                continue
            if arm != 'teacher_k4' and spent + MAX_EPISODE > CAP:
                jobs.append({'candidate': c, 'job': f'eval_{es}', 'skipped': 'budget'})
                continue
            spent += MAX_EPISODE
            prefix = str(d / f'eval_{es}')

            def after(rc, prefix=prefix):
                rep = read_gz(prefix + '.report.jsonl.gz')[0] if rc == 0 else None
                return {'decisions': rep['frames'] if rep else MAX_EPISODE, 'unit': 'env_frames',
                        'alive_frames': rep['alive_frames'] if rep else None}
            cmd = [sys.executable, __file__, 'episode', '--arm', arm, '--eval-seed', str(es),
                   '--out-prefix', prefix] + _lib(a)
            if arm != 'teacher_k4':
                cmd += ['--model', str(d / 'model.pt')]
            eval_specs.append({'candidate': c, 'job': f'eval_{es}', 'err': prefix + '.stderr.txt',
                               'cmd': cmd, 'after': after})
    run_parallel(eval_specs, nproc, jobs, jobs_path)
    jobs_path.write_text(json.dumps(jobs, indent=1) + '\n')
    res = finalize(out)
    print(json.dumps({k: res[k] for k in ('verdict', 'reason', 'means')}, indent=1))
    return 0


def _train_summary(log):
    rows = read_jsonl(log)
    comp = {}
    for r in rows:
        for k, v in (r.get('reward_components') or {}).items():
            comp.setdefault(k, []).append(v)
    comp = {k: math.fsum(v) for k, v in comp.items()}
    ev = [r.get('explained_variance') for r in rows if r.get('explained_variance') is not None]
    ent = [r.get('movement_entropy') for r in rows if r.get('movement_entropy') is not None]
    curve = [r.get('mean_finished_episode_alive_frames') for r in rows]
    every = max(1, len(rows) // 100)
    key = 'frames' if rows and 'frames' in rows[-1] else 'steps'
    return {'updates': len(rows), 'decisions': rows[-1]['steps'] if rows else 0,
            'env_frames': rows[-1].get(key) if rows else 0,
            'episodes': rows[-1]['episodes'] if rows else 0,
            'curve_every_n_rollouts': every,
            'curve_mean_finished_episode_alive_frames': curve[::every],
            'curve_env_frames': [r[key] for r in rows][::every],
            'last_quarter_slope_alive_frames_per_100k_frames': last_quarter_slope(rows, key=key),
            'reward_component_totals_unscaled': comp, 'shaping_share': shaping_share(comp) if comp else None,
            'explained_variance_mean_last10': _mean(ev[-10:]),
            'explained_variance_curve': ev[::every],
            'movement_entropy_mean_last10': _mean(ent[-10:]),
            'movement_entropy_curve': ent[::every],
            'grad_telemetry': grad_summary(rows)}


def _freeze(rows):
    fz = idle_audit.analyze_v2(rows, movement_mask=True)
    fz.pop('schema', None)
    return fz


def _eval_block(d, rows_out=None):
    reps, rows = [], []
    for es in EVAL_SEEDS:
        p = d / f'eval_{es}.report.jsonl.gz'
        if p.exists():
            reps.append(read_gz(p)[0])
            rows += read_gz(d / f'eval_{es}.trace.jsonl.gz')
    ent = {}
    if reps:
        alive = [r['alive_frames'] for r in reps]
        ent.update({'per_seed_alive_frames': alive, 'mean_alive_frames': sum(alive) / len(alive),
                    'deaths': [r['deaths'] for r in reps], 'clears': sum(bool(r['cleared']) for r in reps),
                    'timeouts_10k_not_clears': sum(bool(r['truncated']) for r in reps),
                    'bombs_used': sum(r['bombs_used'] for r in reps),
                    'decisions_per_episode': [r.get('decisions') for r in reps],
                    'reaches_heuristic': sum(alive) / len(alive) >= HEURISTIC_42152_42159})
        audit = survival_dodge_audit.analyze(rows)['metrics']
        ent['audit_v2'] = {k: audit[k] for k in (
            'hit_transitions', 'pre_vulnerable_death_transitions', 'fatal_boundary_decisions',
            'fatal_outward_command_decisions', 'fraction_vulnerable_steps_near_boundary',
            'fraction_vulnerable_steps_command_outward', 'fraction_vulnerable_steps_pinned')}
        ent['freeze_per_frame'] = _freeze(rows)
        ent['freeze_per_decision'] = _freeze(decision_rows(rows))
        ent['mask_intervention'] = mask_intervention(rows)
    return ent, len(reps)


def finalize(out):
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text())
    prov = json.loads((out / 'provenance.json').read_text())
    fresh = bool(prov.get('fresh_control'))
    det = json.loads((out / 'detcheck.json').read_text()) if (out / 'detcheck.json').exists() else None
    res = {'schema': 'e15_ppo_action_repeat_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'action_repeat': K, 'frame_budget': FRAME_BUDGET, 'reward_preset': prov.get('reward_preset'),
           'gamma_per_frame': GAMMA, 'entropy': ENTROPY, 'candidates': {}, 'means': {'k4': {}, 'control': {}},
           'detcheck': det, 'control_source': 'fresh' if fresh else 'e14_committed_T-20261128-94',
           'failed_jobs': [j for j in jobs if j.get('rc') not in (0, None)],
           'skipped_jobs': [j for j in jobs if j.get('skipped')],
           'references_42152_42159': {'heuristic': HEURISTIC_42152_42159, 'teacher_k1': TEACHER_K1_42152_42159}}
    complete = not res['failed_jobs'] and not res['skipped_jobs']
    if not fresh and not (det and det.get('identical')):
        complete = False
        res['control_note'] = 'committed E14 control used without a passing determinism check: invalid'
    for c in candidates(fresh) + ['teacher_k4']:
        d = out / c
        ent = {'decisions_env_frames': sum(j.get('decisions') or 0 for j in jobs if j['candidate'] == c)}
        if (d / 'model.pt').exists():
            ent['model_sha256'] = sha256(d / 'model.pt')
        if (d / 'train.jsonl').exists():
            ent['training'] = _train_summary(d / 'train.jsonl')
        blk, n = _eval_block(d)
        ent.update(blk)
        if n != len(EVAL_SEEDS):
            complete = False
        res['candidates'][c] = ent
    for s in TRAIN_SEEDS:
        k = res['candidates'][f'k4_{s}']
        if 'mean_alive_frames' in k:
            res['means']['k4'][s] = k['mean_alive_frames']
    if fresh:
        for s in TRAIN_SEEDS:
            k = res['candidates'][f'control_{s}']
            if 'mean_alive_frames' in k:
                res['means']['control'][s] = k['mean_alive_frames']
    else:
        e14 = json.loads((E14_DIR / 'result.json').read_text())
        for s in TRAIN_SEEDS:
            e = e14['candidates'][f'shared_{s}']
            res['means']['control'][s] = e['mean_alive_frames']
            res['candidates'][f'control_e14_shared_{s}'] = {
                'per_seed_alive_frames': e['per_seed_alive_frames'], 'mean_alive_frames': e['mean_alive_frames'],
                'freeze_per_frame': e['freeze'], 'gate_v2': e['freeze']['freeze_v2']['gate'],
                'explained_variance_mean_last10': e['training']['explained_variance_mean_last10'],
                'last_quarter_slope_alive_frames_per_100k': e['training']['last_quarter_slope_alive_frames_per_100k'],
                'bombs_used': e['bombs_used'], 'source': 'research/rsi/evidence/e14_ppo_core_20261129/result.json'}
    pairs = {}
    for s in TRAIN_SEEDS:
        k = res['candidates'][f'k4_{s}']
        cc = res['candidates'][f'control_{s}' if fresh else f'control_e14_shared_{s}']
        if 'per_seed_alive_frames' in k and 'per_seed_alive_frames' in cc:
            pairs[str(s)] = [x - y for x, y in zip(k['per_seed_alive_frames'], cc['per_seed_alive_frames'])]
    res['paired_diff_k4_minus_control'] = pairs
    res['arm_means'] = {arm: (math.fsum(m.values()) / len(m) if m else None) for arm, m in res['means'].items()}
    bombs = sum(res['candidates'][f'k4_{s}'].get('bombs_used', 0) for s in TRAIN_SEEDS)
    res['k4_bombs_used'] = bombs
    if complete and len(res['means']['k4']) == 3 and len(res['means']['control']) == 3:
        gates = {s: res['candidates'][f'k4_{s}']['freeze_per_frame']['freeze_v2']['gate'] for s in TRAIN_SEEDS}
        res['k4_gate_v2_per_frame'] = {str(s): g for s, g in gates.items()}
        res['verdict'], res['reason'] = verdict(res['means']['k4'], res['means']['control'], gates, bombs, True)
    else:
        res['verdict'], res['reason'] = verdict(None, None, None, None, False)
    res['means'] = {arm: {str(k): v for k, v in m.items()} for arm, m in res['means'].items()}
    res['decisions_total_env_frames'] = sum(j.get('decisions') or 0 for j in jobs)
    (out / 'result.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    return res


def cmd_recompute(a):
    out = pathlib.Path(a.out_dir)
    committed = json.loads((out / 'result.json').read_text())
    again = json.loads(json.dumps(finalize(out), sort_keys=True))
    ok = again == committed
    print(json.dumps({'result_reproduced': ok}))
    return 0 if ok else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    for name in ('run', 'train', 'episode', 'detcheck'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
        if name in ('run', 'detcheck'):
            s.add_argument('--out-dir', required=True)
        if name == 'run':
            s.add_argument('--fresh-control', action='store_true')
        if name == 'train':
            s.add_argument('--arm', choices=['k4', 'control', 'detcheck'], required=True)
            s.add_argument('--seed', type=int, choices=TRAIN_SEEDS, required=True)
            s.add_argument('--out', required=True)
            s.add_argument('--log', required=True)
            s.add_argument('--game-seed-base', type=int, default=GAME_SEED_BASE)
            s.add_argument('--frame-budget', type=int, help='engineering smoke only (not the experiment)')
        if name == 'episode':
            s.add_argument('--arm', choices=['k4', 'control', 'teacher_k4'], required=True)
            s.add_argument('--model')
            s.add_argument('--eval-seed', type=int, required=True)
            s.add_argument('--out-prefix', required=True)
    for name in ('finalize', 'recompute'):
        s = sub.add_parser(name)
        s.add_argument('out_dir')
    a = p.parse_args(argv)
    if a.mode == 'finalize':
        res = finalize(a.out_dir)
        print(json.dumps({k: res[k] for k in ('verdict', 'reason', 'means')}, indent=1))
        return 0
    if a.mode == 'train' and not 47000 <= a.game_seed_base <= 47999:
        sys.exit('training game seeds 47000-47999 only')
    return {'run': cmd_run, 'train': cmd_train, 'episode': cmd_episode, 'detcheck': cmd_detcheck,
            'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
