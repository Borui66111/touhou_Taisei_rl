#!/usr/bin/env python3
"""M15 / E14: PPO core fixes -- separate actor/critic + running observation normalisation
(claude/taisei-rsi-worker-brief-20261129-f.md, carried unchanged into -g, task M15).

Preregistration: ledger PREREGISTRATION below. Rebuilt simulator (public Taisei 5668c41b + patch),
Stage 1 Easy, Reimu A, 1-frame actions, 10k-frame episode cap. One process per training run and per
evaluation episode; independent jobs run in parallel up to nproc (strategy §7).

Hypothesis H14: the legacy PPO's shared actor-critic trunk and unnormalised observations impair
learning; separate networks plus running observation normalisation learn better from scratch.

Arms (paired by training seed 48800 / 48900 / 49000 = torch seed; training episodes reset with game
seeds 47000, 47001, ... cycled in 47000-47999, disjoint from 42152-42167 and 43000-43099):
  shared  E11's v2 arm with the v2.1 values: SkillActorCritic 546->128->128 tanh shared trunk.
  core    torch_ppo.CoreSkillActorCritic: separate actor and critic MLPs (each 546->128->128 tanh)
          + RunningObsNorm (running mean/std, clip 10; updated once per rollout after the PPO update,
          frozen at evaluation; statistics saved in the checkpoint). Everything else identical.
  Both: reward v2.1 (survival +1, death -300, Bomb -100, shaping w = 250 with S = 29.4489 and
  shaping_gamma 0.999, conditional stay penalty -3.0 at regret > 5, x0.01), gamma 0.999, entropy
  0.01, wall mask (ppo_v2, margin 12) in rollout/update, skills forced NONE, torch_ppo PPO defaults
  (lr 3e-4, rollout 512, 4 epochs, batch 64, clip 0.2, vf 0.5, GAE 0.95, global grad-norm 0.5),
  1,000,000 training decisions per candidate, torch threads 1 per process.
Evaluation: deterministic argmax, skills NONE, wall mask ON, no noise, dev seeds 42152-42159, 10k
  cap, traces with risk scores; FREEZE gate v2 (idle_audit.analyze_v2, movement_mask=True).
Budget: <= 1,200,000 decisions per candidate incl. failed attempts (1M + 8 x <= 10k); every job
  <= 2 h (timeout = failure, not evidence).

Preregistered criteria (brief M15, unchanged):
  SUPPORTED   core mean > shared mean on 3/3 training seeds AND mean(core) >= 1.3 x mean(shared)
              AND core PASSES FREEZE gate v2 on >= 2/3.
  FALSIFIED   mean(core) <= 1.05 x mean(shared) OR core loses (core < shared) on >= 2/3.
  otherwise INDETERMINATE; any incomplete candidate -> INDETERMINATE.
Secondary (preregistered, reported regardless): does either arm reach the heuristic's 1,654.8 on
  42152-42159 at 1M (per candidate and per arm mean); the slope of the learning curve (mean finished
  episode alive frames per rollout, OLS per 100k decisions) over the last 25% of training; explained
  variance and movement entropy; per-arm behavioural diversity (pairwise identical per-seed outcomes).

Modes: run (parent) / train / episode (children) / finalize / recompute (pure).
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

PREREGISTRATION = 'T-20261128-91'
TASK_ID = 'M15'
STAGE, EASY = 1, 1
TRAIN_SEEDS = [48800, 48900, 49000]
ARMS = ['shared', 'core']
EVAL_SEEDS = list(range(42152, 42160))
SEALED = set(range(43000, 43100))
DEV = set(range(42152, 42168))
GAME_SEED_BASE = 47000
TRAIN_DECISIONS = 1_000_000
ROLLOUT = 512
CAP = 1_200_000
MAX_EPISODE = 10_000
JOB_TIMEOUT_S = 2 * 3600
S = 29.4489  # M10, T-20261128-81
V21_ENV = dict(reward_version='v2', shaping_scale=S, shaping_weight=250.0, shaping_gamma=0.999, stay_penalty=-3.0)
GAMMA, ENTROPY = 0.999, 0.01
HEURISTIC_42152_42159 = 1654.75   # T-66 reference (E11 result.json references)
SUPPORT_RATIO, FALSIFY_RATIO, MIN_GATE_PASS = 1.3, 1.05, 2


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


def cand(arm, seed):
    return f'{arm}_{seed}'


# ------------------------------------------------------------------ pure (tested)
def verdict(means, gates, complete):
    """means[arm][seed] = mean alive frames (8 dev seeds); gates[seed] = core FREEZE gate v2."""
    if not complete:
        return 'INDETERMINATE', 'incomplete candidate (failed/timeout job or budget skip)'
    sh = [means['shared'][s] for s in TRAIN_SEEDS]
    co = [means['core'][s] for s in TRAIN_SEEDS]
    ms, mc = math.fsum(sh) / 3, math.fsum(co) / 3
    wins = sum(c > s for s, c in zip(sh, co))
    losses = sum(c < s for s, c in zip(sh, co))
    ratio = mc / ms if ms else float('inf')
    passes = sum(gates[s] == 'PASS' for s in TRAIN_SEEDS)
    if wins == 3 and mc >= SUPPORT_RATIO * ms and passes >= MIN_GATE_PASS:
        return 'SUPPORTED', f'core wins 3/3, ratio {ratio:.3f} >= 1.3, gate v2 PASS {passes}/3'
    if mc <= FALSIFY_RATIO * ms or losses >= 2:
        return 'FALSIFIED', f'ratio {ratio:.3f} (<= 1.05?) ; core loses {losses}/3'
    return 'INDETERMINATE', f'ratio {ratio:.3f}, core wins {wins}/3, gate v2 PASS {passes}/3'


def ols_slope(points):
    """Least-squares slope of y on x; None for < 2 distinct x."""
    pts = [(float(x), float(y)) for x, y in points if y is not None]
    if len(pts) < 2:
        return None
    mx = math.fsum(x for x, _ in pts) / len(pts)
    my = math.fsum(y for _, y in pts) / len(pts)
    sxx = math.fsum((x - mx) ** 2 for x, _ in pts)
    if sxx == 0:
        return None
    return math.fsum((x - mx) * (y - my) for x, y in pts) / sxx


def last_quarter_slope(rows, total=TRAIN_DECISIONS):
    """Slope (alive frames per 100k decisions) of mean finished-episode alive frames vs steps over
    the rollouts whose end step is >= 75% of training."""
    pts = [(r['steps'] / 100_000, r.get('mean_finished_episode_alive_frames')) for r in rows
           if r['steps'] >= 0.75 * total]
    return ols_slope(pts)


def diversity(per_seed):
    """per_seed[train_seed] = list of per-eval-seed alive frames. Pairwise identical-outcome counts."""
    seeds = sorted(per_seed)
    out = {}
    for i, a in enumerate(seeds):
        for b in seeds[i + 1:]:
            out[f'{a}_vs_{b}'] = sum(x == y for x, y in zip(per_seed[a], per_seed[b]))
    return out


def divergence_step(rows_a, rows_b):
    for a, b in zip(rows_a, rows_b):
        if a['movement_action'] != b['movement_action']:
            return a['action_index']
    return None


def shaping_share(components):
    keys = ('survival', 'death', 'bomb', 'graze', 'damage', 'win', 'shaping', 'stay')
    denom = math.fsum(abs(components.get(k, 0.0)) for k in keys)
    return abs(components.get('shaping', 0.0)) / denom if denom else 0.0


# ------------------------------------------------------------------ native children
def _cfg(a):
    from native_rl.env import EnvConfig
    return EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=STAGE, difficulty=EASY,
                     practice=False, max_frames=MAX_EPISODE, **V21_ENV)


def cmd_train(a):
    import torch
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    torch_ppo.train(_cfg(a), outfile=a.out, total_steps=TRAIN_DECISIONS, rollout_steps=ROLLOUT,
                    learning_rate=3e-4, seed=a.seed, gamma=GAMMA, log_path=a.log, policy_type='skill',
                    skill_action_mask=True, entropy_coef=ENTROPY, movement_mask=True,
                    force_skill_none=True, game_seed_base=GAME_SEED_BASE, architecture=a.arm,
                    legacy_stale_mask_obs=True)  # W-1: reproduce the committed E14 run


def cmd_episode(a):
    import torch
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    if a.eval_seed in SEALED or a.eval_seed not in EVAL_SEEDS:
        sys.exit('development evaluation seeds 42152-42159 only')
    trace = []
    reports = torch_ppo.evaluate(_cfg(a), a.model, episodes=1, seed=a.eval_seed, sampled=False,
                                 trace_callback=trace.append, force_skill_none=True,
                                 movement_mask=True, trace_scores=True)
    write_gz(a.out_prefix + '.trace.jsonl.gz', trace)
    write_gz(a.out_prefix + '.report.jsonl.gz', reports)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def run_parallel(specs, nproc, jobs, jobs_path):
    """specs: list of dict(candidate, job, cmd, err, decisions_fn). Up to nproc at once."""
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


def cmd_run(a):
    import torch
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs_path = out / 'jobs.json'
    jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else []
    nproc = os.cpu_count() or 1
    prov = {'library_sha256': sha256(a.library), 'preregistration': PREREGISTRATION, 'torch': torch.__version__,
            'torch_threads_per_process': 1, 'nproc': nproc, 'python': sys.version.split()[0],
            'repo_head_at_run': subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                                               capture_output=True, text=True).stdout.strip()}
    (out / 'provenance.json').write_text(json.dumps(prov, indent=1) + '\n')
    done = {(j['candidate'], j['job']) for j in jobs}
    train_specs = []
    for seed in TRAIN_SEEDS:
        for arm in ARMS:
            c = cand(arm, seed)
            d = out / c
            d.mkdir(exist_ok=True)
            if (c, 'train') in done:
                continue
            train_specs.append({'candidate': c, 'job': 'train', 'err': str(d / 'train.stderr.txt'),
                                'cmd': [sys.executable, __file__, 'train', '--arm', arm, '--seed', str(seed),
                                        '--out', str(d / 'model.pt'), '--log', str(d / 'train.jsonl')] + _lib(a),
                                'after': lambda rc: {'decisions': TRAIN_DECISIONS}})
    run_parallel(train_specs, nproc, jobs, jobs_path)
    eval_specs = []
    for seed in TRAIN_SEEDS:
        for arm in ARMS:
            c = cand(arm, seed)
            d = out / c
            if not any(j['candidate'] == c and j['job'] == 'train' and j['rc'] == 0 for j in jobs):
                continue
            spent = sum(j.get('decisions') or 0 for j in jobs if j['candidate'] == c)
            for es in EVAL_SEEDS:
                if (c, f'eval_{es}') in done:
                    continue
                if spent + MAX_EPISODE > CAP:
                    jobs.append({'candidate': c, 'job': f'eval_{es}', 'skipped': 'budget'})
                    continue
                spent += MAX_EPISODE  # reserve the cap; the record holds the actual frames
                prefix = str(d / f'eval_{es}')

                def after(rc, prefix=prefix):
                    rep = read_gz(prefix + '.report.jsonl.gz')[0] if rc == 0 else None
                    return {'decisions': rep['frames'] if rep else MAX_EPISODE,
                            'alive_frames': rep['alive_frames'] if rep else None}
                eval_specs.append({'candidate': c, 'job': f'eval_{es}', 'err': prefix + '.stderr.txt',
                                   'cmd': [sys.executable, __file__, 'episode', '--arm', arm, '--model',
                                           str(d / 'model.pt'), '--eval-seed', str(es), '--out-prefix', prefix]
                                   + _lib(a), 'after': after})
    run_parallel(eval_specs, nproc, jobs, jobs_path)
    jobs_path.write_text(json.dumps(jobs, indent=1) + '\n')
    res = finalize(out)
    print(json.dumps({k: res[k] for k in ('verdict', 'reason', 'means')}, indent=1))
    return 0


def _train_summary(log):
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    comp = {}
    for r in rows:
        for k, v in (r.get('reward_components') or {}).items():
            comp.setdefault(k, []).append(v)
    comp = {k: math.fsum(v) for k, v in comp.items()}
    ev = [r.get('explained_variance') for r in rows if r.get('explained_variance') is not None]
    ent = [r.get('movement_entropy') for r in rows if r.get('movement_entropy') is not None]
    curve = [r.get('mean_finished_episode_alive_frames') for r in rows]
    every = max(1, len(rows) // 100)
    return {'updates': len(rows), 'decisions': rows[-1]['steps'] if rows else 0,
            'episodes': rows[-1]['episodes'] if rows else 0,
            'curve_every_n_rollouts': every,
            'curve_mean_finished_episode_alive_frames': curve[::every],
            'curve_steps': [r['steps'] for r in rows][::every],
            'last_quarter_slope_alive_frames_per_100k': last_quarter_slope(rows),
            'reward_component_totals_unscaled': comp, 'shaping_share': shaping_share(comp) if comp else None,
            'explained_variance_mean_last10': math.fsum(ev[-10:]) / len(ev[-10:]) if ev else None,
            'explained_variance_curve': ev[::every],
            'movement_entropy_mean_last10': math.fsum(ent[-10:]) / len(ent[-10:]) if ent else None,
            'movement_entropy_curve': ent[::every]}


def finalize(out):
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text())
    res = {'schema': 'e14_ppo_core_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'S': S, 'v21_env': V21_ENV, 'gamma': GAMMA, 'entropy': ENTROPY, 'candidates': {},
           'means': {arm: {} for arm in ARMS},
           'failed_jobs': [j for j in jobs if j.get('rc') not in (0, None)],
           'skipped_jobs': [j for j in jobs if j.get('skipped')],
           'references_42152_42159': {'heuristic': HEURISTIC_42152_42159,
                                      'e11_v2_means_w1': [1595.375, 1559.25, 1595.125]}}
    complete = not res['failed_jobs'] and not res['skipped_jobs']
    traces = {}
    for seed in TRAIN_SEEDS:
        for arm in ARMS:
            c = cand(arm, seed)
            d = out / c
            ent = {'decisions': sum(j.get('decisions') or 0 for j in jobs if j['candidate'] == c)}
            if (d / 'model.pt').exists():
                ent['model_sha256'] = sha256(d / 'model.pt')
            if (d / 'train.jsonl').exists():
                ent['training'] = _train_summary(d / 'train.jsonl')
            reps, rows = [], []
            for es in EVAL_SEEDS:
                p = d / f'eval_{es}.report.jsonl.gz'
                if p.exists():
                    reps.append(read_gz(p)[0])
                    tr = read_gz(d / f'eval_{es}.trace.jsonl.gz')
                    traces[(c, es)] = tr
                    rows += tr
            if len(reps) != len(EVAL_SEEDS):
                complete = False
            if reps:
                alive = [r['alive_frames'] for r in reps]
                ent.update({'per_seed_alive_frames': alive, 'mean_alive_frames': sum(alive) / len(alive),
                            'deaths': [r['deaths'] for r in reps], 'clears': sum(bool(r['cleared']) for r in reps),
                            'timeouts_10k_not_clears': sum(bool(r['truncated']) for r in reps),
                            'bombs_used': sum(r['bombs_used'] for r in reps),
                            'reaches_heuristic': sum(alive) / len(alive) >= HEURISTIC_42152_42159})
                audit = survival_dodge_audit.analyze(rows)['metrics']
                ent['audit_v2'] = {k: audit[k] for k in (
                    'hit_transitions', 'pre_vulnerable_death_transitions', 'fatal_boundary_decisions',
                    'fatal_outward_command_decisions', 'fraction_vulnerable_steps_near_boundary',
                    'fraction_vulnerable_steps_command_outward', 'fraction_vulnerable_steps_pinned')}
                fz = idle_audit.analyze_v2(rows, movement_mask=True)
                fz.pop('schema', None)
                ent['freeze'] = fz
                res['means'][arm][seed] = ent['mean_alive_frames']
            res['candidates'][c] = ent
    pairs = {}
    for seed in TRAIN_SEEDS:
        a, b = res['candidates'][cand('shared', seed)], res['candidates'][cand('core', seed)]
        if 'per_seed_alive_frames' in a and 'per_seed_alive_frames' in b:
            pairs[str(seed)] = {
                'paired_diff_core_minus_shared': [y - x for x, y in zip(a['per_seed_alive_frames'],
                                                                        b['per_seed_alive_frames'])],
                'divergence_step': {str(es): divergence_step(traces[(cand('shared', seed), es)],
                                                             traces[(cand('core', seed), es)])
                                    for es in EVAL_SEEDS
                                    if (cand('shared', seed), es) in traces and (cand('core', seed), es) in traces}}
    res['pairs'] = pairs
    res['diversity_identical_per_seed_outcomes'] = {
        arm: diversity({s: res['candidates'][cand(arm, s)]['per_seed_alive_frames'] for s in TRAIN_SEEDS
                        if 'per_seed_alive_frames' in res['candidates'][cand(arm, s)]}) for arm in ARMS}
    res['arm_means'] = {arm: (math.fsum(res['means'][arm].values()) / len(res['means'][arm]) if res['means'][arm] else None)
                        for arm in ARMS}
    res['arm_reaches_heuristic'] = {arm: (m is not None and m >= HEURISTIC_42152_42159)
                                    for arm, m in res['arm_means'].items()}
    if complete:
        gates = {s: res['candidates'][cand('core', s)]['freeze']['freeze_v2']['gate'] for s in TRAIN_SEEDS}
        res['core_gate_v2'] = {str(s): g for s, g in gates.items()}
        res['shared_gate_v2'] = {str(s): res['candidates'][cand('shared', s)]['freeze']['freeze_v2']['gate']
                                 for s in TRAIN_SEEDS}
        res['verdict'], res['reason'] = verdict(res['means'], gates, True)
    else:
        res['verdict'], res['reason'] = verdict(None, None, False)
    res['means'] = {arm: {str(k): v for k, v in m.items()} for arm, m in res['means'].items()}
    res['decisions_total'] = sum(j.get('decisions') or 0 for j in jobs)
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
    for name in ('run', 'train', 'episode'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
        if name == 'run':
            s.add_argument('--out-dir', required=True)
        else:
            s.add_argument('--arm', choices=ARMS, required=True)
        if name == 'train':
            s.add_argument('--seed', type=int, choices=TRAIN_SEEDS, required=True)
            s.add_argument('--out', required=True)
            s.add_argument('--log', required=True)
        if name == 'episode':
            s.add_argument('--model', required=True)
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
    return {'run': cmd_run, 'train': cmd_train, 'episode': cmd_episode, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
