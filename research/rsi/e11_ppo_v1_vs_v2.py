#!/usr/bin/env python3
"""M11 / E11: does PPO v2 beat PPO v1 from scratch? (claude/taisei-rsi-worker-brief-20261129-d.md, task M11)

Preregistration: ledger T-20261128-82. Rebuilt simulator (public Taisei 5668c41b + patch), Stage 1
Easy (stage 1, difficulty 1), Reimu A, 1-frame actions, 10k-frame episode cap. One process per
training run and per evaluation episode; one native job at a time.

Arms (paired by training seed 48800 / 48900 / 49000 = torch seed; both arms reset training
episodes with game seeds 47000, 47001, ... cycled in 47000-47999, disjoint from 42152-42167):
  v1  reward v1 (EnvConfig defaults), gamma 0.995, entropy 0.01, no wall mask.
  v2  reward v2 (S = 29.4489 from M10/T-81, w = 1, shaping_gamma 0.999), gamma 0.999, entropy 0.01,
      wall mask (ppo_v2, margin 12) in rollout and update.
  Both: SkillActorCritic 546->128 (skill-v2 contract, mask v2) with skills forced NONE
  (force_skill_none), PPO defaults of torch_ppo (lr 3e-4, rollout 512, 4 epochs, batch 64, clip 0.2,
  vf 0.5, GAE lambda 0.95, grad-norm 0.5), 150,000 training decisions.
Evaluation: deterministic argmax, skills NONE, no noise, dev seeds 42152-42159, 10k cap, traces with
  risk scores; v2 evaluated WITH the wall mask (part of the policy), v1 without.
Budget: <= 250,000 decisions per candidate incl. failed attempts (150k + <= 80k); an eval episode
  starts only if spent + 10,000 <= 250,000; every job <= 60 min (timeout = failure, not evidence).

Preregistered criteria (brief M11, unchanged):
  SUPPORTED  v2 mean alive > v1 mean alive for all 3 training seeds
             AND mean(v2 means) >= 1.5 * mean(v1 means)
             AND every v2 candidate PASSES the FREEZE gate (idle_audit, 8 eval episodes)
             AND fatal outward-wall commands (survival_dodge_audit v2) <= 1 per v2 candidate
                 (its 8 episodes, i.e. <= 1 of its up to 24 deaths)
  FALSIFIED  mean(v2 means) <= 1.1 * mean(v1 means) OR v2 mean < v1 mean on >= 2 of 3 seeds
  otherwise INDETERMINATE; any incomplete candidate (failed/timeout job, budget skip) ->
  INDETERMINATE (infrastructure failures are not evidence).

Modes: run (parent) / train / episode (children) / finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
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

PREREGISTRATION = 'T-20261128-82'
TASK_ID = 'M11'
STAGE, EASY = 1, 1
TRAIN_SEEDS = [48800, 48900, 49000]
ARMS = ['v1', 'v2']
EVAL_SEEDS = list(range(42152, 42160))
SEALED = set(range(43000, 43100))
GAME_SEED_BASE = 47000
TRAIN_DECISIONS = 150_000
ROLLOUT = 512
CAP = 250_000
MAX_EPISODE = 10_000
JOB_TIMEOUT_S = 3600
S = 29.4489  # M10, T-20261128-81 (research/rsi/evidence/m10_ppo_v2_tooling_20261129/S.json)
ARM_CFG = {
    'v1': dict(gamma=0.995, entropy_coef=0.01, movement_mask=False, env={}),
    'v2': dict(gamma=0.999, entropy_coef=0.01, movement_mask=True,
               env=dict(reward_version='v2', shaping_scale=S, shaping_weight=1.0, shaping_gamma=0.999)),
}
SUPPORT_RATIO, FALSIFY_RATIO, MAX_FATAL_OUTWARD = 1.5, 1.1, 1


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_gz(path, rows):
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')


def read_gz(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def cand(arm, seed):
    return f'{arm}_{seed}'


# ------------------------------------------------------------------ pure (tested)
def verdict(means, freeze_gates, fatal_outward, complete):
    """means[arm][seed] = mean alive frames; freeze_gates/fatal_outward for v2 candidates by seed."""
    if not complete:
        return 'INDETERMINATE', 'incomplete candidate (failed/timeout job or budget skip)'
    v1 = [means['v1'][s] for s in TRAIN_SEEDS]
    v2 = [means['v2'][s] for s in TRAIN_SEEDS]
    m1, m2 = sum(v1) / 3, sum(v2) / 3
    wins = sum(b > a for a, b in zip(v1, v2))
    losses = sum(b < a for a, b in zip(v1, v2))
    if m2 <= FALSIFY_RATIO * m1 or losses >= 2:
        return 'FALSIFIED', f'mean v2 {m2:.1f} vs v1 {m1:.1f} (ratio {m2 / m1 if m1 else float("inf"):.3f}); v2 loses {losses}/3'
    ok = (wins == 3 and m2 >= SUPPORT_RATIO * m1
          and all(freeze_gates[s] == 'PASS' for s in TRAIN_SEEDS)
          and all(fatal_outward[s] <= MAX_FATAL_OUTWARD for s in TRAIN_SEEDS))
    if ok:
        return 'SUPPORTED', f'v2 wins 3/3, ratio {m2 / m1:.3f} >= 1.5, all v2 FREEZE PASS, fatal outward <= 1'
    return 'INDETERMINATE', (f'ratio {m2 / m1 if m1 else float("inf"):.3f}, v2 wins {wins}/3, '
                             f'freeze {[freeze_gates[s] for s in TRAIN_SEEDS]}, '
                             f'fatal outward {[fatal_outward[s] for s in TRAIN_SEEDS]}')


def divergence_step(rows_a, rows_b):
    """First action index where two deterministic episodes on the same game seed command different
    movements (states are identical until then). None if one is a prefix of the other."""
    for a, b in zip(rows_a, rows_b):
        if a['movement_action'] != b['movement_action']:
            return a['action_index']
    return None


def shaping_share(components):
    """|shaping| / sum of |components| over the unscaled reward terms."""
    keys = ('survival', 'death', 'bomb', 'graze', 'damage', 'win', 'shaping', 'stay')
    denom = sum(abs(components.get(k, 0.0)) for k in keys)
    return abs(components.get('shaping', 0.0)) / denom if denom else 0.0


# ------------------------------------------------------------------ native children
def _cfg(a, arm, **extra):
    from native_rl.env import EnvConfig
    return EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=STAGE, difficulty=EASY,
                     practice=False, max_frames=MAX_EPISODE, **ARM_CFG[arm]['env'], **extra)


def cmd_train(a):
    from native_rl import torch_ppo
    c = ARM_CFG[a.arm]
    torch_ppo.train(_cfg(a, a.arm), outfile=a.out, total_steps=TRAIN_DECISIONS, rollout_steps=ROLLOUT,
                    learning_rate=3e-4, seed=a.seed, gamma=c['gamma'], log_path=a.log, policy_type='skill',
                    skill_action_mask=True, entropy_coef=c['entropy_coef'], movement_mask=c['movement_mask'],
                    force_skill_none=True, game_seed_base=GAME_SEED_BASE,
                    legacy_stale_mask_obs=True)  # W-1: reproduce the committed E11 run


def cmd_episode(a):
    from native_rl import torch_ppo
    if a.eval_seed in SEALED or a.eval_seed not in EVAL_SEEDS:
        sys.exit('development evaluation seeds 42152-42159 only')
    trace = []
    reports = torch_ppo.evaluate(_cfg(a, 'v1'), a.model, episodes=1, seed=a.eval_seed, sampled=False,
                                 trace_callback=trace.append, force_skill_none=True,
                                 movement_mask=ARM_CFG[a.arm]['movement_mask'], trace_scores=True)
    write_gz(a.out_prefix + '.trace.jsonl.gz', trace)
    write_gz(a.out_prefix + '.report.jsonl.gz', reports)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def _run(cmd, err_path, timeout=JOB_TIMEOUT_S):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        rc, err = p.returncode, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, err = 'timeout', str(e)
    if rc != 0:
        pathlib.Path(err_path).write_text(str(err)[-5000:])
    return rc, round(time.time() - t0, 1)


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs_path = out / 'jobs.json'
    jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else []
    prov = {'library_sha256': sha256(a.library), 'preregistration': PREREGISTRATION}
    import torch
    prov['torch'] = torch.__version__
    (out / 'provenance.json').write_text(json.dumps(prov, indent=1) + '\n')
    done = {(j['candidate'], j['job']) for j in jobs}
    for seed in TRAIN_SEEDS:
        for arm in ARMS:
            c = cand(arm, seed)
            d = out / c
            d.mkdir(exist_ok=True)
            spent = sum(j.get('decisions') or 0 for j in jobs if j['candidate'] == c)
            if (c, 'train') not in done:
                rc, wall = _run([sys.executable, __file__, 'train', '--arm', arm, '--seed', str(seed),
                                 '--out', str(d / 'model.pt'), '--log', str(d / 'train.jsonl')] + _lib(a),
                                d / 'train.stderr.txt')
                jobs.append({'candidate': c, 'job': 'train', 'rc': rc, 'wall_s': wall, 'decisions': TRAIN_DECISIONS})
                spent += TRAIN_DECISIONS
                jobs_path.write_text(json.dumps(jobs, indent=1) + '\n')
                print(json.dumps(jobs[-1]), flush=True)
            if not any(j['candidate'] == c and j['job'] == 'train' and j['rc'] == 0 for j in jobs):
                continue
            for es in EVAL_SEEDS:
                if (c, f'eval_{es}') in done:
                    continue
                if spent + MAX_EPISODE > CAP:
                    jobs.append({'candidate': c, 'job': f'eval_{es}', 'skipped': 'budget'})
                    continue
                prefix = d / f'eval_{es}'
                rc, wall = _run([sys.executable, __file__, 'episode', '--arm', arm, '--model', str(d / 'model.pt'),
                                 '--eval-seed', str(es), '--out-prefix', str(prefix)] + _lib(a),
                                f'{prefix}.stderr.txt')
                rep = read_gz(f'{prefix}.report.jsonl.gz')[0] if rc == 0 else None
                dec = rep['frames'] if rep else MAX_EPISODE  # a failed job is charged its cap
                spent += dec
                jobs.append({'candidate': c, 'job': f'eval_{es}', 'rc': rc, 'wall_s': wall, 'decisions': dec,
                             'alive_frames': rep['alive_frames'] if rep else None})
                jobs_path.write_text(json.dumps(jobs, indent=1) + '\n')
                print(json.dumps(jobs[-1]), flush=True)
    jobs_path.write_text(json.dumps(jobs, indent=1) + '\n')
    res = finalize(out)
    print(json.dumps({k: res[k] for k in ('verdict', 'reason', 'means')}, indent=1))
    return 0


def _train_summary(log):
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    comp = {}
    for r in rows:
        for k, v in (r.get('reward_components') or {}).items():
            comp[k] = comp.get(k, 0.0) + v
    ev = [r.get('explained_variance') for r in rows if r.get('explained_variance') is not None]
    return {'updates': len(rows), 'decisions': rows[-1]['steps'] if rows else 0,
            'episodes': rows[-1]['episodes'] if rows else 0,
            'curve_mean_finished_episode_alive_frames': [r.get('mean_finished_episode_alive_frames') for r in rows],
            'reward_component_totals_unscaled': comp, 'shaping_share': shaping_share(comp) if comp else None,
            'explained_variance_last': ev[-1] if ev else None,
            'explained_variance_mean_last10': sum(ev[-10:]) / len(ev[-10:]) if ev else None}


def finalize(out):
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text())
    res = {'schema': 'e11_ppo_v1_vs_v2_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'S': S, 'candidates': {}, 'means': {'v1': {}, 'v2': {}},
           'failed_jobs': [j for j in jobs if j.get('rc') not in (0, None)],
           'skipped_jobs': [j for j in jobs if j.get('skipped')]}
    complete = not res['failed_jobs'] and not res['skipped_jobs']
    traces = {}
    for seed in TRAIN_SEEDS:
        for arm in ARMS:
            c = cand(arm, seed)
            d = out / c
            ent = {'decisions': sum(j.get('decisions') or 0 for j in jobs if j['candidate'] == c)}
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
                            'bombs_used': sum(r['bombs_used'] for r in reps)})
                audit = survival_dodge_audit.analyze(rows)['metrics']
                ent['audit_v2'] = {k: audit[k] for k in (
                    'hit_transitions', 'pre_vulnerable_death_transitions', 'fatal_boundary_decisions',
                    'fatal_outward_command_decisions', 'fraction_vulnerable_steps_near_boundary',
                    'fraction_vulnerable_steps_command_outward', 'fraction_vulnerable_steps_pinned')}
                fz = idle_audit.analyze(rows)
                fz.pop('schema')
                ent['freeze'] = fz
                res['means'][arm][seed] = ent['mean_alive_frames']
            res['candidates'][c] = ent
    pairs = {}
    for seed in TRAIN_SEEDS:
        a, b = res['candidates'][cand('v1', seed)], res['candidates'][cand('v2', seed)]
        if 'per_seed_alive_frames' in a and 'per_seed_alive_frames' in b and len(a['per_seed_alive_frames']) == len(b['per_seed_alive_frames']):
            pairs[seed] = {'paired_diff_v2_minus_v1': [y - x for x, y in zip(a['per_seed_alive_frames'], b['per_seed_alive_frames'])],
                           'divergence_step': {es: divergence_step(traces[(cand('v1', seed), es)], traces[(cand('v2', seed), es)])
                                               for es in EVAL_SEEDS
                                               if (cand('v1', seed), es) in traces and (cand('v2', seed), es) in traces}}
    res['pairs'] = pairs
    if complete:
        v2 = {s: res['candidates'][cand('v2', s)] for s in TRAIN_SEEDS}
        res['verdict'], res['reason'] = verdict(res['means'], {s: v2[s]['freeze']['freeze']['gate'] for s in TRAIN_SEEDS},
                                                {s: v2[s]['audit_v2']['fatal_outward_command_decisions'] for s in TRAIN_SEEDS},
                                                True)
    else:
        res['verdict'], res['reason'] = verdict(None, None, None, False)
    res['means'] = {arm: {str(k): v for k, v in m.items()} for arm, m in res['means'].items()}
    res['pairs'] = {str(k): {'paired_diff_v2_minus_v1': v['paired_diff_v2_minus_v1'],
                             'divergence_step': {str(e): x for e, x in v['divergence_step'].items()}}
                    for k, v in pairs.items()}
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
