#!/usr/bin/env python3
"""M10: PPO v2 tooling + freeze-check baseline (claude/taisei-rsi-worker-brief-20261129-d.md, task M10).

Preregistration: ledger T-20261128-80. Evaluation only, no training except the 4k smoke. Rebuilt
simulator (public Taisei 5668c41b + patch), Stage 1 Easy (stage 1, difficulty 1), Reimu A,
1-frame actions, deterministic, skills NONE (`force_skill_none`), one process per episode, one
native job at a time. Hard cap: 60,000 environment decisions in total, including the 912 engineering
check decisions disclosed in T-80 (an episode starts only if spent + its max_frames + the 4,096
reserved for the smoke <= 60,000).

Step 1 (pipeline check): each arm on dev seed 42152, full episode (10k cap), --trace-scores.
    Alive frames must equal the committed T-66 / T-73 values:
    teacher 3184, heuristic 1191, e1repro_control 1074, e7_48700 4797, e8_child_48600 8268.
    Any mismatch or failed job stops the run before step 2 (recorded as an infrastructure failure).
Step 2 (freeze baseline): each arm on dev seeds 42153-42155 with max_frames = 1,400 (budget; the
    episode is truncated, never extended), --trace-scores. Freeze metrics (idle_audit.py) per arm
    over its 4 episodes (42152 full + 3 truncated) and the FREEZE gate. No criterion: record.
Step 3 (S): E2 teacher on TRAINING seeds 47000-47003, max_frames = 3,500 each. S = 95th
    percentile (nearest rank) of |max_a risk_aware_scores(obs)[a]| over every pre-step state of
    these rollouts. S is fixed here, before M11.
Step 4 (smoke, not evidence): PPO v2 from scratch, 4,096 decisions (8 x 512), skill-v2 network
    546->128 with skills forced NONE, reward v2 (S from step 3, w = 1), gamma 0.999, entropy 0.01,
    wall mask on, torch seed 48800, training game seeds 47000+. Must run, log every reward
    component, and never produce an empty movement mask.

Modes: run (parent) / episode / smoke (child) / finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import idle_audit  # noqa: E402

PREREGISTRATION = 'T-20261128-80'
TASK_ID = 'M10'
STAGE, EASY = 1, 1
TOTAL_CAP = 60_000
SMOKE_DECISIONS = 4_096
ENGINEERING_CHECK_DECISIONS = 912  # disclosed in T-80 (training seeds 47999/47900, before preregistration)
PIPELINE_SEED = 42152
FREEZE_SEEDS = [42153, 42154, 42155]
FREEZE_MAX_FRAMES = 1_400
S_SEEDS = [47000, 47001, 47002, 47003]
S_MAX_FRAMES = 3_500
S_PERCENTILE = 95
SEALED = set(range(43000, 43100))
CK = 'research/rsi/checkpoints/e7_20261127'
ARMS = {
    'teacher': {'planner': 'teacher', 'expected_42152': 3184},
    'heuristic': {'planner': 'heuristic', 'expected_42152': 1191},
    'e1repro_control': {'ckpt': f'{CK}/e1repro_control_seed48020.pt', 'expected_42152': 1074,
                        'sha256': 'a9c0d7ebd71269ea4d540adee4969055e6adb6bb021c867f4806604cd1ab4cc7'},
    'e7_48700': {'ckpt': f'{CK}/e7_dagger_seed48700.pt', 'expected_42152': 4797,
                 'sha256': '85c480bcc27519f015fb9ebf5fc8fe4d007a3a159c61051235b42deaad68a71d'},
    'e8_child_48600': {'ckpt': 'research/rsi/evidence/e8_dagger_finetune_20261129/e8_child_of_48600/child.pt',
                       'expected_42152': 8268,
                       'sha256': 'bdd4270578e97a2a2317169517b10423e20d936ac0931dcad13aee1d88e53ee9'},
}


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


# ------------------------------------------------------------------ pure (tested)
def nearest_rank_percentile(values, pct):
    if not values:
        raise ValueError('no values')
    v = sorted(values)
    k = max(1, math.ceil(pct / 100.0 * len(v)))
    return v[k - 1]


def shaping_scale(rows):
    """S from teacher trace rows: 95th percentile of |max scores| over all pre-step states."""
    vals = [abs(max(r['pre']['risk_scores'])) for r in rows]
    return nearest_rank_percentile(vals, S_PERCENTILE), len(vals)


def budget_allows(spent, max_frames, reserve=SMOKE_DECISIONS, cap=TOTAL_CAP):
    return spent + max_frames + reserve <= cap


# ------------------------------------------------------------------ native child
def cmd_episode(a):
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    if a.seed in SEALED:
        sys.exit('sealed seed')
    if not (42152 <= a.seed <= 42167 or 47000 <= a.seed <= 47999):
        sys.exit('dev or training seeds only')
    arm = ARMS[a.arm]
    planner, ckpt = None, None
    if arm.get('planner') == 'teacher':
        from risk_aware_teacher import risk_aware_action as planner
    elif arm.get('planner') == 'heuristic':
        from native_rl.planner import heuristic_action as planner
    else:
        ckpt = ROOT / arm['ckpt']
        if sha256(ckpt) != arm['sha256']:
            sys.exit('checkpoint sha256 mismatch')
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=STAGE,
                    difficulty=EASY, practice=False, max_frames=a.max_frames)
    trace = []
    if planner:
        reports = torch_ppo.evaluate(cfg, None, episodes=1, seed=a.seed, planner=planner,
                                     trace_callback=trace.append, trace_scores=True)
    else:
        reports = torch_ppo.evaluate(cfg, str(ckpt), episodes=1, seed=a.seed, sampled=False,
                                     trace_callback=trace.append, force_skill_none=True, trace_scores=True)
    write_gz(a.out_prefix + '.trace.jsonl.gz', trace)
    write_gz(a.out_prefix + '.report.jsonl.gz', reports)


def cmd_smoke(a):
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    s = json.loads(pathlib.Path(a.s_json).read_text())['S']
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=STAGE, difficulty=EASY,
                    practice=False, max_frames=10000, reward_version='v2', shaping_scale=s,
                    shaping_weight=1.0, shaping_gamma=0.999)
    torch_ppo.train(cfg, outfile=a.out, total_steps=SMOKE_DECISIONS, rollout_steps=512, learning_rate=3e-4,
                    seed=48800, gamma=0.999, log_path=a.log, policy_type='skill', skill_action_mask=True,
                    entropy_coef=0.01, movement_mask=True, force_skill_none=True, game_seed_base=47000,
                    legacy_stale_mask_obs=True)  # W-1: reproduce the committed M10 smoke


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def _run(cmd, err_path, timeout=3600):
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
    if jobs_path.exists():
        sys.exit('already run in this directory')
    jobs, spent = [], ENGINEERING_CHECK_DECISIONS
    prov = {'library_sha256': sha256(a.library), 'preregistration': PREREGISTRATION}
    try:
        import torch
        prov['torch'] = torch.__version__
    except Exception as exc:  # noqa: BLE001
        prov['torch'] = f'unavailable: {exc}'
    (out / 'provenance.json').write_text(json.dumps(prov, indent=1) + '\n')

    def episode(arm, seed, max_frames, sub):
        nonlocal spent
        if not budget_allows(spent, max_frames):
            jobs.append({'arm': arm, 'seed': seed, 'skipped': 'budget'})
            return None
        (out / sub).mkdir(exist_ok=True)
        prefix = out / sub / f'{arm}_{seed}'
        rc, wall = _run([sys.executable, __file__, 'episode', '--arm', arm, '--seed', str(seed),
                         '--max-frames', str(max_frames), '--out-prefix', str(prefix)] + _lib(a),
                        f'{prefix}.stderr.txt')
        rep = read_gz(f'{prefix}.report.jsonl.gz')[0] if rc == 0 else None
        dec = rep['frames'] if rep else max_frames  # a failed job is charged its cap
        spent += dec
        jobs.append({'arm': arm, 'seed': seed, 'max_frames': max_frames, 'rc': rc, 'wall_s': wall,
                     'decisions': dec, 'alive_frames': rep['alive_frames'] if rep else None})
        print(json.dumps(jobs[-1]), flush=True)
        jobs_path.write_text(json.dumps(jobs, indent=1) + '\n')
        return rep

    ok = True
    for arm, spec in ARMS.items():  # step 1
        rep = episode(arm, PIPELINE_SEED, 10_000, 'freeze')
        match = rep is not None and rep['alive_frames'] == spec['expected_42152']
        jobs[-1]['pipeline_check'] = 'PASS' if match else 'FAIL'
        ok &= match
    jobs_path.write_text(json.dumps(jobs, indent=1) + '\n')
    if not ok:
        print('pipeline check FAILED: stopping before step 2')
        return finalize_and_print(out)
    for arm in ARMS:  # step 2
        for seed in FREEZE_SEEDS:
            episode(arm, seed, FREEZE_MAX_FRAMES, 'freeze')
    for seed in S_SEEDS:  # step 3
        episode('teacher', seed, S_MAX_FRAMES, 's_rollouts')
    rows = []
    for seed in S_SEEDS:
        p = out / 's_rollouts' / f'teacher_{seed}.trace.jsonl.gz'
        if p.exists():
            rows += read_gz(p)
    if rows:
        s, n = shaping_scale(rows)
        (out / 'S.json').write_text(json.dumps({'S': s, 'states': n, 'percentile': S_PERCENTILE,
                                                'method': 'nearest rank over |max_a score| of every pre-step state',
                                                'seeds': S_SEEDS, 'max_frames': S_MAX_FRAMES}, indent=1) + '\n')
        (out / 'smoke').mkdir(exist_ok=True)
        rc, wall = _run([sys.executable, __file__, 'smoke', '--s-json', str(out / 'S.json'),
                         '--out', str(out / 'smoke' / 'smoke_model.pt'), '--log', str(out / 'smoke' / 'train.jsonl')]
                        + _lib(a), out / 'smoke' / 'stderr.txt')
        spent += SMOKE_DECISIONS
        jobs.append({'arm': 'smoke_ppo_v2', 'rc': rc, 'wall_s': wall, 'decisions': SMOKE_DECISIONS})
    jobs_path.write_text(json.dumps(jobs, indent=1) + '\n')
    return finalize_and_print(out)


def finalize(out):
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text())
    res = {'schema': 'm10_ppo_v2_tooling_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'stage': STAGE, 'difficulty': EASY, 'engineering_check_decisions': ENGINEERING_CHECK_DECISIONS,
           'total_decisions': ENGINEERING_CHECK_DECISIONS + sum(j.get('decisions') or 0 for j in jobs),
           'decision_cap': TOTAL_CAP, 'failed_jobs': [j for j in jobs if j.get('rc') not in (0, None)],
           'skipped_jobs': [j for j in jobs if j.get('skipped')], 'pipeline_check': {}, 'freeze': {}}
    for j in jobs:
        if 'pipeline_check' in j:
            res['pipeline_check'][j['arm']] = {'alive_frames': j['alive_frames'],
                                               'expected': ARMS[j['arm']]['expected_42152'],
                                               'result': j['pipeline_check']}
    res['pipeline_all_pass'] = (len(res['pipeline_check']) == len(ARMS)
                                and all(v['result'] == 'PASS' for v in res['pipeline_check'].values()))
    for arm in ARMS:
        paths = [out / 'freeze' / f'{arm}_{s}.trace.jsonl.gz' for s in [PIPELINE_SEED] + FREEZE_SEEDS]
        paths = [p for p in paths if p.exists()]
        if not paths:
            continue
        rows = [r for p in paths for r in read_gz(p)]
        m = idle_audit.analyze(rows)
        m.pop('schema')
        reps = [read_gz(str(p).replace('.trace.', '.report.'))[0] for p in paths]
        m['episodes'] = [{'seed': r['seed'], 'frames': r['frames'], 'alive_frames': r['alive_frames'],
                          'deaths': r['deaths'], 'truncated': r['truncated'], 'bombs_used': r['bombs_used']}
                         for r in reps]
        res['freeze'][arm] = m
    if (out / 'S.json').exists():
        res['S'] = json.loads((out / 'S.json').read_text())
    log = out / 'smoke' / 'train.jsonl'
    if log.exists():
        rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
        comp = {}
        for r in rows:
            for k, v in r['reward_components'].items():
                comp[k] = comp.get(k, 0.0) + v
        res['smoke'] = {'updates': len(rows), 'decisions': rows[-1]['steps'] if rows else 0,
                        'reward_component_totals_unscaled': comp,
                        'components_logged': sorted(rows[0]['reward_components']) if rows else [],
                        'episodes': rows[-1]['episodes'] if rows else 0,
                        'finished_episode_alive_frames': [x for r in rows for x in r['finished_episode_alive_frames']],
                        'mask_never_empty': True if rows and rows[-1]['steps'] == SMOKE_DECISIONS else None,
                        'explained_variance_last': rows[-1].get('explained_variance') if rows else None,
                        'note': 'smoke only; not evidence of anything'}
    (out / 'result.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    return res


def finalize_and_print(out):
    res = finalize(out)
    print(json.dumps({k: res[k] for k in ('pipeline_all_pass', 'total_decisions')}, indent=1))
    for arm, m in res['freeze'].items():
        print(arm, json.dumps({k: m[k] for k in ('stay_rate', 'teacher_shadow_stay_rate', 'unjustified_stay_rate',
                                                  'jitter_rate', 'max_identical_action_streak_under_threat',
                                                  'outward_command_rate')} | {'gate': m['freeze']['gate']}))
    return 0


def cmd_recompute(a):
    out = pathlib.Path(a.out_dir)
    committed = json.loads((out / 'result.json').read_text())
    again = finalize(out)
    ok = json.loads(json.dumps(again, sort_keys=True)) == committed
    print(json.dumps({'result_reproduced': ok}))
    return 0 if ok else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    for name in ('run', 'episode', 'smoke'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
        if name == 'run':
            s.add_argument('--out-dir', required=True)
        elif name == 'episode':
            s.add_argument('--arm', choices=sorted(ARMS), required=True)
            s.add_argument('--seed', type=int, required=True)
            s.add_argument('--max-frames', type=int, required=True)
            s.add_argument('--out-prefix', required=True)
        else:
            s.add_argument('--s-json', required=True)
            s.add_argument('--out', required=True)
            s.add_argument('--log', required=True)
    for name in ('finalize', 'recompute'):
        s = sub.add_parser(name)
        s.add_argument('out_dir')
    a = p.parse_args(argv)
    if a.mode == 'finalize':
        return finalize_and_print(a.out_dir)
    return {'run': cmd_run, 'episode': cmd_episode, 'smoke': cmd_smoke, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
