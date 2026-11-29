#!/usr/bin/env python3
"""E9: continued on-policy DAgger (ON) + compute-matched teacher-driven control (OFF) (brief M6).

Preregistration: ledger T-20261128-76 (claude/taisei-rsi-worker-brief-20261129-b.md, task M6).
Questions after E8 (T-20261128-73): (a) do on-policy gains keep accruing (H9a)? (b) is it the
on-policy states, or just 150k more teacher labels (H9b)?

Arm ON (grandchildren): each E8 child (e8_child_of_{48500,48600,48700}/child.pt, weights + Adam
    state) gets 4 DAgger iterations at beta = 0 x 20k decisions = 80k, E8 optimiser settings
    (Adam lr 1e-3, batch 512, 4 epochs, retrain on the aggregate after every iteration), NEW
    on-policy data only (the E8 data was never saved). Training seeds parent + 5000 + 1000*k
    (53500, 54600, 55700). Evaluated on all 16 dev seeds 42152-42167.
Arm OFF (compute-matched control vs E8): each E7 parent (weights + Adam state, as E8) gets 6
    iterations at beta = 1 (teacher drives every step) x 25k = 150k with exactly E8's training
    seed sequence (50500, 51600, 52700) and optimiser settings; the only difference from E8 is
    beta. Evaluated on dev seeds 42152-42159 and compared with the E8 child's committed values.
Reference policy for the divergence step (F2): the E8 child for both arms (shadow argmax on
    every evaluated state, no extra decisions).
Evaluation: Stage 1 Easy, 10k frames, deterministic argmax, skills forced NONE, exact
    native_rl.torch_ppo.evaluate path of T-66/M1/E8, one process per episode.

Budget (T-20261128-69): <= 250,000 decisions per candidate incl. failed attempts and pipeline
checks. An evaluation episode starts only if spent + 10,015 <= 250,000. Worst cases: ON 80k +
16 x 10,015 = 240,240 (+ G0 5,744 for the 48700 grandchild); OFF 150k + 8 x 10,015 = 230,120.

Modes: g0 / run (parent), train / eval-episode (child processes), finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import gzip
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

import e8_dagger_finetune as e8  # noqa: E402  (pure helpers; no torch at module level)
import e8a_imitation_gap as e8a  # noqa: E402
import survival_dodge_audit  # noqa: E402

PREREGISTRATION = 'T-20261128-76'
E8_DIR = 'research/rsi/evidence/e8_dagger_finetune_20261129'
E8_CHILDREN = {
    48500: 'c483c4eafc4bec28e23503205a0c2b02101b07ee4f8d7ace44694cec3d8477da',
    48600: 'bdd4270578e97a2a2317169517b10423e20d936ac0931dcad13aee1d88e53ee9',
    48700: '3a0725a1325a82ee5f9bd64d95b801ef9a9b9a5526451b0d7e528b525c523480',
}
PARENTS = e8.PARENTS  # E7 checkpoints (sha256)
SEEDS = {'ON': list(range(42152, 42168)), 'OFF': list(range(42152, 42160))}
ARMS = {
    'ON': dict(iterations=4, steps=20_000, beta=0.0),
    'OFF': dict(iterations=6, steps=25_000, beta=1.0),
}
LR, BATCH, EPOCHS = e8.LR, e8.BATCH, e8.EPOCHS
BUDGET, MAX_EPISODE_DECISIONS = 250_000, 10_015
FORBIDDEN = e8.FORBIDDEN
MECH_PARENT, MECH_SEEDS = 48700, [42152, 42153, 42154]
G0_PARENT, G0_SEED, G0_EXPECTED_ALIVE = 48700, 42152, 5544
TASK = e8.TASK


def train_seed(arm, parent):
    k = (parent - 48500) // 100
    return parent + (5000 if arm == 'ON' else 2000) + 1000 * k


def arm_dir(arm, parent):
    return f'e9_{arm.lower()}_of_{parent}'


def init_checkpoint(arm, parent):
    if arm == 'ON':
        return ROOT / E8_DIR / f'e8_child_of_{parent}' / 'child.pt', E8_CHILDREN[parent]
    return ROOT / e8.CKPT_DIR / f'e7_dagger_seed{parent}.pt', PARENTS[parent]


def reference_checkpoint(parent):
    return ROOT / E8_DIR / f'e8_child_of_{parent}' / 'child.pt'


def e8_reference(parent):
    """E8 child per-seed alive frames on the 16 dev seeds (committed result.json of T-73)."""
    res = json.loads((ROOT / E8_DIR / 'result.json').read_text())
    return {s['seed']: s['child_alive'] for s in res['children'][f'e8_child_of_{parent}']['per_seed']}


def e8_mechanism():
    """E8 child-48700 high-regret rates on 42152-42154 (T-73): overall, away from hits, pre-hit window."""
    m = json.loads((ROOT / E8_DIR / 'result.json').read_text())['mechanism_check']
    return {k: m[k].get('frac_regret_gt', {}).get('5.0') for k in ('all', 'rest', 'pre_hit_window')}


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs)


# ------------------------------------------------------------------ preregistered verdicts (tested)
def verdict_h9a(pairs, guardrails_ok, complete):
    """H9a (ON). pairs: {parent: (e8_child_16seed_mean, grandchild_16seed_mean)}. FALSIFIED first.
    FALSIFIED : mean over pairs of (gc - c) / c < +0.02, OR any gc < 0.9 * c.
    SUPPORTED : mean of grandchild means >= 5900, AND >= 2 of 3 gc > c, AND no gc < 0.9 * c,
                AND guardrails hold for every grandchild.
    INDETERMINATE otherwise, or if any evaluation is incomplete."""
    rel = {p: (g - c) / c for p, (c, g) in pairs.items()}
    ev = {'relative_change': rel, 'mean_relative_change': mean(rel.values()) if rel else None,
          'grandchild_mean_of_means': mean(g for _, g in pairs.values()) if pairs else None,
          'grandchildren_beating_e8_child': sum(g > c for c, g in pairs.values()),
          'guardrails_ok': guardrails_ok, 'evaluation_complete': complete}
    if not complete or len(pairs) != 3:
        return 'INDETERMINATE', ev
    regress = any(g < 0.9 * c for c, g in pairs.values())
    if ev['mean_relative_change'] < 0.02 or regress:
        return 'FALSIFIED', ev
    if ev['grandchild_mean_of_means'] >= 5900 and ev['grandchildren_beating_e8_child'] >= 2 and guardrails_ok:
        return 'SUPPORTED', ev
    return 'INDETERMINATE', ev


def verdict_h9b(pairs, complete):
    """H9b (OFF vs E8 on 42152-42159). pairs: {parent: (e8_child_8seed_mean, off_8seed_mean)}.
    advantage = (e8 - off) / off. SUPPORTED: e8 > off in all 3 pairs AND mean advantage >= +0.10.
    FALSIFIED: mean advantage <= 0. INDETERMINATE otherwise, or if any evaluation is incomplete."""
    adv = {p: (e - o) / o for p, (e, o) in pairs.items()}
    ev = {'relative_advantage_e8_over_off': adv,
          'mean_relative_advantage': mean(adv.values()) if adv else None,
          'pairs_e8_beats_off': sum(e > o for e, o in pairs.values()), 'evaluation_complete': complete}
    if not complete or len(pairs) != 3:
        return 'INDETERMINATE', ev
    if ev['mean_relative_advantage'] <= 0:
        return 'FALSIFIED', ev
    if ev['pairs_e8_beats_off'] == 3 and ev['mean_relative_advantage'] >= 0.10:
        return 'SUPPORTED', ev
    return 'INDETERMINATE', ev


def fatal_outward_limit(n_episodes):
    """<= 2 per 16 seeds, <= 1 per 8."""
    return n_episodes // 8


# ------------------------------------------------------------------ aggregation (pure)
def aggregate(out_dir):
    out_dir = pathlib.Path(out_dir)
    run = json.loads((out_dir / 'run_meta.json').read_text())
    res = {'schema': 'e9_dagger_continue_v1', 'brief_task': 'M6', 'preregistration': PREREGISTRATION,
           'sealed_final_seeds_used': 0, 'arms': {}, 'run_meta': run}
    g0_path = out_dir / 'g0.json'
    res['g0'] = json.loads(g0_path.read_text()) if g0_path.exists() else None
    means, complete, guard = {'ON': {}, 'OFF': {}}, {'ON': True, 'OFF': True}, {'ON': True, 'OFF': True}
    for arm in ARMS:
        for parent in PARENTS:
            name = arm_dir(arm, parent)
            cdir = out_dir / name
            ref = e8_reference(parent)
            seeds = SEEDS[arm]
            tl = cdir / 'train.jsonl'
            train_log = e8.read_jsonl(tl) if tl.exists() else []
            reports, trace_rows, per_seed, mech_steps = [], [], [], []
            for seed in seeds:
                rp = cdir / f'{seed}.report.jsonl.gz'
                if not rp.exists():
                    complete[arm] = False
                    per_seed.append({'seed': seed, 'status': 'not_run'})
                    continue
                rep = e8.read_jsonl(rp)[0]
                rows = e8.read_jsonl(cdir / f'{seed}.trace.jsonl.gz')
                steps = e8.load_steps(cdir / f'{seed}.steps.jsonl.gz')
                if len(rows) != len(steps) or len(rows) != rep['frames']:
                    raise ValueError(f'{name} {seed}: trace/steps/report length mismatch')
                reports.append(rep)
                trace_rows += rows
                if arm == 'ON' and parent == MECH_PARENT and seed in MECH_SEEDS:
                    mech_steps += steps
                per_seed.append({'seed': seed, 'e8_child_alive': ref[seed], 'alive': rep['alive_frames'],
                                 'paired_diff_vs_e8_child': rep['alive_frames'] - ref[seed],
                                 'divergence_step_vs_e8_child': e8.divergence_step(steps),
                                 'deaths': rep['deaths'], 'frames': rep['frames'],
                                 'timeout_10k_not_clear': bool(rep['truncated'] and not rep['cleared']),
                                 'high_regret_rate': e8a.summarize(steps).get('frac_regret_gt', {}).get('5.0')})
            audit = survival_dodge_audit.analyze(trace_rows) if trace_rows else None
            alive = [r['alive_frames'] for r in reports]
            bombs = sum(r['bombs_used'] for r in reports)
            fatal_out = audit['metrics']['fatal_outward_command_decisions'] if audit else None
            ok = bombs == 0 and fatal_out is not None and fatal_out <= fatal_outward_limit(len(seeds))
            guard[arm] = guard[arm] and ok
            train_decisions = ARMS[arm]['steps'] * len(train_log)
            pipeline = res['g0']['decisions'] if (res['g0'] and arm == 'ON' and parent == G0_PARENT) else 0
            eval_decisions = sum(r['frames'] for r in reports)
            init, init_sha = init_checkpoint(arm, parent)
            ref_mean = mean(ref[s] for s in seeds)
            cmean = mean(alive) if alive else None
            if len(train_log) != ARMS[arm]['iterations']:
                complete[arm] = False
            res['arms'][name] = {
                'arm': arm, 'init_checkpoint': str(init.relative_to(ROOT)), 'init_sha256': init_sha,
                'checkpoint': f'{name}/model.pt', 'training_seed_first': train_seed(arm, parent),
                'train_log': [{k: v for k, v in r.items() if k not in ('episodes', 'teacher_action_histogram')}
                              for r in train_log],
                'training_episode_seeds': [e['seed'] for r in train_log for e in r.get('episodes', [])],
                'decisions': {'train': train_decisions, 'pipeline_check': pipeline, 'eval': eval_decisions,
                              'total': train_decisions + pipeline + eval_decisions, 'budget': BUDGET},
                'eval_seeds': seeds, 'mean_alive': cmean, 'e8_child_mean_alive_same_seeds': ref_mean,
                'per_seed': per_seed,
                'mean_paired_diff_vs_e8_child': (mean(s['paired_diff_vs_e8_child'] for s in per_seed
                                                      if 'paired_diff_vs_e8_child' in s)
                                                 if alive else None),
                'seeds_above_e8_child': sum(s.get('paired_diff_vs_e8_child', 0) > 0 for s in per_seed),
                'seeds_below_e8_child': sum(s.get('paired_diff_vs_e8_child', 0) < 0 for s in per_seed),
                'deaths': sum(r['deaths'] for r in reports), 'bombs_used': bombs,
                'clears': sum(int(r['cleared']) for r in reports),
                'timeouts_10k_not_clears': sum(int(r['truncated'] and not r['cleared']) for r in reports),
                'fatal_outward_command_decisions': fatal_out,
                'fatal_outward_limit': fatal_outward_limit(len(seeds)), 'guardrails_ok': ok,
                'audit_v2': audit,
            }
            if cmean is not None:
                means[arm][parent] = (ref_mean, cmean)
            if mech_steps:
                mech = {'all': e8a.summarize(mech_steps),
                        'pre_hit_window': e8a.summarize([s for s in mech_steps if s['pre_hit']]),
                        'rest': e8a.summarize([s for s in mech_steps if not s['pre_hit']])}
                res['mechanism_report_only'] = {
                    'policy': name, 'seeds': MECH_SEEDS, 'e8_child_values_t73': e8_mechanism(),
                    'high_regret_rate': {k: v.get('frac_regret_gt', {}).get('5.0') for k, v in mech.items()},
                    **mech}
    va, eva = verdict_h9a(means['ON'], guard['ON'], complete['ON'])
    vb, evb = verdict_h9b(means['OFF'], complete['OFF'])
    evb['off_guardrails_ok'] = guard['OFF']
    res['verdicts'] = {'H9a': va, 'H9b': vb}
    res['verdict_evidence'] = {'H9a': eva, 'H9b': evb}
    return res


# ------------------------------------------------------------------ native child processes
def cmd_train(a):
    import random
    import numpy as np
    import torch
    import e7_dagger
    from native_rl.env import EnvConfig, TaiseiEnv
    from native_rl.torch_ppo import SkillActorCritic, checkpoint, load_policy, SKILL_ACTION_MASK_VERSION
    arm, parent, spec = a.arm, a.parent, ARMS[a.arm]
    src, want = init_checkpoint(arm, parent)
    if e8.sha256(src) != want:
        sys.exit('initial checkpoint sha256 mismatch')
    seed = train_seed(arm, parent)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    model, _ = load_policy(str(src), 'cpu')
    if not isinstance(model, SkillActorCritic):
        sys.exit('initial checkpoint is not a SkillActorCritic')
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    blob = torch.load(src, map_location='cpu', weights_only=False)
    opt.load_state_dict(blob['optimizer'])  # continue the Adam state of the initial checkpoint
    for g in opt.param_groups:
        if g['lr'] != LR:
            sys.exit(f'optimizer lr {g["lr"]} != {LR}')
    model.eval()
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, **TASK)
    Xs, Ys, next_seed, t0 = [], [], seed, time.time()
    with TaiseiEnv(cfg) as env, open(a.log, 'x', encoding='utf-8') as lf:
        for it in range(spec['iterations']):
            X, Y, stats, next_seed = e7_dagger.collect(env, model, spec['beta'], spec['steps'], next_seed, rng)
            if any(s in FORBIDDEN for s in range(seed, next_seed)):
                sys.exit('training walked into a forbidden seed')
            Xs.append(X)
            Ys.append(Y)
            loss, acc = e7_dagger.fit(model, opt, np.concatenate(Xs), np.concatenate(Ys), EPOCHS, BATCH, gen)
            eps = stats['episodes']
            rec = {'iteration': it, 'beta': spec['beta'], 'dataset': int(sum(len(y) for y in Ys)),
                   'train_loss': loss, 'train_accuracy': acc, 'elapsed_s': round(time.time() - t0, 1),
                   'rollout_completed_episodes': len(eps),
                   'rollout_mean_alive_frames': float(np.mean([e['alive_frames'] for e in eps])) if eps else None,
                   'executed_teacher_agreement': stats['executed_teacher_agreement'],
                   'next_seed': next_seed,
                   'episodes': eps, 'teacher_action_histogram': np.bincount(Y, minlength=18).tolist()}
            lf.write(json.dumps(rec) + '\n')
            lf.flush()
            print(json.dumps({k: v for k, v in rec.items() if k not in ('episodes', 'teacher_action_histogram')}),
                  flush=True)
    steps = spec['iterations'] * spec['steps']
    checkpoint(model, opt, pathlib.Path(a.out), cfg, updates=spec['iterations'], steps=steps,
               training_state={'algorithm': f'dagger_continue_{arm.lower()}_beta{spec["beta"]:g}',
                               'teacher': 'risk_aware_teacher.risk_aware_action',
                               'init_checkpoint': str(src.relative_to(ROOT)), 'init_sha256': want,
                               'training_seed': seed, 'iterations': spec['iterations'],
                               'steps_per_iteration': spec['steps'], 'beta': spec['beta'],
                               'data': 'new data only (earlier DAgger data not saved)',
                               'episode_seeds_last': next_seed - 1, 'preregistration': PREREGISTRATION},
               skill_action_mask_version=SKILL_ACTION_MASK_VERSION)


def cmd_eval_episode(a):
    import torch
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    from risk_aware_teacher import risk_aware_action, risk_aware_scores
    if a.seed not in SEEDS['ON']:
        sys.exit('not a development evaluation seed')
    ref = reference_checkpoint(a.parent)
    if e8.sha256(ref) != E8_CHILDREN[a.parent]:
        sys.exit('reference checkpoint sha256 mismatch')
    ref_model, _ = torch_ppo.load_policy(str(ref), 'cpu')
    ref_model.eval()
    shadow = []

    class SpyEnv(torch_ppo.TaiseiEnv):
        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            self._spy_obs = obs
            return obs, info

        def step(self, action):
            obs = self._spy_obs
            with torch.no_grad():
                pl, _, _ = ref_model(torch.as_tensor(torch_ppo.skill_features(obs),
                                                     dtype=torch.float32).unsqueeze(0))
            p = obs['player']
            move = int(action[0] if isinstance(action, (tuple, list)) else action)
            shadow.append({'scores': risk_aware_scores(obs), 'teacher': risk_aware_action(obs),
                           'parent': int(pl.argmax(dim=1).item()), 'student': move,
                           'invulnerable': bool(p[7]) if len(p) > 7 else None})
            out = super().step(action)
            self._spy_obs = out[0]
            return out

    torch_ppo.TaiseiEnv = SpyEnv  # evaluate() looks the class up in its module globals
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path,
                    stage_id=1, difficulty=1, practice=False, max_frames=10000)
    rows = []
    reports = torch_ppo.evaluate(cfg, a.checkpoint, episodes=1, seed=a.seed, sampled=False,
                                 trace_callback=rows.append, force_skill_none=True)
    if len(rows) != len(shadow):
        sys.exit('trace/shadow length mismatch')
    for path, items in ((a.trace_out, rows), (a.report_out, reports)):
        with gzip.GzipFile(path, 'xb', mtime=0) as f:
            for r in items:
                f.write((json.dumps(r) + '\n').encode())
    with gzip.GzipFile(a.steps_out, 'xb', mtime=0) as f:
        for sh, row in zip(shadow, rows):
            # 'parent' = the reference policy (E8 child) argmax on the same state
            f.write((json.dumps({'episode': row['seed'], 'action_index': row['action_index'],
                                 'alive': bool(row['pre']['alive']), 'post_alive': bool(row['post']['alive']),
                                 **sh}) + '\n').encode())


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def _eval(a, parent, ckpt, seed, prefix):
    t0 = time.time()
    p = subprocess.run([sys.executable, __file__, 'eval-episode', '--parent', str(parent),
                        '--checkpoint', str(ckpt), '--seed', str(seed),
                        '--trace-out', f'{prefix}.trace.jsonl.gz', '--report-out', f'{prefix}.report.jsonl.gz',
                        '--steps-out', f'{prefix}.steps.jsonl.gz'] + _lib(a), capture_output=True, text=True)
    ok = p.returncode == 0
    frames = e8.read_jsonl(f'{prefix}.report.jsonl.gz')[0]['frames'] if ok else None
    if not ok:
        pathlib.Path(f'{prefix}.stderr.txt').write_text(p.stderr[-5000:])
        for suffix in ('trace', 'report', 'steps'):  # partial outputs are not evidence
            pathlib.Path(f'{prefix}.{suffix}.jsonl.gz').unlink(missing_ok=True)
    return {'rc': p.returncode, 'frames': frames, 'wall_s': round(time.time() - t0, 1)}


def cmd_g0(a):
    """Pipeline check: E8 child-48700 on seed 42152 must reproduce its committed 5544 alive frames."""
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gdir = out / 'g0'
    gdir.mkdir()
    job = _eval(a, G0_PARENT, reference_checkpoint(G0_PARENT), G0_SEED, str(gdir / str(G0_SEED)))
    rec = {'policy': f'{E8_DIR}/e8_child_of_{G0_PARENT}/child.pt', 'seed': G0_SEED,
           'expected_alive': G0_EXPECTED_ALIVE, **job, 'decisions': job['frames'] or 0}
    if job['rc'] == 0:
        rep = e8.read_jsonl(gdir / f'{G0_SEED}.report.jsonl.gz')[0]
        committed = e8.read_jsonl(ROOT / E8_DIR / f'e8_child_of_{G0_PARENT}' / f'{G0_SEED}.trace.jsonl.gz')
        mine = e8.read_jsonl(gdir / f'{G0_SEED}.trace.jsonl.gz')
        rec.update(alive=rep['alive_frames'], trace_identical_to_t73=(committed == mine),
                   passed=rep['alive_frames'] == G0_EXPECTED_ALIVE and committed == mine)
    else:
        rec['passed'] = False
    (out / 'g0.json').write_text(json.dumps(rec, indent=2, sort_keys=True) + '\n')
    print(json.dumps(rec, indent=2))
    return 0 if rec['passed'] else 1


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    g0 = json.loads((out / 'g0.json').read_text())
    if not g0.get('passed'):
        sys.exit('G0 did not pass; refusing to run')
    meta_path = out / 'run_meta.json'
    meta = (json.loads(meta_path.read_text()) if meta_path.exists() else
            {'provenance': e8.provenance(a), 'jobs': [],
             'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    for arm in a.arms:
        spec = ARMS[arm]
        for parent in PARENTS:  # sequential: one native job at a time
            name = arm_dir(arm, parent)
            cdir = out / name
            cdir.mkdir()
            t0 = time.time()
            p = subprocess.run([sys.executable, __file__, 'train', '--arm', arm, '--parent', str(parent),
                                '--out', str(cdir / 'model.pt'), '--log', str(cdir / 'train.jsonl')] + _lib(a),
                               capture_output=True, text=True)
            meta['jobs'].append({'job': f'train_{name}', 'rc': p.returncode, 'wall_s': round(time.time() - t0, 1)})
            (cdir / 'train.stdout.txt').write_text(p.stdout + p.stderr[-5000:])
            if p.returncode != 0:
                print(f'train {name} failed: {p.stderr[-2000:]}', flush=True)
                continue
            spent = spec['iterations'] * spec['steps'] + (g0['decisions'] if arm == 'ON' and parent == G0_PARENT else 0)
            for seed in SEEDS[arm]:
                if spent + MAX_EPISODE_DECISIONS > BUDGET:
                    meta['jobs'].append({'job': f'eval_{name}_{seed}', 'skipped': 'budget'})
                    continue
                job = _eval(a, parent, cdir / 'model.pt', seed, str(cdir / str(seed)))
                spent += job['frames'] or 0
                meta['jobs'].append({'job': f'eval_{name}_{seed}', **job})
            print(json.dumps({'candidate': name, 'spent': spent}), flush=True)
            meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + '\n')
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + '\n')
    return finalize(out)


def compact(out_dir):
    """Size control as in E8: outside the mechanism episodes keep only the 3 derived floats."""
    out_dir = pathlib.Path(out_dir)
    log_path = out_dir / 'compaction.json'
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    for path in sorted(out_dir.rglob('*.steps.jsonl.gz')):
        rel = path.relative_to(out_dir)
        if rel.parts[0] == arm_dir('ON', MECH_PARENT) and int(path.name.split('.')[0]) in MECH_SEEDS:
            continue
        rows = e8.read_jsonl(path)
        if not rows or 'scores' not in rows[0]:
            continue
        original = e8.sha256(path)
        tmp = path.with_suffix('.tmp')
        with gzip.GzipFile(tmp, 'xb', mtime=0) as f:
            for r in rows:
                c = {k: v for k, v in r.items() if k != 'scores'}
                c.update(e8.derived(r))
                f.write((json.dumps(c) + '\n').encode())
        tmp.replace(path)
        log[str(rel)] = {'original_sha256': original}
    log_path.write_text(json.dumps(log, indent=2, sort_keys=True) + '\n')


def finalize(out):
    out = pathlib.Path(out)
    before = aggregate(out)
    compact(out)
    res = aggregate(out)
    if json.dumps(before, sort_keys=True) != json.dumps(res, sort_keys=True):
        sys.exit('compaction changed the aggregate; refusing')
    (out / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    e8.write_manifest(out)
    print(json.dumps({'verdicts': res['verdicts'], 'evidence': res['verdict_evidence']}, indent=2))
    return 0


def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
           if e8.sha256(out / n) != d]
    again = aggregate(out)
    stored = json.loads((out / 'result.json').read_text())
    same = json.dumps(again, sort_keys=True) == json.dumps(stored, sort_keys=True)
    print(json.dumps({'manifest_mismatches': bad, 'result_reproduced': same, 'verdicts': again['verdicts']},
                     indent=2))
    return 0 if (same and not bad) else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    for name in ('g0', 'run', 'train', 'eval-episode'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
        if name in ('g0', 'run'):
            s.add_argument('--out-dir', required=True)
        else:
            s.add_argument('--parent', type=int, choices=sorted(PARENTS), required=True)
        if name == 'run':
            s.add_argument('--arms', nargs='+', choices=['OFF', 'ON'], default=['OFF', 'ON'])
        if name == 'train':
            s.add_argument('--arm', choices=sorted(ARMS), required=True)
            s.add_argument('--out', required=True)
            s.add_argument('--log', required=True)
        if name == 'eval-episode':
            for k in ('--checkpoint', '--trace-out', '--report-out', '--steps-out'):
                s.add_argument(k, required=True)
            s.add_argument('--seed', type=int, required=True)
    for name in ('recompute', 'finalize'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = p.parse_args(argv)
    return {'g0': cmd_g0, 'run': cmd_run, 'train': cmd_train, 'eval-episode': cmd_eval_episode,
            'finalize': lambda x: finalize(x.evidence_dir), 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
