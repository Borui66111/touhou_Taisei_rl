#!/usr/bin/env python3
"""E8: close the E7 student-teacher generalisation gap with on-policy DAgger data (brief M4).

Preregistration: ledger T-20261128-72 (claude/taisei-rsi-worker-brief-20261129.md, task M4).
Hypothesis (from T-20261128-70): the gap is covariate shift to the student's own states, so
pure on-policy (beta = 0) DAgger data labelled by the risk teacher on the student's own states
lowers the student's high-regret rate there and raises survival.

Design (paired by training seed):
  parent (control): E7 checkpoints 48500 / 48600 / 48700 exactly as committed; their per-seed
                    alive frames are taken from T-66 (no re-run).
  child:            parent weights + parent Adam state, 6 DAgger iterations at beta = 0 x 25k
                    decisions (150k), E7 Adam/batch/epoch settings (lr 1e-3, batch 512, 4 epochs,
                    retrain on the aggregate after every iteration). The E7 training data is not
                    recoverable (never saved; regenerating it would cost 200k decisions), so the
                    aggregate is the NEW data only.
                    Training episode seeds: parent seed + 2000 + 1000*k (50500, 51600, 52700), far
                    from dev 42152-42167 and sealed 43000-43099 (both refused).
  evaluation:       each child on dev seeds 42152-42167, Stage 1 Easy, 10k frames, deterministic
                    argmax, skills forced NONE: the exact native_rl.torch_ppo.evaluate path of
                    T-66/M1 (evaluate_native.py --policy ppo --no-skills), one process per episode.
                    A spy env records, on every evaluated state and without extra decisions, the
                    teacher's 18 scores and the parent's shadow argmax (paired divergence step, F2).
  mechanism check:  M2 metric (frac of alive & vulnerable decisions with teacher regret > 5) for
                    the child of 48700 on seeds 42152-42154, using e8a_imitation_gap.summarize.

Budget (T-20261128-69): <= 250,000 decisions per candidate incl. failed attempts. Training is
exactly 150,000; an evaluation episode is started only if spent + 10,015 (max episode length
incl. the game-over freeze) <= 250,000. Seeds that cannot be run -> verdict INDETERMINATE.

Modes: run (parent), train / eval-episode (child processes), finalize / recompute (pure, no simulator).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import e8a_imitation_gap as e8a  # noqa: E402  (pure helpers; imports no torch at module level)
import survival_dodge_audit  # noqa: E402

PREREGISTRATION = 'T-20261128-72'
CKPT_DIR = 'research/rsi/checkpoints/e7_20261127'
PARENTS = {
    48500: 'a9bff271ae546ee7b93e5f611ec3bebb04980c11e137dcb0a299b55d5dec06a2',
    48600: '3df02bf8ceeea4a1cd0e6c3ba503ab92384dbb79cee6840c796a5d10a5f7730c',
    48700: '85c480bcc27519f015fb9ebf5fc8fe4d007a3a159c61051235b42deaad68a71d',
}
T66 = HERE / 'evidence' / 'e7_dagger_a3_baselines_20261127.json'
EVAL_SEEDS = list(range(42152, 42168))
MECH_PARENT, MECH_SEEDS = 48700, [42152, 42153, 42154]
M2_BASELINE_HIGH_REGRET = 0.11526428453811954   # T-70 student_driven all frac_regret_gt['5.0']
ITERATIONS, STEPS_PER_ITERATION, BETA = 6, 25_000, 0.0
LR, BATCH, EPOCHS = 1e-3, 512, 4
TRAIN_DECISIONS = ITERATIONS * STEPS_PER_ITERATION
BUDGET = 250_000
MAX_EPISODE_DECISIONS = 10_015
FORBIDDEN = set(range(42152, 42168)) | set(range(43000, 43100))
TASK = dict(stage_id=1, difficulty=1, practice=False, max_frames=10000, frames_per_action=1)


def train_seed(parent):
    return parent + 2000 + 1000 * (parent - 48500) // 100


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def gzip_file(src, dst):
    with open(src, 'rb') as fi, open(dst, 'xb') as raw, \
            gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0, compresslevel=9) as fo:
        shutil.copyfileobj(fi, fo)


def read_jsonl(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


# ------------------------------------------------------------------ pure analysis (tested)
def divergence_step(steps):
    """First action index where the child's executed move differs from the parent's argmax on
    the same state (states are identical up to that point: deterministic sim). None = never."""
    for s in steps:
        if s['student'] != s['parent']:
            return s['action_index']
    return None


def verdict(children, mech_rate, guardrails_ok, complete):
    """Preregistered criteria (T-20261128-72), FALSIFIED checked first.

    children: {parent_seed: (parent_mean_alive, child_mean_alive)} over the 16 dev seeds.
    FALSIFIED   : mean over children of (child - parent) / parent < +0.05,
                  OR any child < 0.9 * parent.
    SUPPORTED   : every child > parent, AND mean of child means >= 4500, AND the child of 48700's
                  high-regret rate on 42152-42154 <= 0.7 * 0.11526..., AND guardrails hold
                  (0 Bombs; <= 2 fatal outward-wall commands per child over its 16 episodes).
    INDETERMINATE otherwise, or when any evaluation is incomplete (budget/infrastructure).
    """
    rel = {p: (c - b) / b for p, (b, c) in children.items()}
    mean_rel = math.fsum(rel.values()) / len(rel)
    ev = {'relative_improvement': rel, 'mean_relative_improvement': mean_rel,
          'child_mean_of_means': math.fsum(c for _, c in children.values()) / len(children),
          'mechanism_high_regret_rate': mech_rate,
          'mechanism_threshold': 0.7 * M2_BASELINE_HIGH_REGRET,
          'guardrails_ok': guardrails_ok, 'evaluation_complete': complete}
    if not complete:
        return 'INDETERMINATE', ev
    if mean_rel < 0.05 or any(c < 0.9 * b for b, c in children.values()):
        return 'FALSIFIED', ev
    if (all(c > b for b, c in children.values()) and ev['child_mean_of_means'] >= 4500
            and mech_rate is not None and mech_rate <= ev['mechanism_threshold'] and guardrails_ok):
        return 'SUPPORTED', ev
    return 'INDETERMINATE', ev


def load_steps(path):
    """Compact per-step shadow records -> e8a step dicts (regret/margins from the 18 scores)."""
    steps = []
    for r in read_jsonl(path):
        steps.append({'episode': r['episode'], 'action_index': r['action_index'], 'alive': r['alive'],
                      'invulnerable': r['invulnerable'], 'hit': r['alive'] and not r['post_alive'],
                      'student': r['student'], 'teacher': r['teacher'], 'parent': r['parent'],
                      **derived(r)})
    return e8a.mark_pre_hit(steps)


def derived(r):
    """regret / margins from the 18 teacher scores, or the stored values of a compacted record."""
    if 'scores' not in r:
        return {k: r[k] for k in ('regret', 'margin', 'dir_margin')}
    sc = r['scores']
    return {'regret': max(sc) - sc[r['student']], 'margin': e8a.top2_margin(sc),
            'dir_margin': e8a.direction_margin(sc)}


def compact(out_dir):
    """Size control: outside the mechanism-check episodes, replace the 18 teacher scores by the
    three values derived from them (exact floats, so every reported number is unchanged).
    The sha256 of each original file is kept in compaction.json."""
    out_dir = pathlib.Path(out_dir)
    log_path = out_dir / 'compaction.json'
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    for parent in PARENTS:
        for seed in EVAL_SEEDS:
            if parent == MECH_PARENT and seed in MECH_SEEDS:
                continue
            path = out_dir / f'e8_child_of_{parent}' / f'{seed}.steps.jsonl.gz'
            if not path.exists():
                continue
            rows = read_jsonl(path)
            if not rows or 'scores' not in rows[0]:
                continue
            original = sha256(path)
            tmp = path.with_suffix('.tmp')
            with gzip.GzipFile(tmp, 'xb', mtime=0) as f:
                for r in rows:
                    c = {k: v for k, v in r.items() if k != 'scores'}
                    c.update(derived(r))
                    f.write((json.dumps(c) + '\n').encode())
            tmp.replace(path)
            log[str(path.relative_to(out_dir))] = {'original_sha256': original}
    log_path.write_text(json.dumps(log, indent=2, sort_keys=True) + '\n')


def aggregate(out_dir):
    """Recompute every reported number from committed files (no simulator, no torch)."""
    out_dir = pathlib.Path(out_dir)
    t66 = json.loads(T66.read_text())
    run = json.loads((out_dir / 'run_meta.json').read_text())
    res = {'schema': 'e8_dagger_finetune_v1', 'brief_task': 'M4', 'preregistration': PREREGISTRATION,
           'eval_seeds': EVAL_SEEDS, 'sealed_final_seeds_used': 0, 'children': {}, 'run_meta': run}
    children, guard, complete, mech_rate = {}, True, True, None
    for parent in PARENTS:
        name = f'e8_child_of_{parent}'
        cdir = out_dir / name
        ref = t66['arms'][f'e7_dagger_seed{parent}']['per_seed_alive_frames']
        train_log = read_jsonl(cdir / 'train.jsonl')
        reports, trace_rows, per_seed = [], [], []
        mech_steps = []
        for seed in EVAL_SEEDS:
            rp = cdir / f'{seed}.report.jsonl.gz'
            if not rp.exists():
                complete = False
                per_seed.append({'seed': seed, 'status': 'not_run'})
                continue
            rep = read_jsonl(rp)[0]
            rows = read_jsonl(cdir / f'{seed}.trace.jsonl.gz')
            steps = load_steps(cdir / f'{seed}.steps.jsonl.gz')
            if len(rows) != len(steps) or len(rows) != rep['frames']:
                raise ValueError(f'{name} {seed}: trace/steps/report length mismatch')
            reports.append(rep)
            trace_rows += rows
            if parent == MECH_PARENT and seed in MECH_SEEDS:
                mech_steps += steps
            p_alive = ref[EVAL_SEEDS.index(seed)]
            per_seed.append({'seed': seed, 'parent_alive': p_alive, 'child_alive': rep['alive_frames'],
                             'paired_diff': rep['alive_frames'] - p_alive,
                             'divergence_step': divergence_step(steps),
                             'child_deaths': rep['deaths'], 'child_frames': rep['frames'],
                             'timeout_10k_not_clear': bool(rep['truncated'] and not rep['cleared']),
                             'high_regret_rate': e8a.summarize(steps).get('frac_regret_gt', {}).get('5.0')})
        audit = survival_dodge_audit.analyze(trace_rows) if trace_rows else None
        alive = [r['alive_frames'] for r in reports]
        cmean = (sum(alive) / len(alive)) if alive else None
        pmean = sum(ref) / len(ref)
        bombs = sum(r['bombs_used'] for r in reports)
        fatal_out = audit['metrics']['fatal_outward_command_decisions'] if audit else None
        ok = bombs == 0 and fatal_out is not None and fatal_out <= 2
        guard = guard and ok
        train_decisions = sum(STEPS_PER_ITERATION for _ in train_log)
        eval_decisions = sum(r['frames'] for r in reports)
        res['children'][name] = {
            'parent_checkpoint': f'{CKPT_DIR}/e7_dagger_seed{parent}.pt', 'parent_sha256': PARENTS[parent],
            'child_checkpoint': f'{name}/child.pt', 'training_seed_first': train_seed(parent),
            'train_log': [{k: v for k, v in r.items() if k not in ('episodes', 'teacher_action_histogram')}
                          for r in train_log],
            'decisions': {'train': train_decisions, 'eval': eval_decisions,
                          'total': train_decisions + eval_decisions, 'budget': BUDGET},
            'parent_mean_alive_t66': pmean, 'child_mean_alive': cmean,
            'child_median_alive': (sorted(alive)[len(alive) // 2 - 1] + sorted(alive)[len(alive) // 2]) / 2
            if alive and len(alive) % 2 == 0 else (sorted(alive)[len(alive) // 2] if alive else None),
            'per_seed': per_seed,
            'mean_paired_diff': (sum(s['paired_diff'] for s in per_seed if 'paired_diff' in s)
                                 / max(1, sum('paired_diff' in s for s in per_seed))),
            'seeds_improved': sum(s.get('paired_diff', 0) > 0 for s in per_seed),
            'seeds_regressed': sum(s.get('paired_diff', 0) < 0 for s in per_seed),
            'deaths': sum(r['deaths'] for r in reports), 'bombs_used': bombs,
            'clears': sum(int(r['cleared']) for r in reports),
            'timeouts_10k_not_clears': sum(int(r['truncated'] and not r['cleared']) for r in reports),
            'fatal_outward_command_decisions': fatal_out, 'guardrails_ok': ok,
            'audit_v2': audit,
        }
        if cmean is not None:
            children[parent] = (pmean, cmean)
        if parent == MECH_PARENT and len(mech_steps):
            mech = {'all': e8a.summarize(mech_steps),
                    'pre_hit_window': e8a.summarize([s for s in mech_steps if s['pre_hit']]),
                    'rest': e8a.summarize([s for s in mech_steps if not s['pre_hit']])}
            res['mechanism_check'] = {'child': name, 'seeds': MECH_SEEDS,
                                      'baseline_t70_high_regret': M2_BASELINE_HIGH_REGRET, **mech}
            if not any(s.get('status') == 'not_run' for s in per_seed if s['seed'] in MECH_SEEDS):
                mech_rate = mech['all'].get('frac_regret_gt', {}).get('5.0')
    if len(children) < len(PARENTS):
        complete = False
    v, ev = verdict(children, mech_rate, guard, complete) if children else ('INDETERMINATE', {})
    res['verdict'], res['verdict_evidence'] = v, ev
    return res


# ------------------------------------------------------------------ native child processes
def cmd_train(a):
    import random
    import numpy as np
    import torch
    import e7_dagger
    from native_rl.env import EnvConfig, TaiseiEnv
    from native_rl.torch_ppo import (SkillActorCritic, checkpoint, load_policy,
                                     SKILL_ACTION_MASK_VERSION)
    parent = a.parent
    src = ROOT / CKPT_DIR / f'e7_dagger_seed{parent}.pt'
    if sha256(src) != PARENTS[parent]:
        sys.exit('parent checkpoint sha256 mismatch')
    seed = train_seed(parent)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    model, _ = load_policy(str(src), 'cpu')
    if not isinstance(model, SkillActorCritic):
        sys.exit('parent is not a SkillActorCritic')
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    blob = torch.load(src, map_location='cpu', weights_only=False)
    opt.load_state_dict(blob['optimizer'])  # continue E7's Adam (lr 1e-3, same moments)
    for g in opt.param_groups:
        if g['lr'] != LR:
            sys.exit(f'parent optimizer lr {g["lr"]} != {LR}')
    model.eval()
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, **TASK)
    Xs, Ys, next_seed, t0 = [], [], seed, time.time()
    with TaiseiEnv(cfg) as env, open(a.log, 'x', encoding='utf-8') as lf:
        for it in range(ITERATIONS):
            X, Y, stats, next_seed = e7_dagger.collect(env, model, BETA, STEPS_PER_ITERATION, next_seed, rng)
            if any(s in FORBIDDEN for s in range(seed, next_seed)):
                sys.exit('training walked into a forbidden seed')
            Xs.append(X)
            Ys.append(Y)
            loss, acc = e7_dagger.fit(model, opt, np.concatenate(Xs), np.concatenate(Ys), EPOCHS, BATCH, gen)
            eps = stats['episodes']
            rec = {'iteration': it, 'beta': BETA, 'dataset': int(sum(len(y) for y in Ys)),
                   'train_loss': loss, 'train_accuracy': acc, 'elapsed_s': round(time.time() - t0, 1),
                   'rollout_completed_episodes': len(eps),
                   'rollout_mean_alive_frames': float(np.mean([e['alive_frames'] for e in eps])) if eps else None,
                   'executed_teacher_agreement': stats['executed_teacher_agreement'],
                   'episodes': eps, 'teacher_action_histogram': np.bincount(Y, minlength=18).tolist()}
            lf.write(json.dumps(rec) + '\n')
            lf.flush()
            print(json.dumps({k: v for k, v in rec.items() if k not in ('episodes', 'teacher_action_histogram')}),
                  flush=True)
    checkpoint(model, opt, pathlib.Path(a.out), cfg, updates=ITERATIONS, steps=TRAIN_DECISIONS,
               training_state={'algorithm': 'dagger_finetune_beta0', 'teacher': 'risk_aware_teacher.risk_aware_action',
                               'parent_checkpoint': str(src.relative_to(ROOT)), 'parent_sha256': PARENTS[parent],
                               'training_seed': seed, 'iterations': ITERATIONS,
                               'steps_per_iteration': STEPS_PER_ITERATION, 'beta': BETA,
                               'data': 'new on-policy data only (E7 data not recoverable)',
                               'episode_seeds_last': next_seed - 1, 'preregistration': PREREGISTRATION},
               skill_action_mask_version=SKILL_ACTION_MASK_VERSION)


def cmd_eval_episode(a):
    import torch
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    from risk_aware_teacher import risk_aware_action, risk_aware_scores
    if a.seed not in EVAL_SEEDS:
        sys.exit('not a development evaluation seed')
    parent_model, _ = torch_ppo.load_policy(str(ROOT / CKPT_DIR / f'e7_dagger_seed{a.parent}.pt'), 'cpu')
    parent_model.eval()
    shadow = []

    class SpyEnv(torch_ppo.TaiseiEnv):
        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            self._spy_obs = obs
            return obs, info

        def step(self, action):
            obs = self._spy_obs
            with torch.no_grad():
                pl, _, _ = parent_model(torch.as_tensor(torch_ppo.skill_features(obs),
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
            f.write((json.dumps({'episode': row['seed'], 'action_index': row['action_index'],
                                 'alive': bool(row['pre']['alive']), 'post_alive': bool(row['post']['alive']),
                                 **sh}) + '\n').encode())


# ------------------------------------------------------------------ orchestration
def provenance(a):
    import torch
    lock = dict(l.split('=', 1) for l in (ROOT / 'my_test/sim_rebuild/UPSTREAM_PUBLIC.lock').read_text().splitlines()
                if '=' in l)
    return {'repo_head_at_run': subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True,
                                               text=True).stdout.strip(),
            'library_sha256': sha256(a.library), 'upstream_public_lock': lock,
            'torch': {'version': torch.__version__, 'git_version': torch.version.git_version,
                      'cuda_build': torch.version.cuda, 'num_threads': torch.get_num_threads(), 'device': 'cpu'},
            'python': sys.version.split()[0], 'platform': platform.platform(), 'cpu_count': os.cpu_count()}


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    base = [sys.executable, __file__]
    lib = ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])
    meta = {'provenance': provenance(a), 'jobs': [], 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    for parent in PARENTS:  # sequential: one native job at a time
        cdir = out / f'e8_child_of_{parent}'
        cdir.mkdir()
        t0 = time.time()
        p = subprocess.run(base + ['train', '--parent', str(parent), '--out', str(cdir / 'child.pt'),
                                   '--log', str(cdir / 'train.jsonl')] + lib, capture_output=True, text=True)
        meta['jobs'].append({'job': f'train_{parent}', 'rc': p.returncode, 'wall_s': round(time.time() - t0, 1)})
        (cdir / 'train.stdout.txt').write_text(p.stdout + p.stderr[-5000:])
        if p.returncode != 0:
            print(f'train {parent} failed: {p.stderr[-2000:]}', flush=True)
            continue
        spent = TRAIN_DECISIONS
        for seed in EVAL_SEEDS:
            if spent + MAX_EPISODE_DECISIONS > BUDGET:
                meta['jobs'].append({'job': f'eval_{parent}_{seed}', 'skipped': 'budget'})
                continue
            t0 = time.time()
            p = subprocess.run(base + ['eval-episode', '--parent', str(parent), '--checkpoint', str(cdir / 'child.pt'),
                                       '--seed', str(seed),
                                       '--trace-out', str(cdir / f'{seed}.trace.jsonl.gz'),
                                       '--report-out', str(cdir / f'{seed}.report.jsonl.gz'),
                                       '--steps-out', str(cdir / f'{seed}.steps.jsonl.gz')] + lib,
                               capture_output=True, text=True)
            ok = p.returncode == 0
            frames = read_jsonl(cdir / f'{seed}.report.jsonl.gz')[0]['frames'] if ok else None
            spent += frames if ok else 0
            meta['jobs'].append({'job': f'eval_{parent}_{seed}', 'rc': p.returncode, 'frames': frames,
                                 'wall_s': round(time.time() - t0, 1)})
            if not ok:
                (cdir / f'{seed}.stderr.txt').write_text(p.stderr[-5000:])
                for suffix in ('trace', 'report', 'steps'):  # partial outputs are not evidence
                    (cdir / f'{seed}.{suffix}.jsonl.gz').unlink(missing_ok=True)
        print(json.dumps({'parent': parent, 'spent': spent}), flush=True)
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    (out / 'run_meta.json').write_text(json.dumps(meta, indent=2, sort_keys=True) + '\n')
    return finalize(out)


def finalize(out):
    """Pure: aggregate committed files into result.json and write the sha256 manifest."""
    out = pathlib.Path(out)
    before = aggregate(out)
    compact(out)
    res = aggregate(out)
    if json.dumps(before, sort_keys=True) != json.dumps(res, sort_keys=True):
        sys.exit('compaction changed the aggregate; refusing')
    (out / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    write_manifest(out)
    print(json.dumps({'verdict': res['verdict'], 'evidence': res['verdict_evidence']}, indent=2))
    return 0


def write_manifest(out):
    out = pathlib.Path(out)
    files = sorted(p for p in out.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
    (out / 'SHA256SUMS').write_text(''.join(f'{sha256(p)}  {p.relative_to(out)}\n' for p in files))


def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
           if sha256(out / n) != d]
    again = aggregate(out)
    stored = json.loads((out / 'result.json').read_text())
    same = json.dumps(again, sort_keys=True) == json.dumps(stored, sort_keys=True)
    print(json.dumps({'manifest_mismatches': bad, 'result_reproduced': same, 'verdict': again['verdict']}, indent=2))
    return 0 if (same and not bad) else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    for name in ('run', 'train', 'eval-episode'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
        if name == 'run':
            s.add_argument('--out-dir', required=True)
        else:
            s.add_argument('--parent', type=int, choices=sorted(PARENTS), required=True)
        if name == 'train':
            s.add_argument('--out', required=True)
            s.add_argument('--log', required=True)
        if name == 'eval-episode':
            for k in ('--checkpoint', '--trace-out', '--report-out', '--steps-out'):
                s.add_argument(k, required=True)
            s.add_argument('--seed', type=int, required=True)
    r = sub.add_parser('recompute')
    r.add_argument('evidence_dir')
    f = sub.add_parser('finalize', help='aggregate + manifest for a run directory (no simulator)')
    f.add_argument('evidence_dir')
    a = p.parse_args(argv)
    if a.mode == 'finalize':
        return finalize(a.evidence_dir)
    if a.mode == 'run':
        return cmd_run(a)
    if a.mode == 'train':
        return cmd_train(a)
    if a.mode == 'eval-episode':
        return cmd_eval_episode(a)
    return cmd_recompute(a)


if __name__ == '__main__':
    sys.exit(main())
