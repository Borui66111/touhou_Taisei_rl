#!/usr/bin/env python3
"""E22a (brief 2026-11-30-d, task M38): DAgger distillation of the v3-m3 teacher, label source as the single factor.

Hypothesis H38: E8-recipe students trained on v3-m3 labels survive longer than the committed E8 children
(E2 labels).

Design (single factor = the label function):
  For each E7 parent 48500 / 48600 / 48700 (weights + Adam state exactly as E8 loaded them) rerun the E8
  recipe exactly (e8_dagger_finetune.cmd_train): 6 DAgger iterations x 25k decisions at beta = 0, E8's
  training episode seeds (e8.train_seed: 50500 / 51600 / 52700 onwards), lr 1e-3, batch 512, 4 epochs,
  retrain on the within-run aggregate after each iteration with e7_dagger.fit (unchanged: hard CE on the
  movement label + 0.1 x CE towards skill NONE), same torch / numpy / random seeding and call order, the
  unmasked student executing its own argmax (as E8).
  Only change: the movement label is v3-m3 = first argmax of
  risk_aware_teacher.risk_aware_scores_geom(obs, raw_bullets, margin=3) (M36, T-20261128-134), with the raw
  FFI bullet snapshot (angle, collision_size) from m36_teacher_geom.raw_enemy_bullets (M36's plumbing,
  unchanged; fails closed if it does not align with obs['bullets']). The E2 label
  (risk_aware_teacher.risk_aware_action) and both score vectors are recorded for every state (report only).
  Control = the committed E8 children (T-20261128-73), not rerun: 16-seed means 5173.75 / 5547.0625 /
  5392.3125.
  Single-factor check (before preregistration, mode it0check): the iteration-0 rollout (student-driven,
  before any fit, so the labeller cannot influence it) must equal E8's on 3/3 parents: every step row
  (episode seed, step index, executed move, alive / invulnerable / deaths flags, native state digest and the
  E2 label) equals the committed E10 iteration-0 step log (E10 verified its iteration 0 identical to E8), and
  the E8 train.jsonl iteration-0 record (episodes, rollout mean alive, completed episodes, E2 label histogram,
  executed agreement with E2) is reproduced. The full run re-checks the same on its own iteration 0.
  Evaluation: each child on dev seeds 42152-42167, Stage 1 Easy, 10k frames, deterministic argmax, wall mask
  off, skills NONE, through native_rl.torch_ppo.evaluate exactly as E8/E9 (one process per episode), with
  trace_scores=True (E2 shadow scores in the trace for gate v2; does not change actions) and a read-only
  shadow of the E8 child of the same parent (divergence step = F2) and of the v3-m3 label.
  Data (strategy 6): per candidate aggregate_labels.npz (v3-m3 labels + scores, E2 labels + scores, episode
  seed / step) and the step logs; DATASET_CARD.json with a 100-state uniform oracle-fatal sample
  (e13.card_sample, seed 1717) under M25_BESTOF_H120 (e13b_bestof_relabel.py label, lazy query of the v3-m3
  and E2 labels + non-empty best-of safe-set scan; replay digests and the E2 label checked every step).

H38 (preregistered; pairs = (E8 child 16-seed mean, E22a 16-seed mean) by parent, rel = (E22a - E8) / E8):
  FALSIFIED     evaluation complete AND mean rel <= 0.
  SUPPORTED     mean rel >= +0.10 AND >= 2 of 3 rel > 0 AND no rel < -0.10 AND Bombs 0 for every
                candidate AND fatal outward-wall commands <= 1 per candidate (16 episodes).
  INDETERMINATE otherwise; any incomplete candidate (budget skip, rc != 0, timeout) -> INDETERMINATE.
Report only: v3-m3 vs E2 label change rate and stay shares on each aggregate; training accuracy per iteration
  vs E8's (label predictability); beyond-teacher seeds vs E2 (T-66 per seed); gate v2 metrics
  (idle_audit.analyze_v2, movement_mask=False); student agreement with v3-m3 / E2 on its own eval states.
Budget: hard stop 600,000 simulator decisions per candidate (it0check 25,000 + training 150,000 + evaluation
  + card), 1,800,000 in total. An evaluation episode starts only if spent + 10,015 <= 600,000; a card label
  job only if spent + replay prefix + 2 x 120 x 18 per state <= 600,000 (worst cases, so the stop holds).

Modes: it0check / run (parent), train / eval-episode (children), finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import pathlib
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import e8_dagger_finetune as e8  # noqa: E402  (pure helpers; no torch at module level)
import e8a_imitation_gap as e8a  # noqa: E402
import e9_dagger_continue as e9  # noqa: E402
import e13_oracle_relabel as e13  # noqa: E402
import idle_audit  # noqa: E402
import survival_dodge_audit  # noqa: E402

TASK_ID = 'M38'
PREREGISTRATION = 'T-20261128-139'
LABELLER = 'v3-m3: first argmax of risk_aware_scores_geom(obs, m36.raw_enemy_bullets(env, obs), margin=3)'
MARGIN = 3.0
PARENTS = sorted(e8.PARENTS)
ITERATIONS, STEPS_PER_ITERATION, BETA = e8.ITERATIONS, e8.STEPS_PER_ITERATION, e8.BETA   # 6, 25k, 0.0
LR, BATCH, EPOCHS = e8.LR, e8.BATCH, e8.EPOCHS
TRAIN_DECISIONS = ITERATIONS * STEPS_PER_ITERATION
EVAL_SEEDS = list(range(42152, 42168))
FORBIDDEN = e8.FORBIDDEN
HARD_STOP_PER_CANDIDATE = 600_000
HARD_STOP_TOTAL = 1_800_000
MAX_EPISODE_DECISIONS = e8.MAX_EPISODE_DECISIONS          # 10,015
CARD_WORST_PER_STATE = 2 * 120 * 18                        # both continuations x H = 120 x 18 actions
FATAL_OUTWARD_LIMIT = 1
E10_DIR = 'research/rsi/evidence/e10_soft_target_20261129'
E8_CHILD_MEANS = {48500: 5173.75, 48600: 5547.0625, 48700: 5392.3125}
JOB_TIMEOUT_S = 7200
IT0_KEYS = ('alive', 'digest_after', 'ep', 'invulnerable', 'k', 'move', 'post_alive', 'post_deaths',
            'pre_deaths', 'teacher')
E8_IT0_KEYS = ('episodes', 'rollout_mean_alive_frames', 'rollout_completed_episodes', 'teacher_action_histogram',
               'executed_teacher_agreement')


def cand(parent):
    return f'e22a_v3m3_of_{parent}'


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs)


def first_argmax(values):
    best, bi = None, 0
    for i, v in enumerate(values):
        if best is None or v > best:
            best, bi = v, i
    return bi


def is_stay(a):
    return int(a) % 9 == 0


# ------------------------------------------------------------------ pure: verdict (tested)
def verdict_h38(pairs, guard, complete):
    """pairs: {parent: (e8_child_16seed_mean, e22a_16seed_mean)}; guard: {parent: {'bombs', 'fatal_outward'}}."""
    rel = {p: (c - b) / b for p, (b, c) in pairs.items()}
    guard_ok = {p: (g['bombs'] == 0 and g['fatal_outward'] is not None and g['fatal_outward'] <= FATAL_OUTWARD_LIMIT)
                for p, g in guard.items()}
    ev = {'relative_change': {str(p): r for p, r in rel.items()},
          'mean_relative_change': mean(rel.values()) if rel else None,
          'positive_deltas': sum(r > 0 for r in rel.values()),
          'any_delta_below_minus_10pct': any(r < -0.10 for r in rel.values()),
          'guardrails_ok': {str(p): v for p, v in guard_ok.items()}, 'evaluation_complete': complete}
    if not complete or len(pairs) != len(PARENTS):
        return 'INDETERMINATE', ev
    if ev['mean_relative_change'] <= 0:
        return 'FALSIFIED', ev
    if (ev['mean_relative_change'] >= 0.10 and ev['positive_deltas'] >= 2 and not ev['any_delta_below_minus_10pct']
            and len(guard_ok) == len(PARENTS) and all(guard_ok.values())):
        return 'SUPPORTED', ev
    return 'INDETERMINATE', ev


def it0_compare(mine_rows, e10_rows, mine_rec, e8_rec):
    """Single-factor check: iteration-0 rollout identical to E8's (via E10's committed step log + E8 train.jsonl)."""
    proj = [{k: r[k] for k in IT0_KEYS} for r in mine_rows]
    ref = [{k: r[k] for k in IT0_KEYS} for r in e10_rows]
    first_diff = next((i for i, (x, y) in enumerate(zip(proj, ref)) if x != y), None)
    res = {'steps': len(proj), 'e10_steps': len(ref), 'step_rows_identical': proj == ref,
           'first_differing_step': first_diff}
    mine_cmp = {'episodes': mine_rec['episodes'], 'rollout_mean_alive_frames': mine_rec['rollout_mean_alive_frames'],
                'rollout_completed_episodes': mine_rec['rollout_completed_episodes'],
                'teacher_action_histogram': mine_rec['e2_label_histogram'],
                'executed_teacher_agreement': mine_rec['executed_e2_agreement']}
    for k in E8_IT0_KEYS:
        res[f'e8_{k}_identical'] = mine_cmp[k] == e8_rec[k]
    res['all_identical'] = res['step_rows_identical'] and all(res[f'e8_{k}_identical'] for k in E8_IT0_KEYS)
    return res


def label_stats(v3, e2):
    n = len(v3)
    return {'states': n, 'label_change_rate_vs_e2': sum(a != b for a, b in zip(v3, e2)) / n if n else None,
            'v3m3_stay_share': sum(is_stay(a) for a in v3) / n if n else None,
            'e2_stay_share': sum(is_stay(a) for a in e2) / n if n else None}


# ------------------------------------------------------------------ child: training
def v3m3_scores(raw_env, obs):
    import m36_teacher_geom as m36
    from risk_aware_teacher import risk_aware_scores_geom
    return [float(x) for x in risk_aware_scores_geom(obs, m36.raw_enemy_bullets(raw_env, obs), MARGIN)]


def collect_v3m3(env, raw_env, model, n_steps, next_seed, rng):
    """e7_dagger.collect (beta = 0) with the v3-m3 label as the training target; E2 label/scores recorded.
    Same call order on rng / env / model as e7_dagger.collect, so the rollouts match E8's procedure."""
    import numpy as np
    import e7_dagger
    from native_rl.torch_ppo import skill_features
    from risk_aware_teacher import risk_aware_action, risk_aware_scores
    X, Y, Y2, S, S2 = [], [], [], [], []
    episodes, agree, agree2 = [], 0, 0
    obs, _ = env.reset(seed=next_seed)
    seed = next_seed
    ep_alive = 0
    for _ in range(n_steps):
        x = skill_features(obs)
        if x.shape[0] != e7_dagger.INPUT_DIM:
            raise RuntimeError('TSKILL2 feature width mismatch')
        a_e2 = risk_aware_action(obs)
        sc2 = [float(v) for v in risk_aware_scores(obs)]
        sc3 = v3m3_scores(raw_env, obs)
        a_v3 = first_argmax(sc3)
        if BETA >= 1.0 or rng.random() < BETA:
            a_exec = a_v3
        else:
            a_exec = e7_dagger.student_action(model, x)
        agree += int(a_exec == a_v3)
        agree2 += int(a_exec == a_e2)
        X.append(x)
        Y.append(a_v3)
        Y2.append(a_e2)
        S.append(sc3)
        S2.append(sc2)
        obs, _, term, trunc, info = env.step(a_exec)
        ep_alive += int(info.get('alive', obs['skill_state'][0] > 0))
        if term or trunc:
            episodes.append({'seed': seed, 'alive_frames': ep_alive, 'deaths': obs['deaths'],
                             'status': info['status'], 'truncated': bool(trunc)})
            seed += 1
            if seed in FORBIDDEN:
                raise RuntimeError(f'training seed walked into a forbidden seed: {seed}')
            ep_alive = 0
            obs, _ = env.reset(seed=seed)
    return (np.asarray(X, np.float32), np.asarray(Y, np.int64), np.asarray(Y2, np.int64),
            np.asarray(S, np.float32), np.asarray(S2, np.float32),
            {'episodes': episodes, 'executed_teacher_agreement': agree / n_steps,
             'executed_e2_agreement': agree2 / n_steps}, seed + 1)


def cmd_train(a):
    import random
    import numpy as np
    import torch
    import e7_dagger
    from native_rl.env import EnvConfig, TaiseiEnv
    from native_rl.torch_ppo import SkillActorCritic, checkpoint, load_policy, SKILL_ACTION_MASK_VERSION
    parent = a.parent
    cdir = pathlib.Path(a.out_dir)
    (cdir / 'steps').mkdir(parents=True, exist_ok=False)
    src = ROOT / e8.CKPT_DIR / f'e7_dagger_seed{parent}.pt'
    if e8.sha256(src) != e8.PARENTS[parent]:
        sys.exit('parent checkpoint sha256 mismatch')
    seed = e8.train_seed(parent)
    iterations = 1 if a.it0_only else ITERATIONS
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    model, _ = load_policy(str(src), 'cpu')
    if not isinstance(model, SkillActorCritic):
        sys.exit('parent is not a SkillActorCritic')
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    blob = torch.load(src, map_location='cpu', weights_only=False)
    opt.load_state_dict(blob['optimizer'])  # continue E7's Adam exactly as E8
    for g in opt.param_groups:
        if g['lr'] != LR:
            sys.exit(f'parent optimizer lr {g["lr"]} != {LR}')
    model.eval()
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, **e8.TASK)
    Xs, Ys, Y2s, Ss, S2s, next_seed, t0 = [], [], [], [], [], seed, time.time()
    with TaiseiEnv(cfg) as raw, open(cdir / 'train.jsonl', 'x', encoding='utf-8') as lf:
        env = e13.LoggingEnv(raw)
        for it in range(iterations):
            env.log = []
            X, Y, Y2, S, S2, stats, next_seed = collect_v3m3(env, raw, model, STEPS_PER_ITERATION, next_seed, rng)
            if any(s in FORBIDDEN for s in range(seed, next_seed)):
                sys.exit('training walked into a forbidden seed')
            if len(env.log) != len(Y):
                sys.exit('step log / label length mismatch')
            for r, y2, y3 in zip(env.log, Y2.tolist(), Y.tolist()):
                r['teacher'] = int(y2)        # E2 label (as E10's step logs)
                r['v3m3'] = int(y3)           # training label
            e13.write_gz(cdir / 'steps' / f'it{it}.steps.jsonl.gz', env.log)
            Xs.append(X)
            Ys.append(Y)
            Y2s.append(Y2)
            Ss.append(S)
            S2s.append(S2)
            eps = stats['episodes']
            rec = {'iteration': it, 'beta': BETA, 'labeller': 'v3-m3', 'dataset': int(sum(len(y) for y in Ys)),
                   'rollout_completed_episodes': len(eps),
                   'rollout_mean_alive_frames': float(np.mean([e['alive_frames'] for e in eps])) if eps else None,
                   'executed_teacher_agreement': stats['executed_teacher_agreement'],
                   'executed_e2_agreement': stats['executed_e2_agreement'],
                   'next_seed': next_seed,
                   'iteration_label_stats': label_stats(Y.tolist(), Y2.tolist()),
                   'episodes': eps, 'teacher_action_histogram': np.bincount(Y, minlength=18).tolist(),
                   'e2_label_histogram': np.bincount(Y2, minlength=18).tolist()}
            if not a.it0_only:
                loss, acc = e7_dagger.fit(model, opt, np.concatenate(Xs), np.concatenate(Ys), EPOCHS, BATCH, gen)
                with torch.no_grad():
                    Xa = torch.as_tensor(np.concatenate(Xs))
                    pred = model(Xa)[0].argmax(-1)
                    acc_e2 = float((pred == torch.as_tensor(np.concatenate(Y2s))).float().mean())
                rec.update(train_loss=loss, train_accuracy=acc, train_accuracy_vs_e2_labels=acc_e2)
            rec['elapsed_s'] = round(time.time() - t0, 1)
            lf.write(json.dumps(rec) + '\n')
            lf.flush()
            print(json.dumps({k: v for k, v in rec.items()
                              if k not in ('episodes', 'teacher_action_histogram', 'e2_label_histogram')}), flush=True)
    if a.it0_only:
        return 0
    Y, Y2 = np.concatenate(Ys), np.concatenate(Y2s)
    ep_k = np.asarray([[r['ep'], r['k']] for it in range(iterations)
                       for r in e13.read_gz(cdir / 'steps' / f'it{it}.steps.jsonl.gz')], np.int64)
    np.savez_compressed(cdir / 'aggregate_labels.npz', v3m3=Y.astype(np.int8), v3m3_scores=np.concatenate(Ss),
                        e2=Y2.astype(np.int8), e2_scores=np.concatenate(S2s), episode_seed_and_step=ep_k)
    checkpoint(model, opt, cdir / 'model.pt', cfg, updates=iterations, steps=iterations * STEPS_PER_ITERATION,
               training_state={'algorithm': 'dagger_finetune_beta0_v3m3_labels', 'labeller': LABELLER,
                               'parent_checkpoint': str(src.relative_to(ROOT)), 'parent_sha256': e8.PARENTS[parent],
                               'training_seed': seed, 'iterations': iterations,
                               'steps_per_iteration': STEPS_PER_ITERATION, 'beta': BETA,
                               'data': 'new on-policy data only (as E8)', 'episode_seeds_last': next_seed - 1,
                               'preregistration': PREREGISTRATION, 'task': TASK_ID},
               skill_action_mask_version=SKILL_ACTION_MASK_VERSION)
    return 0


# ------------------------------------------------------------------ child: evaluation (E8/E9 path)
def cmd_eval_episode(a):
    import torch
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    from risk_aware_teacher import risk_aware_action, risk_aware_scores
    if a.seed not in EVAL_SEEDS:
        sys.exit('not a development evaluation seed')
    ref = e9.reference_checkpoint(a.parent)
    if e8.sha256(ref) != e9.E8_CHILDREN[a.parent]:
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
                           'v3m3': first_argmax(v3m3_scores(self, obs)),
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
                                 trace_callback=rows.append, force_skill_none=True, trace_scores=True)
    if len(rows) != len(shadow):
        sys.exit('trace/shadow length mismatch')
    for path, items in ((a.trace_out, rows), (a.report_out, reports)):
        with gzip.GzipFile(path, 'xb', mtime=0) as f:
            for r in items:
                f.write((json.dumps(r) + '\n').encode())
    with gzip.GzipFile(a.steps_out, 'xb', mtime=0) as f:
        for sh, row in zip(shadow, rows):
            # 'parent' = the reference policy (E8 child of the same parent) argmax on the same state
            f.write((json.dumps({'episode': row['seed'], 'action_index': row['action_index'],
                                 'alive': bool(row['pre']['alive']), 'post_alive': bool(row['post']['alive']),
                                 **sh}) + '\n').encode())
    return 0


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def _nothreads_env(a):
    pre = os.environ.get('LD_PRELOAD', '')
    return {**os.environ, 'TAISEI_LOG_ASYNC': '0', 'OMP_NUM_THREADS': '1',
            'LD_PRELOAD': a.nothreads_shim + (':' + pre if pre else '')}


def _child(args, a, timeout=JOB_TIMEOUT_S, env=None):
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, __file__] + args + _lib(a), capture_output=True, text=True,
                           env=env or {**os.environ, 'OMP_NUM_THREADS': '1'}, timeout=timeout)
        rc, tail = p.returncode, p.stdout[-20000:] + p.stderr[-5000:]
    except subprocess.TimeoutExpired as ex:
        rc, tail = 'timeout', str(ex)[-2000:]
    return rc, tail, round(time.time() - t0, 1)


def step_logs(cdir):
    logs, it = [], 0
    while (cdir / 'steps' / f'it{it}.steps.jsonl.gz').exists():
        logs.append(e13.read_gz(cdir / 'steps' / f'it{it}.steps.jsonl.gz'))
        it += 1
    return logs


def e10_it0(parent):
    return e13.read_gz(ROOT / E10_DIR / f'e10_of_{parent}' / 'steps' / 'it0.steps.jsonl.gz')


def e8_it0(parent):
    return e8.read_jsonl(ROOT / e9.E8_DIR / f'e8_child_of_{parent}' / 'train.jsonl')[0]


def cmd_it0check(a):
    """Before preregistration: iteration-0 rollout identity vs E8 on 3/3 parents (25,000 decisions each)."""
    out = pathlib.Path(a.out_dir) / 'it0check'
    out.mkdir(parents=True, exist_ok=False)
    res, lock = {'decisions_per_parent': STEPS_PER_ITERATION, 'parents': {}}, threading.Lock()

    def one(parent):
        cdir = out / f'it0_{parent}'
        rc, tail, wall = _child(['train', '--parent', str(parent), '--out-dir', str(cdir), '--it0-only'], a)
        (out / f'it0_{parent}.stdout.txt').write_text(tail)
        rec = {'rc': rc, 'wall_s': wall}
        if rc == 0:
            mine = e13.read_gz(cdir / 'steps' / 'it0.steps.jsonl.gz')
            rec.update(it0_compare(mine, e10_it0(parent), e8.read_jsonl(cdir / 'train.jsonl')[0], e8_it0(parent)))
            rec['iteration0_label_stats'] = e8.read_jsonl(cdir / 'train.jsonl')[0]['iteration_label_stats']
        with lock:
            res['parents'][str(parent)] = rec
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        list(ex.map(one, PARENTS))
    res['passed'] = all(r.get('all_identical') for r in res['parents'].values()) and len(res['parents']) == 3
    (out / 'it0check.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps(res, indent=1, sort_keys=True))
    return 0 if res['passed'] else 1


def _card_jobs(a, cdir, spent_box):
    import numpy as np
    logs = step_logs(cdir)
    cd = cdir / 'card_sample'
    cd.mkdir(exist_ok=True)
    sample = e13.card_sample(logs)
    (cd / 'sample.json').write_text(json.dumps(sample))
    by = {}
    for it, ep, k in sample:
        by.setdefault((it, ep), []).append(k)
    jobs = []
    for (it, ep), ks in sorted(by.items()):
        rows = [r for r in logs[it] if r['ep'] == ep]
        upto = max(ks) + 1
        worst = upto + len(ks) * CARD_WORST_PER_STATE
        if spent_box[0] + worst > HARD_STOP_PER_CANDIDATE:
            jobs.append({'job': f'card_it{it}_{ep}', 'skipped': 'hard_stop'})
            continue
        rp = cd / f'it{it}_{ep}.replay.jsonl.gz'
        e13.write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after'],
                           'teacher': r['teacher']} for r in rows[:upto]])
        tf = cd / f'it{it}_{ep}.bestof.targets.json'
        tf.write_text(json.dumps({str(k): {'query': sorted({rows[k]['v3m3'], rows[k]['teacher']})} for k in ks}))
        lp = cd / f'it{it}_{ep}.bestof.labels.jsonl.gz'
        t0 = time.time()
        try:
            p = subprocess.run([sys.executable, str(HERE / 'e13b_bestof_relabel.py'), 'label', '--seed', str(ep),
                                '--replay', str(rp), '--targets', str(tf), '--out', str(lp)] + _lib(a),
                               capture_output=True, text=True, env=_nothreads_env(a), timeout=JOB_TIMEOUT_S)
            rc = p.returncode
            err = p.stderr[-5000:]
        except subprocess.TimeoutExpired as ex:
            rc, err = 'timeout', str(ex)[-2000:]
        ok = rc == 0 and lp.exists()
        used = (upto + sum(r['frames'] for r in e13.read_gz(lp))) if ok else worst
        spent_box[0] += used
        jobs.append({'job': f'card_it{it}_{ep}', 'rc': rc, 'decisions': used, 'wall_s': round(time.time() - t0, 1)})
        if not ok:
            (cd / f'it{it}_{ep}.stderr.txt').write_text(err)
            lp.unlink(missing_ok=True)
    return jobs


def pipeline(a, out, parent, meta, lock):
    name = cand(parent)
    cdir = out / name
    jobs = []
    rc, tail, wall = _child(['train', '--parent', str(parent), '--out-dir', str(cdir)], a)
    jobs.append({'job': f'train_{name}', 'rc': rc, 'wall_s': wall})
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / 'train.stdout.txt').write_text(tail)
    spent = [STEPS_PER_ITERATION + TRAIN_DECISIONS]   # it0check + training (charged in full even on failure)
    if rc == 0:
        for seed in EVAL_SEEDS:
            if spent[0] + MAX_EPISODE_DECISIONS > HARD_STOP_PER_CANDIDATE:
                jobs.append({'job': f'eval_{name}_{seed}', 'skipped': 'hard_stop'})
                continue
            prefix = str(cdir / str(seed))
            erc, etail, ewall = _child(['eval-episode', '--parent', str(parent), '--checkpoint', str(cdir / 'model.pt'),
                                        '--seed', str(seed), '--trace-out', f'{prefix}.trace.jsonl.gz',
                                        '--report-out', f'{prefix}.report.jsonl.gz',
                                        '--steps-out', f'{prefix}.steps.jsonl.gz'], a, timeout=3600)
            frames = e8.read_jsonl(f'{prefix}.report.jsonl.gz')[0]['frames'] if erc == 0 else None
            spent[0] += frames if erc == 0 else MAX_EPISODE_DECISIONS
            if erc != 0:
                pathlib.Path(f'{prefix}.stderr.txt').write_text(etail[-5000:])
                for suffix in ('trace', 'report', 'steps'):  # partial outputs are not evidence
                    pathlib.Path(f'{prefix}.{suffix}.jsonl.gz').unlink(missing_ok=True)
            jobs.append({'job': f'eval_{name}_{seed}', 'rc': erc, 'frames': frames, 'wall_s': ewall})
        jobs += _card_jobs(a, cdir, spent)
    with lock:
        meta['jobs'] += jobs
        meta['charged_decisions'][name] = spent[0]
    print(json.dumps({'candidate': name, 'charged': spent[0],
                      'failed': [j['job'] for j in jobs if j.get('rc') not in (0, None)]}), flush=True)


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    chk = json.loads((out / 'it0check' / 'it0check.json').read_text())
    if not chk.get('passed'):
        sys.exit('iteration-0 identity check did not pass; refusing to run')
    meta = {'provenance': e13.provenance(a), 'jobs': [], 'charged_decisions': {}, 'parallel_jobs': a.nproc,
            'omp_num_threads_children': 1, 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        for f in [ex.submit(pipeline, a, out, p, meta, lock) for p in PARENTS]:
            f.result()
    meta['jobs'].sort(key=lambda j: j['job'])
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    (out / 'run_meta.json').write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    return finalize(out)


# ------------------------------------------------------------------ aggregation (pure)
def _card(cdir, parent, logs):
    import numpy as np
    cd = cdir / 'card_sample'
    agg = np.load(cdir / 'aggregate_labels.npz')
    v3, e2 = agg['v3m3'].astype(int).tolist(), agg['e2'].astype(int).tolist()
    sc3 = agg['v3m3_scores']
    if not (cd / 'sample.json').exists():
        return None, 0
    sample = [tuple(x) for x in json.loads((cd / 'sample.json').read_text())]
    if sample != e13.card_sample(logs):
        raise RuntimeError(f'{cdir.name}: card sample does not reproduce')
    gidx, off = {}, 0
    for it, lg in enumerate(logs):
        for g, r in enumerate(lg):
            gidx[(it, r['ep'], r['k'])] = off + g
        off += len(lg)
    if off != len(v3):
        raise RuntimeError('aggregate / step log length mismatch')
    rows, dec, missing = [], 0, 0
    for it, ep in sorted({(it, ep) for it, ep, _ in sample}):
        lp = cd / f'it{it}_{ep}.bestof.labels.jsonl.gz'
        if not lp.exists():
            missing += 1
            continue
        for r in e13.read_gz(lp):
            g = gidx[(it, ep, r['k'])]
            if r['teacher'] != e2[g]:
                raise RuntimeError('card label job E2 label != aggregate E2 label')
            rows.append({'v3m3': v3[g], 'e2': e2[g], 'q': r['query']})
            dec += r['frames']
        dec += len(e13.read_gz(cd / f'it{it}_{ep}.replay.jsonl.gz'))
    den = [r for r in rows if r['q']['nonempty']]

    def fatal(who):
        return sum(not r['q']['alive'][str(r[who])] for r in den)
    hist = [0] * 18
    for v in v3:
        hist[v] += 1
    win = 0
    for lg in logs:
        for _, rows_ep in e13.split_episodes(lg).items():
            win += len(e13.relabel_targets(rows_ep))
    srt = np.sort(sc3, 1)
    card = {
        'name': f'{cdir.name}_final_aggregate', 'task': TASK_ID, 'preregistration': PREREGISTRATION,
        'files': ['aggregate_labels.npz', 'steps/'], 'features_saved': False,
        'features_note': 'features are reproducible by replaying steps/ (digests checked); not saved',
        'source_policy': f'E7 parent {parent} (init) -> E22a student, on-policy DAgger rollouts, beta = 0 '
                         '(iteration i rolled out by the student after i fits)',
        'source_checkpoint_sha256': e8.PARENTS[parent],
        'labels': f'training label = {LABELLER}; the E2 label (risk_aware_action) and both score vectors are '
                  'stored for every state (aggregate_labels.npz: v3m3, v3m3_scores, e2, e2_scores)',
        'game_seeds': {'train': sorted({r['ep'] for lg in logs for r in lg}), 'dev_eval_used': [], 'sealed_used': []},
        'episodes': len({r['ep'] for lg in logs for r in lg}), 'states': len(v3),
        'action_histogram': hist, 'stay_share': sum(hist[x] for x in (0, 9)) / len(v3),
        **{f'aggregate_{k}': v for k, v in label_stats(v3, e2).items()},
        'near_tie_share_top2_margin_lt_1': float(np.mean(srt[:, -1] - srt[:, -2] < 1)),
        'share_within_120_decisions_before_a_hit_of_labelling_policy': win / len(v3),
        'oracle_fatal_label_rate_sample': {
            'oracle': 'M25_BESTOF_H120', 'sample_size': len(rows), 'nonempty_safe_set': len(den),
            'label_jobs_missing': missing,
            'v3m3_label_fatal': fatal('v3m3'), 'v3m3_label_fatal_rate': fatal('v3m3') / len(den) if den else None,
            'e2_label_fatal': fatal('e2'), 'e2_label_fatal_rate': fatal('e2') / len(den) if den else None,
            'sampling': f'uniform over pre-step-alive vulnerable states of the aggregate, seed {e13.CARD_SAMPLE_SEED} '
                        '(e13.card_sample); e13b_bestof_relabel.py label, lazy query of the v3-m3 and E2 labels '
                        '+ non-empty best-of safe-set scan (H = 120, K_HOLD = 8, continuations {E2 teacher, '
                        'E13 ORACLE-48500 student})'},
        'known_defects': [
            'v3-m3 extrapolates bullets linearly at their current angle (no curving / accelerating bullets); lasers '
            'and walls are scored as in E2.',
            'Best-of "safe" is a lower bound: an action fatal under both continuations is not proven fatal (M25).',
            'The label metric (action held 8 frames, then E2/E13 continue) rated v3-m3 equal to E2 in M36 while its '
            'policy metric was far stronger; this card reports the label metric only.',
            'Continuation student (E13 ORACLE-48500) was trained on the 48500 E13 training-seed block (no dev seeds).'],
    }
    return card, dec


def aggregate(out_dir):
    out_dir = pathlib.Path(out_dir)
    run = json.loads((out_dir / 'run_meta.json').read_text())
    chk = json.loads((out_dir / 'it0check' / 'it0check.json').read_text())
    t66 = json.loads(e8.T66.read_text())['arms']['e2_risk_teacher']['per_seed_alive_frames']
    res = {'schema': 'e22a_v3m3_dagger_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'labeller': LABELLER, 'eval_seeds': EVAL_SEEDS, 'sealed_final_seeds_used': 0,
           'it0check': chk, 'candidates': {}, 'run_meta': run}
    pairs, guard, complete, total = {}, {}, True, 0
    for parent in PARENTS:
        name = cand(parent)
        cdir = out_dir / name
        ref = e9.e8_reference(parent)
        e8_train = e8.read_jsonl(ROOT / e9.E8_DIR / f'e8_child_of_{parent}' / 'train.jsonl')
        tl = cdir / 'train.jsonl'
        train_log = e8.read_jsonl(tl) if tl.exists() else []
        if len(train_log) != ITERATIONS or not (cdir / 'model.pt').exists():
            complete = False
        logs = step_logs(cdir)
        it0 = (it0_compare(logs[0], e10_it0(parent), train_log[0], e8_it0(parent)) if logs and train_log else None)
        reports, trace_rows, per_seed, steps_all = [], [], [], []
        for seed in EVAL_SEEDS:
            rp = cdir / f'{seed}.report.jsonl.gz'
            if not rp.exists():
                complete = False
                per_seed.append({'seed': seed, 'status': 'not_run'})
                continue
            rep = e8.read_jsonl(rp)[0]
            rows = e8.read_jsonl(cdir / f'{seed}.trace.jsonl.gz')
            raw_steps = e8.read_jsonl(cdir / f'{seed}.steps.jsonl.gz')
            steps = e8.load_steps(cdir / f'{seed}.steps.jsonl.gz')
            if len(rows) != len(steps) or len(rows) != rep['frames']:
                raise ValueError(f'{name} {seed}: trace/steps/report length mismatch')
            reports.append(rep)
            trace_rows += rows
            steps_all += raw_steps
            per_seed.append({'seed': seed, 'e8_child_alive': ref[seed], 'alive': rep['alive_frames'],
                             'paired_diff_vs_e8_child': rep['alive_frames'] - ref[seed],
                             'divergence_step_vs_e8_child': e8.divergence_step(steps),
                             'e2_teacher_alive_t66': t66[EVAL_SEEDS.index(seed)],
                             'beyond_e2_teacher': rep['alive_frames'] > t66[EVAL_SEEDS.index(seed)],
                             'deaths': rep['deaths'], 'frames': rep['frames'], 'cleared': bool(rep['cleared']),
                             'timeout_10k_not_clear': bool(rep['truncated'] and not rep['cleared'])})
        audit = survival_dodge_audit.analyze(trace_rows) if trace_rows else None
        alive = [r['alive_frames'] for r in reports]
        bombs = sum(r['bombs_used'] for r in reports)
        fatal_out = audit['metrics']['fatal_outward_command_decisions'] if audit else None
        guard[parent] = {'bombs': bombs, 'fatal_outward': fatal_out}
        card, card_dec = _card(cdir, parent, logs) if (logs and (cdir / 'aggregate_labels.npz').exists()) else (None, 0)
        if card:
            (cdir / 'DATASET_CARD.json').write_text(json.dumps(card, indent=1, sort_keys=True) + '\n')
        fz = None
        if trace_rows:
            fz = idle_audit.analyze_v2(trace_rows, movement_mask=False)
            fz.pop('schema', None)
        vul = [s for s in steps_all if s['alive'] and s['invulnerable'] is False]
        own = {'vulnerable_decisions': len(vul),
               'agreement_with_v3m3': (sum(s['student'] == s['v3m3'] for s in vul) / len(vul)) if vul else None,
               'agreement_with_e2': (sum(s['student'] == s['teacher'] for s in vul) / len(vul)) if vul else None,
               'stay_share': (sum(is_stay(s['student']) for s in vul) / len(vul)) if vul else None,
               'v3m3_label_stay_share': (sum(is_stay(s['v3m3']) for s in vul) / len(vul)) if vul else None}
        dec_train = STEPS_PER_ITERATION * len(train_log)
        dec_eval = sum(r['frames'] for r in reports)
        dec = {'it0check_before_prereg': chk['decisions_per_parent'], 'train': dec_train, 'eval': dec_eval,
               'dataset_card_sample': card_dec,
               'total': chk['decisions_per_parent'] + dec_train + dec_eval + card_dec,
               'hard_stop': HARD_STOP_PER_CANDIDATE}
        total += dec['total']
        cmean = mean(alive) if alive else None
        e8m = mean(ref.values())
        res['candidates'][name] = {
            'parent_checkpoint': f'{e8.CKPT_DIR}/e7_dagger_seed{parent}.pt', 'parent_sha256': e8.PARENTS[parent],
            'checkpoint': f'{name}/model.pt', 'training_seed_first': e8.train_seed(parent),
            'train_log': [{k: v for k, v in r.items() if k not in ('episodes', 'teacher_action_histogram',
                                                                   'e2_label_histogram')} for r in train_log],
            'e8_train_accuracy_per_iteration': [r['train_accuracy'] for r in e8_train],
            'training_episode_seeds': [e['seed'] for r in train_log for e in r.get('episodes', [])],
            'iteration0_rollout_identical_to_e8': it0,
            'decisions': dec, 'mean_alive': cmean, 'e8_child_mean_alive': e8m,
            'relative_change_vs_e8_child': ((cmean - e8m) / e8m) if cmean is not None else None,
            'per_seed': per_seed,
            'seeds_above_e8_child': sum(s.get('paired_diff_vs_e8_child', 0) > 0 for s in per_seed),
            'seeds_below_e8_child': sum(s.get('paired_diff_vs_e8_child', 0) < 0 for s in per_seed),
            'beyond_e2_teacher_seeds': sum(s.get('beyond_e2_teacher', False) for s in per_seed),
            'deaths': sum(r['deaths'] for r in reports), 'bombs_used': bombs,
            'clears': sum(int(r['cleared']) for r in reports),
            'timeouts_10k_not_clears': sum(int(r['truncated'] and not r['cleared']) for r in reports),
            'fatal_outward_command_decisions': fatal_out, 'fatal_outward_limit': FATAL_OUTWARD_LIMIT,
            'own_state_label_agreement': own, 'freeze_gate_v2_report_only': fz,
            'dataset_card': f'{name}/DATASET_CARD.json' if card else None,
            'audit_v2': audit,
        }
        if len(alive) == len(EVAL_SEEDS):
            pairs[parent] = (e8m, cmean)
    res['decisions_total'] = total
    res['hard_stop_total'] = HARD_STOP_TOTAL
    v, ev = verdict_h38(pairs, guard, complete)
    res['verdict'], res['verdict_evidence'] = v, ev
    return res


def compact(out_dir):
    """Size control after the native work (as E8/E10): eval step logs keep the 3 floats derived from the 18 E2
    scores (e8.derived; the trace keeps the scores for gate v2), and aggregate_labels.npz drops the E2 score
    vectors (v3m3 labels + scores and E2 labels kept; e2 scores are recomputable from the replayed states).
    The sha256 of every original file is kept in compaction.json; finalize refuses if the aggregate changes."""
    import numpy as np
    out_dir = pathlib.Path(out_dir)
    log_path = out_dir / 'compaction.json'
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    for path in sorted(out_dir.glob('e22a_v3m3_of_*/*.steps.jsonl.gz')):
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
        log[str(path.relative_to(out_dir))] = {'original_sha256': original}
    for path in sorted(out_dir.glob('e22a_v3m3_of_*/aggregate_labels.npz')):
        agg = dict(np.load(path))
        if 'e2_scores' not in agg:
            continue
        original = e8.sha256(path)
        agg.pop('e2_scores')
        tmp = path.with_name('aggregate_labels.tmp.npz')
        np.savez_compressed(tmp, **agg)
        tmp.replace(path)
        log[str(path.relative_to(out_dir))] = {'original_sha256': original, 'dropped': ['e2_scores']}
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
    print(json.dumps({'verdict': res['verdict'], 'evidence': res['verdict_evidence']}, indent=2))
    return 0


def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
           if e8.sha256(out / n) != d]
    cards = {p: p.read_text() for p in out.glob('*/DATASET_CARD.json')}
    again = aggregate(out)
    same_cards = all(p.read_text() == t for p, t in cards.items())
    for p, t in cards.items():
        p.write_text(t)
    stored = json.loads((out / 'result.json').read_text())
    same = json.dumps(again, sort_keys=True) == json.dumps(stored, sort_keys=True)
    print(json.dumps({'manifest_mismatches': bad, 'result_reproduced': same, 'cards_reproduced': same_cards,
                      'verdict': again['verdict']}, indent=2))
    return 0 if (same and same_cards and not bad) else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)

    def lib(s):
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
    s = sub.add_parser('it0check'); lib(s); s.add_argument('--out-dir', required=True)
    s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('run'); lib(s); s.add_argument('--out-dir', required=True)
    s.add_argument('--nothreads-shim', required=True); s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('train'); lib(s); s.add_argument('--parent', type=int, choices=PARENTS, required=True)
    s.add_argument('--out-dir', required=True)
    s.add_argument('--it0-only', action='store_true', help='single-factor check: iteration-0 collection only')
    s = sub.add_parser('eval-episode'); lib(s); s.add_argument('--parent', type=int, choices=PARENTS, required=True)
    for k in ('--checkpoint', '--trace-out', '--report-out', '--steps-out'):
        s.add_argument(k, required=True)
    s.add_argument('--seed', type=int, required=True)
    for name in ('recompute', 'finalize'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = p.parse_args(argv)
    return {'it0check': cmd_it0check, 'run': cmd_run, 'train': cmd_train, 'eval-episode': cmd_eval_episode,
            'finalize': lambda x: finalize(x.evidence_dir), 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
