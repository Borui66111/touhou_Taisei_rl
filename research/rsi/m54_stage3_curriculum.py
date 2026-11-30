#!/usr/bin/env python3
"""M54 / E24: Stage 3 curriculum step - v3.1-label DAgger from the E22c children, Stage 3 / Stage 1 interleaved
(claude/taisei-rsi-worker-brief-20261201.md task M54; strategy claude/taisei-rsi-strategy-ppo-v2.md).

Preregistration: ledger PREREGISTRATION below (committed and pushed before the native run).

H54: the TSKILL3 DAgger students can learn Stage 3's opening wave and laser segment from v3.1 labels; interleaving
  Stage 1 iterations keeps their Stage 1 skill.

Inputs (brief rule): M50 (T-20261128-163) gave H50v INDETERMINATE and H50l FALSIFIED, so the student observation is
  TSKILL3 v1 unchanged (no v1 + velocity schema, no laser radius change).

Design:
  Parents: the three committed E22c children evidence/e22c_tskill3_dagger_20261201/e22c_t3_of_{48500,48600,48700}/
    model.pt (612 inputs, sha256 checked against that dir's SHA256SUMS); their saved Adam state is continued (lr
    1e-3 checked), loaded through e23_tskill3_aux.install_tskill3 exactly as their eval child loads them.
  Recipe: the E22c DAgger code path (e7_dagger.fit unchanged: 4 epochs, batch 512, lr 1e-3, hard CE on the movement
    label + 0.1 x CE towards skill NONE), 6 iterations x 25,000 decisions, beta = 0 (student-driven). Changes vs E22c,
    all named by the brief: (1) the wall mask is ON in the rollouts (the student executes the argmax of its
    wall-masked movement logits; the fit itself is e7_dagger.fit, unmasked CE, unchanged); (2) iterations 1, 3, 5
    (index 0, 2, 4) roll out on Stage 3 Easy, iterations 2, 4, 6 (index 1, 3, 5) on Stage 1 Easy; (3) labels = teacher
    v3.1 = first argmax of risk_aware_scores_geom(obs, raw, margin=3, velocity_mode='fd_nomove') with M49's raw
    plumbing (m49.raw_enemy_bullets_v31, checked against m36.raw_enemy_bullets every state); (4) the training
    aggregate is these 6 iterations only, refit after every iteration as E22c fits.
  Training episodes: 10k cap (E8/E22c TASK), Reimu A, skills NONE. Seeds: Stage 3 60500+ (48500), 61600+ (48600),
    62700+ (48700); Stage 1 63500+, 64600+, 65700+; each block 800 wide (62700 + 800 = 63500); disjoint from dev 42152-42167, sealed
    43000-43099, E8-E13r 50500-58799 and the PPO blocks 47000-47999 (fail closed).
  One process per iteration (native Taisei is initialised once per process): the model, Adam state, torch / numpy /
    python RNG states, the fit generator and the next seed of each stage are carried in a work-dir state file.
Evaluation (mask on, deterministic argmax, skills NONE; torch_ppo.evaluate with exactly the E17 / M51 eval arguments:
  sampled=False, force_skill_none=True, movement_mask=True, trace_scores=True, trace_unmasked_argmax=True; one
  process per episode; trace rows compacted by e12.compact_row after the laser classification):
  primary  Stage 3 Easy, dev 42152-42159, 10k cap. Each parent's zero-shot Stage 3 score R_p is measured in this run,
           before training, on the same path.
  retention Stage 1 Easy, 16 dev seeds 42152-42167, 20k cap; reference = the parent's M51 mask-on 16-seed mean
           (T-20261128-167): 12,598.1875 / 12,463.9375 / 12,390.6875.
Criteria (brief M54 verbatim; per candidate p, chg_p = (S3_p - R_p) / R_p, ret_p = S1_p / M51_p):
  SUPPORTED     mean chg >= +0.50 AND >= 2/3 chg > 0 AND the arm's Stage 3 mean >= 3,802.25 (E2 teacher, M37) AND
                every ret_p >= 0.90 AND Bombs 0 AND fatal outward-wall 0 (both over all primary + retention episodes).
  FALSIFIED     mean chg <= +0.10, OR ret_p < 0.80 on >= 2/3 candidates.
  INDETERMINATE otherwise; any incomplete candidate (rc != 0, budget skip, missing episode) -> INDETERMINATE.
Report only: first-hit decision > 635 count and distinct first-hit decisions (F2); laser-proximate death share
  (m7.classify_fatal, 24 px) and episodes reaching a collision-active laser; the student's agreement with v3.1 on its
  own Stage 3 vulnerable states; Stage 1 clears; the v3.1 teacher gap (7,367.25, M49); per-stage training accuracy;
  DATASET_CARD per candidate with the QA-12 collapsed near-tie field, an oracle-fatal sample (M25_BESTOF_H120,
  n = 100 uniform over the final aggregate, Stage 3 states included; e13b label job with the state's stage) and the
  NOMOVE override counts.
Budget: hard stop 900,000 decisions per candidate (zero-shot <= 80,080 + training 150,000 + Stage 3 eval <= 80,080 +
  Stage 1 eval <= 320,240 + card), 2,700,000 total; an episode or card job starts only if spent + its worst case
  stays within the hard stop. Every job <= 2 h.

Modes: checks (before the preregistration) / run (parent) / iterate / episode / card-label (children) /
  finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

PREREGISTRATION = 'T-20261128-169'
TASK_ID = 'M54'
PARENTS = [48500, 48600, 48700]
E22C_DIR = HERE / 'evidence' / 'e22c_tskill3_dagger_20261201'
M51_DIR = HERE / 'evidence' / 'm51_stage1_clears_20261201'
M51_MEANS = {48500: 12598.1875, 48600: 12463.9375, 48700: 12390.6875}   # T-20261128-167 primary_maskon
E2_S3 = 3802.25          # E2 teacher Stage 3 Easy 42152-42159 10k (M37)
V31_S3 = 7367.25         # teacher v3.1 Stage 3 Easy 42152-42159 10k (M49)
M3_FIRST_HIT = 635       # v3-m3 first-hit decision on Stage 3 (M37/M45)
ITERATIONS, STEPS, BETA = 6, 25_000, 0.0
LR, BATCH, EPOCHS = 1e-3, 512, 4
STAGE_OF_IT = [3, 1, 3, 1, 3, 1]
TRAIN_CAP = 10_000
S3_BLOCK = {48500: 60500, 48600: 61600, 48700: 62700}
S1_BLOCK = {48500: 63500, 48600: 64600, 48700: 65700}
BLOCK_WIDTH = 800
S3_EVAL, S3_CAP = list(range(42152, 42160)), 10_000
S1_EVAL, S1_CAP = list(range(42152, 42168)), 20_000
DEV = set(range(42152, 42168))
SEALED = set(range(43000, 43100))
FORBIDDEN_RANGES = [(42152, 42167), (43000, 43099), (50500, 58799), (47000, 47999)]
HARD_STOP_PER_CANDIDATE, HARD_STOP_TOTAL = 900_000, 2_700_000
EP_SLACK = 15
CARD_WORST_PER_STATE = 2 * 2 * 120          # 2 queried labels x 2 continuations x H = 120
CARD_N, CARD_SEED = 100, 1717
SUPPORT_MEAN, FALSIFY_MEAN, RET_SUPPORT, RET_FALSIFY = 0.50, 0.10, 0.90, 0.80
MARGIN = 3.0
JOB_TIMEOUT_S = 2 * 3600
CHECK_SEED = 42152


def cand(parent):
    return f'e24_s3cur_of_{parent}'


def parent_dir(parent):
    return E22C_DIR / f'e22c_t3_of_{parent}'


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_gz(path, rows):
    with gzip.GzipFile(path, 'xb', mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r) + '\n').encode())


def read_gz(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def committed_sha(sums_dir, rel):
    for line in (sums_dir / 'SHA256SUMS').read_text().splitlines():
        d, n = line.split('  ', 1)
        if n == rel:
            return d
    raise KeyError(rel)


def parent_sha(parent):
    return committed_sha(E22C_DIR, f'e22c_t3_of_{parent}/model.pt')


def is_stay(a):
    return int(a) % 9 == 0


# ------------------------------------------------------------------ pure helpers (tested)
def forbidden(seed):
    return any(lo <= seed <= hi for lo, hi in FORBIDDEN_RANGES)


def seed_ok(parent, stage, seed):
    base = (S3_BLOCK if stage == 3 else S1_BLOCK)[parent]
    return base <= seed < base + BLOCK_WIDTH and not forbidden(seed)


def verdict_h54(r_parent, s3, s1, guard, complete):
    """r_parent / s3: {parent: Stage 3 8-seed mean (zero-shot parent / child)}; s1: {parent: Stage 1 16-seed mean};
    guard: {parent: {'bombs', 'fatal_outward'}} over all child primary + retention episodes."""
    ev = {'evaluation_complete': bool(complete), 'm51_reference': {str(p): M51_MEANS[p] for p in PARENTS}}
    if not complete or any(len(d) != len(PARENTS) for d in (r_parent, s3, s1, guard)):
        return 'INDETERMINATE', ev
    chg = {p: (s3[p] - r_parent[p]) / r_parent[p] for p in PARENTS}
    ret = {p: s1[p] / M51_MEANS[p] for p in PARENTS}
    m = mean(chg.values())
    arm = mean(s3.values())
    guard_ok = all(g['bombs'] == 0 and g['fatal_outward'] == 0 for g in guard.values())
    ev.update({'stage3_change_vs_zero_shot': {str(p): v for p, v in chg.items()}, 'mean_change': m,
               'improved': sum(v > 0 for v in chg.values()), 'arm_stage3_mean': arm,
               'stage1_retention': {str(p): v for p, v in ret.items()},
               'retention_below_0.80': sum(v < RET_FALSIFY for v in ret.values()),
               'guardrails': {str(p): g for p, g in guard.items()}, 'guardrails_ok': guard_ok})
    if m <= FALSIFY_MEAN or ev['retention_below_0.80'] >= 2:
        return 'FALSIFIED', ev
    if (m >= SUPPORT_MEAN and ev['improved'] >= 2 and arm >= E2_S3 and all(v >= RET_SUPPORT for v in ret.values())
            and guard_ok):
        return 'SUPPORTED', ev
    return 'INDETERMINATE', ev


def card_sample(stage_of_state, alive_vul, n=CARD_N, seed=CARD_SEED):
    """Uniform sample (without replacement) of indices of pre-step-alive vulnerable aggregate states."""
    import random
    pool = [i for i, ok in enumerate(alive_vul) if ok]
    return sorted(random.Random(seed).sample(pool, min(n, len(pool))))


def first_hit_index(rows):
    """Action index of the first pre-vulnerable alive -> not alive (or deaths increment) transition, else None."""
    for r in rows:
        pre, post = r['pre'], r['post']
        if pre['alive'] and pre.get('invulnerable') is False and (post['deaths'] > pre['deaths'] or not post['alive']):
            return r['action_index']
    return None


# ------------------------------------------------------------------ child: one DAgger iteration
def _install():
    import e23_tskill3_aux as e23
    e23.install_tskill3()
    import e7_dagger
    e7_dagger.INPUT_DIM = 612


def v31_label(env, obs):
    """(v3.1 label, v3.1 scores, v3-m3 label, NOMOVE slots, overridden slots) with M49's plumbing."""
    import m36_teacher_geom as m36
    import m49_teacher_v31 as m49
    from risk_aware_teacher import risk_aware_scores_geom
    raw = m49.raw_enemy_bullets_v31(env, obs)
    ref = m36.raw_enemy_bullets(env, obs)
    if [r[:3] for r in raw] != [tuple(x) for x in ref]:
        raise RuntimeError('v3.1 raw plumbing differs from M36 raw_enemy_bullets')
    s31 = [float(x) for x in risk_aware_scores_geom(obs, [r[:6] for r in raw], MARGIN, velocity_mode='fd_nomove')]
    s3 = [float(x) for x in risk_aware_scores_geom(obs, [r[:3] for r in raw], MARGIN)]
    n_nomove = sum(1 for r in raw if r[3] & m49.PFLAG_NOMOVE)
    n_override = sum(1 for r in raw if (r[3] & m49.PFLAG_NOMOVE) and math.hypot(r[4] - r[6], r[5] - r[7]) > m49.OVERRIDE_TOL)
    return m36.label_of(s31), s31, m36.label_of(s3), n_nomove, n_override


def cmd_iterate(a):
    import random
    import numpy as np
    import torch
    _install()
    import e7_dagger
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
    from risk_aware_teacher import risk_aware_action
    import e13_oracle_relabel as e13
    torch.set_num_threads(1)
    p, it = a.parent, a.it
    steps_n = a.steps or STEPS
    if a.steps and not a.check:
        sys.exit('--steps is for checks only')
    stage = STAGE_OF_IT[it]
    work, cdir = pathlib.Path(a.work_dir), pathlib.Path(a.cdir)
    (cdir / 'steps').mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    if it == 0:
        src = parent_dir(p) / 'model.pt'
        if sha256(src) != parent_sha(p):
            sys.exit('parent sha256 mismatch')
        s0 = S3_BLOCK[p]
        torch.manual_seed(s0)
        np.random.seed(s0)
        rng = random.Random(s0)
        gen = torch.Generator().manual_seed(s0)
        model, meta = torch_ppo.load_policy(str(src), 'cpu')
        if int(meta['input_dim']) != 612:
            sys.exit('parent is not a 612-input TSKILL3 checkpoint')
        blob = torch.load(src, map_location='cpu', weights_only=False)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        opt.load_state_dict(blob['optimizer'])
        nxt = {3: S3_BLOCK[p], 1: S1_BLOCK[p]}
        adam_restored = True
    else:
        st = torch.load(work / f'state_it{it - 1}.pt', map_location='cpu', weights_only=False)
        model, meta = torch_ppo.load_policy(str(work / f'model_it{it - 1}.pt'), 'cpu')
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        opt.load_state_dict(torch.load(work / f'model_it{it - 1}.pt', map_location='cpu', weights_only=False)['optimizer'])
        torch.set_rng_state(st['torch_rng'])
        np.random.set_state(st['numpy_rng'])
        rng = random.Random()
        rng.setstate(st['python_rng'])
        gen = torch.Generator()
        gen.set_state(st['fit_gen'])
        nxt = {int(k): v for k, v in st['next_seed'].items()}
        adam_restored = True
    for g in opt.param_groups:
        if g['lr'] != LR:
            sys.exit(f'optimizer lr {g["lr"]} != {LR}')
    model.eval()
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=stage, difficulty=1,
                    practice=False, max_frames=TRAIN_CAP, frames_per_action=1)
    seed = nxt[stage]
    X, Y, S, extra, episodes = [], [], [], [], []
    t0 = time.time()
    with torch_ppo.TaiseiEnv(cfg) as raw:
        env = e13.LoggingEnv(raw)
        if not seed_ok(p, stage, seed):
            sys.exit(f'training seed {seed} outside its block / forbidden')
        obs, _ = env.reset(seed=seed)
        ep_alive = 0
        for _ in range(steps_n):
            x = torch_ppo.skill_features(obs)
            if x.shape[0] != 612:
                raise RuntimeError('feature width mismatch')
            a31, s31, a3, n_nm, n_ov = v31_label(raw, obs)
            a_e2 = risk_aware_action(obs)
            mask = movement_action_mask(obs)
            with torch.no_grad():
                logits = model(torch.as_tensor(x).unsqueeze(0))[0]
                raw_arg = int(logits.argmax(-1).item())
                a_exec = int(apply_movement_mask(logits, [mask]).argmax(-1).item())
            if BETA >= 1.0 or rng.random() < BETA:   # beta = 0: never; same call order as e7_dagger.collect
                a_exec = a31
            X.append(x)
            Y.append(a31)
            S.append(s31)
            extra.append({'v31': a31, 'm3': a3, 'teacher': a_e2, 'raw_argmax': raw_arg,
                          'mask_intervened': raw_arg != a_exec, 'label_mask_valid': bool(mask[a31]),
                          'nomove': n_nm, 'override': n_ov, 'stage': stage})
            obs, _, term, trunc, info = env.step(a_exec)
            ep_alive += int(info.get('alive', obs['skill_state'][0] > 0))
            if term or trunc:
                episodes.append({'seed': seed, 'stage': stage, 'alive_frames': ep_alive, 'deaths': obs['deaths'],
                                 'status': info['status'], 'truncated': bool(trunc)})
                seed += 1
                if not seed_ok(p, stage, seed):
                    raise RuntimeError(f'training seed walked out of its block: {seed}')
                ep_alive = 0
                obs, _ = env.reset(seed=seed)
    nxt[stage] = seed + 1
    if len(env.log) != len(Y):
        sys.exit('step log / label length mismatch')
    for r, e in zip(env.log, extra):
        r.update(e)
    write_gz(cdir / 'steps' / f'it{it}.steps.jsonl.gz', env.log)
    X = np.asarray(X, np.float32)
    np.save(work / f'X_it{it}.npy', X)
    np.savez(work / f'labels_it{it}.npz', v31=np.asarray(Y, np.int64), v31_scores=np.asarray(S, np.float32))
    rec = {'iteration': it, 'stage': stage, 'beta': BETA, 'labeller': 'v3.1', 'steps': steps_n,
           'adam_state_continued': adam_restored, 'rollout_completed_episodes': len(episodes),
           'rollout_mean_alive_frames': float(np.mean([e['alive_frames'] for e in episodes])) if episodes else None,
           'executed_v31_agreement': sum(r['move'] == r['v31'] for r in env.log) / steps_n,
           'mask_intervened': sum(r['mask_intervened'] for r in env.log),
           'labels_mask_invalid': sum(not r['label_mask_valid'] for r in env.log),
           'v31_vs_m3_label_changes': sum(r['v31'] != r['m3'] for r in env.log),
           'states_with_nomove_slot': sum(r['nomove'] > 0 for r in env.log),
           'states_with_override': sum(r['override'] > 0 for r in env.log),
           'episodes': episodes, 'next_seed': {str(k): v for k, v in nxt.items()},
           'v31_label_histogram': np.bincount(np.asarray(Y), minlength=18).tolist()}
    if not a.no_fit:
        Xs = np.concatenate([np.load(work / f'X_it{i}.npy') for i in range(it + 1)])
        Ys = np.concatenate([np.load(work / f'labels_it{i}.npz')['v31'] for i in range(it + 1)])
        st_of = np.concatenate([np.full(len(np.load(work / f'labels_it{i}.npz')['v31']), STAGE_OF_IT[i])
                                for i in range(it + 1)])
        loss, acc = e7_dagger.fit(model, opt, Xs, Ys, EPOCHS, BATCH, gen)
        with torch.no_grad():
            pred = model(torch.as_tensor(Xs))[0].argmax(-1).numpy()
        rec.update(dataset=int(len(Ys)), train_loss=loss, train_accuracy=acc,
                   train_accuracy_by_stage={str(s): float((pred[st_of == s] == Ys[st_of == s]).mean())
                                            for s in (3, 1) if (st_of == s).any()})
        torch_ppo.checkpoint(model, opt, work / f'model_it{it}.pt', cfg, updates=it + 1, steps=(it + 1) * steps_n,
                             training_state={'algorithm': 'dagger_beta0_v31_stage3_stage1_interleaved',
                                             'task': TASK_ID, 'iteration': it})
        torch.save({'torch_rng': torch.get_rng_state(), 'numpy_rng': np.random.get_state(),
                    'python_rng': rng.getstate(), 'fit_gen': gen.get_state(),
                    'next_seed': {str(k): v for k, v in nxt.items()}}, work / f'state_it{it}.pt')
    rec['elapsed_s'] = round(time.time() - t0, 1)
    with open(cdir / 'train.jsonl', 'a', encoding='utf-8') as lf:
        lf.write(json.dumps(rec) + '\n')
    print(json.dumps({k: v for k, v in rec.items() if k not in ('episodes', 'v31_label_histogram')}), flush=True)
    if it == ITERATIONS - 1 and not a.no_fit:
        _finish_candidate(p, work, cdir, cfg, np, torch, torch_ppo)
    return 0


def _finish_candidate(p, work, cdir, cfg, np, torch, torch_ppo):
    from native_rl.torch_ppo import SKILL_ACTION_MASK_VERSION
    model, _ = torch_ppo.load_policy(str(work / f'model_it{ITERATIONS - 1}.pt'), 'cpu')
    blob = torch.load(work / f'model_it{ITERATIONS - 1}.pt', map_location='cpu', weights_only=False)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    opt.load_state_dict(blob['optimizer'])
    torch_ppo.checkpoint(model, opt, cdir / 'model.pt', cfg, updates=ITERATIONS, steps=ITERATIONS * STEPS,
                         training_state={'algorithm': 'dagger_beta0_v31_stage3_stage1_interleaved', 'task': TASK_ID,
                                         'preregistration': PREREGISTRATION,
                                         'parent_checkpoint': str((parent_dir(p) / 'model.pt').relative_to(ROOT)),
                                         'parent_sha256': parent_sha(p), 'iterations': ITERATIONS,
                                         'steps_per_iteration': STEPS, 'stage_of_iteration': STAGE_OF_IT,
                                         'beta': BETA, 'wall_mask_in_rollouts': True,
                                         'labeller': 'teacher v3.1 (risk_aware_scores_geom margin 3, fd_nomove)'},
                         skill_action_mask_version=SKILL_ACTION_MASK_VERSION)
    labs = [np.load(work / f'labels_it{i}.npz') for i in range(ITERATIONS)]
    logs = [read_gz(cdir / 'steps' / f'it{i}.steps.jsonl.gz') for i in range(ITERATIONS)]
    flat = [r for lg in logs for r in lg]
    np.savez_compressed(cdir / 'aggregate_labels.npz',
                        v31=np.concatenate([l['v31'] for l in labs]).astype(np.int8),
                        v31_scores=np.concatenate([l['v31_scores'] for l in labs]),
                        m3=np.asarray([r['m3'] for r in flat], np.int8),
                        e2=np.asarray([r['teacher'] for r in flat], np.int8),
                        stage=np.asarray([r['stage'] for r in flat], np.int8),
                        episode_seed_and_step=np.asarray([[r['ep'], r['k']] for r in flat], np.int64))


# ------------------------------------------------------------------ child: one evaluation episode
def cmd_episode(a):
    import torch
    _install()
    import e12_ppo_warmstart as e12
    import m7_stage3_lasers as m7
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    torch.set_num_threads(1)
    seeds, cap = (S3_EVAL, S3_CAP) if a.stage == 3 else (S1_EVAL, S1_CAP)
    if a.seed not in seeds or a.seed in SEALED or a.cap != cap:
        sys.exit('evaluation seed / cap not in the preregistered set')
    if sha256(a.model) != a.model_sha256:
        sys.exit('model sha256 mismatch')
    prefix = pathlib.Path(a.out_prefix)
    obs_rows, lasers, holder = [], [], {}

    class Spy(torch_ppo.TaiseiEnv):  # read-only observer: v3.1 shadow, boss state, laser log, replay save
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            holder['env'] = self

        def _observe(self, snapshot):
            st, arr = snapshot
            active = [l for l in arr['lasers'] if l.collision_active] if st.laser_count else []
            lasers.append([int(st.logical_frame), int(st.laser_count), len(active)])
            return super()._observe(snapshot)

        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            self._m54_obs = obs
            return obs, info

        def step(self, action):
            obs = self._m54_obs
            move = int(action[0] if isinstance(action, (tuple, list)) else action)
            b = self.prev[0].boss
            row = {'move': move, 'boss': [int(b.active), int(b.phase_index), int(b.attack_id)]}
            if a.stage == 3:
                a31, _, a3, n_nm, n_ov = v31_label(self, obs)
                row.update(v31=a31, m3=a3, nomove=n_nm, override=n_ov)
            obs_rows.append(row)
            out = super().step(action)
            self._m54_obs = out[0]
            return out

        def __exit__(self, *exc):
            self.native.save_replay(str(prefix) + '.tsr')
            return super().__exit__(*exc)

    torch_ppo.TaiseiEnv = Spy  # evaluate() looks the class up in its module globals
    from native_rl.env import REWARD_PRESETS
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=a.stage, difficulty=1,
                    practice=False, max_frames=a.cap, **REWARD_PRESETS['v2.1'])   # as e17._cfg (reward: report only)
    trace = []
    stop = a.stop_after

    class _Stop(Exception):
        pass

    def cb(r):
        trace.append(r)
        if stop and len(trace) >= stop:
            raise _Stop()
    try:
        reports = torch_ppo.evaluate(cfg, a.model, episodes=1, seed=a.seed, sampled=False, trace_callback=cb,
                                     force_skill_none=True, movement_mask=True, trace_scores=True,
                                     trace_unmasked_argmax=True)
    except _Stop:
        reports = [{'stopped_after_trace_rows': len(trace), 'frames': len(trace)}]
    fatal = m7.classify_fatal(trace)
    write_gz(str(prefix) + '.trace.jsonl.gz', [e12.compact_row(r) for r in trace])
    write_gz(str(prefix) + '.report.jsonl.gz', reports)
    write_gz(str(prefix) + '.obs.jsonl.gz', obs_rows)
    write_gz(str(prefix) + '.lasers.jsonl.gz', lasers)
    pathlib.Path(str(prefix) + '.fatal.json').write_text(json.dumps(fatal, sort_keys=True) + '\n')
    if len(trace) != len(obs_rows) or any(int(o['move']) != int(r['movement_action']) for o, r in zip(obs_rows, trace)):
        sys.exit('trace / observer mismatch')
    tsr = pathlib.Path(str(prefix) + '.tsr')
    if tsr.exists() and not reports[0].get('won'):
        tsr.unlink()
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ child: card label (e13b, stage-aware)
def cmd_card_label(a):
    import oracle_lookahead as ol
    import e13b_bestof_relabel as e13b
    ol.TASK = dict(ol.TASK, stage_id=int(a.stage))
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, seed=a.seed, replay=a.replay,
                            targets=a.targets, out=a.out, full_scores=False)
    return e13b.cmd_label(ns)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def _env(shim=None):
    e = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    if shim:
        e.update(TAISEI_LOG_ASYNC='0', LD_PRELOAD=shim + (':' + os.environ['LD_PRELOAD'] if os.environ.get('LD_PRELOAD') else ''))
    return e


def _run(cmd, err_path, env=None, timeout=JOB_TIMEOUT_S):
    t0 = time.time()
    with open(err_path, 'w') as ef:
        try:
            p = subprocess.run(cmd, stdout=ef, stderr=subprocess.STDOUT, env=env or _env(), timeout=timeout)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    return rc, round(time.time() - t0, 1)


def _episode_cmd(a, model, sha, stage, seed, prefix, stop_after=None):
    cap = S3_CAP if stage == 3 else S1_CAP
    cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), 'episode', *_lib(a), '--model', str(model),
           '--model-sha256', sha, '--stage', str(stage), '--seed', str(seed), '--cap', str(cap),
           '--out-prefix', str(prefix)]
    return cmd + (['--stop-after', str(stop_after)] if stop_after else [])


class Budget:
    def __init__(self, meta, path):
        self.meta, self.path, self.lock = meta, path, threading.Lock()

    def reserve(self, name, worst):
        with self.lock:
            spent = self.meta['charged'].get(name, 0) + self.meta['reserved'].get(name, 0)
            if spent + worst > HARD_STOP_PER_CANDIDATE:
                return False
            self.meta['reserved'][name] = self.meta['reserved'].get(name, 0) + worst
            return True

    def settle(self, name, worst, used, job):
        with self.lock:
            self.meta['reserved'][name] -= worst
            self.meta['charged'][name] = self.meta['charged'].get(name, 0) + used
            self.meta['jobs'].append(job)
            self.path.write_text(json.dumps(self.meta, indent=1, sort_keys=True) + '\n')

    def skip(self, job):
        with self.lock:
            self.meta['jobs'].append(job)
            self.path.write_text(json.dumps(self.meta, indent=1, sort_keys=True) + '\n')


def _eval_job(a, bud, name, model, sha, stage, seed, d):
    job = f'{d.name}_{stage}_{seed}'
    cap = S3_CAP if stage == 3 else S1_CAP
    worst = cap + EP_SLACK
    if not bud.reserve(name, worst):
        bud.skip({'job': job, 'candidate': name, 'skipped': 'hard_stop'})
        return
    prefix = d / f's{stage}_{seed}'
    rc, wall = _run(_episode_cmd(a, model, sha, stage, seed, prefix), str(prefix) + '.stderr.txt')
    rep = read_gz(str(prefix) + '.report.jsonl.gz')[0] if rc == 0 else None
    if rc == 0:
        pathlib.Path(str(prefix) + '.stderr.txt').unlink()
    else:
        for suf in ('trace', 'report', 'obs', 'lasers'):
            pathlib.Path(f'{prefix}.{suf}.jsonl.gz').unlink(missing_ok=True)
    bud.settle(name, worst, rep['frames'] if rep else worst,
               {'job': job, 'candidate': name, 'rc': rc, 'wall_s': wall, 'frames': rep['frames'] if rep else None})


def _train_chain(a, bud, out, work, p):
    name = cand(p)
    cdir = out / name
    for it in range(ITERATIONS):
        if (cdir / 'model.pt').exists() and it == ITERATIONS - 1:
            break
        if not bud.reserve(name, STEPS):
            bud.skip({'job': f'train_{name}_it{it}', 'candidate': name, 'skipped': 'hard_stop'})
            return False
        cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), 'iterate', *_lib(a), '--parent', str(p),
               '--it', str(it), '--work-dir', str(work / name), '--cdir', str(cdir)]
        cdir.mkdir(parents=True, exist_ok=True)
        rc, wall = _run(cmd, str(cdir / f'train_it{it}.log'))
        bud.settle(name, STEPS, STEPS, {'job': f'train_{name}_it{it}', 'candidate': name, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            return False
    return True


def _card_jobs(a, bud, out, p):
    import numpy as np
    name = cand(p)
    cdir = out / name
    logs = [read_gz(cdir / 'steps' / f'it{i}.steps.jsonl.gz') for i in range(ITERATIONS)]
    flat = [(i, r) for i, lg in enumerate(logs) for r in lg]
    sample = card_sample(None, [r['alive'] and not r['invulnerable'] for _, r in flat])
    cd = cdir / 'card_sample'
    cd.mkdir(exist_ok=True)
    (cd / 'sample.json').write_text(json.dumps(sample) + '\n')
    by = {}
    for g in sample:
        it, r = flat[g]
        by.setdefault((it, r['ep']), []).append(r['k'])
    for (it, ep), ks in sorted(by.items()):
        rows = [r for r in logs[it] if r['ep'] == ep]
        upto = max(ks) + 1
        worst = upto + len(ks) * CARD_WORST_PER_STATE
        job = f'card_{name}_it{it}_{ep}'
        if not bud.reserve(name, worst):
            bud.skip({'job': job, 'candidate': name, 'skipped': 'hard_stop'})
            continue
        rp, tf, lp = (cd / f'it{it}_{ep}.replay.jsonl.gz', cd / f'it{it}_{ep}.targets.json',
                      cd / f'it{it}_{ep}.labels.jsonl.gz')
        for f in (rp, lp):
            f.unlink(missing_ok=True)
        write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after'], 'teacher': r['teacher']}
                      for r in rows[:upto]])
        tf.write_text(json.dumps({str(k): {'query': sorted({rows[k]['v31'], rows[k]['teacher']})} for k in ks}))
        cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), 'card-label', *_lib(a), '--stage',
               str(STAGE_OF_IT[it]), '--seed', str(ep), '--replay', str(rp), '--targets', str(tf), '--out', str(lp)]
        rc, wall = _run(cmd, str(cd / f'it{it}_{ep}.stderr.txt'), env=_env(a.nothreads_shim))
        ok = rc == 0 and lp.exists()
        used = (upto + sum(r['frames'] for r in read_gz(lp))) if ok else worst
        if ok:
            (cd / f'it{it}_{ep}.stderr.txt').unlink()
        else:
            lp.unlink(missing_ok=True)
        bud.settle(name, worst, used, {'job': job, 'candidate': name, 'rc': rc, 'wall_s': wall, 'decisions': used})


def cmd_run(a):
    out, work = pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    mp = out / 'run_meta.json'
    meta = json.loads(mp.read_text()) if mp.exists() else {
        'jobs': [], 'charged': {}, 'reserved': {}, 'parallel_jobs': a.nproc,
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'library_sha256': sha256(a.library), 'nothreads_shim_sha256': sha256(a.nothreads_shim)}
    meta['reserved'] = {}
    bud = Budget(meta, mp)
    done = {j['job'] for j in meta['jobs'] if j.get('rc') == 0}
    shas = {p: parent_sha(p) for p in PARENTS}
    for p in PARENTS:
        if sha256(parent_dir(p) / 'model.pt') != shas[p]:
            sys.exit('parent sha256 mismatch')
    # phase A: zero-shot Stage 3 of every parent (before any training)
    jobs = []
    for p in PARENTS:
        d = out / cand(p) / 'zero_shot'
        d.mkdir(parents=True, exist_ok=True)
        jobs += [(cand(p), parent_dir(p) / 'model.pt', shas[p], 3, s, d) for s in S3_EVAL
                 if f'zero_shot_3_{s}' not in {j['job'] for j in meta['jobs'] if j.get('rc') == 0 and j['candidate'] == cand(p)}]
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        list(ex.map(lambda j: _eval_job(a, bud, *j), jobs))
    # phase B: training chains (parallel up to nproc)
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        trained = dict(zip(PARENTS, ex.map(lambda p: _train_chain(a, bud, out, work, p), PARENTS)))
    # phase C: child evaluation (Stage 3 primary, Stage 1 retention)
    jobs = []
    for p in PARENTS:
        ck = out / cand(p) / 'model.pt'
        if not trained[p] or not ck.exists():
            continue
        sha = sha256(ck)
        for stage, seeds in ((3, S3_EVAL), (1, S1_EVAL)):
            d = out / cand(p) / f'eval_s{stage}'
            d.mkdir(exist_ok=True)
            jobs += [(cand(p), ck, sha, stage, s, d) for s in seeds]
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        list(ex.map(lambda j: _eval_job(a, bud, *j), jobs))
    # phase D: dataset-card oracle sample (report only, budget-gated last)
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        list(ex.map(lambda p: _card_jobs(a, bud, out, p) if trained[p] else None, PARENTS))
    meta['jobs'].sort(key=lambda j: j['job'])
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta.pop('reserved', None)
    mp.write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    return finalize(out)


# ------------------------------------------------------------------ aggregation (pure)
def _episodes(d, stage, seeds):
    import survival_dodge_audit
    per, rows_all, fatal_events, complete = [], [], [], True
    for s in seeds:
        pre = d / f's{stage}_{s}'
        rp = pathlib.Path(f'{pre}.report.jsonl.gz')
        if not rp.exists():
            complete = False
            per.append({'seed': s, 'status': 'not_run'})
            continue
        rep = read_gz(rp)[0]
        rows = read_gz(f'{pre}.trace.jsonl.gz')
        obs = read_gz(f'{pre}.obs.jsonl.gz')
        las = read_gz(f'{pre}.lasers.jsonl.gz')
        fat = json.loads(pathlib.Path(f'{pre}.fatal.json').read_text())
        if len(rows) != rep['frames'] or len(obs) != len(rows):
            raise ValueError(f'{pre}: trace / obs / report length mismatch')
        fh = first_hit_index(rows)
        vul = [(o, r) for o, r in zip(obs, rows) if r['pre']['alive'] and r['pre'].get('invulnerable') is False]
        rec = {'seed': s, 'alive': rep['alive_frames'], 'frames': rep['frames'], 'deaths': rep['deaths'],
               'bombs': rep['bombs_used'], 'won': bool(rep.get('won')), 'cleared': bool(rep.get('cleared')),
               'truncated': bool(rep.get('truncated')), 'first_hit_decision': fh,
               'reached_collision_active_laser': any(x[2] > 0 for x in las),
               'fatal_transitions': fat['fatal_transitions'], 'laser_proximate_deaths': fat['laser_proximate'],
               'mask_intervened': sum(bool(r.get('mask_intervened')) for r in rows)}
        if stage == 3:
            rec.update(vulnerable=len(vul), agree_v31=sum(o['move'] == o['v31'] for o, _ in vul),
                       states_with_override=sum(o['override'] > 0 for o in obs))
        per.append(rec)
        rows_all += rows
        fatal_events += fat['events']
    audit = survival_dodge_audit.analyze(rows_all) if rows_all else None
    ok = [r for r in per if 'alive' in r]
    n_fatal = sum(r['fatal_transitions'] for r in ok)
    summ = {'episodes': len(ok), 'complete': complete and len(ok) == len(seeds),
            'mean_alive': mean(r['alive'] for r in ok) if ok and complete else None,
            'deaths': sum(r['deaths'] for r in ok), 'bombs': sum(r['bombs'] for r in ok),
            'clears': sum(r['cleared'] for r in ok), 'won': sum(r['won'] for r in ok),
            'fatal_outward': audit['metrics']['fatal_outward_command_decisions'] if audit else None,
            'mask_intervention_rate': (sum(r['mask_intervened'] for r in ok) / sum(r['frames'] for r in ok)) if ok else None,
            'first_hit_after_635': sum(1 for r in ok if r['first_hit_decision'] is not None
                                       and r['first_hit_decision'] > M3_FIRST_HIT),
            'distinct_first_hit_decisions': len({r['first_hit_decision'] for r in ok if r['first_hit_decision'] is not None}),
            'episodes_without_hit': sum(r['first_hit_decision'] is None for r in ok),
            'reached_collision_active_laser': sum(r['reached_collision_active_laser'] for r in ok),
            'fatal_transitions': n_fatal, 'laser_proximate_deaths': sum(r['laser_proximate_deaths'] for r in ok),
            'laser_proximate_share': (sum(r['laser_proximate_deaths'] for r in ok) / n_fatal) if n_fatal else 0.0,
            'per_seed': per}
    if stage == 3 and ok:
        v = sum(r['vulnerable'] for r in ok)
        summ['agreement_with_v31_own_vulnerable_states'] = (sum(r['agree_v31'] for r in ok) / v) if v else None
        summ['states_with_nomove_override'] = sum(r['states_with_override'] for r in ok)
    return summ


def _card(cdir, p, logs):
    import numpy as np
    import e22b_v3m3_aux as e22b
    agg = np.load(cdir / 'aggregate_labels.npz')
    v31, m3, e2, stg = (agg[k].astype(int).tolist() for k in ('v31', 'm3', 'e2', 'stage'))
    sc = agg['v31_scores']
    flat = [(i, r) for i, lg in enumerate(logs) for r in lg]
    if len(flat) != len(v31) or any(r['v31'] != v31[g] for g, (_, r) in enumerate(flat)):
        raise RuntimeError('aggregate / step logs disagree')
    cd = cdir / 'card_sample'
    sample_rows, card_dec, missing = [], 0, 0
    if (cd / 'sample.json').exists():
        sample = json.loads((cd / 'sample.json').read_text())
        if sample != card_sample(None, [r['alive'] and not r['invulnerable'] for _, r in flat]):
            raise RuntimeError('card sample does not reproduce')
        gidx = {(it, r['ep'], r['k']): g for g, (it, r) in enumerate(flat)}
        for it, ep in sorted({(flat[g][0], flat[g][1]['ep']) for g in sample}):
            lp = cd / f'it{it}_{ep}.labels.jsonl.gz'
            if not lp.exists():
                missing += 1
                continue
            card_dec += len(read_gz(cd / f'it{it}_{ep}.replay.jsonl.gz'))
            for r in read_gz(lp):
                g = gidx[(it, ep, r['k'])]
                if r['teacher'] != e2[g]:
                    raise RuntimeError('card E2 label != aggregate E2 label')
                sample_rows.append({'stage': stg[g], 'v31': v31[g], 'e2': e2[g], 'q': r['query']})
                card_dec += r['frames']
    den = [r for r in sample_rows if r['q']['nonempty']]

    def fatal(who, rows):
        return sum(not r['q']['alive'][str(r[who])] for r in rows)
    by_stage = {}
    for s in (3, 1):
        rs = [r for r in den if r['stage'] == s]
        by_stage[str(s)] = {'nonempty_safe_set': len(rs), 'v31_label_fatal': fatal('v31', rs),
                            'e2_label_fatal': fatal('e2', rs),
                            'sampled': sum(r['stage'] == s for r in sample_rows)}
    hist = [0] * 18
    for v in v31:
        hist[v] += 1
    gaps = [e22b.collapsed_gap([float(x) for x in s]) for s in sc]
    srt = np.sort(sc, 1)
    n = len(v31)
    card = {
        'name': f'{cdir.name}_final_aggregate', 'task': TASK_ID, 'preregistration': PREREGISTRATION,
        'files': ['aggregate_labels.npz', 'steps/'], 'features_saved': False,
        'features_note': 'TSKILL3 v1 features are reproducible by replaying steps/ (digests checked); not saved',
        'source_policy': f'E22c child {p} (init, TSKILL3 v1, 612 inputs) -> E24 student; on-policy DAgger rollouts, '
                         'beta = 0, wall mask on; iterations 0/2/4 Stage 3 Easy, 1/3/5 Stage 1 Easy',
        'source_checkpoint_sha256': parent_sha(p),
        'labels': 'training label = teacher v3.1 (first argmax of risk_aware_scores_geom, margin 3, '
                  'velocity_mode fd_nomove, M49); v3-m3 and E2 labels stored per state (report only)',
        'game_seeds': {'train_stage3': sorted({r['ep'] for _, r in flat if r['stage'] == 3}),
                       'train_stage1': sorted({r['ep'] for _, r in flat if r['stage'] == 1}),
                       'dev_eval_used': [], 'sealed_used': []},
        'episodes': len({(r['stage'], r['ep']) for _, r in flat}), 'states': n,
        'states_by_stage': {str(s): sum(x == s for x in stg) for s in (3, 1)},
        'action_histogram': hist, 'stay_share': sum(hist[x] for x in (0, 9)) / n,
        'stay_share_by_stage': {str(s): (sum(is_stay(v) for v, x in zip(v31, stg) if x == s)
                                         / max(1, sum(x == s for x in stg))) for s in (3, 1)},
        'v31_vs_m3_label_change_rate': sum(a != b for a, b in zip(v31, m3)) / n,
        'v31_vs_m3_label_change_rate_by_stage': {str(s): (sum(a != b for a, b, x in zip(v31, m3, stg) if x == s)
                                                          / max(1, sum(x == s for x in stg))) for s in (3, 1)},
        'v31_vs_e2_label_change_rate': sum(a != b for a, b in zip(v31, e2)) / n,
        'nomove_override_states': sum(r['override'] > 0 for _, r in flat),
        'nomove_override_states_by_stage': {str(s): sum(r['override'] > 0 for _, r in flat if r['stage'] == s)
                                            for s in (3, 1)},
        'states_with_nomove_slot': sum(r['nomove'] > 0 for _, r in flat),
        'labels_mask_invalid': sum(not r['label_mask_valid'] for _, r in flat),
        'near_tie_share_top2_margin_lt_1': float(np.mean(srt[:, -1] - srt[:, -2] < 1)),
        'v31_near_tie_gap_lt_1_collapsed_17': sum(g < 1.0 for g in gaps) / n,
        'v31_near_tie_gap_lt_0.01_collapsed_17': sum(g < 0.01 for g in gaps) / n,
        'near_tie_note': 'QA-12: collapsed fields drop the duplicate stay (action 9)',
        'oracle_fatal_label_rate_sample': {
            'oracle': 'M25_BESTOF_H120', 'sample_size': len(sample_rows), 'nonempty_safe_set': len(den),
            'label_jobs_missing': missing,
            'v31_label_fatal': fatal('v31', den), 'v31_label_fatal_rate': fatal('v31', den) / len(den) if den else None,
            'e2_label_fatal': fatal('e2', den), 'e2_label_fatal_rate': fatal('e2', den) / len(den) if den else None,
            'by_stage': by_stage,
            'sampling': f'uniform over pre-step-alive vulnerable states of the final aggregate (both stages), seed '
                        f'{CARD_SEED}; e13b_bestof_relabel.py label run with the state\'s stage (lazy query of the v3.1 '
                        'and E2 labels + non-empty best-of safe-set scan, H = 120, K_HOLD = 8, continuations {E2 '
                        'teacher, E13 ORACLE-48500 student})'},
        'known_defects': [
            'v3.1 extrapolates bullets linearly (finite-difference velocity for PFLAG_NOMOVE bullets); curving trails '
            'still mis-extrapolate at longer horizons (auditor run 5: k = 14 residual > 3 px on 44%).',
            'Lasers are scored by the teacher as points with half-width + 6 (QA-10/QA-13 family); TSKILL3 v1 laser TTI '
            'uses the visual half-width (QA-13, M50 H50l FALSIFIED, v1 kept).',
            'Best-of "safe" is a lower bound (M25); both continuations were developed on Stage 1 (E2 teacher, E13 '
            'ORACLE-48500 student), so on Stage 3 states the oracle is weaker.',
            'Non-alive (respawn) and invulnerable states are labelled and trained on (as E8-E22c).'],
    }
    return card, card_dec


def aggregate(out):
    out = pathlib.Path(out)
    run = json.loads((out / 'run_meta.json').read_text())
    res = {'schema': 'm54_stage3_curriculum_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'stage3_eval_seeds': S3_EVAL, 'stage1_eval_seeds': S1_EVAL, 'sealed_final_seeds_used': 0,
           'references': {'m51_stage1_maskon_means': {str(p): M51_MEANS[p] for p in PARENTS}, 'e2_teacher_s3': E2_S3,
                          'v31_teacher_s3': V31_S3},
           'candidates': {}, 'run_meta': run}
    r_par, s3, s1, guard, complete, total = {}, {}, {}, {}, True, 0
    for p in PARENTS:
        name = cand(p)
        cdir = out / name
        zs = _episodes(cdir / 'zero_shot', 3, S3_EVAL)
        tl = cdir / 'train.jsonl'
        train = [json.loads(l) for l in tl.read_text().splitlines()] if tl.exists() else []
        c = {'parent_checkpoint': str((parent_dir(p) / 'model.pt').relative_to(ROOT)), 'parent_sha256': parent_sha(p),
             'zero_shot_stage3': zs,
             'train_log': [{k: v for k, v in r.items() if k not in ('episodes', 'v31_label_histogram')} for r in train],
             'training_episodes': [e for r in train for e in r['episodes']]}
        if not zs['complete']:
            complete = False
        else:
            r_par[p] = zs['mean_alive']
        if len(train) != ITERATIONS or not (cdir / 'model.pt').exists():
            complete = False
        if (cdir / 'model.pt').exists():
            e3 = _episodes(cdir / 'eval_s3', 3, S3_EVAL)
            e1 = _episodes(cdir / 'eval_s1', 1, S1_EVAL)
            c.update(model_sha256=sha256(cdir / 'model.pt'), eval_stage3=e3, eval_stage1=e1)
            if e3['complete'] and e1['complete']:
                s3[p], s1[p] = e3['mean_alive'], e1['mean_alive']
                guard[p] = {'bombs': e3['bombs'] + e1['bombs'],
                            'fatal_outward': (e3['fatal_outward'] or 0) + (e1['fatal_outward'] or 0)}
                c['stage3_change_vs_zero_shot'] = ((e3['mean_alive'] - zs['mean_alive']) / zs['mean_alive']
                                                   if zs['mean_alive'] else None)
                c['stage3_seeds_better_than_zero_shot'] = sum(
                    a.get('alive', -1) > b.get('alive', 1e9) for a, b in zip(e3['per_seed'], zs['per_seed']))
                c['stage1_retention_vs_m51'] = e1['mean_alive'] / M51_MEANS[p]
                c['v31_teacher_gap_stage3'] = e3['mean_alive'] / V31_S3
            else:
                complete = False
            logs = [read_gz(cdir / 'steps' / f'it{i}.steps.jsonl.gz') for i in range(ITERATIONS)]
            card, card_dec = _card(cdir, p, logs)
            (cdir / 'DATASET_CARD.json').write_text(json.dumps(card, indent=1, sort_keys=True) + '\n')
            c['dataset_card'] = f'{name}/DATASET_CARD.json'
            c['card_decisions'] = card_dec
        c['decisions_charged'] = run['charged'].get(name, 0)
        total += c['decisions_charged']
        res['candidates'][name] = c
    v, ev = verdict_h54(r_par, s3, s1, guard, complete)
    res.update(decisions_total=total, hard_stop_total=HARD_STOP_TOTAL, verdict=v, verdict_evidence=ev)
    if s3:
        res['arm_stage3_mean'] = mean(s3.values())
    return res


def finalize(out):
    out = pathlib.Path(out)
    res = aggregate(out)
    (out / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    write_manifest(out)
    print(json.dumps({'verdict': res['verdict'], 'evidence': res['verdict_evidence']}, indent=2))
    return 0


def write_manifest(out, name='SHA256SUMS', sub=None):
    out = pathlib.Path(out)
    base = out / sub if sub else out
    files = sorted(p for p in base.rglob('*') if p.is_file() and not p.name.startswith('SHA256SUMS'))
    (out / name).write_text(''.join(f'{sha256(p)}  {p.relative_to(out)}\n' for p in files))


def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
           if sha256(out / n) != d]
    cards = {q: q.read_text() for q in out.glob('*/DATASET_CARD.json')}
    again = aggregate(out)
    same_cards = all(q.read_text() == t for q, t in cards.items())
    for q, t in cards.items():
        q.write_text(t)
    stored = json.loads((out / 'result.json').read_text())
    same = json.dumps(again, sort_keys=True) == json.dumps(stored, sort_keys=True)
    print(json.dumps({'manifest_mismatches': bad, 'result_reproduced': same, 'cards_reproduced': same_cards,
                      'verdict': again['verdict']}, indent=2))
    return 0 if (same and same_cards and not bad) else 1


# ------------------------------------------------------------------ checks before the preregistration
def cmd_checks(a):
    """(1) Stage 1 eval-path identity: E22c-48500 on 42152 with this module's episode child (20k cap) == M51's
    committed mask-on trace and report (row for row). (2) Iteration plumbing on 48700's own training blocks:
    iteration 0 (Stage 3) 1,000 decisions run twice -> identical step logs (determinism); then iteration 0 with the
    fit (1,000) and iteration 1 (Stage 1, 1,000) chained through the work-dir state. Engineering only (<= 20k)."""
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=False)
    work = pathlib.Path(a.work_dir) / 'checks'
    me = [sys.executable, str(pathlib.Path(__file__).resolve())]
    res = {'decisions': {}}
    p = 48500
    sha = parent_sha(p)
    pre = out / f'evalpath_e22c_{p}_{CHECK_SEED}'
    rc, wall = _run(_episode_cmd(a, parent_dir(p) / 'model.pt', sha, 1, CHECK_SEED, pre), str(pre) + '.stderr.txt')
    ref_dir = M51_DIR / 'maskon' / f'e22c_{p}'
    ok = rc == 0
    if ok:
        mine, ref = read_gz(f'{pre}.trace.jsonl.gz'), read_gz(ref_dir / f'eval_{CHECK_SEED}.trace.jsonl.gz')
        rep, rref = read_gz(f'{pre}.report.jsonl.gz'), read_gz(ref_dir / f'eval_{CHECK_SEED}.report.jsonl.gz')
        bad = next((i for i, (x, y) in enumerate(zip(mine, ref)) if x != y), None)
        res['eval_path_identity'] = {'rc': rc, 'wall_s': wall, 'rows': len(mine), 'm51_rows': len(ref),
                                     'first_difference': bad, 'trace_identical': mine == ref,
                                     'report_identical': rep == rref, 'frames': rep[0]['frames'],
                                     'alive': rep[0]['alive_frames'], 'won': rep[0].get('won')}
        res['decisions']['eval_path'] = rep[0]['frames']
        pathlib.Path(str(pre) + '.stderr.txt').unlink()
    else:
        res['eval_path_identity'] = {'rc': rc}
    q = 48700
    runs = {}
    for tag, extra, it in (('det_a', ['--no-fit'], 0), ('det_b', ['--no-fit'], 0), ('chain', [], 0), ('chain', [], 1)):
        cdir = out / f'iter_{tag}'
        cmd = me + ['iterate', *_lib(a), '--parent', str(q), '--it', str(it), '--work-dir', str(work / tag),
                    '--cdir', str(cdir), '--steps', '1000', '--check'] + extra
        rc, wall = _run(cmd, str(out / f'iter_{tag}_it{it}.log'))
        runs[f'{tag}_it{it}'] = {'rc': rc, 'wall_s': wall}
        res['decisions'][f'iter_{tag}_it{it}'] = 1000
    la = read_gz(out / 'iter_det_a' / 'steps' / 'it0.steps.jsonl.gz')
    lb = read_gz(out / 'iter_det_b' / 'steps' / 'it0.steps.jsonl.gz')
    lc0 = read_gz(out / 'iter_chain' / 'steps' / 'it0.steps.jsonl.gz')
    lc1 = read_gz(out / 'iter_chain' / 'steps' / 'it1.steps.jsonl.gz')
    tlog = [json.loads(l) for l in (out / 'iter_chain' / 'train.jsonl').read_text().splitlines()]
    res['iterate'] = {'runs': runs, 'determinism_it0_identical': la == lb, 'chain_it0_equals_det': lc0 == la,
                      'chain_it0_stage': sorted({r['stage'] for r in lc0}), 'chain_it1_stage': sorted({r['stage'] for r in lc1}),
                      'chain_it1_first_seed': lc1[0]['ep'], 'chain_it0_first_seed': lc0[0]['ep'],
                      'train_log': [{k: r[k] for k in ('iteration', 'stage', 'train_accuracy', 'train_accuracy_by_stage',
                                                       'labels_mask_invalid', 'v31_vs_m3_label_changes',
                                                       'states_with_override', 'mask_intervened', 'next_seed')}
                                    for r in tlog]}
    res['decisions']['total'] = sum(v for k, v in res['decisions'].items())
    res['all_pass'] = bool(res['eval_path_identity'].get('trace_identical') and res['eval_path_identity'].get('report_identical')
                           and res['iterate']['determinism_it0_identical'] and res['iterate']['chain_it0_equals_det']
                           and res['iterate']['chain_it0_stage'] == [3] and res['iterate']['chain_it1_stage'] == [1]
                           and all(r['rc'] == 0 for r in runs.values()))
    for tag in ('det_a', 'det_b', 'chain'):   # keep the logs, drop bulky step logs except the summary
        pass
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    write_manifest(pathlib.Path(a.out_dir), 'SHA256SUMS.prereg', 'checks')
    print(json.dumps(res, indent=1))
    return 0 if res['all_pass'] else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)

    def lib(s):
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
    s = sub.add_parser('checks'); lib(s); s.add_argument('--out-dir', required=True); s.add_argument('--work-dir', required=True)
    s = sub.add_parser('run'); lib(s); s.add_argument('--out-dir', required=True); s.add_argument('--work-dir', required=True)
    s.add_argument('--nothreads-shim', required=True); s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('iterate'); lib(s); s.add_argument('--parent', type=int, choices=PARENTS, required=True)
    s.add_argument('--it', type=int, choices=range(ITERATIONS), required=True)
    s.add_argument('--work-dir', required=True); s.add_argument('--cdir', required=True)
    s.add_argument('--steps', type=int, default=0); s.add_argument('--check', action='store_true')
    s.add_argument('--no-fit', action='store_true')
    s = sub.add_parser('episode'); lib(s)
    for k in ('--model', '--model-sha256', '--out-prefix'):
        s.add_argument(k, required=True)
    for k in ('--stage', '--seed', '--cap'):
        s.add_argument(k, type=int, required=True)
    s.add_argument('--stop-after', type=int, default=0)
    s = sub.add_parser('card-label'); lib(s)
    for k in ('--replay', '--targets', '--out'):
        s.add_argument(k, required=True)
    s.add_argument('--stage', type=int, choices=(1, 3), required=True); s.add_argument('--seed', type=int, required=True)
    for name in ('recompute', 'finalize'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = p.parse_args(argv)
    return {'checks': cmd_checks, 'run': cmd_run, 'iterate': cmd_iterate, 'episode': cmd_episode,
            'card-label': cmd_card_label, 'finalize': lambda x: finalize(x.evidence_dir),
            'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
