#!/usr/bin/env python3
"""M55 / E25: does the TSKILL3 anchored PPO keep improving with budget? (claude/taisei-rsi-worker-brief-20261201-b.md
task M55, which names the experiment "E24"; that label was already used by M54's Stage 3 curriculum result
(T-20261128-173), so this experiment is E25 in code and evidence. Strategy claude/taisei-rsi-strategy-ppo-v2.md
§2 "Cold start" row, §5 Cycle 18 "clears as the saturation-free metric").

Preregistration: ledger PREREGISTRATION. Rebuilt simulator (public Taisei 5668c41b + patch), Stage 1 Easy
(difficulty 1, passed explicitly by e17._cfg), Reimu A, 1-frame actions, skills forced NONE. One process per
buffer rebuild, training run, evaluation episode and oracle-label job.

H55: +301,056 PPO decisions on the committed E23 students (model + Adam state restored, v3-m3 aux labels, TSKILL3
v1) raises Stage 1 clears, as E21 did for the 546-input students.

Design = the E21 continuation path (e21_budget_scaling.cmd_train) applied to the E23 TSKILL3 students, one arm
(PG terms on: entropy 0.01, policy_loss_coef 1.0), one candidate per parent 48500 / 48600 / 48700:
  - start = evidence/e23_tskill3_aux_20261201/e23_t3_<p>/model.pt (M41, T-20261128-160), sha256 checked against
    that dir's SHA256SUMS; model AND Adam state (torch_ppo.train(init, init_optimizer=True)); lr 1e-4;
    no critic warm-up, no KL anchor; TSKILL3 v1 observation switch (e23_tskill3_aux.install_tskill3) in every child;
  - PPO_DECISIONS = 12 phases x 25,088 = 301,056 (rollout 512, reward v2.1 preset with its E2-scored stay term,
    gamma 0.999, GAE 0.95, shared SkillActorCritic (612 inputs, expand_input wrapper), wall mask with the W-1 fix,
    skills NONE, constant aux CE lambda 1.0, aux minibatch 64 per PPO minibatch, buffer cap 200k FIFO);
  - aux labels = v3-m3 (first argmax of risk_aware_scores_geom(obs, m36.raw_enemy_bullets(env, obs), margin 3),
    computed from the pre-step raw snapshot env.prev, the E22b/E23 PreSnapEnv labeller); the E2 label of every
    decision is recorded (report only);
  - aux buffer at the start = EVERY decision the E23 run logged (steps.jsonl.gz: critic warm-up + 4 PPO phases),
    rebuilt by replaying each logged training episode from its game seed in a separate process: per-step digests
    AND the logged v3-m3 label must match (fail closed); 612 features and wall masks recomputed;
  - label boundaries after continued phases 1..11 (e17 Boundaries / AuxBuffer / aux_loss_factory unchanged);
  - aux minibatch RNG numpy default_rng(parent); torch / numpy / python RNG seeded with the parent id (E21);
  - training game seeds: 66500+ (48500), 67600+ (48600), 68700+ (48700) via torch_ppo.train(game_seed_block=...)
    (opt-in, default path unchanged); blocks [base, base + 999] are disjoint from dev 42152-42167, sealed
    43000-43099, 47000-47999, E8-E13r 50500-58799 and M54's 60500-65799 (seed audit: SEED_BLOCKS);
  - grad_telemetry=True and per-aux-minibatch pre-clip aux grad norm (report only; QA-14: clipped-gradient
    magnitude, not Adam's step).
Evaluation (primary) = the M51 primary path (m51_stage1_clears.cmd_episode, mode maskon, unchanged): deterministic,
  mask on, skills NONE, 16 dev seeds 42152-42167, 20k cap, v3-m3 shadow + boss observer, .tsr kept for wins.
References = committed M51 E23 mask-on per-seed results (REF_CLEARS, REF_MEAN).
Criteria (brief M55 verbatim):
  SUPPORTED     total clears >= 35/48 AND clears >= reference on >= 2/3 candidates AND no candidate's mean alive
                < 0.95 x its reference AND Bombs 0 AND fatal outward-wall 0.
  FALSIFIED     total clears <= 29/48 AND mean alive <= reference on >= 2/3 candidates.
  otherwise INDETERMINATE; any incomplete candidate (failed / missing / budget-skipped primary job) -> INDETERMINATE.
Report only (never used to pick a checkpoint): E25 clears vs E22c's 42/48 (DAgger vs PPO on equal inputs and labels,
  NOT matched in budget); clear-as-cap progress (20,000 if won else alive frames; QA-15); learning-curve snapshots
  after continued phases 4 and 8 on 42152-42155 (20k cap, same path); gate v2 with the v3-m3 and E2 shadows
  (from m51._block); mask-off outward rate (M26 path, 42152-42159, 10k cap as E23's committed mask-off);
  QA-14 Adam-preconditioned aux step at start and final (M52(b) batch for E23 p, same batch for both);
  DATASET_CARD per continuation buffer with the QA-12 collapsed near-tie field and an oracle-fatal sample
  (M25_BESTOF_H120 via e13b_bestof_relabel lazy query, n = 100 uniform alive vulnerable states).
  Gate v3 U3 is NOT run in this task (written reason in the preregistration: wall time / lane lock).
Budget: hard stop 1,300,000 decisions per candidate (rebuild + training + all evaluations + card + QA-14 replay),
  4,200,000 total incl. checks; report-only blocks start only if actual spent + their worst case <= hard stop.

Modes: checks (before preregistration) / rebuild-buffer / train / eval / maskoff / card-label / qa14 (children) /
run / finalize / recompute.
"""
from __future__ import annotations

import argparse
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

import e8_dagger_finetune as e8  # noqa: E402
import e13_oracle_relabel as e13  # noqa: E402
import e17_ppo_aux_oracle as e17  # noqa: E402
import e21_budget_scaling as e21  # noqa: E402

PREREGISTRATION = 'T-20261128-175'
TASK_ID = 'M55'
EXPERIMENT = 'E25'
PARENTS = [48500, 48600, 48700]
EVAL_SEEDS = list(range(42152, 42168))
MASKOFF_SEEDS = list(range(42152, 42160))
LC_SEEDS = list(range(42152, 42156))
SEALED = set(range(43000, 43100))
FORBIDDEN = set(EVAL_SEEDS) | SEALED
E23_DIR = HERE / 'evidence' / 'e23_tskill3_aux_20261201'
M51_DIR = HERE / 'evidence' / 'm51_stage1_clears_20261201'
M52_QA14 = HERE / 'evidence' / 'm52_tskill3_ablation_20261201' / 'run' / 'qa14'
LR, ROLLOUT, PHASE = e17.LR, e17.ROLLOUT, e17.PHASE
N_PHASES = 12
PPO_DECISIONS = N_PHASES * PHASE      # 301,056
LC_STEPS = (4 * PHASE, 8 * PHASE)     # 100,352 / 200,704
SEED_BASE = {48500: 66500, 48600: 67600, 48700: 68700}
SEED_BLOCKS_OTHER = {'dev': (42152, 42167), 'sealed': (43000, 43099), 'ppo_47k': (47000, 47999),
                     'e8_e13r': (50500, 58799), 'm54': (60500, 65799)}
REF_CLEARS = {48500: 11, 48600: 8, 48700: 10}                          # M51 E23 mask-on (T-20261128-167)
REF_MEAN = {48500: 12176.9375, 48600: 12098.5, 48700: 11781.9375}
E22C_CLEARS_TOTAL = 42
SUPPORT_TOTAL, FALSIFY_TOTAL, ALIVE_FLOOR = 35, 29, 0.95
CAP, MASKOFF_CAP = 20_000, 10_000
HARD_STOP = 1_300_000
TOTAL_BUDGET = 4_200_000
CARD_N, CARD_SEED = 100, 1717
CARD_WORST_PER_STATE = 18 * 2 * (8 + 120)    # full best-of scan, both continuations, hold + H
MARGIN = 3.0
JOB_TIMEOUT_S = 2 * 3600

read_gz, read_jsonl = e17.read_gz, e17.read_jsonl


def cand(p):
    return f'e25_t3_{p}'


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs) if xs else None


def start_sha(p):
    for line in (E23_DIR / 'SHA256SUMS').read_text().splitlines():
        d, _, rel = line.partition('  ')
        if rel.strip() == f'e23_t3_{p}/model.pt':
            return d
    raise KeyError(p)


def start_path(p):
    return E23_DIR / f'e23_t3_{p}' / 'model.pt'


# ------------------------------------------------------------------ pure helpers (tested)
def seed_block(p):
    b = SEED_BASE[p]
    return (b, b + 999)


def seed_audit():
    """All training blocks pairwise disjoint and disjoint from every other block (fail closed)."""
    blocks = {f'e25_{p}': seed_block(p) for p in PARENTS} | SEED_BLOCKS_OTHER
    names = sorted(blocks)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            (l1, h1), (l2, h2) = blocks[a], blocks[b]
            if not (h1 < l2 or h2 < l1):
                raise ValueError(f'seed blocks {a} and {b} overlap')
    return {k: list(v) for k, v in blocks.items()}


def verdict(cands, complete):
    """cands: {parent: {'clears', 'mean_alive', 'bombs', 'fatal_outward'}} (primary, 16 seeds each)."""
    ev = {'evaluation_complete': complete, 'reference_clears': {str(p): REF_CLEARS[p] for p in PARENTS},
          'reference_mean_alive': {str(p): REF_MEAN[p] for p in PARENTS}}
    if not complete or set(cands) != set(PARENTS):
        return 'INDETERMINATE', ev
    tot = sum(c['clears'] for c in cands.values())
    ge = sum(cands[p]['clears'] >= REF_CLEARS[p] for p in PARENTS)
    ratio = {p: cands[p]['mean_alive'] / REF_MEAN[p] for p in PARENTS}
    le_mean = sum(cands[p]['mean_alive'] <= REF_MEAN[p] for p in PARENTS)
    bombs = sum(c['bombs'] for c in cands.values())
    fo = sum(c['fatal_outward'] for c in cands.values())
    ev.update({'total_clears': tot, 'clears': {str(p): cands[p]['clears'] for p in PARENTS},
               'candidates_clears_ge_reference': ge, 'mean_alive': {str(p): cands[p]['mean_alive'] for p in PARENTS},
               'mean_alive_ratio_vs_reference': {str(p): v for p, v in ratio.items()},
               'candidates_mean_alive_le_reference': le_mean, 'bombs': bombs, 'fatal_outward_wall': fo})
    if (tot >= SUPPORT_TOTAL and ge >= 2 and min(ratio.values()) >= ALIVE_FLOOR and bombs == 0 and fo == 0):
        return 'SUPPORTED', ev
    if tot <= FALSIFY_TOTAL and le_mean >= 2:
        return 'FALSIFIED', ev
    return 'INDETERMINATE', ev


def clear_as_cap(per_seed, cap=CAP):
    """QA-15 monotone progress score: cap if won, else alive frames."""
    return mean(cap if s['won'] else s['alive'] for s in per_seed)


def card_sample(alive_vul, n=CARD_N, seed=CARD_SEED):
    import random
    pool = [i for i, ok in enumerate(alive_vul) if ok]
    return sorted(random.Random(seed).sample(pool, min(n, len(pool))))


def worst(block):
    return {'eval': len(EVAL_SEEDS) * CAP, 'maskoff': len(MASKOFF_SEEDS) * MASKOFF_CAP,
            'lc': len(LC_STEPS) * len(LC_SEEDS) * CAP}[block]


# ------------------------------------------------------------------ labeller (children)
def v3m3_scores(env, obs):
    import risk_aware_teacher as rat
    import m36_teacher_geom as m36
    return [float(x) for x in rat.risk_aware_scores_geom(obs, m36.raw_enemy_bullets(env, obs), MARGIN)]


def _install():
    import e23_tskill3_aux as e23
    e23.install_tskill3()
    return e23


# ------------------------------------------------------------------ child: buffer rebuild by replay
def cmd_rebuild_buffer(a):
    import hashlib
    import numpy as np
    import torch
    _install()
    from native_rl import torch_ppo
    from native_rl.ppo_v2 import movement_action_mask
    import oracle_lookahead as ol
    torch.set_num_threads(1)
    p = a.parent
    sd = E23_DIR / f'e23_t3_{p}'
    log = read_gz(sd / 'steps.jsonl.gz')
    if a.limit:
        log = log[:a.limit]
    eps = e21.episodes_in_order(log)
    if FORBIDDEN & set(eps):
        sys.exit('forbidden seed in the starting run')
    bl = np.load(sd / 'buffer_labels.npz')
    if not np.array_equal(bl['final'], bl['teacher']) or not np.array_equal(bl['g'], np.arange(len(bl['g']))):
        sys.exit('starting buffer is not a plain v3-m3-labelled prefix')
    if [r['teacher'] for r in log[:len(bl['teacher'])]] != bl['teacher'][:len(log)].tolist():
        sys.exit('starting buffer labels differ from the step log')
    X = np.zeros((len(log), 612), np.float32)
    M = np.zeros((len(log), 18), bool)
    Y = np.zeros(len(log), np.int64)
    g = 0
    t0 = time.time()
    with torch_ppo.TaiseiEnv(e17._cfg(a)) as env:
        for ep, rows in eps.items():
            obs, _ = env.reset(seed=ep)
            for r in rows:
                X[g] = torch_ppo.skill_features(obs)
                M[g] = movement_action_mask(obs)
                Y[g] = ol.first_argmax(v3m3_scores(env, obs))
                if Y[g] != r['teacher']:
                    sys.exit(f'v3-m3 label mismatch at ep {ep} k {r["k"]}')
                obs, _, _, _, info = env.step((int(r['move']), int(r['skill'])))
                if int(info['digest']) != int(r['digest_after']):
                    sys.exit(f'replay digest mismatch at ep {ep} k {r["k"]}')
                g += 1
    np.save(a.out + '.X.npy', X)
    np.save(a.out + '.M.npy', M)
    np.save(a.out + '.Y.npy', Y)
    summ = {'parent': p, 'source': str(sd.relative_to(ROOT)), 'decisions_replayed': g, 'episodes': len(eps),
            'source_labelled_upto': int(len(bl['g'])), 'digest_mismatches': 0, 'v3m3_label_mismatches': 0,
            'features_dim': 612, 'features_sha256': hashlib.sha256(X.tobytes()).hexdigest(),
            'masks_sha256': hashlib.sha256(M.tobytes()).hexdigest(),
            'labels_sha256': hashlib.sha256(Y.tobytes()).hexdigest(), 'limit': a.limit,
            'wall_s': round(time.time() - t0, 1)}
    pathlib.Path(a.out + '.summary.json').write_text(json.dumps(summ, indent=1, sort_keys=True) + '\n')
    print(json.dumps(summ))


# ------------------------------------------------------------------ child: continued training
def cmd_train(a):
    import numpy as np
    import torch
    _install()
    from native_rl import torch_ppo
    from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask, categorical_kl
    import oracle_lookahead as ol
    import e22b_v3m3_aux as e22b
    from risk_aware_teacher import risk_aware_scores
    torch.set_num_threads(1)
    p = a.parent
    cdir = pathlib.Path(a.out_dir)
    cdir.mkdir(parents=True, exist_ok=False)
    src = start_path(p)
    if e8.sha256(src) != start_sha(p):
        sys.exit('starting checkpoint sha256 mismatch')
    smoke = a.smoke_steps is not None
    total = PPO_DECISIONS if not smoke else a.smoke_steps
    phase = PHASE if not smoke else a.smoke_phase
    n_phases = N_PHASES if not smoke else max(2, total // phase)
    bsum = json.loads(pathlib.Path(a.buffer + '.summary.json').read_text())
    if bsum['parent'] != p or bsum['digest_mismatches'] or bsum['v3m3_label_mismatches'] or bsum['limit']:
        sys.exit('buffer rebuild summary does not match / failed / partial')
    X0, M0, Y0 = (np.load(a.buffer + s) for s in ('.X.npy', '.M.npy', '.Y.npy'))
    n_src = len(Y0)
    block = seed_block(p) if not smoke else (47900, 47999)
    base = block[0] if not smoke else 47900
    seed_audit()
    log, feats, e2lab, gaps = [], [], [], []

    class SpyEnv(torch_ppo.TaiseiEnv):
        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            self._ep = kw.get('seed', args[0] if args else None)
            if self._ep in FORBIDDEN or not block[0] <= self._ep <= block[1]:
                raise RuntimeError(f'game seed {self._ep} outside the training block')
            self._k, self._obs = 0, obs
            return obs, info

        def step(self, action):
            o = self._obs
            v3 = v3m3_scores(self, o)          # pre-step snapshot env.prev belongs to o
            e2 = ol.first_argmax(risk_aware_scores(o))
            mask = movement_action_mask(o)
            f = torch_ppo.skill_features(o)
            out = super().step(action)
            o2, info = out[0], out[4]
            log.append({'ep': self._ep, 'k': self._k, 'move': int(action[0]), 'skill': int(action[1]),
                        'alive': bool(o['skill_state'][0]), 'invulnerable': bool(o['player'][7]),
                        'pre_deaths': int(o['deaths']), 'post_alive': bool(o2['skill_state'][0]),
                        'post_deaths': int(o2['deaths']), 'digest_after': int(info['digest']),
                        'teacher': ol.first_argmax(v3), 'mask': mask})
            e2lab.append(e2)
            srt = sorted(v3, reverse=True)
            gaps.append((srt[0] - srt[1], e22b.collapsed_gap(v3)))
            feats.append(f)
            self._k += 1
            self._obs = o2
            return out

    torch_ppo.TaiseiEnv = SpyEnv
    buf = e17.AuxBuffer()
    buf.add(range(n_src), X0, M0, Y0)
    del X0, M0
    rng = np.random.default_rng(p)
    bnd = e17.Boundaries(phase=phase, n_phases=n_phases)
    start_model, start_obj = torch_ppo.load_policy(str(src), 'cpu')
    for q in start_model.parameters():
        q.requires_grad_(False)
    state = {'labelled_upto': 0, 'boundary': 0, 'records': []}
    counter = {'updates': 0}
    aux_norms = []
    snaps = {}

    def label_boundary(name):
        lo, hi = state['labelled_upto'], len(log)
        if any(r['skill'] for r in log[lo:hi]):
            raise RuntimeError('a skill was used although skills are forced NONE')
        buf.add(range(n_src + lo, n_src + hi), feats[lo:hi], [r['mask'] for r in log[lo:hi]],
                [r['teacher'] for r in log[lo:hi]])
        for i in range(lo, hi):
            feats[i] = None
        state['labelled_upto'] = hi
        rec = {'boundary': state['boundary'], 'name': name, 'steps': hi, 'new_v3m3_labels': hi - lo,
               'buffer': len(buf), 'buffer_oldest_g': int(buf.G[0])}
        state['records'].append(rec)
        state['boundary'] += 1
        print(json.dumps(rec), flush=True)
        return rec

    def after_update(info):
        counter['updates'] = info['updates']
        out = {}
        b = info['batch']
        with torch.no_grad():
            x = torch.as_tensor(np.stack(b['states']), dtype=torch.float32)
            m = b['movement_masks']
            lc = apply_movement_mask(info['model'](x)[0], m)
            lp = apply_movement_mask(start_model(x)[0], m)
            out['kl_to_parent_on_rollout'] = float(categorical_kl(lc, lp).mean())
        if len(log) != info['steps']:
            raise RuntimeError('step log / decision count mismatch')
        name = bnd.check(info)
        if name is not None:
            out['label_boundary'] = label_boundary(name)
        if not smoke and info['steps'] in LC_STEPS:
            q = cdir / f'lc_{info["steps"]}.pt'
            torch.save({k: v for k, v in start_obj.items() if k not in ('optimizer', 'model')}
                       | {'model': info['model'].state_dict(), 'steps': info['steps'], 'updates': info['updates'],
                          'snapshot_of': TASK_ID}, q)
            snaps[str(info['steps'])] = q.name
            out['learning_curve_snapshot'] = q.name
        out['buffer'] = len(buf)
        return out

    t0 = time.time()
    kw = dict(outfile=str(cdir / 'model.pt'), total_steps=total, rollout_steps=ROLLOUT, learning_rate=LR,
              seed=p, gamma=e17.GAMMA, log_path=str(cdir / 'train.jsonl'), policy_type='skill',
              skill_action_mask=True, entropy_coef=e17.ENTROPY, movement_mask=True, init=str(src),
              init_optimizer=True, critic_warmup=0, force_skill_none=True, game_seed_base=base,
              game_seed_block=None if smoke else block, critic_warmup_extend=None, legacy_stale_mask_obs=False, mask_telemetry=True,
              grad_telemetry=True, aux_loss_fn=e21.aux_with_norms(e17.aux_loss_factory(buf, rng), aux_norms, counter),
              after_update=after_update)
    torch_ppo.train(e17._cfg(a), **kw)
    e13.write_gz(cdir / 'steps.jsonl.gz', [{k: v for k, v in r.items() if k != 'mask'} | {'e2': e2lab[i]}
                                           for i, r in enumerate(log)])
    n = state['labelled_upto']
    sel = buf.G >= n_src
    np.savez_compressed(cdir / 'buffer_labels.npz', g=buf.G[sel] - n_src, final=buf.Y[sel],
                        teacher=np.array([log[int(g) - n_src]['teacher'] for g in buf.G[sel]], dtype=np.int64),
                        e2=np.array([e2lab[int(g) - n_src] for g in buf.G[sel]], dtype=np.int64),
                        episode=np.array([log[int(g) - n_src]['ep'] for g in buf.G[sel]]),
                        step=np.array([log[int(g) - n_src]['k'] for g in buf.G[sel]]),
                        source_g_kept=buf.G[~sel])
    e13.write_gz(cdir / 'aux_grad_norms.jsonl.gz', aux_norms)
    np.savez_compressed(cdir / 'v3m3_gaps.npz', top2=np.asarray([x[0] for x in gaps], np.float32),
                        collapsed_17=np.asarray([x[1] for x in gaps], np.float32))
    cfg_rec = {k: v for k, v in kw.items() if k not in ('aux_loss_fn', 'after_update')}
    import e23_tskill3_aux as e23
    (cdir / 'arm_config.json').write_text(json.dumps(
        {'experiment': EXPERIMENT, 'task': TASK_ID, 'arm': 'T3-V3M3-AUX continued (PG terms on)',
         'source': str(src.relative_to(ROOT)), 'source_sha256': start_sha(p), 'source_ledger': 'T-20261128-160',
         'labeller': 'v3-m3: first argmax of risk_aware_scores_geom(obs, m36.raw_enemy_bullets(env, obs), margin=3)',
         'observation': 'tskill3_v1 (612)', 'buffer_rebuild': bsum, 'train_call': cfg_rec, 'smoke': smoke,
         'tskill3_feature_calls': e23._T3.calls, 'tskill3_cache_misses': e23._T3.misses},
        indent=1, sort_keys=True, default=list) + '\n')
    (cdir / 'boundaries.json').write_text(json.dumps(
        {'records': state['records'], 'labelled_upto': n, 'decisions_logged': len(log), 'source_buffer_states': n_src,
         'learning_curve_snapshots': snaps, 'wall_s': round(time.time() - t0, 1)}, indent=1) + '\n')


# ------------------------------------------------------------------ child: evaluation = M51 primary path
def cmd_eval(a):
    import m51_stage1_clears as m51
    if a.seed not in EVAL_SEEDS:
        sys.exit('development evaluation seeds 42152-42167 only')
    ck = pathlib.Path(a.checkpoint).resolve()
    name = 'e25_eval'
    m51.MODELS = dict(m51.MODELS)
    m51.MODELS[name] = (ck.parent, ck.parent.name, 'E23', a.parent)
    m51.model_path = lambda n: ck
    m51.committed_sha = lambda n: a.sha256
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, model=name, mode='maskon',
                            eval_seed=a.seed, out_prefix=a.out_prefix, work_dir=a.work_dir, stop_after=None,
                            compact_trace=True)
    return m51.cmd_episode(ns)


def cmd_maskoff(a):
    import e19_aux_only as e19
    _install()
    if e8.sha256(a.checkpoint) != a.sha256:
        sys.exit('checkpoint sha256 mismatch')
    return e19.cmd_eval_maskoff(a)


def cmd_card_label(a):
    import e13b_bestof_relabel as e13b
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, seed=a.seed, replay=a.replay,
                            targets=a.targets, out=a.out, full_scores=False)
    return e13b.cmd_label(ns)


def qa14_batch(p, a):
    """M52(b)'s batch for E23 p: (X, M, Y, meta) recreated by replay (digest checked)."""
    import numpy as np
    import m52_tskill3_ablation as m52
    import oracle_lookahead as ol
    from native_rl import torch_ppo
    from native_rl.ppo_v2 import movement_action_mask
    d = E23_DIR / f'e23_t3_{p}'
    bl = np.load(d / 'buffer_labels.npz')
    eps_all = sorted(set(bl['episode'].tolist()))
    ep, chosen = m52.b_select(eps_all, lambda e: sorted(bl['step'][bl['episode'] == e].tolist()), p)
    lab = {int(s): int(f) for e, s, f in zip(bl['episode'], bl['step'], bl['final']) if int(e) == ep}
    log = [r for r in ol.read_gz(d / 'steps.jsonl.gz') if r['ep'] == ep]
    want, last = set(chosen), max(chosen)
    X, M, Y = [], [], []
    with torch_ppo.TaiseiEnv(e17._cfg(a)) as env:
        obs, _ = env.reset(seed=ep)
        for r in log[:last + 1]:
            if r['k'] in want:
                X.append(torch_ppo.skill_features(obs))
                M.append(movement_action_mask(obs))
                Y.append(lab[r['k']])
            obs, _, _, _, info = env.step((int(r['move']), int(r['skill'])))
            if int(info['digest']) != int(r['digest_after']):
                sys.exit(f'replay digest mismatch at ep {ep} k {r["k"]}')
    return X, M, Y, {'episode': ep, 'batch': len(Y), 'replayed_decisions': last + 1}


def cmd_qa14(a):
    import torch
    import m30_qa14_posthoc as m30
    _install()
    torch.set_num_threads(1)
    p = a.parent
    X, M, Y, meta = qa14_batch(p, a)
    res = {'label': 'Adam-preconditioned aux step (QA-14), report only; M52(b) method and batch', 'parent': p, **meta}
    for which, path in (('start', start_path(p)), ('final', pathlib.Path(a.final))):
        r = m30.adam_step(path, X, M, Y)
        res[which] = dict(r, model_sha256=e8.sha256(path))
    committed = json.loads((M52_QA14 / f'E23_{p}.json').read_text())
    res['start_equals_m52_committed'] = (
        abs(res['start']['adam_preconditioned_aux_step_qa14'] - committed['adam_preconditioned_aux_step_qa14']) < 1e-9
        and committed['episode'] == meta['episode'])
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')


# ------------------------------------------------------------------ orchestration helpers
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def _env(shim=None):
    e = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    if shim:
        pre = os.environ.get('LD_PRELOAD', '')
        e.update(TAISEI_LOG_ASYNC='0', LD_PRELOAD=shim + (':' + pre if pre else ''))
    return e


def _me():
    return [sys.executable, str(pathlib.Path(__file__).resolve())]


def eval_cmd(a, ck, sha, p, seed, prefix):
    return _me() + ['eval', *_lib(a), '--checkpoint', str(ck), '--sha256', sha, '--parent', str(p), '--seed',
                    str(seed), '--out-prefix', str(prefix), '--work-dir', str(a.work_dir)]


def rebuild_cmd(a, p, limit=None):
    c = _me() + ['rebuild-buffer', *_lib(a), '--parent', str(p), '--out', str(pathlib.Path(a.work_dir) / cand(p))]
    return c + (['--limit', str(limit)] if limit else [])


# ------------------------------------------------------------------ checks (before the preregistration)
def cmd_checks(a):
    """(1) each start model through this module's eval child on 42152 (20k cap) = committed M51 mask-on trace,
    observer rows and report, row for row; (2) full buffer rebuild of each E23 run (digests + v3-m3 labels, fail
    closed; the rebuilt buffers are reused by `run`); (3) a 2,048-decision training smoke (seeds 47900+) proves the
    612-input model + Adam restore and the game-seed block path (engineering only)."""
    import concurrent.futures as cf
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.work_dir).mkdir(parents=True, exist_ok=True)
    jobs = []
    for p in PARENTS:
        jobs.append((f'eval_{p}', eval_cmd(a, start_path(p), start_sha(p), p, 42152, out / f'start_{p}_42152'), None))
    for p in PARENTS:
        jobs.append((f'rebuild_{p}', rebuild_cmd(a, p), None))
    res = {'task': TASK_ID, 'jobs': {}}

    def run1(j):
        name, cmd, env = j
        t0 = time.time()
        with open(out / f'{name}.log', 'w') as lf:
            rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, env=_env(env))
        return name, rc, round(time.time() - t0, 1)
    with cf.ThreadPoolExecutor(max(1, a.nproc)) as ex:
        for name, rc, w in ex.map(run1, jobs):
            res['jobs'][name] = {'rc': rc, 'wall_s': w}
    # smoke (needs the rebuilt 48500 buffer)
    sm = pathlib.Path(a.work_dir) / 'smoke_48500'
    if not sm.exists() and res['jobs']['rebuild_48500']['rc'] == 0:
        name, rc, w = run1(('smoke_train', _me() + ['train', *_lib(a), '--parent', '48500', '--out-dir', str(sm),
                                                    '--buffer', str(pathlib.Path(a.work_dir) / cand(48500)),
                                                    '--smoke-steps', '2048', '--smoke-phase', '1024'], None))
        res['jobs'][name] = {'rc': rc, 'wall_s': w}
    return checks_summary(out, pathlib.Path(a.work_dir), res)


def checks_summary(out, work, res):
    items = {}
    dec = 0
    for p in PARENTS:
        pre = out / f'start_{p}_42152'
        cd = M51_DIR / 'maskon' / f'e23_{p}'
        it = {'rc': res['jobs'].get(f'eval_{p}', {}).get('rc')}
        try:
            for kind in ('trace', 'obs'):
                new, old = read_gz(f'{pre}.{kind}.jsonl.gz'), read_gz(cd / f'eval_42152.{kind}.jsonl.gz')
                same = sum(json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True) for x, y in zip(new, old))
                it[kind] = {'rows_new': len(new), 'rows_committed': len(old), 'rows_identical': same}
            rn, ro = read_gz(f'{pre}.report.jsonl.gz')[0], read_gz(cd / 'eval_42152.report.jsonl.gz')[0]
            it['report_identical'] = json.dumps(rn, sort_keys=True) == json.dumps(ro, sort_keys=True)
            it['alive_frames'], it['won'] = rn['alive_frames'], rn['won']
            dec += rn['frames']
            it['pass'] = bool(it['rc'] == 0 and it['report_identical'] and all(
                it[k]['rows_new'] == it[k]['rows_committed'] == it[k]['rows_identical'] for k in ('trace', 'obs')))
        except FileNotFoundError as exc:
            it['pass'], it['error'] = False, str(exc)
        items[f'eval_start_{p}_42152'] = it
        sp = work / f'{cand(p)}.summary.json'
        rb = json.loads(sp.read_text()) if sp.exists() else None
        items[f'rebuild_{p}'] = {'rc': res['jobs'].get(f'rebuild_{p}', {}).get('rc'), 'summary': rb,
                                 'pass': bool(rb and not rb['digest_mismatches'] and not rb['v3m3_label_mismatches']
                                              and not rb['limit'])}
        if rb:
            dec += rb['decisions_replayed']
    sm = work / 'smoke_48500'
    if (sm / 'boundaries.json').exists():
        b = json.loads((sm / 'boundaries.json').read_text())
        ac = json.loads((sm / 'arm_config.json').read_text())
        tr = read_jsonl(sm / 'train.jsonl')
        eps = sorted({r['ep'] for r in read_gz(sm / 'steps.jsonl.gz')})
        items['smoke_train'] = {'rc': res['jobs'].get('smoke_train', {}).get('rc'), 'decisions': b['decisions_logged'],
                                'updates': len(tr), 'boundaries': [r['name'] for r in b['records']],
                                'game_seeds': eps, 'tskill3_cache_misses': ac['tskill3_cache_misses'],
                                'adam_restored': ac['train_call']['init_optimizer'],
                                'pass': bool(b['decisions_logged'] == 2048 and ac['tskill3_cache_misses'] == 0
                                             and all(47900 <= e <= 47999 for e in eps))}
        dec += b['decisions_logged']
    else:
        items['smoke_train'] = {'pass': False, 'missing': True}
    s = {'task': TASK_ID, 'items': items, 'decisions': dec, 'jobs': res.get('jobs'), 'seed_audit': seed_audit(),
         'all_pass': all(v['pass'] for v in items.values())}
    (out / 'checks.json').write_text(json.dumps(s, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'all_pass': s['all_pass'], 'decisions': dec}))
    return 0 if s['all_pass'] else 1


# ------------------------------------------------------------------ run
class Budget:
    def __init__(self, meta, path):
        import threading
        self.meta, self.path, self.lock = meta, path, threading.Lock()

    def charge(self, c, n, job):
        with self.lock:
            self.meta['charged'][c] = self.meta['charged'].get(c, 0) + int(n)
            self.meta['jobs'].append(job)
            self.path.write_text(json.dumps(self.meta, indent=1, sort_keys=True) + '\n')

    def spent(self, c):
        with self.lock:
            return self.meta['charged'].get(c, 0)

    def skip(self, job):
        with self.lock:
            self.meta['skipped'].append(job)
            self.path.write_text(json.dumps(self.meta, indent=1, sort_keys=True) + '\n')


def _run(cmd, logf, env=None):
    t0 = time.time()
    with open(logf, 'w') as lf:
        try:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env or _env(),
                                timeout=JOB_TIMEOUT_S).returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    return rc, round(time.time() - t0, 1)


def _frames(prefix):
    rp = pathlib.Path(f'{prefix}.report.jsonl.gz')
    return read_gz(rp)[0]['frames'] if rp.exists() else None


def cmd_run(a):
    import concurrent.futures as cf
    import threading
    out, work = pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    ch = json.loads((out / 'checks' / 'checks.json').read_text())
    if not ch['all_pass']:
        sys.exit('checks did not pass')
    (out / 'logs').mkdir(parents=True, exist_ok=True)
    mp = out / 'run_meta.json'
    resume = bool(getattr(a, 'resume', False))
    if resume:
        # Infrastructure interruption (container restart): keep every completed job and its charge; charge each
        # evaluation seed without a report inside an already-started block at its worst case (conservative: the
        # job may have been running when the process died); delete that seed's partial files; re-run what is missing.
        meta = json.loads(mp.read_text())
        inter = {'resumed_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'charged_worst_case': [],
                 'provenance_at_resume': e13.provenance(a)}
        for p in PARENTS:
            c = cand(p)
            blocks = [(out / c, EVAL_SEEDS, CAP), (out / c / 'maskoff', MASKOFF_SEEDS, MASKOFF_CAP)] + \
                     [(out / c / 'lc' / str(st), LC_SEEDS, CAP) for st in LC_STEPS]
            for bd, seeds, cap in blocks:
                if not bd.exists():
                    continue
                for sd in seeds:
                    if not (bd / f'eval_{sd}.report.jsonl.gz').exists():
                        for f in bd.glob(f'eval_{sd}.*'):
                            f.unlink()
                        meta['charged'][c] = meta['charged'].get(c, 0) + cap
                        inter['charged_worst_case'].append({'candidate': c, 'block': str(bd.relative_to(out)),
                                                            'seed': sd, 'decisions': cap})
        old = [x for x in meta['skipped'] if str(x.get('job', '')).startswith('card_')]
        meta['skipped'] = [x for x in meta['skipped'] if x not in old]
        inter['card_skips_superseded_by_this_pass'] = old
        meta.setdefault('interruptions', []).append(inter)
        mp.write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
        bud = Budget(meta, mp)
    else:
        prov = e13.provenance(a)
        prov['preregistration'] = PREREGISTRATION
        meta = {'provenance': prov, 'charged': {}, 'jobs': [], 'skipped': [],
                'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        bud = Budget(meta, mp)
    for p in ([] if resume else PARENTS):   # the rebuild ran in the checks (same work dir); charge it to its candidate
        rb = json.loads((work / f'{cand(p)}.summary.json').read_text())
        bud.charge(cand(p), rb['decisions_replayed'], {'job': f'rebuild_{cand(p)}', 'candidate': cand(p), 'rc': 0,
                                                       'decisions': rb['decisions_replayed'], 'in_checks': True})
    slots = threading.Semaphore(max(1, a.nproc))
    pool = cf.ThreadPoolExecutor(32)

    def job(c, name, cmd, prefix=None, worst_dec=0, env=None, used_fn=None, logdir=None):
        """Run one child under a slot; charge actual decisions (or the worst case on failure)."""
        with slots:
            rc, w = _run(cmd, str((logdir or out / 'logs') / f'{name}.log'), env)
        used = used_fn() if (rc == 0 and used_fn) else (worst_dec if rc != 0 else 0)
        bud.charge(c, used, {'job': name, 'candidate': c, 'rc': rc, 'wall_s': w, 'decisions': used})
        return rc

    def evals(c, p, ck, sha, seeds, d, block, cap, tag=''):
        d.mkdir(parents=True, exist_ok=True)
        seeds = [s for s in seeds if not (d / f'eval_{s}.report.jsonl.gz').exists()]   # resume: done seeds kept
        if not seeds:
            return True
        need = len(seeds) * cap
        if bud.spent(c) + need > HARD_STOP:
            bud.skip({'job': f'{block}_{c}', 'candidate': c, 'skipped': 'hard_stop', 'spent': bud.spent(c)})
            return False
        fs = []
        for s in seeds:
            pre = d / f'eval_{s}'
            if block == 'maskoff':
                cmd = _me() + ['maskoff', *_lib(a), '--checkpoint', str(ck), '--sha256', sha, '--seed', str(s),
                               '--trace-out', f'{pre}.trace.jsonl.gz', '--report-out', f'{pre}.report.jsonl.gz']
            else:
                cmd = eval_cmd(a, ck, sha, p, s, pre)
            fs.append(pool.submit(job, c, f'{block}{tag}_{c}_{s}', cmd, worst_dec=cap,
                                  used_fn=(lambda pre=pre: _frames(pre))))
        return all(f.result() == 0 for f in fs)

    def card(c, p):
        d = out / c
        log = read_gz(d / 'steps.jsonl.gz')
        n = json.loads((d / 'boundaries.json').read_text())['labelled_upto']
        sample = card_sample([r['alive'] and not r['invulnerable'] for r in log[:n]])
        cd = d / 'card_sample'
        cd.mkdir(exist_ok=True)
        (cd / 'sample.json').write_text(json.dumps(sample) + '\n')
        by = {}
        for g in sample:
            by.setdefault(log[g]['ep'], []).append(log[g]['k'])
        fs = []
        admitted = bud.spent(c)
        for ep, ks in sorted(by.items()):
            rows = [r for r in log if r['ep'] == ep]
            upto = max(ks) + 1
            w = upto + len(ks) * CARD_WORST_PER_STATE
            if (cd / f'{ep}.labels.jsonl.gz').exists():      # resume: already labelled (and charged)
                continue
            if resume:   # second pass: sequential, gated on actual spent + this job's worst case (prereg rule)
                if bud.spent(c) + w > HARD_STOP:
                    bud.skip({'job': f'card_{c}_{ep}', 'candidate': c, 'skipped': 'hard_stop'})
                    continue
            else:
                admitted += w
                if admitted > HARD_STOP:
                    bud.skip({'job': f'card_{c}_{ep}', 'candidate': c, 'skipped': 'hard_stop'})
                    continue
            rp, tf, lp = cd / f'{ep}.replay.jsonl.gz', cd / f'{ep}.targets.json', cd / f'{ep}.labels.jsonl.gz'
            e13.write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after'], 'teacher': r['e2']}
                              for r in rows[:upto]])
            tf.write_text(json.dumps({str(k): {'query': sorted({rows[k]['teacher'], rows[k]['e2']})} for k in ks}))
            cmd = _me() + ['card-label', *_lib(a), '--seed', str(ep), '--replay', str(rp), '--targets', str(tf),
                           '--out', str(lp)]
            fs.append(pool.submit(job, c, f'card_{c}_{ep}', cmd, worst_dec=w, env=_env(a.nothreads_shim),
                                  used_fn=(lambda lp=lp, upto=upto: upto + sum(r['frames'] for r in read_gz(lp)))))
            if resume:
                fs[-1].result()
        for f in fs:
            f.result()

    def lane(p):
        c = cand(p)
        d = out / c
        if not (resume and (d / 'boundaries.json').exists() and (d / 'model.pt').exists()):
            rc = job(c, f'train_{c}', _me() + ['train', *_lib(a), '--parent', str(p), '--out-dir', str(d),
                                              '--buffer', str(work / c)], worst_dec=PPO_DECISIONS,
                     used_fn=lambda: json.loads((d / 'boundaries.json').read_text())['decisions_logged'])
            if rc != 0:
                return
        ck, sha = d / 'model.pt', e8.sha256(d / 'model.pt')
        evals(c, p, ck, sha, EVAL_SEEDS, d, 'eval', CAP)                       # primary
        evals(c, p, ck, sha, MASKOFF_SEEDS, d / 'maskoff', 'maskoff', MASKOFF_CAP)
        for st in LC_STEPS:
            lck = d / f'lc_{st}.pt'
            evals(c, p, lck, e8.sha256(lck), LC_SEEDS, d / 'lc' / str(st), 'lc', CAP, tag=f'{st}')
        if not (d / 'qa14.json').exists():
            job(c, f'qa14_{c}', _me() + ['qa14', *_lib(a), '--parent', str(p), '--final', str(ck), '--out',
                                         str(d / 'qa14.json')], worst_dec=10_000,
                used_fn=lambda: json.loads((d / 'qa14.json').read_text())['replayed_decisions'])
        card(c, p)

    lanes = [threading.Thread(target=lane, args=(p,)) for p in PARENTS]
    for t in lanes:
        t.start()
    for t in lanes:
        t.join()
    pool.shutdown()
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    mp.write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    return finalize(out)


# ------------------------------------------------------------------ aggregation (pure)
def _card(d, c, p, log, n):
    import numpy as np
    bl = np.load(d / 'buffer_labels.npz')
    lab = [r['teacher'] for r in log[:n]]
    e2 = [r['e2'] for r in log[:n]]
    cd = d / 'card_sample'
    rows, dec, missing = [], 0, 0
    sample = json.loads((cd / 'sample.json').read_text()) if (cd / 'sample.json').exists() else []
    if sample and sample != card_sample([r['alive'] and not r['invulnerable'] for r in log[:n]]):
        raise RuntimeError('card sample does not reproduce')
    gidx = {(r['ep'], r['k']): g for g, r in enumerate(log[:n])}
    for ep in sorted({log[g]['ep'] for g in sample}):
        lp = cd / f'{ep}.labels.jsonl.gz'
        if not lp.exists():
            missing += 1
            continue
        dec += len(read_gz(cd / f'{ep}.replay.jsonl.gz'))
        for r in read_gz(lp):
            g = gidx[(ep, r['k'])]
            if r['teacher'] != e2[g]:
                raise RuntimeError('card E2 label != logged E2 label')
            rows.append({'v3m3': lab[g], 'e2': e2[g], 'q': r['query']})
            dec += r['frames']
    den = [r for r in rows if r['q']['nonempty']]

    def fatal(who):
        return sum(not r['q']['alive'][str(r[who])] for r in den)
    hist = [0] * 18
    for v in lab:
        hist[v] += 1
    nb = len(lab)
    eps = {}
    for g, r in enumerate(log[:n]):
        eps.setdefault(r['ep'], []).append(dict(r, g=g))
    win = sum(len(e13.relabel_targets(rs)) for rs in eps.values())
    gz = np.load(d / 'v3m3_gaps.npz')
    top2, col = gz['top2'][:n], gz['collapsed_17'][:n]
    card = {
        'name': f'{c}_continuation_aux_labels', 'task': TASK_ID, 'experiment': EXPERIMENT,
        'preregistration': PREREGISTRATION, 'files': ['buffer_labels.npz', 'steps.jsonl.gz'], 'features_saved': False,
        'features_note': 'TSKILL3 v1 features (612) are reproducible by replaying steps.jsonl.gz moves from each episode '
                         'seed (digests checked); not saved',
        'source_policy': f'{c}: continued E23 e23_t3_{p} (T-20261128-160), stochastic training rollouts, wall mask on',
        'source_checkpoint_sha256': start_sha(p),
        'labels': 'v3-m3: first argmax of risk_aware_scores_geom(obs, m36.raw_enemy_bullets(env, obs), margin=3) '
                  'everywhere (no relabelling); E2 label per state in steps.jsonl.gz / buffer_labels.npz (report only)',
        'scope': 'states labelled during this continuation only; the aux buffer also held the E23 run\'s states (their '
                 'card is in the E23 evidence dir)',
        'game_seeds': {'train': sorted(eps), 'dev_eval_used': [], 'sealed_used': []},
        'episodes': len(eps), 'states': nb, 'final_buffer_states_from_continuation': int(len(bl['g'])),
        'action_histogram': hist, 'stay_share': sum(hist[x] for x in (0, 9)) / nb,
        'e2_stay_share': sum(1 for v in e2 if v % 9 == 0) / nb,
        'v3m3_vs_e2_label_change_rate': sum(x != y for x, y in zip(lab, e2)) / nb,
        'share_within_120_decisions_before_a_hit_of_labelling_policy': win / nb,
        'near_tie_share_top2_margin_lt_1': float(np.mean(top2 < 1)),
        'v3m3_near_tie_gap_lt_1_collapsed_17': float(np.mean(col < 1)),
        'v3m3_near_tie_gap_lt_0.01_collapsed_17': float(np.mean(col < 0.01)),
        'near_tie_note': 'over all labelled continuation states (v3-m3 scores); QA-12: collapsed fields drop the '
                         'duplicate stay (action 9)',
        'oracle_fatal_label_rate_sample': {
            'oracle': 'M25_BESTOF_H120', 'sample_size': len(rows), 'nonempty_safe_set': len(den),
            'label_jobs_missing': missing,
            'v3m3_label_fatal': fatal('v3m3'), 'v3m3_label_fatal_rate': fatal('v3m3') / len(den) if den else None,
            'e2_label_fatal': fatal('e2'), 'e2_label_fatal_rate': fatal('e2') / len(den) if den else None,
            'sampling': f'uniform over pre-step-alive vulnerable continuation states, seed {CARD_SEED}; '
                        'e13b_bestof_relabel.py label (lazy query of the v3-m3 and E2 labels + non-empty best-of '
                        'safe-set scan, H = 120, K_HOLD = 8, continuations {E2 teacher, E13 ORACLE-48500 student})'},
        'known_defects': [
            'v3-m3 extrapolates bullets linearly; Stage 1 motion-export defects NEGLIGIBLE (M48).',
            'Best-of "safe" is a lower bound (M25).',
            'Non-alive (respawn) and invulnerable states are labelled and trained on (as E17-E23).',
            'The 200k FIFO cap drops the oldest states (E23 run first) from the final buffer.'],
    }
    return card, dec


def aggregate(out):
    import m51_stage1_clears as m51
    out = pathlib.Path(out)
    meta = json.loads((out / 'run_meta.json').read_text())
    m3ref, m3clr = m51.teacher_refs()
    m51r = json.loads((M51_DIR / 'result.json').read_text())
    res = {'schema': 'e25_t3_budget_scaling_v1', 'task': TASK_ID, 'experiment': EXPERIMENT,
           'preregistration': PREREGISTRATION,
           'spec': {'ppo_decisions': PPO_DECISIONS, 'phases': N_PHASES, 'phase': PHASE, 'eval_seeds': EVAL_SEEDS,
                    'cap': CAP, 'maskoff_seeds': MASKOFF_SEEDS, 'maskoff_cap': MASKOFF_CAP, 'lc_seeds': LC_SEEDS,
                    'lc_steps': list(LC_STEPS), 'hard_stop_per_candidate': HARD_STOP, 'seed_blocks': seed_audit()},
           'references_m51_e23_maskon': {str(p): {'clears': REF_CLEARS[p], 'mean_alive': REF_MEAN[p]} for p in PARENTS},
           'sealed_final_seeds_used': 0, 'candidates': {},
           'failed_jobs': [j for j in meta['jobs'] if j.get('rc') not in (0, None)], 'skipped_jobs': meta['skipped'],
           'infrastructure_interruptions': [{k: v for k, v in x.items() if k != 'provenance_at_resume'}
                                            for x in meta.get('interruptions', [])]}
    for p in PARENTS:
        ref = m51r['primary_maskon'][f'e23_{p}']
        if ref['clears'] != REF_CLEARS[p] or ref['mean_alive'] != REF_MEAN[p]:
            raise ValueError('committed M51 reference differs from the preregistered constants')
    complete = not res['failed_jobs'] and not [s for s in meta['skipped'] if str(s.get('job', '')).startswith('eval_')]
    vin = {}
    for p in PARENTS:
        c = cand(p)
        d = out / c
        ent = {'parent': p}
        ref = m51r['primary_maskon'][f'e23_{p}']
        refrows = {x['seed']: x for x in ref['per_seed']}
        if not (d / 'boundaries.json').exists() or not (d / 'model.pt').exists():
            complete = False
            res['candidates'][c] = dict(ent, status='incomplete')
            continue
        rows_t = read_jsonl(d / 'train.jsonl')
        bjs = json.loads((d / 'boundaries.json').read_text())
        log = read_gz(d / 'steps.jsonl.gz')
        ent['arm_config'] = json.loads((d / 'arm_config.json').read_text())
        ent['training'] = e17._train_summary(rows_t)      # 'kl_to_parent' = KL to the E23 start checkpoint
        ent['label_boundaries'] = bjs['records']
        ent['model_sha256'] = e8.sha256(d / 'model.pt')
        ent['qa9_telemetry_report_only'] = dict(e21.qa9_summary(rows_t, read_gz(d / 'aux_grad_norms.jsonl.gz')),
                                                note='clipped-gradient magnitude, not Adam\'s step (QA-14)')
        ent['training_seeds'] = sorted({r['ep'] for r in log})
        lo, hi = seed_block(p)
        if set(ent['training_seeds']) & FORBIDDEN or not all(lo <= s <= hi for s in ent['training_seeds']):
            raise ValueError('training seed outside the preregistered block')
        blk = m51._block(d, c, 'maskon', m3ref, m3clr)
        if blk is None:
            complete = False
        else:
            ent['primary'] = blk
            ent['clear_as_cap_report_only'] = clear_as_cap(blk['per_seed'])
            ent['mean_alive_non_cleared_report_only'] = mean(s['alive'] for s in blk['per_seed'] if not s['won'])
            vin[p] = {'clears': blk['clears'], 'mean_alive': blk['mean_alive'], 'bombs': blk['bombs_used'],
                      'fatal_outward': blk['fatal_outward_command_decisions']}
            ent['vs_reference_per_seed'] = [{'seed': s['seed'], 'cleared': s['cleared'],
                                             'ref_cleared': refrows[s['seed']]['cleared'], 'alive': s['alive'],
                                             'ref_alive': refrows[s['seed']]['alive']} for s in blk['per_seed']]
            ent['reference_clear_as_cap'] = clear_as_cap(ref['per_seed'])
        mo = d / 'maskoff'
        if mo.exists() and all((mo / f'eval_{s}.report.jsonl.gz').exists() for s in MASKOFF_SEEDS):
            import e19_aux_only as e19
            ent['maskoff_report_only'] = e19._maskoff_block(mo)
        lc = {}
        for st in LC_STEPS:
            ld = d / 'lc' / str(st)
            r2 = [read_gz(ld / f'eval_{s}.report.jsonl.gz')[0] for s in LC_SEEDS
                  if (ld / f'eval_{s}.report.jsonl.gz').exists()]
            lc[str(st)] = ({'per_seed_alive': [r['alive_frames'] for r in r2], 'clears': sum(bool(r['cleared']) for r in r2),
                            'mean_alive': mean(r['alive_frames'] for r in r2)} if len(r2) == len(LC_SEEDS) else None)
        lc['start_m51'] = {'per_seed_alive': [refrows[s]['alive'] for s in LC_SEEDS],
                           'clears': sum(bool(refrows[s]['cleared']) for s in LC_SEEDS)}
        if 'primary' in ent:
            ps = {s['seed']: s for s in ent['primary']['per_seed']}
            lc['final'] = {'per_seed_alive': [ps[s]['alive'] for s in LC_SEEDS],
                           'clears': sum(ps[s]['cleared'] for s in LC_SEEDS)}
        ent['learning_curve_report_only'] = lc
        q = d / 'qa14.json'
        ent['qa14_report_only'] = json.loads(q.read_text()) if q.exists() else None
        n = bjs['labelled_upto']
        card, card_dec = _card(d, c, p, log, n)
        (d / 'DATASET_CARD.json').write_text(json.dumps(card, indent=1, sort_keys=True) + '\n')
        ent['dataset_card'] = f'{c}/DATASET_CARD.json'
        ent['decisions_charged'] = meta['charged'].get(c)
        if (ent['decisions_charged'] or 0) > HARD_STOP:
            complete = False
        res['candidates'][c] = ent
    v, ev = verdict(vin, complete)
    if vin:
        ev['report_only'] = {'e25_total_clears_vs_e22c_42_of_48': {'e25': sum(x['clears'] for x in vin.values()),
                                                                     'e22c': E22C_CLEARS_TOTAL,
                                                                     'note': 'DAgger vs PPO on equal inputs and labels, '
                                                                             'NOT matched in budget'}}
    res['verdict'], res['verdict_evidence'] = {'H55': v}, ev
    res['decisions'] = {'per_candidate': meta['charged'], 'total': sum(meta['charged'].values())}
    res['limits_named_before_run'] = [
        'QA-15: mean alive is non-monotone once clears occur; it enters the criteria only as the brief wrote it '
        '(>= 0.95 x reference for SUPPORTED, <= reference for FALSIFIED); clear-as-cap is reported beside it.',
        'Gate v3 U3 not run (written reason in the preregistration).',
        'The continuation re-creates the aux minibatch RNG and the torch/numpy/python RNG from the parent id (E21).',
        'E25 vs E22c is not budget-matched.']
    return res


def finalize(out):
    out = pathlib.Path(out)
    res = aggregate(out)
    (out / 'result.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    e8.write_manifest(out)
    print(json.dumps({'verdict': res['verdict'], 'evidence': res['verdict_evidence'], 'decisions': res['decisions']},
                     indent=1))
    return 0


def recompute(a):
    out = pathlib.Path(a.evidence_dir)
    bad = [n for dg, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
           if e8.sha256(out / n) != dg]
    cards = {q: q.read_text() for q in out.glob('*/DATASET_CARD.json')}
    stored = json.loads((out / 'result.json').read_text())
    again = aggregate(out)
    same = json.dumps(again, sort_keys=True) == json.dumps(stored, sort_keys=True)
    same_cards = all(q.read_text() == t for q, t in cards.items())
    print(json.dumps({'manifest_mismatches': bad, 'result_reproduced': same, 'cards_reproduced': same_cards,
                      'verdict': again['verdict']}, indent=2))
    return 0 if (same and same_cards and not bad) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)

    def lib(s):
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
    s = sub.add_parser('checks'); lib(s)
    s.add_argument('--out-dir', required=True); s.add_argument('--work-dir', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 1)
    s = sub.add_parser('rebuild-buffer'); lib(s)
    s.add_argument('--parent', type=int, choices=PARENTS, required=True); s.add_argument('--out', required=True)
    s.add_argument('--limit', type=int)
    s = sub.add_parser('train'); lib(s)
    s.add_argument('--parent', type=int, choices=PARENTS, required=True)
    s.add_argument('--out-dir', required=True); s.add_argument('--buffer', required=True)
    s.add_argument('--smoke-steps', type=int); s.add_argument('--smoke-phase', type=int, default=1024)
    s = sub.add_parser('eval'); lib(s)
    for k in ('--checkpoint', '--sha256', '--out-prefix', '--work-dir'):
        s.add_argument(k, required=True)
    s.add_argument('--parent', type=int, choices=PARENTS, required=True); s.add_argument('--seed', type=int, required=True)
    s = sub.add_parser('maskoff'); lib(s)
    for k in ('--checkpoint', '--sha256', '--trace-out', '--report-out'):
        s.add_argument(k, required=True)
    s.add_argument('--seed', type=int, required=True)
    s = sub.add_parser('card-label'); lib(s)
    for k in ('--replay', '--targets', '--out'):
        s.add_argument(k, required=True)
    s.add_argument('--seed', type=int, required=True)
    s = sub.add_parser('qa14'); lib(s)
    s.add_argument('--parent', type=int, choices=PARENTS, required=True)
    s.add_argument('--final', required=True); s.add_argument('--out', required=True)
    s = sub.add_parser('run'); lib(s)
    s.add_argument('--out-dir', required=True); s.add_argument('--work-dir', required=True)
    s.add_argument('--nothreads-shim', required=True); s.add_argument('--nproc', type=int, default=os.cpu_count() or 1)
    s.add_argument('--resume', action='store_true', help='continue after an infrastructure interruption')
    for name in ('finalize', 'recompute'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = ap.parse_args(argv)
    if getattr(a, 'seed', None) is not None and a.mode != 'card-label' and a.seed in SEALED:
        sys.exit('sealed seed')
    return {'checks': cmd_checks, 'rebuild-buffer': cmd_rebuild_buffer, 'train': cmd_train, 'eval': cmd_eval,
            'maskoff': cmd_maskoff, 'card-label': cmd_card_label, 'qa14': cmd_qa14, 'run': cmd_run,
            'finalize': lambda x: finalize(x.evidence_dir), 'recompute': recompute}[a.mode](a) or 0


if __name__ == '__main__':
    sys.exit(main())
