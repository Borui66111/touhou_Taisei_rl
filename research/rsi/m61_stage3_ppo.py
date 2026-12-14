#!/usr/bin/env python3
"""M61 / E28: anchored PPO on Stage 3 from the Stage-3-capable DAgger students (claude/taisei-rsi-worker-brief-20261203.md
task M61; strategy claude/taisei-rsi-strategy-ppo-v2.md section 2 "Cold start" row (E21 / E25), section 5 Cycle 23).

Preregistration: ledger PREREGISTRATION below (committed and pushed before the native run).

H61: +301k anchored-PPO decisions (clipped surrogate + entropy + constant aux CE toward v3.1 labels), with rollouts
  alternating Stage 3 and Stage 1, improve Stage 3 Easy survival of the M54 E24 children beyond the DAgger plateau
  (parents 6,638.1 = 0.90 x v3.1) while keeping Stage 1.

Parents: evidence/m54_stage3_curriculum_20261201/e24_s3cur_of_{48500,48600,48700}/model.pt (612-input TSKILL3 v1,
  sha256 checked against that dir's SHA256SUMS, loaded through e23_tskill3_aux.install_tskill3 as M54 / M60 load them).
Design (one arm; the parents are the reference): the E25 continuation path (e25_t3_budget_scaling.cmd_train ->
  torch_ppo.train) with these settings, all from the brief:
  - TSKILL3 v1 (612 inputs), reward preset v2.1 (death -300, Bomb -100, shaping 250, stay -3.0), gamma 0.999, GAE 0.95,
    entropy 0.01, policy-loss coefficient 1.0, lr 1e-4, rollout 512, wall mask ON in rollout and update (W-1 fix),
    skills forced NONE, no KL anchor, grad_telemetry on;
  - FRESH Adam: the first process builds a new Adam (torch_ppo.train(init=parent, init_optimizer=False)); the parents'
    saved DAgger Adam state (lr 1e-3) is not restored. (The brief's parenthesis "init_optimizer=True" names the
    E25 flag, which RESTORES the saved state and fails closed on the lr mismatch; the brief and the supervisor's
    dispatch both say "fresh Adam lr 1e-4", which is what is run.) Every later process restores the Adam state the
    previous process saved (init_optimizer=True; lr 1e-4 checked), so Adam carries across stages;
  - critic warm-up: 25,088 decisions, value head only (policy frozen; torch_ppo critic_warmup path), Stage 3 rollouts;
    explained variance reported per update (before = first warm-up update, after = first PPO update);
  - PPO: 12 phases x 25,088 = 301,056 decisions, rollout stage S3, S1, S3, S1, ... (phase index 0..11, Stage 3 on even
    indices). Training caps 10k (Stage 3) and 20k (Stage 1). One process per phase (native Taisei is initialised once
    per process); the warm-up and phase 0 share the first process (both Stage 3; total 50,176 decisions). A phase
    boundary ends the running episode (the next phase starts a fresh episode, as M54 / M60 iterations do);
  - aux CE lambda 1, constant, aux minibatch 64 per PPO minibatch (e17.aux_loss_factory), toward v3.1 labels (first
    argmax of risk_aware_scores_geom(obs, raw, margin 3, velocity_mode='fd_nomove'), m54.v31_label, computed in the
    pre-step snapshot of every rollout state; on Stage 1 v3.1 = v3-m3 (M49), computed once with m58.v3m3 as M58 /
    M60 label Stage 1). Aux buffer 200k FIFO = the parent's M54
    aggregate (150,000 states, rebuilt by replaying aggregate_labels.npz episode_seed_and_step with the committed
    steps logs: per-step digests must match (fail closed); v3.1 labels recomputed and compared, > 0.1% mismatches
    -> stop, INDETERMINATE; the committed aggregate label is the buffer label), then every rollout state with its v3.1
    label: warm-up states at the end of the warm-up (e17.Boundaries rule), each phase's states at the end of the phase;
  - training seeds 76700+ (48500), 77800+ (48600), 78900+ (48700), block width 1,000, both stages drawing from the block
    in order (one counter per parent carried across processes; torch_ppo's game_seed_block path with the requested
    seed index offset by the episodes already used). Disjoint from dev 42152-42167, sealed 43000-43099, 47000-47999,
    50500-58799, 60500-69699, 70500-76599 (fail closed). Torch / numpy / python RNG of process j seeded 100 * p + j;
    aux minibatch RNG numpy default_rng([p, j]).
Primary evaluation (the M54 / M60 episode child, unchanged; one process per episode): Stage 3 Easy, 16 dev seeds
  42152-42167, 10k cap, wall mask on, deterministic argmax, skills NONE; episode value = alive frames (a 10k truncation
  counts 10,000); S8 = mean over 42152-42159 (the scoreboard set), S16 over all 16. Stage 1 Easy, 16 dev seeds, 20k cap
  (M51 / M54 path): clears C, deaths D.
Criteria (brief M61 verbatim; parents' S8 from M54 result.json: 7,564.75 / 6,910.625 / 5,438.875, arm 6,638.083):
  H61 SUPPORTED   all of: arm mean S8 >= 7,301.9 (= 1.10 x 6,638.1; S8 arm means are multiples of 1/24 and none lies in
                  [7,301.9, 7,301.91), so 7,301.9 and 7,301.91 decide identically); S8(child) > S8(parent) on >= 2/3
                  candidates; Stage 1 C >= parent - 2 on every candidate (>= 14 / 11 / 12); Bombs 0; fatal
                  outward-wall 0 (all primary episodes, both stages).
  H61 FALSIFIED   arm mean S8 <= 6,638.1.
  otherwise INDETERMINATE; any incomplete candidate (failed / missing / budget-skipped training or primary job) ->
  INDETERMINATE.
Report only: S16 and Stage 1 C / D vs M60 CONTROL and ORACLE ("not budget-matched": 301k PPO vs 100k DAgger); per seed
  child S vs parent and vs v3.1 (M49 per-seed, 42152-42159: "beyond teacher" count); learning curve: S on 42152-42155
  after phase index 5 (6 PPO phases); mechanism on the child's own Stage 3 eval states (42152-42159, pre-step alive and
  vulnerable): argmax agreement with the observer's v3.1 labels for parent and child, mean entropy, KL(child || parent);
  per-update PG-surrogate and aux-CE gradient norms (pre-clip, and x the update's mean clip factor), reward component
  shares, critic EV per update, KL(child || parent) on each rollout; mask-off Stage 1 outward rate (42152-42159, 10k);
  gate v2 (E2 shadow, idle_audit.analyze_v2) and stay / jitter vs the v3.1 label shadow; DATASET_CARD per candidate
  (rollout states + final aux buffer; QA-12 collapsed field; oracle-fatal sample n = 100 = 50 Stage 3 + 50 Stage 1
  pre-step-alive vulnerable rollout states, seed 6161, M25_BESTOF_H120 lazy query of the v3.1 label, the state's
  stage and training cap); F2 distinct first-hit decisions per candidate.
Budget: <= 1,600,000 decisions per candidate (training 326,144 + primary eval <= 480,480 + report-only); hard stop
  5,000,000 total including the checks. A job starts only if spent + its worst case stays within both hard stops.
  Every process <= 2 h. Whole native run <= 3.5 h of wall time: projected from the checks; report-only jobs do not
  start after REPORT_ONLY_DEADLINE_S of run wall time (cut order as briefed: cards, learning curve, mask-off).

Modes: checks (before the preregistration) / run / finalize / recompute; children: rebuild / phase / episode /
  maskoff / mech / card-label.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m58_oracle_relabel as m58  # noqa: E402  (sha256 / gz / run helpers, unchanged)
from m58_oracle_relabel import sha256, write_gz, read_gz, committed_sha, _lib, _env  # noqa: E402

PREREGISTRATION = 'T-20261128-191'
TASK_ID, EXPERIMENT = 'M61', 'E28'
PARENTS = [48500, 48600, 48700]
M54_DIR = HERE / 'evidence' / 'm54_stage3_curriculum_20261201'
M60_DIR = HERE / 'evidence' / 'm60_stage3_relabel_20261203'
M49_DIR = HERE / 'evidence' / 'm49_teacher_v31_20261201'
LR, GAMMA, GAE_LAMBDA, ENTROPY, ROLLOUT = 1e-4, 0.999, 0.95, 0.01, 512
PHASE = 49 * ROLLOUT                  # 25,088
WARMUP = PHASE                        # 25,088 critic-only decisions (Stage 3)
N_PHASES = 12
STAGE_OF_PHASE = [3, 1] * 6
PPO_DECISIONS = N_PHASES * PHASE      # 301,056
TRAIN_DECISIONS = WARMUP + PPO_DECISIONS   # 326,144
TRAIN_CAP = {3: 10_000, 1: 20_000}
M54_ITERS, M54_STEPS, M54_TRAIN_CAP = 6, 25_000, 10_000
M54_STAGE_OF_IT = [3, 1, 3, 1, 3, 1]
LAMBDA_AUX, AUX_BATCH, BUFFER_CAP = 1.0, 64, 200_000
BLOCK = {48500: 76700, 48600: 77800, 48700: 78900}
BLOCK_WIDTH = 1000
SMOKE_BLOCK = (47900, 47999)
FORBIDDEN_RANGES = [(42152, 42167), (43000, 43099), (47000, 47999), (50500, 58799), (60500, 69699), (70500, 76599)]
SEALED = set(range(43000, 43100))
S3_EVAL, S3_CAP = list(range(42152, 42168)), 10_000
S1_EVAL, S1_CAP = list(range(42152, 42168)), 20_000
S8_SEEDS = list(range(42152, 42160))
LC_PHASE, LC_SEEDS = 5, list(range(42152, 42156))
MASKOFF_SEEDS, MASKOFF_CAP = list(range(42152, 42160)), 10_000
MECH_SEEDS = S8_SEEDS
ARM_REF = Fraction('6638.1')          # brief: parents' arm mean S8 (6,638.083)
SUPPORT_S8 = Fraction('7301.9')       # brief: 1.10 x 6,638.1
PARENT_S1_CLEARS = {48500: 16, 48600: 13, 48700: 14}
LABEL_MISMATCH_MAX = 0.001
HARD_STOP_CAND, HARD_STOP_TOTAL = 1_600_000, 5_000_000
EP_SLACK = 15
EVAL_WORST = 16 * (S3_CAP + EP_SLACK) + 16 * (S1_CAP + EP_SLACK)   # 480,480
CARD_N3, CARD_N1, CARD_SEED = 50, 50, 6161
CARD_WORST_PER_STATE = 2 * 120        # 1 queried label x 2 continuations x H 120
MARGIN = 3.0
JOB_TIMEOUT_S = 2 * 3600
WALL_LIMIT_S = int(3.5 * 3600)
REPORT_ONLY_DEADLINE_S = int(3.0 * 3600)
CHECK_EVAL_SEED = 42152
SMOKE_STEPS, SMOKE_WARMUP = 2048, 1024
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def cand(p):
    return f'e28_s3ppo_of_{p}'


def parent_model(p):
    return M54_DIR / f'e24_s3cur_of_{p}' / 'model.pt'


def parent_sha(p):
    return committed_sha(M54_DIR, f'e24_s3cur_of_{p}/model.pt')


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs) if xs else None


# ------------------------------------------------------------------ pure helpers (tested)
def forbidden(seed):
    return any(lo <= seed <= hi for lo, hi in FORBIDDEN_RANGES)


def block_of(p):
    return (BLOCK[p], BLOCK[p] + BLOCK_WIDTH - 1)


def seed_audit():
    """Training blocks pairwise disjoint and disjoint from every forbidden range (fail closed)."""
    blocks = {f'm61_{p}': block_of(p) for p in PARENTS}
    for name, (lo, hi) in blocks.items():
        if any(not (hi < a or b < lo) for a, b in FORBIDDEN_RANGES):
            raise ValueError(f'{name} overlaps a forbidden range')
    names = sorted(blocks)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            (l1, h1), (l2, h2) = blocks[x], blocks[y]
            if not (h1 < l2 or h2 < l1):
                raise ValueError(f'{x} and {y} overlap')
    return {'training_blocks': {k: list(v) for k, v in blocks.items()}, 'forbidden': FORBIDDEN_RANGES}


def episode_seed(block, index):
    """Game seed of the index-th training episode of a parent (both stages, in order)."""
    lo, hi = block
    return lo + index % (hi - lo + 1)


def phase_stage(j):
    return STAGE_OF_PHASE[j]


def phase_total(j):
    return WARMUP + PHASE if j == 0 else PHASE


def buffer_plan(sizes, cap=BUFFER_CAP):
    """sizes: [n_part0, n_part1, ...] in insertion order -> [(part, start, stop)] kept by a FIFO of size cap."""
    keep, out = cap, []
    for i in range(len(sizes) - 1, -1, -1):
        if keep <= 0:
            break
        n = sizes[i]
        take = min(n, keep)
        out.append((i, n - take, n))
        keep -= take
    return out[::-1]


def episode_value(rec):
    """Stage 3 episode value: alive frames; a truncation at the 10k cap counts 10,000 (M60)."""
    return S3_CAP if rec.get('truncated') else rec['alive']


def s_score(per_seed, seeds):
    vals = {r['seed']: episode_value(r) for r in per_seed if 'alive' in r}
    if any(s not in vals for s in seeds):
        return None
    return Fraction(sum(vals[s] for s in seeds), len(seeds))


def verdict_h61(S8, parent_s8, C, guard, complete):
    """S8: {p: Fraction}; parent_s8: {p: Fraction}; C: {p: Stage 1 clears}; guard: {'bombs', 'fatal_outward'} over
    all primary episodes; complete: every candidate trained and evaluated in full."""
    ev = {'evaluation_complete': bool(complete), 'support_threshold': float(SUPPORT_S8),
          'falsify_threshold': float(ARM_REF), 'parent_S8': {str(p): float(parent_s8[p]) for p in PARENTS},
          'parent_stage1_clears': {str(p): PARENT_S1_CLEARS[p] for p in PARENTS}}
    if not complete or len(S8) != len(PARENTS) or len(C) != len(PARENTS):
        return 'INDETERMINATE', dict(ev, reason='incomplete candidate (infrastructure failure or budget stop)')
    arm = sum(S8.values(), Fraction(0)) / len(PARENTS)
    better = sum(S8[p] > parent_s8[p] for p in PARENTS)
    keep = all(C[p] >= PARENT_S1_CLEARS[p] - 2 for p in PARENTS)
    ev.update({'arm_mean_S8': float(arm), 'S8': {str(p): float(S8[p]) for p in PARENTS},
               'candidates_child_gt_parent': better, 'stage1_clears': {str(p): C[p] for p in PARENTS},
               'stage1_clears_ge_parent_minus_2_every_candidate': keep, 'guard': guard})
    if arm <= ARM_REF:
        return 'FALSIFIED', ev
    if arm >= SUPPORT_S8 and better >= 2 and keep and guard['bombs'] == 0 and guard['fatal_outward'] == 0:
        return 'SUPPORTED', ev
    return 'INDETERMINATE', ev


def card_sample(stages, alive_vul, n3=CARD_N3, n1=CARD_N1, seed=CARD_SEED):
    rng = random.Random(seed)
    p3 = [i for i, (s, ok) in enumerate(zip(stages, alive_vul)) if ok and s == 3]
    p1 = [i for i, (s, ok) in enumerate(zip(stages, alive_vul)) if ok and s == 1]
    return sorted(rng.sample(p3, min(n3, len(p3)))), sorted(rng.sample(p1, min(n1, len(p1))))


def jitter_rate(moves):
    """Share of consecutive decision pairs whose movement directions are opposite (idle_audit convention)."""
    import idle_audit
    pairs = list(zip(moves, moves[1:]))
    if not pairs:
        return None
    return sum(bool(idle_audit._reverses(a, b)) for a, b in pairs) / len(pairs)


def wall_projection(rates, evals, n_slots=2, overhead_s=6.0):
    """rates: {'s3': decisions/s, 's1': decisions/s} of a training process; evals: {'s3': s/episode, 's1': s/episode,
    'maskoff': ..., 'mech': s per candidate, 'card': s per candidate}. Returns seconds for the whole run (CPU-seconds
    / slots; the training chains are sequential per candidate, so max(chain, CPU / slots))."""
    per_c = {}
    n3 = sum(phase_total(j) for j in range(N_PHASES) if phase_stage(j) == 3)
    n1 = sum(phase_total(j) for j in range(N_PHASES) if phase_stage(j) == 1)
    train = n3 / rates['s3'] + n1 / rates['s1'] + N_PHASES * overhead_s
    per_c['train'] = train
    per_c['primary_eval'] = 16 * evals['s3'] + 16 * evals['s1']
    per_c['lc'] = len(LC_SEEDS) * evals['s3']
    per_c['maskoff'] = len(MASKOFF_SEEDS) * evals['maskoff']
    per_c['mech'] = evals['mech']
    per_c['card'] = evals['card']
    cpu = len(PARENTS) * sum(per_c.values())
    chain = train * math.ceil(len(PARENTS) / n_slots)
    return {'per_candidate_cpu_s': per_c, 'cpu_s': cpu, 'projected_wall_s': max(cpu / n_slots, chain),
            'projected_wall_s_without_report_only': max(len(PARENTS) * (per_c['train'] + per_c['primary_eval']) / n_slots,
                                                        chain)}


# ------------------------------------------------------------------ native helpers
def _install():
    import m54_stage3_curriculum as m54
    m54._install()


def _cfg(a, stage, cap):
    from native_rl.env import EnvConfig, REWARD_PRESETS
    return EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=stage, difficulty=1,
                     practice=False, max_frames=cap, **REWARD_PRESETS['v2.1'])


def _single_thread():
    m58._single_thread_torch()


def teacher_label(env, obs, stage):
    """(v3.1 label, scores, v3-m3 label, NOMOVE slots, overridden slots). Stage 3: m54.v31_label (M49 plumbing).
    Stage 1: v3.1 = v3-m3 (M49: no NOMOVE overrides on Stage 1), computed once with m58.v3m3 (the M58 / M60 rule)."""
    if stage == 3:
        import m54_stage3_curriculum as m54
        return m54.v31_label(env, obs)
    a3, s3 = m58.v3m3(env, obs)
    return a3, s3, a3, None, None


# ------------------------------------------------------------------ child: aux-buffer rebuild (one M54 iteration)
def cmd_rebuild(a):
    import numpy as np
    _install()
    _single_thread()
    import m54_stage3_curriculum as m54
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    from native_rl.ppo_v2 import movement_action_mask
    p, it = a.parent, a.it
    stage = M54_STAGE_OF_IT[it]
    src = M54_DIR / f'e24_s3cur_of_{p}'
    log = read_gz(src / 'steps' / f'it{it}.steps.jsonl.gz')
    agg = np.load(src / 'aggregate_labels.npz')
    lo = it * M54_STEPS
    es = agg['episode_seed_and_step'][lo:lo + len(log)]
    if len(log) != M54_STEPS or es.tolist() != [[r['ep'], r['k']] for r in log]:
        sys.exit('aggregate episode_seed_and_step does not match the committed steps log')
    if set(agg['stage'][lo:lo + len(log)].tolist()) != {stage} or any(r['stage'] != stage for r in log):
        sys.exit('stage mismatch')
    if any(forbidden(r['ep']) and not (60500 <= r['ep'] <= 65799) for r in log):
        sys.exit('unexpected seed in the M54 log')
    lab = agg['v31'][lo:lo + len(log)].astype(np.int64)
    if lab.tolist() != [r['v31'] for r in log]:
        sys.exit('aggregate v3.1 labels differ from the committed steps log')
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=stage, difficulty=1,
                    practice=False, max_frames=M54_TRAIN_CAP, frames_per_action=1)   # = M54 cmd_iterate
    n = len(log)
    X = np.zeros((n, 612), np.float32)
    M = np.zeros((n, 18), bool)
    mism, first_mism = 0, []
    t0 = time.time()
    with torch_ppo.TaiseiEnv(cfg) as env:
        cur = None
        for g, r in enumerate(log):
            if r['ep'] != cur:
                if r['k'] != 0:
                    sys.exit('episode does not start at k = 0')
                cur = r['ep']
                obs, _ = env.reset(seed=cur)
            X[g] = torch_ppo.skill_features(obs)
            M[g] = movement_action_mask(obs)
            a31 = teacher_label(env, obs, stage)[0]
            if a31 != int(lab[g]):
                mism += 1
                if len(first_mism) < 20:
                    first_mism.append([r['ep'], r['k'], int(lab[g]), a31])
            obs, _, _, _, info = env.step(int(r['move']))
            if int(info['digest']) != int(r['digest_after']):
                sys.exit(f'replay digest mismatch at ep {r["ep"]} k {r["k"]}')
    import hashlib
    np.save(a.out + '.X.npy', X)
    np.save(a.out + '.M.npy', M)
    np.save(a.out + '.Y.npy', lab)
    summ = {'parent': p, 'it': it, 'stage': stage, 'states': n, 'episodes': len({r['ep'] for r in log}),
            'digest_mismatches': 0, 'v31_label_mismatches': mism, 'first_mismatches': first_mism,
            'features_sha256': hashlib.sha256(X.tobytes()).hexdigest(),
            'masks_sha256': hashlib.sha256(M.tobytes()).hexdigest(),
            'labels_sha256': hashlib.sha256(lab.tobytes()).hexdigest(), 'wall_s': round(time.time() - t0, 1)}
    pathlib.Path(a.out + '.summary.json').write_text(json.dumps(summ, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in summ.items() if k != 'first_mismatches'}), flush=True)
    return 0


def rebuild_ok(work, p):
    """(ok, summaries): all 6 iterations rebuilt, 0 digest mismatches, label mismatches <= 0.1% of 150,000."""
    sums = []
    for it in range(M54_ITERS):
        sp = pathlib.Path(work) / 'rebuild' / str(p) / f'it{it}.summary.json'
        if not sp.exists():
            return False, sums
        sums.append(json.loads(sp.read_text()))
    tot = sum(s['states'] for s in sums)
    mis = sum(s['v31_label_mismatches'] for s in sums)
    ok = tot == M54_ITERS * M54_STEPS and all(s['digest_mismatches'] == 0 for s in sums) and mis <= LABEL_MISMATCH_MAX * tot
    return ok, sums


# ------------------------------------------------------------------ child: one training process (warm-up+phase 0, or phase j)
def cmd_phase(a):
    import numpy as np
    import torch
    _install()
    _single_thread()
    import m54_stage3_curriculum as m54
    import e17_ppo_aux_oracle as e17
    import e21_budget_scaling as e21
    import e22b_v3m3_aux as e22b
    import e23_tskill3_aux as e23
    from native_rl import torch_ppo
    from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask, categorical_kl
    p, j = a.parent, a.phase
    smoke = a.smoke_stage is not None
    work, cdir = pathlib.Path(a.work_dir), pathlib.Path(a.cdir)
    (cdir / 'steps').mkdir(parents=True, exist_ok=True)
    (cdir / 'labels').mkdir(parents=True, exist_ok=True)
    (cdir / 'telemetry').mkdir(parents=True, exist_ok=True)
    stage = a.smoke_stage if smoke else phase_stage(j)
    if smoke:
        warm = a.smoke_warmup if j == 0 else 0
        total = a.smoke_steps
        block, base, gblock = SMOKE_BLOCK, SMOKE_BLOCK[0], None
    else:
        warm = WARMUP if j == 0 else 0
        total = phase_total(j)
        block = block_of(p)
        base, gblock = block[0], block
        seed_audit()
    if j == 0:
        init = parent_model(p)
        if sha256(init) != parent_sha(p):
            sys.exit('parent sha256 mismatch')
        init_opt, offset = False, 0
    else:
        init = work / f'model_phase{j - 1}.pt'
        st = json.loads((work / f'state_phase{j - 1}.json').read_text())
        if st['model_sha256'] != sha256(init):
            sys.exit('previous phase checkpoint sha256 mismatch')
        init_opt, offset = True, st['next_episode_index']
    for q in (work / f'model_phase{j}.pt', work / f'train_phase{j}.jsonl'):
        if q.exists():
            sys.exit(f'{q} exists (refusing to overwrite)')
    # ---- aux buffer = last 200k of [M54 aggregate (6 parts), phases 0..j-1]
    bdir = pathlib.Path(a.buffer_dir)
    parts = [(bdir / f'it{i}', 'm54') for i in range(M54_ITERS)] + [(work / f'phase{i}', 'm61') for i in range(j)]
    for pp, _ in parts[:M54_ITERS]:
        s = json.loads(pathlib.Path(str(pp) + '.summary.json').read_text())
        if s['parent'] != p or s['digest_mismatches'] or s['v31_label_mismatches'] > LABEL_MISMATCH_MAX * s['states']:
            sys.exit('aux-buffer rebuild part failed or belongs to another parent')
    sizes = [len(np.load(str(pp) + '.Y.npy', mmap_mode='r')) for pp, _ in parts]
    plan = buffer_plan(sizes)
    X0 = np.concatenate([np.load(str(parts[i][0]) + '.X.npy', mmap_mode='r')[s0:s1] for i, s0, s1 in plan])
    M0 = np.concatenate([np.load(str(parts[i][0]) + '.M.npy', mmap_mode='r')[s0:s1] for i, s0, s1 in plan])
    Y0 = np.concatenate([np.load(str(parts[i][0]) + '.Y.npy', mmap_mode='r')[s0:s1] for i, s0, s1 in plan])
    buf = e17.AuxBuffer(cap=BUFFER_CAP)
    buf.add(np.arange(len(Y0)), X0, M0, Y0)
    del X0, M0
    buf_meta = {'parts': [{'part': parts[i][0].name, 'source': parts[i][1], 'start': s0, 'stop': s1}
                          for i, s0, s1 in plan], 'size_at_start': len(buf)}
    nxt = {'g': len(Y0)}
    log, feats, masks, gaps = [], [], [], []
    resets = {'n': 0}

    class SpyEnv(torch_ppo.TaiseiEnv):
        def reset(self, *args, **kw):
            req = kw.get('seed', args[0] if args else None)
            if req != base + resets['n'] % 1000:
                raise RuntimeError(f'unexpected requested seed {req}')
            real = episode_seed(block, offset + resets['n'])
            if (not smoke and forbidden(real)) or not block[0] <= real <= block[1] or real in SEALED:
                raise RuntimeError(f'game seed {real} outside the training block')
            resets['n'] += 1
            obs, info = super().reset(seed=real)
            self._ep, self._k, self._obs = real, 0, obs
            return obs, info

        def step(self, action):
            o = self._obs
            a31, s31, a3, n_nm, n_ov = teacher_label(self, o, stage)   # pre-step snapshot env.prev belongs to o
            mask = movement_action_mask(o)
            f = torch_ppo.skill_features(o)
            out = super().step(action)
            o2, info = out[0], out[4]
            log.append({'ep': self._ep, 'k': self._k, 'move': int(action[0]), 'skill': int(action[1]),
                        'alive': bool(o['skill_state'][0]), 'invulnerable': bool(o['player'][7]),
                        'pre_deaths': int(o['deaths']), 'post_alive': bool(o2['skill_state'][0]),
                        'post_deaths': int(o2['deaths']), 'digest_after': int(info['digest']), 'v31': int(a31),
                        'm3': int(a3), 'nomove': n_nm, 'override': n_ov, 'stage': stage,
                        'label_mask_valid': bool(mask[a31])})
            srt = sorted(s31, reverse=True)
            gaps.append((srt[0] - srt[1], e22b.collapsed_gap(s31)))
            feats.append(f)
            masks.append(mask)
            self._k += 1
            self._obs = o2
            return out

    torch_ppo.TaiseiEnv = SpyEnv
    rng = np.random.default_rng([p, j])
    tel_rng = np.random.default_rng([p, j, 1])
    parent, _ = torch_ppo.load_policy(str(parent_model(p)), 'cpu')
    for q in parent.parameters():
        q.requires_grad_(False)
    counter = {'updates': 0}
    aux_norms, pg_rows = [], []
    state = {'added': 0}

    def add_states(lo, hi):
        if any(r['skill'] for r in log[lo:hi]):
            raise RuntimeError('a skill was used although skills are forced NONE')
        buf.add(np.arange(nxt['g'], nxt['g'] + hi - lo), feats[lo:hi], masks[lo:hi], [r['v31'] for r in log[lo:hi]])
        nxt['g'] += hi - lo
        state['added'] = hi

    def pg_norm(model, b, clip=0.2):
        adv, _ = torch_ppo.gae(b['rewards'], b['values'], b['next_values'], b['terminated'], b['truncated'],
                               gamma=GAMMA, lam=GAE_LAMBDA)
        adv = np.asarray(adv, np.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ix = np.sort(tel_rng.choice(len(adv), size=min(64, len(adv)), replace=False))
        x = torch.as_tensor(np.stack([b['states'][i] for i in ix]), dtype=torch.float32)
        acts = np.asarray([b['actions'][i] for i in ix], np.int64)
        logits, sl, _ = model(x)
        logits = apply_movement_mask(logits, [b['movement_masks'][i] for i in ix])
        sm = torch.as_tensor([b['skill_masks'][i] for i in ix], dtype=torch.bool)
        jl, _, _, _ = model.joint_logprob_entropy_components(logits, sl, torch.as_tensor(acts[:, 0]),
                                                             torch.as_tensor(acts[:, 1]), sm)
        ratio = torch.exp(jl - torch.as_tensor([b['logprobs'][i] for i in ix], dtype=torch.float32))
        at = torch.as_tensor(adv[ix])
        loss = -torch.minimum(ratio * at, ratio.clamp(1 - clip, 1 + clip) * at).mean()
        ps = [q for q in model.parameters() if q.requires_grad]
        gs = torch.autograd.grad(loss, ps, allow_unused=True)
        return math.sqrt(math.fsum(float(g.detach().pow(2).sum()) for g in gs if g is not None))

    def after_update(info):
        counter['updates'] = info['updates']
        out = {}
        b = info['batch']
        if len(log) != info['steps']:
            raise RuntimeError('step log / decision count mismatch')
        with torch.no_grad():
            x = torch.as_tensor(np.stack(b['states']), dtype=torch.float32)
            m = b['movement_masks']
            lc = apply_movement_mask(info['model'](x)[0], m)
            lp = apply_movement_mask(parent(x)[0], m)
            out['kl_child_parent_on_rollout'] = float(categorical_kl(lc, lp).mean())
        if info['critic_only'] and info['steps'] >= info['critic_warmup'] and state['added'] == 0:
            add_states(0, info['steps'])
            out['label_boundary'] = {'name': f'warmup_end_{info["steps"]}', 'added': info['steps'], 'buffer': len(buf)}
        if not info['critic_only']:
            out['pg_surrogate_grad_norm_preclip'] = pg_norm(info['model'], b)
            norms = [r['norm'] for r in aux_norms if r['update'] == info['updates']]
            out['aux_ce_grad_norm_preclip_mean'] = mean(norms)
            pg_rows.append({'update': info['updates'], 'pg': out['pg_surrogate_grad_norm_preclip'],
                            'aux_mean': out['aux_ce_grad_norm_preclip_mean']})
        out['buffer'] = len(buf)
        return out

    torch_seed = 100 * p + j
    t0 = time.time()
    kw = dict(outfile=str(work / f'model_phase{j}.pt'), total_steps=total, rollout_steps=ROLLOUT, learning_rate=LR,
              seed=torch_seed, gamma=GAMMA, lam=GAE_LAMBDA, log_path=str(work / f'train_phase{j}.jsonl'),
              policy_type='skill', skill_action_mask=True, entropy_coef=ENTROPY, movement_mask=True, init=str(init),
              init_optimizer=init_opt, critic_warmup=warm, force_skill_none=True, game_seed_base=base,
              game_seed_block=gblock, critic_warmup_extend=None, legacy_stale_mask_obs=False, mask_telemetry=True,
              grad_telemetry=True,
              aux_loss_fn=e21.aux_with_norms(e17.aux_loss_factory(buf, rng, lam=LAMBDA_AUX, batch=AUX_BATCH),
                                             aux_norms, counter),
              after_update=after_update)
    torch_ppo.train(_cfg(a, stage, TRAIN_CAP[stage]), **kw)
    wall = round(time.time() - t0, 1)
    if len(log) != total:
        sys.exit('decision count mismatch')
    lo = state['added']
    np.save(work / f'phase{j}.X.npy', np.asarray(feats, np.float32))
    np.save(work / f'phase{j}.M.npy', np.asarray(masks, bool))
    np.save(work / f'phase{j}.Y.npy', np.asarray([r['v31'] for r in log], np.int64))
    write_gz(cdir / 'steps' / f'phase{j}.steps.jsonl.gz', log)
    np.savez_compressed(cdir / 'labels' / f'phase{j}.npz', v31=np.asarray([r['v31'] for r in log], np.int8),
                        m3=np.asarray([r['m3'] for r in log], np.int8),
                        top2=np.asarray([g[0] for g in gaps], np.float32),
                        collapsed_17=np.asarray([g[1] for g in gaps], np.float32))
    write_gz(cdir / 'telemetry' / f'phase{j}.aux_norms.jsonl.gz', aux_norms)
    rows = [json.loads(l) for l in (work / f'train_phase{j}.jsonl').read_text().splitlines()]
    used = resets['n']
    rec = {'phase': j, 'stage': stage, 'smoke': smoke, 'decisions': total, 'critic_warmup': warm,
           'init': str(init.relative_to(ROOT)) if j == 0 else init.name, 'init_sha256': sha256(init),
           'adam': 'fresh' if not init_opt else 'restored from the previous phase', 'torch_seed': torch_seed,
           'episode_index_start': offset, 'episodes_started': used,
           'game_seeds': sorted({r['ep'] for r in log}), 'aux_buffer': buf_meta,
           'aux_buffer_states_added_in_process': state['added'], 'buffer_at_end': len(buf),
           'tskill3_feature_calls': e23._T3.calls, 'tskill3_cache_misses': e23._T3.misses, 'wall_s': wall,
           'decisions_per_s': round(total / wall, 2) if wall else None,
           'labels_mask_invalid': sum(not r['label_mask_valid'] for r in log)}
    with open(cdir / 'train.jsonl', 'a', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(dict(r, phase=j, stage=stage)) + '\n')
    with open(cdir / 'phases.jsonl', 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')
    (work / f'state_phase{j}.json').write_text(json.dumps(
        {'model_sha256': sha256(work / f'model_phase{j}.pt'), 'next_episode_index': offset + used,
         'phase': j}, indent=1) + '\n')
    if j == LC_PHASE and not smoke:
        shutil.copyfile(work / f'model_phase{j}.pt', cdir / f'lc_phase{j}.pt')
    if j == N_PHASES - 1 and not smoke:
        shutil.copyfile(work / f'model_phase{j}.pt', cdir / 'model.pt')
    print(json.dumps({k: v for k, v in rec.items() if k not in ('game_seeds', 'aux_buffer')}), flush=True)
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ child: evaluation episode (M54 / M60 child, unchanged)
def cmd_episode(a):
    import m54_stage3_curriculum as m54
    m54.S3_EVAL = list(S3_EVAL)        # 16 Stage 3 dev seeds (as M60); nothing else changes
    if a.seed in SEALED or a.seed not in (S3_EVAL if a.stage == 3 else S1_EVAL):
        sys.exit('development evaluation seeds 42152-42167 only')
    return m54.cmd_episode(a)


def cmd_maskoff(a):
    import e25_t3_budget_scaling as e25
    if a.seed in SEALED or a.seed not in MASKOFF_SEEDS:
        sys.exit('development seeds 42152-42159 only')
    return e25.cmd_maskoff(a)          # M26 / E25 path: Stage 1, 10k, mask OFF, deterministic, skills NONE


# ------------------------------------------------------------------ child: mechanism replay of the child's Stage 3 evals
def cmd_mech(a):
    import numpy as np
    import torch
    _install()
    _single_thread()
    from native_rl import torch_ppo
    from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask, categorical_kl
    if sha256(a.child) != a.child_sha256 or sha256(parent_model(a.parent)) != parent_sha(a.parent):
        sys.exit('model sha256 mismatch')
    child, _ = torch_ppo.load_policy(str(a.child), 'cpu')
    par, _ = torch_ppo.load_policy(str(parent_model(a.parent)), 'cpu')
    d = pathlib.Path(a.eval_dir)
    res, total = {}, 0
    seeds = [int(x) for x in a.seeds.split(',')] if a.seeds else MECH_SEEDS
    if len(seeds) != 1 or seeds[0] not in MECH_SEEDS:
        sys.exit('one mechanism seed (42152-42159) per process: native Taisei is initialised once per process')
    for s in seeds:
        tr = read_gz(d / f's3_{s}.trace.jsonl.gz')
        ob = read_gz(d / f's3_{s}.obs.jsonl.gz')
        n = len(tr)
        acc = {'vulnerable': 0, 'child_agree_v31': 0, 'parent_agree_v31': 0, 'child_argmax_eq_executed': 0,
               'entropy_sum': 0.0, 'kl_sum': 0.0, 'parent_entropy_sum': 0.0}
        with torch_ppo.TaiseiEnv(_cfg(a, 3, S3_CAP)) as env:
            obs, _ = env.reset(seed=s)
            for i, (r, o) in enumerate(zip(tr, ob)):
                if r['pre']['alive'] and r['pre'].get('invulnerable') is False:
                    x = torch.as_tensor(torch_ppo.skill_features(obs), dtype=torch.float32).unsqueeze(0)
                    m = [movement_action_mask(obs)]
                    with torch.no_grad():
                        lc = apply_movement_mask(child(x)[0], m)
                        lp = apply_movement_mask(par(x)[0], m)
                    pc, pp = torch.softmax(lc, -1), torch.softmax(lp, -1)
                    acc['vulnerable'] += 1
                    ac, ap = int(lc.argmax(-1)), int(lp.argmax(-1))
                    acc['child_agree_v31'] += ac == o['v31']
                    acc['parent_agree_v31'] += ap == o['v31']
                    acc['child_argmax_eq_executed'] += ac == int(r['movement_action'])
                    acc['entropy_sum'] += float(-(pc * torch.log(pc.clamp_min(1e-30))).sum())
                    acc['parent_entropy_sum'] += float(-(pp * torch.log(pp.clamp_min(1e-30))).sum())
                    acc['kl_sum'] += float(categorical_kl(lc, lp).mean())
                obs, _, _, _, info = env.step((int(r['movement_action']), 0))
                post = r['post']
                if (bool(obs['skill_state'][0]) != post['alive'] or int(obs['deaths']) != post['deaths']
                        or abs(float(obs['player'][0]) - post['player_x']) > 1e-9
                        or abs(float(obs['player'][1]) - post['player_y']) > 1e-9):
                    sys.exit(f'mechanism replay diverged from the eval trace at seed {s} decision {i}')
        v = acc['vulnerable']
        res[str(s)] = {'decisions': n, 'vulnerable': v, 'child_agree_v31': acc['child_agree_v31'] / v,
                       'parent_agree_v31': acc['parent_agree_v31'] / v,
                       'child_argmax_eq_executed': acc['child_argmax_eq_executed'] / v,
                       'child_entropy_mean': acc['entropy_sum'] / v, 'parent_entropy_mean': acc['parent_entropy_sum'] / v,
                       'kl_child_parent_mean': acc['kl_sum'] / v}
        total += n
    pathlib.Path(a.out).write_text(json.dumps({'per_seed': res, 'decisions_replayed': total}, indent=1, sort_keys=True) + '\n')
    sys.stdout.flush()
    os._exit(0)


def cmd_card_label(a):
    """e13b lazy-query label job on one training rollout episode, with its stage and training cap."""
    import oracle_lookahead as ol
    import e13b_bestof_relabel as e13b
    ol.TASK = dict(ol.TASK, stage_id=int(a.stage), max_frames=TRAIN_CAP[int(a.stage)])
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, seed=a.seed, replay=a.replay,
                            targets=a.targets, out=a.out, full_scores=False)
    return e13b.cmd_label(ns)


# ------------------------------------------------------------------ orchestration
class Slots:
    """At most n native child processes at once; lower priority value first, FIFO within a priority (scheduling only)."""
    def __init__(self, n):
        self.n, self.busy, self.cv, self.queue, self.tick = n, 0, threading.Condition(), [], 0

    def acquire(self, prio):
        import heapq
        with self.cv:
            self.tick += 1
            me = (prio, self.tick)
            heapq.heappush(self.queue, me)
            while not (self.busy < self.n and self.queue[0] == me):
                self.cv.wait()
            heapq.heappop(self.queue)
            self.busy += 1
            self.cv.notify_all()

    def release(self):
        with self.cv:
            self.busy -= 1
            self.cv.notify_all()


SLOTS = None


def _run(cmd, log_path, env=None, prio=1):
    if SLOTS is not None:
        SLOTS.acquire(prio)
    try:
        return m58._run(cmd, log_path, env=env, timeout=JOB_TIMEOUT_S)
    finally:
        if SLOTS is not None:
            SLOTS.release()


class Budget:
    def __init__(self, meta, path):
        self.meta, self.path, self.lock = meta, path, threading.Lock()

    def _total(self):
        return self.meta['checks_decisions'] + sum(self.meta['charged'].values()) + sum(self.meta['reserved'].values())

    def reserve(self, name, worst):
        with self.lock:
            spent = self.meta['charged'].get(name, 0) + self.meta['reserved'].get(name, 0)
            if spent + worst > HARD_STOP_CAND or self._total() + worst > HARD_STOP_TOTAL:
                return False
            self.meta['reserved'][name] = self.meta['reserved'].get(name, 0) + worst
            return True

    def settle(self, name, worst, used, job):
        with self.lock:
            self.meta['reserved'][name] -= worst
            self.meta['charged'][name] = self.meta['charged'].get(name, 0) + used
            self.meta['jobs'].append(job)
            self._write()

    def note(self, job):
        with self.lock:
            self.meta['jobs'].append(job)
            self._write()

    def _write(self):
        self.path.write_text(json.dumps(self.meta, indent=1, sort_keys=True) + '\n')


def _episode_cmd(a, model, sha, stage, seed, prefix, cap=None):
    cap = cap or (S3_CAP if stage == 3 else S1_CAP)
    return ME + ['episode', *_lib(a), '--model', str(model), '--model-sha256', sha, '--stage', str(stage),
                 '--seed', str(seed), '--cap', str(cap), '--out-prefix', str(prefix)]


def _phase_cmd(a, p, j, work, cdir, smoke=None):
    c = ME + ['phase', *_lib(a), '--parent', str(p), '--phase', str(j), '--work-dir', str(work), '--cdir', str(cdir),
              '--buffer-dir', str(pathlib.Path(a.work_dir) / 'rebuild' / str(p))]
    if smoke:
        c += ['--smoke-stage', str(smoke[0]), '--smoke-steps', str(smoke[1]), '--smoke-warmup', str(smoke[2])]
    return c


def _eval_job(a, bud, name, model, sha, stage, seed, d, prio, deadline=None):
    job = f'{name}_{d.name}_s{stage}_{seed}'
    if deadline is not None and time.time() > deadline:
        bud.note({'job': job, 'candidate': name, 'skipped': 'report_only_wall_deadline'})
        return
    worst = (S3_CAP if stage == 3 else S1_CAP) + EP_SLACK
    if not bud.reserve(name, worst):
        bud.note({'job': job, 'candidate': name, 'skipped': 'hard_stop'})
        return
    d.mkdir(parents=True, exist_ok=True)
    prefix = d / f's{stage}_{seed}'
    rc, wall = _run(_episode_cmd(a, model, sha, stage, seed, prefix), str(prefix) + '.stderr.txt', prio=prio)
    rep = read_gz(str(prefix) + '.report.jsonl.gz')[0] if rc == 0 else None
    if rc == 0:
        pathlib.Path(str(prefix) + '.stderr.txt').unlink()
    else:
        for suf in ('trace', 'report', 'obs', 'lasers'):
            pathlib.Path(f'{prefix}.{suf}.jsonl.gz').unlink(missing_ok=True)
    bud.settle(name, worst, rep['frames'] if rep else worst,
               {'job': job, 'candidate': name, 'rc': rc, 'wall_s': wall, 'frames': rep['frames'] if rep else None})


def _maskoff_job(a, bud, name, model, sha, seed, d, deadline):
    job = f'{name}_maskoff_{seed}'
    if time.time() > deadline:
        bud.note({'job': job, 'candidate': name, 'skipped': 'report_only_wall_deadline'})
        return
    worst = MASKOFF_CAP + EP_SLACK
    if not bud.reserve(name, worst):
        bud.note({'job': job, 'candidate': name, 'skipped': 'hard_stop'})
        return
    d.mkdir(parents=True, exist_ok=True)
    cmd = ME + ['maskoff', *_lib(a), '--checkpoint', str(model), '--sha256', sha, '--seed', str(seed),
                '--trace-out', str(d / f'eval_{seed}.trace.jsonl.gz'), '--report-out', str(d / f'eval_{seed}.report.jsonl.gz')]
    rc, wall = _run(cmd, str(d / f'eval_{seed}.stderr.txt'), prio=3)
    ok = rc == 0 and (d / f'eval_{seed}.report.jsonl.gz').exists()
    used = read_gz(d / f'eval_{seed}.report.jsonl.gz')[0]['frames'] if ok else worst
    if ok:
        (d / f'eval_{seed}.stderr.txt').unlink()
    bud.settle(name, worst, used, {'job': job, 'candidate': name, 'rc': rc, 'wall_s': wall, 'frames': used})


def _mech_job(a, bud, name, p, cdir, deadline):
    """Mechanism replay, one process per seed (the first run's single-process version re-initialised native Taisei
    per seed and crashed: rc -11 / -4; fixed after the run, report only), then merged into mechanism.json."""
    model_sha = sha256(cdir / 'model.pt')

    def one(s):
        job = f'{name}_mech_{s}'
        if time.time() > deadline:
            bud.note({'job': job, 'candidate': name, 'skipped': 'report_only_wall_deadline'})
            return
        worst = S3_CAP + EP_SLACK
        if not bud.reserve(name, worst):
            bud.note({'job': job, 'candidate': name, 'skipped': 'hard_stop'})
            return
        out = cdir / 'mechanism' / f'mech_{s}.json'
        out.parent.mkdir(exist_ok=True)
        cmd = ME + ['mech', *_lib(a), '--parent', str(p), '--child', str(cdir / 'model.pt'), '--child-sha256',
                    model_sha, '--eval-dir', str(cdir / 'eval_s3'), '--out', str(out), '--seeds', str(s)]
        rc, wall = _run(cmd, str(out) + '.stderr.txt', prio=2)
        ok = rc == 0 and out.exists()
        used = json.loads(out.read_text())['decisions_replayed'] if ok else worst
        if ok:
            pathlib.Path(str(out) + '.stderr.txt').unlink()
        bud.settle(name, worst, used, {'job': job, 'candidate': name, 'rc': rc, 'wall_s': wall, 'decisions': used})
    with ThreadPoolExecutor(max_workers=len(MECH_SEEDS)) as ex:
        list(ex.map(one, MECH_SEEDS))
    parts = [cdir / 'mechanism' / f'mech_{s}.json' for s in MECH_SEEDS]
    if all(q.exists() for q in parts):
        js = [json.loads(q.read_text()) for q in parts]
        (cdir / 'mechanism.json').write_text(json.dumps(
            {'per_seed': {k: v for j in js for k, v in j['per_seed'].items()},
             'decisions_replayed': sum(j['decisions_replayed'] for j in js)}, indent=1, sort_keys=True) + '\n')


def cmd_resume_report(a):
    """Resume after an infrastructure interruption (the session container was restarted during the report-only
    phase of the run: every training and primary-evaluation job had finished). Jobs in flight at the interruption are
    charged their reserved worst case; then the missing report-only jobs (mask-off, mechanism one process per seed,
    cards) run under the preregistered rules (budget, report-only deadline = run start + 3.0 h), and finalize."""
    global SLOTS
    import calendar
    out = pathlib.Path(a.out_dir)
    SLOTS = Slots(a.nproc)
    meta = json.loads((out / 'run_meta.json').read_text())
    meta.setdefault('interruptions', []).append(
        {'detected_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
         'what': 'session container restarted during the report-only phase; run parent and children killed',
         'reserved_charged_as_used': dict(meta['reserved'])})
    for k, v in meta['reserved'].items():
        meta['charged'][k] = meta['charged'].get(k, 0) + v
    meta['reserved'] = {}
    bud = Budget(meta, out / 'run_meta.json')
    bud._write()
    t_start = calendar.timegm(time.strptime(meta['started_utc'], '%Y-%m-%dT%H:%M:%SZ'))
    deadline = t_start + REPORT_ONLY_DEADLINE_S

    def cand_jobs(p):
        name, cdir = cand(p), out / cand(p)
        if not ((cdir / 'model.pt').exists() and (cdir / 'eval_s3').exists()):
            return
        model, sha = cdir / 'model.pt', sha256(cdir / 'model.pt')
        for q in [cdir / 'mechanism.stderr.txt'] + list((cdir / 'maskoff').glob('*.stderr.txt')):
            q.unlink()
        ts = [threading.Thread(target=_maskoff_job, args=(a, bud, name, model, sha, s, cdir / 'maskoff', deadline))
              for s in MASKOFF_SEEDS if not (cdir / 'maskoff' / f'eval_{s}.report.jsonl.gz').exists()]
        ts.append(threading.Thread(target=_mech_job, args=(a, bud, name, p, cdir, deadline)))
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        cd = cdir / 'card_sample'
        if cd.exists():
            shutil.rmtree(cd)
        _card_jobs(a, bud, name, cdir, deadline)
    ths = [threading.Thread(target=cand_jobs, args=(p,)) for p in PARENTS]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta['wall_s'] = round(time.time() - t_start, 1)
    meta['wall_s_note'] = 'run start to resume end, interruption included'
    bud._write()
    return finalize(out)


def cmd_report_mech(a):
    """Post-run report-only repair: rerun the mechanism replay per seed for every trained candidate, charging the
    same budget ledger (run_meta.json), then finalize again. Never touches training or the primary evaluation."""
    global SLOTS
    out = pathlib.Path(a.out_dir)
    SLOTS = Slots(a.nproc)
    meta = json.loads((out / 'run_meta.json').read_text())
    meta.setdefault('post_run_report_only', []).append(
        {'what': 'mechanism replay rerun one process per seed (first attempt crashed: second native init in one '
                 'process)', 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    bud = Budget(meta, out / 'run_meta.json')
    t0 = time.time()
    for p in PARENTS:
        cdir = out / cand(p)
        if (cdir / 'model.pt').exists() and (cdir / 'eval_s3').exists():
            _mech_job(a, bud, cand(p), p, cdir, t0 + 3600)
    meta['post_run_report_only'][-1]['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    bud._write()
    return finalize(out)


def rollout_flat(cdir):
    out = []
    for j in range(N_PHASES):
        out += [(j, r) for r in read_gz(cdir / 'steps' / f'phase{j}.steps.jsonl.gz')]
    return out


def _card_jobs(a, bud, name, cdir, deadline):
    flat = rollout_flat(cdir)
    s3, s1 = card_sample([r['stage'] for _, r in flat], [r['alive'] and not r['invulnerable'] for _, r in flat])
    cd = cdir / 'card_sample'
    cd.mkdir(exist_ok=True)
    (cd / 'sample.json').write_text(json.dumps({'stage3': s3, 'stage1': s1}) + '\n')
    by = {}
    for g in s3 + s1:
        j, r = flat[g]
        by.setdefault((j, r['ep']), []).append((r['k'], g))
    rows_by = {}
    for g, (j, r) in enumerate(flat):
        if (j, r['ep']) in by:
            rows_by.setdefault((j, r['ep']), []).append(r)

    def one(item):
        (j, ep), ks = item
        job = f'card_{name}_phase{j}_{ep}'
        if time.time() > deadline:
            bud.note({'job': job, 'candidate': name, 'skipped': 'report_only_wall_deadline'})
            return
        rows = rows_by[(j, ep)]
        upto = max(k for k, _ in ks) + 1
        worst = upto + len(ks) * CARD_WORST_PER_STATE
        if not bud.reserve(name, worst):
            bud.note({'job': job, 'candidate': name, 'skipped': 'hard_stop'})
            return
        rp, tf, lp = (cd / f'phase{j}_{ep}.replay.jsonl.gz', cd / f'phase{j}_{ep}.targets.json',
                      cd / f'phase{j}_{ep}.labels.jsonl.gz')
        write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after']} for r in rows[:upto]])
        tf.write_text(json.dumps({str(k): {'query': [flat[g][1]['v31']]} for k, g in ks}))
        cmd = ME + ['card-label', *_lib(a), '--stage', str(rows[0]['stage']), '--seed', str(ep), '--replay', str(rp),
                    '--targets', str(tf), '--out', str(lp)]
        rc, wall = _run(cmd, str(cd / f'phase{j}_{ep}.stderr.txt'), env=_env(a.nothreads_shim), prio=4)
        ok = rc == 0 and lp.exists()
        used = (upto + sum(r['frames'] for r in read_gz(lp))) if ok else worst
        if ok:
            (cd / f'phase{j}_{ep}.stderr.txt').unlink()
        else:
            lp.unlink(missing_ok=True)
        bud.settle(name, worst, used, {'job': job, 'candidate': name, 'rc': rc, 'wall_s': wall, 'decisions': used})
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        list(ex.map(one, sorted(by.items())))


def _chain(a, bud, out, p, t_start):
    """Train one candidate (12 processes), then primary evals (prio 1), then report-only jobs."""
    name = cand(p)
    cdir = out / name
    work = pathlib.Path(a.work_dir) / name
    cdir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    deadline = t_start + REPORT_ONLY_DEADLINE_S
    side = []
    for j in range(N_PHASES):
        worst = phase_total(j)
        job = f'{name}_phase{j}'
        if not bud.reserve(name, worst):
            bud.note({'job': job, 'candidate': name, 'skipped': 'hard_stop'})
            return
        rc, wall = _run(_phase_cmd(a, p, j, work, cdir), str(work / f'phase{j}.log'), prio=0)
        ok = rc == 0 and (work / f'state_phase{j}.json').exists()
        bud.settle(name, worst, worst if ok else worst, {'job': job, 'candidate': name, 'rc': rc, 'wall_s': wall,
                                                        'decisions': worst})
        if not ok:
            return
        if j == LC_PHASE:
            lcm = cdir / f'lc_phase{LC_PHASE}.pt'
            sha = sha256(lcm)
            for s in LC_SEEDS:
                t = threading.Thread(target=_eval_job, args=(a, bud, name, lcm, sha, 3, s, cdir / f'lc_phase{LC_PHASE}',
                                                             3, deadline))
                t.start()
                side.append(t)
    model = cdir / 'model.pt'
    sha = sha256(model)
    ts = []
    for stage, seeds in ((3, S3_EVAL), (1, S1_EVAL)):
        for s in seeds:
            t = threading.Thread(target=_eval_job, args=(a, bud, name, model, sha, stage, s, cdir / f'eval_s{stage}', 1))
            t.start()
            ts.append(t)
    for t in ts:
        t.join()
    rep = [threading.Thread(target=_mech_job, args=(a, bud, name, p, cdir, deadline))]
    rep += [threading.Thread(target=_maskoff_job, args=(a, bud, name, model, sha, s, cdir / 'maskoff', deadline))
            for s in MASKOFF_SEEDS]
    for t in rep:
        t.start()
    for t in rep + side:
        t.join()
    _card_jobs(a, bud, name, cdir, deadline)


def cmd_run(a):
    global SLOTS
    out = pathlib.Path(a.out_dir)
    chk = json.loads((out / 'checks' / 'checks.json').read_text())
    if not chk['all_pass']:
        sys.exit('checks did not pass')
    for p in PARENTS:
        ok, _ = rebuild_ok(a.work_dir, p)
        if not ok:
            sys.exit(f'aux-buffer rebuild of {p} missing or failed')
    SLOTS = Slots(a.nproc)
    rate = json.loads((out / 'checks' / 'rate.json').read_text())
    if not rate['projection']['within_limit']:
        sys.exit('wall-time projection exceeds 3.5 h: cut report-only parts first (brief order) and re-preregister')
    meta = {'charged': {}, 'reserved': {}, 'jobs': [],
            'checks_decisions': chk['decisions_total'] + sum(v['decisions'] for k, v in rate.items() if k in ('s3', 's1')),
            'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'nproc': a.nproc,
            'provenance': {'library_sha256': sha256(a.library), 'nothreads_shim_sha256': sha256(a.nothreads_shim),
                           'python': sys.version.split()[0]}}
    import torch
    meta['provenance']['torch'] = torch.__version__
    bud = Budget(meta, out / 'run_meta.json')
    t0 = time.time()
    ths = [threading.Thread(target=_chain, args=(a, bud, out, p, t0)) for p in PARENTS]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta['wall_s'] = round(time.time() - t0, 1)
    bud._write()
    return finalize(out)


# ------------------------------------------------------------------ aggregation
def _gate(cdir, stage, seeds):
    """Report only: gate v2 with the E2 shadow (traces as written) + stay / jitter vs the v3.1 label shadow (Stage 3)."""
    import e12_ppo_warmstart as e12
    import idle_audit
    rows, moves_c, moves_t, stay_c, stay_t, nv = [], [], [], 0, 0, 0
    for s in seeds:
        tr = read_gz(cdir / f'eval_s{stage}' / f's{stage}_{s}.trace.jsonl.gz')
        rows += [e12.expand_row(r) for r in tr]
        if stage == 3:
            ob = read_gz(cdir / f'eval_s{stage}' / f's{stage}_{s}.obs.jsonl.gz')
            vul = [(r, o) for r, o in zip(tr, ob) if r['pre']['alive'] and r['pre'].get('invulnerable') is False]
            mc = [int(r['movement_action']) for r, _ in vul]
            mt = [int(o['v31']) for _, o in vul]
            moves_c.append(mc)
            moves_t.append(mt)
            nv += len(vul)
            stay_c += sum(x in (0, 9) for x in mc)
            stay_t += sum(x in (0, 9) for x in mt)
    fz = idle_audit.analyze_v2(rows, movement_mask=True)
    fz.pop('schema', None)
    out = {'gate_v2_e2_shadow': {k: fz.get(k) for k in ('stay_rate', 'jitter_rate', 'unjustified_stay_rate',
                                                         'teacher_shadow_stay_rate', 'teacher_shadow_jitter_rate',
                                                         'freeze_v2')}}
    if stage == 3:
        def jr(lists):
            num = sum(sum(bool(idle_audit._reverses(x, y)) for x, y in zip(m, m[1:])) for m in lists)
            den = sum(max(0, len(m) - 1) for m in lists)
            return num / den if den else None
        out['v31_label_shadow'] = {'vulnerable_decisions': nv, 'stay_rate_child': stay_c / nv if nv else None,
                                   'stay_rate_v31_labels': stay_t / nv if nv else None,
                                   'jitter_rate_child': jr(moves_c), 'jitter_rate_v31_labels': jr(moves_t),
                                   'note': 'the M54 observer stores v3.1 labels, not scores, so the unjustified-stay '
                                           'rule is not computed against v3.1'}
    return out


def _train_summary(cdir):
    rows = [json.loads(l) for l in (cdir / 'train.jsonl').read_text().splitlines()]
    phases = [json.loads(l) for l in (cdir / 'phases.jsonl').read_text().splitlines()]
    ppo = [r for r in rows if not r.get('critic_only')]
    warm = [r for r in rows if r.get('critic_only')]
    comp = {}
    for r in ppo:
        for k, v in (r.get('reward_components') or {}).items():
            comp[k] = comp.get(k, 0.0) + v
    absum = math.fsum(abs(v) for v in comp.values())
    per_update = [{'updates': r['updates'], 'phase': r['phase'], 'stage': r['stage'], 'critic_only': r.get('critic_only'),
                   'explained_variance': r.get('explained_variance'), 'entropy': r.get('entropy'),
                   'kl_child_parent_on_rollout': (r.get('after_update') or {}).get('kl_child_parent_on_rollout'),
                   'pg_surrogate_grad_norm_preclip': (r.get('after_update') or {}).get('pg_surrogate_grad_norm_preclip'),
                   'aux_ce_grad_norm_preclip_mean': (r.get('after_update') or {}).get('aux_ce_grad_norm_preclip_mean'),
                   'clip_factor_mean': (r.get('grad_telemetry') or {}).get('clip_factor_mean'),
                   'aux_accuracy': (r.get('aux') or {}).get('accuracy'),
                   'mean_finished_episode_alive_frames': r.get('mean_finished_episode_alive_frames')} for r in rows]
    for u in per_update:
        cf = u['clip_factor_mean']
        u['pg_surrogate_grad_norm_clipped'] = u['pg_surrogate_grad_norm_preclip'] * cf if (
            cf is not None and u['pg_surrogate_grad_norm_preclip'] is not None) else None
        u['aux_ce_grad_norm_clipped'] = u['aux_ce_grad_norm_preclip_mean'] * cf if (
            cf is not None and u['aux_ce_grad_norm_preclip_mean'] is not None) else None
    pg = [u['pg_surrogate_grad_norm_preclip'] for u in per_update if u['pg_surrogate_grad_norm_preclip'] is not None]
    ax = [u['aux_ce_grad_norm_preclip_mean'] for u in per_update if u['aux_ce_grad_norm_preclip_mean'] is not None]
    by_stage = {}
    for st in (3, 1):
        ep = [a for r in ppo if r['stage'] == st for a in (r.get('finished_episode_alive_frames') or [])]
        by_stage[str(st)] = {'finished_episodes': len(ep), 'mean_alive': mean(ep)}
    return {
        'updates': len(rows), 'warmup_updates': len(warm), 'decisions': rows[-1]['steps'] if rows else 0,
        'decisions_logged': sum(p['decisions'] for p in phases), 'phases': phases,
        'critic_ev_before_warmup': warm[0].get('explained_variance') if warm else None,
        'critic_ev_end_of_warmup': warm[-1].get('explained_variance') if warm else None,
        'critic_ev_first_ppo_update': ppo[0].get('explained_variance') if ppo else None,
        'critic_ev_mean_last_49_updates': mean(r.get('explained_variance') for r in ppo[-49:]) if ppo else None,
        'reward_component_totals_ppo': comp,
        'reward_component_abs_shares_ppo': {k: abs(v) / absum for k, v in comp.items()} if absum else None,
        'pg_surrogate_grad_norm_preclip_mean': mean(pg), 'aux_ce_grad_norm_preclip_mean': mean(ax),
        'pg_over_aux_ratio_of_means': (mean(pg) / mean(ax)) if pg and ax and mean(ax) else None,
        'training_rollout_episodes_by_stage': by_stage,
        'game_seeds_used': sorted({s for p in phases for s in p['game_seeds']}), 'per_update': per_update}


def _card(cdir, p):
    import numpy as np
    flat = rollout_flat(cdir)
    labs = [np.load(cdir / 'labels' / f'phase{j}.npz') for j in range(N_PHASES)]
    v31 = np.concatenate([l['v31'] for l in labs]).astype(int)
    m3 = np.concatenate([l['m3'] for l in labs]).astype(int)
    top2 = np.concatenate([l['top2'] for l in labs])
    col = np.concatenate([l['collapsed_17'] for l in labs])
    if len(flat) != len(v31) or any(r['v31'] != v31[g] for g, (_, r) in enumerate(flat)):
        raise RuntimeError('labels / step logs disagree')
    stg = [r['stage'] for _, r in flat]
    sample, card_dec, missing = {'stage3': [], 'stage1': []}, 0, 0
    cd = cdir / 'card_sample'
    if (cd / 'sample.json').exists():
        smp = json.loads((cd / 'sample.json').read_text())
        s3, s1 = card_sample(stg, [r['alive'] and not r['invulnerable'] for _, r in flat])
        if smp != {'stage3': s3, 'stage1': s1}:
            raise RuntimeError('card sample does not reproduce')
        gidx = {(j, r['ep'], r['k']): g for g, (j, r) in enumerate(flat)}
        stratum = {g: 'stage3' for g in s3} | {g: 'stage1' for g in s1}
        for j, ep in sorted({(flat[g][0], flat[g][1]['ep']) for g in s3 + s1}):
            lp = cd / f'phase{j}_{ep}.labels.jsonl.gz'
            if not lp.exists():
                missing += 1
                continue
            card_dec += len(read_gz(cd / f'phase{j}_{ep}.replay.jsonl.gz'))
            for r in read_gz(lp):
                g = gidx[(j, ep, r['k'])]
                sample[stratum[g]].append({'v31': int(v31[g]), 'q': r['query']})
                card_dec += r['frames']

    def fatal(rows):
        den = [r for r in rows if r['q']['nonempty']]
        x = sum(not r['q']['alive'][str(r['v31'])] for r in den)
        return {'sampled': len(rows), 'nonempty_safe_set': len(den), 'fatal': x, 'rate': x / len(den) if den else None}
    hist = np.bincount(v31, minlength=18).tolist()
    n = len(v31)
    phases = [json.loads(l) for l in (cdir / 'phases.jsonl').read_text().splitlines()]
    final_buf = phases[-1]['aux_buffer'] if phases else None
    card = {
        'name': f'{cdir.name}_rollouts_and_aux_buffer', 'task': TASK_ID, 'preregistration': PREREGISTRATION,
        'files': ['steps/', 'labels/', 'train.jsonl', 'phases.jsonl', 'telemetry/'],
        'features_saved': False,
        'features_note': 'TSKILL3 v1 features are reproducible by replaying steps/ (digests logged); not saved',
        'source_policy': f'E24 child {p} (M54; TSKILL3 v1, 612 inputs) -> E28 anchored-PPO student; on-policy PPO '
                         'rollouts (sampled actions, wall mask on, skills NONE), critic warm-up 25,088 (Stage 3) then '
                         '12 x 25,088 decisions, stages S3, S1, ... (Easy)',
        'source_checkpoint_sha256': parent_sha(p),
        'labels': 'aux label = teacher v3.1 (risk_aware_scores_geom margin 3, fd_nomove; = v3-m3 on Stage 1), '
                  'pre-step snapshot of every rollout state; v3-m3 label recorded (report only)',
        'aux_buffer': {'cap': BUFFER_CAP, 'initial': 'the parent M54 aggregate (150,000 states; rebuilt by replay, '
                       'committed aggregate labels)', 'final_composition_before_last_phase_states': final_buf,
                       'note': 'FIFO: after the run the buffer holds the most recent 200,000 states'},
        'game_seeds': {'train': sorted({r['ep'] for _, r in flat}),
                       'train_stage3': sorted({r['ep'] for _, r in flat if r['stage'] == 3}),
                       'train_stage1': sorted({r['ep'] for _, r in flat if r['stage'] == 1}),
                       'dev_eval_used': [], 'sealed_used': []},
        'episodes': len({(j, r['ep']) for j, r in flat}), 'states': n,
        'states_by_stage': {'3': stg.count(3), '1': stg.count(1)}, 'action_histogram_v31_labels': hist,
        'stay_share_v31_labels': (hist[0] + hist[9]) / n,
        'executed_equals_v31_share': sum(r['move'] == r['v31'] for _, r in flat) / n,
        'v31_vs_m3_label_changes': int((v31 != m3).sum()),
        'labels_mask_invalid': sum(not r['label_mask_valid'] for _, r in flat),
        'share_within_120_before_a_death_of_the_rollout_policy': _pre_death_share(flat),
        'near_tie_share_top2_margin_lt_1': float(np.mean(top2 < 1)),
        'teacher_near_tie_gap_lt_1_collapsed_17': float(np.mean(col < 1.0)),
        'teacher_near_tie_gap_lt_0.01_collapsed_17': float(np.mean(col < 0.01)),
        'near_tie_note': 'QA-12: collapsed fields drop the duplicate stay (action 9); v3.1 scores',
        'oracle_fatal_label_rate_sample': {
            'oracle': 'M25_BESTOF_H120', 'label_jobs_missing': missing,
            'stage3': fatal(sample['stage3']), 'stage1': fatal(sample['stage1']),
            'sampling': f'50 Stage 3 + 50 Stage 1 uniform pre-step-alive vulnerable rollout states, seed {CARD_SEED}; '
                        'e13b_bestof_relabel.py lazy query of the v3.1 label + non-empty safe-set scan (H = 120, '
                        'K_HOLD = 8, continuations {E2 teacher, E13 ORACLE-48500 student}), the state\'s stage and '
                        'training cap'},
        'known_defects': [
            'v3.1 extrapolates non-NOMOVE bullets linearly and NOMOVE bullets by finite difference (M49); lasers '
            'scored as points.',
            'Rollout actions are sampled (PPO), so the states are on-policy for the stochastic policy, not the '
            'deterministic evaluation policy.',
            'A phase boundary ends the running episode (the remainder is never played).',
            'Non-alive (respawn) and invulnerable states are labelled and trained on (as E8-E27).'],
    }
    return card, card_dec


def _pre_death_share(flat):
    n, near = len(flat), 0
    by = {}
    for i, (j, r) in enumerate(flat):
        by.setdefault((j, r['ep']), []).append(i)
    for idx in by.values():
        deaths = [t for t, i in enumerate(idx) if flat[i][1]['post_deaths'] > flat[i][1]['pre_deaths']]
        for t in range(len(idx)):
            if any(0 <= d - t < 120 for d in deaths):
                near += 1
    return near / n if n else None


def aggregate(out):
    import m54_stage3_curriculum as m54
    out = pathlib.Path(out)
    run = json.loads((out / 'run_meta.json').read_text())
    m54res = json.loads((M54_DIR / 'result.json').read_text())
    m60res = json.loads((M60_DIR / 'result.json').read_text())
    m49 = json.loads((M49_DIR / 'result.json').read_text())['arms']['p2_s3_v31']
    v31_seed = dict(zip(m49['seeds'], m49['per_seed_alive_frames']))
    res = {'schema': 'm61_stage3_ppo_v1', 'brief_task': TASK_ID, 'experiment': EXPERIMENT,
           'preregistration': PREREGISTRATION, 'stage3_eval_seeds': S3_EVAL, 'stage1_eval_seeds': S1_EVAL,
           'sealed_final_seeds_used': 0, 'candidates': {}, 'run_meta': run}
    S8, S16, C, D, PS8 = {}, {}, {}, {}, {}
    guard = {'bombs': 0, 'fatal_outward': 0}
    complete, total = True, 0
    for p in PARENTS:
        name = cand(p)
        cdir = out / name
        pr = m54res['candidates'][f'e24_s3cur_of_{p}']
        par3 = {r['seed']: r for r in pr['eval_stage3']['per_seed']}
        PS8[p] = s_score(pr['eval_stage3']['per_seed'], S8_SEEDS)
        c = {'parent': p, 'parent_sha256': parent_sha(p),
             'parent_m54': {'stage3_S8': float(PS8[p]), 'stage1_clears': pr['eval_stage1']['clears'],
                            'stage1_deaths': pr['eval_stage1']['deaths'],
                            'agreement_with_v31_own_vulnerable_states_8_seeds':
                                pr['eval_stage3'].get('agreement_with_v31_own_vulnerable_states')}}
        ok = (cdir / 'model.pt').exists() and (cdir / 'phases.jsonl').exists() and len(
            (cdir / 'phases.jsonl').read_text().splitlines()) == N_PHASES
        if (cdir / 'train.jsonl').exists():
            c['training'] = _train_summary(cdir)
        if ok:
            c['model_sha256'] = sha256(cdir / 'model.pt')
            e3 = m54._episodes(cdir / 'eval_s3', 3, S3_EVAL) if (cdir / 'eval_s3').exists() else {'complete': False}
            e1 = m54._episodes(cdir / 'eval_s1', 1, S1_EVAL) if (cdir / 'eval_s1').exists() else {'complete': False}
            c['eval_stage3'], c['eval_stage1'] = e3, e1
            if not (e3['complete'] and e1['complete']):
                ok = False
            else:
                S8[p], S16[p] = s_score(e3['per_seed'], S8_SEEDS), s_score(e3['per_seed'], S3_EVAL)
                C[p], D[p] = e1['clears'], e1['deaths']
                guard['bombs'] += e3['bombs'] + e1['bombs']
                guard['fatal_outward'] += (e3['fatal_outward'] or 0) + (e1['fatal_outward'] or 0)
                c['S8'], c['S16'] = float(S8[p]), float(S16[p])
                c['stage1_clears'], c['stage1_deaths'] = C[p], D[p]
                c['stage1_clear_as_cap_mean'] = mean(S1_CAP if r['won'] else r['alive'] for r in e1['per_seed'])
                ch = {r['seed']: episode_value(r) for r in e3['per_seed']}
                c['per_seed_stage3_report_only'] = [
                    {'seed': s, 'child': ch[s], 'parent': episode_value(par3[s]) if s in par3 else None,
                     'v31_teacher': v31_seed.get(s)} for s in S3_EVAL]
                c['beyond_v31_teacher_seeds_42152_42159'] = sum(ch[s] > v31_seed[s] for s in S8_SEEDS)
                c['child_longer_than_parent_seeds_42152_42159'] = sum(ch[s] > episode_value(par3[s]) for s in S8_SEEDS)
                c['F2_distinct_first_hit_decisions_stage3'] = e3['distinct_first_hit_decisions']
                c['gate_report_only'] = {'stage3': _gate(cdir, 3, S3_EVAL), 'stage1': _gate(cdir, 1, S1_EVAL)}
            lcd = cdir / f'lc_phase{LC_PHASE}'
            if lcd.exists() and all((lcd / f's3_{s}.report.jsonl.gz').exists() for s in LC_SEEDS):
                lcr = {s: read_gz(lcd / f's3_{s}.report.jsonl.gz')[0] for s in LC_SEEDS}
                lcv = {s: (S3_CAP if r.get('truncated') else r['alive_frames']) for s, r in lcr.items()}
                c['learning_curve_report_only'] = {
                    'after_phase_index': LC_PHASE, 'seeds': LC_SEEDS, 'S_after_phase5': mean(lcv.values()),
                    'per_seed': lcv, 'parent': mean(episode_value(par3[s]) for s in LC_SEEDS),
                    'final': mean(ch[s] for s in LC_SEEDS) if p in S8 else None}
            mo = cdir / 'maskoff'
            if mo.exists() and all((mo / f'eval_{s}.report.jsonl.gz').exists() for s in MASKOFF_SEEDS):
                import e19_aux_only as e19
                c['maskoff_report_only'] = e19._maskoff_block(mo)
            mf = cdir / 'mechanism.json'
            if mf.exists():
                mj = json.loads(mf.read_text())
                ps = mj['per_seed'].values()
                v = sum(x['vulnerable'] for x in ps)
                c['mechanism_report_only'] = {
                    'vulnerable_states': v,
                    'child_agree_v31': math.fsum(x['child_agree_v31'] * x['vulnerable'] for x in ps) / v,
                    'parent_agree_v31_on_child_states': math.fsum(x['parent_agree_v31'] * x['vulnerable'] for x in ps) / v,
                    'child_entropy_mean': math.fsum(x['child_entropy_mean'] * x['vulnerable'] for x in ps) / v,
                    'parent_entropy_mean': math.fsum(x['parent_entropy_mean'] * x['vulnerable'] for x in ps) / v,
                    'kl_child_parent_mean': math.fsum(x['kl_child_parent_mean'] * x['vulnerable'] for x in ps) / v,
                    'child_argmax_eq_executed': math.fsum(x['child_argmax_eq_executed'] * x['vulnerable'] for x in ps) / v,
                    'per_seed': mj['per_seed']}
            if (cdir / 'card_sample' / 'sample.json').exists():
                card, card_dec = _card(cdir, p)
                (cdir / 'DATASET_CARD.json').write_text(json.dumps(card, indent=1, sort_keys=True) + '\n')
                c['dataset_card'] = f'{name}/DATASET_CARD.json'
                c['card_decisions'] = card_dec
        complete &= ok
        c['complete'] = ok
        c['decisions_charged'] = run['charged'].get(name, 0)
        total += c['decisions_charged']
        res['candidates'][name] = c
    v, ev = verdict_h61(S8, PS8, C, guard, complete)
    m60c = {}
    for arm in ('control', 'oracle'):
        m60c[arm] = {str(p): {'S16': m60res['candidates'][f'{arm}_{p}'].get('S_stage3_16'),
                              'S8': m60res['candidates'][f'{arm}_{p}'].get('S_stage3_42152_42159'),
                              'stage1_clears': m60res['candidates'][f'{arm}_{p}']['eval_stage1']['clears'],
                              'stage1_deaths': m60res['candidates'][f'{arm}_{p}']['eval_stage1']['deaths']}
                     for p in PARENTS}
    res.update(verdict_h61=v, verdict_h61_evidence=ev, decisions_run=total, decisions_checks=run['checks_decisions'],
               decisions_total=total + run['checks_decisions'], hard_stop_total=HARD_STOP_TOTAL,
               vs_m60_report_only={'label': 'not budget-matched: 301k PPO decisions vs 100k DAgger decisions',
                                   'm61': {str(p): {'S16': float(S16[p]) if p in S16 else None,
                                                    'S8': float(S8[p]) if p in S8 else None,
                                                    'stage1_clears': C.get(p), 'stage1_deaths': D.get(p)}
                                           for p in PARENTS}, 'm60': m60c},
               skipped_jobs=[j for j in run['jobs'] if 'skipped' in j],
               failed_jobs=[j for j in run['jobs'] if j.get('rc') not in (0, None)])
    return res


def finalize(out):
    out = pathlib.Path(out)
    res = aggregate(out)
    (out / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True, default=float) + '\n')
    write_manifest(out)
    print(json.dumps({'verdict_h61': res['verdict_h61'], 'evidence': res['verdict_h61_evidence']}, indent=2,
                     default=float))
    return 0


def write_manifest(out, name='SHA256SUMS', sub=None):
    m58.write_manifest(out, name, sub)


def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
           if sha256(out / n) != d]
    cards = {q: q.read_text() for q in out.glob('*/DATASET_CARD.json')}
    again = aggregate(out)
    same_cards = all(q.read_text() == t for q, t in cards.items())
    for q, t in cards.items():
        q.write_text(t)
    com = json.loads((out / 'result.json').read_text())
    a1 = json.loads(json.dumps(again, sort_keys=True, default=float))
    same = a1 == com
    print(json.dumps({'manifest_mismatches': bad, 'result_reproduced': same, 'cards_reproduced': same_cards,
                      'verdict_h61': again['verdict_h61']}))
    return 0 if (same and same_cards and not bad) else 1


# ------------------------------------------------------------------ checks (before the preregistration)
def cmd_checks(a):
    """(a) each parent reproduces its committed M54 eval on 42152 (Stage 3 10k, Stage 1 20k), row for row, through
    this driver's episode child; (b) full aux-buffer rebuild of all three parents (150,000 states each: digests +
    v3.1 labels; reused by `run`); (c) a 2,048-decision smoke per stage (Stage 3: 1,024 warm-up + 1,024 PPO from the
    48500 parent with a fresh Adam; Stage 1: 2,048 PPO continuing from it with the Adam state restored), seeds
    47900+, run twice -> identical step logs and train logs; (d) wall-time projection of the whole run."""
    global SLOTS
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    work = pathlib.Path(a.work_dir)
    SLOTS = Slots(a.nproc)
    res = {'task': TASK_ID, 'decisions': {}, 'seed_audit': seed_audit()}
    jobs = []
    for p in PARENTS:
        for st in (3, 1):
            jobs.append(('eval', p, st))
    for p in PARENTS:
        for it in range(M54_ITERS):
            jobs.append(('rebuild', p, it))

    def one(job):
        kind, p, x = job
        if kind == 'eval':
            pre = out / f'evalpath_{p}_s{x}_{CHECK_EVAL_SEED}'
            rc, wall = _run(_episode_cmd(a, parent_model(p), parent_sha(p), x, CHECK_EVAL_SEED, pre),
                            str(pre) + '.stderr.txt')
            ref = M54_DIR / f'e24_s3cur_of_{p}' / f'eval_s{x}'
            r = {'rc': rc, 'wall_s': wall}
            if rc == 0:
                nm = f's{x}_{CHECK_EVAL_SEED}'
                mine, rr = read_gz(f'{pre}.trace.jsonl.gz'), read_gz(ref / f'{nm}.trace.jsonl.gz')
                rep, rref = read_gz(f'{pre}.report.jsonl.gz'), read_gz(ref / f'{nm}.report.jsonl.gz')
                ob, obr = read_gz(f'{pre}.obs.jsonl.gz'), read_gz(ref / f'{nm}.obs.jsonl.gz')
                r.update(rows=len(mine), m54_rows=len(rr), trace_identical=mine == rr, report_identical=rep == rref,
                         observer_identical=ob == obr, alive=rep[0]['alive_frames'], frames=rep[0]['frames'],
                         won=rep[0].get('won'))
                r['pass'] = bool(r['trace_identical'] and r['report_identical'] and r['observer_identical'])
                pathlib.Path(str(pre) + '.stderr.txt').unlink()
                pathlib.Path(str(pre) + '.tsr').unlink(missing_ok=True)
            else:
                r['pass'] = False
            return f'evalpath_{p}_s{x}', r
        d = work / 'rebuild' / str(p)
        d.mkdir(parents=True, exist_ok=True)
        if (d / f'it{x}.summary.json').exists():
            return f'rebuild_{p}_it{x}', {'rc': 0, 'reused': True}
        rc, wall = _run(ME + ['rebuild', *_lib(a), '--parent', str(p), '--it', str(x), '--out', str(d / f'it{x}')],
                        str(d / f'it{x}.log'))
        return f'rebuild_{p}_it{x}', {'rc': rc, 'wall_s': wall}
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        results = dict(ex.map(one, jobs))
    res['eval_path_identity'] = {k: v for k, v in results.items() if k.startswith('evalpath')}
    for k, v in res['eval_path_identity'].items():
        if 'frames' in v:
            res['decisions'][k] = v['frames']
    res['rebuild'] = {}
    for p in PARENTS:
        okp, sums = rebuild_ok(work, p)
        res['rebuild'][str(p)] = {
            'pass': okp, 'states': sum(s['states'] for s in sums),
            'digest_mismatches': sum(s['digest_mismatches'] for s in sums),
            'v31_label_mismatches': sum(s['v31_label_mismatches'] for s in sums),
            'first_mismatches': [m for s in sums for m in s['first_mismatches']][:20],
            'per_iteration': [{k: s[k] for k in ('it', 'stage', 'states', 'episodes', 'v31_label_mismatches', 'wall_s',
                                                 'features_sha256', 'labels_sha256')} for s in sums],
            'jobs': {k: v for k, v in results.items() if k.startswith(f'rebuild_{p}_')}}
        res['decisions'][f'rebuild_{p}'] = sum(s['states'] for s in sums)
    # (c) smoke chains
    smoke = {}
    if res['rebuild']['48500']['pass']:
        for tag in ('A', 'B'):
            sw, sc = work / f'smoke_{tag}', out / f'smoke_{tag}'
            if sw.exists():
                shutil.rmtree(sw)
            if sc.exists():
                shutil.rmtree(sc)
            sw.mkdir(parents=True)
            r = {}
            for j, st, steps, warm in ((0, 3, SMOKE_STEPS, SMOKE_WARMUP), (1, 1, SMOKE_STEPS, 0)):
                rc, wall = _run(_phase_cmd(a, 48500, j, sw, sc, smoke=(st, steps, warm)), str(sw / f'phase{j}.log'))
                r[f'phase{j}'] = {'rc': rc, 'wall_s': wall}
                res['decisions'][f'smoke_{tag}_phase{j}'] = steps
            smoke[tag] = r
        def rows(tag, j, kind):
            if kind == 'steps':
                return read_gz(out / f'smoke_{tag}' / 'steps' / f'phase{j}.steps.jsonl.gz')
            return [json.loads(l) for l in (work / f'smoke_{tag}' / f'train_phase{j}.jsonl').read_text().splitlines()]
        try:
            ph = {tag: [json.loads(l) for l in (out / f'smoke_{tag}' / 'phases.jsonl').read_text().splitlines()]
                  for tag in ('A', 'B')}
            smoke['identical_step_logs'] = {f'phase{j}': rows('A', j, 'steps') == rows('B', j, 'steps') for j in (0, 1)}
            smoke['identical_train_logs'] = {f'phase{j}': rows('A', j, 'train') == rows('B', j, 'train') for j in (0, 1)}
            smoke['identical_final_model'] = sha256(work / 'smoke_A' / 'model_phase1.pt') == sha256(
                work / 'smoke_B' / 'model_phase1.pt')
            stA = [rows('A', j, 'steps') for j in (0, 1)]
            trA = [rows('A', j, 'train') for j in (0, 1)]
            smoke['stages'] = [sorted({r['stage'] for r in s}) for s in stA]
            smoke['game_seeds'] = [sorted({r['ep'] for r in s}) for s in stA]
            smoke['phase0_critic_only_updates'] = sum(bool(r.get('critic_only')) for r in trA[0])
            smoke['phase0_ppo_updates'] = sum(not r.get('critic_only') for r in trA[0])
            smoke['phase0_warmup_boundary'] = [r['after_update'].get('label_boundary') for r in trA[0]
                                               if r.get('after_update', {}).get('label_boundary')]
            smoke['phase1_adam'] = ph['A'][1]['adam']
            smoke['phase1_buffer_parts'] = ph['A'][1]['aux_buffer']['parts']
            smoke['tskill3_cache_misses'] = [x['tskill3_cache_misses'] for x in ph['A']]
            smoke['decisions_per_s'] = {f'phase{j}': ph['A'][j]['decisions_per_s'] for j in (0, 1)}
            smoke['aux_ppo_rows'] = [r.get('aux') for r in trA[1]][:2]
            smoke['pass'] = bool(all(smoke['identical_step_logs'].values()) and all(smoke['identical_train_logs'].values())
                                 and smoke['identical_final_model'] and smoke['stages'] == [[3], [1]]
                                 and all(SMOKE_BLOCK[0] <= s <= SMOKE_BLOCK[1] for g in smoke['game_seeds'] for s in g)
                                 and smoke['phase0_critic_only_updates'] == SMOKE_WARMUP // ROLLOUT
                                 and len(smoke['phase0_warmup_boundary']) == 1
                                 and all(m == 0 for m in smoke['tskill3_cache_misses']))
        except (FileNotFoundError, IndexError) as exc:
            smoke['pass'], smoke['error'] = False, str(exc)
    else:
        smoke['pass'] = False
    res['smoke'] = smoke
    res['decisions_total'] = sum(res['decisions'].values())
    res['all_pass'] = bool(all(v.get('pass') for v in res['eval_path_identity'].values())
                           and all(v['pass'] for v in res['rebuild'].values()) and smoke.get('pass'))
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'all_pass': res['all_pass'], 'decisions': res['decisions_total']}))
    return 0 if res['all_pass'] else 1


def cmd_rate(a):
    """(d) throughput probe for the wall-time projection: one Stage 3 and one Stage 1 PPO process of 5,120 decisions
    each (48500, smoke seeds 47900+, fresh Adam from the parent, no warm-up). Engineering only."""
    out = pathlib.Path(a.out_dir) / 'checks'
    work = pathlib.Path(a.work_dir)
    r = {}
    for st in (3, 1):
        sw, sc = work / f'rate_s{st}', out / f'rate_s{st}'
        for d in (sw, sc):
            if d.exists():
                shutil.rmtree(d)
        sw.mkdir(parents=True)
        rc, wall = _run(_phase_cmd(a, 48500, 0, sw, sc, smoke=(st, a.rate_steps, 0)), str(sw / 'phase0.log'))
        ph = json.loads((sc / 'phases.jsonl').read_text().splitlines()[0]) if rc == 0 else None
        r[f's{st}'] = {'rc': rc, 'process_wall_s': wall, 'decisions': a.rate_steps,
                       'train_wall_s': ph['wall_s'] if ph else None, 'decisions_per_s': ph['decisions_per_s'] if ph else None}
    r['projection'] = projection_from(r)
    (out / 'rate.json').write_text(json.dumps(r, indent=1, sort_keys=True) + '\n')
    print(json.dumps(r))
    return 0


def projection_from(rate):
    """(d) Whole-run wall projection. Training rates: the slower of (i) the probe's own rate and (ii) M60's committed
    full-episode rollout rate (env + label, 25k-decision rollouts) plus the PPO overhead per decision measured on the
    Stage 1 probe (probe Stage 1 time per decision minus M60's Stage 1 rollout time per decision). Evaluation
    episode times: means of M60's committed eval jobs (same eval child, same parents' lineage); mask-off E25's;
    mechanism replay estimated at 8 episodes x 7,000 decisions x 4 ms; card from M60's card jobs (max per candidate)."""
    m60 = json.loads((M60_DIR / 'run_meta.json').read_text())

    def mw(pat):
        xs = [j['wall_s'] for j in m60['jobs'] if pat(j.get('job', '')) and j.get('wall_s')]
        return mean(xs), len(xs)
    r3, n3 = mw(lambda n: n.startswith('rollout_') and n[-3:] in ('it0', 'it2'))
    r1, n1 = mw(lambda n: n.startswith('rollout_') and n[-3:] in ('it1', 'it3'))
    e3, _ = mw(lambda n: '_eval_s3_' in n)
    e1, _ = mw(lambda n: '_eval_s1_' in n)
    card = {}
    for j in m60['jobs']:
        if j.get('job', '').startswith('card_') and j.get('wall_s'):
            card[j['candidate']] = card.get(j['candidate'], 0.0) + j['wall_s']
    m60_s3_dps, m60_s1_dps = 25_000 / r3, 25_000 / r1
    overhead = max(0.0, 1.0 / rate['s1']['decisions_per_s'] - 1.0 / m60_s1_dps)
    s3_est = 1.0 / (1.0 / m60_s3_dps + overhead)
    rates = {'s3': min(rate['s3']['decisions_per_s'], s3_est), 's1': rate['s1']['decisions_per_s']}
    ev = {'s3': e3, 's1': e1, 'maskoff': 36.0, 'mech': 8 * 7000 * 0.004, 'card': max(card.values())}
    pj = wall_projection(rates, ev)
    pj.update(inputs={'probe_rates': {k: rate[k]['decisions_per_s'] for k in ('s3', 's1')},
                      'm60_rollout_decisions_per_s': {'s3': m60_s3_dps, 's1': m60_s1_dps, 'n': [n3, n1]},
                      'ppo_overhead_s_per_decision': overhead, 's3_rate_from_m60_plus_overhead': s3_est,
                      'rates_used': rates, 'eval_s_per_job': ev},
              limit_s=WALL_LIMIT_S, within_limit=pj['projected_wall_s'] <= WALL_LIMIT_S)
    return pj


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)

    def lib(s):
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
    for name in ('checks', 'run', 'rate', 'report-mech', 'resume-report'):
        s = sub.add_parser(name); lib(s); s.add_argument('--out-dir', required=True)
        s.add_argument('--work-dir', required=True); s.add_argument('--nothreads-shim', required=True)
        s.add_argument('--nproc', type=int, default=2); s.add_argument('--rate-steps', type=int, default=5120)
    s = sub.add_parser('rebuild'); lib(s)
    s.add_argument('--parent', type=int, choices=PARENTS, required=True)
    s.add_argument('--it', type=int, choices=range(M54_ITERS), required=True); s.add_argument('--out', required=True)
    s = sub.add_parser('phase'); lib(s)
    s.add_argument('--parent', type=int, choices=PARENTS, required=True)
    s.add_argument('--phase', type=int, choices=range(N_PHASES), required=True)
    for k in ('--work-dir', '--cdir', '--buffer-dir'):
        s.add_argument(k, required=True)
    s.add_argument('--smoke-stage', type=int, choices=[1, 3]); s.add_argument('--smoke-steps', type=int)
    s.add_argument('--smoke-warmup', type=int, default=0)
    s = sub.add_parser('episode'); lib(s)
    for k in ('--model', '--model-sha256', '--out-prefix'):
        s.add_argument(k, required=True)
    s.add_argument('--stage', type=int, choices=[1, 3], required=True); s.add_argument('--seed', type=int, required=True)
    s.add_argument('--cap', type=int, required=True); s.add_argument('--stop-after', type=int, default=None)
    s = sub.add_parser('maskoff'); lib(s)
    for k in ('--checkpoint', '--sha256', '--trace-out', '--report-out'):
        s.add_argument(k, required=True)
    s.add_argument('--seed', type=int, required=True)
    s = sub.add_parser('mech'); lib(s)
    for k in ('--child', '--child-sha256', '--eval-dir', '--out'):
        s.add_argument(k, required=True)
    s.add_argument('--parent', type=int, choices=PARENTS, required=True); s.add_argument('--seeds', default='')
    s = sub.add_parser('card-label'); lib(s)
    for k in ('--replay', '--targets', '--out'):
        s.add_argument(k, required=True)
    s.add_argument('--seed', type=int, required=True); s.add_argument('--stage', type=int, choices=[1, 3], required=True)
    for name in ('recompute', 'finalize'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = ap.parse_args(argv)
    return {'checks': cmd_checks, 'run': cmd_run, 'rate': cmd_rate, 'report-mech': cmd_report_mech, 'resume-report': cmd_resume_report, 'rebuild': cmd_rebuild, 'phase': cmd_phase,
            'episode': cmd_episode, 'maskoff': cmd_maskoff, 'mech': cmd_mech, 'card-label': cmd_card_label,
            'finalize': lambda x: finalize(x.evidence_dir), 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
