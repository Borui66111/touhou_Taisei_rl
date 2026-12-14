#!/usr/bin/env python3
"""M67 (G6 LONG): teacher-v4 demonstrations -> anchored-PPO students on Stage 3 Easy + Stage 1 Normal, ARM vs CONTROL.

claude/taisei-rsi-worker-brief-20261204.md task M67 (rank 1; supervisor Cycle 31). Governance G6: a long-range task
with preregistered checkpoints CP1-CP3 (one worker run each, one spare run for a crash/resume).

H67 (brief): adding teacher-v4 demonstrations to the E28r students' anchored-PPO recipe, as (a) extra aux-CE targets
  and (b) rollout start states, raises Stage 3 Easy survival and Stage 1 Normal clears above an otherwise identical
  CONTROL, without hurting Stage 1 Easy.

This file is a THIN WRAPPER, like M63 / M64:
  * research/rsi/m61_stage3_ppo.py (the M61 / M63 / M64 anchored-PPO driver) is imported and run unchanged
    (byte-identical, sha256 pinned in M61_SHA256 and checked in every process). Training = m61.cmd_phase, aux-buffer
    rebuild = m61.cmd_rebuild, recipe constants unchanged (lr 1e-4 fresh Adam, gamma 0.999, GAE 0.95, entropy 0.01,
    lambda_aux 1, aux batch 64, buffer 200k FIFO, 49 x 512 per phase, 12 phases, critic warm-up 25,088 on Stage 3,
    training caps Stage 3 10k / Stage 1 20k, wall mask on, skills NONE).
  * research/rsi/m65_teacher_v4.py (teacher v4) is imported and run unchanged (sha256 pinned in M65_SHA256): the demo
    episode is m65.cmd_episode, the from-scratch replay check is m65.cmd_replay.
  What the wrapper adds (new functions only):
  1. difficulty by stage: Stage 3 phases run Easy (1), Stage 1 phases run Normal (2); m61._cfg (difficulty
     hard-coded 1) is replaced in the wrapper by a function that passes the stage's difficulty explicitly; the
     simulator's State.difficulty is checked at every reset and every pre-step state of every training process
     (M56 / M64 method, fail closed) and logged per phase;
  2. parents: the three verified E28r children (evidence/m63_e28r_replicate_20261203/e28r_s3ppo_of_<p>/model.pt,
     sha256 vs M63's SHA256SUMS), as M64; the aux buffer starts from the lineage's M54 aggregate (m61.cmd_rebuild);
  3. seeds (fresh blocks, scanned before the preregistration): v4 demos Stage 3 Easy 96000-96019 and Stage 1 Normal
     96100-96119; validation Stage 3 Easy 96200-96203 and Stage 1 Normal 96300-96303; rollout blocks 97000+ (48500),
     90000+ (48600), 91000+ (48700), width 1,000 (the suggested 98000+ / 99000+ overlapped seed-keyed integers in
     the evidence scan -> next free blocks, see REJECTED_BLOCKS), identical across arms; torch seed of process j of parent p =
     100 p + j + 3,000,000 in both arms;
  4. v4 demos: m65.cmd_episode / m65.cmd_replay with (i) a seed guard for the M67 demo seeds (m65's own guard
     admits only its dev gate / check seeds) and (ii) one extra phase entry 's3e20' = Stage 3 Easy at a 20k cap,
     planner v3.1, per-episode search ceiling 140,000 decisions incl. the replay (m65's Stage 3 entry is 10k / 80k;
     the worst-case search rule needs >= 87,152 to search at all at a 20k cap). 's1n' is m65's entry unchanged.
     The replay child additionally records, read-only, the student-schema (TSKILL3 v1, 612) features, the wall mask,
     the executed action, the post-step digest and the pre-step alive/invulnerable flags of every decision;
  5. ARM only (CONTROL runs the M63 / M64 path): (a) every aux minibatch of 64 = 32 states drawn by the CONTROL rule
     (numpy default_rng([p, j]) as M61) from the CONTROL buffer + 32 drawn uniformly without replacement from the v4
     demo buffer (all decisions of every replay-passed demo, both stages pooled; label = v4's executed action;
     numpy default_rng([p, j, 67])); CE over the 64 (mask-invalid labels excluded, e17 rule);
     (b) each rollout episode (warm-up included) starts from a v4 demo state with probability 0.5: numpy
     default_rng([p, j, 670]) draws u (every reset), and if u < 0.5 a demo of the phase's stage (uniform over the
     replay-passed demos in seed order) and a start decision s uniform in [0, min(demo length, training cap) - 300]
     (the training cap bounds the brief's "demo length - 300": Stage 3 trains at 10k, so later starts would truncate
     during the prefix). The demo's action prefix is stepped with fixed actions in the training env (charged as
     decisions, no learning, every prefix post state checked against the demo's replay trace, fail closed), then the
     student plays to death / cap. The training seed of that episode index is drawn but not played (arms stay paired
     by episode index);
  6. validation selection (both arms): per candidate the final model is whichever of {phase index 5, phase index 11}
     has the higher validation score = Stage 3 val mean S (10k, S = 10,000 if truncated) + 1,000 x Stage 1 Normal val
     clears (20k); tie -> phase 11.

Checkpoints (preregistered; the supervisor reviews each from the committed files):
  CP1 (run 1): preregistration -> 40 v4 demos -> demo buffer (sha256) -> demo-prefix check on 20 cut points (10 per
    stage, random.Random(6767)) through the training env -> smoke chain (Stage 3 Easy warm-up 1,024 + 1,024 PPO, then
    Stage 1 Normal 2,048 PPO, Adam restored; parent 48500; smoke seeds 47900+) both arms twice identical.
    PASS iff replay pass >= 38/40 demos; v4 deaths <= 0.25 per demo episode on each stage; Stage 3 demo mean alive
    >= 10,000 frames; prefix check 20/20; smoke twice identical in both arms. Budget <= 4.0M, <= 3 h.
  CP2 (run 2): both arms, phase indices 0-5 (warm-up + 6 PPO phases); validation of all 6 at phase index 5; commit
    model + Adam state + cp2.json. PASS iff ARM val score >= 1.03 x CONTROL val score (arm means) or ARM Normal val
    clears >= CONTROL + 2 (of 12); and no lineage collapsed (val Stage 3 mean S >= 0.80 x its parent's on the same
    val seeds, each of the 6 children). Budget <= 4.0M, <= 3.5 h.
  CP3 (run 3): phase indices 6-11, validation at 11, selection, primary dev evaluation, cards, result. Budget <= 4.0M.
  Total <= 12M decisions, <= 4 worker runs, <= 2.5 days.

Final criteria (brief verbatim; component verdicts):
  Stage 3: SUPPORTED iff ARM arm-mean S16 >= 1.10 x CONTROL arm-mean S16 and >= 1.10 x the parents' arm-mean S16
    (M63 committed: 6,736.625 / 7,302.9375 / 6,225.375 -> 6,754.979; 1.10 x = 7,430.477) and ARM > CONTROL on >= 2/3
    lineages. FALSIFIED iff ARM <= 1.02 x CONTROL or ARM < parents (6,754.979). Else INDETERMINATE.
  Normal: SUPPORTED iff ARM sum C_N >= CONTROL sum C_N + 5 and ARM sum C_N >= 34/48 and ARM sum D_N <= 0.85 x 94
    (79.9). FALSIFIED iff ARM sum C_N <= CONTROL sum C_N or ARM sum C_N <= 29. Else INDETERMINATE.
  Guard (both): ARM Stage 1 Easy sum C_E >= 45/48 and sum D_E <= 30; Bombs 0; fatal outward 0; difficulty checked
    every step. A guard failure turns a SUPPORTED component into INDETERMINATE. Any incomplete candidate ->
    INDETERMINATE. A G6 stop -> INDETERMINATE (or FALSIFIED if the final criteria can no longer be met).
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
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m61_stage3_ppo as m61  # noqa: E402
import m65_teacher_v4 as m65  # noqa: E402
from m58_oracle_relabel import sha256, write_gz, read_gz, committed_sha, _lib, _env  # noqa: E402

M61_SHA256 = '2cadecdeec48659cdcd467a8d1674dc467f5f88e4ae43f1413ab17cbd1fc36f9'   # = M63 / M64 pin
M65_SHA256 = '93ccb7d126be93ca81ac0321afc1498ad84c41dd28cb2b0d6df59aabe89ea03c'   # = M65 T-201 / T-202
PREREGISTRATION = 'T-20261128-203'
PREREG_MARK = 'M67 preregistration'
TASK_ID, EXPERIMENT = 'M67', 'E30'
ARMS = ('ctrl', 'v4')
PARENTS = [48500, 48600, 48700]
EVIDENCE = HERE / 'evidence'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = EVIDENCE / 'm67_v4_demo_ppo_20261204'
M63_DIR = EVIDENCE / 'm63_e28r_replicate_20261203'
M64_DIR = EVIDENCE / 'm64_e29_normal_ppo_20261203'
EASY, NORMAL = 1, 2
STAGE_DIFF = {3: EASY, 1: NORMAL}
DEMO_PHASE_OF_STAGE = {3: 's3e20', 1: 's1n'}
STAGE_OF_DEMO_PHASE = {'s3e20': 3, 's1n': 1}
DEMO_SEEDS = {'s3e20': list(range(96000, 96020)), 's1n': list(range(96100, 96120))}
VAL_SEEDS = {3: list(range(96200, 96204)), 1: list(range(96300, 96304))}
BLOCK = {48500: 97000, 48600: 90000, 48700: 91000}
# The brief's suggested 98000+ / 99000+ blocks were scanned first: 10 integers under seed-named keys of
# m37_teacher_policy_20261130/result.json (arm keys 's1_m36seeds_m0' / '_m3': decision counts 98010-99336) fell inside
# them -> by the brief's rule the next free blocks were taken (90000+ / 91000+; 0 overlaps), recorded in checks/.
REJECTED_BLOCKS = [(98000, 98999), (99000, 99999)]
NEW_BLOCKS = [(96000, 96019), (96100, 96119), (96200, 96203), (96300, 96303), (97000, 97999), (90000, 90999),
              (91000, 91999), (95100, 95100)]
CHECK_DEMO = ('s1n', 95100)          # pre-preregistration pipeline check (v4 Stage 1 Normal episode + replay recorder)
# every block used before M67 (brief 2026-12-04 "Used seed blocks"); the M61 driver's own list is a subset
USED_BLOCKS = [(42152, 42167), (43000, 43099), (44000, 44015), (47000, 47999), (50500, 58799), (60500, 69499),
               (70500, 83199), (86100, 88199), (93100, 94099), (95000, 95001)]
FORBIDDEN_RANGES = list(m61.FORBIDDEN_RANGES) + [(60500, 69699), (70500, 83199), (86100, 88199), (93100, 94099),
                                                 (44000, 44015), (95000, 95001), (96000, 96399)]
TORCH_SEED_OFFSET = 3_000_000
DEMO_PHASES = {'s1n': dict(m65.PHASES['s1n']),
               's3e20': {'stage': 3, 'difficulty': EASY, 'cap': 20_000, 'planner': 'v31', 'ceil': 140_000}}
DEMO_START_P, DEMO_TAIL = 0.5, 300
AUX_HALF = 32
PREFIX_N_PER_STAGE, PREFIX_RNG_SEED = 10, 6767
CARD_DEMOS_PER_STAGE, CARD_STATES_PER_DEMO, CARD_SEED = 5, 10, 6767
CARD_WORST_PER_STATE = 2 * 120
SMOKE_PARENT = 48500
SMOKE_STEPS, SMOKE_WARMUP = 2048, 1024
SMOKE_CHAIN = ((0, 3, SMOKE_STEPS, SMOKE_WARMUP), (1, 1, SMOKE_STEPS, 0))   # (process j, stage, steps, warm-up)
CP1_HARD_STOP, TOTAL_BUDGET = 4_000_000, 12_000_000
CP1_REPLAY_MIN, CP1_DEATHS_PER_EP_MAX, CP1_S3_MEAN_ALIVE_MIN = 38, Fraction(1, 4), 10_000
CP2_RATIO, CP2_CLEARS_PLUS, CP2_COLLAPSE = Fraction(103, 100), 2, Fraction(80, 100)
VAL_CLEAR_WEIGHT = 1000
PARENT_S16 = {48500: Fraction('6736.625'), 48600: Fraction('7302.9375'), 48700: Fraction('6225.375')}
PARENT_S16_ARM = sum(PARENT_S16.values(), Fraction(0)) / 3            # 6,754.979166...
S3_SUPPORT_RATIO, S3_FALSIFY_RATIO = Fraction(110, 100), Fraction(102, 100)
N_PLUS, N_MIN_CLEARS, N_PARENT_CLEARS, N_PARENT_DEATHS, N_DEATH_RATIO = 5, 34, 29, 94, Fraction(85, 100)
E_GUARD_C, E_GUARD_D = 45, 30
JOB_TIMEOUT_S = 2 * 3600
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
CURRENT = {'stage': None, 'difficulty': None}


def cand(p, arm='ctrl'):
    return f'm67_{arm}_of_{p}'


def parent_model(p):
    return M63_DIR / f'e28r_s3ppo_of_{p}' / 'model.pt'


def parent_sha(p):
    return committed_sha(M63_DIR, f'e28r_s3ppo_of_{p}/model.pt')


def m61_file_ok():
    return sha256(pathlib.Path(m61.__file__)) == M61_SHA256


def m65_file_ok():
    return sha256(pathlib.Path(m65.__file__)) == M65_SHA256


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs) if xs else None


def preregistered():
    if not LEDGER.exists():
        return False
    for line in LEDGER.read_text(encoding='utf-8').splitlines():
        e = json.loads(line)
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK):
            return True
    return False


# ------------------------------------------------------------------ pure helpers (tested)
def stage_difficulty(stage):
    return STAGE_DIFF[int(stage)]


def actual_torch_seed(p, j, offset=TORCH_SEED_OFFSET):
    return 100 * p + j + offset


def block_of(p):
    return (BLOCK[p], BLOCK[p] + 999)


def overlaps(a, b):
    return not (a[1] < b[0] or b[1] < a[0])


def seed_audit():
    """Every new M67 block disjoint from every used block, from the sealed / dev seeds and from each other."""
    for blk in NEW_BLOCKS:
        if any(overlaps(blk, u) for u in USED_BLOCKS):
            raise ValueError(f'{blk} overlaps a used block')
    for i, x in enumerate(NEW_BLOCKS):
        for y in NEW_BLOCKS[i + 1:]:
            if overlaps(x, y):
                raise ValueError(f'{x} and {y} overlap')
    for p in PARENTS:
        if block_of(p) not in NEW_BLOCKS:
            raise ValueError('rollout block not declared')
    for ph, seeds in DEMO_SEEDS.items():
        if not any(b[0] <= min(seeds) and max(seeds) <= b[1] for b in NEW_BLOCKS):
            raise ValueError(f'demo seeds of {ph} outside the declared blocks')
    return {'new_blocks': NEW_BLOCKS, 'used_blocks': USED_BLOCKS, 'pass': True}


def start_range(n_actions, stage):
    """Inclusive range of the demo start decision: [0, min(demo length, training cap) - 300]."""
    hi = min(int(n_actions), m61.TRAIN_CAP[int(stage)]) - DEMO_TAIL
    if hi < 0:
        raise ValueError('demo shorter than the 300-decision tail')
    return 0, hi


def draw_start(rng, demos, stage, force=False):
    """One reset: (demo index, start) or None. u is drawn at every reset; demo and start only on a demo start."""
    u = float(rng.random())
    if not (force or u < DEMO_START_P):
        return u, None
    i = int(rng.integers(len(demos)))
    lo, hi = start_range(len(demos[i]['actions']), stage)
    return u, (i, int(rng.integers(lo, hi + 1)))


def deaths_ok(deaths, episodes):
    return episodes > 0 and Fraction(deaths, episodes) <= CP1_DEATHS_PER_EP_MAX


def cp1_pass(demo_recs, prefix_rows, smoke):
    """demo_recs: {phase: [{'seed', 'replay_pass', 'deaths', 'alive_frames'} or None for a failed / skipped job]}."""
    out = {}
    passed = {ph: [r for r in recs if r and r['replay_pass']] for ph, recs in demo_recs.items()}
    n_pass = sum(len(v) for v in passed.values())
    out['replay_pass'] = n_pass
    out['replay_pass_ok'] = n_pass >= CP1_REPLAY_MIN
    out['deaths_per_episode'] = {ph: (float(Fraction(sum(r['deaths'] for r in v), len(v))) if v else None)
                                 for ph, v in passed.items()}
    out['deaths_ok'] = all(deaths_ok(sum(r['deaths'] for r in v), len(v)) for v in passed.values())
    s3 = passed.get('s3e20', [])
    out['stage3_mean_alive'] = float(Fraction(sum(r['alive_frames'] for r in s3), len(s3))) if s3 else None
    out['stage3_mean_alive_ok'] = bool(s3) and Fraction(sum(r['alive_frames'] for r in s3), len(s3)) >= CP1_S3_MEAN_ALIVE_MIN
    out['prefix_equal'] = sum(1 for r in prefix_rows if r.get('equal'))
    out['prefix_total'] = len(prefix_rows)
    out['prefix_ok'] = out['prefix_total'] == 2 * PREFIX_N_PER_STAGE and out['prefix_equal'] == out['prefix_total']
    out['smoke_ok'] = bool(smoke.get('ctrl', {}).get('pass') and smoke.get('v4', {}).get('pass'))
    out['pass'] = bool(out['replay_pass_ok'] and out['deaths_ok'] and out['stage3_mean_alive_ok'] and out['prefix_ok']
                       and out['smoke_ok'])
    return out


def val_score(s3_mean, normal_clears):
    return Fraction(s3_mean) + VAL_CLEAR_WEIGHT * int(normal_clears)


def select_phase(score5, score11):
    """Checkpoint selection: the higher validation score; tie -> phase index 11."""
    return 5 if Fraction(score5) > Fraction(score11) else 11


def cp2_pass(arm_scores, ctrl_scores, arm_clears, ctrl_clears, child_val_s3, parent_val_s3):
    """arm_scores / ctrl_scores: {p: val score}; *_clears: {p: Normal val clears (of 4)}; child_val_s3:
    {(arm, p): val Stage 3 mean S}; parent_val_s3: {p: parent's val Stage 3 mean S on the same seeds}."""
    am = sum(map(Fraction, arm_scores.values()), Fraction(0)) / len(arm_scores)
    cm = sum(map(Fraction, ctrl_scores.values()), Fraction(0)) / len(ctrl_scores)
    signal = am >= CP2_RATIO * cm or sum(arm_clears.values()) >= sum(ctrl_clears.values()) + CP2_CLEARS_PLUS
    collapsed = [f'{a}_{p}' for (a, p), v in child_val_s3.items() if Fraction(v) < CP2_COLLAPSE * Fraction(parent_val_s3[p])]
    return {'arm_mean_val_score': float(am), 'ctrl_mean_val_score': float(cm), 'ratio': float(am / cm) if cm else None,
            'arm_normal_val_clears': sum(arm_clears.values()), 'ctrl_normal_val_clears': sum(ctrl_clears.values()),
            'signal_ok': bool(signal), 'collapsed': collapsed, 'pass': bool(signal and not collapsed)}


def verdict_stage3(arm_s16, ctrl_s16, complete=True, guard_ok=True):
    """arm_s16 / ctrl_s16: {p: Fraction S16}."""
    if not complete or len(arm_s16) != 3 or len(ctrl_s16) != 3:
        return 'INDETERMINATE', {'reason': 'incomplete'}
    a = sum(arm_s16.values(), Fraction(0)) / 3
    c = sum(ctrl_s16.values(), Fraction(0)) / 3
    better = sum(arm_s16[p] > ctrl_s16[p] for p in arm_s16)
    ev = {'arm_mean_S16': float(a), 'ctrl_mean_S16': float(c), 'parents_mean_S16': float(PARENT_S16_ARM),
          'ratio_vs_ctrl': float(a / c), 'ratio_vs_parents': float(a / PARENT_S16_ARM), 'arm_gt_ctrl_lineages': better}
    if a <= S3_FALSIFY_RATIO * c or a < PARENT_S16_ARM:
        return 'FALSIFIED', ev
    if a >= S3_SUPPORT_RATIO * c and a >= S3_SUPPORT_RATIO * PARENT_S16_ARM and better >= 2:
        return ('SUPPORTED' if guard_ok else 'INDETERMINATE'), dict(ev, guard_ok=guard_ok)
    return 'INDETERMINATE', ev


def verdict_normal(arm_c, ctrl_c, arm_d, complete=True, guard_ok=True):
    """arm_c / ctrl_c: sum of Normal clears over the 3 lineages (of 48); arm_d: ARM sum of Normal deaths."""
    if not complete:
        return 'INDETERMINATE', {'reason': 'incomplete'}
    ev = {'arm_sum_C_N': arm_c, 'ctrl_sum_C_N': ctrl_c, 'arm_sum_D_N': arm_d,
          'death_limit': float(N_DEATH_RATIO * N_PARENT_DEATHS)}
    if arm_c <= ctrl_c or arm_c <= N_PARENT_CLEARS:
        return 'FALSIFIED', ev
    if arm_c >= ctrl_c + N_PLUS and arm_c >= N_MIN_CLEARS and arm_d <= N_DEATH_RATIO * N_PARENT_DEATHS:
        return ('SUPPORTED' if guard_ok else 'INDETERMINATE'), dict(ev, guard_ok=guard_ok)
    return 'INDETERMINATE', ev


def guard_ok(sum_ce, sum_de, bombs, fatal_outward, difficulty_ok):
    return bool(sum_ce >= E_GUARD_C and sum_de <= E_GUARD_D and bombs == 0 and fatal_outward == 0 and difficulty_ok)


def prefix_cuts(passed, seed=PREFIX_RNG_SEED, n=PREFIX_N_PER_STAGE):
    """passed: {phase: [(demo seed, n_actions)] in seed order} -> [(phase, demo seed, start)], n per stage."""
    rng = random.Random(seed)
    out = []
    for ph in ('s3e20', 's1n'):
        demos = passed[ph]
        for _ in range(n):
            ds, na = demos[rng.randrange(len(demos))]
            lo, hi = start_range(na, STAGE_OF_DEMO_PHASE[ph])
            out.append((ph, ds, rng.randint(lo, hi)))
    return out


def card_pick(passed, alive_vul, seed=CARD_SEED):
    """passed: {phase: [demo seed]}; alive_vul: {(phase, seed): [bool per decision]} -> {(phase, seed): [k]}."""
    rng = random.Random(seed)
    out = {}
    for ph in ('s3e20', 's1n'):
        ds = sorted(rng.sample(passed[ph], min(CARD_DEMOS_PER_STAGE, len(passed[ph]))))
        for s in ds:
            pool = [k for k, ok in enumerate(alive_vul[(ph, s)]) if ok]
            out[(ph, s)] = sorted(rng.sample(pool, min(CARD_STATES_PER_DEMO, len(pool))))
    return out


def _ints(x):
    if isinstance(x, bool):
        return
    if isinstance(x, int):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _ints(v)
    elif isinstance(x, list):
        for v in x:
            yield from _ints(v)


def evidence_seed_scan(root=EVIDENCE, blocks=tuple(NEW_BLOCKS), skip_prefix='m67_'):
    """Every integer stored under a seed-named key in every evidence *.json / *.jsonl (M64 check e) must lie outside
    the new M67 blocks."""
    import m64_e29_normal_ppo as m64
    hits, files, n = [], 0, 0
    for q in sorted(pathlib.Path(root).rglob('*')):
        if q.suffix not in ('.json', '.jsonl') or not q.is_file() or q.relative_to(root).parts[0].startswith(skip_prefix):
            continue
        files += 1
        try:
            text = q.read_text()
            objs = [json.loads(text)] if q.suffix == '.json' else [json.loads(l) for l in text.splitlines() if l.strip()]
        except (ValueError, UnicodeDecodeError):
            continue
        for o in objs:
            for v in m64._seed_values(o):
                n += 1
                if any(lo <= v <= hi for lo, hi in blocks):
                    hits.append([str(q.relative_to(root)), v])
    return {'files_scanned': files, 'seed_integers_scanned': n, 'overlaps': hits[:50], 'n_overlaps': len(hits),
            'pass': not hits}


# ------------------------------------------------------------------ v4 demos (m65 unchanged + seed guard + 20k Stage 3)
def _demo_guard(a):
    if (a.phase, int(a.seed)) == CHECK_DEMO:
        return
    if not preregistered():
        sys.exit('M67 demos need the M67 preregistration in the ledger')
    if a.phase not in DEMO_SEEDS or int(a.seed) not in DEMO_SEEDS[a.phase]:
        sys.exit(f'seed {a.seed} is not an M67 demo seed of {a.phase}')


def _m65_setup():
    if not m65_file_ok():
        raise SystemExit('m65_teacher_v4.py differs from the pinned M65 driver (sha256) -- refusing to run')
    m65.PHASES['s3e20'] = dict(DEMO_PHASES['s3e20'])
    if m65.PHASES['s1n'] != DEMO_PHASES['s1n']:
        raise SystemExit('m65 s1n phase entry changed')
    m65._guard = _demo_guard


def cmd_demo_episode(a):
    _m65_setup()
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, phase=a.phase, seed=a.seed,
                            out_prefix=a.out_prefix, base_only=False, record_prefixes=False)
    return m65.cmd_episode(ns)


def cmd_demo_replay(a):
    """m65.cmd_replay unchanged, in a process that also records (read-only) per decision: TSKILL3 v1 features and the
    wall mask of the pre-step state, the executed action, the post-step digest, pre-step alive / invulnerable."""
    import numpy as np
    _m65_setup()
    import m54_stage3_curriculum as m54
    m54._install()
    from native_rl import torch_ppo
    from native_rl.ppo_v2 import movement_action_mask
    base = torch_ppo.TaiseiEnv
    X, M, Y, D, AV, cur = [], [], [], [], [], {}

    class Recorder(base):
        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            cur['obs'] = obs
            return obs, info

        def step(self, action):
            o = cur['obs']
            if isinstance(action, (tuple, list)):
                if int(action[1]) != 0:
                    raise RuntimeError('skill used in a v4 replay')
                move = int(action[0])
            else:
                move = int(action)          # torch_ppo.evaluate with a planner steps with the int movement action
            X.append(torch_ppo.skill_features(o))
            M.append(movement_action_mask(o))
            Y.append(move)
            AV.append(bool(o['skill_state'][0]) and not bool(o['player'][7]))
            out = super().step(action)
            D.append(int(out[4]['digest']))
            cur['obs'] = out[0]
            return out
    torch_ppo.TaiseiEnv = Recorder
    prefix = str(a.out_prefix)
    fout = str(a.features_out)
    pathlib.Path(fout).parent.mkdir(parents=True, exist_ok=True)
    orig_exit = os._exit

    def _exit(code):
        if code == 0:
            Xa = np.asarray(X, np.float32)
            Ma = np.asarray(M, bool)
            Ya = np.asarray(Y, np.int8)
            np.savez_compressed(fout + '.features.npz', X=Xa, M=Ma, Y=Ya, digest=np.asarray(D, np.uint64),
                                alive_vul=np.asarray(AV, bool))
            import hashlib
            acts = read_gz(prefix + '.actions.jsonl.gz')[0]['actions']
            rec = {'decisions': len(Ya), 'actions_equal': [int(x) for x in Ya] == [int(x) for x in acts],
                   'X_sha256': hashlib.sha256(Xa.tobytes()).hexdigest(),
                   'M_sha256': hashlib.sha256(Ma.tobytes()).hexdigest(),
                   'Y_sha256': hashlib.sha256(Ya.tobytes()).hexdigest(),
                   'label_mask_invalid': int((~Ma[np.arange(len(Ya)), Ya.astype(np.int64)]).sum()) if len(Ya) else 0,
                   'tskill3_cache_misses': __import__('e23_tskill3_aux')._T3.misses}
            pathlib.Path(prefix + '.features.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
        orig_exit(code)
    os._exit = _exit
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, phase=a.phase, seed=a.seed,
                            out_prefix=a.out_prefix, base_only=False)
    return m65.cmd_replay(ns)


def load_demo(prefix):
    """Committed demo: actions + compact replay trace rows [logical_frame, x, y, alive, deaths, action, invul_pre]."""
    acts = read_gz(str(prefix) + '.actions.jsonl.gz')[0]['actions']
    trace = read_gz(str(prefix) + '.replay_trace.jsonl.gz')
    if len(trace) != len(acts) or any(int(t[5]) != int(x) for t, x in zip(trace, acts)):
        raise RuntimeError(f'demo {prefix}: trace / actions disagree')
    return {'actions': [int(x) for x in acts], 'trace': trace}


def demo_list(demo_dir, stage):
    """Replay-passed demos of a stage in seed order (from the committed demo_buffer.json)."""
    meta = json.loads((pathlib.Path(demo_dir) / 'demo_buffer.json').read_text())
    ph = DEMO_PHASE_OF_STAGE[int(stage)]
    out = []
    for r in meta['demos']:
        if r['phase'] == ph:
            d = load_demo(pathlib.Path(demo_dir) / 'demos' / ph / str(r['seed']))
            d.update(seed=r['seed'], phase=ph, buffer_offset=r['offset'])
            out.append(d)
    return out


def view_after(obs, info):
    v = m65.view(obs)
    v['alive'] = bool(info.get('player_alive_after', v['alive']))
    return [v['logical_frame'], v['player_x'], v['player_y'], v['alive'], v['deaths']]


def trace_row(t):
    return [int(t[0]), float(t[1]), float(t[2]), bool(t[3]), int(t[4])]


# ------------------------------------------------------------------ env stack of a training process (both arms)
def install_difficulty_check(cdir, phase, stage, d):
    """M56 / M64 method: State.difficulty (pre-step snapshot env.prev[0]) == d and stage_id == stage at every reset and
    pre-step state (demo prefixes included), else fail closed; per-phase log written just before os._exit."""
    m61._install()
    from native_rl import torch_ppo
    base = torch_ppo.TaiseiEnv
    st = {'phase': phase, 'stage': stage, 'configured_difficulty': d, 'resets': 0, 'pre_step_states_checked': 0,
          'reported': set(), 'stage_ids': set()}

    class DifficultyCheckEnv(base):
        def reset(self, *args, **kw):
            out = super().reset(*args, **kw)
            s0 = self.prev[0]
            st['resets'] += 1
            st['reported'].add(int(s0.difficulty))
            st['stage_ids'].add(int(s0.stage_id))
            if int(s0.difficulty) != d or int(s0.stage_id) != stage:
                raise RuntimeError(f'simulator reports difficulty {s0.difficulty} stage {s0.stage_id}, configured {d}')
            return out

        def step(self, action):
            s0 = self.prev[0]
            if int(s0.difficulty) != d or int(s0.stage_id) != stage:
                raise RuntimeError('reported difficulty / stage changed during training')
            st['pre_step_states_checked'] += 1
            st['reported'].add(int(s0.difficulty))
            return super().step(action)
    torch_ppo.TaiseiEnv = DifficultyCheckEnv
    EXIT_HOOKS.append(lambda: _write_json(pathlib.Path(cdir) / 'difficulty' / f'phase{phase}.json',
                                          dict(st, reported=sorted(st['reported']), stage_ids=sorted(st['stage_ids']),
                                               field='taisei_ffi.State.difficulty (pre-step snapshot env.prev[0])')))


def make_demo_start_env(base, demos, rng, stage, log, force_first=False, forced=None):
    """Reset hook of the ARM: with probability 0.5 (draw_start) the episode starts from a demo state; the demo's
    action prefix is stepped with fixed actions through the full env stack (TSKILL3, difficulty check) and every
    prefix post state is checked against the demo's replay trace. forced = (demo index, start) for the prefix check."""
    counter = {'n': 0}

    class DemoStartEnv(base):
        def reset(self, *args, **kw):
            req = kw.get('seed', args[0] if args else None)
            n = counter['n']
            counter['n'] += 1
            if forced is not None:
                u, pick = None, forced
            else:
                u, pick = draw_start(rng, demos, stage, force=force_first and n == 0)
            if pick is None:
                log.append({'episode_index': n, 'requested_seed': req, 'u': u, 'demo_start': False})
                return super().reset(*args, **kw)
            i, s = pick
            d = demos[i]
            obs, info = super().reset(seed=d['seed'])
            t0 = time.time()
            for k in range(s):
                obs, _, term, trunc, inf = super().step((d['actions'][k], 0))
                if view_after(obs, inf) != trace_row(d['trace'][k]):
                    raise RuntimeError(f'demo prefix mismatch: demo {d["seed"]} decision {k}')
                if term or trunc:
                    raise RuntimeError('episode ended inside a demo prefix')
            log.append({'episode_index': n, 'requested_seed': req, 'u': u, 'demo_start': True, 'demo_seed': d['seed'],
                        'demo_phase': d['phase'], 'start': s, 'prefix_decisions': s,
                        'prefix_wall_s': round(time.time() - t0, 2)})
            return obs, dict(info, demo_start=True, demo_seed=d['seed'], demo_start_decision=s)
    return DemoStartEnv


class DemoBuffer:
    """The v4 demo buffer (work-dir .npy files, memory-mapped; checked against the committed sha256)."""

    def __init__(self, work_prefix):
        import numpy as np
        self.np = np
        self.X = np.load(str(work_prefix) + '.X.npy', mmap_mode='r')
        self.M = np.load(str(work_prefix) + '.M.npy', mmap_mode='r')
        self.Y = np.load(str(work_prefix) + '.Y.npy', mmap_mode='r')

    def __len__(self):
        return len(self.Y)


def mixed_aux_factory_builder(demo, drng, telem):
    """Replacement of e17.aux_loss_factory in the ARM process: 32 CONTROL-buffer states (CONTROL rng) + 32 demo
    states (demo rng), one CE over the valid labels of the 64 (e17 rule: mask-invalid labels excluded)."""
    def factory(buf, rng, lam=1.0, batch=64):
        import numpy as np
        import torch
        from native_rl.ppo_v2 import apply_movement_mask
        if batch != 2 * AUX_HALF:
            raise RuntimeError('aux batch must be 64')

        def fn(model):
            n = len(buf)
            parts = []
            if n:
                ix = rng.choice(n, size=min(AUX_HALF, n), replace=False)
                parts.append((buf.X[ix], buf.M[ix], buf.Y[ix], np.zeros(len(ix), bool)))
            jx = np.sort(drng.choice(len(demo), size=AUX_HALF, replace=False))
            parts.append((np.asarray(demo.X[jx]), np.asarray(demo.M[jx]), np.asarray(demo.Y[jx]).astype(np.int64),
                          np.ones(len(jx), bool)))
            X = np.concatenate([p[0] for p in parts])
            M = np.concatenate([p[1] for p in parts])
            y = np.concatenate([p[2] for p in parts]).astype(np.int64)
            src = np.concatenate([p[3] for p in parts])
            valid = M[np.arange(len(y)), y]
            excl = int((~valid).sum())
            telem['calls'] += 1
            telem['demo_drawn'] += int(src.sum())
            telem['ctrl_drawn'] += int((~src).sum())
            if not valid.any():
                return None, {'n': 0, 'excluded_masked_label': excl}
            x = torch.as_tensor(X[valid])
            logits = apply_movement_mask(model(x)[0], M[valid].tolist())
            yt = torch.as_tensor(y[valid])
            loss = torch.nn.functional.cross_entropy(logits, yt)
            hit = (logits.argmax(dim=1) == yt).float()
            sv = torch.as_tensor(src[valid])
            acc = float(hit.mean())
            acc_demo = float(hit[sv].mean()) if bool(sv.any()) else None
            acc_ctrl = float(hit[~sv].mean()) if bool((~sv).any()) else None
            return lam * loss, {'n': int(valid.sum()), 'loss': float(loss.detach()), 'accuracy': acc,
                                'accuracy_demo': acc_demo, 'accuracy_ctrl': acc_ctrl, 'excluded_masked_label': excl,
                                'n_demo': int(sv.sum())}
        return fn
    return factory


EXIT_HOOKS = []


def _write_json(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True, default=float) + '\n')


def _install_exit_hooks():
    orig = os._exit

    def _exit(code):
        if code == 0:
            for h in EXIT_HOOKS:
                h()
        orig(code)
    os._exit = _exit


def _cfg(a, stage, cap):
    """Replaces m61._cfg (difficulty hard-coded 1): Stage 3 -> Easy, Stage 1 -> Normal, passed explicitly."""
    from native_rl.env import EnvConfig, REWARD_PRESETS
    d = CURRENT['difficulty']
    if d != stage_difficulty(stage) or stage != CURRENT['stage']:
        raise RuntimeError(f'M67 config mismatch (stage {stage}, difficulty {d})')
    return EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=stage, difficulty=d,
                     practice=False, max_frames=cap, **REWARD_PRESETS['v2.1'])


def apply():
    if not m61_file_ok():
        raise SystemExit('m61_stage3_ppo.py differs from the pinned M61 driver (sha256) -- refusing to run')
    m61.BLOCK = dict(BLOCK)
    m61.FORBIDDEN_RANGES = list(FORBIDDEN_RANGES)
    m61.PREREGISTRATION, m61.TASK_ID, m61.EXPERIMENT = PREREGISTRATION, TASK_ID, EXPERIMENT
    m61.parent_model = parent_model
    m61.parent_sha = parent_sha
    m61._cfg = _cfg
    m61.ME = list(ME)
    m61.HARD_STOP_TOTAL = TOTAL_BUDGET


def install_seed_offset(cdir, phase):
    """M63 / M64 wrapper around native_rl.torch_ppo.train: seed -> seed + 3,000,000 (both arms); logged."""
    from native_rl import torch_ppo
    orig = torch_ppo.train

    def train(cfg, **kw):
        s = int(kw['seed']) + TORCH_SEED_OFFSET
        pathlib.Path(cdir).mkdir(parents=True, exist_ok=True)
        with open(pathlib.Path(cdir) / 'torch_seeds.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps({'phase': phase, 'm61_formula_seed': int(kw['seed']), 'offset': TORCH_SEED_OFFSET,
                                'torch_seed': s, 'stage': CURRENT['stage'], 'difficulty': CURRENT['difficulty'],
                                'cfg_difficulty': int(cfg.difficulty), 'cfg_stage': int(cfg.stage_id)},
                               sort_keys=True) + '\n')
        if int(cfg.difficulty) != CURRENT['difficulty'] or int(cfg.stage_id) != CURRENT['stage']:
            raise RuntimeError('training EnvConfig difficulty / stage mismatch')
        return orig(cfg, **dict(kw, seed=s))
    torch_ppo.train = train


def _pop(argv, key, default=None, flag=False):
    if key not in argv:
        return default
    i = argv.index(key)
    if flag:
        argv.pop(i)
        return True
    v = argv[i + 1]
    del argv[i:i + 2]
    return v


def cmd_phase_child(argv):
    """One training process (m61.cmd_phase) of arm ctrl / v4."""
    import numpy as np
    argv = list(argv)
    arm = _pop(argv, '--arm')
    demo_dir = _pop(argv, '--demo-dir')
    demo_buf = _pop(argv, '--demo-buffer')
    force_first = _pop(argv, '--force-first-demo-start', flag=True) or False
    if arm not in ARMS:
        sys.exit('--arm ctrl|v4 required')
    cdir = argv[argv.index('--cdir') + 1]
    j = int(argv[argv.index('--phase') + 1])
    p = int(argv[argv.index('--parent') + 1])
    stage = int(argv[argv.index('--smoke-stage') + 1]) if '--smoke-stage' in argv else m61.phase_stage(j)
    d = stage_difficulty(stage)
    CURRENT.update(stage=stage, difficulty=d)
    install_difficulty_check(cdir, j, stage, d)
    meta = {'arm': arm, 'phase': j, 'parent': p, 'stage': stage, 'difficulty': d}
    if arm == 'v4':
        from native_rl import torch_ppo
        import e17_ppo_aux_oracle as e17
        if not demo_dir or not demo_buf:
            sys.exit('the v4 arm needs --demo-dir and --demo-buffer')
        bmeta = json.loads((pathlib.Path(demo_dir) / 'demo_buffer.json').read_text())
        demo = DemoBuffer(demo_buf)
        import hashlib
        for k in ('X', 'M', 'Y'):
            arr = np.ascontiguousarray(getattr(demo, k))
            if hashlib.sha256(arr.tobytes()).hexdigest() != bmeta['sha256'][k]:
                sys.exit(f'demo buffer {k} sha256 mismatch')
        demos = demo_list(demo_dir, stage)
        starts = []
        torch_ppo.TaiseiEnv = make_demo_start_env(torch_ppo.TaiseiEnv, demos, np.random.default_rng([p, j, 670]),
                                                  stage, starts, force_first=force_first)
        telem = {'calls': 0, 'demo_drawn': 0, 'ctrl_drawn': 0}
        e17.aux_loss_factory = mixed_aux_factory_builder(demo, np.random.default_rng([p, j, 67]), telem)
        meta.update(demo_buffer_states=len(demo), demos_of_stage=[x['seed'] for x in demos],
                    force_first_demo_start=bool(force_first))
        EXIT_HOOKS.append(lambda: write_gz(pathlib.Path(cdir) / 'demo_starts' / f'phase{j}.jsonl.gz', starts))
        EXIT_HOOKS.append(lambda: _write_json(pathlib.Path(cdir) / 'aux_mix' / f'phase{j}.json',
                                              dict(telem, **meta, demo_starts=sum(r['demo_start'] for r in starts),
                                                   episodes=len(starts),
                                                   prefix_decisions=sum(r.get('prefix_decisions', 0) for r in starts))))
        (pathlib.Path(cdir) / 'demo_starts').mkdir(parents=True, exist_ok=True)
    EXIT_HOOKS.append(lambda: _write_json(pathlib.Path(cdir) / 'm67_phase_meta' / f'phase{j}.json', meta))
    install_seed_offset(cdir, j)
    _install_exit_hooks()
    return m61.main(argv)


# ------------------------------------------------------------------ child: demo-prefix check (CP1)
def cmd_prefix_check(a):
    """Reset through the ARM's DemoStartEnv forced to (demo, start) in the training env stack of that stage; every
    prefix post state is compared inside the env (fail closed); here also the TSKILL3 features + wall mask of the
    start state vs the demo-buffer row of the same decision."""
    import numpy as np
    stage = STAGE_OF_DEMO_PHASE[a.phase]
    d = stage_difficulty(stage)
    CURRENT.update(stage=stage, difficulty=d)
    m61._single_thread()
    install_difficulty_check(a.out_prefix + '_diff', 0, stage, d)
    from native_rl import torch_ppo
    from native_rl.ppo_v2 import movement_action_mask
    demos = demo_list(a.demo_dir, stage)
    idx = [x['seed'] for x in demos].index(int(a.seed))
    log = []
    torch_ppo.TaiseiEnv = make_demo_start_env(torch_ppo.TaiseiEnv, demos, None, stage, log, forced=(idx, int(a.start)))
    cfg = _cfg(a, stage, m61.TRAIN_CAP[stage])
    buf = DemoBuffer(a.demo_buffer)
    row = demos[idx]['buffer_offset'] + int(a.start)
    t0 = time.time()
    with torch_ppo.TaiseiEnv(cfg) as env:
        obs, info = env.reset(seed=BLOCK[SMOKE_PARENT])
        f = torch_ppo.skill_features(obs)
        m = movement_action_mask(obs)
        feat_equal = bool(np.array_equal(np.asarray(f, np.float32), np.asarray(buf.X[row])))
        mask_equal = bool(np.array_equal(np.asarray(m, bool), np.asarray(buf.M[row])))
        lf = int(obs['logical_frame'])
    exp_lf = int(demos[idx]['trace'][int(a.start) - 1][0]) if int(a.start) > 0 else None
    rec = {'phase': a.phase, 'seed': int(a.seed), 'start': int(a.start), 'prefix_rows_checked': int(a.start),
           'logical_frame_at_start': lf, 'expected_logical_frame': exp_lf,
           'features_equal_buffer_row': feat_equal, 'mask_equal_buffer_row': mask_equal,
           'equal': bool(feat_equal and mask_equal and (exp_lf is None or lf == exp_lf)), 'decisions': int(a.start),
           'wall_s': round(time.time() - t0, 1), 'log': log}
    print(json.dumps(rec, sort_keys=True), flush=True)
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ child: demo card labels (report only)
def cmd_card_label(a):
    import oracle_lookahead as ol
    import e13b_bestof_relabel as e13b
    ph = DEMO_PHASES[a.phase]
    ol.TASK = dict(ol.TASK, stage_id=ph['stage'], difficulty=ph['difficulty'], max_frames=ph['cap'])
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, seed=a.seed, replay=a.replay,
                            targets=a.targets, out=a.out, full_scores=False)
    return e13b.cmd_label(ns)


# ------------------------------------------------------------------ orchestration (CP1)
class Budget:
    def __init__(self, path, base, limit):
        self.path, self.lock, self.limit = pathlib.Path(path), threading.Lock(), limit
        self.meta = json.loads(self.path.read_text()) if self.path.exists() else {
            'checks_decisions': base, 'charged': {}, 'reserved': {}, 'jobs': []}
        self.meta['reserved'] = {}

    def total(self):
        return self.meta['checks_decisions'] + sum(self.meta['charged'].values()) + sum(self.meta['reserved'].values())

    def reserve(self, key, worst):
        with self.lock:
            if self.total() + worst > self.limit:
                return False
            self.meta['reserved'][key] = worst
            return True

    def settle(self, key, used, job):
        with self.lock:
            self.meta['reserved'].pop(key, None)
            self.meta['charged'][key] = self.meta['charged'].get(key, 0) + int(used)
            self.meta['jobs'].append(job)
            self.write()

    def note(self, job):
        with self.lock:
            self.meta['jobs'].append(job)
            self.write()

    def write(self):
        self.path.write_text(json.dumps(self.meta, indent=1, sort_keys=True) + '\n')


def _sh(a):
    return _env(a.nothreads_shim)


def _run(cmd, log, env=None):
    import m58_oracle_relabel as m58
    return m58._run(cmd, str(log), env=env or _env(), timeout=JOB_TIMEOUT_S)


def _last_json(log):
    lines = [l for l in pathlib.Path(log).read_text().splitlines() if l.startswith('{')]
    return json.loads(lines[-1]) if lines else None


def demo_job(a, bud, ph, seed):
    out = pathlib.Path(a.out_dir) / 'demos' / ph
    out.mkdir(parents=True, exist_ok=True)
    pre = out / str(seed)
    key = f'demo_{ph}_{seed}'
    if pathlib.Path(str(pre) + '.replay_check.json').exists() and pathlib.Path(str(pre) + '.features.json').exists():
        return
    ceil = DEMO_PHASES[ph]['ceil']
    if not bud.reserve(key, ceil):
        bud.note({'job': key, 'skipped': 'hard_stop'})
        return
    t0 = time.time()
    lib = _lib(a)
    rc1, w1 = _run(ME + ['demo-episode', *lib, '--phase', ph, '--seed', str(seed), '--out-prefix', str(pre)],
                   str(pre) + '.episode.log', env=_sh(a))
    rc2, w2 = (None, 0)
    if rc1 == 0:
        rc2, w2 = _run(ME + ['demo-replay', *lib, '--phase', ph, '--seed', str(seed), '--out-prefix', str(pre),
                             '--features-out', str(features_prefix(a.work_dir, ph, seed))], str(pre) + '.replay.log')
    ok = rc1 == 0 and rc2 == 0
    used = ceil
    if ok:
        rec = json.loads(pathlib.Path(str(pre) + '.v4.json').read_text())
        chk = json.loads(pathlib.Path(str(pre) + '.replay_check.json').read_text())
        used = rec['charged'] + chk['decisions']
        for s in ('.episode.log', '.replay.log'):
            pathlib.Path(str(pre) + s).unlink()
    bud.settle(key, used, {'job': key, 'rc_episode': rc1, 'rc_replay': rc2, 'wall_s': round(time.time() - t0, 1),
                           'episode_wall_s': w1, 'replay_wall_s': w2, 'decisions': used})
    print(f'{time.strftime("%H:%M:%S")} {key} rc {rc1}/{rc2} used {used} total {bud.total()}', flush=True)


def rebuild_job(a, bud, p, it):
    d = pathlib.Path(a.work_dir) / 'rebuild' / str(p)
    d.mkdir(parents=True, exist_ok=True)
    key = f'rebuild_{p}_it{it}'
    if (d / f'it{it}.summary.json').exists():
        return
    if not bud.reserve(key, m61.M54_STEPS):
        bud.note({'job': key, 'skipped': 'hard_stop'})
        return
    rc, wall = _run(ME + ['rebuild', *_lib(a), '--parent', str(p), '--it', str(it), '--out', str(d / f'it{it}')],
                    d / f'it{it}.log')
    bud.settle(key, m61.M54_STEPS, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': m61.M54_STEPS})


def features_prefix(work, ph, seed):
    """Recorded TSKILL3 features live in the work dir (~6-11 MB per demo compressed; not committed): the committed
    <demo>.features.json holds their sha256; a later run re-records them with the demo-replay child (deterministic
    re-simulation of the committed actions) and checks the sha256 (fail closed)."""
    return pathlib.Path(work) / 'features' / ph / str(seed)


def _demo_record(out, ph, seed):
    pre = pathlib.Path(out) / 'demos' / ph / str(seed)
    try:
        chk = json.loads(pathlib.Path(str(pre) + '.replay_check.json').read_text())
        rec = json.loads(pathlib.Path(str(pre) + '.v4.json').read_text())
        rep = read_gz(str(pre) + '.report.jsonl.gz')[0]
        feat = json.loads(pathlib.Path(str(pre) + '.features.json').read_text())
    except FileNotFoundError:
        return None
    ev = rec['events']
    return {'seed': seed, 'replay_pass': bool(chk['pass'] and feat['actions_equal'] and feat['tskill3_cache_misses'] == 0),
            'replay_check_pass': chk['pass'], 'features_actions_equal': feat['actions_equal'],
            'won': rep['won'], 'cleared': rep['cleared'], 'deaths': rep['deaths'], 'alive_frames': rep['alive_frames'],
            'frames': rep['frames'], 'truncated': bool(rep['truncated']), 'bombs_used': rep['bombs_used'],
            'bomb_attempts': rep['bomb_attempts'], 'decisions': feat['decisions'], 'backtracks': rec['backtracks'],
            'search_stop': rec['search_stop'], 'hits_seen': len(ev), 'hits_accepted': sum(1 for e in ev if e['trapped']),
            'resolved_by_k': {str(k): sum(1 for e in ev if e['resolved_k'] == k) for k in m65.K_LIST},
            'charged': rec['charged'] + chk['decisions'], 'episode_wall_s': rec['wall_s'],
            'difficulty_values': chk['difficulty_values'], 'label_mask_invalid': feat['label_mask_invalid'],
            'features_sha256': {k: feat[f'{k}_sha256'] for k in ('X', 'M', 'Y')}}


def assemble_buffer(out, work, seeds=None):
    """Concatenate the recorded features of every replay-passed demo (Stage 3 then Stage 1, seed order) into the work
    dir .npy buffer; commit demo_buffer.json with per-demo offsets and the sha256 of X / M / Y."""
    import numpy as np
    import hashlib
    out, work = pathlib.Path(out), pathlib.Path(work)
    demos, Xs, Ms, Ys, off = [], [], [], [], 0
    seeds = seeds or DEMO_SEEDS
    for ph in ('s3e20', 's1n'):
        for s in seeds.get(ph, []):
            r = _demo_record(out, ph, s)
            if r is None or not r['replay_pass']:
                continue
            z = np.load(str(features_prefix(work, ph, s)) + '.features.npz')
            n = len(z['Y'])
            demos.append({'phase': ph, 'seed': s, 'offset': off, 'n': n})
            Xs.append(z['X'])
            Ms.append(z['M'])
            Ys.append(z['Y'].astype(np.int64))
            off += n
    X, M, Y = np.concatenate(Xs), np.concatenate(Ms), np.concatenate(Ys)
    np.save(work / 'demo_buffer.X.npy', X)
    np.save(work / 'demo_buffer.M.npy', M)
    np.save(work / 'demo_buffer.Y.npy', Y)
    meta = {'demos': demos, 'states': int(len(Y)),
            'states_by_phase': {ph: sum(d['n'] for d in demos if d['phase'] == ph) for ph in ('s3e20', 's1n')},
            'sha256': {'X': hashlib.sha256(X.tobytes()).hexdigest(), 'M': hashlib.sha256(M.tobytes()).hexdigest(),
                       'Y': hashlib.sha256(Y.tobytes()).hexdigest()},
            'dtype': {'X': 'float32 [N, 612] TSKILL3 v1', 'M': 'bool [N, 18] wall mask', 'Y': 'int64 v4 action'},
            'label_mask_invalid': int((~M[np.arange(len(Y)), Y]).sum()),
            'action_histogram': np.bincount(Y, minlength=18).tolist(),
            'rebuild': 'np.concatenate of the X, M, Y recorded by the demo-replay child (work dir features/<phase>/'
                       '<seed>.features.npz; per-demo sha256 in demos/<phase>/<seed>.features.json) in this order'}
    (out / 'demo_buffer.json').write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    return meta


def prefix_job(a, bud, ph, seed, start, sub='cp1'):
    out = pathlib.Path(a.out_dir) / sub / 'prefix'
    out.mkdir(parents=True, exist_ok=True)
    pre = out / f'{ph}_{seed}_{start}'
    key = f'prefix_{ph}_{seed}_{start}'
    if not bud.reserve(key, start):
        bud.note({'job': key, 'skipped': 'hard_stop'})
        return None
    rc, wall = _run(ME + ['prefix-check', *_lib(a), '--phase', ph, '--seed', str(seed), '--start', str(start),
                          '--demo-dir', a.out_dir, '--demo-buffer', str(pathlib.Path(a.work_dir) / 'demo_buffer'),
                          '--out-prefix', str(pre)], str(pre) + '.log')
    rec = _last_json(str(pre) + '.log') if rc == 0 else None
    shutil.rmtree(str(pre) + '_diff', ignore_errors=True)
    bud.settle(key, start, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': start})
    if rec is None:
        return {'phase': ph, 'seed': seed, 'start': start, 'equal': False, 'rc': rc}
    pathlib.Path(str(pre) + '.log').unlink()
    rec.pop('log', None)
    return rec


def smoke_chain(a, bud, arm, tag):
    """CP1 smoke: parent 48500, smoke seeds 47900+, process 0 = Stage 3 Easy (1,024 warm-up + 1,024 PPO, fresh Adam),
    process 1 = Stage 1 Normal (2,048 PPO, Adam restored). ARM: the first episode of each process is forced to a demo
    start (smoke only, so the path is exercised)."""
    work = pathlib.Path(a.work_dir) / f'smoke_{arm}_{tag}'
    cdir = pathlib.Path(a.out_dir) / 'cp1' / f'smoke_{arm}_{tag}'
    for d in (work, cdir):
        if d.exists():
            shutil.rmtree(d)
    work.mkdir(parents=True)
    res = {}
    for j, stage, steps, warm in SMOKE_CHAIN:
        key = f'smoke_{arm}_{tag}_p{j}'
        worst = steps + (m61.TRAIN_CAP[stage] - DEMO_TAIL if arm == 'v4' else 0)
        if not bud.reserve(key, worst):
            bud.note({'job': key, 'skipped': 'hard_stop'})
            res[f'phase{j}'] = {'rc': None, 'skipped': True}
            return res
        cmd = m61._phase_cmd(a, SMOKE_PARENT, j, work, cdir, smoke=(stage, steps, warm)) + ['--arm', arm]
        if arm == 'v4':
            cmd += ['--demo-dir', a.out_dir, '--demo-buffer', str(pathlib.Path(a.work_dir) / 'demo_buffer'),
                    '--force-first-demo-start']
        rc, wall = _run(cmd, work / f'phase{j}.log')
        used = steps
        mix = cdir / 'aux_mix' / f'phase{j}.json'
        if mix.exists():
            used += json.loads(mix.read_text())['prefix_decisions']
        bud.settle(key, used if rc == 0 else worst, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': used})
        res[f'phase{j}'] = {'rc': rc, 'wall_s': wall, 'decisions': used}
        if rc != 0:
            return res
    return res


def smoke_compare(a, arm):
    out = pathlib.Path(a.out_dir) / 'cp1'
    work = pathlib.Path(a.work_dir)

    def steps(tag, j):
        return read_gz(out / f'smoke_{arm}_{tag}' / 'steps' / f'phase{j}.steps.jsonl.gz')

    def train(tag, j):
        return [json.loads(l) for l in (work / f'smoke_{arm}_{tag}' / f'train_phase{j}.jsonl').read_text().splitlines()]
    r = {}
    try:
        r['identical_step_logs'] = {f'phase{j}': steps('A', j) == steps('B', j) for j in (0, 1)}
        r['identical_train_logs'] = {f'phase{j}': train('A', j) == train('B', j) for j in (0, 1)}
        r['identical_final_model'] = sha256(work / f'smoke_{arm}_A' / 'model_phase1.pt') == sha256(
            work / f'smoke_{arm}_B' / 'model_phase1.pt')
        dif = [json.loads((out / f'smoke_{arm}_A' / 'difficulty' / f'phase{j}.json').read_text()) for j in (0, 1)]
        difB = [json.loads((out / f'smoke_{arm}_B' / 'difficulty' / f'phase{j}.json').read_text()) for j in (0, 1)]
        r['difficulty_reported'] = [x['reported'] for x in dif]
        r['stage_ids'] = [x['stage_ids'] for x in dif]
        ph = [json.loads(l) for l in (out / f'smoke_{arm}_A' / 'phases.jsonl').read_text().splitlines()]
        seeds = [json.loads(l) for l in (out / f'smoke_{arm}_A' / 'torch_seeds.jsonl').read_text().splitlines()]
        r['torch_seeds'] = [s['torch_seed'] for s in seeds]
        r['phase0_init_sha256_is_parent'] = ph[0]['init_sha256'] == parent_sha(SMOKE_PARENT)
        r['phase1_adam'] = ph[1]['adam']
        r['phase0_critic_only_updates'] = sum(bool(x.get('critic_only')) for x in train('A', 0))
        r['decisions_per_s'] = {f'phase{j}': ph[j]['decisions_per_s'] for j in (0, 1)}
        r['tskill3_cache_misses'] = [x['tskill3_cache_misses'] for x in ph]
        r['game_seeds'] = [ph[j]['game_seeds'] for j in (0, 1)]
        ok = (all(r['identical_step_logs'].values()) and all(r['identical_train_logs'].values())
              and r['identical_final_model'] and r['difficulty_reported'] == [[EASY], [NORMAL]]
              and [x['reported'] for x in difB] == [[EASY], [NORMAL]] and r['stage_ids'] == [[3], [1]]
              and r['torch_seeds'] == [actual_torch_seed(SMOKE_PARENT, 0), actual_torch_seed(SMOKE_PARENT, 1)]
              and r['phase0_init_sha256_is_parent'] and r['phase1_adam'] == 'restored from the previous phase'
              and r['phase0_critic_only_updates'] == SMOKE_WARMUP // m61.ROLLOUT
              and all(m == 0 for m in r['tskill3_cache_misses'])
              and all(m61.SMOKE_BLOCK[0] <= s <= m61.SMOKE_BLOCK[1] for g in r['game_seeds'] for s in g))
        if arm == 'v4':
            mixA = [json.loads((out / 'smoke_v4_A' / 'aux_mix' / f'phase{j}.json').read_text()) for j in (0, 1)]
            mixB = [json.loads((out / 'smoke_v4_B' / 'aux_mix' / f'phase{j}.json').read_text()) for j in (0, 1)]
            stA = [read_gz(out / 'smoke_v4_A' / 'demo_starts' / f'phase{j}.jsonl.gz') for j in (0, 1)]
            stB = [read_gz(out / 'smoke_v4_B' / 'demo_starts' / f'phase{j}.jsonl.gz') for j in (0, 1)]
            strip = [[{k: v for k, v in x.items() if k != 'prefix_wall_s'} for x in s] for s in (stA + stB)]
            r['identical_demo_starts'] = strip[:2] == strip[2:]
            r['identical_aux_mix'] = mixA == mixB
            r['aux_mix'] = mixA
            r['demo_starts'] = [[{k: v for k, v in x.items() if k != 'prefix_wall_s'} for x in s] for s in stA]
            r['demo_start_exercised'] = all(s and s[0]['demo_start'] for s in stA)
            r['demo_samples_drawn'] = all(m['demo_drawn'] > 0 for m in mixA)
            r['pre_step_states_vs_steps_plus_prefix'] = [
                dif[j]['pre_step_states_checked'] == SMOKE_STEPS + mixA[j]['prefix_decisions'] for j in (0, 1)]
            ok = ok and r['identical_demo_starts'] and r['identical_aux_mix'] and r['demo_start_exercised'] and \
                r['demo_samples_drawn'] and all(r['pre_step_states_vs_steps_plus_prefix'])
        else:
            r['no_demo_files'] = not (out / 'smoke_ctrl_A' / 'demo_starts').exists()
            r['pre_step_states_eq_steps'] = [d['pre_step_states_checked'] == SMOKE_STEPS for d in dif]
            ok = ok and r['no_demo_files'] and all(r['pre_step_states_eq_steps'])
        r['pass'] = bool(ok)
    except (FileNotFoundError, IndexError, KeyError, ValueError) as exc:
        r['pass'], r['error'] = False, repr(exc)
    return r


def card_job(a, bud, ph, seed, ks):
    """Report only: M25_BESTOF_H120 lazy query of v4's executed action at sampled demo states (e13b path, forks)."""
    cd = pathlib.Path(a.out_dir) / 'cp1' / 'card'
    cd.mkdir(parents=True, exist_ok=True)
    import numpy as np
    z = np.load(str(features_prefix(a.work_dir, ph, seed)) + '.features.npz')
    acts = read_gz(pathlib.Path(a.out_dir) / 'demos' / ph / f'{seed}.actions.jsonl.gz')[0]['actions']
    upto = max(ks) + 1
    worst = upto + len(ks) * CARD_WORST_PER_STATE
    key = f'card_{ph}_{seed}'
    if not bud.reserve(key, worst):
        bud.note({'job': key, 'skipped': 'hard_stop'})
        return
    rp, tf, lp = cd / f'{ph}_{seed}.replay.jsonl.gz', cd / f'{ph}_{seed}.targets.json', cd / f'{ph}_{seed}.labels.jsonl.gz'
    write_gz(rp, [{'k': k, 'move': int(acts[k]), 'digest_after': int(z['digest'][k])} for k in range(upto)])
    tf.write_text(json.dumps({str(k): {'query': [int(acts[k])]} for k in ks}) + '\n')
    rc, wall = _run(ME + ['card-label', *_lib(a), '--phase', ph, '--seed', str(seed), '--replay', str(rp),
                          '--targets', str(tf), '--out', str(lp)], cd / f'{ph}_{seed}.log', env=_sh(a))
    ok = rc == 0 and lp.exists()
    used = (upto + sum(r['frames'] for r in read_gz(lp))) if ok else worst
    if ok:
        (cd / f'{ph}_{seed}.log').unlink()
        rp.unlink()
    bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': used})


def cmd_scan(a):
    """Before the preregistration: seed audit of the new blocks + evidence / ledger scan (0 decisions)."""
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    led = [json.loads(l) for l in LEDGER.read_text().splitlines()]
    led_hits = []
    import m64_e29_normal_ppo as m64
    for e in led:
        for v in m64._seed_values(e):
            if any(lo <= v <= hi for lo, hi in NEW_BLOCKS):
                led_hits.append([e['event_id'], v])
    res = {'seed_audit': seed_audit(), 'evidence_seed_scan': evidence_seed_scan(), 'ledger_seed_hits': led_hits,
           'm61_sha256_ok': m61_file_ok(), 'm65_sha256_ok': m65_file_ok(),
           'parent_sha256_ok': {str(p): sha256(parent_model(p)) == parent_sha(p) for p in PARENTS},
           'parents_s16_from_m63': {str(p): float(PARENT_S16[p]) for p in PARENTS},
           'parents_s16_arm_mean': float(PARENT_S16_ARM), 'decisions': 0,
           'rejected_blocks': {'blocks': REJECTED_BLOCKS,
                               'scan': evidence_seed_scan(blocks=tuple(REJECTED_BLOCKS)),
                               'note': 'brief-suggested 98000+ / 99000+ overlapped seed-keyed integers (M37 arm keys '
                                       'named "...seeds..." holding decision counts); next free blocks taken'}}
    m63 = json.loads((M63_DIR / 'result.json').read_text())
    res['parents_s16_matches_m63_result'] = all(
        Fraction(str(m63['candidates'][f'e28r_s3ppo_of_{p}']['S16'])) == PARENT_S16[p] for p in PARENTS)
    m64r = json.loads((M64_DIR / 'result.json').read_text())
    pn = m64r['parents']
    res['parents_normal_from_m64'] = {
        'C_N': sum(pn[f'parent_{p}']['eval_normal']['clears'] for p in PARENTS),
        'D_N': sum(pn[f'parent_{p}']['eval_normal']['deaths'] for p in PARENTS)}
    res['pass'] = bool(res['seed_audit']['pass'] and res['evidence_seed_scan']['pass'] and not led_hits
                       and res['m61_sha256_ok'] and res['m65_sha256_ok'] and all(res['parent_sha256_ok'].values())
                       and res['parents_s16_matches_m63_result']
                       and res['parents_normal_from_m64'] == {'C_N': N_PARENT_CLEARS, 'D_N': N_PARENT_DEATHS})
    _write_json(out / 'seed_scan.json', res)
    print(json.dumps({k: v for k, v in res.items() if k != 'evidence_seed_scan'} |
                     {'evidence_files': res['evidence_seed_scan']['files_scanned'],
                      'evidence_overlaps': res['evidence_seed_scan']['n_overlaps']}, indent=1, default=float))
    return 0 if res['pass'] else 1


def cmd_checks(a):
    """Before the preregistration: (a) seed scan (cmd_scan); (b) pipeline check on check seed 95100 (not a demo or
    training seed): one v4 Stage 1 Normal episode through m65 + the replay recorder, a one-demo buffer, and 3 demo-prefix
    checks through the ARM reset hook (features of the start state vs the buffer row)."""
    rc = cmd_scan(a)
    chk = pathlib.Path(a.out_dir) / 'checks'
    b = argparse.Namespace(**dict(vars(a), out_dir=str(chk), work_dir=str(pathlib.Path(a.work_dir) / 'check')))
    pathlib.Path(b.work_dir).mkdir(parents=True, exist_ok=True)
    bud = Budget(chk / 'budget.json', 0, 200_000)
    ph, seed = CHECK_DEMO
    demo_job(b, bud, ph, seed)
    r = _demo_record(chk, ph, seed)
    res = {'demo': r, 'prefix': []}
    if r and r['replay_pass']:
        bmeta = assemble_buffer(chk, b.work_dir, {ph: [seed]})
        res['buffer'] = {k: v for k, v in bmeta.items() if k != 'demos'}
        rng = random.Random(9595)
        lo, hi = start_range(r['decisions'], 1)
        for st in sorted([0, hi] + [rng.randint(lo, hi)]):
            res['prefix'].append(prefix_job(b, bud, ph, seed, st, sub='prefix_check'))
    res['decisions'] = sum(bud.meta['charged'].values())
    res['pass'] = bool(rc == 0 and r and r['replay_pass'] and len(res['prefix']) == 3
                       and all(x and x.get('equal') for x in res['prefix']))
    _write_json(chk / 'checks.json', res)
    print(json.dumps({'pass': res['pass'], 'decisions': res['decisions'], 'demo': r, 'prefix': res['prefix']},
                     indent=1, default=float))
    return 0 if res['pass'] else 1


def cmd_cp1(a):
    if not preregistered():
        sys.exit('CP1 needs the M67 preregistration in the ledger')
    apply()                                    # m61.ME -> this file (the smoke's phase children)
    from concurrent.futures import ThreadPoolExecutor
    out, work = pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    (out / 'cp1').mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    bud = Budget(out / 'cp1' / 'budget.json', 0, CP1_HARD_STOP)
    t0 = time.time()
    meta = {'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'provenance': {'library_sha256': sha256(a.library), 'nothreads_shim_sha256': sha256(a.nothreads_shim),
                           'python': sys.version.split()[0], 'm61_sha256': M61_SHA256, 'm65_sha256': M65_SHA256}}
    import torch
    meta['provenance']['torch'] = torch.__version__
    # (1) M54 aux rebuild of the smoke parent + 40 v4 demos (2 processes)
    jobs = [('rebuild', SMOKE_PARENT, it) for it in range(m61.M54_ITERS)]
    jobs += [('demo', 's3e20', s) for s in DEMO_SEEDS['s3e20']] + [('demo', 's1n', s) for s in DEMO_SEEDS['s1n']]

    def one(j):
        if j[0] == 'rebuild':
            rebuild_job(a, bud, j[1], j[2])
        else:
            demo_job(a, bud, j[1], j[2])
    with ThreadPoolExecutor(a.nproc) as ex:
        list(ex.map(one, jobs))
    meta['demos_finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    recs = {ph: [_demo_record(out, ph, s) for s in DEMO_SEEDS[ph]] for ph in DEMO_SEEDS}
    passed = {ph: [r for r in v if r and r['replay_pass']] for ph, v in recs.items()}
    # (2) demo buffer
    bmeta = assemble_buffer(out, work) if all(passed.values()) else None
    # (3) demo-prefix check (20 cut points)
    prefix_rows = []
    if bmeta:
        cuts = prefix_cuts({ph: [(r['seed'], r['decisions']) for r in v] for ph, v in passed.items()})
        with ThreadPoolExecutor(a.nproc) as ex:
            prefix_rows = [r for r in ex.map(lambda c: prefix_job(a, bud, *c), cuts) if r is not None]
    # (4) smoke chains, both arms twice
    smoke = {}
    okp, _ = m61.rebuild_ok(work, SMOKE_PARENT)
    if bmeta and okp:
        with ThreadPoolExecutor(a.nproc) as ex:
            runs = dict(zip([(arm, tag) for arm in ARMS for tag in ('A', 'B')],
                            ex.map(lambda x: smoke_chain(a, bud, *x), [(arm, tag) for arm in ARMS for tag in ('A', 'B')])))
        for arm in ARMS:
            smoke[arm] = dict(smoke_compare(a, arm), runs={t: runs[(arm, t)] for t in ('A', 'B')})
    meta['rebuild_ok_smoke_parent'] = okp
    # (5) report-only demo card
    if bmeta:
        av = {}
        for ph, v in passed.items():
            for r in v:
                import numpy as np
                av[(ph, r['seed'])] = np.load(str(features_prefix(work, ph, r['seed'])) + '.features.npz')['alive_vul'].tolist()
        picks = card_pick({ph: [r['seed'] for r in v] for ph, v in passed.items()}, av)
        _write_json(out / 'cp1' / 'card' / 'sample.json', {f'{ph}_{s}': ks for (ph, s), ks in picks.items()})
        with ThreadPoolExecutor(a.nproc) as ex:
            list(ex.map(lambda x: card_job(a, bud, x[0][0], x[0][1], x[1]), sorted(picks.items())))
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta['wall_s'] = round(time.time() - t0, 1)
    _write_json(out / 'cp1' / 'run_meta.json', meta)
    _write_json(out / 'cp1' / 'prefix_check.json', {'rows': prefix_rows})
    _write_json(out / 'cp1' / 'smoke.json', smoke)
    return cp1_finalize(out)


def death_decisions(out, ph, seed):
    """Decision indices whose post state has more deaths than the pre state (replay trace; report only)."""
    t = read_gz(pathlib.Path(out) / 'demos' / ph / f'{seed}.replay_trace.jsonl.gz')
    prev, outl = 0, []
    for i, r in enumerate(t):
        if int(r[4]) > prev:
            outl.append(i)
        prev = int(r[4])
    return outl


def cmd_cp1_smoke(a):
    """Infrastructure re-run of CP1 step (4) only (added after the first CP1 pass): there the orchestrator had not
    called apply(), so m61._phase_cmd launched m61_stage3_ppo.py itself, which refused the wrapper's --arm argument
    at argument parsing (rc 2, no native process, 0 decisions; the 4 processes were charged their reserved worst
    case). Same smoke_chain / smoke_compare code, same budget file and hard stop; then cp1_finalize."""
    if not preregistered():
        sys.exit('CP1 needs the M67 preregistration in the ledger')
    apply()
    from concurrent.futures import ThreadPoolExecutor
    out = pathlib.Path(a.out_dir)
    bud = Budget(out / 'cp1' / 'budget.json', 0, CP1_HARD_STOP)
    meta = json.loads((out / 'cp1' / 'run_meta.json').read_text())
    t0 = time.time()
    okp, _ = m61.rebuild_ok(a.work_dir, SMOKE_PARENT)
    if not okp or not (pathlib.Path(a.work_dir) / 'demo_buffer.X.npy').exists():
        sys.exit('smoke prerequisites missing')
    keys = [(arm, tag) for arm in ARMS for tag in ('A', 'B')]
    with ThreadPoolExecutor(a.nproc) as ex:
        runs = dict(zip(keys, ex.map(lambda x: smoke_chain(a, bud, *x), keys)))
    smoke = {arm: dict(smoke_compare(a, arm), runs={t: runs[(arm, t)] for t in ('A', 'B')}) for arm in ARMS}
    meta.setdefault('reruns', []).append({
        'what': 'CP1 step 4 (smoke) re-run: first pass exited at argument parsing (m61.ME not patched in the '
                'orchestrator; rc 2, 0 native decisions, reserved worst case charged)',
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t0)), 'wall_s': round(time.time() - t0, 1)})
    _write_json(out / 'cp1' / 'run_meta.json', meta)
    _write_json(out / 'cp1' / 'smoke.json', smoke)
    return cp1_finalize(out)


def demo_card(out, res):
    """DATASET_CARD of the v4 demo buffer (strategy section 6)."""
    out = pathlib.Path(out)
    rows = {'s3e20': [], 's1n': []}
    cd = out / 'cp1' / 'card'
    missing = 0
    if (cd / 'sample.json').exists():
        for key, ks in json.loads((cd / 'sample.json').read_text()).items():
            ph, s = key.rsplit('_', 1)
            lp = cd / f'{ph}_{s}.labels.jsonl.gz'
            if not lp.exists():
                missing += 1
                continue
            acts = read_gz(out / 'demos' / ph / f'{s}.actions.jsonl.gz')[0]['actions']
            for r in read_gz(lp):
                rows[ph].append({'label': int(acts[r['k']]), 'q': r['query']})

    def fatal(rs):
        den = [r for r in rs if r['q']['nonempty']]
        x = sum(not r['q']['alive'][str(r['label'])] for r in den)
        return {'sampled': len(rs), 'nonempty_safe_set': len(den), 'fatal': x, 'rate': x / len(den) if den else None}
    b = json.loads((out / 'demo_buffer.json').read_text()) if (out / 'demo_buffer.json').exists() else None
    return {
        'name': 'm67_v4_demo_buffer', 'task': TASK_ID, 'preregistration': PREREGISTRATION,
        'dataset': 'teacher-v4 demonstrations (m65_teacher_v4.py unchanged: base planner + oracle hit-backtracking) on '
                   'fresh M67 training seeds; student-schema (TSKILL3 v1, 612) features recorded read-only in the '
                   'from-scratch replay process; label = v4 executed action',
        'purpose': 'M67 ARM: (a) half of every aux-CE minibatch, (b) rollout start states',
        'source_policies': {'s3e20': 'v3.1 base (fd_nomove) + backtracking, Stage 3 Easy, 20k cap, search ceiling 140k',
                            's1n': 'v3-m3 base + backtracking, Stage 1 Normal, 20k cap, search ceiling 100k (m65)'},
        'game_seeds': {'stage3_easy': DEMO_SEEDS['s3e20'], 'stage1_normal': DEMO_SEEDS['s1n'], 'dev': [], 'sealed': []},
        'episodes_in_buffer': len(b['demos']) if b else 0, 'states': b['states'] if b else 0,
        'states_by_phase': b['states_by_phase'] if b else None, 'sha256': b['sha256'] if b else None,
        'action_histogram': b['action_histogram'] if b else None,
        'stay_share': (b['action_histogram'][0] + b['action_histogram'][9]) / b['states'] if b else None,
        'labels_mask_invalid': b['label_mask_invalid'] if b else None,
        'replay': 'every demo counted only if m65.cmd_replay reproduced every post state and the report; the '
                  'recorded actions equal the committed action sequence',
        'oracle_fatal_label_rate_sample': {
            'oracle': 'M25_BESTOF_H120 (e13b lazy query of the v4 action; continuations {E2 teacher, E13 student})',
            'label_jobs_missing': missing, 'stage3_easy': fatal(rows['s3e20']), 'stage1_normal': fatal(rows['s1n']),
            'sampling': f'{CARD_DEMOS_PER_STAGE} demos per stage x {CARD_STATES_PER_DEMO} pre-step-alive vulnerable '
                        f'states, random.Random({CARD_SEED}); report only'},
        'known_defects': [
            'Privileged teacher (simulator forks); demonstrations, not a deployable policy.',
            'Backtracked windows replace the base planner for 8 frames; between hits the label is the base planner.',
            'Non-alive (respawn) and invulnerable states are included (as the CONTROL buffers).',
            'Stage 3 demos run to 20k; states beyond the 10k training / evaluation cap are in the buffer too.'],
        'decisions': res.get('decisions_total')}


def cp1_finalize(out):
    out = pathlib.Path(out)
    recs = {ph: [_demo_record(out, ph, s) for s in DEMO_SEEDS[ph]] for ph in DEMO_SEEDS}
    prefix_rows = json.loads((out / 'cp1' / 'prefix_check.json').read_text())['rows']
    smoke = json.loads((out / 'cp1' / 'smoke.json').read_text())
    bud = json.loads((out / 'cp1' / 'budget.json').read_text())
    res = {'task': TASK_ID, 'checkpoint': 'CP1', 'preregistration': PREREGISTRATION,
           'cp1': cp1_pass(recs, prefix_rows, smoke), 'demos': recs}
    passed = {ph: [r for r in v if r and r['replay_pass']] for ph, v in recs.items()}
    res['report_only'] = {
        'v4_stage3_clears_20k': sum(r['cleared'] for r in passed['s3e20']),
        'v4_stage3_truncated_20k': sum(r['truncated'] for r in passed['s3e20']),
        'v4_normal_clears': sum(r['cleared'] for r in passed['s1n']),
        'deaths': {ph: sum(r['deaths'] for r in v) for ph, v in passed.items()},
        'mean_decisions': {ph: mean(r['decisions'] for r in v) for ph, v in passed.items()},
        'bombs': sum(r['bombs_used'] + r['bomb_attempts'] for v in passed.values() for r in v),
        'hits_seen': sum(r['hits_seen'] for v in passed.values() for r in v),
        'hits_accepted': sum(r['hits_accepted'] for v in passed.values() for r in v),
        'search_stops': {ph: sum(1 for r in v if r['search_stop']) for ph, v in passed.items()},
        'difficulty_values_ok': all(r['difficulty_values'] == [DEMO_PHASES[ph]['difficulty']]
                                    for ph, v in passed.items() for r in v)}
    res['report_only']['death_decisions'] = {
        ph: {str(r['seed']): death_decisions(out, ph, r['seed']) for r in v} for ph, v in passed.items()}
    res['report_only']['deaths_within_first_10000_decisions'] = {
        ph: sum(sum(1 for k in d if k < 10_000) for d in res['report_only']['death_decisions'][ph].values())
        for ph in passed}
    res['report_only']['episodes_deathless_within_first_10000'] = {
        ph: sum(1 for d in res['report_only']['death_decisions'][ph].values() if not any(k < 10_000 for k in d))
        for ph in passed}
    res['report_only']['note_window'] = ('Stage 3 trains and evaluates at a 10k cap; the CP1 deaths criterion counts '
                                         'the whole 20k demo episode (preregistered).')
    res['decisions_total'] = bud['checks_decisions'] + sum(bud['charged'].values())
    res['decisions_by_kind'] = {k: sum(v for kk, v in bud['charged'].items() if kk.startswith(k))
                                for k in ('demo_', 'rebuild_', 'prefix_', 'smoke_', 'card_')}
    res['hard_stop'] = CP1_HARD_STOP
    res['skipped_jobs'] = [j for j in bud['jobs'] if 'skipped' in j]
    res['failed_jobs'] = [j for j in bud['jobs'] if j.get('rc') not in (0, None) or
                          j.get('rc_episode') not in (0, None) or j.get('rc_replay') not in (0, None)]
    res['demo_buffer'] = json.loads((out / 'demo_buffer.json').read_text()) if (out / 'demo_buffer.json').exists() else None
    if res['demo_buffer']:
        res['demo_buffer'] = {k: v for k, v in res['demo_buffer'].items() if k != 'demos'}
    _write_json(out / 'cp1' / 'cp1.json', res)
    (out / 'DATASET_CARD.json').write_text(json.dumps(demo_card(out, res), indent=1, sort_keys=True) + '\n')
    write_manifest(out)
    print(json.dumps({'cp1': res['cp1'], 'decisions_total': res['decisions_total'],
                      'report_only': res['report_only']}, indent=1, default=float))
    return 0


def write_manifest(out, name='SHA256SUMS'):
    out = pathlib.Path(out)
    files = sorted(q for q in out.rglob('*') if q.is_file() and not q.name.startswith('SHA256SUMS'))
    (out / name).write_text(''.join(f'{sha256(q)}  {q.relative_to(out)}\n' for q in files))


def cmd_recompute_cp1(a):
    out = pathlib.Path(a.evidence_dir)
    bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
           if sha256(out / n) != d]
    com = json.loads((out / 'cp1' / 'cp1.json').read_text())
    recs = {ph: [_demo_record(out, ph, s) for s in DEMO_SEEDS[ph]] for ph in DEMO_SEEDS}
    again = cp1_pass(recs, json.loads((out / 'cp1' / 'prefix_check.json').read_text())['rows'],
                     json.loads((out / 'cp1' / 'smoke.json').read_text()))
    same = json.loads(json.dumps(again, default=float)) == com['cp1']
    card = json.loads(json.dumps(demo_card(out, com), sort_keys=True, default=float)) == json.loads(
        (out / 'DATASET_CARD.json').read_text())
    print(json.dumps({'manifest_mismatches': bad, 'cp1_reproduced': same, 'card_reproduced': card,
                      'cp1_pass': again['pass']}))
    return 0 if (same and card and not bad) else 1


# ------------------------------------------------------------------ main
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        sys.exit(__doc__)
    mode = argv[0]
    if mode == 'phase':
        apply()
        return cmd_phase_child(argv)
    if mode == 'rebuild':
        apply()
        return m61.main(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)

    def lib(s):
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
    for name in ('scan', 'checks', 'cp1', 'cp1-smoke'):
        s = sub.add_parser(name)
        lib(s)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--work-dir', required=True)
        s.add_argument('--nothreads-shim', required=True)
        s.add_argument('--nproc', type=int, default=2)
    for name in ('demo-episode', 'demo-replay'):
        s = sub.add_parser(name)
        lib(s)
        s.add_argument('--phase', choices=sorted(DEMO_SEEDS), required=True)
        s.add_argument('--seed', type=int, required=True)
        s.add_argument('--out-prefix', required=True)
        if name == 'demo-replay':
            s.add_argument('--features-out', required=True)
    s = sub.add_parser('prefix-check')
    lib(s)
    s.add_argument('--phase', choices=sorted(DEMO_SEEDS), required=True)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--start', type=int, required=True)
    for k in ('--demo-dir', '--demo-buffer', '--out-prefix'):
        s.add_argument(k, required=True)
    s = sub.add_parser('card-label')
    lib(s)
    s.add_argument('--phase', choices=sorted(DEMO_SEEDS), required=True)
    s.add_argument('--seed', type=int, required=True)
    for k in ('--replay', '--targets', '--out'):
        s.add_argument(k, required=True)
    for name in ('cp1-finalize', 'recompute-cp1'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = ap.parse_args(argv)
    if a.mode in ('prefix-check',):
        apply()
    return {'scan': cmd_scan, 'checks': cmd_checks, 'cp1': cmd_cp1, 'cp1-smoke': cmd_cp1_smoke, 'demo-episode': cmd_demo_episode, 'demo-replay': cmd_demo_replay,
            'prefix-check': cmd_prefix_check, 'card-label': cmd_card_label,
            'cp1-finalize': lambda x: cp1_finalize(x.evidence_dir), 'recompute-cp1': cmd_recompute_cp1}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
