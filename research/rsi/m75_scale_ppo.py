#!/usr/bin/env python3
"""M75 (G6/G7 LONG, lane A): does training budget limit Stage 3 Easy / Stage 1 Normal? The M68 CONTROL anchored-PPO
path continued from M68's committed CONTROL phase-5 states (PPO indices 6, 7, ...) to 10x the E28r PPO budget, against
the matched old-budget start REF = the three verified E28r children.

claude/taisei-rsi-worker-brief-20261209.md section M75 (supervisor Cycle 45 dispatch, lane A).

H75 (brief): every PPO candidate so far used 12 PPO phases x 25,088 decisions (E28r) or less beyond its parent. If
  budget is the limiter, continuing the anchored recipe to 10x that budget raises Stage 3 Easy survival and/or Stage 1
  Normal clears; if the late-phase decline seen in M61/M64/M68 is the limiter, val will flatten or fall.

THIN WRAPPER (like M71b): m68_filtered_demo_ppo.py (sha256 pinned, M68_SHA256) and through it the byte-identical
m67_v4_demo_ppo.py, m61_stage3_ppo.py and m65_teacher_v4.py are imported unchanged (pins checked in every process).
One change = more phases; everything else is the M68 CONTROL path verbatim:
  * Start (matched): M68's committed CONTROL phase-5 checkpoints m68_ctrl_of_<p>/cp2_model_phase5.pt (model + Adam;
    sha256 = M68 cp2.json) = E28r child + critic warm-up + PPO indices 0-5. Continued at indices 6, 7, ... with the M68
    CONTROL phase process (m67.cmd_phase_child --arm ctrl -> m61.cmd_phase): lr 1e-4 with the saved Adam restored
    (init_optimizer=True; torch_ppo fails closed on another lr), gamma .999, GAE .95, entropy .01, aux CE lambda 1,
    aux batch 64, FIFO 200k, labels v3.1 (Stage 3) / v3-m3 (Stage 1), phases alternating Stage 3 Easy (even index) /
    Stage 1 Normal (odd index), caps 10k / 20k, wall mask on, skills NONE, difficulty passed explicitly and checked at
    every reset and pre-step state (fail closed).
  * Rollout seeds: new blocks 104000-104999 (48500), 105000-105999 (48600), 106000-106999 (48700); the episode counter
    restarts at 0 in the new block (state_phase5.json written by this driver with next_episode_index 0).
  * Torch seed of index j >= 6: 100 p + j + 5,000,000 (m67's offset wrapper with its offset set to 5,000,000).
  * Aux buffer (brief: "restore it from committed state if possible"): restored exactly. The buffer at the start of
    index j is the last 200k of [M54 aggregate (6 parts), phases 0..j-1]. M68 did not commit the buffer arrays, but it
    committed every phase's steps log (moves, per-step digests, v3.1 labels) and labels/phase<i>.npz. Restore =
    (a) the M54 aggregate rebuild exactly as M68 did (m61 rebuild child, 6 x 25,000 per lineage, 450,000) and
    (b) a replay of the committed M68 CONTROL phase 0-5 steps logs (175,616 states per lineage) in the training env
    stack (same EnvConfig, TSKILL3 v1 features, wall mask), every per-step digest equal to the committed one (fail
    closed), labels = the committed v3.1 labels (steps log == labels npz, checked). Index 6 therefore starts from the
    same 200k buffer M68's index-6 process would have built.
  * FIFO note (exact, tested): once phases 0..j-1 hold >= 200,000 states (j >= 7: 200,704), no M54 part is in the
    FIFO window, so the phase child drops the M54 parts from the part list (m61.M54_ITERS = 0 inside that process
    only). The buffer contents are identical; this only lets a later session resume without re-running the 450,000-
    decision M54 rebuild. A later session restores the window's phases by replaying this task's committed steps logs.
Validation set V (fixed by the brief): Stage 3 Easy 107000-107007 (10k), Stage 1 Normal 107100-107107 (20k), Stage 1
  Easy guard 107200-107203 (20k); deterministic argmax, mask on, skills NONE, the M68 validation child (m54 episode
  child + M56 difficulty observer) with the stage's difficulty passed explicitly. Val score = mean Stage 3 S over the
  8 + 1,000 x Normal clears (of 8). REF = the 3 verified E28r children (M63 model.pt) on V.
Checkpoints (brief, verbatim; "beyond the E28r children" counts PPO indices; B = 12 phases):
  CP0  prereg -> REF and START on V; one REF episode re-run for determinism. PASS iff complete and the re-run is
       identical (else infra STOP).
  CP1  indices 6-23 -> ARM on V. PASS iff ARM arm-mean val score >= 1.00 x REF arm-mean; each lineage's ARM S3 val mean
       >= 0.80 x its REF; ARM Easy-guard clears >= REF - 2 (of 12); Bombs 0, fatal outward 0.
  CP2  indices 24-47 -> ARM on V. PASS iff ARM val score >= 1.05 x REF and >= 0.97 x ARM at CP1; no collapse (as
       CP1); guard (as CP1).
  CP3  indices 48-107 -> ARM on V (report) -> dev eval of the index-107 models (primary): Stage 3 Easy 16 dev 10k,
       Stage 1 Normal 16 dev 20k, Stage 1 Easy 16 dev 20k -> final criteria (FINAL below). Not coded in this run.
  Self-continue (brief session rule): past a checkpoint only if every condition clears by > 2 % relative, or by >= 1
  count for integer criteria; otherwise stop and wake the supervisor.
Budget: <= 16M decisions in total, <= 4 worker runs, by 2026-12-12 12:00 SGT; jobs <= 6 h, each process < 2 h.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import pathlib
import shutil
import sys
import threading
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m68_filtered_demo_ppo as m68  # noqa: E402
from m58_oracle_relabel import sha256, read_gz, write_gz, committed_sha, _lib, _env  # noqa: E402

m67, m61, m65 = m68.m67, m68.m61, m68.m65
M68_SHA256 = '7211568b5f55832ad8939ad1c4f0e74d4aa65d6766331cc1feec62ceb2c61139'   # = M69 / M71b pin
PREREGISTRATION = 'T-20261128-234'
PREREG_MARK = 'M75 preregistration'
TASK_ID, EXPERIMENT = 'M75', 'E33scale'
PARENTS = [48500, 48600, 48700]
EASY, NORMAL = 1, 2
EVIDENCE = HERE / 'evidence'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
M68_DIR = m68.OUT_DIR
M63_DIR = m67.M63_DIR
OUT_DIR = EVIDENCE / 'm75_scale_ppo_20261209'
BLOCK = {48500: 104000, 48600: 105000, 48700: 106000}
VAL = {'s3e': (3, EASY, list(range(107000, 107008))),
       's1n': (1, NORMAL, list(range(107100, 107108))),
       's1e': (1, EASY, list(range(107200, 107204)))}
LANE_A_RANGE = (104000, 109999)
NEW_BLOCKS = [(104000, 104999), (105000, 105999), (106000, 106999), (107000, 107007), (107100, 107107),
              (107200, 107203)]
TORCH_SEED_OFFSET = 5_000_000
START_INDEX = 6                              # first new PPO index (M68 CONTROL did 0-5)
M68_LAST = 5
CP_LAST = {1: 23, 2: 47, 3: 107}
N_INDICES = CP_LAST[3] + 1                   # 108
RECIPE_LR = 1e-4
VAL_CLEAR_WEIGHT = 1000
CP1_RATIO, COLLAPSE, GUARD_MARGIN = Fraction(1), Fraction(8, 10), 2
CP2_RATIO, CP2_VS_CP1 = Fraction(105, 100), Fraction(97, 100)
UNAMBIGUOUS_REL = Fraction(2, 100)
DETERMINISM_RERUN = ('ref', 48500, 's3e', 107000)
# budget lines (decisions; worst cases include m61.EP_SLACK = 15 per episode)
CHECKS_HARD_STOP = 1_050_000                 # rebuild 450,000 + restore replay 526,848 + smoke 4,096 (+ margin)
CP0_HARD_STOP = 1_950_000                    # 6 models x V worst 320,300 + re-run 10,015 = 1,931,815 (brief <= 1.92M)
CP1_HARD_STOP = 2_350_000                    # train 18 x 25,088 x 3 = 1,354,752 + val 3 x 320,300 (brief 1.4M + 0.96M)
CP2_HARD_STOP = 2_800_000                    # train 24 x 25,088 x 3 = 1,806,336 + val 960,900 (brief 1.81M + 0.96M)
# resume (added in run 2, orchestration only): FIFO-window replay of a lineage's committed steps logs, charged to the
# line it serves (prereg budget text) but held to its own hard stop, since the CP2 / CP3 hard stops count train + val
RESUME_HARD_STOP = 650_000                   # 3 lineages x 8 window phases x 25,088 = 602,112 (+ margin)
RESUME_LINEAGE_HARD_STOP = 210_000           # one lineage's window (CP3 parts on runners): 8 x 25,088 = 200,704
# CP3 (coded in run 2, before any CP3 training phase or dev episode; prereg: "dev eval of the index-107 models
# (primary, fixed now): Stage 3 Easy 16 dev 10k (S16), Stage 1 Normal 16 dev 20k, Stage 1 Easy 16 dev 20k")
DEV_SEEDS = list(range(42152, 42168))
DEV = {'s3e': (3, EASY, DEV_SEEDS), 's1n': (1, NORMAL, DEV_SEEDS), 's1e': (1, EASY, DEV_SEEDS)}
CP3_RANGE = (48, 107)                        # run 2 (after attempt 1): one runner job per lineage trains as far as
                                             # its wall limit allows and commits the last completed index as a
                                             # resumable checkpoint; a continuation job resumes from it
CP3_TRAIN = 60 * 25_088 * 3                  # 4,515,840
CP3_DEV_WORST = 3 * (16 * (10_000 + 15) + 32 * (20_000 + 15))      # 2,402,160
CP3_VAL_WORST = 3 * (8 * (10_000 + 15) + 12 * (20_000 + 15))       # 960,900 (report only; cut first)
CP3_HARD_STOP = CP3_TRAIN + CP3_VAL_WORST + CP3_DEV_WORST          # 7,878,900 (prereg CP3 <= 7.88M)
CP3_PART_WALL_S = int(4.75 * 3600)           # no new phase after this (runner job timeout 330 min)
TOTAL_BUDGET = 16_000_000
WALL_LIMIT_S = int(5.5 * 3600)               # no new training phase after this orchestrator wall time
SMOKE_PARENT = 48500
SMOKE_CHAIN = ((6, 3, 2048), (7, 1, 2048))   # (index, stage, steps): Adam restored from M68 phase 5, smoke seeds 47900+
SCAN_SKIP = ('m75_',)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# final criteria (brief, verbatim; references: E28r S16 arm mean 6,754.979 (M63); Normal sum C 29/48, sum D 94 (M64
# parents' eval); Easy 48/48, sum D 19)
FINAL = {'s3_support_abs': Fraction('7430.48'), 's3_falsify_abs': Fraction('6890.08'), 's3_support_wins': 2,
         'n_support_clears': 34, 'n_support_deaths': Fraction('79.9'), 'n_falsify_clears': 29,
         'guard_easy_clears': 46, 'guard_easy_deaths': 24, 'e28r_s16': m67.PARENT_S16}


def cand(p):
    return f'm75_arm_of_{p}'


def m68_file_ok():
    return sha256(HERE / 'm68_filtered_demo_ppo.py') == M68_SHA256


def preregistered():
    if not LEDGER.exists():
        return False
    for line in LEDGER.read_text(encoding='utf-8').splitlines():
        e = json.loads(line)
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK):
            return True
    return False


# ------------------------------------------------------------------ pure helpers (tested)
def stage_of(j):
    return 3 if j % 2 == 0 else 1


def torch_seed(p, j):
    return 100 * p + j + TORCH_SEED_OFFSET


def overlaps(a, b):
    return not (a[1] < b[0] or b[1] < a[0])


def blocks_ok():
    """New blocks: inside lane A's range, pairwise disjoint, disjoint from dev / sealed / M67's used + forbidden list."""
    bad = []
    for b in NEW_BLOCKS:
        if not (LANE_A_RANGE[0] <= b[0] and b[1] <= LANE_A_RANGE[1]):
            bad.append(['outside lane A', b])
        if any(overlaps(b, u) for u in list(m67.USED_BLOCKS) + list(m67.FORBIDDEN_RANGES)):
            bad.append(['used / forbidden', b])
    for i, x in enumerate(NEW_BLOCKS):
        for y in NEW_BLOCKS[i + 1:]:
            if overlaps(x, y):
                bad.append(['pairwise', x, y])
    for p in PARENTS:
        if (BLOCK[p], BLOCK[p] + 999) not in NEW_BLOCKS:
            bad.append(['rollout block not declared', p])
    for name, (_, _, seeds) in VAL.items():
        if not any(b[0] <= min(seeds) and max(seeds) <= b[1] for b in NEW_BLOCKS):
            bad.append(['val seeds not declared', name])
    return bad


def m54_droppable(phase_sizes, cap=None):
    """True iff the last `cap` states of [M54 parts, phases] contain no M54 state (phases alone fill the FIFO)."""
    return sum(int(x) for x in phase_sizes) >= (cap or m61.BUFFER_CAP)


def val_score(s3_mean, normal_clears):
    return Fraction(s3_mean) + VAL_CLEAR_WEIGHT * int(normal_clears)


def _rel_margin(value, threshold):
    value, threshold = Fraction(value), Fraction(threshold)
    return (value - threshold) / threshold if threshold else None


def cp1_check(arm, ref):
    """arm / ref: {p: {'score', 's3', 'e_clears', 'bombs', 'fatal_outward'}} (val on V). Brief CP1 verbatim."""
    am = sum((Fraction(arm[p]['score']) for p in PARENTS), Fraction(0)) / 3
    rm = sum((Fraction(ref[p]['score']) for p in PARENTS), Fraction(0)) / 3
    floor = {p: COLLAPSE * Fraction(ref[p]['s3']) for p in PARENTS}
    collapsed = [p for p in PARENTS if Fraction(arm[p]['s3']) < floor[p]]
    ae = sum(arm[p]['e_clears'] for p in PARENTS)
    re = sum(ref[p]['e_clears'] for p in PARENTS)
    bombs = sum(arm[p]['bombs'] for p in PARENTS)
    fo = sum(arm[p]['fatal_outward'] for p in PARENTS)
    thr = CP1_RATIO * rm
    c = {'score': am >= thr, 'no_collapse': not collapsed, 'guard': ae >= re - GUARD_MARGIN, 'bombs': bombs == 0,
         'fatal_outward': fo == 0}
    margins = {'score': _rel_margin(am, thr), 'guard_count': ae - (re - GUARD_MARGIN),
               's3_vs_floor': {p: _rel_margin(arm[p]['s3'], floor[p]) for p in PARENTS}}
    unamb = (c['score'] and margins['score'] > UNAMBIGUOUS_REL and all(m > UNAMBIGUOUS_REL for m in
             margins['s3_vs_floor'].values()) and margins['guard_count'] >= 1 and c['bombs'] and c['fatal_outward'])
    return {'arm_mean_val_score': float(am), 'ref_mean_val_score': float(rm), 'ratio': float(am / rm),
            'threshold': float(thr), 'collapse_floor': {str(p): float(floor[p]) for p in PARENTS},
            'collapsed': [str(p) for p in collapsed], 'arm_easy_guard_clears': ae, 'ref_easy_guard_clears': re,
            'guard_min': re - GUARD_MARGIN, 'bombs': bombs, 'fatal_outward': fo, 'conditions': c,
            'margins': {'score_rel': float(margins['score']), 'guard_count': margins['guard_count'],
                        's3_vs_floor_rel': {str(p): float(v) for p, v in margins['s3_vs_floor'].items()}},
            'pass': all(c.values()), 'unambiguous_pass': bool(all(c.values()) and unamb)}


def cp2_check(arm, ref, arm_cp1_mean):
    """Brief CP2 verbatim: ARM val score >= 1.05 x REF and >= 0.97 x ARM at CP1; no collapse; guard (as CP1)."""
    base = cp1_check(arm, ref)
    am, rm = Fraction(base['arm_mean_val_score']), Fraction(base['ref_mean_val_score'])
    t_ref, t_cp1 = CP2_RATIO * rm, CP2_VS_CP1 * Fraction(arm_cp1_mean)
    c = {k: v for k, v in base['conditions'].items() if k != 'score'}
    c['score_vs_ref'] = am >= t_ref
    c['score_vs_cp1'] = am >= t_cp1
    m_ref, m_cp1 = _rel_margin(am, t_ref), _rel_margin(am, t_cp1)
    unamb = (all(c.values()) and m_ref > UNAMBIGUOUS_REL and m_cp1 > UNAMBIGUOUS_REL
             and all(v > float(UNAMBIGUOUS_REL) for v in base['margins']['s3_vs_floor_rel'].values())
             and base['margins']['guard_count'] >= 1)
    out = {k: v for k, v in base.items() if k not in ('threshold', 'conditions', 'margins', 'pass', 'unambiguous_pass')}
    out.update(conditions=c, threshold_vs_ref=float(t_ref), threshold_vs_cp1=float(t_cp1),
               arm_cp1_mean_val_score=float(arm_cp1_mean),
               margins={'score_vs_ref_rel': float(m_ref), 'score_vs_cp1_rel': float(m_cp1),
                        'guard_count': base['margins']['guard_count'],
                        's3_vs_floor_rel': base['margins']['s3_vs_floor_rel']},
               **{'pass': all(c.values()), 'unambiguous_pass': bool(unamb)})
    return out


def verdict_stage3(arm_s16):
    """arm_s16: {p: Fraction S16 of the index-107 model}. Brief final Stage 3 rule."""
    a = sum(arm_s16.values(), Fraction(0)) / 3
    wins = sum(arm_s16[p] > FINAL['e28r_s16'][p] for p in PARENTS)
    if a <= FINAL['s3_falsify_abs']:
        return 'FALSIFIED'
    if a >= FINAL['s3_support_abs'] and wins >= FINAL['s3_support_wins']:
        return 'SUPPORTED'
    return 'INDETERMINATE'


def verdict_normal(sum_c, sum_d):
    if sum_c <= FINAL['n_falsify_clears']:
        return 'FALSIFIED'
    if sum_c >= FINAL['n_support_clears'] and Fraction(sum_d) <= FINAL['n_support_deaths']:
        return 'SUPPORTED'
    return 'INDETERMINATE'


def guard_final(sum_ce, sum_de, bombs, fatal_outward):
    return (sum_ce >= FINAL['guard_easy_clears'] and sum_de <= FINAL['guard_easy_deaths'] and bombs == 0
            and fatal_outward == 0)


def verdict_h75(s3, normal, guard, complete=True):
    if not complete:
        return 'INDETERMINATE'
    if (s3 == 'SUPPORTED' or normal == 'SUPPORTED') and guard:
        return 'SUPPORTED'
    if s3 == 'FALSIFIED' and normal == 'FALSIFIED':
        return 'FALSIFIED'
    return 'INDETERMINATE'


# ------------------------------------------------------------------ children
def apply():
    if not m68_file_ok():
        raise SystemExit('m68_filtered_demo_ppo.py differs from the pinned M68 driver (sha256) -- refusing to run')
    m68.apply()                          # -> m67.apply(): E28r parents, M67 forbidden list, difficulty-aware _cfg
    if m61.LR != RECIPE_LR:
        raise SystemExit(f'm61.LR {m61.LR} is not the recipe lr {RECIPE_LR}')
    m61.BLOCK = dict(BLOCK)
    m61.STAGE_OF_PHASE = [stage_of(j) for j in range(N_INDICES)]
    m61.N_PHASES = N_INDICES             # argparse choices 0..107; final copy cdir/model.pt only at index 107
    m67.TORCH_SEED_OFFSET = TORCH_SEED_OFFSET
    m61.PREREGISTRATION, m61.TASK_ID, m61.EXPERIMENT = PREREGISTRATION, TASK_ID, EXPERIMENT
    m61.ME = list(ME)
    m61.HARD_STOP_TOTAL = TOTAL_BUDGET


def cmd_phase_child(argv):
    """One training process of index j (M68 CONTROL phase process), with the exact FIFO-window M54 drop."""
    import numpy as np
    argv = list(argv)
    smoke = '--smoke-stage' in argv
    if not smoke and not preregistered():
        sys.exit('M75 training phases need the M75 preregistration in the ledger')
    if '--arm' in argv:
        sys.exit('the M75 phase child runs M68 CONTROL (m67 --arm ctrl) itself')
    j = int(argv[argv.index('--phase') + 1])
    if j < START_INDEX:
        sys.exit('M75 trains indices >= 6 only')
    if not smoke and m61.phase_stage(j) != stage_of(j):
        sys.exit('stage schedule mismatch')
    work = pathlib.Path(argv[argv.index('--work-dir') + 1])
    sizes = [len(np.load(work / f'phase{i}.Y.npy', mmap_mode='r')) for i in range(j)]
    if m54_droppable(sizes):
        m61.M54_ITERS = 0                # FIFO window holds no M54 state: buffer contents identical
    cdir = pathlib.Path(argv[argv.index('--cdir') + 1])
    m67._write_json(cdir / 'm75_buffer' / f'phase{j}.json',
                    {'phase': j, 'phase_part_sizes': sizes, 'm54_parts_in_window': not m54_droppable(sizes),
                     'm54_iters_in_process': m61.M54_ITERS})
    return m67.cmd_phase_child(argv + ['--arm', 'ctrl'])


def cmd_restore(a):
    """Replay one committed M68 CONTROL phase (index i of lineage p) in the training env stack: TSKILL3 v1 features +
    wall mask at every pre-step state, per-step digest == committed (fail closed), labels = committed v3.1."""
    import numpy as np
    m61._install()
    m61._single_thread()
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig, REWARD_PRESETS
    from native_rl.ppo_v2 import movement_action_mask
    p, i = a.parent, a.phase
    stage = stage_of(i)
    d = m67.stage_difficulty(stage)
    # source m68: M68 CONTROL's committed indices 0-5; source m75: this task's committed indices >= 6 (resume path,
    # added after CP1; replays this task's own committed steps logs, same checks)
    if a.source == 'm68':
        if i > M68_LAST:
            sys.exit('M68 CONTROL committed indices 0-5 only')
        src, blo = M68_DIR / m68.cand(p, 'ctrl'), m67.BLOCK[p]
    else:
        if i < START_INDEX:
            sys.exit('M75 indices start at 6')
        src, blo = OUT_DIR / cand(p), BLOCK[p]
    log = read_gz(src / 'steps' / f'phase{i}.steps.jsonl.gz')
    lab = np.load(src / 'labels' / f'phase{i}.npz')['v31'].astype(np.int64)
    exp_n = m61.WARMUP + m61.PHASE if i == 0 else m61.PHASE
    if len(log) != exp_n or len(lab) != exp_n:
        sys.exit(f'unexpected phase length {len(log)} / {len(lab)}')
    if lab.tolist() != [r['v31'] for r in log]:
        sys.exit('labels npz differ from the steps log')
    if any(r['stage'] != stage or r['skill'] for r in log):
        sys.exit('stage / skill mismatch in the steps log')
    if any(not blo <= r['ep'] <= blo + 999 for r in log):
        sys.exit('episode seed outside the source block')
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=stage, difficulty=d,
                    practice=False, max_frames=m61.TRAIN_CAP[stage], **REWARD_PRESETS['v2.1'])
    n = len(log)
    X = np.zeros((n, 612), np.float32)
    M = np.zeros((n, 18), bool)
    reported = set()
    t0 = time.time()
    with torch_ppo.TaiseiEnv(cfg) as env:
        cur = None
        for g, r in enumerate(log):
            if r['ep'] != cur:
                if r['k'] != 0:
                    sys.exit('episode does not start at k = 0')
                cur = r['ep']
                obs, _ = env.reset(seed=cur)
            s0 = env.prev[0]
            reported.add(int(s0.difficulty))
            if int(s0.difficulty) != d or int(s0.stage_id) != stage:
                sys.exit('reported difficulty / stage mismatch')
            if bool(obs['skill_state'][0]) != r['alive'] or int(obs['deaths']) != r['pre_deaths']:
                sys.exit(f'pre-step state mismatch at ep {r["ep"]} k {r["k"]}')
            X[g] = torch_ppo.skill_features(obs)
            M[g] = movement_action_mask(obs)
            if bool(M[g][int(r['v31'])]) != r['label_mask_valid']:
                sys.exit('label mask validity differs from the steps log')
            obs, _, _, _, info = env.step(int(r['move']))
            if int(info['digest']) != int(r['digest_after']):
                sys.exit(f'replay digest mismatch at ep {r["ep"]} k {r["k"]}')
    import hashlib
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out) + '.X.npy', X)
    np.save(str(out) + '.M.npy', M)
    np.save(str(out) + '.Y.npy', lab)
    summ = {'parent': p, 'phase': i, 'source': a.source, 'stage': stage, 'difficulty': d, 'states': n,
            'episodes': len({r['ep'] for r in log}), 'digest_mismatches': 0, 'reported_difficulty': sorted(reported),
            'steps_log_sha256': sha256(src / 'steps' / f'phase{i}.steps.jsonl.gz'),
            'labels_npz_sha256': sha256(src / 'labels' / f'phase{i}.npz'),
            'features_sha256': hashlib.sha256(X.tobytes()).hexdigest(),
            'masks_sha256': hashlib.sha256(M.tobytes()).hexdigest(),
            'labels_sha256': hashlib.sha256(lab.tobytes()).hexdigest(), 'wall_s': round(time.time() - t0, 1)}
    pathlib.Path(str(out) + '.summary.json').write_text(json.dumps(summ, indent=1, sort_keys=True) + '\n')
    print(json.dumps(summ), flush=True)
    sys.stdout.flush()
    os._exit(0)


def cmd_val_episode(a):
    """Validation episode on V: M68's validation child (m54 episode child, deterministic argmax, mask on, skills NONE,
    M56 difficulty observer) with the (stage, difficulty) of the V block passed explicitly."""
    import m54_stage3_curriculum as m54
    import m56_normal_gate as m56
    stage, seed, d = int(a.stage), int(a.seed), int(a.difficulty)
    sets = DEV if getattr(a, 'set', 'val') == 'dev' else VAL
    blk = [k for k, (st, dd, seeds) in sets.items() if st == stage and dd == d and seed in seeds]
    if len(blk) != 1 or seed in m61.SEALED:
        sys.exit('validation seeds of V only' if sets is VAL else 'development seeds 42152-42167 only')
    if not preregistered():
        sys.exit('M75 validation episodes need the M75 preregistration in the ledger')
    if sets is DEV and a.model_sha256 not in cp3_dev_models():
        sys.exit('dev episodes: only the committed CP3 index-107 models (prereg: dev models fixed = index 107)')
    cap = m54.S3_CAP if stage == 3 else m54.S1_CAP
    if cap != m61.TRAIN_CAP[stage]:
        sys.exit('cap mismatch')
    if stage == 3:
        m54.S3_EVAL = [seed]
    else:
        m54.S1_EVAL = [seed]
    prefix = pathlib.Path(a.out_prefix)
    m54._install()
    from native_rl import torch_ppo
    from native_rl import env as nenv
    torch_ppo.TaiseiEnv = m56.make_observer(torch_ppo.TaiseiEnv, prefix, d, {})
    real = nenv.EnvConfig

    def cfg_factory(*args, **kw):
        if kw.get('difficulty') != 1 or kw.get('stage_id') != stage:
            raise RuntimeError('unexpected validation EnvConfig')
        kw['difficulty'] = d
        return real(*args, **kw)
    nenv.EnvConfig = cfg_factory
    orig_exit = os._exit

    def _exit(code):
        if code == 0:
            m56._stamp_report(prefix, d)
        orig_exit(code)
    os._exit = _exit
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, model=a.model,
                            model_sha256=a.model_sha256, stage=stage, seed=seed, cap=cap, out_prefix=str(prefix),
                            stop_after=None)
    return m54.cmd_episode(ns)


# ------------------------------------------------------------------ orchestration
class Run:
    """Process slots (m61.Slots priority queue); a job reserves its worst case only once it holds a slot."""

    def __init__(self, a):
        self.a = a
        self.slots = m61.Slots(a.nproc)

    def job(self, bud, key, worst, cmd, log, prio, env=None, used_fn=None):
        self.slots.acquire(prio)
        try:
            if not bud.reserve(key, worst):
                bud.note({'job': key, 'skipped': 'hard_stop'})
                return None, None
            rc, wall = m67._run(cmd, log, env=env)
            used = used_fn(rc) if used_fn else worst
            bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': used})
            print(f'{time.strftime("%H:%M:%S")} {key} rc {rc} wall {wall} used {used} total {bud.total()}', flush=True)
            return rc, wall
        finally:
            self.slots.release()


def _w(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + '\n')


def _threads(targets):
    ths = [threading.Thread(target=f, args=args) for f, args in targets]
    for t in ths:
        t.start()
    for t in ths:
        t.join()


def ref_model(p):
    return m67.parent_model(p), m67.parent_sha(p)


def start_model(p):
    c2 = json.loads((M68_DIR / 'cp2' / 'cp2.json').read_text())
    return M68_DIR / m68.cand(p, 'ctrl') / 'cp2_model_phase5.pt', c2['training'][m68.cand(p, 'ctrl')]['model_phase5_sha256']


def val_job(R, bud, label, model, sha, block, seed, d, prio=1, sets=None):
    sets = sets or VAL
    stage, diff, _ = sets[block]
    d = pathlib.Path(d) / block if sets is DEV else pathlib.Path(d)    # DEV: Normal and Easy share the seeds
    d.mkdir(parents=True, exist_ok=True)
    prefix = d / f's{stage}_{seed}'
    if pathlib.Path(str(prefix) + '.report.jsonl.gz').exists() and pathlib.Path(str(prefix) + '.difficulty.json').exists():
        return
    worst = m61.TRAIN_CAP[stage] + m61.EP_SLACK
    cmd = ME + ['val-episode', *_lib(R.a), '--model', str(model), '--model-sha256', sha, '--stage', str(stage),
                '--difficulty', str(diff), '--seed', str(seed), '--out-prefix', str(prefix)]
    if sets is DEV:
        cmd += ['--set', 'dev']

    def used(rc):
        if rc == 0:
            pathlib.Path(str(prefix) + '.stderr.txt').unlink(missing_ok=True)
            return read_gz(str(prefix) + '.report.jsonl.gz')[0]['frames']
        for suf in ('trace.jsonl.gz', 'report.jsonl.gz', 'obs.jsonl.gz', 'lasers.jsonl.gz', 'fatal.json',
                    'difficulty.json', 'm56meta.json', 'm56obs.jsonl.gz', 'tsr'):
            pathlib.Path(f'{prefix}.{suf}').unlink(missing_ok=True)
        return worst
    kind = 'dev' if sets is DEV else 'val'
    R.job(bud, f'{kind}_{label}_{block}_{seed}', worst, cmd, str(prefix) + '.stderr.txt', prio, used_fn=used)


def val_all(R, bud, label, model, sha, d, prio=1):
    return [(val_job, (R, bud, label, model, sha, blk, s, d, prio)) for blk in VAL for s in VAL[blk][2]]


def val_summary(d, sets=None):
    """{'s3': {...}, 'n': {...}, 'e': {...}, 'score', 's3_mean'} or None if incomplete (sets: VAL or DEV)."""
    import m54_stage3_curriculum as m54
    sets = sets or VAL
    d = pathlib.Path(d)
    if not d.exists():
        return None
    res = {}
    for blk, key in (('s3e', 's3'), ('s1n', 'n'), ('s1e', 'e')):
        stage, diff, seeds = sets[blk]
        dd = d / blk if sets is DEV else d
        e = m54._episodes(dd, stage, seeds)
        if not e.get('complete'):
            return None
        difs = [json.loads((dd / f's{stage}_{s}.difficulty.json').read_text())['reported_difficulty_values']
                for s in seeds]
        res[key] = {'per_seed': [{k: r[k] for k in ('seed', 'alive', 'frames', 'deaths', 'bombs', 'cleared',
                                                    'truncated')} for r in e['per_seed']],
                    'clears': e['clears'], 'deaths': e['deaths'], 'bombs': e['bombs'],
                    'fatal_outward': e['fatal_outward'], 'difficulty_ok': all(x == [diff] for x in difs),
                    'decisions': sum(r['frames'] for r in e['per_seed'])}
        if stage == 3:
            res[key]['mean_S'] = m61.s_score(e['per_seed'], seeds)
    res['s3_mean'] = res['s3']['mean_S']
    res['score'] = val_score(res['s3_mean'], res['n']['clears'])
    res['bombs'] = res['s3']['bombs'] + res['n']['bombs'] + res['e']['bombs']
    res['fatal_outward'] = (res['s3']['fatal_outward'] or 0) + (res['n']['fatal_outward'] or 0) + \
        (res['e']['fatal_outward'] or 0)
    res['difficulty_ok'] = res['s3']['difficulty_ok'] and res['n']['difficulty_ok'] and res['e']['difficulty_ok']
    return res


def compact(v):
    return {'score': v['score'], 's3': v['s3_mean'], 'e_clears': v['e']['clears'], 'bombs': v['bombs'],
            'fatal_outward': v['fatal_outward']}


def val_record(v):
    return {'val_score': float(v['score']), 'S3_mean_S': float(v['s3_mean']),
            'S3_per_seed': [m61.episode_value(r) for r in v['s3']['per_seed']], 'S3_deaths': v['s3']['deaths'],
            'N_clears': v['n']['clears'], 'N_deaths': v['n']['deaths'], 'E_clears': v['e']['clears'],
            'E_deaths': v['e']['deaths'], 'bombs': v['bombs'], 'fatal_outward': v['fatal_outward'],
            'difficulty_ok': v['difficulty_ok'],
            'decisions': v['s3']['decisions'] + v['n']['decisions'] + v['e']['decisions']}


def _provenance(a):
    import torch
    return {'library_sha256': sha256(a.library), 'python': sys.version.split()[0], 'torch': torch.__version__, 'm68_sha256': M68_SHA256,
            'm67_sha256': m68.M67_SHA256, 'm61_sha256': m67.M61_SHA256, 'm65_sha256': m67.M65_SHA256,
            'driver_sha256': sha256(pathlib.Path(__file__)), 'nproc': a.nproc}


# ------------------------------------------------------------------ seed scan
DECLARATION_KEYS = ('forbidden', 'seed_scan', 'seed_audit', 'used_or_forbidden', 'ledger_seed_key_hits', 'used_blocks',
                    'rejected', 'new_blocks', 'blocks', 'lane')


def _seed_ints(o, path=(), ctx=False):
    if isinstance(o, bool):
        return
    if isinstance(o, int):
        if ctx:
            yield path, o
    elif isinstance(o, dict):
        for k, v in o.items():
            sk = ctx or ('seed' in str(k).lower() and 'per_seed' not in str(k).lower())
            yield from _seed_ints(v, path + (str(k),), sk)
    elif isinstance(o, list):
        for v in o:
            yield from _seed_ints(v, path + ('[]',), ctx)


def evidence_scan(blocks, root=EVIDENCE):
    files, n, decl, played = 0, 0, [], []
    for q in sorted(pathlib.Path(root).rglob('*')):
        if q.suffix not in ('.json', '.jsonl') or not q.is_file() or q.relative_to(root).parts[0].startswith(SCAN_SKIP):
            continue
        files += 1
        try:
            text = q.read_text()
            objs = [json.loads(text)] if q.suffix == '.json' else [json.loads(l) for l in text.splitlines() if l.strip()]
        except (ValueError, UnicodeDecodeError):
            continue
        for o in objs:
            for kp, v in _seed_ints(o):
                n += 1
                if any(lo <= v <= hi for lo, hi in blocks):
                    is_decl = any(k in part.lower() for part in kp for k in DECLARATION_KEYS)
                    (decl if is_decl else played).append([str(q.relative_to(root)), '/'.join(kp), v])
    led = 0
    for line in LEDGER.read_text(encoding='utf-8').splitlines():
        for kp, v in _seed_ints(json.loads(line).get('metrics') or {}):
            if any(lo <= v <= hi for lo, hi in blocks):
                led += 1
    return {'files_scanned': files, 'seed_integers_scanned': n, 'declaration_overlaps': len(decl),
            'declaration_examples': decl[:20], 'played_overlaps': len(played), 'played_examples': played[:50],
            'ledger_seed_key_hits': led}


def seed_scan():
    bad = blocks_ok()
    scan = evidence_scan(NEW_BLOCKS)
    return {'new_blocks': NEW_BLOCKS, 'lane_a_range': LANE_A_RANGE, 'block_rule_violations': bad,
            'evidence_scan': scan, 'pass': bool(not bad and scan['played_overlaps'] == 0
                                                and scan['ledger_seed_key_hits'] == 0)}


# ------------------------------------------------------------------ checks (pipeline preconditions, before the prereg)
def restore_ok(work, p):
    sums = []
    for i in range(M68_LAST + 1):
        sp = pathlib.Path(work) / cand(p) / f'phase{i}.summary.json'
        if not sp.exists():
            return False, sums
        sums.append(json.loads(sp.read_text()))
    return all(s['digest_mismatches'] == 0 for s in sums), sums


def seed_work(work, p):
    """Index-5 state of the chain = M68's committed CONTROL phase 5 (model + Adam), episode counter 0 in the new
    block. Written once; refuses to overwrite a different model."""
    wd = pathlib.Path(work) / cand(p)
    wd.mkdir(parents=True, exist_ok=True)
    model, sha = start_model(p)
    if sha256(model) != sha:
        raise SystemExit(f'M68 CONTROL phase-5 model sha256 mismatch ({p})')
    dst = wd / f'model_phase{M68_LAST}.pt'
    if dst.exists() and sha256(dst) != sha:
        raise SystemExit(f'{dst} differs from M68 CONTROL phase 5')
    if not dst.exists():
        shutil.copyfile(model, dst)
    st = wd / f'state_phase{M68_LAST}.json'
    if not st.exists():
        st.write_text(json.dumps({'model_sha256': sha, 'next_episode_index': 0, 'phase': M68_LAST,
                                  'source': str(model.relative_to(ROOT)),
                                  'note': 'M75: episode counter restarts at 0 in the new rollout block'},
                                 indent=1) + '\n')
    return wd


def rebuild_job(R, bud, p, it):
    d = pathlib.Path(R.a.work_dir) / 'rebuild' / str(p)
    d.mkdir(parents=True, exist_ok=True)
    if (d / f'it{it}.summary.json').exists():
        return
    R.job(bud, f'rebuild_{p}_it{it}', m61.M54_STEPS,
          m67.ME + ['rebuild', *_lib(R.a), '--parent', str(p), '--it', str(it), '--out', str(d / f'it{it}')],
          str(d / f'it{it}.log'), prio=2)


def restore_job(R, bud, p, i):
    wd = pathlib.Path(R.a.work_dir) / cand(p)
    wd.mkdir(parents=True, exist_ok=True)
    if (wd / f'phase{i}.summary.json').exists():
        return
    n = m61.WARMUP + m61.PHASE if i == 0 else m61.PHASE
    R.job(bud, f'restore_{p}_phase{i}', n,
          ME + ['restore', *_lib(R.a), '--parent', str(p), '--phase', str(i), '--out', str(wd / f'phase{i}')],
          str(wd / f'restore_phase{i}.log'), prio=1)


def phase_job(R, bud, p, j, work, cdir, smoke=None):
    key = f'train_{cdir.name}_phase{j}'
    total = smoke[1] if smoke else m61.phase_total(j)
    if (work / f'state_phase{j}.json').exists():
        return True
    cmd = m61._phase_cmd(R.a, p, j, work, cdir, smoke=smoke)
    rc, _ = R.job(bud, key, total, cmd, str(work / f'phase{j}.log'), prio=0)   # M68 CONTROL: default env
    return rc == 0 and (work / f'state_phase{j}.json').exists()


def cmd_checks(a):
    """Before the preregistration: pins, REF / START sha256, seed scan, aux-buffer restore (M54 rebuild 3 x 6 +
    replay of M68 CONTROL phases 0-5 x 3) and a 2-process smoke from the restored state (parent 48500, indices 6
    (Stage 3 Easy) and 7 (Stage 1 Normal), 2,048 each, Adam restored, smoke seeds 47900+). No block of this task, no
    V / dev / sealed seed is played."""
    apply()
    out, work = pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    ck = out / 'checks'
    ck.mkdir(parents=True, exist_ok=True)
    R = Run(a)
    bud = m67.Budget(ck / 'budget.json', 0, CHECKS_HARD_STOP)
    t0 = time.time()
    res = {'m68_sha256_ok': m68_file_ok(), 'm67_sha256_ok': m68.m67_file_ok(), 'm61_sha256_ok': m67.m61_file_ok(),
           'm65_sha256_ok': m67.m65_file_ok(),
           'ref_sha256_ok': {str(p): sha256(ref_model(p)[0]) == ref_model(p)[1] for p in PARENTS},
           'start_sha256_ok': {str(p): sha256(start_model(p)[0]) == start_model(p)[1] for p in PARENTS},
           'start_sha256': {str(p): start_model(p)[1] for p in PARENTS},
           'ref_sha256': {str(p): ref_model(p)[1] for p in PARENTS},
           'seed_scan': seed_scan(), 'provenance': _provenance(a)}
    for p in PARENTS:
        seed_work(work, p)
    _threads([(rebuild_job, (R, bud, p, it)) for p in PARENTS for it in range(m61.M54_ITERS)] +
             [(restore_job, (R, bud, p, i)) for p in PARENTS for i in range(M68_LAST + 1)])
    res['rebuild'] = {str(p): m61.rebuild_ok(a.work_dir, p)[0] for p in PARENTS}
    res['restore'] = {}
    for p in PARENTS:
        ok, sums = restore_ok(work, p)
        res['restore'][str(p)] = {'ok': ok, 'phases': [{k: s[k] for k in ('phase', 'states', 'episodes', 'stage',
                                                                          'difficulty', 'reported_difficulty',
                                                                          'features_sha256', 'labels_sha256',
                                                                          'steps_log_sha256', 'wall_s')}
                                                       for s in sums]}
    # smoke: a copy of the lineage's restored work dir (symlinks), indices 6 and 7 on the smoke block
    sw, sc = work / 'smoke' / cand(SMOKE_PARENT), ck / 'smoke'
    sm = {}
    if all(res['rebuild'].values()) and all(v['ok'] for v in res['restore'].values()):
        sw.mkdir(parents=True, exist_ok=True)
        src = work / cand(SMOKE_PARENT)
        for q in src.iterdir():
            if q.name.startswith('phase') and q.suffix == '.npy' or q.name in (f'model_phase{M68_LAST}.pt',
                                                                              f'state_phase{M68_LAST}.json'):
                if not (sw / q.name).exists():
                    (sw / q.name).symlink_to(q)
        for j, st, n in SMOKE_CHAIN:
            sm[f'phase{j}'] = phase_job(R, bud, SMOKE_PARENT, j, sw, sc, smoke=(st, n, 0))
            if not sm[f'phase{j}']:
                break
        if (sc / 'phases.jsonl').exists():
            ph = [json.loads(l) for l in (sc / 'phases.jsonl').read_text().splitlines()]
            sm['phases'] = [{k: r[k] for k in ('phase', 'stage', 'decisions', 'adam', 'torch_seed', 'game_seeds',
                                               'aux_buffer', 'buffer_at_end', 'init_sha256')} for r in ph]
        if (sc / 'torch_seeds.jsonl').exists():
            sm['torch_seeds'] = [json.loads(l) for l in (sc / 'torch_seeds.jsonl').read_text().splitlines()]
        sm['difficulty'] = [json.loads((sc / 'difficulty' / f'phase{j}.json').read_text())
                            for j, *_ in SMOKE_CHAIN if (sc / 'difficulty' / f'phase{j}.json').exists()]
        sm['buffer'] = [json.loads((sc / 'm75_buffer' / f'phase{j}.json').read_text())
                        for j, *_ in SMOKE_CHAIN if (sc / 'm75_buffer' / f'phase{j}.json').exists()]
        for q in list(sc.rglob('*')):        # smoke logs are not evidence; keep the summaries above only
            if q.is_file() and q.suffix in ('.gz', '.npz', '.pt'):
                q.unlink()
        sm['pass'] = bool(all(sm.get(f'phase{j}') for j, *_ in SMOKE_CHAIN)
                          and [t['torch_seed'] for t in sm.get('torch_seeds', [])] == [torch_seed(SMOKE_PARENT, j)
                                                                                     for j, *_ in SMOKE_CHAIN]
                          and [x['reported'] for x in sm['difficulty']] == [[EASY], [NORMAL]]
                          and all(r['adam'] == 'restored from the previous phase' for r in sm.get('phases', []))
                          and all(47900 <= s <= 47999 for r in sm.get('phases', []) for s in r['game_seeds']))
    res['smoke'] = sm
    res['budget'] = json.loads((ck / 'budget.json').read_text())
    res['decisions'] = sum(res['budget']['charged'].values())
    res['wall_s'] = round(time.time() - t0, 1)
    res['pass'] = bool(res['m68_sha256_ok'] and res['m67_sha256_ok'] and res['m61_sha256_ok'] and res['m65_sha256_ok']
                       and all(res['ref_sha256_ok'].values()) and all(res['start_sha256_ok'].values())
                       and res['seed_scan']['pass'] and all(res['rebuild'].values())
                       and all(v['ok'] for v in res['restore'].values()) and sm.get('pass'))
    _w(ck / 'checks.json', res)
    print(json.dumps({k: v for k, v in res.items() if k not in ('budget',)}, indent=1, default=float)[:6000])
    return 0 if res['pass'] else 1


# ------------------------------------------------------------------ CP0
def _rows(path):
    with gzip.open(path, 'rt') as f:
        return [json.loads(l) for l in f]


def rerun_identical(a_prefix, b_prefix):
    out = {}
    for suf in ('report.jsonl.gz', 'trace.jsonl.gz', 'obs.jsonl.gz', 'lasers.jsonl.gz'):
        out[suf] = _rows(f'{a_prefix}.{suf}') == _rows(f'{b_prefix}.{suf}')
    out['identical'] = all(out.values())
    return out


def cmd_cp0(a):
    if not preregistered():
        sys.exit('CP0 needs the M75 preregistration in the ledger')
    apply()
    out = pathlib.Path(a.out_dir)
    R = Run(a)
    ck = json.loads((out / 'checks' / 'checks.json').read_text())
    bud = m67.Budget(out / 'cp0' / 'budget.json', 0, CP0_HARD_STOP)
    (out / 'cp0').mkdir(parents=True, exist_ok=True)
    bud.write()
    t0 = time.time()
    jobs = []
    for p in PARENTS:
        jobs += val_all(R, bud, f'ref_{p}', *ref_model(p), out / 'ref' / f'ref_{p}' / 'val', prio=1)
        jobs += val_all(R, bud, f'start_{p}', *start_model(p), out / 'start' / f'start_{p}' / 'val', prio=1)
    _threads(jobs)
    _, p, blk, s = DETERMINISM_RERUN
    _threads([(val_job, (R, bud, f'rerun_ref_{p}', *ref_model(p), blk, s, out / 'cp0' / 'rerun', 1))])
    return cp0_finalize(out, wall=round(time.time() - t0, 1), checks_decisions=ck['decisions'])


def cp0_finalize(out, wall=None, checks_decisions=None):
    out = pathlib.Path(out)
    _, p, blk, s = DETERMINISM_RERUN
    st = VAL[blk][0]
    ref = {p_: val_summary(out / 'ref' / f'ref_{p_}' / 'val') for p_ in PARENTS}
    start = {p_: val_summary(out / 'start' / f'start_{p_}' / 'val') for p_ in PARENTS}
    complete = all(v is not None for v in list(ref.values()) + list(start.values()))
    a_pre, b_pre = out / 'ref' / f'ref_{p}' / 'val' / f's{st}_{s}', out / 'cp0' / 'rerun' / f's{st}_{s}'
    rr = rerun_identical(a_pre, b_pre) if pathlib.Path(f'{b_pre}.report.jsonl.gz').exists() and \
        pathlib.Path(f'{a_pre}.report.jsonl.gz').exists() else {'identical': False, 'reason': 'missing'}
    res = {'task': TASK_ID, 'checkpoint': 'CP0', 'preregistration': PREREGISTRATION, 'complete': complete,
           'determinism_rerun': dict(rr, model=f'ref_{p}', block=blk, seed=s),
           'ref': {str(k): val_record(v) for k, v in ref.items() if v},
           'start': {str(k): val_record(v) for k, v in start.items() if v}}
    if complete:
        rm = sum((ref[x]['score'] for x in PARENTS), Fraction(0)) / 3
        sm = sum((start[x]['score'] for x in PARENTS), Fraction(0)) / 3
        res['ref_mean_val_score'] = float(rm)
        res['start_mean_val_score'] = float(sm)
        res['start_vs_ref_ratio_report_only'] = float(sm / rm)
        res['ref_easy_guard_clears'] = sum(ref[x]['e']['clears'] for x in PARENTS)
        res['cp1_thresholds'] = {'score_min': float(CP1_RATIO * rm),
                                 's3_floor': {str(x): float(COLLAPSE * ref[x]['s3_mean']) for x in PARENTS},
                                 'easy_guard_clears_min': res['ref_easy_guard_clears'] - GUARD_MARGIN,
                                 'cp2_score_min_vs_ref': float(CP2_RATIO * rm)}
    res['cp0'] = {'complete': complete, 'rerun_identical': bool(rr.get('identical')),
                  'pass': bool(complete and rr.get('identical'))}
    bud = json.loads((out / 'cp0' / 'budget.json').read_text())
    res['decisions_cp0'] = sum(bud['charged'].values())
    res['decisions_checks'] = checks_decisions
    res['failed_jobs'] = [j for j in bud['jobs'] if j.get('rc') not in (0, None)]
    res['skipped_jobs'] = [j for j in bud['jobs'] if 'skipped' in j]
    res['hard_stop'] = CP0_HARD_STOP
    if wall is not None:
        res['wall_s'] = wall
    _w(out / 'cp0' / 'cp0.json', res)
    write_manifest(out)
    print(json.dumps({k: res[k] for k in ('cp0', 'decisions_cp0') if k in res}, default=float))
    print(json.dumps({k: res.get(k) for k in ('ref_mean_val_score', 'start_mean_val_score', 'cp1_thresholds')},
                     default=float))
    return 0 if res['cp0']['pass'] else 1


# ------------------------------------------------------------------ resume (run 2+; orchestration only)
def phase_labels_file(p, i):
    """Committed v3.1 / v3-m3 labels of index i of lineage p (M68 CONTROL for i <= 5, this task for i >= 6)."""
    src = M68_DIR / m68.cand(p, 'ctrl') if i <= M68_LAST else OUT_DIR / cand(p)
    return src / 'labels' / f'phase{i}.npz'


def window_indices(sizes, cap=None):
    """Indices whose X / M the FIFO window at the start of index len(sizes) reads (m61.buffer_plan, M54 dropped)."""
    plan = m61.buffer_plan(list(sizes), cap or m61.BUFFER_CAP)
    return [i for i, _, _ in plan]


def cmd_resume_prep(a):
    """Rebuild a lineage work dir so that `segment --cp n` continues at index CP_LAST[n-1] + 1 exactly as the
    training-time chain would: index-L model + Adam + state from the committed cp<n-1> files (sha256 checked),
    phase<i>.Y.npy for every i <= L from the committed labels (the phase child reads only their lengths outside the
    window), and X / M / Y of the FIFO-window indices by digest-checked replay of the committed steps logs
    (`restore --source m75`, byte-identical to the training-time arrays: resume_check/)."""
    import numpy as np
    n = int(a.cp)
    if n not in (2, 3):
        sys.exit('resume-prep serves CP2 / CP3')
    apply()
    L = int(a.from_index) if getattr(a, 'from_index', None) is not None else CP_LAST[n - 1]
    if n == 2 and L != CP_LAST[1]:
        sys.exit('CP2 resumes from index 23')
    if n == 3 and not (L == CP_LAST[2] or CP3_RANGE[0] <= L < CP3_RANGE[1]):
        sys.exit('CP3 resumes from index 47 or from a committed CP3 checkpoint index 48-106')
    src_tag = f'cp{n - 1}' if L == CP_LAST[n - 1] else f'cp{n}'
    out, work0 = pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    tag = f'cp{n}'
    (out / tag).mkdir(parents=True, exist_ok=True)
    parents = [int(x) for x in a.parents.split(',')] if a.parents else PARENTS
    sfx = '' if not a.parents else f'_{"_".join(map(str, parents))}_from{L}'
    bud = m67.Budget(out / tag / f'resume_budget{sfx}.json', 0,
                     RESUME_HARD_STOP if not a.parents else RESUME_LINEAGE_HARD_STOP * len(parents))
    bud.write()
    R = Run(a)
    rec = {'task': TASK_ID, 'checkpoint': tag.upper(), 'resume_from_index': L, 'lineages': {}}

    def one(p):
        cdir, work = out / cand(p), work0 / cand(p)
        work.mkdir(parents=True, exist_ok=True)
        model, stf = cdir / f'{src_tag}_model_phase{L}.pt', cdir / f'{src_tag}_state_phase{L}.json'
        st = json.loads(stf.read_text())
        if st['phase'] != L or sha256(model) != st['model_sha256']:
            raise SystemExit(f'{src_tag} model / state mismatch ({p})')
        for src, dst in ((model, work / f'model_phase{L}.pt'), (stf, work / f'state_phase{L}.json')):
            if dst.exists() and sha256(dst) != sha256(src):
                raise SystemExit(f'{dst} exists and differs')
            if not dst.exists():
                shutil.copyfile(src, dst)
        sizes = []
        for i in range(L + 1):
            lab = np.load(phase_labels_file(p, i))['v31'].astype(np.int64)
            exp_n = m61.WARMUP + m61.PHASE if i == 0 else m61.PHASE
            if len(lab) != exp_n:
                raise SystemExit(f'unexpected label count {p} {i}')
            sizes.append(len(lab))
        win = window_indices(sizes)
        if not m54_droppable(sizes):
            raise SystemExit('the window still holds M54 states (not a resumable index)')
        for i in range(L + 1):
            if i in win:
                continue
            yp = work / f'phase{i}.Y.npy'
            if not yp.exists():
                np.save(yp, np.load(phase_labels_file(p, i))['v31'].astype(np.int64))
        todo = [i for i in win if not (work / f'phase{i}.summary.json').exists()]
        _threads([(R.job, (bud, f'resume_{p}_phase{i}', m61.PHASE,
                           ME + ['restore', *_lib(R.a), '--parent', str(p), '--phase', str(i),
                                 '--source', 'm68' if i <= M68_LAST else 'm75', '--out', str(work / f'phase{i}')],
                           str(work / f'resume_phase{i}.log'), 1)) for i in todo])   # nproc slots in parallel
        sums = {}
        for i in win:
            sp = work / f'phase{i}.summary.json'
            sums[str(i)] = json.loads(sp.read_text()) if sp.exists() else None
        ok = all(s is not None and s['digest_mismatches'] == 0 for s in sums.values())
        rec['lineages'][cand(p)] = {'model_sha256': st['model_sha256'], 'next_episode_index': st['next_episode_index'],
                                    'phase_sizes': sizes, 'window_indices': win, 'window_ok': ok,
                                    'window_summaries': sums}
    _threads([(one, (p,)) for p in parents])
    b = json.loads(bud.path.read_text())          # run-2 fix: the CP3 budget file carries the lineage suffix
    rec['decisions'] = sum(b['charged'].values())
    rec['pass'] = all(v['window_ok'] for v in rec['lineages'].values()) and len(rec['lineages']) == len(parents)
    rec['provenance'] = _provenance(a)
    _w(out / tag / f'resume_prep{sfx}.json', rec)
    print(json.dumps({'pass': rec['pass'], 'decisions': rec['decisions']}))
    return 0 if rec['pass'] else 1


# ------------------------------------------------------------------ CP1 / CP2 (training segment + validation on V)
def _last_done(work):
    j = M68_LAST
    while (pathlib.Path(work) / f'state_phase{j + 1}.json').exists():
        j += 1
    return j


def cmd_segment(a):
    n = int(a.cp)
    if n not in (1, 2):
        sys.exit('this run codes CP1 and CP2 only')
    if not preregistered():
        sys.exit('training needs the M75 preregistration in the ledger')
    out, work0 = pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    c0 = json.loads((out / 'cp0' / 'cp0.json').read_text())
    if not c0['cp0']['pass']:
        sys.exit('CP0 did not pass')
    if n == 2:
        c1 = json.loads((out / 'cp1' / 'cp1.json').read_text())
        if not c1['cp1'].get('unambiguous_pass'):
            sys.exit('CP2 needs an unambiguous CP1 pass in this session (else the supervisor decides)')
    apply()
    lo, hi = (START_INDEX if n == 1 else CP_LAST[1] + 1), CP_LAST[n]
    tag = f'cp{n}'
    R = Run(a)
    hard = CP1_HARD_STOP if n == 1 else CP2_HARD_STOP
    bud = m67.Budget(out / tag / 'budget.json', 0, hard)
    (out / tag).mkdir(parents=True, exist_ok=True)
    bud.write()
    mp = out / tag / 'run_meta.json'
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    meta.setdefault('starts_utc', []).append(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    meta['provenance'] = _provenance(a)
    _w(mp, meta)
    t0 = time.time()

    def chain(p):
        cdir, work = out / cand(p), work0 / cand(p)
        cdir.mkdir(parents=True, exist_ok=True)
        if not (work / f'state_phase{lo - 1}.json').exists():   # run 2: a resumed work dir holds only index lo-1
            bud.note({'job': f'{cand(p)}', 'stopped': f'index {lo - 1} state missing'})
            return
        for j in range(lo, hi + 1):
            if (work / f'state_phase{j}.json').exists():
                continue
            if time.time() - t0 > a.wall_limit_s:
                bud.note({'job': f'{cand(p)}_phase{j}', 'skipped': 'wall_limit'})
                return
            if not phase_job(R, bud, p, j, work, cdir):
                bud.note({'job': f'{cand(p)}_phase{j}', 'stopped': 'phase failed'})
                return
        model = work / f'model_phase{hi}.pt'
        st = json.loads((work / f'state_phase{hi}.json').read_text())
        if st['model_sha256'] != sha256(model):
            bud.note({'job': f'{cand(p)}_phase{hi}', 'stopped': 'checkpoint sha256 mismatch'})
            return
        shutil.copyfile(model, cdir / f'{tag}_model_phase{hi}.pt')
        shutil.copyfile(work / f'state_phase{hi}.json', cdir / f'{tag}_state_phase{hi}.json')
        _threads(val_all(R, bud, f'{cand(p)}_{tag}', model, st['model_sha256'], cdir / f'val_phase{hi}', prio=1))
    _threads([(chain, (p,)) for p in PARENTS])
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta.setdefault('wall_s', []).append(round(time.time() - t0, 1))
    _w(mp, meta)
    return segment_finalize(out, n)


def phase_alive_means(rows):
    acc = {}
    for r in rows:
        acc.setdefault(int(r['phase']), []).extend(int(x) for x in (r.get('finished_episode_alive_frames') or []))
    return {str(j): {'episodes': len(v), 'mean_alive': (math.fsum(v) / len(v)) if v else None}
            for j, v in sorted(acc.items())}


def training_report(cdir, lo, hi):
    """Report only: per index training-episode alive means, entropy, clip share, KL to REF, aux-label agreement of
    the rollout action with its v3.1 / v3-m3 label (per stage)."""
    cdir = pathlib.Path(cdir)
    rows = [json.loads(l) for l in (cdir / 'train.jsonl').read_text().splitlines()] if (cdir / 'train.jsonl').exists() else []
    rows = [r for r in rows if lo <= int(r['phase']) <= hi]
    per = {}
    for r in rows:
        a = per.setdefault(str(r['phase']), {'stage': r['stage'], 'entropy': [], 'clip': [], 'kl_ref': [], 'ev': []})
        if r.get('critic_only'):
            continue
        a['entropy'].append(float(r['entropy']))
        g = r.get('grad_telemetry') or {}
        if g:
            a['clip'].append(float(g['clip_factor_mean']))
        au = r.get('after_update') or {}
        if 'kl_child_parent_on_rollout' in au:
            a['kl_ref'].append(float(au['kl_child_parent_on_rollout']))
        if r.get('explained_variance') is not None:
            a['ev'].append(float(r['explained_variance']))
    alive = phase_alive_means(rows)
    agree = {}
    for j in range(lo, hi + 1):
        sp = cdir / 'steps' / f'phase{j}.steps.jsonl.gz'
        if not sp.exists():
            continue
        log = read_gz(sp)
        live = [r for r in log if r['alive'] and not r['invulnerable']]
        agree[str(j)] = (sum(r['move'] == r['v31'] for r in live) / len(live)) if live else None
    rep = {}
    for j, a in per.items():
        rep[j] = {'stage': a['stage'], 'mean_entropy': m61.mean(a['entropy']), 'mean_clip_factor': m61.mean(a['clip']),
                  'mean_kl_to_ref_on_rollout': m61.mean(a['kl_ref']), 'mean_explained_variance': m61.mean(a['ev']),
                  'train_episodes_finished': alive.get(j, {}).get('episodes'),
                  'train_mean_alive': alive.get(j, {}).get('mean_alive'),
                  'rollout_action_eq_teacher_label_share': agree.get(j)}
    return rep


def segment_finalize(out, n):
    out = pathlib.Path(out)
    tag = f'cp{n}'
    hi = CP_LAST[n]
    lo = START_INDEX if n == 1 else CP_LAST[n - 1] + 1
    c0 = json.loads((out / 'cp0' / 'cp0.json').read_text())
    ref = {p: val_summary(out / 'ref' / f'ref_{p}' / 'val') for p in PARENTS}
    arm = {p: val_summary(out / cand(p) / f'val_phase{hi}') for p in PARENTS}
    complete = all(v is not None for v in arm.values()) and all(v is not None for v in ref.values())
    res = {'task': TASK_ID, 'checkpoint': tag.upper(), 'preregistration': PREREGISTRATION, 'complete': complete,
           'indices': [lo, hi], 'ppo_phases_beyond_e28r': hi + 1, 'ref_mean_val_score': c0.get('ref_mean_val_score'),
           'val': {cand(p): (val_record(v) if v else None) for p, v in arm.items()},
           'difficulty_ok': all(v['difficulty_ok'] for v in arm.values() if v)}
    if complete:
        A = {p: compact(arm[p]) for p in PARENTS}
        Rf = {p: compact(ref[p]) for p in PARENTS}
        if n == 1:
            res[tag] = cp1_check(A, Rf)
        else:
            c1 = json.loads((out / 'cp1' / 'cp1.json').read_text())
            res[tag] = cp2_check(A, Rf, Fraction(str(c1['cp1']['arm_mean_val_score'])))
        res[tag]['pass'] = bool(res[tag]['pass'] and res['difficulty_ok'])
        res[tag]['unambiguous_pass'] = bool(res[tag]['unambiguous_pass'] and res[tag]['pass'])
        res['mechanism_report_only'] = {
            'val_s3_arm_vs_ref': {str(p): float(Fraction(A[p]['s3']) / Fraction(Rf[p]['s3'])) for p in PARENTS},
            'val_normal_clears_arm_vs_ref': {str(p): [arm[p]['n']['clears'], ref[p]['n']['clears']] for p in PARENTS}}
    else:
        res[tag] = {'pass': False, 'unambiguous_pass': False,
                    'reason': 'incomplete (infrastructure failure, budget or wall stop)'}
    res['training'] = {}
    for p in PARENTS:
        cdir = out / cand(p)
        ph = [json.loads(l) for l in (cdir / 'phases.jsonl').read_text().splitlines()] if (cdir / 'phases.jsonl').exists() else []
        ph = [x for x in ph if lo <= x['phase'] <= hi]
        dif = [json.loads((cdir / 'difficulty' / f'phase{j}.json').read_text()) for j in range(lo, hi + 1)
               if (cdir / 'difficulty' / f'phase{j}.json').exists()]
        ts = [json.loads(l) for l in (cdir / 'torch_seeds.jsonl').read_text().splitlines()] if (cdir / 'torch_seeds.jsonl').exists() else []
        ts = [t for t in ts if lo <= t['phase'] <= hi]
        mf = cdir / f'{tag}_model_phase{hi}.pt'
        res['training'][cand(p)] = {
            'phases_done': len(ph), 'decisions': sum(x['decisions'] for x in ph),
            'decisions_per_s': [x['decisions_per_s'] for x in ph], 'episodes_started': sum(x['episodes_started'] for x in ph),
            'game_seed_range': [min(min(x['game_seeds']) for x in ph), max(max(x['game_seeds']) for x in ph)] if ph else None,
            'adam': sorted({x['adam'] for x in ph}),
            'difficulty_reported_ok': all(x['reported'] == [m67.stage_difficulty(stage_of(x['phase']))] for x in dif)
            and len(dif) == hi - lo + 1,
            'torch_seeds_ok': [t['torch_seed'] for t in ts] == [torch_seed(p, j) for j in range(lo, lo + len(ts))]
            and len(ts) == hi - lo + 1,
            'model_sha256': sha256(mf) if mf.exists() else None,
            'report_only': training_report(cdir, lo, hi)}
    bud = json.loads((out / tag / 'budget.json').read_text())
    res['decisions'] = sum(bud['charged'].values())
    res['decisions_by_kind'] = {k: sum(v for kk, v in bud['charged'].items() if kk.startswith(k)) for k in ('train_', 'val_')}
    res['skipped_jobs'] = [j for j in bud['jobs'] if 'skipped' in j or 'stopped' in j]
    res['failed_jobs'] = [j for j in bud['jobs'] if j.get('rc') not in (0, None)]
    res['hard_stop'] = CP1_HARD_STOP if n == 1 else CP2_HARD_STOP
    if not (all(t['difficulty_reported_ok'] and t['torch_seeds_ok'] and t['phases_done'] == hi - lo + 1
                for t in res['training'].values())):
        res[tag]['pass'] = False
        res[tag]['unambiguous_pass'] = False
        res[tag]['training_integrity'] = 'failed (phases / torch seeds / difficulty)'
    _w(out / tag / f'{tag}.json', res)
    write_manifest(out)
    print(json.dumps({k: res[k] for k in (tag, 'decisions', 'val')}, indent=1, default=float))
    return 0


# ------------------------------------------------------------------ CP3 (coded in run 2, before any CP3 phase / dev episode)
def cp3_bounds(last_done, upto):
    """Indices a CP3 job trains: last_done + 1 .. upto (last_done = 47 or a committed CP3 checkpoint index)."""
    if not (last_done == CP_LAST[2] or CP3_RANGE[0] <= last_done < CP3_RANGE[1]):
        raise SystemExit(f'bad CP3 resume index {last_done}')
    if not last_done < upto <= CP3_RANGE[1]:
        raise SystemExit(f'bad CP3 end index {upto}')
    return last_done + 1, upto


def cp3_dev_models(out=None):
    """{sha256: parent} of the committed CP3 index-107 models: the only models dev episodes may run (prereg)."""
    out = pathlib.Path(out or OUT_DIR)
    shas = {}
    for p in PARENTS:
        mf, st = out / cand(p) / f'cp3_model_phase{CP_LAST[3]}.pt', out / cand(p) / f'cp3_state_phase{CP_LAST[3]}.json'
        if mf.exists() and st.exists():
            j = json.loads(st.read_text())
            if j['phase'] == CP_LAST[3] and sha256(mf) == j['model_sha256']:
                shas[j['model_sha256']] = p
    return shas


def task_decisions(out):
    """All decisions charged to M75 so far (checks + CP0 + CP1 + resume check + every CP2 / CP3 budget file)."""
    out = pathlib.Path(out)
    tot = json.loads((out / 'checks' / 'checks.json').read_text())['decisions']
    for tag in ('cp0', 'cp1'):
        tot += sum(json.loads((out / tag / 'budget.json').read_text())['charged'].values())
    tot += sum(json.loads(q.read_text())['states'] for q in sorted((out / 'resume_check').glob('phase*.summary.json')))
    for tag in ('cp2', 'cp3'):
        for q in sorted((out / tag).glob('*budget*.json')) if (out / tag).exists() else []:
            tot += sum(json.loads(q.read_text())['charged'].values())
    return tot


def cpu_record():
    model = None
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):
                model = line.split(':', 1)[1].strip()
                break
    except OSError:
        pass
    return {'model_name': model, 'vendor': 'AMD' if model and 'AMD' in model else 'Intel' if model and 'Intel' in model
            else None, 'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')}}


def _cp2_unambiguous(out):
    f = pathlib.Path(out) / 'cp2' / 'cp2.json'
    return f.exists() and bool(json.loads(f.read_text())['cp2'].get('unambiguous_pass'))


def cmd_cp3_train(a):
    """One CP3 part (48-77 or 78-107) of the given lineage(s) from the work dir prepared by resume-prep: the M68
    CONTROL phase process unchanged, then the part-end model + Adam + state copied to cp3_model_phase<hi>.pt /
    cp3_state_phase<hi>.json. On runners: one lineage per job, each part atomic in one job (supervisor F0' extended)."""
    if not preregistered():
        sys.exit('training needs the M75 preregistration in the ledger')
    out, work0 = pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    if not _cp2_unambiguous(out):
        sys.exit('CP3 needs an unambiguous CP2 pass (else the supervisor decides)')
    apply()
    parents = [int(x) for x in a.parents.split(',')]
    R = Run(a)
    t0 = time.time()
    res = {}

    def chain(p):
        cdir, work = out / cand(p), work0 / cand(p)
        lo, hi = cp3_bounds(int(a.from_index), int(a.upto))
        key = f'{p}_{lo}_{hi}'
        bud = m67.Budget(out / 'cp3' / f'budget_train_{key}.json', 0, (hi - lo + 1) * m61.PHASE)
        bud.write()
        meta = {'parent': p, 'indices': [lo, hi], 'starts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                'provenance': _provenance(a), 'cpu': cpu_record()}
        if not (work / f'state_phase{lo - 1}.json').exists() or (work / f'state_phase{lo}.json').exists():
            bud.note({'job': cand(p), 'stopped': f'work dir not at index {lo - 1}'})
            res[p] = 'not started'
            return
        last = lo - 1
        for j in range(lo, hi + 1):
            if time.time() - t0 > a.wall_limit_s:
                bud.note({'job': f'{cand(p)}_phase{j}', 'skipped': 'wall_limit'})
                break
            if not phase_job(R, bud, p, j, work, cdir):
                bud.note({'job': f'{cand(p)}_phase{j}', 'stopped': 'phase failed'})
                break
            last = j
        ok = False
        if last >= lo:          # the last completed index becomes the committed (resumable) checkpoint
            model = work / f'model_phase{last}.pt'
            st = json.loads((work / f'state_phase{last}.json').read_text())
            ok = st['model_sha256'] == sha256(model) and st['phase'] == last
            if ok:
                shutil.copyfile(model, cdir / f'cp3_model_phase{last}.pt')
                shutil.copyfile(work / f'state_phase{last}.json', cdir / f'cp3_state_phase{last}.json')
        meta.update(finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), wall_s=round(time.time() - t0, 1),
                    last_completed_index=last, checkpoint_committed=ok, complete=ok and last == hi)
        _w(out / 'cp3' / f'run_meta_train_{key}.json', meta)
        res[p] = 'complete' if ok and last == hi else f'checkpoint {last}' if ok else 'failed'
    _threads([(chain, (p,)) for p in parents])
    print(json.dumps({'cp3_train': res}))
    return 0 if all(v != 'failed' and v != 'not started' for v in res.values()) else 1


def cmd_cp3_eval(a):
    """Dev eval (primary, fixed by the prereg) of the committed index-107 model(s), then V (report only; cut first if
    the task's worst case would pass 16M)."""
    if not preregistered():
        sys.exit('needs the M75 preregistration in the ledger')
    out = pathlib.Path(a.out_dir)
    apply()
    devm = cp3_dev_models(out)
    parents = [int(x) for x in a.parents.split(',')]
    R = Run(a)
    res = {}

    def one(p):
        cdir = out / cand(p)
        mf = cdir / f'cp3_model_phase{CP_LAST[3]}.pt'
        st = json.loads((cdir / f'cp3_state_phase{CP_LAST[3]}.json').read_text())
        if devm.get(st['model_sha256']) != p:
            res[p] = 'index-107 model missing or sha256 mismatch'
            return
        bud = m67.Budget(out / 'cp3' / f'budget_eval_{a.what}_{p}.json', 0,
                         (CP3_DEV_WORST if a.what == 'dev' else CP3_VAL_WORST) // 3)
        bud.write()
        meta = {'parent': p, 'starts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                'provenance': _provenance(a), 'cpu': cpu_record()}
        if a.what == 'dev':
            _threads([(val_job, (R, bud, f'{cand(p)}_cp3', mf, st['model_sha256'], blk, sd,
                                 cdir / f'dev_phase{CP_LAST[3]}', 0, DEV)) for blk in DEV for sd in DEV[blk][2]])
            res[p] = 'ok' if val_summary(cdir / f'dev_phase{CP_LAST[3]}', DEV) else 'dev incomplete'
        else:   # V report only, run after every lineage's dev eval is merged; cut first if the task could pass 16M
            if task_decisions(out) + CP3_VAL_WORST <= TOTAL_BUDGET:
                _threads(val_all(R, bud, f'{cand(p)}_cp3', mf, st['model_sha256'], cdir / f'val_phase{CP_LAST[3]}',
                                 prio=1))
                meta['v_report'] = 'run'
                res[p] = 'ok' if val_summary(cdir / f'val_phase{CP_LAST[3]}') else 'v incomplete'
            else:
                bud.note({'job': f'val_{cand(p)}_cp3', 'skipped': 'task budget: V report cut first (prereg)'})
                meta['v_report'] = 'cut (task budget)'
                res[p] = 'ok'
        meta.update(finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        _w(out / 'cp3' / f'run_meta_eval_{a.what}_{p}.json', meta)
    _threads([(one, (p,)) for p in parents])
    print(json.dumps({'cp3_eval': res}))
    return 0 if all(v == 'ok' for v in res.values()) else 1


def final_from_dev(dev):
    """dev: {p: val_summary(..., DEV)} -> final criteria (brief verbatim, FINAL)."""
    s16 = {p: Fraction(dev[p]['s3_mean']) for p in PARENTS}
    sc_n = sum(dev[p]['n']['clears'] for p in PARENTS)
    sd_n = sum(dev[p]['n']['deaths'] for p in PARENTS)
    sc_e = sum(dev[p]['e']['clears'] for p in PARENTS)
    sd_e = sum(dev[p]['e']['deaths'] for p in PARENTS)
    bombs = sum(dev[p]['bombs'] for p in PARENTS)
    fo = sum(dev[p]['fatal_outward'] for p in PARENTS)
    v3, vn = verdict_stage3(s16), verdict_normal(sc_n, sd_n)
    g = guard_final(sc_e, sd_e, bombs, fo)
    arm = sum(s16.values(), Fraction(0)) / 3
    return {'S16': {str(p): float(v) for p, v in s16.items()}, 'arm_mean_S16': float(arm),
            'e28r_S16': {str(p): float(v) for p, v in FINAL['e28r_s16'].items()},
            'wins_vs_e28r_parent': sum(s16[p] > FINAL['e28r_s16'][p] for p in PARENTS),
            'normal_sum_clears': sc_n, 'normal_sum_deaths': sd_n, 'easy_sum_clears': sc_e, 'easy_sum_deaths': sd_e,
            'bombs': bombs, 'fatal_outward': fo, 'stage3': v3, 'normal': vn, 'guard': g,
            'h75': verdict_h75(v3, vn, g, True)}


def cp3_finalize(out):
    out = pathlib.Path(out)
    hi = CP_LAST[3]
    lo = CP_LAST[2] + 1
    dev = {p: val_summary(out / cand(p) / f'dev_phase{hi}', DEV) for p in PARENTS}
    complete = all(v is not None for v in dev.values())
    res = {'task': TASK_ID, 'checkpoint': 'CP3', 'preregistration': PREREGISTRATION, 'complete': complete,
           'indices': [lo, hi], 'ppo_phases_beyond_e28r': hi + 1,
           'dev': {cand(p): (val_record(v) if v else None) for p, v in dev.items()},
           'dev_difficulty_ok': all(v['difficulty_ok'] for v in dev.values() if v)}
    if complete:
        res['final'] = final_from_dev(dev)
        if not res['dev_difficulty_ok']:
            res['final']['h75'] = 'INDETERMINATE'
            res['final']['note'] = 'difficulty check failed'
    else:
        res['final'] = {'h75': 'INDETERMINATE', 'reason': 'incomplete dev evaluation'}
    # V report (training-side): index-107 vs REF / CP1 / CP2; val-best checkpoint (report only)
    ref = {p: val_summary(out / 'ref' / f'ref_{p}' / 'val') for p in PARENTS}
    vrep = {}
    for n, last in ((1, CP_LAST[1]), (2, CP_LAST[2]), (3, hi)):
        arm = {p: val_summary(out / cand(p) / f'val_phase{last}') for p in PARENTS}
        if all(arm.values()):
            vrep[f'cp{n}'] = {'arm_mean_val_score': float(sum((Fraction(arm[p]['score']) for p in PARENTS),
                                                               Fraction(0)) / 3),
                              'per_lineage': {cand(p): val_record(arm[p]) for p in PARENTS}}
    if all(ref.values()):
        vrep['ref_mean_val_score'] = float(sum((Fraction(ref[p]['score']) for p in PARENTS), Fraction(0)) / 3)
    have = [k for k in ('cp1', 'cp2', 'cp3') if k in vrep]
    vrep['val_best_checkpoint_report_only'] = max(have, key=lambda k: vrep[k]['arm_mean_val_score']) if have else None
    res['v_report_only'] = vrep
    res['training'] = {}
    for p in PARENTS:
        cdir = out / cand(p)
        ph = [json.loads(l) for l in (cdir / 'phases.jsonl').read_text().splitlines()] if (cdir / 'phases.jsonl').exists() else []
        ph = [x for x in ph if lo <= x['phase'] <= hi]
        dif = [json.loads((cdir / 'difficulty' / f'phase{j}.json').read_text()) for j in range(lo, hi + 1)
               if (cdir / 'difficulty' / f'phase{j}.json').exists()]
        ts = [json.loads(l) for l in (cdir / 'torch_seeds.jsonl').read_text().splitlines()] if (cdir / 'torch_seeds.jsonl').exists() else []
        ts = [t for t in ts if lo <= t['phase'] <= hi]
        res['training'][cand(p)] = {
            'phases_done': len(ph), 'phases_unique': len({x['phase'] for x in ph}),
            'decisions': sum(x['decisions'] for x in ph), 'episodes_started': sum(x['episodes_started'] for x in ph),
            'game_seed_range': [min(min(x['game_seeds']) for x in ph), max(max(x['game_seeds']) for x in ph)] if ph else None,
            'difficulty_reported_ok': all(x['reported'] == [m67.stage_difficulty(stage_of(x['phase']))] for x in dif)
            and len(dif) == hi - lo + 1,
            'torch_seeds_ok': [t['torch_seed'] for t in ts] == [torch_seed(p, j) for j in range(lo, lo + len(ts))]
            and len(ts) == hi - lo + 1,
            'model_sha256': json.loads((cdir / f'cp3_state_phase{hi}.json').read_text())['model_sha256']
            if (cdir / f'cp3_state_phase{hi}.json').exists() else None,
            'parts_cpu': {q.name: json.loads(q.read_text()).get('cpu') for q in sorted((out / 'cp3').glob(f'run_meta_train_{p}_*.json'))},
            'report_only': training_report(cdir, lo, hi)}
    integrity = all(t['difficulty_reported_ok'] and t['torch_seeds_ok'] and t['phases_done'] == hi - lo + 1
                    and t['phases_unique'] == hi - lo + 1 for t in res['training'].values())
    res['training_integrity'] = integrity
    if not integrity:
        res['final']['h75'] = 'INDETERMINATE'
        res['final']['integrity_note'] = 'training integrity failed (phases / torch seeds / difficulty)'
    charged = {}
    for q in sorted((out / 'cp3').glob('*budget*.json')):
        charged[q.name] = sum(json.loads(q.read_text())['charged'].values())
    res['decisions_by_file'] = charged
    res['decisions_cp3_train_val_dev'] = sum(v for k, v in charged.items() if k.startswith('budget_'))
    res['decisions_cp3_resume'] = sum(v for k, v in charged.items() if k.startswith('resume_'))
    res['hard_stop_train_val_dev'] = CP3_HARD_STOP
    res['within_hard_stop'] = res['decisions_cp3_train_val_dev'] <= CP3_HARD_STOP
    res['task_decisions'] = task_decisions(out)
    res['task_budget'] = TOTAL_BUDGET
    _w(out / 'cp3' / 'cp3.json', res)
    write_manifest(out)
    print(json.dumps({k: res[k] for k in ('final', 'complete', 'training_integrity', 'task_decisions')}, indent=1,
                     default=float))
    return 0


def write_manifest(out, name='SHA256SUMS'):
    out = pathlib.Path(out)
    files = sorted(q for q in out.rglob('*') if q.is_file() and not q.name.startswith('SHA256SUMS'))
    (out / name).write_text(''.join(f'{sha256(q)}  {q.relative_to(out)}\n' for q in files))


def cmd_recompute(a):
    """Recompute CP0 / CP1 / CP2 from the committed files (val reports, manifest)."""
    out = pathlib.Path(a.evidence_dir)
    bad = []
    if (out / 'SHA256SUMS').exists():
        bad = [nm for dg, nm in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
               if sha256(out / nm) != dg]
    res = {'manifest_mismatches': bad}
    ref = {p: val_summary(out / 'ref' / f'ref_{p}' / 'val') for p in PARENTS}
    if (out / 'cp0' / 'cp0.json').exists():
        com = json.loads((out / 'cp0' / 'cp0.json').read_text())
        _, p, blk, s = DETERMINISM_RERUN
        st = VAL[blk][0]
        rr = rerun_identical(out / 'ref' / f'ref_{p}' / 'val' / f's{st}_{s}', out / 'cp0' / 'rerun' / f's{st}_{s}')
        again = {str(x): val_record(v) for x, v in ref.items() if v}
        res['cp0_reproduced'] = again == com['ref'] and rr['identical'] == com['cp0']['rerun_identical']
    for n in (1, 2):
        f = out / f'cp{n}' / f'cp{n}.json'
        if not f.exists():
            continue
        com = json.loads(f.read_text())
        arm = {p: val_summary(out / cand(p) / f'val_phase{CP_LAST[n]}') for p in PARENTS}
        if all(arm.values()) and all(ref.values()):
            A = {p: compact(arm[p]) for p in PARENTS}
            Rf = {p: compact(ref[p]) for p in PARENTS}
            if n == 1:
                again = cp1_check(A, Rf)
            else:
                c1 = json.loads((out / 'cp1' / 'cp1.json').read_text())
                again = cp2_check(A, Rf, Fraction(str(c1['cp1']['arm_mean_val_score'])))
            mine = json.loads(json.dumps(again, default=float))
            theirs = {k: v for k, v in com[f'cp{n}'].items() if k in mine}
            res[f'cp{n}_reproduced'] = all(mine[k] == theirs.get(k) for k in mine if k not in ('pass', 'unambiguous_pass')) \
                and (mine['pass'] or not com[f'cp{n}']['pass'])
        else:
            res[f'cp{n}_reproduced'] = com[f'cp{n}'].get('pass') is False
    print(json.dumps(res))
    ok = not bad and all(v for k, v in res.items() if k.endswith('_reproduced'))
    return 0 if ok else 1


# ------------------------------------------------------------------ main
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        sys.exit(__doc__)
    mode = argv[0]
    if mode == 'phase':
        apply()
        return cmd_phase_child(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)

    def lib(s):
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
    for name in ('checks', 'cp0', 'segment'):
        s = sub.add_parser(name)
        lib(s)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--work-dir', required=True)
        s.add_argument('--nproc', type=int, default=2)
        s.add_argument('--wall-limit-s', type=float, default=WALL_LIMIT_S)
        if name == 'segment':
            s.add_argument('--cp', type=int, choices=[1, 2], required=True)
    s = sub.add_parser('resume-prep')
    lib(s)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--work-dir', required=True)
    s.add_argument('--nproc', type=int, default=2)
    s.add_argument('--cp', type=int, choices=[2, 3], required=True)
    s.add_argument('--parents', default='')
    s.add_argument('--from-index', type=int, default=None)
    for name in ('cp3-train', 'cp3-eval'):
        s = sub.add_parser(name)
        lib(s)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--work-dir', required=True)
        s.add_argument('--nproc', type=int, default=2)
        s.add_argument('--parents', required=True)
        s.add_argument('--wall-limit-s', type=float, default=CP3_PART_WALL_S)
        if name == 'cp3-train':
            s.add_argument('--from-index', type=int, default=CP_LAST[2])
            s.add_argument('--upto', type=int, default=CP_LAST[3])
        else:
            s.add_argument('--what', choices=['dev', 'v'], default='dev')
    s = sub.add_parser('restore')
    lib(s)
    s.add_argument('--parent', type=int, choices=PARENTS, required=True)
    s.add_argument('--phase', type=int, choices=range(N_INDICES), required=True)
    s.add_argument('--source', choices=['m68', 'm75'], default='m68')
    s.add_argument('--out', required=True)
    s = sub.add_parser('val-episode')
    lib(s)
    for k in ('--model', '--model-sha256', '--out-prefix'):
        s.add_argument(k, required=True)
    s.add_argument('--stage', type=int, choices=[1, 3], required=True)
    s.add_argument('--difficulty', type=int, choices=[EASY, NORMAL], required=True)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--set', choices=['val', 'dev'], default='val')
    for name in ('cp0-finalize', 'cp1-finalize', 'cp2-finalize', 'cp3-finalize', 'recompute'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = ap.parse_args(argv)
    if a.mode in ('restore',):
        apply()
    return {'checks': cmd_checks, 'cp0': cmd_cp0, 'segment': cmd_segment, 'restore': cmd_restore,
            'resume-prep': cmd_resume_prep, 'cp3-train': cmd_cp3_train, 'cp3-eval': cmd_cp3_eval,
            'cp3-finalize': lambda x: cp3_finalize(x.evidence_dir),
            'val-episode': cmd_val_episode, 'cp0-finalize': lambda x: cp0_finalize(x.evidence_dir),
            'cp1-finalize': lambda x: segment_finalize(x.evidence_dir, 1),
            'cp2-finalize': lambda x: segment_finalize(x.evidence_dir, 2), 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
