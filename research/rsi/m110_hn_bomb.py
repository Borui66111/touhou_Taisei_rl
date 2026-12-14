#!/usr/bin/env python3
"""M110 (LONG, lane A): learned Bomb on Hard / Normal phases (HN) vs a matched continuation (CONT) from ARM-B-89.

Brief claude/taisei-rsi-worker-brief-20261212.md rank 1 (M110 text = brief 2026-12-11-f verbatim; supervisor Cycle 72).
H110: continuing ARM-B-89 with Stage 1 Hard and Stage 3 Normal phases (S3 Easy share unchanged at 1/2) gives learned-only
Hard / Stage 3 Normal survival >= 1.15x the same continuation on M106's schedule, without losing Stage 3 Easy.
Secondary (scale, G7 a): does M106's own schedule keep improving from 89 to 107?

THIN WRAPPER over research/rsi/m106_learned_bomb.py (sha256 pinned, never edited; the committed successor 2e6ad936 of
69ec8777, as M111 pins it) and through it the pinned m90 / m87 / m75 / m67 / m61 phase process. The training stack is
M106's ARM-B byte for byte (m106.install106('bomb', ...): S30F rollouts through tti_shield_bomb.BombGuard with the M98
rule ON, executed by the pinned Bomb env; aux movement label = the S30F action on overrides; skill head unforced (native
mask); executed skill = the rule's; skill aux CE lambda 1 on 64 uniform + 8 label-1 states, FIFO 200k). Both arms start
from the same ARM-B-89 chain state per lineage and use the same rollout block and torch seeds per index (M106 uses 3
episodes per phase, so the episode counter -- and with it the game seeds -- is the same per index in both arms):
  * CONT = M106's schedule continued: even index -> S3 Easy, odd -> S1 Normal (indices 90..107).
  * HN   = j mod 4: 0 -> S3 Easy, 1 -> S1 Hard, 2 -> S3 Easy, 3 -> S3 Normal.
ONE variable differs between the arms: the (stage, difficulty) of the phase. Rebinding is constants only (m75.stage_of,
m61.STAGE_OF_PHASE, m67.STAGE_DIFF of the one phase a phase process trains, rollout blocks, names, budget).
  * Parent per lineage = M106 ARM-B index-89 chain state (cp2_model_phase89.pt, model + Adam; m106.committed_model gate:
    file == state == runner manifest; read only). FIFO windows at index 90 = ARM-B's own 82..89 via the PINNED lane-B
    M111 `prepare` / `restore` code (m111_late_exposure.py, sha256 pinned, never edited; digest-checked replay of
    ARM-B's committed steps logs with the committed Bomb-env steps). Only the CP1 runner and the checks use it.
  * Evaluation: LEARNED-ONLY = M87 CP2's dev child (m87.cmd_dev_episode: deterministic argmax, wall mask on) with the
    skill head UNFORCED (native-masked argmax, stock-masked; M106's 'unforced' val observer underneath, report only), no
    shield, no rule; M109's read-only stage observer (fail closed); M106's difficulty stamp (Hard name); cap 20,000;
    value = 20,000 if cleared else alive frames.
Modes: phase / val-episode (children), m110-cp1 / m110-cp2 (runner entries), checks / seed-scan / cp1-compute /
  cp2-compute (worker side).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pathlib
import queue
import re
import shutil
import sys
import threading
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

TASK_ID, EXPERIMENT = 'M110', 'E42hnbomb'
PREREG_MARK = 'M110 preregistration'
CP1_MARK = 'M110 CP1'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm110_hn_bomb_20261212'
M106_SHA256 = '2e6ad936b57a602e35009a0909b329dcf4099f0a8b20a2f007bde04bdf6d785c'   # m106_learned_bomb.py @ 4a3a75ef
M109_SHA256 = 'c3e08e47cffcb288d099d44f98c8f1243ac4b7ad3fb4a40a30d88ea4d913f13d'   # m109 (stage observer)
M111_SHA256 = 'f180d4f7628447a1c9b187f8cff41998c510de62832a77a344156932ad8cfa98'                                                     # m111 (prepare / restore only)
M97_SHA256 = 'dfb0df9710e2ee75e1844d8a3ac502134ab64fbae69d9b72e76c54eb4728f4cf'    # m97 (read-only native observer; replay)
M106_CP1_JOB = 'm106-cp1-20261211'
M106_RESULTS = HERE / 'fanout' / 'results' / M106_CP1_JOB
PARENTS = [48500, 48600, 48700]
ARMS = ('cont', 'hn')
START, LO, CP1_INDEX, HI = 89, 90, 98, 107
EASY, NORMAL, HARD = 1, 2, 3
DEFAULT_STAGE_DIFF = {3: EASY, 1: NORMAL}           # m67.STAGE_DIFF of the recipe (M106's schedule)
BLOCK110 = {48500: 137000, 48600: 137200, 48700: 137400}
BLOCK_WIDTH110 = 200
LANE_A110 = (137000, 137999)
SCAN_BLOCKS = [(137000, 137999)]
RESERVED = (137600, 137999)                         # validation + pipeline: never a rollout seed
PIPELINE_SEEDS = list(range(137990, 138000))        # step 0 / checks only (never counted)
SMOKE_STEPS = 8_192
CAP20 = 20_000
VAL110 = {'s1h': (1, HARD, list(range(137800, 137808))),
          's3n': (3, NORMAL, list(range(137850, 137858))),
          's3e': (3, EASY, list(range(137900, 137908))),
          's1e': (1, EASY, list(range(137950, 137954)))}
DEV_SEEDS = list(range(42152, 42168))
DEV110 = {'s1h': (1, HARD, DEV_SEEDS), 's3n': (3, NORMAL, DEV_SEEDS), 's3e': (3, EASY, DEV_SEEDS),
          's1n': (1, NORMAL, DEV_SEEDS), 's1e': (1, EASY, DEV_SEEDS)}
SEALED = range(43000, 43100)
# CP2 dev design, queue order = priority: criteria (H110 + scale secondary) first, report-only entries last (cut first)
CP2_PRIMARY = [('hn', 's1h'), ('hn', 's3n'), ('hn', 's3e'), ('cont', 's1h'), ('cont', 's3n'), ('cont', 's3e'),
               ('hn', 's1n'), ('hn', 's1e')]
CP2_REPORT = [('cont', 's1n'), ('cont', 's1e')]
CP2_ENTRIES = CP2_PRIMARY + CP2_REPORT
# identity of the evaluation child: M106 ARM-B index-80 of 48600, unforced, on its committed val episode s3e 136800
IDENTITY_VAL = (48600, 's3e', 136800)
# identity of the training child: indices 81 and 82 of ARM-B 48600 from its committed index-80 state (CONT wiring with
# M106's blocks); index 82's committed rollouts are sampled from the index-81 model, so they verify the index-81 update
IDENTITY_TRAIN = (48600, (81, 82))
SMOKES = (('s1h', 1, HARD), ('s3n', 3, NORMAL))     # HN's new (stage, difficulty) pairs, smoke phases at index 90
# budgets (decisions)
PHASE_DECISIONS = 25_088
EP_WORST = CAP20 + 15
WINDOW_DECISIONS = 8 * PHASE_DECISIONS                                        # 200,704
TRAIN_JOB = 2 * (HI - LO + 1) * PHASE_DECISIONS                               # 903,168
VAL_JOB_WORST = 2 * sum(len(v[2]) for v in VAL110.values()) * EP_WORST        # 56 x 20,015 = 1,120,840
JOB_HARD_STOP = 2_225_000          # 200,704 + 903,168 + 1,120,840 = 2,224,712 (worst case fits; realistic ~1.75M)
CP2_JOB_HARD_STOP = 1_900_000      # primary 128 dev episodes (realistic ~1.4M) + report 32 (cut first)
CHECKS_HARD_STOP = 650_000
BUDGET, TOTAL_HARD_STOP = 11_000_000, 13_000_000
JOB_WALL_S = 5.0 * 3600            # chain launch cutoff (job timeout 330 min incl. setup)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
CP1_JOB = 'm110-cp1-20261212'
CP2_JOB = 'm110-cp2-20261212'

# criteria (brief 2026-12-11-f, verbatim)
CP1_RATIO, CP1_S3_MIN, CP1_EASY_MIN = Fraction(108, 100), Fraction(95, 100), 11
UN_RATIO, UN_S3, UN_EASY = Fraction(112, 100), Fraction(98, 100), 12
CP2_RATIO, CP2_S3_MIN, CP2_NORMAL_MIN, CP2_EASY_MIN = Fraction(115, 100), Fraction(95, 100), 42, 46
FALSIFY_RATIO = Fraction(103, 100)
ARMB89_DEV_S3E = Fraction(1357600, 100)               # 13,576.00 = M106 ARM-B-89 S3 Easy dev 20k mean (cp2.json)
SCALE_RATIO, SCALE_CLEARS = Fraction(105, 100), 14    # 1.05 x 13,576.00 = 14,254.80


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def cand(p, who):
    return f'm110_{who}_of_{p}'


# ------------------------------------------------------------------ pure rules (tested)
def phase_sd(arm, j, base_stage_of=None):
    """(stage, difficulty) of index j in an arm. j <= 89: M106's recipe (base_stage_of, default difficulty);
    CONT: even S3 Easy, odd S1 Normal; HN: j mod 4 -> S3 Easy, S1 Hard, S3 Easy, S3 Normal."""
    if j <= START:
        s = base_stage_of(j) if base_stage_of else (3 if j % 2 == 0 else 1)
        return s, DEFAULT_STAGE_DIFF[s]
    if arm == 'cont':
        return (3, EASY) if j % 2 == 0 else (1, NORMAL)
    if arm == 'hn':
        return {0: (3, EASY), 1: (1, HARD), 2: (3, EASY), 3: (3, NORMAL)}[j % 4]
    raise ValueError(arm)


def value20(rep):
    """Value at the 20k cap: 20,000 if cleared, else alive frames."""
    return CAP20 if rep.get('cleared') else int(rep['alive_frames'])


def mean(xs):
    xs = list(xs)
    return Fraction(sum(xs), len(xs))


def _hn_parts(v, who):
    hard = mean(x for p in PARENTS for x in v[who][p]['h_values'])
    return hard


def cp1_rule(v):
    """v = {who: {p: {'h_values': [16 value20 (8 S1 Hard + 8 S3 Normal)], 's3_values': [8 value20 S3 Easy],
    'e_clears': int}}} (val, learned-only; who = 'hn' = HN-98, 'cont' = CONT-98). PASS iff HN (S1H + S3N) 20k mean
    (48 episodes) >= 1.08 x CONT's AND HN S3 Easy 20k mean (24) >= 0.95 x CONT's AND HN S1 Easy >= 11/12. Unambiguous
    (self-continue) iff >= 1.12 x, S3 >= 0.98 x and S1 Easy 12/12; otherwise a pass stops for the supervisor.
    FALSIFIED iff the (S1H + S3N) ratio < 1.03; a non-pass otherwise is INDETERMINATE (stop for the supervisor)."""
    a, c = _hn_parts(v, 'hn'), _hn_parts(v, 'cont')
    a3 = mean(x for p in PARENTS for x in v['hn'][p]['s3_values'])
    c3 = mean(x for p in PARENTS for x in v['cont'][p]['s3_values'])
    ec = sum(int(v['hn'][p]['e_clears']) for p in PARENTS)
    r, r3 = a / c, a3 / c3
    cond = {'hn_ratio': r >= CP1_RATIO, 's3_ratio': r3 >= CP1_S3_MIN, 'easy': ec >= CP1_EASY_MIN}
    un = {'hn_ratio': r >= UN_RATIO, 's3_ratio': r3 >= UN_S3, 'easy': ec >= UN_EASY}
    ok = all(cond.values())
    unamb = bool(ok and all(un.values()))
    verdict = ('PASS_UNAMBIGUOUS' if unamb else 'PASS_STOP') if ok else ('FALSIFIED' if r < FALSIFY_RATIO
                                                                           else 'INDETERMINATE')
    return {'conditions': cond, 'unambiguous_by_condition': un, 'pass': ok, 'unambiguous_pass': unamb,
            'verdict': verdict, 'hn_mean_20k': {'hn': a, 'cont': c}, 'hn_ratio': r,
            's3_mean_20k': {'hn': a3, 'cont': c3}, 's3_ratio': r3, 'easy_clears': ec}


def cp2_rule(v):
    """v = {'hn': {p: {'h_values': [32], 's3_values': [16], 'n_clears': int, 'e_clears': int}},
            'cont': {p: {'h_values': [32], 's3_values': [16]}}}   (dev 42152-42167, learned-only)
    SUPPORTED iff HN-107 (S1H + S3N) 20k mean >= 1.15 x CONT-107 AND S3 Easy 20k >= 0.95 x CONT-107 AND HN S1 Normal
    >= 42/48 AND HN S1 Easy >= 46/48. FALSIFIED iff the (S1H + S3N) ratio < 1.03. Else INDETERMINATE."""
    a, c = _hn_parts(v, 'hn'), _hn_parts(v, 'cont')
    a3 = mean(x for p in PARENTS for x in v['hn'][p]['s3_values'])
    c3 = mean(x for p in PARENTS for x in v['cont'][p]['s3_values'])
    nc = sum(int(v['hn'][p]['n_clears']) for p in PARENTS)
    ec = sum(int(v['hn'][p]['e_clears']) for p in PARENTS)
    r, r3 = a / c, a3 / c3
    cond = {'hn_ratio': r >= CP2_RATIO, 's3_ratio': r3 >= CP2_S3_MIN, 'normal': nc >= CP2_NORMAL_MIN,
            'easy': ec >= CP2_EASY_MIN}
    verdict = 'SUPPORTED' if all(cond.values()) else 'FALSIFIED' if r < FALSIFY_RATIO else 'INDETERMINATE'
    return {'conditions': cond, 'verdict': verdict, 'hn_mean_20k': {'hn': a, 'cont': c}, 'hn_ratio': r,
            's3_mean_20k': {'hn': a3, 'cont': c3}, 's3_ratio': r3, 'normal_clears': nc, 'easy_clears': ec}


def scale_rule(values, clears):
    """Secondary (scale, preregistered): CONT-107 S3 Easy dev (48 episodes). SUPPORTED iff mean >= 1.05 x 13,576.00
    (= 14,254.80) AND clears >= 14/48; FALSIFIED iff mean < 13,576.00; else INDETERMINATE."""
    m = mean(values)
    sup = m >= SCALE_RATIO * ARMB89_DEV_S3E and int(clears) >= SCALE_CLEARS
    verdict = 'SUPPORTED' if sup else 'FALSIFIED' if m < ARMB89_DEV_S3E else 'INDETERMINATE'
    return {'verdict': verdict, 'cont107_s3e_mean_20k': m, 'clears': int(clears),
            'bar_mean': SCALE_RATIO * ARMB89_DEV_S3E, 'bar_clears': SCALE_CLEARS, 'falsify_below': ARMB89_DEV_S3E}


def smoke_label_check(labels, bomb_rec):
    """Labels = 1 exactly on the confirmed rule Bombs (bombs_used_delta > 0) and never on a dead-state request
    (the same rule as M111's)."""
    lab1 = [g for g, x in enumerate(labels) if int(x) == 1]
    conf = [int(b['step']) for b in bomb_rec.get('bombs', []) if int(b.get('bombs_used_delta', 0)) > 0]
    dead = [int(b['step']) for b in bomb_rec.get('bombs', []) if not (b.get('alive') or [True])[0]]
    return {'label1': len(lab1), 'confirmed': len(conf), 'labels_equal_confirmed': lab1 == conf,
            'dead_state_requests': len(dead), 'dead_state_labelled': sum(1 for g in dead if g in set(lab1)),
            'ok': bool(lab1 == conf and not any(g in set(lab1) for g in dead))}


def genuine_learned(rep, obs, difficulty, cap=CAP20):
    """Report-only genuine-clear check of a learned-only episode replayed under M97's read-only native observer
    (M97's checks with Bombs allowed -- learned Bombs are the policy's own -- and the configured difficulty):
    -> (bool, failed checks)."""
    fin = obs.get('final') or {}
    checks = {'report_cleared': bool(rep.get('cleared')),
              'status_won': fin.get('episode_status') == 2,
              'stage_clear_flag': int(fin.get('stage_clear', 0)) != 0,
              'no_game_over': int(fin.get('game_over', 1)) == 0,
              'before_cap': int(rep['frames']) < cap,
              'not_practice': int(fin.get('practice_mode', 1)) == 0,
              'no_continues': int(fin.get('continues_used', 1)) == 0,
              'bombs_native_equal_report': int(fin.get('bombs_used', -1)) == int(rep.get('bombs_used', -2)),
              'difficulty': int(fin.get('difficulty', -1)) == int(difficulty),
              'stock_config': obs.get('config_stock') is True}
    return all(checks.values()), sorted(k for k, v in checks.items() if not v)


def _ledger_events():
    if not LEDGER.exists():
        return []
    return [json.loads(line) for line in LEDGER.read_text().splitlines() if line.strip()]


def prereg_id():
    for e in _ledger_events():
        if e.get('kind') == 'experiment_plan' and PREREG_MARK in json.dumps(e) and \
                str(e.get('intervention', '')).startswith(TASK_ID):
            return e['event_id']
    return None


def cp2_gate(events):
    """Gate for every dev episode (pure; tested): the M110 CP1 measurement event id if it records an unambiguous pass
    (preregistered self-continue rule); else None."""
    for e in events:
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) and \
                e.get('status') == 'succeeded' and m.get('cp1_unambiguous') is True:
            return e['event_id']
    return None


def cp2_gate_id():
    return cp2_gate(_ledger_events())


# ------------------------------------------------------------------ wiring
def m106mod():
    if sha256(HERE / 'm106_learned_bomb.py') != M106_SHA256:
        raise SystemExit('m106_learned_bomb.py differs from the pinned M106 driver (sha256)')
    import m106_learned_bomb as m106
    return m106


def m109mod():
    if sha256(HERE / 'm109_stage_exposure.py') != M109_SHA256:
        raise SystemExit('m109_stage_exposure.py differs from its pin (sha256)')
    import m109_stage_exposure as m109
    return m109


def m111mod():
    if sha256(HERE / 'm111_late_exposure.py') != M111_SHA256:
        raise SystemExit('m111_late_exposure.py differs from its pin (sha256)')
    import m111_late_exposure as m111
    return m111


# arm / index / smoke of the current phase process (set by cmd_phase before bind); identity: M106 blocks + schedule
_STATE = {'identity': False, 'arm': None, 'j': None, 'smoke': None}


def bind():
    """M106's bind() (M90 -> M87 rebound, pins checked), then M110's names, lane-A blocks, index range, budget; M90's
    bind / ME rebound so that re-entry comes here. identity: M106's own blocks / schedule, indices 81..82."""
    m106 = m106mod()
    import m90_scale_distill as m90
    m87 = m106.bind()
    m87.TASK_ID, m87.EXPERIMENT, m87.PREREG_MARK = TASK_ID, EXPERIMENT, PREREG_MARK
    m87.prereg_id = prereg_id
    m87.OUT_DIR = OUT_DIR
    if _STATE['identity']:
        m87.BLOCK87, m87.BLOCK_WIDTH87, m87.LANE_B = dict(m106.BLOCK106), m106.BLOCK_WIDTH106, m106.LANE_A106
        m87.START, m87.LO, m87.HI = IDENTITY_TRAIN[1][0] - 1, IDENTITY_TRAIN[1][0], IDENTITY_TRAIN[1][-1]
    else:
        m87.BLOCK87, m87.BLOCK_WIDTH87, m87.LANE_B = dict(BLOCK110), BLOCK_WIDTH110, LANE_A110
        m87.START, m87.LO, m87.HI = START, LO, HI
    m87.ME = list(ME)
    m87.M87_BUDGET = TOTAL_HARD_STOP
    m87.apply87 = apply110
    m90.bind, m90.ME = bind, list(ME)
    return m87


def apply110():
    """M106's apply106 (M87's apply87 = M75 recipe + rebound constants + M106 reserved range), then -- in a phase
    process of arm A at index j -- the arm's stage schedule for 90..107 and the difficulty of index j's stage
    (m67.STAGE_DIFF holds the recipe default for every other stage); smoke: the smoke's (stage, difficulty); the M110
    reserved range forbidden for rollouts."""
    m106 = m106mod()
    m75 = m106.apply106()
    m61, m67 = m75.m61, m75.m67
    if not hasattr(m75, '_m110_base_stage_of'):
        m75._m110_base_stage_of = m75.stage_of
    base = m75._m110_base_stage_of
    m67.STAGE_DIFF.clear()
    m67.STAGE_DIFF.update(DEFAULT_STAGE_DIFF)
    arm = _STATE['arm']
    if arm in ARMS and not _STATE['identity']:
        m75.stage_of = lambda j: phase_sd(arm, j, base)[0]
        m61.STAGE_OF_PHASE = [m75.stage_of(j) for j in range(len(m61.STAGE_OF_PHASE))]
        if _STATE['smoke'] is not None:
            s, d = _STATE['smoke']
            m67.STAGE_DIFF[s] = d
        elif _STATE['j'] is not None:
            s, d = phase_sd(arm, _STATE['j'], base)
            m67.STAGE_DIFF[s] = d
    if RESERVED not in m61.FORBIDDEN_RANGES:
        m61.FORBIDDEN_RANGES = list(m61.FORBIDDEN_RANGES) + [RESERVED]
    m61.seed_audit()
    return m75


# ------------------------------------------------------------------ models (fail-closed gates)
def ref_model(p, index=START):
    """M106 ARM-B committed index-80 / 89 model (m106.committed_model: file == state == M106 runner manifest)."""
    return m106mod().committed_model(p, 'bomb', index)


def job_model(model, index, who):
    """Arm model inside a runner job: file == the <tag>_state_phase<index>.json next to it, in an m110_<who>_of_<p>
    directory."""
    mf = pathlib.Path(model)
    tag = mf.name.split('_model_phase')[0]
    st = json.loads((mf.parent / f'{tag}_state_phase{index}.json').read_text())
    h = sha256(mf)
    if mf.name != f'{tag}_model_phase{index}.pt' or st.get('phase') != index or h != st['model_sha256'] or \
            not mf.parent.name.startswith(f'm110_{who}_of_'):
        raise SystemExit(f'M110 {who} index-{index} gate failed (job-local model)')
    return mf, h


def committed_arm(p, who, index, results=None):
    """Arm index-98 / 107 model from the committed CP1 runner outputs: file == state == manifest."""
    tag = 'cp1' if index == CP1_INDEX else 'cp2'
    d = pathlib.Path(results or HERE / 'fanout' / 'results' / CP1_JOB) / f'cp1-{p}'
    mf = d / cand(p, who) / f'{tag}_model_phase{index}.pt'
    st = json.loads((d / cand(p, who) / f'{tag}_state_phase{index}.json').read_text())
    man = {rel: h for h, _, rel in (l.partition('  ') for l in (d / 'SHA256SUMS').read_text().splitlines())}
    h = sha256(mf)
    if st.get('phase') != index or h != st['model_sha256'] or \
            man.get(f'{cand(p, who)}/{tag}_model_phase{index}.pt') != h:
        raise SystemExit(f'M110 {who} index-{index} sha256 gate failed for {p}')
    return mf, h


def m106_src(p):
    return M106_RESULTS / f'cp1-{p}' / f'm106_bomb_of_{p}'


def prepare(a, R, bud, p, rec, at, name):
    """Work dir `name` at index `at` (89: M110 arms; 80: identity) = the PINNED M111 prepare (M106 ARM-B committed
    model + Adam, gated; FIFO window by digest-checked replay of ARM-B's committed phases; episode counter 0 at 89 /
    M106's at 80). Re-binds M110 afterwards (m111.prepare binds M111's constants in this process)."""
    m111 = m111mod()
    try:
        return m111.prepare(a, R, bud, p, rec, at, name)
    finally:
        bind()


# ------------------------------------------------------------------ phase child (training): M106 ARM-B stack
def _pop(argv, key, flag=False):
    if key not in argv:
        return None
    i = argv.index(key)
    if flag:
        argv.pop(i)
        return True
    v = argv[i + 1]
    del argv[i:i + 2]
    return v


def cmd_phase(argv):
    argv = list(argv)
    arm = _pop(argv, '--arm')
    if arm not in ARMS:
        sys.exit('--arm cont|hn')
    _STATE['identity'] = bool(_pop(argv, '--identity', flag=True))
    smoke_diff = _pop(argv, '--smoke-difficulty')
    j = int(argv[argv.index('--phase') + 1])
    p = int(argv[argv.index('--parent') + 1])
    _STATE['arm'], _STATE['j'] = arm, j
    if '--smoke-stage' in argv:
        s = int(argv[argv.index('--smoke-stage') + 1])
        if smoke_diff is None or (s, int(smoke_diff)) not in {(x[1], x[2]) for x in SMOKES} or arm != 'hn':
            sys.exit('smoke: HN arm, (stage, difficulty) in the preregistered smoke list only')
        _STATE['smoke'] = (s, int(smoke_diff))
    m106 = m106mod()
    m87 = bind()
    if _STATE['identity'] or _STATE['smoke']:
        m87.prereg_id = lambda: 'checks'                 # step 0 only: identity / smoke phases (never counted)
        if _STATE['identity'] and (arm != 'cont' or p != IDENTITY_TRAIN[0] or j not in IDENTITY_TRAIN[1]):
            sys.exit('identity: CONT wiring, indices 81-82 of lineage 48600 only')
    else:
        if prereg_id() is None:
            sys.exit('M110 training phases need the M110 preregistration in the ledger')
        if not LO <= j <= HI:
            sys.exit('M110 trains indices 90-107 only')
    m106.install106('bomb', p, j, argv[argv.index('--work-dir') + 1], argv[argv.index('--cdir') + 1])
    return m87.cmd_phase(argv + ['--arm', 'ctrl'])      # M87's own S30 shield is NOT installed ('ctrl' path)


# ------------------------------------------------------------------ val / dev child (learned-only, skill unforced)
def cmd_val_episode(argv):
    """One learned-only episode = m87.cmd_dev_episode with the skill head unforced, M106's read-only val observer and
    M109's stage observer underneath, cap 20k; gates: val (CP1; job-local index-98 arm models; after the
    preregistration), dev (CP2; committed index-107 arm models; after an unambiguous CP1 event), identity (checks:
    ARM-B 48600 index 80 on M106's committed val episode s3e 136800), pipeline (ARM-B-89 on 137990-137999)."""
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'model', 'model-sha256', 'parent', 'who', 'block', 'seed', 'out-prefix'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--set', choices=['val', 'dev', 'identity', 'pipeline'], default='val')
    a = ap.parse_args(argv[1:])
    p, who, blk, seed = int(a.parent), a.who, a.block, int(a.seed)
    if p not in PARENTS or who not in ARMS + ('ref',) or seed in SEALED:
        sys.exit('lineage / model / seed not allowed')
    if a.set == 'val':
        if prereg_id() is None:
            sys.exit('M110 validation episodes need the M110 preregistration in the ledger')
        if who not in ARMS or blk not in VAL110 or seed not in VAL110[blk][2]:
            sys.exit('M110 validation: arm models on val seeds only')
        stage, d, _ = VAL110[blk]
        mf, h = job_model(a.model, CP1_INDEX, who)
    elif a.set == 'dev':
        if prereg_id() is None or cp2_gate_id() is None:
            sys.exit('M110 dev episodes need the preregistration and an unambiguous CP1 pass in the ledger')
        if blk not in DEV110 or seed not in DEV_SEEDS or (who, blk) not in CP2_ENTRIES:
            sys.exit('M110 dev: the preregistered (model, block) entries on 42152-42167 only')
        stage, d, _ = DEV110[blk]
        mf, h = committed_arm(p, who, HI)
    elif a.set == 'identity':
        if (p, who, blk, seed) != (IDENTITY_VAL[0], 'ref', IDENTITY_VAL[1], IDENTITY_VAL[2]):
            sys.exit('identity: ARM-B 48600 index 80 on M106 committed val episode s3e 136800 only')
        stage, d = 3, EASY
        mf, h = ref_model(p, 80)
    else:
        if seed not in PIPELINE_SEEDS or blk not in VAL110 or who != 'ref':
            sys.exit('pipeline: ARM-B-89 on seeds 137990-137999 only')
        stage, d, _ = VAL110[blk]
        mf, h = ref_model(p)
    if a.model_sha256 != h or sha256(a.model) != h or pathlib.Path(a.model).resolve() != pathlib.Path(mf).resolve():
        sys.exit('model gate failed')
    m106 = m106mod()
    m109 = m109mod()
    m87 = bind()
    if a.set in ('identity', 'pipeline'):
        m87.prereg_id = lambda: a.set
    m87.addendum_id = lambda: TASK_ID
    m87.ARMS = (who,)
    m87.CP2_BLOCKS = {who: (blk,)}
    m87.DEV_SEEDS = [seed]
    m87.DEV87 = {blk: (stage, d, [seed])}
    m87.CP2_CAP = CAP20
    m87.index71_model = lambda q, arm, results=None: (mf, h)
    m106.install_val_observer(a.out_prefix, 'unforced')
    m109.install_stage_observer(a.out_prefix, stage)
    import m56_normal_gate as m56
    m56._stamp_report = m106.stamp_report
    return m87.cmd_dev_episode(['dev-episode', '--library', a.library, '--resource-path', a.resource_path,
                                '--model', str(mf), '--model-sha256', h, '--parent', str(p), '--arm', who,
                                '--block', blk, '--seed', str(seed), '--out-prefix', a.out_prefix])


def ep_prefix(out, p, who, blk, seed, what, index, design):
    stage = design[blk][0]
    return pathlib.Path(out) / cand(p, who) / f'{what}_phase{index}' / 'unforced' / blk / f's{stage}_{seed}'


def _ep_done(prefix):
    return all(pathlib.Path(f'{prefix}.{s}').exists() for s in ('report.jsonl.gz', 'difficulty.json', 'fatal.json',
                                                                 'skill.json', 'stage.json'))


def read_gz(p):
    with gzip.open(p, 'rt') as f:
        return [json.loads(line) for line in f if line.strip()]


def _ep_used(prefix, rc, worst):
    if rc == 0 and _ep_done(prefix):
        pathlib.Path(f'{prefix}.stderr.txt').unlink(missing_ok=True)
        return int(read_gz(f'{prefix}.report.jsonl.gz')[0]['frames'])
    return worst


def episode_cmd(a, model, sha, p, who, blk, seed, prefix, what):
    return ME + ['val-episode', '--library', a.library, '--resource-path', a.resource_path, '--model', str(model),
                 '--model-sha256', sha, '--parent', str(p), '--who', who, '--block', blk, '--seed', str(seed),
                 '--out-prefix', str(prefix), '--set', what]


def val_jobs(R, bud, a, p, who, model, sha, out, prio):
    """[(fn, args)] of one arm's 28 CP1 validation episodes (each reserves its worst case once it holds a slot)."""
    jobs = []
    for blk, (stage, d, seeds) in VAL110.items():
        for s in seeds:
            prefix = ep_prefix(out, p, who, blk, s, 'val', CP1_INDEX, VAL110)
            if _ep_done(prefix):
                continue
            prefix.parent.mkdir(parents=True, exist_ok=True)
            jobs.append((R.job, (bud, f'val_{who}_{p}_{blk}_{s}', EP_WORST,
                                 episode_cmd(a, model, sha, p, who, blk, s, prefix, 'val'),
                                 str(prefix) + '.stderr.txt', prio, None,
                                 (lambda pr: (lambda rc: _ep_used(pr, rc, EP_WORST)))(prefix))))
    return jobs


def _phase_cmd(a, p, j, w, cdir, arm, extra=()):
    return ME + ['phase', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(p),
                 '--phase', str(j), '--work-dir', str(w), '--cdir', str(cdir), '--buffer-dir', str(w / 'rebuild'),
                 '--arm', arm] + list(extra)


# ------------------------------------------------------------------ replay child (report only)
def m97mod():
    if sha256(HERE / 'm97_s3_clear_confirm.py') != M97_SHA256:
        raise SystemExit('m97_s3_clear_confirm.py differs from its pin (sha256)')
    import m97_s3_clear_confirm as m97
    return m97


def cmd_replay(argv):
    """Open-loop replay of one committed M110 learned-only episode (report only): fresh process, native TaiseiEnv with
    the episode's (stage, difficulty, 20k cap) from its block, executed (movement, skill) actions from the trace, M97's
    read-only native observer underneath; compares final digest, frames, deaths, Bombs and cleared with the committed
    report; genuine_learned on the native final flags."""
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        ap.add_argument(f'--{k}', required=True)
    a = ap.parse_args(argv[1:])
    pre = pathlib.Path(a.episode_prefix).resolve()
    res_root = (HERE / 'fanout' / 'results').resolve()
    if not any(str(pre).startswith(str(res_root / j)) for j in (CP1_JOB, CP2_JOB)):
        sys.exit('replay: committed M110 runner episodes only')
    blk, seed = pre.parent.name, int(pre.name.split('_')[1])
    design = DEV110 if '/dev_phase' in str(pre) else VAL110
    if blk not in design or seed not in design[blk][2]:
        sys.exit('replay: unknown block / seed')
    stage, d = design[blk][0], design[blk][1]
    m97 = m97mod()
    from native_rl.env import EnvConfig, REWARD_PRESETS, TaiseiEnv
    rep = read_gz(f'{pre}.report.jsonl.gz')[0]
    trace = read_gz(f'{pre}.trace.jsonl.gz')
    if len(trace) > EP_WORST:
        sys.exit('replay longer than its limit')
    out = pathlib.Path(a.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    cls = m97.make_obs_class(TaiseiEnv, f'{out}.m97obs.json')
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=stage, difficulty=d,
                    practice=False, max_frames=CAP20, **REWARD_PRESETS['v2.1'])
    t0, steps, info, term, obs = time.time(), 0, {}, False, {}
    with cls(cfg) as env:
        obs, info = env.reset(seed=seed)
        for row in trace:
            obs, _, term, trunc, info = env.step((int(row['movement_action']), int(row['skill_action'])))
            steps += 1
            if term or trunc:
                break
        deaths = int(obs['deaths'])
    ob = json.loads(pathlib.Path(f'{out}.m97obs.json').read_text())
    g, failed = genuine_learned(rep, ob, d)
    res = {'episode': str(pre.relative_to(HERE)), 'block': blk, 'seed': seed, 'stage': stage, 'difficulty': d,
           'trace_rows': len(trace), 'steps': steps, 'final_digest': str(int(info['digest'])),
           'committed_digest': str(rep.get('digest')), 'frames': int(info['frames']),
           'committed_frames': int(rep['frames']), 'deaths': deaths, 'committed_deaths': int(rep['deaths']),
           'won': bool(info.get('won')), 'committed_cleared': bool(rep.get('cleared')),
           'native_bombs_used': (ob.get('final') or {}).get('bombs_used'), 'committed_bombs_used': rep.get('bombs_used'),
           'native_final': ob.get('final'), 'genuine': g, 'genuine_failed_checks': failed,
           'trace_sha256': sha256(f'{pre}.trace.jsonl.gz'), 'report_sha256': sha256(f'{pre}.report.jsonl.gz'),
           'wall_s': round(time.time() - t0, 1)}
    res['digest_equal'] = res['final_digest'] == res['committed_digest']
    res['pass'] = bool(res['digest_equal'] and res['frames'] == res['committed_frames'] and steps == len(trace) and
                       deaths == res['committed_deaths'] and res['won'] == res['committed_cleared'])
    pathlib.Path(f'{out}.json').write_text(json.dumps(res, sort_keys=True) + '\n')
    print(json.dumps(res))
    sys.stdout.flush()
    os._exit(0)


def lowest_clear(per, who, blk):
    """per = cp2 per_lineage {p: {who: {blk: {seed: episode}}}} -> (seed, lineage) of the lowest-seed clear (ties:
    lowest lineage) or None."""
    c = sorted((int(s), int(p)) for p in per for s, e in per[p][who].get(blk, {}).items() if e['cleared'])
    return c[0] if c else None


# ------------------------------------------------------------------ runner: window + 2 chains 90..107 + CP1 val
def cmd_runner_cp1(a):
    if prereg_id() is None:
        sys.exit('M110 training needs the M110 preregistration in the ledger')
    import m90_scale_distill as m90
    m87 = bind()
    m75 = m87.apply87()
    m61, m67 = m75.m61, m75.m67
    p = int(a.parent)
    if p not in PARENTS:
        sys.exit('unknown lineage')
    out, t0 = pathlib.Path(a.out_dir), time.time()
    rec = {'task': TASK_ID, 'parent_lineage': p, 'cpu': m75.cpu_record(), 'prereg': prereg_id(),
           'starts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'block': list(m61.block_of(p)),
           'schedule': {arm: {str(j): list(phase_sd(arm, j)) for j in range(LO, HI + 1)} for arm in ARMS},
           'pins': {'m106': M106_SHA256, 'm109': M109_SHA256, 'm111': M111_SHA256}}
    (out / 'train').mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'train' / f'budget_{p}.json', 0, int(a.hard_stop))
    bud.write()
    R = m75.Run(a)
    ws = {}
    for arm in ARMS:
        ws[arm] = prepare(a, R, bud, p, rec, START, cand(p, arm))
        if ws[arm] is None:
            m87._wj(out / 'train' / f'runner_{p}.json', rec)
            sys.exit('window restore failed')
    res, val_threads, lock = {}, [], threading.Lock()

    def chain(arm):
        w, cdir = ws[arm], out / cand(p, arm)
        cdir.mkdir(parents=True, exist_ok=True)
        last = START
        for j in range(LO, HI + 1):
            if time.time() - t0 > a.wall_limit_s:
                bud.note({'job': f'{cand(p, arm)}_phase{j}', 'skipped': 'wall_limit'})
                break
            if not (w / f'state_phase{j}.json').exists():
                rc, _ = R.job(bud, f'train_{cand(p, arm)}_phase{j}', m61.PHASE, _phase_cmd(a, p, j, w, cdir, arm),
                              str(w / f'phase{j}.log'), 0)
                if rc != 0 or not (w / f'state_phase{j}.json').exists():
                    bud.note({'job': f'{cand(p, arm)}_phase{j}', 'stopped': 'phase failed', 'rc': rc})
                    if (w / f'phase{j}.log').exists():
                        shutil.copyfile(w / f'phase{j}.log', cdir / f'failed_phase{j}.log')
                    break
            last = j
            if j == CP1_INDEX:
                st = m90._save_ckpt(w, cdir, j, 'cp1')
                th = threading.Thread(target=m75._threads, args=(val_jobs(
                    R, bud, a, p, arm, cdir / f'cp1_model_phase{j}.pt', st['model_sha256'], out, 1),))
                th.start()
                with lock:
                    val_threads.append(th)
        r = {'last_completed_index': last, 'complete': last == HI}
        if last >= LO and last != CP1_INDEX:
            tag = 'cp2' if last == HI else 'resume'
            m90._save_ckpt(w, cdir, last, tag)
            r['checkpoint'] = f'{tag}_model_phase{last}.pt'
        with lock:
            res[arm] = r

    ths = [threading.Thread(target=chain, args=(arm,)) for arm in ARMS]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    for th in list(val_threads):
        th.join()
    rec.update(chains=res, finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               wall_s=round(time.time() - t0, 1), decisions=sum(json.loads(bud.path.read_text())['charged'].values()))
    m87._wj(out / 'train' / f'runner_{p}.json', rec)
    return 0 if all(r['complete'] for r in res.values()) else 1


# ------------------------------------------------------------------ runner: CP2 dev
def cp2_entries():
    return [(who, blk, s) for who, blk in CP2_ENTRIES for s in DEV_SEEDS]


def cmd_runner_cp2(a):
    """Dev episodes in queue order (criteria first, report last) on nproc slots; an episode that cannot reserve its
    worst case while nothing else runs is cut (recorded)."""
    if prereg_id() is None or cp2_gate_id() is None:
        sys.exit('M110 CP2 needs the preregistration and an unambiguous CP1 pass in the ledger')
    hard = int(a.hard_stop)
    if hard > CP2_JOB_HARD_STOP:
        sys.exit('per-job hard stop above the preregistered CP2 line')
    m87 = bind()
    m75 = m87.m75mod()
    p, out, t0 = int(a.parent), pathlib.Path(a.out_dir), time.time()
    models = {who: committed_arm(p, who, HI) for who in ARMS}
    (out / 'cp2').mkdir(parents=True, exist_ok=True)
    bud = m75.m67.Budget(out / 'cp2' / f'budget_{p}.json', 0, hard)
    bud.write()
    rec = {'task': TASK_ID, 'set': 'dev', 'parent_lineage': p, 'cpu': m75.cpu_record(), 'hard_stop': hard,
           'models': {k: v[1] for k, v in models.items()}, 'prereg': prereg_id(), 'cp1_event': cp2_gate_id(),
           'starts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    q = queue.Queue()
    for e in cp2_entries():
        q.put(e)
    cut, failed, lock = [], [], threading.Lock()

    def worker():
        while True:
            try:
                who, blk, sd = q.get_nowait()
            except queue.Empty:
                return
            prefix = ep_prefix(out, p, who, blk, sd, 'dev', HI, DEV110)
            if _ep_done(prefix):
                continue
            key = f'dev_{who}_{p}_{blk}_{sd}'
            ok = True
            while not bud.reserve(key, EP_WORST):
                with bud.lock:
                    running = bool(bud.meta['reserved'])
                if not running:
                    with lock:
                        cut.append(key)
                    bud.note({'job': key, 'skipped': 'hard_stop'})
                    ok = False
                    break
                time.sleep(3)
            if not ok:
                continue
            prefix.parent.mkdir(parents=True, exist_ok=True)
            mf, h = models[who]
            rc, wall = m75.m67._run(episode_cmd(a, mf, h, p, who, blk, sd, prefix, 'dev'), str(prefix) + '.stderr.txt')
            used = _ep_used(prefix, rc, EP_WORST)
            if rc != 0:
                with lock:
                    failed.append(key)
            bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': used})
            print(f'{time.strftime("%H:%M:%S")} {key} rc {rc} wall {wall} used {used} total {bud.total()}', flush=True)
    ths = [threading.Thread(target=worker) for _ in range(max(1, int(a.nproc)))]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    rec.update(cut=sorted(cut), failed=sorted(failed), wall_s=round(time.time() - t0, 1),
               finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               decisions=sum(json.loads(bud.path.read_text())['charged'].values()))
    _wj(out / 'cp2' / f'runner_{p}.json', rec)
    primary_cut = [k for k in cut + failed if any(k.startswith(f'dev_{w}_{p}_{b}_') for w, b in CP2_PRIMARY)]
    return 0 if not primary_cut else 1


# ------------------------------------------------------------------ worker side: seed scan, checks
def seed_scan():
    """Collision scan for 137000-137999 before the preregistration: M75's evidence scanner (seed-keyed integers in
    every .json / .jsonl) over research/rsi/evidence and research/rsi/fanout/results, and a raw text search of every
    6-digit number in the ledger lines (M110's own events excluded)."""
    m75 = bind().m75mod()
    m75.SCAN_SKIP = ('m110_',)
    ev = m75.evidence_scan(SCAN_BLOCKS)
    fr = m75.evidence_scan(SCAN_BLOCKS, root=HERE / 'fanout' / 'results')
    txt = [[json.loads(line).get('event_id'), int(x)] for line in LEDGER.read_text().splitlines()
           if not str(json.loads(line).get('intervention', '')).startswith(TASK_ID)
           for x in re.findall(r'(?<![\d.])\d{6}(?![\d.])', line) if SCAN_BLOCKS[0][0] <= int(x) <= SCAN_BLOCKS[0][1]]
    ok = ev['played_overlaps'] == 0 and fr['played_overlaps'] == 0 and ev['ledger_seed_key_hits'] == 0
    return {'blocks': SCAN_BLOCKS,
            'rollout_blocks': {str(p): [BLOCK110[p], BLOCK110[p] + BLOCK_WIDTH110 - 1] for p in PARENTS},
            'reserved': list(RESERVED), 'val': {k: [v[2][0], v[2][-1]] for k, v in VAL110.items()},
            'pipeline': [PIPELINE_SEEDS[0], PIPELINE_SEEDS[-1]], 'evidence': ev, 'fanout_results': fr,
            'ledger_text_hits': txt, 'ledger_text_hits_note': 'reservation text only is acceptable (listed)',
            'pass': bool(ok)}


def identity_phase(a, R, bud, out, p, j, w, cdir):
    """Run identity phase j (CONT wiring with M106's blocks, --identity) and compare with M106 ARM-B's committed j."""
    import numpy as np
    r = {}
    if not (w / f'state_phase{j}.json').exists():
        r['rc'] = R.job(bud, f'identity_train_{j}', PHASE_DECISIONS,
                        _phase_cmd(a, p, j, w, cdir, 'cont', ['--identity']), str(out / f'identity_train_{j}.log'), 0)[0]
    theirs = m106_src(p)
    f_mine = cdir / 'steps' / f'phase{j}.steps.jsonl.gz'
    if not (f_mine.exists() and (w / f'state_phase{j}.json').exists()):
        r['failed'] = True
        return r
    mine, th = read_gz(f_mine), read_gz(theirs / 'steps' / f'phase{j}.steps.jsonl.gz')
    lm, lt = np.load(cdir / 'labels' / f'phase{j}.npz'), np.load(theirs / 'labels' / f'phase{j}.npz')
    sk_m = json.loads((cdir / 'skill' / f'phase{j}.json').read_text())
    sk_t = json.loads((theirs / 'skill' / f'phase{j}.json').read_text())
    keys = ('decisions', 'overrides', 'fallbacks', 'rows', 'stage', 'max_frames', 'difficulty', 'ok',
            'skill_buffer', 'skill_buffer_pos', 'skill_buffer_parts', 'requests', 'confirmed', 'rule_bomb_labels')
    recs = [json.loads(line) for line in (theirs / 'phases.jsonl').read_text().splitlines() if line.strip()]
    mrec = json.loads((cdir / 'phases.jsonl').read_text().splitlines()[-1]) if (cdir / 'phases.jsonl').exists() else {}
    trec = [x for x in recs if x.get('phase') == j]
    r.update(steps_identical=mine == th, steps=len(mine),
             labels_identical=sorted(lm.files) == sorted(lt.files) and all(np.array_equal(lm[k], lt[k])
                                                                          for k in lm.files),
             skill_summary_identical={k: sk_m.get(k) for k in keys} == {k: sk_t.get(k) for k in keys},
             skill_summary_diff={k: [sk_m.get(k), sk_t.get(k)] for k in keys if sk_m.get(k) != sk_t.get(k)},
             skill_rows_identical=read_gz(cdir / 'skill' / f'phase{j}.rows.jsonl.gz') ==
             read_gz(theirs / 'skill' / f'phase{j}.rows.jsonl.gz'),
             bomb_record_identical=json.loads((cdir / 'bomb' / f'phase{j}.json').read_text()) ==
             json.loads((theirs / 'bomb' / f'phase{j}.json').read_text()),
             rule_bombs=sk_m.get('confirmed'), stage=sk_m.get('stage'),
             phase_record_equal={k: [mrec.get(k), trec[0].get(k) if trec else None]
                                 for k in ('torch_seed', 'episode_index_start', 'game_seeds', 'decisions',
                                           'labels_mask_invalid', 'aux_buffer')},
             model_sha256=sha256(w / f'model_phase{j}.pt'))
    return r


def cmd_checks(a):
    """Step 0 + checks before the preregistration (local, fail closed): pins, gates, seed scan, seed audit; window
    restore of lineage 48600 at index 89 (82..89) and at index 80 (73..80) through the pinned M111 prepare; identity
    of the training child (CONT wiring with M106's blocks: indices 81 and 82 of ARM-B 48600 from its committed index-80
    state == M106's committed phases: steps / labels / skill rows / Bomb record / skill summary); one SMOKE_STEPS smoke
    phase per new HN (stage, difficulty) pair (S1 Hard, S3 Normal) at index 90 from the index-89 window (reported
    stage / difficulty == configured every step; rule-Bomb labels 1 exactly on confirmed rule Bombs); identity of the
    evaluation child (ARM-B 48600 index 80, unforced, s3e 136800 == M106's committed val episode); learned-only
    pipeline episodes of ARM-B-89 on S1 Hard / S3 Normal."""
    import numpy as np
    m87 = bind()
    m75 = m87.apply87()
    m61, m67 = m75.m61, m75.m67
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, CHECKS_HARD_STOP)
    bud.write()
    R = m75.Run(a)
    p = IDENTITY_TRAIN[0]
    gates = {}
    for q in PARENTS:
        for idx in (80, START):
            try:
                gates[f'{q}_{idx}'] = ref_model(q, idx)[1]
            except (SystemExit, FileNotFoundError) as e:
                gates[f'{q}_{idx}'] = f'FAILED: {e}'
    rec = {'pins': {f: sha256(HERE / f) for f in ('m106_learned_bomb.py', 'm109_stage_exposure.py',
                                                  'm111_late_exposure.py', 'm90_scale_distill.py',
                                                  'm87_shield_distill.py', 'm75_scale_ppo.py', 'tti_shield_bomb.py',
                                                  'tti_shield_ext.py', 'm98_shield_bomb.py', 'm61_stage3_ppo.py',
                                                  'm67_v4_demo_ppo.py')},
           'seed_audit': m61.seed_audit(), 'blocks': {str(q): list(m61.block_of(q)) for q in PARENTS},
           'schedule': {arm: {str(j): list(phase_sd(arm, j)) for j in range(LO, HI + 1)} for arm in ARMS},
           'train_cap': {str(k): v for k, v in m61.TRAIN_CAP.items()},
           'stage_difficulty_default': {str(k): v for k, v in m67.STAGE_DIFF.items()},
           'torch_seed_offset': m67.TORCH_SEED_OFFSET, 'ref_gates': gates,
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'seed_scan': seed_scan()}
    ws = {}
    for name, _, _ in SMOKES:
        ws[name] = prepare(a, R, bud, p, rec, START, f'm110_smoke_{name}_of_{p}')
        if ws[name] is None:
            _wj(out / 'checks.json', rec)
            sys.exit('window restore failed')
    ws['ident'] = prepare(a, R, bud, p, rec, 80, f'm110_ident_of_{p}')
    if ws['ident'] is None:
        _wj(out / 'checks.json', rec)
        sys.exit('window restore (index 80) failed')
    ident = {}
    cdir = out / 'identity_train' / f'm110_ident_of_{p}'
    for j in IDENTITY_TRAIN[1]:
        ident[j] = identity_phase(a, R, bud, out, p, j, ws['ident'], cdir)
    rec['identity_train'] = ident
    ok_ident = all(ident[j].get(k) for j in IDENTITY_TRAIN[1] for k in (
        'steps_identical', 'labels_identical', 'skill_rows_identical', 'bomb_record_identical',
        'skill_summary_identical'))
    rec['identity_train_note'] = ('checkpoint files embed the EnvConfig library / resource paths, so their sha256 '
                                  'differs between machines; the index-81 update is verified by index 82, whose '
                                  'committed rollouts are sampled from the index-81 model')
    smoke = {}
    for name, stage, diff in SMOKES:
        w = ws[name]
        cdir = out / 'smoke' / f'm110_smoke_{name}_of_{p}'
        if not (w / f'state_phase{LO}.json').exists():
            cmd = _phase_cmd(a, p, LO, w, cdir, 'hn', ['--smoke-stage', str(stage), '--smoke-difficulty', str(diff),
                                                       '--smoke-steps', str(SMOKE_STEPS), '--smoke-warmup', '0'])
            smoke[f'{name}_rc'] = R.job(bud, f'smoke_{name}', SMOKE_STEPS, cmd, str(out / f'smoke_{name}.log'), 0)[0]
        f = cdir / 'steps' / f'phase{LO}.steps.jsonl.gz'
        if f.exists() and (cdir / 'skill' / f'phase{LO}.json').exists():
            steps = read_gz(f)
            dif = json.loads((cdir / 'difficulty' / f'phase{LO}.json').read_text())
            sk = json.loads((cdir / 'skill' / f'phase{LO}.json').read_text())
            brec = json.loads((cdir / 'bomb' / f'phase{LO}.json').read_text())
            labs = np.load(cdir / 'skill' / f'phase{LO}.labels.npz')['skill']
            lc = smoke_label_check(labs, brec)
            smoke[name] = {
                'decisions': len(steps), 'stage_rows': sorted({r['stage'] for r in steps}),
                'episodes': sorted({r['ep'] for r in steps}),
                'label_mask_valid_share': sum(1 for r in steps if r['label_mask_valid']) / len(steps),
                'alive_share': sum(1 for r in steps if r['alive']) / len(steps),
                'difficulty_check': dif,
                'shield_rows': {k: sk.get(k) for k in ('ok', 'rows', 'row_mismatches', 'label_mismatches',
                                                       'overrides', 'fallbacks', 'override_rate_alive', 'stage',
                                                       'max_frames', 'difficulty', 'requests', 'confirmed',
                                                       'rule_bomb_labels', 'requests_bomb_masked', 'skill_buffer',
                                                       'skill_buffer_pos', 'skill_buffer_parts',
                                                       'force_skill_none')},
                'bomb_record': {'bomb_steps': brec.get('bomb_steps'), 'confirmed': brec.get('confirmed'),
                                'life_losses': len(brec.get('life_losses', []))},
                'label_check': lc}
            smoke[name]['pass'] = bool(
                len(steps) == SMOKE_STEPS and smoke[name]['stage_rows'] == [stage] and
                dif.get('reported') == [diff] and sk.get('difficulty') == diff and sk.get('stage') == stage and
                dif.get('pre_step_states_checked') == SMOKE_STEPS and dif.get('resets', 0) >= 1 and sk.get('ok') and
                sk.get('force_skill_none') is False and lc['ok'] and
                all(m61.SMOKE_BLOCK[0] <= e <= m61.SMOKE_BLOCK[1] for e in smoke[name]['episodes']))
    rec['smoke'] = smoke
    eps = {}
    todo = [('identity', 'ref', IDENTITY_VAL[1], IDENTITY_VAL[2], ref_model(p, 80))]
    pm = ref_model(p)
    todo += [('pipeline', 'ref', 's1h', PIPELINE_SEEDS[0], pm), ('pipeline', 'ref', 's3n', PIPELINE_SEEDS[1], pm)]
    for what, who, blk, seed, (mf, h) in todo:
        prefix = out / what / f'{who}_{blk}_{seed}'
        prefix.parent.mkdir(parents=True, exist_ok=True)
        if not _ep_done(prefix):
            R.job(bud, f'{what}_{who}_{blk}_{seed}', EP_WORST,
                  episode_cmd(a, mf, h, p, who, blk, seed, prefix, what), str(prefix) + '.stderr.txt', 0, None,
                  (lambda pr: (lambda rc: _ep_used(pr, rc, EP_WORST)))(prefix))
        if _ep_done(prefix):
            eps[f'{what}_{who}_{blk}_{seed}'] = dict(_episode(prefix), stage_obs=json.loads(
                pathlib.Path(f'{prefix}.stage.json').read_text()))
        else:
            eps[f'{what}_{who}_{blk}_{seed}'] = {'failed': True}
    ie = {}
    mine_p = out / 'identity' / f'ref_{IDENTITY_VAL[1]}_{IDENTITY_VAL[2]}'
    theirs_p = M106_RESULTS / f'cp1-{p}' / f'm106_bomb_of_{p}' / 'val_phase80' / 'unforced' / 's3e' / \
        f's3_{IDENTITY_VAL[2]}'
    if _ep_done(mine_p):
        mine, theirs = read_gz(f'{mine_p}.report.jsonl.gz')[0], read_gz(f'{theirs_p}.report.jsonl.gz')[0]
        tr = [(r['movement_action'], r.get('skill_action')) for r in read_gz(f'{mine_p}.trace.jsonl.gz')]
        tr0 = [(r['movement_action'], r.get('skill_action')) for r in read_gz(f'{theirs_p}.trace.jsonl.gz')]
        keys = ('frames', 'alive_frames', 'deaths', 'cleared', 'digest', 'bombs_used')
        ie = {'actions_identical': tr == tr0, 'report_identical': {k: mine[k] for k in keys} ==
              {k: theirs[k] for k in keys}, 'frames': mine['frames'], 'bombs_used': mine['bombs_used'],
              'tti_rows_identical': read_gz(f'{mine_p}.tti.jsonl.gz') == read_gz(f'{theirs_p}.tti.jsonl.gz')}
    rec['identity_eval'] = ie
    rec['pipeline_episodes'] = eps
    rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
    pe = {k: v for k, v in eps.items() if k.startswith('pipeline')}
    rec['pass'] = bool(rec['window']['ok'] and rec['window_at_80']['ok'] and rec['seed_scan']['pass'] and
                       all(not str(v).startswith('FAILED') for v in gates.values()) and ok_ident and
                       all(smoke.get(n, {}).get('pass') for n, _, _ in SMOKES) and ie.get('actions_identical') and
                       ie.get('report_identical') and ie.get('tti_rows_identical') and len(pe) == 2 and
                       all(v.get('difficulty') == [VAL110[k.split('_')[2]][1]] and
                           v.get('stage_ids') == [VAL110[k.split('_')[2]][0]] for k, v in pe.items()))
    _wj(out / 'checks.json', rec)
    print(json.dumps({'pass': rec['pass'], 'identity_train': {j: {k: v for k, v in x.items()}
                                                               for j, x in ident.items()},
                      'identity_eval': ie, 'smoke': {k: (v.get('pass'), v.get('label_check')) if isinstance(v, dict)
                                                     else v for k, v in smoke.items()},
                      'pipeline': eps, 'decisions': rec['decisions'], 'seed_scan_pass': rec['seed_scan']['pass']},
                     default=str))
    return 0 if rec['pass'] else 1


# ------------------------------------------------------------------ worker side: collect / compute
def collect(job_id, results=HERE / 'fanout' / 'results'):
    import m90_scale_distill as m90
    return m90.collect(job_id, results)


def _episode(prefix):
    rep = read_gz(f'{prefix}.report.jsonl.gz')[0]
    sk = json.loads(pathlib.Path(f'{prefix}.skill.json').read_text())
    diff = json.loads(pathlib.Path(f'{prefix}.difficulty.json').read_text())['reported_difficulty_values']
    stg = json.loads(pathlib.Path(f'{prefix}.stage.json').read_text())
    fat = json.loads(pathlib.Path(f'{prefix}.fatal.json').read_text())
    tr = read_gz(f'{prefix}.trace.jsonl.gz')
    tti = read_gz(f'{prefix}.tti.jsonl.gz')
    moves = [r['movement_action'] for r in tr]
    req = [r[0] for r in tti if r[2] == 1]
    dk = sorted(int(e['action_index']) for e in fat['events'])
    return {'frames': int(rep['frames']), 'alive_frames': int(rep['alive_frames']), 'cleared': bool(rep.get('cleared')),
            'deaths': int(rep['deaths']), 'bombs_used': int(rep['bombs_used']), 'value': value20(rep),
            'difficulty': diff, 'stage_ids': stg['stage_ids'],
            'skill_requests': len(req), 'fallback_decisions': sk.get('fallback_decisions'),
            'death_decisions': dk, 'requests_within_30_before_death': sum(
                1 for d in dk if any(d - 30 <= k <= d for k in req)),
            'deaths_by_class': [e['class'] for e in fat['events']],
            'stay_share': (sum(1 for m in moves if m == 0) / len(moves)) if moves else None,
            'action_change_share': (sum(1 for x, y in zip(moves, moves[1:]) if x != y) / max(1, len(moves) - 1))
            if moves else None}


def _blocks(d, p, who, what, index, design, blocks=None):
    r = {}
    for blk in (blocks or design):
        eps = {}
        for s in design[blk][2]:
            pre = ep_prefix(d, p, who, blk, s, what, index, design)
            if _ep_done(pre):
                eps[s] = _episode(pre)
        r[blk] = eps
    return r


def phase_mechanism(d, p, arm):
    """Report: per index the stage / difficulty, S30F rows (overrides, fallbacks, override rate), rule Bombs and the
    rule-Bomb label check (labels = 1 exactly on confirmed rule Bombs, never on a dead-state request)."""
    import numpy as np
    out = {}
    for j in range(LO, HI + 1):
        f = d / cand(p, arm) / 'skill' / f'phase{j}.json'
        if f.exists():
            s = json.loads(f.read_text())
            out[j] = {k: s.get(k) for k in ('ok', 'stage', 'difficulty', 'max_frames', 'decisions', 'overrides',
                                            'fallbacks', 'override_rate_alive', 'alive_decisions', 'requests',
                                            'confirmed', 'rule_bomb_labels', 'requests_bomb_masked', 'skill_buffer_pos',
                                            'force_skill_none')}
            df = d / cand(p, arm) / 'difficulty' / f'phase{j}.json'
            if df.exists():
                out[j]['reported_difficulty'] = json.loads(df.read_text()).get('reported')
            lf, bf = d / cand(p, arm) / 'skill' / f'phase{j}.labels.npz', d / cand(p, arm) / 'bomb' / f'phase{j}.json'
            if lf.exists() and bf.exists():
                out[j]['label_check'] = smoke_label_check(np.load(lf)['skill'], json.loads(bf.read_text()))
    return out


def _arm_values(per_p, who):
    return {'h_values': [e['value'] for b in ('s1h', 's3n') for _, e in sorted(per_p[who][b].items())],
            's3_values': [e['value'] for _, e in sorted(per_p[who]['s3e'].items())]}


def _summary(eps):
    eps = list(eps)
    if not eps:
        return None
    return {'n': len(eps), 'clears': sum(e['cleared'] for e in eps), 'mean_value': mean(e['value'] for e in eps),
            'mean_alive': mean(e['alive_frames'] for e in eps), 'deaths': sum(e['deaths'] for e in eps),
            'bombs': sum(e['bombs_used'] for e in eps), 'skill_requests': sum(e['skill_requests'] for e in eps),
            'requests_within_30_before_death': sum(e['requests_within_30_before_death'] for e in eps),
            'death_classes': {c: sum(e['deaths_by_class'].count(c) for e in eps)
                              for c in sorted({c for e in eps for c in e['deaths_by_class']})},
            'stay_share_mean': mean(Fraction(e['stay_share']).limit_denominator(10 ** 6) for e in eps
                                    if e['stay_share'] is not None),
            'action_change_share_mean': mean(Fraction(e['action_change_share']).limit_denominator(10 ** 6) for e in eps
                                             if e['action_change_share'] is not None)}


def cp1_compute(results):
    results = pathlib.Path(results)
    per = {}
    for p in PARENTS:
        d = results / f'cp1-{p}'
        per[p] = {who: _blocks(d, p, who, 'val', CP1_INDEX, VAL110) for who in ARMS}
        per[p]['runner'] = json.loads((d / 'train' / f'runner_{p}.json').read_text())
        per[p]['mechanism'] = {arm: phase_mechanism(d, p, arm) for arm in ARMS}
    complete = all(len(per[p][w][b]) == len(VAL110[b][2]) for p in PARENTS for w in ARMS for b in VAL110)
    out = {'per_lineage': per, 'complete': complete}
    out['integrity'] = {
        'difficulty_ok': all(e['difficulty'] == [VAL110[b][1]] for p in PARENTS for w in ARMS for b in VAL110
                             for e in per[p][w][b].values()),
        'stage_ok': all(e['stage_ids'] == [VAL110[b][0]] for p in PARENTS for w in ARMS for b in VAL110
                        for e in per[p][w][b].values()),
        'training_rows_ok': all(v.get('ok') for p in PARENTS for arm in ARMS
                                for v in per[p]['mechanism'][arm].values()),
        'rule_bomb_labels_ok': all(v.get('label_check', {}).get('ok') for p in PARENTS for arm in ARMS
                                   for v in per[p]['mechanism'][arm].values()),
        'schedule_ok': all([per[p]['mechanism'][arm].get(j, {}).get('stage'),
                            per[p]['mechanism'][arm].get(j, {}).get('difficulty')] == list(phase_sd(arm, j)) and
                           per[p]['mechanism'][arm][j].get('reported_difficulty') == [phase_sd(arm, j)[1]]
                           for p in PARENTS for arm in ARMS for j in range(LO, CP1_INDEX + 1)),
        'window_ok': all(per[p]['runner'].get('window', {}).get('ok') for p in PARENTS)}
    out['decisions'] = sum(per[p]['runner']['decisions'] for p in PARENTS)
    if not complete:
        out['verdict'] = 'INCOMPLETE'
        return out
    v = {w: {p: dict(_arm_values(per[p], w), e_clears=sum(e['cleared'] for e in per[p][w]['s1e'].values()))
             for p in PARENTS} for w in ARMS}
    out['rule'] = cp1_rule(v)
    out['verdict'] = out['rule']['verdict']
    out['report'] = {w: {b: _summary(e for p in PARENTS for e in per[p][w][b].values()) for b in VAL110} for w in ARMS}
    out['report_per_lineage'] = {w: {str(p): {b: _summary(per[p][w][b].values()) for b in VAL110} for p in PARENTS}
                                 for w in ARMS}
    return out


def cp2_compute(results):
    results = pathlib.Path(results)
    per = {}
    for p in PARENTS:
        d = results / f'cp2-{p}'
        per[p] = {w: _blocks(d, p, w, 'dev', HI, DEV110, [b for x, b in CP2_ENTRIES if x == w]) for w in ARMS}
        per[p]['runner'] = json.loads((d / 'cp2' / f'runner_{p}.json').read_text())
    complete = all(len(per[p][w][b]) == 16 for p in PARENTS for w, b in CP2_PRIMARY)
    out = {'per_lineage': per, 'complete': complete,
           'report_complete': all(len(per[p][w][b]) == 16 for p in PARENTS for w, b in CP2_REPORT)}
    out['integrity'] = {
        'difficulty_ok': all(e['difficulty'] == [DEV110[b][1]] for p in PARENTS for w in ARMS for b in per[p][w]
                             for e in per[p][w][b].values()),
        'stage_ok': all(e['stage_ids'] == [DEV110[b][0]] for p in PARENTS for w in ARMS for b in per[p][w]
                        for e in per[p][w][b].values())}
    out['decisions'] = sum(per[p]['runner']['decisions'] for p in PARENTS)
    if not complete:
        out['verdict'] = 'INCOMPLETE'
        return out
    v = {w: {p: _arm_values(per[p], w) for p in PARENTS} for w in ARMS}
    for p in PARENTS:
        v['hn'][p].update(n_clears=sum(e['cleared'] for e in per[p]['hn']['s1n'].values()),
                          e_clears=sum(e['cleared'] for e in per[p]['hn']['s1e'].values()))
    out['rule'] = cp2_rule(v)
    out['verdict'] = out['rule']['verdict']
    out['scale'] = scale_rule([e['value'] for p in PARENTS for _, e in sorted(per[p]['cont']['s3e'].items())],
                              sum(e['cleared'] for p in PARENTS for e in per[p]['cont']['s3e'].values()))
    out['report'] = {w: {b: _summary(e for p in PARENTS for e in per[p][w].get(b, {}).values())
                         for b in DEV110} for w in ARMS}
    return out


def dataset_card(results):
    results = pathlib.Path(results)
    files = sorted(str(f.relative_to(HERE)) for f in results.rglob('labels/phase*.npz'))
    return {'name': 'M110 HN / CONT continuation training rollouts and labels', 'task': TASK_ID,
            'created_by': 'lane A worker', 'source': 'GitHub-hosted runner jobs ' + CP1_JOB,
            'parents': 'M106 ARM-B index-89 (3 lineages)',
            'seeds': {'rollouts': {str(p): [BLOCK110[p], BLOCK110[p] + BLOCK_WIDTH110 - 1] for p in PARENTS}},
            'schedule': {'cont': 'indices 90..107: even S3 Easy, odd S1 Normal (M106 schedule)',
                         'hn': 'indices 90..107, j mod 4: 0 S3 Easy, 1 S1 Hard, 2 S3 Easy, 3 S3 Normal'},
            'labels': {'movement': 'v3.1 (Stage 3) / v3-m3 (Stage 1), replaced by the S30F action on overrides',
                       'skill': 'M98 rule: 1 on rule-Bomb decisions (request AND Bomb valid under the native mask)'},
            'excluded': 'dev 42152-42167, sealed 43000-43099, val / pipeline 137600-137999',
            'files_labels_npz': files, 'licence': 'project-internal research data'}


def _wj(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + '\n')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'phase':
        return cmd_phase(argv)
    if argv and argv[0] == 'val-episode':
        return cmd_val_episode(argv)
    if argv and argv[0] == 'replay':
        return cmd_replay(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name, hs in (('m110-cp1', JOB_HARD_STOP), ('m110-cp2', CP2_JOB_HARD_STOP)):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=hs)
        s.add_argument('--wall-limit-s', type=float, default=JOB_WALL_S)
    s = sub.add_parser('checks')
    for k in ('library', 'resource-path'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--work-dir', default='/tmp/m110_checks_work')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    s.add_argument('--label-procs', type=int, default=1)
    sub.add_parser('seed-scan')
    sub.add_parser('cp1-compute')
    sub.add_parser('cp2-compute')
    a = ap.parse_args(argv)
    if a.mode == 'm110-cp1':
        if a.hard_stop > JOB_HARD_STOP:
            sys.exit('per-job hard stop above the CP1 line')
        return cmd_runner_cp1(a)
    if a.mode == 'm110-cp2':
        return cmd_runner_cp2(a)
    if a.mode == 'checks':
        return cmd_checks(a)
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps({k: r[k] for k in ('pass', 'ledger_text_hits')} | {
            'evidence_files': r['evidence']['files_scanned'], 'results_files': r['fanout_results']['files_scanned'],
            'played': r['evidence']['played_overlaps'] + r['fanout_results']['played_overlaps']}))
        return 0 if r['pass'] else 1
    if a.mode == 'cp1-compute':
        runners = collect(CP1_JOB)
        r = cp1_compute(HERE / 'fanout' / 'results' / CP1_JOB)
        r['runners'] = runners
        _wj(OUT_DIR / 'cp1' / 'cp1.json', r)
        if r.get('verdict') != 'INCOMPLETE':
            _wj(OUT_DIR / 'DATASET_CARD.json', dataset_card(HERE / 'fanout' / 'results' / CP1_JOB))
        print(json.dumps({k: r.get(k) for k in ('verdict', 'decisions', 'integrity', 'complete')}, default=str))
        print(json.dumps(r.get('rule'), default=str, indent=1))
        return 0
    if a.mode == 'cp2-compute':
        runners = collect(CP2_JOB)
        r = cp2_compute(HERE / 'fanout' / 'results' / CP2_JOB)
        r['runners'] = runners
        _wj(OUT_DIR / 'cp2' / 'cp2.json', r)
        print(json.dumps({k: r.get(k) for k in ('verdict', 'decisions', 'integrity', 'complete')}, default=str))
        print(json.dumps({'rule': r.get('rule'), 'scale': r.get('scale')}, default=str, indent=1))
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
