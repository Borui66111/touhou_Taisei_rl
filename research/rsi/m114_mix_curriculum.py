#!/usr/bin/env python3
"""M114 (LONG, lane A): merged curriculum on HN-107 -- continue M110's HN-107 with Stage 5 / 6 Easy phases added.

Brief claude/taisei-rsi-worker-brief-20261212-c.md rank 3 (supervisor Cycle 74, dispatched Cycle 75).
H114: adding S5/S6 Easy phases to HN-107's continuation (keeping the S3 Easy share at 1/2) brings M111's late-stage gain
to the best Hard/Normal learned policy without losing its Hard/Normal or Stage 3 gains.

THIN WRAPPER over research/rsi/m110_hn_bomb.py (sha256 pinned, never edited) and through it the pinned m106 / m90 /
m87 / m75 / m67 / m61 phase process; M111 (m111_late_exposure.py, pinned) for its pure `restore_inputs` /
`smoke_label_check` rules; M109 (pinned) for the stage observer and the smoke-stage widening; M97 (pinned) for the
report-only replay observer (through m110.cmd_replay's genuine_learned rule).
  * MIX = HN-107 per lineage (M110's committed cp2_model_phase107.pt of m110_hn_of_<p>, model + Adam; m110.committed_arm
    gate: file == state == M110 runner manifest; read only) continued on indices 108..131 with M110's HN stack = the M106
    ARM-B recipe byte for byte (m106.install106('bomb'): S30F rollouts + M98 rule Bombs, rule-Bomb skill labels, skill
    aux CE on a FIFO 200k), ONLY the schedule changed: j mod 8 -> 0 S3E, 1 S5E, 2 S3E, 3 S1H, 4 S3E, 5 S6E, 6 S3E, 7 S3N
    (S5 / S6 TRAIN_CAP 10k, Easy; as M111). Rebinds (constants only): the schedule (m75.stage_of, m61.STAGE_OF_PHASE,
    m67.STAGE_DIFF of the one stage a phase process trains), m61.N_PHASES 108 -> 132 (the recipe's index range ends at
    107: argparse choices of `--phase` and the final cdir/model.pt copy), m61.TRAIN_CAP[5 / 6], lane-A rollout blocks,
    names, index range, budget.
  * REF = HN-107 frozen (no further training).
  * FIFO windows at index 107 = HN's own 100..107 (skill buffer 72..107: M106 ARM-B 72..89 + HN 90..107) by a NEW
    restore child = M111's restore with the source and per-index (stage, difficulty) of M110's HN chain (j mod 4 -> S3E,
    S1H, S3E, S3N): digest-checked replay of HN's committed steps logs with the committed Bomb-env steps as executed
    input, native skill mask == committed every row, TRAIN_CAP == committed max_frames.
  * Evaluation: LEARNED-ONLY = M87 CP2's dev child, skill head UNFORCED, no shield, no rule; M106's read-only val
    observer, M109's stage observer, M106's difficulty stamp; caps 30k (S5 / S6) / 20k (others); value = cap if cleared
    else alive frames (as M111).
Modes: phase / restore / val-episode (children), m114-cp1 / m114-cp2 (runner entries), checks / seed-scan / cp1-compute
  / cp2-compute (worker side).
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

TASK_ID, EXPERIMENT = 'M114', 'E44mixcurriculum'
PREREG_MARK = 'M114 preregistration'
CP1_MARK = 'M114 CP1'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm114_mix_curriculum_20261212'
M110_SHA256 = '8199fb56ddd81278aed01a4f069fc2e2f24040a33b167f8c7df496d49fa2ef44'   # m110_hn_bomb.py (M110 result)
M111_SHA256 = 'f180d4f7628447a1c9b187f8cff41998c510de62832a77a344156932ad8cfa98'   # m111 (pure restore / label rules)
M106_SHA256 = '2e6ad936b57a602e35009a0909b329dcf4099f0a8b20a2f007bde04bdf6d785c'   # m106_learned_bomb.py @ 4a3a75ef
M109_SHA256 = 'c3e08e47cffcb288d099d44f98c8f1243ac4b7ad3fb4a40a30d88ea4d913f13d'   # m109 (stage observer, smoke widen)
M110_CP1_JOB, M110_CP2_JOB = 'm110-cp1-20261212', 'm110-cp2-20261212'
M110_RESULTS = HERE / 'fanout' / 'results' / M110_CP1_JOB
M110_CP2_RESULTS = HERE / 'fanout' / 'results' / M110_CP2_JOB
M106_RESULTS = HERE / 'fanout' / 'results' / 'm106-cp1-20261211'
PARENTS = [48500, 48600, 48700]
WHO = ('mix', 'ref')
START, LO, CP1_INDEX, HI = 107, 108, 119, 131
HN_LO, M106_LO = 90, 72                               # first M110 HN index; first M106 ARM-B (labelled) index
N_PHASES114 = HI + 1                                  # 132 (the recipe's m61.N_PHASES is 108)
EASY, NORMAL, HARD = 1, 2, 3
DEFAULT_STAGE_DIFF = {3: EASY, 1: NORMAL}             # m67.STAGE_DIFF of the recipe
MIX = {0: (3, EASY), 1: (5, EASY), 2: (3, EASY), 3: (1, HARD), 4: (3, EASY), 5: (6, EASY), 6: (3, EASY),
       7: (3, NORMAL)}                                # j mod 8 (brief 2026-12-12-c)
NEW_STAGES = (5, 6)
NEW_STAGE_TRAIN_CAP = 10_000                          # as M111 (= the recipe's Stage 3 training cap)
BLOCK114 = {48500: 138000, 48600: 138200, 48700: 138400}
BLOCK_WIDTH114 = 200
LANE_A114 = (138000, 138999)
SCAN_BLOCKS = [(138000, 138999)]
RESERVED = (138800, 138999)                           # validation + pipeline: never a rollout seed
PIPELINE_SEEDS = list(range(138990, 139000))          # step 0 / checks only (never counted)
SMOKE_STEPS = 12_288
CAP30, CAP20 = 30_000, 20_000
VAL114 = {'s5e': (5, EASY, list(range(138800, 138808)), CAP30),
          's6e': (6, EASY, list(range(138810, 138818)), CAP30),
          's1h': (1, HARD, list(range(138820, 138828)), CAP20),
          's3n': (3, NORMAL, list(range(138830, 138838)), CAP20),
          's3e': (3, EASY, list(range(138840, 138848)), CAP20),
          's1e': (1, EASY, list(range(138850, 138854)), CAP20)}
DEV_SEEDS = list(range(42152, 42168))
DEV114 = {'s5e': (5, EASY, DEV_SEEDS, CAP30), 's6e': (6, EASY, DEV_SEEDS, CAP30),
          's1h': (1, HARD, DEV_SEEDS, CAP20), 's3n': (3, NORMAL, DEV_SEEDS, CAP20), 's3e': (3, EASY, DEV_SEEDS, CAP20),
          's1n': (1, NORMAL, DEV_SEEDS, CAP20), 's1e': (1, EASY, DEV_SEEDS, CAP20)}
SEALED = range(43000, 43100)
# CP2 (dev) design, queue order = priority; every entry feeds a criterion. HN-107's S1H / S3N / S3E dev episodes are
# M110's committed CP2 episodes (reused, brief), after one per-lineage identity re-run (digest-equal) run first.
CP2_ENTRIES = [('mix', 's5e'), ('mix', 's6e'), ('ref', 's5e'), ('ref', 's6e'), ('mix', 's1h'), ('mix', 's3n'),
               ('mix', 's3e'), ('mix', 's1n'), ('mix', 's1e')]
CP2_REUSE = ('s1h', 's3n', 's3e')
CP2_IDENTITY = ('s3e', 42152)                         # per lineage: HN-107 dev S3 Easy 42152 re-run == M110 CP2
# step 0: identity of the training child = M110's own HN phases 99 / 100 of 48600 from HN's committed index-98 state
# (window 91..98 restored by THIS driver's restore / prepare); index 100's committed rollouts are sampled from the
# index-99 model, so they verify the index-99 update
IDENTITY_TRAIN = (48600, (99, 100))
# step 0: identity of the evaluation child = HN-107 48600 on M110's committed CP2 dev episode s3n 42152 (exact)
IDENTITY_VAL = (48600, 's3n', 42152)
SMOKES = ((5, EASY), (6, EASY))
# known 6-digit ledger text hits inside 138000-138999 that are not seeds (classified; seed_scan fails on any other)
NONSEED_TEXT_HITS = {('T-20261128-347', 138123): 'numerator of the fraction 138123/8 = M107 s2_dev_mean_value20'}
# budgets (decisions)
PHASE_DECISIONS = 25_088
EP_WORST = {CAP30: CAP30 + 15, CAP20: CAP20 + 15}
WINDOW_DECISIONS = 8 * PHASE_DECISIONS                                     # 200,704
TRAIN_JOB = (HI - LO + 1) * PHASE_DECISIONS                                # 602,112
VAL_MODEL_WORST = sum(len(v[2]) * EP_WORST[v[3]] for v in VAL114.values())  # 1,040,660 per model
JOB_HARD_STOP = 2_600_000          # worst 200,704 + 602,112 + 2 x 1,040,660 = 2,884,136; realistic ~1.7M
CP2_JOB_HARD_STOP = 2_000_000      # ceiling; the spec sets min(2.0M, floor((14M - charged before CP2) / 3))
CHECKS_HARD_STOP = 700_000
BUDGET, TOTAL_HARD_STOP = 12_000_000, 14_000_000
JOB_WALL_S = 4.75 * 3600           # chain launch cutoff (job timeout 330 min incl. setup)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
CP1_JOB = 'm114-cp1-20261212'
CP2_JOB = 'm114-cp2-20261212'

# criteria (brief 2026-12-12-c, verbatim)
CP1_S56, CP1_HN, CP1_S3, CP1_EASY = Fraction(120, 100), Fraction(92, 100), Fraction(92, 100), 11
UN_S56, UN_HN, UN_S3, UN_EASY = Fraction(130, 100), Fraction(97, 100), Fraction(97, 100), 12
CP2_S56, CP2_HN, CP2_S3, CP2_NORMAL, CP2_EASY = Fraction(130, 100), Fraction(95, 100), Fraction(95, 100), 42, 46
FALSIFY_S56 = Fraction(110, 100)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def cand(p, who='mix'):
    return f'm114_{who}_of_{p}'


# ------------------------------------------------------------------ pure rules (tested)
def mix_sd(j):
    """(stage, difficulty) of MIX index j >= 108: MIX[j mod 8]."""
    if j < LO:
        raise ValueError('MIX schedule starts at index 108')
    return MIX[j % 8]


def hn_sd(j):
    """(stage, difficulty) of M110's HN index j in 90..107: j mod 4 -> S3E, S1H, S3E, S3N (= m110.phase_sd('hn', j))."""
    if not HN_LO <= j <= START:
        raise ValueError('HN indices are 90..107')
    return {0: (3, EASY), 1: (1, HARD), 2: (3, EASY), 3: (3, NORMAL)}[j % 4]


def value_cap(rep, cap):
    """Value at the cap: cap if cleared, else alive frames."""
    return cap if rep.get('cleared') else int(rep['alive_frames'])


def mean(xs):
    xs = list(xs)
    return Fraction(sum(xs), len(xs))


def _ratios(v):
    m = {w: {k: mean(x for p in PARENTS for x in v[w][p][k]) for k in ('s56', 'hn', 's3')} for w in WHO}
    return m, {k: m['mix'][k] / m['ref'][k] for k in ('s56', 'hn', 's3')}


def cp1_rule(v):
    """v = {who: {p: {'s56': [16 value30 (8 S5E + 8 S6E)], 'hn': [16 value20 (8 S1H + 8 S3N)], 's3': [8 value20 S3E],
    'e_clears': int (S1E, of 4)}}} (val, learned-only; who = 'mix' = MIX-119, 'ref' = HN-107). Means pool the three
    lineages (48 / 48 / 24 episodes). PASS iff S5+S6 30k ratio >= 1.20 AND (S1H+S3N) 20k ratio >= 0.92 AND S3E ratio
    >= 0.92 AND MIX S1E >= 11/12. Unambiguous (self-continue) iff >= 1.30, >= 0.97, >= 0.97 and 12/12; any other
    pass stops for the supervisor. FALSIFIED iff the S5+S6 ratio < 1.10; a non-pass otherwise is INDETERMINATE."""
    m, r = _ratios(v)
    ec = sum(int(v['mix'][p]['e_clears']) for p in PARENTS)
    cond = {'s56_ratio': r['s56'] >= CP1_S56, 'hn_ratio': r['hn'] >= CP1_HN, 's3_ratio': r['s3'] >= CP1_S3,
            'easy': ec >= CP1_EASY}
    un = {'s56_ratio': r['s56'] >= UN_S56, 'hn_ratio': r['hn'] >= UN_HN, 's3_ratio': r['s3'] >= UN_S3,
          'easy': ec >= UN_EASY}
    ok = all(cond.values())
    unamb = bool(ok and all(un.values()))
    verdict = ('PASS_UNAMBIGUOUS' if unamb else 'PASS_STOP') if ok else ('FALSIFIED' if r['s56'] < FALSIFY_S56
                                                                           else 'INDETERMINATE')
    return {'conditions': cond, 'unambiguous_by_condition': un, 'pass': ok, 'unambiguous_pass': unamb,
            'verdict': verdict, 'means': m, 'ratios': r, 'easy_clears': ec}


def cp2_rule(v):
    """v as cp1_rule with 32 / 32 / 16 values per lineage (dev 42152-42167) and, for 'mix', 'n_clears' (S1N of 16) and
    'e_clears' (S1E of 16). SUPPORTED iff MIX-131 S5+S6 30k mean >= 1.30 x HN-107 AND (S1H+S3N) >= 0.95 x AND S3E >=
    0.95 x AND MIX S1 Normal >= 42/48 AND S1 Easy >= 46/48. FALSIFIED iff the S5+S6 ratio < 1.10. Else INDETERMINATE."""
    m, r = _ratios(v)
    nc = sum(int(v['mix'][p]['n_clears']) for p in PARENTS)
    ec = sum(int(v['mix'][p]['e_clears']) for p in PARENTS)
    cond = {'s56_ratio': r['s56'] >= CP2_S56, 'hn_ratio': r['hn'] >= CP2_HN, 's3_ratio': r['s3'] >= CP2_S3,
            'normal': nc >= CP2_NORMAL, 'easy': ec >= CP2_EASY}
    verdict = 'SUPPORTED' if all(cond.values()) else 'FALSIFIED' if r['s56'] < FALSIFY_S56 else 'INDETERMINATE'
    return {'conditions': cond, 'verdict': verdict, 'means': m, 'ratios': r, 'normal_clears': nc, 'easy_clears': ec}


def cp2_job_stop(charged_before_cp2):
    """Preregistered CP2 per-job hard stop: min(2,000,000, floor((14,000,000 - decisions charged before CP2) / 3))."""
    return max(0, min(CP2_JOB_HARD_STOP, (TOTAL_HARD_STOP - int(charged_before_cp2)) // 3))


def classify_text_hits(hits):
    """Ledger text hits [[event_id, value], ...] -> (unclassified, classified): a hit passes only if listed in
    NONSEED_TEXT_HITS."""
    cls = [h for h in hits if (h[0], int(h[1])) in NONSEED_TEXT_HITS]
    return [h for h in hits if (h[0], int(h[1])) not in NONSEED_TEXT_HITS], cls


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
    """Gate for every dev episode (pure; tested): the M114 CP1 measurement event id if it records an unambiguous pass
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
def _pinned(name, h):
    if sha256(HERE / name) != h:
        raise SystemExit(f'{name} differs from its pin (sha256)')


def m110mod():
    _pinned('m110_hn_bomb.py', M110_SHA256)
    import m110_hn_bomb as m110
    return m110


def m111mod():
    _pinned('m111_late_exposure.py', M111_SHA256)
    import m111_late_exposure as m111
    return m111


def m106mod():
    _pinned('m106_learned_bomb.py', M106_SHA256)
    import m106_learned_bomb as m106
    return m106


def m109mod():
    _pinned('m109_stage_exposure.py', M109_SHA256)
    import m109_stage_exposure as m109
    return m109


_STATE = {'j': None, 'smoke': None}


def bind():
    """M110's bind() (HN wiring: M106 -> M90 -> M87 rebound, pins checked), then M114's names, lane-A blocks, index
    range 108..131, budget; M87's apply87 and M90's bind / ME rebound so that re-entry comes here."""
    m110 = m110mod()
    import m90_scale_distill as m90
    if not hasattr(m110, '_m114_orig_bind'):
        m110._m114_orig_bind = m110.bind
    m110._STATE.update(identity=False, arm='hn', j=_STATE['j'], smoke=_STATE['smoke'])
    m87 = m110._m114_orig_bind()
    m87.TASK_ID, m87.EXPERIMENT, m87.PREREG_MARK = TASK_ID, EXPERIMENT, PREREG_MARK
    m87.prereg_id = prereg_id
    m87.OUT_DIR = OUT_DIR
    m87.BLOCK87, m87.BLOCK_WIDTH87, m87.LANE_B = dict(BLOCK114), BLOCK_WIDTH114, LANE_A114
    m87.START, m87.LO, m87.HI = START, LO, HI
    m87.ME = list(ME)
    m87.M87_BUDGET = TOTAL_HARD_STOP
    m87.apply87 = apply114
    m90.bind, m90.ME = bind, list(ME)
    return m87


def apply114():
    """M110's apply110 (M106 recipe + HN schedule through 107), then the MIX schedule for 108..131 (m75.stage_of,
    m61.STAGE_OF_PHASE over 132 indices, m61.N_PHASES = 132), the difficulty of the one stage this phase process trains
    (smoke: the smoke's), TRAIN_CAP 10k for Stages 5 / 6, and the M114 reserved range forbidden for rollouts."""
    m110 = m110mod()
    m75 = m110.apply110()
    m61, m67 = m75.m61, m75.m67
    base = m75._m110_base_stage_of
    sd = (lambda j: m110.phase_sd('hn', j, base) if j <= START else mix_sd(j))
    m75.stage_of = lambda j: sd(j)[0]
    m61.N_PHASES = N_PHASES114
    m61.STAGE_OF_PHASE = [m75.stage_of(j) for j in range(N_PHASES114)]
    for s in NEW_STAGES:
        m61.TRAIN_CAP[s] = NEW_STAGE_TRAIN_CAP
    m67.STAGE_DIFF.clear()
    m67.STAGE_DIFF.update(DEFAULT_STAGE_DIFF)
    if _STATE['smoke'] is not None:
        s, d = _STATE['smoke']
        m67.STAGE_DIFF[s] = d
    elif _STATE['j'] is not None:
        s, d = sd(_STATE['j'])
        m67.STAGE_DIFF[s] = d
    if RESERVED not in m61.FORBIDDEN_RANGES:
        m61.FORBIDDEN_RANGES = list(m61.FORBIDDEN_RANGES) + [RESERVED]
    m61.seed_audit()
    return m75


# ------------------------------------------------------------------ models (fail-closed gates)
def hn_model(p, index=START):
    """M110 HN committed index-98 / 107 model (m110.committed_arm: file == state == M110 runner manifest)."""
    return m110mod().committed_arm(p, 'hn', index)


def job_model(model, index):
    """MIX model inside a runner job / local work tree: file == the <tag>_state_phase<index>.json next to it, in an
    m114_mix_of_<p> directory."""
    mf = pathlib.Path(model)
    tag = mf.name.split('_model_phase')[0]
    st = json.loads((mf.parent / f'{tag}_state_phase{index}.json').read_text())
    h = sha256(mf)
    if mf.name != f'{tag}_model_phase{index}.pt' or st.get('phase') != index or h != st['model_sha256'] or \
            not mf.parent.name.startswith('m114_mix_of_'):
        raise SystemExit(f'M114 mix index-{index} gate failed (job-local model)')
    return mf, h


def committed_mix(p, index, results=None):
    """MIX index-119 / 131 model from the committed CP1 runner outputs: file == state == manifest."""
    tag = 'cp1' if index == CP1_INDEX else 'cp2'
    d = pathlib.Path(results or HERE / 'fanout' / 'results' / CP1_JOB) / f'cp1-{p}'
    mf = d / cand(p) / f'{tag}_model_phase{index}.pt'
    st = json.loads((d / cand(p) / f'{tag}_state_phase{index}.json').read_text())
    man = {rel: h for h, _, rel in (l.partition('  ') for l in (d / 'SHA256SUMS').read_text().splitlines())}
    h = sha256(mf)
    if st.get('phase') != index or h != st['model_sha256'] or man.get(f'{cand(p)}/{tag}_model_phase{index}.pt') != h:
        raise SystemExit(f'M114 mix index-{index} sha256 gate failed for {p}')
    return mf, h


def hn_src(p):
    return M110_RESULTS / f'cp1-{p}' / f'm110_hn_of_{p}'


def m106_src(p):
    return M106_RESULTS / f'cp1-{p}' / f'm106_bomb_of_{p}'


# ------------------------------------------------------------------ restore child: replay one committed HN phase
def cmd_restore(argv):
    """Replay committed M110 HN phase i (90..107) of lineage p in the training env stack (TSKILL3 v1 features + wall
    mask at every pre-step state; executed input (move, Bomb on the committed Bomb-env steps)); per-step digest ==
    committed (fail closed); the HN (stage, difficulty) of index i reported at every pre-step state; the episode
    TRAIN_CAP == the committed phase's max_frames; labels Y = committed v31 (== the steps log); skill S / K = committed
    labels.npz (S == the steps log skill; K == the native skill mask at every row). = M111's restore with HN's source
    and per-index (stage, difficulty); outputs X / M / Y / S / K + summary."""
    import numpy as np
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'parent', 'phase', 'out'):
        ap.add_argument(f'--{k}', required=True)
    a = ap.parse_args(argv[1:])
    m110 = m110mod()
    m111 = m111mod()
    m87 = bind()
    m75 = m87.apply87()
    m61 = m75.m61
    m61._install()
    m61._single_thread()
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig, REWARD_PRESETS
    from native_rl.ppo_v2 import movement_action_mask
    p, i = int(a.parent), int(a.phase)
    if p not in PARENTS or not HN_LO <= i <= START:
        sys.exit('restore: M110 HN indices 90-107 of the three lineages only')
    stage, d = hn_sd(i)
    src = hn_src(p)
    blo = m110.BLOCK110[p]
    log = m75.read_gz(src / 'steps' / f'phase{i}.steps.jsonl.gz')
    lab = np.load(src / 'labels' / f'phase{i}.npz')['v31'].astype(np.int64)
    sk = np.load(src / 'skill' / f'phase{i}.labels.npz')
    S, K = sk['skill'].astype(np.int8), sk['mask'].astype(bool)
    brec = json.loads((src / 'bomb' / f'phase{i}.json').read_text())
    skj = json.loads((src / 'skill' / f'phase{i}.json').read_text())
    n = len(log)
    if n != m61.PHASE or len(lab) != n or len(S) != n or len(K) != n:
        sys.exit(f'unexpected phase length {n} / {len(lab)} / {len(S)}')
    if lab.tolist() != [r['v31'] for r in log]:
        sys.exit('labels npz differ from the steps log')
    if S.tolist() != [int(r['skill']) for r in log]:
        sys.exit('skill labels differ from the steps log')
    if any(r['stage'] != stage for r in log) or skj.get('stage') != stage or skj.get('difficulty') != d:
        sys.exit('stage / difficulty mismatch with the committed phase')
    cap = m61.TRAIN_CAP[stage]
    if skj.get('max_frames') != cap:
        sys.exit('TRAIN_CAP differs from the committed max_frames')
    if any(not blo <= r['ep'] <= blo + m110.BLOCK_WIDTH110 - 1 for r in log):
        sys.exit('episode seed outside the source block')
    inputs = m111.restore_inputs(n, brec.get('bomb_steps', []))
    if any(int(s) and not x for s, x in zip(S, inputs)):
        sys.exit('a stored Bomb label without a Bomb-env step')
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=stage, difficulty=d,
                    practice=False, max_frames=cap, **REWARD_PRESETS['v2.1'])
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
            if list(map(bool, torch_ppo.skill_action_mask(obs))) != K[g].tolist():
                sys.exit(f'native skill mask differs from the committed mask at row {g}')
            obs, _, _, _, info = env.step((int(r['move']), inputs[g]))
            if int(info['digest']) != int(r['digest_after']):
                sys.exit(f'replay digest mismatch at ep {r["ep"]} k {r["k"]}')
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for suf, arr in (('X', X), ('M', M), ('Y', lab), ('S', S), ('K', K)):
        np.save(f'{out}.{suf}.npy', arr)
    summ = {'parent': p, 'phase': i, 'source': str(src.relative_to(HERE)), 'stage': stage, 'difficulty': d,
            'max_frames': cap, 'states': n, 'episodes': len({r['ep'] for r in log}), 'digest_mismatches': 0,
            'reported_difficulty': sorted(reported), 'bomb_steps': len(brec.get('bomb_steps', [])),
            'skill_label1': int(S.sum()),
            'steps_log_sha256': sha256(src / 'steps' / f'phase{i}.steps.jsonl.gz'),
            'labels_npz_sha256': sha256(src / 'labels' / f'phase{i}.npz'),
            'skill_npz_sha256': sha256(src / 'skill' / f'phase{i}.labels.npz'),
            'features_sha256': hashlib.sha256(X.tobytes()).hexdigest(),
            'masks_sha256': hashlib.sha256(M.tobytes()).hexdigest(),
            'labels_sha256': hashlib.sha256(lab.tobytes()).hexdigest(), 'wall_s': round(time.time() - t0, 1)}
    pathlib.Path(f'{out}.summary.json').write_text(json.dumps(summ, indent=1, sort_keys=True) + '\n')
    print(json.dumps(summ), flush=True)
    sys.stdout.flush()
    os._exit(0)


def prepare(a, R, bud, p, rec, at=START, name=None):
    """Work dir of one chain at index `at` (107: MIX; 98: the identity check): model + Adam = M110 HN's committed
    index-`at` model (gated), state (episode counter 0 in the M114 block at 107; the identity check keeps HN's committed
    counter); Y of indices 0..at (lengths outside the window: M75 / M87 / M106 ARM-B / M110 HN committed labels); S / K
    of 72..at (M106 ARM-B 72..89 and M110 HN 90..at committed skill labels); X / M / Y / S / K of the window indices by
    digest-checked replay (cmd_restore) into a shared dir (hard-linked)."""
    import numpy as np
    import m90_scale_distill as m90
    m87 = bind()
    m75 = m87.m75mod()
    work0 = pathlib.Path(a.work_dir)
    mf, h = hn_model(p, at)
    st = json.loads((hn_src(p) / f'{"cp2" if at == START else "cp1"}_state_phase{at}.json').read_text())

    def labels_file(i):
        if i < 48:
            return m75.phase_labels_file(p, i)
        if i < M106_LO:
            return m90.m87_src(p) / 'labels' / f'phase{i}.npz'
        if i < HN_LO:
            return m106_src(p) / 'labels' / f'phase{i}.npz'
        return hn_src(p) / 'labels' / f'phase{i}.npz'

    def skill_file(i):
        return (m106_src(p) if i < HN_LO else hn_src(p)) / 'skill' / f'phase{i}.labels.npz'
    sizes = [len(np.load(labels_file(i))['v31']) for i in range(at + 1)]
    win = m75.window_indices(sizes)
    if win != list(range(at - 7, at + 1)) or not m75.m54_droppable(sizes) or win[0] < HN_LO:
        sys.exit(f'unexpected FIFO window {win}')
    shared = work0 / f'window_{p}_at{at}'
    shared.mkdir(parents=True, exist_ok=True)
    todo = [i for i in win if not (shared / f'phase{i}.summary.json').exists()]
    m75._threads([(R.job, (bud, f'restore_{p}_phase{i}', m75.m61.PHASE,
                           ME + ['restore', '--library', a.library, '--resource-path', a.resource_path, '--parent',
                                 str(p), '--phase', str(i), '--out', str(shared / f'phase{i}')],
                           str(shared / f'restore_phase{i}.log'), 1)) for i in todo])
    sums = {str(i): json.loads((shared / f'phase{i}.summary.json').read_text()) for i in win
            if (shared / f'phase{i}.summary.json').exists()}
    key = 'window' if at == START else f'window_at_{at}'
    rec[key] = {'indices': win, 'ok': len(sums) == len(win) and all(s['digest_mismatches'] == 0 for s in sums.values()),
                'summaries': {k: {x: s[x] for x in ('stage', 'difficulty', 'max_frames', 'states', 'episodes',
                                                     'digest_mismatches', 'reported_difficulty', 'steps_log_sha256',
                                                     'labels_npz_sha256', 'skill_npz_sha256', 'features_sha256',
                                                     'masks_sha256', 'labels_sha256', 'bomb_steps', 'skill_label1')}
                              for k, s in sums.items()}}
    if not rec[key]['ok']:
        return None
    w = work0 / (name or cand(p))
    w.mkdir(parents=True, exist_ok=True)
    if not (w / f'model_phase{at}.pt').exists():
        shutil.copyfile(mf, w / f'model_phase{at}.pt')
    nxt = 0 if at == START else st.get('next_episode_index')
    (w / f'state_phase{at}.json').write_text(json.dumps(
        {'model_sha256': h, 'next_episode_index': nxt, 'phase': at, 'source': str(pathlib.Path(mf).relative_to(ROOT)),
         'm110_next_episode_index': st.get('next_episode_index'),
         'note': ('M114: episode counter restarts at 0 in the new rollout block' if at == START else
                  'identity check: M110 HN committed episode counter')}, indent=1) + '\n')
    for i in range(at + 1):
        if i in win:
            for suf in ('X.npy', 'M.npy', 'Y.npy', 'S.npy', 'K.npy', 'summary.json'):
                q = w / f'phase{i}.{suf}'
                if not q.exists():
                    os.link(shared / f'phase{i}.{suf}', q)
        else:
            if not (w / f'phase{i}.Y.npy').exists():
                np.save(w / f'phase{i}.Y.npy', np.load(labels_file(i))['v31'].astype(np.int64))
            if i >= M106_LO and not (w / f'phase{i}.S.npy').exists():
                z = np.load(skill_file(i))
                np.save(w / f'phase{i}.S.npy', z['skill'].astype(np.int8))
                np.save(w / f'phase{i}.K.npy', z['mask'].astype(bool))
    rec['parent' if at == START else f'parent_at_{at}'] = {'model': str(pathlib.Path(mf).relative_to(ROOT)),
                                                            'sha256': h, 'm110_state': st}
    return w


# ------------------------------------------------------------------ phase child (training): M110 HN / M106 ARM-B stack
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
    """--arm mix: one MIX training phase (index 108..131 after the M114 preregistration; or a step-0 smoke phase of
    Stage 5 / 6 Easy). --identity: M110's OWN pinned HN phase child unchanged (m110.cmd_phase --arm hn; its blocks,
    schedule and preregistration), indices 99 / 100 of 48600 only, on a work dir prepared by this driver."""
    argv = list(argv)
    arm = _pop(argv, '--arm')
    identity = bool(_pop(argv, '--identity', flag=True))
    j = int(argv[argv.index('--phase') + 1])
    p = int(argv[argv.index('--parent') + 1])
    if identity:
        if arm != 'hn' or p != IDENTITY_TRAIN[0] or j not in IDENTITY_TRAIN[1]:
            sys.exit('identity: M110 HN wiring, indices 99-100 of lineage 48600 only')
        return m110mod().cmd_phase(argv + ['--arm', 'hn'])
    if arm != 'mix':
        sys.exit('--arm mix (or hn with --identity)')
    smoke_diff = _pop(argv, '--smoke-difficulty')
    _STATE['j'] = j
    if '--smoke-stage' in argv:
        s = int(argv[argv.index('--smoke-stage') + 1])
        if smoke_diff is None or (s, int(smoke_diff)) not in SMOKES or j != LO:
            sys.exit('smoke: (stage, difficulty) in the preregistered smoke list, index 108 only')
        _STATE['smoke'] = (s, int(smoke_diff))
        m109mod().widen_smoke_choices()
    m106 = m106mod()
    m87 = bind()
    if _STATE['smoke']:
        m87.prereg_id = lambda: 'checks'                 # step 0 only: smoke phases (never counted)
    else:
        if prereg_id() is None:
            sys.exit('M114 training phases need the M114 preregistration in the ledger')
        if not LO <= j <= HI:
            sys.exit('M114 trains indices 108-131 only')
    m106.install106('bomb', p, j, argv[argv.index('--work-dir') + 1], argv[argv.index('--cdir') + 1])
    return m87.cmd_phase(argv + ['--arm', 'ctrl'])      # M87's own S30 shield is NOT installed ('ctrl' path)


# ------------------------------------------------------------------ val / dev child (learned-only, skill unforced)
def cmd_val_episode(argv):
    """One learned-only episode = m87.cmd_dev_episode with the skill head unforced, M106's read-only val observer and
    M109's stage observer underneath, cap per block; gates: val (CP1; MIX job-local index-119 / HN-107 committed;
    after the preregistration), dev (CP2; committed MIX-131 / HN-107; after an unambiguous CP1 event), identity (checks
    and the CP2 per-lineage re-run: HN-107 on M110's committed CP2 dev episodes s3n 42152 / s3e 42152), pipeline
    (HN-107 on 138990-138999)."""
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'model', 'model-sha256', 'parent', 'who', 'block', 'seed', 'out-prefix'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--set', choices=['val', 'dev', 'identity', 'pipeline'], default='val')
    a = ap.parse_args(argv[1:])
    p, who, blk, seed = int(a.parent), a.who, a.block, int(a.seed)
    if p not in PARENTS or who not in WHO or seed in SEALED:
        sys.exit('lineage / model / seed not allowed')
    if a.set == 'val':
        if prereg_id() is None:
            sys.exit('M114 validation episodes need the M114 preregistration in the ledger')
        if blk not in VAL114 or seed not in VAL114[blk][2]:
            sys.exit('M114 validation: val seeds only')
        stage, d, _, cap = VAL114[blk]
        mf, h = job_model(a.model, CP1_INDEX) if who == 'mix' else hn_model(p)
    elif a.set == 'dev':
        if prereg_id() is None or cp2_gate_id() is None:
            sys.exit('M114 dev episodes need the preregistration and an unambiguous CP1 pass in the ledger')
        if blk not in DEV114 or seed not in DEV_SEEDS or (who, blk) not in CP2_ENTRIES:
            sys.exit('M114 dev: the preregistered (model, block) entries on 42152-42167 only')
        stage, d, _, cap = DEV114[blk]
        mf, h = committed_mix(p, HI) if who == 'mix' else hn_model(p)
    elif a.set == 'identity':
        if who != 'ref' or (blk, seed) not in ((IDENTITY_VAL[1], IDENTITY_VAL[2]), CP2_IDENTITY):
            sys.exit('identity: HN-107 on M110 committed CP2 dev episodes s3n 42152 / s3e 42152 only')
        stage, d, _, cap = DEV114[blk]
        mf, h = hn_model(p)
    else:
        if seed not in PIPELINE_SEEDS or blk not in VAL114 or who != 'ref':
            sys.exit('pipeline: HN-107 on seeds 138990-138999 only')
        stage, d, _, cap = VAL114[blk]
        mf, h = hn_model(p)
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
    m87.CP2_CAP = cap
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


def m110_dev_prefix(p, blk, seed):
    """M110's committed CP2 dev episode of HN-107 (lineage p, block blk, seed)."""
    return M110_CP2_RESULTS / f'cp2-{p}' / f'm110_hn_of_{p}' / 'dev_phase107' / 'unforced' / blk / \
        f's{DEV114[blk][0]}_{seed}'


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
    """[(fn, args)] of one model's 44 CP1 validation episodes (each reserves its worst case once it holds a slot)."""
    jobs = []
    index = CP1_INDEX if who == 'mix' else START
    for blk, (stage, d, seeds, cap) in VAL114.items():
        for s in seeds:
            prefix = ep_prefix(out, p, who, blk, s, 'val', index, VAL114)
            if _ep_done(prefix):
                continue
            prefix.parent.mkdir(parents=True, exist_ok=True)
            w = EP_WORST[cap]
            jobs.append((R.job, (bud, f'val_{who}_{p}_{blk}_{s}', w, episode_cmd(a, model, sha, p, who, blk, s, prefix,
                                                                                 'val'),
                                 str(prefix) + '.stderr.txt', prio, None,
                                 (lambda pr, w_: (lambda rc: _ep_used(pr, rc, w_)))(prefix, w))))
    return jobs


def identity_digest(mine, theirs):
    """Per-lineage CP2 identity re-run (pure): actions, report keys and tti rows of the re-run == the committed M110
    episode."""
    keys = ('frames', 'alive_frames', 'deaths', 'cleared', 'digest', 'bombs_used')
    r = {'actions_identical': [(x['movement_action'], x.get('skill_action')) for x in read_gz(f'{mine}.trace.jsonl.gz')]
         == [(x['movement_action'], x.get('skill_action')) for x in read_gz(f'{theirs}.trace.jsonl.gz')],
         'report_identical': {k: read_gz(f'{mine}.report.jsonl.gz')[0][k] for k in keys} ==
         {k: read_gz(f'{theirs}.report.jsonl.gz')[0][k] for k in keys},
         'tti_rows_identical': read_gz(f'{mine}.tti.jsonl.gz') == read_gz(f'{theirs}.tti.jsonl.gz')}
    r['pass'] = all(r.values())
    return r


# ------------------------------------------------------------------ runner: window + chain 108..131 + CP1 val
def cmd_runner_cp1(a):
    if prereg_id() is None:
        sys.exit('M114 training needs the M114 preregistration in the ledger')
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
           'schedule': {str(j): list(mix_sd(j)) for j in range(LO, HI + 1)},
           'pins': {'m110': M110_SHA256, 'm111': M111_SHA256, 'm106': M106_SHA256, 'm109': M109_SHA256}}
    (out / 'train').mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'train' / f'budget_{p}.json', 0, int(a.hard_stop))
    bud.write()
    R = m75.Run(a)
    w = prepare(a, R, bud, p, rec)
    if w is None:
        m87._wj(out / 'train' / f'runner_{p}.json', rec)
        sys.exit('window restore failed')
    cdir = out / cand(p)
    cdir.mkdir(parents=True, exist_ok=True)
    rmf, rh = hn_model(p)
    val_threads = [threading.Thread(target=m75._threads, args=(val_jobs(R, bud, a, p, 'ref', rmf, rh, out, 2),))]
    val_threads[0].start()
    last = START
    for j in range(LO, HI + 1):
        if time.time() - t0 > a.wall_limit_s:
            bud.note({'job': f'{cand(p)}_phase{j}', 'skipped': 'wall_limit'})
            break
        if not (w / f'state_phase{j}.json').exists():
            cmd = ME + ['phase', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(p),
                        '--phase', str(j), '--work-dir', str(w), '--cdir', str(cdir), '--buffer-dir',
                        str(w / 'rebuild'), '--arm', 'mix']
            rc, _ = R.job(bud, f'train_{cand(p)}_phase{j}', m61.PHASE, cmd, str(w / f'phase{j}.log'), 0)
            if rc != 0 or not (w / f'state_phase{j}.json').exists():
                bud.note({'job': f'{cand(p)}_phase{j}', 'stopped': 'phase failed', 'rc': rc})
                if (w / f'phase{j}.log').exists():
                    shutil.copyfile(w / f'phase{j}.log', cdir / f'failed_phase{j}.log')
                break
        last = j
        if j == CP1_INDEX:
            st = m90._save_ckpt(w, cdir, j, 'cp1')
            th = threading.Thread(target=m75._threads, args=(val_jobs(
                R, bud, a, p, 'mix', cdir / f'cp1_model_phase{j}.pt', st['model_sha256'], out, 1),))
            th.start()
            val_threads.append(th)
    r = {'last_completed_index': last, 'complete': last == HI}
    if last >= LO and last != CP1_INDEX:
        tag = 'cp2' if last == HI else 'resume'
        m90._save_ckpt(w, cdir, last, tag)
        r['checkpoint'] = f'{tag}_model_phase{last}.pt'
    for th in val_threads:
        th.join()
    rec.update(chain=r, finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               wall_s=round(time.time() - t0, 1), decisions=sum(json.loads(bud.path.read_text())['charged'].values()))
    m87._wj(out / 'train' / f'runner_{p}.json', rec)
    return 0 if r['complete'] else 1


# ------------------------------------------------------------------ runner: CP2 dev
def cp2_entries():
    return [(who, blk, s) for who, blk in CP2_ENTRIES for s in DEV_SEEDS]


def cmd_runner_cp2(a):
    """Per lineage: first the identity re-run of HN-107 on M110's committed CP2 dev episode s3e 42152 (digest-equal
    licenses reusing M110's HN-107 S1H / S3N / S3E dev episodes), then the dev entries in queue order on nproc slots; an
    episode that cannot reserve its worst case while nothing else runs is cut (recorded)."""
    if prereg_id() is None or cp2_gate_id() is None:
        sys.exit('M114 CP2 needs the preregistration and an unambiguous CP1 pass in the ledger')
    hard = int(a.hard_stop)
    if hard > CP2_JOB_HARD_STOP:
        sys.exit('per-job hard stop above the preregistered CP2 line')
    m75 = bind().m75mod()
    p, out, t0 = int(a.parent), pathlib.Path(a.out_dir), time.time()
    models = {'mix': committed_mix(p, HI), 'ref': hn_model(p)}
    (out / 'cp2').mkdir(parents=True, exist_ok=True)
    bud = m75.m67.Budget(out / 'cp2' / f'budget_{p}.json', 0, hard)
    bud.write()
    rec = {'task': TASK_ID, 'set': 'dev', 'parent_lineage': p, 'cpu': m75.cpu_record(), 'hard_stop': hard,
           'models': {k: v[1] for k, v in models.items()}, 'prereg': prereg_id(), 'cp1_event': cp2_gate_id(),
           'starts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    blk, sd = CP2_IDENTITY
    ip = out / cand(p, 'ref') / 'identity_phase107' / blk / f's{DEV114[blk][0]}_{sd}'
    ip.parent.mkdir(parents=True, exist_ok=True)
    if not _ep_done(ip):
        w0 = EP_WORST[DEV114[blk][3]]
        bud.reserve('identity', w0)
        rc, wall = m75.m67._run(episode_cmd(a, *models['ref'], p, 'ref', blk, sd, ip, 'identity'), str(ip) + '.stderr.txt')
        bud.settle('identity', _ep_used(ip, rc, w0), {'job': 'identity', 'rc': rc, 'wall_s': wall})
    rec['identity'] = identity_digest(ip, m110_dev_prefix(p, blk, sd)) if _ep_done(ip) else {'pass': False}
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
            index = HI if who == 'mix' else START
            prefix = ep_prefix(out, p, who, blk, sd, 'dev', index, DEV114)
            if _ep_done(prefix):
                continue
            w = EP_WORST[DEV114[blk][3]]
            key = f'dev_{who}_{p}_{blk}_{sd}'
            ok = True
            while not bud.reserve(key, w):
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
            used = _ep_used(prefix, rc, w)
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
    return 0 if not cut and not failed and rec['identity']['pass'] else 1


# ------------------------------------------------------------------ worker side: seed scan, checks
def seed_scan():
    """Collision scan for 138000-138999 before the preregistration: M75's evidence scanner (seed-keyed integers in
    every .json / .jsonl) over research/rsi/evidence and research/rsi/fanout/results, and a raw text search of every
    6-digit number in the ledger lines (M114's own events excluded); every text hit must be a classified non-seed."""
    m75 = bind().m75mod()
    m75.SCAN_SKIP = ('m114_',)
    ev = m75.evidence_scan(SCAN_BLOCKS)
    fr = m75.evidence_scan(SCAN_BLOCKS, root=HERE / 'fanout' / 'results')
    txt = [[json.loads(line).get('event_id'), int(x)] for line in LEDGER.read_text().splitlines()
           if not str(json.loads(line).get('intervention', '')).startswith(TASK_ID)
           for x in re.findall(r'(?<![\d.])\d{6}(?![\d.])', line) if SCAN_BLOCKS[0][0] <= int(x) <= SCAN_BLOCKS[0][1]]
    unclassified, classified = classify_text_hits(txt)
    ok = ev['played_overlaps'] == 0 and fr['played_overlaps'] == 0 and ev['ledger_seed_key_hits'] == 0 and \
        not unclassified
    return {'blocks': SCAN_BLOCKS,
            'rollout_blocks': {str(p): [BLOCK114[p], BLOCK114[p] + BLOCK_WIDTH114 - 1] for p in PARENTS},
            'reserved': list(RESERVED), 'val': {k: [v[2][0], v[2][-1]] for k, v in VAL114.items()},
            'pipeline': [PIPELINE_SEEDS[0], PIPELINE_SEEDS[-1]], 'evidence': ev, 'fanout_results': fr,
            'ledger_text_hits': txt, 'ledger_text_hits_classified': [[e, v, NONSEED_TEXT_HITS[(e, v)]]
                                                                     for e, v in classified],
            'ledger_text_hits_unclassified': unclassified, 'pass': bool(ok)}


def _phase_cmd(a, p, j, w, cdir, arm, extra=()):
    return ME + ['phase', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(p),
                 '--phase', str(j), '--work-dir', str(w), '--cdir', str(cdir), '--buffer-dir', str(w / 'rebuild'),
                 '--arm', arm] + list(extra)


def identity_phase(a, R, bud, out, p, j, w, cdir):
    """Run identity phase j (M110's own HN phase child) and compare with M110 HN's committed phase j."""
    import numpy as np
    r = {}
    if not (w / f'state_phase{j}.json').exists():
        r['rc'] = R.job(bud, f'identity_train_{j}', PHASE_DECISIONS, _phase_cmd(a, p, j, w, cdir, 'hn', ['--identity']),
                        str(out / f'identity_train_{j}.log'), 0)[0]
    theirs = hn_src(p)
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
             rule_bombs=sk_m.get('confirmed'), stage=sk_m.get('stage'), difficulty=sk_m.get('difficulty'),
             phase_record_equal={k: [mrec.get(k), trec[0].get(k) if trec else None]
                                 for k in ('torch_seed', 'episode_index_start', 'game_seeds', 'decisions',
                                           'labels_mask_invalid', 'aux_buffer')},
             model_sha256=sha256(w / f'model_phase{j}.pt'))
    return r


def cmd_checks(a):
    """Step 0 + checks before the preregistration (local, fail closed): pins, HN-98 / HN-107 gates, seed scan, seed
    audit, MIX schedule; window restore of lineage 48600 at index 107 (100..107) and at index 98 (91..98) through this
    driver's restore / prepare (digest-checked replay of HN's committed phases); identity of the training child (M110's
    own HN phase child, indices 99 and 100 of 48600 from HN's committed index-98 state == M110's committed phases:
    steps / labels / skill rows / Bomb record / skill summary); one SMOKE_STEPS smoke phase per new stage (5, 6 Easy)
    at index 108 from the index-107 window through the MIX phase child (reported stage / difficulty == configured every
    step; rule-Bomb labels 1 exactly on confirmed rule Bombs); identity of the evaluation child (HN-107 48600, unforced,
    s3n 42152 == M110's committed CP2 dev episode); learned-only pipeline episodes of HN-107 on Stage 5 / 6 Easy (30k)."""
    import numpy as np
    m87 = bind()
    m75 = m87.apply87()
    m61, m67 = m75.m61, m75.m67
    m111 = m111mod()
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, CHECKS_HARD_STOP)
    bud.write()
    R = m75.Run(a)
    p = IDENTITY_TRAIN[0]
    gates = {}
    for q in PARENTS:
        for idx in (98, START):
            try:
                gates[f'{q}_{idx}'] = hn_model(q, idx)[1]
            except (SystemExit, FileNotFoundError) as e:
                gates[f'{q}_{idx}'] = f'FAILED: {e}'
    rec = {'pins': {f: sha256(HERE / f) for f in ('m110_hn_bomb.py', 'm111_late_exposure.py', 'm106_learned_bomb.py',
                                                  'm109_stage_exposure.py', 'm90_scale_distill.py',
                                                  'm87_shield_distill.py', 'm75_scale_ppo.py', 'tti_shield_bomb.py',
                                                  'tti_shield_ext.py', 'm98_shield_bomb.py', 'm61_stage3_ppo.py',
                                                  'm67_v4_demo_ppo.py', 'm97_s3_clear_confirm.py')},
           'seed_audit': m61.seed_audit(), 'blocks': {str(q): list(m61.block_of(q)) for q in PARENTS},
           'schedule': {str(j): [m61.phase_stage(j)] + list(mix_sd(j)) for j in range(LO, HI + 1)},
           'n_phases': m61.N_PHASES, 'train_cap': {str(k): v for k, v in m61.TRAIN_CAP.items()},
           'torch_seed_offset': m67.TORCH_SEED_OFFSET, 'hn_gates': gates,
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'seed_scan': seed_scan()}
    ws = {}
    for s, _ in SMOKES:
        ws[s] = prepare(a, R, bud, p, rec, START, f'm114_smoke{s}_of_{p}')
        if ws[s] is None:
            _wj(out / 'checks.json', rec)
            sys.exit('window restore failed')
    ws['ident'] = prepare(a, R, bud, p, rec, 98, f'm114_ident_of_{p}')
    if ws['ident'] is None:
        _wj(out / 'checks.json', rec)
        sys.exit('window restore (index 98) failed')
    ident = {}
    cdir = out / 'identity_train' / f'm114_ident_of_{p}'
    for j in IDENTITY_TRAIN[1]:
        ident[j] = identity_phase(a, R, bud, out, p, j, ws['ident'], cdir)
    rec['identity_train'] = ident
    ok_ident = all(ident[j].get(k) for j in IDENTITY_TRAIN[1] for k in (
        'steps_identical', 'labels_identical', 'skill_rows_identical', 'bomb_record_identical',
        'skill_summary_identical'))
    rec['identity_train_note'] = ('checkpoint files embed the EnvConfig library / resource paths, so their sha256 '
                                  'differs between machines; the index-99 update is verified by index 100, whose '
                                  'committed rollouts are sampled from the index-99 model')
    smoke = {}
    for s, diff in SMOKES:
        w = ws[s]
        cdir = out / 'smoke' / f'm114_smoke{s}_of_{p}'
        if not (w / f'state_phase{LO}.json').exists():
            cmd = _phase_cmd(a, p, LO, w, cdir, 'mix', ['--smoke-stage', str(s), '--smoke-difficulty', str(diff),
                                                        '--smoke-steps', str(SMOKE_STEPS), '--smoke-warmup', '0'])
            smoke[f's{s}_rc'] = R.job(bud, f'smoke_s{s}', SMOKE_STEPS, cmd, str(out / f'smoke_s{s}.log'), 0)[0]
        f = cdir / 'steps' / f'phase{LO}.steps.jsonl.gz'
        if f.exists() and (cdir / 'skill' / f'phase{LO}.json').exists():
            steps = read_gz(f)
            dif = json.loads((cdir / 'difficulty' / f'phase{LO}.json').read_text())
            sk = json.loads((cdir / 'skill' / f'phase{LO}.json').read_text())
            brec = json.loads((cdir / 'bomb' / f'phase{LO}.json').read_text())
            labs = np.load(cdir / 'skill' / f'phase{LO}.labels.npz')['skill']
            lc = m111.smoke_label_check(labs, brec)
            smoke[f's{s}'] = {
                'decisions': len(steps), 'stage_rows': sorted({r['stage'] for r in steps}),
                'episodes': sorted({r['ep'] for r in steps}),
                'label_mask_valid_share': sum(1 for r in steps if r['label_mask_valid']) / len(steps),
                'alive_share': sum(1 for r in steps if r['alive']) / len(steps),
                'difficulty_check': {k: dif.get(k) for k in ('stage', 'configured_difficulty', 'resets',
                                                             'pre_step_states_checked', 'reported', 'stage_ids')},
                'shield_rows': {k: sk.get(k) for k in ('ok', 'rows', 'row_mismatches', 'label_mismatches',
                                                       'overrides', 'fallbacks', 'override_rate_alive', 'stage',
                                                       'max_frames', 'difficulty', 'requests', 'confirmed',
                                                       'rule_bomb_labels', 'requests_bomb_masked', 'skill_buffer',
                                                       'skill_buffer_pos', 'skill_buffer_parts',
                                                       'force_skill_none')},
                'bomb_record': {'bomb_steps': brec.get('bomb_steps'), 'confirmed': brec.get('confirmed'),
                                'life_losses': len(brec.get('life_losses', []))},
                'label_check': lc}
            smoke[f's{s}']['pass'] = bool(
                len(steps) == SMOKE_STEPS and smoke[f's{s}']['stage_rows'] == [s] and
                dif.get('reported') == [diff] and sk.get('difficulty') == diff and sk.get('stage') == s and
                sk.get('max_frames') == NEW_STAGE_TRAIN_CAP and
                dif.get('pre_step_states_checked') == SMOKE_STEPS and dif.get('resets', 0) >= 1 and sk.get('ok') and
                sk.get('force_skill_none') is False and lc['ok'] and
                all(m61.SMOKE_BLOCK[0] <= e <= m61.SMOKE_BLOCK[1] for e in smoke[f's{s}']['episodes']))
    rec['smoke'] = smoke
    eps = {}
    pm = hn_model(p)
    todo = [('identity', 'ref', IDENTITY_VAL[1], IDENTITY_VAL[2], pm),
            ('pipeline', 'ref', 's5e', PIPELINE_SEEDS[0], pm), ('pipeline', 'ref', 's6e', PIPELINE_SEEDS[1], pm)]
    for what, who, blk, seed, (mf, h) in todo:
        prefix = out / what / f'{who}_{blk}_{seed}'
        prefix.parent.mkdir(parents=True, exist_ok=True)
        cap = (DEV114 if what == 'identity' else VAL114)[blk][3]
        if not _ep_done(prefix):
            R.job(bud, f'{what}_{who}_{blk}_{seed}', EP_WORST[cap],
                  episode_cmd(a, mf, h, p, who, blk, seed, prefix, what), str(prefix) + '.stderr.txt', 0, None,
                  (lambda pr, w_: (lambda rc: _ep_used(pr, rc, w_)))(prefix, EP_WORST[cap]))
        if _ep_done(prefix):
            eps[f'{what}_{who}_{blk}_{seed}'] = dict(_episode(prefix, cap), stage_obs=json.loads(
                pathlib.Path(f'{prefix}.stage.json').read_text()))
        else:
            eps[f'{what}_{who}_{blk}_{seed}'] = {'failed': True}
    mine_p = out / 'identity' / f'ref_{IDENTITY_VAL[1]}_{IDENTITY_VAL[2]}'
    ie = identity_digest(mine_p, m110_dev_prefix(p, IDENTITY_VAL[1], IDENTITY_VAL[2])) if _ep_done(mine_p) else {}
    rec['identity_eval'] = ie
    rec['pipeline_episodes'] = eps
    rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
    pe = {k: v for k, v in eps.items() if k.startswith('pipeline')}
    rec['pass'] = bool(rec['window']['ok'] and rec['window_at_98']['ok'] and rec['seed_scan']['pass'] and
                       all(not str(v).startswith('FAILED') for v in gates.values()) and ok_ident and
                       m61.N_PHASES == N_PHASES114 and
                       all(smoke.get(f's{s}', {}).get('pass') for s, _ in SMOKES) and ie.get('pass') and
                       len(pe) == 2 and all(v.get('difficulty') == [EASY] and
                                            v.get('stage_ids') == [VAL114[k.split('_')[2]][0]] for k, v in pe.items()))
    _wj(out / 'checks.json', rec)
    print(json.dumps({'pass': rec['pass'], 'identity_train': ident, 'identity_eval': ie,
                      'smoke': {k: (v.get('pass'), v.get('label_check')) if isinstance(v, dict) else v
                                for k, v in smoke.items()},
                      'pipeline': {k: {x: v.get(x) for x in ('frames', 'alive_frames', 'cleared', 'difficulty',
                                                             'stage_ids', 'bombs_used')} for k, v in eps.items()},
                      'decisions': rec['decisions'], 'seed_scan_pass': rec['seed_scan']['pass']}, default=str))
    return 0 if rec['pass'] else 1


# ------------------------------------------------------------------ worker side: collect / compute
def collect(job_id, results=HERE / 'fanout' / 'results'):
    import m90_scale_distill as m90
    return m90.collect(job_id, results)


def _episode(prefix, cap):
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
            'deaths': int(rep['deaths']), 'bombs_used': int(rep['bombs_used']), 'value': value_cap(rep, cap),
            'cap': cap, 'digest': str(rep.get('digest')), 'difficulty': diff, 'stage_ids': stg['stage_ids'],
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
        stage, dd, seeds, cap = design[blk]
        eps = {}
        for s in seeds:
            pre = ep_prefix(d, p, who, blk, s, what, index, design)
            if _ep_done(pre):
                eps[s] = _episode(pre, cap)
        r[blk] = eps
    return r


def phase_mechanism(d, p):
    """Report: per index the stage / difficulty, S30F rows (overrides, fallbacks, override rate), rule Bombs and the
    rule-Bomb label check (labels = 1 exactly on confirmed rule Bombs, never on a dead-state request)."""
    import numpy as np
    m111 = m111mod()
    out = {}
    for j in range(LO, HI + 1):
        f = d / cand(p) / 'skill' / f'phase{j}.json'
        if f.exists():
            s = json.loads(f.read_text())
            out[j] = {k: s.get(k) for k in ('ok', 'stage', 'difficulty', 'max_frames', 'decisions', 'overrides',
                                            'fallbacks', 'override_rate_alive', 'alive_decisions', 'requests',
                                            'confirmed', 'rule_bomb_labels', 'requests_bomb_masked', 'skill_buffer_pos',
                                            'force_skill_none')}
            df = d / cand(p) / 'difficulty' / f'phase{j}.json'
            if df.exists():
                out[j]['reported_difficulty'] = json.loads(df.read_text()).get('reported')
            lf, bf = d / cand(p) / 'skill' / f'phase{j}.labels.npz', d / cand(p) / 'bomb' / f'phase{j}.json'
            if lf.exists() and bf.exists():
                out[j]['label_check'] = m111.smoke_label_check(np.load(lf)['skill'], json.loads(bf.read_text()))
    return out


def _values(per_p, who):
    return {'s56': [e['value'] for b in ('s5e', 's6e') for _, e in sorted(per_p[who][b].items())],
            'hn': [e['value'] for b in ('s1h', 's3n') for _, e in sorted(per_p[who][b].items())],
            's3': [e['value'] for _, e in sorted(per_p[who]['s3e'].items())]}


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
        per[p] = {'mix': _blocks(d, p, 'mix', 'val', CP1_INDEX, VAL114),
                  'ref': _blocks(d, p, 'ref', 'val', START, VAL114),
                  'runner': json.loads((d / 'train' / f'runner_{p}.json').read_text()),
                  'mechanism': phase_mechanism(d, p)}
    complete = all(len(per[p][w][b]) == len(VAL114[b][2]) for p in PARENTS for w in WHO for b in VAL114)
    out = {'per_lineage': per, 'complete': complete}
    out['integrity'] = {
        'difficulty_ok': all(e['difficulty'] == [VAL114[b][1]] for p in PARENTS for w in WHO for b in VAL114
                             for e in per[p][w][b].values()),
        'stage_ok': all(e['stage_ids'] == [VAL114[b][0]] for p in PARENTS for w in WHO for b in VAL114
                        for e in per[p][w][b].values()),
        'training_rows_ok': all(v.get('ok') for p in PARENTS for v in per[p]['mechanism'].values()),
        'rule_bomb_labels_ok': all(v.get('label_check', {}).get('ok') for p in PARENTS
                                   for v in per[p]['mechanism'].values()),
        'schedule_ok': all([per[p]['mechanism'].get(j, {}).get('stage'),
                            per[p]['mechanism'].get(j, {}).get('difficulty')] == list(mix_sd(j)) and
                           per[p]['mechanism'][j].get('reported_difficulty') == [mix_sd(j)[1]]
                           for p in PARENTS for j in range(LO, CP1_INDEX + 1)),
        'window_ok': all(per[p]['runner'].get('window', {}).get('ok') for p in PARENTS)}
    out['decisions'] = sum(per[p]['runner']['decisions'] for p in PARENTS)
    if not complete:
        out['verdict'] = 'INCOMPLETE'
        return out
    v = {w: {p: dict(_values(per[p], w), e_clears=sum(e['cleared'] for e in per[p][w]['s1e'].values()))
             for p in PARENTS} for w in WHO}
    out['rule'] = cp1_rule(v)
    out['verdict'] = out['rule']['verdict']
    out['report'] = {w: {b: _summary(e for p in PARENTS for e in per[p][w][b].values()) for b in VAL114} for w in WHO}
    out['report_per_lineage'] = {w: {str(p): {b: _summary(per[p][w][b].values()) for b in VAL114} for p in PARENTS}
                                 for w in WHO}
    return out


def cp2_compute(results):
    """CP2 rule over MIX-131 (new dev episodes) vs HN-107 (S5E / S6E new; S1H / S3N / S3E = M110's committed CP2 dev
    episodes, valid only where the lineage's identity re-run is digest-equal)."""
    results = pathlib.Path(results)
    per = {}
    for p in PARENTS:
        d = results / f'cp2-{p}'
        per[p] = {'mix': _blocks(d, p, 'mix', 'dev', HI, DEV114, [b for w, b in CP2_ENTRIES if w == 'mix']),
                  'ref': _blocks(d, p, 'ref', 'dev', START, DEV114, [b for w, b in CP2_ENTRIES if w == 'ref']),
                  'runner': json.loads((d / 'cp2' / f'runner_{p}.json').read_text())}
        reuse = {}
        for b in CP2_REUSE:
            reuse[b] = {s: _episode(m110_dev_prefix(p, b, s), DEV114[b][3]) for s in DEV_SEEDS
                        if _ep_done(m110_dev_prefix(p, b, s))}
        per[p]['ref'].update(reuse)
    complete = all(len(per[p][w][b]) == 16 for p in PARENTS for w, b in CP2_ENTRIES) and \
        all(len(per[p]['ref'][b]) == 16 for p in PARENTS for b in CP2_REUSE)
    ident = {str(p): per[p]['runner'].get('identity', {}) for p in PARENTS}
    out = {'per_lineage': per, 'complete': complete, 'identity': ident,
           'reuse_note': 'HN-107 S1H / S3N / S3E dev = M110 CP2 committed episodes (m110-cp2-20261212)'}
    out['integrity'] = {
        'identity_ok': all(v.get('pass') for v in ident.values()),
        'difficulty_ok': all(e['difficulty'] == [DEV114[b][1]] for p in PARENTS for w in WHO for b in per[p][w]
                             for e in per[p][w][b].values()),
        'stage_ok': all(e['stage_ids'] == [DEV114[b][0]] for p in PARENTS for w in WHO for b in per[p][w]
                        for e in per[p][w][b].values())}
    out['decisions'] = sum(per[p]['runner']['decisions'] for p in PARENTS)
    if not complete or not out['integrity']['identity_ok']:
        out['verdict'] = 'INCOMPLETE'
        return out
    v = {w: {p: _values(per[p], w) for p in PARENTS} for w in WHO}
    for p in PARENTS:
        v['mix'][p].update(n_clears=sum(e['cleared'] for e in per[p]['mix']['s1n'].values()),
                           e_clears=sum(e['cleared'] for e in per[p]['mix']['s1e'].values()))
    out['rule'] = cp2_rule(v)
    out['verdict'] = out['rule']['verdict']
    out['report'] = {w: {b: _summary(e for p in PARENTS for e in per[p][w].get(b, {}).values())
                         for b in DEV114} for w in WHO}
    return out


def dataset_card(results):
    results = pathlib.Path(results)
    files = sorted(str(f.relative_to(HERE)) for f in results.rglob('labels/phase*.npz'))
    return {'name': 'M114 MIX continuation training rollouts and labels', 'task': TASK_ID,
            'created_by': 'lane A worker', 'source': 'GitHub-hosted runner jobs ' + CP1_JOB,
            'parents': 'M110 HN index-107 (3 lineages)',
            'seeds': {'rollouts': {str(p): [BLOCK114[p], BLOCK114[p] + BLOCK_WIDTH114 - 1] for p in PARENTS}},
            'schedule': 'indices 108..131, j mod 8: 0 S3E, 1 S5E, 2 S3E, 3 S1H, 4 S3E, 5 S6E, 6 S3E, 7 S3N',
            'labels': {'movement': 'v3.1 (Stage 3) / v3-m3 (Stages 1, 5, 6), replaced by the S30F action on overrides',
                       'skill': 'M98 rule: 1 on rule-Bomb decisions (request AND Bomb valid under the native mask)'},
            'excluded': 'dev 42152-42167, sealed 43000-43099, val / pipeline 138800-138999',
            'files_labels_npz': files, 'licence': 'project-internal research data'}


def _wj(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + '\n')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'phase':
        return cmd_phase(argv)
    if argv and argv[0] == 'restore':
        return cmd_restore(argv)
    if argv and argv[0] == 'val-episode':
        return cmd_val_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name, hs in (('m114-cp1', JOB_HARD_STOP), ('m114-cp2', CP2_JOB_HARD_STOP)):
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
    s.add_argument('--work-dir', default='/tmp/m114_checks_work')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    s.add_argument('--label-procs', type=int, default=1)
    sub.add_parser('seed-scan')
    sub.add_parser('cp1-compute')
    sub.add_parser('cp2-compute')
    a = ap.parse_args(argv)
    if a.mode == 'm114-cp1':
        if a.hard_stop > JOB_HARD_STOP:
            sys.exit('per-job hard stop above the CP1 line')
        return cmd_runner_cp1(a)
    if a.mode == 'm114-cp2':
        return cmd_runner_cp2(a)
    if a.mode == 'checks':
        return cmd_checks(a)
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps({k: r[k] for k in ('pass', 'ledger_text_hits', 'ledger_text_hits_unclassified')} | {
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
        print(json.dumps(r.get('rule'), default=str, indent=1))
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
