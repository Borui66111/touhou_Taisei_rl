#!/usr/bin/env python3
"""M111 (LONG, lane B): late-stage exposure v2 on ARM-B-89.

Brief claude/taisei-rsi-worker-brief-20261211-f.md task M111 (rank 1, lane B; supervisor Cycle 69).
H111: continuing ARM-B-89 with Stage 5/6 Easy phases in place of HALF of its Stage 1 Normal phases (S3 share unchanged
at 1/2) lifts learned-only Stage 5/6 survival >= 1.30x without losing Stage 3 Easy.

THIN WRAPPER over research/rsi/m106_learned_bomb.py (sha256 pinned; never edited; the committed successor of the
69ec8777 version that lane A's CP2 commit 4a3a75ef left on the branch -- it only added CP2 report fields) and through it
the pinned m90 / m87 / m75 / m68 / m67 / m61 phase process. The training stack is M106's ARM-B byte for byte
(m106.install106('bomb', ...): S30F rollouts through tti_shield_bomb.BombGuard with the M98 rule ON, executed by the
pinned Bomb env; aux movement label = the S30F action on overrides; skill head unforced (native mask); executed skill =
the rule's (1 on rule-Bomb decisions) stored with its log-probability; skill aux CE lambda 1 on 64 uniform + 8 label-1
states from the arm's own labelled decisions (FIFO 200k), own RNG). ONE variable differs from an M106 continuation:
the phase stage schedule of indices 90..107
      j mod 6:  0 -> S3 Easy, 1 -> S5 Easy, 2 -> S1 Normal, 3 -> S3 Easy, 4 -> S6 Easy, 5 -> S3 Easy
(an M106 continuation would be even -> S3 Easy, odd -> S1 Normal). Stage 5 / 6 training episodes: cap 10,000 (= the
recipe's Stage 3 cap, as M109), Easy; aux movement labels from the recipe's non-Stage-3 teacher path (v3-m3) replaced by
the S30F action on overrides (as M109). Rebinding is constants only (m75.stage_of, m61.STAGE_OF_PHASE,
m61.TRAIN_CAP[5 / 6], m67.STAGE_DIFF[5 / 6], rollout blocks, names, budget).
  * Parent per lineage = M106 ARM-B index-89 chain state: cp2_model_phase89.pt (model + Adam; m106.committed_model gate
    file == state == runner manifest; read only). Episode counter restarts at 0 in the lane-B block of the lineage.
  * FIFO windows (movement aux and skill aux) at the start of index 90 = M106 ARM-B's own indices 82..89 (the m61 /
    m106 FIFO rules; 82 from 704): X / M by a digest-checked replay of ARM-B's committed steps logs here (`restore`:
    executed input = (move, Bomb on the committed Bomb-env steps)); Y = the committed v3.1 / v3-m3 / S30F labels; skill
    labels S and native skill masks K of 72..89 from the committed skill/phase<i>.labels.npz (lengths outside the
    window, as M106).
  * ARM-L ('late') = the chain 90..107. Reference 'ref' = ARM-B-89 frozen (the committed model), evaluated here on the
    same validation / dev seeds.
  * Evaluation: LEARNED-ONLY = M87 CP2's dev child (m87.cmd_dev_episode: m54 episode child = torch_ppo.evaluate,
    deterministic argmax, wall mask on, M56 difficulty observer) with the skill head UNFORCED (native-masked argmax,
    stock-masked; M106's 'unforced' val observer underneath: S30F reason per decision, P(Bomb), stock; report only), no
    shield, no rule; M109's read-only stage observer (stage_id at reset + every pre-step state == the configured stage,
    fail closed); M106's stamp fix for difficulty names; cap 30,000 on Stage 5 / 6, 20,000 on Stage 1 / 3; value = cap
    if cleared else alive frames.
Modes: phase / restore / val-episode (children), m111-cp1 / m111-cp2 (runner entries), checks / seed-scan /
  cp1-compute / cp2-compute (worker side).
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

TASK_ID, EXPERIMENT = 'M111', 'E41lateexposure2'
PREREG_MARK = 'M111 preregistration'
CP1_MARK = 'M111 CP1'
AMEND_A_MARK = 'M111 Amendment A'   # supervisor Cycle 72 (brief 2026-12-12 rank 2): CP2 after the CP1 miss (G6 rule 3)
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm111_late_exposure_20261212'
M106_SHA256 = '2e6ad936b57a602e35009a0909b329dcf4099f0a8b20a2f007bde04bdf6d785c'   # m106_learned_bomb.py @ 4a3a75ef
M109_SHA256 = 'c3e08e47cffcb288d099d44f98c8f1243ac4b7ad3fb4a40a30d88ea4d913f13d'   # m109 (stage observer, smoke widen)
M106_CP1_JOB = 'm106-cp1-20261211'
M106_RESULTS = HERE / 'fanout' / 'results' / M106_CP1_JOB
PARENTS = [48500, 48600, 48700]
START, LO, CP1_INDEX, HI = 89, 90, 98, 107
M106_LO = 72                                       # first M106 index (ARM-B's own labelled phases start here)
SCHEDULE = {0: 3, 1: 5, 2: 1, 3: 3, 4: 6, 5: 3}   # j mod 6 -> stage, indices 90..107
NEW_STAGES = (5, 6)
EASY, NORMAL = 1, 2
NEW_STAGE_TRAIN_CAP = 10_000                      # = the recipe's Stage 3 training cap (as M109)
BLOCK111 = {48500: 128000, 48600: 128200, 48700: 128400}
BLOCK_WIDTH111 = 200
LANE_B111 = (128000, 128999)
SCAN_BLOCKS = [(128000, 128999)]
RESERVED = (128600, 128999)                       # validation + pipeline: never a rollout seed
PIPELINE_SEEDS = list(range(128990, 129000))      # step 0 / checks only (never counted)
SMOKE_STEPS = 12_288
CAP30, CAP20 = 30_000, 20_000
VAL111 = {'s5e': (5, EASY, list(range(128800, 128808)), CAP30),
          's6e': (6, EASY, list(range(128850, 128858)), CAP30),
          's3e': (3, EASY, list(range(128900, 128908)), CAP20),
          's1e': (1, EASY, list(range(128950, 128954)), CAP20)}
DEV_SEEDS = list(range(42152, 42168))
DEV111 = {'s5e': (5, EASY, DEV_SEEDS, CAP30), 's6e': (6, EASY, DEV_SEEDS, CAP30), 's3e': (3, EASY, DEV_SEEDS, CAP20),
          's1n': (1, NORMAL, DEV_SEEDS, CAP20), 's1e': (1, EASY, DEV_SEEDS, CAP20)}
SEALED = range(43000, 43100)
WHO = ('late', 'ref')
# CP2 dev design (queue order = priority): ARM-L all 5 blocks (criteria), ARM-B-89 on S5 / S6 / S3 (criteria ratios)
CP2_ENTRIES = [('late', b) for b in ('s5e', 's6e', 's3e', 's1n', 's1e')] + [('ref', b) for b in ('s5e', 's6e', 's3e')]
# identity of the evaluation child: M106 ARM-B index-80 of 48600, unforced, on its committed val episode s3e 136800
IDENTITY_VAL = (48600, 's3e', 136800)
# identity of the training child: indices 81 and 82 of ARM-B 48600 from its committed index-80 state (window 73..80
# replayed); index 82's committed rollouts are sampled from the index-81 model, so they verify the index-81 update
IDENTITY_TRAIN = (48600, (81, 82))
# budgets (decisions)
PHASE_DECISIONS = 25_088
EP_WORST = {CAP30: CAP30 + 15, CAP20: CAP20 + 15}
WINDOW_DECISIONS = 8 * PHASE_DECISIONS                                     # 200,704
TRAIN_JOB = (HI - LO + 1) * PHASE_DECISIONS                                # 451,584
VAL_ARM_WORST = sum(len(v[2]) * EP_WORST[v[3]] for v in VAL111.values())   # 720,420 per model
JOB_HARD_STOP = 1_500_000          # window + training 652,288 + 2 x 28 validation episodes (realistic ~0.4M)
CP2_JOB_HARD_STOP = 1_450_000      # 128 dev episodes (realistic ~1.1M); entries in queue order
CP2_TOTAL_HARD_STOP_A = 4_200_000  # Amendment A: CP2 <= 3.6M, hard stop 4.2M (M111 total <= 8M unchanged)
CP2_JOB_HARD_STOP_A = CP2_TOTAL_HARD_STOP_A // 3                           # 1,400,000 per lineage job
CHECKS_HARD_STOP = 650_000
BUDGET, TOTAL_HARD_STOP = 8_000_000, 9_600_000
JOB_WALL_S = 4.75 * 3600         # chain launch cutoff (job timeout 330 min incl. setup)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
CP1_JOB = 'm111-cp1-20261212'
CP2_JOB = 'm111-cp2-20261212'

# criteria (brief 2026-12-11-f, verbatim)
CP1_RATIO, CP1_S3_MIN, CP1_EASY_MIN = Fraction(125, 100), Fraction(95, 100), 11
UN_RATIO, UN_S3, UN_EASY = Fraction(135, 100), Fraction(98, 100), 12
CP2_RATIO, CP2_S3_MIN, CP2_NORMAL_MIN, CP2_EASY_MIN = Fraction(130, 100), Fraction(95, 100), 42, 46
FALSIFY_RATIO = Fraction(110, 100)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def cand(p, who='late'):
    return f'm111_{who}_of_{p}'


# ------------------------------------------------------------------ pure rules (tested)
def stage111(j, base_stage_of):
    """Phase stage of index j: the recipe's schedule (base_stage_of) up to index 89, then SCHEDULE[j mod 6]."""
    return base_stage_of(j) if j <= START else SCHEDULE[j % 6]


def value_cap(rep, cap):
    """Value at the cap: cap if cleared, else alive frames."""
    return cap if rep.get('cleared') else int(rep['alive_frames'])


def mean(xs):
    xs = list(xs)
    return Fraction(sum(xs), len(xs))


def cp1_rule(v):
    """v = {who: {p: {'s56_values': [16 value30 (8 S5 + 8 S6)], 's3_values': [8 value20], 'e_clears': int}}}
    (val, learned-only; who = 'late' = ARM-L-98, 'ref' = ARM-B-89). PASS iff ARM-L S5+S6 30k mean (48 episodes) >=
    1.25 x ARM-B-89's AND S3 Easy 20k mean (24) >= 0.95 x ARM-B-89's AND ARM-L S1 Easy >= 11/12. Unambiguous
    (self-continue) iff >= 1.35 x, S3 >= 0.98 x and S1 Easy 12/12; otherwise a pass stops for the supervisor.
    FALSIFIED iff the S5+S6 ratio < 1.10; a non-pass otherwise is INDETERMINATE (stop for the supervisor)."""
    a = mean(x for p in PARENTS for x in v['late'][p]['s56_values'])
    c = mean(x for p in PARENTS for x in v['ref'][p]['s56_values'])
    a3 = mean(x for p in PARENTS for x in v['late'][p]['s3_values'])
    c3 = mean(x for p in PARENTS for x in v['ref'][p]['s3_values'])
    ec = sum(int(v['late'][p]['e_clears']) for p in PARENTS)
    r, r3 = a / c, a3 / c3
    cond = {'s56_ratio': r >= CP1_RATIO, 's3_ratio': r3 >= CP1_S3_MIN, 'easy': ec >= CP1_EASY_MIN}
    un = {'s56_ratio': r >= UN_RATIO, 's3_ratio': r3 >= UN_S3, 'easy': ec >= UN_EASY}
    ok = all(cond.values())
    unamb = bool(ok and all(un.values()))
    verdict = ('PASS_UNAMBIGUOUS' if unamb else 'PASS_STOP') if ok else ('FALSIFIED' if r < FALSIFY_RATIO
                                                                           else 'INDETERMINATE')
    return {'conditions': cond, 'unambiguous_by_condition': un, 'pass': ok, 'unambiguous_pass': unamb,
            'verdict': verdict, 's56_mean_30k': {'late': a, 'ref': c}, 's56_ratio': r,
            's3_mean_20k': {'late': a3, 'ref': c3}, 's3_ratio': r3, 'easy_clears': ec}


def cp2_rule(v):
    """v = {'late': {p: {'s56_values': [32], 's3_values': [16], 'n_clears': int, 'e_clears': int}},
            'ref': {p: {'s56_values': [32], 's3_values': [16]}}}   (dev 42152-42167, learned-only)
    SUPPORTED iff ARM-L-107 S5+S6 30k mean >= 1.30 x ARM-B-89 AND S3 Easy 20k >= 0.95 x ARM-B-89 AND S1 Normal
    >= 42/48 AND S1 Easy >= 46/48. FALSIFIED iff the S5+S6 ratio < 1.10. Else INDETERMINATE. Bombs allowed."""
    a = mean(x for p in PARENTS for x in v['late'][p]['s56_values'])
    c = mean(x for p in PARENTS for x in v['ref'][p]['s56_values'])
    a3 = mean(x for p in PARENTS for x in v['late'][p]['s3_values'])
    c3 = mean(x for p in PARENTS for x in v['ref'][p]['s3_values'])
    nc = sum(int(v['late'][p]['n_clears']) for p in PARENTS)
    ec = sum(int(v['late'][p]['e_clears']) for p in PARENTS)
    r, r3 = a / c, a3 / c3
    cond = {'s56_ratio': r >= CP2_RATIO, 's3_ratio': r3 >= CP2_S3_MIN, 'normal': nc >= CP2_NORMAL_MIN,
            'easy': ec >= CP2_EASY_MIN}
    verdict = 'SUPPORTED' if all(cond.values()) else 'FALSIFIED' if r < FALSIFY_RATIO else 'INDETERMINATE'
    return {'conditions': cond, 'verdict': verdict, 's56_mean_30k': {'late': a, 'ref': c}, 's56_ratio': r,
            's3_mean_20k': {'late': a3, 'ref': c3}, 's3_ratio': r3, 'normal_clears': nc, 'easy_clears': ec}


def restore_inputs(n_rows, bomb_steps):
    """Executed skill input per row of a committed ARM-B phase: SKILL_BOMB (1) on the Bomb env's steps, else 0."""
    bs = set(int(s) for s in bomb_steps)
    if any(not 0 <= s < n_rows for s in bs):
        raise ValueError('Bomb step outside the phase')
    return [1 if g in bs else 0 for g in range(n_rows)]


def smoke_label_check(labels, bomb_rec):
    """Labels = 1 exactly on the confirmed rule Bombs (bombs_used_delta > 0) and never on a dead-state request."""
    lab1 = [g for g, x in enumerate(labels) if int(x) == 1]
    conf = [int(b['step']) for b in bomb_rec.get('bombs', []) if int(b.get('bombs_used_delta', 0)) > 0]
    dead = [int(b['step']) for b in bomb_rec.get('bombs', []) if not (b.get('alive') or [True])[0]]
    return {'label1': len(lab1), 'confirmed': len(conf), 'labels_equal_confirmed': lab1 == conf,
            'dead_state_requests': len(dead), 'dead_state_labelled': sum(1 for g in dead if g in set(lab1)),
            'ok': bool(lab1 == conf and not any(g in set(lab1) for g in dead))}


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
    """Gate for every dev episode (pure; tested): the M111 CP1 measurement event id if it records an unambiguous pass
    (preregistered self-continue rule), or -- Amendment A, supervisor Cycle 72 -- an M111 CP1 measurement event (any
    status) followed in the ledger by an experiment_plan event marked 'M111 Amendment A' that cites it (parent_ids or
    metrics.cites); else None."""
    cp1 = None
    for i, e in enumerate(events):
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK):
            if e.get('status') == 'succeeded' and m.get('cp1_unambiguous') is True:
                return e['event_id']
            if cp1 is None:
                cp1 = (i, e['event_id'])
    if cp1 is None:
        return None
    for e in events[cp1[0] + 1:]:
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(AMEND_A_MARK) and \
                cp1[1] in list(e.get('parent_ids') or []) + list((e.get('metrics') or {}).get('cites', [])):
            return cp1[1]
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


_STATE = {'identity': False}


def bind():
    """M106's bind() (M90 -> M87 rebound, pins checked), then M111's names, lane-B blocks, index range, budget; M90's
    bind / ME rebound so that re-entry comes here. identity: M106's own blocks / schedule, index 81 only (checks)."""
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
        m87.BLOCK87, m87.BLOCK_WIDTH87, m87.LANE_B = dict(BLOCK111), BLOCK_WIDTH111, LANE_B111
        m87.START, m87.LO, m87.HI = START, LO, HI
    m87.ME = list(ME)
    m87.M87_BUDGET = TOTAL_HARD_STOP
    m87.apply87 = apply111
    m90.bind, m90.ME = bind, list(ME)
    return m87


def apply111():
    """M106's apply106 (M87's apply87 = M75 recipe + rebound constants + M106 reserved range), then the M111 schedule /
    caps / difficulty for stages 5 and 6 and the M111 reserved range as forbidden for rollouts."""
    m106 = m106mod()
    m75 = m106.apply106()
    m61, m67 = m75.m61, m75.m67
    if not hasattr(m75, '_m111_base_stage_of'):
        m75._m111_base_stage_of = m75.stage_of
    base = m75._m111_base_stage_of
    if not _STATE['identity']:
        m75.stage_of = lambda j: stage111(j, base)
        m61.STAGE_OF_PHASE = [m75.stage_of(j) for j in range(len(m61.STAGE_OF_PHASE))]
        for s in NEW_STAGES:
            m61.TRAIN_CAP[s] = NEW_STAGE_TRAIN_CAP
            m67.STAGE_DIFF[s] = EASY
    if RESERVED not in m61.FORBIDDEN_RANGES:
        m61.FORBIDDEN_RANGES = list(m61.FORBIDDEN_RANGES) + [RESERVED]
    m61.seed_audit()
    return m75


# ------------------------------------------------------------------ models (fail-closed gates)
def ref_model(p, index=START):
    """M106 ARM-B committed index-80 / 89 model (m106.committed_model: file == state == M106 runner manifest)."""
    return m106mod().committed_model(p, 'bomb', index)


def job_model(model, index):
    """ARM-L model inside a runner job / local work tree: file == the <tag>_state_phase<index>.json next to it, in an
    m111_late_of_<p> directory."""
    mf = pathlib.Path(model)
    tag = mf.name.split('_model_phase')[0]
    st = json.loads((mf.parent / f'{tag}_state_phase{index}.json').read_text())
    h = sha256(mf)
    if mf.name != f'{tag}_model_phase{index}.pt' or st.get('phase') != index or h != st['model_sha256'] or \
            not mf.parent.name.startswith('m111_late_of_'):
        raise SystemExit(f'M111 late index-{index} gate failed (job-local model)')
    return mf, h


def committed_late(p, index, results=None):
    """ARM-L index-98 / 107 model from the committed CP1 runner outputs: file == state == manifest."""
    tag = 'cp1' if index == CP1_INDEX else 'cp2'
    d = pathlib.Path(results or HERE / 'fanout' / 'results' / CP1_JOB) / f'cp1-{p}'
    mf = d / cand(p) / f'{tag}_model_phase{index}.pt'
    st = json.loads((d / cand(p) / f'{tag}_state_phase{index}.json').read_text())
    man = {rel: h for h, _, rel in (l.partition('  ') for l in (d / 'SHA256SUMS').read_text().splitlines())}
    h = sha256(mf)
    if st.get('phase') != index or h != st['model_sha256'] or man.get(f'{cand(p)}/{tag}_model_phase{index}.pt') != h:
        raise SystemExit(f'M111 late index-{index} sha256 gate failed for {p}')
    return mf, h


def m106_src(p):
    return M106_RESULTS / f'cp1-{p}' / f'm106_bomb_of_{p}'


# ------------------------------------------------------------------ restore child: replay one committed ARM-B phase
def cmd_restore(argv):
    """Replay committed M106 ARM-B phase i (72..89) of lineage p in the training env stack (TSKILL3 v1 features + wall
    mask at every pre-step state; executed input (move, Bomb on the committed Bomb-env steps)); per-step digest ==
    committed (fail closed); labels Y = committed v31 (== the steps log); skill S / K = committed labels.npz (S == the
    steps log skill). Same checks as m75.cmd_restore otherwise; outputs X / M / Y / S / K + summary."""
    import numpy as np
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'parent', 'phase', 'out'):
        ap.add_argument(f'--{k}', required=True)
    a = ap.parse_args(argv[1:])
    m106 = m106mod()
    m87 = bind()
    m75 = m87.apply87()
    m61, m67 = m75.m61, m75.m67
    m61._install()
    m61._single_thread()
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig, REWARD_PRESETS
    from native_rl.ppo_v2 import movement_action_mask
    p, i = int(a.parent), int(a.phase)
    if p not in PARENTS or not M106_LO <= i <= START:
        sys.exit('restore: M106 ARM-B indices 72-89 of the three lineages only')
    stage = 3 if i % 2 == 0 else 1                     # M106's schedule (the recipe's m75.stage_of)
    d = m67.stage_difficulty(stage)
    src = m106_src(p)
    blo = m106.BLOCK106[p]
    log = m75.read_gz(src / 'steps' / f'phase{i}.steps.jsonl.gz')
    lab = np.load(src / 'labels' / f'phase{i}.npz')['v31'].astype(np.int64)
    sk = np.load(src / 'skill' / f'phase{i}.labels.npz')
    S, K = sk['skill'].astype(np.int8), sk['mask'].astype(bool)
    brec = json.loads((src / 'bomb' / f'phase{i}.json').read_text())
    n = len(log)
    if n != m61.PHASE or len(lab) != n or len(S) != n or len(K) != n:
        sys.exit(f'unexpected phase length {n} / {len(lab)} / {len(S)}')
    if lab.tolist() != [r['v31'] for r in log]:
        sys.exit('labels npz differ from the steps log')
    if S.tolist() != [int(r['skill']) for r in log]:
        sys.exit('skill labels differ from the steps log')
    if any(r['stage'] != stage for r in log):
        sys.exit('stage mismatch in the steps log')
    if any(not blo <= r['ep'] <= blo + m106.BLOCK_WIDTH106 - 1 for r in log):
        sys.exit('episode seed outside the source block')
    inputs = restore_inputs(n, brec.get('bomb_steps', []))
    if any(int(s) and not x for s, x in zip(S, inputs)):
        sys.exit('a stored Bomb label without a Bomb-env step')
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=stage, difficulty=d,
                    practice=False, max_frames=m61.TRAIN_CAP[stage], **REWARD_PRESETS['v2.1'])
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
            'states': n, 'episodes': len({r['ep'] for r in log}), 'digest_mismatches': 0,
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
    """Work dir of one chain at index `at` (89: M111; 80: the identity check): model + Adam = M106 ARM-B's committed
    index-`at` model (gated), state (episode counter 0 in the M111 block; the identity check keeps M106's committed
    counter); Y of indices 0..at (lengths outside the window; M75 / M87 / M106 ARM-B committed labels); S / K of 72..at
    (M106 committed skill labels); X / M / Y (/ S / K) of the window indices by digest-checked replay into a shared dir
    (hard-linked)."""
    import numpy as np
    import m90_scale_distill as m90
    m87 = bind()
    m75 = m87.m75mod()
    work0 = pathlib.Path(a.work_dir)
    mf, h = ref_model(p, at)
    st = json.loads((m106_src(p) / f'{"cp2" if at == START else "cp1"}_state_phase{at}.json').read_text())

    def labels_file(i):
        if i < 48:
            return m75.phase_labels_file(p, i)
        if i < M106_LO:
            return m90.m87_src(p) / 'labels' / f'phase{i}.npz'
        return m106_src(p) / 'labels' / f'phase{i}.npz'
    sizes = [len(np.load(labels_file(i))['v31']) for i in range(at + 1)]
    win = m75.window_indices(sizes)
    if win != list(range(at - 7, at + 1)) or not m75.m54_droppable(sizes):
        sys.exit(f'unexpected FIFO window {win}')
    shared = work0 / f'window_{p}'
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
                'summaries': {k: {x: s[x] for x in ('states', 'episodes', 'digest_mismatches', 'steps_log_sha256',
                                                     'labels_npz_sha256', 'skill_npz_sha256', 'features_sha256',
                                                     'masks_sha256', 'labels_sha256', 'bomb_steps', 'skill_label1')}
                              for k, s in sums.items()}}
    if not rec[key]['ok']:
        return None
    w = work0 / (name or cand(p))
    w.mkdir(parents=True, exist_ok=True)
    if not (w / f'model_phase{at}.pt').exists():
        shutil.copyfile(mf, w / f'model_phase{at}.pt')
    nxt = st.get('next_episode_index') if at != START else 0
    (w / f'state_phase{at}.json').write_text(json.dumps(
        {'model_sha256': h, 'next_episode_index': nxt, 'phase': at, 'source': str(pathlib.Path(mf).relative_to(ROOT)),
         'm106_next_episode_index': st.get('next_episode_index'),
         'note': ('M111: episode counter restarts at 0 in the new rollout block' if at == START else
                  'identity check: M106 committed episode counter')}, indent=1) + '\n')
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
                z = np.load(m106_src(p) / 'skill' / f'phase{i}.labels.npz')
                np.save(w / f'phase{i}.S.npy', z['skill'].astype(np.int8))
                np.save(w / f'phase{i}.K.npy', z['mask'].astype(bool))
    rec['parent' if at == START else f'parent_at_{at}'] = {'model': str(pathlib.Path(mf).relative_to(ROOT)),
                                                            'sha256': h, 'm106_state': st}
    return w


# ------------------------------------------------------------------ phase child (training): M106 ARM-B stack
def cmd_phase(argv):
    argv = list(argv)
    if '--arm' in argv:
        k = argv.index('--arm')
        if argv[k + 1] != 'late':
            sys.exit('M111 has one training stack: M106 ARM-B (--arm late)')
        del argv[k:k + 2]
    if '--identity' in argv:
        argv.remove('--identity')
        _STATE['identity'] = True
    if '--smoke-stage' in argv:
        m109mod().widen_smoke_choices()
    m106 = m106mod()
    m87 = bind()
    j = int(argv[argv.index('--phase') + 1])
    p = int(argv[argv.index('--parent') + 1])
    if _STATE['identity'] or '--smoke-stage' in argv:
        m87.prereg_id = lambda: 'checks'                 # step 0 only: identity / smoke phases (never counted)
    elif prereg_id() is None:
        sys.exit('M111 training phases need the M111 preregistration in the ledger')
    if '--smoke-stage' not in argv and not _STATE['identity'] and not LO <= j <= HI:
        sys.exit('M111 trains indices 90-107 only')
    if _STATE['identity'] and (p != IDENTITY_TRAIN[0] or j not in IDENTITY_TRAIN[1]):
        sys.exit('identity: indices 81-82 of lineage 48600 only')
    m106.install106('bomb', p, j, argv[argv.index('--work-dir') + 1], argv[argv.index('--cdir') + 1])
    return m87.cmd_phase(argv + ['--arm', 'ctrl'])      # M87's own S30 shield is NOT installed ('ctrl' path)


# ------------------------------------------------------------------ val / dev child (learned-only, skill unforced)
def cmd_val_episode(argv):
    """One learned-only episode = m87.cmd_dev_episode with the skill head unforced, M106's read-only val observer and
    M109's stage observer underneath, cap per block; gates: val (CP1; ARM-L job-local index-98 / ARM-B-89 committed;
    after the preregistration), dev (CP2; committed ARM-L-107 / ARM-B-89; after an unambiguous CP1 event), identity
    (checks: ARM-B 48600 index 80 on M106's committed val episode s3e 136800), pipeline (ARM-B-89 on 128990-128999)."""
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
            sys.exit('M111 validation episodes need the M111 preregistration in the ledger')
        if blk not in VAL111 or seed not in VAL111[blk][2]:
            sys.exit('M111 validation: val seeds only')
        stage, d, _, cap = VAL111[blk]
        mf, h = job_model(a.model, CP1_INDEX) if who == 'late' else ref_model(p)
    elif a.set == 'dev':
        if prereg_id() is None or cp2_gate_id() is None:
            sys.exit('M111 dev episodes need the preregistration and an unambiguous CP1 pass or Amendment A in the ledger')
        if blk not in DEV111 or seed not in DEV_SEEDS or (who, blk) not in CP2_ENTRIES:
            sys.exit('M111 dev: the preregistered (model, block) entries on 42152-42167 only')
        stage, d, _, cap = DEV111[blk]
        mf, h = committed_late(p, HI) if who == 'late' else ref_model(p)
    elif a.set == 'identity':
        if (p, who, blk, seed) != (IDENTITY_VAL[0], 'ref', IDENTITY_VAL[1], IDENTITY_VAL[2]):
            sys.exit('identity: ARM-B 48600 index 80 on M106 committed val episode s3e 136800 only')
        stage, d, cap = 3, EASY, CAP20
        mf, h = ref_model(p, 80)
    else:
        if seed not in PIPELINE_SEEDS or blk not in VAL111 or who != 'ref':
            sys.exit('pipeline: ARM-B-89 on seeds 128990-128999 only')
        stage, d, _, cap = VAL111[blk]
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
    """[(fn, args)] of one model's 28 CP1 validation episodes (each reserves its worst case once it holds a slot)."""
    jobs = []
    index = CP1_INDEX if who == 'late' else START
    for blk, (stage, d, seeds, cap) in VAL111.items():
        for s in seeds:
            prefix = ep_prefix(out, p, who, blk, s, 'val', index, VAL111)
            if _ep_done(prefix):
                continue
            prefix.parent.mkdir(parents=True, exist_ok=True)
            w = EP_WORST[cap]
            jobs.append((R.job, (bud, f'val_{who}_{p}_{blk}_{s}', w, episode_cmd(a, model, sha, p, who, blk, s, prefix,
                                                                                 'val'),
                                 str(prefix) + '.stderr.txt', prio, None,
                                 (lambda pr, w_: (lambda rc: _ep_used(pr, rc, w_)))(prefix, w))))
    return jobs


# ------------------------------------------------------------------ runner: window + chain 90..107 + CP1 val
def cmd_runner_cp1(a):
    if prereg_id() is None:
        sys.exit('M111 training needs the M111 preregistration in the ledger')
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
           'schedule': {str(j): m61.phase_stage(j) for j in range(LO, HI + 1)},
           'pins': {'m106': M106_SHA256, 'm109': M109_SHA256}}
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
    rmf, rh = ref_model(p)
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
                        str(w / 'rebuild'), '--arm', 'late']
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
                R, bud, a, p, 'late', cdir / f'cp1_model_phase{j}.pt', st['model_sha256'], out, 1),))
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
    """Dev episodes in queue order on nproc slots; an episode that cannot reserve its worst case while nothing else
    runs is cut (recorded)."""
    if prereg_id() is None or cp2_gate_id() is None:
        sys.exit('M111 CP2 needs the preregistration and an unambiguous CP1 pass or Amendment A in the ledger')
    hard = int(a.hard_stop)
    if hard > CP2_JOB_HARD_STOP_A:
        sys.exit('per-job hard stop above the preregistered CP2 line')
    m75 = bind().m75mod()
    p, out, t0 = int(a.parent), pathlib.Path(a.out_dir), time.time()
    models = {'late': committed_late(p, HI), 'ref': ref_model(p)}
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
            index = HI if who == 'late' else START
            prefix = ep_prefix(out, p, who, blk, sd, 'dev', index, DEV111)
            if _ep_done(prefix):
                continue
            w = EP_WORST[DEV111[blk][3]]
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
    return 0 if not cut and not failed else 1


# ------------------------------------------------------------------ worker side: seed scan, checks
def seed_scan():
    """Collision scan for 128000-128999 before the preregistration: M75's evidence scanner (seed-keyed integers in
    every .json / .jsonl) over research/rsi/evidence and research/rsi/fanout/results, and a raw text search of every
    6-digit number in the ledger lines (M111's own events excluded)."""
    m75 = bind().m75mod()
    m75.SCAN_SKIP = ('m111_',)
    ev = m75.evidence_scan(SCAN_BLOCKS)
    fr = m75.evidence_scan(SCAN_BLOCKS, root=HERE / 'fanout' / 'results')
    txt = [[json.loads(line).get('event_id'), int(x)] for line in LEDGER.read_text().splitlines()
           if not str(json.loads(line).get('intervention', '')).startswith(TASK_ID)
           for x in re.findall(r'(?<![\d.])\d{6}(?![\d.])', line) if SCAN_BLOCKS[0][0] <= int(x) <= SCAN_BLOCKS[0][1]]
    ok = ev['played_overlaps'] == 0 and fr['played_overlaps'] == 0 and ev['ledger_seed_key_hits'] == 0
    return {'blocks': SCAN_BLOCKS,
            'rollout_blocks': {str(p): [BLOCK111[p], BLOCK111[p] + BLOCK_WIDTH111 - 1] for p in PARENTS},
            'reserved': list(RESERVED), 'val': {k: [v[2][0], v[2][-1]] for k, v in VAL111.items()},
            'pipeline': [PIPELINE_SEEDS[0], PIPELINE_SEEDS[-1]], 'evidence': ev, 'fanout_results': fr,
            'ledger_text_hits': txt, 'ledger_text_hits_note': 'reservation text only is acceptable (listed)',
            'pass': bool(ok)}


def _phase_cmd(a, p, j, w, cdir, extra=()):
    return ME + ['phase', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(p),
                 '--phase', str(j), '--work-dir', str(w), '--cdir', str(cdir), '--buffer-dir', str(w / 'rebuild'),
                 '--arm', 'late'] + list(extra)


def identity_phase(a, R, bud, out, p, j, w, cdir):
    """Run identity phase j (M106 schedule / blocks, --identity) and compare with M106 ARM-B's committed phase j."""
    import numpy as np
    r = {}
    if not (w / f'state_phase{j}.json').exists():
        r['rc'] = R.job(bud, f'identity_train_{j}', PHASE_DECISIONS, _phase_cmd(a, p, j, w, cdir, ['--identity']),
                        str(out / f'identity_train_{j}.log'), 0)[0]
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
             model_sha256=sha256(w / f'model_phase{j}.pt'),
             game_seeds=sorted({x['ep'] for x in mine}))
    return r


def cmd_checks(a):
    """Step 0 + checks before the preregistration (local, fail closed): pins, gates, seed scan, seed audit; window
    restore of lineage 48600 at index 89 (82..89) and at index 80 (73..80), digest-checked; identity of the training
    child (indices 81 and 82 of ARM-B 48600 from its committed index-80 state with M106's schedule / blocks == M106's
    committed phases 81 / 82: steps / labels / skill rows / Bomb record / skill summary; index 82's rollouts are sampled
    from the index-81 model, so they verify the index-81 update); one SMOKE_STEPS smoke phase per new stage (5, 6) at index 90 from the index-89 window
    (rule-Bomb labels: 1 exactly on confirmed rule Bombs, never on a dead-state request); identity of the evaluation
    child (ARM-B 48600 index 80, unforced, s3e 136800 == M106's committed val episode); learned-only pipeline episodes
    of ARM-B-89 on Stage 5 / 6 (30k cap)."""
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
                                                  'm90_scale_distill.py', 'm87_shield_distill.py', 'm75_scale_ppo.py',
                                                  'tti_shield_bomb.py', 'tti_shield_ext.py', 'm98_shield_bomb.py',
                                                  'm61_stage3_ppo.py', 'm67_v4_demo_ppo.py')},
           'seed_audit': m61.seed_audit(), 'blocks': {str(q): list(m61.block_of(q)) for q in PARENTS},
           'schedule': {str(j): m61.phase_stage(j) for j in range(80, HI + 1)},
           'train_cap': {str(k): v for k, v in m61.TRAIN_CAP.items()},
           'stage_difficulty': {str(k): v for k, v in m67.STAGE_DIFF.items()},
           'torch_seed_offset': m67.TORCH_SEED_OFFSET, 'ref_gates': gates,
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'seed_scan': seed_scan()}
    work0 = pathlib.Path(a.work_dir)
    ws = {}
    for name in ('smoke5', 'smoke6'):
        ws[name] = prepare(a, R, bud, p, rec, START, f'm111_{name}_of_{p}')
        if ws[name] is None:
            _wj(out / 'checks.json', rec)
            sys.exit('window restore failed')
    ws['ident'] = prepare(a, R, bud, p, rec, 80, f'm111_ident_of_{p}')
    if ws['ident'] is None:
        _wj(out / 'checks.json', rec)
        sys.exit('window restore (index 80) failed')
    # identity of the training child (indices 81, 82 from the committed index-80 state, M106 schedule + blocks)
    ident = {}
    cdir = out / 'identity_train' / f'm111_ident_of_{p}'
    w = ws['ident']
    for j in IDENTITY_TRAIN[1]:
        ident[j] = identity_phase(a, R, bud, out, p, j, w, cdir)
    rec['identity_train'] = ident
    ok_ident = all(ident[j].get(k) for j in IDENTITY_TRAIN[1] for k in (
        'steps_identical', 'labels_identical', 'skill_rows_identical', 'bomb_record_identical',
        'skill_summary_identical'))
    rec['identity_train_note'] = ('checkpoint files embed the EnvConfig library / resource paths, so their sha256 '
                                  'differs between machines; the index-81 update is verified by index 82, whose '
                                  'committed rollouts are sampled from the index-81 model')
    # smoke phases: stage 5 and 6 at index 90 from the index-89 window, SMOKE_STEPS decisions each
    smoke = {}
    for stage in NEW_STAGES:
        w = ws[f'smoke{stage}']
        cdir = out / 'smoke' / f'm111_smoke{stage}_of_{p}'
        if not (w / f'state_phase{LO}.json').exists():
            cmd = _phase_cmd(a, p, LO, w, cdir, ['--smoke-stage', str(stage), '--smoke-steps', str(SMOKE_STEPS),
                                                 '--smoke-warmup', '0'])
            smoke[f's{stage}_rc'] = R.job(bud, f'smoke_s{stage}', SMOKE_STEPS, cmd, str(out / f'smoke_s{stage}.log'),
                                          0)[0]
        f = cdir / 'steps' / f'phase{LO}.steps.jsonl.gz'
        if f.exists() and (cdir / 'skill' / f'phase{LO}.json').exists():
            steps = read_gz(f)
            dif = json.loads((cdir / 'difficulty' / f'phase{LO}.json').read_text())
            sk = json.loads((cdir / 'skill' / f'phase{LO}.json').read_text())
            brec = json.loads((cdir / 'bomb' / f'phase{LO}.json').read_text())
            labs = np.load(cdir / 'skill' / f'phase{LO}.labels.npz')['skill']
            lc = smoke_label_check(labs, brec)
            smoke[f's{stage}'] = {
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
            smoke[f's{stage}']['pass'] = bool(
                len(steps) == SMOKE_STEPS and smoke[f's{stage}']['stage_rows'] == [stage] and
                dif.get('stage_ids') == [stage] and dif.get('reported') == [EASY] and
                dif.get('pre_step_states_checked') == SMOKE_STEPS and dif.get('resets', 0) >= 1 and sk.get('ok') and
                sk.get('force_skill_none') is False and lc['ok'] and
                all(m61.SMOKE_BLOCK[0] <= e <= m61.SMOKE_BLOCK[1] for e in smoke[f's{stage}']['episodes']))
    rec['smoke'] = smoke
    # evaluation child: identity + pipeline episodes
    eps = {}
    todo = [('identity', 'ref', IDENTITY_VAL[1], IDENTITY_VAL[2], ref_model(p, 80))]
    pm = ref_model(p)
    todo += [('pipeline', 'ref', 's5e', PIPELINE_SEEDS[0], pm), ('pipeline', 'ref', 's6e', PIPELINE_SEEDS[1], pm)]
    for what, who, blk, seed, (mf, h) in todo:
        prefix = out / what / f'{who}_{blk}_{seed}'
        prefix.parent.mkdir(parents=True, exist_ok=True)
        cap = CAP20 if what == 'identity' else VAL111[blk][3]
        if not _ep_done(prefix):
            R.job(bud, f'{what}_{who}_{blk}_{seed}', EP_WORST[cap],
                  episode_cmd(a, mf, h, p, who, blk, seed, prefix, what), str(prefix) + '.stderr.txt', 0, None,
                  (lambda pr, w_: (lambda rc: _ep_used(pr, rc, w_)))(prefix, EP_WORST[cap]))
        if _ep_done(prefix):
            eps[f'{what}_{who}_{blk}_{seed}'] = dict(_episode(prefix, cap), stage_obs=json.loads(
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
                       all(not str(v).startswith('FAILED') for v in gates.values()) and
                       ok_ident and
                       all(smoke.get(f's{s}', {}).get('pass') for s in NEW_STAGES) and ie.get('actions_identical') and
                       ie.get('report_identical') and ie.get('tti_rows_identical') and len(pe) == 2 and
                       all(v.get('difficulty') == [EASY] and v.get('stage_ids') == [int(k.split('_s')[1][0])]
                           for k, v in pe.items()))
    _wj(out / 'checks.json', rec)
    print(json.dumps({'pass': rec['pass'], 'identity_train': {j: {k: v for k, v in x.items() if k != 'game_seeds'}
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
            'cap': cap, 'difficulty': diff, 'stage_ids': stg['stage_ids'],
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
    """Report: per index the stage, S30F rows (overrides, fallbacks, override rate), rule Bombs, the phase record and
    the rule-Bomb label check (labels = 1 exactly on confirmed rule Bombs, never on a dead-state request)."""
    import numpy as np
    out = {}
    for j in range(LO, HI + 1):
        f = d / cand(p) / 'skill' / f'phase{j}.json'
        if f.exists():
            s = json.loads(f.read_text())
            out[j] = {k: s.get(k) for k in ('ok', 'stage', 'difficulty', 'max_frames', 'decisions', 'overrides',
                                            'fallbacks', 'override_rate_alive', 'alive_decisions', 'requests',
                                            'confirmed', 'rule_bomb_labels', 'requests_bomb_masked', 'skill_buffer_pos',
                                            'force_skill_none')}
            lf, bf = d / cand(p) / 'skill' / f'phase{j}.labels.npz', d / cand(p) / 'bomb' / f'phase{j}.json'
            if lf.exists() and bf.exists():
                out[j]['label_check'] = smoke_label_check(np.load(lf)['skill'], json.loads(bf.read_text()))
    return out


def _arm_values(per, who, blocks56=('s5e', 's6e'), s3='s3e'):
    return {p: {'s56_values': [e['value'] for b in blocks56 for _, e in sorted(per[p][who][b].items())],
                's3_values': [e['value'] for _, e in sorted(per[p][who][s3].items())]} for p in per}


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
        per[p] = {'late': _blocks(d, p, 'late', 'val', CP1_INDEX, VAL111),
                  'ref': _blocks(d, p, 'ref', 'val', START, VAL111),
                  'runner': json.loads((d / 'train' / f'runner_{p}.json').read_text()),
                  'mechanism': phase_mechanism(d, p)}
    complete = all(len(per[p][w][b]) == len(VAL111[b][2]) for p in PARENTS for w in WHO for b in VAL111)
    out = {'per_lineage': per, 'complete': complete}
    out['integrity'] = {
        'difficulty_ok': all(e['difficulty'] == [VAL111[b][1]] for p in PARENTS for w in WHO for b in VAL111
                             for e in per[p][w][b].values()),
        'stage_ok': all(e['stage_ids'] == [VAL111[b][0]] for p in PARENTS for w in WHO for b in VAL111
                        for e in per[p][w][b].values()),
        'training_rows_ok': all(v.get('ok') for p in PARENTS for v in per[p]['mechanism'].values()),
        'rule_bomb_labels_ok': all(v.get('label_check', {}).get('ok') for p in PARENTS
                                   for v in per[p]['mechanism'].values()),
        'schedule_ok': all(per[p]['mechanism'].get(j, {}).get('stage') == SCHEDULE[j % 6]
                           for p in PARENTS for j in range(LO, CP1_INDEX + 1)),
        'window_ok': all(per[p]['runner'].get('window', {}).get('ok') for p in PARENTS)}
    out['decisions'] = sum(per[p]['runner']['decisions'] for p in PARENTS)
    if not complete:
        out['verdict'] = 'INCOMPLETE'
        return out
    v = {w: {p: dict(_arm_values({p: per[p]}, w)[p], e_clears=sum(e['cleared'] for e in per[p][w]['s1e'].values()))
             for p in PARENTS} for w in WHO}
    out['rule'] = cp1_rule(v)
    out['verdict'] = out['rule']['verdict']
    out['report'] = {w: {b: _summary(e for p in PARENTS for e in per[p][w][b].values()) for b in VAL111} for w in WHO}
    return out


def cp2_compute(results):
    results = pathlib.Path(results)
    per = {}
    for p in PARENTS:
        d = results / f'cp2-{p}'
        per[p] = {'late': _blocks(d, p, 'late', 'dev', HI, DEV111, [b for w, b in CP2_ENTRIES if w == 'late']),
                  'ref': _blocks(d, p, 'ref', 'dev', START, DEV111, [b for w, b in CP2_ENTRIES if w == 'ref']),
                  'runner': json.loads((d / 'cp2' / f'runner_{p}.json').read_text())}
    complete = all(len(per[p][w][b]) == 16 for p in PARENTS for w, b in CP2_ENTRIES)
    out = {'per_lineage': per, 'complete': complete}
    out['integrity'] = {
        'difficulty_ok': all(e['difficulty'] == [DEV111[b][1]] for p in PARENTS for w in WHO for b in per[p][w]
                             for e in per[p][w][b].values()),
        'stage_ok': all(e['stage_ids'] == [DEV111[b][0]] for p in PARENTS for w in WHO for b in per[p][w]
                        for e in per[p][w][b].values())}
    out['decisions'] = sum(per[p]['runner']['decisions'] for p in PARENTS)
    if not complete:
        out['verdict'] = 'INCOMPLETE'
        return out
    v = {w: {p: _arm_values({p: per[p]}, w)[p] for p in PARENTS} for w in WHO}
    for p in PARENTS:
        v['late'][p].update(n_clears=sum(e['cleared'] for e in per[p]['late']['s1n'].values()),
                            e_clears=sum(e['cleared'] for e in per[p]['late']['s1e'].values()))
    out['rule'] = cp2_rule(v)
    out['verdict'] = out['rule']['verdict']
    out['report'] = {w: {b: _summary(e for p in PARENTS for e in per[p][w].get(b, {}).values())
                         for b in DEV111} for w in WHO}
    return out


def dataset_card(results):
    results = pathlib.Path(results)
    files = sorted(str(f.relative_to(HERE)) for f in results.rglob('labels/phase*.npz'))
    return {'name': 'M111 late-stage exposure v2 training rollouts and labels', 'task': TASK_ID,
            'created_by': 'lane B worker', 'source': 'GitHub-hosted runner jobs ' + CP1_JOB,
            'parents': 'M106 ARM-B index-89 (3 lineages)',
            'seeds': {'rollouts': {str(p): [BLOCK111[p], BLOCK111[p] + BLOCK_WIDTH111 - 1] for p in PARENTS}},
            'schedule': 'indices 90..107, j mod 6: 0 S3 Easy, 1 S5 Easy, 2 S1 Normal, 3 S3 Easy, 4 S6 Easy, 5 S3 Easy',
            'labels': {'movement': 'v3.1 (Stage 3) / v3-m3 (Stages 1, 5, 6), replaced by the S30F action on overrides',
                       'skill': 'M98 rule: 1 on rule-Bomb decisions (request AND Bomb valid under the native mask)'},
            'excluded': 'dev 42152-42167, sealed 43000-43099, val / pipeline 128600-128999',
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
    for name, hs in (('m111-cp1', JOB_HARD_STOP), ('m111-cp2', CP2_JOB_HARD_STOP_A)):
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
    s.add_argument('--work-dir', default='/tmp/m111_checks_work')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    s.add_argument('--label-procs', type=int, default=1)
    sub.add_parser('seed-scan')
    sub.add_parser('cp1-compute')
    sub.add_parser('cp2-compute')
    a = ap.parse_args(argv)
    if a.mode == 'm111-cp1':
        if a.hard_stop > JOB_HARD_STOP:
            sys.exit('per-job hard stop above the CP1 line')
        return cmd_runner_cp1(a)
    if a.mode == 'm111-cp2':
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
        print(json.dumps(r.get('rule'), default=str, indent=1))
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
