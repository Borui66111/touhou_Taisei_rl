#!/usr/bin/env python3
"""M109 (LONG, lane B): Stage 5/6 exposure training.

Brief claude/taisei-rsi-worker-brief-20261211-e.md task M109 (rank 2, lane B; supervisor Cycle 68).
H109: continuing the M87 shield-distillation recipe with Stage 5 and Stage 6 Easy training phases makes the
learned-only policy survive Stages 5-6 markedly longer than the same recipe at the same budget trained on Stages 1/3
only, without losing Stage 1/3.

THIN WRAPPER over research/rsi/m106_learned_bomb.py (sha256 pinned; never edited) and through it the pinned
m90_scale_distill.py / m87 / m75 / m68 / m67 / m61 phase process. The training stack is M106's CONTROL arm byte for byte
(m106.install106('ctrl', ...): every rollout decision through S30F = tti_shield_ext.shield_action_ext(h = 30, fallback
= True) wrapped by tti_shield_bomb.BombGuard(BombState(enabled = False)) in the pinned tti_shield_bomb Bomb env; policy
movement sampled first, shield action executed and stored with its log-probability; aux movement label = the shield's
action on overrides; skill forced NONE). ONE variable differs: the phase stage schedule of indices 72..89
      j mod 4:  0 -> Stage 5 Easy,  1 -> Stage 1 Normal,  2 -> Stage 6 Easy,  3 -> Stage 3 Easy
(indices <= 71, i.e. the restored FIFO window 64..71, keep the recipe schedule: even -> Stage 3 Easy, odd -> Stage 1
Normal). Stage 5 / 6 training episodes use the recipe's Stage 3 cap (10,000) and Easy; their aux movement labels come
from the recipe's non-Stage-3 teacher path (m61.teacher_label: v3-m3) replaced by the S30F action on overrides.
The rebinding is constants only: m75.stage_of, m61.STAGE_OF_PHASE, m61.TRAIN_CAP[5 / 6], m67.STAGE_DIFF[5 / 6], the
rollout blocks (lane B 127000-127599), names, budget.
  * Parent per lineage = M87 ARM index-71 (m90.index71 gate); window 64..71 restored by m90.prepare (digest-checked).
  * ARM-S56 ('s56') = the chain 72..89 above (episode counter restarted at 0 in the lane-B block of the lineage).
  * CONTROL = M106's committed CONTROL checkpoints (fanout/results/m106-cp1-20261211/cp1-<p>/m106_ctrl_of_<p>/
    cp1_model_phase80.pt, cp2_model_phase89.pt; m106.committed_model gate: file == state == runner manifest; read only).
  * Evaluation (both arms): LEARNED-ONLY = M87 CP2's dev child (m87.cmd_dev_episode: m54 episode child =
    torch_ppo.evaluate, deterministic argmax, wall mask on, M56 difficulty observer), skills forced NONE, with M106's
    read-only val observer (S30F reason per decision, report) and a read-only stage observer (State.stage_id at reset and
    every pre-step state == the configured stage, fail closed); cap 30,000 on Stage 5 / 6, 20,000 on Stage 1 / 3.
    value = cap if cleared else alive frames.
Modes: phase / restore / val-episode (children); m109-cp1 / m109-ctrl / m109-cp2 (runner entries); checks /
  seed-scan / anatomy / cp1-compute / cp2-compute (worker side).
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

TASK_ID, EXPERIMENT = 'M109', 'E40stageexposure'
PREREG_MARK = 'M109 preregistration'
CP1_MARK = 'M109 CP1'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm109_stage_exposure_20261211'
M106_SHA256 = '69ec8777c199f5461ef4aaaa313946f5ff9336967c88f39311b796a033b8c7ba'   # m106_learned_bomb.py @ 4b9ab3fc
PARENTS = [48500, 48600, 48700]
START, LO, CP1_INDEX, HI = 71, 72, 80, 89
SCHEDULE = {0: 5, 1: 1, 2: 6, 3: 3}               # j mod 4 -> stage, indices 72..89
NEW_STAGES = (5, 6)
EASY = 1
NEW_STAGE_TRAIN_CAP = 10_000                      # = the recipe's Stage 3 training cap
BLOCK109 = {48500: 127000, 48600: 127200, 48700: 127400}
BLOCK_WIDTH109 = 200
LANE_B109 = (127000, 127999)
SCAN_BLOCKS = [(127000, 127999)]
RESERVED = (127600, 127999)                       # validation + pipeline: never a rollout seed
PIPELINE_SEEDS = list(range(127990, 128000))      # step 0 / checks only (never counted)
SMOKE_BLOCK = (47900, 47999)                      # m61's smoke block (torch_ppo: smoke game_seed_base 47000-47999), as M106
CAP30, CAP20 = 30_000, 20_000
VAL109 = {'s5e': (5, 1, list(range(127800, 127808)), CAP30),
          's6e': (6, 1, list(range(127850, 127858)), CAP30),
          's3e': (3, 1, list(range(127900, 127908)), CAP20),
          's1e': (1, 1, list(range(127950, 127954)), CAP20)}
DEV_SEEDS = list(range(42152, 42168))
DEV109 = {'s5e': (5, 1, DEV_SEEDS, CAP30), 's6e': (6, 1, DEV_SEEDS, CAP30), 's3e': (3, 1, DEV_SEEDS, CAP20),
          's1n': (1, 2, DEV_SEEDS, CAP20), 's1e': (1, 1, DEV_SEEDS, CAP20)}
SEALED = range(43000, 43100)
WHO = ('s56', 'ctrl')
# CP2 dev design, queue order = priority (report entries are cut first)
CP2_PRIMARY = [('s56', b) for b in ('s5e', 's6e', 's3e', 's1n', 's1e')] + [('ctrl', b) for b in ('s5e', 's6e', 's3e')]
CP2_REPORT = [('ctrl', 's1n'), ('ctrl', 's1e')]
# identity of the evaluation child: M106 CONTROL index-80 of 48600, forced, on its committed val episode s3e 136800
IDENTITY_VAL = (48600, 's3e', 136800)
# budgets (decisions)
PHASE_DECISIONS = 25_088
EP_WORST = {CAP30: CAP30 + 15, CAP20: CAP20 + 15}
WINDOW_DECISIONS = 8 * PHASE_DECISIONS                                     # 200,704
TRAIN_JOB = (HI - LO + 1) * PHASE_DECISIONS                                # 451,584
VAL_JOB_WORST = sum(len(v[2]) * EP_WORST[v[3]] for v in VAL109.values())   # 720,420
JOB_HARD_STOP = 1_300_000          # window + training 652,288 + validation (worst 720,420; realistic ~0.2M)
CTRL_JOB_HARD_STOP = 450_000       # CONTROL index-80 validation per lineage (worst 720,420; realistic ~0.2M)
CP2_JOB_HARD_STOP = 1_300_000      # primary first; report entries cut first
CHECKS_HARD_STOP = 400_000
BUDGET, TOTAL_HARD_STOP = 8_000_000, 9_600_000
JOB_WALL_S = 5.0 * 3600
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
CP1_JOB = 'm109-cp1-20261211'
CTRL_JOB = 'm109-ctrl-20261211'
CP2_JOB = 'm109-cp2-20261211'
M106_CP1_JOB = 'm106-cp1-20261211'

# criteria (brief 2026-12-11-e, verbatim)
CP1_RATIO, CP1_S3_MIN, CP1_EASY_MIN = Fraction(130, 100), Fraction(95, 100), 11
UN_RATIO, UN_S3, UN_EASY = Fraction(140, 100), Fraction(98, 100), 12
CP2_RATIO, CP2_S3_MIN, CP2_NORMAL_MIN, CP2_EASY_MIN = Fraction(130, 100), Fraction(95, 100), 40, 46
FALSIFY_RATIO = Fraction(110, 100)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def cand(p, who='s56'):
    return f'm109_{who}_of_{p}'


# ------------------------------------------------------------------ pure rules (tested)
def stage109(j, base_stage_of):
    """Phase stage of index j: the recipe's schedule (base_stage_of) up to index 71, then SCHEDULE[j mod 4]."""
    return base_stage_of(j) if j <= START else SCHEDULE[j % 4]


def value_cap(rep, cap):
    """Value at the cap: cap if cleared, else alive frames."""
    return cap if rep.get('cleared') else int(rep['alive_frames'])


def mean(xs):
    xs = list(xs)
    return Fraction(sum(xs), len(xs))


def cp1_rule(v):
    """v = {who: {p: {'s56_values': [16 value30 (8 S5 + 8 S6)], 's3_values': [8 value20], 'e_clears': int}}}
    (index 80, val, learned-only). PASS iff ARM-S56 S5+S6 30k mean (48 episodes) >= 1.30 x CONTROL's AND S3 Easy 20k
    mean (24) >= 0.95 x CONTROL's AND ARM-S56 S1 Easy >= 11/12. Unambiguous (self-continue) iff >= 1.40 x, S3 >= 0.98 x
    and S1 Easy 12/12. FALSIFIED iff the S5+S6 ratio < 1.10; a FAIL otherwise is INDETERMINATE."""
    a = mean(x for p in PARENTS for x in v['s56'][p]['s56_values'])
    c = mean(x for p in PARENTS for x in v['ctrl'][p]['s56_values'])
    a3 = mean(x for p in PARENTS for x in v['s56'][p]['s3_values'])
    c3 = mean(x for p in PARENTS for x in v['ctrl'][p]['s3_values'])
    ec = sum(int(v['s56'][p]['e_clears']) for p in PARENTS)
    r, r3 = a / c, a3 / c3
    cond = {'s56_ratio': r >= CP1_RATIO, 's3_ratio': r3 >= CP1_S3_MIN, 'easy': ec >= CP1_EASY_MIN}
    un = {'s56_ratio': r >= UN_RATIO, 's3_ratio': r3 >= UN_S3, 'easy': ec >= UN_EASY}
    ok = all(cond.values())
    unamb = bool(ok and all(un.values()))
    verdict = ('PASS_UNAMBIGUOUS' if unamb else 'PASS_STOP') if ok else ('FALSIFIED' if r < FALSIFY_RATIO
                                                                           else 'INDETERMINATE')
    return {'conditions': cond, 'unambiguous_by_condition': un, 'pass': ok, 'unambiguous_pass': unamb,
            'verdict': verdict, 's56_mean_30k': {'s56': a, 'ctrl': c}, 's56_ratio': r,
            's3_mean_20k': {'s56': a3, 'ctrl': c3}, 's3_ratio': r3, 'easy_clears': ec}


def cp2_rule(v):
    """v = {'s56': {p: {'s56_values': [32], 's3_values': [16], 'n_clears': int, 'e_clears': int, 'bombs': int}},
            'ctrl': {p: {'s56_values': [32], 's3_values': [16]}}}   (index 89, dev 42152-42167, learned-only)
    SUPPORTED iff S5+S6 30k mean >= 1.30 x CONTROL-89 AND S3 Easy 20k >= 0.95 x CONTROL-89 AND S1 Normal >= 40/48 AND
    S1 Easy >= 46/48 AND Bombs 0. FALSIFIED iff the S5+S6 ratio < 1.10. Else INDETERMINATE."""
    a = mean(x for p in PARENTS for x in v['s56'][p]['s56_values'])
    c = mean(x for p in PARENTS for x in v['ctrl'][p]['s56_values'])
    a3 = mean(x for p in PARENTS for x in v['s56'][p]['s3_values'])
    c3 = mean(x for p in PARENTS for x in v['ctrl'][p]['s3_values'])
    nc = sum(int(v['s56'][p]['n_clears']) for p in PARENTS)
    ec = sum(int(v['s56'][p]['e_clears']) for p in PARENTS)
    bombs = sum(int(v['s56'][p]['bombs']) for p in PARENTS)
    r, r3 = a / c, a3 / c3
    cond = {'s56_ratio': r >= CP2_RATIO, 's3_ratio': r3 >= CP2_S3_MIN, 'normal': nc >= CP2_NORMAL_MIN,
            'easy': ec >= CP2_EASY_MIN, 'bombs0': bombs == 0}
    verdict = 'SUPPORTED' if all(cond.values()) else 'FALSIFIED' if r < FALSIFY_RATIO else 'INDETERMINATE'
    return {'conditions': cond, 'verdict': verdict, 's56_mean_30k': {'s56': a, 'ctrl': c}, 's56_ratio': r,
            's3_mean_20k': {'s56': a3, 'ctrl': c3}, 's3_ratio': r3, 'normal_clears': nc, 'easy_clears': ec,
            'bombs': bombs}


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
    """Gate for every dev episode: the M109 CP1 measurement event, if it records an unambiguous pass."""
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


_STATE = {'identity106': False}


def bind():
    """M106's bind() (M90 -> M87 rebound, pins checked), then M109's names, lane-B blocks, schedule, budget; M90's bind /
    ME rebound so that m90.prepare re-enters here. identity106: M106's own blocks and the recipe schedule (checks only)."""
    m106 = m106mod()
    import m90_scale_distill as m90
    m87 = m106.bind()
    m87.TASK_ID, m87.EXPERIMENT, m87.PREREG_MARK = TASK_ID, EXPERIMENT, PREREG_MARK
    m87.prereg_id = prereg_id
    m87.OUT_DIR = OUT_DIR
    if _STATE['identity106']:
        m87.BLOCK87, m87.BLOCK_WIDTH87, m87.LANE_B = dict(m106.BLOCK106), m106.BLOCK_WIDTH106, m106.LANE_A106
    else:
        m87.BLOCK87, m87.BLOCK_WIDTH87, m87.LANE_B = dict(BLOCK109), BLOCK_WIDTH109, LANE_B109
    m87.START, m87.LO, m87.HI = START, LO, HI
    m87.ME = list(ME)
    m87.M87_BUDGET = TOTAL_HARD_STOP
    m87.apply87 = apply109
    m90.bind, m90.ME = bind, list(ME)
    return m87


def apply109():
    """M106's apply106 (M87's apply87 = M75 recipe + rebound constants + M106 reserved range), then the M109 schedule /
    caps / difficulty for stages 5 and 6 and the M109 reserved range as forbidden for rollouts."""
    m106 = m106mod()
    m75 = m106.apply106()
    m61, m67 = m75.m61, m75.m67
    if not hasattr(m75, '_m109_base_stage_of'):
        m75._m109_base_stage_of = m75.stage_of
    base = m75._m109_base_stage_of
    if not _STATE['identity106']:
        m75.stage_of = lambda j: stage109(j, base)
        m61.STAGE_OF_PHASE = [m75.stage_of(j) for j in range(len(m61.STAGE_OF_PHASE))]
        for s in NEW_STAGES:
            m61.TRAIN_CAP[s] = NEW_STAGE_TRAIN_CAP
            m67.STAGE_DIFF[s] = EASY
    if RESERVED not in m61.FORBIDDEN_RANGES:
        m61.FORBIDDEN_RANGES = list(m61.FORBIDDEN_RANGES) + [RESERVED]
    m61.seed_audit()
    return m75


# ------------------------------------------------------------------ phase child (training): M106 CONTROL stack
def widen_smoke_choices():
    """Checks only: m61's phase parser restricts --smoke-stage to {1, 3}; accept the new stages 5 / 6 as well (the
    smoke path itself is m61's, unchanged: stage = the smoke stage, its TRAIN_CAP, seeds = the pipeline block)."""
    orig = argparse.ArgumentParser.add_argument

    def add_argument(self, *args, **kw):
        if '--smoke-stage' in args and kw.get('choices') is not None:
            kw['choices'] = sorted(set(kw['choices']) | set(NEW_STAGES))
        return orig(self, *args, **kw)
    argparse.ArgumentParser.add_argument = add_argument


def cmd_phase(argv):
    argv = list(argv)
    if '--arm' in argv:
        k = argv.index('--arm')
        if argv[k + 1] != 'ctrl':
            sys.exit('M109 has one training stack: M106 CONTROL (--arm ctrl)')
        del argv[k:k + 2]
    if '--identity106' in argv:
        argv.remove('--identity106')
        _STATE['identity106'] = True
    if '--smoke-stage' in argv:
        widen_smoke_choices()
    m106 = m106mod()
    m87 = bind()
    if _STATE['identity106'] or '--smoke-stage' in argv:
        m87.prereg_id = lambda: 'checks'                 # step 0 only: identity / smoke phases (never counted)
    elif prereg_id() is None:
        sys.exit('M109 training phases need the M109 preregistration in the ledger')
    j = int(argv[argv.index('--phase') + 1])
    if '--smoke-stage' not in argv and not LO <= j <= HI:
        sys.exit('M109 trains indices 72-89 only')
    if _STATE['identity106'] and (j != LO or int(argv[argv.index('--parent') + 1]) != IDENTITY_VAL[0]):
        sys.exit('identity106: index 72 of lineage 48600 only')
    p = int(argv[argv.index('--parent') + 1])
    m106.install106('ctrl', p, j, argv[argv.index('--work-dir') + 1], argv[argv.index('--cdir') + 1])
    return m87.cmd_phase(argv + ['--arm', 'ctrl'])


def cmd_restore(argv):
    """Window replay child = m90.cmd_restore unchanged (M87 ARM's committed steps logs, digest-checked)."""
    return m106mod().cmd_restore(argv)


# ------------------------------------------------------------------ models (fail-closed gates)
def job_model(model, index):
    """ARM-S56 model inside a runner job: file == the <tag>_state_phase<index>.json next to it, m109_s56_of_<p> dir."""
    mf = pathlib.Path(model)
    tag = mf.name.split('_model_phase')[0]
    st = json.loads((mf.parent / f'{tag}_state_phase{index}.json').read_text())
    h = sha256(mf)
    if mf.name != f'{tag}_model_phase{index}.pt' or st.get('phase') != index or h != st['model_sha256'] or \
            not mf.parent.name.startswith('m109_s56_of_'):
        raise SystemExit(f'M109 s56 index-{index} gate failed (job-local model)')
    return mf, h


def committed_s56(p, index, results=None):
    """ARM-S56 index-89 model from the committed CP1 runner outputs: file == state == manifest."""
    tag = 'cp1' if index == CP1_INDEX else 'cp2'
    d = pathlib.Path(results or HERE / 'fanout' / 'results' / CP1_JOB) / f'cp1-{p}'
    mf = d / cand(p) / f'{tag}_model_phase{index}.pt'
    st = json.loads((d / cand(p) / f'{tag}_state_phase{index}.json').read_text())
    man = {rel: h for h, _, rel in (l.partition('  ') for l in (d / 'SHA256SUMS').read_text().splitlines())}
    h = sha256(mf)
    if st.get('phase') != index or h != st['model_sha256'] or man.get(f'{cand(p)}/{tag}_model_phase{index}.pt') != h:
        raise SystemExit(f'M109 s56 index-{index} sha256 gate failed for {p}')
    return mf, h


def control_model(p, index):
    """M106 CONTROL index-80 / 89 model (m106.committed_model gate: file == state == M106 runner manifest)."""
    return m106mod().committed_model(p, 'ctrl', index)


# ------------------------------------------------------------------ val / dev child (learned-only, skills NONE)
def install_stage_observer(prefix, stage):
    """Read-only: State.stage_id (pre-step snapshot env.prev[0]) == stage at every reset and pre-step state."""
    from native_rl import torch_ppo
    base = torch_ppo.TaiseiEnv
    st = {'stage': stage, 'resets': 0, 'pre_step_states_checked': 0, 'stage_ids': set()}

    class StageObs(base):
        def reset(self, *args, **kw):
            out = super().reset(*args, **kw)
            sid = int(self.prev[0].stage_id)
            st['resets'] += 1
            st['stage_ids'].add(sid)
            if sid != stage:
                raise RuntimeError(f'simulator reports stage {sid}, configured {stage} (fail closed)')
            return out

        def step(self, action):
            sid = int(self.prev[0].stage_id)
            st['stage_ids'].add(sid)
            if sid != stage:
                raise RuntimeError('reported stage changed (fail closed)')
            st['pre_step_states_checked'] += 1
            return super().step(action)

        def __exit__(self, *exc):
            pathlib.Path(f'{prefix}.stage.json').write_text(json.dumps(
                dict(st, stage_ids=sorted(st['stage_ids'])), sort_keys=True) + '\n')
            return super().__exit__(*exc)
    torch_ppo.TaiseiEnv = StageObs


def cmd_val_episode(argv):
    """One learned-only episode = m87.cmd_dev_episode (M87 CP2's dev child) with skills forced NONE, M106's read-only
    val observer and the stage observer underneath; gates: val (CP1; ARM-S56 job-local index-80 / CONTROL committed
    index-80; after the preregistration), dev (CP2; committed index-89 models; after an unambiguous CP1 event),
    identity (checks: CONTROL 48600 index 80 on M106's committed val episode s3e 136800), pipeline (127990-127999)."""
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'model', 'model-sha256', 'parent', 'who', 'block', 'seed', 'out-prefix'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--set', choices=['val', 'dev', 'identity', 'pipeline'], default='val')
    a = ap.parse_args(argv[1:])
    p, who, blk, seed = int(a.parent), a.who, a.block, int(a.seed)
    if p not in PARENTS or who not in WHO + ('parent',) or seed in SEALED:
        sys.exit('lineage / model / seed not allowed')
    if a.set == 'val':
        if prereg_id() is None:
            sys.exit('M109 validation episodes need the M109 preregistration in the ledger')
        if blk not in VAL109 or seed not in VAL109[blk][2] or who not in WHO:
            sys.exit('M109 validation: val seeds and the preregistered arms only')
        stage, d, _, cap = VAL109[blk]
        mf, h = job_model(a.model, CP1_INDEX) if who == 's56' else control_model(p, CP1_INDEX)
    elif a.set == 'dev':
        if prereg_id() is None or cp2_gate_id() is None:
            sys.exit('M109 dev episodes need the preregistration and an unambiguous CP1 pass in the ledger')
        if blk not in DEV109 or seed not in DEV_SEEDS or (who, blk) not in CP2_PRIMARY + CP2_REPORT:
            sys.exit('M109 dev: the preregistered (arm, block) entries on 42152-42167 only')
        stage, d, _, cap = DEV109[blk]
        mf, h = committed_s56(p, HI) if who == 's56' else control_model(p, HI)
    elif a.set == 'identity':
        if (p, who, blk, seed) != (IDENTITY_VAL[0], 'ctrl', IDENTITY_VAL[1], IDENTITY_VAL[2]):
            sys.exit('identity: CONTROL 48600 on M106 committed val episode s3e 136800 only')
        stage, d, cap = 3, 1, CAP20
        mf, h = control_model(p, CP1_INDEX)
    else:
        if seed not in PIPELINE_SEEDS or blk not in VAL109 or who != 'parent':
            sys.exit('pipeline: parent model on seeds 127990-127999 only')
        stage, d, _, cap = VAL109[blk]
        mf, h = pathlib.Path(m106mod().parent_model(p)[0]), m106mod().parent_model(p)[1]
    if a.model_sha256 != h or sha256(a.model) != h or pathlib.Path(a.model).resolve() != pathlib.Path(mf).resolve():
        sys.exit('model gate failed')
    m106 = m106mod()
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
    m106.install_val_observer(a.out_prefix, 'forced')
    install_stage_observer(a.out_prefix, stage)
    return m87.cmd_dev_episode(['dev-episode', '--library', a.library, '--resource-path', a.resource_path,
                                '--model', str(mf), '--model-sha256', h, '--parent', str(p), '--arm', who,
                                '--block', blk, '--seed', str(seed), '--out-prefix', a.out_prefix])


def ep_prefix(out, p, who, blk, seed, what, index, design):
    stage = design[blk][0]
    return pathlib.Path(out) / cand(p, who) / f'{what}_phase{index}' / 'forced' / blk / f's{stage}_{seed}'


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
    for blk, (stage, d, seeds, cap) in VAL109.items():
        for s in seeds:
            prefix = ep_prefix(out, p, who, blk, s, 'val', CP1_INDEX, VAL109)
            if _ep_done(prefix):
                continue
            prefix.parent.mkdir(parents=True, exist_ok=True)
            w = EP_WORST[cap]
            jobs.append((R.job, (bud, f'val_{who}_{p}_{blk}_{s}', w, episode_cmd(a, model, sha, p, who, blk, s, prefix,
                                                                                 'val'),
                                 str(prefix) + '.stderr.txt', prio, None,
                                 (lambda pr, w_: (lambda rc: _ep_used(pr, rc, w_)))(prefix, w))))
    return jobs


# ------------------------------------------------------------------ runner: window + chain 72..89 + CP1 val at 80
def cmd_runner_cp1(a):
    if prereg_id() is None:
        sys.exit('M109 training needs the M109 preregistration in the ledger')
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
           'pins': {'m106': M106_SHA256}}
    (out / 'train').mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'train' / f'budget_{p}.json', 0, int(a.hard_stop))
    bud.write()
    R = m75.Run(a)
    orig = m90.cand
    try:
        m90.cand = lambda q: cand(q)
        w = m90.prepare(a, R, bud, p, rec)
    finally:
        m90.cand = orig
    if w is None:
        m87._wj(out / 'train' / f'runner_{p}.json', rec)
        sys.exit('window restore failed')
    cdir = out / cand(p)
    cdir.mkdir(parents=True, exist_ok=True)
    last, val_threads = START, []
    for j in range(LO, HI + 1):
        if time.time() - t0 > a.wall_limit_s:
            bud.note({'job': f'{cand(p)}_phase{j}', 'skipped': 'wall_limit'})
            break
        if not (w / f'state_phase{j}.json').exists():
            cmd = ME + ['phase', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(p),
                        '--phase', str(j), '--work-dir', str(w), '--cdir', str(cdir), '--buffer-dir',
                        str(w / 'rebuild'), '--arm', 'ctrl']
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
                R, bud, a, p, 's56', cdir / f'cp1_model_phase{j}.pt', st['model_sha256'], out, 1),))
            th.start()
            val_threads.append(th)
    r = {'last_completed_index': last, 'complete': last == HI}
    if last >= LO and not (last == CP1_INDEX):
        tag = 'cp2' if last == HI else 'resume'
        m90._save_ckpt(w, cdir, last, tag)
        r['checkpoint'] = f'{tag}_model_phase{last}.pt'
    for th in val_threads:
        th.join()
    rec.update(chain=r, finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               wall_s=round(time.time() - t0, 1), decisions=sum(json.loads(bud.path.read_text())['charged'].values()))
    m87._wj(out / 'train' / f'runner_{p}.json', rec)
    return 0 if r['complete'] else 1


def _queue_runner(a, entries, design, what, index, models, hard, sub, primary=None):
    """Episodes in queue order (= priority) on nproc slots; an episode that cannot reserve its worst case while
    nothing else runs is cut (recorded)."""
    m75 = bind().m75mod()
    p, out, t0 = int(a.parent), pathlib.Path(a.out_dir), time.time()
    (out / sub).mkdir(parents=True, exist_ok=True)
    bud = m75.m67.Budget(out / sub / f'budget_{p}.json', 0, hard)
    bud.write()
    rec = {'task': TASK_ID, 'set': what, 'index': index, 'parent_lineage': p, 'cpu': m75.cpu_record(),
           'hard_stop': hard, 'models': {k: v[1] for k, v in models.items()}, 'prereg': prereg_id(),
           'cp1_event': cp2_gate_id(), 'starts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    q = queue.Queue()
    for e in entries:
        q.put(e)
    cut, failed, lock = [], [], threading.Lock()

    def worker():
        while True:
            try:
                who, blk, sd = q.get_nowait()
            except queue.Empty:
                return
            prefix = ep_prefix(out, p, who, blk, sd, what, index, design)
            if _ep_done(prefix):
                continue
            w = EP_WORST[design[blk][3]]
            key = f'{what}_{who}_{p}_{blk}_{sd}'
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
            rc, wall = m75.m67._run(episode_cmd(a, mf, h, p, who, blk, sd, prefix, what), str(prefix) + '.stderr.txt')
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
    bind()._wj(out / sub / f'runner_{p}.json', rec)
    prim = primary if primary is not None else {f'{what}_{w}_{p}_{b}_' for w, b in {(e[0], e[1]) for e in entries}}
    return 0 if not [k for k in cut + failed if any(k.startswith(x) for x in prim)] else 1


def cmd_runner_ctrl(a):
    """CP1 CONTROL side: M106 CONTROL index-80 of the lineage, learned-only, on the 28 M109 validation seeds."""
    if prereg_id() is None:
        sys.exit('M109 CONTROL validation needs the M109 preregistration in the ledger')
    if int(a.hard_stop) > CTRL_JOB_HARD_STOP:
        sys.exit('per-job hard stop above the preregistered CONTROL line')
    p = int(a.parent)
    models = {'ctrl': control_model(p, CP1_INDEX)}
    entries = [('ctrl', blk, s) for blk, v in VAL109.items() for s in v[2]]
    return _queue_runner(a, entries, VAL109, 'val', CP1_INDEX, models, int(a.hard_stop), 'ctrl')


def cp2_entries(report=True):
    return [(who, blk, s) for who, blk in CP2_PRIMARY + (CP2_REPORT if report else []) for s in DEV_SEEDS]


def cmd_runner_cp2(a):
    if prereg_id() is None or cp2_gate_id() is None:
        sys.exit('M109 CP2 needs the preregistration and an unambiguous CP1 pass in the ledger')
    if int(a.hard_stop) > CP2_JOB_HARD_STOP:
        sys.exit('per-job hard stop above the preregistered CP2 line')
    p = int(a.parent)
    models = {'s56': committed_s56(p, HI), 'ctrl': control_model(p, HI)}
    prim = {f'dev_{w}_{p}_{b}_' for w, b in CP2_PRIMARY}
    return _queue_runner(a, cp2_entries(not a.no_report), DEV109, 'dev', HI, models, int(a.hard_stop), 'cp2', prim)


# ------------------------------------------------------------------ worker side: seed scan, anatomy, checks
def seed_scan():
    """Collision scan for 127000-127999 before the preregistration: M75's evidence scanner (seed-keyed integers in
    every .json / .jsonl) over research/rsi/evidence and research/rsi/fanout/results, and a raw text search of every
    6-digit number in the ledger lines (M109's own events excluded)."""
    m75 = bind().m75mod()
    m75.SCAN_SKIP = ('m109_',)
    ev = m75.evidence_scan(SCAN_BLOCKS)
    fr = m75.evidence_scan(SCAN_BLOCKS, root=HERE / 'fanout' / 'results')
    txt = [[json.loads(line).get('event_id'), int(x)] for line in LEDGER.read_text().splitlines()
           if not str(json.loads(line).get('intervention', '')).startswith(TASK_ID)
           for x in re.findall(r'(?<![\d.])\d{6}(?![\d.])', line) if SCAN_BLOCKS[0][0] <= int(x) <= SCAN_BLOCKS[0][1]]
    ok = ev['played_overlaps'] == 0 and fr['played_overlaps'] == 0 and ev['ledger_seed_key_hits'] == 0
    return {'blocks': SCAN_BLOCKS,
            'rollout_blocks': {str(p): [BLOCK109[p], BLOCK109[p] + BLOCK_WIDTH109 - 1] for p in PARENTS},
            'reserved': list(RESERVED), 'val': {k: [v[2][0], v[2][-1]] for k, v in VAL109.items()},
            'pipeline': [PIPELINE_SEEDS[0], PIPELINE_SEEDS[-1]], 'evidence': ev, 'fanout_results': fr,
            'ledger_text_hits': txt, 'ledger_text_hits_note': 'reservation text only is acceptable (listed)',
            'pass': bool(ok)}


def anatomy(results=HERE / 'fanout' / 'results' / 'm105-cp1-20261211',
            cp1=HERE / 'evidence' / 'm105_s56_cap30_20261211' / 'cp1.json'):
    """Report (step 0): death anatomy of the spent M105 Stage 5 / 6 CP1 episodes (BOMB = COMBO + S30F + M98 rule; NONE =
    the policy alone): fatal-transition type counts from the committed per-episode records, death steps and the boss
    state at each life loss (M105 cp1.json: [k, boss active, boss phase index])."""
    c = json.loads(pathlib.Path(cp1).read_text())
    out = {'source': {'results': str(pathlib.Path(results).relative_to(HERE)), 'cp1': str(pathlib.Path(cp1).relative_to(HERE))}}
    for stage, sk in ((5, 's5e'), (6, 's6e')):
        r = {}
        for arm in ('bomb', 'none'):
            fat, n, alive = {}, 0, []
            for f in sorted(pathlib.Path(results).glob(f'cp1-*/cp1/{sk}/m75_arm_of_*/{arm}/*.json')):
                if not re.fullmatch(r'\d{6}\.json', f.name):
                    continue
                e = json.loads(f.read_text())
                n += 1
                alive.append(int(e['report']['alive_frames']))
                for k in ('bullet_only', 'both', 'laser_proximate', 'neither', 'fatal_transitions',
                          'lasers_present_unmeasured'):
                    fat[k] = fat.get(k, 0) + int(e['fatal'].get(k, 0))
            alive.sort()
            r[arm] = {'episodes': n, 'fatal': fat, 'alive_frames_median': alive[len(alive) // 2] if alive else None,
                      'alive_frames_max': alive[-1] if alive else None}
        bd = [x for v in c[f's{stage}']['boss_at_death_bomb'].values() for x in v]
        hist = {}
        for k, act, ph in bd:
            key = f'boss_phase_{ph}' if act else 'no_boss'
            hist[key] = hist.get(key, 0) + 1
        ks = sorted(k for k, _, _ in bd)
        r['bomb_life_losses'] = {'n': len(bd), 'by_boss_state': dict(sorted(hist.items())),
                                 'death_step_quartiles': [ks[len(ks) // 4], ks[len(ks) // 2], ks[3 * len(ks) // 4]]
                                 if ks else None}
        out[f'stage{stage}'] = r
    return out


def cmd_checks(a):
    """Step 0 + checks before the preregistration (local, fail closed): pins, seed scan, seed audit, PARENT gates,
    CONTROL gates; window restore of lineage 48600 (indices 64-71, digest-checked); identity of the training child
    (schedule + blocks bound to M106's, index 72 == M106 CONTROL's committed phase72 of 48600); one 1,024-decision
    smoke phase per new stage (5, 6) at index 72 (m61's smoke path and smoke block 47900-47999, as M106's checks) (stage reported at reset + every step, labels,
    S30F rows); identity of the evaluation child (CONTROL 48600 index 80, forced, s3e 136800 == M106's committed val
    episode); learned-only pipeline episodes of the parent on Stage 5 / 6 (30k cap)."""
    import m90_scale_distill as m90
    m106 = m106mod()
    m87 = bind()
    m75 = m87.apply87()
    m61, m67 = m75.m61, m75.m67
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, CHECKS_HARD_STOP)
    bud.write()
    R = m75.Run(a)
    p = IDENTITY_VAL[0]
    ctl = {}
    for q in PARENTS:
        for idx in (CP1_INDEX, HI):
            try:
                ctl[f'{q}_{idx}'] = control_model(q, idx)[1]
            except (SystemExit, FileNotFoundError) as e:
                ctl[f'{q}_{idx}'] = f'not available: {e}'
    rec = {'pins': {f: sha256(HERE / f) for f in ('m106_learned_bomb.py', 'm90_scale_distill.py',
                                                  'm87_shield_distill.py', 'm75_scale_ppo.py', 'tti_shield_bomb.py',
                                                  'tti_shield_ext.py', 'm98_shield_bomb.py', 'm61_stage3_ppo.py',
                                                  'm67_v4_demo_ppo.py')},
           'seed_audit': m61.seed_audit(), 'blocks': {str(q): list(m61.block_of(q)) for q in PARENTS},
           'schedule': {str(j): m61.phase_stage(j) for j in range(64, HI + 1)},
           'train_cap': {str(k): v for k, v in m61.TRAIN_CAP.items()},
           'stage_difficulty': {str(k): v for k, v in m67.STAGE_DIFF.items()},
           'torch_seed_offset': m67.TORCH_SEED_OFFSET,
           'parent_index71': {str(q): m106.parent_model(q)[1] for q in PARENTS}, 'control_models': ctl,
           'seed_scan': seed_scan()}
    work0 = pathlib.Path(a.work_dir)
    ws = {}
    orig = m90.cand
    for name in ('ident', 'smoke5', 'smoke6'):
        m90.cand = (lambda n: (lambda q: f'm109_{n}_of_{q}'))(name)
        ws[name] = m90.prepare(a, R, bud, p, rec)
        if ws[name] is None:
            m87._wj(out / 'checks.json', rec)
            sys.exit('window restore failed')
    m90.cand = orig
    # identity of the training child (index 72, M106 schedule + blocks)
    ident = {}
    cdir = out / 'identity_train' / f'm109_ident_of_{p}'
    w = ws['ident']
    if not (w / f'state_phase{LO}.json').exists():
        cmd = ME + ['phase', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(p),
                    '--phase', str(LO), '--work-dir', str(w), '--cdir', str(cdir), '--buffer-dir', str(w / 'rebuild'),
                    '--arm', 'ctrl', '--identity106']
        ident['rc'] = R.job(bud, 'identity_train_72', PHASE_DECISIONS, cmd, str(out / 'identity_train_72.log'), 0)[0]
    theirs_dir = HERE / 'fanout' / 'results' / M106_CP1_JOB / f'cp1-{p}' / f'm106_ctrl_of_{p}'
    f_mine, f_theirs = cdir / 'steps' / f'phase{LO}.steps.jsonl.gz', theirs_dir / 'steps' / f'phase{LO}.steps.jsonl.gz'
    if f_mine.exists():
        mine, theirs = read_gz(f_mine), read_gz(f_theirs)
        import numpy as np
        lm = np.load(cdir / 'labels' / f'phase{LO}.npz')
        lt = np.load(theirs_dir / 'labels' / f'phase{LO}.npz')
        sk_m = json.loads((cdir / 'skill' / f'phase{LO}.json').read_text())
        sk_t = json.loads((theirs_dir / 'skill' / f'phase{LO}.json').read_text())
        keys = ('decisions', 'overrides', 'fallbacks', 'rows', 'stage', 'max_frames', 'difficulty', 'ok')
        ident.update(steps_identical=mine == theirs, steps=len(mine),
                     labels_identical=sorted(lm.files) == sorted(lt.files) and all(
                         np.array_equal(lm[k], lt[k]) for k in lm.files),
                     skill_summary_identical={k: sk_m.get(k) for k in keys} == {k: sk_t.get(k) for k in keys},
                     skill_rows_identical=read_gz(cdir / 'skill' / f'phase{LO}.rows.jsonl.gz') ==
                     read_gz(theirs_dir / 'skill' / f'phase{LO}.rows.jsonl.gz'),
                     game_seeds=sorted({r['ep'] for r in mine}))
    rec['identity_train'] = ident
    # smoke phases: stage 5 and 6, 1,024 decisions each, pipeline seeds
    smoke = {}
    for stage in NEW_STAGES:
        w = ws[f'smoke{stage}']
        cdir = out / 'smoke' / f'm109_smoke{stage}_of_{p}'
        if not (w / f'state_phase{LO}.json').exists():
            cmd = ME + ['phase', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(p),
                        '--phase', str(LO), '--work-dir', str(w), '--cdir', str(cdir), '--buffer-dir',
                        str(w / 'rebuild'), '--arm', 'ctrl', '--smoke-stage', str(stage), '--smoke-steps', '1024',
                        '--smoke-warmup', '0']
            smoke[f's{stage}_rc'] = R.job(bud, f'smoke_s{stage}', 1024, cmd, str(out / f'smoke_s{stage}.log'), 0)[0]
        f = cdir / 'steps' / f'phase{LO}.steps.jsonl.gz'
        if f.exists():
            steps = read_gz(f)
            dif = json.loads((cdir / 'difficulty' / f'phase{LO}.json').read_text())
            sk = json.loads((cdir / 'skill' / f'phase{LO}.json').read_text())
            smoke[f's{stage}'] = {
                'decisions': len(steps), 'stage_rows': sorted({r['stage'] for r in steps}),
                'episodes': sorted({r['ep'] for r in steps}), 'skill_nonzero': sum(1 for r in steps if r['skill']),
                'label_mask_valid_share': sum(1 for r in steps if r['label_mask_valid']) / len(steps),
                'alive_share': sum(1 for r in steps if r['alive']) / len(steps),
                'deaths': max((r['post_deaths'] for r in steps), default=0),
                'difficulty_check': {k: dif.get(k) for k in ('stage', 'configured_difficulty', 'resets',
                                                             'pre_step_states_checked', 'reported', 'stage_ids')},
                'shield_rows': {k: sk.get(k) for k in ('ok', 'rows', 'row_mismatches', 'label_mismatches',
                                                       'overrides', 'fallbacks', 'override_rate_alive', 'stage',
                                                       'max_frames', 'difficulty', 'requests')}}
            smoke[f's{stage}']['pass'] = bool(
                len(steps) == 1024 and smoke[f's{stage}']['stage_rows'] == [stage] and
                dif.get('stage_ids') == [stage] and dif.get('reported') == [EASY] and
                dif.get('pre_step_states_checked') == 1024 and dif.get('resets', 0) >= 1 and sk.get('ok') and
                all(SMOKE_BLOCK[0] <= e <= SMOKE_BLOCK[1] for e in smoke[f's{stage}']['episodes']))
    rec['smoke'] = smoke
    # evaluation child: identity + pipeline episodes
    eps = {}
    todo = [('identity', 'ctrl', IDENTITY_VAL[1], IDENTITY_VAL[2], control_model(p, CP1_INDEX))]
    pm = m106.parent_model(p)
    todo += [('pipeline', 'parent', 's5e', PIPELINE_SEEDS[0], pm), ('pipeline', 'parent', 's6e', PIPELINE_SEEDS[1], pm)]
    for what, who, blk, seed, (mf, h) in todo:
        prefix = out / what / f'{who}_{blk}_{seed}'
        prefix.parent.mkdir(parents=True, exist_ok=True)
        cap = CAP20 if blk == 's3e' else VAL109[blk][3]
        if not _ep_done(prefix):
            R.job(bud, f'{what}_{who}_{blk}_{seed}', EP_WORST[cap],
                  episode_cmd(a, mf, h, p, who, blk, seed, prefix, what), str(prefix) + '.stderr.txt', 0, None,
                  (lambda pr, w_: (lambda rc: _ep_used(pr, rc, w_)))(prefix, EP_WORST[cap]))
        if _ep_done(prefix):
            rep = read_gz(f'{prefix}.report.jsonl.gz')[0]
            eps[f'{what}_{who}_{blk}_{seed}'] = {
                'frames': rep['frames'], 'alive_frames': rep['alive_frames'], 'cleared': rep.get('cleared'),
                'deaths': rep['deaths'], 'bombs_used': rep['bombs_used'],
                'difficulty': json.loads(pathlib.Path(f'{prefix}.difficulty.json').read_text()).get(
                    'reported_difficulty_values'),
                'stage': json.loads(pathlib.Path(f'{prefix}.stage.json').read_text()),
                'cap': cap}
        else:
            eps[f'{what}_{who}_{blk}_{seed}'] = {'failed': True}
    ie = {}
    mine_p = out / 'identity' / f'ctrl_{IDENTITY_VAL[1]}_{IDENTITY_VAL[2]}'
    theirs_p = HERE / 'fanout' / 'results' / M106_CP1_JOB / f'cp1-{p}' / f'm106_ctrl_of_{p}' / 'val_phase80' / \
        'forced' / 's3e' / f's3_{IDENTITY_VAL[2]}'
    if _ep_done(mine_p):
        mine, theirs = read_gz(f'{mine_p}.report.jsonl.gz')[0], read_gz(f'{theirs_p}.report.jsonl.gz')[0]
        tr = [r['movement_action'] for r in read_gz(f'{mine_p}.trace.jsonl.gz')]
        tr0 = [r['movement_action'] for r in read_gz(f'{theirs_p}.trace.jsonl.gz')]
        keys = ('frames', 'alive_frames', 'deaths', 'cleared', 'digest', 'bombs_used')
        ie = {'actions_identical': tr == tr0, 'report_identical': {k: mine[k] for k in keys} ==
              {k: theirs[k] for k in keys}, 'frames': mine['frames'],
              'tti_rows_identical': read_gz(f'{mine_p}.tti.jsonl.gz') == read_gz(f'{theirs_p}.tti.jsonl.gz')}
    rec['identity_eval'] = ie
    rec['pipeline_episodes'] = eps
    rec['anatomy'] = anatomy()
    rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
    rec['decisions_note'] = ('budget charges (conservative: a first checks attempt charged the worst case 20,015 / '
                             '30,015 for its 3 evaluation episodes and 1,024 for each failed smoke start); played: '
                             'window + phases + episode frames, see decisions_played')
    rec['decisions_played'] = (WINDOW_DECISIONS + (PHASE_DECISIONS if ident.get('steps') else 0) +
                               sum(v.get('decisions', 0) for k, v in smoke.items() if isinstance(v, dict)) +
                               sum(v.get('frames', 0) for v in eps.values()))
    pe = [v for k, v in eps.items() if k.startswith('pipeline')]
    rec['pass'] = bool(rec['window']['ok'] and rec['seed_scan']['pass'] and ident.get('steps_identical') and
                       ident.get('labels_identical') and ident.get('skill_rows_identical') and
                       all(smoke.get(f's{s}', {}).get('pass') for s in NEW_STAGES) and ie.get('actions_identical') and
                       ie.get('report_identical') and len(pe) == 2 and
                       all(v.get('difficulty') == [EASY] and v['stage']['stage_ids'] == [int(k.split('_s')[1][0])]
                           for k, v in eps.items() if k.startswith('pipeline') and 'stage' in v))
    m87._wj(out / 'checks.json', rec)
    print(json.dumps({'pass': rec['pass'], 'identity_train': {k: v for k, v in ident.items() if k != 'game_seeds'},
                      'identity_eval': ie, 'smoke': {k: (v.get('pass') if isinstance(v, dict) else v)
                                                     for k, v in smoke.items()},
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
    moves = [r['movement_action'] for r in tr]
    return {'frames': int(rep['frames']), 'alive_frames': int(rep['alive_frames']), 'cleared': bool(rep.get('cleared')),
            'deaths': int(rep['deaths']), 'bombs_used': int(rep['bombs_used']), 'value': value_cap(rep, cap),
            'cap': cap, 'difficulty': diff, 'stage_ids': stg['stage_ids'],
            'fallback_decisions': sk.get('fallback_decisions'), 'deaths_by_class': [e['class'] for e in fat['events']],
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
    """Report: per index the stage, S30F rows (overrides, fallbacks, override rate) and the phase record."""
    out = {}
    for j in range(LO, HI + 1):
        f = d / cand(p) / 'skill' / f'phase{j}.json'
        if f.exists():
            s = json.loads(f.read_text())
            out[j] = {k: s.get(k) for k in ('ok', 'stage', 'difficulty', 'max_frames', 'decisions', 'overrides',
                                            'fallbacks', 'override_rate_alive', 'alive_decisions', 'requests',
                                            'force_skill_none')}
    return out


def _arm_values(per, who, design_blocks_56, s3='s3e'):
    return {p: {'s56_values': [e['value'] for b in design_blocks_56 for _, e in sorted(per[p][who][b].items())],
                's3_values': [e['value'] for _, e in sorted(per[p][who][s3].items())]} for p in per}


def _summary(eps):
    eps = list(eps)
    if not eps:
        return None
    return {'n': len(eps), 'clears': sum(e['cleared'] for e in eps), 'mean_value': mean(e['value'] for e in eps),
            'mean_alive': mean(e['alive_frames'] for e in eps), 'deaths': sum(e['deaths'] for e in eps),
            'bombs': sum(e['bombs_used'] for e in eps),
            'death_classes': {c: sum(e['deaths_by_class'].count(c) for e in eps)
                              for c in sorted({c for e in eps for c in e['deaths_by_class']})},
            'stay_share_mean': mean(Fraction(e['stay_share']).limit_denominator(10 ** 6) for e in eps
                                    if e['stay_share'] is not None)}


def cp1_compute(results_arm, results_ctrl):
    results_arm, results_ctrl = pathlib.Path(results_arm), pathlib.Path(results_ctrl)
    per = {}
    for p in PARENTS:
        per[p] = {'s56': _blocks(results_arm / f'cp1-{p}', p, 's56', 'val', CP1_INDEX, VAL109),
                  'ctrl': _blocks(results_ctrl / f'ctrl-{p}', p, 'ctrl', 'val', CP1_INDEX, VAL109),
                  'runner': json.loads((results_arm / f'cp1-{p}' / 'train' / f'runner_{p}.json').read_text()),
                  'ctrl_runner': json.loads((results_ctrl / f'ctrl-{p}' / 'ctrl' / f'runner_{p}.json').read_text()),
                  'mechanism': phase_mechanism(results_arm / f'cp1-{p}', p)}
    complete = all(len(per[p][w][b]) == len(VAL109[b][2]) for p in PARENTS for w in WHO for b in VAL109)
    out = {'per_lineage': per, 'complete': complete}
    out['integrity'] = {
        'difficulty_ok': all(e['difficulty'] == [VAL109[b][1]] for p in PARENTS for w in WHO for b in VAL109
                             for e in per[p][w][b].values()),
        'stage_ok': all(e['stage_ids'] == [VAL109[b][0]] for p in PARENTS for w in WHO for b in VAL109
                        for e in per[p][w][b].values()),
        'bombs0': all(e['bombs_used'] == 0 for p in PARENTS for w in WHO for b in VAL109 for e in per[p][w][b].values()),
        'training_rows_ok': all(v.get('ok') for p in PARENTS for v in per[p]['mechanism'].values()),
        'schedule_ok': all(per[p]['mechanism'].get(j, {}).get('stage') == SCHEDULE[j % 4]
                           for p in PARENTS for j in range(LO, CP1_INDEX + 1))}
    out['decisions'] = {'arm_jobs': sum(per[p]['runner']['decisions'] for p in PARENTS),
                        'ctrl_jobs': sum(per[p]['ctrl_runner']['decisions'] for p in PARENTS)}
    if not complete:
        out['verdict'] = 'INCOMPLETE'
        return out
    v = {w: {p: dict(_arm_values({p: per[p]}, w, ('s5e', 's6e'))[p],
                     e_clears=sum(e['cleared'] for e in per[p][w]['s1e'].values())) for p in PARENTS} for w in WHO}
    out['rule'] = cp1_rule(v)
    out['verdict'] = out['rule']['verdict']
    out['report'] = {w: {b: _summary(e for p in PARENTS for e in per[p][w][b].values()) for b in VAL109} for w in WHO}
    return out


def cp2_compute(results):
    results = pathlib.Path(results)
    per = {}
    for p in PARENTS:
        d = results / f'cp2-{p}'
        per[p] = {w: _blocks(d, p, w, 'dev', HI, DEV109, [b for ww, b in CP2_PRIMARY + CP2_REPORT if ww == w])
                  for w in WHO}
        per[p]['runner'] = json.loads((d / 'cp2' / f'runner_{p}.json').read_text())
    complete = all(len(per[p][w][b]) == 16 for p in PARENTS for w, b in CP2_PRIMARY)
    out = {'per_lineage': per, 'complete': complete}
    out['integrity'] = {
        'difficulty_ok': all(e['difficulty'] == [DEV109[b][1]] for p in PARENTS for w in WHO for b in per[p][w]
                             for e in per[p][w][b].values()),
        'stage_ok': all(e['stage_ids'] == [DEV109[b][0]] for p in PARENTS for w in WHO for b in per[p][w]
                        for e in per[p][w][b].values())}
    out['decisions'] = sum(per[p]['runner']['decisions'] for p in PARENTS)
    if not complete:
        out['verdict'] = 'INCOMPLETE'
        return out
    v = {w: {p: _arm_values({p: per[p]}, w, ('s5e', 's6e'))[p] for p in PARENTS} for w in WHO}
    for p in PARENTS:
        v['s56'][p].update(n_clears=sum(e['cleared'] for e in per[p]['s56']['s1n'].values()),
                           e_clears=sum(e['cleared'] for e in per[p]['s56']['s1e'].values()),
                           bombs=sum(e['bombs_used'] for b in per[p]['s56'] for e in per[p]['s56'][b].values()))
    out['rule'] = cp2_rule(v)
    out['verdict'] = out['rule']['verdict']
    out['report'] = {w: {b: _summary(e for p in PARENTS for e in per[p][w].get(b, {}).values())
                         for b in DEV109} for w in WHO}
    return out


def dataset_card(results):
    results = pathlib.Path(results)
    files = sorted(str(f.relative_to(HERE)) for f in results.rglob('labels/phase*.npz'))
    return {'name': 'M109 Stage 5/6 exposure training rollouts and labels', 'task': TASK_ID,
            'created_by': 'lane B worker', 'source': 'GitHub-hosted runner jobs ' + CP1_JOB,
            'parents': 'M87 ARM index-71 (3 lineages)',
            'seeds': {'rollouts': {str(p): [BLOCK109[p], BLOCK109[p] + BLOCK_WIDTH109 - 1] for p in PARENTS}},
            'schedule': 'indices 72..89, j mod 4: 0 Stage 5 Easy, 1 Stage 1 Normal, 2 Stage 6 Easy, 3 Stage 3 Easy',
            'labels': {'movement': 'v3.1 (Stage 3) / v3-m3 (Stages 1, 5, 6), replaced by the S30F action on overrides',
                       'skill': 'forced NONE (0)'},
            'excluded': 'dev 42152-42167, sealed 43000-43099, val / pipeline 127600-127999',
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
    for name, hs in (('m109-cp1', JOB_HARD_STOP), ('m109-ctrl', CTRL_JOB_HARD_STOP), ('m109-cp2', CP2_JOB_HARD_STOP)):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=hs)
        s.add_argument('--wall-limit-s', type=float, default=JOB_WALL_S)
        s.add_argument('--no-report', action='store_true')
    s = sub.add_parser('checks')
    for k in ('library', 'resource-path'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--work-dir', default='/tmp/m109_checks_work')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    s.add_argument('--label-procs', type=int, default=1)
    sub.add_parser('seed-scan')
    sub.add_parser('anatomy')
    sub.add_parser('cp1-compute')
    sub.add_parser('cp2-compute')
    a = ap.parse_args(argv)
    if a.mode == 'm109-cp1':
        if a.hard_stop > JOB_HARD_STOP:
            sys.exit('per-job hard stop above the CP1 line')
        return cmd_runner_cp1(a)
    if a.mode == 'm109-ctrl':
        return cmd_runner_ctrl(a)
    if a.mode == 'm109-cp2':
        return cmd_runner_cp2(a)
    if a.mode == 'checks':
        return cmd_checks(a)
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps({k: r[k] for k in ('pass', 'ledger_text_hits')} | {
            'evidence_files': r['evidence']['files_scanned'], 'results_files': r['fanout_results']['files_scanned'],
            'played': r['evidence']['played_overlaps'] + r['fanout_results']['played_overlaps']}))
        return 0 if r['pass'] else 1
    if a.mode == 'anatomy':
        r = anatomy()
        _wj(OUT_DIR / 'checks' / 'anatomy_m105.json', r)
        print(json.dumps(r, indent=1))
        return 0
    if a.mode == 'cp1-compute':
        runners = {'arm': collect(CP1_JOB), 'ctrl': collect(CTRL_JOB)}
        r = cp1_compute(HERE / 'fanout' / 'results' / CP1_JOB, HERE / 'fanout' / 'results' / CTRL_JOB)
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
