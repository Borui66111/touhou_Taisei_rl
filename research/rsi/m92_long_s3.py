#!/usr/bin/env python3
"""M92 (G6 LONG, lane B): shielded Stage 3 training past 10k -- the M90 recipe with the Stage 3 training cap at 20k.

Brief claude/taisei-rsi-worker-brief-20261210-d.md task M92 (rank 3, lane B; supervisor Cycle 58).
H92: with shielded rollouts (M87 ARM recipe) most Stage 3 segments now reach 10k, so raising the Stage 3 training cap
from 10k to 20k exposes the policy to late-stage / boss states it never trained on and improves learned-only Stage 3
Easy 20k survival (and gives the first learned-only Stage 3 clears).

THIN WRAPPER over research/rsi/m90_scale_distill.py (sha256 pinned, M90_SHA256; its pin of m87_shield_distill.py
285a086b... and M87's pins of m75_scale_ppo.py 934813a3... / tti_shield.py 1ceaa6d4... stay in force). M90's module
constants and M87's (through M90's bind()) are rebound; every M90 / M87 / M75 function runs unchanged.
  * Parent per lineage = M87 ARM index-71 chain state (read only, sha256-gated by m90.index71: file == committed state
    == runner manifest). FIFO window at index 72 restored exactly as M90 (m90.prepare: digest-checked replay of M87
    ARM's committed steps logs of indices 64..71, 10k Stage 3 cap as recorded).
  * ARM = indices 72..89 (18 phases) per lineage, the M90 phase process (m87.cmd_phase --arm shield: shielded
    rollouts, tti_shield h* = 30, shield action executed + aux label on overrides; lr 1e-4 with the saved Adam
    restored; Stage 3 Easy on even, Stage 1 Normal on odd indices; torch seed 100 p + j + 8,700,000) with ONE recipe
    change: m61.TRAIN_CAP[3] = 20,000 (Stage 3 rollout episodes capped at 20,000 decisions instead of 10,000; Stage 1
    stays 20,000). Every phase process records the EnvConfig torch_ppo.train receives and fails closed if a Stage 3
    phase is not at 20,000 or a Stage 1 phase not at 20,000. Rollout seeds = lane-B blocks 122000-122299 (48500),
    122300-122599 (48600), 122600-122899 (48700), episode counter restarted at 0.
  * CONTROL = M90's committed index-89 models (fanout/results/m90-train-20261210/train-<p>/m90_arm_of_<p>/
    cp1_model_phase89.pt; same parent, recipe and indices at the 10k cap; sha256-gated: file == state == manifest).
  * PARENT = M87 ARM index-71.
  * CP1 = ARM index 89, CONTROL, PARENT on the same val seeds, policy only, every cap 20,000 (M87 CP2's dev child =
    M75's validation child, deterministic argmax, mask on, skills NONE, M56 difficulty observer):
    Stage 3 Easy 122900-122907, Stage 1 Normal 122920-122923, Stage 1 Easy guard 122940-122943 (each lineage).
  * CP2 = ARM index 89 on dev 42152-42167 (policy only): S3 Easy 20k, Normal 20k, Easy 20k; COMBO (ARM-89 + shield
    h* = 30, M85 harness) S3 Easy 20k dev, report only, cut first. Dev episodes only after an unambiguous CP1 pass
    recorded in the ledger.
Execution: GitHub-hosted runners (M80 fan-out, pinned math env, CPU recorded): one job per lineage = window replay ->
chain 72 -> 89 (+ CONTROL / PARENT validation on spare cores) -> ARM-89 validation; outputs committed back and
collected with manifests.

Modes: phase / restore / val-episode / combo-episode (children), m92-cp1 / m92-cp2 (runner entries), checks /
seed-scan / identity / cp1-compute / cp2-compute (worker side).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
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

TASK_ID, EXPERIMENT = 'M92', 'E38longS3shield'
PREREG_MARK = 'M92 preregistration'
CP1_MARK = 'M92 CP1'
AMEND_B_MARK = 'M92 Amendment B'   # supervisor Cycle 61 (brief 2026-12-10-f): CP2 after a borderline CP1 pass
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm92_long_s3_20261210'
M90_SHA256 = '9ec04264a3d7f3863bd82bf6712e40367e3b7bdda57c90c2b87f0eaa6e2c2610'   # m90_scale_distill.py @ 6d71ac40
M90_RESULTS = HERE / 'fanout' / 'results' / 'm90-train-20261210'
PARENTS = [48500, 48600, 48700]
START, LO, HI = 71, 72, 89
CP1_INDEX = HI
S3_TRAIN_CAP, S1_TRAIN_CAP = 20_000, 20_000
BLOCK92 = {48500: 122000, 48600: 122300, 48700: 122600}
BLOCK_WIDTH92 = 300
LANE_B92 = (122000, 122999)
SCAN_BLOCKS = [(122000, 122999)]
VAL_RANGE = (122900, 122999)
VAL92 = {'s3e': (3, 1, list(range(122900, 122908))),
         's1n': (1, 2, list(range(122920, 122924))),
         's1e': (1, 1, list(range(122940, 122944)))}
DEV_SEEDS = list(range(42152, 42168))
DEV92 = {'s3e': (3, 1, DEV_SEEDS), 's1n': (1, 2, DEV_SEEDS), 's1e': (1, 1, DEV_SEEDS)}
WHO = ('arm', 'ctrl', 'parent')
CAP20, CAP10 = 20_000, 10_000
EP_WORST = CAP20 + 15
PHASE_DECISIONS = 25_088
WINDOW_DECISIONS = 8 * PHASE_DECISIONS                                   # 200,704
JOB_HARD_STOP = 1_615_000     # window 200,704 + train 18 x 25,088 = 451,584 + val 3 x 16 x 20,015 = 960,720 -> 1,613,008
CP1_HARD_STOP = 3 * JOB_HARD_STOP
BUDGET = 6_200_000
TOTAL_HARD_STOP = 7_000_000
CP2_JOB_MAX = 80 * EP_WORST              # 48 ARM dev + 16 CONTROL S3 dev (Amendment B, report) + 16 COMBO = 1,601,200
CP2_TOTAL_HARD_STOP_B = 2_600_000        # Amendment B: CP2 + report hard stop (M92 total <= 7.0M unchanged)
CP2_JOB_HARD_STOP_B = CP2_TOTAL_HARD_STOP_B // 3                       # 866,666 per lineage job
JOB_WALL_S = 4.9 * 3600
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
TRAIN_JOB = 'm92-cp1-20261210'
CP2_JOB = 'm92-cp2-20261210'

# CP1 / CP2 criteria (brief 2026-12-10-d, verbatim)
CP1_CTRL_RATIO, CP1_PARENT_RATIO = Fraction(105, 100), Fraction(1)
CP1_NORMAL_SLACK, CP1_EASY_MIN = 1, 10
UNAMBIGUOUS_REL = Fraction(2, 100)
M87_ARM71_DEV = Fraction(141781, 16)            # 8,861.3125 = M87 ARM-71 dev S3 20k arm mean (M87 cp2.json, 0cdbcf1a)
CP2_RATIO = Fraction(105, 100)                  # -> 9,304.378125 (brief: 9,304.38)
CP2_NORMAL_MIN, CP2_EASY_MIN, CP2_EASY_DEATHS_MAX = 42, 46, 24


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def cand(p):
    return f'm92_arm_of_{p}'


def who_dir(p, who):
    return {'arm': cand(p), 'ctrl': f'm90ctrl_of_{p}', 'parent': f'm87parent_of_{p}'}[who]


# ------------------------------------------------------------------ pure rules
def value20(rep):
    """Stage 3 value at the 20k cap (QA-15, M87 CP2): 20,000 if cleared, else alive frames."""
    return CAP20 if rep.get('cleared') else int(rep['alive_frames'])


def value10(rep):
    """10k-truncated value = m87.value10 (audit 17): 10,000 if the episode lasted >= 10,000 decisions (frames >=
    10,000, which includes a clear), else alive frames. Report only."""
    return CAP10 if int(rep['frames']) >= CAP10 else int(rep['alive_frames'])


def arm_mean(values_by_lineage):
    """Mean of the per-lineage means (equal seed counts per lineage)."""
    return sum(Fraction(sum(v), len(v)) for v in values_by_lineage.values()) / len(values_by_lineage)


def cp1_rule(v):
    """v: {who: {p: {'s3_values': [8 x value20], 'n_clears', 'e_clears', 'bombs'}}} for who in arm / ctrl / parent.
    PASS iff ARM S3 val 20k arm mean >= 1.05 x CONTROL's AND >= 1.00 x PARENT's; ARM Normal clears >= CONTROL's - 1;
    ARM Easy >= 10/12; Bombs 0 (ARM val episodes). Unambiguous (self-continue): > 2 % relative margin on each ratio
    condition, >= 1 count over each count condition, Bombs 0."""
    m = {w: arm_mean({p: v[w][p]['s3_values'] for p in PARENTS}) for w in WHO}
    nc = {w: sum(int(v[w][p]['n_clears']) for p in PARENTS) for w in WHO}
    ec = {w: sum(int(v[w][p]['e_clears']) for p in PARENTS) for w in WHO}
    bombs = {w: sum(int(v[w][p]['bombs']) for p in PARENTS) for w in WHO}
    t_ctrl, t_par = CP1_CTRL_RATIO * m['ctrl'], CP1_PARENT_RATIO * m['parent']
    c = {'s3_vs_ctrl': m['arm'] >= t_ctrl, 's3_vs_parent': m['arm'] >= t_par,
         'normal': nc['arm'] >= nc['ctrl'] - CP1_NORMAL_SLACK, 'easy': ec['arm'] >= CP1_EASY_MIN,
         'bombs': bombs['arm'] == 0}
    un = {'s3_vs_ctrl': m['arm'] > t_ctrl * (1 + UNAMBIGUOUS_REL),
          's3_vs_parent': m['arm'] > t_par * (1 + UNAMBIGUOUS_REL),
          'normal': nc['arm'] >= nc['ctrl'] - CP1_NORMAL_SLACK + 1, 'easy': ec['arm'] >= CP1_EASY_MIN + 1,
          'bombs': bombs['arm'] == 0}
    ok = all(c.values())
    return {'conditions': c, 'pass': bool(ok), 'unambiguous_by_condition': un,
            'unambiguous_pass': bool(ok and all(un.values())), 's3_arm_mean_20k': m,
            'thresholds': {'s3_vs_ctrl': t_ctrl, 's3_vs_parent': t_par,
                           'normal': nc['ctrl'] - CP1_NORMAL_SLACK, 'easy': CP1_EASY_MIN},
            'ratio_arm_ctrl': m['arm'] / m['ctrl'], 'ratio_arm_parent': m['arm'] / m['parent'],
            'normal_clears': nc, 'easy_clears': ec, 'bombs': bombs}


def cp2_rule(arm):
    """arm: {p: {'s3_values': [16 x value20], 'n_clears', 'e_clears', 'e_deaths', 'bombs'}} (ARM index 89, dev).
    SUPPORTED iff ARM S3 dev 20k arm mean >= 1.05 x 8,861.31 (M87 ARM-71 dev; exact 141,781 / 16 -> 9,304.378) AND
    Normal >= 42/48 AND Easy >= 46/48 with <= 24 deaths AND Bombs 0. FALSIFIED iff S3 dev < 1.00 x 8,861.31 (CP1
    passed). Else INDETERMINATE."""
    a = arm_mean({p: arm[p]['s3_values'] for p in PARENTS})
    nc = sum(int(arm[p]['n_clears']) for p in PARENTS)
    ec = sum(int(arm[p]['e_clears']) for p in PARENTS)
    ed = sum(int(arm[p]['e_deaths']) for p in PARENTS)
    bombs = sum(int(arm[p]['bombs']) for p in PARENTS)
    c = {'s3': a >= CP2_RATIO * M87_ARM71_DEV, 'normal': nc >= CP2_NORMAL_MIN,
         'easy': ec >= CP2_EASY_MIN and ed <= CP2_EASY_DEATHS_MAX, 'bombs': bombs == 0}
    verdict = 'SUPPORTED' if all(c.values()) else 'FALSIFIED' if a < M87_ARM71_DEV else 'INDETERMINATE'
    return {'conditions': c, 'verdict': verdict, 's3_arm_mean_20k': a, 's3_threshold': CP2_RATIO * M87_ARM71_DEV,
            'ratio_to_m87_arm71': a / M87_ARM71_DEV, 'normal_clears': nc, 'easy_clears': ec, 'easy_deaths': ed,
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


def cp1_unambiguous_id():
    """The M92 CP1 measurement event, if it records an unambiguous pass (gate for every dev episode)."""
    for e in _ledger_events():
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) and \
                e.get('status') == 'succeeded' and (e.get('metrics') or {}).get('cp1_unambiguous') is True:
            return e['event_id']
    return None


def cp2_gate(events):
    """Pure CP2 gate (Amendment B, supervisor Cycle 61): the M92 CP1 measurement event id if it is an unambiguous pass
    (preregistered self-continue rule), or a passed CP1 (status succeeded, cp1_pass true) followed in the ledger by an
    experiment_plan event marked 'M92 Amendment B' that cites the CP1 event among its parents; else None."""
    cp1 = None
    for i, e in enumerate(events):
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) and \
                e.get('status') == 'succeeded':
            if m.get('cp1_unambiguous') is True:
                return e['event_id']
            if m.get('cp1_pass') is True and cp1 is None:
                cp1 = (i, e['event_id'])
    if cp1 is None:
        return None
    for e in events[cp1[0] + 1:]:
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(AMEND_B_MARK) and \
                cp1[1] in (e.get('parent_ids') or []) + list((e.get('metrics') or {}).get('cites', [])):
            return cp1[1]
    return None


def cp2_gate_id():
    """Gate for every M92 dev episode (CP2): see cp2_gate."""
    return cp2_gate(_ledger_events())


# ------------------------------------------------------------------ wiring
_STATE = {'phase_cap': False}


def m90mod():
    if sha256(HERE / 'm90_scale_distill.py') != M90_SHA256:
        raise SystemExit('m90_scale_distill.py differs from the pinned M90 driver (sha256)')
    import m90_scale_distill as m90
    return m90


def bind():
    """M90's bind() (M87 rebound to the M90 recipe), then M92's names, blocks, index range, budget and children; M90's
    own bind / cand / ME are rebound so that m90.prepare re-enters here."""
    m90 = m90mod()
    if not hasattr(m90, '_m92_orig_bind'):
        m90._m92_orig_bind = m90.bind
    m87 = m90._m92_orig_bind()
    m87.TASK_ID, m87.EXPERIMENT, m87.PREREG_MARK = TASK_ID, EXPERIMENT, PREREG_MARK
    m87.prereg_id = prereg_id
    m87.OUT_DIR = OUT_DIR
    m87.BLOCK87 = dict(BLOCK92)
    m87.BLOCK_WIDTH87 = BLOCK_WIDTH92
    m87.LANE_B = LANE_B92
    m87.START, m87.LO, m87.HI = START, LO, HI
    m87.ME = list(ME)
    m87.M87_BUDGET = TOTAL_HARD_STOP
    if not hasattr(m87, '_m92_orig_apply87'):
        m87._m92_orig_apply87 = m87.apply87
    m87.apply87 = apply92
    m90.bind, m90.cand, m90.ME = bind, cand, list(ME)
    return m87


def install_cap_record(m75, cdir, j):
    """Phase process only: wrap torch_ppo.train, record the EnvConfig it receives and fail closed unless Stage 3 runs
    at 20,000 and Stage 1 at 20,000 (the single recipe change of the ARM)."""
    from native_rl import torch_ppo
    orig = torch_ppo.train

    def train(cfg, **kw):
        stage = int(cfg.stage_id)
        want = S3_TRAIN_CAP if stage == 3 else S1_TRAIN_CAP
        if int(cfg.max_frames) != want:
            raise RuntimeError(f'M92: stage {stage} max_frames {cfg.max_frames} != {want} (fail closed)')
        rec = {'phase': j, 'stage': stage, 'max_frames': int(cfg.max_frames), 'difficulty': int(cfg.difficulty),
               'total_steps': kw.get('total_steps'), 'game_seed_block': list(kw['game_seed_block'])
               if kw.get('game_seed_block') is not None else None}
        d = pathlib.Path(cdir) / 'm92_cfg'
        d.mkdir(parents=True, exist_ok=True)
        (d / f'phase{j}.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
        return orig(cfg, **kw)
    torch_ppo.train = train


def apply92():
    """M87's apply87 (M75 recipe, M90-rebound constants), plus the M92 validation range as forbidden for rollouts; in a
    phase process also the Stage 3 training cap 20,000 and the EnvConfig record."""
    import m87_shield_distill as m87
    m75 = m87._m92_orig_apply87()
    m61 = m75.m61
    m61.FORBIDDEN_RANGES = list(m61.FORBIDDEN_RANGES) + [VAL_RANGE]
    m61.seed_audit()
    if _STATE['phase_cap']:
        m61.TRAIN_CAP = {3: S3_TRAIN_CAP, 1: S1_TRAIN_CAP}
        argv = sys.argv
        cdir = argv[argv.index('--cdir') + 1]
        j = int(argv[argv.index('--phase') + 1])
        install_cap_record(m75, cdir, j)
    return m75


def cmd_phase(argv):
    argv = list(argv)
    if '--arm' in argv:
        k = argv.index('--arm')
        if argv[k + 1] != 'shield':
            sys.exit('M92 has one trained arm: the M90 recipe with the Stage 3 cap at 20k (--arm shield)')
        del argv[k:k + 2]
    m87 = bind()
    j = int(argv[argv.index('--phase') + 1])
    if '--smoke-stage' not in argv and not LO <= j <= HI:
        sys.exit('M92 trains indices 72-89 only')
    _STATE['phase_cap'] = True
    return m87.cmd_phase(argv + ['--arm', 'shield'])


def cmd_restore(argv):
    """Window replay child = m90.cmd_restore unchanged (M87 ARM's committed steps logs at their recorded caps)."""
    return m90mod().cmd_restore(argv)


# ------------------------------------------------------------------ models (fail-closed gates)
def ctrl_model(p, results=M90_RESULTS):
    """M90's committed index-89 model of lineage p: file == cp1_state_phase89.json == runner manifest."""
    d = pathlib.Path(results) / f'train-{p}'
    mf = d / f'm90_arm_of_{p}' / f'cp1_model_phase{CP1_INDEX}.pt'
    st = json.loads((d / f'm90_arm_of_{p}' / f'cp1_state_phase{CP1_INDEX}.json').read_text())
    man = {rel: h for h, _, rel in (l.partition('  ') for l in (d / 'SHA256SUMS').read_text().splitlines())}
    h = sha256(mf)
    if st.get('phase') != CP1_INDEX or h != st['model_sha256'] or \
            man.get(f'm90_arm_of_{p}/cp1_model_phase{CP1_INDEX}.pt') != h:
        raise SystemExit(f'M90 index-89 (CONTROL) sha256 gate failed for {p}')
    return mf, h


def parent_model(p):
    mf, h, _ = m90mod().index71(p)
    return mf, h


def arm_model_local(model):
    """ARM index-89 model inside a runner job: file == the cp1_state_phase89.json next to it (phase 89)."""
    mf = pathlib.Path(model)
    st = json.loads((mf.parent / f'cp1_state_phase{CP1_INDEX}.json').read_text())
    h = sha256(mf)
    if mf.name != f'cp1_model_phase{CP1_INDEX}.pt' or st.get('phase') != CP1_INDEX or h != st['model_sha256'] or \
            not mf.parent.name.startswith('m92_arm_of_'):
        raise SystemExit('M92 ARM index-89 gate failed (job-local model)')
    return mf, h


def arm_model_committed(p, results=None):
    """ARM index-89 model from the committed CP1 runner outputs: file == state == runner manifest."""
    d = pathlib.Path(results or HERE / 'fanout' / 'results' / TRAIN_JOB) / f'cp1-{p}'
    mf = d / cand(p) / f'cp1_model_phase{CP1_INDEX}.pt'
    st = json.loads((d / cand(p) / f'cp1_state_phase{CP1_INDEX}.json').read_text())
    man = {rel: h for h, _, rel in (l.partition('  ') for l in (d / 'SHA256SUMS').read_text().splitlines())}
    h = sha256(mf)
    if st.get('phase') != CP1_INDEX or h != st['model_sha256'] or man.get(f'{cand(p)}/cp1_model_phase89.pt') != h:
        raise SystemExit(f'M92 ARM index-89 sha256 gate failed for {p}')
    return mf, h


# ------------------------------------------------------------------ validation / dev child (policy only, 20k caps)
IDENTITY92 = {('s1e', 119400): 1, ('s3e', 119200): 3}    # M90 CONTROL 48500's committed V episodes (index 89)


def cmd_val_episode(argv):
    """One policy-only episode = M87 CP2's dev child (m87.cmd_dev_episode unchanged: M75's validation child,
    deterministic argmax, mask on, skills NONE, M56 difficulty observer, every cap 20,000) with its gates rebound to
    M92: val set (CP1) = arm / ctrl / parent on VAL92; dev set (CP2) = arm only on 42152-42167, after an unambiguous
    CP1 pass in the ledger; identity (checks, before the preregistration) = CONTROL 48500 on two of M90's committed V
    episodes."""
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'model', 'model-sha256', 'parent', 'who', 'block', 'seed', 'out-prefix'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--set', choices=['val', 'dev', 'identity'], default='val')
    a = ap.parse_args(argv[1:])
    p, who, blk, seed = int(a.parent), a.who, a.block, int(a.seed)
    if p not in PARENTS or who not in WHO or 43000 <= seed <= 43099:
        sys.exit('lineage / model / seed not allowed')
    if a.set == 'val':
        if prereg_id() is None:
            sys.exit('M92 validation episodes need the M92 preregistration in the ledger')
        if blk not in VAL92 or seed not in VAL92[blk][2]:
            sys.exit('M92 validation seeds only')
        stage, d, _ = VAL92[blk]
        mf, h = {'arm': lambda: arm_model_local(a.model), 'ctrl': lambda: ctrl_model(p),
                 'parent': lambda: parent_model(p)}[who]()
    elif a.set == 'dev':
        if prereg_id() is None or cp2_gate_id() is None:
            sys.exit('M92 dev episodes need the preregistration and a CP2 gate (unambiguous CP1 pass, or CP1 pass + '
                     'Amendment B) in the ledger')
        if blk not in DEV92 or seed not in DEV_SEEDS or not (who == 'arm' or (who == 'ctrl' and blk == 's3e')):
            sys.exit('M92 dev: ARM index 89 on 42152-42167 (all blocks), CONTROL index 89 on S3 Easy only (report)')
        stage, d, _ = DEV92[blk]
        mf, h = arm_model_committed(p) if who == 'arm' else ctrl_model(p)
    else:
        if (p, who) != (48500, 'ctrl') or (blk, seed) not in IDENTITY92:
            sys.exit('identity: CONTROL 48500 on its committed V episodes 119400 / 119200 only')
        stage, d = IDENTITY92[(blk, seed)], 1
        mf, h = ctrl_model(p)
    if a.model_sha256 != h or sha256(a.model) != h or pathlib.Path(a.model).resolve() != pathlib.Path(mf).resolve():
        sys.exit('model gate failed')
    m87 = bind()
    if a.set == 'identity':
        m87.prereg_id = lambda: 'identity'
    m87.addendum_id = lambda: 'M92'
    m87.ARMS = (who,)
    m87.CP2_BLOCKS = {who: (blk,)}
    m87.DEV_SEEDS = [seed]
    m87.DEV87 = {blk: (stage, d, [seed])}
    m87.index71_model = lambda q, arm, results=None: (mf, h)
    return m87.cmd_dev_episode(['dev-episode', '--library', a.library, '--resource-path', a.resource_path,
                                '--model', str(mf), '--model-sha256', h, '--parent', str(p), '--arm', who,
                                '--block', blk, '--seed', str(seed), '--out-prefix', a.out_prefix])


def cmd_combo_episode(argv):
    """Report only: COMBO-92 = ARM index 89 + M81 shield (h* = 30) on Stage 3 Easy 20k dev, through M85's COMBO harness
    (m85.cmd_episode unchanged: torch_ppo.evaluate + m81.ShieldGuard, tti_shield pinned) with its model gate rebound to
    M92's committed index-89 model and its seed gate to the dev seeds (same CP1 gate as the dev episodes)."""
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'parent', 'seed', 'out-prefix'):
        ap.add_argument(f'--{k}', required=True)
    a = ap.parse_args(argv[1:])
    p, seed = int(a.parent), int(a.seed)
    if prereg_id() is None or cp2_gate_id() is None:
        sys.exit('M92 dev episodes need the preregistration and a CP2 gate in the ledger')
    if p not in PARENTS or seed not in DEV_SEEDS:
        sys.exit('COMBO-92: dev seeds 42152-42167 and the 3 lineages only')
    mf, h = arm_model_committed(p)
    bind()
    import m85_combo_shield as m85
    c = cand(p)
    m85.CANDS = [c]
    m85.model_path = lambda x: mf
    m85.committed_model_sha = lambda x: h
    m85.BLOCK = (DEV_SEEDS[0], DEV_SEEDS[-1])
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, cand=c, model=str(mf), stage=3,
                            seed=seed, arm='combo', out_prefix=a.out_prefix, difficulty=None, dev=False,
                            identity=False, fixture=False)
    return m85.cmd_episode(ns)


def ep_prefix(out, p, who, blk, seed, what='val'):
    stage = 3 if blk == 's3e' else 1
    return pathlib.Path(out) / who_dir(p, who) / f'{what}_phase{CP1_INDEX}' / blk / f's{stage}_{seed}'


def _ep_done(prefix):
    return all(pathlib.Path(f'{prefix}.{s}').exists() for s in ('report.jsonl.gz', 'difficulty.json', 'fatal.json'))


def _ep_used(m75, prefix, rc):
    if rc == 0 and _ep_done(prefix):
        pathlib.Path(f'{prefix}.stderr.txt').unlink(missing_ok=True)
        return int(m75.read_gz(f'{prefix}.report.jsonl.gz')[0]['frames'])
    return EP_WORST


def val_jobs(R, bud, a, p, who, model, sha, out, prio):
    """[(fn, args)] of one model's 16 CP1 validation episodes (each reserves 20,015 when it holds a slot)."""
    m75 = bind().m75mod()
    jobs = []
    for blk, (stage, d, seeds) in VAL92.items():
        for s in seeds:
            prefix = ep_prefix(out, p, who, blk, s)
            if _ep_done(prefix):
                continue
            prefix.parent.mkdir(parents=True, exist_ok=True)
            cmd = ME + ['val-episode', '--library', a.library, '--resource-path', a.resource_path, '--model',
                        str(model), '--model-sha256', sha, '--parent', str(p), '--who', who, '--block', blk,
                        '--seed', str(s), '--out-prefix', str(prefix), '--set', 'val']
            jobs.append((R.job, (bud, f'val_{who}_{p}_{blk}_{s}', EP_WORST, cmd, str(prefix) + '.stderr.txt', prio,
                                 None, (lambda pr: (lambda rc: _ep_used(m75, pr, rc)))(prefix))))
    return jobs


# ------------------------------------------------------------------ runner: window + chain 72..89 + CP1 validation
def cmd_runner_cp1(a):
    if prereg_id() is None:
        sys.exit('M92 training needs the M92 preregistration in the ledger')
    m90 = m90mod()
    m87 = bind()
    m75 = m87.apply87()
    m61, m67 = m75.m61, m75.m67
    p = int(a.parent)
    if p not in PARENTS:
        sys.exit('unknown lineage')
    out, t0 = pathlib.Path(a.out_dir), time.time()
    rec = {'task': TASK_ID, 'parent_lineage': p, 'cpu': m75.cpu_record(), 'prereg': prereg_id(),
           'starts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'block': list(m61.block_of(p)),
           'stage3_train_cap': S3_TRAIN_CAP}
    (out / 'train').mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'train' / f'budget_{p}.json', 0, int(a.hard_stop))
    bud.write()
    R = m75.Run(a)
    w = m90.prepare(a, R, bud, p, rec)
    if w is None:
        m87._wj(out / 'train' / f'runner_{p}.json', rec)
        sys.exit('window restore failed')
    st71 = json.loads((w / f'state_phase{START}.json').read_text())
    if not (w / f'state_phase{LO}.json').exists():
        st71['note'] = 'M92: episode counter restarts at 0 in the new rollout block'
        (w / f'state_phase{START}.json').write_text(json.dumps(st71, indent=1) + '\n')
    cdir = out / cand(p)
    cdir.mkdir(parents=True, exist_ok=True)
    side = []
    for who, (mf, h) in (('ctrl', ctrl_model(p)), ('parent', parent_model(p))):
        th = threading.Thread(target=m75._threads, args=(val_jobs(R, bud, a, p, who, mf, h, out, 2),))
        th.start()
        side.append(th)
    last = START
    for j in range(LO, HI + 1):
        if time.time() - t0 > a.wall_limit_s:
            bud.note({'job': f'{cand(p)}_phase{j}', 'skipped': 'wall_limit'})
            break
        if not (w / f'state_phase{j}.json').exists():
            cmd = ME + ['phase', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(p),
                        '--phase', str(j), '--work-dir', str(w), '--cdir', str(cdir), '--buffer-dir',
                        str(w / 'rebuild'), '--arm', 'shield']
            rc, _ = R.job(bud, f'train_{cand(p)}_phase{j}', m61.PHASE, cmd, str(w / f'phase{j}.log'), 0)
            if rc != 0 or not (w / f'state_phase{j}.json').exists():
                bud.note({'job': f'{cand(p)}_phase{j}', 'stopped': 'phase failed', 'rc': rc})
                if (w / f'phase{j}.log').exists():
                    shutil.copyfile(w / f'phase{j}.log', cdir / f'failed_phase{j}.log')
                break
        last = j
    res = {'last_completed_index': last, 'complete': last == HI}
    if last == HI:
        st = m90._save_ckpt(w, cdir, HI, 'cp1')
        res['checkpoint'] = f'cp1_model_phase{HI}.pt'
        m75._threads(val_jobs(R, bud, a, p, 'arm', cdir / f'cp1_model_phase{HI}.pt', st['model_sha256'], out, 1))
    elif last >= LO:
        m90._save_ckpt(w, cdir, last, 'resume')
        res['checkpoint'] = f'resume_model_phase{last}.pt'
    for th in side:
        th.join()
    rec.update(chain=res, finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               wall_s=round(time.time() - t0, 1), decisions=sum(json.loads(bud.path.read_text())['charged'].values()))
    m87._wj(out / 'train' / f'runner_{p}.json', rec)
    return 0 if res['complete'] else 1


# ------------------------------------------------------------------ runner: CP2 dev (ARM-89 policy only + COMBO)
def cp2_episodes(combo=True, ctrl=True):
    """Queue order = priority: ARM dev (primary) -> CONTROL S3 dev (Amendment B, report) -> COMBO (report, cut first)."""
    out = [('arm', blk, s) for blk in ('s3e', 's1n', 's1e') for s in DEV_SEEDS]
    out += [('ctrl', 's3e', s) for s in DEV_SEEDS] if ctrl else []
    return out + ([('combo', 's3e', s) for s in DEV_SEEDS] if combo else [])


def dev_prefix(out, p, who, blk, seed):
    stage = 3 if blk == 's3e' else 1
    name = {'arm': cand(p), 'ctrl': who_dir(p, 'ctrl'), 'combo': f'combo92_of_{p}'}[who]
    return pathlib.Path(out) / name / f'dev_phase{CP1_INDEX}' / blk / f's{stage}_{seed}'


def cmd_runner_cp2(a):
    """One lineage's CP2 dev episodes, nproc at a time; each reserves its worst case (20,015) when it can start; past
    the job hard stop it waits for running episodes and is cut only when nothing is running (as M87 / M90 CP2).
    COMBO episodes run last (report only; cut first)."""
    import queue
    if prereg_id() is None or cp2_gate_id() is None:
        sys.exit('M92 CP2 needs the preregistration and a CP2 gate (unambiguous CP1, or CP1 pass + Amendment B)')
    m75 = bind().m75mod()
    p, out, t0 = int(a.parent), pathlib.Path(a.out_dir), time.time()
    hard = int(a.hard_stop)
    if hard > CP2_JOB_MAX:
        sys.exit('per-job hard stop above the CP2 worst case')
    (out / 'cp2').mkdir(parents=True, exist_ok=True)
    bud = m75.m67.Budget(out / 'cp2' / f'budget_{p}.json', 0, hard)
    bud.write()
    mf, h = arm_model_committed(p)
    cmf, ch = ctrl_model(p)
    rec = {'task': TASK_ID, 'checkpoint': 'CP2', 'parent_lineage': p, 'cpu': m75.cpu_record(), 'hard_stop': hard,
           'model_sha256': h, 'ctrl_model_sha256': ch, 'cp1_event': cp2_gate_id(), 'combo': not a.no_combo,
           'ctrl_report': not a.no_ctrl,
           'starts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    q = queue.Queue()
    for e in cp2_episodes(combo=not a.no_combo, ctrl=not a.no_ctrl):
        q.put(e)
    cut, failed, lock = [], [], threading.Lock()

    def worker():
        while True:
            try:
                who, blk, sd = q.get_nowait()
            except queue.Empty:
                return
            prefix = dev_prefix(out, p, who, blk, sd)
            done = pathlib.Path(f'{prefix}.json').exists() if who == 'combo' else _ep_done(prefix)
            if done:
                continue
            key = f'dev_{who}_{p}_{blk}_{sd}'
            while not bud.reserve(key, EP_WORST):
                with bud.lock:
                    running = bool(bud.meta['reserved'])
                if not running:
                    with lock:
                        cut.append(key)
                    bud.note({'job': key, 'skipped': 'hard_stop'})
                    break
                time.sleep(3)
            else:
                prefix.parent.mkdir(parents=True, exist_ok=True)
                if who == 'combo':
                    cmd = ME + ['combo-episode', '--library', a.library, '--resource-path', a.resource_path,
                                '--parent', str(p), '--seed', str(sd), '--out-prefix', str(prefix)]
                else:
                    m_, h_ = (mf, h) if who == 'arm' else (cmf, ch)
                    cmd = ME + ['val-episode', '--library', a.library, '--resource-path', a.resource_path,
                                '--model', str(m_), '--model-sha256', h_, '--parent', str(p), '--who', who,
                                '--block', blk, '--seed', str(sd), '--out-prefix', str(prefix), '--set', 'dev']
                rc, wall = m75.m67._run(cmd, str(prefix) + '.stderr.txt')
                used = EP_WORST
                if who == 'combo' and rc == 0 and pathlib.Path(f'{prefix}.json').exists():
                    used = json.loads(pathlib.Path(f'{prefix}.json').read_text())['decisions']
                    pathlib.Path(str(prefix) + '.stderr.txt').unlink(missing_ok=True)
                elif who != 'combo':
                    used = _ep_used(m75, prefix, rc)
                if used == EP_WORST and rc != 0:
                    with lock:
                        failed.append(key)
                bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': used})
                print(f'{time.strftime("%H:%M:%S")} {key} rc {rc} wall {wall} used {used} total {bud.total()}',
                      flush=True)
    ths = [threading.Thread(target=worker) for _ in range(max(1, int(a.nproc)))]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    rec.update(cut=sorted(cut), failed=sorted(failed), wall_s=round(time.time() - t0, 1),
               finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               decisions=sum(json.loads(bud.path.read_text())['charged'].values()))
    bind()._wj(out / 'cp2' / f'runner_{p}.json', rec)
    primary_cut = [k for k in cut + failed if k.startswith('dev_arm_')]
    return 0 if not primary_cut else 1


# ------------------------------------------------------------------ worker side: scan, checks, identity, CP1, CP2
def seed_scan():
    """Collision scan for 122000-122999 before the preregistration: M75's evidence scanner (seed-keyed integers in
    every .json / .jsonl) over research/rsi/evidence and research/rsi/fanout/results, every integer of the ledger's
    metrics, and a raw text search of every 6-digit number in the ledger lines (M92's own events excluded)."""
    m75 = bind().m75mod()
    m75.SCAN_SKIP = ('m92_',)
    ev = m75.evidence_scan(SCAN_BLOCKS)
    fr = m75.evidence_scan(SCAN_BLOCKS, root=HERE / 'fanout' / 'results')
    txt = [int(x) for line in LEDGER.read_text().splitlines()
           if not str(json.loads(line).get('intervention', '')).startswith(TASK_ID)
           for x in re.findall(r'(?<![\d.])\d{6}(?![\d.])', line) if SCAN_BLOCKS[0][0] <= int(x) <= SCAN_BLOCKS[0][1]]
    ok = ev['played_overlaps'] == 0 and fr['played_overlaps'] == 0 and ev['ledger_seed_key_hits'] == 0 and not txt
    return {'blocks': SCAN_BLOCKS, 'rollout_blocks': {str(p): [BLOCK92[p], BLOCK92[p] + BLOCK_WIDTH92 - 1]
                                                      for p in PARENTS},
            'val': {k: [v[2][0], v[2][-1]] for k, v in VAL92.items()},
            'evidence': ev, 'fanout_results': fr, 'ledger_text_hits': txt, 'pass': bool(ok)}


def _seg_caps(steps_rows):
    seg = {}
    for r in steps_rows:
        seg[r['ep']] = max(seg.get(r['ep'], -1), int(r['k']))
    return seg


def cmd_checks(a):
    """Step 0 + checks before the preregistration (local): pins, seed scan, seed audit, sha256 gates (PARENT, CONTROL),
    the window restore of lineage 48500 (indices 64-71, digest-checked) and one full-length smoke Stage 3 phase
    (index 72, 25,088 decisions, M61 smoke block) of the M92 phase child from the restored state: the EnvConfig record
    shows max_frames 20,000; decisions with episode step k >= 10,000 occur under the shield (premise; else stop);
    their v3.1 labels are valid actions and equal the labels npz; shield consistency OK."""
    import numpy as np
    import m57_death_anatomy as m57
    m90 = m90mod()
    m87 = bind()
    m75 = m87.apply87()
    m61, m67 = m75.m61, m75.m67
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, 240_000)
    bud.write()
    R = m75.Run(a)
    rec = {'m90_sha256': sha256(HERE / 'm90_scale_distill.py'), 'm87_sha256': sha256(HERE / 'm87_shield_distill.py'),
           'm75_sha256': sha256(HERE / 'm75_scale_ppo.py'), 'tti_shield_sha256': sha256(HERE / 'tti_shield.py'),
           'seed_audit': m61.seed_audit(), 'blocks': {str(q): list(m61.block_of(q)) for q in PARENTS},
           'torch_seed_offset': m67.TORCH_SEED_OFFSET, 'train_cap_default': {str(k): v for k, v in m61.TRAIN_CAP.items()},
           'parent_index71': {str(q): parent_model(q)[1] for q in PARENTS},
           'ctrl_index89': {str(q): ctrl_model(q)[1] for q in PARENTS}, 'seed_scan': seed_scan()}
    p = PARENTS[0]
    w = m90.prepare(a, R, bud, p, rec)
    if w is None:
        m87._wj(out / 'checks.json', rec)
        sys.exit('window restore failed')
    cdir = out / 'smoke'
    if not (cdir / 'steps' / f'phase{LO}.steps.jsonl.gz').exists():
        cmd = ME + ['phase', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(p),
                    '--phase', str(LO), '--work-dir', str(w), '--cdir', str(cdir), '--buffer-dir', str(w / 'rebuild'),
                    '--arm', 'shield', '--smoke-stage', '3', '--smoke-steps', str(PHASE_DECISIONS),
                    '--smoke-warmup', '0']
        rc, _ = R.job(bud, 'smoke_shield_cap20k', PHASE_DECISIONS, cmd, str(out / 'smoke.log'), 0)
        rec['smoke_rc'] = rc
    steps = m57.read_gz(cdir / 'steps' / f'phase{LO}.steps.jsonl.gz')
    lab = np.load(cdir / 'labels' / f'phase{LO}.npz')['v31'].astype(np.int64).tolist()
    sh = json.loads((cdir / 'shield' / f'phase{LO}.json').read_text())
    cfg = json.loads((cdir / 'm92_cfg' / f'phase{LO}.json').read_text())
    seg = _seg_caps(steps)
    late = [r for r in steps if int(r['k']) >= CAP10]
    late_alive = [r for r in late if r['alive']]
    rec['smoke'] = {
        'decisions': len(steps), 'cfg': cfg, 'shield_consistency': sh,
        'segments': {str(k): v for k, v in seg.items()}, 'max_k': max(seg.values()) if seg else None,
        'decisions_k_ge_10000': len(late), 'alive_decisions_k_ge_10000': len(late_alive),
        'labels_equal_npz': lab == [r['v31'] for r in steps],
        'late_labels_valid_action': all(0 <= int(r['v31']) < 18 for r in late),
        'late_labels_mask_valid_alive': sum(1 for r in late_alive if r.get('label_mask_valid')),
        'seeds': sorted({r['ep'] for r in steps})}
    rec['premise_true'] = bool(late_alive)
    rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
    rec['pass'] = bool(rec['window']['ok'] and sh['ok'] and len(steps) == PHASE_DECISIONS and rec['seed_scan']['pass']
                       and cfg['max_frames'] == S3_TRAIN_CAP and cfg['stage'] == 3 and rec['premise_true']
                       and rec['smoke']['labels_equal_npz'] and rec['smoke']['late_labels_valid_action'])
    m87._wj(out / 'checks.json', rec)
    print(json.dumps({k: rec[k] for k in ('pass', 'premise_true', 'decisions')}, default=str))
    print(json.dumps({k: rec['smoke'][k] for k in ('max_k', 'decisions_k_ge_10000', 'alive_decisions_k_ge_10000',
                                                   'segments')}, default=str))
    return 0 if rec['pass'] else 1


def cmd_identity(a):
    """Pipeline identity check of the CP1 / CP2 episode child before the preregistration (no new seed): CONTROL 48500
    (M90 index 89) through exactly the cmd_val_episode rebinding on two of M90's committed V episodes (M75's validation
    child at the V caps): S1 Easy 119400 (20k cap in both) -> report + every action identical; S3 Easy 119200 (V cap
    10k, here 20k) -> the first min(10,000, n) actions identical and, if the V episode ended before 10k, the report."""
    m75 = bind().m75mod()
    out = pathlib.Path(a.out_dir) / 'checks' / 'identity'
    out.mkdir(parents=True, exist_ok=True)
    mf, h = ctrl_model(48500)
    ref = M90_RESULTS / 'train-48500' / 'm90_arm_of_48500' / f'val_phase{CP1_INDEX}'
    res, dec = {}, 0
    for (blk, seed), stage in sorted(IDENTITY92.items()):
        prefix = out / f's{stage}_{seed}'
        if not _ep_done(prefix):
            rc, _ = m75.m67._run(ME + ['val-episode', '--library', a.library, '--resource-path', a.resource_path,
                                       '--model', str(mf), '--model-sha256', h, '--parent', '48500', '--who', 'ctrl',
                                       '--block', blk, '--seed', str(seed), '--out-prefix', str(prefix),
                                       '--set', 'identity'], str(prefix) + '.stderr.txt')
            if rc != 0:
                sys.exit(f'identity episode {blk} {seed} rc {rc}')
        mine = m75.read_gz(f'{prefix}.report.jsonl.gz')[0]
        theirs = m75.read_gz(ref / f's{stage}_{seed}.report.jsonl.gz')[0]
        tr = [r['movement_action'] for r in m75.read_gz(f'{prefix}.trace.jsonl.gz')]
        tr0 = [r['movement_action'] for r in m75.read_gz(ref / f's{stage}_{seed}.trace.jsonl.gz')]
        keys = ('frames', 'alive_frames', 'deaths', 'cleared', 'digest')
        full = stage == 1 or int(theirs['frames']) < CAP10
        n = len(tr0) if full else min(CAP10, len(tr0))
        res[f'{blk}_{seed}'] = {'compare': 'full' if full else f'first {n} actions (V cap 10k)',
                                'actions_identical': tr[:n] == tr0[:n] and (len(tr) == len(tr0) if full else True),
                                'report_identical': ({k: mine[k] for k in keys} == {k: theirs[k] for k in keys})
                                if full else None,
                                'decisions': int(mine['frames']), 'v_frames': int(theirs['frames']),
                                'difficulty': json.loads(pathlib.Path(f'{prefix}.difficulty.json').read_text())[
                                    'reported_difficulty_values']}
        dec += int(mine['frames'])
    res['decisions'] = dec
    res['pass'] = all(v['actions_identical'] and v['report_identical'] in (True, None)
                      for v in res.values() if isinstance(v, dict))
    bind()._wj(out / 'identity.json', res)
    print(json.dumps(res, indent=1))
    return 0 if res['pass'] else 1


def collect(job_id, results=HERE / 'fanout' / 'results'):
    return m90mod().collect(job_id, results)


def _episode_block(m75, dd, stage, seeds):
    """Per-block summary from committed episode files (m54._episodes + 20k / 10k values + deaths by class)."""
    import m54_stage3_curriculum as m54
    ep = m54._episodes(dd, stage, seeds)
    if not ep.get('complete'):
        return None
    reps = {s: m75.read_gz(dd / f's{stage}_{s}.report.jsonl.gz')[0] for s in seeds}
    fat = {}
    for s in seeds:
        for e in json.loads((dd / f's{stage}_{s}.fatal.json').read_text())['events']:
            fat[e['class']] = fat.get(e['class'], 0) + 1
    r = {'clears': ep['clears'], 'deaths': ep['deaths'], 'bombs': ep['bombs'], 'fatal_outward': ep['fatal_outward'],
         'deaths_by_class': fat, 'decisions': sum(int(reps[s]['frames']) for s in seeds),
         'difficulty': sorted({tuple(json.loads((dd / f's{stage}_{s}.difficulty.json').read_text())[
             'reported_difficulty_values']) for s in seeds})}
    if stage == 3:
        r['values_20k'] = [value20(reps[s]) for s in seeds]
        r['values_10k'] = [value10(reps[s]) for s in seeds]
        r['mean_20k'] = Fraction(sum(r['values_20k']), len(seeds))
        r['mean_10k'] = Fraction(sum(r['values_10k']), len(seeds))
    return r


def mechanism(d, p):
    """Report only: override rate per index (alive decisions), Stage 3 training segments reaching 10k / 20k, the
    EnvConfig record of every phase, shield consistency."""
    import m57_death_anatomy as m57
    sh, cfgs, s3 = {}, {}, {'segments': 0, 'reached_10k': 0, 'reached_20k': 0, 'decisions_k_ge_10000': 0}
    for j in range(LO, HI + 1):
        f = d / cand(p) / 'shield' / f'phase{j}.json'
        if f.exists():
            sh[j] = json.loads(f.read_text())
        c = d / cand(p) / 'm92_cfg' / f'phase{j}.json'
        if c.exists():
            cfgs[j] = json.loads(c.read_text())
        sf = d / cand(p) / 'steps' / f'phase{j}.steps.jsonl.gz'
        if j % 2 == 0 and sf.exists():
            rows = m57.read_gz(sf)
            seg = _seg_caps(rows)
            s3['segments'] += len(seg)
            s3['reached_10k'] += sum(1 for k in seg.values() if k >= CAP10 - 1)
            s3['reached_20k'] += sum(1 for k in seg.values() if k >= CAP20 - 1)
            s3['decisions_k_ge_10000'] += sum(1 for r in rows if int(r['k']) >= CAP10)
    caps_ok = len(cfgs) == HI - LO + 1 and all(
        c['max_frames'] == (S3_TRAIN_CAP if c['stage'] == 3 else S1_TRAIN_CAP) and c['stage'] == (3 if j % 2 == 0 else 1)
        for j, c in cfgs.items())
    return {'override_rate_alive': {str(j): round(s['override_rate_alive'], 5) for j, s in sh.items()},
            'consistency_ok': all(s['ok'] for s in sh.values()) and len(sh) == HI - LO + 1, 'phases_logged': len(sh),
            'cap_records_ok': caps_ok, 'stage3_segments': s3}


def dataset_card(results=None):
    """DATASET_CARD (strategy section 6) for the ARM's training data of indices 72..89 (committed steps logs, labels,
    shield telemetry): per phase stage, cap, states, episodes, seeds, overrides (= shield-action labels), S3 states at
    k >= 10,000."""
    import numpy as np
    import m57_death_anatomy as m57
    res = pathlib.Path(results or HERE / 'fanout' / 'results' / TRAIN_JOB)
    phases = {}
    for p in PARENTS:
        d = res / f'cp1-{p}' / cand(p)
        for j in range(LO, HI + 1):
            sf = d / 'steps' / f'phase{j}.steps.jsonl.gz'
            if not sf.exists():
                continue
            rows = m57.read_gz(sf)
            lab = np.load(d / 'labels' / f'phase{j}.npz')['v31']
            sh = json.loads((d / 'shield' / f'phase{j}.json').read_text())
            cfg = json.loads((d / 'm92_cfg' / f'phase{j}.json').read_text())
            seeds = sorted({int(r['ep']) for r in rows})
            phases[f'{p}/{j}'] = {'stage': cfg['stage'], 'max_frames': cfg['max_frames'], 'states': len(rows),
                                  'labels': int(len(lab)), 'episodes': len(seeds), 'seed_min': seeds[0],
                                  'seed_max': seeds[-1], 'alive_states': sum(1 for r in rows if r['alive']),
                                  'shield_override_labels': sh['overrides'],
                                  'states_k_ge_10000': sum(1 for r in rows if int(r['k']) >= CAP10),
                                  'steps_log_sha256': sha256(sf),
                                  'labels_npz_sha256': sha256(d / 'labels' / f'phase{j}.npz')}
    tot = lambda k, st=None: sum(v[k] for v in phases.values() if st is None or v['stage'] == st)  # noqa: E731
    return {'dataset': 'M92 ARM training rollouts + aux labels, indices 72-89, lineages 48500 / 48600 / 48700',
            'task': TASK_ID, 'source': f'fanout/results/{TRAIN_JOB}/cp1-<p>/{cand("<p>")}/{{steps,labels,shield}}',
            'generator': 'M90 phase process (M87 ARM recipe: shielded rollouts, h* = 30) with m61.TRAIN_CAP[3] = 20,000',
            'labels': 'v3.1 (Stage 3) / v3-m3 (Stage 1) teacher label of the current snapshot; on a shield override '
                      'the executed shield action (aux label). Labels are teacher / shield actions, not oracle-checked.',
            'seeds': {str(p): [BLOCK92[p], BLOCK92[p] + BLOCK_WIDTH92 - 1] for p in PARENTS},
            'difficulty': {'stage3': 'Easy (1)', 'stage1': 'Normal (2)'},
            'phases': phases, 'n_phases': len(phases), 'states_total': tot('states'),
            'states_stage3': tot('states', 3), 'states_stage1': tot('states', 1),
            'stage3_states_k_ge_10000': tot('states_k_ge_10000', 3),
            'shield_override_labels': tot('shield_override_labels'),
            'known_biases': ['on-policy states of one lineage chain each (not i.i.d.)',
                             'Stage 3 states past 10k appear only in episodes that survive 10k under the shield',
                             'shield labels exist only where the shield overrode the sampled action'],
            'use': 'training of the M92 ARM only (FIFO aux buffer 200k); never evaluation'}


def cp1_compute(results=None):
    m75 = bind().m75mod()
    res = pathlib.Path(results or HERE / 'fanout' / 'results' / TRAIN_JOB)
    vals, rep, mech, dec, integ = {w: {} for w in WHO}, {}, {}, 0, {'difficulty_ok': True, 'fatal_outward': 0}
    for p in PARENTS:
        d = res / f'cp1-{p}'
        b = d / 'train' / f'budget_{p}.json'
        dec += sum(json.loads(b.read_text())['charged'].values()) if b.exists() else 0
        st = json.loads((d / cand(p) / f'cp1_state_phase{CP1_INDEX}.json').read_text())
        if st['model_sha256'] != sha256(d / cand(p) / f'cp1_model_phase{CP1_INDEX}.pt'):
            sys.exit(f'index-89 model sha256 mismatch ({p})')
        for who in WHO:
            r = {}
            for blk, (stage, diff, seeds) in VAL92.items():
                x = _episode_block(m75, d / who_dir(p, who) / f'val_phase{CP1_INDEX}' / blk, stage, seeds)
                if x is None:
                    return {'verdict': 'INCOMPLETE', 'decisions': dec, 'missing': [p, who, blk]}
                integ['difficulty_ok'] &= x['difficulty'] == [(diff,)]
                integ['fatal_outward'] += x['fatal_outward'] or 0
                r[blk] = x
            rep.setdefault(str(p), {})[who] = r
            vals[who][p] = {'s3_values': r['s3e']['values_20k'], 'n_clears': r['s1n']['clears'],
                            'e_clears': r['s1e']['clears'],
                            'bombs': r['s3e']['bombs'] + r['s1n']['bombs'] + r['s1e']['bombs']}
        mech[str(p)] = mechanism(d, p)
    rule = cp1_rule(vals)
    verdict = ('PASS' if rule['pass'] else 'FAIL') if integ['difficulty_ok'] and all(
        m['cap_records_ok'] and m['consistency_ok'] for m in mech.values()) else 'INFRA_FAIL'
    s3 = {w: {'clears': sum(rep[str(p)][w]['s3e']['clears'] for p in PARENTS),
              'deaths': sum(rep[str(p)][w]['s3e']['deaths'] for p in PARENTS),
              'mean_20k': rule['s3_arm_mean_20k'][w],
              'mean_10k': sum(rep[str(p)][w]['s3e']['mean_10k'] for p in PARENTS) / 3} for w in WHO}
    return {'verdict': verdict, 'rule': rule, 'stage3_summary': s3, 'episodes': rep, 'mechanism': mech,
            'integrity': integ, 'decisions': dec}


def cp2_compute(results=None):
    m75 = bind().m75mod()
    res = pathlib.Path(results or HERE / 'fanout' / 'results' / CP2_JOB)
    arm, rep, combo, ctrl, dec, integ = {}, {}, {}, {}, 0, {'difficulty_ok': True, 'fatal_outward': 0}
    for p in PARENTS:
        d = res / f'cp2-{p}'
        b = d / 'cp2' / f'budget_{p}.json'
        dec += sum(json.loads(b.read_text())['charged'].values()) if b.exists() else 0
        r = {}
        for blk, (stage, diff, seeds) in DEV92.items():
            x = _episode_block(m75, dev_prefix(d, p, 'arm', blk, 0).parent, stage, seeds)
            if x is None:
                return {'verdict': 'INCOMPLETE', 'decisions': dec, 'missing': [p, blk]}
            integ['difficulty_ok'] &= x['difficulty'] == [(diff,)]
            integ['fatal_outward'] += x['fatal_outward'] or 0
            r[blk] = x
        rep[str(p)] = r
        arm[p] = {'s3_values': r['s3e']['values_20k'], 'n_clears': r['s1n']['clears'], 'e_clears': r['s1e']['clears'],
                  'e_deaths': r['s1e']['deaths'], 'bombs': sum(r[k]['bombs'] for k in r)}
        ctd = dev_prefix(d, p, 'ctrl', 's3e', 0).parent
        x = _episode_block(m75, ctd, 3, DEV_SEEDS) if ctd.exists() else None
        if x is not None:
            integ['difficulty_ok'] &= x['difficulty'] == [(1,)]
            ctrl[str(p)] = x
        cdd = dev_prefix(d, p, 'combo', 's3e', 0).parent
        js = [json.loads(f.read_text()) for f in sorted(cdd.glob('s3_*.json'))] if cdd.exists() else []
        if js:
            combo[str(p)] = {'episodes': len(js), 'clears': sum(1 for j in js if j['report'].get('cleared')),
                             'mean_20k': Fraction(sum(value20(j['report']) for j in js), len(js)),
                             'deaths': sum(int(j['report'].get('deaths', 0)) for j in js),
                             'override_rate': Fraction(sum(j['overrides'] for j in js),
                                                       max(1, sum(j['decisions'] for j in js)))}
    rule = cp2_rule(arm)
    verdict = rule['verdict'] if integ['difficulty_ok'] else 'INFRA_FAIL'
    s3 = {'clears': sum(rep[str(p)]['s3e']['clears'] for p in PARENTS),
          'deaths': sum(rep[str(p)]['s3e']['deaths'] for p in PARENTS), 'mean_20k': rule['s3_arm_mean_20k'],
          'mean_10k': sum(rep[str(p)]['s3e']['mean_10k'] for p in PARENTS) / 3}
    if len(combo) == 3 and all(c['episodes'] == 16 for c in combo.values()):
        s3['combo92'] = {'clears': sum(c['clears'] for c in combo.values()),
                         'mean_20k': sum(c['mean_20k'] for c in combo.values()) / 3}
    if len(ctrl) == 3:          # Amendment B, report only: CONTROL (M90 index 89) on dev S3 Easy 20k
        s3['ctrl_dev_report'] = {'mean_20k': arm_mean({p: ctrl[str(p)]['values_20k'] for p in PARENTS}),
                                 'mean_10k': sum(ctrl[str(p)]['mean_10k'] for p in PARENTS) / 3,
                                 'clears': sum(ctrl[str(p)]['clears'] for p in PARENTS),
                                 'deaths': sum(ctrl[str(p)]['deaths'] for p in PARENTS),
                                 'bombs': sum(ctrl[str(p)]['bombs'] for p in PARENTS)}
        s3['ctrl_dev_report']['ratio_arm_ctrl'] = rule['s3_arm_mean_20k'] / s3['ctrl_dev_report']['mean_20k']
    return {'verdict': verdict, 'rule': rule, 'stage3_summary': s3, 'episodes': rep, 'combo92': combo,
            'ctrl_dev_report': ctrl, 'integrity': integ, 'decisions': dec}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'phase':
        return cmd_phase(argv)
    if argv and argv[0] == 'restore':
        return cmd_restore(argv)
    if argv and argv[0] == 'val-episode':
        return cmd_val_episode(argv)
    if argv and argv[0] == 'combo-episode':
        return cmd_combo_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m92-cp1', 'm92-cp2'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=JOB_HARD_STOP if name == 'm92-cp1' else CP2_JOB_MAX)
        if name == 'm92-cp1':
            s.add_argument('--wall-limit-s', type=float, default=JOB_WALL_S)
        else:
            s.add_argument('--no-combo', action='store_true')
            s.add_argument('--no-ctrl', action='store_true')
    for name in ('checks', 'identity'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--work-dir', default='/tmp/m92_work')
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--nproc', type=int, default=2)
    sub.add_parser('seed-scan')
    for name, job in (('cp1-compute', TRAIN_JOB), ('cp2-compute', CP2_JOB)):
        s = sub.add_parser(name)
        s.add_argument('--job-id', default=job)
        s.add_argument('--out-dir', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode == 'm92-cp1':
        if a.hard_stop > JOB_HARD_STOP:
            sys.exit('per-job hard stop above the CP1 line / 3')
        return cmd_runner_cp1(a)
    if a.mode == 'm92-cp2':
        return cmd_runner_cp2(a)
    if a.mode == 'checks':
        return cmd_checks(a)
    if a.mode == 'identity':
        return cmd_identity(a)
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps({k: r[k] for k in ('pass', 'ledger_text_hits')} | {
            'evidence_files': r['evidence']['files_scanned'], 'results_files': r['fanout_results']['files_scanned'],
            'played': r['evidence']['played_overlaps'] + r['fanout_results']['played_overlaps']}))
        return 0 if r['pass'] else 1
    if a.mode in ('cp1-compute', 'cp2-compute'):
        runners = collect(a.job_id)
        r = (cp1_compute if a.mode == 'cp1-compute' else cp2_compute)(HERE / 'fanout' / 'results' / a.job_id)
        r['runners'] = runners
        name = 'cp1' if a.mode == 'cp1-compute' else 'cp2'
        bind()._wj(pathlib.Path(a.out_dir) / name / f'{name}.json', r)
        if name == 'cp1' and r.get('verdict') != 'INCOMPLETE':
            bind()._wj(pathlib.Path(a.out_dir) / 'DATASET_CARD.json', dataset_card(HERE / 'fanout' / 'results' /
                                                                                   a.job_id))
        print(json.dumps({k: r.get(k) for k in ('verdict', 'decisions', 'integrity')}, default=str))
        print(json.dumps(r.get('rule'), default=str, indent=1))
        print(json.dumps(r.get('stage3_summary'), default=str, indent=1))
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
