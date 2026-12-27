#!/usr/bin/env python3
"""M139 (LONG, lane A): Hard exposure for the late-stage base -- TRAINING driver (the evaluation is m139_hard_eval.py).

Brief claude/taisei-rsi-worker-brief-20261215.md lane A 2 (supervisor Cycle 99).
H139: continuing LATE-107 for 18 phases with Stage 3 Hard and Stage 4 Hard phases raises the frontier stack (M121 ARM:
model + learned Bomb head + comb fork) on S3H + S4H.

THIN WRAPPER over the pinned M111 driver (m111_late_exposure.py f180d4f7..., never edited) and through it the pinned
m106 / m90 / m87 / m75 / m67 / m61 phase process; the chain plumbing (restore child, prepare, identity comparison,
learned-only val child) is the pinned M114 driver's code (m114_mix_curriculum.py, never edited) with its SOURCE rebound
from M110 HN to M111 LATE (constants / accessors only: `wire114`).
  * LATEH = LATE-107 per lineage (M111's committed cp2_model_phase107.pt, model + Adam; gate: sha == M115's LATE_SHA ==
    state == M111 runner manifest; read only) continued on indices 108..125 with M111's ARM-L stack = the M106 ARM-B
    recipe byte for byte (m106.install106('bomb'): S30F v1-fork rollouts + M98 rule Bombs, aux movement label = the S30F
    action on overrides, rule-Bomb skill labels, skill aux CE on a FIFO 200k). ONE change = the schedule, j mod 6:
        0 S3 Hard, 1 S5 Easy, 2 S3 Easy, 3 S4 Hard, 4 S3 Hard, 5 S6 Easy
    (S3 share 1/2 as M111; over 108..125: S3H 6, S3E / S4H / S5E / S6E 3 each). Constants rebound: m75.stage_of,
    m61.STAGE_OF_PHASE, m67.STAGE_DIFF of the one stage a phase process trains, m61.N_PHASES 108 -> 126 (as M114: the
    recipe's index range ends at 107), m61.TRAIN_CAP[4] = 10,000 (= S5 / S6 in M111 and the recipe's S3 cap), rollout
    blocks, names, index range, budget. Smoke phases (step 0, never
    counted) use M61's own smoke block 47900-47999: the pinned torch_ppo refuses any other smoke seed base.
  * Labels: Stage 3 (Easy and Hard) = the recipe's v3.1 path (as M110's S3 Normal phases); Stage 4 = the recipe's
    non-Stage-3 path v3-m3 (as M111 treats S5 / S6); both replaced by the S30F action on overrides.
  * FIFO windows (movement aux and skill aux) at index 108 = LATE's own indices 100..107 by digest-checked replay of
    M111's committed steps logs with the committed Bomb-env steps (M114's restore child with M111's source).
Modes: phase / restore / val-episode (children), m139-checks (step 0, training part), m139-train (runner entries),
  train-report / dataset-card (worker side).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import sys
import time
import types

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

TASK_ID, EXPERIMENT = 'M139', 'E45hardexposure'
PREREG_MARK = 'M139 preregistration'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm139_hard_exposure_20261215'
RESULTS = HERE / 'fanout' / 'results'
M111_SHA256 = 'f180d4f7628447a1c9b187f8cff41998c510de62832a77a344156932ad8cfa98'
M114_SHA256 = '3f34fcd67d4421c6b227a91b410c062b804c7817d43b4472e451d4f29a09e540'
M106_SHA256 = '2e6ad936b57a602e35009a0909b329dcf4099f0a8b20a2f007bde04bdf6d785c'
M109_SHA256 = 'c3e08e47cffcb288d099d44f98c8f1243ac4b7ad3fb4a40a30d88ea4d913f13d'
# M111 index-107 models (= m115.LATE_SHA; tested)
LATE_SHA = {48500: '4672d401da24900f560e380c3ed217a8ae9b18dce06329b071ae3fc9d4e9c65f',
            48600: '8995cd246ec3429c68a5a1c570a76c2e78f79ca4a00d4d45b9b9c879807d472a',
            48700: 'c3298e4a6ad21c7211be3ee3ab946e032c1c386ee414a71b2db5495b7896ca13'}
M111_JOB, M106_JOB = 'm111-cp1-20261212', 'm106-cp1-20261211'
PARENTS = [48500, 48600, 48700]
WHO = ('mix', 'ref')                                  # M114's names of the trained chain / frozen parent (its val child)
START, LO, HI = 107, 108, 125
N_PHASES139 = HI + 1                                  # 126 (the recipe's m61.N_PHASES is 108)
EASY, NORMAL, HARD = 1, 2, 3
DEFAULT_STAGE_DIFF = {3: EASY, 1: NORMAL}             # m67.STAGE_DIFF of the recipe
SCHEDULE = {0: (3, HARD), 1: (5, EASY), 2: (3, EASY), 3: (4, HARD), 4: (3, HARD), 5: (6, EASY)}   # j mod 6 (brief)
CAP10_STAGES = (4, 5, 6)
NEW_STAGE_TRAIN_CAP = 10_000
CAP20 = 20_000
BLOCK139 = {48500: 159000, 48600: 159200, 48700: 159400}
BLOCK_WIDTH139 = 200
LANE_A139 = (159000, 159999)
RESERVED = (159600, 159999)                           # validation + pipeline + smoke: never a rollout seed
SMOKE_BLOCK139 = (47900, 47999)                       # = m61.SMOKE_BLOCK (checked); torch_ppo accepts only 47xxx here
PIPELINE_LEARNED = 159997                             # learned-only val-child pipeline (S3 Easy)
VAL_FORGET = {'s3e': (3, EASY, [159800, 159801, 159802, 159803], CAP20)}   # report only (learned-only S3 Easy)
SMOKE_STEPS = 12_288
SMOKES = ((3, HARD), (4, HARD))
# step 0: M111's OWN phase child on indices 99 / 100 of 48600 from the committed index-98 state (window 91..98 restored by
# this driver); index 100's committed rollouts are sampled from the index-99 model, so they verify the index-99 update
IDENTITY_TRAIN = (48600, (99, 100))
PHASE_DECISIONS = 25_088
WINDOW_DECISIONS = 8 * PHASE_DECISIONS                # 200,704
TRAIN_DECISIONS = (HI - LO + 1) * PHASE_DECISIONS     # 451,584
EPW20 = CAP20 + 15
FORGET_WORST = 2 * 4 * EPW20                          # 160,120
TRAIN_JOB_STOP = 813_000                              # worst 200,704 + 451,584 + 160,120 = 812,408
CHECKS_STOP = 520_000                                 # 2 windows + 2 phases + 2 smokes + 1 episode = 496,175
SMOKE_PART_STOP = 226_000                             # --part smoke: 1 window + 2 smokes = 225,280
JOB_WALL_S = 4.75 * 3600
JOBS = {'checks': 'm139-step0-20261215', 'train': 'm139-train-20261215'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def cand(p, who='mix'):
    return {'mix': f'm139_lateh_of_{p}', 'ref': f'm139_late107_of_{p}'}[who]


# ------------------------------------------------------------------ pure rules (tested)
def lateh_sd(j):
    """(stage, difficulty) of LATEH index j in 108..125: SCHEDULE[j mod 6]."""
    if not LO <= j <= HI:
        raise ValueError('M139 trains indices 108..125')
    return SCHEDULE[j % 6]


def late_sd(j):
    """(stage, difficulty) of M111's ARM-L index j in 90..107 (its committed schedule; tested against its records)."""
    if not 90 <= j <= START:
        raise ValueError('M111 ARM-L indices are 90..107')
    return {0: (3, EASY), 1: (5, EASY), 2: (1, NORMAL), 3: (3, EASY), 4: (6, EASY), 5: (3, EASY)}[j % 6]


def _ledger_events():
    if not LEDGER.exists():
        return []
    return [json.loads(line) for line in LEDGER.read_text().splitlines() if line.strip()]


def prereg_id(events=None):
    for e in (_ledger_events() if events is None else events):
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK):
            return e['event_id']
    return None


def checks_passed(out_dir=None):
    """Step 0 = three committed records: train (windows, identity of the training child, learned-only pipeline), smoke
    (S3 / S4 Hard smoke phases) and eval (m139_hard_eval.py)."""
    d = pathlib.Path(out_dir or OUT_DIR) / 'checks'
    rec = {}
    for k in ('train', 'smoke', 'eval'):
        f = d / k / 'checks.json'
        if not f.exists():
            return False
        rec[k] = json.loads(f.read_text())
    return bool(train_part_ok(rec['train']) and smoke_part_ok(rec['smoke']) and rec['eval'].get('pass') is True)


def train_part_ok(r):
    ident = r.get('identity_train') or {}
    pl = r.get('pipeline_learned') or {}
    return bool((r.get('window') or {}).get('ok') and (r.get('window_at_98') or {}).get('ok') and sorted(ident) == ['100', '99']
                and all(ident[k].get(x) for k in ident for x in ('steps_identical', 'labels_identical', 'skill_rows_identical',
                                                                 'bomb_record_identical', 'skill_summary_identical'))
                and r.get('n_phases') == N_PHASES139 and pl.get('difficulty') == [EASY] and pl.get('stage_ids') == [3])


def smoke_part_ok(r):
    return bool((r.get('window') or {}).get('ok') and r.get('n_phases') == N_PHASES139
                and all((r.get('smoke') or {}).get(f's{s}', {}).get('pass') is True for s, _ in SMOKES))


# ------------------------------------------------------------------ wiring
def _pinned(name, h):
    if sha256(HERE / name) != h:
        raise SystemExit(f'{name} differs from its pin (sha256)')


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
    """M111's bind() (pins checked: M106 -> M90 -> M87 rebound), then M139's names, blocks, index range and budget; M87's
    apply87 and M90's bind / ME rebound so that re-entry comes here (M114's pattern)."""
    m111 = m111mod()
    import m90_scale_distill as m90
    if not hasattr(m111, '_m139_orig_bind'):
        m111._m139_orig_bind = m111.bind
    m111._STATE['identity'] = False
    m87 = m111._m139_orig_bind()
    m87.TASK_ID, m87.EXPERIMENT, m87.PREREG_MARK = TASK_ID, EXPERIMENT, PREREG_MARK
    m87.prereg_id = prereg_id
    m87.OUT_DIR = OUT_DIR
    m87.BLOCK87, m87.BLOCK_WIDTH87, m87.LANE_B = dict(BLOCK139), BLOCK_WIDTH139, LANE_A139
    m87.START, m87.LO, m87.HI = START, LO, HI
    m87.ME = list(ME)
    m87.M87_BUDGET = 16_000_000
    m87.apply87 = apply139
    m90.bind, m90.ME = bind, list(ME)
    return m87


def apply139():
    """M111's apply111 (M106 recipe + ARM-L schedule through 107), then the LATEH schedule for 108..125, N_PHASES 126,
    the difficulty of the one stage this phase process trains (smoke: the smoke's), TRAIN_CAP 10k for Stage 4 (as 5 / 6),
    and the M139 reserved range (forbidden for rollouts)."""
    m111 = m111mod()
    m75 = m111.apply111()
    m61, m67 = m75.m61, m75.m67
    base = m75._m111_base_stage_of
    m75.stage_of = lambda j: m111.stage111(j, base) if j <= START else lateh_sd(j)[0]
    m61.N_PHASES = N_PHASES139
    m61.STAGE_OF_PHASE = [m75.stage_of(j) for j in range(N_PHASES139)]
    for s in CAP10_STAGES:
        m61.TRAIN_CAP[s] = NEW_STAGE_TRAIN_CAP
    if tuple(m61.SMOKE_BLOCK) != SMOKE_BLOCK139:
        raise SystemExit('unexpected M61 smoke block')
    m67.STAGE_DIFF.clear()
    m67.STAGE_DIFF.update(DEFAULT_STAGE_DIFF)
    if _STATE['smoke'] is not None:
        s, d = _STATE['smoke']
        m67.STAGE_DIFF[s] = d
    elif _STATE['j'] is not None and _STATE['j'] > START:
        s, d = lateh_sd(_STATE['j'])
        m67.STAGE_DIFF[s] = d
    if RESERVED not in m61.FORBIDDEN_RANGES:
        m61.FORBIDDEN_RANGES = list(m61.FORBIDDEN_RANGES) + [RESERVED]
    m61.seed_audit()
    return m75


# ------------------------------------------------------------------ models (fail-closed gates)
def late_src(p):
    return RESULTS / M111_JOB / f'cp1-{p}' / f'm111_late_of_{p}'


def late_model(p, index=START):
    """M111 ARM-L's committed index-98 / 107 model (m111.committed_late: file == state == manifest; 107 == LATE_SHA)."""
    mf, h = m111mod().committed_late(p, index)
    if index == START and h != LATE_SHA[p]:
        raise SystemExit(f'LATE-107 sha256 gate failed for {p}')
    return mf, h


def job_model(model, index=HI):
    """LATEH-125 inside a runner job: file == the cp1_state_phase125.json next to it, in an m139_lateh_of_<p> dir."""
    mf = pathlib.Path(model)
    st = json.loads((mf.parent / f'cp1_state_phase{HI}.json').read_text())
    h = sha256(mf)
    if mf.name != f'cp1_model_phase{HI}.pt' or st.get('phase') != HI or h != st['model_sha256'] or \
            not mf.parent.name.startswith('m139_lateh_of_'):
        raise SystemExit('M139 LATEH index-125 gate failed (job-local model)')
    return mf, h


def lateh_path(p, results=RESULTS):
    return pathlib.Path(results) / JOBS['train'] / f'train-{p}' / cand(p) / f'cp1_model_phase{HI}.pt'


def lateh_committed_sha(p, results=RESULTS):
    """LATEH-125's sha from the committed training outputs: state == runner manifest (else None)."""
    mf = lateh_path(p, results)
    sf, man_f = mf.parent / f'cp1_state_phase{HI}.json', mf.parents[1] / 'SHA256SUMS'
    if not (mf.exists() and sf.exists() and man_f.exists()):
        return None
    st = json.loads(sf.read_text())
    man = {rel: h for h, _, rel in (x.partition('  ') for x in man_f.read_text().splitlines())}
    h = man.get(f'{cand(p)}/cp1_model_phase{HI}.pt')
    return h if st.get('phase') == HI and h is not None and st.get('model_sha256') == h else None


def wire114():
    """The pinned M114 driver with its source rebound from M110 HN to M111 LATE and its names / constants to M139's; its
    code (cmd_restore, prepare, identity_phase, val child, mechanism report) is used unchanged."""
    _pinned('m114_mix_curriculum.py', M114_SHA256)
    import m114_mix_curriculum as m114
    m111 = m111mod()
    src = types.SimpleNamespace(BLOCK110=dict(m111.BLOCK111), BLOCK_WIDTH110=m111.BLOCK_WIDTH111)
    for k, v in dict(TASK_ID=TASK_ID, EXPERIMENT=EXPERIMENT, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, LO=LO, HI=HI,
                     CP1_INDEX=HI, ME=list(ME), bind=bind, cand=cand, hn_src=late_src, hn_sd=late_sd, hn_model=late_model,
                     m110mod=lambda: src, job_model=job_model, prereg_id=prereg_id, mix_sd=lateh_sd,
                     VAL114=VAL_FORGET, PIPELINE_SEEDS=[PIPELINE_LEARNED], IDENTITY_TRAIN=IDENTITY_TRAIN).items():
        if not hasattr(m114, k):
            raise SystemExit(f'm114 has no {k}')
        setattr(m114, k, v)
    return m114


# ------------------------------------------------------------------ children
def cmd_phase(argv):
    """--arm mix: one LATEH phase (108..125, after the preregistration; or a step-0 smoke phase S3 / S4 Hard).
    --arm hn --identity (M114's identity command line): M111's OWN pinned phase child unchanged (m111.cmd_phase --arm late;
    its blocks, schedule and preregistration), indices 99 / 100 of 48600 only."""
    m114 = wire114()
    argv = list(argv)
    arm = m114._pop(argv, '--arm')
    identity = bool(m114._pop(argv, '--identity', flag=True))
    j = int(argv[argv.index('--phase') + 1])
    p = int(argv[argv.index('--parent') + 1])
    if identity:
        if arm != 'hn' or p != IDENTITY_TRAIN[0] or j not in IDENTITY_TRAIN[1]:
            sys.exit('identity: M111 wiring, indices 99-100 of lineage 48600 only')
        return m111mod().cmd_phase(argv + ['--arm', 'late'])
    if arm != 'mix':
        sys.exit('--arm mix (or hn with --identity)')
    smoke_diff = m114._pop(argv, '--smoke-difficulty')
    _STATE['j'] = j
    if '--smoke-stage' in argv:
        s = int(argv[argv.index('--smoke-stage') + 1])
        if smoke_diff is None or (s, int(smoke_diff)) not in SMOKES or j != LO:
            sys.exit('smoke: S3 / S4 Hard at index 108 only')
        _STATE['smoke'] = (s, int(smoke_diff))
        m109 = m109mod()
        m109.NEW_STAGES = tuple(CAP10_STAGES)            # parser choices only (m61's --smoke-stage)
        m109.widen_smoke_choices()
    m106 = m106mod()
    m87 = bind()
    if _STATE['smoke']:
        m87.prereg_id = lambda: 'checks'                 # step 0 only: smoke phases (never counted)
    else:
        if prereg_id() is None:
            sys.exit('M139 training phases need the M139 preregistration in the ledger')
        if not checks_passed():
            sys.exit('M139 training phases need the passing step-0 checks')
        if not LO <= j <= HI:
            sys.exit('M139 trains indices 108-125 only')
    m106.install106('bomb', p, j, argv[argv.index('--work-dir') + 1], argv[argv.index('--cdir') + 1])
    return m87.cmd_phase(argv + ['--arm', 'ctrl'])      # M87's own S30 shield is NOT installed ('ctrl' path), as M111


# ------------------------------------------------------------------ runner: step-0 training checks
def smoke_result(m111, m61, cdir, s, diff):
    """M114's smoke acceptance: stage / difficulty at every state, label rows, rule-Bomb labels, seeds."""
    import numpy as np
    import m114_mix_curriculum as m114
    f = cdir / 'steps' / f'phase{LO}.steps.jsonl.gz'
    if not f.exists() or not (cdir / 'skill' / f'phase{LO}.json').exists():
        return {'pass': False, 'failed': 'no outputs'}
    steps = m114.read_gz(f)
    dif, sk, brec = (json.loads((cdir / k / f'phase{LO}.json').read_text()) for k in ('difficulty', 'skill', 'bomb'))
    lc = m111.smoke_label_check(np.load(cdir / 'skill' / f'phase{LO}.labels.npz')['skill'], brec)
    r = {'decisions': len(steps), 'stage_rows': sorted({x['stage'] for x in steps}),
         'episodes': sorted({x['ep'] for x in steps}),
         'label_mask_valid_share': sum(1 for x in steps if x['label_mask_valid']) / len(steps),
         'alive_share': sum(1 for x in steps if x['alive']) / len(steps),
         'difficulty_check': {k: dif.get(k) for k in ('stage', 'configured_difficulty', 'resets',
                                                      'pre_step_states_checked', 'reported', 'stage_ids')},
         'skill': {k: sk.get(k) for k in ('ok', 'rows', 'row_mismatches', 'label_mismatches', 'overrides', 'fallbacks',
                                          'override_rate_alive', 'stage', 'max_frames', 'difficulty', 'requests',
                                          'confirmed', 'rule_bomb_labels', 'requests_bomb_masked', 'skill_buffer',
                                          'skill_buffer_pos', 'skill_buffer_parts', 'force_skill_none')},
         'bomb_steps': brec.get('bomb_steps'), 'life_losses': len(brec.get('life_losses', [])), 'label_check': lc}
    r['pass'] = bool(len(steps) == SMOKE_STEPS and r['stage_rows'] == [s] and dif.get('reported') == [diff]
                     and dif.get('stage_ids') == [s] and sk.get('difficulty') == diff and sk.get('stage') == s
                     and sk.get('max_frames') == NEW_STAGE_TRAIN_CAP
                     and dif.get('pre_step_states_checked') == SMOKE_STEPS and dif.get('resets', 0) >= 1 and sk.get('ok')
                     and sk.get('force_skill_none') is False and lc['ok']
                     and all(SMOKE_BLOCK139[0] <= e <= SMOKE_BLOCK139[1] for e in r['episodes']))
    return r


def cmd_checks(a):
    """Step 0, training part (fail closed; before the preregistration): pins; LATE-98 / LATE-107 gates; schedule; window
    restore of 48600 at 107 (100..107) and at 98 (91..98), digest-checked; identity of the training child (M111's own child,
    indices 99 / 100 of 48600 == M111's committed phases); smoke phases S3 Hard and S4 Hard at index 108; one learned-only
    S3 Easy pipeline episode of LATE-107 through the report-only val child."""
    m114 = wire114()
    m111 = m111mod()
    m87 = bind()
    m75 = m87.apply87()
    m61, m67 = m75.m61, m75.m67
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    only_smoke = a.part == 'smoke'
    bud = m67.Budget(out / 'budget.json', 0, min(int(a.hard_stop), SMOKE_PART_STOP if only_smoke else CHECKS_STOP))
    bud.write()
    R = m75.Run(a)
    p = IDENTITY_TRAIN[0]
    rec = {'task': TASK_ID, 'part': a.part, 'cpu': m75.cpu_record(),
           'pins': {f: sha256(HERE / f) for f in ('m111_late_exposure.py', 'm114_mix_curriculum.py',
                                                  'm106_learned_bomb.py', 'm109_stage_exposure.py',
                                                  'm90_scale_distill.py', 'm87_shield_distill.py', 'm75_scale_ppo.py',
                                                  'tti_shield_bomb.py', 'tti_shield_ext.py', 'm98_shield_bomb.py',
                                                  'm61_stage3_ppo.py', 'm67_v4_demo_ppo.py')},
           'late_gates': {f'{q}_{i}': late_model(q, i)[1] for q in PARENTS for i in (98, START)},
           'seed_audit': m61.seed_audit(), 'blocks': {str(q): list(m61.block_of(q)) for q in PARENTS},
           'schedule': {str(j): [m61.phase_stage(j)] + list(lateh_sd(j)) for j in range(LO, HI + 1)},
           'n_phases': m61.N_PHASES, 'train_cap': {str(k): v for k, v in m61.TRAIN_CAP.items()},
           'torch_seed_offset': m67.TORCH_SEED_OFFSET,
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')}}

    def fail(why):
        rec.update({'pass': False, 'failed': why})
        m114._wj(out / 'checks.json', rec)
        sys.exit(why)
    ws = {}
    for s, _ in SMOKES:
        ws[s] = m114.prepare(a, R, bud, p, rec, START, f'm139_smoke{s}_of_{p}')
        if ws[s] is None:
            fail('window restore (107) failed')
    wi = None if only_smoke else m114.prepare(a, R, bud, p, rec, 98, f'm139_ident_of_{p}')
    if wi is None and not only_smoke:
        fail('window restore (98) failed')
    import threading
    ident, smoke = {}, {}

    def run_ident():
        cdir = out / 'identity_train' / f'm139_ident_of_{p}'
        for j in IDENTITY_TRAIN[1]:
            ident[str(j)] = m114.identity_phase(a, R, bud, out, p, j, wi, cdir)

    def run_smoke(s, diff):
        cdir = out / 'smoke' / f'm139_smoke{s}_of_{p}'
        cmd = m114._phase_cmd(a, p, LO, ws[s], cdir, 'mix', ['--smoke-stage', str(s), '--smoke-difficulty', str(diff),
                                                             '--smoke-steps', str(SMOKE_STEPS), '--smoke-warmup', '0'])
        rc = R.job(bud, f'smoke_s{s}', SMOKE_STEPS, cmd, str(out / f'smoke_s{s}.log'), 0)[0]
        smoke[f's{s}'] = dict(smoke_result(m111, m61, cdir, s, diff), rc=rc)

    def run_pipe():
        mf, h = late_model(p)
        pre = out / 'pipeline_learned' / f'ref_s3e_{PIPELINE_LEARNED}'
        pre.parent.mkdir(parents=True, exist_ok=True)
        R.job(bud, 'pipeline_learned_s3e', EPW20, m114.episode_cmd(a, mf, h, p, 'ref', 's3e', PIPELINE_LEARNED, pre,
                                                                   'pipeline'), str(pre) + '.stderr.txt', 0, None,
              lambda rc: m114._ep_used(pre, rc, EPW20))
        rec['pipeline_learned'] = m114._episode(pre, CAP20) if m114._ep_done(pre) else {'failed': True}
    ths = [threading.Thread(target=run_smoke, args=x) for x in SMOKES]
    if not only_smoke:
        ths += [threading.Thread(target=run_ident), threading.Thread(target=run_pipe)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    rec.update(identity_train=ident, smoke=smoke)
    rec['identity_train_note'] = ('checkpoint files embed the EnvConfig library / resource paths, so their sha256 differs '
                                  'between machines; the index-99 update is verified by index 100, whose committed '
                                  'rollouts are sampled from the index-99 model')
    rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
    rec['pass'] = smoke_part_ok(rec) if only_smoke else bool(train_part_ok(rec) and smoke_part_ok(rec))
    m114._wj(out / 'checks.json', rec)
    print(json.dumps({'pass': rec['pass'], 'identity_train': ident, 'decisions': rec['decisions'],
                      'smoke': {k: {x: v.get(x) for x in ('pass', 'label_check', 'episodes', 'failed')}
                                for k, v in smoke.items()}}, default=str))
    return 0 if rec['pass'] else 1


# ------------------------------------------------------------------ runner: window + chain 108..125 + forgetting report
def cmd_train(a):
    if prereg_id() is None:
        sys.exit('M139 training needs the M139 preregistration in the ledger')
    if not checks_passed():
        sys.exit('M139 training needs the passing step-0 checks (checks/train + checks/eval)')
    m114 = wire114()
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
           'schedule': {str(j): list(lateh_sd(j)) for j in range(LO, HI + 1)},
           'pins': {'m111': M111_SHA256, 'm114': M114_SHA256, 'm106': M106_SHA256, 'm109': M109_SHA256}}
    (out / 'train').mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'train' / f'budget_{p}.json', 0, int(a.hard_stop))
    bud.write()
    R = m75.Run(a)
    w = m114.prepare(a, R, bud, p, rec)
    if w is None:
        m87._wj(out / 'train' / f'runner_{p}.json', rec)
        sys.exit('window restore failed')
    cdir = out / cand(p)
    cdir.mkdir(parents=True, exist_ok=True)
    last = START
    for j in range(LO, HI + 1):
        if time.time() - t0 > a.wall_limit_s:
            bud.note({'job': f'{cand(p)}_phase{j}', 'skipped': 'wall_limit'})
            break
        cmd = m114._phase_cmd(a, p, j, w, cdir, 'mix')
        rc, _ = R.job(bud, f'train_{cand(p)}_phase{j}', m61.PHASE, cmd, str(w / f'phase{j}.log'), 0)
        if rc != 0 or not (w / f'state_phase{j}.json').exists():
            bud.note({'job': f'{cand(p)}_phase{j}', 'stopped': 'phase failed', 'rc': rc})
            if (w / f'phase{j}.log').exists():
                shutil.copyfile(w / f'phase{j}.log', cdir / f'failed_phase{j}.log')
            break
        last = j
    r = {'last_completed_index': last, 'complete': last == HI}
    if last >= LO:
        tag = 'cp1' if last == HI else 'resume'
        st = m90._save_ckpt(w, cdir, last, tag)
        r['checkpoint'] = f'{tag}_model_phase{last}.pt'
    rec.update(chain=r, train_wall_s=round(time.time() - t0, 1))
    if r['complete'] and time.time() - t0 < a.wall_limit_s:          # report only: learned-only S3 Easy, 4 val seeds
        jobs = m114.val_jobs(R, bud, a, p, 'ref', *late_model(p), out, 1) + \
            m114.val_jobs(R, bud, a, p, 'mix', cdir / f'cp1_model_phase{HI}.pt', st['model_sha256'], out, 1)
        m75._threads(jobs)
        rec['forgetting_s3e_learned_only'] = {
            w_: {str(s): (lambda pre: m114._episode(pre, CAP20) if m114._ep_done(pre) else {'failed': True})(
                m114.ep_prefix(out, p, w_, 's3e', s, 'val', i, VAL_FORGET)) for s in VAL_FORGET['s3e'][2]}
            for w_, i in (('ref', START), ('mix', HI))}
    rec.update(finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), wall_s=round(time.time() - t0, 1),
               decisions=sum(json.loads(bud.path.read_text())['charged'].values()))
    m87._wj(out / 'train' / f'runner_{p}.json', rec)
    return 0 if r['complete'] else 1


# ------------------------------------------------------------------ worker side
def train_integrity(results=RESULTS):
    """Per lineage: runner manifest, chain complete, window digests, every phase's rows / stage / difficulty / schedule /
    rule-Bomb labels, rollout seeds inside the lineage block; pooled flag."""
    m114 = wire114()
    import m115_late_combo as m115
    out, ok = {}, True
    for p in PARENTS:
        d = pathlib.Path(results) / JOBS['train'] / f'train-{p}'
        rj = json.loads((d / 'train' / f'runner_{p}.json').read_text())
        mech = m114.phase_mechanism(d, p)
        eps = {j: sorted({x['ep'] for x in m114.read_gz(d / cand(p) / 'steps' / f'phase{j}.steps.jsonl.gz')})
               for j in mech}
        lo = BLOCK139[p]
        r = {'manifest_ok': not m115.check_manifest(d), 'chain': rj['chain'], 'window_ok': rj['window']['ok'],
             'rows_ok': all(v.get('ok') for v in mech.values()),
             'schedule_ok': len(mech) == HI - LO + 1 and all(
                 (v['stage'], v['difficulty']) == lateh_sd(j) and v.get('reported_difficulty') == [lateh_sd(j)[1]]
                 for j, v in mech.items()),
             'labels_ok': all(v.get('label_check', {}).get('ok') for v in mech.values()),
             'seeds_ok': all(lo <= e <= lo + BLOCK_WIDTH139 - 1 for v in eps.values() for e in v),
             'lateh_sha': lateh_committed_sha(p, results), 'decisions': rj['decisions'], 'cpu': rj['cpu'],
             'wall_s': rj['wall_s'], 'episodes_per_phase': {str(j): v for j, v in eps.items()},
             'mechanism': {str(j): v for j, v in mech.items()},
             'forgetting_s3e_learned_only': rj.get('forgetting_s3e_learned_only')}
        r['lateh_sha_ok'] = r['lateh_sha'] is not None and sha256(lateh_path(p, results)) == r['lateh_sha']
        r['pass'] = bool(rj['chain'].get('complete') and all(r[k] for k in (
            'manifest_ok', 'window_ok', 'rows_ok', 'schedule_ok', 'labels_ok', 'seeds_ok', 'lateh_sha_ok')))
        ok = ok and r['pass']
        out[str(p)] = r
    return {'per_lineage': out, 'pass': bool(ok), 'decisions': sum(v['decisions'] for v in out.values())}


def dataset_card(results=RESULTS):
    d = pathlib.Path(results) / JOBS['train']
    files = sorted(str(f.relative_to(HERE)) for f in d.rglob('labels/phase*.npz'))
    return {'name': 'M139 LATEH continuation training rollouts and labels', 'task': TASK_ID, 'created_by': 'lane A worker',
            'source': 'GitHub-hosted runner jobs ' + JOBS['train'], 'parents': 'M111 ARM-L index-107 (3 lineages)',
            'seeds': {'rollouts': {str(p): [BLOCK139[p], BLOCK139[p] + BLOCK_WIDTH139 - 1] for p in PARENTS}},
            'schedule': 'indices 108..125, j mod 6: 0 S3 Hard, 1 S5 Easy, 2 S3 Easy, 3 S4 Hard, 4 S3 Hard, 5 S6 Easy',
            'decisions_per_phase': PHASE_DECISIONS, 'train_cap_frames': 10_000,
            'labels': {'movement': 'v3.1 (Stage 3) / v3-m3 (Stages 4, 5, 6), replaced by the S30F action on overrides',
                       'skill': 'M98 rule: 1 on rule-Bomb decisions (request AND Bomb valid under the native mask)'},
            'aux_fifo_start': 'M111 ARM-L indices 100..107 (digest-checked replay)',
            'excluded': 'dev 42152-42167, the sealed range, val / pipeline / smoke 159600-159999',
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
        return wire114().cmd_restore(argv)
    if argv and argv[0] == 'val-episode':
        return wire114().cmd_val_episode(argv)
    if argv and argv[0] == 'm139-eval-checks':            # one fan-out spec has one entry point: same job, eval driver
        import m139_hard_eval
        return m139_hard_eval.main(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name, hs in (('m139-checks', CHECKS_STOP), ('m139-train', TRAIN_JOB_STOP)):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--parent', default=str(IDENTITY_TRAIN[0]))
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=hs)
        s.add_argument('--part', choices=['all', 'smoke'], default='all')
        s.add_argument('--wall-limit-s', type=float, default=JOB_WALL_S)
    s = sub.add_parser('train-report')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode == 'm139-checks':
        return cmd_checks(a)
    if a.mode == 'm139-train':
        if a.hard_stop > TRAIN_JOB_STOP:
            sys.exit('per-job hard stop above the line')
        return cmd_train(a)
    r = train_integrity()
    _wj(pathlib.Path(a.out_dir) / 'train' / 'train.json', r)
    _wj(pathlib.Path(a.out_dir) / 'DATASET_CARD.json', dataset_card())
    print(json.dumps({'pass': r['pass'], 'decisions': r['decisions'],
                      'per_lineage': {p: {k: v for k, v in x.items() if isinstance(v, (bool, int, float, str))}
                                      for p, x in r['per_lineage'].items()}}, indent=1))
    return 0 if r['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
