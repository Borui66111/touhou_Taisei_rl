#!/usr/bin/env python3
"""M91 (G6/G7 LONG, lane A): shielded Stage 1 Hard curriculum -> learned-only Stage 1 Hard clears.

Brief claude/taisei-rsi-worker-brief-20261210-c.md task M91 (rank 3, lane A; supervisor Cycle 55, dispatched Cycle 56).
H91: the learned policy fails Hard (0/24, M89 CP1) although the shielded agent clears 11/24; training on Hard with
shielded rollouts + shield labels (the M87 ARM recipe) produces LEARNED-ONLY Stage 1 Hard clears without losing Stage 3.

THIN WRAPPER over research/rsi/m87_shield_distill.py (lane B's file, read only, sha256 pinned) and through it the pinned
m75_scale_ppo.py -> M68 / M67 / M61 phase process (M68 CONTROL anchored PPO: lr 1e-4 with the saved Adam restored,
gamma .999, GAE .95, entropy .01, aux CE lambda 1, aux batch 64, FIFO 200k, wall mask on, skills NONE, phases
alternating Stage 3 Easy (even index) / Stage 1 (odd index)).
  * Parent: M87 ARM index-71 chain state per lineage, read only: research/rsi/fanout/results/m87-cp1b-20261210/
    cp1-<p>/m87_shield_of_<p>/cp1_model_phase71.pt (model + Adam; sha256 = cp1_state_phase71.json = the runner
    SHA256SUMS line; fail closed). FIFO window at index 72 restored as M87 / M75 CP3 do: Y of indices 0..71 from the
    committed labels (M68 0-5, M75 6-47, M87 ARM 48-71), X / M / Y of the window indices by digest-checked replay of
    M87 ARM's committed steps logs (m75 cmd_restore pointed at the M87 chain dir; every per-step digest equal; the
    labels replayed are M87's committed labels, i.e. the shield action on overridden decisions).
  * ARM (one arm, no CONTROL): indices 72..95 = the M87 ARM phase process unchanged (m87.install_shield: every
    rollout movement action passes through tti_shield.shield_action (h* = 30) on the policy's own forward input; on an
    override the shield action is executed, stored with its log-probability under the policy, and is the aux label)
    EXCEPT that every Stage 1 phase (odd index; Stage 1 Normal in M75 / M87) runs on Stage 1 HARD (difficulty 3):
    m67.STAGE_DIFF[1] = 3 in that phase process, so m67._cfg configures difficulty 3 and m67's DifficultyCheckEnv
    fails closed unless the simulator reports difficulty 3 at reset and at every pre-step state. Stage 3 Easy phases
    unchanged. Teacher labels on Hard phases = the recipe's Stage 1 teacher v3-m3 (m61.teacher_label stage 1 =
    m58.v3m3, as on M75 / M87's Normal phases), replaced by the shield action on overridden decisions (M87 rule).
  * Rollout seeds: lane A blocks 130000-130999 (48500), 131000-131999 (48600), 132000-132999 (48700) (1,000 wide: the
    m61 default width, no seed-request widening; Hard games end early, more episodes per phase), episode counter
    restarted at 0 (state_phase71 rewritten with next_episode_index 0). Torch seed of index j: 100 p + j + 9,100,000.
  * Validation (CP0 / CP1; policy only, no shield): Stage 1 Hard 20k 109400-109407, Stage 3 Easy 20k 109800-109807,
    Stage 1 Easy 20k guard 109950-109953 (per lineage). CP0 = the parent (M87 ARM index-71) on these seeds; CP1 =
    the index-83 model. CP2 = the index-95 model on dev 42152-42167 (policy only): Stage 1 Hard, Stage 3 Easy, Stage 1
    Normal, Stage 1 Easy, all 20k; COMBO (index-95 + shield h* = 30) Stage 1 Hard dev, report only (cut first).
    Episode harness = M85 / M89's (torch_ppo.evaluate, deterministic argmax, wall mask on, skills NONE, TSKILL3 v1 via
    m54._install, COMBO via m81.Capture / ShieldGuard) under M56's difficulty observer (fails closed unless
    State.difficulty equals the configured difficulty at reset and every pre-step state).
Values: episode 20k value = 20,000 if cleared, else alive frames (clear-as-cap, QA-15). 10k-truncated value (report
only) = 10,000 if the episode lasted >= 10,000 decisions, else alive frames (= M60 episode_value / m87.value10, the
rule of M75 CP3's 8,396.15 and M87's report; NOT min(alive_frames, 10,000)).
Checkpoints (brief, verbatim; readings fixed in the README before any data):
  CP0 parent index-71 NONE on the CP1 val seeds (reference).
  CP1 index 83, val (policy only): Hard 20k (24), S3 Easy 20k (24), Easy guard (12). PASS (all): ARM Hard val mean
      20k value >= 1.15 x parent's on the same seeds; ARM S3 val 20k arm mean >= 0.90 x parent's; Easy >= 10/12;
      Bombs 0.
  CP2 index 95, dev 42152-42167, policy only: Hard 20k, S3 Easy 20k, Normal 20k, Easy 20k. SUPPORTED iff learned-only
      Hard dev clears >= 8/48 AND S3 dev 20k arm mean >= 0.95 x M87 ARM-71's 8,861.31 AND Normal clears >= 38/48 AND
      Easy >= 46/48 with <= 24 deaths AND Bombs 0. FALSIFIED: CP1 FAIL or Hard dev clears < 3/48. Else INDETERMINATE.
Execution: GitHub-hosted runners (M80 fan-out, per-vendor F0'): job 1 per lineage = window restore -> CP0 val (parent)
in parallel with the chain 72..95; the CP1 val of the index-83 model starts as soon as index 83 is committed in the
job; the chain continues to 95 in the same job (no second window replay; the index-95 model is evaluated on no seed
unless CP1 passes unambiguously). Job 2 per lineage = CP2 dev episodes, only after an unambiguous CP1 measurement.

Modes: phase / restore / episode (children); m91-train / m91-dev (runner entries); scan / checks / cp01-compute /
  cp2-compute / recompute (worker side).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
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

TASK_ID, EXPERIMENT = 'M91', 'E37hard'
PREREG_MARK = 'M91 preregistration'
CP1_MARK = 'M91 CP1'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm91_hard_curriculum_20261210'
RESULTS = HERE / 'fanout' / 'results'
M87_JOB = 'm87-cp1b-20261210'
TRAIN_JOB = 'm91-train-20261210'           # job 1 spec id (results/<TRAIN_JOB>/train-<p>/)
DEV_JOB = 'm91-dev-20261210'               # job 2 spec id (results/<DEV_JOB>/dev-<p>/)
M87_RES = RESULTS / M87_JOB
M75_DIR = HERE / 'evidence' / 'm75_scale_ppo_20261209'
PINS = {'m87_shield_distill.py': '285a086b6bbf1143a6ddc4e00d0c3337b3972a8ee484d927c3d890f2df1affac',
        'm75_scale_ppo.py': '934813a30c94c715c949ab7ea65b317cc44a805ef41ce26081f55eb9be54fa72',
        'tti_shield.py': '1ceaa6d46690fd9d2448f484c836268509b892a1388c30b9eafadb419f055ccd',
        'm81_tti_shield.py': 'ac5913c9b63656b18f6237b7eb5bbc184b5e2224f9942ed30586583d14450ea0',
        'm56_normal_gate.py': '7cfff7599295c0401f3e1ee7f5d279164fccb5264a2791b13fd028a74698f00b',
        'm54_stage3_curriculum.py': 'a9aba71e082da90a58985b7e917cef7770e00c7fe813180b87707b0da7d0d718'}
PARENTS = [48500, 48600, 48700]
START, LO, CP1_IDX, HI = 71, 72, 83, 95
H_STAR = 30
EASY, NORMAL, HARD = 1, 2, 3
BLOCK91 = {48500: 130000, 48600: 131000, 48700: 132000}
BLOCK87 = {48500: 119500, 48600: 119600, 48700: 119700}         # M87's played 100-seed blocks (window replay check)
LANE_A = [(104000, 109999), (130000, 139999)]
TORCH_SEED_OFFSET91 = 9_100_000
M91_FORBIDDEN_ADDED = [(109400, 109999), (119200, 119999)]   # no training seed in M91's val area / M87-M90 val
VAL91 = {'s1h': (1, HARD, list(range(109400, 109408))),
         's3e': (3, EASY, list(range(109800, 109808))),
         's1e': (1, EASY, list(range(109950, 109954)))}
DEV_SEEDS = list(range(42152, 42168))
DEV91 = {'s1h': (1, HARD, DEV_SEEDS), 's3e': (3, EASY, DEV_SEEDS), 's1n': (1, NORMAL, DEV_SEEDS),
         's1e': (1, EASY, DEV_SEEDS)}
CHECK_SEED = 133500                       # lane-A pipeline check (Hard, parent, NONE)
SMOKE_SEEDS = (47900, 47999)              # m61.SMOKE_BLOCK (shared smoke block; smoke phases only)
# harness identity checks on committed episodes (parent, which, block, seed, arm): M75 V (Intel) and M85 CP1 COMBO of
# lineage 48600 (Intel 8573C; per-vendor determinism F0': the same check vs lineage 48500's AMD 7763 episode diverged
# at decision 8,580 -- a shield alternative between near-equal logits -- disclosed in checks.json)
IDENTITY = {(48500, 'm75_107', 's1e', 107200, 'none'), (48600, 'm75_107', 's3e', 108000, 'combo'),
            (48500, 'm75_107', 's3e', 108000, 'combo')}
SEALED = range(43000, 43100)
CAP, CAP10, EP_SLACK = 20_000, 10_000, 15
WORST = CAP + EP_SLACK
# budgets (decisions)
M91_BUDGET, M91_HARD_STOP = 6_500_000, 7_500_000
JOB1_HARD_STOP = 1_610_000                # window 200,704 + train 24 x 25,088 = 602,112 + CP0 20 + CP1 20 episodes x 20,015
CP2_JOB_MAX = 80 * WORST                  # 64 policy-only + 16 COMBO Hard episodes x 20,015 = 1,601,200
JOB_WALL_S = 4.75 * 3600                  # no new training phase after this job wall time (330-min job timeout)
CHECKS_HARD_STOP = 320_000
# CP1 / CP2 thresholds (brief verbatim)
CP1_HARD_RATIO, CP1_S3_RATIO, CP1_EASY_MIN = Fraction(115, 100), Fraction(90, 100), 10
M87_ARM71_S3_DEV20K = Fraction(141781, 16)  # = 8,861.3125 (M87 cp2.json rule.arm_mean_20k.shield, committed)
CP2_S3_RATIO = Fraction(95, 100)
CP2_HARD_SUPPORT, CP2_HARD_FALSIFY = 8, 3
CP2_NORMAL_MIN, CP2_EASY_MIN, CP2_EASY_DEATHS_MAX = 38, 46, 24
UNAMBIGUOUS_REL = Fraction(2, 100)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read_gz(p):
    with gzip.open(p, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def write_gz(p, rows):
    pathlib.Path(p).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(p, 'wt', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, separators=(',', ':')) + '\n')


def _wj(path, obj):
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(path).write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + '\n')


def cand(p):
    return f'm91_arm_of_{p}'


def m87_dir(p):
    return M87_RES / f'cp1-{p}' / f'm87_shield_of_{p}'


# ------------------------------------------------------------------ pure rules (tested)
def stage_of(j):
    return 3 if j % 2 == 0 else 1


def difficulty_of(j):
    """M91 schedule for indices 72..95: Stage 3 Easy (even) / Stage 1 Hard (odd)."""
    return EASY if stage_of(j) == 3 else HARD


def torch_seed(p, j):
    return 100 * p + j + TORCH_SEED_OFFSET91


def value20(rep):
    """Clear-as-cap at the 20k cap (QA-15): 20,000 if cleared, else alive frames."""
    return CAP if rep.get('cleared') else int(rep['alive_frames'])


def value10(rep):
    """10k-truncated (report only): 10,000 if the episode lasted >= 10,000 decisions, else alive frames."""
    return CAP10 if int(rep['frames']) >= CAP10 else int(rep['alive_frames'])


def bombs(rep):
    """M89's bomb count (attempts + confirmed uses + used; skills NONE every step -> 0)."""
    return int(rep.get('bomb_attempts') or 0) + int(rep.get('bomb_uses_confirmed') or 0) + int(rep.get('bombs_used') or 0)


def mean(xs):
    xs = list(xs)
    return Fraction(sum(Fraction(x) for x in xs), len(xs))


def _rel_ok(value, thr, rel=UNAMBIGUOUS_REL):
    return Fraction(value) > Fraction(thr) * (1 + rel)


def cp1_rule(parent, arm):
    """parent / arm: {'s1h': [24 x 20k value], 's3e': [24 x 20k value], 'e_clears': int, 'bombs': int} (pooled over
    the 3 lineages, same seeds). PASS iff ARM Hard mean >= 1.15 x parent Hard mean AND ARM S3 mean >= 0.90 x parent S3
    mean AND ARM Easy clears >= 10/12 AND ARM Bombs 0. Unambiguous: > 2 % relative over each ratio threshold, Easy
    >= 11 (>= 1 count over), Bombs 0."""
    hp, ha = mean(parent['s1h']), mean(arm['s1h'])
    sp, sa = mean(parent['s3e']), mean(arm['s3e'])
    c = {'hard_ratio': ha >= CP1_HARD_RATIO * hp, 's3_ratio': sa >= CP1_S3_RATIO * sp,
         'easy_guard': int(arm['e_clears']) >= CP1_EASY_MIN, 'bombs': int(arm['bombs']) == 0}
    un = {'hard_ratio': _rel_ok(ha, CP1_HARD_RATIO * hp), 's3_ratio': _rel_ok(sa, CP1_S3_RATIO * sp),
          'easy_guard': int(arm['e_clears']) >= CP1_EASY_MIN + 1, 'bombs': int(arm['bombs']) == 0}
    ok = all(c.values())
    return {'conditions': c, 'pass': bool(ok), 'unambiguous_by_condition': un,
            'unambiguous_pass': bool(ok and all(un.values())),
            'hard_mean': {'parent': hp, 'arm': ha}, 'hard_ratio': ha / hp if hp else None,
            's3_mean': {'parent': sp, 'arm': sa}, 's3_ratio': sa / sp if sp else None,
            'easy_clears': int(arm['e_clears']), 'bombs': int(arm['bombs'])}


def cp2_rule(d, cp1_pass=True):
    """d: {'hard_clears', 's3_values' (48 x 20k value, 16 per lineage), 'normal_clears', 'easy_clears',
    'easy_deaths', 'bombs'} (policy only, index 95). SUPPORTED iff Hard clears >= 8 AND S3 arm mean >= 0.95 x
    8,861.3125 AND Normal >= 38 AND Easy >= 46 with deaths <= 24 AND Bombs 0. FALSIFIED iff CP1 FAIL or Hard clears
    < 3. Else INDETERMINATE."""
    s3 = mean(d['s3_values'])
    thr = CP2_S3_RATIO * M87_ARM71_S3_DEV20K
    c = {'hard_clears': int(d['hard_clears']) >= CP2_HARD_SUPPORT, 's3_mean': s3 >= thr,
         'normal_clears': int(d['normal_clears']) >= CP2_NORMAL_MIN,
         'easy': int(d['easy_clears']) >= CP2_EASY_MIN and int(d['easy_deaths']) <= CP2_EASY_DEATHS_MAX,
         'bombs': int(d['bombs']) == 0}
    if not cp1_pass or int(d['hard_clears']) < CP2_HARD_FALSIFY:
        verdict = 'FALSIFIED'
    elif all(c.values()):
        verdict = 'SUPPORTED'
    else:
        verdict = 'INDETERMINATE'
    return {'conditions': c, 'verdict': verdict, 's3_mean_20k': s3, 's3_threshold': thr,
            's3_ratio_vs_m87_arm71': s3 / M87_ARM71_S3_DEV20K}


def cp2_job_hard_stop(used_before_cp2):
    """Per-lineage CP2 job hard stop: a third of what is left under the 7.5M task hard stop, at most 80 x 20,015."""
    return int(min(CP2_JOB_MAX, (M91_HARD_STOP - int(used_before_cp2)) // 3))


# ------------------------------------------------------------------ ledger gates
def _events():
    return [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()] if LEDGER.exists() else []


def prereg_id():
    for e in _events():
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK):
            return e['event_id']
    return None


def cp1_unambiguous():
    """True iff the ledger holds the M91 CP1 measurement with status succeeded and metrics.unambiguous_pass true."""
    for e in _events():
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) \
                and e.get('status') == 'succeeded' and (e.get('metrics') or {}).get('unambiguous_pass') is True:
            return True
    return False


# ------------------------------------------------------------------ pins / models
def check_pins():
    bad = {k: sha256(HERE / k) for k, v in PINS.items() if sha256(HERE / k) != v}
    if bad:
        raise SystemExit(f'pinned files changed: {sorted(bad)}')


def _manifest(d):
    return {rel: h for h, _, rel in (l.partition('  ') for l in (pathlib.Path(d) / 'SHA256SUMS').read_text().splitlines())}


def parent_model(p):
    """(path, sha256) of M87 ARM's committed index-71 model; fail closed unless file sha256 == committed state ==
    runner manifest line."""
    d = m87_dir(p)
    mf = d / f'cp1_model_phase{START}.pt'
    st = json.loads((d / f'cp1_state_phase{START}.json').read_text())
    man = _manifest(M87_RES / f'cp1-{p}')
    h = sha256(mf)
    if st.get('phase') != START or h != st['model_sha256'] or man.get(f'm87_shield_of_{p}/cp1_model_phase{START}.pt') != h:
        raise SystemExit(f'M87 ARM index-71 sha256 gate failed for {p}')
    return mf, h


def own_model(p, idx, results, in_job=False):
    """(path, sha256) of this task's index-idx model (cp1_model_phase83 / cp2_model_phase95) in a runner dir
    <results>/train-<p>/: file sha256 == state sha256 and, once collected (in_job False), == the runner manifest line.
    in_job (the CP1 val of index 83 inside job 1, before the manifest exists): file + state only."""
    d = pathlib.Path(results) / f'train-{p}'
    tag = 'cp1' if idx == CP1_IDX else 'cp2'
    mf = d / cand(p) / f'{tag}_model_phase{idx}.pt'
    st = json.loads((d / cand(p) / f'{tag}_state_phase{idx}.json').read_text())
    h = sha256(mf)
    ok = st.get('phase') == idx and h == st['model_sha256']
    if not in_job:
        ok = ok and _manifest(d).get(f'{cand(p)}/{tag}_model_phase{idx}.pt') == h
    if not ok:
        raise SystemExit(f'index-{idx} model sha256 gate failed for {p}')
    return mf, h


def m75_107_model(p):
    mf = M75_DIR / f'm75_arm_of_{p}' / 'cp3_model_phase107.pt'
    st = json.loads((M75_DIR / f'm75_arm_of_{p}' / 'cp3_state_phase107.json').read_text())
    h = sha256(mf)
    if h != st['model_sha256']:
        raise SystemExit('M75 index-107 sha256 gate failed')
    return mf, h


# ------------------------------------------------------------------ wiring (children)
def m75mod():
    check_pins()
    import m75_scale_ppo as m75
    return m75


def apply91():
    """m75.apply() (M68 CONTROL recipe, pins), then M91's blocks / torch-seed offset / names, children re-entering
    through this driver."""
    m75 = m75mod()
    m75.apply()
    m61, m67 = m75.m61, m75.m67
    m61.BLOCK = dict(BLOCK91)
    m61.BLOCK_WIDTH = 1000
    m61.FORBIDDEN_RANGES = list(m61.FORBIDDEN_RANGES) + M91_FORBIDDEN_ADDED
    m67.TORCH_SEED_OFFSET = TORCH_SEED_OFFSET91
    m61.PREREGISTRATION, m61.TASK_ID, m61.EXPERIMENT = prereg_id(), TASK_ID, EXPERIMENT
    m61.ME = list(ME)
    m61.HARD_STOP_TOTAL = M91_HARD_STOP
    m75.ME = list(ME)
    for p in PARENTS:
        lo, hi = m61.block_of(p)
        if not any(a <= lo and hi <= b for a, b in LANE_A) or (lo, hi) != (BLOCK91[p], BLOCK91[p] + 999):
            raise SystemExit('M91 rollout block outside lane A')
    m61.seed_audit()
    return m75


def cmd_phase(argv):
    """One training process of index j: the M87 ARM phase process (m87.install_shield + m75.cmd_phase_child), with
    Stage 1 on Hard (m67.STAGE_DIFF[1] = 3) -- recorded in <cdir>/m91_phase/phase<j>.json."""
    argv = list(argv)
    smoke = '--smoke-stage' in argv
    if prereg_id() is None and not smoke:
        sys.exit('M91 training phases need the M91 preregistration in the ledger')
    m75 = apply91()
    m67 = m75.m67
    j = int(argv[argv.index('--phase') + 1])
    if not smoke and not LO <= j <= HI:
        sys.exit('M91 trains indices 72-95 only')
    stage = int(argv[argv.index('--smoke-stage') + 1]) if smoke else stage_of(j)
    m67.STAGE_DIFF = {3: EASY, 1: HARD}
    if m67.stage_difficulty(stage) != (EASY if stage == 3 else HARD):
        sys.exit('difficulty schedule mismatch')
    cdir = argv[argv.index('--cdir') + 1]
    _wj(pathlib.Path(cdir) / 'm91_phase' / f'phase{j}.json',
        {'phase': j, 'stage': stage, 'difficulty': m67.stage_difficulty(stage), 'smoke': smoke, 'shield_h': H_STAR,
         'teacher': ('v3-m3 (m61.teacher_label stage 1 = m58.v3m3)' if stage == 1 else
                     'v3.1 (m61.teacher_label stage 3 = m54.v31_label)') + '; shield action on overrides (M87 ARM)',
         'torch_seed_offset': m67.TORCH_SEED_OFFSET, 'rollout_block': list(m75.m61.block_of(int(
             argv[argv.index('--parent') + 1])))})
    import m87_shield_distill as m87
    m87.install_shield(cdir, j)
    return m75.cmd_phase_child(argv)


def cmd_restore(argv):
    """Replay one committed M87 ARM phase (index 48..71 of lineage p) with m75's restore child pointed at the M87
    chain dir (TSKILL3 v1 features + wall mask at every pre-step state, per-step digest == committed, labels = M87's
    committed labels; fail closed). Episode seeds must lie in M87's 100-seed block of p."""
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'out'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--parent', type=int, choices=PARENTS, required=True)
    ap.add_argument('--phase', type=int, required=True)
    a = ap.parse_args(argv[1:])
    if not 48 <= a.phase <= START:
        sys.exit('M87 ARM indices 48-71 only')
    m75 = m75mod()
    m75.apply()
    d = m87_dir(a.parent)
    man = _manifest(M87_RES / f'cp1-{a.parent}')
    for rel in (f'steps/phase{a.phase}.steps.jsonl.gz', f'labels/phase{a.phase}.npz'):
        if man.get(f'm87_shield_of_{a.parent}/{rel}') != sha256(d / rel):
            sys.exit(f'M87 manifest mismatch {rel}')
    lo = BLOCK87[a.parent]
    if any(not lo <= r['ep'] <= lo + 99 for r in read_gz(d / 'steps' / f'phase{a.phase}.steps.jsonl.gz')):
        sys.exit('episode seed outside M87 block')
    m75.OUT_DIR = M87_RES / f'cp1-{a.parent}'
    m75.cand = lambda q: f'm87_shield_of_{q}'
    m75.BLOCK = dict(BLOCK87)
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, parent=a.parent, phase=a.phase,
                            source='m75', out=a.out)
    return m75.cmd_restore(ns)


def _allowed(which, setname, blk, seed, arm, p):
    if seed in SEALED:
        return False
    if setname == 'val':
        return (which in ('parent71', 'idx83') and arm == 'none' and blk in VAL91 and seed in VAL91[blk][2]
                and prereg_id() is not None)
    if setname == 'dev':
        return (which == 'idx95' and blk in DEV91 and seed in DEV_SEEDS and prereg_id() is not None
                and cp1_unambiguous() and (arm == 'none' or blk == 's1h'))
    if setname == 'check':
        return which == 'parent71' and blk == 's1h' and seed == CHECK_SEED
    if setname == 'identity':
        return (p, which, blk, seed, arm) in IDENTITY
    return False


def _blocks(setname, which):
    if setname == 'dev':
        return DEV91
    if setname == 'identity':
        return {'s1e': (1, EASY, [107200]), 's3e': (3, EASY, [108000])}
    if setname == 'check':
        return {'s1h': (1, HARD, [CHECK_SEED])}
    return VAL91


def expected_model(which, p, results=None, in_job=False):
    if which == 'parent71':
        return parent_model(p)
    if which == 'm75_107':
        return m75_107_model(p)
    if which == 'idx83':
        return own_model(p, CP1_IDX, results or RESULTS / TRAIN_JOB, in_job)
    return own_model(p, HI, results or RESULTS / TRAIN_JOB)


def cmd_episode(argv):
    """One episode (20k cap): torch_ppo.evaluate (deterministic argmax, wall mask on, skills NONE, TSKILL3 v1 via
    m54._install), arm NONE or COMBO (m81.Capture / ShieldGuard, h* = 30), under M56's difficulty observer."""
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'model', 'model-sha256', 'which', 'set', 'block', 'out-prefix'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--parent', type=int, choices=PARENTS, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--arm', choices=['none', 'combo'], default='none')
    ap.add_argument('--results', default=None)
    ap.add_argument('--in-job', action='store_true')
    a = ap.parse_args(argv[1:])
    check_pins()
    if not _allowed(a.which, a.set, a.block, a.seed, a.arm, a.parent):
        sys.exit(f'M91 episode not allowed: {a.which} {a.set} {a.block} {a.seed} {a.arm}')
    if a.in_job and not (a.which == 'idx83' and a.set == 'val'):
        sys.exit('--in-job: the CP1 val of index 83 only')
    mf, h = expected_model(a.which, a.parent, a.results, a.in_job)
    if a.model_sha256 != h or sha256(a.model) != h or pathlib.Path(a.model).resolve() != pathlib.Path(mf).resolve():
        sys.exit('model gate failed')
    stage, diff, _ = _blocks(a.set, a.which)[a.block]
    import m54_stage3_curriculum as m54
    import m56_normal_gate as m56
    import m81_tti_shield as m81
    import m7_stage3_lasers as m7
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig, REWARD_PRESETS
    m81._single_thread()
    m54._install()
    prefix = pathlib.Path(a.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    torch_ppo.TaiseiEnv = m56.make_observer(torch_ppo.TaiseiEnv, prefix, diff, {})
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=stage, difficulty=diff,
                    practice=False, max_frames=CAP, **REWARD_PRESETS['v2.1'])
    holder = {'g': None}
    guard = None
    if a.arm == 'combo':
        orig = torch_ppo.load_policy

        def load(path, device):
            model, meta = orig(path, device)
            holder['cap'] = m81.Capture(model)
            return model, meta
        torch_ppo.load_policy = load

        class G:
            def __call__(self, obs, move):
                if holder['g'] is None:
                    holder['g'] = m81.ShieldGuard(holder['cap'], H_STAR)
                return holder['g'](obs, move)
        guard = G()
    trace, keys, full = [], [], []
    t0 = time.time()

    def cb(r):
        trace.append([r['movement_action'], r['movement_before_guard'], int(r['movement_guard_applied']),
                      int(r['pre']['alive']), int(r['post']['alive']), int(r['pre']['deaths'])])
        keys.append([r['movement_action'], r['post']['logical_frame'], r['post']['alive'], r['post']['deaths'],
                     r['post']['player_x'], r['post']['player_y']])
        full.append({'pre': r['pre'], 'post': r['post'], 'seed': r['seed'], 'action_index': r['action_index']})
    reps = torch_ppo.evaluate(cfg, str(a.model), episodes=1, seed=a.seed, sampled=False, trace_callback=cb,
                              force_skill_none=True, movement_mask=True, movement_guard=guard)
    rep = dict(reps[0])
    fatal = m7.classify_fatal(full)
    events = fatal.pop('events', [])
    rows = holder['g'].rows if holder['g'] is not None else []
    if rows and [t[0] for t in trace] != [r[1] for r in rows]:
        raise RuntimeError('shield rows != executed actions (fail closed)')
    meta = json.loads(pathlib.Path(f'{prefix}.m56meta.json').read_text())
    dvals = meta['reported_difficulty_values']
    if dvals != [diff]:
        raise RuntimeError(f'reported difficulty {dvals} != configured {diff} (fail closed)')
    res = {'task': TASK_ID, 'which': a.which, 'set': a.set, 'block': a.block, 'parent': a.parent, 'arm': a.arm,
           'h': H_STAR if a.arm == 'combo' else None, 'stage': stage, 'difficulty': diff,
           'difficulty_values': dvals, 'seed': a.seed, 'cap': CAP, 'report': rep, 'decisions': len(trace),
           'overrides': sum(t[2] for t in trace), 'wall_s': round(time.time() - t0, 1), 'fatal': fatal,
           'death_decisions': [e['action_index'] for e in events],
           'death_classes': [e.get('class') for e in events], 'model_sha256': h,
           'value20': value20(rep), 'value10': value10(rep), 'bombs': bombs(rep)}
    write_gz(f'{prefix}.trace.jsonl.gz', trace)
    write_gz(f'{prefix}.keys.jsonl.gz', keys)
    if rows:
        write_gz(f'{prefix}.shield.jsonl.gz', rows)
    pathlib.Path(f'{prefix}.json').write_text(json.dumps(res, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'report'}, default=str))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ orchestration (runner side)
def _ep_done(prefix):
    return pathlib.Path(f'{prefix}.json').exists()


def episode_task(a, R, bud, which, setname, blk, seed, arm, model, sha, prefix, prio, results=None, cut=None,
                 in_job=False, parent=None):
    """One episode job through m75.Run (slot + reservation of the worst case 20,015, settled with the actual count)."""
    if _ep_done(prefix):
        return
    pathlib.Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    cmd = ME + ['episode', '--library', a.library, '--resource-path', a.resource_path, '--model', str(model),
                '--model-sha256', sha, '--which', which, '--set', setname, '--block', blk, '--seed', str(seed),
                '--arm', arm, '--parent', str(parent or a_parent(a)), '--out-prefix', str(prefix)]
    if results:
        cmd += ['--results', str(results)]
    if in_job:
        cmd.append('--in-job')

    def used(rc):
        if rc == 0 and _ep_done(prefix):
            pathlib.Path(f'{prefix}.stderr.txt').unlink(missing_ok=True)
            return json.loads(pathlib.Path(f'{prefix}.json').read_text())['decisions']
        return WORST
    rc, _ = R.job(bud, f'ep_{which}_{setname}_{blk}_{arm}_{seed}' + (f'_{parent}' if parent else ''), WORST, cmd, f'{prefix}.stderr.txt', prio,
                  used_fn=used)
    if rc is None and cut is not None:
        cut.append(f'{which}_{setname}_{blk}_{arm}_{seed}')


def a_parent(a):
    return int(a.parent)


def val_tasks(a, R, bud, which, model, sha, root, prio, results=None, in_job=False):
    out = []
    for blk, (stage, _, seeds) in VAL91.items():
        for s in seeds:
            out.append((episode_task, (a, R, bud, which, 'val', blk, s, 'none', model, sha,
                                       pathlib.Path(root) / blk / f's{stage}_{s}', prio, results, None, in_job)))
    return out


def prepare(a, R, bud, p, rec):
    """FIFO window at index 72 (sizes from the committed labels of 0..71; digest-checked replay of M87 ARM's committed
    steps logs of the window indices) and the work dir at index 71 (episode counter restarted at 0)."""
    import numpy as np
    m75 = m75mod()
    work0 = pathlib.Path(a.work_dir)
    mf, h = parent_model(p)
    sizes = []
    for i in range(START + 1):
        f = m75.phase_labels_file(p, i) if i <= 47 else m87_dir(p) / 'labels' / f'phase{i}.npz'
        sizes.append(len(np.load(f)['v31']))
    win = m75.window_indices(sizes)
    if not m75.m54_droppable(sizes) or min(win) < 48:
        sys.exit('unexpected window')
    shared = work0 / f'window_{p}'
    shared.mkdir(parents=True, exist_ok=True)
    todo = [i for i in win if not (shared / f'phase{i}.summary.json').exists()]
    m75._threads([(R.job, (bud, f'restore_{p}_phase{i}', m75.m61.PHASE,
                           ME + ['restore', '--library', a.library, '--resource-path', a.resource_path, '--parent',
                                 str(p), '--phase', str(i), '--out', str(shared / f'phase{i}')],
                           str(shared / f'restore_phase{i}.log'), 0)) for i in todo])
    sums = {str(i): json.loads((shared / f'phase{i}.summary.json').read_text()) for i in win
            if (shared / f'phase{i}.summary.json').exists()}
    rec['window'] = {'indices': win, 'sizes_total': sum(sizes),
                     'digest_mismatches': sum(s['digest_mismatches'] for s in sums.values()),
                     'summaries': {k: {kk: v[kk] for kk in ('states', 'episodes', 'features_sha256', 'labels_sha256',
                                                             'steps_log_sha256', 'reported_difficulty')}
                                   for k, v in sums.items()},
                     'ok': len(sums) == len(win) and all(s['digest_mismatches'] == 0 for s in sums.values())}
    if not rec['window']['ok']:
        return False
    w = work0 / cand(p)
    w.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(mf, w / f'model_phase{START}.pt')
    _wj(w / f'state_phase{START}.json', {'model_sha256': h, 'next_episode_index': 0, 'phase': START})
    for i in range(START + 1):
        if i in win:
            for suf in ('X.npy', 'M.npy', 'Y.npy', 'summary.json'):
                q = w / f'phase{i}.{suf}'
                if not q.exists():
                    os.link(shared / f'phase{i}.{suf}', q)
        elif not (w / f'phase{i}.Y.npy').exists():
            f = m75.phase_labels_file(p, i) if i <= 47 else m87_dir(p) / 'labels' / f'phase{i}.npz'
            np.save(w / f'phase{i}.Y.npy', np.load(f)['v31'].astype(np.int64))
    rec['parent_model_sha256'] = h
    return True


def cmd_m91_train(a):
    """Runner job 1 (one lineage): window restore -> CP0 val of the parent in parallel with the chain 72..95; CP1 val
    of the index-83 model as soon as it is committed in the job."""
    if prereg_id() is None:
        sys.exit('M91 needs the M91 preregistration in the ledger')
    m75 = apply91()
    p = int(a.parent)
    out, work0 = pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    t0 = time.time()
    rec = {'task': TASK_ID, 'job': 'train', 'parent': p, 'cpu': m75.cpu_record(), 'prereg': prereg_id(),
           'starts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    (out / 'm91').mkdir(parents=True, exist_ok=True)
    bud = m75.m67.Budget(out / 'm91' / f'budget_train_{p}.json', 0, JOB1_HARD_STOP)
    bud.write()
    R = m75.Run(a)
    ok = prepare(a, R, bud, p, rec)
    _wj(out / 'm91' / f'runner_train_{p}.json', rec)
    if not ok:
        sys.exit('window restore failed')
    # separate process pools: the chain never waits behind validation episodes
    R_train = m75.Run(argparse.Namespace(**dict(vars(a), nproc=1)))
    R = m75.Run(argparse.Namespace(**dict(vars(a), nproc=max(1, int(a.nproc) - 1))))
    mf, h = parent_model(p)
    cdir, w = out / cand(p), work0 / cand(p)
    cdir.mkdir(parents=True, exist_ok=True)
    cp1_started = threading.Event()
    res = {}

    def cp0():
        m75._threads(val_tasks(a, R, bud, 'parent71', mf, h, out / 'cp0' / f'parent71_of_{p}', 2))

    def chain():
        last = START
        for j in range(LO, HI + 1):
            if time.time() - t0 > a.wall_limit_s:
                bud.note({'job': f'{cand(p)}_phase{j}', 'skipped': 'wall_limit'})
                break
            if not (w / f'state_phase{j}.json').exists():
                cmd = ME + ['phase', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(p),
                            '--phase', str(j), '--work-dir', str(w), '--cdir', str(cdir), '--buffer-dir',
                            str(w / 'rebuild')]
                rc, _ = R_train.job(bud, f'train_{cand(p)}_phase{j}', m75.m61.PHASE, cmd, str(w / f'phase{j}.log'), 0)
                if rc != 0 or not (w / f'state_phase{j}.json').exists():
                    bud.note({'job': f'{cand(p)}_phase{j}', 'stopped': 'phase failed'})
                    break
            last = j
            if j in (CP1_IDX, HI):
                st = json.loads((w / f'state_phase{j}.json').read_text())
                tag = 'cp1' if j == CP1_IDX else 'cp2'
                if st['model_sha256'] != sha256(w / f'model_phase{j}.pt'):
                    bud.note({'job': f'{cand(p)}_phase{j}', 'stopped': 'checkpoint sha mismatch'})
                    break
                shutil.copyfile(w / f'model_phase{j}.pt', cdir / f'{tag}_model_phase{j}.pt')
                shutil.copyfile(w / f'state_phase{j}.json', cdir / f'{tag}_state_phase{j}.json')
                if j == CP1_IDX:
                    cp1_started.set()
                    th = threading.Thread(target=m75._threads, args=(val_tasks(
                        a, R, bud, 'idx83', cdir / f'cp1_model_phase{j}.pt', st['model_sha256'],
                        out / 'cp1' / f'idx83_of_{p}', 1, out.parent, True),))
                    th.start()
                    res['cp1_thread'] = th
        if last > START and last not in (CP1_IDX, HI):
            st = json.loads((w / f'state_phase{last}.json').read_text())
            shutil.copyfile(w / f'model_phase{last}.pt', cdir / f'partial_model_phase{last}.pt')
            shutil.copyfile(w / f'state_phase{last}.json', cdir / f'partial_state_phase{last}.json')
        res['last'] = last
    m75._threads([(cp0, ()), (chain, ())])
    if 'cp1_thread' in res:
        res['cp1_thread'].join()
    rec.update(last_completed_index=res.get('last'), finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               wall_s=round(time.time() - t0, 1), decisions=sum(json.loads(bud.path.read_text())['charged'].values()))
    _wj(out / 'm91' / f'runner_train_{p}.json', rec)
    return 0 if res.get('last') == HI else 1


def cmd_m91_dev(a):
    """Runner job 2 (one lineage): CP2 dev episodes of the index-95 model (policy only: Hard, S3 Easy, Normal, Easy;
    then COMBO Hard report, cut first), only after an unambiguous CP1 measurement in the ledger."""
    if prereg_id() is None or not cp1_unambiguous():
        sys.exit('M91 CP2 needs the preregistration and an unambiguous CP1 measurement in the ledger')
    m75 = m75mod()
    p = int(a.parent)
    hard = int(a.hard_stop)
    if hard > CP2_JOB_MAX:
        sys.exit('per-job hard stop above 80 x 20,015')
    out = pathlib.Path(a.out_dir)
    results = RESULTS / TRAIN_JOB
    mf, h = own_model(p, HI, results)
    (out / 'm91').mkdir(parents=True, exist_ok=True)
    bud = m75.m67.Budget(out / 'm91' / f'budget_dev_{p}.json', 0, hard)
    bud.write()
    R = m75.Run(a)
    t0 = time.time()
    rec = {'task': TASK_ID, 'job': 'dev', 'parent': p, 'cpu': m75.cpu_record(), 'model_sha256': h, 'hard_stop': hard,
           'starts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    cut = []
    tasks = []
    for blk in ('s1h', 's3e', 's1n', 's1e'):
        stage = DEV91[blk][0]
        for s in DEV_SEEDS:
            tasks.append((episode_task, (a, R, bud, 'idx95', 'dev', blk, s, 'none', mf, h,
                                         out / 'cp2' / f'idx95_of_{p}' / 'none' / blk / f's{stage}_{s}', 1, results,
                                         cut)))
    for s in DEV_SEEDS:
        tasks.append((episode_task, (a, R, bud, 'idx95', 'dev', 's1h', s, 'combo', mf, h,
                                     out / 'cp2' / f'idx95_of_{p}' / 'combo' / 's1h' / f's1_{s}', 2, results, cut)))
    m75._threads(tasks)
    rec.update(cut=sorted(cut), wall_s=round(time.time() - t0, 1),
               finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               decisions=sum(json.loads(bud.path.read_text())['charged'].values()))
    _wj(out / 'm91' / f'runner_dev_{p}.json', rec)
    return 0


# ------------------------------------------------------------------ worker side
def _load_eps(root, blocks):
    """{blk: {seed: episode json}} or None if any episode is missing."""
    out = {}
    for blk, (stage, _, seeds) in blocks.items():
        out[blk] = {}
        for s in seeds:
            f = pathlib.Path(root) / blk / f's{stage}_{s}.json'
            if not f.exists():
                return None
            out[blk][s] = json.loads(f.read_text())
    return out


def _summ(eps, blocks):
    res = {}
    for blk, (stage, diff, seeds) in blocks.items():
        rs = [eps[blk][s] for s in seeds]
        res[blk] = {'clears': sum(1 for r in rs if r['report'].get('cleared')),
                    'deaths': sum(int(r['report']['deaths']) for r in rs),
                    'bombs': sum(r['bombs'] for r in rs), 'values20': [r['value20'] for r in rs],
                    'values10': [r['value10'] for r in rs], 'decisions': sum(r['decisions'] for r in rs),
                    'difficulty_ok': all(r['difficulty_values'] == [diff] for r in rs),
                    'deaths_by_class': _classes(rs)}
    return res


def _classes(rs):
    c = {}
    for r in rs:
        for k in r.get('death_classes', []):
            c[str(k)] = c.get(str(k), 0) + 1
    return c


def _pool(per_lineage, blk, key):
    return [x for p in PARENTS for x in per_lineage[p][blk][key]]


def cp01_compute(results):
    """CP0 + CP1 from the committed job-1 outputs (results/<job>/train-<p>/, manifests checked)."""
    results = pathlib.Path(results)
    par, arm, dec, runners, mech = {}, {}, 0, {}, {}
    for p in PARENTS:
        d = results / f'train-{p}'
        man = _manifest(d)
        for rel, hsh in man.items():
            if sha256(d / rel) != hsh:
                sys.exit(f'manifest mismatch {d}/{rel}')
        b = d / 'm91' / f'budget_train_{p}.json'
        dec += sum(json.loads(b.read_text())['charged'].values())
        rj = json.loads((d / 'runner_job.json').read_text())
        runners[p] = {'cpu': rj['cpu']['model_name'], 'run': rj['run'].get('GITHUB_RUN_ID'), 'rc': rj['rc'],
                      'wall_s': rj['wall_s']}
        e0 = _load_eps(d / 'cp0' / f'parent71_of_{p}', VAL91)
        e1 = _load_eps(d / 'cp1' / f'idx83_of_{p}', VAL91)
        if e0 is None or e1 is None:
            return {'verdict': 'INCOMPLETE', 'decisions': dec, 'runners': runners}
        par[p], arm[p] = _summ(e0, VAL91), _summ(e1, VAL91)
        mech[p] = phase_mechanism(d / cand(p))
    P = {'s1h': _pool(par, 's1h', 'values20'), 's3e': _pool(par, 's3e', 'values20'),
         'e_clears': sum(par[p]['s1e']['clears'] for p in PARENTS),
         'bombs': sum(par[p][b]['bombs'] for p in PARENTS for b in VAL91)}
    A = {'s1h': _pool(arm, 's1h', 'values20'), 's3e': _pool(arm, 's3e', 'values20'),
         'e_clears': sum(arm[p]['s1e']['clears'] for p in PARENTS),
         'bombs': sum(arm[p][b]['bombs'] for p in PARENTS for b in VAL91)}
    rule = cp1_rule(P, A)
    diff_ok = all(x[p][b]['difficulty_ok'] for x in (par, arm) for p in PARENTS for b in VAL91)
    verdict = ('PASS' if rule['pass'] else 'FAIL') if diff_ok else 'INFRA_FAIL'
    return {'verdict': verdict, 'rule': rule, 'cp0_parent': par, 'cp1_idx83': arm, 'difficulty_ok': diff_ok,
            'hard_clears': {'parent': sum(par[p]['s1h']['clears'] for p in PARENTS),
                            'idx83': sum(arm[p]['s1h']['clears'] for p in PARENTS)},
            's3_clears': {'parent': sum(par[p]['s3e']['clears'] for p in PARENTS),
                          'idx83': sum(arm[p]['s3e']['clears'] for p in PARENTS)},
            'mechanism': mech, 'decisions': dec, 'runners': runners}


def phase_mechanism(cdir):
    """Report only: per index, difficulty record, override rate (alive decisions) and shield consistency."""
    out = {}
    for j in range(LO, HI + 1):
        sh = pathlib.Path(cdir) / 'shield' / f'phase{j}.json'
        df = pathlib.Path(cdir) / 'difficulty' / f'phase{j}.json'
        if not sh.exists():
            continue
        s = json.loads(sh.read_text())
        dd = json.loads(df.read_text()) if df.exists() else {}
        out[str(j)] = {'stage': stage_of(j), 'override_rate_alive': s.get('override_rate_alive'), 'ok': s.get('ok'),
                       'overrides': s.get('overrides'), 'reported_difficulty': dd.get('reported'),
                       'pre_step_states_checked': dd.get('pre_step_states_checked')}
    return out


def cp2_compute(results):
    results = pathlib.Path(results)
    per, dec, runners, combo = {}, 0, {}, {}
    for p in PARENTS:
        d = results / f'dev-{p}'
        man = _manifest(d)
        for rel, hsh in man.items():
            if sha256(d / rel) != hsh:
                sys.exit(f'manifest mismatch {d}/{rel}')
        dec += sum(json.loads((d / 'm91' / f'budget_dev_{p}.json').read_text())['charged'].values())
        rj = json.loads((d / 'runner_job.json').read_text())
        runners[p] = {'cpu': rj['cpu']['model_name'], 'run': rj['run'].get('GITHUB_RUN_ID'), 'rc': rj['rc'],
                      'wall_s': rj['wall_s']}
        e = _load_eps(d / 'cp2' / f'idx95_of_{p}' / 'none', DEV91)
        if e is None:
            return {'verdict': 'INCOMPLETE', 'decisions': dec, 'runners': runners}
        per[p] = _summ(e, DEV91)
        c = _load_eps(d / 'cp2' / f'idx95_of_{p}' / 'combo', {'s1h': DEV91['s1h']})
        combo[p] = _summ(c, {'s1h': DEV91['s1h']})['s1h'] if c is not None else None
    D = {'hard_clears': sum(per[p]['s1h']['clears'] for p in PARENTS), 's3_values': _pool(per, 's3e', 'values20'),
         'normal_clears': sum(per[p]['s1n']['clears'] for p in PARENTS),
         'easy_clears': sum(per[p]['s1e']['clears'] for p in PARENTS),
         'easy_deaths': sum(per[p]['s1e']['deaths'] for p in PARENTS),
         'bombs': sum(per[p][b]['bombs'] for p in PARENTS for b in DEV91)}
    rule = cp2_rule(D, cp1_pass=True)
    diff_ok = all(per[p][b]['difficulty_ok'] for p in PARENTS for b in DEV91)
    return {'verdict': rule['verdict'] if diff_ok else 'INFRA_FAIL', 'rule': rule, 'dev': per, 'totals': D,
            's3_clears': sum(per[p]['s3e']['clears'] for p in PARENTS),
            's3_mean_10k': mean(_pool(per, 's3e', 'values10')),
            'hard_mean_20k': mean(_pool(per, 's1h', 'values20')),
            'combo_hard_report': combo, 'difficulty_ok': diff_ok, 'decisions': dec, 'runners': runners}


# ------------------------------------------------------------------ worker side: scan + checks (before the prereg)
def used_ranges():
    """Used / reserved seed ranges (lane A M75 / M85 / V, lane B 110000-129999, dev, sealed, M61 forbidden list)."""
    return [(104000, 104999), (105000, 105999), (106000, 106999), (107000, 107999), (108000, 108999),
            (110000, 129999), (42152, 42167), (43000, 43099)]


def seed_scan():
    """M72 / M81 / M85 scan rule on M91's blocks: evidence + fan-out result seed-keyed integers, ledger seed keys,
    used / forbidden ranges."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    import m74_gate_teacher as m74
    blocks = [(BLOCK91[p], BLOCK91[p] + 999) for p in PARENTS] + \
        [(min(s), max(s)) for _, _, s in VAL91.values()] + [(CHECK_SEED, CHECK_SEED)]
    vals, files = m72.evidence_seed_values(skip_prefix='m91_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m91-')
    led = [(e['event_id'], v) for e in _events() for v in m64._seed_values(e)]
    res = {}
    for b in blocks:
        hits = [[f, v] for f, v in vals + rv if b[0] <= v <= b[1]]
        lh = [[i, v] for i, v in led if b[0] <= v <= b[1]]
        uo = [u for u in used_ranges() + [tuple(x) for x in __import__('m61_stage3_ppo').FORBIDDEN_RANGES
                                          if tuple(x) not in M91_FORBIDDEN_ADDED] if m74.overlaps(u, b)]
        res[f'{b[0]}-{b[1]}'] = {'evidence_overlaps': len(hits), 'first': hits[:5], 'ledger_seed_key_hits': lh[:5],
                                  'used_or_forbidden_overlaps': uo,
                                  'in_lane_a': any(lo <= b[0] and b[1] <= hi for lo, hi in LANE_A),
                                  'free': not hits and not lh and not uo}
    return {'blocks': res, 'files_scanned': files + rf, 'seed_integers_scanned': len(vals) + len(rv),
            'free': all(v['free'] and v['in_lane_a'] for v in res.values())}


def cmd_checks(a):
    """Step 0 + checks before the preregistration (local): pins; parent sha gates 3/3; seed scan; the window restore
    of lineage 48500 (digest-checked); one 1,024-decision smoke phase per stage from the index-71 state (index 72 as
    Stage 1 Hard and as Stage 3 Easy, shared smoke block): the Hard smoke must report difficulty 3 at reset and at
    every pre-step state, the shield consistency check must pass; the episode harness: one Hard 20k episode of the
    parent on check seed 133500 (difficulty 3 every step) and two identity checks of the harness against committed
    episodes (M75-107 48500 V Stage 1 Easy 107200, NONE; M85 CP1 COMBO Stage 3 108000)."""
    m75 = apply91()
    m67 = m75.m67
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, CHECKS_HARD_STOP)
    bud.write()
    R = m75.Run(a)
    a.parent = 48500
    rec = {'pins': {k: sha256(HERE / k) for k in PINS},
           'parents': {str(p): parent_model(p)[1] for p in PARENTS},
           'seed_audit': m75.m61.seed_audit(), 'seed_scan': seed_scan(), 'torch_seed_offset': m67.TORCH_SEED_OFFSET,
           'difficulty_schedule': {str(j): [stage_of(j), difficulty_of(j)] for j in range(LO, HI + 1)}}
    if not prepare(a, R, bud, 48500, rec):
        _wj(out / 'checks.json', rec)
        sys.exit('window restore failed')
    work0 = pathlib.Path(a.work_dir)
    smokes = {}
    for stage in (1, 3):
        w = work0 / f'smoke_s{stage}'
        if not (w / f'state_phase{START}.json').exists():
            shutil.copytree(work0 / cand(48500), w, copy_function=os.link, dirs_exist_ok=True)
        cdir = out / f'smoke_s{stage}'
        if not (cdir / 'steps' / f'phase{LO}.steps.jsonl.gz').exists():
            cmd = ME + ['phase', '--library', a.library, '--resource-path', a.resource_path, '--parent', '48500',
                        '--phase', str(LO), '--work-dir', str(w), '--cdir', str(cdir), '--buffer-dir',
                        str(w / 'rebuild'), '--smoke-stage', str(stage), '--smoke-steps', '1024',
                        '--smoke-warmup', '0']
            rc, _ = R.job(bud, f'smoke_s{stage}', 1024, cmd, str(out / f'smoke_s{stage}.log'), 0)
            rec[f'smoke_s{stage}_rc'] = rc
        dif = json.loads((cdir / 'difficulty' / f'phase{LO}.json').read_text())
        sh = json.loads((cdir / 'shield' / f'phase{LO}.json').read_text())
        meta = json.loads((cdir / 'm91_phase' / f'phase{LO}.json').read_text())
        steps = read_gz(cdir / 'steps' / f'phase{LO}.steps.jsonl.gz')
        smokes[stage] = {'difficulty': dif, 'shield': sh, 'meta': meta, 'decisions': len(steps),
                         'seeds': sorted({r['ep'] for r in steps}),
                         'ok': (dif['reported'] == [HARD if stage == 1 else EASY]
                                and dif['pre_step_states_checked'] == len(steps) == 1024 and sh['ok']
                                and all(SMOKE_SEEDS[0] <= r['ep'] <= SMOKE_SEEDS[1] for r in steps))}
    rec['smoke'] = smokes
    # episode harness checks
    mf, h = parent_model(48500)
    m107, h107 = m75_107_model(48500)
    m107b, h107b = m75_107_model(48600)
    eps = {}
    for q, which, setname, blk, seed, arm, model, sha, tag in (
            (48500, 'parent71', 'check', 's1h', CHECK_SEED, 'none', mf, h, ''),
            (48500, 'm75_107', 'identity', 's1e', 107200, 'none', m107, h107, ''),
            (48500, 'm75_107', 'identity', 's3e', 108000, 'combo', m107, h107, ''),        # vs AMD reference (report)
            (48600, 'm75_107', 'identity', 's3e', 108000, 'combo', m107b, h107b, '_48600')):
        prefix = out / 'episodes' / f'{which}_{blk}_{seed}_{arm}{tag}'
        episode_task(a, R, bud, which, setname, blk, seed, arm, model, sha, prefix, 0, parent=q)
        eps[f'{which}_{blk}_{seed}_{arm}{tag}'] = json.loads(pathlib.Path(f'{prefix}.json').read_text())
    ck = eps[f'parent71_s1h_{CHECK_SEED}_none']
    rec['check_episode'] = {k: ck[k] for k in ('decisions', 'difficulty_values', 'value20', 'bombs')} | {
        'cleared': ck['report'].get('cleared'), 'deaths': ck['report']['deaths']}
    # identity 1: M75 V episode (m54 child) -- every decision key identical, same report digest
    ref = M75_DIR / 'm75_arm_of_48500' / 'val_phase107'
    mine = read_gz(out / 'episodes' / 'm75_107_s1e_107200_none.keys.jsonl.gz')
    theirs = read_gz(ref / 's1_107200.trace.jsonl.gz')

    def k(r):
        return [r['movement_action'], r['post']['logical_frame'], r['post']['alive'], r['post']['deaths'],
                r['post']['player_x'], r['post']['player_y']]
    rref = read_gz(ref / 's1_107200.report.jsonl.gz')[0]
    rme = eps['m75_107_s1e_107200_none']['report']
    id1 = {'decisions': [len(mine), len(theirs)], 'keys_identical': mine == [k(r) for r in theirs],
           'report_identical': {x: rme.get(x) for x in ('frames', 'alive_frames', 'deaths', 'cleared', 'digest')} ==
           {x: rref.get(x) for x in ('frames', 'alive_frames', 'deaths', 'cleared', 'digest')}}
    # identity 2: M85 CP1 COMBO Stage 3 108000 (same harness family) -- trace rows + report identical
    def id85(q, tag):
        r85 = RESULTS / 'm85-cp1-20261210' / f'cp1-{q}' / 'cp1' / 's3' / f'm75_arm_of_{q}' / 'combo'
        t85 = read_gz(r85 / '108000.trace.jsonl.gz')
        j85 = json.loads((r85 / '108000.json').read_text())
        tme = read_gz(out / 'episodes' / f'm75_107_s3e_108000_combo{tag}.trace.jsonl.gz')
        rme2 = eps[f'm75_107_s3e_108000_combo{tag}']['report']
        first = next((i for i, (x, y) in enumerate(zip(tme, t85)) if x != y), None)
        cpu = json.loads((RESULTS / 'm85-cp1-20261210' / f'cp1-{q}' / 'runner_job.json').read_text())['cpu']
        return {'reference_cpu': cpu['model_name'], 'local_cpu': m75.cpu_record()['model_name'],
                'decisions': [len(tme), len(t85)], 'trace_identical': tme == t85, 'first_difference': first,
                'rows_at_first_difference': [tme[first], t85[first]] if first is not None else None,
                'report_identical': {x: rme2.get(x) for x in ('frames', 'alive_frames', 'deaths', 'cleared', 'digest')}
                == {x: j85['report'].get(x) for x in ('frames', 'alive_frames', 'deaths', 'cleared', 'digest')}}
    id2 = id85(48600, '_48600')
    id2_amd = id85(48500, '')
    rec['identity'] = {'m75_v_s1e_107200_none': id1, 'm85_cp1_48600_s3_108000_combo': id2,
                       'm85_cp1_48500_s3_108000_combo_amd_reference_report_only': id2_amd}
    rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
    rec['pass'] = bool(rec['window']['ok'] and rec['seed_scan']['free'] and all(s['ok'] for s in smokes.values())
                       and ck['difficulty_values'] == [HARD] and id1['keys_identical'] and id1['report_identical']
                       and id2['trace_identical'] and id2['report_identical'])
    _wj(out / 'checks.json', rec)
    print(json.dumps({k: rec[k] for k in ('pass', 'decisions', 'check_episode', 'identity')}, indent=1, default=str))
    return 0 if rec['pass'] else 1


def write_manifest(d, name='SHA256SUMS'):
    d = pathlib.Path(d)
    rows = [f'{sha256(q)}  {q.relative_to(d)}' for q in sorted(d.rglob('*'))
            if q.is_file() and not q.name.startswith('SHA256SUMS')]
    (d / name).write_text('\n'.join(rows) + '\n')
    return len(rows)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'phase':
        return cmd_phase(argv)
    if argv and argv[0] == 'restore':
        return cmd_restore(argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m91-train', 'm91-dev'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--wall-limit-s', type=float, default=JOB_WALL_S)
        if name == 'm91-dev':
            s.add_argument('--hard-stop', type=int, required=True)
    s = sub.add_parser('checks')
    for k in ('library', 'resource-path', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    sub.add_parser('scan')
    s = sub.add_parser('cp01-compute')
    s.add_argument('--results', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s = sub.add_parser('cp2-compute')
    s.add_argument('--results', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode == 'm91-train':
        return cmd_m91_train(a)
    if a.mode == 'm91-dev':
        return cmd_m91_dev(a)
    if a.mode == 'checks':
        return cmd_checks(a)
    if a.mode == 'scan':
        print(json.dumps(seed_scan(), indent=1, default=str))
        return 0
    if a.mode == 'cp01-compute':
        r = cp01_compute(a.results)
        _wj(pathlib.Path(a.out_dir) / 'cp1' / 'cp01.json', r)
        print(json.dumps({k: r.get(k) for k in ('verdict', 'decisions', 'hard_clears', 's3_clears')}, default=str))
        print(json.dumps(r.get('rule'), default=str, indent=1))
        return 0
    if a.mode == 'cp2-compute':
        r = cp2_compute(a.results)
        _wj(pathlib.Path(a.out_dir) / 'cp2' / 'cp2.json', r)
        print(json.dumps({k: r.get(k) for k in ('verdict', 'decisions', 's3_clears', 'combo_hard_report')},
                         default=str))
        print(json.dumps(r.get('rule'), default=str, indent=1))
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
