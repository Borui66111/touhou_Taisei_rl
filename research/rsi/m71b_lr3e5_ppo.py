#!/usr/bin/env python3
"""M71b (G6 LONG): smaller PPO steps -- learning rate 3e-5 (one change) in the M68 CONTROL anchored-PPO recipe vs M68's
committed phase-5 CONTROL children (Stage 3 Easy / Stage 1 Normal).

claude/taisei-rsi-worker-brief-20261205-b.md section M71b (carried over unchanged by brief 2026-12-06 rank 2; supervisor
Cycle 41 dispatch). M71 (T-217) found that the recipe already trains at lr 1e-4 (m61_stage3_ppo.LR); the 0.5 grad-norm
clip binds on every minibatch but Adam is ~scale-invariant, so the per-parameter step is set by lr.

H71b (brief): the late-phase declines (M61, M64, M68 / M70 CONTROL lineages below 0.80 x parent on S3 val) come from
  Adam steps that are too large. Lowering lr from 1e-4 to 3e-5 (one change) gives higher Stage 3 validation and no
  collapse.

THIN WRAPPER, like M69: m68_filtered_demo_ppo.py (sha256 pinned, M68_SHA256) and through it the byte-identical
m67_v4_demo_ppo.py, m61_stage3_ppo.py and m65_teacher_v4.py are imported unchanged (pins checked in every process).
  * ARM = M68's CONTROL phase process exactly (m67.cmd_phase_child --arm ctrl -> m61.cmd_phase): parents = the three
    verified E28r children (M63 model.pt), warm-up 25,088 (critic only, Stage 3) + phases 0-5 alternating Stage 3 Easy
    (even) / Stage 1 Normal (odd), difficulty passed explicitly and checked at every reset / pre-step state, rollout
    seeds 97000+ / 90000+ / 91000+ (M68's blocks; the same block per lineage as CONTROL), torch seeds
    100 p + j + 3,000,000, aux RNG default_rng([p, j]), aux buffer = the rebuilt M54 aggregate + rollout states with
    v3.1 / v3-m3 labels (FIFO 200k), constants of T-20261128-207 CONTROL. No demo starts, no v4 demos.
  * The one change: m61.LR = 3e-5 inside every ARM phase process (m61.cmd_phase passes learning_rate=LR to
    torch_ppo.train). Phase 0 builds a FRESH Adam (init_optimizer=False, as the recipe: the parents' saved Adam state is
    not restored), so it is created at lr 3e-5; phases 1-5 restore the previous phase's Adam (init_optimizer=True),
    and torch_ppo fails closed unless the stored lr equals learning_rate (3e-5). The brief's "load the moments and set
    the param-group lr" case therefore never arises (no checkpoint at 1e-4 is restored). torch_ppo.py is not edited.
    max_grad_norm and everything else unchanged.
  * Fail-closed lr check (supervisor's dispatch note): after every ARM phase the orchestrator reads the saved
    checkpoint's Adam param_groups; every group's lr must equal 3e-5, else the chain stops before its next phase /
    validation. The per-phase checkpoints (model + Adam) are committed as cp1_model_phase<j>.pt.
  * CONTROL = M68's committed phase-5 CONTROL children (m68_ctrl_of_<p>/cp2_model_phase5.pt, sha256 as M68 cp2.json),
    not retrained; their validation numbers are the committed ones (val scores 10,178.75 / 9,198.25 / 12,309.5; Normal
    val clears 4 / 1 / 4; arm mean 10,562.1667).
  * Validation = M68's CP2 validation child unchanged (m68.val_job -> m68 val-episode: m54 episode child, deterministic
    argmax, mask on, skills NONE, explicit difficulty + M56 observer): Stage 3 Easy 96200-96203 (10k), Stage 1 Normal
    96300-96303 (20k). Val score = Stage 3 mean S + 1,000 x Normal clears (m67.val_score).

Checkpoints (preregistered in one experiment_plan event citing M71b):
  CP1 (run 1): ARM phases 0-5 (3 chains) + validation of the 3 ARM phase-5 children.
    PASS iff (ARM arm-mean val score >= 1.03 x CONTROL arm mean 10,562.1667 [= 10,879.03; the brief writes 10,879.0]
    or ARM Normal val clears >= 11/12) and no ARM lineage with Stage 3 val mean S < 0.80 x its parent (7,647 /
    7,497.25 / 6,237; parents' committed M68 val). <= 1.8M incl. the aux-buffer rebuild.
  CP2 (run 1 or 2): dev evaluation ARM + CONTROL (S3 Easy 16 dev 10k + S1 Normal 16 dev 20k; ARM S1 Easy 16 dev 20k
    guard) with M69's final criteria verbatim; <= 1.7M (brief). Not coded in this run (written before any dev episode,
    only if CP1 passes; see the README for the budget note).
  Total <= 3.5M decisions, <= 2 worker runs, by 2026-12-07 08:00 SGT.
"""
from __future__ import annotations

import argparse
import json
import math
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
from m58_oracle_relabel import sha256, read_gz, _lib, _env  # noqa: E402

m67, m61, m65 = m68.m67, m68.m61, m68.m65
M68_SHA256 = '7211568b5f55832ad8939ad1c4f0e74d4aa65d6766331cc1feec62ceb2c61139'   # m68_filtered_demo_ppo.py (= M69 pin)
PREREGISTRATION = 'T-20261128-228'
PREREG_MARK = 'M71b preregistration'
TASK_ID, EXPERIMENT = 'M71b', 'E32lr'
PARENTS = m67.PARENTS
EVIDENCE = HERE / 'evidence'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
M68_DIR = m68.OUT_DIR
M69_DIR = EVIDENCE / 'm69_v4_recovery_ppo_20261205'
OUT_DIR = EVIDENCE / 'm71b_lr3e5_ppo_20261206'
RECIPE_LR = 1e-4                    # m61.LR as committed (M68 CONTROL)
ARM_LR = 3e-5                       # the one change (brief)
LAST_PHASE = 5
CP1_SCORE_FACTOR, CP1_NORMAL_CLEARS_MIN, COLLAPSE = Fraction(103, 100), 11, Fraction(8, 10)
BRIEF_SCORE_NUMBER = Fraction('10879.0')   # the brief's rounding of 1.03 x 10,562.1667 (report; the rule is 1.03 x)
CP1_HARD_STOP, CP2_HARD_STOP, TOTAL_BUDGET = 1_800_000, 1_700_000, 3_500_000
CHECKS_HARD_STOP = 500_000
WALL_LIMIT_S = int(3.5 * 3600)
SMOKE_PARENT = 48500
SMOKE_CHAIN = ((0, 3, 2048, 1024), (1, 1, 2048, 0))      # (process j, stage, steps, warm-up): M67 smoke shape
SCAN_SKIP = ('m67_', 'm68_', 'm69_', 'm71b_')               # the task line that owns these blocks
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# M69's final criteria (brief 2026-12-05-b: "M69's final criteria verbatim"; constants from T-20261128-211)
FINAL = {'stage3_support_factor': Fraction(110, 100), 'stage3_support_abs': Fraction('7430.477'),
         'stage3_falsify_factor': Fraction(102, 100), 'stage3_falsify_abs': Fraction('6754.979'),
         'normal_support_margin': 5, 'normal_support_min': 34, 'normal_deaths_max': Fraction('79.9'),
         'normal_falsify_max': 29, 'guard_easy_clears_min': 45, 'guard_easy_deaths_max': 30}


def cand(p):
    return f'm71b_arm_of_{p}'


def m68_file_ok():
    return sha256(HERE / 'm68_filtered_demo_ppo.py') == M68_SHA256


def preregistered():
    if not LEDGER.exists():
        return False
    for line in LEDGER.read_text().splitlines():
        e = json.loads(line)
        if e.get('event_id') == PREREGISTRATION and e.get('kind') == 'experiment_plan' and \
                str(e.get('intervention', '')).startswith(PREREG_MARK):
            return True
    return False


# ------------------------------------------------------------------ pure helpers (tested)
def lr_ok(lrs, want=ARM_LR):
    """lrs: every param-group lr of a saved Adam state; all must equal the ARM lr (and there must be at least one)."""
    return bool(lrs) and all(abs(float(x) - want) <= 1e-15 for x in lrs)


def cp1_pass(arm_scores, arm_clears, arm_s3, parent_s3, ctrl_mean):
    """arm_scores / arm_clears / arm_s3 / parent_s3: {p: value}; ctrl_mean: CONTROL arm-mean val score (committed)."""
    am = sum((Fraction(str(v)) for v in arm_scores.values()), Fraction(0)) / len(arm_scores)
    thr = CP1_SCORE_FACTOR * Fraction(ctrl_mean)
    clears = sum(arm_clears.values())
    collapsed = sorted(str(p) for p in arm_s3 if Fraction(str(arm_s3[p])) < COLLAPSE * Fraction(str(parent_s3[p])))
    signal = am >= thr or clears >= CP1_NORMAL_CLEARS_MIN
    return {'arm_mean_val_score': float(am), 'ctrl_mean_val_score': float(ctrl_mean), 'threshold': float(thr),
            'ratio': float(am / Fraction(ctrl_mean)), 'arm_normal_val_clears': clears,
            'normal_clears_min': CP1_NORMAL_CLEARS_MIN, 'signal_ok': bool(signal), 'collapsed': collapsed,
            'collapse_floor': {str(p): float(COLLAPSE * Fraction(str(parent_s3[p]))) for p in parent_s3},
            'pass': bool(signal and not collapsed)}


def verdict_stage3(arm_s16, ctrl_s16, complete=True, guard=True):
    """M69 final Stage 3 rule (verbatim); arm_s16 / ctrl_s16: {p: Fraction S16}."""
    if not complete:
        return 'INDETERMINATE'
    a = sum(arm_s16.values(), Fraction(0)) / len(arm_s16)
    c = sum(ctrl_s16.values(), Fraction(0)) / len(ctrl_s16)
    wins = sum(arm_s16[p] > ctrl_s16[p] for p in arm_s16)
    if a <= FINAL['stage3_falsify_factor'] * c or a < FINAL['stage3_falsify_abs']:
        return 'FALSIFIED'
    if a >= FINAL['stage3_support_factor'] * c and a >= FINAL['stage3_support_abs'] and wins >= 2:
        return 'SUPPORTED' if guard else 'INDETERMINATE'
    return 'INDETERMINATE'


def verdict_normal(arm_c, ctrl_c, arm_d, complete=True, guard=True):
    """M69 final Normal rule (verbatim); pooled clears / deaths over the 3 lineages x 16 dev seeds."""
    if not complete:
        return 'INDETERMINATE'
    if arm_c <= ctrl_c or arm_c <= FINAL['normal_falsify_max']:
        return 'FALSIFIED'
    if arm_c >= ctrl_c + FINAL['normal_support_margin'] and arm_c >= FINAL['normal_support_min'] \
            and Fraction(arm_d) <= FINAL['normal_deaths_max']:
        return 'SUPPORTED' if guard else 'INDETERMINATE'
    return 'INDETERMINATE'


def guard_ok(sum_ce, sum_de, bombs, fatal_outward):
    return sum_ce >= FINAL['guard_easy_clears_min'] and sum_de <= FINAL['guard_easy_deaths_max'] and bombs == 0 \
        and fatal_outward == 0


def phase_alive_means(rows):
    """train.jsonl rows -> {phase: {'episodes': n, 'mean_alive': mean of finished-episode alive frames}}."""
    acc = {}
    for r in rows:
        a = acc.setdefault(int(r['phase']), [])
        a.extend(int(x) for x in (r.get('finished_episode_alive_frames') or []))
    return {str(j): {'episodes': len(v), 'mean_alive': (math.fsum(v) / len(v)) if v else None}
            for j, v in sorted(acc.items())}


def phase_updates(rows):
    """train.jsonl rows -> {phase: {'updates': all, 'ppo_updates': non-critic-only, 'clipped_share': minibatch-weighted}}."""
    acc = {}
    for r in rows:
        a = acc.setdefault(int(r['phase']), {'updates': 0, 'ppo_updates': 0, 'mb': 0, 'clipped': 0.0})
        a['updates'] += 1
        if not r.get('critic_only'):
            a['ppo_updates'] += 1
            g = r.get('grad_telemetry') or {}
            if g:
                a['mb'] += int(g['minibatches'])
                a['clipped'] += float(g['clipped_share']) * int(g['minibatches'])
    return {str(j): {'updates': a['updates'], 'ppo_updates': a['ppo_updates'],
                     'clipped_share': (a['clipped'] / a['mb']) if a['mb'] else None} for j, a in sorted(acc.items())}


def m68_ctrl_reference():
    """Committed M68 CP2 numbers: CONTROL children (val score, Normal clears, S3, model sha) and parents' val S3."""
    c2 = json.loads((M68_DIR / 'cp2' / 'cp2.json').read_text())
    ctrl = {p: c2['val'][m68.cand(p, 'ctrl')]['val_score'] for p in PARENTS}
    return {'ctrl_val_score': ctrl,
            'ctrl_mean': sum((Fraction(str(v)) for v in ctrl.values()), Fraction(0)) / 3,
            'ctrl_normal_clears': {p: c2['val'][m68.cand(p, 'ctrl')]['N_clears'] for p in PARENTS},
            'ctrl_val_s3': {p: c2['val'][m68.cand(p, 'ctrl')]['S3_mean_S'] for p in PARENTS},
            'ctrl_model_sha256': {p: c2['training'][m68.cand(p, 'ctrl')]['model_phase5_sha256'] for p in PARENTS},
            'parent_val_s3': {p: c2['val'][f'parent_{p}']['S3_mean_S'] for p in PARENTS}}


# ------------------------------------------------------------------ children
def apply():
    if not m68_file_ok():
        raise SystemExit('m68_filtered_demo_ppo.py differs from the pinned M68 driver (sha256) -- refusing to run')
    m68.apply()
    if m61.LR != RECIPE_LR:
        raise SystemExit(f'm61.LR {m61.LR} is not the committed recipe lr {RECIPE_LR}')
    m61.LR = ARM_LR                    # the one change
    m61.PREREGISTRATION, m61.TASK_ID, m61.EXPERIMENT = PREREGISTRATION, TASK_ID, EXPERIMENT
    m61.ME = list(ME)


def cmd_phase_child(argv):
    argv = list(argv)
    if '--smoke-stage' not in argv and not preregistered():
        sys.exit('M71b training phases need the M71b preregistration in the ledger')
    if '--arm' in argv:
        sys.exit('the M71b phase child runs M68 CONTROL (m67 --arm ctrl) itself')
    if m61.LR != ARM_LR:
        sys.exit('ARM lr not installed')
    return m67.cmd_phase_child(argv + ['--arm', 'ctrl'])


def adam_info(path):
    import torch
    obj = torch.load(str(path), map_location='cpu', weights_only=False)
    opt = obj['optimizer']
    st = list(opt['state'].values())
    return {'lrs': sorted({float(g['lr']) for g in opt['param_groups']}), 'groups': len(opt['param_groups']),
            'adam_step': float(st[0]['step']) if st else None}


# ------------------------------------------------------------------ orchestration
class Run:
    def __init__(self, a):
        self.a = a
        self.slots = m61.Slots(a.nproc)

    def run(self, cmd, log, env=None, prio=1):
        self.slots.acquire(prio)
        try:
            return m67._run(cmd, log, env=env)
        finally:
            self.slots.release()


def _w(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + '\n')


def rebuild_job(R, bud, p, it):
    d = pathlib.Path(R.a.work_dir) / 'rebuild' / str(p)
    d.mkdir(parents=True, exist_ok=True)
    key = f'rebuild_{p}_it{it}'
    if (d / f'it{it}.summary.json').exists():
        return
    if not bud.reserve(key, m61.M54_STEPS):
        bud.note({'job': key, 'skipped': 'hard_stop'})
        return
    rc, wall = R.run(m67.ME + ['rebuild', *_lib(R.a), '--parent', str(p), '--it', str(it), '--out', str(d / f'it{it}')],
                     d / f'it{it}.log', env=_env(R.a.nothreads_shim), prio=2)
    bud.settle(key, m61.M54_STEPS, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': m61.M54_STEPS})


def phase_job(R, bud, p, j, work, cdir, smoke=None):
    """One ARM phase process, then the fail-closed Adam lr check on its checkpoint (committed copy in cdir)."""
    a = R.a
    key = f'train_{cdir.name}_phase{j}'
    total = smoke[1] if smoke else m61.phase_total(j)
    lrf = cdir / 'adam_lr' / f'phase{j}.json'
    if (work / f'state_phase{j}.json').exists() and lrf.exists():
        return json.loads(lrf.read_text())['pass']
    if not bud.reserve(key, total):
        bud.note({'job': key, 'skipped': 'hard_stop'})
        return False
    cmd = m61._phase_cmd(a, p, j, work, cdir, smoke=smoke)
    rc, wall = R.run(cmd, str(work / f'phase{j}.log'), env=_env(a.nothreads_shim), prio=0)
    ok = rc == 0 and (work / f'state_phase{j}.json').exists()
    bud.settle(key, total, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': total})
    print(f'{time.strftime("%H:%M:%S")} {key} rc {rc} wall {wall} total {bud.total()}', flush=True)
    if not ok:
        return False
    model = work / f'model_phase{j}.pt'
    st = json.loads((work / f'state_phase{j}.json').read_text())
    info = adam_info(model)
    rec = dict(info, phase=j, model_sha256=sha256(model), state_model_sha256=st['model_sha256'], want=ARM_LR)
    rec['pass'] = bool(lr_ok(info['lrs']) and rec['model_sha256'] == st['model_sha256'])
    _w(lrf, rec)
    shutil.copyfile(model, cdir / f'cp1_model_phase{j}.pt')
    return rec['pass']


def _provenance(a):
    import torch
    return {'library_sha256': sha256(a.library), 'nothreads_shim_sha256': sha256(a.nothreads_shim),
            'python': sys.version.split()[0], 'torch': torch.__version__, 'm68_sha256': M68_SHA256,
            'm67_sha256': m68.M67_SHA256, 'm61_sha256': m67.M61_SHA256, 'm65_sha256': m67.M65_SHA256,
            'driver_sha256': sha256(pathlib.Path(__file__))}


def seed_scan():
    """ARM's seeds = M68 CONTROL's (rollout blocks 97000+ / 90000+ / 91000+, validation 96200-96203 / 96300-96303):
    no new block. Check they are disjoint from dev / sealed / every other used block (m67.seed_audit) and that no
    committed evidence outside the M67/M68/M69 task line stores a seed inside them."""
    blocks = [m67.block_of(p) for p in PARENTS] + [(96200, 96203), (96300, 96303)]
    dev_sealed = [(42152, 42167), (43000, 43099)]
    scan = evidence_scan(blocks)
    disjoint = not any(m67.overlaps(b, d) for b in blocks for d in dev_sealed)
    return {'blocks': blocks, 'm67_seed_audit': m67.seed_audit(), 'disjoint_dev_sealed': disjoint,
            'evidence_scan': scan, 'skip_prefix': list(SCAN_SKIP),
            'pass': bool(disjoint and scan['played_overlaps'] == 0)}


DECLARATION_KEYS = ('forbidden', 'seed_scan', 'seed_audit', 'used_or_forbidden', 'ledger_seed_key_hits', 'used_blocks',
                    'rejected', 'new_blocks')


def is_declaration(keypath):
    """A seed-named integer under a block listing of another task's seed scan / audit (e.g. M70/M72 checks.json listing
    the M67/M68 blocks as used) declares a block; it is not a played seed."""
    return any(k in part.lower() for part in keypath for k in DECLARATION_KEYS)


def _seed_ints(o, path=(), ctx=False):
    """(key path, int) for every integer stored under a seed-named key (m64._seed_values rule: 'per_seed' walked)."""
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
    """Every *.json / *.jsonl under evidence/ outside the M67/M68/M69/M71b task line: integers under seed-named keys
    inside the blocks, split into block declarations (other tasks' seed scans / forbidden lists) and played seeds."""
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
                    (decl if is_declaration(kp) else played).append([str(q.relative_to(root)), '/'.join(kp), v])
    return {'files_scanned': files, 'seed_integers_scanned': n, 'declaration_overlaps': len(decl),
            'declaration_files': sorted({d[0] for d in decl}), 'played_overlaps': len(played),
            'played_examples': played[:50]}


def cmd_checks(a):
    """Before the preregistration: pins, parents and M68 CONTROL references, seed scan, the aux-buffer rebuild of the
    3 lineages (pipeline precondition, 450,000) and a 2-process pipeline smoke on smoke seeds 47900+ (parent 48500:
    Stage 3 Easy 2,048 incl. 1,024 warm-up with a fresh Adam at lr 3e-5, then Stage 1 Normal 2,048 restoring it;
    checkpoint lr checked after each). No training-block, validation, dev or sealed seed is played."""
    apply()
    out = pathlib.Path(a.out_dir)
    ck = out / 'checks'
    ck.mkdir(parents=True, exist_ok=True)
    work = pathlib.Path(a.work_dir)
    R = Run(a)
    bud = m67.Budget(ck / 'budget.json', 0, CHECKS_HARD_STOP)
    ref = m68_ctrl_reference()
    t0 = time.time()
    res = {'m68_sha256_ok': m68_file_ok(), 'm67_sha256_ok': m68.m67_file_ok(), 'm61_sha256_ok': m67.m61_file_ok(),
           'm65_sha256_ok': m67.m65_file_ok(),
           'parent_sha256_ok': {str(p): sha256(m67.parent_model(p)) == m67.parent_sha(p) for p in PARENTS},
           'ctrl_models_sha256_ok': {str(p): sha256(M68_DIR / m68.cand(p, 'ctrl') / 'cp2_model_phase5.pt')
                                     == ref['ctrl_model_sha256'][p] for p in PARENTS},
           'm68_reference': {'ctrl_val_score': {str(k): v for k, v in ref['ctrl_val_score'].items()},
                             'ctrl_mean': float(ref['ctrl_mean']),
                             'cp1_threshold': float(CP1_SCORE_FACTOR * ref['ctrl_mean']),
                             'parent_val_s3': {str(k): v for k, v in ref['parent_val_s3'].items()},
                             'ctrl_val_s3': {str(k): v for k, v in ref['ctrl_val_s3'].items()},
                             'ctrl_normal_clears': {str(k): v for k, v in ref['ctrl_normal_clears'].items()}},
           'recipe_lr_in_m61_source': RECIPE_LR, 'arm_lr': ARM_LR,
           'seed_scan': seed_scan(), 'provenance': _provenance(a)}
    ths = [threading.Thread(target=rebuild_job, args=(R, bud, p, it)) for p in PARENTS for it in range(m61.M54_ITERS)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    res['rebuild'] = {str(p): m61.rebuild_ok(a.work_dir, p)[0] for p in PARENTS}
    sw, sc = work / 'smoke', ck / 'smoke'
    sw.mkdir(parents=True, exist_ok=True)
    sc.mkdir(parents=True, exist_ok=True)
    sm = {}
    if all(res['rebuild'].values()):
        for j, st, n, w in SMOKE_CHAIN:
            sm[f'phase{j}'] = phase_job(R, bud, SMOKE_PARENT, j, sw, sc, smoke=(st, n, w))
            if not sm[f'phase{j}']:
                break
        sm['adam_lr'] = {f'phase{j}': json.loads((sc / 'adam_lr' / f'phase{j}.json').read_text())
                         for j, *_ in SMOKE_CHAIN if (sc / 'adam_lr' / f'phase{j}.json').exists()}
        for j, *_ in SMOKE_CHAIN:      # smoke checkpoints are not evidence; keep the lr records only
            (sc / f'cp1_model_phase{j}.pt').unlink(missing_ok=True)
    res['smoke'] = sm
    res['budget'] = json.loads((ck / 'budget.json').read_text())
    res['decisions'] = sum(res['budget']['charged'].values())
    res['wall_s'] = round(time.time() - t0, 1)
    res['pass'] = bool(res['m68_sha256_ok'] and res['m67_sha256_ok'] and res['m61_sha256_ok'] and res['m65_sha256_ok']
                       and all(res['parent_sha256_ok'].values()) and all(res['ctrl_models_sha256_ok'].values())
                       and res['seed_scan']['pass'] and all(res['rebuild'].values())
                       and all(sm.get(f'phase{j}') for j, *_ in SMOKE_CHAIN))
    _w(ck / 'checks.json', res)
    print(json.dumps({k: v for k, v in res.items() if k not in ('budget',)}, indent=1, default=float))
    return 0 if res['pass'] else 1


def cmd_cp1(a):
    if not preregistered():
        sys.exit('CP1 needs the M71b preregistration in the ledger')
    apply()
    out, work0 = pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    for p in PARENTS:
        if not m61.rebuild_ok(a.work_dir, p)[0]:
            sys.exit(f'aux-buffer rebuild of {p} missing or failed')
    ck = json.loads((out / 'checks' / 'checks.json').read_text())
    R = Run(a)
    bud = m67.Budget(out / 'cp1' / 'budget.json', ck['decisions'], CP1_HARD_STOP)
    (out / 'cp1').mkdir(parents=True, exist_ok=True)
    bud.write()
    mp = out / 'cp1' / 'run_meta.json'
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    meta.setdefault('starts_utc', []).append(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    meta['provenance'] = _provenance(a)
    _w(mp, meta)
    t0 = time.time()

    def chain(p):
        cdir, work = out / cand(p), work0 / cand(p)
        cdir.mkdir(parents=True, exist_ok=True)
        work.mkdir(parents=True, exist_ok=True)
        for j in range(LAST_PHASE + 1):
            if time.time() - t0 > a.wall_limit_s and not (work / f'state_phase{j}.json').exists():
                bud.note({'job': f'{cand(p)}_phase{j}', 'skipped': 'wall_limit'})
                return
            if not phase_job(R, bud, p, j, work, cdir):
                bud.note({'job': f'{cand(p)}_phase{j}', 'stopped': 'phase failed or Adam lr check failed'})
                return
        model = work / f'model_phase{LAST_PHASE}.pt'
        shutil.copyfile(work / f'state_phase{LAST_PHASE}.json', cdir / f'cp1_state_phase{LAST_PHASE}.json')
        sha = sha256(model)
        ths = [threading.Thread(target=m68.val_job, args=(R, bud, cand(p), model, sha, st, s,
                                                          cdir / f'val_phase{LAST_PHASE}', 1))
               for st in (3, 1) for s in m67.VAL_SEEDS[st]]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
    ths = [threading.Thread(target=chain, args=(p,)) for p in PARENTS]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta.setdefault('wall_s', []).append(round(time.time() - t0, 1))
    _w(mp, meta)
    return cp1_finalize(out)


def _param_delta(a_path, b_path):
    """Mean |theta_b - theta_a| over all model parameters (state_dict float tensors) and the count."""
    import torch
    sa = torch.load(str(a_path), map_location='cpu', weights_only=False)['model']
    sb = torch.load(str(b_path), map_location='cpu', weights_only=False)['model']
    tot, n = 0.0, 0
    for k, v in sa.items():
        if not torch.is_floating_point(v):
            continue
        d = (sb[k].double() - v.double()).abs()
        tot += float(d.sum())
        n += d.numel()
    return tot / n, n


def mechanism(out):
    """Report only (brief): per phase mean |delta theta| per update ARM (committed per-phase checkpoints) vs CONTROL
    (only parent -> phase 0 (M69's committed phase-0 model = M68 CONTROL phase 0, byte-identical) and phase 0 ->
    phase 5 are committed), clip telemetry, training-episode alive means per phase for both arms."""
    out = pathlib.Path(out)
    res = {}
    for p in PARENTS:
        cdir = out / cand(p)
        ctrl = M68_DIR / m68.cand(p, 'ctrl')
        ra = [json.loads(l) for l in (cdir / 'train.jsonl').read_text().splitlines()] if (cdir / 'train.jsonl').exists() else []
        rc = [json.loads(l) for l in (ctrl / 'train.jsonl').read_text().splitlines()]
        ua, uc = phase_updates(ra), phase_updates(rc)
        r = {'arm_alive': phase_alive_means(ra), 'ctrl_alive': phase_alive_means(rc), 'arm_updates': ua,
             'ctrl_updates': uc, 'arm_delta': {}, 'ctrl_delta': {}}
        prev = m67.parent_model(p)
        for j in range(LAST_PHASE + 1):
            cur = cdir / f'cp1_model_phase{j}.pt'
            if not cur.exists():
                break
            d, n = _param_delta(prev, cur)
            r['arm_delta'][str(j)] = {'mean_abs_delta': d, 'per_update': d / ua[str(j)]['updates'], 'params': n}
            prev = cur
        if (cdir / f'cp1_model_phase{LAST_PHASE}.pt').exists():
            d, _ = _param_delta(m67.parent_model(p), cdir / f'cp1_model_phase{LAST_PHASE}.pt')
            r['arm_delta']['parent_to_5'] = {'mean_abs_delta': d}
            d, _ = _param_delta(cdir / 'cp1_model_phase0.pt', cdir / f'cp1_model_phase{LAST_PHASE}.pt')
            r['arm_delta']['0_to_5'] = {'mean_abs_delta': d,
                                        'per_update': d / sum(ua[str(j)]['updates'] for j in range(1, LAST_PHASE + 1))}
        c0 = M69_DIR / f'm69_arm_of_{p}' / 'cp1_model_phase0.pt'
        c5 = ctrl / 'cp2_model_phase5.pt'
        d0, _ = _param_delta(m67.parent_model(p), c0)
        r['ctrl_delta']['0'] = {'mean_abs_delta': d0, 'per_update': d0 / uc['0']['updates'],
                                'source': str(c0.relative_to(ROOT)), 'sha256': sha256(c0)}
        d05, _ = _param_delta(c0, c5)
        r['ctrl_delta']['0_to_5'] = {'mean_abs_delta': d05,
                                     'per_update': d05 / sum(uc[str(j)]['updates'] for j in range(1, LAST_PHASE + 1))}
        d, _ = _param_delta(m67.parent_model(p), c5)
        r['ctrl_delta']['parent_to_5'] = {'mean_abs_delta': d}
        res[str(p)] = r
    return res


def cp1_finalize(out):
    out = pathlib.Path(out)
    ref = m68_ctrl_reference()
    vals = {p: m68.val_summary(out / cand(p) / f'val_phase{LAST_PHASE}') for p in PARENTS}
    complete = all(v is not None for v in vals.values())
    lr_recs = {p: [json.loads((out / cand(p) / 'adam_lr' / f'phase{j}.json').read_text())
                   for j in range(LAST_PHASE + 1) if (out / cand(p) / 'adam_lr' / f'phase{j}.json').exists()]
               for p in PARENTS}
    lr_all = all(len(v) == LAST_PHASE + 1 and all(r['pass'] for r in v) for v in lr_recs.values())
    res = {'task': TASK_ID, 'checkpoint': 'CP1', 'preregistration': PREREGISTRATION, 'complete': complete,
           'arm_lr': ARM_LR, 'adam_lr_check_all_phases': lr_all,
           'adam_lr_by_phase': {str(p): [{'phase': r['phase'], 'lrs': r['lrs'], 'adam_step': r['adam_step'],
                                          'model_sha256': r['model_sha256']} for r in v] for p, v in lr_recs.items()},
           'm68_reference': {'ctrl_val_score': {str(k): v for k, v in ref['ctrl_val_score'].items()},
                             'ctrl_mean': float(ref['ctrl_mean']),
                             'parent_val_s3': {str(k): v for k, v in ref['parent_val_s3'].items()},
                             'ctrl_val_s3': {str(k): v for k, v in ref['ctrl_val_s3'].items()},
                             'ctrl_normal_clears': {str(k): v for k, v in ref['ctrl_normal_clears'].items()}},
           'brief_score_number': float(BRIEF_SCORE_NUMBER)}
    score = {p: (m67.val_score(v['s3']['mean_S'], v['s1']['clears']) if v else None) for p, v in vals.items()}
    if complete and lr_all:
        res['cp1'] = cp1_pass(score, {p: vals[p]['s1']['clears'] for p in PARENTS},
                              {p: vals[p]['s3']['mean_S'] for p in PARENTS},
                              {p: Fraction(str(ref['parent_val_s3'][p])) for p in PARENTS}, ref['ctrl_mean'])
    else:
        res['cp1'] = {'pass': False, 'reason': 'Adam lr check failed' if not lr_all
                      else 'incomplete (infrastructure failure, budget or wall stop)'}
    res['val'] = {cand(p): ({'S3_mean_S': float(v['s3']['mean_S']),
                             'S3_per_seed': [m61.episode_value(r) for r in v['s3']['per_seed']],
                             'S3_deaths': v['s3']['deaths'], 'N_clears': v['s1']['clears'], 'N_deaths': v['s1']['deaths'],
                             'bombs': v['s3']['bombs'] + v['s1']['bombs'],
                             'fatal_outward': (v['s3']['fatal_outward'] or 0) + (v['s1']['fatal_outward'] or 0),
                             'difficulty_ok': v['s3']['difficulty_ok'] and v['s1']['difficulty_ok'],
                             'val_score': float(score[p])} if v else None) for p, v in vals.items()}
    res['training'] = {}
    for p in PARENTS:
        cdir = out / cand(p)
        ph = [json.loads(l) for l in (cdir / 'phases.jsonl').read_text().splitlines()] if (cdir / 'phases.jsonl').exists() else []
        dif = [json.loads((cdir / 'difficulty' / f'phase{j}.json').read_text()) for j in range(LAST_PHASE + 1)
               if (cdir / 'difficulty' / f'phase{j}.json').exists()]
        res['training'][cand(p)] = {
            'phases_done': len(ph), 'decisions_per_s': [x['decisions_per_s'] for x in ph],
            'episodes_started': [x['episodes_started'] for x in ph], 'adam': [x['adam'] for x in ph],
            'difficulty_reported': [x['reported'] for x in dif],
            'model_phase5_sha256': sha256(cdir / f'cp1_model_phase{LAST_PHASE}.pt')
            if (cdir / f'cp1_model_phase{LAST_PHASE}.pt').exists() else None}
    try:
        res['mechanism_report_only'] = mechanism(out)
    except (FileNotFoundError, KeyError) as exc:
        res['mechanism_report_only'] = {'error': repr(exc)}
    bud = json.loads((out / 'cp1' / 'budget.json').read_text())
    res['decisions_checks'] = bud['checks_decisions']
    res['decisions_cp1_run'] = sum(bud['charged'].values())
    res['decisions_cp1_line'] = res['decisions_checks'] + res['decisions_cp1_run']
    res['decisions_by_kind'] = {k: sum(v for kk, v in bud['charged'].items() if kk.startswith(k))
                                for k in ('train_', 'val_')}
    res['skipped_jobs'] = [j for j in bud['jobs'] if 'skipped' in j or 'stopped' in j]
    res['failed_jobs'] = [j for j in bud['jobs'] if j.get('rc') not in (0, None)]
    res['hard_stop'] = CP1_HARD_STOP
    _w(out / 'cp1' / 'cp1.json', res)
    write_manifest(out)
    print(json.dumps({k: res[k] for k in ('cp1', 'decisions_cp1_line', 'val', 'adam_lr_check_all_phases')}, indent=1,
                     default=float))
    return 0


def write_manifest(out, name='SHA256SUMS'):
    out = pathlib.Path(out)
    files = sorted(q for q in out.rglob('*') if q.is_file() and not q.name.startswith('SHA256SUMS'))
    (out / name).write_text(''.join(f'{sha256(q)}  {q.relative_to(out)}\n' for q in files))


def cmd_recompute(a):
    """Recompute CP1 from the committed files (val reports, Adam lr of the committed checkpoints)."""
    out = pathlib.Path(a.evidence_dir)
    bad = []
    if (out / 'SHA256SUMS').exists():
        bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
               if sha256(out / n) != d]
    res = {'manifest_mismatches': bad}
    if (out / 'cp1' / 'cp1.json').exists():
        com = json.loads((out / 'cp1' / 'cp1.json').read_text())
        lr = {p: [lr_ok(adam_info(out / cand(p) / f'cp1_model_phase{j}.pt')['lrs']) for j in range(LAST_PHASE + 1)
                  if (out / cand(p) / f'cp1_model_phase{j}.pt').exists()] for p in PARENTS}
        res['adam_lr_reproduced'] = all(len(v) == LAST_PHASE + 1 and all(v) for v in lr.values()) == \
            com['adam_lr_check_all_phases']
        ref = m68_ctrl_reference()
        vals = {p: m68.val_summary(out / cand(p) / f'val_phase{LAST_PHASE}') for p in PARENTS}
        if all(v is not None for v in vals.values()) and com['adam_lr_check_all_phases']:
            score = {p: m67.val_score(v['s3']['mean_S'], v['s1']['clears']) for p, v in vals.items()}
            again = cp1_pass(score, {p: vals[p]['s1']['clears'] for p in PARENTS},
                             {p: vals[p]['s3']['mean_S'] for p in PARENTS},
                             {p: Fraction(str(ref['parent_val_s3'][p])) for p in PARENTS}, ref['ctrl_mean'])
            res['cp1_reproduced'] = json.loads(json.dumps(again, default=float)) == com['cp1']
            res['cp1_pass'] = again['pass']
        else:
            res['cp1_reproduced'] = com['cp1'].get('pass') is False
    print(json.dumps(res))
    ok = not bad and res.get('cp1_reproduced', True) and res.get('adam_lr_reproduced', True)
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
    for name in ('checks', 'cp1'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--work-dir', required=True)
        s.add_argument('--nothreads-shim', required=True)
        s.add_argument('--nproc', type=int, default=2)
        s.add_argument('--wall-limit-s', type=float, default=WALL_LIMIT_S,
                       help='no training phase starts after this many seconds of CP1 wall time')
    for name in ('cp1-finalize', 'recompute'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = ap.parse_args(argv)
    return {'checks': cmd_checks, 'cp1': cmd_cp1, 'cp1-finalize': lambda x: cp1_finalize(x.evidence_dir),
            'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
