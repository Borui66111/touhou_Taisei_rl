#!/usr/bin/env python3
"""M146 (LONG, lane B): new kinds of training phases for the weak rows -- TRAINING driver (evaluation: m146_broad_eval.py).

Brief claude/taisei-rsi-worker-brief-20261216-b.md, lane B 1 (supervisor Cycle 105).
H146: continuing LATEH-125 for 18 phases that include S3L, S5N, S2L, S4L and S2H raises genuine clears on those five rows,
inside the same stack.

THIN WRAPPER over the pinned M143 driver (m143_long_caps.py c87b3672..., never edited) and through it the pinned m139 / m111 /
m114 / m106 / m90 / m87 / m75 / m67 / m61 phase process. Constants and names are rebound only (`wire`):
  * ONE arm, BROAD, per lineage (48500 / 48600 / 48700): parent = LATEH-125 (M143's own gate on M139's committed
    cp1_model_phase125.pt, model + Adam); aux FIFO windows = M139's indices 118..125, digest-checked replay (M143's prepare143);
  * indices 126..143, 25,088 decisions per phase, the M139 recipe byte for byte as M143 SHORT used it, training cap 10,000 on
    every stage. ONE change = the schedule, j mod 6:
        0 S3 Lunatic, 1 S5 Normal, 2 S2 Lunatic, 3 S4 Lunatic, 4 S2 Hard, 5 S3 Hard   (3 phases each; S3H = the anchor);
  * Stage 2 was never trained in this chain: m139.CAP10_STAGES (4, 5, 6) -> (2, 4, 5, 6), which gives Stage 2 the 10,000 cap in
    M139's own apply and admits it to the smoke parser choices. Labels follow the recipe's code path: Stage 3 = v3.1, every other
    stage = v3-m3 (as M139's Stage 4), both replaced by the S30F action on overrides; rollouts keep the v1 fork.
  * rollout seeds 183000-183599 (200 per lineage); 183600-184999 (pipelines, CP2) are forbidden to rollouts.
Label condition = M143 Amendment A (amended_label_check): labels = 1 exactly on the Bombs the game accepted.
Step 0 (training part, two runner jobs): `--part identity` = window 100..107 + M139's OWN phase child on index 108 == its committed
  phase 108, rollouts AND per-update statistics, exactly. PPO updates are bit-identical on one CPU vendor and differ by ~1e-6
  between Intel and AMD even under the pinned math env (measured on committed pairs, see the README), so the check is like for
  like: the lineage whose committed M139 phases were made on this runner's vendor (AMD: 48600, Intel: 48700). A first attempt that
  compared an Intel runner with the AMD-made 48600 diverged at decision 12,348 and is kept as checks/identity_attempt1;
  `--part smoke` = window 118..125 + one smoke phase at index 126 for each never-trained (stage, difficulty) pair on the standing
  smoke seeds 47900+. Smoke phases are never counted.
Modes: phase / restore (children), m146-checks (step 0, training part), m146-train (runner), train-report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import threading

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))

M143_SHA256 = 'c87b36724364e1e425a74ba3a06721b69b2cdbf62d0218110359d30d71a87ab0'
if hashlib.sha256((HERE / 'm143_long_caps.py').read_bytes()).hexdigest() != M143_SHA256:
    raise SystemExit('M146: the pinned m143_long_caps.py differs')
import m143_long_caps as m143  # noqa: E402  (pinned; pins m139 and through it the recipe)

m139 = m143.m139
TASK_ID, EXPERIMENT, PREREG_MARK = 'M146', 'E47broadexposure', 'M146 preregistration'
OUT_DIR = HERE / 'evidence' / 'm146_broad_exposure_20261216'
RESULTS = m143.RESULTS
PARENTS = list(m143.PARENTS)
START, LO, HI = m143.START, m143.LO, m143.HI                      # 125, 126, 143
EASY, NORMAL, HARD, LUNATIC = 1, 2, 3, 4
SCHEDULE = {0: (3, LUNATIC), 1: (5, NORMAL), 2: (2, LUNATIC), 3: (4, LUNATIC), 4: (2, HARD), 5: (3, HARD)}   # j mod 6 (brief)
BROAD = 'broad'
CAP10 = m143.CAP10
# 'short' = M143's own check of M139's caps before its arm caps are applied; Stage 2 comes from CAP10_STAGES
CAPS = {m143.SHORT: {s: CAP10 for s in (2, 3, 4, 5, 6)}, BROAD: {s: CAP10 for s in (2, 3, 4, 5, 6)}}
CAP10_STAGES = (2, 4, 5, 6)
BLOCK146 = {48500: 183000, 48600: 183200, 48700: 183400}
LANE_B146 = (183000, 184999)
RESERVED = (183600, 184999)                                       # pipelines + CP2: never a rollout seed
SMOKES = ((3, LUNATIC), (5, NORMAL), (2, LUNATIC), (4, LUNATIC), (2, HARD))
SMOKE_STEPS = 12_288                                              # 24 rollouts of 512 (as M139)
WINDOW_PARENT = 48600                                             # lineage of the smoke part's window
IDENTITY_BY_VENDOR = {'AMD': 48600, 'Intel': 48700}               # lineage whose committed M139 phases ran on that CPU vendor
IDENTITY_INDEX = 108                                              # M139's own child on one committed M139 phase (brief)
UPDATE_KEYS = ('updates', 'steps', 'policy_loss', 'value_loss', 'entropy', 'explained_variance', 'grad_telemetry', 'aux')
PARTS = ('identity', 'smoke')
CHECKS_STOP = {'identity': 225_800, 'smoke': 262_200}             # 200,704 + 25,088 = 225,792; 200,704 + 61,440 = 262,144
TRAIN_JOB_STOP = m143.TRAIN_JOB_STOP                              # 653,000 (worst 652,288)
JOBS = {'checks': 'm146-step0-20261216', 'train': 'm146-train-20261216'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_M143_BIND, _M143_APPLY, M139_CAP10_STAGES = m143.bind, m143.apply143, tuple(m139.CAP10_STAGES)


def cand(p, arm=BROAD):
    if arm != BROAD:
        raise ValueError(arm)
    return f'm146_{arm}_of_{p}'


def broad_sd(j):
    """(stage, difficulty) of index j in 126..143."""
    return m143.m143_sd(j)


def smoke_key(s, d):
    return f's{s}d{d}'


# ------------------------------------------------------------------ step-0 record (pure; tested)
def train_part_ok(r):
    """Both training records: M139's identity (window 100..107) and the window 118..125 with the five smoke phases."""
    ident, smoke = r.get('identity') or {}, r.get('smoke') or {}
    it, sm = ident.get('identity_train') or {}, smoke.get('smoke') or {}
    return bool((ident.get('window_at_107') or {}).get('ok') and (smoke.get('window') or {}).get('ok')
                and sorted(it) == [str(IDENTITY_INDEX)] and ident.get('same_vendor') is True
                and all(it[k].get(x) is True for k in it for x in m143.IDENT_KEYS + ('update_stats_identical',))
                and smoke.get('n_phases') == m143.N_PHASES143
                and all(sm.get(smoke_key(*x), {}).get('pass') is True for x in SMOKES))


def checks_passed(out_dir=None):
    """Step 0 = three committed records: checks/identity, checks/smoke (this file) and checks/eval (m146_broad_eval.py)."""
    d = pathlib.Path(out_dir or OUT_DIR) / 'checks'
    rec = {}
    for k in PARTS + ('eval',):
        f = d / k / 'checks.json'
        if not f.exists():
            return False
        rec[k] = json.loads(f.read_text())
    return bool(train_part_ok(rec) and rec['eval'].get('pass') is True)


# ------------------------------------------------------------------ wiring
def bind():
    """M143's bind() on the rebound names; M87's lane range and budget line are M146's."""
    m87 = _M143_BIND()
    m87.M87_BUDGET = 20_000_000
    return m87


def apply146():
    """M143's apply143 (M139's recipe, the schedule for 126..143, N_PHASES 144, the difficulty of the one stage trained, the
    reserved range) on the rebound constants; fails closed unless every trained stage has the 10,000 cap."""
    m75 = _M143_APPLY()
    if any(m75.m61.TRAIN_CAP.get(s) != CAP10 for s in CAP10_STAGES + (3,)):
        raise SystemExit(f'unexpected training caps {m75.m61.TRAIN_CAP}')
    return m75


def wire():
    """Constants / names of the pinned M143 module -> M146 (and Stage 2 among M139's 10k-cap stages)."""
    for k, v in dict(TASK_ID=TASK_ID, EXPERIMENT=EXPERIMENT, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, SCHEDULE=dict(SCHEDULE),
                     LONG=BROAD, ARMS=(BROAD,), CAPS=CAPS, BLOCK143=dict(BLOCK146), LANE_A143=LANE_B146, RESERVED=RESERVED,
                     SMOKES=SMOKES, SMOKE_STEPS=SMOKE_STEPS, MECH_STAGES=(2, 4, 5), JOBS=JOBS, ME=list(ME), cand=cand,
                     checks_passed=checks_passed, bind=bind, apply143=apply146).items():
        if not hasattr(m143, k):
            raise SystemExit(f'm143 has no {k}')
        setattr(m143, k, v)
    m139.CAP10_STAGES = CAP10_STAGES
    return m143


wire()


# ------------------------------------------------------------------ step 0, training part
def smoke_result(cdir, s, diff):
    """M143's smoke acceptance (stage / difficulty at every state, cap, rows, masks, smoke seeds) with Amendment A's label
    condition in place of M111's stricter one; label count = confirmed Bombs."""
    import numpy as np
    r = m143.smoke_result(cdir, s, diff)
    if 'decisions' not in r:
        return r
    steps = m139.wire114().read_gz(cdir / 'steps' / f'phase{LO}.steps.jsonl.gz')
    brec, dif, sk = (json.loads((cdir / k / f'phase{LO}.json').read_text()) for k in ('bomb', 'difficulty', 'skill'))
    lab = np.load(cdir / 'labels' / f'phase{LO}.npz')['v31']
    am = m143.amended_label_check(np.load(cdir / 'skill' / f'phase{LO}.labels.npz')['skill'], brec, steps, sk.get('ok'))
    r.pop('continues_past_10k', None)
    r.update(difficulty=diff, amended_label_check=am, labels_in_range=all(0 <= int(x) < 18 for x in lab),
             labels_equal_steps_log=[int(x) for x in lab] == [int(x['v31']) for x in steps],
             life_losses=len(brec.get('life_losses', [])))
    r['pass'] = bool(len(steps) == SMOKE_STEPS == len(lab) and r['stage_rows'] == [s] and dif.get('reported') == [diff]
                     and dif.get('stage_ids') == [s] and dif.get('pre_step_states_checked') == SMOKE_STEPS
                     and sk.get('ok') and sk.get('stage') == s and sk.get('difficulty') == diff
                     and sk.get('max_frames') == CAP10 and sk.get('force_skill_none') is False and am['ok']
                     and am['labels'] == am['confirmed'] and r['labels_in_range'] and r['labels_equal_steps_log']
                     and r['label_mask_valid_share'] is not None and r['label_mask_valid_share'] > 0.5
                     and all(n <= CAP10 for _, n in r['episodes'])
                     and all(m139.SMOKE_BLOCK139[0] <= e <= m139.SMOKE_BLOCK139[1] for e, _ in r['episodes']))
    return r


PIN_FILES = ('m143_long_caps.py', 'm139_hard_exposure.py', 'm111_late_exposure.py', 'm114_mix_curriculum.py',
             'm106_learned_bomb.py', 'm109_stage_exposure.py', 'm90_scale_distill.py', 'm87_shield_distill.py',
             'm75_scale_ppo.py', 'm67_v4_demo_ppo.py', 'm61_stage3_ppo.py', 'tti_shield_bomb.py', 'tti_shield_ext.py',
             'm98_shield_bomb.py')


def vendor_of(model_name):
    """'AMD' / 'Intel' from a /proc/cpuinfo model name (else None)."""
    s = str(model_name).upper()
    return 'AMD' if 'AMD' in s else 'Intel' if 'INTEL' in s else None


def update_stats(train_jsonl, j):
    return [{k: r.get(k) for k in UPDATE_KEYS} for r in map(json.loads, pathlib.Path(train_jsonl).read_text().splitlines())
            if r.get('phase') == j]


def cmd_checks(a):
    """Step 0, one training part (fail closed; before the preregistration)."""
    m75 = (m139.bind() if a.part == 'identity' else m143.bind()).apply87()
    vendor = vendor_of(m75.cpu_record()['model_name'])
    if a.part == 'identity' and vendor not in IDENTITY_BY_VENDOR:
        sys.exit(f'identity: no committed M139 phase for this CPU vendor ({vendor})')
    p = IDENTITY_BY_VENDOR[vendor] if a.part == 'identity' else WINDOW_PARENT
    m67 = m75.m67
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, min(int(a.hard_stop), CHECKS_STOP[a.part]))
    bud.write()
    R = m75.Run(a)
    rec = {'task': TASK_ID, 'part': a.part, 'cpu': m75.cpu_record(),
           'lateh_gates': {str(q): m143.lateh_model(q)[1] for q in PARENTS},
           'pins': {f: m143.sha256(HERE / f) for f in PIN_FILES}, 'driver_sha256': m143.sha256(__file__),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')}}

    def done(ok, why=None):
        rec.update({'pass': bool(ok)}, **({'failed': why} if why else {}))
        rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
        m139._wj(out / 'checks.json', rec)
        print(json.dumps({k: rec.get(k) for k in ('part', 'pass', 'failed', 'decisions', 'identity_train', 'smoke')}, default=str))
        return 0 if ok else 1
    if a.part == 'identity':                             # M139's own work dir at index 107 and its own phase child
        r107 = {}
        wi = m139.wire114().prepare(a, R, bud, p, r107, m139.START, f'm146_ident_of_{p}')
        rec['window_at_107'] = r107.get('window')
        if wi is None:
            return done(False, 'window restore (107) failed')
        m114, j = m143.wire114(), IDENTITY_INDEX
        cdir, src = out / 'identity_train' / f'm146_ident_of_{p}', m143.lateh_dir(p)
        r = m114.identity_phase(a, R, bud, out, p, j, wi, cdir)
        theirs = update_stats(src / 'train.jsonl', j)
        r['update_stats_identical'] = bool(theirs) and update_stats(cdir / 'train.jsonl', j) == theirs
        r['updates_compared'] = len(theirs)
        made = json.loads((src.parent / 'runner_job.json').read_text())['cpu']['model_name']
        rec.update(identity_train={str(j): r}, lineage=p, committed_phase_cpu=made, same_vendor=vendor_of(made) == vendor)
        return done(rec['same_vendor'] and all(r.get(x) is True for x in m143.IDENT_KEYS + ('update_stats_identical',)))
    names = {x: f'm146_smoke{smoke_key(*x)}_of_{p}' for x in SMOKES}
    ws = m143.prepare143(a, R, bud, p, rec, list(names.values()))
    if ws is None:
        return done(False, 'window restore (125) failed')
    m114 = m143.wire114(BROAD)
    m61 = m143.bind().apply87().m61
    rec.update(n_phases=m61.N_PHASES, seed_audit=m61.seed_audit(), blocks={str(q): list(m61.block_of(q)) for q in PARENTS},
               schedule={str(j): [m61.phase_stage(j)] + list(broad_sd(j)) for j in range(LO, HI + 1)},
               train_cap={str(k): v for k, v in m61.TRAIN_CAP.items()})
    smoke = {}

    def run_smoke(x):
        s, d = x
        cdir = out / 'smoke' / names[x]
        cmd = m114._phase_cmd(a, p, LO, ws[names[x]], cdir, BROAD, ['--smoke-stage', str(s), '--smoke-difficulty', str(d),
                                                                    '--smoke-steps', str(SMOKE_STEPS), '--smoke-warmup', '0'])
        rc = R.job(bud, f'smoke_{smoke_key(s, d)}', SMOKE_STEPS, cmd, str(out / f'smoke_{smoke_key(s, d)}.log'), 0)[0]
        smoke[x] = {'rc': rc, 'cdir': cdir}
    ths = [threading.Thread(target=run_smoke, args=(x,)) for x in SMOKES]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    rec['smoke'] = {smoke_key(*x): dict(smoke_result(smoke[x]['cdir'], *x), rc=smoke[x]['rc']) for x in SMOKES}
    return done(all(v['pass'] for v in rec['smoke'].values()))


# ------------------------------------------------------------------ worker side
def train_integrity(results=RESULTS):
    per = {str(p): m143.lineage_report(p, BROAD, results) for p in PARENTS}
    return {'per_lineage': per, 'pass': all(r['pass'] for r in per.values()), 'decisions': sum(r['decisions'] for r in per.values())}


def dataset_card(results=RESULTS):
    d = pathlib.Path(results) / JOBS['train']
    files = sorted(str(f.relative_to(HERE)) for f in d.glob(f'train-{BROAD}-*/*/labels/phase*.npz'))
    return {'name': 'M146 BROAD continuation training rollouts and labels', 'task': TASK_ID, 'arm': BROAD,
            'created_by': 'lane B worker', 'source': 'GitHub-hosted runner jobs ' + JOBS['train'],
            'parents': 'M139 LATEH index-125 (3 lineages), sha256 ' + json.dumps({str(k): v for k, v in m143.LATEH_SHA.items()}),
            'seeds': {'rollouts': {str(p): [BLOCK146[p], BLOCK146[p] + m143.BLOCK_WIDTH143 - 1] for p in PARENTS}},
            'schedule': 'indices 126..143, j mod 6: 0 S3 Lunatic, 1 S5 Normal, 2 S2 Lunatic, 3 S4 Lunatic, 4 S2 Hard, 5 S3 Hard',
            'decisions_per_phase': m143.PHASE_DECISIONS, 'train_cap_frames': {str(k): v for k, v in CAPS[BROAD].items()},
            'labels': {'movement': 'v3.1 (Stage 3) / v3-m3 (Stages 2, 4, 5), replaced by the S30F action on overrides',
                       'skill': 'M98 rule: 1 on rule-Bomb decisions (request AND Bomb valid under the native mask)'},
            'aux_fifo_start': 'M139 LATEH indices 118..125 (digest-checked replay)',
            'excluded': 'dev 42152-42167, the sealed range, pipelines and CP2 183600-184999',
            'files_labels_npz': files, 'licence': 'project-internal research data'}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'phase':
        if '--identity' in argv:
            m139.CAP10_STAGES = M139_CAP10_STAGES        # M139's own child runs on its own constants
            p = int(argv[argv.index('--parent') + 1])
            if p not in IDENTITY_BY_VENDOR.values():
                sys.exit('identity: the lineages of IDENTITY_BY_VENDOR only')
            m143.IDENTITY_TRAIN = (p, (IDENTITY_INDEX,))
        return m143.cmd_phase(argv)
    if argv and argv[0] == 'restore':                    # indices 118..125 (M139's commits); 100..107 re-enter m139 itself
        return m143.wire114().cmd_restore(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m146-checks', 'm146-train'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=TRAIN_JOB_STOP)
        s.add_argument('--wall-limit-s', type=float, default=m143.JOB_WALL_S)
        if name == 'm146-checks':
            s.add_argument('--part', choices=list(PARTS), required=True)
        else:
            s.add_argument('--parent', required=True)
            s.add_argument('--arm', choices=[BROAD], default=BROAD)
    s = sub.add_parser('train-report')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode == 'm146-checks':
        return cmd_checks(a)
    if a.mode == 'm146-train':
        if a.hard_stop > TRAIN_JOB_STOP:
            sys.exit('per-job hard stop above the line')
        return m143.cmd_train(a)
    r = train_integrity()
    m139._wj(pathlib.Path(a.out_dir) / 'train' / 'train.json', r)
    m139._wj(pathlib.Path(a.out_dir) / 'train' / 'DATASET_CARD.json', dataset_card())
    print(json.dumps({'pass': r['pass'], 'decisions': r['decisions'],
                      'per_lineage': {p: {k: v for k, v in x.items() if isinstance(v, (bool, int, float, str))}
                                      for p, x in r['per_lineage'].items()}}, indent=1))
    return 0 if r['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
