#!/usr/bin/env python3
"""M63 / E28r: replicate the M61 recipe with fresh training seeds and a new torch seed; preregistered Stage 1 deaths
criterion (claude/taisei-rsi-worker-brief-20261203-b.md task M63, rank 1; supervisor Cycle 24).

This file is a THIN WRAPPER around research/rsi/m61_stage3_ppo.py. The M61 driver is imported and run unchanged
(byte-identical file, sha256 pinned below and checked at start-up); every training, evaluation, labelling,
aux-buffer and card code path is M61's own function. The wrapper only:
  1. sets the training-seed blocks (m61.BLOCK) to 80000+ (48500), 81100+ (48600), 82200+ (48700) and adds the M61
     blocks 76700-79899 to the forbidden list (m61.FORBIDDEN_RANGES);
  2. offsets the torch / numpy / python RNG seed of every training process by TORCH_SEED_OFFSET (M61: 100 * p + j;
     M63: 100 * p + j + 1,000,000) by wrapping native_rl.torch_ppo.train in the training child (the `seed` keyword
     only; every other keyword passes through untouched). The actual seed of each process is written to
     <candidate>/torch_seeds.jsonl. (phases.jsonl keeps M61's field `torch_seed` = the M61 formula value 100 * p + j;
     the actual seed is that value + 1,000,000.) The aux-minibatch RNG default_rng([p, j]) is M61's, unchanged;
  3. names the task / preregistration / candidates (m61.TASK_ID, PREREGISTRATION, cand -> e28r_s3ppo_of_<p>) and
     points child processes at this file (m61.ME), which re-applies 1-3 and then calls M61's child function;
  4. orchestration of one candidate (m61._chain replaced by chain() below): identical to M61's except that the
     mechanism replay is not run (cut before the preregistration: budget, see BUDGET) and the learning curve adds
     Stage 1 on 42152-42155 (brief: "with Stage 1 added if it is cheap");
  5. adds the H63 verdict (Stage 1 deaths) and the M63 report-only blocks on top of M61's aggregate().

H63 (brief verbatim): the M61 recipe, rerun from the same three M54 E24 parents with new training game seeds and a new
  torch seed, reduces Stage 1 Easy deaths well below the parents' (sum D 40) without losing clears.
Primary evaluation (M61's, unchanged): Stage 1 Easy, 16 dev seeds 42152-42167, 20k cap, wall mask on, deterministic:
  clears C and deaths D per candidate. Stage 3 Easy 16 dev seeds 10k: S8 / S16, report-only here.
Criteria (brief verbatim; parents from M54: C 16 / 13 / 14 = 43, D 7 / 20 / 13 = 40):
  H63 SUPPORTED  all of: sum D over the three children <= 30; D(child) < D(parent) on >= 2/3 candidates;
                 C(child) >= C(parent) - 1 on every candidate (>= 15 / 12 / 13); Bombs 0 and fatal outward-wall 0 in
                 the primary evaluations (counted over every evaluation episode of both stages, as M61 counts its
                 guard: the stricter reading).
  H63 FALSIFIED  sum D >= 36, or sum C < 41.
  otherwise INDETERMINATE; any incomplete candidate -> INDETERMINATE.
  Overlap rule (written before the result): the SUPPORTED and FALSIFIED conditions can both hold only when sum C = 40
  (every candidate exactly at parent - 1) with sum D <= 30; then FALSIFIED wins (a falsifier holds).
Budget: <= 1,300,000 decisions per candidate, hard stop 4,000,000 total including the checks; every process <= 2 h;
  whole native run <= 3.5 h (projection from the checks).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import shutil
import sys
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m61_stage3_ppo as m61  # noqa: E402

M61_SHA256 = '2cadecdeec48659cdcd467a8d1674dc467f5f88e4ae43f1413ab17cbd1fc36f9'   # m61_stage3_ppo.py @ db7873b3 / f0762084
PREREGISTRATION = 'T-20261128-193'
TASK_ID, EXPERIMENT = 'M63', 'E28r'
PARENTS = list(m61.PARENTS)
BLOCK = {48500: 80000, 48600: 81100, 48700: 82200}
M61_BLOCKS = (76700, 79899)          # M61 used 76700+ / 77800+ / 78900+ (width 1,000); every M61 block is forbidden
FORBIDDEN_RANGES = list(m61.FORBIDDEN_RANGES) + [M61_BLOCKS]
TORCH_SEED_OFFSET = 1_000_000        # M61 process j of parent p: 100 p + j (4,850,000 - 4,870,011); M63: + 1,000,000
SEED_ENV = 'M63_TORCH_SEED_OFFSET'   # checks only: 0 reproduces M61's committed smoke (proof the code path is M61's)
PARENT_C = {48500: 16, 48600: 13, 48700: 14}
PARENT_D = {48500: 7, 48600: 20, 48700: 13}
SUPPORT_SUM_D, FALSIFY_SUM_D, FALSIFY_SUM_C = 30, 36, 41
HARD_STOP_CAND, HARD_STOP_TOTAL = 1_300_000, 4_000_000
M61_DIR = HERE / 'evidence' / 'm61_stage3_ppo_20261203'
E25_DIR = HERE / 'evidence' / 'e25_t3_budget_scaling_20261201'
LC_S1_SEEDS = list(m61.LC_SEEDS)     # 42152-42155, Stage 1 20k (report only)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
CHILD_MODES = ('rebuild', 'phase', 'episode', 'maskoff', 'mech', 'card-label')


def cand(p):
    return f'e28r_s3ppo_of_{p}'


def m61_file_ok():
    return m61.sha256(pathlib.Path(m61.__file__)) == M61_SHA256


def apply():
    """Patch M61's module globals (seed blocks, forbidden list, names, budget, child entry point)."""
    if not m61_file_ok():
        raise SystemExit('m61_stage3_ppo.py differs from the pinned M61 driver (sha256) -- refusing to run')
    m61.BLOCK = dict(BLOCK)
    m61.FORBIDDEN_RANGES = list(FORBIDDEN_RANGES)
    m61.PREREGISTRATION, m61.TASK_ID, m61.EXPERIMENT = PREREGISTRATION, TASK_ID, EXPERIMENT
    m61.cand = cand
    m61.ME = list(ME)
    m61.HARD_STOP_CAND, m61.HARD_STOP_TOTAL = HARD_STOP_CAND, HARD_STOP_TOTAL
    m61._chain = chain
    m61.finalize = finalize


def torch_seed_offset():
    return int(os.environ.get(SEED_ENV, TORCH_SEED_OFFSET))


def actual_torch_seed(p, j, offset=TORCH_SEED_OFFSET):
    return 100 * p + j + offset


def install_seed_offset(cdir, phase):
    """Wrap native_rl.torch_ppo.train in this (training) process: seed -> seed + offset; log the actual seed."""
    from native_rl import torch_ppo
    orig = torch_ppo.train
    off = torch_seed_offset()

    def train(cfg, **kw):
        s = int(kw['seed']) + off
        pathlib.Path(cdir).mkdir(parents=True, exist_ok=True)
        with open(pathlib.Path(cdir) / 'torch_seeds.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps({'phase': phase, 'm61_formula_seed': int(kw['seed']), 'offset': off,
                                'torch_seed': s}, sort_keys=True) + '\n')
        return orig(cfg, **dict(kw, seed=s))
    torch_ppo.train = train


# ------------------------------------------------------------------ pure helpers (tested)
def seed_audit():
    return m61.seed_audit()


def verdict_h63(C, D, guard, complete):
    """C, D: {parent: Stage 1 clears / deaths}; guard {'bombs', 'fatal_outward'}; complete: all candidates done."""
    ev = {'evaluation_complete': bool(complete), 'parent_C': {str(p): PARENT_C[p] for p in PARENTS},
          'parent_D': {str(p): PARENT_D[p] for p in PARENTS}, 'support_sum_D_max': SUPPORT_SUM_D,
          'falsify_sum_D_min': FALSIFY_SUM_D, 'falsify_sum_C_below': FALSIFY_SUM_C}
    if not complete or len(C) != len(PARENTS) or len(D) != len(PARENTS):
        return 'INDETERMINATE', dict(ev, reason='incomplete candidate (infrastructure failure or budget stop)')
    sd, sc = sum(D.values()), sum(C.values())
    fewer = sum(D[p] < PARENT_D[p] for p in PARENTS)
    keep = all(C[p] >= PARENT_C[p] - 1 for p in PARENTS)
    ev.update({'C': {str(p): C[p] for p in PARENTS}, 'D': {str(p): D[p] for p in PARENTS}, 'sum_C': sc, 'sum_D': sd,
               'candidates_fewer_deaths_than_parent': fewer, 'clears_ge_parent_minus_1_every_candidate': keep,
               'guard': guard})
    if sd >= FALSIFY_SUM_D or sc < FALSIFY_SUM_C:
        return 'FALSIFIED', ev
    if sd <= SUPPORT_SUM_D and fewer >= 2 and keep and guard['bombs'] == 0 and guard['fatal_outward'] == 0:
        return 'SUPPORTED', ev
    return 'INDETERMINATE', ev


def project(rate, m61_meta, m61_rate, n_slots=2):
    """(d) Whole-run wall projection from M61's committed per-job wall times, scaled by this machine's probe speed
    (M61 probe rate / this probe rate, per stage), without the mechanism replay and with the Stage 1 learning curve
    (4 Stage 1 episodes, M61's mean Stage 1 eval time each)."""
    sc = {st: m61_rate[st]['decisions_per_s'] / rate[st]['decisions_per_s'] for st in ('s3', 's1')}
    scale = max(sc.values())
    per = {}
    for j in m61_meta['jobs']:
        n, c = j.get('job', ''), j.get('candidate')
        if 'skipped' in j or not j.get('wall_s') or c is None:
            continue
        if n.startswith('card_'):
            k = 'card'
        elif '_lc_phase5_' in n:
            k = 'lc_s3'
        elif '_phase' in n:
            k = 'train'
        elif '_eval_s3_' in n:
            k = 'eval_s3'
        elif '_eval_s1_' in n:
            k = 'eval_s1'
        elif '_maskoff_' in n:
            k = 'maskoff'
        else:
            continue                      # mechanism replay: cut
        per.setdefault(c, {}).setdefault(k, 0.0)
        per[c][k] += j['wall_s']
    n_s1 = {c: sum(1 for j in m61_meta['jobs'] if j.get('candidate') == c and '_eval_s1_' in j.get('job', '')
                   and j.get('wall_s')) for c in per}
    for c in per:
        per[c]['lc_s1'] = len(LC_S1_SEEDS) * per[c]['eval_s1'] / n_s1[c]
    cpu = scale * math.fsum(v for d in per.values() for v in d.values())
    chain = scale * max(d['train'] for d in per.values()) * math.ceil(len(PARENTS) / n_slots)
    wall = max(cpu / n_slots, chain)
    return {'scale_vs_m61': scale, 'scale_by_stage': sc, 'm61_per_candidate_wall_s': per, 'cpu_s': cpu,
            'chain_s': chain, 'projected_wall_s': wall, 'limit_s': m61.WALL_LIMIT_S,
            'within_limit': wall <= m61.WALL_LIMIT_S,
            'note': 'mechanism replay cut (budget); Stage 1 learning curve added'}


# ------------------------------------------------------------------ orchestration of one candidate (M61 _chain, see 4.)
def chain(a, bud, out, p, t_start):
    name = cand(p)
    cdir = out / name
    work = pathlib.Path(a.work_dir) / name
    cdir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    deadline = t_start + m61.REPORT_ONLY_DEADLINE_S
    side = []
    for j in range(m61.N_PHASES):
        worst = m61.phase_total(j)
        job = f'{name}_phase{j}'
        if not bud.reserve(name, worst):
            bud.note({'job': job, 'candidate': name, 'skipped': 'hard_stop'})
            return
        rc, wall = m61._run(m61._phase_cmd(a, p, j, work, cdir), str(work / f'phase{j}.log'), prio=0)
        ok = rc == 0 and (work / f'state_phase{j}.json').exists()
        bud.settle(name, worst, worst, {'job': job, 'candidate': name, 'rc': rc, 'wall_s': wall, 'decisions': worst})
        if not ok:
            return
        if j == m61.LC_PHASE:
            lcm = cdir / f'lc_phase{m61.LC_PHASE}.pt'
            sha = m61.sha256(lcm)
            for stage, seeds in ((3, m61.LC_SEEDS), (1, LC_S1_SEEDS)):
                for s in seeds:
                    t = threading.Thread(target=m61._eval_job, args=(a, bud, name, lcm, sha, stage, s,
                                                                     cdir / f'lc_phase{m61.LC_PHASE}', 3, deadline))
                    t.start()
                    side.append(t)
    model = cdir / 'model.pt'
    sha = m61.sha256(model)
    ts = []
    for stage, seeds in ((3, m61.S3_EVAL), (1, m61.S1_EVAL)):
        for s in seeds:
            t = threading.Thread(target=m61._eval_job, args=(a, bud, name, model, sha, stage, s, cdir / f'eval_s{stage}', 1))
            t.start()
            ts.append(t)
    for t in ts:
        t.join()
    rep = [threading.Thread(target=m61._maskoff_job, args=(a, bud, name, model, sha, s, cdir / 'maskoff', deadline))
           for s in m61.MASKOFF_SEEDS]
    for t in rep:
        t.start()
    for t in rep + side:
        t.join()
    m61._card_jobs(a, bud, name, cdir, deadline)


# ------------------------------------------------------------------ aggregation
def _lc_stage1(cdir):
    d = cdir / f'lc_phase{m61.LC_PHASE}'
    if not all((d / f's1_{s}.report.jsonl.gz').exists() for s in LC_S1_SEEDS):
        return None
    rep = {s: m61.read_gz(d / f's1_{s}.report.jsonl.gz')[0] for s in LC_S1_SEEDS}
    return {'after_phase_index': m61.LC_PHASE, 'seeds': LC_S1_SEEDS,
            'deaths': {str(s): int(r['deaths']) for s, r in rep.items()},
            'won': {str(s): bool(r.get('won')) for s, r in rep.items()},
            'sum_deaths_after_phase5': sum(int(r['deaths']) for r in rep.values())}


def aggregate(out):
    out = pathlib.Path(out)
    res = m61.aggregate(out)
    res['schema'] = 'm63_e28r_replicate_v1'
    h61 = {'verdict': res.pop('verdict_h61'), 'evidence': res.pop('verdict_h61_evidence'),
           'label': 'report only: M61 criteria applied to the replication (a second look at H61, not a test)'}
    C, D = {}, {}
    guard = {'bombs': 0, 'fatal_outward': 0}
    complete = True
    m61res = json.loads((M61_DIR / 'result.json').read_text())
    for p in PARENTS:
        c = res['candidates'][cand(p)]
        complete &= bool(c.get('complete'))
        if c.get('complete'):
            C[p], D[p] = c['stage1_clears'], c['stage1_deaths']
            for st in ('eval_stage3', 'eval_stage1'):
                guard['bombs'] += c[st]['bombs']
                guard['fatal_outward'] += c[st]['fatal_outward'] or 0
            ts = out / cand(p) / 'torch_seeds.jsonl'
            c['torch_seeds'] = [json.loads(l) for l in ts.read_text().splitlines()] if ts.exists() else None
            c['learning_curve_stage1_report_only'] = _lc_stage1(out / cand(p))
            c['stage1_per_seed'] = [{'seed': r['seed'], 'won': bool(r['won']), 'deaths': r['deaths'],
                                     'alive': r['alive']} for r in c['eval_stage1']['per_seed']]
    v, ev = verdict_h63(C, D, guard, complete)
    m61c = {p: m61res['candidates'][f'e28_s3ppo_of_{p}'] for p in PARENTS}
    pooled = None
    if len(C) == len(PARENTS):
        pooled = {'label': 'post hoc: M61 (6 children incl. M63) vs 6 parent copies; not a test',
                  'sum_D_children': sum(D.values()) + sum(m61c[p]['stage1_deaths'] for p in PARENTS),
                  'sum_C_children': sum(C.values()) + sum(m61c[p]['stage1_clears'] for p in PARENTS),
                  'sum_D_parents_x2': 2 * sum(PARENT_D.values()), 'sum_C_parents_x2': 2 * sum(PARENT_C.values())}
    vs = {'label': 'not matched (different training budgets / lines); report only',
          'm61': {str(p): {'C': m61c[p]['stage1_clears'], 'D': m61c[p]['stage1_deaths'], 'S8': m61c[p]['S8'],
                           'S16': m61c[p]['S16']} for p in PARENTS},
          'm60_oracle': res['vs_m60_report_only']['m60']['oracle'],
          'e25_total_D': 38, 'm60_oracle_total_D': 31}
    res.pop('vs_m60_report_only', None)
    res.update(verdict_h63=v, verdict_h63_evidence=ev, h61_criteria_report_only=h61,
               pooled_with_m61_report_only=pooled, comparisons_report_only=vs,
               torch_seed_offset=TORCH_SEED_OFFSET, training_seed_blocks={str(p): BLOCK[p] for p in PARENTS},
               m61_driver_sha256=M61_SHA256, hard_stop_total=HARD_STOP_TOTAL)
    return res


def finalize(out):
    out = pathlib.Path(out)
    res = aggregate(out)
    (out / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True, default=float) + '\n')
    m61.write_manifest(out)
    print(json.dumps({'verdict_h63': res['verdict_h63'], 'evidence': res['verdict_h63_evidence']}, indent=2,
                     default=float))
    return 0


def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
           if m61.sha256(out / n) != d]
    cards = {q: q.read_text() for q in out.glob('*/DATASET_CARD.json')}
    again = aggregate(out)
    same_cards = all(q.read_text() == t for q, t in cards.items())
    for q, t in cards.items():
        q.write_text(t)
    com = json.loads((out / 'result.json').read_text())
    same = json.loads(json.dumps(again, sort_keys=True, default=float)) == com
    print(json.dumps({'manifest_mismatches': bad, 'result_reproduced': same, 'cards_reproduced': same_cards,
                      'verdict_h63': again['verdict_h63']}))
    return 0 if (same and same_cards and not bad) else 1


# ------------------------------------------------------------------ checks
def _same_gz(x, y):
    return m61.read_gz(x) == m61.read_gz(y)


M61_CHECKOUT = '/home/claude/rsi/'   # M61's checkout root, embedded in its checkpoints' config (library_path)


def resave_sha(ckpt, old_root, new_root):
    """sha256 of `ckpt` re-saved by torch.save under the same file name after replacing only the checkout root in the
    embedded config paths (library_path / resource_path). torch_ppo checkpoints embed asdict(EnvConfig), so two runs
    with identical weights / optimizer / RNG differ in bytes when the repository lives in a different directory."""
    import tempfile
    import torch
    o = torch.load(ckpt, weights_only=False, map_location='cpu')
    for k in ('library_path', 'resource_path'):
        if o['config'].get(k):
            o['config'][k] = o['config'][k].replace(old_root, new_root)
    with tempfile.TemporaryDirectory() as d:
        q = pathlib.Path(d) / (pathlib.Path(ckpt).name + '.tmp')      # torch_ppo saves to <name>.tmp, then renames
        torch.save(o, q)
        return m61.sha256(q)


def cmd_checks(a):
    """M61's checks (a) eval-path identity vs M54, (b) full aux-buffer rebuild, (c) smoke twice with the M63 torch
    seed; plus (a') the eval-path rows vs M61's committed check rows, (c') the smoke with M61's torch seed reproduces
    M61's committed smoke step / train / label / aux-norm logs and phase records, and (c'') the M63 smoke differs
    from M61's (the new seed acts)."""
    out = pathlib.Path(a.out_dir) / 'checks'
    if os.environ.get(SEED_ENV) is not None:
        sys.exit(f'{SEED_ENV} must not be set')
    rc = m61.cmd_checks(a)
    chk = json.loads((out / 'checks.json').read_text())
    work = pathlib.Path(a.work_dir)
    sw, sc = work / 'smoke_M61seed', out / 'smoke_M61seed'
    for d in (sw, sc):
        if d.exists():
            shutil.rmtree(d)
    sw.mkdir(parents=True)
    os.environ[SEED_ENV] = '0'
    try:
        r = {}
        for j, st, steps, warm in ((0, 3, m61.SMOKE_STEPS, m61.SMOKE_WARMUP), (1, 1, m61.SMOKE_STEPS, 0)):
            rcj, wall = m61._run(m61._phase_cmd(a, 48500, j, sw, sc, smoke=(st, steps, warm)), str(sw / f'phase{j}.log'))
            r[f'phase{j}'] = {'rc': rcj, 'wall_s': wall}
            chk['decisions'][f'smoke_M61seed_phase{j}'] = steps
    finally:
        del os.environ[SEED_ENV]
    (out / 'smoke_M61seed_jobs.json').write_text(json.dumps(r, indent=1, sort_keys=True) + '\n')
    return extra_checks(a, chk, rc)


def cmd_checks_extra(a):
    """Re-evaluate the M63 extra checks from the files a previous `checks` left (no simulator run)."""
    out = pathlib.Path(a.out_dir) / 'checks'
    chk = json.loads((out / 'checks.json').read_text())
    chk['all_pass'] = chk.get('m61_checks_all_pass', chk['all_pass'])
    return extra_checks(a, chk, None)


def extra_checks(a, chk, rc):
    out = pathlib.Path(a.out_dir) / 'checks'
    work = pathlib.Path(a.work_dir)
    sc = out / 'smoke_M61seed'
    ref = M61_DIR / 'checks'
    m61_pass = chk['all_pass']
    ext = {}
    rows = {}
    for p in PARENTS:
        for st in (3, 1):
            nm = f'evalpath_{p}_s{st}_{m61.CHECK_EVAL_SEED}'
            rows[nm] = all(_same_gz(out / f'{nm}.{k}.jsonl.gz', ref / f'{nm}.{k}.jsonl.gz')
                           for k in ('trace', 'report', 'obs', 'lasers'))
    ext['evalpath_vs_m61_committed_checks'] = rows
    r = json.loads((out / 'smoke_M61seed_jobs.json').read_text())
    try:
        def strip(rows_):
            return [{k: v for k, v in x.items() if k not in ('wall_s', 'decisions_per_s', 'init_sha256')} for x in rows_]
        same_steps = {f'phase{j}': _same_gz(sc / 'steps' / f'phase{j}.steps.jsonl.gz',
                                            ref / 'smoke_A' / 'steps' / f'phase{j}.steps.jsonl.gz') for j in (0, 1)}
        same_aux = {f'phase{j}': _same_gz(sc / 'telemetry' / f'phase{j}.aux_norms.jsonl.gz',
                                          ref / 'smoke_A' / 'telemetry' / f'phase{j}.aux_norms.jsonl.gz') for j in (0, 1)}
        tr = [json.loads(l) for l in (sc / 'train.jsonl').read_text().splitlines()]
        trr = [json.loads(l) for l in (ref / 'smoke_A' / 'train.jsonl').read_text().splitlines()]
        ph = [json.loads(l) for l in (sc / 'phases.jsonl').read_text().splitlines()]
        phr = [json.loads(l) for l in (ref / 'smoke_A' / 'phases.jsonl').read_text().splitlines()]
        seeds = [json.loads(l) for l in (sc / 'torch_seeds.jsonl').read_text().splitlines()]
        import numpy as np
        same_labels = {}
        for j in (0, 1):
            x, y = np.load(sc / 'labels' / f'phase{j}.npz'), np.load(ref / 'smoke_A' / 'labels' / f'phase{j}.npz')
            same_labels[f'phase{j}'] = sorted(x.files) == sorted(y.files) and all(np.array_equal(x[k], y[k]) for k in x.files)
        m63_steps = {f'phase{j}': m61.read_gz(out / 'smoke_A' / 'steps' / f'phase{j}.steps.jsonl.gz') for j in (0, 1)}
        m61_steps = {f'phase{j}': m61.read_gz(ref / 'smoke_A' / 'steps' / f'phase{j}.steps.jsonl.gz') for j in (0, 1)}
        first_diff = {}
        for k in m63_steps:
            d = [i for i, (u, v) in enumerate(zip(m63_steps[k], m61_steps[k])) if u['move'] != v['move']]
            first_diff[k] = d[0] if d else None
        m63_seeds = [json.loads(l) for l in (out / 'smoke_A' / 'torch_seeds.jsonl').read_text().splitlines()]
        # init_sha256 of phase 0 = the parent file (compared as is); of phase 1 = this smoke's phase-0 checkpoint,
        # which embeds the checkout path: re-saved with M61's checkout root it must equal M61's recorded sha256.
        init_ok = [ph[0]['init_sha256'] == phr[0]['init_sha256'],
                   resave_sha(work / 'smoke_M61seed' / 'model_phase0.pt', str(ROOT) + '/', M61_CHECKOUT)
                   == phr[1]['init_sha256']]
        ext['smoke_m61_seed_reproduces_m61'] = {
            'jobs': r, 'init_sha256_phase0_identical': init_ok[0],
            'phase0_checkpoint_resaved_with_m61_checkout_root_equals_m61_phase1_init_sha256': init_ok[1],
            'checkpoint_note': 'torch_ppo checkpoints embed asdict(EnvConfig) incl. library_path / resource_path; '
                               f'M61 ran from {M61_CHECKOUT}, this run from {ROOT}/. Raw sha256 differs for that '
                               'reason only: re-saving this checkpoint with only those two strings changed reproduces '
                               "M61's sha256 byte for byte.", 'torch_seeds': seeds, 'identical_step_logs': same_steps, 'identical_aux_norm_logs': same_aux,
            'identical_label_files': same_labels, 'identical_train_logs': tr == trr,
            'identical_phase_records_except_wall': strip(ph) == strip(phr),
            'pass': bool(all(same_steps.values()) and all(same_aux.values()) and all(same_labels.values())
                         and tr == trr and strip(ph) == strip(phr) and all(init_ok)
                         and [s['offset'] for s in seeds] == [0, 0])}
        ext['smoke_m63_seed_differs_from_m61'] = {
            'torch_seeds': m63_seeds, 'first_differing_move_index': first_diff,
            'pass': bool([s['torch_seed'] for s in m63_seeds] == [actual_torch_seed(48500, 0), actual_torch_seed(48500, 1)]
                         and any(v is not None for v in first_diff.values()))}
    except (FileNotFoundError, IndexError, KeyError) as exc:
        ext['smoke_m61_seed_reproduces_m61'] = {'pass': False, 'error': str(exc)}
    ext['m61_driver_sha256'] = {'pinned': M61_SHA256, 'pass': m61_file_ok()}
    chk['m63_extra'] = ext
    chk['decisions_total'] = sum(chk['decisions'].values())
    chk['m61_checks_all_pass'] = m61_pass
    chk['all_pass'] = bool(m61_pass and all(rows.values()) and ext['smoke_m61_seed_reproduces_m61']['pass']
                           and ext.get('smoke_m63_seed_differs_from_m61', {}).get('pass') and m61_file_ok())
    chk['task'] = TASK_ID
    (out / 'checks.json').write_text(json.dumps(chk, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'all_pass': chk['all_pass'], 'decisions': chk['decisions_total'], 'm61_rc': rc}))
    return 0 if chk['all_pass'] else 1


def cmd_rate(a):
    """(d) M61's throughput probe (5,120 Stage 3 + 5,120 Stage 1 PPO decisions, smoke seeds) and the projection."""
    out = pathlib.Path(a.out_dir) / 'checks'
    if not a.projection_only:
        m61.cmd_rate(a)
    r = json.loads((out / 'rate.json').read_text())
    if 'm61_projection_method_report_only' not in r:
        r['m61_projection_method_report_only'] = r.pop('projection')
    m61_rate = json.loads((M61_DIR / 'checks' / 'rate.json').read_text())
    m61_meta = json.loads((M61_DIR / 'run_meta.json').read_text())
    r['projection'] = project(r, m61_meta, m61_rate)
    (out / 'rate.json').write_text(json.dumps(r, indent=1, sort_keys=True) + '\n')
    print(json.dumps(r['projection'], default=float))
    return 0


def cmd_run(a):
    if os.environ.get(SEED_ENV) is not None:
        sys.exit(f'{SEED_ENV} must not be set for the run')
    return m61.cmd_run(a)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        sys.exit(__doc__)
    mode = argv[0]
    apply()
    if mode in CHILD_MODES:
        if mode == 'phase':
            cdir = argv[argv.index('--cdir') + 1]
            phase = int(argv[argv.index('--phase') + 1])
            install_seed_offset(cdir, phase)
        return m61.main(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('checks', 'checks-extra', 'run', 'rate'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True); s.add_argument('--resource-path')
        s.add_argument('--out-dir', required=True); s.add_argument('--work-dir', required=True)
        s.add_argument('--nothreads-shim', required=True); s.add_argument('--nproc', type=int, default=2)
        s.add_argument('--rate-steps', type=int, default=5120)
        s.add_argument('--projection-only', action='store_true', help='rate: recompute the projection from rate.json')
    for name in ('recompute', 'finalize'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = ap.parse_args(argv)
    return {'checks': cmd_checks, 'checks-extra': cmd_checks_extra, 'run': cmd_run, 'rate': cmd_rate, 'recompute': cmd_recompute,
            'finalize': lambda x: finalize(x.evidence_dir)}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
