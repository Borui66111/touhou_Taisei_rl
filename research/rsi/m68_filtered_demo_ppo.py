#!/usr/bin/env python3
"""M68 (G6 LONG): M67 with near-death teacher-v4 demo states filtered out -> anchored-PPO students on Stage 3 Easy +
Stage 1 Normal, ARM vs paired CONTROL.

claude/taisei-rsi-worker-brief-20261204-b.md task M68 (rank 1; supervisor Cycle 32). M67 was stopped at its CP1
(ledger T-20261128-206, kind pivot). H68 = H67 (brief): v4 demos as aux targets + demo-start rollouts raise Stage 3
Easy survival and Stage 1 Normal clears above a paired CONTROL without hurting Stage 1 Easy, with the v4 demo states
near v4's own deaths removed.

THIN WRAPPER around research/rsi/m67_v4_demo_ppo.py (byte-identical, sha256 pinned in M67_SHA256 and checked in every
process), which itself wraps the byte-identical m61_stage3_ppo.py and m65_teacher_v4.py. Reused from M67 unchanged:
the 40 committed demos and their replay checks, demo_buffer.json (588,302 states, sha256 committed), parents (M63 E28r
children), recipe constants, arms, rollout seeds 97000+ / 90000+ / 91000+, validation seeds 96200-96203 (Stage 3 Easy)
/ 96300-96303 (Stage 1 Normal), torch seeds 100 p + j + 3,000,000, aux RNG default_rng([p, j]) / default_rng([p, j,
67]), demo-start RNG default_rng([p, j, 670]), M67's ARM / CONTROL phase child (m67.cmd_phase_child).

The only design change (brief 2026-12-04-b, decided before any training phase):
  1. Stage 3 window: Stage 3 demo states are used (aux targets and demo-start points) only at decision index
     < 10,000. Demo-start range on Stage 3 = [0, min(len, 10,000) - 300] (= M67's start_range, unchanged).
  2. Death filter (both stages): for every death decision d of a demo (M67 cp1.json report_only.death_decisions, from
     the replay traces), decisions [d - 120, d + 240] (inclusive) are excluded from aux targets and from demo-start
     points. Normal demos have 0 deaths -> unchanged.
  3. Everything else as M67 (50/50 aux mix, 50% demo starts, prefix replay without learning, charged as decisions).
  Implementation (new functions only; m67 module attributes are replaced inside the M68 phase process):
  * aux: m67.mixed_aux_factory_builder is called unchanged with a FILTERED VIEW of the demo buffer: len = number of
    allowed rows, row i of the view = allowed global row i (allowed rows in buffer order). The demo RNG and its draw
    (choice of 32 of len without replacement, sorted) are M67's.
  * demo starts: m67.draw_start is replaced by draw_start_filtered: u = rng.random() every reset (as M67); on a demo
    start (u < 0.5) the demo index = rng.integers(#demos of the stage) (as M67) and the start = allowed_starts[
    rng.integers(len(allowed_starts))], i.e. uniform over the allowed start points of that demo (M67: uniform over
    the full range).
  * the allowed rows are recomputed in every phase process from the committed M67 files and checked against the
    sha256 committed in cp1b/filtered_buffer.json (fail closed).

Checkpoints (preregistered in ledger PREREGISTRATION before any training phase):
  CP1b (run 1): re-record the demo features with M67's demo-replay child on the committed actions (features sha256 =
    committed buffer sha256 before filtering); apply the filter; filtered buffer + DATASET_CARD with an oracle-fatal
    sample of 100 filtered Stage 3 + 100 Normal states (M25_BESTOF_H120 lazy query of the v4 label, as M67's card;
    10 demos per stage x 10 pre-step-alive vulnerable allowed states, random.Random(6868)).
    PASS iff features sha256 (X, M, Y) = committed; filtered Stage 3 buffer keeps >= 85% of its < 10,000-decision
    states; oracle-fatal v4 labels <= 8 of the 100 sampled states on each stage (fatal = the v4 label dies within the
    oracle horizon while the state's safe set is non-empty; all 100 states per stage must be labelled). <= 1.0M.
    Pipeline precondition for CP2 (not a threshold): the filtered ARM smoke chain (M67 smoke, parent 48500, seeds
    47900+) is identical twice and every demo start / demo aux draw lies in the allowed sets.
  CP2 (run 1) = M67 CP2 verbatim: both arms, phase indices 0-5 (warm-up + 6 PPO phases); validation of the 6
    children at phase index 5 and of the 3 parents (S3 Easy 96200-96203 at 10k, S1 Normal 96300-96303 at 20k);
    commit model + Adam state + cp2.json. PASS iff ARM val score >= 1.03 x CONTROL val score (arm means) or ARM Normal
    val clears >= CONTROL + 2 (of 12); and no lineage collapsed (each child's val Stage 3 mean S >= 0.80 x its
    parent's on the same val seeds). <= 3.5M, run <= 3.5 h.
  CP3 (run 2) = M67 CP3: phases 6-11, validation at 11, selection (phase 5 vs 11), primary dev evaluation, cards,
    result. <= 4.0M, <= 3.5 h.
  Total <= 8.5M decisions (line total with M67 <= 12.4M), <= 3 worker runs, <= 2 days (by 2026-12-06 17:00 SGT).
Final criteria: M67 / T-20261128-203 verbatim (m67.verdict_stage3 / verdict_normal / guard_ok).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import random
import shutil
import sys
import threading
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m67_v4_demo_ppo as m67  # noqa: E402
from m58_oracle_relabel import sha256, write_gz, read_gz, _lib, _env  # noqa: E402

m61, m65 = m67.m61, m67.m65
M67_SHA256 = '1929dd1bb1b339220831f76d77ac138180881a11af8ffb7e59803d911e0540f8'   # m67_v4_demo_ppo.py @ 28fe3596
PREREGISTRATION = 'T-20261128-207'
PREREG_MARK = 'M68 preregistration'
TASK_ID, EXPERIMENT = 'M68', 'E30f'
PARENTS, ARMS = m67.PARENTS, m67.ARMS
EVIDENCE = HERE / 'evidence'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
M67_DIR = m67.OUT_DIR
OUT_DIR = EVIDENCE / 'm68_filtered_demo_ppo_20261204'
FILTER_FILE = OUT_DIR / 'cp1b' / 'filtered_buffer.json'
S3_WINDOW, PRE_DEATH, POST_DEATH = 10_000, 120, 240
CARD_DEMOS_PER_STAGE, CARD_STATES_PER_DEMO, CARD_SEED = 10, 10, 6868
CP1B_KEEP_MIN, CP1B_FATAL_MAX, CP1B_SAMPLE = Fraction(85, 100), 8, 100
CP1B_HARD_STOP, CP2_HARD_STOP, RUN_HARD_STOP, TOTAL_BUDGET = 1_000_000, 3_500_000, 4_500_000, 8_500_000
CP2_LAST_PHASE = 5
PREFIX_RESERVE = 60_000             # reserved per ARM phase process for demo prefixes (actual charged)
WALL_LIMIT_S = int(3.5 * 3600)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
PHASE_OF_STAGE = m67.DEMO_PHASE_OF_STAGE


def cand(p, arm):
    return f'm68_{arm}_of_{p}'


def m67_file_ok():
    return sha256(pathlib.Path(m67.__file__)) == M67_SHA256


def preregistered():
    if not LEDGER.exists():
        return False
    for line in LEDGER.read_text(encoding='utf-8').splitlines():
        e = json.loads(line)
        if (e.get('event_id') == PREREGISTRATION and e.get('kind') == 'experiment_plan'
                and str(e.get('intervention', '')).startswith(PREREG_MARK)):
            return True
    return False


# ------------------------------------------------------------------ pure helpers (tested)
def in_death_window(k, deaths):
    return any(d - PRE_DEATH <= k <= d + POST_DEATH for d in deaths)


def allowed_local(n, stage, deaths):
    """Demo decisions usable as aux targets: Stage 3 only k < 10,000; no k in any [d - 120, d + 240]."""
    hi = min(int(n), S3_WINDOW) if int(stage) == 3 else int(n)
    return [k for k in range(hi) if not in_death_window(k, deaths)]


def allowed_starts(n, stage, deaths):
    """Demo-start points: M67's start_range ([0, min(len, training cap) - 300]; Stage 3 cap = 10,000) minus the death
    windows."""
    lo, hi = m67.start_range(n, stage)
    out = [s for s in range(lo, hi + 1) if not in_death_window(s, deaths)]
    if not out:
        raise ValueError('no allowed demo-start point')
    return out


def filter_counts(n, stage, deaths):
    n = int(n)
    beyond = set(range(S3_WINDOW, n)) if int(stage) == 3 else set()
    win = {k for k in range(n) if in_death_window(k, deaths)}
    below = n - len(beyond)
    kept = len(allowed_local(n, stage, deaths))
    return {'states': n, 'removed_beyond_stage3_window': len(beyond), 'removed_death_window_only': len(win - beyond),
            'removed_by_both_rules': len(win & beyond), 'removed_death_window_total': len(win), 'kept': kept,
            'below_window_states': below, 'below_window_kept': kept}


def build_filter(buffer_meta, death_decisions):
    """buffer_meta: M67 demo_buffer.json; death_decisions: {phase: {str(seed): [d, ...]}} (M67 cp1.json report_only).
    Returns (allowed global rows in buffer order, per-demo counts, summary)."""
    rows, per = [], []
    for dm in buffer_meta['demos']:
        stage = m67.STAGE_OF_DEMO_PHASE[dm['phase']]
        deaths = [int(x) for x in death_decisions.get(dm['phase'], {}).get(str(dm['seed']), [])]
        loc = allowed_local(dm['n'], stage, deaths)
        rows += [dm['offset'] + k for k in loc]
        per.append(dict(filter_counts(dm['n'], stage, deaths), phase=dm['phase'], seed=dm['seed'], deaths=deaths,
                        offset=dm['offset'], allowed_starts=len(allowed_starts(dm['n'], stage, deaths))))
    summ = {}
    for ph in ('s3e20', 's1n'):
        ps = [r for r in per if r['phase'] == ph]
        summ[ph] = {k: sum(r[k] for r in ps) for k in ('states', 'removed_beyond_stage3_window',
                                                      'removed_death_window_only', 'removed_by_both_rules',
                                                      'removed_death_window_total', 'kept', 'below_window_states',
                                                      'below_window_kept')}
        summ[ph]['deaths_used'] = sum(len(r['deaths']) for r in ps)
    s3 = summ['s3e20']
    summ['stage3_below_window_kept_fraction'] = s3['below_window_kept'] / s3['below_window_states']
    summ['allowed_rows'] = len(rows)
    return rows, per, summ


def rows_sha256(rows):
    import numpy as np
    return hashlib.sha256(np.asarray(rows, np.int64).tobytes()).hexdigest()


def fatal_count(rows):
    """rows: [{'label', 'q': {'nonempty', 'alive': {str(a): bool}}}] -> (fatal, nonempty, sampled)."""
    den = [r for r in rows if r['q']['nonempty']]
    return sum(not r['q']['alive'][str(r['label'])] for r in den), len(den), len(rows)


def cp1b_pass(features_equal, keep_fraction, fatal):
    """fatal: {phase: (fatal, nonempty, sampled)}."""
    keep_ok = Fraction(keep_fraction).limit_denominator(10 ** 9) >= CP1B_KEEP_MIN if keep_fraction is not None else False
    fat_ok = {ph: bool(v[2] == CP1B_SAMPLE and v[0] <= CP1B_FATAL_MAX) for ph, v in fatal.items()}
    return {'features_equal_committed': bool(features_equal), 'stage3_keep_fraction': keep_fraction,
            'keep_ok': bool(keep_ok), 'oracle_fatal': {ph: {'fatal': v[0], 'nonempty_safe_set': v[1], 'sampled': v[2]}
                                                       for ph, v in fatal.items()},
            'fatal_ok': fat_ok, 'pass': bool(features_equal and keep_ok and len(fat_ok) == 2 and all(fat_ok.values()))}


def draw_start_filtered(rng, demos, stage, force=False):
    """One reset (replaces m67.draw_start in the M68 phase process): u every reset; on a demo start the demo index
    as M67 and the start uniform over that demo's allowed start points."""
    u = float(rng.random())
    if not (force or u < m67.DEMO_START_P):
        return u, None
    i = int(rng.integers(len(demos)))
    al = demos[i]['allowed_starts']
    return u, (i, int(al[int(rng.integers(len(al)))]))


def card_pick_filtered(passed, pools, seed=CARD_SEED):
    """passed: {phase: [demo seed]}; pools: {(phase, seed): [allowed alive-vulnerable local k]} -> {(phase, seed): [k]}."""
    rng = random.Random(seed)
    out = {}
    for ph in ('s3e20', 's1n'):
        ds = sorted(rng.sample(passed[ph], min(CARD_DEMOS_PER_STAGE, len(passed[ph]))))
        for s in ds:
            pool = pools[(ph, s)]
            out[(ph, s)] = sorted(rng.sample(pool, min(CARD_STATES_PER_DEMO, len(pool))))
    return out


class _Rows:
    def __init__(self, arr, idx):
        self.arr, self.idx = arr, idx

    def __getitem__(self, jx):
        return self.arr[self.idx[jx]]


class FilteredDemo:
    """View of the demo buffer restricted to the allowed rows (row i of the view = allowed global row i)."""

    def __init__(self, demo, rows):
        import numpy as np
        self.idx = np.asarray(rows, np.int64)
        self.X, self.M, self.Y = _Rows(demo.X, self.idx), _Rows(demo.M, self.idx), _Rows(demo.Y, self.idx)

    def __len__(self):
        return len(self.idx)


# ------------------------------------------------------------------ committed inputs
def m67_inputs():
    bmeta = json.loads((M67_DIR / 'demo_buffer.json').read_text())
    cp1 = json.loads((M67_DIR / 'cp1' / 'cp1.json').read_text())
    return bmeta, cp1['report_only']['death_decisions']


def committed_filter():
    bmeta, dd = m67_inputs()
    return build_filter(bmeta, dd)


# ------------------------------------------------------------------ children
def apply():
    if not m67_file_ok():
        raise SystemExit('m67_v4_demo_ppo.py differs from the pinned M67 driver (sha256) -- refusing to run')
    m67.apply()
    m61.PREREGISTRATION, m61.TASK_ID, m61.EXPERIMENT = PREREGISTRATION, TASK_ID, EXPERIMENT
    m61.ME = list(ME)                  # phase / rebuild children run through this file


def install_filter(cdir, phase):
    """Inside an ARM phase process: filtered aux view + filtered demo starts (fail closed on the committed sha256)."""
    rows, per, summ = committed_filter()
    com = json.loads(FILTER_FILE.read_text())
    if rows_sha256(rows) != com['allowed_rows_sha256'] or len(rows) != com['summary']['allowed_rows']:
        raise SystemExit('filtered demo rows differ from the committed cp1b/filtered_buffer.json')
    deaths = {(r['phase'], int(r['seed'])): r['deaths'] for r in per}
    orig_list, orig_builder = m67.demo_list, m67.mixed_aux_factory_builder
    tel = {'starts': [], 'aux_rows_out_of_set': 0, 'aux_calls': 0}

    def demo_list(demo_dir, stage):
        out = orig_list(demo_dir, stage)
        for d in out:
            d['allowed_starts'] = allowed_starts(len(d['actions']), stage, deaths[(d['phase'], int(d['seed']))])
            d['deaths'] = deaths[(d['phase'], int(d['seed']))]
        tel['demos'] = {str(d['seed']): {'n': len(d['actions']), 'allowed_starts': len(d['allowed_starts']),
                                         'deaths': d['deaths']} for d in out}
        return out

    def builder(demo, drng, telem):
        fd = FilteredDemo(demo, rows)
        tel['view_len'] = len(fd)
        return orig_builder(fd, drng, telem)
    m67.demo_list = demo_list
    m67.draw_start = draw_start_filtered
    m67.mixed_aux_factory_builder = builder
    m67.EXIT_HOOKS.append(lambda: m67._write_json(pathlib.Path(cdir) / 'm68_filter' / f'phase{phase}.json',
                                                  {'allowed_rows': len(rows), 'allowed_rows_sha256': rows_sha256(rows),
                                                   'view_len': tel.get('view_len'), 'demos': tel.get('demos'),
                                                   'rule': f'Stage 3 k < {S3_WINDOW}; exclude [d - {PRE_DEATH}, '
                                                           f'd + {POST_DEATH}] around every death decision d'}))


def cmd_phase_child(argv):
    argv = list(argv)
    arm = argv[argv.index('--arm') + 1] if '--arm' in argv else None
    if arm == 'v4':
        cdir = argv[argv.index('--cdir') + 1]
        j = int(argv[argv.index('--phase') + 1])
        install_filter(cdir, j)
    if '--smoke-stage' not in argv and not preregistered():
        sys.exit('M68 training phases need the M68 preregistration in the ledger')
    return m67.cmd_phase_child(argv)


def cmd_val_episode(a):
    """Validation episode (training-side seeds 96200-96203 Stage 3 Easy 10k / 96300-96303 Stage 1 Normal 20k): the
    m54 episode child (M54 / M61 / M64 path; deterministic argmax, mask on, skills NONE) with the stage's difficulty
    passed explicitly and M56's read-only difficulty observer (State.difficulty every pre-step state, fail closed)."""
    import m54_stage3_curriculum as m54
    import m56_normal_gate as m56
    stage, seed = int(a.stage), int(a.seed)
    d = m67.stage_difficulty(stage)
    if seed not in m67.VAL_SEEDS[stage] or seed in m61.SEALED:
        sys.exit('validation seeds only (96200-96203 Stage 3, 96300-96303 Stage 1)')
    if not preregistered():
        sys.exit('M68 validation episodes need the M68 preregistration in the ledger')
    cap = m54.S3_CAP if stage == 3 else m54.S1_CAP
    if cap != m61.TRAIN_CAP[stage]:
        sys.exit('cap mismatch')
    if stage == 3:
        m54.S3_EVAL = [seed]
    else:
        m54.S1_EVAL = [seed]
    prefix = pathlib.Path(a.out_prefix)
    m54._install()
    from native_rl import torch_ppo
    from native_rl import env as nenv
    torch_ppo.TaiseiEnv = m56.make_observer(torch_ppo.TaiseiEnv, prefix, d, {})
    real = nenv.EnvConfig

    def cfg_factory(*args, **kw):
        if kw.get('difficulty') != 1 or kw.get('stage_id') != stage:
            raise RuntimeError('unexpected validation EnvConfig')
        kw['difficulty'] = d
        return real(*args, **kw)
    nenv.EnvConfig = cfg_factory
    orig_exit = os._exit

    def _exit(code):
        if code == 0:
            m56._stamp_report(prefix, d)
        orig_exit(code)
    os._exit = _exit
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, model=a.model,
                            model_sha256=a.model_sha256, stage=stage, seed=seed, cap=cap, out_prefix=str(prefix),
                            stop_after=None)
    return m54.cmd_episode(ns)


# ------------------------------------------------------------------ orchestration helpers
class Run:
    """Process slots (priority queue, m61.Slots) + two budget ledgers (m67.Budget: CP1b <= 1.0M, CP2 <= 3.5M)."""

    def __init__(self, a, out):
        self.a, self.out = a, pathlib.Path(out)
        self.slots = m61.Slots(a.nproc)

    def run(self, cmd, log, env=None, prio=1):
        self.slots.acquire(prio)
        try:
            return m67._run(cmd, log, env=env)
        finally:
            self.slots.release()


def features_prefix(work, ph, seed):
    return pathlib.Path(work) / 'features' / ph / str(seed)


def rerecord_job(R, bud, ph, seed):
    """Re-run M67's demo-replay child (m65.cmd_replay unchanged + read-only recorder) on a work-dir copy of the
    committed demo files; compare replay_check / replay_trace / feature sha256 with the committed ones."""
    a = R.a
    src = M67_DIR / 'demos' / ph / str(seed)
    wd = pathlib.Path(a.work_dir) / 'rerecord' / ph
    wd.mkdir(parents=True, exist_ok=True)
    pre = wd / str(seed)
    key = f'rerecord_{ph}_{seed}'
    com = json.loads(pathlib.Path(str(src) + '.features.json').read_text())
    if pathlib.Path(str(pre) + '.features.json').exists() and pathlib.Path(str(features_prefix(a.work_dir, ph, seed)) + '.features.npz').exists():
        return compare_rerecord(ph, seed, pre, src)
    for suf in ('.actions.jsonl.gz', '.views.jsonl.gz', '.v4.json'):
        shutil.copyfile(str(src) + suf, str(pre) + suf)
    worst = com['decisions']
    if not bud.reserve(key, worst):
        bud.note({'job': key, 'skipped': 'hard_stop'})
        return {'phase': ph, 'seed': seed, 'equal': False, 'skipped': True}
    rc, wall = R.run(m67.ME + ['demo-replay', *_lib(a), '--phase', ph, '--seed', str(seed), '--out-prefix', str(pre),
                               '--features-out', str(features_prefix(a.work_dir, ph, seed))], str(pre) + '.replay.log')
    used = worst
    if rc == 0 and pathlib.Path(str(pre) + '.replay_check.json').exists():
        used = json.loads(pathlib.Path(str(pre) + '.replay_check.json').read_text())['decisions']
    bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': used})
    print(f'{time.strftime("%H:%M:%S")} {key} rc {rc} used {used} total {bud.total()}', flush=True)
    return compare_rerecord(ph, seed, pre, src) if rc == 0 else {'phase': ph, 'seed': seed, 'equal': False, 'rc': rc}


def compare_rerecord(ph, seed, pre, src):
    try:
        chk = json.loads(pathlib.Path(str(pre) + '.replay_check.json').read_text())
        f_new = json.loads(pathlib.Path(str(pre) + '.features.json').read_text())
        f_com = json.loads(pathlib.Path(str(src) + '.features.json').read_text())
        tr_eq = read_gz(str(pre) + '.replay_trace.jsonl.gz') == read_gz(str(src) + '.replay_trace.jsonl.gz')
        rep_eq = read_gz(str(pre) + '.report.jsonl.gz') == read_gz(str(src) + '.report.jsonl.gz')
    except FileNotFoundError as exc:
        return {'phase': ph, 'seed': seed, 'equal': False, 'error': repr(exc)}
    feq = all(f_new[k] == f_com[k] for k in ('X_sha256', 'M_sha256', 'Y_sha256', 'decisions', 'actions_equal'))
    return {'phase': ph, 'seed': seed, 'replay_pass': bool(chk['pass']), 'replay_trace_equal': tr_eq,
            'report_equal': rep_eq, 'features_sha256_equal': feq, 'decisions': chk['decisions'],
            'tskill3_cache_misses': f_new['tskill3_cache_misses'],
            'equal': bool(chk['pass'] and tr_eq and rep_eq and feq and f_new['tskill3_cache_misses'] == 0)}


def assemble_work_buffer(work, bmeta):
    """Concatenate the re-recorded features in the committed buffer order into the work dir; sha256 vs committed."""
    import numpy as np
    work = pathlib.Path(work)
    Xs, Ms, Ys = [], [], []
    for dm in bmeta['demos']:
        z = np.load(str(features_prefix(work, dm['phase'], dm['seed'])) + '.features.npz')
        if len(z['Y']) != dm['n']:
            raise RuntimeError(f'demo {dm} length differs')
        Xs.append(z['X'])
        Ms.append(z['M'])
        Ys.append(z['Y'].astype(np.int64))
    X, M, Y = np.concatenate(Xs), np.concatenate(Ms), np.concatenate(Ys)
    sh = {'X': hashlib.sha256(X.tobytes()).hexdigest(), 'M': hashlib.sha256(M.tobytes()).hexdigest(),
          'Y': hashlib.sha256(Y.tobytes()).hexdigest()}
    np.save(work / 'demo_buffer.X.npy', X)
    np.save(work / 'demo_buffer.M.npy', M)
    np.save(work / 'demo_buffer.Y.npy', Y)
    return sh, sh == bmeta['sha256'], int(len(Y))


def card_job(R, bud, ph, seed, ks):
    """M67's card-label child (M25_BESTOF_H120 lazy query of the v4 executed action; e13b path, forks) at the sampled
    allowed states of one demo."""
    import numpy as np
    a = R.a
    cd = pathlib.Path(a.out_dir) / 'cp1b' / 'card'
    cd.mkdir(parents=True, exist_ok=True)
    z = np.load(str(features_prefix(a.work_dir, ph, seed)) + '.features.npz')
    acts = read_gz(M67_DIR / 'demos' / ph / f'{seed}.actions.jsonl.gz')[0]['actions']
    upto = max(ks) + 1
    worst = upto + len(ks) * m67.CARD_WORST_PER_STATE
    key = f'card_{ph}_{seed}'
    lp = cd / f'{ph}_{seed}.labels.jsonl.gz'
    if lp.exists():
        return
    if not bud.reserve(key, worst):
        bud.note({'job': key, 'skipped': 'hard_stop'})
        return
    rp, tf = cd / f'{ph}_{seed}.replay.jsonl.gz', cd / f'{ph}_{seed}.targets.json'
    write_gz(rp, [{'k': k, 'move': int(acts[k]), 'digest_after': int(z['digest'][k])} for k in range(upto)])
    tf.write_text(json.dumps({str(k): {'query': [int(acts[k])]} for k in ks}) + '\n')
    rc, wall = R.run(m67.ME + ['card-label', *_lib(a), '--phase', ph, '--seed', str(seed), '--replay', str(rp),
                               '--targets', str(tf), '--out', str(lp)], cd / f'{ph}_{seed}.log',
                     env=_env(a.nothreads_shim), prio=1)
    ok = rc == 0 and lp.exists()
    used = (upto + sum(r['frames'] for r in read_gz(lp))) if ok else worst
    if ok:
        (cd / f'{ph}_{seed}.log').unlink()
        rp.unlink()
    else:
        lp.unlink(missing_ok=True)
    bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': used})


def card_rows(out):
    out = pathlib.Path(out)
    cd = out / 'cp1b' / 'card'
    rows = {'s3e20': [], 's1n': []}
    sample = json.loads((cd / 'sample.json').read_text())
    missing = 0
    for key, ks in sample.items():
        ph, s = key.rsplit('_', 1)
        lp = cd / f'{ph}_{s}.labels.jsonl.gz'
        if not lp.exists():
            missing += 1
            continue
        acts = read_gz(M67_DIR / 'demos' / ph / f'{s}.actions.jsonl.gz')[0]['actions']
        got = {int(r['k']): r for r in read_gz(lp)}
        for k in ks:
            if k in got:
                rows[ph].append({'seed': int(s), 'k': k, 'label': int(acts[k]), 'q': got[k]['query']})
    return rows, missing


def smoke_job(R, bud, tag):
    """Filtered ARM smoke (M67 smoke chain: parent 48500, seeds 47900+, Stage 3 Easy warm-up 1,024 + PPO 1,024 fresh
    Adam, then Stage 1 Normal 2,048 Adam restored; first episode of each process forced to a demo start)."""
    a = R.a
    work = pathlib.Path(a.work_dir) / f'smoke_v4_{tag}'
    cdir = pathlib.Path(a.out_dir) / 'cp1b' / f'smoke_v4_{tag}'
    for d in (work, cdir):
        if d.exists():
            shutil.rmtree(d)
    work.mkdir(parents=True)
    res = {}
    for j, stage, steps, warm in m67.SMOKE_CHAIN:
        key = f'smoke_v4_{tag}_p{j}'
        worst = steps + m61.TRAIN_CAP[stage] - m67.DEMO_TAIL
        if not bud.reserve(key, worst):
            bud.note({'job': key, 'skipped': 'hard_stop'})
            res[f'phase{j}'] = {'rc': None, 'skipped': True}
            return res
        cmd = m61._phase_cmd(a, m67.SMOKE_PARENT, j, work, cdir, smoke=(stage, steps, warm)) + [
            '--arm', 'v4', '--demo-dir', str(M67_DIR), '--demo-buffer', str(pathlib.Path(a.work_dir) / 'demo_buffer'),
            '--force-first-demo-start']
        rc, wall = R.run(cmd, work / f'phase{j}.log', prio=0)
        used = steps
        mix = cdir / 'aux_mix' / f'phase{j}.json'
        if mix.exists():
            used += json.loads(mix.read_text())['prefix_decisions']
        bud.settle(key, used if rc == 0 else worst, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': used})
        res[f'phase{j}'] = {'rc': rc, 'wall_s': wall, 'decisions': used}
        if rc != 0:
            return res
    return res


def smoke_compare(a):
    """Twice identical (step / train logs, final model, demo starts, aux mix) + every demo start in the allowed set."""
    out = pathlib.Path(a.out_dir) / 'cp1b'
    work = pathlib.Path(a.work_dir)
    r = {}
    try:
        steps = {t: [read_gz(out / f'smoke_v4_{t}' / 'steps' / f'phase{j}.steps.jsonl.gz') for j in (0, 1)] for t in 'AB'}
        train = {t: [(work / f'smoke_v4_{t}' / f'train_phase{j}.jsonl').read_text() for j in (0, 1)] for t in 'AB'}
        r['identical_step_logs'] = steps['A'] == steps['B']
        r['identical_train_logs'] = train['A'] == train['B']
        r['identical_final_model'] = sha256(work / 'smoke_v4_A' / 'model_phase1.pt') == sha256(
            work / 'smoke_v4_B' / 'model_phase1.pt')
        st = {t: [read_gz(out / f'smoke_v4_{t}' / 'demo_starts' / f'phase{j}.jsonl.gz') for j in (0, 1)] for t in 'AB'}
        strip = {t: [[{k: v for k, v in x.items() if k != 'prefix_wall_s'} for x in s] for s in st[t]] for t in 'AB'}
        r['identical_demo_starts'] = strip['A'] == strip['B']
        mix = {t: [json.loads((out / f'smoke_v4_{t}' / 'aux_mix' / f'phase{j}.json').read_text()) for j in (0, 1)]
               for t in 'AB'}
        r['identical_aux_mix'] = mix['A'] == mix['B']
        flt = [json.loads((out / 'smoke_v4_A' / 'm68_filter' / f'phase{j}.json').read_text()) for j in (0, 1)]
        rows, per, _ = committed_filter()
        deaths = {(r_['phase'], str(r_['seed'])): r_['deaths'] for r_ in per}
        starts = [x for s in strip['A'] for x in s if x['demo_start']]
        r['demo_starts'] = starts
        r['demo_starts_in_allowed_set'] = all(
            not in_death_window(x['start'], deaths[(x['demo_phase'], str(x['demo_seed']))]) and
            (x['demo_phase'] != 's3e20' or x['start'] <= S3_WINDOW - m67.DEMO_TAIL) for x in starts)
        r['view_len'] = [f['view_len'] for f in flt]
        r['view_len_ok'] = all(v == len(rows) for v in r['view_len'])
        r['demo_drawn'] = [m['demo_drawn'] for m in mix['A']]
        dif = [json.loads((out / 'smoke_v4_A' / 'difficulty' / f'phase{j}.json').read_text()) for j in (0, 1)]
        r['difficulty_reported'] = [x['reported'] for x in dif]
        r['pass'] = bool(r['identical_step_logs'] and r['identical_train_logs'] and r['identical_final_model']
                         and r['identical_demo_starts'] and r['identical_aux_mix'] and starts
                         and r['demo_starts_in_allowed_set'] and r['view_len_ok'] and all(r['demo_drawn'])
                         and r['difficulty_reported'] == [[m67.EASY], [m67.NORMAL]])
    except (FileNotFoundError, IndexError, KeyError, ValueError) as exc:
        r['pass'], r['error'] = False, repr(exc)
    return r


# ------------------------------------------------------------------ CP1b
def cmd_cp1b(a):
    if not preregistered():
        sys.exit('CP1b needs the M68 preregistration in the ledger')
    apply()
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    out, work = pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    (out / 'cp1b').mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    R = Run(a, out)
    bud = m67.Budget(out / 'cp1b' / 'budget.json', 0, CP1B_HARD_STOP)
    (out / 'cp2').mkdir(exist_ok=True)
    bud2 = m67.Budget(out / 'cp2' / 'budget.json', 0, CP2_HARD_STOP)
    t0 = time.time()
    meta = {'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'provenance': {'library_sha256': sha256(a.library), 'nothreads_shim_sha256': sha256(a.nothreads_shim),
                           'python': sys.version.split()[0], 'm67_sha256': M67_SHA256, 'm61_sha256': m67.M61_SHA256,
                           'm65_sha256': m67.M65_SHA256}}
    import torch
    meta['provenance']['torch'] = torch.__version__
    bmeta, dd = m67_inputs()
    # (1) re-record all 40 demos (CP1b budget) + aux-buffer rebuilds of all 3 lineages (CP2 budget, CP2 prerequisite)
    jobs = [('rr', dm['phase'], dm['seed']) for dm in bmeta['demos']]
    jobs += [('rb', p, it) for p in PARENTS for it in range(m61.M54_ITERS)]
    rr = {}

    def one(j):
        if j[0] == 'rr':
            rr[(j[1], j[2])] = rerecord_job(R, bud, j[1], j[2])
        else:
            rebuild_job(R, bud2, j[1], j[2])
    with ThreadPoolExecutor(2 * a.nproc) as ex:
        list(ex.map(one, jobs))
    meta['rerecord_finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    rows_rr = [rr[(dm['phase'], dm['seed'])] for dm in bmeta['demos']]
    _w(out / 'cp1b' / 'rerecord.json', {'rows': rows_rr, 'all_equal': all(x.get('equal') for x in rows_rr)})
    feq, sh, n = False, None, None
    if all(x.get('equal') for x in rows_rr):
        sh, feq, n = assemble_work_buffer(work, bmeta)
    # (2) filter
    rows, per, summ = build_filter(bmeta, dd)
    _w(FILTER_FILE, {'task': TASK_ID, 'preregistration': PREREGISTRATION,
                     'rule': {'stage3_window': f'Stage 3 demo decision index < {S3_WINDOW}',
                              'death_window': f'exclude [d - {PRE_DEATH}, d + {POST_DEATH}] (inclusive) around every '
                                              f'death decision d (M67 cp1.json report_only.death_decisions)',
                              'starts': 'Stage 3 [0, min(len, 10,000) - 300], Stage 1 [0, min(len, 20,000) - 300] '
                                        '(M67 start_range) minus the death windows'},
                     'source_buffer_sha256': bmeta['sha256'], 'rerecorded_buffer_sha256': sh,
                     'features_equal_committed': feq, 'rerecorded_states': n,
                     'allowed_rows_sha256': rows_sha256(rows), 'summary': summ, 'per_demo': per})
    # (3) card sample on filtered alive-vulnerable states (100 per stage)
    pools, passed = {}, {'s3e20': [], 's1n': []}
    if feq:
        for r in per:
            z = np.load(str(features_prefix(work, r['phase'], r['seed'])) + '.features.npz')
            av = z['alive_vul'].tolist()
            al = allowed_local(r['states'], m67.STAGE_OF_DEMO_PHASE[r['phase']], r['deaths'])
            pools[(r['phase'], r['seed'])] = [k for k in al if av[k]]
            passed[r['phase']].append(r['seed'])
        picks = card_pick_filtered(passed, pools)
        _w(out / 'cp1b' / 'card' / 'sample.json', {f'{ph}_{s}': ks for (ph, s), ks in picks.items()})
        with ThreadPoolExecutor(2 * a.nproc) as ex:
            list(ex.map(lambda x: card_job(R, bud, x[0][0], x[0][1], x[1]), sorted(picks.items())))
        # (4) filtered ARM smoke twice (pipeline precondition for CP2; needs the 48500 rebuild)
        okp, _ = m61.rebuild_ok(work, m67.SMOKE_PARENT)
        if okp:
            with ThreadPoolExecutor(2) as ex:
                runs = dict(zip('AB', ex.map(lambda t: smoke_job(R, bud, t), 'AB')))
            _w(out / 'cp1b' / 'smoke.json', dict(smoke_compare(a), runs=runs))
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta['wall_s'] = round(time.time() - t0, 1)
    _w(out / 'cp1b' / 'run_meta.json', meta)
    return cp1b_finalize(out)


def rebuild_job(R, bud, p, it):
    """m61 aux-buffer rebuild of one M54 iteration (unchanged child via m67 'rebuild'), CP2 budget."""
    a = R.a
    d = pathlib.Path(a.work_dir) / 'rebuild' / str(p)
    d.mkdir(parents=True, exist_ok=True)
    key = f'rebuild_{p}_it{it}'
    if (d / f'it{it}.summary.json').exists():
        return
    if not bud.reserve(key, m61.M54_STEPS):
        bud.note({'job': key, 'skipped': 'hard_stop'})
        return
    rc, wall = R.run(m67.ME + ['rebuild', *_lib(a), '--parent', str(p), '--it', str(it), '--out', str(d / f'it{it}')],
                     d / f'it{it}.log', prio=2)
    bud.settle(key, m61.M54_STEPS, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': m61.M54_STEPS})


def cp1b_finalize(out):
    out = pathlib.Path(out)
    flt = json.loads(FILTER_FILE.read_text())
    rr = json.loads((out / 'cp1b' / 'rerecord.json').read_text())
    try:
        rows, missing = card_rows(out)
    except FileNotFoundError:
        rows, missing = {'s3e20': [], 's1n': []}, None
    fatal = {ph: fatal_count(v) for ph, v in rows.items()}
    res = {'task': TASK_ID, 'checkpoint': 'CP1b', 'preregistration': PREREGISTRATION,
           'cp1b': cp1b_pass(flt['features_equal_committed'] and rr['all_equal'],
                             flt['summary']['stage3_below_window_kept_fraction'], fatal),
           'rerecord_all_equal': rr['all_equal'], 'card_label_jobs_missing': missing,
           'filter_summary': flt['summary'], 'allowed_rows_sha256': flt['allowed_rows_sha256']}
    sm = out / 'cp1b' / 'smoke.json'
    res['smoke'] = json.loads(sm.read_text()) if sm.exists() else None
    res['cp2_precondition_smoke_ok'] = bool(res['smoke'] and res['smoke'].get('pass'))
    bud = json.loads((out / 'cp1b' / 'budget.json').read_text())
    res['decisions_cp1b'] = bud['checks_decisions'] + sum(bud['charged'].values())
    res['decisions_by_kind'] = {k: sum(v for kk, v in bud['charged'].items() if kk.startswith(k))
                                for k in ('rerecord_', 'card_', 'smoke_')}
    b2 = out / 'cp2' / 'budget.json'
    res['decisions_cp2_rebuild'] = sum(json.loads(b2.read_text())['charged'].values()) if b2.exists() else 0
    res['skipped_jobs'] = [j for j in bud['jobs'] if 'skipped' in j]
    res['failed_jobs'] = [j for j in bud['jobs'] if j.get('rc') not in (0, None)]
    res['hard_stop'] = CP1B_HARD_STOP
    _w(out / 'cp1b' / 'cp1b.json', res)
    (out / 'DATASET_CARD.json').write_text(json.dumps(dataset_card(out, res, rows, missing), indent=1,
                                                      sort_keys=True) + '\n')
    print(json.dumps({'cp1b': res['cp1b'], 'smoke_ok': res['cp2_precondition_smoke_ok'],
                      'decisions_cp1b': res['decisions_cp1b']}, indent=1, default=float))
    return 0


def dataset_card(out, res, rows, missing):
    flt = json.loads(FILTER_FILE.read_text())

    def fat(rs):
        x, den, n = fatal_count(rs)
        return {'sampled': n, 'nonempty_safe_set': den, 'fatal': x, 'rate': x / den if den else None}
    b = json.loads((M67_DIR / 'demo_buffer.json').read_text())
    return {
        'name': 'm68_filtered_v4_demo_buffer', 'task': TASK_ID, 'preregistration': PREREGISTRATION,
        'dataset': 'M67 teacher-v4 demo buffer (committed demos, re-recorded features = committed sha256) restricted '
                   'to the allowed rows: Stage 3 decision index < 10,000 and no decision within [d - 120, d + 240] of '
                   'a v4 death d; label = v4 executed action',
        'purpose': 'M68 ARM: (a) half of every aux-CE minibatch, (b) rollout start states (allowed start points)',
        'source': 'evidence/m67_v4_demo_ppo_20261204 (demo_buffer.json, demos/, cp1/cp1.json death_decisions)',
        'game_seeds': {'stage3_easy': m67.DEMO_SEEDS['s3e20'], 'stage1_normal': m67.DEMO_SEEDS['s1n'], 'dev': [],
                       'sealed': []},
        'source_states': b['states'], 'source_sha256': b['sha256'], 'allowed_rows': flt['summary']['allowed_rows'],
        'allowed_rows_sha256': flt['allowed_rows_sha256'], 'filter_summary': flt['summary'],
        'oracle_fatal_label_rate_sample': {
            'oracle': 'M25_BESTOF_H120 (e13b lazy query of the v4 action; continuations {E2 teacher, E13 student})',
            'label_jobs_missing': missing, 'stage3_easy': fat(rows['s3e20']), 'stage1_normal': fat(rows['s1n']),
            'sampling': f'{CARD_DEMOS_PER_STAGE} demos per stage x {CARD_STATES_PER_DEMO} pre-step-alive vulnerable '
                        f'allowed states, random.Random({CARD_SEED}); CP1b gate <= {CP1B_FATAL_MAX}/{CP1B_SAMPLE} per stage'},
        'known_defects': [
            'Privileged teacher (simulator forks); demonstrations, not a deployable policy.',
            'Backtracked windows replace the base planner for 8 frames; between hits the label is the base planner.',
            'Non-alive (respawn) and invulnerable states outside the death windows stay in the buffer (as M67).'],
        'decisions_cp1b': res.get('decisions_cp1b')}


# ------------------------------------------------------------------ CP2
def val_job(R, bud, label, model, sha, stage, seed, d, prio):
    a = R.a
    job = f'val_{label}_s{stage}_{seed}'
    d.mkdir(parents=True, exist_ok=True)
    prefix = d / f's{stage}_{seed}'
    if pathlib.Path(str(prefix) + '.report.jsonl.gz').exists() and pathlib.Path(str(prefix) + '.difficulty.json').exists():
        return
    worst = m61.TRAIN_CAP[stage] + m61.EP_SLACK
    if not bud.reserve(job, worst):
        bud.note({'job': job, 'skipped': 'hard_stop'})
        return
    cmd = ME + ['val-episode', *_lib(a), '--model', str(model), '--model-sha256', sha, '--stage', str(stage),
                '--seed', str(seed), '--out-prefix', str(prefix)]
    rc, wall = R.run(cmd, str(prefix) + '.stderr.txt', prio=prio)
    rep = read_gz(str(prefix) + '.report.jsonl.gz')[0] if rc == 0 else None
    if rc == 0:
        pathlib.Path(str(prefix) + '.stderr.txt').unlink()
    else:
        for suf in ('trace.jsonl.gz', 'report.jsonl.gz', 'obs.jsonl.gz', 'lasers.jsonl.gz', 'fatal.json',
                    'difficulty.json', 'm56meta.json', 'm56obs.jsonl.gz'):
            pathlib.Path(f'{prefix}.{suf}').unlink(missing_ok=True)
    bud.settle(job, rep['frames'] if rep else worst, {'job': job, 'rc': rc, 'wall_s': wall,
                                                      'frames': rep['frames'] if rep else None})


def chain(R, bud, p, arm, t0):
    """Phases 0-5 of one candidate (m61._phase_cmd + --arm; ARM with the filtered demos), then its validation."""
    a = R.a
    name = cand(p, arm)
    cdir, work = pathlib.Path(a.out_dir) / name, pathlib.Path(a.work_dir) / name
    cdir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    for j in range(CP2_LAST_PHASE + 1):
        if (work / f'state_phase{j}.json').exists():
            continue
        if time.time() - t0 > a.wall_limit_s:
            bud.note({'job': f'{name}_phase{j}', 'skipped': 'wall_limit'})
            return
        worst = m61.phase_total(j) + (PREFIX_RESERVE if arm == 'v4' else 0)
        key = f'train_{name}_phase{j}'
        if not bud.reserve(key, worst):
            bud.note({'job': key, 'skipped': 'hard_stop'})
            return
        cmd = m61._phase_cmd(a, p, j, work, cdir) + ['--arm', arm]
        if arm == 'v4':
            cmd += ['--demo-dir', str(M67_DIR), '--demo-buffer', str(pathlib.Path(a.work_dir) / 'demo_buffer')]
        rc, wall = R.run(cmd, str(work / f'phase{j}.log'), prio=0)
        ok = rc == 0 and (work / f'state_phase{j}.json').exists()
        used = m61.phase_total(j)
        mix = cdir / 'aux_mix' / f'phase{j}.json'
        if ok and mix.exists():
            used += json.loads(mix.read_text())['prefix_decisions']
        bud.settle(key, used if ok else worst, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': used if ok else worst})
        print(f'{time.strftime("%H:%M:%S")} {key} rc {rc} wall {wall} used {used} total {bud.total()}', flush=True)
        if not ok:
            return
    model = work / f'model_phase{CP2_LAST_PHASE}.pt'
    shutil.copyfile(model, cdir / f'cp2_model_phase{CP2_LAST_PHASE}.pt')
    shutil.copyfile(work / f'state_phase{CP2_LAST_PHASE}.json', cdir / f'cp2_state_phase{CP2_LAST_PHASE}.json')
    sha = sha256(model)
    ts = [threading.Thread(target=val_job, args=(R, bud, name, model, sha, st, s, cdir / f'val_phase{CP2_LAST_PHASE}', 1))
          for st in (3, 1) for s in m67.VAL_SEEDS[st]]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


def cmd_cp2(a):
    if not preregistered():
        sys.exit('CP2 needs the M68 preregistration in the ledger')
    out = pathlib.Path(a.out_dir)
    c1 = json.loads((out / 'cp1b' / 'cp1b.json').read_text())
    if not (c1['cp1b']['pass'] and c1['cp2_precondition_smoke_ok']):
        sys.exit('CP1b did not pass (or the filtered smoke failed): no training phase')
    for p in PARENTS:
        ok, _ = m61.rebuild_ok(a.work_dir, p)
        if not ok:
            sys.exit(f'aux-buffer rebuild of {p} missing or failed')
    apply()
    R = Run(a, out)
    bud = m67.Budget(out / 'cp2' / 'budget.json', 0, CP2_HARD_STOP)
    t0 = time.time()
    mp = out / 'cp2' / 'run_meta.json'
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    meta.setdefault('starts_utc', []).append(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    meta['provenance'] = {'library_sha256': sha256(a.library), 'nothreads_shim_sha256': sha256(a.nothreads_shim),
                          'python': sys.version.split()[0], 'm67_sha256': M67_SHA256}
    import torch
    meta['provenance']['torch'] = torch.__version__
    _w(mp, meta)
    ths = [threading.Thread(target=chain, args=(R, bud, p, arm, t0)) for p in PARENTS for arm in ARMS]
    for p in PARENTS:                  # parents on the validation seeds (lowest priority: fills idle slots)
        model = m67.parent_model(p)
        sha = m67.parent_sha(p)
        for st in (3, 1):
            for s in m67.VAL_SEEDS[st]:
                ths.append(threading.Thread(target=val_job, args=(R, bud, f'parent_{p}', model, sha, st, s,
                                                                  out / f'parent_{p}' / 'val', 2)))
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta.setdefault('wall_s', []).append(round(time.time() - t0, 1))
    _w(mp, meta)
    return cp2_finalize(out)


def val_summary(d):
    import m54_stage3_curriculum as m54
    res = {}
    for st in (3, 1):
        e = m54._episodes(pathlib.Path(d), st, m67.VAL_SEEDS[st]) if pathlib.Path(d).exists() else {'complete': False}
        if not e.get('complete'):
            return None
        difs = [json.loads((pathlib.Path(d) / f's{st}_{s}.difficulty.json').read_text())['reported_difficulty_values']
                for s in m67.VAL_SEEDS[st]]
        res[f's{st}'] = {'per_seed': e['per_seed'], 'mean_S': m61.s_score(e['per_seed'], m67.VAL_SEEDS[st]),
                         'clears': e['clears'], 'deaths': e['deaths'], 'bombs': e['bombs'],
                         'fatal_outward': e['fatal_outward'], 'difficulty_ok': all(x == [m67.stage_difficulty(st)]
                                                                                    for x in difs)}
    return res


def cp2_finalize(out):
    out = pathlib.Path(out)
    vals, complete = {}, True
    for p in PARENTS:
        vals[f'parent_{p}'] = val_summary(out / f'parent_{p}' / 'val')
        for arm in ARMS:
            vals[cand(p, arm)] = val_summary(out / cand(p, arm) / f'val_phase{CP2_LAST_PHASE}')
    complete = all(v is not None for v in vals.values())
    res = {'task': TASK_ID, 'checkpoint': 'CP2', 'preregistration': PREREGISTRATION, 'complete': complete,
           'val_seeds': {str(k): v for k, v in m67.VAL_SEEDS.items()}}
    score = {k: (m67.val_score(v['s3']['mean_S'], v['s1']['clears']) if v else None) for k, v in vals.items()}
    if complete:
        res['cp2'] = m67.cp2_pass({p: score[cand(p, 'v4')] for p in PARENTS}, {p: score[cand(p, 'ctrl')] for p in PARENTS},
                                  {p: vals[cand(p, 'v4')]['s1']['clears'] for p in PARENTS},
                                  {p: vals[cand(p, 'ctrl')]['s1']['clears'] for p in PARENTS},
                                  {(arm, p): vals[cand(p, arm)]['s3']['mean_S'] for p in PARENTS for arm in ARMS},
                                  {p: vals[f'parent_{p}']['s3']['mean_S'] for p in PARENTS})
    else:
        res['cp2'] = {'pass': False, 'reason': 'incomplete (infrastructure failure, budget or wall stop)'}
    res['val'] = {k: ({'S3_mean_S': float(v['s3']['mean_S']), 'S3_per_seed': [
        m61.episode_value(r) for r in v['s3']['per_seed']], 'S3_deaths': v['s3']['deaths'],
        'N_clears': v['s1']['clears'], 'N_deaths': v['s1']['deaths'],
        'bombs': v['s3']['bombs'] + v['s1']['bombs'],
        'fatal_outward': (v['s3']['fatal_outward'] or 0) + (v['s1']['fatal_outward'] or 0),
        'difficulty_ok': v['s3']['difficulty_ok'] and v['s1']['difficulty_ok'],
        'val_score': float(score[k])} if v else None) for k, v in vals.items()}
    res['training'] = {}
    for p in PARENTS:
        for arm in ARMS:
            cdir = out / cand(p, arm)
            ph = [json.loads(l) for l in (cdir / 'phases.jsonl').read_text().splitlines()] if (cdir / 'phases.jsonl').exists() else []
            mix = [json.loads((cdir / 'aux_mix' / f'phase{j}.json').read_text()) for j in range(CP2_LAST_PHASE + 1)
                   if (cdir / 'aux_mix' / f'phase{j}.json').exists()]
            dif = [json.loads((cdir / 'difficulty' / f'phase{j}.json').read_text()) for j in range(CP2_LAST_PHASE + 1)
                   if (cdir / 'difficulty' / f'phase{j}.json').exists()]
            res['training'][cand(p, arm)] = {
                'phases_done': len(ph), 'decisions_per_s': [x['decisions_per_s'] for x in ph],
                'episodes_started': [x['episodes_started'] for x in ph],
                'demo_starts': [m['demo_starts'] for m in mix], 'episodes': [m['episodes'] for m in mix],
                'prefix_decisions': [m['prefix_decisions'] for m in mix],
                'aux_demo_drawn': [m['demo_drawn'] for m in mix],
                'difficulty_reported': [x['reported'] for x in dif],
                'model_phase5_sha256': sha256(cdir / f'cp2_model_phase{CP2_LAST_PHASE}.pt')
                if (cdir / f'cp2_model_phase{CP2_LAST_PHASE}.pt').exists() else None}
    bud = json.loads((out / 'cp2' / 'budget.json').read_text())
    res['decisions_cp2'] = bud['checks_decisions'] + sum(bud['charged'].values())
    res['decisions_by_kind'] = {k: sum(v for kk, v in bud['charged'].items() if kk.startswith(k))
                                for k in ('rebuild_', 'train_', 'val_')}
    c1 = json.loads((out / 'cp1b' / 'cp1b.json').read_text())
    res['decisions_m68_so_far'] = res['decisions_cp2'] + c1['decisions_cp1b']
    res['skipped_jobs'] = [j for j in bud['jobs'] if 'skipped' in j]
    res['failed_jobs'] = [j for j in bud['jobs'] if j.get('rc') not in (0, None)]
    res['hard_stop'] = CP2_HARD_STOP
    _w(out / 'cp2' / 'cp2.json', res)
    write_manifest(out)
    print(json.dumps({'cp2': res['cp2'], 'decisions_cp2': res['decisions_cp2'], 'val': res['val']}, indent=1,
                     default=float))
    return 0


def _w(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + '\n')


def write_manifest(out, name='SHA256SUMS'):
    out = pathlib.Path(out)
    files = sorted(q for q in out.rglob('*') if q.is_file() and not q.name.startswith('SHA256SUMS'))
    (out / name).write_text(''.join(f'{sha256(q)}  {q.relative_to(out)}\n' for q in files))


def cmd_recompute(a):
    """Recompute CP1b (and CP2 if present) from the committed files."""
    out = pathlib.Path(a.evidence_dir)
    bad = []
    if (out / 'SHA256SUMS').exists():
        bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
               if sha256(out / n) != d]
    rows, per, summ = committed_filter()
    flt = json.loads((out / 'cp1b' / 'filtered_buffer.json').read_text())
    res = {'manifest_mismatches': bad, 'filter_reproduced': rows_sha256(rows) == flt['allowed_rows_sha256']
           and json.loads(json.dumps(summ)) == flt['summary']}
    com = json.loads((out / 'cp1b' / 'cp1b.json').read_text())
    rr = json.loads((out / 'cp1b' / 'rerecord.json').read_text())
    crow, _ = card_rows(out)
    again = cp1b_pass(flt['features_equal_committed'] and rr['all_equal'], summ['stage3_below_window_kept_fraction'],
                      {ph: fatal_count(v) for ph, v in crow.items()})
    res['cp1b_reproduced'] = json.loads(json.dumps(again, default=float)) == com['cp1b']
    res['cp1b_pass'] = again['pass']
    if (out / 'cp2' / 'cp2.json').exists():
        c2 = json.loads((out / 'cp2' / 'cp2.json').read_text())
        tmp = dict(c2)
        vals = {}
        for p in PARENTS:
            vals[f'parent_{p}'] = val_summary(out / f'parent_{p}' / 'val')
            for arm in ARMS:
                vals[cand(p, arm)] = val_summary(out / cand(p, arm) / f'val_phase{CP2_LAST_PHASE}')
        if all(v is not None for v in vals.values()):
            score = {k: m67.val_score(v['s3']['mean_S'], v['s1']['clears']) for k, v in vals.items()}
            again2 = m67.cp2_pass({p: score[cand(p, 'v4')] for p in PARENTS}, {p: score[cand(p, 'ctrl')] for p in PARENTS},
                                  {p: vals[cand(p, 'v4')]['s1']['clears'] for p in PARENTS},
                                  {p: vals[cand(p, 'ctrl')]['s1']['clears'] for p in PARENTS},
                                  {(arm, p): vals[cand(p, arm)]['s3']['mean_S'] for p in PARENTS for arm in ARMS},
                                  {p: vals[f'parent_{p}']['s3']['mean_S'] for p in PARENTS})
            res['cp2_reproduced'] = json.loads(json.dumps(again2, default=float)) == tmp['cp2']
            res['cp2_pass'] = again2['pass']
        else:
            res['cp2_reproduced'] = tmp['cp2'].get('pass') is False
    print(json.dumps(res))
    ok = not bad and res['filter_reproduced'] and res['cp1b_reproduced'] and res.get('cp2_reproduced', True)
    return 0 if ok else 1


def cmd_checks(a):
    """Before the preregistration (0 native decisions): sha256 pins, parents, the filter computed from the committed
    M67 files (counts, kept fraction), allowed starts non-empty for every demo."""
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    rows, per, summ = committed_filter()
    res = {'m67_sha256_ok': m67_file_ok(), 'm61_sha256_ok': m67.m61_file_ok(), 'm65_sha256_ok': m67.m65_file_ok(),
           'parent_sha256_ok': {str(p): sha256(m67.parent_model(p)) == m67.parent_sha(p) for p in PARENTS},
           'm67_seed_audit': m67.seed_audit(), 'filter_summary': summ, 'allowed_rows_sha256': rows_sha256(rows),
           'per_demo_allowed_starts': {f"{r['phase']}_{r['seed']}": r['allowed_starts'] for r in per},
           'decisions': 0}
    res['pass'] = bool(res['m67_sha256_ok'] and res['m61_sha256_ok'] and res['m65_sha256_ok']
                       and all(res['parent_sha256_ok'].values()) and res['m67_seed_audit']['pass']
                       and summ['stage3_below_window_kept_fraction'] >= float(CP1B_KEEP_MIN))
    _w(out / 'checks.json', res)
    print(json.dumps({k: v for k, v in res.items() if k != 'per_demo_allowed_starts'}, indent=1, default=float))
    return 0 if res['pass'] else 1


# ------------------------------------------------------------------ main
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        sys.exit(__doc__)
    mode = argv[0]
    if mode == 'phase':
        apply()
        return cmd_phase_child(argv)
    if mode == 'rebuild':
        apply()
        return m61.main(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)

    def lib(s):
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
    s = sub.add_parser('checks')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    for name in ('cp1b', 'cp2'):
        s = sub.add_parser(name)
        lib(s)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--work-dir', required=True)
        s.add_argument('--nothreads-shim', required=True)
        s.add_argument('--nproc', type=int, default=2)
        if name == 'cp2':
            s.add_argument('--wall-limit-s', type=float, default=WALL_LIMIT_S,
                           help='no training phase starts after this many seconds of CP2 wall time (run cap 3.5 h '
                                'minus the CP1b wall time of the same session)')
    s = sub.add_parser('val-episode')
    lib(s)
    for k in ('--model', '--model-sha256', '--out-prefix'):
        s.add_argument(k, required=True)
    s.add_argument('--stage', type=int, choices=(1, 3), required=True)
    s.add_argument('--seed', type=int, required=True)
    for name in ('cp1b-finalize', 'cp2-finalize', 'recompute'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = ap.parse_args(argv)
    if a.mode == 'val-episode':
        apply()
    return {'checks': cmd_checks, 'cp1b': cmd_cp1b, 'cp2': cmd_cp2, 'val-episode': cmd_val_episode,
            'cp1b-finalize': lambda x: cp1b_finalize(x.evidence_dir),
            'cp2-finalize': lambda x: cp2_finalize(x.evidence_dir), 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
