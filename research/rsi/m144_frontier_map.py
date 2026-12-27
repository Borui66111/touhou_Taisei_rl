#!/usr/bin/env python3
"""M144 (lane B, LONG, eval only): does LATEH-125 (M139) in the M121 ARM stack also move the rest of the hard frontier?

Brief claude/taisei-rsi-worker-brief-20261215-d.md, lane B (supervisor Cycle 102).
H144: LATEH-125 in the M121 ARM stack clears more than the current holder across the hard rows, on seeds that played no part
in making or choosing it.

THIN WRAPPER over the pinned M139 evaluation driver (m139_hard_eval.py 3d64f190...) and fresh_eval_common.py (bd8d40e5...):
  * ARM = LATEH-125 in the M121 ARM stack = M139's ARM child (M112 harness + M104 stage observer + M112 learned-request
    layer + m121.install_comb); model gate = M139's committed sha AND the shas of T-20261128-456.
  * REF = the current holder per row. S3H / S4H / S4N / S3L (M121 stack, LATE-107) and S4L / S2L (B89-COMBO) are the committed
    fresh-seed episodes of M141 CP2 / M140 / M142 (runner manifests checked, M112's loader under that task's id). Only S2H
    is played here: B89-COMBO = the same child without install_comb (M136 K1's sequence).
Rows (Bombs allowed, deterministic, wall mask on; 3 lineages x 32 seeds = 96 episodes per arm, S5N 3 x 16 = 48, ARM only):
  CP1 (ARM): S3H 169200-169231, S4H 169300-169331, S4N 168000-168031, S3L 180200-180231 (20k).
  CP2: S4L 180100-180131, S2L 180000-180031 (ARM), S2H 181000-181031 (ARM + REF) (20k), S5N 181100-181115 (ARM, 30k).
  The ARM plays the committed REF seeds on purpose (paired). New block 181000-181999 (scanned first). Pipelines
  181990-181995. Dev only in the two step-0 identity re-runs; no sealed seed.
STEP 0 (<= 350,000): pins; model gates; seed scan of the new block; the REF blocks' seed hits belong to M140 / M141 / M142 only;
  committed REF recount 33 / 27 / 71 / 11 / 18 / 8 of 96; ARM identity = committed M139 CP2 S3H 48600 / 42152; REF identity =
  committed M136 CP2 S2H B89 48600 / 42152; ARM pipelines (48600) on S4N, S2H, S2L, S3L, S4L, S5N + open-loop replays.
MEASURES. Value = cap if cleared else alive frames. D = ARM - REF genuine clears. R = mean over the rows of (ARM mean value /
  REF mean value).
CRITERIA (brief, verbatim in substance).
  CP1 (four rows, 384 pairs): PASS -> self-continue iff D >= +16 AND R >= 1.04 AND every reported clear genuine. FALSIFIED
    (final) iff D <= 0 OR R < 1.00. Else borderline -> END, wake. (Thresholds met with a non-genuine clear = INTEGRITY_STOP.)
  CP2 = final, over the seven rows with a REF (672 pairs, CP1 rows included): SUPPORTED iff D >= +34 AND R >= 1.05 AND every
    clear genuine AND the lowest-seed ARM clear of each row with a clear replays digest-equal. FALSIFIED iff D <= 0 or
    R < 1.00. Else INDETERMINATE.
  Row claims (separate): the ARM becomes the row's holder iff D >= +10 of 96 AND row value ratio >= 1.03; the old holder stays
    iff D <= -10; otherwise tied. S5N first capability iff >= 3/48 genuine clears.
REPORT: per lineage clears and deaths; seed-paired counts; Bombs rule / learned; stock empty at the life loss; life losses before /
  after frame 10,000; S5N furthest boss phase; a seed-cluster bootstrap interval for D (report only).
BUDGET: <= 12M decisions, hard 15M. 12 shards per checkpoint; a shard's stop = that shard's OWN worst case (CP2: or the budget
  share if lower); jobs <= 330 min. An episode cut by a stop makes the checkpoint INCOMPLETE, never silently shorter.
Modes: episode / replay (children), step0, m144-cp1 / m144-cp2 (runner entries, --shard i), shard-stops, collect, recompute,
  seed-scan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import random
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PINS = {'m139_hard_eval.py': '3d64f190fb03ae6c928ca7c215f35c7551dc9681f8ec21717d0924f164cf8a34',
        'fresh_eval_common.py': 'bd8d40e5fffc5a6bb581a540c0f9b7f94b041be19064ddce519b53635929ff92'}


def check_pins():
    for f, h in PINS.items():
        if hashlib.sha256((HERE / f).read_bytes()).hexdigest() != h:
            raise SystemExit(f'M144: the pinned {f} differs')


check_pins()
import fresh_eval_common as fec  # noqa: E402  (pinned)
import m139_hard_eval as e9  # noqa: E402  (pinned; pins m112 / m115 / m121 / m136 / the forks itself)

m112, m115, m121, m136, m98, m104 = e9.m112, e9.m115, e9.m121, e9.m136, e9.m98, e9.m104
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M144', 'M144 preregistration', 'M144 CP1', 'M144 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm144_frontier_map_20261216'
RESULTS, PARENTS, BOMB, CAP20, CAP30 = e9.RESULTS, list(e9.PARENTS), e9.BOMB, e9.CAP20, e9.CAP30
REF, ARM = 'ref', 'arm'
WHO = (REF, ARM)
EASY, NORMAL, HARD, LUNATIC = 1, 2, 3, 4
N_SEEDS = 32
CP1_ROWS, CP2_ROWS = ('s3h', 's4h', 's4n', 's3l'), ('s4l', 's2l', 's2h')
PROBE = 's5n'
REF_ROWS = CP1_ROWS + CP2_ROWS
GROUPS = REF_ROWS + (PROBE,)
STAGES = {'s3h': (3, HARD, CAP20, list(range(169200, 169232))), 's4h': (4, HARD, CAP20, list(range(169300, 169332))),
          's4n': (4, NORMAL, CAP20, list(range(168000, 168032))), 's3l': (3, LUNATIC, CAP20, list(range(180200, 180232))),
          's4l': (4, LUNATIC, CAP20, list(range(180100, 180132))), 's2l': (2, LUNATIC, CAP20, list(range(180000, 180032))),
          's2h': (2, HARD, CAP20, list(range(181000, 181032))), 's5n': (5, NORMAL, CAP30, list(range(181100, 181116)))}
PIPE = {'s4n': 181990, 's2h': 181991, 's2l': 181992, 's3l': 181993, 's4l': 181994, 's5n': 181995}
SCAN_BLOCK = LANE_B = (181000, 181999)
USED = [(104000, 109999), (120000, 180999), (42152, 42167), (43000, 43099)]
SEALED = set(range(43000, 43100))
ARM_PREFIX, B89_PREFIX = 'm139_lateh125stack_of_', 'm106_bomb_of_'
# committed REF episodes: row -> (results job, task id, checkpoint dir, candidate prefix, stack); clears of 96
COMB, B89 = 'comb', 'b89'
REF_SRC = {'s3h': ('m141-cp2-20261215', 'M141', 'cp2', 'm141_ref_of_', COMB),
           's4h': ('m141-cp2-20261215', 'M141', 'cp2', 'm141_ref_of_', COMB),
           's4n': ('m140-cp1-20261215', 'M140', 'cp1', 'm137_comb_of_', COMB),
           's3l': ('m142-cp1-20261215', 'M142', 'cp1', 'm136_comb_of_', COMB),
           's4l': ('m142-cp1-20261215', 'M142', 'cp1', B89_PREFIX, B89),
           's2l': ('m142-cp1-20261215', 'M142', 'cp1', B89_PREFIX, B89)}
REF_CLEARS = {'s3h': 33, 's4h': 27, 's4n': 71, 's3l': 11, 's4l': 18, 's2l': 8}
LATEH_SHA = {48500: '0fadac91a48be434e7c835817fbb96c8eaa1b7399002eb200e121128965227cc',          # T-20261128-456
             48600: '0ef4aed2e4fae08668dfda3b08546e8d438e1c8019a4ec7f66cfb4b7585174b0',
             48700: '42e9fd94829b7e8a2750bdce9d4431274b3bcb7b8c8c61017095d1abd31465fe'}
LATE_SHA = dict(e9.tr.LATE_SHA)
P0, S0 = 48600, 42152


def cand(p, who):
    return {REF: f'{B89_PREFIX}{p}', ARM: f'{ARM_PREFIX}{p}'}[who]


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]
ID_DIRS = {'arm_s3h': RESULTS / 'm139-cp2-20261215' / f'cp2-{P0}', 'ref_s2h': RESULTS / 'm136-cp2-20261214' / f'cp2-{P0}'}
IDENTITIES = {k: (cand(P0, w), STAGES[g][0], STAGES[g][1], S0, ID_DIRS[k] / 'cp2' / g / cand(P0, w) / BOMB / str(S0))
              for k, g, w in (('arm_s3h', 's3h', ARM), ('ref_s2h', 's2h', REF))}
CHECKS_LIMIT, SHARDS = 350_000, 12
BUDGET, TOTAL_HARD_STOP = 12_000_000, 15_000_000
JOBS = {'cp1': 'm144-cp1-20261216', 'cp2': 'm144-cp2-20261216'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-15-d)
CP1_D, CP1_R, CP2_D, CP2_R, FALS_R = 16, Fraction(104, 100), 34, Fraction(105, 100), Fraction(1)
ROW_D, ROW_R, S5N_FIRST = 10, Fraction(103, 100), 3
CAP10 = 10_000


def who_of_arm(c):
    for w, pre in ((ARM, ARM_PREFIX), (REF, B89_PREFIX)):
        if str(c).startswith(pre):
            return w
    raise ValueError(f'not an M144 candidate: {c}')


lineage_of = e9.lineage_of


def model_path(c):
    return e9.tr.lateh_path(lineage_of(c)) if who_of_arm(c) == ARM else e9._PRISTINE['model_path'](c)


def committed_model_sha(c):
    p = lineage_of(c)
    if who_of_arm(c) == REF:
        return e9._PRISTINE['committed_model_sha'](c)      # M112's own B89 gate (pinned sha AND M106 runner manifest)
    h = e9.tr.lateh_committed_sha(p)
    return h if h == LATEH_SHA[p] else None


def epw(g):
    return e9.EPW[STAGES[g][2]]


# ------------------------------------------------------------------ pure rules (tested)
def measures(v, c, rows):
    """v = {row: {who: [values]}}, c = {row: {who: genuine clears}} -> D, R and the row ratios."""
    rr = {g: e9.ratio(v[g][ARM], v[g][REF]) for g in rows}
    a, b = (sum(int(c[g][w]) for g in rows) for w in (ARM, REF))
    return {'D': a - b, 'arm_clears': a, 'ref_clears': b, 'R': sum(rr.values(), Fraction(0)) / len(rr), 'row_ratios': rr,
            'row_D': {g: int(c[g][ARM]) - int(c[g][REF]) for g in rows}, 'pairs': sum(len(v[g][ARM]) for g in rows)}


def cp1_rule(v, c, all_genuine):
    m = measures(v, c, CP1_ROWS)
    if m['D'] <= 0 or m['R'] < FALS_R:
        o = 'FALSIFIED'
    elif m['D'] >= CP1_D and m['R'] >= CP1_R:
        o = 'PASS' if all_genuine else 'INTEGRITY_STOP'
    else:
        o = 'BORDERLINE'
    return {**m, 'verdict': o, 'self_continue': o == 'PASS', 'all_reported_clears_genuine': bool(all_genuine),
            'thresholds': {'D': CP1_D, 'R': CP1_R, 'falsified': 'D <= 0 or R < 1'}}


def row_claim(d, r):
    return 'ARM_HOLDS' if int(d) >= ROW_D and r >= ROW_R else 'REF_HOLDS' if int(d) <= -ROW_D else 'TIED'


def cp2_rule(v, c, s5n_clears, all_genuine, replays_ok):
    m = measures(v, c, REF_ROWS)
    cond = {'D': m['D'] >= CP2_D, 'R': m['R'] >= CP2_R, 'all_clears_genuine': bool(all_genuine),
            'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= 0 or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'conditions': cond, 'verdict': o, 'thresholds': {'D': CP2_D, 'R': CP2_R},
            'row_claims': {g: row_claim(m['row_D'][g], m['row_ratios'][g]) for g in REF_ROWS},
            's5n_first_capability': {'genuine_clears_of_48': int(s5n_clears),
                                     'verdict': 'SUPPORTED' if int(s5n_clears) >= S5N_FIRST else 'NOT_SUPPORTED'}}


def loss_rates(eps):
    """[(decisions, [life-loss steps])] -> losses and decisions before / from frame 10,000 and losses per 10k."""
    n0, n1 = sum(min(d, CAP10) for d, _ in eps), sum(max(0, d - CAP10) for d, _ in eps)
    l0 = sum(1 for _, ls in eps for x in ls if x < CAP10)
    l1 = sum(len(ls) for _, ls in eps) - l0
    return {'losses_before': l0, 'losses_after': l1, 'frames_before': n0, 'frames_after': n1,
            'per_10k_before': round(l0 * 1e4 / n0, 3) if n0 else None, 'per_10k_after': round(l1 * 1e4 / n1, 3) if n1 else None}


def paired(arm, ref):
    """{(lineage, seed): (cleared, value)} on the same keys -> seed-paired counts."""
    if set(arm) != set(ref):
        raise ValueError('unpaired episodes')
    ks = sorted(arm)
    return {'pairs': len(ks), 'both': sum(arm[k][0] and ref[k][0] for k in ks),
            'only_arm': sum(arm[k][0] and not ref[k][0] for k in ks), 'only_ref': sum(ref[k][0] and not arm[k][0] for k in ks),
            'neither': sum(not arm[k][0] and not ref[k][0] for k in ks),
            'arm_value_higher': sum(arm[k][1] > ref[k][1] for k in ks), 'ref_value_higher': sum(arm[k][1] < ref[k][1] for k in ks)}


def cluster_bootstrap(diffs_by_row, n=10_000, seed=144):
    """Report only. {row: {seed: ARM - REF clears summed over the lineages}} -> 95 % interval of D, seeds resampled within
    each row (a seed is one cluster of three lineages)."""
    rng = random.Random(seed)
    rows = [list(d.values()) for _, d in sorted(diffs_by_row.items())]
    xs = sorted(sum(sum(rng.choices(r, k=len(r))) for r in rows) for _ in range(n))
    return [xs[int(0.025 * n)], xs[int(0.975 * n) - 1]]


# ------------------------------------------------------------------ queue and budget (tested)
def run_specs(cp):
    """Seed-major [(group, cand, stage, diff, seed, dev, worst)]. Twelve episodes per seed index, rotated by the index so that
    every one of the 12 shards (every 12th spec) gets an even mix of rows and lineages. CP2 then appends the S5N probe."""
    if cp == 'cp1':
        per = [(g, ARM, p) for g in CP1_ROWS for p in PARENTS]
    elif cp == 'cp2':
        per = [(g, w, p) for g, w in (('s4l', ARM), ('s2l', ARM), ('s2h', ARM), ('s2h', REF)) for p in PARENTS]
    else:
        raise SystemExit('M144: cp1 / cp2 only')

    def spec(g, w, p, i):
        return (g, cand(p, w), STAGES[g][0], STAGES[g][1], STAGES[g][3][i], False, epw(g))
    out = [spec(*per[(i + k) % len(per)], i) for i in range(N_SEEDS) for k in range(len(per))]
    if cp == 'cp2':
        out += [spec(PROBE, ARM, p, i) for i in range(len(STAGES[PROBE][3])) for p in PARENTS]
    return out


def shard_worst(cp, i):
    """A shard's own worst case (never another shard's: the M141 launch error)."""
    return sum(s[-1] for s in fec.shard_of(run_specs(cp), i, SHARDS))


def shard_stops(cp, used, mean_decisions=None):
    """-> {'ok', 'stops': {shard: stop}, ...}. stop = min(own worst, equal share of what is left of the hard budget after the
    replay reserve). CP2 also needs each shard's projection (20k episodes at the CP1 mean x 1.05, S5N at its worst) <= stop."""
    reserve = sum(epw(g) for g in GROUPS) if cp == 'cp2' else 0
    share = (TOTAL_HARD_STOP - int(used) - reserve) // SHARDS
    stops, proj = {}, {}
    for i in range(SHARDS):
        specs = fec.shard_of(run_specs(cp), i, SHARDS)
        stops[i] = min(shard_worst(cp, i), share)
        if mean_decisions is not None:
            proj[i] = float(sum(s[-1] if s[0] == PROBE else Fraction(mean_decisions) * Fraction(105, 100) for s in specs))
    ok = share > 0 and int(used) + sum(stops.values()) + reserve <= TOTAL_HARD_STOP and all(proj[i] <= stops[i] for i in proj)
    return {'ok': bool(ok), 'stops': stops, 'projected': proj, 'used': int(used), 'replay_reserve': reserve,
            'total_if_all_stop': int(used) + sum(stops.values()) + reserve}


# ------------------------------------------------------------------ gates (tested)
def cp2_open(events):
    """CP2 needs the first M144 CP1 measurement event: 'succeeded' with metrics.cp1_unambiguous true (the preregistered
    self-continue), or a later experiment_plan 'M144 Amendment A' citing it (supervisor)."""
    for i, e in enumerate(events):
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) \
                and m.get('task') == TASK_ID and m.get('checkpoint') == 'CP1':
            return (e.get('status') == 'succeeded' and m.get('cp1_unambiguous') is True) or any(
                x.get('kind') == 'experiment_plan' and str(x.get('intervention', '')).startswith(AMEND_A_MARK)
                and e9._cites(x, e['event_id']) for x in events[i + 1:])
    return False


def seed_allowed(a, events=None):
    seed, g = int(a.seed), e9.group_of_sd(a.stage, a.difficulty)
    if seed in SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or g not in GROUPS:
        return False
    w = who_of_arm(a.cand)
    if a.identity:
        return any((a.cand, int(a.stage), int(a.difficulty), seed) == v[:4] for v in IDENTITIES.values()) and not a.check
    if a.check:
        return seed == PIPE.get(g) and w == ARM and lineage_of(a.cand) == P0
    evs = m112._events() if events is None else events
    if m112.prereg_id(evs) is None or seed not in STAGES[g][3] or (w == REF and g != 's2h'):
        return False
    return g in CP1_ROWS or cp2_open(evs)


def seed_scan():
    return fec.seed_scan(SCAN_BLOCK, LANE_B, USED, TASK_ID, m112._events())


def ref_seed_owners():
    """The ARM replays committed REF seeds on purpose. Every evidence / fan-out file that holds one of them under a seed-named
    key must belong to the task that played the REF episodes (or to a later task that only read them, none so far)."""
    import m72_s1_pickup_ppo as m72
    vals = [('evidence/' + f, v) for f, v in m72.evidence_seed_values(skip_prefix='m144_')[0]]
    vals += [('results/' + f, v) for f, v in m72.evidence_seed_values(root=RESULTS, skip_prefix='m144-')[0]]
    out = {}
    for g, (_, task, *_) in REF_SRC.items():
        sd, by = set(STAGES[g][3]), {}
        for f, v in vals:
            if v in sd:
                t = f.split('/')[1][:4].upper()
                by[t] = by.get(t, 0) + 1
        out[g] = {'played_by': task, 'hits_by_task': by, 'ok': set(by) == {task}}
    return out


# ------------------------------------------------------------------ binding
REBIND = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR,
              STAGES=STAGES, GROUPS=GROUPS, PIPE=PIPE, PIPELINE_SEEDS=sorted(PIPE.values()), SCAN_BLOCK=SCAN_BLOCK,
              LANE_A=LANE_B, USED=USED, IDENTITIES=IDENTITIES, CHECKS_LIMIT=CHECKS_LIMIT, CP1_JOB_WORST=0, CP1_JOB_STOP=0,
              CP2_JOB_LINE=0, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME, WHO=WHO,
              ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path,
              committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan)


def bind():
    """Point M139's eval driver (hence M112's module names) at M144. Every process runs this at import."""
    missing = [k for k in REBIND if not hasattr(e9, k)]
    if missing:
        raise SystemExit(f'M144: names not in m139_hard_eval: {missing}')
    for k, v in REBIND.items():
        setattr(e9, k, v)
    return e9.bind()


bind()


# ------------------------------------------------------------------ child
def cmd_episode(argv):
    """ARM: M139's child unchanged. REF (B89-COMBO): the same sequence without the comb fork (M136 K1's child)."""
    a = m112._ns(argv[1:])
    if who_of_arm(a.cand) == ARM:
        return e9.cmd_episode(argv)
    if a.force_step is not None:
        sys.exit('M144: no forced Bomb steps')
    bind()
    g = e9.group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M144: unknown row')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M144 episode: seed / model / gate refused')
    m104.install_stage_obs(a.stage)
    m112.install_learned(a.out_prefix)
    return m98.cmd_episode(argv)


# ------------------------------------------------------------------ runner
def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


def cmd_runner(a, cp):
    m93 = m112.apply(GROUPS[0], 'cp1')
    evs = m112._events()
    if m112.prereg_id(evs) is None or not checks_passed():
        sys.exit('M144 needs its preregistration and passing step-0 checks')
    if cp == 'cp2' and not cp2_open(evs):
        sys.exit('M144 CP2 needs an unambiguous M144 CP1 event (or Amendment A)')
    if int(a.hard_stop) > shard_worst(cp, a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, fec.shard_of(run_specs(cp), a.shard, SHARDS), cp, int(a.shard))


# ------------------------------------------------------------------ load
def _tag(eps, who, stack, shas):
    for x in eps:
        x['who'] = who
        if x['ep']['model_sha256'] != shas[lineage_of(x['cand'])]:
            raise RuntimeError(f"model sha mismatch in {x['prefix']}")
        has_fork = any(pathlib.Path(f"{x['prefix']}.{s}.json").exists() for s in ('comb', 'fork2'))
        if stack == COMB:
            ok, r = m121.comb_record_ok(x)
            if not ok:
                raise RuntimeError(f"comb-record integrity failure in {x['prefix']}")
            x['comb'] = r
        elif has_fork:
            raise RuntimeError(f"B89 episode with a fork record in {x['prefix']}")
    return eps


def _load(d, cp, g, task, cs, seeds):
    """M112's loader (all its integrity checks) on one row of one directory, under the playing task's id and names."""
    with m115.rebound(TASK_ID=task, GROUPS=(g,), ALL_CANDS=list(cs), STAGES={g: (*STAGES[g][:3], list(seeds))},
                      DEV_SEEDS=list(seeds), who_of=lambda c: e9._PRISTINE['B89']):
        eps = m112.load(d, cp)
    return None if eps is None else eps[g]


def b89_shas():
    return {p: committed_model_sha(cand(p, REF)) for p in PARENTS}


def load_own(out_dir, cp, g, who):
    eps = _load(out_dir, cp, g, TASK_ID, [cand(p, who) for p in PARENTS], STAGES[g][3])
    return None if eps is None else _tag(eps, who, COMB if who == ARM else B89, LATEH_SHA if who == ARM else b89_shas())


_MANIFEST_OK = set()


def load_ref(g, results=RESULTS):
    """The committed REF episodes of one row, each from the one runner directory that delivered it (manifest checked)."""
    job, task, cp, pre, stack = REF_SRC[g]
    out, dirs = [], sorted(x for x in (pathlib.Path(results) / job).iterdir() if x.is_dir())
    for p in PARENTS:
        c, got = f'{pre}{p}', {}
        for d in dirs:
            for x in STAGES[g][3]:
                if (d / cp / g / c / BOMB / f'{x}.json').exists():
                    if x in got:
                        raise RuntimeError(f'{task} {g} {c} {x} delivered twice')
                    got[x] = d
        if sorted(got) != sorted(STAGES[g][3]):
            raise RuntimeError(f'{task} REF episodes missing: {g} {c}')
        for d in sorted(set(got.values())):
            if d not in _MANIFEST_OK:
                bad = m115.check_manifest(d)
                if bad:
                    raise RuntimeError(f'{task} manifest mismatch in {d}: {bad[:3]}')
                _MANIFEST_OK.add(d)
            out += _load(d, cp, g, task, [c], [x for x in STAGES[g][3] if got[x] == d])
    return _tag(out, REF, stack, LATE_SHA if stack == COMB else b89_shas())


# ------------------------------------------------------------------ report / compute
def outcomes(eps, g):
    m112.apply(g, 'cp1')
    out = {(lineage_of(x['cand']), int(x['ep']['seed'])):
           (bool(x['ep']['report'].get('cleared') and m112.genuine(x, g)[0]), int(x['ep']['value20'])) for x in eps}
    if len(out) != len(eps):
        raise RuntimeError(f'duplicate episodes on {g}')
    return out


def report(eps, g):
    """M112's arm report + M136's mechanism report + per-lineage deaths, late losses and furthest boss phase."""
    m112.apply(g, 'cp1')
    r = m112.arm_report(eps, g)
    r['clear_rate_wilson95'] = fec.wilson(r['genuine_clears'], len(eps))
    r['per_lineage_deaths'] = {str(p): sum(int(x['ep']['report']['deaths']) for x in eps if lineage_of(x['cand']) == p)
                               for p in PARENTS}
    r['mechanism'] = m136.mech_group(eps)
    r['late_losses'] = loss_rates([(int(x['ep']['decisions']), [int(q['step']) for q in x['bomb']['life_losses']])
                                   for x in eps])
    hist = {}
    for x in eps:
        k = str(int(x['obs'].get('boss_max_phase_index', -1)))
        hist[k] = hist.get(k, 0) + 1
    r['furthest_boss_phase_histogram'] = dict(sorted(hist.items(), key=lambda t: int(t[0])))
    return r


def _ep_dir(out_dir, g):
    return 'cp1' if g in CP1_ROWS else 'cp2'


def _replay(out_dir, g, low):
    f = pathlib.Path(out_dir) / f'replay_{ARM}_{g}' / 'replay.json'
    j = json.loads(f.read_text()) if f.exists() else None
    ok = bool(j and j.get('pass') and j.get('digest_equal') and low is not None
              and [int(j['seed']), lineage_of(j['cand'])] == low and who_of_arm(j['cand']) == ARM)
    return {'lowest_clear': low, 'replayed': j is not None, 'steps': None if j is None else j['steps'],
            'ok': ok if low is not None else True}


def compute(out_dir, cp):
    out_dir = pathlib.Path(out_dir)
    rows = CP1_ROWS if cp == 'cp1' else GROUPS
    rep, v, c, pr, boot, gen, stage_ok = {}, {}, {}, {}, {}, True, True
    for g in rows:
        arm = load_own(out_dir, _ep_dir(out_dir, g), g, ARM)
        ref = None if g == PROBE else load_own(out_dir, 'cp2', g, REF) if g == 's2h' else load_ref(g)
        if arm is None or (ref is None and g != PROBE):
            return {'verdict': 'INCOMPLETE'}
        by = {ARM: arm} if ref is None else {REF: ref, ARM: arm}
        rep[g] = {w: report(x, g) for w, x in by.items()}
        o = {w: outcomes(x, g) for w, x in by.items()}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in by}
        v[g] = {w: [o[w][k][1] for k in sorted(o[w])] for w in by}
        gen = gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in by)
        stage_ok = stage_ok and all(rep[g][w]['all_episodes_stage_ok'] for w in by)
        if ref is not None:
            pr[g] = paired(o[ARM], o[REF])
            boot[g] = {x: sum(int(o[ARM][(p, x)][0]) - int(o[REF][(p, x)][0]) for p in PARENTS) for x in STAGES[g][3]}
    out = {'report': rep, 'genuine_clears': c, 'seed_paired': pr, 'all_reported_clears_genuine': gen,
           'all_episodes_stage_ok': stage_ok, 'D_seed_cluster_bootstrap95_report_only': cluster_bootstrap(boot)}
    if cp == 'cp1':
        out['rule'] = cp1_rule(v, c, gen and stage_ok)
    else:
        rr = {g: _replay(out_dir, g, rep[g][ARM]['lowest_clear']) for g in GROUPS}
        out['replays'] = rr
        out['rule'] = cp2_rule(v, c, c[PROBE][ARM], gen and stage_ok, all(x['ok'] for x in rr.values()))
    out['verdict'] = out['rule']['verdict']
    b = out_dir / cp / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def cmd_collect(a):
    """Copy the committed runner outputs (manifests checked) into OUT_DIR/<cp>; CP2: replay the lowest-seed genuine ARM clear
    of every row with a clear in a fresh process; write <cp>.json."""
    m93 = m112.apply(GROUPS[0], 'cp1')
    od, rdec = pathlib.Path(a.out_dir), 0
    _, runners = fec.collect_outputs(pathlib.Path(a.results_dir) / JOBS[a.cp], a.cp, od / a.cp)
    if a.cp == 'cp2':
        r0 = compute(od, 'cp2')
        if 'replays' not in r0:
            sys.exit('CP2 episodes incomplete')
        for g, r in r0['replays'].items():
            rd = od / f'replay_{ARM}_{g}'
            if r['lowest_clear'] is None or (rd / 'replay.json').exists():
                continue
            rd.mkdir(parents=True, exist_ok=True)
            pre = od / _ep_dir(od, g) / g / cand(r['lowest_clear'][1], ARM) / BOMB / str(r['lowest_clear'][0])
            rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix',
                                   str(pre), '--out-prefix', str(rd / 'replay')], str(rd / 'replay.log'))
            if rc != 0:
                sys.exit(f'replay child rc {rc}')
            (rd / 'replay.log').unlink(missing_ok=True)
        rdec = sum(json.loads(f.read_text())['steps'] for f in od.glob('replay_*/replay.json'))
    res = compute(od, a.cp)
    res.update(runners=runners, replay_decisions=rdec)
    (od / f'{a.cp}.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'genuine_clears', 'seed_paired', 'decisions', 'replays',
                                              'replay_decisions', 'D_seed_cluster_bootstrap95_report_only')},
                     default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def ref_recount():
    out = {}
    for g in REF_SRC:
        eps = load_ref(g)
        m112.apply(g, 'cp1')
        r = m112.arm_report(eps, g)
        out[g] = {'episodes': len(eps), 'genuine_clears': r['genuine_clears'], 'reported_clears': r['reported_clears'],
                  'per_lineage': r['per_lineage_genuine_clears'], 'mean_value': r['mean_value']}
    return out


def cmd_step0(a):
    m93 = m112.apply(GROUPS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': {f: fec.sha256(HERE / f) for f in [*PINS, *e9.PIN_PREFIX, *e9.FULL_PINS]},
           'driver': {pathlib.Path(__file__).name: fec.sha256(__file__)},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'library_sha256': fec.sha256(a.library),
           'models': {c: {'sha256': fec.sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in ALL_CANDS},
           'identity_manifests_ok': {k: not m115.check_manifest(d) for k, d in ID_DIRS.items()},
           'ref_recount': ref_recount(), 'seed_scan': seed_scan(), 'ref_seed_owners': ref_seed_owners()}
    res['static'] = {
        'models': all(x['committed'] is not None and x['sha256'] == x['committed'] for x in res['models'].values()),
        'identity_manifests': all(res['identity_manifests_ok'].values()),
        'ref_recount': {g: r['genuine_clears'] for g, r in res['ref_recount'].items()} == REF_CLEARS
        and all(r['episodes'] == 96 and r['reported_clears'] == r['genuine_clears'] for r in res['ref_recount'].values()),
        'seed_block_free': res['seed_scan']['free'], 'ref_seed_owners': all(x['ok'] for x in res['ref_seed_owners'].values())}

    def save():
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    save()
    print(json.dumps({k: res[k] for k in ('static', 'ref_recount', 'ref_seed_owners', 'seed_scan')}, default=str), flush=True)
    if not all(res['static'].values()):
        sys.exit(f"M144 static checks failed: {res['static']}")
    ck, jobs = fec.Checks(m93, out / 'budget.json', CHECKS_LIMIT), []
    ident = {k: out / 'identity' / k / v[0] / BOMB / str(S0) for k, v in IDENTITIES.items()}
    pipe = {g: out / 'pipeline' / g / cand(P0, ARM) / BOMB / str(x) for g, x in PIPE.items()}

    def add(key, g, c, seed, pre, **kw):
        if not pathlib.Path(f'{pre}.json').exists():
            m112.apply(g, 'cp1')
            cm = m93.episode_cmd(a, c, STAGES[g][0], STAGES[g][1], seed, BOMB, pre, **kw)
            jobs.append(lambda: ck.run(key, cm, pre, epw(g)))
    for k, (c, st, d, x, _) in IDENTITIES.items():
        add(f'identity_{k}', e9.group_of_sd(st, d), c, x, ident[k], identity=True)
    for g, x in PIPE.items():
        add(f'pipeline_{g}', g, cand(P0, ARM), x, pipe[g], check=True)
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'checks episodes failed: {errs}')
    rp = {g: out / 'replay' / g / 'replay' for g in PIPE}
    errs = m93.pool_run([lambda g=g: ck.run(f'replay_{g}', ME + [
        'replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pipe[g]), '--out-prefix',
        str(rp[g])], rp[g], epw(g)) for g in PIPE if not pathlib.Path(f'{rp[g]}.json').exists()], a.nproc)
    if errs:
        sys.exit(f'checks replays failed: {errs}')
    res['identity'], res['pipeline'], res['replay'] = {}, {}, {}
    for k, v in IDENTITIES.items():
        eq = (m136.k2_identity_compare if who_of_arm(v[0]) == ARM else m136.k1_identity_compare)(ident[k], v[4])
        e = json.loads(pathlib.Path(f'{ident[k]}.json').read_text())
        res['identity'][k] = {'ref': str(v[4].relative_to(HERE)), 'equal': eq, 'pass': all(eq.values()),
                              'decisions': e['decisions'], 'cleared': bool(e['report'].get('cleared'))}
    for g, x in PIPE.items():
        ep = _tag(_load(out, 'pipeline', g, TASK_ID, [cand(P0, ARM)], [x]), ARM, COMB, LATEH_SHA)[0]
        m112.apply(g, 'cp1')
        e = ep['ep']
        res['pipeline'][g] = {'seed': x, 'decisions': e['decisions'], 'deaths': e['report']['deaths'],
                              'cleared': bool(e['report'].get('cleared')), 'cap': e['cap'],
                              'difficulty_ok': e['difficulty_values'] == [STAGES[g][1]],
                              'stage_ok': m104.stage_ok(m104._stage_rec(ep['prefix']), ep['obs'], STAGES[g][0]),
                              'bombs_by_source': m112.bomb_sources(ep['bomb'], ep['learned']),
                              'genuine': m112.genuine(ep, g) if e['report'].get('cleared') else None}
        r = json.loads(pathlib.Path(f'{rp[g]}.json').read_text())
        res['replay'][g] = {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths', 'won', 'bombs_used')}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    res['pass'] = bool(all(x['pass'] for x in res['identity'].values())
                       and all(x['difficulty_ok'] and x['stage_ok'] for x in res['pipeline'].values())
                       and all(x['genuine'] is None or x['genuine'][0] for x in res['pipeline'].values())
                       and all(x['pass'] and x['digest_equal'] for x in res['replay'].values()))
    save()
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'identity', 'pipeline', 'replay')}, default=str, indent=1))
    return 0 if res['pass'] else 1


def used_before(out_dir, cp):
    o = pathlib.Path(out_dir)
    n = sum(json.loads((o / 'checks' / 'budget.json').read_text())['charged'].values())
    ch = json.loads((o / 'cp1' / 'budget.json').read_text())['charged'] if cp == 'cp2' else {}
    return n + sum(ch.values()), (Fraction(sum(ch.values()), len(ch)) if ch else None)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name in ('m144-cp1', 'm144-cp2'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--shard', type=int, required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, required=True)
    for name in ('step0', 'collect'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--nproc', type=int, default=2)
        if name == 'collect':
            s.add_argument('--cp', required=True, choices=['cp1', 'cp2'])
            s.add_argument('--results-dir', default=str(RESULTS))
    for name in ('recompute', 'shard-stops'):
        s = sub.add_parser(name)
        s.add_argument('--cp', required=True, choices=['cp1', 'cp2'])
        s.add_argument('--out-dir', default=str(OUT_DIR))
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return m112.cmd_replay(a)
    if a.mode in ('m144-cp1', 'm144-cp2'):
        return cmd_runner(a, a.mode.split('-')[1])
    if a.mode == 'shard-stops':
        r = shard_stops(a.cp, *used_before(a.out_dir, a.cp))
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    if a.mode == 'recompute':
        r, prev = compute(a.out_dir, a.cp), json.loads((pathlib.Path(a.out_dir) / f'{a.cp}.json').read_text())
        same = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), default=str, sort_keys=True)
                   for k in ('rule', 'genuine_clears', 'seed_paired'))
        print(json.dumps({'verdict': r.get('verdict'), f'{a.cp}_reproduced': same}))
        return 0 if same else 1
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    return {'step0': cmd_step0, 'collect': cmd_collect}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
