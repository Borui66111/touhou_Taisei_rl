#!/usr/bin/env python3
"""M139 (LONG, lane A): Hard exposure for the late-stage base -- EVALUATION driver (training: m139_hard_exposure.py).

Brief claude/taisei-rsi-worker-brief-20261215.md lane A 2 (supervisor Cycle 99). H139: continuing LATE-107 for 18 phases with
Stage 3 Hard and Stage 4 Hard phases raises the frontier stack (M121 ARM) on S3H + S4H.

THIN WRAPPER, no pinned file edited, no episode / replay / learned-request / fork code copied (M132 / M136 / M137 pattern):
both arms run M121's ARM child exactly (pinned M112 harness + M104 stage observer + M112 learned-request layer +
m121.install_comb); ONLY the model differs:
  * REF = LATE-107 (m115's gate: pinned LATE sha AND M111 runner manifest) = the M121 ARM stack, frozen.
  * ARM = LATEH-125 (m139_hard_exposure.lateh_committed_sha: training state == runner manifest) in the same stack.
M112's module namespace is snapshot-restored before M139's binding (M113 / M121 / M136 rebind it at import).
Genuine clear = M112's genuine (pinned m98.genuine at 20k / M105 genuine30 at 30k) AND M104's stage check.
Value = cap if cleared else alive frames.

STEP 0 (eval part, fail closed; before the preregistration): pins; REF model gates; committed manifests; seed scan
  159000-159999; REF dev recount == 12 / 7 / 22 / 2 (S3H M137, S4H M136, S5E / S6E M121 CP2); REF identity: the committed
  M137 CP2 S3H and M136 CP2 S4H episodes 48600 / 42152 re-played equal on every field incl. the comb record; REF pipelines
  S3H 159998 / S4H 159999 (stage + difficulty at every step, learned trace check, comb sync checks) and their open-loop
  replays digest-equal.
CRITERIA (brief, verbatim in substance):
  CP1 (val, both arms, after index 125). Pooled = the S3H + S4H val episodes (72 per arm); ratio = mean ARM / mean REF.
    PASS unambiguous (self-continue): ratio >= 1.10 AND genuine S3H + S4H clears >= REF + 3. PASS borderline (END, wake):
    ratio >= 1.05 AND clears >= REF. FALSIFIED (final): ratio < 1.00. Anything else: miss (END, wake). Any integrity
    failure (chain incomplete, row / stage / difficulty check, a non-genuine clear): END, wake.
  CP2 (dev, ARM only, vs committed REF dev): SUPPORTED iff S3H + S4H genuine clears >= 27/96 (REF 19) AND pooled value
    ratio >= 1.05 AND all reported clears genuine AND the lowest-seed clear of each row with a clear replays digest-equal.
    FALSIFIED iff clears <= 19 OR ratio < 1.00. Else INDETERMINATE.
    Secondary (each run only if its val row ratio >= 1.05; separate claims): S5E SUPPORTED iff >= 26/48 (REF 22) AND ratio
    >= 1.02; S6E iff >= 3/48 (REF 2) AND ratio >= 1.02 (a reported clear must be genuine to count).
Modes: episode / replay (children), m139-eval-checks / m139-cp1 / m139-cp2 (runner entries), collect-step0, cp2-launch,
  collect, recompute, seed-scan.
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
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
FULL_PINS = {'m112_b89_combo.py': '4f580ac7a5ccdc1da50b246ae9357ec3b7bbaa364559a56e326c7ad76e0505a9',
             'm115_late_combo.py': '6ac5d535944b2bdec41a9f130e66684beb6c16e58b4d39251d526ac2fd3cd20f',
             'm121_combined_fork.py': '4c46d14c87d8407984aa821f900fffe9858f284f86affa6a48c60a9801f3b695',
             'm136_new_rows.py': '7da7ab5961d4fcfe783ce8882a826aefb450896199d46c917afd21eacad9fef0',
             'tti_fork_comb.py': '6711c4e340bf6a3aa1b9b9cd05df2ff610b42ea9df8c155282c3cf8c6f737896',
             'tti_fork2.py': '3e2597d1986a0f2e95c25d615ed34ac25948229321bcb77672843ede0ff420f9',
             'tti_fork_tele.py': '93599bb2b29c3b9fe9daff5bdf6c8818a82cfad19b72fe202a6ae5420c6faa6b'}
PIN_PREFIX = {'tti_shield_ext.py': '4690b012', 'oracle_lookahead.py': '558d2791', 'tti_shield_bomb.py': 'c3c14a5b',
              'm98_shield_bomb.py': 'f40ef906', 'm137_frontier_b89_rows.py': '0312b215'}


def _sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def check_pins():
    bad = [f for f, pre in PIN_PREFIX.items() if not _sha256(HERE / f).startswith(pre)]
    bad += [f for f, h in FULL_PINS.items() if _sha256(HERE / f) != h]
    if bad:
        raise SystemExit(f'M139 pins differ: {bad}')


check_pins()
import m112_b89_combo as m112  # noqa: E402  (pinned)

_PRISTINE = dict(vars(m112))               # M112's own module namespace, before any other driver rebinds it
import m121_combined_fork as m121  # noqa: E402  (pinned; binds M112 for M121 at import -- undone by _restore)
import m136_new_rows as m136  # noqa: E402  (pinned; report / comparison helpers only; its binding is undone by _restore)
import m139_hard_exposure as tr  # noqa: E402  (training driver: LATEH model gate, train integrity)

m98, m104, m115 = m112.m98, m112.m104, m121.m115
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M139', 'M139 preregistration', 'M139 CP1', 'M139 Amendment A'
OUT_DIR = tr.OUT_DIR
RESULTS = _PRISTINE['RESULTS']
PARENTS = list(_PRISTINE['PARENTS'])
REF, ARM = 'ref', 'arm'
WHO = (REF, ARM)
BOMB = _PRISTINE['BOMB']
EASY, HARD = 1, 3
CAP20, CAP30 = _PRISTINE['CAP20'], _PRISTINE['CAP30']
EPW = dict(_PRISTINE['EP_WORST'])                           # {20k: 20,015, 30k: 30,015}
STAGES = {'s3h': (3, HARD, CAP20, list(range(159600, 159612))),
          's4h': (4, HARD, CAP20, list(range(159650, 159662))),
          's5e': (5, EASY, CAP30, list(range(159700, 159708))),
          's6e': (6, EASY, CAP30, list(range(159750, 159758)))}
GROUPS = ('s3h', 's4h', 's5e', 's6e')
PRIMARY, SECONDARY = ('s3h', 's4h'), ('s5e', 's6e')
DEV_SEEDS = list(range(42152, 42168))
PIPE = {'s3h': 159998, 's4h': 159999}
PIPELINE_SEEDS = sorted(PIPE.values())
SCAN_BLOCK = (159000, 159999)
LANE_A = (150000, 159999)
SEALED = set(range(43000, 43100))
USED = [(104000, 109999), (120000, 158999), (160000, 168999), (42152, 42167), (43000, 43099)]
TEXT_NOT_SEED = {}                                          # {(event_id, value): dotted metrics key}; none needed
# committed REF dev (the M121 ARM stack with LATE-107): row -> (results job, task id, cand prefix, groups of that job dir)
REF_DEV = {'s3h': ('m137-cp2-20261214', 'M137', 'm137_comb_of_'), 's4h': ('m136-cp2-20261214', 'M136', 'm136_comb_of_'),
           's5e': ('m121-cp2-20261213', 'M121', 'm121_comb_of_'), 's6e': ('m121-cp2-20261213', 'M121', 'm121_comb_of_')}
REF_DEV_CLEARS = {'s3h': 12, 's4h': 7, 's5e': 22, 's6e': 2}
ID_LINEAGE, ID_SEED = 48600, 42152


def epw(g):
    return EPW[STAGES[g][2]]


def cand(p, who):
    return {REF: f'm139_late107stack_of_{p}', ARM: f'm139_lateh125stack_of_{p}'}[who]


def ref_dev_dir(g, p):
    return RESULTS / REF_DEV[g][0] / f'cp2-{p}'


def ref_dev_prefix(g, p, seed):
    return ref_dev_dir(g, p) / 'cp2' / g / f'{REF_DEV[g][2]}{p}' / BOMB / str(seed)


IDENTITIES = {g: (cand(ID_LINEAGE, REF), STAGES[g][0], STAGES[g][1], ID_SEED, ref_dev_prefix(g, ID_LINEAGE, ID_SEED))
              for g in PRIMARY}
CHECKS_LIMIT = 280_000                                                        # worst 6 x 20,015 = 120,090
CP1_JOB_WORST = sum(len(STAGES[g][3]) * epw(g) for g in GROUPS)               # 960,600 (one arm, one lineage, 40 eps)
CP1_JOB_STOP = 961_000
CP2_JOB_LINE = len(DEV_SEEDS) * sum(epw(g) for g in GROUPS)                   # 1,600,960 (all rows open)
BUDGET, TOTAL_HARD_STOP = 13_000_000, 16_000_000
JOBS = {'checks': tr.JOBS['checks'], 'cp1': ('m139-cp1ref-20261215', 'm139-cp1arm-20261215'), 'cp2': 'm139-cp2-20261215'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-15)
UN_RATIO, UN_CLEAR_GAIN = Fraction(110, 100), 3
PASS_RATIO, FALSIFY_RATIO = Fraction(105, 100), Fraction(1)
SECONDARY_OPEN = Fraction(105, 100)
CP2_CLEARS, CP2_RATIO, CP2_FALSIFY_CLEARS = 27, Fraction(105, 100), 19
SEC_CLEARS, SEC_RATIO = {'s5e': 26, 's6e': 3}, Fraction(102, 100)

ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of_arm(c):
    c = str(c)
    for w, pre in ((REF, 'm139_late107stack_of_'), (ARM, 'm139_lateh125stack_of_')):
        if c.startswith(pre):
            return w
    raise ValueError(f'not an M139 candidate: {c}')


def lineage_of(c):
    return int(str(c).rsplit('_', 1)[1])


def model_path(c):
    p = lineage_of(c)
    return m115.model_path(f'm111_late_of_{p}') if who_of_arm(c) == REF else tr.lateh_path(p)


def committed_model_sha(c):
    p = lineage_of(c)
    return m115.committed_model_sha(f'm111_late_of_{p}') if who_of_arm(c) == REF else tr.lateh_committed_sha(p)


def _m112_who(c):
    """M112's view: both arms are learned-Bomb arms (learned layer installed, learned record required)."""
    who_of_arm(c)
    return _PRISTINE['B89']


# ------------------------------------------------------------------ ledger gates (tested)
def _cites(e, eid):
    return eid in list(e.get('parent_ids') or []) + list((e.get('metrics') or {}).get('cites') or [])


def cp2_rows(events):
    """Dev rows opened by the first M139 CP1 measurement event: if its status is 'succeeded' with metrics.cp1_unambiguous
    true (the preregistered self-continue), or if an experiment_plan 'M139 Amendment A' citing it follows (supervisor).
    Always contains both primary rows; else []."""
    for i, e in enumerate(events):
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) \
                and m.get('task') == TASK_ID and m.get('checkpoint') == 'CP1':
            ok = (e.get('status') == 'succeeded' and m.get('cp1_unambiguous') is True) or any(
                x.get('kind') == 'experiment_plan' and str(x.get('intervention', '')).startswith(AMEND_A_MARK)
                and _cites(x, e['event_id']) for x in events[i + 1:])
            rows = [g for g in GROUPS if g in (m.get('cp2_rows') or [])]
            return rows if ok and set(PRIMARY) <= set(rows) else []
    return []


def group_of_sd(stage, diff):
    for g, (st, d, _, _) in STAGES.items():
        if (int(stage), int(diff)) == (st, d):
            return g
    return None


def seed_allowed(a, events=None):
    seed, group = int(a.seed), group_of_sd(a.stage, a.difficulty)
    if seed in SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or group is None:
        return False
    w = who_of_arm(a.cand)
    if a.identity:
        return any((a.cand, int(a.stage), int(a.difficulty), seed) == v[:4] for v in IDENTITIES.values()) \
            and not a.dev and not a.check
    if a.check:
        return seed == PIPE.get(group) and not a.dev and w == REF and lineage_of(a.cand) == ID_LINEAGE
    evs = m112._events() if events is None else events
    if m112.prereg_id(evs) is None:
        return False
    if a.dev:
        return w == ARM and seed in DEV_SEEDS and group in cp2_rows(evs)
    return seed in STAGES[group][3]


# ------------------------------------------------------------------ binding
def _restore():
    """M112's module namespace exactly as it was right after its own import (undoes M121's / M136's bindings)."""
    cur = vars(m112)
    for k in [k for k in cur if k not in _PRISTINE]:
        delattr(m112, k)
    for k, v in _PRISTINE.items():
        if cur.get(k) is not v:
            setattr(m112, k, v)


def bind():
    _restore()
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK,
                     OUT_DIR=OUT_DIR, STAGES=STAGES, GROUPS=GROUPS, DEV_SEEDS=DEV_SEEDS,
                     PIPELINE_SEEDS=PIPELINE_SEEDS, SCAN_BLOCK=SCAN_BLOCK, LANE_B=LANE_A, USED=USED,
                     IDENTITIES=IDENTITIES, JOBS=JOBS, ME=list(ME), STEP0_LIMIT=CHECKS_LIMIT,
                     CP1_JOB_WORST=CP1_JOB_WORST, CP1_JOB_STOP=CP1_JOB_STOP, CP2_JOB_WORST=CP2_JOB_LINE,
                     CP2_JOB_STOP_A=CP2_JOB_LINE, REPLAY_RESERVE=sum(epw(g) for g in GROUPS), BUDGET=BUDGET,
                     TOTAL_HARD_STOP=TOTAL_HARD_STOP, WHO=WHO, ALL_CANDS=list(ALL_CANDS), cand=cand, who_of=_m112_who,
                     lineage_of=lineage_of, model_path=model_path, committed_model_sha=committed_model_sha,
                     seed_allowed=seed_allowed, seed_scan=seed_scan).items():
        setattr(m112, k, v)
    return m112


# ------------------------------------------------------------------ pure rules (tested)
def ratio(arm_vals, ref_vals):
    if len(arm_vals) != len(ref_vals):
        raise ValueError('unpaired arms')
    return Fraction(sum(arm_vals), sum(ref_vals))


def cp1_rule(v, clears, all_clears_genuine, train_ok):
    """v = {row: {REF: [values], ARM: [values]}}, clears = {row: {REF: n, ARM: n}} genuine val clears."""
    r = ratio([x for g in PRIMARY for x in v[g][ARM]], [x for g in PRIMARY for x in v[g][REF]])
    a, b = (sum(int(clears[g][w]) for g in PRIMARY) for w in (ARM, REF))
    rr = {g: ratio(v[g][ARM], v[g][REF]) for g in GROUPS}
    integrity = bool(all_clears_genuine and train_ok)
    if r >= UN_RATIO and a >= b + UN_CLEAR_GAIN:
        outcome = 'PASS_UNAMBIGUOUS'
    elif r >= PASS_RATIO and a >= b:
        outcome = 'PASS_BORDERLINE'
    elif r < FALSIFY_RATIO:
        outcome = 'FALSIFIED'
    else:
        outcome = 'MISS'
    un = bool(outcome == 'PASS_UNAMBIGUOUS' and integrity)
    sec = [g for g in SECONDARY if rr[g] >= SECONDARY_OPEN]
    return {'pooled_ratio': r, 'arm_clears': a, 'ref_clears': b, 'row_ratios': rr, 'outcome': outcome,
            'integrity_ok': integrity, 'verdict': outcome if integrity else 'INTEGRITY_STOP', 'self_continue': un,
            'secondary_rows_open': sec, 'cp2_rows': list(PRIMARY) + sec,
            'thresholds': {'unambiguous': [UN_RATIO, f'REF + {UN_CLEAR_GAIN}'], 'borderline': [PASS_RATIO, 'REF'],
                           'falsified_below': FALSIFY_RATIO, 'secondary_open': SECONDARY_OPEN}}


def cp2_rule(v, clears, primary_genuine, replays_ok):
    """Primary claim (S3H + S4H, 96 dev episodes per arm)."""
    r = ratio([x for g in PRIMARY for x in v[g][ARM]], [x for g in PRIMARY for x in v[g][REF]])
    a, b = (sum(int(clears[g][w]) for g in PRIMARY) for w in (ARM, REF))
    cond = {'clears': a >= CP2_CLEARS, 'value_ratio': r >= CP2_RATIO, 'all_clears_genuine': bool(primary_genuine),
            'lowest_clear_replays': bool(replays_ok)}
    if a <= CP2_FALSIFY_CLEARS or r < FALSIFY_RATIO:
        verdict = 'FALSIFIED'
    elif all(cond.values()):
        verdict = 'SUPPORTED'
    else:
        verdict = 'INDETERMINATE'
    return {'pooled_ratio': r, 'arm_clears': a, 'ref_clears': b, 'conditions': cond, 'verdict': verdict}


def secondary_rule(g, arm_vals, ref_vals, arm_clears, genuine, replay_ok):
    r = ratio(arm_vals, ref_vals)
    cond = {'clears': int(arm_clears) >= SEC_CLEARS[g], 'value_ratio': r >= SEC_RATIO, 'all_clears_genuine': bool(genuine),
            'lowest_clear_replay': bool(replay_ok)}
    return {'ratio': r, 'arm_clears': int(arm_clears), 'conditions': cond,
            'verdict': 'SUPPORTED' if all(cond.values()) else 'NOT_SUPPORTED'}


def cp2_launch(used_so_far, rows):
    """-> (ok, per-job stop): stop = the job's worst case; ok iff used + 3 x stop + one replay per row <= 16M."""
    stop = len(DEV_SEEDS) * sum(epw(g) for g in rows)
    return bool(rows) and int(used_so_far) + 3 * stop + sum(epw(g) for g in rows) <= TOTAL_HARD_STOP, stop


# ------------------------------------------------------------------ seed scan (M132 / M136 rule, lane A block)
def seed_scan(block=SCAN_BLOCK):
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m139_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m139-')
    evs = [e for e in m112._events() if not str(e.get('intervention', '')).startswith(TASK_ID)]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    lo, hi = block
    pat = r'(?<![\d.])\d{6}(?![\d.])'
    txt, resv, excused = [], [], []
    for e in evs:
        body = {k: v for k, v in e.items() if k != 'next_action'}
        for x in re.findall(pat, json.dumps(body)):
            if lo <= int(x) <= hi:
                key = TEXT_NOT_SEED.get((e['event_id'], int(x)))
                if key is not None and m136._dotted(e.get('metrics') or {}, key) == int(x) \
                        and json.dumps(body).count(x) == 1:
                    excused.append([e['event_id'], int(x), f'metrics.{key}'])
                else:
                    txt.append((e['event_id'], int(x)))
        resv += [(e['event_id'], int(x)) for x in re.findall(pat, str(e.get('next_action', ''))) if lo <= int(x) <= hi]
    hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
    lh = [[i, v] for i, v in led if lo <= v <= hi]
    uo = [u for u in USED if u[0] <= hi and lo <= u[1]]
    return {'block': [lo, hi], 'n_block_value_hits': len(hits), 'block_value_hits': hits[:10],
            'ledger_seed_key_hits': lh, 'ledger_text_hits': txt[:10], 'ledger_text_not_seed': excused,
            'reservation_mentions_next_action': resv,
            'used_overlaps': uo, 'files_scanned': files + rf, 'seed_integers_scanned': len(vals) + len(rv),
            'in_lane_a': LANE_A[0] <= lo and hi <= LANE_A[1],
            'free': not hits and not lh and not txt and not uo and LANE_A[0] <= lo and hi <= LANE_A[1]}


bind()   # every process (runner, children) rebinds M112 for M139 before use (after the other drivers' import binds)


# ------------------------------------------------------------------ children
def cmd_episode(argv):
    """M121's ARM child sequence for both arms (apply, seed gate, M104 stage observer, learned layer, comb fork, m98
    child); only the model differs."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M139: no forced Bomb steps')
    who_of_arm(a.cand)
    bind()
    g = group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M139: S3H / S4H / S5E / S6E only')
    m112.apply(g, 'cp2' if a.dev else 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M139 episode: seed / model / gate refused')
    m104.install_stage_obs(a.stage)
    m112.install_learned(a.out_prefix)
    m121.install_comb(a.out_prefix, True)
    return m98.cmd_episode(argv)


# ------------------------------------------------------------------ runner: CP1 / CP2
def run_specs(cp, p, who=None, rows=None):
    """Seed-major queue [(group, cand, stage, diff, seed, dev, worst)]: CP1 = one arm, every row's val seeds; CP2 = dev, ARM,
    open rows."""
    out = []
    if cp == 'cp1':
        for i in range(max(len(STAGES[g][3]) for g in GROUPS)):
            for g in GROUPS:
                st, d, _, seeds = STAGES[g]
                if i < len(seeds):
                    out.append((g, cand(p, who), st, d, seeds[i], False, epw(g)))
        return out
    for x in DEV_SEEDS:
        for g in GROUPS:
            if g in (rows or []):
                st, d, _, _ = STAGES[g]
                out.append((g, cand(p, ARM), st, d, x, True, epw(g)))
    return out


def cmd_runner(a, cp):
    m93 = m112.apply(GROUPS[0], cp)
    evs = m112._events()
    if m112.prereg_id(evs) is None:
        sys.exit('M139 needs its preregistration in the ledger')
    if not tr.checks_passed():
        sys.exit('M139 needs passing step-0 checks')
    rows = cp2_rows(evs)
    if cp == 'cp2' and not rows:
        sys.exit('M139 CP2 needs an unambiguous M139 CP1 event with cp2_rows (or Amendment A)')
    p, who = int(a.parent), (a.who if cp == 'cp1' else ARM)
    if p not in PARENTS or who not in WHO:
        sys.exit('unknown lineage / arm')
    if committed_model_sha(cand(p, who)) is None:
        sys.exit('model not committed')
    line = CP1_JOB_STOP if cp == 'cp1' else len(DEV_SEEDS) * sum(epw(g) for g in rows)
    if int(a.hard_stop) > line:
        sys.exit('per-job hard stop above the line')
    out = pathlib.Path(a.out_dir) / cp
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / f'budget_{who}_{p}.json', int(a.hard_stop))
    cut = []

    def job(g, c, st, d, x, dev, worst):
        key = f'{g}_{c}_{x}'
        prefix = out / g / c / BOMB / str(x)
        if pathlib.Path(f'{prefix}.json').exists():
            return
        if not bud.reserve(key, worst):
            cut.append(key)
            raise RuntimeError(f'hard stop at {key}')
        prefix.parent.mkdir(parents=True, exist_ok=True)
        rc, wall = m93._run(m93.episode_cmd(a, c, st, d, x, BOMB, prefix, dev=dev), f'{prefix}.log')
        used = json.loads(pathlib.Path(f'{prefix}.json').read_text())['decisions'] if rc == 0 else worst
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{prefix}.log').unlink(missing_ok=True)
    errs = m93.pool_run([lambda s=s: job(*s) for s in run_specs(cp, p, who, rows)], a.nproc)
    (pathlib.Path(a.out_dir) / f'{cp}_summary.json').write_text(json.dumps(
        {'parent': p, 'who': who, 'errors': errs, 'cut': cut, 'cpu': m93.m85_cpu(), 'hard_stop': int(a.hard_stop),
         'cp2_rows': rows}, default=str) + '\n')
    return 1 if errs else 0


# ------------------------------------------------------------------ REF dev (committed M137 / M136 / M121 CP2)
def load_ref_dev(rows=GROUPS):
    """The committed LATE-107 M121-ARM-stack dev episodes of each row: runner manifests checked, then M112's load (all
    integrity checks) under that task's id and candidate name, then the comb-record check."""
    res = {}
    for g in rows:
        _, task, pre = REF_DEV[g]
        eps = []
        for p in PARENTS:
            d = ref_dev_dir(g, p)
            bad = m115.check_manifest(d)
            if bad:
                raise RuntimeError(f'{task} CP2 manifest mismatch in {d}: {bad[:3]}')
            with m115.rebound(TASK_ID=task, ALL_CANDS=[f'{pre}{p}'], GROUPS=(g,), who_of=lambda c: _PRISTINE['B89']):
                x = m112.load(d, 'cp2')
            if x is None:
                return None
            eps += x[g]
        for x in eps:
            ok, r = m121.comb_record_ok(x)
            sha = x['ep']['model_sha256']
            if not ok or sha != tr.LATE_SHA[lineage_of(x['cand'])]:
                raise RuntimeError(f"REF dev comb record / model mismatch in {x['prefix']}")
            x['comb'], x['who'] = r, REF
        res[g] = eps
    return res


def ref_dev_recount():
    ref, out = load_ref_dev(), {}
    for g in GROUPS:
        m112.apply(g, 'cp2')
        r = m112.arm_report(ref[g], g)
        out[g] = {'clears': r['genuine_clears'], 'mean_value': r['mean_value']}
    return out


# ------------------------------------------------------------------ compute
def load(out_dir, cp, rows=None):
    """{row: [episodes]} (None if any is missing). CP1: both arms, every row. CP2: open rows, ARM + committed REF dev."""
    if cp == 'cp1':
        eps = m112.load(out_dir, 'cp1')
        if eps is None:
            return None
        mine = [x for g in eps for x in eps[g]]
    else:
        rows = [g for g in GROUPS if g in (rows or [])]
        with m115.rebound(GROUPS=tuple(rows), ALL_CANDS=[cand(p, ARM) for p in PARENTS]):
            arm = m112.load(out_dir, 'cp2')
        if arm is None:
            return None
        ref = load_ref_dev(rows)
        if ref is None:
            return None
        mine = [x for g in arm for x in arm[g]]
        eps = {g: ref[g] + arm[g] for g in rows}
    shas = {c: committed_model_sha(c) for c in ALL_CANDS}
    for x in mine:
        x['who'] = who_of_arm(x['cand'])
        ok, r = m121.comb_record_ok(x)
        if not ok or x['ep']['model_sha256'] != shas[x['cand']]:
            raise RuntimeError(f"comb-record / model integrity failure in {x['prefix']}")
        x['comb'] = r
    return eps


def _replay_ok(out_dir, g, low):
    rp = pathlib.Path(out_dir) / f'replay_{ARM}_{g}' / 'replay.json'
    rj = json.loads(rp.read_text()) if rp.exists() else None
    ok = bool(rj and rj.get('pass') and low is not None and rj.get('digest_equal')
              and [int(rj['seed']), lineage_of(rj['cand'])] == low and who_of_arm(rj['cand']) == ARM)
    return {'lowest_clear': low, 'replayed': rj is not None, 'ok': ok, 'steps': None if rj is None else rj['steps'],
            'digest_equal': None if rj is None else rj.get('digest_equal')}


def compute(out_dir, cp, rows=None):
    if cp == 'cp2' and rows is None:
        rows = json.loads((pathlib.Path(out_dir) / 'cp1.json').read_text())['rule']['cp2_rows']
    eps = load(out_dir, cp, rows)
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    rep, mech, v, c, gen, stage_ok = {}, {}, {}, {}, {}, True
    for g in eps:
        m112.apply(g, cp)
        rep[g] = {w: m112.arm_report([x for x in eps[g] if x['who'] == w], g) for w in WHO}
        v[g] = {w: [x['ep']['value20'] for x in sorted(eps[g], key=lambda x: (x['cand'], x['seed'])) if x['who'] == w]
                for w in WHO}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in WHO}
        gen[g] = {w: rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in WHO}
        stage_ok = stage_ok and all(rep[g][w]['all_episodes_stage_ok'] for w in WHO)
        mech[g] = {w: m136.mech_group([x for x in eps[g] if x['who'] == w]) for w in WHO}
    out = {'report': rep, 'genuine_clears': c, 'mechanism': mech, 'all_reported_clears_genuine': gen,
           'all_episodes_stage_ok': stage_ok}
    if cp == 'cp1':
        t = json.loads((pathlib.Path(out_dir) / 'train' / 'train.json').read_text())
        out['rule'] = cp1_rule(v, c, all(x for g in gen for x in gen[g].values()) and stage_ok, t['pass'])
        out['verdict'] = out['rule']['verdict']
        out['ref_val_vs_dev_clears'] = {g: {'val': [c[g][REF], len(v[g][REF])], 'dev': [REF_DEV_CLEARS[g], 48]}
                                        for g in GROUPS}
    else:
        rr = {g: _replay_ok(out_dir, g, rep[g][ARM]['lowest_clear']) for g in eps}
        out['replays'] = rr
        out['rule'] = cp2_rule(v, c, all(gen[g][ARM] for g in PRIMARY),
                               all(rr[g]['ok'] for g in PRIMARY if c[g][ARM] > 0))
        out['secondary'] = {g: secondary_rule(g, v[g][ARM], v[g][REF], c[g][ARM], gen[g][ARM], rr[g]['ok'])
                            for g in SECONDARY if g in eps}
        out['verdict'] = out['rule']['verdict']
        out['ref_dev_clears_match_brief'] = {g: c[g][REF] == REF_DEV_CLEARS[g] for g in eps}
    b = pathlib.Path(out_dir) / cp / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def cmd_collect(a):
    """Copy committed runner outputs (manifests checked) into OUT_DIR/<cp>; CP2: replay the lowest-seed genuine ARM clear of
    every open row in a fresh process; write <cp>.json."""
    m93 = m112.apply(GROUPS[0], a.cp)
    out = pathlib.Path(a.out_dir) / a.cp
    charged, runners = {}, {}
    for job in (JOBS['cp1'] if a.cp == 'cp1' else (JOBS['cp2'],)):
        for d in sorted(x for x in (pathlib.Path(a.results_dir) / job).iterdir() if x.is_dir()):
            bad = m115.check_manifest(d)
            if bad:
                sys.exit(f'manifest mismatch {d}: {bad[:3]}')
            src = d / a.cp
            for f in src.rglob('*'):
                if f.is_file() and not f.name.startswith('budget_') and not f.name.endswith('.log'):
                    dst = out / f.relative_to(src)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(f, dst)
            for b in src.glob('budget_*.json'):
                charged.update(json.loads(b.read_text())['charged'])
            rj = json.loads((d / 'runner_job.json').read_text())
            runners[f'{job}/{d.name}'] = {'cpu': rj['cpu']['model_name'], 'run': rj['run'].get('GITHUB_RUN_ID'),
                                          'rc': rj['rc'], 'wall_s': rj['wall_s']}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'budget.json').write_text(json.dumps({'charged': charged, 'runners': runners}, indent=1,
                                                sort_keys=True) + '\n')
    rdec = 0
    if a.cp == 'cp2':
        r0 = compute(a.out_dir, 'cp2')
        for g in r0.get('report', {}):
            low = r0['report'][g][ARM]['lowest_clear']
            rd = pathlib.Path(a.out_dir) / f'replay_{ARM}_{g}'
            if low is None or (rd / 'replay.json').exists():
                continue
            pre = out / g / cand(low[1], ARM) / BOMB / str(low[0])
            rd.mkdir(parents=True, exist_ok=True)
            rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path,
                                   '--episode-prefix', str(pre), '--out-prefix', str(rd / 'replay')],
                             str(rd / 'replay.log'))
            if rc != 0:
                sys.exit(f'replay child rc {rc}')
            (rd / 'replay.log').unlink(missing_ok=True)
        for rp in pathlib.Path(a.out_dir).glob('replay_*/replay.json'):
            rdec += json.loads(rp.read_text())['steps']
    res = compute(a.out_dir, a.cp)
    res.update(runners=runners, replay_decisions=rdec)
    (pathlib.Path(a.out_dir) / f'{a.cp}.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'secondary', 'genuine_clears', 'decisions',
                                              'replay_decisions', 'replays', 'ref_val_vs_dev_clears')}, default=str,
                     indent=1))
    return 0


# ------------------------------------------------------------------ step 0 (evaluation part; runner entry)
def cmd_eval_checks(a):
    m93 = m112.apply('s3h', 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    refc = [cand(p, REF) for p in PARENTS]
    res = {'pins': {f: _sha256(HERE / f) for f in list(PIN_PREFIX) + list(FULL_PINS)}, 'seed_scan': seed_scan(),
           'cpu': m93.m85_cpu(),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'models': {c: {'path': str(pathlib.Path(model_path(c)).relative_to(HERE)), 'sha256': _sha256(model_path(c)),
                          'committed': committed_model_sha(c)} for c in refc}}
    res['ref_dev_recount'] = ref_dev_recount()
    res['ref_dev_recount_ok'] = {g: v['clears'] for g, v in res['ref_dev_recount'].items()} == REF_DEV_CLEARS
    res['models_ok'] = all(v['sha256'] == v['committed'] for v in res['models'].values())

    def done(code):
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
        return code
    if not (res['models_ok'] and res['seed_scan']['free'] and res['ref_dev_recount_ok']):
        res['pass'] = False
        done(1)
        sys.exit('checks: model gates, REF dev recount or seed scan failed')
    bud = m93.Budget(out / 'budget.json', min(int(a.hard_stop), CHECKS_LIMIT))

    def run(key, cmd, prefix, worst):
        if not bud.reserve(key, worst):
            raise RuntimeError(f'checks budget at {key}')
        pathlib.Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        rc, wall = m93._run(cmd, f'{prefix}.log')
        used = worst
        if rc == 0 and pathlib.Path(f'{prefix}.json').exists():
            j = json.loads(pathlib.Path(f'{prefix}.json').read_text())
            used = int(j.get('decisions', j.get('steps', worst)))
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{prefix}.log').unlink(missing_ok=True)
    c0 = cand(ID_LINEAGE, REF)
    idp = {g: out / 'identity' / g / c0 / BOMB / str(ID_SEED) for g in PRIMARY}
    pip = {g: out / 'pipeline' / g / c0 / BOMB / str(PIPE[g]) for g in PRIMARY}
    jobs = []
    for g in PRIMARY:
        st, d, _, _ = STAGES[g]
        jobs.append(lambda k=f'identity_{g}', p=idp[g], cm=m93.episode_cmd(a, c0, st, d, ID_SEED, BOMB, idp[g],
                                                                          identity=True): run(k, cm, p, EPW[CAP20]))
        jobs.append(lambda k=f'pipeline_{g}', p=pip[g], cm=m93.episode_cmd(a, c0, st, d, PIPE[g], BOMB, pip[g],
                                                                          check=True): run(k, cm, p, EPW[CAP20]))
    errs = m93.pool_run(jobs, a.nproc)
    if not errs:
        errs = m93.pool_run([lambda k=f'replay_{g}', p=out / 'replay' / g / 'replay', cm=ME + [
            'replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pip[g]),
            '--out-prefix', str(out / 'replay' / g / 'replay')]: run(k, cm, p, EPW[CAP20]) for g in PRIMARY], a.nproc)
    if errs:
        res.update({'pass': False, 'errors': [str(e) for e in errs]})
        done(1)
        sys.exit(f'checks episodes failed: {errs}')
    res['identity'], res['pipeline'], res['replay'] = {}, {}, {}
    for g in PRIMARY:
        st, d, cap, _ = STAGES[g]
        ref = ref_dev_prefix(g, ID_LINEAGE, ID_SEED)
        eq = m136.k2_identity_compare(idp[g], ref)
        mine = json.loads(pathlib.Path(f'{idp[g]}.json').read_text())
        res['identity'][g] = {'ref': str(ref.relative_to(HERE)), 'equal': eq, 'pass': all(eq.values()),
                              'decisions': mine['decisions'], 'cleared': bool(mine['report'].get('cleared'))}
        pre = pip[g]
        e, obs, learned, bomb = (json.loads(pathlib.Path(f'{pre}{s}.json').read_text())
                                 for s in ('', '.m97obs', '.learned', '.bomb'))
        x = {'prefix': pre, 'ep': e, 'obs': obs}
        ok, cr = m121.comb_record_ok(x)
        m112.apply(g, 'cp1')
        res['pipeline'][g] = {'seed': PIPE[g], 'decisions': e['decisions'], 'cleared': bool(e['report'].get('cleared')),
                              'deaths': e['report']['deaths'], 'bombs_by_source': m112.bomb_sources(bomb, learned),
                              'difficulty_ok': e['difficulty_values'] == [d], 'cap_ok': int(e['cap']) == cap,
                              'stage_ok': m104.stage_ok(m104._stage_rec(pre), obs, st),
                              'learned_ok': learned['trace_checked'] == learned['decisions'] == e['decisions'],
                              'comb_record_ok': ok,
                              'genuine': m112.genuine(x, g) if e['report'].get('cleared') else None}
        r = json.loads((out / 'replay' / g / 'replay.json').read_text())
        res['replay'][g] = {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths', 'won',
                                                  'bombs_used')}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    res['pass'] = bool(all(v['pass'] for v in res['identity'].values())
                       and all(v[k] for v in res['pipeline'].values() for k in ('difficulty_ok', 'cap_ok', 'stage_ok',
                                                                                'learned_ok', 'comb_record_ok'))
                       and all(v['pass'] and v['digest_equal'] for v in res['replay'].values()))
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'identity', 'pipeline', 'replay')}, default=str))
    return done(0 if res['pass'] else 1)


def cmd_collect_step0(a):
    """Committed step-0 runner outputs (manifests checked) -> OUT_DIR/checks/{train,eval}."""
    for name in ('train', 'eval'):
        d = pathlib.Path(a.results_dir) / JOBS['checks'] / name
        bad = m115.check_manifest(d)
        if bad:
            sys.exit(f'manifest mismatch {d}: {bad[:3]}')
        dst = pathlib.Path(a.out_dir) / 'checks' / name
        for f in ('checks.json', 'budget.json'):
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(d / 'checks' / f, dst / f)
        shutil.copyfile(d / 'runner_job.json', dst / 'runner_job.json')
    sd = pathlib.Path(a.out_dir) / 'checks' / 'smoke'
    if not (sd / 'checks.json').exists():
        sys.exit('the smoke part (m139-checks --part smoke) is missing')
    ok = tr.checks_passed(a.out_dir)
    print(json.dumps({'checks_passed': ok, 'decisions': used_before(a.out_dir, ('checks',))}))
    return 0 if ok else 1


def used_before(out_dir, parts=('checks', 'train', 'cp1')):
    o, n = pathlib.Path(out_dir), 0
    if 'checks' in parts:
        for name in ('train', 'smoke', 'eval'):
            n += sum(json.loads((o / 'checks' / name / 'budget.json').read_text())['charged'].values())
    if 'train' in parts:
        n += json.loads((o / 'train' / 'train.json').read_text())['decisions']
    if 'cp1' in parts:
        n += sum(json.loads((o / 'cp1' / 'budget.json').read_text())['charged'].values())
    return n


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name, stop in (('m139-eval-checks', CHECKS_LIMIT), ('m139-cp1', CP1_JOB_STOP), ('m139-cp2', CP2_JOB_LINE)):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--parent', default=str(ID_LINEAGE))
        s.add_argument('--who', choices=list(WHO), default=ARM)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=stop)
    for name in ('collect', 'recompute'):
        s = sub.add_parser(name)
        s.add_argument('--cp', required=True, choices=['cp1', 'cp2'])
        s.add_argument('--out-dir', default=str(OUT_DIR))
        if name == 'collect':
            s.add_argument('--library', required=True)
            s.add_argument('--resource-path', required=True)
            s.add_argument('--results-dir', default=str(RESULTS))
    s = sub.add_parser('collect-step0')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--results-dir', default=str(RESULTS))
    s = sub.add_parser('cp2-launch')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return m112.cmd_replay(a)
    if a.mode == 'm139-eval-checks':
        return cmd_eval_checks(a)
    if a.mode in ('m139-cp1', 'm139-cp2'):
        return cmd_runner(a, a.mode.split('-')[1])
    if a.mode == 'collect-step0':
        return cmd_collect_step0(a)
    if a.mode == 'collect':
        return cmd_collect(a)
    if a.mode == 'cp2-launch':
        rows = json.loads((pathlib.Path(a.out_dir) / 'cp1.json').read_text())['rule']['cp2_rows']
        used = used_before(a.out_dir)
        ok, stop = cp2_launch(used, rows)
        print(json.dumps({'ok': ok, 'per_job_stop': stop, 'used_so_far': used, 'cp2_rows': rows}))
        return 0 if ok else 1
    if a.mode == 'recompute':
        r = compute(a.out_dir, a.cp)
        prev = json.loads((pathlib.Path(a.out_dir) / f'{a.cp}.json').read_text())
        same = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), default=str,
                                                                                  sort_keys=True)
                   for k in ('rule', 'secondary', 'genuine_clears'))
        print(json.dumps({'verdict': r.get('verdict'), f'{a.cp}_reproduced': same}, default=str))
        return 0 if same else 1
    r = seed_scan()
    print(json.dumps(r, default=str, indent=1))
    return 0 if r['free'] else 1


if __name__ == '__main__':
    sys.exit(main())
