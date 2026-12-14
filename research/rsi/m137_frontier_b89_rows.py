#!/usr/bin/env python3
"""M137 (lane A, LONG, eval only): the frontier stack (M121 ARM) vs B89-COMBO on the rows B89-COMBO holds -- Stage 1
Lunatic, Stage 4 Normal, Stage 3 Hard (20k, Bombs allowed). Per-row claims.

Brief claude/taisei-rsi-worker-brief-20261214-g.md, lane A, M137 (supervisor Cycle 96 / dispatch Cycle 97). Criteria below
are the brief's, verbatim in substance (see row_cp1 / cp1_rule / row_cp2 / final_verdicts).
H137: the M121 ARM stack (LATE-107-COMBO + M112 learned layer + tti_fork_comb) beats B89-COMBO on S1L, S4N and S3H
  (20k; with skills = Bombs, as M113 / M117). Claims are per row.

THIN WRAPPER, no pinned file edited, no episode / replay / learned-request / fork code copied (M123 / M132 / M136 pattern):
  * Base harness = the pinned M112 driver (m112_b89_combo.py 4f580ac7...: pinned M98 child -> M93 child, M97 read-only
    observer, tti_shield_bomb BombGuard(ExtGuard h 30 fallback) + make_bomb_env, M104 stage observer). M113 / M117 / M121
    rebind M112's module names at import; this file snapshots M112's namespace right after importing it, imports them
    (pins checked), restores the snapshot and rebinds M112 for M137 only (`bind`).
  * REF = B89-COMBO = M112's own B89 child exactly as in M113 / M117 (m113 11552eb2..., m117 af9fcfd1...): cand
    m106_bomb_of_<p> (M106 ARM-B index-89, sha pinned in M112 AND the M106 runner manifest) + S30F (v1 fork) + pinned M98
    rule + M112's learned-request layer (own skill head unforced). Child: M104 stage observer, m112.install_learned, m98
    child. No fork wrapper.
  * ARM = M121 ARM exactly (as in M121 / M132 / M136 K2): cand m137_comb_of_<p> -> the LATE-107 model (m115.model_path /
    committed_model_sha of m111_late_of_<p>: M115's pinned LATE sha AND the M111 runner manifest) + M112's learned layer
    + m121_combined_fork.install_comb(prefix, True) (pinned 4c46d14c..., imported; it pins tti_fork_comb 6711c4e3...,
    tti_fork2 3e2597d1..., tti_fork_tele 93599bb2...), after the M104 stage observer, then the pinned M98 child.
  * Lineages 48500 / 48600 / 48700 for both arms.
Rows (deterministic, 20k cap, Bombs allowed; value = 20,000 on a genuine clear else alive frames; difficulty codes as
  M113 / M117): s1l = Stage 1 Lunatic (4) val 158000-158007; s4n = Stage 4 Normal (2) val 158100-158107; s3h = Stage 3
  Hard (3) val 158200-158207; x 3 lineages x 2 arms = 144 CP1 episodes. Pipelines 158990 (S1L) / 158991 (S4N) / 158992
  (S3H), ARM lineage 48600 (step 0 only, never counted). Identity-only group s3n (Stage 3 Normal, no seeds) for the ARM
  identity re-run. Dev 42152-42167: REF only in the step-0 identity re-runs of committed episodes; ARM only in CP2, only on
  rows opened at CP1 (cp2_rows). Sealed never. Lane A block 158000-158999 only (scanned before the preregistration).
Genuine clear = M112's genuine (pinned m98.genuine at 20k: M97's native checks -- report cleared, stage_clear 1,
  game_over 0, practice 0, continues 0, frame < cap, unexplained-invulnerable 0; Bombs allowed; difficulty values == [d]
  at reset and every step) AND M104's stage check (stage values == [stage] every step, final stage_id == stage).
STEP 0 CHECKS (<= 300,000 decisions, fail closed; before the preregistration):
  seed scan 158000-158999; REF identity: recompute the committed B89 dev episodes 48600 / 42152 on S1L / S4N (M113 CP2)
  and S3H (M117 CP2) -> equal on every field (no fork record); ARM identity: recompute committed M121 CP2 ARM S3N
  48600 / 42152 -> equal on every field incl. the comb record; ARM pipelines 158990-158992 on each row (stage + difficulty
  at every step, learned trace check, comb record + v1 recompute sync checks, Bomb confirmations: pooled >= 1 confirmed
  rule-sourced and >= 1 confirmed learned-sourced Bomb); open-loop replays of the three pipeline episodes digest-equal;
  REF dev recount of the committed B89 dev files == 40 / 39 / 8 (S1L / S4N / S3H).
CRITERIA (brief 2026-12-14-g, M137, verbatim in substance):
  CP1 (val, both arms, 144 eps), per row (ratio = sum ARM value / sum REF value over the row's 24 pairs; clears genuine):
    OPEN iff ratio >= 1.04 AND ARM genuine clears >= REF clears. INDETERMINATE (row stops) iff not open AND ratio >= 1.00
    AND ARM clears >= REF - 1. FALSIFIED (row) iff ratio < 1.00 OR ARM clears <= REF - 2. Self-continue to CP2 iff >= 1
    row OPEN and every reported clear (both arms) is genuine; otherwise END and wake the supervisor.
  CP2 (dev 42152-42167; ARM only; open rows only; 48 eps per row; REF = committed B89 dev after the identity gate):
    per row SUPPORTED iff ARM genuine clears >= REF + 3 (S1L >= 43, S4N >= 42, S3H >= 11) AND value ratio >= 1.02 AND
    every reported ARM clear genuine AND the lowest-seed ARM clear replays open-loop digest-equal. FALSIFIED iff ARM
    clears < REF OR ratio < 0.98. Otherwise INDETERMINATE. H137 SUPPORTED iff any row SUPPORTED.
  Disclosed readings: (1) "every reported ARM clear genuine" is taken over all CP2 ARM episodes (stricter than per row).
    (2) H137 over the rows: SUPPORTED iff any row SUPPORTED; FALSIFIED iff every row FALSIFIED, and also when no row
    opens at CP1 (brief fallback: "no row opens -> H137 FALSIFIED (per row as above)"; per-row verdicts are kept);
    otherwise INDETERMINATE.
  CP2 gate: the first M137 CP1 measurement event (metrics task M137, checkpoint CP1) with status 'succeeded' (the
    preregistered self-continue) or followed by an experiment_plan 'M137 Amendment A' citing it; its cp2_rows.
REPORT ONLY: deaths, Bombs (rule / learned / both, confirmed), stock empty at death, boss phase of life losses, override
  rate, per-lineage clears, comb-record shares; ARM dev vs M123 (comb fork inside B89) dev numbers side by side.
BUDGET (brief): <= 5.0M decisions, hard stop 6.0M; jobs <= 330 min; <= 2 worker runs. Checks <= 300,000; CP1 3 jobs x
  961,000 (48 eps worst 960,720); CP2 launched only if used + 3 x per-job stop + replay reserve (one worst episode per open
  row) <= 6.0M, per-job stop = min(job worst, (6.0M - used - reserve) // 3) AND each lineage's projection 2 x (its ARM CP1
  decisions on the open rows) x 1.05 <= the per-job stop; else stop for the supervisor.
Modes: episode / replay (children), step0, m137-cp1 / m137-cp2 (runner entries), cp2-launch, collect, recompute,
  seed-scan.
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
             'm113_b89_frontier.py': '11552eb28471b4231f5ba1f295e649251b9ae0eb2179c98e9ae9b55d26d2906e',
             'm117_s3h_confirm.py': 'af9fcfd1b7791b8f2a50292e0c0cb4a3d6103e749977e81336320932177418e6',
             'm115_late_combo.py': '6ac5d535944b2bdec41a9f130e66684beb6c16e58b4d39251d526ac2fd3cd20f',
             'm121_combined_fork.py': '4c46d14c87d8407984aa821f900fffe9858f284f86affa6a48c60a9801f3b695',
             'tti_fork_comb.py': '6711c4e340bf6a3aa1b9b9cd05df2ff610b42ea9df8c155282c3cf8c6f737896',
             'tti_fork2.py': '3e2597d1986a0f2e95c25d615ed34ac25948229321bcb77672843ede0ff420f9',
             'tti_fork_tele.py': '93599bb2b29c3b9fe9daff5bdf6c8818a82cfad19b72fe202a6ae5420c6faa6b'}
PIN_PREFIX = {'tti_shield_ext.py': '4690b012', 'oracle_lookahead.py': '558d2791', 'tti_shield_bomb.py': 'c3c14a5b',
              'm98_shield_bomb.py': 'f40ef906', 'm132_old_rows.py': '22fe5a86', 'm123_comb_frontier.py': '53663715'}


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
        raise SystemExit(f'M137 pins differ: {bad}')


check_pins()
import m112_b89_combo as m112  # noqa: E402  (pinned)

_PRISTINE = dict(vars(m112))               # M112's own module namespace, before any other driver rebinds it
import m113_b89_frontier as m113  # noqa: E402  (pinned; binds M112 for M113 at import -- undone by _restore)
import m117_s3h_confirm as m117  # noqa: E402  (pinned; binds M116 / M112 for M117 at import -- undone by _restore)
import m121_combined_fork as m121  # noqa: E402  (pinned; binds M112 for M121 at import -- undone by _restore)

m98, m104, m115 = m112.m98, m112.m104, m121.m115
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M137', 'M137 preregistration', 'M137 CP1', 'M137 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm137_frontier_b89_rows_20261214'
RESULTS = _PRISTINE['RESULTS']
PARENTS = list(_PRISTINE['PARENTS'])
REF, ARM = 'b89', 'comb'
WHO = (REF, ARM)
BOMB = _PRISTINE['BOMB']
NORMAL, HARD, LUNATIC = 2, 3, 4
CAP20 = _PRISTINE['CAP20']
EP_WORST = _PRISTINE['EP_WORST'][CAP20]                    # 20,015
STAGES = {'s1l': (1, LUNATIC, CAP20, list(range(158000, 158008))),
          's4n': (4, NORMAL, CAP20, list(range(158100, 158108))),
          's3h': (3, HARD, CAP20, list(range(158200, 158208))),
          's3n': (3, NORMAL, CAP20, [])}                  # identity-only (ARM vs committed M121 CP2 ARM S3N)
GROUPS = ('s1l', 's4n', 's3h')
DEV_SEEDS = list(range(42152, 42168))
PIPELINE_SEEDS = [158990, 158991, 158992]
PIPE = {'s1l': 158990, 's4n': 158991, 's3h': 158992}
SCAN_BLOCK = (158000, 158999)
LANE_A = (150000, 159999)                  # lane A owns 150000-159999; M137 uses 158000-158999 (brief 2026-12-14-g)
SEALED = set(range(43000, 43100))
USED = [(104000, 109999), (120000, 157999), (160000, 166999), (42152, 42167), (43000, 43099)]
# seed-scan text hits that are NOT seeds (checked by event id, value AND the dotted metrics key that holds it; disclosed).
# None needed: the brief's known hit T-20261128-339 metrics.cp2_job_hard_stop = 1580000 is a 7-digit number, which the
# 6-digit-bounded text pattern below never matches (scan before the preregistration: free, 0 text hits; disclosed).
TEXT_NOT_SEED = {}
M113_CP2 = RESULTS / m113.JOBS['cp2']                     # m113-cp2-20261212
M117_CP2 = RESULTS / m117.JOBS['cp2']                     # m117-cp2-20261212
M121_CP2 = RESULTS / 'm121-cp2-20261213'
REF_DEV = {'s1l': M113_CP2, 's4n': M113_CP2, 's3h': M117_CP2}
REF_DEV_CLEARS = {'s1l': 40, 's4n': 39, 's3h': 8}         # brief (recounted in step 0 and in compute)
M123_CP2_JSON = HERE / 'evidence' / 'm123_comb_frontier_20261213' / 'cp2.json'
ID_LINEAGE, ID_SEED = 48600, 42152


def cand(p, who):
    return {REF: f'm106_bomb_of_{p}', ARM: f'm137_comb_of_{p}'}[who]


def ref_dev_prefix(g, p, seed):
    return REF_DEV[g] / f'cp2-{p}' / 'cp2' / g / cand(p, REF) / BOMB / str(seed)


IDENTITIES = {f'ref_{g}': (cand(ID_LINEAGE, REF), STAGES[g][0], STAGES[g][1], ID_SEED,
                           ref_dev_prefix(g, ID_LINEAGE, ID_SEED)) for g in GROUPS}
IDENTITIES['arm_s3n'] = (cand(ID_LINEAGE, ARM), 3, NORMAL, ID_SEED,
                         M121_CP2 / f'cp2-{ID_LINEAGE}' / 'cp2' / 's3n' / f'm121_comb_of_{ID_LINEAGE}' / BOMB /
                         str(ID_SEED))
ID_MANIFEST_DIRS = {'m113_cp2': M113_CP2 / f'cp2-{ID_LINEAGE}', 'm117_cp2': M117_CP2 / f'cp2-{ID_LINEAGE}',
                    'm121_cp2': M121_CP2 / f'cp2-{ID_LINEAGE}'}
CHECKS_LIMIT = 300_000
CP1_JOB_WORST = 2 * sum(len(STAGES[g][3]) * EP_WORST for g in GROUPS)               # 960,720
CP1_JOB_STOP = 961_000
CP2_JOB_LINE = len(DEV_SEEDS) * len(GROUPS) * EP_WORST                              # 960,720 (all rows open)
BUDGET, TOTAL_HARD_STOP = 5_000_000, 6_000_000
CP2_PROJECTION_MARGIN = Fraction(105, 100)
JOBS = {'cp1': 'm137-cp1-20261214', 'cp2': 'm137-cp2-20261214'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-14-g)
OPEN_RATIO, BORDER_RATIO, FALSIFY_CLEAR_GAP, INDET_CLEAR_SLACK = Fraction(104, 100), Fraction(1), 2, 1
CP2_CLEAR_GAIN, CP2_VALUE, CP2_FALSIFY_VALUE = 3, Fraction(102, 100), Fraction(98, 100)

ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of_arm(c):
    c = str(c)
    for w, pre in ((REF, 'm106_bomb_of_'), (ARM, 'm137_comb_of_')):
        if c.startswith(pre):
            return w
    raise ValueError(f'not an M137 candidate: {c}')


def lineage_of(c):
    return int(str(c).rsplit('_', 1)[1])


def model_path(c):
    if who_of_arm(c) == REF:
        return _PRISTINE['model_path'](c)                  # M112's B89 gate: M106 ARM-B index-89
    return m115.model_path(f'm111_late_of_{lineage_of(c)}')


def committed_model_sha(c):
    if who_of_arm(c) == REF:
        return _PRISTINE['committed_model_sha'](c)
    return m115.committed_model_sha(f'm111_late_of_{lineage_of(c)}')


def _m112_who(c):
    """M112's view: both arms are learned-Bomb arms (learned layer installed, learned record required)."""
    who_of_arm(c)
    return _PRISTINE['B89']


# ------------------------------------------------------------------ ledger gates (tested)
def _cites(e, eid):
    return eid in list(e.get('parent_ids') or []) + list((e.get('metrics') or {}).get('cites') or [])


def cp2_rows(events):
    """Rows opened for CP2 by the first M137 CP1 measurement event: if its status is 'succeeded' (the preregistered
    self-continue), or if an experiment_plan 'M137 Amendment A' citing it follows (supervisor). Else []."""
    for i, e in enumerate(events):
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) \
                and m.get('task') == TASK_ID and m.get('checkpoint') == 'CP1':
            ok = e.get('status') == 'succeeded' or any(
                x.get('kind') == 'experiment_plan' and str(x.get('intervention', '')).startswith(AMEND_A_MARK)
                and _cites(x, e['event_id']) for x in events[i + 1:])
            if not ok:
                return []
            return [g for g in GROUPS if g in (m.get('cp2_rows') or [])]
    return []


def group_of_sd(stage, diff):
    for g, (st, d, _, _) in STAGES.items():
        if (int(stage), int(diff)) == (st, d):
            return g
    return None


def seed_allowed(a, events=None):
    seed, group = int(a.seed), group_of_sd(a.stage, a.difficulty)
    if seed in SEALED or a.arm != BOMB or a.cand not in ALL_CANDS:
        return False
    w = who_of_arm(a.cand)
    if a.identity:
        return any((a.cand, int(a.stage), int(a.difficulty), seed) == v[:4] for v in IDENTITIES.values()) \
            and not a.dev and not a.check
    if group not in GROUPS:
        return False
    if a.check:
        return seed == PIPE[group] and not a.dev and w == ARM and lineage_of(a.cand) == ID_LINEAGE
    evs = m112._events() if events is None else events
    if m112.prereg_id(evs) is None:
        return False
    if a.dev:
        return w == ARM and seed in DEV_SEEDS and group in cp2_rows(evs)
    return seed in STAGES[group][3]


# ------------------------------------------------------------------ binding
def _restore():
    """M112's module namespace exactly as it was right after its own import (undoes M113 / M117 / M121 bindings)."""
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
                     CP2_JOB_STOP_A=CP2_JOB_LINE, REPLAY_RESERVE=len(GROUPS) * EP_WORST, BUDGET=BUDGET,
                     TOTAL_HARD_STOP=TOTAL_HARD_STOP, CP2_PROJECTION_MARGIN=CP2_PROJECTION_MARGIN, WHO=WHO,
                     ALL_CANDS=list(ALL_CANDS), cand=cand, who_of=_m112_who, lineage_of=lineage_of,
                     model_path=model_path, committed_model_sha=committed_model_sha, seed_allowed=seed_allowed,
                     seed_scan=seed_scan).items():
        setattr(m112, k, v)
    return m112


# ------------------------------------------------------------------ pure rules (tested)
def ratio(arm_vals, ref_vals):
    return Fraction(sum(arm_vals), sum(ref_vals))


def row_cp1(arm_vals, ref_vals, arm_clears, ref_clears):
    """One row at CP1 (24 paired val episodes per arm) -> OPEN / INDETERMINATE (row stops) / FALSIFIED."""
    if len(arm_vals) != len(ref_vals):
        raise ValueError('unpaired row')
    r = ratio(arm_vals, ref_vals)
    a, b = int(arm_clears), int(ref_clears)
    if r >= OPEN_RATIO and a >= b:
        v = 'OPEN'
    elif r >= BORDER_RATIO and a >= b - INDET_CLEAR_SLACK:
        v = 'INDETERMINATE'
    else:                                       # <=> r < 1.00 OR a <= b - 2 (given not OPEN)
        v = 'FALSIFIED'
    return {'ratio': r, 'arm_clears': a, 'ref_clears': b, 'verdict': v}


def cp1_rule(v, clears, all_clears_genuine):
    """v = {row: {REF: [values], ARM: [values]}}, clears = {row: {REF: n, ARM: n}} genuine."""
    rows = {g: row_cp1(v[g][ARM], v[g][REF], clears[g][ARM], clears[g][REF]) for g in GROUPS}
    opened = [g for g in GROUPS if rows[g]['verdict'] == 'OPEN']
    gen = bool(all_clears_genuine)
    self_continue = bool(opened and gen)
    if self_continue:
        verdict = 'OPEN_CP2'
    elif opened:
        verdict = 'INTEGRITY_STOP'                       # open rows, but a reported clear is not genuine
    elif all(r['verdict'] == 'FALSIFIED' for r in rows.values()):
        verdict = 'FALSIFIED'
    else:
        verdict = 'NO_ROW_OPENS'
    return {'rows': rows, 'cp2_rows': opened if self_continue else [],
            'closed_row_verdicts': {g: rows[g]['verdict'] for g in GROUPS if g not in opened},
            'all_reported_clears_genuine': gen, 'integrity_stop': not gen, 'self_continue': self_continue,
            'verdict': verdict,
            'thresholds': {'open_ratio': OPEN_RATIO, 'indeterminate_ratio': BORDER_RATIO,
                           'indeterminate_clear_slack': INDET_CLEAR_SLACK, 'falsify_clear_gap': FALSIFY_CLEAR_GAP}}


def row_cp2(arm_vals, ref_vals, arm_clears, ref_clears, arm_all_genuine, replay_ok):
    r = ratio(arm_vals, ref_vals)
    a, b = int(arm_clears), int(ref_clears)
    cond = {'clear_gain': a >= b + CP2_CLEAR_GAIN, 'value_ratio': r >= CP2_VALUE,
            'arm_all_clears_genuine': bool(arm_all_genuine), 'lowest_clear_replay': bool(replay_ok)}
    if all(cond.values()):
        verdict = 'SUPPORTED'
    elif a < b or r < CP2_FALSIFY_VALUE:
        verdict = 'FALSIFIED'
    else:
        verdict = 'INDETERMINATE'
    return {'ratio': r, 'arm_clears': a, 'ref_clears': b, 'conditions': cond, 'verdict': verdict,
            'thresholds': {'arm_clears_min': b + CP2_CLEAR_GAIN, 'value': CP2_VALUE,
                           'falsify_value_below': CP2_FALSIFY_VALUE}}


def final_verdicts(cp1, cp2_by_row):
    """Per-row M137 verdicts (CP1-closed rows keep their CP1 verdict; opened rows take their CP2 verdict, INCOMPLETE if
    missing) and H137: SUPPORTED iff any row SUPPORTED; FALSIFIED iff every row FALSIFIED or no row opened at CP1 (brief
    fallback); INCOMPLETE if an opened row has no CP2 verdict; else INDETERMINATE."""
    rows = {}
    for g in GROUPS:
        if g in cp1['closed_row_verdicts']:
            rows[g] = cp1['closed_row_verdicts'][g]
        else:
            rows[g] = (cp2_by_row.get(g) or {}).get('verdict', 'INCOMPLETE')
    vals = list(rows.values())
    no_open = not any(r['verdict'] == 'OPEN' for r in cp1['rows'].values())
    if 'SUPPORTED' in vals:
        h = 'SUPPORTED'
    elif no_open or all(x == 'FALSIFIED' for x in vals):
        h = 'FALSIFIED'
    elif 'INCOMPLETE' in vals:
        h = 'INCOMPLETE'
    else:
        h = 'INDETERMINATE'
    return {'rows': rows, 'H137': h}


def cp2_launch(used_so_far, arm_cp1_by_row, rows):
    """-> (ok, per-job stop, projections, job worst). arm_cp1_by_row = {lineage: {row: ARM CP1 decisions}}. stop =
    min(job worst, (6.0M - used - reserve) // 3), reserve = one worst episode per open row; ok iff stop > 0,
    used + 3 x stop + reserve <= 6.0M and every lineage's projection 2 x (its ARM CP1 decisions on the open rows) x 1.05
    <= stop."""
    rows = [g for g in GROUPS if g in rows]
    worst = len(DEV_SEEDS) * len(rows) * EP_WORST
    reserve = len(rows) * EP_WORST
    stop = min(worst, (TOTAL_HARD_STOP - int(used_so_far) - reserve) // 3)
    proj = {p: 2 * Fraction(sum(int(d.get(g, 0)) for g in rows)) * CP2_PROJECTION_MARGIN
            for p, d in arm_cp1_by_row.items()}
    ok = bool(rows) and stop > 0 and int(used_so_far) + 3 * stop + reserve <= TOTAL_HARD_STOP and \
        all(x <= stop for x in proj.values())
    return bool(ok), int(stop), proj, worst


# ------------------------------------------------------------------ seed scan (M132's rule, lane A block)
def _dotted(d, key):
    for k in key.split('.'):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def seed_scan(block=SCAN_BLOCK):
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m137_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m137-')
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
                if key is not None and _dotted(e.get('metrics') or {}, key) == int(x) and json.dumps(body).count(x) == 1:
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


bind()   # every process (runner, children) rebinds M112 for M137 before use (after the other drivers' import binds)


# ------------------------------------------------------------------ children
def cmd_episode(argv):
    """M112's child sequence (apply, seed gate, M104 stage observer, learned layer, m98 child). REF = M112's B89 child
    unchanged (no fork wrapper). ARM = M121's ARM child: + M121's install_comb."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M137: no forced Bomb steps')
    who = who_of_arm(a.cand)
    bind()
    g = group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M137: S1L / S4N / S3H (+ identity-only S3N) only')
    m112.apply(g, 'cp2' if a.dev else 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M137 episode: seed / model / gate refused')
    m104.install_stage_obs(a.stage)
    m112.install_learned(a.out_prefix)
    if who == ARM:
        m121.install_comb(a.out_prefix, True)
    return m98.cmd_episode(argv)


# ------------------------------------------------------------------ runner
def run_specs(cp, p, rows=None):
    """Seed-major queue [(group, cand, stage, diff, seed, dev, worst)]: CP1 = for each seed index, for each row, REF then
    ARM; CP2 = dev, ARM only, open rows (GROUPS order) per seed."""
    out = []
    if cp == 'cp1':
        for i in range(8):
            for g in GROUPS:
                st, d, _, seeds = STAGES[g]
                out += [(g, cand(p, w), st, d, seeds[i], False, EP_WORST) for w in WHO]
        return out
    for x in DEV_SEEDS:
        for g in GROUPS:
            if g in (rows or []):
                st, d, _, _ = STAGES[g]
                out.append((g, cand(p, ARM), st, d, x, True, EP_WORST))
    return out


def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


def cmd_runner(a, cp):
    m93 = m112.apply(GROUPS[0], cp)
    evs = m112._events()
    if m112.prereg_id(evs) is None:
        sys.exit('M137 needs its preregistration in the ledger')
    if not checks_passed():
        sys.exit('M137 needs passing step-0 checks (checks/checks.json)')
    rows = cp2_rows(evs)
    if cp == 'cp2' and not rows:
        sys.exit('M137 CP2 needs a succeeded M137 CP1 measurement event with cp2_rows (or Amendment A)')
    p = int(a.parent)
    if p not in PARENTS:
        sys.exit('unknown lineage')
    line = CP1_JOB_STOP if cp == 'cp1' else len(DEV_SEEDS) * len(rows) * EP_WORST
    if int(a.hard_stop) > line:
        sys.exit('per-job hard stop above the line')
    out = pathlib.Path(a.out_dir) / cp
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / f'budget_{p}.json', int(a.hard_stop))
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
    errs = m93.pool_run([lambda s=s: job(*s) for s in run_specs(cp, p, rows)], a.nproc)
    (pathlib.Path(a.out_dir) / f'{cp}_summary.json').write_text(json.dumps(
        {'parent': p, 'errors': errs, 'cut': cut, 'cpu': m93.m85_cpu(), 'hard_stop': int(a.hard_stop),
         'cp2_rows': rows}, default=str) + '\n')
    return 1 if errs else 0


# ------------------------------------------------------------------ REF dev (committed M113 / M117 CP2 B89)
def load_ref_dev():
    """REF dev = the committed M113 CP2 (S1L, S4N) and M117 CP2 (S3H) B89 episodes: runner manifests checked, then
    M112's load (all integrity checks, learned record required) under that task's id with only that lineage's B89
    (M123's procedure)."""
    res = {g: [] for g in GROUPS}
    for p in PARENTS:
        for root, task, groups in ((M113_CP2, 'M113', ('s1l', 's4n')), (M117_CP2, 'M117', ('s3h',))):
            d = root / f'cp2-{p}'
            bad = m115.check_manifest(d)
            if bad:
                raise RuntimeError(f'{task} CP2 manifest mismatch in {d}: {bad[:3]}')
            with m115.rebound(TASK_ID=task, ALL_CANDS=[cand(p, REF)], GROUPS=groups):
                eps = m112.load(d, 'cp2')
            if eps is None:
                return None
            for g in groups:
                for x in eps[g]:
                    x['who'] = REF
                res[g] += eps[g]
    return res


def ref_dev_recount():
    """Genuine clears of the committed B89 dev files per row (must equal REF_DEV_CLEARS)."""
    ref = load_ref_dev()
    out = {}
    for g in GROUPS:
        m112.apply(g, 'cp2')
        out[g] = m112.arm_report(ref[g], g)['genuine_clears']
    return out


# ------------------------------------------------------------------ compute
def _check_records(eps):
    for x in eps:
        has_comb = pathlib.Path(f"{x['prefix']}.comb.json").exists()
        if x['who'] == ARM:
            ok, r = m121.comb_record_ok(x)
            if not ok:
                raise RuntimeError(f"comb-record integrity failure in {x['prefix']}")
            x['comb'] = r
        elif has_comb or pathlib.Path(f"{x['prefix']}.fork2.json").exists():
            raise RuntimeError(f"REF episode with a fork record in {x['prefix']}")


def load(out_dir, cp, rows=None):
    """{row: [episodes]} (None if any is missing). CP1: both arms, every row. CP2: open rows, ARM (own dir) + REF
    (committed M113 / M117 CP2)."""
    if cp == 'cp1':
        eps = m112.load(out_dir, 'cp1')
        if eps is None:
            return None
        for g in eps:
            for x in eps[g]:
                x['who'] = who_of_arm(x['cand'])
    else:
        rows = [g for g in GROUPS if g in (rows or [])]
        with m115.rebound(GROUPS=tuple(rows), ALL_CANDS=[cand(p, ARM) for p in PARENTS]):
            arm = m112.load(out_dir, 'cp2')
        if arm is None:
            return None
        ref = load_ref_dev()
        if ref is None:
            return None
        eps = {}
        for g in rows:
            for x in arm[g]:
                x['who'] = ARM
            eps[g] = ref[g] + arm[g]
    for g in eps:
        _check_records(eps[g])
    return eps


FATAL_KEYS = ('bullet_only', 'laser_proximate', 'both', 'neither')


def mech_group(eps):
    """Report-only mechanism of one arm on one row (per lineage and pooled)."""
    def one(xs):
        dec = sum(int(x['ep']['decisions']) for x in xs)
        src = {k: 0 for k in ('rule', 'learned', 'both')}
        for x in xs:
            for k, v in m112.bomb_sources(x['bomb'], x['learned']).items():
                src[k] += v['confirmed']
        out = {'episodes': len(xs), 'decisions': dec,
               'override_rate': Fraction(sum(int(x['ep']['overrides']) for x in xs), dec) if dec else None,
               'confirmed_bombs_by_source': src,
               'killer_class': {k: sum(int((x['ep'].get('fatal') or {}).get(k, 0)) for x in xs) for k in FATAL_KEYS},
               'stock_and_boss_phase': m121.stock_summary([t for x in xs for t in m121.losses_of(x)])}
        cs = [x['comb'] for x in xs if 'comb' in x]
        if cs:
            cd = sum(r['decisions'] for r in cs)
            out['comb'] = {'guard_differs_from_v1_share': Fraction(sum(r['guard_differs_from_v1'] for r in cs), cd),
                           'telegraph_seen_share': Fraction(sum(r['decisions_with_telegraph'] for r in cs), cd),
                           'v1_guard_override_rate_same_states': Fraction(sum(r['v1_overrides'] for r in cs), cd),
                           'sync_checks': sum(r['sync_checks'] for r in cs)}
        return out
    res = {str(p): one([x for x in eps if lineage_of(x['cand']) == p]) for p in PARENTS}
    res['pooled'] = one(eps)
    return res


def _replay_ok(out_dir, g, low):
    rp = pathlib.Path(out_dir) / f'replay_{ARM}_{g}' / 'replay.json'
    rj = json.loads(rp.read_text()) if rp.exists() else None
    ok = bool(rj and rj.get('pass') and low is not None and rj.get('digest_equal')
              and [int(rj['seed']), lineage_of(rj['cand'])] == low and who_of_arm(rj['cand']) == ARM)
    return {'lowest_clear': low, 'replayed': rj is not None, 'ok': ok, 'steps': None if rj is None else rj['steps'],
            'digest_equal': None if rj is None else rj.get('digest_equal')}


def m123_side_by_side():
    """Report only: M123 CP2 (comb fork inside B89) dev clears and value ratios per row."""
    if not M123_CP2_JSON.exists():
        return None
    j = json.loads(M123_CP2_JSON.read_text())
    return {g: {'m123_comb_in_b89_dev_clears': j['genuine_clears'][g]['comb'],
                'b89_dev_clears': j['genuine_clears'][g]['b89'],
                'm123_value_ratio': j['rule']['stage_ratios'][g]} for g in GROUPS}


def compute(out_dir, cp, rows=None):
    if cp == 'cp2' and rows is None:
        rows = json.loads((pathlib.Path(out_dir) / 'cp1.json').read_text())['rule']['cp2_rows']
    eps = load(out_dir, cp, rows)
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    rep, mech, v, c, all_gen, arm_gen = {}, {}, {}, {}, True, True
    for g in eps:
        m112.apply(g, cp)
        rep[g] = {w: m112.arm_report([x for x in eps[g] if x['who'] == w], g) for w in WHO}
        v[g] = {w: [x['ep']['value20'] for x in sorted(eps[g], key=lambda x: (x['cand'], x['seed']))
                    if x['who'] == w] for w in WHO}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in WHO}
        all_gen = all_gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in WHO)
        arm_gen = arm_gen and rep[g][ARM]['genuine_clears'] == rep[g][ARM]['reported_clears']
        mech[g] = {w: mech_group([x for x in eps[g] if x['who'] == w]) for w in WHO}
    out = {'report': rep, 'genuine_clears': c, 'mechanism': mech}
    if cp == 'cp1':
        out['all_reported_clears_genuine'] = all_gen
        out['rule'] = cp1_rule(v, c, all_gen)
        out['verdict'] = out['rule']['verdict']
        if not out['rule']['self_continue']:
            out['final_verdicts'] = final_verdicts(out['rule'], {})
    else:
        out['arm_all_reported_clears_genuine'] = arm_gen
        rr, st = {}, {}
        for g in eps:
            rr[g] = _replay_ok(out_dir, g, rep[g][ARM]['lowest_clear'])
            st[g] = row_cp2(v[g][ARM], v[g][REF], c[g][ARM], c[g][REF], arm_gen, rr[g]['ok'])
        out['replays'] = rr
        out['rule'] = {'rows': st, 'cp2_rows': list(eps)}
        out['ref_dev_clears_match_brief'] = {g: c[g][REF] == REF_DEV_CLEARS[g] for g in eps}
        cp1 = json.loads((pathlib.Path(out_dir) / 'cp1.json').read_text())['rule']
        out['final_verdicts'] = final_verdicts(cp1, st)
        out['verdict'] = out['final_verdicts']['H137']
        out['m123_side_by_side'] = m123_side_by_side()
    b = pathlib.Path(out_dir) / cp / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def cmd_collect(a):
    """Copy committed runner outputs (manifests checked) into OUT_DIR/<cp>; CP2: replay the lowest-seed genuine ARM dev
    clear of every open row in a fresh process; write <cp>.json."""
    m93 = m112.apply(GROUPS[0], a.cp)
    res_root = pathlib.Path(a.results_dir) / JOBS[a.cp]
    out = pathlib.Path(a.out_dir) / a.cp
    charged, runners = {}, {}
    for d in sorted(x for x in res_root.iterdir() if x.is_dir() and x.name.startswith(f'{a.cp}-')):
        for line in (d / 'SHA256SUMS').read_text().splitlines():
            hsh, _, rel = line.partition('  ')
            if _sha256(d / rel) != hsh:
                sys.exit(f'manifest mismatch {d}/{rel}')
        src = d / a.cp
        for f in src.rglob('*'):
            if f.is_file() and not f.name.startswith('budget_') and not f.name.endswith('.log'):
                dst = out / f.relative_to(src)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, dst)
        for b in src.glob('budget_*.json'):
            charged.update(json.loads(b.read_text())['charged'])
        rj = json.loads((d / 'runner_job.json').read_text())
        runners[d.name] = {'cpu': rj['cpu']['model_name'], 'run': rj['run'].get('GITHUB_RUN_ID'), 'rc': rj['rc'],
                           'wall_s': rj['wall_s']}
    (out / 'budget.json').write_text(json.dumps({'charged': charged, 'runners': runners}, indent=1,
                                                sort_keys=True) + '\n')
    rdec = 0
    if a.cp == 'cp2':
        r0 = compute(a.out_dir, 'cp2')
        for g in r0.get('rule', {}).get('cp2_rows', []):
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
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'final_verdicts', 'decisions', 'replay_decisions',
                                              'replays')}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0 checks (before the preregistration)
def ref_identity_compare(pre, ref):
    """REF re-run vs the committed B89 dev episode: M121's field-wise comparison and no fork record on either side."""
    eq = m121.identity_compare(pre, ref)
    eq['no_fork_records'] = not any(pathlib.Path(f'{x}.{s}.json').exists() for x in (pre, ref) for s in ('comb', 'fork2'))
    return eq


def arm_identity_compare(pre, ref):
    eq = m121.identity_compare(pre, ref)
    a, b = (pathlib.Path(f'{x}.comb.json') for x in (pre, ref))
    eq['comb_record'] = a.exists() and b.exists() and json.loads(a.read_text()) == json.loads(b.read_text())
    return eq


def cmd_step0(a):
    """Pins, model gates, committed-file manifests, seed scan, REF dev recount; REF identity (B89 dev 48600 / 42152 on
    S1L / S4N from M113 CP2, S3H from M117 CP2); ARM identity (M121 CP2 ARM S3N 48600 / 42152); ARM pipelines
    158990-158992 (lineage 48600); open-loop replays of the three pipeline episodes."""
    m93 = m112.apply(GROUPS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': {f: _sha256(HERE / f) for f in list(PIN_PREFIX) + list(FULL_PINS)},
           'seed_scan': seed_scan(),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'models': {c: {'path': str(model_path(c).relative_to(HERE)), 'sha256': m112.sha256(model_path(c)),
                          'committed': committed_model_sha(c)} for c in ALL_CANDS},
           'committed_manifests': {k: not m115.check_manifest(d) for k, d in ID_MANIFEST_DIRS.items()}}
    res['ref_dev_recount'] = ref_dev_recount()
    res['ref_dev_recount_ok'] = res['ref_dev_recount'] == REF_DEV_CLEARS
    res['models_ok'] = all(v['sha256'] == v['committed'] for v in res['models'].values())
    if not (res['models_ok'] and res['seed_scan']['free'] and all(res['committed_manifests'].values())
            and res['ref_dev_recount_ok']):
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
        sys.exit('checks: model gates, committed manifests, REF dev recount or seed scan failed')
    bud = m93.Budget(out / 'budget.json', CHECKS_LIMIT)
    lib = ['--library', a.library, '--resource-path', a.resource_path]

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

    def pipe_pre(g):
        return out / 'pipeline' / g / cand(ID_LINEAGE, ARM) / BOMB / str(PIPE[g])

    jobs = []
    for k, (c, st, d, seed, _) in IDENTITIES.items():
        g = group_of_sd(st, d)
        pre = out / 'identity' / k / c / BOMB / str(seed)
        if not pathlib.Path(f'{pre}.json').exists():
            m93_ = m112.apply(g, 'cp1')
            jobs.append(lambda k=f'identity_{k}', cm=m93_.episode_cmd(a, c, st, d, seed, BOMB, pre, identity=True),
                        p=pre: run(k, cm, p, EP_WORST))
    for g in GROUPS:
        st, d, _, _ = STAGES[g]
        pre = pipe_pre(g)
        if not pathlib.Path(f'{pre}.json').exists():
            m93_ = m112.apply(g, 'cp1')
            jobs.append(lambda k=f'pipeline_{g}', cm=m93_.episode_cmd(a, cand(ID_LINEAGE, ARM), st, d, PIPE[g], BOMB,
                                                                      pre, check=True), p=pre:
                        run(k, cm, p, EP_WORST))
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'checks episodes failed: {errs}')
    rjobs = []
    for g in GROUPS:
        rp = out / 'replay' / g / 'replay'
        if not pathlib.Path(f'{rp}.json').exists():
            rjobs.append(lambda k=f'replay_{g}', cm=ME + ['replay', *lib, '--episode-prefix', str(pipe_pre(g)),
                                                           '--out-prefix', str(rp)], p=rp: run(k, cm, p, EP_WORST))
    errs = m93.pool_run(rjobs, a.nproc)
    if errs:
        sys.exit(f'checks replays failed: {errs}')
    res['identity'] = {}
    for k, (c, st, d, seed, ref) in IDENTITIES.items():
        pre = out / 'identity' / k / c / BOMB / str(seed)
        eq = arm_identity_compare(pre, ref) if who_of_arm(c) == ARM else ref_identity_compare(pre, ref)
        mine = json.loads(pathlib.Path(f'{pre}.json').read_text())
        res['identity'][k] = {'ref': str(pathlib.Path(ref).relative_to(HERE)), 'equal': eq, 'pass': all(eq.values()),
                              'frames': mine['report']['frames'], 'bombs': mine['report'].get('bombs_used'),
                              'cleared': bool(mine['report'].get('cleared')), 'decisions': mine['decisions']}
    res['pipeline'] = {}
    src_tot = {'rule': 0, 'learned': 0, 'both': 0}
    for g in GROUPS:
        st, d, cap, _ = STAGES[g]
        m112.apply(g, 'cp1')
        pre = pipe_pre(g)
        e = json.loads(pathlib.Path(f'{pre}.json').read_text())
        bomb = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
        learned = json.loads(pathlib.Path(f'{pre}.learned.json').read_text())
        x = {'prefix': pre, 'ep': e, 'obs': json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text())}
        stg = m104._stage_rec(pre)
        trace = m98.read_gz(f'{pre}.trace.jsonl.gz')
        srcs = m112.bomb_sources(bomb, learned)
        for kk in src_tot:
            src_tot[kk] += srcs[kk]['confirmed']
        ok, cr = m121.comb_record_ok(x)
        res['pipeline'][g] = {
            'seed': PIPE[g], 'cap': cap, 'frames': e['report']['frames'], 'cleared': bool(e['report'].get('cleared')),
            'deaths': e['report']['deaths'], 'bombs_used': e['report'].get('bombs_used'),
            'difficulty_values': e['difficulty_values'],
            'difficulty_ok': e['difficulty_values'] == [d] and int(e['difficulty']) == d,
            'stage_ok': m104.stage_ok(stg, x['obs'], st),
            'learned_ok': learned['trace_checked'] == learned['decisions'] == e['decisions'],
            'bombs_by_source': srcs, 'comb_record_ok': ok,
            'sync_checks_ok': bool(cr and cr['sync_checks'] == len(range(0, cr['decisions'], m121.CHECK_EVERY))),
            'comb': {k: cr[k] for k in ('decisions', 'sync_checks', 'n_proj', 'n_fd2', 'decisions_with_telegraph',
                                        'n_tele_segments', 'tele_changed', 'guard_differs_from_fork2',
                                        'guard_differs_from_v1', 'overrides', 'fork2_overrides', 'v1_overrides',
                                        'fallbacks')} if cr else None,
            'override_rate': Fraction(int(e['overrides']), int(e['decisions'])),
            'mechanism': m121.mech_override_before_death(trace), 'fatal': e.get('fatal'),
            'genuine': m112.genuine(x, g) if e['report'].get('cleared') else None,
            'value': e['value20'], 'cap_ok': int(e['cap']) == cap}
    res['pipeline_bombs_confirmed'] = src_tot
    res['replay'] = {}
    for g in GROUPS:
        r = json.loads((out / 'replay' / g / 'replay.json').read_text())
        res['replay'][g] = {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths', 'won',
                                                   'bombs_used', 'bomb_steps')}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    pl = res['pipeline']
    res['pass'] = bool(res['models_ok'] and res['seed_scan']['free'] and res['ref_dev_recount_ok']
                       and all(v['pass'] for v in res['identity'].values())
                       and all(v['stage_ok'] and v['learned_ok'] and v['comb_record_ok'] and v['sync_checks_ok']
                               and v['difficulty_ok'] and v['cap_ok'] for v in pl.values())
                       and src_tot['rule'] + src_tot['both'] >= 1 and src_tot['learned'] + src_tot['both'] >= 1
                       and all(v['pass'] and v['digest_equal'] for v in res['replay'].values()))
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'pipeline_bombs_confirmed', 'ref_dev_recount')}))
    print(json.dumps({'identity': {k: v['equal'] for k, v in res['identity'].items()}, 'pipeline': pl,
                      'replay': res['replay']}, default=str, indent=1))
    return 0 if res['pass'] else 1


def cmd_cp2_launch(a):
    chk = json.loads((pathlib.Path(a.out_dir) / 'checks' / 'budget.json').read_text())['charged']
    cp1 = json.loads((pathlib.Path(a.out_dir) / 'cp1' / 'budget.json').read_text())['charged']
    rows = json.loads((pathlib.Path(a.out_dir) / 'cp1.json').read_text())['rule']['cp2_rows']
    by = {p: {} for p in PARENTS}
    for k, v in cp1.items():                    # key = f'{group}_{cand}_{seed}'
        g, rest = k.split('_', 1)
        c = rest.rsplit('_', 1)[0]
        if who_of_arm(c) == ARM:
            by[lineage_of(c)][g] = by[lineage_of(c)].get(g, 0) + int(v)
    used = sum(chk.values()) + sum(cp1.values())
    ok, stop, proj, worst = cp2_launch(used, by, rows)
    print(json.dumps({'ok': ok, 'per_job_stop': stop, 'job_worst': worst, 'used_so_far': used, 'cp2_rows': rows,
                      'arm_cp1_by_row': by, 'projection': {str(k): str(v) for k, v in proj.items()}}, indent=1))
    return 0 if ok else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name, stop in (('m137-cp1', CP1_JOB_STOP), ('m137-cp2', CP2_JOB_LINE)):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=stop)
    s = sub.add_parser('step0')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    for name in ('collect', 'recompute'):
        s = sub.add_parser(name)
        s.add_argument('--cp', required=True, choices=['cp1', 'cp2'])
        s.add_argument('--out-dir', default=str(OUT_DIR))
        if name == 'collect':
            s.add_argument('--library', required=True)
            s.add_argument('--resource-path', required=True)
            s.add_argument('--results-dir', default=str(RESULTS))
    s = sub.add_parser('cp2-launch')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return m112.cmd_replay(a)
    if a.mode in ('m137-cp1', 'm137-cp2'):
        return cmd_runner(a, a.mode.split('-')[1])
    if a.mode == 'step0':
        return cmd_step0(a)
    if a.mode == 'collect':
        return cmd_collect(a)
    if a.mode == 'cp2-launch':
        return cmd_cp2_launch(a)
    if a.mode == 'recompute':
        r = compute(a.out_dir, a.cp)
        prev = json.loads((pathlib.Path(a.out_dir) / f'{a.cp}.json').read_text())
        same = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), default=str,
                                                                                  sort_keys=True)
                   for k in ('rule', 'final_verdicts'))
        print(json.dumps({'verdict': r.get('verdict'), f'{a.cp}_reproduced': same}, default=str))
        return 0 if same else 1
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    return 1


if __name__ == '__main__':
    sys.exit(main())
