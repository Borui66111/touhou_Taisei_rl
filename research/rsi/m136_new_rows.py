#!/usr/bin/env python3
"""M136 (lane B, LONG, eval only): first capabilities on never-evaluated rows -- Stage 2 Hard, Stage 4 Hard, Stage 5
Normal (30k) -- and the Stage 1 Hard dev row, with two unchanged pinned stacks.

Brief claude/taisei-rsi-worker-brief-20261214-f.md, lane B, M136 (supervisor Cycle 95). Criteria below are the brief's,
verbatim in substance (see choose_stack / row_cp1 / cp1_rule / row_cp2 / final_verdicts).
H136: the existing verified stacks already clear stage/difficulty rows that were never evaluated: Stage 2 Hard, Stage 4
  Hard, Stage 5 Normal (first capability = >= 3/48 genuine dev clears), and the with-Bombs stack beats the Stage 1 Hard
  dev row (best dev today: learned-only HN-107 26/48, M110).

THIN WRAPPER, no pinned file edited, no episode / replay / learned-request / fork code copied (M132's pattern):
  * Base harness = the pinned M112 driver (m112_b89_combo.py 4f580ac7...: the pinned M98 child -> M93 child, M97
    read-only observer, tti_shield_bomb BombGuard(ExtGuard h 30 fallback) + make_bomb_env, M104 stage observer, M105
    30k rebinds). M121 rebinds M112's module names at import; this file snapshots M112's namespace right after importing
    it, imports M121 (pins checked), restores the snapshot and rebinds M112 for M136 only (`bind`) -- M123 / M132.
  * K1 = B89-COMBO = M112's own B89 child exactly as in M113 / M117 (m113 11552eb2..., m117 af9fcfd1...): cand
    m106_bomb_of_<p> (M106 ARM-B index-89, sha pinned in M112 AND the M106 runner manifest) + S30F (v1 fork) + pinned
    M98 rule + M112's learned-request layer (own skill head unforced). Child sequence = M112's cmd_episode for B89:
    M104 stage observer, m112.install_learned, m98 child. No fork wrapper. Records <prefix>.learned.json / .stage.json.
  * K2 = M121 ARM exactly (as in M121 / M132): cand m136_comb_of_<p> -> the LATE-107 model (m115.model_path /
    committed_model_sha of m111_late_of_<p>: M115's pinned LATE sha AND the M111 runner manifest) + M112's learned layer
    + m121_combined_fork.install_comb(prefix, True) (pinned 4c46d14c..., imported; it pins tti_fork_comb 6711c4e3...,
    tti_fork2 3e2597d1..., tti_fork_tele 93599bb2...), after the M104 stage observer, then the pinned M98 child.
    Records <prefix>.comb.json / .learned.json / .stage.json.
  * Lineages 48500 / 48600 / 48700 for both stacks.
Rows (deterministic, wall mask on, Bombs allowed; value = cap if genuinely cleared else alive frames):
  s2h = Stage 2 Hard (difficulty 3) 20k, val 166000-166007;  s4h = Stage 4 Hard (3) 20k, val 166100-166107;
  s5n = Stage 5 Normal (2) 30k, val 166200-166207;           s1h = Stage 1 Hard (3) 20k, val 166300-166307;
  x 3 lineages x 2 stacks = 192 CP1 episodes. Pipelines 166990 (S2H) / 166991 (S4H) / 166992 (S5N) / 166993 (S1H),
  lineage 48600, both stacks (step 0 only, never counted). Dev 42152-42167 only in CP2, only for rows opened by the CP1
  gate (cp2_rows), chosen stack only. Identity-only groups s4n (Stage 4 Normal, 20k) and s5e (Stage 5 Easy, 30k), no
  seeds. Sealed never. Lane B block 166000-166999 only (scanned before the preregistration).
Genuine clear = M112's genuine (pinned m98.genuine at 20k / M105's genuine30 at 30k: M97's native checks -- report
  cleared, stage_clear 1, game_over 0, practice 0, continues 0, frame < cap, unexplained-invulnerable 0; Bombs allowed;
  difficulty values == [d] at reset and every step) AND M104's stage check (stage values == [stage] at reset and every
  step, final stage_id == stage).
STEP 0 CHECKS (<= 350,000 decisions, fail closed; before the preregistration):
  seed scan 166000-166999; K1 identity: recompute committed M113 CP2 B89 S4N 48600 / 42152 -> equal on every field
  (report, decisions, value, cap, seed, stage, model sha, difficulty, guard rows, overrides, fallbacks, mechanism, trace,
  shield, Bomb / learned / M97 / stage records; no comb record); K2 identity: recompute committed M121 CP2 ARM S5E
  48600 / 42152 -> equal on every field incl. the comb record; pipelines 166990-166993 on each row with both stacks
  (stage + difficulty at every step, learned trace check, K2 comb record + v1 recompute sync checks; pooled >= 1
  confirmed rule Bomb and >= 1 confirmed learned Bomb); open-loop replays of the four K2 pipeline episodes digest-equal
  (K1's replay path is the same m112.cmd_replay; the CP2 replay re-checks the chosen stack).
CRITERIA (brief 2026-12-14-f, M136, verbatim in substance):
  CP1 (val; 192 eps; both stacks): per row, chosen stack = more genuine val clears; tie -> higher mean value (value = cap
    if cleared else alive frames); tie again -> K1. A row OPENS iff: S2H / S4H / S5N: chosen stack genuine val clears
    >= 1 of 24; S1H: chosen stack genuine val clears >= 14 of 24. A row with 0 val clears in both stacks (S1H: < 10) is
    closed -> FALSIFIED for that row. Rows in between (S1H 10-13) are INDETERMINATE and stop. Self-continue to CP2 iff
    >= 1 row opens and all reported clears are genuine (else stop and wake the supervisor). The stack choice is fixed
    from val and written into the CP1 measurement before any dev episode.
    Disclosed reading (brief: "INDETERMINATE and stop"; "wake the supervisor at CP1 if any row is INDETERMINATE or no
    row opens"): any INDETERMINATE row also stops the session at CP1 (no self-continue; the CP1 measurement is
    review_required) -- CP2 then needs the supervisor: an experiment_plan 'M136 Amendment A' citing the CP1 measurement
    opens CP2 for the CP1-open rows with the CP1 stack choice (criteria unchanged).
  CP2 (dev; chosen stack only; open rows only; 48 eps per row):
    S2H / S4H / S5N: SUPPORTED (first capability on the row) iff >= 3/48 genuine dev clears AND the lowest-seed clear
      replays open-loop digest-equal AND every reported clear is genuine. FALSIFIED for the row iff <= 2/48.
    S1H: SUPPORTED iff >= 29/48 genuine dev clears (best dev today 26/48 + 3) AND replay digest-equal AND all genuine;
      FALSIFIED iff <= 26/48.
    Otherwise INDETERMINATE. H136 SUPPORTED iff any row SUPPORTED (claims are per row); FALSIFIED iff every row
    FALSIFIED; else INDETERMINATE.
  One measurement event per CP; one result event for M136 carrying the per-row verdicts.
REPORT ONLY: deaths, Bombs (rule / learned / both), stock at death and boss-phase of life losses, per-lineage clears, the
  other stack's val numbers, override rate, comb-record shares.
BUDGET (brief): <= 6.0M decisions, hard stop 7.2M; jobs <= 330 min; <= 2 worker runs. Checks <= 350,000; CP1 3 jobs x
  1,441,000 (64 eps worst 1,440,960); CP2 launched only if used + 3 x per-job stop + replay reserve (one worst episode
  per open row) <= 7.2M, per-job stop = min(the job's worst, (7.2M - used - reserve) // 3) AND each lineage's projection
  2 x (its CP1 decisions on the CP2 (row, chosen stack) pairs) x 1.05 <= the per-job stop; else stop for the supervisor.
Modes: episode / replay (children), step0, m136-cp1 / m136-cp2 (runner entries), cp2-launch, collect, recompute,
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
             'm115_late_combo.py': '6ac5d535944b2bdec41a9f130e66684beb6c16e58b4d39251d526ac2fd3cd20f',
             'm121_combined_fork.py': '4c46d14c87d8407984aa821f900fffe9858f284f86affa6a48c60a9801f3b695',
             'tti_fork_comb.py': '6711c4e340bf6a3aa1b9b9cd05df2ff610b42ea9df8c155282c3cf8c6f737896',
             'tti_fork2.py': '3e2597d1986a0f2e95c25d615ed34ac25948229321bcb77672843ede0ff420f9',
             'tti_fork_tele.py': '93599bb2b29c3b9fe9daff5bdf6c8818a82cfad19b72fe202a6ae5420c6faa6b'}
PIN_PREFIX = {'tti_shield_ext.py': '4690b012', 'oracle_lookahead.py': '558d2791', 'tti_shield_bomb.py': 'c3c14a5b',
              'm98_shield_bomb.py': 'f40ef906', 'm113_b89_frontier.py': '11552eb2', 'm117_s3h_confirm.py': 'af9fcfd1',
              'm132_old_rows.py': '22fe5a86'}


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
        raise SystemExit(f'M136 pins differ: {bad}')


check_pins()
import m112_b89_combo as m112  # noqa: E402  (pinned)

_PRISTINE = dict(vars(m112))               # M112's own module namespace, before M121 / M119 rebind it at import
import m121_combined_fork as m121  # noqa: E402  (pinned; binds M112 for M121 at import -- undone by _restore)

m98, m104, m105, m115 = m112.m98, m112.m104, m112.m105, m121.m115
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M136', 'M136 preregistration', 'M136 CP1', 'M136 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm136_new_rows_20261214'
RESULTS = _PRISTINE['RESULTS']
PARENTS = list(_PRISTINE['PARENTS'])
K1, K2 = 'b89', 'comb'
WHO = (K1, K2)
BOMB = _PRISTINE['BOMB']
EASY, NORMAL, HARD = 1, 2, 3
CAP20, CAP30 = _PRISTINE['CAP20'], _PRISTINE['CAP30']
EPW = dict(_PRISTINE['EP_WORST'])                           # {20k: 20,015, 30k: 30,015}
STAGES = {'s2h': (2, HARD, CAP20, list(range(166000, 166008))),
          's4h': (4, HARD, CAP20, list(range(166100, 166108))),
          's5n': (5, NORMAL, CAP30, list(range(166200, 166208))),
          's1h': (1, HARD, CAP20, list(range(166300, 166308))),
          's4n': (4, NORMAL, CAP20, []),                  # identity-only (K1 vs committed M113 CP2 B89 S4N)
          's5e': (5, EASY, CAP30, [])}                    # identity-only (K2 vs committed M121 CP2 ARM S5E)
GROUPS = ('s2h', 's4h', 's5n', 's1h')
NEW_ROWS = ('s2h', 's4h', 's5n')
DEV_SEEDS = list(range(42152, 42168))
PIPELINE_SEEDS = [166990, 166991, 166992, 166993]
PIPE = {'s2h': 166990, 's4h': 166991, 's5n': 166992, 's1h': 166993}
SCAN_BLOCK = (166000, 166999)
LANE_B = (166000, 166999)                  # brief 2026-12-14-f: lane B 166000-166999 only
SEALED = set(range(43000, 43100))
USED = [(104000, 109999), (120000, 165999), (42152, 42167), (43000, 43099)]
# seed-scan text hits that are NOT seeds (checked by event id, value AND the dotted metrics key that holds it; disclosed):
# T-295 (M92 CP1) metrics.train_s3_decisions_k_ge_10000 = 166704 decisions, not a seed (166704 is not used here).
TEXT_NOT_SEED = {('T-20261128-295', 166704): 'train_s3_decisions_k_ge_10000'}
M113_CP2, M121_CP2 = RESULTS / 'm113-cp2-20261212', RESULTS / 'm121-cp2-20261213'
ID_LINEAGE, ID_SEED = 48600, 42152


def epw(g):
    return EPW[STAGES[g][2]]


def cand(p, who):
    return {K1: f'm106_bomb_of_{p}', K2: f'm136_comb_of_{p}'}[who]


IDENTITIES = {
    'k1_s4n': (cand(ID_LINEAGE, K1), 4, NORMAL, ID_SEED,
               M113_CP2 / f'cp2-{ID_LINEAGE}' / 'cp2' / 's4n' / cand(ID_LINEAGE, K1) / BOMB / str(ID_SEED)),
    'k2_s5e': (cand(ID_LINEAGE, K2), 5, EASY, ID_SEED,
               M121_CP2 / f'cp2-{ID_LINEAGE}' / 'cp2' / 's5e' / f'm121_comb_of_{ID_LINEAGE}' / BOMB / str(ID_SEED))}
ID_MANIFEST_DIRS = {'k1_s4n': M113_CP2 / f'cp2-{ID_LINEAGE}', 'k2_s5e': M121_CP2 / f'cp2-{ID_LINEAGE}'}
CHECKS_LIMIT = 350_000
CP1_JOB_WORST = 2 * sum(len(STAGES[g][3]) * epw(g) for g in GROUPS)                    # 1,440,960
CP1_JOB_STOP = 1_441_000
CP2_JOB_LINE = len(DEV_SEEDS) * sum(epw(g) for g in GROUPS)                            # 1,440,960 (all rows open)
REPLAY_RESERVE_ALL = sum(epw(g) for g in GROUPS)                                       # 90,060
BUDGET, TOTAL_HARD_STOP = 6_000_000, 7_200_000
CP2_PROJECTION_MARGIN = Fraction(105, 100)
JOBS = {'cp1': 'm136-cp1-20261214', 'cp2': 'm136-cp2-20261214'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-14-f)
OPEN_NEW, OPEN_S1H, FALSIFY_S1H_BELOW = 1, 14, 10
CP2_NEW_SUPPORT, CP2_NEW_FALSIFY_MAX = 3, 2
CP2_S1H_SUPPORT, CP2_S1H_FALSIFY_MAX = 29, 26


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of_arm(c):
    c = str(c)
    for w, pre in ((K1, 'm106_bomb_of_'), (K2, 'm136_comb_of_')):
        if c.startswith(pre):
            return w
    raise ValueError(f'not an M136 candidate: {c}')


def lineage_of(c):
    return int(str(c).rsplit('_', 1)[1])


def model_path(c):
    if who_of_arm(c) == K1:
        return _PRISTINE['model_path'](c)                  # M112's B89 gate: M106 ARM-B index-89
    return m115.model_path(f'm111_late_of_{lineage_of(c)}')


def committed_model_sha(c):
    if who_of_arm(c) == K1:
        return _PRISTINE['committed_model_sha'](c)
    return m115.committed_model_sha(f'm111_late_of_{lineage_of(c)}')


def _m112_who(c):
    """M112's view: both stacks are learned-Bomb arms (learned layer installed, learned record required)."""
    who_of_arm(c)
    return _PRISTINE['B89']


# ------------------------------------------------------------------ ledger gates (tested)
def _cites(e, eid):
    return eid in list(e.get('parent_ids') or []) + list((e.get('metrics') or {}).get('cites') or [])


def cp2_rows(events):
    """{row: chosen stack} opened for CP2 by the first M136 CP1 measurement event: if its status is 'succeeded'
    (preregistered self-continue), or if an experiment_plan 'M136 Amendment A' citing it follows (supervisor). Else {}."""
    for i, e in enumerate(events):
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) \
                and m.get('task') == TASK_ID and m.get('checkpoint') == 'CP1':
            ok = e.get('status') == 'succeeded' or any(
                x.get('kind') == 'experiment_plan' and str(x.get('intervention', '')).startswith(AMEND_A_MARK)
                and _cites(x, e['event_id']) for x in events[i + 1:])
            if not ok:
                return {}
            ch = m.get('chosen_stack') or {}
            return {g: ch[g] for g in (m.get('cp2_rows') or []) if g in GROUPS and ch.get(g) in WHO}
    return {}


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
        return seed == PIPE[group] and not a.dev and lineage_of(a.cand) == ID_LINEAGE
    evs = m112._events() if events is None else events
    if m112.prereg_id(evs) is None:
        return False
    if a.dev:
        return seed in DEV_SEEDS and cp2_rows(evs).get(group) == w
    return seed in STAGES[group][3]


# ------------------------------------------------------------------ binding
def _restore():
    """M112's module namespace exactly as it was right after its own import (undoes M121's / M119's bindings)."""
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
                     PIPELINE_SEEDS=PIPELINE_SEEDS, SCAN_BLOCK=SCAN_BLOCK, LANE_B=LANE_B, USED=USED,
                     IDENTITIES=IDENTITIES, JOBS=JOBS, ME=list(ME), STEP0_LIMIT=CHECKS_LIMIT,
                     CP1_JOB_WORST=CP1_JOB_WORST, CP1_JOB_STOP=CP1_JOB_STOP, CP2_JOB_WORST=CP2_JOB_LINE,
                     CP2_JOB_STOP_A=CP2_JOB_LINE, REPLAY_RESERVE=REPLAY_RESERVE_ALL, BUDGET=BUDGET,
                     TOTAL_HARD_STOP=TOTAL_HARD_STOP, CP2_PROJECTION_MARGIN=CP2_PROJECTION_MARGIN, WHO=WHO,
                     ALL_CANDS=list(ALL_CANDS), cand=cand, who_of=_m112_who, lineage_of=lineage_of,
                     model_path=model_path, committed_model_sha=committed_model_sha, seed_allowed=seed_allowed,
                     seed_scan=seed_scan).items():
        setattr(m112, k, v)
    return m112


# ------------------------------------------------------------------ pure rules (tested)
def mean(xs):
    xs = list(xs)
    return Fraction(sum(xs), len(xs))


def choose_stack(clears, means):
    """clears / means = {K1: .., K2: ..} on val -> the chosen stack: more genuine val clears; tie -> higher mean value;
    tie again -> K1."""
    if clears[K1] != clears[K2]:
        return K1 if clears[K1] > clears[K2] else K2
    if means[K1] != means[K2]:
        return K1 if means[K1] > means[K2] else K2
    return K1


def row_cp1(g, clears, means):
    """One row at CP1 -> {'chosen', 'chosen_clears', 'verdict' OPEN / FALSIFIED / INDETERMINATE}."""
    ch = choose_stack(clears, means)
    n = int(clears[ch])
    if g == 's1h':
        v = 'OPEN' if n >= OPEN_S1H else 'FALSIFIED' if n < FALSIFY_S1H_BELOW else 'INDETERMINATE'
    else:
        v = 'OPEN' if n >= OPEN_NEW else 'FALSIFIED'      # n == 0 <=> 0 val clears in both stacks
    return {'chosen': ch, 'chosen_clears': n, 'clears': {w: int(clears[w]) for w in WHO},
            'means': {w: means[w] for w in WHO}, 'verdict': v}


def cp1_rule(clears, means, all_clears_genuine):
    """clears / means = {row: {K1: .., K2: ..}} (genuine val clears of 24; mean value)."""
    rows = {g: row_cp1(g, clears[g], means[g]) for g in GROUPS}
    opened = [g for g in GROUPS if rows[g]['verdict'] == 'OPEN']
    indet = [g for g in GROUPS if rows[g]['verdict'] == 'INDETERMINATE']
    gen = bool(all_clears_genuine)
    self_continue = bool(opened and gen and not indet)
    if self_continue:
        verdict = 'OPEN_CP2'
    elif opened:
        verdict = 'OPEN_STOP_REVIEW'                         # open rows, but an INDETERMINATE row or a non-genuine clear
    elif all(r['verdict'] == 'FALSIFIED' for r in rows.values()):
        verdict = 'FALSIFIED'
    else:
        verdict = 'NO_ROW_OPENS'
    return {'rows': rows, 'cp2_rows': opened, 'chosen_stack': {g: rows[g]['chosen'] for g in GROUPS},
            'closed_row_verdicts': {g: rows[g]['verdict'] for g in GROUPS if g not in opened},
            'indeterminate_rows': indet, 'all_reported_clears_genuine': gen, 'integrity_stop': not gen,
            'self_continue': self_continue, 'verdict': verdict,
            'thresholds': {'open_new_rows_min_clears': OPEN_NEW, 'open_s1h_min_clears': OPEN_S1H,
                           'falsify_s1h_below': FALSIFY_S1H_BELOW}}


def row_cp2(g, n, all_genuine, replay_ok):
    """One opened row at CP2 (48 dev episodes of the chosen stack)."""
    sup, fal = (CP2_S1H_SUPPORT, CP2_S1H_FALSIFY_MAX) if g == 's1h' else (CP2_NEW_SUPPORT, CP2_NEW_FALSIFY_MAX)
    cond = {'clears': int(n) >= sup, 'lowest_clear_replay': bool(replay_ok), 'all_clears_genuine': bool(all_genuine)}
    v = 'SUPPORTED' if all(cond.values()) else 'FALSIFIED' if int(n) <= fal else 'INDETERMINATE'
    return {'genuine_clears': int(n), 'conditions': cond, 'verdict': v,
            'thresholds': {'supported_min': sup, 'falsified_max': fal}}


def final_verdicts(cp1, cp2_by_row):
    """Per-row M136 verdicts (CP1-closed rows keep their CP1 verdict; opened rows take their CP2 verdict, INCOMPLETE if
    missing) and H136: SUPPORTED iff any row SUPPORTED; FALSIFIED iff every row FALSIFIED; else INDETERMINATE."""
    rows = {}
    for g in GROUPS:
        if g in cp1['closed_row_verdicts']:
            rows[g] = cp1['closed_row_verdicts'][g]
        else:
            rows[g] = (cp2_by_row.get(g) or {}).get('verdict', 'INCOMPLETE')
    vals = list(rows.values())
    h = 'SUPPORTED' if 'SUPPORTED' in vals else 'FALSIFIED' if all(v == 'FALSIFIED' for v in vals) else \
        'INCOMPLETE' if 'INCOMPLETE' in vals else 'INDETERMINATE'
    return {'rows': rows, 'H136': h,
            'first_capability_rows': [g for g in NEW_ROWS if rows[g] == 'SUPPORTED'],
            's1h_supported': rows['s1h'] == 'SUPPORTED'}


def cp2_job_specs(rows):
    """[(row, chosen stack)] run on dev per lineage job, in GROUPS order."""
    return [(g, rows[g]) for g in GROUPS if g in rows]


def cp2_launch(used_so_far, cp1_by_pair, rows):
    """-> (ok, per-job stop, projections, job worst). cp1_by_pair = {lineage: {(row, stack): CP1 decisions}}. stop =
    min(job worst, (7.2M - used - reserve) // 3), reserve = one worst episode per open row; ok iff stop > 0,
    used + 3 x stop + reserve <= 7.2M and every lineage's projection 2 x (its CP1 decisions on the CP2 pairs) x 1.05
    <= stop."""
    pairs = cp2_job_specs(rows)
    worst = len(DEV_SEEDS) * sum(epw(g) for g, _ in pairs)
    reserve = sum(epw(g) for g, _ in pairs)
    stop = min(worst, (TOTAL_HARD_STOP - int(used_so_far) - reserve) // 3)
    proj = {p: 2 * Fraction(sum(int(d.get(k, 0)) for k in pairs)) * CP2_PROJECTION_MARGIN
            for p, d in cp1_by_pair.items()}
    ok = bool(pairs) and stop > 0 and int(used_so_far) + 3 * stop + reserve <= TOTAL_HARD_STOP and \
        all(x <= stop for x in proj.values())
    return bool(ok), int(stop), proj, worst


# ------------------------------------------------------------------ seed scan (M132's rule, lane B block)
def _dotted(d, key):
    for k in key.split('.'):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def seed_scan(block=SCAN_BLOCK):
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m136_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m136-')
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
            'in_lane_b': LANE_B[0] <= lo and hi <= LANE_B[1],
            'free': not hits and not lh and not txt and not uo and LANE_B[0] <= lo and hi <= LANE_B[1]}


bind()   # every process (runner, children) rebinds M112 for M136 before use (after M121's import-time bind)


# ------------------------------------------------------------------ children
def cmd_episode(argv):
    """M112's child sequence (apply, seed gate, M104 stage observer, learned layer, m98 child). K1 = M112's B89 child
    unchanged (no fork wrapper). K2 = M121's ARM child: + M121's install_comb."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M136: no forced Bomb steps')
    who = who_of_arm(a.cand)
    bind()
    g = group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M136: S2H / S4H / S5N / S1H (+ identity-only S4N / S5E) only')
    m112.apply(g, 'cp2' if a.dev else 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M136 episode: seed / model / gate refused')
    m104.install_stage_obs(a.stage)
    m112.install_learned(a.out_prefix)
    if who == K2:
        m121.install_comb(a.out_prefix, True)
    return m98.cmd_episode(argv)


# ------------------------------------------------------------------ runner
def run_specs(cp, p, rows=None):
    """Seed-major queue [(group, cand, stage, diff, seed, dev, worst)]: CP1 = for each seed index, for each row, K1 then
    K2; CP2 = dev, cp2_job_specs(rows) per seed."""
    out = []
    if cp == 'cp1':
        for i in range(8):
            for g in GROUPS:
                st, d, _, seeds = STAGES[g]
                out += [(g, cand(p, w), st, d, seeds[i], False, epw(g)) for w in WHO]
        return out
    pairs = cp2_job_specs(rows or {})
    for x in DEV_SEEDS:
        for g, w in pairs:
            st, d, _, _ = STAGES[g]
            out.append((g, cand(p, w), st, d, x, True, epw(g)))
    return out


def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


def cmd_runner(a, cp):
    m93 = m112.apply(GROUPS[0], cp)
    evs = m112._events()
    if m112.prereg_id(evs) is None:
        sys.exit('M136 needs its preregistration in the ledger')
    if not checks_passed():
        sys.exit('M136 needs passing step-0 checks (checks/checks.json)')
    rows = cp2_rows(evs)
    if cp == 'cp2' and not rows:
        sys.exit('M136 CP2 needs a succeeded M136 CP1 measurement event with cp2_rows (or Amendment A)')
    p = int(a.parent)
    if p not in PARENTS:
        sys.exit('unknown lineage')
    line = CP1_JOB_STOP if cp == 'cp1' else len(DEV_SEEDS) * sum(epw(g) for g, _ in cp2_job_specs(rows))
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


# ------------------------------------------------------------------ compute
def _check_records(eps):
    for x in eps:
        has_comb = pathlib.Path(f"{x['prefix']}.comb.json").exists()
        if x['who'] == K2:
            ok, r = m121.comb_record_ok(x)
            if not ok:
                raise RuntimeError(f"comb-record integrity failure in {x['prefix']}")
            x['comb'] = r
        elif has_comb or pathlib.Path(f"{x['prefix']}.fork2.json").exists():
            raise RuntimeError(f"K1 episode with a fork record in {x['prefix']}")


def load(out_dir, cp, rows=None):
    """{group: [episodes]} (None if any is missing). CP1: both stacks, every row. CP2: opened rows, chosen stack."""
    if cp == 'cp1':
        eps = m112.load(out_dir, 'cp1')
        if eps is None:
            return None
    else:
        eps = {}
        for g, w in cp2_job_specs(rows or {}):
            with m115.rebound(GROUPS=(g,), ALL_CANDS=[cand(p, w) for p in PARENTS]):
                own = m112.load(out_dir, 'cp2')
            if own is None:
                return None
            eps[g] = own[g]
    for g in eps:
        for x in eps[g]:
            x['who'] = who_of_arm(x['cand'])
        _check_records(eps[g])
    return eps


FATAL_KEYS = ('bullet_only', 'laser_proximate', 'both', 'neither')


def mech_group(eps):
    """Report-only mechanism of one stack on one row (per lineage and pooled)."""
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


def _replay_ok(out_dir, g, w, low):
    rp = pathlib.Path(out_dir) / f'replay_{w}_{g}' / 'replay.json'
    rj = json.loads(rp.read_text()) if rp.exists() else None
    ok = bool(rj and rj.get('pass') and low is not None and rj.get('digest_equal')
              and [int(rj['seed']), lineage_of(rj['cand'])] == low and who_of_arm(rj['cand']) == w)
    return {'lowest_clear': low, 'replayed': rj is not None, 'ok': ok, 'steps': None if rj is None else rj['steps'],
            'digest_equal': None if rj is None else rj.get('digest_equal')}


def compute(out_dir, cp, rows=None):
    if cp == 'cp2' and rows is None:
        r1 = json.loads((pathlib.Path(out_dir) / 'cp1.json').read_text())['rule']
        rows = {g: r1['chosen_stack'][g] for g in r1['cp2_rows']}
    eps = load(out_dir, cp, rows)
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    rep, mech, all_gen = {}, {}, True
    for g in eps:
        m112.apply(g, cp)
        ws = WHO if cp == 'cp1' else (rows[g],)
        rep[g] = {w: m112.arm_report([x for x in eps[g] if x['who'] == w], g) for w in ws}
        all_gen = all_gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in ws)
        mech[g] = {w: mech_group([x for x in eps[g] if x['who'] == w]) for w in ws}
    out = {'report': rep, 'all_reported_clears_genuine': all_gen, 'mechanism': mech}
    if cp == 'cp1':
        c = {g: {w: rep[g][w]['genuine_clears'] for w in WHO} for g in GROUPS}
        mv = {g: {w: rep[g][w]['mean_value'] for w in WHO} for g in GROUPS}
        out['genuine_clears'] = c
        out['rule'] = cp1_rule(c, mv, all_gen)
        out['verdict'] = out['rule']['verdict']
    else:
        rr, st = {}, {}
        for g in eps:
            w = rows[g]
            rr[g] = _replay_ok(out_dir, g, w, rep[g][w]['lowest_clear'])
            st[g] = row_cp2(g, rep[g][w]['genuine_clears'],
                            rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'], rr[g]['ok'])
            st[g]['stack'] = w
        out['replays'] = rr
        out['rule'] = {'rows': st, 'cp2_rows': list(rows), 'chosen_stack': dict(rows)}
        cp1 = json.loads((pathlib.Path(out_dir) / 'cp1.json').read_text())['rule']
        out['final_verdicts'] = final_verdicts(cp1, st)
        out['verdict'] = out['final_verdicts']
    b = pathlib.Path(out_dir) / cp / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def cmd_collect(a):
    """Copy committed runner outputs (manifests checked) into OUT_DIR/<cp>; CP2: replay the lowest-seed genuine dev clear
    of every opened row (chosen stack) in a fresh process; write <cp>.json."""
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
        rows = r0.get('rule', {}).get('chosen_stack', {})
        for g, w in rows.items():
            low = r0['report'][g][w]['lowest_clear']
            rd = pathlib.Path(a.out_dir) / f'replay_{w}_{g}'
            if low is None or (rd / 'replay.json').exists():
                continue
            pre = out / g / cand(low[1], w) / BOMB / str(low[0])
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
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'decisions', 'replay_decisions', 'replays')},
                     default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0 checks (before the preregistration)
def k1_identity_compare(pre, ref):
    """K1 re-run vs the committed M113 CP2 B89 episode: M121's field-wise comparison (report, decisions, value, cap,
    seed, stage, model sha, difficulty, guard rows, overrides, fallbacks, mechanism, trace, shield, Bomb / learned / M97
    / stage records) and no fork record on either side."""
    eq = m121.identity_compare(pre, ref)
    eq['no_fork_records'] = not any(pathlib.Path(f'{x}.{s}.json').exists() for x in (pre, ref) for s in ('comb', 'fork2'))
    return eq


def k2_identity_compare(pre, ref):
    eq = m121.identity_compare(pre, ref)
    a, b = (pathlib.Path(f'{x}.comb.json') for x in (pre, ref))
    eq['comb_record'] = a.exists() and b.exists() and json.loads(a.read_text()) == json.loads(b.read_text())
    return eq


def cmd_step0(a):
    """Pins, model gates, committed-file manifests, seed scan; K1 identity (M113 CP2 B89 S4N 48600 / 42152); K2 identity
    (M121 CP2 ARM S5E 48600 / 42152); pipelines 166990-166993 (both stacks, lineage 48600); open-loop replays of the
    four K2 pipeline episodes."""
    m93 = m112.apply(GROUPS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': {f: _sha256(HERE / f) for f in list(PIN_PREFIX) + list(FULL_PINS)},
           'seed_scan': seed_scan(),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'models': {c: {'path': str(model_path(c).relative_to(HERE)), 'sha256': m112.sha256(model_path(c)),
                          'committed': committed_model_sha(c)} for c in ALL_CANDS},
           'committed_manifests': {k: not m115.check_manifest(d) for k, d in ID_MANIFEST_DIRS.items()}}
    res['models_ok'] = all(v['sha256'] == v['committed'] for v in res['models'].values())
    if not (res['models_ok'] and res['seed_scan']['free'] and all(res['committed_manifests'].values())):
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
        sys.exit('checks: model gates, committed manifests or seed scan failed')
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

    def pipe_pre(g, w):
        return out / 'pipeline' / g / cand(ID_LINEAGE, w) / BOMB / str(PIPE[g])

    jobs = []
    for k, (c, st, d, seed, _) in IDENTITIES.items():
        g = group_of_sd(st, d)
        pre = out / 'identity' / k / c / BOMB / str(seed)
        if not pathlib.Path(f'{pre}.json').exists():
            m93_ = m112.apply(g, 'cp1')
            jobs.append(lambda k=f'identity_{k}', cm=m93_.episode_cmd(a, c, st, d, seed, BOMB, pre, identity=True),
                        p=pre, wst=epw(g): run(k, cm, p, wst))
    for g in GROUPS:
        st, d, _, _ = STAGES[g]
        for w in (K2, K1):
            pre = pipe_pre(g, w)
            if not pathlib.Path(f'{pre}.json').exists():
                m93_ = m112.apply(g, 'cp1')
                jobs.append(lambda k=f'pipeline_{g}_{w}', cm=m93_.episode_cmd(a, cand(ID_LINEAGE, w), st, d, PIPE[g],
                                                                              BOMB, pre, check=True),
                            p=pre, wst=epw(g): run(k, cm, p, wst))
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'checks episodes failed: {errs}')
    rjobs = []
    for g in GROUPS:
        rp = out / 'replay' / g / 'replay'
        if not pathlib.Path(f'{rp}.json').exists():
            rjobs.append(lambda k=f'replay_{g}', cm=ME + ['replay', *lib, '--episode-prefix', str(pipe_pre(g, K2)),
                                                           '--out-prefix', str(rp)], p=rp, wst=epw(g):
                         run(k, cm, p, wst))
    errs = m93.pool_run(rjobs, a.nproc)
    if errs:
        sys.exit(f'checks replays failed: {errs}')
    res['identity'] = {}
    for k, (c, st, d, seed, ref) in IDENTITIES.items():
        pre = out / 'identity' / k / c / BOMB / str(seed)
        eq = k2_identity_compare(pre, ref) if who_of_arm(c) == K2 else k1_identity_compare(pre, ref)
        mine = json.loads(pathlib.Path(f'{pre}.json').read_text())
        res['identity'][k] = {'ref': str(pathlib.Path(ref).relative_to(HERE)), 'equal': eq, 'pass': all(eq.values()),
                              'frames': mine['report']['frames'], 'bombs': mine['report'].get('bombs_used'),
                              'cleared': bool(mine['report'].get('cleared')), 'decisions': mine['decisions']}
    res['pipeline'] = {}
    src_tot = {'rule': 0, 'learned': 0, 'both': 0}
    for g in GROUPS:
        st, d, cap, _ = STAGES[g]
        m112.apply(g, 'cp1')
        for w in WHO:
            pre = pipe_pre(g, w)
            e = json.loads(pathlib.Path(f'{pre}.json').read_text())
            bomb = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
            learned = json.loads(pathlib.Path(f'{pre}.learned.json').read_text())
            x = {'prefix': pre, 'ep': e, 'obs': json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text())}
            stg = m104._stage_rec(pre)
            trace = m98.read_gz(f'{pre}.trace.jsonl.gz')
            srcs = m112.bomb_sources(bomb, learned)
            for kk in src_tot:
                src_tot[kk] += srcs[kk]['confirmed']
            r = {'seed': PIPE[g], 'cap': cap, 'frames': e['report']['frames'],
                 'cleared': bool(e['report'].get('cleared')), 'deaths': e['report']['deaths'],
                 'bombs_used': e['report'].get('bombs_used'), 'difficulty_values': e['difficulty_values'],
                 'difficulty_ok': e['difficulty_values'] == [d] and int(e['difficulty']) == d,
                 'stage_ok': m104.stage_ok(stg, x['obs'], st),
                 'learned_ok': learned['trace_checked'] == learned['decisions'] == e['decisions'],
                 'bombs_by_source': srcs, 'override_rate': Fraction(int(e['overrides']), int(e['decisions'])),
                 'mechanism': m121.mech_override_before_death(trace), 'fatal': e.get('fatal'),
                 'genuine': m112.genuine(x, g) if e['report'].get('cleared') else None,
                 'value': e['value20'], 'cap_ok': int(e['cap']) == cap}
            if w == K2:
                ok, cr = m121.comb_record_ok(x)
                r['comb_record_ok'] = ok
                r['sync_checks_ok'] = bool(cr and cr['sync_checks'] == len(range(0, cr['decisions'],
                                                                                   m121.CHECK_EVERY)))
                r['comb'] = {k: cr[k] for k in ('decisions', 'sync_checks', 'n_proj', 'n_fd2',
                                                 'decisions_with_telegraph', 'n_tele_segments', 'tele_changed',
                                                 'guard_differs_from_fork2', 'guard_differs_from_v1', 'overrides',
                                                 'fork2_overrides', 'v1_overrides', 'fallbacks')} if cr else None
            else:
                r['comb_record_ok'] = r['sync_checks_ok'] = not any(
                    pathlib.Path(f'{pre}.{s}.json').exists() for s in ('comb', 'fork2'))
            res['pipeline'][f'{g}_{w}'] = r
    res['pipeline_bombs_confirmed'] = src_tot
    res['replay'] = {}
    for g in GROUPS:
        r = json.loads((out / 'replay' / g / 'replay.json').read_text())
        res['replay'][g] = {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths', 'won',
                                                   'bombs_used', 'bomb_steps')}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    pl = res['pipeline']
    res['pass'] = bool(res['models_ok'] and res['seed_scan']['free']
                       and all(v['pass'] for v in res['identity'].values())
                       and all(v['stage_ok'] and v['learned_ok'] and v['comb_record_ok'] and v['sync_checks_ok']
                               and v['difficulty_ok'] and v['cap_ok'] for v in pl.values())
                       and src_tot['rule'] + src_tot['both'] >= 1 and src_tot['learned'] + src_tot['both'] >= 1
                       and all(v['pass'] and v['digest_equal'] for v in res['replay'].values()))
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'pipeline_bombs_confirmed')}))
    print(json.dumps({'identity': {k: v['equal'] for k, v in res['identity'].items()}, 'pipeline': pl,
                      'replay': res['replay']}, default=str, indent=1))
    return 0 if res['pass'] else 1


def cmd_cp2_launch(a):
    chk = json.loads((pathlib.Path(a.out_dir) / 'checks' / 'budget.json').read_text())['charged']
    cp1 = json.loads((pathlib.Path(a.out_dir) / 'cp1' / 'budget.json').read_text())['charged']
    r1 = json.loads((pathlib.Path(a.out_dir) / 'cp1.json').read_text())['rule']
    rows = {g: r1['chosen_stack'][g] for g in r1['cp2_rows']}
    by = {p: {} for p in PARENTS}
    for k, v in cp1.items():                    # key = f'{group}_{cand}_{seed}'
        g, rest = k.split('_', 1)
        c = rest.rsplit('_', 1)[0]
        by[lineage_of(c)][(g, who_of_arm(c))] = by[lineage_of(c)].get((g, who_of_arm(c)), 0) + int(v)
    used = sum(chk.values()) + sum(cp1.values())
    ok, stop, proj, worst = cp2_launch(used, by, rows)
    print(json.dumps({'ok': ok, 'per_job_stop': stop, 'job_worst': worst, 'used_so_far': used, 'cp2_rows': rows,
                      'pairs': cp2_job_specs(rows), 'projection': {str(k): str(v) for k, v in proj.items()}},
                     indent=1))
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
    for name, stop in (('m136-cp1', CP1_JOB_STOP), ('m136-cp2', CP2_JOB_LINE)):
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
    if a.mode in ('m136-cp1', 'm136-cp2'):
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
