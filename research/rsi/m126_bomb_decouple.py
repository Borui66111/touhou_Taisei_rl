#!/usr/bin/env python3
"""M126 (lane B, LONG): Bomb-rule decoupling on the S5/S6 frontier stack (LATE-107-COMBO + combined fork) -- eval only.

Brief claude/taisei-rsi-worker-brief-20261214.md, lane B section 1 (supervisor Cycle 89). Criteria below are the
brief's, verbatim in substance (see cp1_rule / final_rule).
H126: feeding the M98 rule trigger the fork2 guard row (as in the verified M119 stack) while the shield still chooses
  moves on the comb TTI keeps the perception gain and saves Bomb stock for the late S6 boss phases -> higher S6E
  survival and clears.

WHAT THE M98 RULE READS (step 0, documented and checked in code by `rule_reads_guard_row`): the pinned
  tti_shield_bomb.BombGuard.__call__ (c3c14a5b...) calls its inner guard, then reads `row = self.inner.rows[-1]` and
  fires iff bomb_rule(row[ROW_FALLBACK = 5], row[ROW_T_NEW = 4], stock, bomb_active): the guard row's fallback flag
  (shield reason == 'fallback') and t_new (the played fallback action's predicted first hit, <= T_BOMB = 10), plus the
  observation's Bomb stock (player[6]) and bomb_active (skill_state[7]). The inner guard is M121's CombGuard (rows
  [move, a, over, t_chosen, t_new, fallback] from tti_shield_ext.shield_action_ext on the comb TTI). So under M121 the
  rule reads the comb guard's row -- as the brief describes. M112's learned layer (LearnedBombGuard, a BombGuard
  subclass) injects a learned Bomb only when the rule did not request one; it reads no guard field.

THIN WRAPPER over the pinned M121 driver (m121_combined_fork.py 4c46d14c...; through it m115 6ac5d535..., m112
  4f580ac7..., m119 2fd81dbf..., m98 f40ef906..., tti_shield_bomb c3c14a5b..., tti_fork_comb 6711c4e3..., tti_fork2
  3e2597d1..., tti_fork_tele 93599bb2...). No pinned file is edited; no episode / replay / fork / learned / guard code is
  copied: m121.install_comb, m112.install_learned, m104.install_stage_obs and m98.cmd_episode run unchanged.
Arms (identical model and stack; deterministic; per lineage 48500 / 48600 / 48700):
  ARM1 = M121 ARM exactly (pseudo-cand m126_a1_of_<p>): LATE-107-COMBO (M111 ARM-L index-107 model, M115's pinned
         LATE sha AND the M111 runner manifest) + S30F guard on the comb TTI (m121.install_comb(prefix, True)) + pinned
         M98 rule reading that guard's row + M112 learned layer. Record <prefix>.comb.json (M121's format).
  ARM2 = ARM1 + `install_decouple` (pseudo-cand m126_a2_of_<p>): in that episode process only,
         (a) tti_shield_ext.shield_action_ext is wrapped by a pure recorder (same arguments, same return value), so the
             three evaluations M121's CombGuard already makes per decision (comb, fork2 = substitute_tti(x, first_f2),
             v1 -- in that fixed order) are visible; a CombGuard subclass checks exactly 3 calls per decision and that
             the first one equals the row it appended (fail closed);
         (b) tti_shield_bomb.bomb_rule (looked up by BombGuard at call time) is replaced by a function that checks its
             (fallback, t_new) arguments equal the comb row of the same decision (fail closed), and returns the UNCHANGED
             pinned bomb_rule evaluated on the fork2 evaluation's (fallback flag, t_new) with the same stock and
             bomb_active. The executed move, overrides, guard rows, learned layer and everything else come from comb.
         Record <prefix>.decouple.json: decisions, rule calls, fork2 / comb counterfactual fires, disagreements, first
         outcome divergence, requests [decision, stock, t_new fork2, t_new comb]. (BombGuard's own bomb.json 'requests'
         keep the comb row's t_new in column 3 -- report only, disclosed; column 0 = the decision index is what M112's
         bombs_by_source uses.)
  A2F2 (step 0 only): ARM2's wrapper with tti_fork_comb tele=False (move TTI = fork2 frames) -> must equal the
         committed M121 CP1 REF (M119 fork2) episode 48600 S6E 146100 on every field (fork2 for move AND rule).
  Read-only report observer (both arms, `install_phase_obs`): <prefix>.phase.json = at every change of (native boss
    active, boss phase_index) the decision index and the observation's Bomb stock (player[6]). Read-only; the ARM1
    identity checks prove it changes nothing.
Groups: s5e = Stage 5 Easy (30k cap; value 30,000 on clear) val 162000-162007; s6e = Stage 6 Easy (30k) val
  162100-162107; s3n = Stage 3 Normal (20k) val 162200-162207. Pipeline 162990 / 162991 / 162992 (step 0 only, both
  arms, lineage 48600). Dev 42152-42167 only in CP2 (ARM2 only; ARM1 only in the 3-episode identity gate 48600 /
  42152), only after a succeeded M126 CP1 measurement with cp1_unambiguous true (M112's cp2_gate with M126's marks) or
  an 'M126 Amendment A' plan citing a CP1 pass. Sealed never. Lane B block 160000-169999; this task 162000-162999.
  M121's 146xxx seeds only as identity re-runs of committed M121 episodes.
Genuine clear = M112's genuine (pinned m98.genuine at 20k / M105 genuine30 at 30k: M97's native checks -- report
  cleared, stage_clear 1, game_over 0, practice 0, continues 0, frame < cap, unexplained-invulnerable 0; Bombs allowed;
  difficulty == [d]) AND M104's stage check.
CRITERIA (brief 2026-12-14, M126; ratios = pooled mean value ARM2 / pooled mean value ARM1, value = cap if cleared
  else alive frames):
  CP1 (val, both arms, 24 eps per arm per stage): PASS iff S6E >= 1.04 AND S5E >= 0.97 AND S3N >= 0.97 AND ARM2 S6E
    confirmed rule Bombs < ARM1 S6E confirmed rule Bombs. Unambiguous (self-continue to CP2) iff PASS AND S6E >= 1.08
    AND S5E >= 1.00 AND S3N >= 0.98. FALSIFIED iff S6E < 1.00 (final). Any other result -> stop and wake the
    supervisor (a pass that is not unambiguous also stops; a reported clear that is not genuine is an integrity stop).
    "Confirmed rule Bombs" = executed Bomb steps the M98 rule requested (M112 bombs_by_source 'rule' + 'both') with a
    native bombs_used delta > 0.
  CP2 (dev 42152-42167, ARM2 only, 144 eps): identity gate first (ARM1 recompute 48600 / 42152 x S5E / S6E / S3N ==
    the committed M121 CP2 comb dev files on every field; mismatch -> stop). REF = the committed M121 CP2 comb dev files
    (S5E 22 genuine clears, S6E 2).
    SUPPORTED iff S6E dev ratio >= 1.04 AND pooled (S5E+S6E) >= 1.02 AND S3N >= 0.97 AND ARM2 S5E genuine clears >= 20
    AND every ARM2 reported clear genuine AND the lowest-seed ARM2 S5E / S6E / S3N clears replay open-loop
    digest-equal (a stage with no ARM2 clear has nothing to replay).
    Secondary capability claim: ARM2 S6E genuine dev clears >= 3/48 AND the lowest S6E clear replays digest-equal ->
    candidate first Stage 6 Easy capability (counts only after audit).
    FALSIFIED iff S6E dev ratio < 1.00; else INDETERMINATE.
REPORT ONLY (mechanism): confirmed Bombs by source; Bomb stock at boss-phase-11 entry (phase.json); phase-11 life
  losses; stock empty at death (M121's stock_summary); override rates; guard != fork2 share (comb record); ARM2 rule
  disagreement counts (decouple record).
BUDGET (brief): <= 6.0M, hard stop 7.2M; jobs <= 330 min. Step-0 checks <= 300,000; CP1 3 jobs x 1,281,000 (48 eps
  worst 1,280,720); CP2 (ARM2 only) launched only if used + 3 x per-job stop + reserve (identity 80,045 + replays
  80,045) <= 7.2M, per-job stop = min(1,280,720, (7.2M - used - reserve) // 3) AND each lineage's projection
  2 x (its ARM2 CP1 decisions) x 1.05 <= the per-job stop; else stop for the supervisor.
Modes: episode / replay (children), step0, m126-cp1 / m126-cp2 (runner entries), cp2-launch, cp2-identity, collect,
  recompute, seed-scan.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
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
FULL_PINS = {'m121_combined_fork.py': '4c46d14c87d8407984aa821f900fffe9858f284f86affa6a48c60a9801f3b695',
             'm115_late_combo.py': '6ac5d535944b2bdec41a9f130e66684beb6c16e58b4d39251d526ac2fd3cd20f',
             'm112_b89_combo.py': '4f580ac7a5ccdc1da50b246ae9357ec3b7bbaa364559a56e326c7ad76e0505a9',
             'm119_kinematic_fork.py': '2fd81dbf551be68c837ee5093f9c21c50a44461224986a9701ccd5ebbb62def8',
             'tti_fork_comb.py': '6711c4e340bf6a3aa1b9b9cd05df2ff610b42ea9df8c155282c3cf8c6f737896',
             'tti_fork2.py': '3e2597d1986a0f2e95c25d615ed34ac25948229321bcb77672843ede0ff420f9',
             'tti_fork_tele.py': '93599bb2b29c3b9fe9daff5bdf6c8818a82cfad19b72fe202a6ae5420c6faa6b'}
PIN_PREFIX = {'tti_shield_ext.py': '4690b012', 'oracle_lookahead.py': '558d2791', 'tti_shield_bomb.py': 'c3c14a5b',
              'm98_shield_bomb.py': 'f40ef906'}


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
        raise SystemExit(f'M126 pins differ: {bad}')


check_pins()
import m121_combined_fork as m121  # noqa: E402  (pinned; binds M112 for M121 at import -- rebound below by `bind`)
import tti_shield_bomb as tsb  # noqa: E402  (pinned)

m115, m112 = m121.m115, m121.m112
m98, m104 = m112.m98, m112.m104
TASK_ID, PREREG_MARK, CP1_MARK = 'M126', 'M126 preregistration', 'M126 CP1'
AMEND_A_MARK = 'M126 Amendment A'          # no amendment exists; m112.cp2_gate also opens on an unambiguous CP1 pass
OUT_DIR = HERE / 'evidence' / 'm126_bomb_decouple_20261214'
RESULTS = m112.RESULTS
PARENTS = list(m112.PARENTS)
A1, A2, A2F2 = 'arm1', 'arm2', 'a2f2'
WHO = (A1, A2)
BOMB = m112.BOMB
EASY, NORMAL = 1, 2
CAP30, CAP20 = m112.CAP30, m112.CAP20
EP_WORST = m112.EP_WORST
STAGES = {'s5e': (5, EASY, CAP30, list(range(162000, 162008))),
          's6e': (6, EASY, CAP30, list(range(162100, 162108))),
          's3n': (3, NORMAL, CAP20, list(range(162200, 162208)))}
GROUPS = ('s5e', 's6e', 's3n')
DEV_SEEDS = list(range(42152, 42168))
PIPE = {'s5e': 162990, 's6e': 162991, 's3n': 162992}
PIPELINE_SEEDS = list(range(162990, 163000))
SCAN_BLOCK = (162000, 162999)
LANE_B = (160000, 169999)                  # brief 2026-12-14: lane B 147000-149999 and 160000-169999
SEALED = set(range(43000, 43100))
USED = [(104000, 109999), (120000, 129999), (130000, 139999), (140000, 146999), (150000, 159999), (42152, 42167),
        (43000, 43099)]
# seed-scan text hits in 162000-162999 that are NOT seeds (checked by event id, value AND where it sits; disclosed). The
# brief's known non-seed hits 160199 / 160856 / 161039 lie outside this block.
TEXT_NOT_SEED = {('T-20261026-41', 162246): 'sha256_hex',                       # inside an E4 artifact ZIP sha256
                 ('T-20261128-77', 162396): 'metrics.decisions_per_candidate.e9_off_of_48600',
                 ('T-20261128-235', 162654): 'metrics.checks_decisions',
                 ('T-20261128-247', 162722): 'metrics.decisions_cp1'}
_M121_CP1 = RESULTS / 'm121-cp1-20261213' / 'cp1-48600'
_M121_CP1_EP = _M121_CP1 / 'cp1'
# step-0 identities: ARM1 == committed M121 CP1 ARM (comb) 48600 per stage; A2F2 == committed M121 CP1 REF (fork2)
IDENTITIES = {
    'a1_s5e': ('m126_a1_of_48600', 5, EASY, 146000, _M121_CP1_EP / 's5e' / 'm121_comb_of_48600' / 'bomb' / '146000'),
    'a1_s6e': ('m126_a1_of_48600', 6, EASY, 146100, _M121_CP1_EP / 's6e' / 'm121_comb_of_48600' / 'bomb' / '146100'),
    'a1_s3n': ('m126_a1_of_48600', 3, NORMAL, 146200, _M121_CP1_EP / 's3n' / 'm121_comb_of_48600' / 'bomb' / '146200'),
    'a2f2_s6e': ('m126_a2f2_of_48600', 6, EASY, 146100,
                 _M121_CP1_EP / 's6e' / 'm121_f2_of_48600' / 'bomb' / '146100')}
CHECKS_LIMIT = 300_000
CP1_JOB_WORST = 2 * sum(len(v[3]) * EP_WORST[v[2]] for v in STAGES.values())          # 1,280,720
CP1_JOB_STOP = 1_281_000
CP2_ARM_JOB_WORST = sum(len(DEV_SEEDS) * EP_WORST[v[2]] for v in STAGES.values())       # 1,280,720
IDENTITY_WORST = sum(EP_WORST[v[2]] for v in STAGES.values())                           # 80,045
REPLAY_RESERVE = sum(EP_WORST[v[2]] for v in STAGES.values())                           # 80,045
BUDGET, TOTAL_HARD_STOP = 6_000_000, 7_200_000
CP2_PROJECTION_MARGIN = Fraction(105, 100)
JOBS = {'cp1': 'm126-cp1-20261214', 'cp2': 'm126-cp2-20261214'}
M121_CP2 = RESULTS / 'm121-cp2-20261213'
M121_TASK = 'M121'
ID_LINEAGE, ID_SEED = 48600, 42152
ID_DIR = 'cp2_identity'
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-14, M126)
CP1_S6, CP1_S5, CP1_S3N = Fraction(104, 100), Fraction(97, 100), Fraction(97, 100)
UN_S6, UN_S5, UN_S3N = Fraction(108, 100), Fraction(1), Fraction(98, 100)
CP1_FALSIFY_S6 = Fraction(1)
CP2_S6, CP2_POOLED, CP2_S3N = Fraction(104, 100), Fraction(102, 100), Fraction(97, 100)
CP2_S5_CLEARS = 20
FALSIFY_S6 = Fraction(1)
CAPABILITY_MIN = 3
OVERRIDE_NOTE = Fraction(15, 100)
LATE_PHASE = 11                            # M124: all 10 trapped S6 deaths in boss phase 11
N_GUARD_CALLS = 3                          # M121 CombGuard: comb, fork2, v1 (fixed order)
CALL_COMB, CALL_FORK2 = 0, 1


def cand(p, who):
    return {A1: f'm126_a1_of_{p}', A2: f'm126_a2_of_{p}', A2F2: f'm126_a2f2_of_{p}'}[who]


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of_arm(c):
    """M126 arm of a candidate name; M121's committed ARM (comb) episodes ('m121_comb_of_') are ARM1 (CP2 REF reuse)."""
    c = str(c)
    for w, pre in ((A1, 'm126_a1_of_'), (A2, 'm126_a2_of_'), (A2F2, 'm126_a2f2_of_'), (A1, 'm121_comb_of_')):
        if c.startswith(pre):
            return w
    raise ValueError(f'not an M126 candidate: {c}')


def lineage_of(c):
    return int(str(c).rsplit('_', 1)[1])


def model_path(c):
    who_of_arm(c)
    return m115.model_path(f'm111_late_of_{lineage_of(c)}')


def committed_model_sha(c):
    who_of_arm(c)
    return m115.committed_model_sha(f'm111_late_of_{lineage_of(c)}')


def _m112_who(c):
    """M112's view: every M126 arm is a learned-Bomb arm (learned layer installed, learned record required)."""
    who_of_arm(c)
    return m112.B89


def bind(extra_cands=()):
    """Rebind M112's module constants / names for M126 (M112's / M115's / M121's code unchanged)."""
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK,
                     OUT_DIR=OUT_DIR, STAGES=STAGES, GROUPS=GROUPS, DEV_SEEDS=DEV_SEEDS,
                     PIPELINE_SEEDS=PIPELINE_SEEDS, SCAN_BLOCK=SCAN_BLOCK, LANE_B=LANE_B, USED=USED,
                     IDENTITIES=IDENTITIES, JOBS=JOBS, ME=list(ME), STEP0_LIMIT=CHECKS_LIMIT,
                     CP1_JOB_WORST=CP1_JOB_WORST, CP1_JOB_STOP=CP1_JOB_STOP, CP2_JOB_WORST=CP2_ARM_JOB_WORST,
                     REPLAY_RESERVE=REPLAY_RESERVE, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP,
                     CP2_PROJECTION_MARGIN=CP2_PROJECTION_MARGIN, WHO=WHO, ALL_CANDS=ALL_CANDS + list(extra_cands),
                     cand=cand, who_of=_m112_who, lineage_of=lineage_of, model_path=model_path,
                     committed_model_sha=committed_model_sha).items():
        setattr(m112, k, v)
    m112.seed_scan = seed_scan
    return m112


# ------------------------------------------------------------------ pure rules (tested)
def mean(xs):
    xs = list(xs)
    return Fraction(sum(xs), len(xs))


def ratios_of(v):
    """v = {group: {A1: [values], A2: [values]}} -> per-stage ratios A2/A1 of pooled means and the pooled S5E+S6E
    ratio."""
    r = {g: mean(v[g][A2]) / mean(v[g][A1]) for g in GROUPS}
    pooled = mean(v['s5e'][A2] + v['s6e'][A2]) / mean(v['s5e'][A1] + v['s6e'][A1])
    return r, pooled


def rule_bombs_confirmed(src):
    """M112 bombs_by_source dict -> confirmed Bombs the M98 rule requested ('rule' + 'both')."""
    return int(src['rule']['confirmed']) + int(src['both']['confirmed'])


def cp1_rule(v, s6_rule_bombs, all_clears_genuine):
    """s6_rule_bombs = {A1: n, A2: n} confirmed rule Bombs on S6E."""
    r, pooled = ratios_of(v)
    fewer = int(s6_rule_bombs[A2]) < int(s6_rule_bombs[A1])
    ok = bool(r['s6e'] >= CP1_S6 and r['s5e'] >= CP1_S5 and r['s3n'] >= CP1_S3N and fewer)
    un = bool(ok and r['s6e'] >= UN_S6 and r['s5e'] >= UN_S5 and r['s3n'] >= UN_S3N)
    if r['s6e'] < CP1_FALSIFY_S6:
        verdict = 'FALSIFIED'
    elif ok:
        verdict = 'PASS_UNAMBIGUOUS' if un else 'PASS_STOP'
    else:
        verdict = 'MISS_STOP'
    integrity_stop = not bool(all_clears_genuine)
    return {'stage_ratios': r, 'pooled_s56_ratio': pooled, 'pass': ok, 'unambiguous_pass': un, 'verdict': verdict,
            's6e_rule_bombs_confirmed': {w: int(s6_rule_bombs[w]) for w in WHO}, 'arm2_fewer_s6_rule_bombs': fewer,
            'all_reported_clears_genuine': bool(all_clears_genuine), 'integrity_stop': integrity_stop,
            'self_continue': bool(un and not integrity_stop),
            'means': {g: {w: mean(v[g][w]) for w in WHO} for g in GROUPS},
            'thresholds': {'s6e': CP1_S6, 's5e': CP1_S5, 's3n': CP1_S3N, 'un_s6e': UN_S6, 'un_s5e': UN_S5,
                           'un_s3n': UN_S3N, 'falsify_s6e_below': CP1_FALSIFY_S6}}


def final_rule(v, arm_s5_clears, all_clears_genuine, replays_ok):
    """replays_ok = {group: bool} for the lowest-seed ARM2 clear of each stage (True when the stage has no clear)."""
    r, pooled = ratios_of(v)
    cond = {'s6e_min': r['s6e'] >= CP2_S6, 'pooled_s56': pooled >= CP2_POOLED, 's3n_min': r['s3n'] >= CP2_S3N,
            's5_clears': arm_s5_clears >= CP2_S5_CLEARS, 'all_clears_genuine': bool(all_clears_genuine),
            'replays': all(bool(replays_ok[g]) for g in GROUPS)}
    if all(cond.values()):
        verdict = 'SUPPORTED'
    elif r['s6e'] < FALSIFY_S6:
        verdict = 'FALSIFIED'
    else:
        verdict = 'INDETERMINATE'
    return {'stage_ratios': r, 'pooled_s56_ratio': pooled, 'conditions': cond, 'verdict': verdict,
            'arm_s5_genuine_clears': arm_s5_clears,
            'means': {g: {w: mean(v[g][w]) for w in WHO} for g in GROUPS}}


def s6_capability(arm_s6_clears, replay_ok_s6):
    return bool(arm_s6_clears >= CAPABILITY_MIN and replay_ok_s6)


def cp2_launch(used_so_far, arm_cp1_per_job):
    """-> (ok, per-job stop, projections): used + 3 x stop + identity + replays <= 7.2M, stop = min(worst, (7.2M - used
    - reserve) // 3), each lineage's projection 2 x (its ARM2 CP1 decisions) x 1.05 <= stop."""
    reserve = IDENTITY_WORST + REPLAY_RESERVE
    stop = min(CP2_ARM_JOB_WORST, (TOTAL_HARD_STOP - int(used_so_far) - reserve) // 3)
    proj = {p: 2 * Fraction(int(d)) * CP2_PROJECTION_MARGIN for p, d in arm_cp1_per_job.items()}
    ok = stop > 0 and int(used_so_far) + 3 * stop + reserve <= TOTAL_HARD_STOP and all(x <= stop for x in proj.values())
    return ok, stop, proj


def first_divergence(fire_comb, fire_f2):
    """Index of the first decision whose rule outcome on the comb fields differs from the outcome on the fork2 fields
    (None if they never differ)."""
    for i, (a, b) in enumerate(zip(fire_comb, fire_f2)):
        if bool(a) != bool(b):
            return i
    return None


def prefix_agreement(t1, t2, s1, s2, b1, b2, d):
    """ARM1 vs ARM2 episodes on the same seed: identical up to the first rule-outcome divergence d (ARM2's record).
    t = trace rows [move, before_guard, applied, pre_alive, post_alive, pre_deaths], s = guard rows, b = Bomb steps.
    d None -> the whole episodes must be equal; else rows 0..d-1 equal, the movement / guard row of decision d equal
    (taken before the step), and the Bomb steps before d equal."""
    if d is None:
        return t1 == t2 and s1 == s2 and list(b1) == list(b2)
    if len(t1) <= d or len(t2) <= d:
        return False
    return t1[:d] == t2[:d] and t1[d][:3] == t2[d][:3] and t1[d][5] == t2[d][5] and s1[:d + 1] == s2[:d + 1] and \
        [x for x in b1 if x < d] == [x for x in b2 if x < d]


def phase_entry_stock(entries, phase=LATE_PHASE):
    """entries = [[decision, boss_active, phase_index, stock], ...] (phase.json) -> stock at the first decision with the
    boss active in `phase` (None if never reached)."""
    for i, act, ph, st in entries:
        if int(act) and int(ph) == int(phase):
            return int(st)
    return None


# ------------------------------------------------------------------ step-0 documentation check (tested)
def rule_reads_guard_row():
    """The fields the pinned M98 rule reads, found in the pinned code (brief step 0). -> (ok, detail)."""
    src = inspect.getsource(tsb.BombGuard.__call__)
    det = {'row_source': 'row = self.inner.rows[-1]' in src,
           'rule_call': 'bomb_rule(row[ROW_FALLBACK], row[ROW_T_NEW], stock, active)' in src,
           'row_t_new_index': tsb.ROW_T_NEW, 'row_fallback_index': tsb.ROW_FALLBACK, 't_bomb': tsb.T_BOMB,
           'stock_from_obs': 'obs_stock(obs)' in src, 'bomb_active_from_obs': 'obs_bomb_active(obs)' in src,
           'rule_global_lookup': 'bomb_rule' in tsb.BombGuard.__call__.__code__.co_names}
    ext = inspect.getsource(m121.install_comb)
    det['comb_row_layout'] = ("self.rows.append([int(move), int(a), int(over), inf.get('t_chosen'), inf.get('t_new'),"
                              in ext and "int(inf.get('reason') == 'fallback')])" in ext)
    det['comb_calls_order'] = (ext.find('substitute_tti(x, first)') < ext.find('substitute_tti(x, first_f2)')
                               < ext.find('shield_action_ext(x, lgl'))
    ok = bool(det['row_source'] and det['rule_call'] and det['row_t_new_index'] == 4 and det['row_fallback_index'] == 5
              and det['stock_from_obs'] and det['bomb_active_from_obs'] and det['rule_global_lookup']
              and det['comb_row_layout'] and det['comb_calls_order'])
    return ok, det


# ------------------------------------------------------------------ seed scan (M121's rule, M126 block)
def text_not_seed(e, body_json, x, where):
    """A ledger text hit x is excused iff it occurs once in the event body AND sits where TEXT_NOT_SEED says: inside a
    64-hex-digit sha256 token ('sha256_hex') or as the value of that dotted metrics path."""
    if body_json.count(x) != 1:
        return False
    if where == 'sha256_hex':
        return any(x in h for h in re.findall(r'[0-9a-f]{64}', body_json))
    v = e
    for k in where.split('.'):
        v = v.get(k) if isinstance(v, dict) else None
    return v == int(x)


def seed_scan(block=SCAN_BLOCK):
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m126_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m126-')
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
                if key is not None and text_not_seed(e, json.dumps(body), x, key):
                    excused.append([e['event_id'], int(x), key])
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


bind()   # every process (runner, children) rebinds M112 for M126 before use (after M121's import-time bind)


# ------------------------------------------------------------------ children
def install_phase_obs(prefix):
    """Read-only report observer (both arms): at every change of (boss active, boss phase_index) the decision index and
    the observation's Bomb stock. Writes <prefix>.phase.json on __exit__."""
    from native_rl import torch_ppo
    rec = {'entries': [], 'observations': 0}
    last = [None]

    def note(obs, st):
        i = rec['observations']
        rec['observations'] += 1
        key = (int(st.boss.active), int(st.boss.phase_index))
        if key != last[0]:
            last[0] = key
            rec['entries'].append([i, key[0], key[1], tsb.obs_stock(obs)])

    base = torch_ppo.TaiseiEnv
    path = f'{prefix}.phase.json'

    class PhaseEnv(base):
        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            note(obs, self.prev[0])
            return obs, info

        def step(self, action):
            out = super().step(action)
            note(out[0], self.prev[0])
            return out

        def __exit__(self, *exc):
            pathlib.Path(path).write_text(json.dumps(rec, sort_keys=True) + '\n')
            return super().__exit__(*exc)
    torch_ppo.TaiseiEnv = PhaseEnv
    return rec


def install_decouple(prefix):
    """ARM2 / A2F2 only, inside the episode process, AFTER m121.install_comb and before the pinned M98 child runs (see
    the module docstring): the M98 rule is evaluated on the fork2 guard evaluation's (fallback flag, t_new)."""
    import tti_shield_ext
    from native_rl import torch_ppo
    m93 = sys.modules['m93_shield_sweep']
    comb_guard = m93.ExtGuard
    if comb_guard.__name__ != 'CombGuard':
        raise RuntimeError('decouple: install after m121.install_comb (fail closed)')
    orig_sae = tti_shield_ext.shield_action_ext
    orig_rule = tsb.bomb_rule
    calls, slot = [], {}
    rec = {'decisions': 0, 'rule_calls': 0, 'fires_fork2': 0, 'fires_comb': 0, 'fires_both': 0, 'fork2_only': 0,
           'comb_only': 0, 'field_disagreements': 0, 'fallback_disagreements': 0, 'fork2_fallbacks': 0,
           'comb_fallbacks': 0, 'first_field_disagreement': None, 'first_outcome_divergence': None, 'requests': [],
           'fire_comb_decisions': [], 'fire_fork2_decisions': []}

    def recording_sae(*args, **kw):
        out = orig_sae(*args, **kw)
        calls.append(out)
        return out
    tti_shield_ext.shield_action_ext = recording_sae

    class DecoupleGuard(comb_guard):
        def __call__(self, obs, move):
            if slot:
                raise RuntimeError('decouple: previous decision rule slot not consumed (fail closed)')
            i = rec['decisions']
            del calls[:]
            a = super().__call__(obs, move)
            if len(calls) != N_GUARD_CALLS:
                raise RuntimeError(f'decouple: {len(calls)} shield evaluations at decision {i} (fail closed)')
            (ac, oc, ic), (a2, o2, i2) = calls[CALL_COMB], calls[CALL_FORK2]
            row = self.rows[-1]
            if [int(ac), int(oc), ic.get('t_chosen'), ic.get('t_new'), int(ic.get('reason') == 'fallback')] != \
                    list(row[1:]) or int(a) != int(ac):
                raise RuntimeError(f'decouple: comb evaluation != guard row at decision {i} (fail closed)')
            comb = (int(row[tsb.ROW_FALLBACK]), row[tsb.ROW_T_NEW])
            f2 = (int(i2.get('reason') == 'fallback'), i2.get('t_new'))
            slot.update(i=i, comb=comb, f2=f2)
            rec['decisions'] += 1
            rec['comb_fallbacks'] += comb[0]
            rec['fork2_fallbacks'] += f2[0]
            if comb != f2:
                rec['field_disagreements'] += 1
                rec['fallback_disagreements'] += int(comb[0] != f2[0])
                if rec['first_field_disagreement'] is None:
                    rec['first_field_disagreement'] = i
            return a
    m93.ExtGuard = DecoupleGuard

    def decoupled_rule(fallback, t_new, stock, bomb_active, t_max=tsb.T_BOMB):
        if not slot:
            raise RuntimeError('decouple: rule called without a guard decision (fail closed)')
        if (int(bool(fallback)), t_new) != slot['comb']:
            raise RuntimeError(f"decouple: rule arguments != comb row at decision {slot['i']} (fail closed)")
        s = dict(slot)
        slot.clear()
        fc = orig_rule(s['comb'][0], s['comb'][1], stock, bomb_active, t_max)
        ff = orig_rule(s['f2'][0], s['f2'][1], stock, bomb_active, t_max)
        rec['rule_calls'] += 1
        rec['fires_comb'] += int(fc)
        rec['fires_fork2'] += int(ff)
        rec['fires_both'] += int(fc and ff)
        rec['fork2_only'] += int(ff and not fc)
        rec['comb_only'] += int(fc and not ff)
        if fc:
            rec['fire_comb_decisions'].append(s['i'])
        if ff:
            rec['fire_fork2_decisions'].append(s['i'])
            rec['requests'].append([s['i'], int(stock), s['f2'][1], s['comb'][1]])
        if fc != ff and rec['first_outcome_divergence'] is None:
            rec['first_outcome_divergence'] = s['i']
        return ff
    tsb.bomb_rule = decoupled_rule

    base = torch_ppo.TaiseiEnv
    path = f'{prefix}.decouple.json'

    class DecoupleEnv(base):
        def __exit__(self, *exc):
            rec['slot_left'] = bool(slot)
            pathlib.Path(path).write_text(json.dumps(rec, sort_keys=True) + '\n')
            return super().__exit__(*exc)
    torch_ppo.TaiseiEnv = DecoupleEnv
    return rec


def identity_dev_allowed(a):
    return who_of_arm(a.cand) == A1 and lineage_of(a.cand) == ID_LINEAGE and int(a.seed) == ID_SEED and \
        ID_DIR in str(a.out_prefix)


def cmd_episode(argv):
    """M121's child sequence (m112.apply, seed gate, M104 stage observer, learned layer, comb) + the read-only phase
    observer; ARM2 / A2F2 add install_decouple; then the pinned m98 child."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M126: no forced Bomb steps')
    who = who_of_arm(a.cand)
    if not str(a.cand).startswith('m126_'):
        sys.exit('M126: M126 candidates only')
    if who == A2F2 and not a.identity:
        sys.exit('M126: the fork2-only ARM2 wrapper check runs as an identity episode only')
    bind(extra_cands=[a.cand] if who == A2F2 else ())
    g = m112.group_of(a.stage, a.difficulty)
    m112.apply(g, 'cp2' if a.dev else 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M126 episode: seed / model / gate refused')
    if a.dev and who != A2 and not identity_dev_allowed(a):
        sys.exit('M126 CP2: dev episodes are ARM2 only (ARM1 only in the 3-episode identity gate)')
    m104.install_stage_obs(a.stage)
    m112.install_learned(a.out_prefix)
    m121.install_comb(a.out_prefix, who != A2F2)
    if who in (A2, A2F2):
        install_decouple(a.out_prefix)
    install_phase_obs(a.out_prefix)
    return m98.cmd_episode(argv)


# ------------------------------------------------------------------ runner
def run_specs(cp, p):
    """M112's seed-major queue (ARM1 then ARM2 per seed and stage); CP2: ARM2 only."""
    s = m112.specs(cp, p)
    return s if cp == 'cp1' else [x for x in s if who_of_arm(x[1]) == A2]


def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


def cmd_runner(a, cp):
    m93 = m112.apply(GROUPS[0], cp)
    if not checks_passed():
        sys.exit('M126 needs its passing step-0 checks (checks/checks.json)')
    if m112.prereg_id() is None:
        sys.exit('M126 needs its preregistration in the ledger')
    if cp == 'cp2' and m112.cp2_gate(m112._events()) is None:
        sys.exit('M126 CP2 needs an unambiguous CP1 pass measurement event or an M126 Amendment A')
    if cp == 'cp2' and not identity_passed():
        sys.exit('M126 CP2 needs a passing ARM1 identity gate (cp2_identity/identity.json)')
    p = int(a.parent)
    if p not in PARENTS:
        sys.exit('unknown lineage')
    line = CP1_JOB_STOP if cp == 'cp1' else CP2_ARM_JOB_WORST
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
    errs = m93.pool_run([lambda s=s: job(*s) for s in run_specs(cp, p)], a.nproc)
    (pathlib.Path(a.out_dir) / f'{cp}_summary.json').write_text(json.dumps(
        {'parent': p, 'errors': errs, 'cut': cut, 'cpu': m93.m85_cpu(), 'hard_stop': int(a.hard_stop)},
        default=str) + '\n')
    return 1 if errs else 0


# ------------------------------------------------------------------ records
def comb_record_equal(pre, ref):
    a, b = (pathlib.Path(f'{x}.comb.json') for x in (pre, ref))
    return a.exists() and b.exists() and json.loads(a.read_text()) == json.loads(b.read_text())


def decouple_record_ok(x):
    f = pathlib.Path(f"{x['prefix']}.decouple.json")
    if not f.exists():
        return False, None
    r = json.loads(f.read_text())
    d = int(x['ep']['decisions'])
    req = [int(q[0]) for q in x['bomb']['requests']]
    ok = r['decisions'] == d and r['rule_calls'] == d and not r['slot_left'] and \
        r['fires_fork2'] == len(r['requests']) == len(req) and [int(q[0]) for q in r['requests']] == req
    return ok, r


def phase_record(x):
    f = pathlib.Path(f"{x['prefix']}.phase.json")
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    return r if r['observations'] >= int(x['ep']['decisions']) else None


def identity_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / ID_DIR / 'identity.json'
    if not f.exists():
        return False
    j = json.loads(f.read_text())
    return bool(j.get('pass')) and sorted(j.get('identity', {})) == sorted(GROUPS) and \
        all(v.get('pass') and all(v['equal'].values()) for v in j['identity'].values())


# ------------------------------------------------------------------ CP2 REF reuse (committed M121 CP2 comb dev)
def ref_dev_dir(p):
    return M121_CP2 / f'cp2-{p}'


def ref_dev_prefix(g, p, seed):
    return ref_dev_dir(p) / 'cp2' / g / f'm121_comb_of_{p}' / BOMB / str(seed)


def load_ref_dev():
    """REF dev = the committed M121 CP2 ARM (comb) episodes: runner manifest checked, then M112's load (all integrity
    checks) under task 'M121' with only that lineage's comb candidate, then M121's comb-record check."""
    res = {g: [] for g in GROUPS}
    for p in PARENTS:
        bad = m115.check_manifest(ref_dev_dir(p))
        if bad:
            raise RuntimeError(f'M121 CP2 manifest mismatch in cp2-{p}: {bad[:3]}')
        with m115.rebound(TASK_ID=M121_TASK, ALL_CANDS=[f'm121_comb_of_{p}']):
            eps = m112.load(ref_dev_dir(p), 'cp2')
        if eps is None:
            return None
        for g in GROUPS:
            for x in eps[g]:
                ok, r = m121.comb_record_ok(x)
                if not ok:
                    raise RuntimeError(f"M121 comb-record integrity failure in {x['prefix']}")
                x['comb'] = r
            res[g] += eps[g]
    return res


def load(out_dir, cp):
    if cp == 'cp1':
        eps = m112.load(out_dir, cp)
    else:
        with m115.rebound(ALL_CANDS=[cand(p, A2) for p in PARENTS]):
            arm = m112.load(out_dir, cp)
        ref = load_ref_dev() if arm is not None else None
        eps = None if ref is None else {g: ref[g] + arm[g] for g in GROUPS}
    if eps is None:
        return None
    for g in eps:
        for x in eps[g]:
            x['who'] = who_of_arm(x['cand'])
            ok, r = m121.comb_record_ok(x)
            if not ok or pathlib.Path(f"{x['prefix']}.fork2.json").exists():
                raise RuntimeError(f"comb-record integrity failure in {x['prefix']}")
            x['comb'] = r
            dp = pathlib.Path(f"{x['prefix']}.decouple.json")
            if x['who'] == A2:
                ok, r = decouple_record_ok(x)
                if not ok:
                    raise RuntimeError(f"decouple-record integrity failure in {x['prefix']}")
                x['decouple'] = r
            elif dp.exists():
                raise RuntimeError(f"ARM1 episode with a decouple record: {x['prefix']}")
            x['phase'] = phase_record(x)
            if x['phase'] is None and str(x['cand']).startswith('m126_'):
                raise RuntimeError(f"phase-record integrity failure in {x['prefix']}")
    return eps


# ------------------------------------------------------------------ compute
def decouple_report(eps):
    rs = [x['decouple'] for x in eps]
    dec = sum(r['decisions'] for r in rs)
    f = lambda k: Fraction(sum(r[k] for r in rs), dec) if dec else None   # noqa: E731
    return {'decisions': dec, 'fires_fork2': sum(r['fires_fork2'] for r in rs),
            'fires_comb_counterfactual': sum(r['fires_comb'] for r in rs),
            'fires_both': sum(r['fires_both'] for r in rs), 'fork2_only': sum(r['fork2_only'] for r in rs),
            'comb_only': sum(r['comb_only'] for r in rs), 'field_disagreement_share': f('field_disagreements'),
            'fallback_disagreement_share': f('fallback_disagreements'),
            'fork2_fallback_share': f('fork2_fallbacks'), 'comb_fallback_share': f('comb_fallbacks')}


def phase_report(eps, phase=LATE_PHASE):
    """Report only: episodes reaching boss phase `phase`, Bomb stock at its entry (histogram), life losses in it."""
    reach, stock, losses = 0, {}, 0
    for x in eps:
        s = phase_entry_stock((x.get('phase') or {}).get('entries', []), phase)
        if s is not None:
            reach += 1
            stock[str(s)] = stock.get(str(s), 0) + 1
        losses += sum(1 for _, act, ph in m121.losses_of(x) if act and ph == phase)
    return {'phase': phase, 'episodes_reaching': reach, 'stock_at_entry': dict(sorted(stock.items())),
            'life_losses_in_phase': losses}


def compute(out_dir, cp):
    eps = load(out_dir, cp)
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    rep, v, c, all_gen, mech = {}, {}, {}, True, {}
    s6_rule = {}
    for g in GROUPS:
        m112.apply(g, cp)
        rep[g] = {w: m112.arm_report([x for x in eps[g] if x['who'] == w], g) for w in WHO}
        for w in WHO:
            rep[g][w]['comb'] = m121.comb_report([x for x in eps[g] if x['who'] == w])
            rep[g][w]['rule_bombs_confirmed'] = rule_bombs_confirmed(rep[g][w]['bombs_by_source'])
        rep[g][A2]['decouple'] = decouple_report([x for x in eps[g] if x['who'] == A2])
        v[g] = {w: [x['ep']['value20'] for x in eps[g] if x['who'] == w] for w in WHO}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in WHO}
        gen_arms = WHO if cp == 'cp1' else (A2,)
        all_gen = all_gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in gen_arms)
        mech[g] = {}
        for w in WHO:
            n = h = 0
            for x in eps[g]:
                if x['who'] == w:
                    a_, b_ = m121.mech_override_before_death(m98.read_gz(f"{x['prefix']}.trace.jsonl.gz"))
                    n, h = n + a_, h + b_
            mech[g][w] = {'life_losses': n, 'with_override_in_prior_30': h,
                          'share': Fraction(h, n) if n else None}
            mech[g][w]['stock'] = m121.stock_summary([t for x in eps[g] if x['who'] == w for t in m121.losses_of(x)])
            mech[g][w]['late_phase'] = phase_report([x for x in eps[g] if x['who'] == w])
    s6_rule = {w: rep['s6e'][w]['rule_bombs_confirmed'] for w in WHO}
    notes = [f'{g}/{w} override rate > 15 %' for g in GROUPS for w in WHO
             if rep[g][w]['override_rate'] is not None and rep[g][w]['override_rate'] > OVERRIDE_NOTE]
    out = {'report': rep, 'all_reported_clears_genuine': all_gen, 'genuine_clears': c, 'mechanism': mech,
           'override_notes': notes, 's6e_rule_bombs_confirmed': s6_rule}
    if cp == 'cp1':
        out['rule'] = cp1_rule(v, s6_rule, all_gen)
    else:
        rok, rr = {}, {}
        for g in GROUPS:
            low = rep[g][A2]['lowest_clear']
            rp = pathlib.Path(out_dir) / f'replay_{A2}_{g}' / 'replay.json'
            rj = json.loads(rp.read_text()) if rp.exists() else None
            rok[g] = True if low is None else bool(
                rj and rj.get('pass') and rj.get('digest_equal')
                and [int(rj['seed']), lineage_of(rj['cand'])] == low and who_of_arm(rj['cand']) == A2)
            rr[g] = {'lowest_clear': low, 'replayed': rj is not None, 'ok': rok[g],
                     'steps': None if rj is None else rj['steps']}
        out['replays'] = rr
        out['rule'] = final_rule(v, c['s5e'][A2], all_gen, rok)
        out['s6_first_capability'] = s6_capability(c['s6e'][A2], rok['s6e'] and rep['s6e'][A2]['lowest_clear']
                                                   is not None)
    out['verdict'] = out['rule']['verdict']
    b = pathlib.Path(out_dir) / cp / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def cmd_collect(a):
    """Copy committed runner outputs (manifests checked) into OUT_DIR/<cp>; CP2: replay the lowest-seed genuine ARM2
    dev clear per stage in a fresh process; write <cp>.json."""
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
        for g in GROUPS if 'report' in r0 else ():
            low = r0['report'][g][A2]['lowest_clear']
            rd = pathlib.Path(a.out_dir) / f'replay_{A2}_{g}'
            if low is None or (rd / 'replay.json').exists():
                continue
            pre = out / g / cand(low[1], A2) / BOMB / str(low[0])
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
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'decisions', 'replay_decisions', 'replays',
                                              's6_first_capability', 'override_notes', 's6e_rule_bombs_confirmed')},
                     default=str, indent=1))
    return 0


def cmd_identity(a):
    """CP2 identity gate: ARM1 (48600 / 42152 x S5E / S6E / S3N) == the committed M121 CP2 comb dev files."""
    if m112.cp2_gate(m112._events()) is None:
        sys.exit('identity gate needs an unambiguous M126 CP1 pass or an M126 Amendment A (CP2 gate closed)')
    bad = m115.check_manifest(ref_dev_dir(ID_LINEAGE))
    if bad:
        sys.exit(f'M121 CP2 manifest mismatch: {bad[:3]}')
    m93 = m112.apply(GROUPS[0], 'cp2')
    out = pathlib.Path(a.out_dir) / ID_DIR
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / 'budget.json', IDENTITY_WORST)
    c = cand(ID_LINEAGE, A1)

    def job(g):
        st, d, cap, _ = STAGES[g]
        pre = out / g / c / BOMB / str(ID_SEED)
        if pathlib.Path(f'{pre}.json').exists():
            return
        m93_ = m112.apply(g, 'cp2')
        if not bud.reserve(f'identity_{g}', EP_WORST[cap]):
            raise RuntimeError(f'identity budget at {g}')
        pre.parent.mkdir(parents=True, exist_ok=True)
        rc, wall = m93_._run(m93_.episode_cmd(a, c, st, d, ID_SEED, BOMB, pre, dev=True), f'{pre}.log')
        used = json.loads(pathlib.Path(f'{pre}.json').read_text())['decisions'] if rc == 0 else EP_WORST[cap]
        bud.settle(f'identity_{g}', used, {'job': g, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'identity {g} rc {rc}')
    errs = m93.pool_run([lambda g=g: job(g) for g in GROUPS], a.nproc)
    if errs:
        sys.exit(f'identity episodes failed: {errs}')
    res = {'lineage': ID_LINEAGE, 'seed': ID_SEED, 'cand': c, 'm121_cp2_manifest_ok': True,
           'm121_cp2_runner_cpu': json.loads((ref_dev_dir(ID_LINEAGE) / 'runner_job.json').read_text())['cpu'],
           'local_cpu': m93.m85_cpu(),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'identity': {}}
    for g in GROUPS:
        pre, ref = out / g / c / BOMB / str(ID_SEED), ref_dev_prefix(g, ID_LINEAGE, ID_SEED)
        eq = m121.identity_compare(pre, ref)
        eq['comb_record'] = comb_record_equal(pre, ref)
        eq['no_decouple_record'] = not pathlib.Path(f'{pre}.decouple.json').exists()
        e = json.loads(pathlib.Path(f'{pre}.json').read_text())
        res['identity'][g] = {'ref': str(ref.relative_to(HERE)), 'equal': eq, 'pass': all(eq.values()),
                              'frames': e['report']['frames'], 'cleared': bool(e['report'].get('cleared')),
                              'bombs': e['report'].get('bombs_used'), 'decisions': e['decisions']}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    res['pass'] = all(v['pass'] for v in res['identity'].values())
    (out / 'identity.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({'pass': res['pass'], 'decisions': res['decisions'],
                      'identity': {g: v['equal'] for g, v in res['identity'].items()}}, default=str, indent=1))
    return 0 if res['pass'] else 1


# ------------------------------------------------------------------ step 0 checks (before the preregistration)
def cmd_step0(a):
    """Rule-field documentation check; pins; model gates; seed scan; ARM1 identity with the committed M121 CP1 ARM
    episode per stage; A2F2 == the committed M121 CP1 REF (fork2) S6E episode; ARM1 and ARM2 (lineage 48600) on one
    pipeline seed per stage + ARM1 / ARM2 prefix agreement up to the first rule-outcome divergence; ARM2 replays."""
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    rule_ok, rule_det = rule_reads_guard_row()
    res = {'rule_reads_guard_row': rule_ok, 'rule_fields': rule_det}
    if not rule_ok:
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
        sys.exit('STOP: the M98 rule does not read the guard row as described (wake the supervisor)')
    m93 = m112.apply(GROUPS[0], 'cp1')
    man = {str(_M121_CP1.relative_to(HERE)): m115.check_manifest(_M121_CP1)}
    res.update({'pins': {f: _sha256(HERE / f) for f in list(PIN_PREFIX) + list(FULL_PINS)},
                'm121_cp1_manifest_mismatches': man,
                'seed_scan': seed_scan(),
                'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
                'models': {c: {'path': str(model_path(c).relative_to(HERE)), 'sha256': m112.sha256(model_path(c)),
                               'committed': committed_model_sha(c)} for c in ALL_CANDS}})
    res['models_ok'] = all(v['sha256'] == v['committed'] for v in res['models'].values())
    if not (res['models_ok'] and res['seed_scan']['free'] and not any(man.values())):
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
        sys.exit('checks: model gates, seed scan or M121 manifest failed')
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

    def pipe_pre(g, w):
        return out / 'pipeline' / g / cand(48600, w) / BOMB / str(PIPE[g])

    jobs = []
    for k, (c, st, d, seed, _) in IDENTITIES.items():
        g = m112.group_of(st, d)
        pre = out / 'identity' / k / c / BOMB / str(seed)
        if not pathlib.Path(f'{pre}.json').exists():
            bind(extra_cands=[c] if who_of_arm(c) == A2F2 else ())
            m93_ = m112.apply(g, 'cp1')
            jobs.append(lambda k=f'identity_{k}', cm=m93_.episode_cmd(a, c, st, d, seed, BOMB, pre, identity=True),
                        p=pre, w=EP_WORST[STAGES[g][2]]: run(k, cm, p, w))
    bind()
    for g in GROUPS:
        st, d, cap, _ = STAGES[g]
        for w in (A2, A1):
            pre = pipe_pre(g, w)
            if not pathlib.Path(f'{pre}.json').exists():
                m93_ = m112.apply(g, 'cp1')
                jobs.append(lambda k=f'pipeline_{g}_{w}', cm=m93_.episode_cmd(a, cand(48600, w), st, d, PIPE[g], BOMB,
                                                                              pre, check=True), p=pre, w_=EP_WORST[cap]:
                            run(k, cm, p, w_))
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'checks episodes failed: {errs}')
    rjobs = []
    for g in GROUPS:
        rp = out / 'replay' / g / 'replay'
        if not pathlib.Path(f'{rp}.json').exists():
            rjobs.append(lambda k=f'replay_{g}', cm=ME + ['replay', *lib, '--episode-prefix', str(pipe_pre(g, A2)),
                                                           '--out-prefix', str(rp)], p=rp,
                         w=EP_WORST[STAGES[g][2]]: run(k, cm, p, w))
    errs = m93.pool_run(rjobs, a.nproc)
    if errs:
        sys.exit(f'checks replays failed: {errs}')
    res['identity'] = {}
    for k, (c, st, d, seed, ref) in IDENTITIES.items():
        pre = out / 'identity' / k / c / BOMB / str(seed)
        eq = m121.identity_compare(pre, ref)
        mine = json.loads(pathlib.Path(f'{pre}.json').read_text())
        cr = json.loads(pathlib.Path(f'{pre}.comb.json').read_text())
        dp = pathlib.Path(f'{pre}.decouple.json')
        eq['phase_record'] = pathlib.Path(f'{pre}.phase.json').exists()
        if who_of_arm(c) == A2F2:
            dr = json.loads(dp.read_text()) if dp.exists() else None
            eq['comb_record_fork2_only'] = bool(cr['member'] == 'fork2_only' and cr['tele_r'] is None
                                                and cr['guard_differs_from_fork2'] == 0
                                                and cr['decisions'] == mine['decisions'])
            eq['decouple_record_no_disagreement'] = bool(dr and dr['field_disagreements'] == 0
                                                         and dr['comb_only'] == 0 and dr['fork2_only'] == 0
                                                         and dr['rule_calls'] == mine['decisions']
                                                         and not dr['slot_left'])
        else:
            eq['comb_record'] = comb_record_equal(pre, ref)
            eq['no_decouple_record'] = not dp.exists()
        res['identity'][k] = {'ref': str(pathlib.Path(ref).relative_to(HERE)), 'equal': eq, 'pass': all(eq.values()),
                              'frames': mine['report']['frames'], 'bombs': mine['report'].get('bombs_used'),
                              'cleared': bool(mine['report'].get('cleared')), 'decisions': mine['decisions']}
    res['pipeline'] = {}
    for g in GROUPS:
        st, d, cap, _ = STAGES[g]
        m112.apply(g, 'cp1')
        res['pipeline'][g] = {}
        tr, sh, bs = {}, {}, {}
        for w in (A1, A2):
            pre = pipe_pre(g, w)
            e = json.loads(pathlib.Path(f'{pre}.json').read_text())
            bomb = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
            learned = json.loads(pathlib.Path(f'{pre}.learned.json').read_text())
            x = {'prefix': pre, 'ep': e, 'obs': json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text()),
                 'bomb': bomb}
            ok, cr = m121.comb_record_ok(x)
            stg = m104._stage_rec(pre)
            tr[w] = m98.read_gz(f'{pre}.trace.jsonl.gz')
            sh[w] = m98.read_gz(f'{pre}.shield.jsonl.gz')
            bs[w] = bomb['bomb_steps']
            v = {'seed': PIPE[g], 'frames': e['report']['frames'], 'cleared': bool(e['report'].get('cleared')),
                 'deaths': e['report']['deaths'], 'bombs_used': e['report'].get('bombs_used'),
                 'difficulty_values': e['difficulty_values'], 'stage_ok': m104.stage_ok(stg, x['obs'], st),
                 'learned_ok': learned['trace_checked'] == learned['decisions'] == e['decisions'],
                 'bombs_by_source': m112.bomb_sources(bomb, learned), 'comb_record_ok': ok,
                 'phase_record_ok': phase_record(x) is not None,
                 'override_rate': Fraction(int(e['overrides']), int(e['decisions'])),
                 'genuine': m112.genuine(x, g) if e['report'].get('cleared') else None}
            if w == A2:
                dok, dr = decouple_record_ok(x)
                v['decouple_record_ok'] = dok
                v['decouple'] = {k_: dr[k_] for k_ in ('decisions', 'rule_calls', 'fires_fork2', 'fires_comb',
                                                       'fires_both', 'fork2_only', 'comb_only', 'field_disagreements',
                                                       'fallback_disagreements', 'first_field_disagreement',
                                                       'first_outcome_divergence')} if dr else None
                v['rule_steps_are_fork2_fires'] = bool(dr and sorted(int(q[0]) for q in bomb['requests'])
                                                       == dr['fire_fork2_decisions'])
            res['pipeline'][g][w] = v
        dr = res['pipeline'][g][A2]['decouple']
        d_ = None if dr is None else dr['first_outcome_divergence']
        res['pipeline'][g]['prefix_agreement'] = {
            'first_outcome_divergence': d_, 'agree': prefix_agreement(tr[A1], tr[A2], sh[A1], sh[A2], bs[A1], bs[A2],
                                                                      d_),
            'arm1_decisions': len(tr[A1]), 'arm2_decisions': len(tr[A2])}
    res['replay'] = {}
    for g in GROUPS:
        r = json.loads((out / 'replay' / g / 'replay.json').read_text())
        res['replay'][g] = {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths', 'won',
                                                   'bombs_used', 'bomb_steps')}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    pl = res['pipeline']
    res['pass'] = bool(res['rule_reads_guard_row'] and res['models_ok'] and res['seed_scan']['free']
                       and all(v['pass'] for v in res['identity'].values())
                       and all(pl[g][w]['stage_ok'] and pl[g][w]['learned_ok'] and pl[g][w]['comb_record_ok']
                               and pl[g][w]['phase_record_ok'] and pl[g][w]['difficulty_values'] == [STAGES[g][1]]
                               for g in GROUPS for w in WHO)
                       and all(pl[g][A2]['decouple_record_ok'] and pl[g][A2]['rule_steps_are_fork2_fires']
                               and pl[g]['prefix_agreement']['agree'] for g in GROUPS)
                       and all(v['pass'] and v['digest_equal'] for v in res['replay'].values()))
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'decisions')}))
    print(json.dumps({'identity': {k: v['equal'] for k, v in res['identity'].items()}, 'pipeline': pl,
                      'replay': res['replay']}, default=str, indent=1))
    return 0 if res['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name, stop in (('m126-cp1', CP1_JOB_STOP), ('m126-cp2', CP2_ARM_JOB_WORST)):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=stop)
    for name in ('step0', 'cp2-identity'):
        s = sub.add_parser(name)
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
    if a.mode in ('m126-cp1', 'm126-cp2'):
        return cmd_runner(a, a.mode.split('-')[1])
    if a.mode == 'step0':
        return cmd_step0(a)
    if a.mode == 'cp2-identity':
        return cmd_identity(a)
    if a.mode == 'collect':
        return cmd_collect(a)
    if a.mode == 'cp2-launch':
        chk = json.loads((pathlib.Path(a.out_dir) / 'checks' / 'budget.json').read_text())['charged']
        cp1 = json.loads((pathlib.Path(a.out_dir) / 'cp1' / 'budget.json').read_text())['charged']
        per = {p: sum(v for k, v in cp1.items() if f'_{cand(p, A2)}_' in k) for p in PARENTS}
        used = sum(chk.values()) + sum(cp1.values())
        ok, stop, proj = cp2_launch(used, per)
        print(json.dumps({'ok': ok, 'per_job_stop': stop, 'used_so_far': used, 'arm_cp1_per_job': per,
                          'projection': {str(k): str(v) for k, v in proj.items()}}, indent=1))
        return 0 if ok else 1
    if a.mode == 'recompute':
        r = compute(a.out_dir, a.cp)
        prev = json.loads((pathlib.Path(a.out_dir) / f'{a.cp}.json').read_text())
        same = json.dumps(r.get('rule'), default=str, sort_keys=True) == json.dumps(prev.get('rule'), default=str,
                                                                                   sort_keys=True)
        print(json.dumps({'verdict': r.get('verdict'), f'{a.cp}_reproduced': same}, default=str))
        return 0 if same else 1
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    return 1


if __name__ == '__main__':
    sys.exit(main())
