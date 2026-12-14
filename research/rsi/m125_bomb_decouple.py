#!/usr/bin/env python3
"""M125 (lane A): decouple the M98 Bomb rule from the combined perception fork inside the B89-COMBO stack.

Brief claude/taisei-rsi-worker-brief-20261213-e.md, lane A section 2 (supervisor Cycle 87), triggered by M123 CP2
(T-20261128-412: ARM S4N genuine dev clears 32 < 39; H123 FALSIFIED T-20261128-413).
H125: under the comb fork the M98 rule Bomb fires far more (M123 S4N val 28 vs 3, dev 61 vs 19; M121 S6E 125 vs 22) and
  empties the stock. Feeding the rule trigger the v1 TTI (as REF does) while the shield still chooses moves on the comb
  TTI keeps the perception gain without the Bomb overspend.

WHAT THE RULE READS (identified in code, step 0 records it): the pinned M98 child wraps the S30F guard
  (m93_shield_sweep.ExtGuard semantics; under M121's install_comb that guard is CombGuard) in
  tti_shield_bomb.BombGuard (c3c14a5b...). BombGuard.__call__ calls the inner guard, reads ITS LAST ROW
  row = [move, action, override, t_chosen, t_new, fallback_flag] and requests a Bomb iff
  bomb_rule(row[ROW_FALLBACK = 5], row[ROW_T_NEW = 4], stock, bomb_active) (fallback AND t_new <= T_BOMB = 10 AND
  stock > 0 AND no Bomb active). Under the comb fork row[4] / row[5] come from
  tti_shield_ext.shield_action_ext on the comb TTI. The policy's own input never contains the comb TTI.

THIN WRAPPER, no pinned file edited, no episode / replay / fork / learned code copied:
  * imports the M123 driver (m123_comb_frontier.py 53663715..., Amendment A version) for its M112 binding machinery
    (M112 namespace snapshot / restore), REF dev locations, install_v1chk and the M123 primary CP2 rule; M121's
    install_comb (4c46d14c...) is the ARM1 stack exactly as M123 ARM.
  * ARM2 = install_comb, then `install_decouple`: a CombGuard subclass that, after the unchanged comb decision,
    evaluates the UNCHANGED tti_shield_ext.shield_action_ext on the policy's own observation x (the v1 TTI) with the
    same masked logits, move, h and fallback -- exactly REF's guard evaluation in that state -- and stores that row in
    `rule_rows`; and a tti_shield_bomb.BombGuard subclass (installed in this process only) whose rule reads
    rule_rows[-1] (v1 fallback / t_new) instead of rows[-1] (comb). Moves are still chosen on the comb TTI; the shield
    rows written to disk are the comb rows. Record <prefix>.dec.json (both rule outcomes per decision, counts, first
    disagreement).
  * V1D (step 0 identity only) = ARM2 with tti_fork_comb.first_hit replaced by v1 frames (M123's install_v1chk) ->
    must equal the committed B89 REF dev episode on every field (shield and rule both v1).
Arms (deterministic, 20k cap, stage / difficulty checked at reset and every step), lineages 48500 / 48600 / 48700:
  ARM1 = B89-COMBO + comb fork for shield AND rule (= M123 ARM; pseudo-cand m125_comb_of_<p>);
  ARM2 = B89-COMBO + comb fork for the shield's move choice, v1 TTI for the M98 rule trigger only (m125_dec_of_<p>).
Seeds (lane A block 150000-159999; this task 153000-153999 only, scanned): CP1 val S4N (Stage 4 Normal) 153000-153015,
  S3H (Stage 3 Hard) 153100-153107; pipeline 153990 (S4N) / 153991 (S3H) (step 0 only); dev 42152-42167 only in CP2
  (ARM2 only) after an unambiguous CP1 pass (M112's pinned cp2_gate with M125's marks) or an 'M125 Amendment A'.
  Sealed never.
CRITERIA (brief 2026-12-13-e, M125, verbatim in substance):
  CP1 (val, ARM1 vs ARM2, S4N 16 seeds + S3H 8 seeds x 3 lineages = 72 pairs, 144 eps): ratio = sum ARM2 value /
    sum ARM1 value per stage (value = 20,000 on a genuine-or-not clear else alive frames, M112's value20).
    PASS iff S4N ratio >= 1.04 AND S3H ratio >= 0.97 AND ARM2 S4N rule Bombs < ARM1 S4N rule Bombs (confirmed Bombs
    whose source includes the M98 rule: M112 bomb_sources 'rule' + 'both'). Unambiguous (self-continue to CP2) iff
    PASS AND S4N >= 1.08 AND S3H >= 1.00. FALSIFIED iff S4N ratio < 1.00. Else stop and wake the supervisor
    (a non-genuine reported clear is an integrity stop).
  CP2 (dev 42152-42167, ARM2 only, S1L / S4N / S3H, 144 eps) vs the committed B89 REF dev files (M113 CP2 S1L 40 /
    S4N 39, M117 CP2 S3H 8 = 87) with the M123 primary criteria verbatim: SUPPORTED iff ARM2 genuine dev clears >=
    93/144 AND no stage loses > 2 clears vs REF AND pooled dev value ratio >= 1.02 AND every ARM2 reported clear
    genuine AND the lowest-seed ARM2 clear of each improved stage replays digest-equal; FALSIFIED iff clears <= 87;
    else INDETERMINATE (m123.final_rule with cp1_pooled = 1: M125's CP1 falsification is its own S4N rule).
BUDGET (brief): <= 4.5M decisions, hard stop 5.4M; jobs <= 330 min. Step 0 checks <= 200,000; CP1 3 jobs x 961,000
  (48 eps worst 960,720); CP2 (ARM2 only, 48 eps per job) only if used + 3 x stop + replay reserve (3 x 20,015)
  <= 5.4M, stop = min(960,720, (5.4M - used - reserve) // 3), and each lineage's projection
  2 x (its ARM2 CP1 decisions) x 1.05 <= stop.
Modes: episode / replay (children), step0, m125-cp1 / m125-cp2 (runner entries), cp2-launch, collect, recompute,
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
FULL_PINS = {'m123_comb_frontier.py': '53663715392b0c4f3ebdb1982d53976fb4cf67a6bd317fbc4e760eea3e5e2172',
             'm121_combined_fork.py': '4c46d14c87d8407984aa821f900fffe9858f284f86affa6a48c60a9801f3b695',
             'm112_b89_combo.py': '4f580ac7a5ccdc1da50b246ae9357ec3b7bbaa364559a56e326c7ad76e0505a9',
             'tti_fork_comb.py': '6711c4e340bf6a3aa1b9b9cd05df2ff610b42ea9df8c155282c3cf8c6f737896'}
PIN_PREFIX = {'tti_shield_ext.py': '4690b012', 'tti_shield_bomb.py': 'c3c14a5b', 'm98_shield_bomb.py': 'f40ef906'}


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
        raise SystemExit(f'M125 pins differ: {bad}')


check_pins()
import m123_comb_frontier as m123  # noqa: E402  (pinned; imports + binds M112 for M123 -- rebound by `bind` below)

m112, m121, m98, m104, m115 = m123.m112, m123.m121, m123.m98, m123.m104, m123.m115
_PRISTINE = m123._PRISTINE
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M125', 'M125 preregistration', 'M125 CP1', 'M125 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm125_bomb_decouple_20261214'
RESULTS = _PRISTINE['RESULTS']
PARENTS = list(_PRISTINE['PARENTS'])
ARM1, ARM2, V1D = 'comb', 'dec', 'v1dec'
WHO = (ARM1, ARM2)
BOMB = _PRISTINE['BOMB']
CAP20 = _PRISTINE['CAP20']
EP_WORST = _PRISTINE['EP_WORST'][CAP20]                    # 20,015
STAGES = {'s1l': (1, 4, CAP20, []),                          # CP2 only (dev)
          's4n': (4, 2, CAP20, list(range(153000, 153016))),
          's3h': (3, 3, CAP20, list(range(153100, 153108)))}
CP1_GROUPS, CP2_GROUPS = ('s4n', 's3h'), ('s1l', 's4n', 's3h')
DEV_SEEDS = list(range(42152, 42168))
PIPE = {'s4n': 153990, 's3h': 153991}
PIPELINE_SEEDS = sorted(PIPE.values())
SCAN_BLOCK = (153000, 153999)
LANE_A = (150000, 159999)
SEALED = set(range(43000, 43100))
USED = [(104000, 109999), (120000, 149999), (152000, 152999), (42152, 42167), (43000, 43099)]
# exact text hits that are not seeds: (event id, value) -> metrics key (seed scan regex needs a bare 6-digit token)
TEXT_NOT_SEED = {}
ID_LINEAGE, ID_SEED, ID_GROUP = 48600, 42152, 's4n'
IDENTITIES = {f'v1dec_{ID_GROUP}': (f'm125_v1dec_of_{ID_LINEAGE}', STAGES[ID_GROUP][0], STAGES[ID_GROUP][1], ID_SEED,
                                    m123.ref_dev_prefix(ID_GROUP, ID_LINEAGE, ID_SEED))}
CHECKS_LIMIT = 200_000
CP1_JOB_WORST = len(WHO) * sum(len(STAGES[g][3]) for g in CP1_GROUPS) * EP_WORST      # 960,720
CP1_JOB_STOP = 961_000
CP2_ARM_JOB_WORST = len(DEV_SEEDS) * len(CP2_GROUPS) * EP_WORST                       # 960,720
REPLAY_RESERVE = len(CP2_GROUPS) * EP_WORST                                           # 60,045
BUDGET, TOTAL_HARD_STOP = 4_500_000, 5_400_000
CP2_PROJECTION_MARGIN = Fraction(105, 100)
JOBS = {'cp1': 'm125-cp1-20261214', 'cp2': 'm125-cp2-20261214'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-13-e)
CP1_S4N, CP1_S3H = Fraction(104, 100), Fraction(97, 100)
UN_S4N, UN_S3H = Fraction(108, 100), Fraction(1)
FALSIFY_S4N = Fraction(1)
REF_DEV_CLEARS = dict(m123.REF_DEV_CLEARS)                 # s1l 40, s4n 39, s3h 8


def cand(p, who):
    return {ARM1: f'm125_comb_of_{p}', ARM2: f'm125_dec_of_{p}', V1D: f'm125_v1dec_of_{p}'}[who]


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of_arm(c):
    c = str(c)
    for w, pre in ((ARM1, 'm125_comb_of_'), (ARM2, 'm125_dec_of_'), (V1D, 'm125_v1dec_of_')):
        if c.startswith(pre):
            return w
    raise ValueError(f'not an M125 candidate: {c}')


def lineage_of(c):
    return int(str(c).rsplit('_', 1)[1])


def model_path(c):
    who_of_arm(c)
    return m123.model_path(f'm106_bomb_of_{lineage_of(c)}')


def committed_model_sha(c):
    who_of_arm(c)
    return m123.committed_model_sha(f'm106_bomb_of_{lineage_of(c)}')


def _m112_who(c):
    who_of_arm(c)
    return _PRISTINE['B89']


def cp2_gate(events):
    """M112's pinned gate with M125's marks (bound by `bind`): an unambiguous M125 CP1 pass, or an M125 CP1 pass
    followed by an experiment_plan 'M125 Amendment A' citing it. (Not M123's amendment gate.)"""
    return _PRISTINE['cp2_gate'](events)


def seed_allowed(a, events=None):
    seed, group = int(a.seed), None
    for g, (st, d, _, _) in STAGES.items():
        if (int(a.stage), int(a.difficulty)) == (st, d):
            group = g
    if seed in SEALED or a.arm != BOMB or a.cand not in m112.ALL_CANDS:
        return False
    w = who_of_arm(a.cand)
    if a.identity:
        return any((a.cand, int(a.stage), int(a.difficulty), seed) == v[:4] for v in IDENTITIES.values()) \
            and not a.dev and not a.check
    if w == V1D or group is None:
        return False
    if a.check:
        return seed == PIPE.get(group) and not a.dev
    evs = m112._events() if events is None else events
    if a.dev:
        return w == ARM2 and seed in DEV_SEEDS and m112.prereg_id(evs) is not None and m112.cp2_gate(evs) is not None
    return seed in STAGES[group][3] and m112.prereg_id(evs) is not None


def seed_scan(block=SCAN_BLOCK):
    """M123's scan rule (evidence + runner results + ledger seed keys + exact 6-digit ledger text tokens), M125 block."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m125_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m125-')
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
                if key is not None and (e.get('metrics') or {}).get(key) == int(x):
                    excused.append([e['event_id'], int(x), f'metrics.{key}'])
                else:
                    txt.append((e['event_id'], int(x)))
        resv += [(e['event_id'], int(x)) for x in re.findall(pat, str(e.get('next_action', ''))) if lo <= int(x) <= hi]
    hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
    lh = [[i, v] for i, v in led if lo <= v <= hi]
    uo = [u for u in USED if u[0] <= hi and lo <= u[1]]
    return {'block': [lo, hi], 'n_block_value_hits': len(hits), 'block_value_hits': hits[:10],
            'ledger_seed_key_hits': lh, 'ledger_text_hits': txt[:10], 'ledger_text_not_seed': excused,
            'reservation_mentions_next_action': resv, 'used_overlaps': uo, 'files_scanned': files + rf,
            'seed_integers_scanned': len(vals) + len(rv), 'in_lane_a': LANE_A[0] <= lo and hi <= LANE_A[1],
            'free': not hits and not lh and not txt and not uo and LANE_A[0] <= lo and hi <= LANE_A[1]}


def bind(extra_cands=()):
    """M112's module namespace as after its own import (M123's snapshot), then rebound for M125 only."""
    m123._restore()
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK,
                     OUT_DIR=OUT_DIR, STAGES=STAGES, GROUPS=CP2_GROUPS, DEV_SEEDS=DEV_SEEDS,
                     PIPELINE_SEEDS=PIPELINE_SEEDS, SCAN_BLOCK=SCAN_BLOCK, LANE_B=LANE_A, USED=USED,
                     IDENTITIES=IDENTITIES, JOBS=JOBS, ME=list(ME), STEP0_LIMIT=CHECKS_LIMIT,
                     CP1_JOB_WORST=CP1_JOB_WORST, CP1_JOB_STOP=CP1_JOB_STOP, CP2_JOB_WORST=CP2_ARM_JOB_WORST,
                     CP2_JOB_STOP_A=CP2_ARM_JOB_WORST, REPLAY_RESERVE=REPLAY_RESERVE, BUDGET=BUDGET,
                     TOTAL_HARD_STOP=TOTAL_HARD_STOP, CP2_PROJECTION_MARGIN=CP2_PROJECTION_MARGIN, WHO=WHO,
                     ALL_CANDS=ALL_CANDS + list(extra_cands), cand=cand, who_of=_m112_who, lineage_of=lineage_of,
                     model_path=model_path, committed_model_sha=committed_model_sha, seed_allowed=seed_allowed,
                     seed_scan=seed_scan, cp2_gate=cp2_gate).items():
        setattr(m112, k, v)
    return m112


# ------------------------------------------------------------------ pure rules (tested)
def ratio(a, b):
    return Fraction(sum(a), sum(b))


def rule_bombs(src):
    """Confirmed Bombs whose source includes the M98 rule (M112 bomb_sources / arm_report 'bombs_by_source')."""
    return int(src['rule']['confirmed']) + int(src['both']['confirmed'])


def cp1_rule(v, rb_s4n, clears, all_clears_genuine):
    """v = {group: {ARM1: [values], ARM2: [values]}} (paired) for s4n / s3h; rb_s4n = {ARM1: n, ARM2: n} S4N rule
    Bombs; clears = {group: {ARM1: n, ARM2: n}} (report)."""
    s4, s3 = ratio(v['s4n'][ARM2], v['s4n'][ARM1]), ratio(v['s3h'][ARM2], v['s3h'][ARM1])
    ok = bool(s4 >= CP1_S4N and s3 >= CP1_S3H and rb_s4n[ARM2] < rb_s4n[ARM1])
    un = bool(ok and s4 >= UN_S4N and s3 >= UN_S3H)
    if s4 < FALSIFY_S4N:
        verdict = 'FALSIFIED'
    elif ok:
        verdict = 'PASS_UNAMBIGUOUS' if un else 'PASS_STOP'
    else:
        verdict = 'MISS_STOP'
    integrity_stop = not bool(all_clears_genuine)
    return {'stage_ratios': {'s4n': s4, 's3h': s3}, 's4n_rule_bombs': dict(rb_s4n), 'per_stage_clears': clears,
            'pass': ok, 'unambiguous_pass': un, 'verdict': verdict,
            'all_reported_clears_genuine': bool(all_clears_genuine), 'integrity_stop': integrity_stop,
            'self_continue': bool(un and not integrity_stop),
            'thresholds': {'s4n': CP1_S4N, 's3h': CP1_S3H, 'un_s4n': UN_S4N, 'un_s3h': UN_S3H,
                           'falsify_s4n_below': FALSIFY_S4N}}


def final_rule(v, clears, arm_all_genuine, replay_ok):
    """CP2: M123's primary rule verbatim (m123.final_rule) with ARM2 in M123's ARM slot and the committed B89 REF;
    cp1_pooled = 1 (M125's CP1 falsification is its own S4N rule)."""
    vv = {g: {m123.ARM: v[g][ARM2], m123.REF: v[g]['b89']} for g in CP2_GROUPS}
    cc = {g: {m123.ARM: clears[g][ARM2], m123.REF: clears[g]['b89']} for g in CP2_GROUPS}
    return m123.final_rule(vv, cc, arm_all_genuine, replay_ok, Fraction(1))


def cp2_launch(used_so_far, arm2_cp1_per_job):
    stop = min(CP2_ARM_JOB_WORST, (TOTAL_HARD_STOP - int(used_so_far) - REPLAY_RESERVE) // 3)
    proj = {p: 2 * Fraction(int(d)) * CP2_PROJECTION_MARGIN for p, d in arm2_cp1_per_job.items()}
    ok = stop > 0 and int(used_so_far) + 3 * stop + REPLAY_RESERVE <= TOTAL_HARD_STOP and \
        all(x <= stop for x in proj.values())
    return bool(ok), int(stop), proj


def first_prefix_divergence(a_rows, b_rows):
    """Index of the first differing row (None if one is a prefix of the other and they agree on the overlap)."""
    for i, (x, y) in enumerate(zip(a_rows, b_rows)):
        if x != y:
            return i
    return None


def prefix_agreement(arm1_trace, arm2_trace, arm1_shield, arm2_shield, first_rule_disagreement):
    """Step-0 check 'ARM2 == ARM1 on every decision where the rule's v1 and comb inputs agree': both episodes are
    identical (trace rows and comb shield rows) through the first decision d* whose rule outcome differs between the v1
    and the comb inputs (a Bomb is requested at d* and executed at d* + 1); with no such decision, identical
    throughout."""
    d = first_rule_disagreement
    if d is None:
        return arm1_trace == arm2_trace and arm1_shield == arm2_shield
    n = d + 1
    return (len(arm1_trace) >= n and len(arm2_trace) >= n and arm1_trace[:n] == arm2_trace[:n]
            and arm1_shield[:n] == arm2_shield[:n])


bind()


# ------------------------------------------------------------------ the decoupling layer (ARM2 / V1D children only)
def install_decouple(prefix, member='dec'):
    """After M121's install_comb (or M123's install_v1chk) in this process: m93.ExtGuard -> DecGuard (CombGuard + the
    v1 evaluation row in rule_rows), tti_shield_bomb.BombGuard -> DecBombGuard (rule reads rule_rows[-1]), and a
    TaiseiEnv subclass that writes <prefix>.dec.json."""
    import tti_shield_bomb as tsb
    import tti_shield_ext
    from native_rl import torch_ppo
    m93 = sys.modules['m93_shield_sweep']
    comb_guard = m93.ExtGuard
    if comb_guard.__name__ != 'CombGuard':
        raise RuntimeError('decouple: install_comb must run first (fail closed)')
    rec = {'member': member, 'rule_reads': 'v1 shield_action_ext row (fallback, t_new) on the policy observation x',
           'decisions': 0, 'rule_v1': 0, 'rule_comb': 0, 'rule_disagree': 0, 'first_rule_disagreement': None,
           'inputs_differ': 0, 'requests': 0}

    class DecGuard(comb_guard):
        def __call__(self, obs, move):
            a = super().__call__(obs, move)
            from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
            lg = apply_movement_mask(self.cap.logits, [movement_action_mask(obs)])
            x = self.cap.x[0].tolist()
            a1, over1, inf1 = tti_shield_ext.shield_action_ext(x, lg[0].tolist(), int(move), self.h, self.fallback)
            if not hasattr(self, 'rule_rows'):
                self.rule_rows = []
            self.rule_rows.append([int(move), int(a1), int(over1), inf1.get('t_chosen'), inf1.get('t_new'),
                                   int(inf1.get('reason') == 'fallback')])
            return a
    m93.ExtGuard = DecGuard

    learned_guard = tsb.BombGuard
    if learned_guard.__name__ != 'LearnedBombGuard':
        raise RuntimeError('decouple: M112 install_learned must run first (fail closed)')

    class _Last:
        """rows view for the pinned BombGuard: only rows[-1], = the comb row with (t_new, fallback) from the v1 row."""
        def __init__(self, row):
            self.row = row

        def __getitem__(self, i):
            if i != -1:
                raise IndexError('decouple: the rule view serves rows[-1] only (fail closed)')
            return self.row

    class _RuleView:
        """Stands in for the inner guard during one BombGuard call: same call, same cap; rows[-1] -> rule row."""
        def __init__(self, g):
            self._g = g

        def __call__(self, obs, move):
            return self._g(obs, move)

        @property
        def rows(self):
            r, rr = self._g.rows, self._g.rule_rows
            if len(rr) != len(r):
                raise RuntimeError('decouple: rule rows out of sync (fail closed)')
            last = list(r[-1])
            last[tsb.ROW_T_NEW], last[tsb.ROW_FALLBACK] = rr[-1][tsb.ROW_T_NEW], rr[-1][tsb.ROW_FALLBACK]
            return _Last(last)

        def __getattr__(self, k):
            return getattr(self._g, k)

    class DecBombGuard(learned_guard):
        """M112's LearnedBombGuard over the pinned BombGuard, unchanged, except that the pinned rule reads the v1 row
        (via _RuleView) for this one call; the real comb rows stay the guard's rows."""
        def __call__(self, obs, move):
            real = self.inner
            self.inner = _RuleView(real)
            try:
                a = super().__call__(obs, move)
            finally:
                self.inner = real
            row, rr = real.rows[-1], real.rule_rows[-1]
            stock, active = tsb.obs_stock(obs), tsb.obs_bomb_active(obs)
            f1 = tsb.bomb_rule(rr[tsb.ROW_FALLBACK], rr[tsb.ROW_T_NEW], stock, active)
            fc = tsb.bomb_rule(row[tsb.ROW_FALLBACK], row[tsb.ROW_T_NEW], stock, active)
            i = rec['decisions']
            rec['decisions'] += 1
            rec['rule_v1'] += int(f1)
            rec['rule_comb'] += int(fc)
            rec['requests'] += int(bool(self.state.enabled and f1))
            rec['inputs_differ'] += int((rr[tsb.ROW_FALLBACK], rr[tsb.ROW_T_NEW]) !=
                                        (row[tsb.ROW_FALLBACK], row[tsb.ROW_T_NEW]))
            if f1 != fc:
                rec['rule_disagree'] += 1
                if rec['first_rule_disagreement'] is None:
                    rec['first_rule_disagreement'] = i
            return a
    tsb.BombGuard = DecBombGuard

    base = torch_ppo.TaiseiEnv
    path = f'{prefix}.dec.json'

    class DecEnv(base):
        def __exit__(self, *exc):
            pathlib.Path(path).write_text(json.dumps(rec, sort_keys=True) + '\n')
            return super().__exit__(*exc)
    torch_ppo.TaiseiEnv = DecEnv
    return rec


def dec_record_ok(x, member='dec'):
    f = pathlib.Path(f"{x['prefix']}.dec.json")
    if not f.exists():
        return False, None
    r = json.loads(f.read_text())
    ok = r.get('member') == member and r['decisions'] == int(x['ep']['decisions']) and \
        r['requests'] == len(x['bomb']['requests']) and r['rule_v1'] == r['requests']
    return bool(ok), r


def cmd_episode(argv):
    """M112's child sequence (apply, seed gate, M104 stage observer, learned layer, m98 child); ARM1 adds M121's
    install_comb; ARM2 adds install_comb + install_decouple; V1D adds M123's install_v1chk + install_decouple."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M125: no forced Bomb steps')
    who = who_of_arm(a.cand)
    if who == V1D and not a.identity:
        sys.exit('M125: the v1 decouple check runs as an identity episode only')
    bind(extra_cands=[a.cand] if who == V1D else ())
    g = m112.group_of(a.stage, a.difficulty)
    m112.apply(g, 'cp2' if a.dev else 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M125 episode: seed / model / gate refused')
    m104.install_stage_obs(a.stage)
    m112.install_learned(a.out_prefix)
    if who == ARM1:
        m121.install_comb(a.out_prefix, True)
    elif who == ARM2:
        m121.install_comb(a.out_prefix, True)
        install_decouple(a.out_prefix)
    else:
        m123.install_v1chk(a.out_prefix)
        install_decouple(a.out_prefix, member='v1dec')
    return m98.cmd_episode(argv)


# ------------------------------------------------------------------ runner
def run_specs(cp, p):
    """Seed-major queue: for each seed index, for each group that has it, ARM1 then ARM2 (CP2: ARM2 only, dev)."""
    out = []
    if cp == 'cp1':
        for i in range(max(len(STAGES[g][3]) for g in CP1_GROUPS)):
            for g in CP1_GROUPS:
                st, d, _, seeds = STAGES[g]
                if i < len(seeds):
                    out += [(g, cand(p, w), st, d, seeds[i], False, EP_WORST) for w in WHO]
    else:
        for x in DEV_SEEDS:
            for g in CP2_GROUPS:
                st, d, _, _ = STAGES[g]
                out.append((g, cand(p, ARM2), st, d, x, True, EP_WORST))
    return out


def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


def cmd_runner(a, cp):
    m93 = m112.apply(CP1_GROUPS[0], cp)
    if m112.prereg_id() is None:
        sys.exit('M125 needs its preregistration in the ledger')
    if not checks_passed():
        sys.exit('M125 needs passing step-0 checks (checks/checks.json)')
    if cp == 'cp2' and m112.cp2_gate(m112._events()) is None:
        sys.exit('M125 CP2 needs an unambiguous CP1 pass measurement event or an M125 Amendment A')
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


# ------------------------------------------------------------------ compute
def load(out_dir, cp):
    groups = CP1_GROUPS if cp == 'cp1' else CP2_GROUPS
    cands = ALL_CANDS if cp == 'cp1' else [cand(p, ARM2) for p in PARENTS]
    with m115.rebound(GROUPS=groups, ALL_CANDS=cands):
        eps = m112.load(out_dir, cp)
    if eps is None:
        return None
    for g in eps:
        for x in eps[g]:
            x['who'] = who_of_arm(x['cand'])
            ok, r = m121.comb_record_ok(x)
            if not ok:
                raise RuntimeError(f"comb-record integrity failure in {x['prefix']}")
            x['comb'] = r
            has_dec = pathlib.Path(f"{x['prefix']}.dec.json").exists()
            if x['who'] == ARM2:
                ok, r = dec_record_ok(x)
                if not ok:
                    raise RuntimeError(f"dec-record integrity failure in {x['prefix']}")
                x['dec'] = r
            elif has_dec:
                raise RuntimeError(f"ARM1 episode with a dec record in {x['prefix']}")
    if cp == 'cp2':
        with m123_bound():
            ref = m123.load_ref_dev()
        if ref is None:
            return None
        for g in CP2_GROUPS:
            for x in ref[g]:
                x['who'] = 'b89'
            eps[g] = ref[g] + eps[g]
    return eps


class m123_bound:
    """m123.load_ref_dev under M123's own M112 binding (then back to M125's)."""
    def __enter__(self):
        m123.bind()
        return m112

    def __exit__(self, *exc):
        bind()
        return False


def mech(eps):
    def one(xs):
        dec = sum(int(x['ep']['decisions']) for x in xs)
        src = {k: 0 for k in ('rule', 'learned', 'both')}
        for x in xs:
            for k, v in m112.bomb_sources(x['bomb'], x['learned']).items():
                src[k] += v['confirmed']
        out = {'episodes': len(xs), 'decisions': dec,
               'override_rate': Fraction(sum(int(x['ep']['overrides']) for x in xs), dec) if dec else None,
               'confirmed_bombs_by_source': src,
               'stock_and_boss_phase': m121.stock_summary([t for x in xs for t in m121.losses_of(x)])}
        ds = [x['dec'] for x in xs if 'dec' in x]
        if ds:
            out['dec'] = {k: sum(r[k] for r in ds) for k in ('decisions', 'rule_v1', 'rule_comb', 'rule_disagree',
                                                              'inputs_differ', 'requests')}
        return out
    res = {str(p): one([x for x in eps if x['who'] != 'b89' and lineage_of(x['cand']) == p]) for p in PARENTS}
    res['pooled'] = one(eps)
    return res


def compute(out_dir, cp):
    eps = load(out_dir, cp)
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    groups = CP1_GROUPS if cp == 'cp1' else CP2_GROUPS
    whos = WHO if cp == 'cp1' else ('b89', ARM2)
    rep, v, c, gen_all, arm2_gen, mc = {}, {}, {}, True, True, {}
    for g in groups:
        m112.apply(g, cp)
        rep[g] = {w: m112.arm_report([x for x in eps[g] if x['who'] == w], g) for w in whos}
        v[g] = {w: [x['ep']['value20'] for x in eps[g] if x['who'] == w] for w in whos}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in whos}
        gen_all = gen_all and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in whos)
        arm2_gen = arm2_gen and rep[g][ARM2]['genuine_clears'] == rep[g][ARM2]['reported_clears']
        mc[g] = {w: mech([x for x in eps[g] if x['who'] == w]) for w in whos if w != 'b89'}
    out = {'report': rep, 'genuine_clears': c, 'all_reported_clears_genuine': gen_all, 'mechanism': mc}
    if cp == 'cp1':
        rb = {w: rule_bombs(rep['s4n'][w]['bombs_by_source']) for w in WHO}
        out['rule'] = cp1_rule(v, rb, c, gen_all)
    else:
        rok, rr = {}, {}
        for g in groups:
            low = rep[g][ARM2]['lowest_clear']
            rp = pathlib.Path(out_dir) / f'replay_{ARM2}_{g}' / 'replay.json'
            rj = json.loads(rp.read_text()) if rp.exists() else None
            rok[g] = bool(rj and rj.get('pass') and low is not None and rj.get('digest_equal')
                          and [int(rj['seed']), lineage_of(rj['cand'])] == low and who_of_arm(rj['cand']) == ARM2)
            rr[g] = {'lowest_clear': low, 'replayed': rj is not None, 'ok': rok[g]}
        out['replays'] = rr
        out['rule'] = final_rule(v, c, arm2_gen, rok)
        out['ref_dev_clears_match_brief'] = {g: c[g]['b89'] == REF_DEV_CLEARS[g] for g in groups}
    out['verdict'] = out['rule']['verdict']
    b = pathlib.Path(out_dir) / cp / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def cmd_collect(a):
    """Copy committed runner outputs (manifests checked) into OUT_DIR/<cp>; CP2: replay the lowest-seed genuine ARM2
    dev clear per stage in a fresh process; write <cp>.json."""
    m93 = m112.apply(CP1_GROUPS[0], a.cp)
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
        for g in CP2_GROUPS if 'report' in r0 else ():
            low = r0['report'][g][ARM2]['lowest_clear']
            rd = pathlib.Path(a.out_dir) / f'replay_{ARM2}_{g}'
            if low is None or (rd / 'replay.json').exists():
                continue
            pre = out / g / cand(low[1], ARM2) / BOMB / str(low[0])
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
def rule_source_check():
    """Where the rule input comes from, read from the pinned source text (recorded in checks.json)."""
    import tti_shield_bomb as tsb
    src = (HERE / 'tti_shield_bomb.py').read_text()
    m98src = (HERE / 'm98_shield_bomb.py').read_text()
    return {'ROW_T_NEW': tsb.ROW_T_NEW, 'ROW_FALLBACK': tsb.ROW_FALLBACK, 'T_BOMB': tsb.T_BOMB,
            'bombguard_reads_inner_last_row': 'row = self.inner.rows[-1]' in src,
            'bombguard_rule_call': 'bomb_rule(row[ROW_FALLBACK], row[ROW_T_NEW], stock, active)' in src,
            'm98_wraps_extguard_at_call_time': 'return tsb.BombGuard(orig(cap, h, fb), state)' in m98src,
            'policy_input_has_no_comb_tti': True}


def cmd_step0(a):
    """Pins, model gates, rule-input source check, seed scan; V1D (ARM2 wrapper, v1 frames) == the committed B89 REF
    dev episode S4N 48600 / 42152 on every field; ARM1 and ARM2 (lineage 48600) on pipeline seeds 153990 (S4N) /
    153991 (S3H): comb / dec records, stage / difficulty, learned check, and ARM1 == ARM2 through the first decision
    whose rule outcome differs (v1 vs comb inputs); open-loop replays of the ARM2 pipeline episodes."""
    m93 = m112.apply(CP1_GROUPS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': {f: _sha256(HERE / f) for f in list(PIN_PREFIX) + list(FULL_PINS)},
           'rule_inputs': rule_source_check(), 'seed_scan': seed_scan(),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'models': {c: {'path': str(model_path(c).relative_to(HERE)), 'sha256': m112.sha256(model_path(c)),
                          'committed': committed_model_sha(c)} for c in ALL_CANDS},
           'ref_dev_manifests': {f'{r.name}/cp2-{p}': not m115.check_manifest(r / f'cp2-{p}')
                                 for r in (m123.M113_CP2, m123.M117_CP2) for p in PARENTS}}
    res['models_ok'] = all(v['sha256'] == v['committed'] for v in res['models'].values())
    ri = res['rule_inputs']
    if not (res['models_ok'] and res['seed_scan']['free'] and all(res['ref_dev_manifests'].values())
            and ri['bombguard_reads_inner_last_row'] and ri['bombguard_rule_call']
            and ri['m98_wraps_extguard_at_call_time']):
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
        sys.exit('checks: model gates, REF dev manifests, rule-input source or seed scan failed')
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
            m93_ = m112.apply(g, 'cp1')
            jobs.append(lambda k=f'identity_{k}', cm=m93_.episode_cmd(a, c, st, d, seed, BOMB, pre, identity=True),
                        p=pre: run(k, cm, p, EP_WORST))
    for g in CP1_GROUPS:
        st, d, _, _ = STAGES[g]
        for w in WHO:
            pre = pipe_pre(g, w)
            if not pathlib.Path(f'{pre}.json').exists():
                m93_ = m112.apply(g, 'cp1')
                jobs.append(lambda k=f'pipeline_{g}_{w}', cm=m93_.episode_cmd(a, cand(48600, w), st, d, PIPE[g], BOMB,
                                                                              pre, check=True),
                            p=pre: run(k, cm, p, EP_WORST))
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'checks episodes failed: {errs}')
    rjobs = []
    for g in CP1_GROUPS:
        rp = out / 'replay' / g / 'replay'
        if not pathlib.Path(f'{rp}.json').exists():
            rjobs.append(lambda k=f'replay_{g}', cm=ME + ['replay', *lib, '--episode-prefix', str(pipe_pre(g, ARM2)),
                                                           '--out-prefix', str(rp)], p=rp: run(k, cm, p, EP_WORST))
    errs = m93.pool_run(rjobs, a.nproc)
    if errs:
        sys.exit(f'checks replays failed: {errs}')
    res['identity'] = {}
    for k, (c, st, d, seed, ref) in IDENTITIES.items():
        pre = out / 'identity' / k / c / BOMB / str(seed)
        eq = m121.identity_compare(pre, ref)
        mine = json.loads(pathlib.Path(f'{pre}.json').read_text())
        dr = json.loads(pathlib.Path(f'{pre}.dec.json').read_text())
        cr = json.loads(pathlib.Path(f'{pre}.comb.json').read_text())
        eq['dec_record_v1dec'] = bool(dr['member'] == 'v1dec' and dr['decisions'] == mine['decisions']
                                      and dr['rule_disagree'] == 0 and dr['inputs_differ'] == 0)
        eq['comb_record_v1chk'] = bool(cr['member'] == 'v1chk' and cr['guard_differs_from_v1'] == 0)
        res['identity'][k] = {'ref': str(pathlib.Path(ref).relative_to(HERE)), 'equal': eq, 'pass': all(eq.values()),
                              'frames': mine['report']['frames'], 'bombs': mine['report'].get('bombs_used'),
                              'cleared': bool(mine['report'].get('cleared')), 'decisions': mine['decisions'],
                              'rule_requests': dr['requests']}
    res['pipeline'] = {}
    for g in CP1_GROUPS:
        st, d, cap, _ = STAGES[g]
        m112.apply(g, 'cp1')
        row = {}
        for w in WHO:
            pre = pipe_pre(g, w)
            e = json.loads(pathlib.Path(f'{pre}.json').read_text())
            bomb = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
            learned = json.loads(pathlib.Path(f'{pre}.learned.json').read_text())
            x = {'prefix': pre, 'ep': e, 'bomb': bomb, 'obs': json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text())}
            cok, cr = m121.comb_record_ok(x)
            dok, dr = dec_record_ok(x) if w == ARM2 else (not pathlib.Path(f'{pre}.dec.json').exists(), None)
            stg = m104._stage_rec(pre)
            row[w] = {'seed': PIPE[g], 'frames': e['report']['frames'], 'cleared': bool(e['report'].get('cleared')),
                      'deaths': e['report']['deaths'], 'bombs_used': e['report'].get('bombs_used'),
                      'difficulty_values': e['difficulty_values'], 'stage_ok': m104.stage_ok(stg, x['obs'], st),
                      'learned_ok': learned['trace_checked'] == learned['decisions'] == e['decisions'],
                      'bombs_by_source': m112.bomb_sources(bomb, learned), 'comb_record_ok': cok,
                      'dec_record_ok': dok, 'dec': dr, 'decisions': e['decisions'],
                      'override_rate': Fraction(int(e['overrides']), int(e['decisions']))}
        t1, t2 = (m98.read_gz(f'{pipe_pre(g, w)}.trace.jsonl.gz') for w in WHO)
        s1, s2 = (m98.read_gz(f'{pipe_pre(g, w)}.shield.jsonl.gz') for w in WHO)
        dstar = row[ARM2]['dec']['first_rule_disagreement'] if row[ARM2]['dec'] else None
        row['first_rule_disagreement'] = dstar
        row['first_trace_divergence'] = first_prefix_divergence(t1, t2)
        row['arm1_equals_arm2_through_first_rule_disagreement'] = prefix_agreement(t1, t2, s1, s2, dstar)
        res['pipeline'][g] = row
    res['replay'] = {}
    for g in CP1_GROUPS:
        r = json.loads((out / 'replay' / g / 'replay.json').read_text())
        res['replay'][g] = {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths', 'won',
                                                   'bombs_used', 'bomb_steps')}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    pl = res['pipeline']
    res['pass'] = bool(res['models_ok'] and res['seed_scan']['free']
                       and all(v['pass'] for v in res['identity'].values())
                       and all(v[w]['stage_ok'] and v[w]['learned_ok'] and v[w]['comb_record_ok']
                               and v[w]['dec_record_ok'] and v[w]['difficulty_values'] == [STAGES[g][1]]
                               for g, v in pl.items() for w in WHO)
                       and all(v['arm1_equals_arm2_through_first_rule_disagreement'] for v in pl.values())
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
    for name, stop in (('m125-cp1', CP1_JOB_STOP), ('m125-cp2', CP2_ARM_JOB_WORST)):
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
    if a.mode in ('m125-cp1', 'm125-cp2'):
        return cmd_runner(a, a.mode.split('-')[1])
    if a.mode == 'step0':
        return cmd_step0(a)
    if a.mode == 'collect':
        return cmd_collect(a)
    if a.mode == 'cp2-launch':
        chk = json.loads((pathlib.Path(a.out_dir) / 'checks' / 'budget.json').read_text())['charged']
        cp1 = json.loads((pathlib.Path(a.out_dir) / 'cp1' / 'budget.json').read_text())['charged']
        per = {p: sum(v for k, v in cp1.items() if f'_{cand(p, ARM2)}_' in k) for p in PARENTS}
        used = sum(chk.values()) + sum(cp1.values())
        ok, stop, proj = cp2_launch(used, per)
        print(json.dumps({'ok': ok, 'per_job_stop': stop, 'used_so_far': used, 'arm2_cp1_per_job': per,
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
