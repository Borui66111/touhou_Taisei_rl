#!/usr/bin/env python3
"""M123 (lane A, LONG): the combined perception fork (tti_fork_comb = fork2 fd2_m0 + tele_r6, per-action min first hit)
inside the B89-COMBO stack on the frontier rows Stage 1 Lunatic / Stage 4 Normal / Stage 3 Hard -- eval only.

Brief claude/taisei-rsi-worker-brief-20261213-d.md, lane A (supervisor Cycle 85). Criteria below are the brief's,
verbatim in substance (see cp1_rule / final_rule).
H123: replacing the v1 fork with the combined fork inside the B89-COMBO stack raises genuine dev clears on S3H + S1L +
  S4N.

THIN WRAPPER, no pinned file edited, no episode / replay / learned-request / fork code copied:
  * Base = the pinned M112 driver (m112_b89_combo.py 4f580ac7...: the pinned M98 child -> M93 child, M97 read-only
    observer, tti_shield_bomb BombGuard(ExtGuard h 30 fallback) + make_bomb_env, M104 stage observer, M112's
    learned-request layer) as used by the pinned M113 (m113_b89_frontier.py 11552eb2..., S1L / S4N) and the pinned M117
    (m117_s3h_confirm.py af9fcfd1..., S3H) drivers. Those drivers (and M121's) rebind M112's module names at import;
    this file snapshots M112's module namespace right after importing it, imports the others (pins checked), restores
    the snapshot and then rebinds M112 for M123 only (`bind`), so no earlier task's binding leaks in.
  * The combined fork is installed exactly as M121's ARM: `m121_combined_fork.install_comb(prefix, True)` (pinned
    m121 4c46d14c..., imported, not copied; it pins tti_fork_comb 6711c4e3..., tti_fork2 3e2597d1..., tti_fork_tele
    93599bb2...): a TaiseiEnv subclass keeps the observed projectile history and computes tti_fork_comb's frames from each
    decision snapshot; the S30F guard (M93 ExtGuard semantics) feeds the UNCHANGED tti_shield_ext.shield_action_ext a
    copy of the policy's observation vector with those 18 TTI entries; every 10th decision the v1 recompute must equal
    the policy's own TTI (fail closed). The M98 rule reads that guard's row, so it reads the combined fork too. The
    policy's own input is unchanged. Record <prefix>.comb.json (M121's format).
Arms (deterministic, 20k cap, stage and difficulty checked at reset and every step), per lineage 48500 / 48600 / 48700:
  REF = B89-COMBO exactly as M113 / M117: M106 ARM-B index-89 (cand m106_bomb_of_<p>; M112's pinned sha AND the M106
        runner manifest) + S30F (v1 fork) + pinned M98 rule + M112 learned layer (skill head unforced).
  ARM = the same model and stack (pseudo-cand m123_comb_of_<p>) + install_comb (combined fork in the S30F guard).
  V1C = (step 0 only) the ARM wrapper with tti_fork_comb.first_hit replaced, in that process only, by v1's frames
        (tti_fork2.first_hit mode 'v1') -> must equal REF exactly (the wrapper changes nothing but the fork).
Groups (cap 20k; value = 20,000 on a clear else alive frames): s1l = Stage 1 Lunatic (difficulty 4) val
  152000-152007; s4n = Stage 4 Normal (difficulty 2) val 152100-152107; s3h = Stage 3 Hard (difficulty 3) val
  152200-152207. Pipeline 152990 (S1L) / 152991 (S4N) / 152992 (S3H) (step 0 only, ARM). Dev 42152-42167: REF only in
  the step-0 identity re-runs of committed episodes (48600 / 42152 x 3 stages, + V1C on S1L); ARM only in CP2, only
  after a succeeded M123 CP1 measurement with cp1_unambiguous true (M112's cp2_gate with M123's marks) or an
  'M123 Amendment A' plan event. Sealed never. Lane A block 150000-159999; this task 152000-152999 only.
Genuine clear = M112's genuine (pinned m98.genuine at 20k: M97's native checks -- report cleared, stage_clear 1,
  game_over 0, practice 0, continues 0, frame < cap, unexplained-invulnerable 0; Bombs allowed; difficulty == [d]) AND
  M104's stage check.
CRITERIA (brief 2026-12-13-d, M123, verbatim in substance):
  CP1 (val, both arms, 72 pairs): pooled = sum ARM value / sum REF value over all 72 pairs; stage ratio likewise per
    stage. PASS iff pooled >= 1.03 AND every stage ratio >= 0.97 AND ARM genuine clears >= REF genuine clears - 2.
    Unambiguous (self-continue to CP2) iff pooled >= 1.06 AND every stage >= 1.00 AND ARM clears >= REF clears.
    FALSIFIED iff pooled < 1.00. Anything else: stop and wake the supervisor (a non-unambiguous pass also stops; a
    reported clear that is not genuine is an integrity stop, reported, not a criterion).
  CP2 (dev 42152-42167, ARM only, 144 eps): REF = the committed M113 CP2 B89 dev files (S1L 40/48, S4N 39/48) and the
    committed M117 CP2 B89 dev files (S3H 8/48); identity gated in step 0.
    SUPPORTED iff ARM pooled genuine dev clears >= 93/144 (REF 87) AND no stage loses > 2 clears vs REF AND pooled dev
    value ratio >= 1.02 AND every ARM reported clear genuine AND the lowest-seed ARM clear of each stage that improved
    (ARM clears > REF clears) replays open-loop digest-equal.
    FALSIFIED iff CP1 pooled < 1.00 or CP2 ARM clears <= 87. Otherwise INDETERMINATE.
REPORT ONLY (mechanism): per stage and lineage: override rate, guard != v1 share, telegraph-seen share, confirmed Bombs
  rule / learned per arm, killer class at each life loss (M93's fatal classifier: bullet_only / laser_proximate / both /
  neither), boss phase at death (Bomb record life losses + m56obs, M121's stock_summary).
BUDGET (brief): <= 5.0M decisions, hard stop 6.0M; jobs <= 330 min. Step 0 checks <= 250,000; CP1 3 jobs x 961,000
  (48 eps worst 960,720); CP2 (ARM only, 48 eps per job) launched only if used + 3 x per-job stop + replay reserve
  (3 x 20,015) <= 6.0M, per-job stop = min(960,720, (6.0M - used - reserve) // 3) AND each lineage's projection
  2 x (its ARM CP1 decisions) x 1.05 <= the per-job stop; else stop for the supervisor.
Modes: episode / replay (children), step0, m123-cp1 / m123-cp2 (runner entries), cp2-launch, collect, recompute,
  seed-scan.
AMENDMENT A (brief 2026-12-13-e lane A section 1, supervisor Cycle 87; added before any M123 dev ARM episode; the
  preregistered driver was sha d0accdd2...): CP1 T-20261128-407 was a MISS (S4N 0.947 < 0.97), not FALSIFIED. The
  supervisor continues to CP2 under G6 rule 3 (first miss). Two code changes only, both tested:
  * CP2 gate (`cp2_gate`, bound into M112 by `bind`): M112's pinned gate unchanged first (unambiguous CP1 pass, or a CP1
    pass + Amendment A); otherwise the first M123 CP1 measurement event that is not FALSIFIED (metrics.verdict !=
    'FALSIFIED' and metrics.cp1_pass present) followed in the ledger by an experiment_plan whose intervention starts
    with 'M123 Amendment A' and that cites it (parent_ids or metrics.cites). The pinned gate requires cp1_pass true,
    which a MISS does not have.
  * Secondary, stage-scoped claims (`secondary_rule`; computed in CP2 next to the unchanged primary `final_rule`): the
    comb fork is the stack for S3H and S1L only (fixed from CP1 val, never from dev); S4N keeps v1 (report only).
    S3H: SUPPORTED iff ARM S3H genuine dev clears >= 12/48 (REF 8) AND S3H dev value ratio >= 1.05 AND the
    lowest-seed ARM S3H clear replays open-loop digest-equal. S1L: SUPPORTED iff ARM S1L genuine dev clears >= 43/48
    (REF 40) AND S1L dev value ratio >= 1.00 AND the lowest-seed ARM S1L clear replays digest-equal. Otherwise
    NOT_SUPPORTED (no falsification claim). The collect step already replays the lowest-seed ARM clear of every stage.
  Primary criteria, models, children, seeds, caps, genuine test, REF dev files and budget are unchanged.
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
             'm121_combined_fork.py': '4c46d14c87d8407984aa821f900fffe9858f284f86affa6a48c60a9801f3b695',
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
        raise SystemExit(f'M123 pins differ: {bad}')


check_pins()
import m112_b89_combo as m112  # noqa: E402  (pinned)

_PRISTINE = dict(vars(m112))               # M112's own module namespace, before any other driver rebinds it
import m113_b89_frontier as m113  # noqa: E402,F401  (pinned; binds M112 for M113 at import -- undone by _restore)
import m117_s3h_confirm as m117  # noqa: E402  (pinned; binds M116 / M112 for M117 at import -- undone by _restore)
import m121_combined_fork as m121  # noqa: E402  (pinned; binds M112 for M121 at import -- undone by _restore)

m98, m104, m115 = m112.m98, m112.m104, m121.m115
TASK_ID, PREREG_MARK, CP1_MARK = 'M123', 'M123 preregistration', 'M123 CP1'
AMEND_A_MARK = 'M123 Amendment A'          # brief 2026-12-13-e (supervisor Cycle 87): opens CP2 after the CP1 MISS
OUT_DIR = HERE / 'evidence' / 'm123_comb_frontier_20261213'
RESULTS = _PRISTINE['RESULTS']
PARENTS = list(_PRISTINE['PARENTS'])
REF, ARM, V1C = 'b89', 'comb', 'v1chk'
WHO = (REF, ARM)
BOMB = _PRISTINE['BOMB']
NORMAL, HARD, LUNATIC = 2, 3, 4
CAP20 = _PRISTINE['CAP20']
EP_WORST = _PRISTINE['EP_WORST'][CAP20]                    # 20,015
STAGES = {'s1l': (1, LUNATIC, CAP20, list(range(152000, 152008))),
          's4n': (4, NORMAL, CAP20, list(range(152100, 152108))),
          's3h': (3, HARD, CAP20, list(range(152200, 152208)))}
GROUPS = ('s1l', 's4n', 's3h')
DEV_SEEDS = list(range(42152, 42168))
PIPELINE_SEEDS = list(range(152990, 153000))
PIPE = {'s1l': 152990, 's4n': 152991, 's3h': 152992}
SCAN_BLOCK = (152000, 152999)
LANE_A = (150000, 159999)                  # brief 2026-12-13-d: lane A owns 150000-159999; M123 uses 152000-152999
SEALED = set(range(43000, 43100))
USED = [(104000, 109999), (120000, 149999), (42152, 42167), (43000, 43099)]
# seed-scan text hits that are NOT seeds (checked by event id, value AND the metrics key that holds it; disclosed)
TEXT_NOT_SEED = {}
# committed B89 dev episodes (REF of CP2; identity in step 0)
M113_CP2 = RESULTS / m113.JOBS['cp2']                     # m113-cp2-20261212
M117_CP2 = RESULTS / m117.JOBS['cp2']                     # m117-cp2-20261212
REF_DEV = {'s1l': (M113_CP2, 'M113'), 's4n': (M113_CP2, 'M113'), 's3h': (M117_CP2, 'M117')}
REF_DEV_CLEARS = {'s1l': 40, 's4n': 39, 's3h': 8}         # brief (verified by the supervisor; recounted in compute)
ID_LINEAGE, ID_SEED = 48600, 42152
V1C_GROUP = 's1l'


def ref_dev_prefix(g, p, seed):
    return REF_DEV[g][0] / f'cp2-{p}' / 'cp2' / g / f'm106_bomb_of_{p}' / BOMB / str(seed)


IDENTITIES = {g: (f'm106_bomb_of_{ID_LINEAGE}', STAGES[g][0], STAGES[g][1], ID_SEED,
                  ref_dev_prefix(g, ID_LINEAGE, ID_SEED)) for g in GROUPS}
IDENTITIES[f'v1chk_{V1C_GROUP}'] = (f'm123_v1chk_of_{ID_LINEAGE}', STAGES[V1C_GROUP][0], STAGES[V1C_GROUP][1], ID_SEED,
                                    ref_dev_prefix(V1C_GROUP, ID_LINEAGE, ID_SEED))
CHECKS_LIMIT = 250_000
CP1_JOB_WORST = 2 * sum(len(v[3]) * EP_WORST for v in STAGES.values())             # 960,720
CP1_JOB_STOP = 961_000
CP2_ARM_JOB_WORST = len(DEV_SEEDS) * len(STAGES) * EP_WORST                        # 960,720
REPLAY_RESERVE = len(STAGES) * EP_WORST                                            # 60,045
BUDGET, TOTAL_HARD_STOP = 5_000_000, 6_000_000
CP2_PROJECTION_MARGIN = Fraction(105, 100)
JOBS = {'cp1': 'm123-cp1-20261213', 'cp2': 'm123-cp2-20261213'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-13-d)
CP1_POOLED, CP1_STAGE, CP1_CLEAR_SLACK = Fraction(103, 100), Fraction(97, 100), 2
UN_POOLED, UN_STAGE = Fraction(106, 100), Fraction(1)
FALSIFY_POOLED = Fraction(1)
CP2_CLEARS_MIN, CP2_REF_CLEARS, CP2_STAGE_SLACK, CP2_VALUE = 93, 87, 2, Fraction(102, 100)
# Amendment A secondary, stage-scoped claims (brief 2026-12-13-e): group -> (min ARM genuine dev clears, min value ratio)
SECONDARY = {'s3h': (12, Fraction(105, 100)), 's1l': (43, Fraction(1))}


def cand(p, who):
    return {REF: f'm106_bomb_of_{p}', ARM: f'm123_comb_of_{p}', V1C: f'm123_v1chk_of_{p}'}[who]


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of_arm(c):
    c = str(c)
    for w, pre in ((REF, 'm106_bomb_of_'), (ARM, 'm123_comb_of_'), (V1C, 'm123_v1chk_of_')):
        if c.startswith(pre):
            return w
    raise ValueError(f'not an M123 candidate: {c}')


def lineage_of(c):
    return int(str(c).rsplit('_', 1)[1])


def model_path(c):
    who_of_arm(c)
    return _PRISTINE['M106_RESULTS'] / f'cp1-{lineage_of(c)}' / f'm106_bomb_of_{lineage_of(c)}' / 'cp2_model_phase89.pt'


def committed_model_sha(c):
    """Every M123 arm is B89: M112's pinned sha AND the M106 runner manifest line (else None)."""
    who_of_arm(c)
    p = lineage_of(c)
    rel = f'm106_bomb_of_{p}/cp2_model_phase89.pt'
    man = {r: h for h, _, r in (l.partition('  ') for l in
                                (_PRISTINE['M106_RESULTS'] / f'cp1-{p}' / 'SHA256SUMS').read_text().splitlines())}
    sha = _PRISTINE['B89_SHA'][p]
    return sha if man.get(rel) == sha else None


def _m112_who(c):
    """M112's view: every M123 arm is the learned-Bomb arm (learned layer installed, learned record required)."""
    who_of_arm(c)
    return _PRISTINE['B89']


# ------------------------------------------------------------------ seed gate (tested)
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
    if w == V1C or group is None:
        return False
    if a.check:
        return seed in PIPELINE_SEEDS and not a.dev and w == ARM
    evs = m112._events() if events is None else events
    if a.dev:
        return w == ARM and seed in DEV_SEEDS and m112.prereg_id(evs) is not None and m112.cp2_gate(evs) is not None
    return seed in STAGES[group][3] and m112.prereg_id(evs) is not None


# ------------------------------------------------------------------ CP2 gate (Amendment A; tested)
def cp2_gate(events):
    """M112's pinned gate (with M123's marks) first; else (Amendment A) the first M123 CP1 measurement event that records
    a checkpoint outcome (metrics.cp1_pass present) and is not FALSIFIED, followed in the ledger by an experiment_plan
    whose intervention starts with 'M123 Amendment A' and that cites it (parent_ids or metrics.cites); else None."""
    g = _PRISTINE['cp2_gate'](events)
    if g is not None:
        return g
    cp1 = None
    for i, e in enumerate(events):
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) and 'cp1_pass' in m:
            if m.get('verdict') == 'FALSIFIED':
                return None
            cp1 = (i, e['event_id'])
            break
    if cp1 is None:
        return None
    for e in events[cp1[0] + 1:]:
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(AMEND_A_MARK) and \
                cp1[1] in list(e.get('parent_ids') or []) + list((e.get('metrics') or {}).get('cites') or []):
            return cp1[1]
    return None


# ------------------------------------------------------------------ binding
def _restore():
    """M112's module namespace exactly as it was right after its own import (undoes M113 / M117 / M121 bindings)."""
    cur = vars(m112)
    for k in [k for k in cur if k not in _PRISTINE]:
        delattr(m112, k)
    for k, v in _PRISTINE.items():
        if cur.get(k) is not v:
            setattr(m112, k, v)


def bind(extra_cands=()):
    _restore()
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK,
                     OUT_DIR=OUT_DIR, STAGES=STAGES, GROUPS=GROUPS, DEV_SEEDS=DEV_SEEDS,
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
def ratio(arm_vals, ref_vals):
    return Fraction(sum(arm_vals), sum(ref_vals))


def cp1_rule(v, clears, all_clears_genuine):
    """v = {group: {REF: [values], ARM: [values]}} (paired, equal counts), clears = {group: {REF: n, ARM: n}} genuine."""
    st = {g: ratio(v[g][ARM], v[g][REF]) for g in GROUPS}
    pooled = ratio([x for g in GROUPS for x in v[g][ARM]], [x for g in GROUPS for x in v[g][REF]])
    ca, cr = sum(clears[g][ARM] for g in GROUPS), sum(clears[g][REF] for g in GROUPS)
    ok = bool(pooled >= CP1_POOLED and all(r >= CP1_STAGE for r in st.values()) and ca >= cr - CP1_CLEAR_SLACK)
    un = bool(ok and pooled >= UN_POOLED and all(r >= UN_STAGE for r in st.values()) and ca >= cr)
    if pooled < FALSIFY_POOLED:
        verdict = 'FALSIFIED'
    elif ok:
        verdict = 'PASS_UNAMBIGUOUS' if un else 'PASS_STOP'
    else:
        verdict = 'MISS_STOP'
    integrity_stop = not bool(all_clears_genuine)
    return {'stage_ratios': st, 'pooled_ratio': pooled, 'genuine_clears': {ARM: ca, REF: cr}, 'per_stage_clears': clears,
            'pass': ok, 'unambiguous_pass': un, 'verdict': verdict,
            'all_reported_clears_genuine': bool(all_clears_genuine), 'integrity_stop': integrity_stop,
            'self_continue': bool(un and not integrity_stop),
            'thresholds': {'pooled': CP1_POOLED, 'stage': CP1_STAGE, 'clear_slack': CP1_CLEAR_SLACK,
                           'un_pooled': UN_POOLED, 'un_stage': UN_STAGE, 'falsify_pooled_below': FALSIFY_POOLED}}


def final_rule(v, clears, arm_all_genuine, replay_ok, cp1_pooled):
    """CP2 (dev, ARM vs committed REF): see the module docstring. replay_ok = {group: bool} for the lowest-seed ARM clear
    of each group; only groups that improved (ARM clears > REF clears) are required."""
    ca, cr = sum(clears[g][ARM] for g in GROUPS), sum(clears[g][REF] for g in GROUPS)
    pooled = ratio([x for g in GROUPS for x in v[g][ARM]], [x for g in GROUPS for x in v[g][REF]])
    improved = [g for g in GROUPS if clears[g][ARM] > clears[g][REF]]
    cond = {'arm_clears_min': ca >= CP2_CLEARS_MIN,
            'no_stage_loses_more_than_2': all(clears[g][ARM] >= clears[g][REF] - CP2_STAGE_SLACK for g in GROUPS),
            'pooled_value_ratio': pooled >= CP2_VALUE, 'arm_all_clears_genuine': bool(arm_all_genuine),
            'improved_stage_replays': all(bool(replay_ok.get(g)) for g in improved)}
    if all(cond.values()):
        verdict = 'SUPPORTED'
    elif Fraction(cp1_pooled) < FALSIFY_POOLED or ca <= CP2_REF_CLEARS:
        verdict = 'FALSIFIED'
    else:
        verdict = 'INDETERMINATE'
    return {'genuine_clears': {ARM: ca, REF: cr}, 'per_stage_clears': clears, 'pooled_value_ratio': pooled,
            'stage_ratios': {g: ratio(v[g][ARM], v[g][REF]) for g in GROUPS}, 'improved_stages': improved,
            'conditions': cond, 'verdict': verdict,
            'thresholds': {'arm_clears_min': CP2_CLEARS_MIN, 'ref_clears': CP2_REF_CLEARS,
                           'stage_slack': CP2_STAGE_SLACK, 'pooled_value': CP2_VALUE}}


def secondary_rule(v, clears, replay_ok):
    """Amendment A stage-scoped claims (S3H, S1L): v / clears as final_rule (ARM vs committed REF dev), replay_ok =
    {group: bool} for the lowest-seed ARM clear of that group. No falsification claim."""
    out = {}
    for g, (cmin, rmin) in SECONDARY.items():
        r = ratio(v[g][ARM], v[g][REF])
        cond = {'arm_clears_min': clears[g][ARM] >= cmin, 'value_ratio': r >= rmin,
                'lowest_clear_replay': bool(replay_ok.get(g))}
        out[g] = {'arm_clears': clears[g][ARM], 'ref_clears': clears[g][REF], 'value_ratio': r, 'conditions': cond,
                  'thresholds': {'arm_clears_min': cmin, 'value_ratio': rmin},
                  'verdict': 'SUPPORTED' if all(cond.values()) else 'NOT_SUPPORTED'}
    return out


def cp2_launch(used_so_far, arm_cp1_per_job):
    """-> (ok, per-job stop, projections): used + 3 x stop + replay reserve <= 6.0M, stop = min(worst, (6.0M - used -
    reserve) // 3), each lineage's projection 2 x (its ARM CP1 decisions) x 1.05 <= stop."""
    stop = min(CP2_ARM_JOB_WORST, (TOTAL_HARD_STOP - int(used_so_far) - REPLAY_RESERVE) // 3)
    proj = {p: 2 * Fraction(int(d)) * CP2_PROJECTION_MARGIN for p, d in arm_cp1_per_job.items()}
    ok = stop > 0 and int(used_so_far) + 3 * stop + REPLAY_RESERVE <= TOTAL_HARD_STOP and \
        all(x <= stop for x in proj.values())
    return bool(ok), int(stop), proj


# ------------------------------------------------------------------ seed scan (M121's rule, lane A block)
def seed_scan(block=SCAN_BLOCK):
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m123_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m123-')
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
                if key is not None and (e.get('metrics') or {}).get(key) == int(x) and json.dumps(body).count(x) == 1:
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


bind()   # every process (runner, children) rebinds M112 for M123 before use (after the other drivers' import binds)


# ------------------------------------------------------------------ children
def install_v1chk(prefix):
    """V1C only (identity, step 0): in this process only, tti_fork_comb.first_hit returns v1's frames (tti_fork2 mode
    'v1', the same call M121's own sync check uses); then M121's install_comb unchanged. Record member 'v1chk'."""
    import numpy as np
    import tti_fork2 as f2
    import tti_fork_comb as fc

    def v1_first_hit(snapshot, history, horizon=fc.HORIZON, actions=None, tele=True):
        a, i2 = f2.first_hit(snapshot, None, 'v1', horizon=horizon, actions=actions)
        info = {'n_proj': i2['n_proj'], 'n_fd1': i2['n_fd1'], 'n_fd2': i2['n_fd2'], 'n_tele_lasers': 0,
                'n_tele_segments': 0, 'tele_changed': 0, 'first_fork2': [int(v) for v in a], 'first_tele': None}
        return np.asarray(a, dtype=np.int64), info
    fc.first_hit = v1_first_hit
    rec = m121.install_comb(prefix, True)
    rec.update(member='v1chk', tele_r=None, fork2=['v1', 0.0])
    return rec


def cmd_episode(argv):
    """M112's child sequence (apply, seed gate, M104 stage observer, learned layer, m98 child); ARM adds M121's
    install_comb (V1C: install_v1chk) before the m98 child; REF = M112's child unchanged (= M113 / M117 B89)."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M123: no forced Bomb steps')
    who = who_of_arm(a.cand)
    if who == V1C and not a.identity:
        sys.exit('M123: the v1 wrapper check runs as an identity episode only')
    bind(extra_cands=[a.cand] if who == V1C else ())
    g = m112.group_of(a.stage, a.difficulty)
    m112.apply(g, 'cp2' if a.dev else 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M123 episode: seed / model / gate refused')
    m104.install_stage_obs(a.stage)
    m112.install_learned(a.out_prefix)
    if who == ARM:
        m121.install_comb(a.out_prefix, True)
    elif who == V1C:
        install_v1chk(a.out_prefix)
    return m98.cmd_episode(argv)


# ------------------------------------------------------------------ runner
def run_specs(cp, p):
    """M112's seed-major queue (REF then ARM per seed and stage); CP2: ARM only."""
    s = m112.specs(cp, p)
    return s if cp == 'cp1' else [x for x in s if who_of_arm(x[1]) == ARM]


def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


def cmd_runner(a, cp):
    m93 = m112.apply(GROUPS[0], cp)
    if m112.prereg_id() is None:
        sys.exit('M123 needs its preregistration in the ledger')
    if not checks_passed():
        sys.exit('M123 needs passing step-0 checks (checks/checks.json)')
    if cp == 'cp2' and m112.cp2_gate(m112._events()) is None:
        sys.exit('M123 CP2 needs an unambiguous CP1 pass measurement event or an M123 Amendment A')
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


# ------------------------------------------------------------------ REF dev (committed M113 / M117 CP2 B89)
def load_ref_dev():
    """REF dev = the committed M113 CP2 (S1L, S4N) and M117 CP2 (S3H) B89 episodes: runner manifests checked, then
    M112's load (all integrity checks, learned record required) under that task's id with only that lineage's B89."""
    res = {g: [] for g in GROUPS}
    for p in PARENTS:
        for root, task, groups in ((M113_CP2, 'M113', ('s1l', 's4n')), (M117_CP2, 'M117', ('s3h',))):
            d = root / f'cp2-{p}'
            bad = m115.check_manifest(d)
            if bad:
                raise RuntimeError(f'{task} CP2 manifest mismatch in {d}: {bad[:3]}')
            with m115.rebound(TASK_ID=task, ALL_CANDS=[f'm106_bomb_of_{p}'], GROUPS=groups):
                eps = m112.load(d, 'cp2')
            if eps is None:
                return None
            for g in groups:
                res[g] += eps[g]
    return res


# ------------------------------------------------------------------ compute
def comb_ok(x):
    ok, r = m121.comb_record_ok(x)
    return ok, r


def load(out_dir, cp):
    if cp == 'cp1':
        eps = m112.load(out_dir, cp)
    else:
        with m115.rebound(ALL_CANDS=[cand(p, ARM) for p in PARENTS]):
            arm = m112.load(out_dir, cp)
        ref = load_ref_dev() if arm is not None else None
        eps = None if ref is None else {g: ref[g] + arm[g] for g in GROUPS}
    if eps is None:
        return None
    for g in eps:
        for x in eps[g]:
            x['who'] = who_of_arm(x['cand'])
            has_comb = pathlib.Path(f"{x['prefix']}.comb.json").exists()
            if x['who'] == ARM:
                ok, r = comb_ok(x)
                if not ok:
                    raise RuntimeError(f"comb-record integrity failure in {x['prefix']}")
                x['comb'] = r
            elif has_comb or pathlib.Path(f"{x['prefix']}.fork2.json").exists():
                raise RuntimeError(f"REF episode with a fork record in {x['prefix']}")
    return eps


FATAL_KEYS = ('bullet_only', 'laser_proximate', 'both', 'neither')


def mech_group(eps):
    """Report-only mechanism of one arm on one stage (per lineage and pooled)."""
    def one(xs):
        dec = sum(int(x['ep']['decisions']) for x in xs)
        src = {k: 0 for k in ('rule', 'learned', 'both')}
        for x in xs:
            for k, v in m112.bomb_sources(x['bomb'], x['learned']).items():
                src[k] += v['confirmed']
        fatal = {k: sum(int((x['ep'].get('fatal') or {}).get(k, 0)) for x in xs) for k in FATAL_KEYS}
        out = {'episodes': len(xs), 'decisions': dec,
               'override_rate': Fraction(sum(int(x['ep']['overrides']) for x in xs), dec) if dec else None,
               'confirmed_bombs_by_source': src, 'killer_class': fatal,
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


def compute(out_dir, cp, cp1_pooled=None):
    eps = load(out_dir, cp)
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    rep, v, c, all_gen, arm_gen, mech = {}, {}, {}, True, True, {}
    for g in GROUPS:
        m112.apply(g, cp)
        rep[g] = {w: m112.arm_report([x for x in eps[g] if x['who'] == w], g) for w in WHO}
        v[g] = {w: [x['ep']['value20'] for x in eps[g] if x['who'] == w] for w in WHO}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in WHO}
        all_gen = all_gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in WHO)
        arm_gen = arm_gen and rep[g][ARM]['genuine_clears'] == rep[g][ARM]['reported_clears']
        mech[g] = {w: mech_group([x for x in eps[g] if x['who'] == w]) for w in WHO}
    out = {'report': rep, 'all_reported_clears_genuine': all_gen, 'genuine_clears': c, 'mechanism': mech}
    if cp == 'cp1':
        out['rule'] = cp1_rule(v, c, all_gen)
    else:
        rok, rr = {}, {}
        for g in GROUPS:
            low = rep[g][ARM]['lowest_clear']
            rp = pathlib.Path(out_dir) / f'replay_{ARM}_{g}' / 'replay.json'
            rj = json.loads(rp.read_text()) if rp.exists() else None
            rok[g] = bool(rj and rj.get('pass') and low is not None and rj.get('digest_equal')
                          and [int(rj['seed']), lineage_of(rj['cand'])] == low and who_of_arm(rj['cand']) == ARM)
            rr[g] = {'lowest_clear': low, 'replayed': rj is not None, 'ok': rok[g],
                     'steps': None if rj is None else rj['steps']}
        out['replays'] = rr
        if cp1_pooled is None:
            cp1_pooled = Fraction(json.loads((pathlib.Path(out_dir) / 'cp1.json').read_text())['rule']['pooled_ratio'])
        out['rule'] = final_rule(v, c, arm_gen, rok, cp1_pooled)
        out['secondary'] = secondary_rule(v, c, rok)
        out['ref_dev_clears_match_brief'] = {g: c[g][REF] == REF_DEV_CLEARS[g] for g in GROUPS}
    out['verdict'] = out['rule']['verdict']
    b = pathlib.Path(out_dir) / cp / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def cmd_collect(a):
    """Copy committed runner outputs (manifests checked) into OUT_DIR/<cp>; CP2: replay the lowest-seed genuine ARM dev
    clear per stage in a fresh process (criterion for the stages that improved, report otherwise); write <cp>.json."""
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
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'decisions', 'replay_decisions', 'replays')},
                     default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0 checks (before the preregistration)
def cmd_step0(a):
    """Pins, model gates, seed scan; REF identity with the committed M113 CP2 (S1L, S4N) / M117 CP2 (S3H) B89 dev
    episode 48600 / 42152; V1C (ARM wrapper, v1 frames) == the committed S1L episode; ARM (lineage 48600) on one
    pipeline seed per stage (comb record + sync checks, stage / difficulty, learned skill check, Bombs by source);
    open-loop replays of the ARM pipeline episodes."""
    m93 = m112.apply(GROUPS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': {f: _sha256(HERE / f) for f in list(PIN_PREFIX) + list(FULL_PINS)},
           'seed_scan': seed_scan(),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'models': {c: {'path': str(model_path(c).relative_to(HERE)), 'sha256': m112.sha256(model_path(c)),
                          'committed': committed_model_sha(c)} for c in ALL_CANDS},
           'ref_dev_manifests': {f'{r.name}/cp2-{p}': not m115.check_manifest(r / f'cp2-{p}')
                                 for r in (M113_CP2, M117_CP2) for p in PARENTS}}
    res['models_ok'] = all(v['sha256'] == v['committed'] for v in res['models'].values())
    if not (res['models_ok'] and res['seed_scan']['free'] and all(res['ref_dev_manifests'].values())):
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
        sys.exit('checks: model gates, REF dev manifests or seed scan failed')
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

    def pipe_pre(g):
        return out / 'pipeline' / g / cand(48600, ARM) / BOMB / str(PIPE[g])

    jobs = []
    for k, (c, st, d, seed, _) in IDENTITIES.items():
        g = m112.group_of(st, d)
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
            jobs.append(lambda k=f'pipeline_{g}', cm=m93_.episode_cmd(a, cand(48600, ARM), st, d, PIPE[g], BOMB, pre,
                                                                      check=True), p=pre: run(k, cm, p, EP_WORST))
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
        eq = m121.identity_compare(pre, ref)
        mine = json.loads(pathlib.Path(f'{pre}.json').read_text())
        cp_ = pathlib.Path(f'{pre}.comb.json')
        cr = json.loads(cp_.read_text()) if cp_.exists() else None
        if who_of_arm(c) == V1C:
            eq['comb_record_v1chk'] = bool(cr and cr['member'] == 'v1chk' and cr['guard_differs_from_v1'] == 0
                                           and cr['decisions'] == mine['decisions']
                                           and cr['sync_checks'] == len(range(0, cr['decisions'], m121.CHECK_EVERY)))
        else:
            eq['no_fork_record'] = cr is None and not pathlib.Path(f'{pre}.fork2.json').exists()
        res['identity'][k] = {'ref': str(pathlib.Path(ref).relative_to(HERE)), 'equal': eq, 'pass': all(eq.values()),
                              'frames': mine['report']['frames'], 'bombs': mine['report'].get('bombs_used'),
                              'cleared': bool(mine['report'].get('cleared')), 'decisions': mine['decisions']}
    res['pipeline'] = {}
    for g in GROUPS:
        st, d, cap, _ = STAGES[g]
        m112.apply(g, 'cp1')
        pre = pipe_pre(g)
        e = json.loads(pathlib.Path(f'{pre}.json').read_text())
        bomb = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
        learned = json.loads(pathlib.Path(f'{pre}.learned.json').read_text())
        x = {'prefix': pre, 'ep': e, 'obs': json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text())}
        ok, cr = comb_ok(x)
        stg = m104._stage_rec(pre)
        trace = m98.read_gz(f'{pre}.trace.jsonl.gz')
        res['pipeline'][g] = {
            'seed': PIPE[g], 'frames': e['report']['frames'], 'cleared': bool(e['report'].get('cleared')),
            'deaths': e['report']['deaths'], 'bombs_used': e['report'].get('bombs_used'),
            'difficulty_values': e['difficulty_values'], 'stage_ok': m104.stage_ok(stg, x['obs'], st),
            'learned_ok': learned['trace_checked'] == learned['decisions'] == e['decisions'],
            'bombs_by_source': m112.bomb_sources(bomb, learned), 'comb_record_ok': ok,
            'comb': {k: cr[k] for k in ('decisions', 'sync_checks', 'n_proj', 'n_fd2', 'decisions_with_telegraph',
                                        'n_tele_segments', 'tele_changed', 'guard_differs_from_fork2',
                                        'guard_differs_from_v1', 'overrides', 'fork2_overrides', 'v1_overrides',
                                        'fallbacks')} if cr else None,
            'override_rate': Fraction(int(e['overrides']), int(e['decisions'])),
            'mechanism': m121.mech_override_before_death(trace), 'fatal': e.get('fatal'),
            'genuine': m112.genuine(x, g) if e['report'].get('cleared') else None}
    res['replay'] = {}
    for g in GROUPS:
        r = json.loads((out / 'replay' / g / 'replay.json').read_text())
        res['replay'][g] = {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths', 'won',
                                                   'bombs_used', 'bomb_steps')}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    pl = res['pipeline']
    res['pass'] = bool(res['models_ok'] and res['seed_scan']['free']
                       and all(v['pass'] for v in res['identity'].values())
                       and all(v['stage_ok'] and v['learned_ok'] and v['comb_record_ok']
                               and v['difficulty_values'] == [STAGES[g][1]] for g, v in pl.items())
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
    for name, stop in (('m123-cp1', CP1_JOB_STOP), ('m123-cp2', CP2_ARM_JOB_WORST)):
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
    if a.mode in ('m123-cp1', 'm123-cp2'):
        return cmd_runner(a, a.mode.split('-')[1])
    if a.mode == 'step0':
        return cmd_step0(a)
    if a.mode == 'collect':
        return cmd_collect(a)
    if a.mode == 'cp2-launch':
        chk = json.loads((pathlib.Path(a.out_dir) / 'checks' / 'budget.json').read_text())['charged']
        cp1 = json.loads((pathlib.Path(a.out_dir) / 'cp1' / 'budget.json').read_text())['charged']
        per = {p: sum(v for k, v in cp1.items() if f'_{cand(p, ARM)}_' in k) for p in PARENTS}
        used = sum(chk.values()) + sum(cp1.values())
        ok, stop, proj = cp2_launch(used, per)
        print(json.dumps({'ok': ok, 'per_job_stop': stop, 'used_so_far': used, 'arm_cp1_per_job': per,
                          'projection': {str(k): str(v) for k, v in proj.items()}}, indent=1))
        return 0 if ok else 1
    if a.mode == 'recompute':
        r = compute(a.out_dir, a.cp)
        prev = json.loads((pathlib.Path(a.out_dir) / f'{a.cp}.json').read_text())
        same = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), default=str,
                                                                                  sort_keys=True)
                   for k in ('rule', 'secondary'))
        print(json.dumps({'verdict': r.get('verdict'), f'{a.cp}_reproduced': same}, default=str))
        return 0 if same else 1
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    return 1


if __name__ == '__main__':
    sys.exit(main())
