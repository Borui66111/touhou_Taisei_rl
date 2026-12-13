#!/usr/bin/env python3
"""M121 (lane B, LONG): combined fork = fork2 fd2_m0 + laser telegraphs tele_r6 (tti_fork_comb.py, per-action first
hit = min) in the S30F shield of LATE-107-COMBO on Stages 5/6 -- eval only. REF = M119's ARM (fork2 alone).

Brief claude/taisei-rsi-worker-brief-20261213-b.md, lane B (supervisor Cycle 83). Criteria below are the brief's,
verbatim in substance (see cp1_rule / final_rule).
H121: adding laser telegraph hazards (tele_r6, M120) on top of the kinematic fork (fd2_m0, M119) lifts Stage 6 Easy
  survival over fork2 alone without hurting Stage 5 Easy / Stage 3 Normal. The two forks cover different S6 killers
  (fork2: nonlinear NOCLEAR bullets; telegraphs: class-A lasers -- M118, M120 step 0).

STEP 0 (committed separately): m121_step0.py + tti_fork_comb.py + declaration (commit 7d290980, before any metric);
  result evidence/m121_combined_fork_20261213/step0/selection.json (gate: comb new-alarm rate <= 2.5 %; must record
  gate_pass true before any episode here).

THIN WRAPPER over the M115 driver pinned by sha256 (m115_late_combo.py 6ac5d535..., over the pinned m112_b89_combo.py
4f580ac7... -> pinned m98 f40ef906..., tti_shield_bomb c3c14a5b..., M93 / M97 / M104 / M105 children) and over lane A's
M119 driver (m119_kinematic_fork.py, pinned by sha256; its install_fork2 IS the REF arm). No pinned file is edited;
tti_shield_ext.py (4690b012...), oracle_lookahead.py (558d2791...), tti_fork2.py (3e2597d1...), tti_fork_tele.py
(93599bb2...) and m120_laser_telegraph.py are untouched (m120 is pinned, not imported).
Arms (identical stack, one variable), per lineage 48500 / 48600 / 48700:
  REF = M119 ARM exactly: LATE-107-COMBO (M111 ARM-L index-107 model, M115's pinned LATE sha AND the M111 runner
        manifest) + S30F + pinned M98 rule + M112 learned-request layer, with m119_kinematic_fork.install_fork2(prefix,
        'fd2', 0.0) (pseudo-cand m121_f2_of_<p>; record <prefix>.fork2.json, M119's format).
  ARM = the same model and stack (pseudo-cand m121_comb_of_<p>) whose S30F guard (M93 ExtGuard semantics) feeds the
        UNCHANGED tti_shield_ext.shield_action_ext a copy of the policy's observation vector whose 18 TTI entries are
        tti_fork_comb's combined first-hit frames: min(fork2 fd2_m0, tele_r6) per action (union of hazard sets; tele_r6
        also carries v1's constant-velocity projectiles -- disclosed in tti_fork_comb). The M98 rule reads that guard's
        row (t_new <= 10), so it reads the combined fork too. The policy's own input is unchanged.
        Plumbing (install_comb): as M119's install_fork2 (a TaiseiEnv subclass keeps the ProjectileHistory and computes
        the frames from each decision snapshot at observation time, keyed by the observation object; every
        CHECK_EVERY-th decision the v1 recompute must equal tti_shield.predicted_first_hit of the policy's own
        observation, fail closed). Record <prefix>.comb.json: decisions, sync checks, fd1 / fd2 rows, telegraph
        lasers / segments, decisions with a telegraph, action frames the telegraphs changed vs fork2, decisions whose
        guard action differs from the fork2 guard's / the v1 guard's on the same observation (report), overrides vs
        fork2 / v1 overrides.
  F2CHK (step 0 only; identity flag): the ARM wrapper with the telegraph part OFF (tti_fork_comb tele=False = fork2
        frames unchanged) -> must equal M119's committed ARM episode exactly (the wrapper changes nothing but the fork).
Groups: s5e = Stage 5 Easy (30k cap; value 30,000 on clear), val 146000-146007; s6e = Stage 6 Easy (30k),
  val 146100-146107; s3n = Stage 3 Normal (20k), val 146200-146207. Pipeline 146990-146999 (step 0 checks only). Dev
  42152-42167 only in CP2 (ARM only), only after a succeeded M121 CP1 measurement with cp1_unambiguous true (M112's
  cp2_gate with M121's marks) or an 'M121 Amendment A' plan event. Sealed never. Lane A's 139000-139999 only as
  identity re-runs of committed M119 episodes (brief step 0: M119 CP1 ARM 48600 139000 / 139100 / 139200; CP2: M119
  CP2 ARM 48600 / 42152); outputs under this task's evidence dir only.
Genuine clear = M112's genuine (pinned m98.genuine at 20k / M105 genuine30 at 30k: M97's native checks, Bombs allowed,
  difficulty == [d]; AND M104's stage check).
CRITERIA (brief 2026-12-13-b, M121):
  CP1 (val, both arms, 24 eps per arm per stage): PASS iff ARM/REF S6E >= 1.05 AND S5E >= 0.97 AND S3N >= 0.97;
    unambiguous iff S6E >= 1.10 AND S5E >= 1.00 AND S3N >= 1.00 (self-continue to CP2); FALSIFIED iff S6E < 1.00. Any
    other result -> stop and wake the supervisor. (A pass that is not unambiguous also stops. A reported clear that is
    not genuine is an integrity failure: reported, and it stops the task for the supervisor; not a criterion.)
  CP2 (dev, ARM only): 3-episode REF identity gate (48600 / 42152 x S5E, S6E, S3N through this file's REF child == the
    committed M119 CP2 fork2 dev files; mismatch -> stop) -> ARM on dev 42152-42167 x 3 lineages (144 eps); REF = the
    committed M119 CP2 (S5E 20,349.75 / 17 clears, S6E 19,601.02 / 0, S3N 17,861.31 / 35).
    SUPPORTED iff S6E ARM/REF >= 1.05 AND pooled (S5E+S6E) >= 1.02 AND S3N >= 0.97 AND ARM S5E genuine clears >= 14
    AND all reported clears genuine. First S6 capability (separate claim): ARM S6E genuine clears >= 3/48 AND the
    lowest-seed clear replays digest-equal. FALSIFIED iff S6E < 1.00 OR pooled < 0.98. Else INDETERMINATE. Replay the
    lowest-seed ARM S5E and S3N dev clears.
  Ratios = pooled mean value ARM / pooled mean value REF (value = cap if cleared else alive frames).
REPORT ONLY: per lineage; override rate (note any stage > 15 % of alive decisions); telegraph-seen share; guard action
  != fork2 share; Bombs by source (rule vs learned) and whether the Bomb stock is empty at death in the final boss phase
  reached (m97obs / trace, where logged); S6 life losses with an override in the prior 30 decisions; boss phase at death.
BUDGET (brief): <= 6.0M, hard stop 7.2M. Step 0 (committed, STEP0); checks <= 300,000; CP1 3 jobs x 1,281,000 (48 eps
  worst 1,280,720); CP2 (ARM only) launched only if used + 3 x per-job stop + reserve (identity 80,045 + replays
  80,045) <= 7.2M, per-job stop = min(1,280,720, (7.2M - used - reserve) // 3) AND each lineage's projection
  2 x (its ARM CP1 decisions) x 1.05 <= the per-job stop; else stop for the supervisor. Jobs <= 330 min.
Modes: episode / replay (children), step0, m121-cp1 / m121-cp2 (runner entries), cp2-launch, cp2-identity, collect,
  recompute, seed-scan.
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
FULL_PINS = {'m115_late_combo.py': '6ac5d535944b2bdec41a9f130e66684beb6c16e58b4d39251d526ac2fd3cd20f',
             'm112_b89_combo.py': '4f580ac7a5ccdc1da50b246ae9357ec3b7bbaa364559a56e326c7ad76e0505a9',
             'tti_fork2.py': '3e2597d1986a0f2e95c25d615ed34ac25948229321bcb77672843ede0ff420f9',
             'tti_fork_tele.py': '93599bb2b29c3b9fe9daff5bdf6c8818a82cfad19b72fe202a6ae5420c6faa6b',
             'm119_kinematic_fork.py': '2fd81dbf551be68c837ee5093f9c21c50a44461224986a9701ccd5ebbb62def8',
             'm120_laser_telegraph.py': '3c68a0850b7b21db15f96ccfc7ed032144356f5b9ff4050ee8a8dbb5a68d00d7',
             'tti_fork_comb.py': '6711c4e340bf6a3aa1b9b9cd05df2ff610b42ea9df8c155282c3cf8c6f737896'}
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
        raise SystemExit(f'M121 pins differ: {bad}')


check_pins()
import m115_late_combo as m115  # noqa: E402  (pinned)
import m119_kinematic_fork as m119  # noqa: E402  (pinned; binds M112 for M119 at import, rebound below)

m112 = m115.m112
m98, m104 = m112.m98, m112.m104
TASK_ID, PREREG_MARK, CP1_MARK = 'M121', 'M121 preregistration', 'M121 CP1'
AMEND_A_MARK = 'M121 Amendment A'          # no amendment exists; m112.cp2_gate also opens on an unambiguous CP1 pass
OUT_DIR = HERE / 'evidence' / 'm121_combined_fork_20261213'
RESULTS = m112.RESULTS
PARENTS = m112.PARENTS
REF, ARM, F2C = 'fork2', 'comb', 'f2chk'
WHO = (REF, ARM)
BOMB = m112.BOMB
EASY, NORMAL = 1, 2
CAP30, CAP20 = m112.CAP30, m112.CAP20
EP_WORST = m112.EP_WORST
FORK2 = ('fd2', 0.0)                       # = M119's selected member (REF), tti_fork_comb.FORK2
CHECK_EVERY = 10
STAGES = {'s5e': (5, EASY, CAP30, list(range(146000, 146008))),
          's6e': (6, EASY, CAP30, list(range(146100, 146108))),
          's3n': (3, NORMAL, CAP20, list(range(146200, 146208)))}
GROUPS = ('s5e', 's6e', 's3n')
LATE_GROUPS = ('s5e', 's6e')
DEV_SEEDS = list(range(42152, 42168))
PIPELINE_SEEDS = list(range(146990, 147000))
PIPE = {'s5e': 146990, 's6e': 146991, 's3n': 146992}
SCAN_BLOCK = (146000, 146999)
LANE_B = (146000, 146999)                  # brief: lane B 146000-146999 (M121)
SEALED = set(range(43000, 43100))
USED = [(104000, 109999), (120000, 129999), (130000, 139999), (140000, 145999), (42152, 42167), (43000, 43099)]
# seed-scan text hits that are NOT seeds (checked by event id, value AND the metrics key that holds it; disclosed):
TEXT_NOT_SEED = {('T-20261128-223', 146285): 'tpoc_alive'}   # M73 CP1 metrics.tpoc_alive = alive frames of T_poc
_M119_CP1 = RESULTS / 'm119-cp1-20261212' / 'cp1-48600' / 'cp1'
IDENTITIES = {
    's5e': ('m121_f2_of_48600', 5, EASY, 139000, _M119_CP1 / 's5e' / 'm119_f2_of_48600' / 'bomb' / '139000'),
    's6e': ('m121_f2_of_48600', 6, EASY, 139100, _M119_CP1 / 's6e' / 'm119_f2_of_48600' / 'bomb' / '139100'),
    's3n': ('m121_f2_of_48600', 3, NORMAL, 139200, _M119_CP1 / 's3n' / 'm119_f2_of_48600' / 'bomb' / '139200'),
    'f2chk_s5e': ('m121_f2chk_of_48600', 5, EASY, 139000,
                  _M119_CP1 / 's5e' / 'm119_f2_of_48600' / 'bomb' / '139000')}
STEP0 = 1_060_362                          # step-0 re-simulation (committed step0/selection.json 'decisions')
STEP0_SMOKE = 14_317                       # plumbing smoke outside every sample (committed smoke/)
CHECKS_LIMIT = 300_000
CP1_JOB_WORST = 2 * sum(len(v[3]) * EP_WORST[v[2]] for v in STAGES.values())          # 1,280,720
CP1_JOB_STOP = 1_281_000
CP2_ARM_JOB_WORST = sum(len(DEV_SEEDS) * EP_WORST[v[2]] for v in STAGES.values())       # 1,280,720
IDENTITY_WORST = sum(EP_WORST[v[2]] for v in STAGES.values())                           # 80,045
REPLAY_RESERVE = sum(EP_WORST[v[2]] for v in STAGES.values())                           # S5E + S3N (+ S6E) 80,045
BUDGET, TOTAL_HARD_STOP = 6_000_000, 7_200_000
CP2_PROJECTION_MARGIN = Fraction(105, 100)
JOBS = {'cp1': 'm121-cp1-20261213', 'cp2': 'm121-cp2-20261213'}
M119_CP2 = RESULTS / 'm119-cp2-20261212'
M119_TASK = 'M119'
ID_LINEAGE, ID_SEED = 48600, 42152
ID_DIR = 'cp2_identity'
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-13-b)
CP1_S6, CP1_S5, CP1_S3N = Fraction(105, 100), Fraction(97, 100), Fraction(97, 100)
UN_S6, UN_S5, UN_S3N = Fraction(110, 100), Fraction(1), Fraction(1)
CP1_FALSIFY_S6 = Fraction(1)
CP2_S6, CP2_POOLED, CP2_S3N = Fraction(105, 100), Fraction(102, 100), Fraction(97, 100)
CP2_S5_CLEARS = 14
FALSIFY_S6, FALSIFY_POOLED = Fraction(1), Fraction(98, 100)
CAPABILITY_MIN = 3
OVERRIDE_NOTE = Fraction(15, 100)
MECH_WINDOW = 30


def cand(p, who):
    return {REF: f'm121_f2_of_{p}', ARM: f'm121_comb_of_{p}', F2C: f'm121_f2chk_of_{p}'}[who]


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of_arm(c):
    """M121 arm of a candidate name; M119's committed ARM episodes ('m119_f2_of_') are REF (CP2 REF reuse)."""
    c = str(c)
    for w, pre in ((REF, 'm121_f2_of_'), (ARM, 'm121_comb_of_'), (F2C, 'm121_f2chk_of_'), (REF, 'm119_f2_of_')):
        if c.startswith(pre):
            return w
    raise ValueError(f'not an M121 candidate: {c}')


def lineage_of(c):
    return int(str(c).rsplit('_', 1)[1])


def model_path(c):
    who_of_arm(c)
    return m115.model_path(f'm111_late_of_{lineage_of(c)}')


def committed_model_sha(c):
    who_of_arm(c)
    return m115.committed_model_sha(f'm111_late_of_{lineage_of(c)}')


def _m112_who(c):
    """M112's view: every M121 arm is a learned-Bomb arm (learned layer installed, learned record required)."""
    who_of_arm(c)
    return m112.B89


def bind(extra_cands=()):
    """Rebind M112's module constants / names for M121 (M112's / M115's / M119's code unchanged)."""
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
    """v = {group: {REF: [values], ARM: [values]}} -> per-stage ratios ARM/REF of pooled means and the pooled S5E+S6E
    ratio."""
    r = {g: mean(v[g][ARM]) / mean(v[g][REF]) for g in GROUPS}
    pooled = mean(v['s5e'][ARM] + v['s6e'][ARM]) / mean(v['s5e'][REF] + v['s6e'][REF])
    return r, pooled


def cp1_rule(v, all_clears_genuine):
    r, pooled = ratios_of(v)
    ok = bool(r['s6e'] >= CP1_S6 and r['s5e'] >= CP1_S5 and r['s3n'] >= CP1_S3N)
    un = bool(ok and r['s6e'] >= UN_S6 and r['s5e'] >= UN_S5 and r['s3n'] >= UN_S3N)
    if r['s6e'] < CP1_FALSIFY_S6:
        verdict = 'FALSIFIED'
    elif ok:
        verdict = 'PASS_UNAMBIGUOUS' if un else 'PASS_STOP'
    else:
        verdict = 'MISS_STOP'
    integrity_stop = not bool(all_clears_genuine)
    return {'stage_ratios': r, 'pooled_s56_ratio': pooled, 'pass': ok, 'unambiguous_pass': un, 'verdict': verdict,
            'all_reported_clears_genuine': bool(all_clears_genuine), 'integrity_stop': integrity_stop,
            'self_continue': bool(un and not integrity_stop),
            'means': {g: {w: mean(v[g][w]) for w in WHO} for g in GROUPS},
            'thresholds': {'s6e': CP1_S6, 's5e': CP1_S5, 's3n': CP1_S3N, 'un_s6e': UN_S6, 'un_s5e': UN_S5,
                           'un_s3n': UN_S3N, 'falsify_s6e_below': CP1_FALSIFY_S6}}


def final_rule(v, arm_s5_clears, all_clears_genuine):
    r, pooled = ratios_of(v)
    cond = {'s6e_min': r['s6e'] >= CP2_S6, 'pooled_s56': pooled >= CP2_POOLED, 's3n_min': r['s3n'] >= CP2_S3N,
            's5_clears': arm_s5_clears >= CP2_S5_CLEARS, 'all_clears_genuine': bool(all_clears_genuine)}
    if all(cond.values()):
        verdict = 'SUPPORTED'
    elif r['s6e'] < FALSIFY_S6 or pooled < FALSIFY_POOLED:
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
    - reserve) // 3), each lineage's projection 2 x (its ARM CP1 decisions) x 1.05 <= stop."""
    reserve = IDENTITY_WORST + REPLAY_RESERVE
    stop = min(CP2_ARM_JOB_WORST, (TOTAL_HARD_STOP - int(used_so_far) - reserve) // 3)
    proj = {p: 2 * Fraction(int(d)) * CP2_PROJECTION_MARGIN for p, d in arm_cp1_per_job.items()}
    ok = stop > 0 and int(used_so_far) + 3 * stop + reserve <= TOTAL_HARD_STOP and all(x <= stop for x in proj.values())
    return ok, stop, proj


def mech_override_before_death(trace, window=MECH_WINDOW):
    """(life losses, life losses with a shield override (trace col 2) in the `window` decisions before the fatal
    one, fatal decision included)."""
    n = hit = 0
    for k, r in enumerate(trace):
        if int(r[3]) == 1 and int(r[4]) == 0:
            n += 1
            hit += int(any(int(trace[j][2]) for j in range(max(0, k - window + 1), k + 1)))
    return n, hit


# ------------------------------------------------------------------ seed scan (M115's rule, lane B block)
def seed_scan(block=SCAN_BLOCK):
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m121_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m121-')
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
                if key is not None and (e.get('metrics') or {}).get(key) == int(x) and \
                        json.dumps(body).count(x) == 1:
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


bind()   # every process (runner, children) rebinds M112 for M121 before use (after M119's import-time bind)


# ------------------------------------------------------------------ step-0 gate
def step0_result(out_dir=None):
    return json.loads((pathlib.Path(out_dir or OUT_DIR) / 'step0' / 'selection.json').read_text())


def check_step0(out_dir=None):
    s = step0_result(out_dir)
    if not s.get('gate_pass') or s.get('verdict') != 'PASS':
        raise SystemExit('M121: the step-0 gate did not pass')
    return s


# ------------------------------------------------------------------ children
def install_comb(prefix, tele):
    """ARM (tele True) / F2CHK (tele False) only, inside the episode process, before the pinned M98 child runs (see the
    module docstring). Structure = M119's install_fork2 with tti_fork_comb's frames."""
    import m54_stage3_curriculum as m54
    import tti_fork2 as f2
    import tti_fork_comb as fc
    import tti_shield
    import tti_shield_ext
    from native_rl import torch_ppo
    m93 = sys.modules['m93_shield_sweep']
    m54._install()                              # TSKILL3 first (idempotent; it refuses an already patched env)
    rec = {'member': fc.NAME if tele else 'fork2_only', 'fork2': list(FORK2), 'tele_r': fc.TELE_R if tele else None,
           'check_every': CHECK_EVERY, 'observations': 0, 'decisions': 0, 'sync_checks': 0, 'n_proj': 0,
           'n_fd1': 0, 'n_fd2': 0, 'decisions_with_telegraph': 0, 'n_tele_lasers': 0, 'n_tele_segments': 0,
           'tele_changed': 0, 'guard_differs_from_fork2': 0, 'guard_differs_from_v1': 0, 'overrides': 0,
           'fallbacks': 0, 'fork2_overrides': 0, 'v1_overrides': 0, 'v1_fallbacks': 0, 't_chosen_v1_at_checks': []}
    cache = []
    hist = f2.ProjectileHistory()

    def remember(obs, snap):
        i = rec['observations']
        rec['observations'] += 1
        hist.push(snap)
        first, info = fc.first_hit(snap, hist, tele=tele)
        first1 = f2.first_hit(snap, None, 'v1')[0] if i % CHECK_EVERY == 0 else None
        cache.append((obs, i, [int(v) for v in first], info['first_fork2'],
                      None if first1 is None else [int(v) for v in first1], info))
        del cache[:-6]

    base = torch_ppo.TaiseiEnv
    path = f'{prefix}.comb.json'

    class CombEnv(base):
        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            remember(obs, self.prev)
            return obs, info

        def step(self, action):
            out = super().step(action)
            remember(out[0], self.prev)
            return out

        def __exit__(self, *exc):
            pathlib.Path(path).write_text(json.dumps(rec, sort_keys=True) + '\n')
            return super().__exit__(*exc)
    torch_ppo.TaiseiEnv = CombEnv

    class CombGuard(m93.ExtGuard):
        def __call__(self, obs, move):
            from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
            lg = apply_movement_mask(self.cap.logits, [movement_action_mask(obs)])
            if int(lg.argmax(dim=1).item()) != int(move):
                raise RuntimeError('guard: policy argmax != evaluate action (fail closed)')
            hit = [c for c in reversed(cache) if c[0] is obs]
            if not hit:
                raise RuntimeError('comb: no snapshot for this observation (fail closed)')
            _, i, first, first_f2, first1, info = hit[0]
            if i != rec['decisions']:
                raise RuntimeError('comb: decision / observation out of sync (fail closed)')
            x = self.cap.x[0].tolist()
            if first1 is not None:
                t1 = tti_shield.predicted_first_hit(x)
                if f2.decode(first1) != t1:
                    raise RuntimeError(f'comb: v1 recompute != policy observation TTI at decision {i} (fail closed)')
                rec['sync_checks'] += 1
                rec['t_chosen_v1_at_checks'].append([i, t1[int(move)]])
            lgl = lg[0].tolist()
            a, over, inf = tti_shield_ext.shield_action_ext(fc.substitute_tti(x, first), lgl, int(move), self.h,
                                                            self.fallback)
            a2, over2, _ = tti_shield_ext.shield_action_ext(fc.substitute_tti(x, first_f2), lgl, int(move), self.h,
                                                            self.fallback)
            a1, over1, inf1 = tti_shield_ext.shield_action_ext(x, lgl, int(move), self.h, self.fallback)
            rec['decisions'] += 1
            rec['guard_differs_from_fork2'] += int(a != a2)
            rec['guard_differs_from_v1'] += int(a != a1)
            rec['overrides'] += int(over)
            rec['fallbacks'] += int(inf.get('reason') == 'fallback')
            rec['fork2_overrides'] += int(over2)
            rec['v1_overrides'] += int(over1)
            rec['v1_fallbacks'] += int(inf1.get('reason') == 'fallback')
            rec['decisions_with_telegraph'] += int(info['n_tele_segments'] > 0)
            for k in ('n_proj', 'n_fd1', 'n_fd2', 'n_tele_lasers', 'n_tele_segments', 'tele_changed'):
                rec[k] += int(info[k])
            self.rows.append([int(move), int(a), int(over), inf.get('t_chosen'), inf.get('t_new'),
                              int(inf.get('reason') == 'fallback')])
            return int(a)
    m93.ExtGuard = CombGuard
    return rec


def cmd_episode(argv):
    """M115's child sequence (m112.apply, seed gate, M104 stage observer, learned layer, m98 child); REF adds M119's
    install_fork2 (fd2_m0), ARM / F2CHK add install_comb, before the m98 child."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M121: no forced Bomb steps')
    who = who_of_arm(a.cand)
    if not str(a.cand).startswith('m121_'):
        sys.exit('M121: M121 candidates only')
    if who == F2C and not a.identity:
        sys.exit('M121: the fork2-only wrapper check runs as an identity episode only')
    if who == ARM:
        check_step0()
    bind(extra_cands=[a.cand] if who == F2C else ())
    g = m112.group_of(a.stage, a.difficulty)
    m112.apply(g, 'cp2' if a.dev else 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M121 episode: seed / model / gate refused')
    if a.dev and who != ARM and not identity_dev_allowed(a):
        sys.exit('M121 CP2: dev episodes are ARM only (REF only in the 3-episode identity gate)')
    m104.install_stage_obs(a.stage)
    m112.install_learned(a.out_prefix)
    if who == REF:
        m119.install_fork2(a.out_prefix, FORK2[0], FORK2[1])
    elif who == ARM:
        install_comb(a.out_prefix, True)
    else:
        install_comb(a.out_prefix, False)
    return m98.cmd_episode(argv)


def identity_dev_allowed(a):
    return who_of_arm(a.cand) == REF and lineage_of(a.cand) == ID_LINEAGE and int(a.seed) == ID_SEED and \
        ID_DIR in str(a.out_prefix)


# ------------------------------------------------------------------ runner
def run_specs(cp, p):
    """M112's seed-major queue (REF then ARM per seed and stage); CP2: ARM only."""
    s = m112.specs(cp, p)
    return s if cp == 'cp1' else [x for x in s if who_of_arm(x[1]) == ARM]


def cmd_runner(a, cp):
    m93 = m112.apply(GROUPS[0], cp)
    check_step0()
    if m112.prereg_id() is None:
        sys.exit('M121 needs its preregistration in the ledger')
    if cp == 'cp2' and m112.cp2_gate(m112._events()) is None:
        sys.exit('M121 CP2 needs an unambiguous CP1 pass measurement event or an M121 Amendment A')
    if cp == 'cp2' and not identity_passed():
        sys.exit('M121 CP2 needs a passing REF identity gate (cp2_identity/identity.json)')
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


# ------------------------------------------------------------------ CP2 REF reuse (committed M119 CP2 ARM dev)
def ref_dev_dir(p):
    return M119_CP2 / f'cp2-{p}'


def ref_dev_prefix(g, p, seed):
    return ref_dev_dir(p) / 'cp2' / g / f'm119_f2_of_{p}' / BOMB / str(seed)


def identity_compare(pre, ref):
    """Field-wise equality of one episode played here vs a committed episode (task id and cand excluded)."""
    mine, theirs = (json.loads(pathlib.Path(f'{x}.json').read_text()) for x in (pre, ref))
    eq = {k: mine[k] == theirs[k] for k in ('report', 'decisions', 'value20', 'cap', 'seed', 'stage', 'model_sha256',
                                            'difficulty', 'difficulty_values', 'guard_rows', 'overrides',
                                            'fallbacks', 'mechanism')}
    eq['trace'] = m98.read_gz(f'{pre}.trace.jsonl.gz') == m98.read_gz(f'{ref}.trace.jsonl.gz')
    eq['shield'] = m98.read_gz(f'{pre}.shield.jsonl.gz') == m98.read_gz(f'{ref}.shield.jsonl.gz')
    for suf in ('bomb', 'learned', 'm97obs', 'stage'):
        eq[f'{suf}_record'] = json.loads(pathlib.Path(f'{pre}.{suf}.json').read_text()) == json.loads(
            pathlib.Path(f'{ref}.{suf}.json').read_text())
    return eq


def fork2_record_equal(pre, ref):
    a, b = (pathlib.Path(f'{x}.fork2.json') for x in (pre, ref))
    return a.exists() and b.exists() and json.loads(a.read_text()) == json.loads(b.read_text())


def identity_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / ID_DIR / 'identity.json'
    if not f.exists():
        return False
    j = json.loads(f.read_text())
    return bool(j.get('pass')) and sorted(j.get('identity', {})) == sorted(GROUPS) and \
        all(v.get('pass') and all(v['equal'].values()) for v in j['identity'].values())


def load_ref_dev():
    """REF dev = the committed M119 CP2 ARM (fork2 fd2_m0) episodes: runner manifest checked, then M112's load (all
    integrity checks) under task 'M119' with only that lineage's fork2 candidate, then M119's fork2-record check."""
    res = {g: [] for g in GROUPS}
    for p in PARENTS:
        bad = m115.check_manifest(ref_dev_dir(p))
        if bad:
            raise RuntimeError(f'M119 CP2 manifest mismatch in cp2-{p}: {bad[:3]}')
        with m115.rebound(TASK_ID=M119_TASK, ALL_CANDS=[f'm119_f2_of_{p}']):
            eps = m112.load(ref_dev_dir(p), 'cp2')
        if eps is None:
            return None
        for g in GROUPS:
            for x in eps[g]:
                ok, r = m119.fork2_record_ok(x)
                if not ok:
                    raise RuntimeError(f"M119 fork2-record integrity failure in {x['prefix']}")
            res[g] += eps[g]
    return res


def cmd_identity(a):
    if m112.cp2_gate(m112._events()) is None:
        sys.exit('identity gate needs an unambiguous M121 CP1 pass or an M121 Amendment A (CP2 gate closed)')
    bad = m115.check_manifest(ref_dev_dir(ID_LINEAGE))
    if bad:
        sys.exit(f'M119 CP2 manifest mismatch: {bad[:3]}')
    m93 = m112.apply(GROUPS[0], 'cp2')
    out = pathlib.Path(a.out_dir) / ID_DIR
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / 'budget.json', IDENTITY_WORST)
    c = cand(ID_LINEAGE, REF)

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
    res = {'lineage': ID_LINEAGE, 'seed': ID_SEED, 'cand': c, 'm119_cp2_manifest_ok': True,
           'm119_cp2_runner_cpu': json.loads((ref_dev_dir(ID_LINEAGE) / 'runner_job.json').read_text())['cpu'],
           'local_cpu': m93.m85_cpu(),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'identity': {}}
    for g in GROUPS:
        pre, ref = out / g / c / BOMB / str(ID_SEED), ref_dev_prefix(g, ID_LINEAGE, ID_SEED)
        eq = identity_compare(pre, ref)
        eq['fork2_record'] = fork2_record_equal(pre, ref)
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


# ------------------------------------------------------------------ compute
def comb_record_ok(x):
    f = pathlib.Path(f"{x['prefix']}.comb.json")
    if not f.exists():
        return False, None
    r = json.loads(f.read_text())
    ok = r['member'] == 'comb_fd2m0_r6' and r['tele_r'] == 6.0 and r['fork2'] == list(FORK2) and \
        r['decisions'] == x['ep']['decisions'] and r['sync_checks'] == len(range(0, r['decisions'], CHECK_EVERY))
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
            if x['who'] == ARM:
                ok, r = comb_record_ok(x)
                if not ok or pathlib.Path(f"{x['prefix']}.fork2.json").exists():
                    raise RuntimeError(f"comb-record integrity failure in {x['prefix']}")
                x['comb'] = r
            else:
                ok, r = m119.fork2_record_ok(x)
                if not ok or pathlib.Path(f"{x['prefix']}.comb.json").exists():
                    raise RuntimeError(f"REF fork2-record integrity failure in {x['prefix']}")
    return eps


def comb_report(eps):
    rs = [x['comb'] for x in eps]
    dec = sum(r['decisions'] for r in rs)
    n = sum(r['n_proj'] for r in rs)
    f = lambda k: Fraction(sum(r[k] for r in rs), dec) if dec else None   # noqa: E731
    return {'decisions': dec, 'sync_checks': sum(r['sync_checks'] for r in rs),
            'decisions_with_telegraph_share': f('decisions_with_telegraph'),
            'tele_segments_per_decision': f('n_tele_segments'),
            'tele_changed_action_frames': sum(r['tele_changed'] for r in rs),
            'guard_differs_from_fork2_share': f('guard_differs_from_fork2'),
            'guard_differs_from_v1_share': f('guard_differs_from_v1'),
            'fork2_guard_override_rate_same_states': f('fork2_overrides'),
            'v1_guard_override_rate_same_states': f('v1_overrides'),
            'fd2_share': Fraction(sum(r['n_fd2'] for r in rs), n) if n else None}


def stock_summary(losses):
    """Report only. losses = [(stock_before, boss_active, boss_phase)] per life loss (Bomb record life_losses + the
    m56obs row of that step) -> counts: stock empty at death, boss phase histogram, at boss phase 9 (S6 final spell,
    M118) and with the stock empty there."""
    hist = {}
    for _, act, ph in losses:
        k = str(ph) if act else 'no_boss'
        hist[k] = hist.get(k, 0) + 1
    return {'life_losses': len(losses), 'stock_empty': sum(1 for s, _, _ in losses if int(s) == 0),
            'boss_phase_at_death': dict(sorted(hist.items())),
            'at_phase_9': sum(1 for _, a, p in losses if a and p == 9),
            'at_phase_9_stock_empty': sum(1 for s, a, p in losses if a and p == 9 and int(s) == 0)}


def losses_of(x):
    rows = m98.read_gz(f"{x['prefix']}.m56obs.jsonl.gz")
    out = []
    for ll in x['bomb']['life_losses']:
        i = int(ll['step'])
        r = rows[i] if i < len(rows) else [None, None]
        out.append((int(ll['stock_before']), bool(r[0]) if r[0] is not None else False, r[1]))
    return out


def compute(out_dir, cp):
    eps = load(out_dir, cp)
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    rep, v, c, all_gen, mech = {}, {}, {}, True, {}
    for g in GROUPS:
        m112.apply(g, cp)
        rep[g] = {w: m112.arm_report([x for x in eps[g] if x['who'] == w], g) for w in WHO}
        rep[g][ARM]['comb'] = comb_report([x for x in eps[g] if x['who'] == ARM])
        v[g] = {w: [x['ep']['value20'] for x in eps[g] if x['who'] == w] for w in WHO}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in WHO}
        all_gen = all_gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in WHO)
        mech[g] = {}
        for w in WHO:
            n = h = 0
            for x in eps[g]:
                if x['who'] == w:
                    a_, b_ = mech_override_before_death(m98.read_gz(f"{x['prefix']}.trace.jsonl.gz"))
                    n, h = n + a_, h + b_
            mech[g][w] = {'life_losses': n, 'with_override_in_prior_30': h,
                          'share': Fraction(h, n) if n else None}
            mech[g][w]['stock'] = stock_summary([t for x in eps[g] if x['who'] == w for t in losses_of(x)])
    notes = [f'{g}/{w} override rate > 15 %' for g in GROUPS for w in WHO
             if rep[g][w]['override_rate'] is not None and rep[g][w]['override_rate'] > OVERRIDE_NOTE]
    out = {'report': rep, 'all_reported_clears_genuine': all_gen, 'genuine_clears': c, 'mechanism': mech,
           'override_notes': notes, 'comb': {'fork2': list(FORK2), 'tele_r': 6.0}}
    if cp == 'cp1':
        out['rule'] = cp1_rule(v, all_gen)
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
        out['rule'] = final_rule(v, c['s5e'][ARM], all_gen)
        out['s6_first_capability'] = s6_capability(c['s6e'][ARM], rok['s6e'])
    out['verdict'] = out['rule']['verdict']
    b = pathlib.Path(out_dir) / cp / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def cmd_collect(a):
    """Copy committed runner outputs (manifests checked) into OUT_DIR/<cp>; CP2: replay the lowest-seed genuine ARM dev
    clear per stage (S5E / S3N report, S6E capability) in a fresh process; write <cp>.json."""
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
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'decisions', 'replay_decisions', 'replays',
                                              's6_first_capability', 'mechanism', 'override_notes')},
                     default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0 checks (before the preregistration)
def cmd_step0(a):
    """Pins, step-0 gate, model gates, seed scan; REF identity with the committed M119 CP1 ARM episode per stage;
    F2CHK (ARM wrapper, telegraphs off) == the committed S5E episode; ARM (lineage 48600) on one pipeline seed per stage
    (comb record + sync checks, stage / difficulty, learned skill check, Bombs by source); replays."""
    s0 = check_step0(a.out_dir)
    m93 = m112.apply(GROUPS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': {f: _sha256(HERE / f) for f in list(PIN_PREFIX) + list(FULL_PINS)},
           'step0': {k: s0[k] for k in ('verdict', 'gate_rate', 'gate_pass')},
           'seed_scan': seed_scan(),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'models': {c: {'path': str(model_path(c).relative_to(HERE)), 'sha256': m112.sha256(model_path(c)),
                          'committed': committed_model_sha(c)} for c in ALL_CANDS}}
    res['models_ok'] = all(v['sha256'] == v['committed'] for v in res['models'].values())
    if not (res['models_ok'] and res['seed_scan']['free']):
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
        sys.exit('checks: model gates or seed scan failed')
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
            bind(extra_cands=[c] if who_of_arm(c) == F2C else ())
            m93_ = m112.apply(g, 'cp1')
            jobs.append(lambda k=f'identity_{k}', cm=m93_.episode_cmd(a, c, st, d, seed, BOMB, pre, identity=True),
                        p=pre, w=EP_WORST[STAGES[g][2]]: run(k, cm, p, w))
    bind()
    for g in GROUPS:
        st, d, cap, _ = STAGES[g]
        pre = pipe_pre(g)
        if not pathlib.Path(f'{pre}.json').exists():
            m93_ = m112.apply(g, 'cp1')
            jobs.append(lambda k=f'pipeline_{g}', cm=m93_.episode_cmd(a, cand(48600, ARM), st, d, PIPE[g], BOMB, pre,
                                                                      check=True), p=pre, w=EP_WORST[cap]:
                        run(k, cm, p, w))
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'checks episodes failed: {errs}')
    rjobs = []
    for g in GROUPS:
        rp = out / 'replay' / g / 'replay'
        if not pathlib.Path(f'{rp}.json').exists():
            rjobs.append(lambda k=f'replay_{g}', cm=ME + ['replay', *lib, '--episode-prefix', str(pipe_pre(g)),
                                                           '--out-prefix', str(rp)], p=rp,
                         w=EP_WORST[STAGES[g][2]]: run(k, cm, p, w))
    errs = m93.pool_run(rjobs, a.nproc)
    if errs:
        sys.exit(f'checks replays failed: {errs}')
    res['identity'] = {}
    for k, (c, st, d, seed, ref) in IDENTITIES.items():
        pre = out / 'identity' / k / c / BOMB / str(seed)
        eq = identity_compare(pre, ref)
        mine = json.loads(pathlib.Path(f'{pre}.json').read_text())
        cp_ = pathlib.Path(f'{pre}.comb.json')
        cr = json.loads(cp_.read_text()) if cp_.exists() else None
        if who_of_arm(c) == F2C:
            eq['comb_record_fork2_only'] = bool(cr and cr['member'] == 'fork2_only' and cr['tele_r'] is None
                                                and cr['guard_differs_from_fork2'] == 0
                                                and cr['decisions'] == mine['decisions'])
        else:
            eq['fork2_record'] = fork2_record_equal(pre, ref)
            eq['no_comb_record'] = cr is None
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
        ok, cr = comb_record_ok(x)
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
            'mechanism': mech_override_before_death(trace),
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
    for name, stop in (('m121-cp1', CP1_JOB_STOP), ('m121-cp2', CP2_ARM_JOB_WORST)):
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
    if a.mode in ('m121-cp1', 'm121-cp2'):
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
        per = {p: sum(v for k, v in cp1.items() if f'_{cand(p, ARM)}_' in k) for p in PARENTS}
        used = STEP0 + STEP0_SMOKE + sum(chk.values()) + sum(cp1.values())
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
