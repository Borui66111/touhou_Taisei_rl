#!/usr/bin/env python3
"""M132 (lane A, LONG): the frontier S5/S6 stack (M121 ARM = LATE-107-COMBO + combined fork) on the older rows still held
by the M75-107 BOMB stack -- Stage 3 Easy / Stage 2 Normal / Stage 4 Easy -- eval only, one claim per stage.

Brief claude/taisei-rsi-worker-brief-20261214-d.md, lane A, M132 (supervisor Cycle 93). Criteria below are the brief's,
verbatim in substance (see stage_cp1_rule / cp1_rule / stage_cp2_rule).
H132: the M121 ARM stack (LATE-107-COMBO + combined fork) clears more Stage 3 Easy / Stage 2 Normal / Stage 4 Easy dev
  games than the M75-107 BOMB stack that holds those rows. One claim per stage.

THIN WRAPPER, no pinned file edited, no episode / replay / learned-request / fork code copied:
  * Base harness = the pinned M112 driver (m112_b89_combo.py 4f580ac7...: the pinned M98 child -> M93 child, M97
    read-only observer, tti_shield_bomb BombGuard(ExtGuard h 30 fallback) + make_bomb_env, M104 stage observer). M121
    rebinds M112's module names at import; this file snapshots M112's namespace right after importing it, imports M121
    (pins checked), restores the snapshot and rebinds M112 for M132 only (`bind`) -- M123's pattern.
  * REF = M112's own REF arm, unchanged: cand m75_arm_of_<p> (M75 index-107, M85's committed manifest gate) + S30F +
    pinned M98 rule, skill head forced 0, no learned layer, no fork wrapper = exactly the M75-107 BOMB stack of M100 /
    M103 / M107 (m100_s3_bomb.py 648205c6..., m103_new_stages_bomb.py d87ef01e..., m107_s24_normal_bomb.py
    e1bb8f7d...; all of them bind the same pinned M98 child with cand m75_arm_of_<p>). Difference: M112 slots the
    pinned M104 read-only stage observer (record <prefix>.stage.json) where M103 / M107 used their own read-only one
    (<prefix>.stageobs.json); M100 had none. The step-0 identity re-runs prove the trajectories equal.
  * ARM = M121's ARM exactly: cand m132_comb_of_<p> -> the LATE-107 model (m115.model_path / committed_model_sha of
    m111_late_of_<p>: M115's pinned LATE sha AND the M111 runner manifest) + M112's learned-request layer
    (m112.install_learned) + m121_combined_fork.install_comb(prefix, True) (pinned 4c46d14c..., imported; it pins
    tti_fork_comb 6711c4e3..., tti_fork2 3e2597d1..., tti_fork_tele 93599bb2...), in M121's order after the M104 stage
    observer, then the pinned M98 child. Record <prefix>.comb.json / <prefix>.learned.json.
Groups (cap 20k; value = 20,000 on a clear else alive frames): s3e = Stage 3 Easy (difficulty 1) val 156000-156007;
  s2n = Stage 2 Normal (2) val 156100-156107; s4e = Stage 4 Easy (1) val 156200-156207; x 3 lineages 48500 / 48600 /
  48700 x 2 arms = 144 CP1 episodes. Pipeline 156990 (S3E) / 156991 (S2N) / 156992 (S4E) (step 0 only, ARM). Dev
  42152-42167: in step 0 only as identity re-runs of committed episodes; in CP2 only for stages opened by a succeeded
  M132 CP1 measurement event (metrics.cp2_stages), ARM on every opened stage, REF only on S3E (no committed dev BOMB
  S3E exists). An identity-only group s3n (Stage 3 Normal, no seeds) exists for the ARM identity re-run. Sealed never.
  Lane A block 150000-159999; this task 156000-156999 only (scanned before the preregistration).
Genuine clear = M112's genuine (pinned m98.genuine at 20k: M97's native checks -- report cleared, stage_clear 1,
  game_over 0, practice 0, continues 0, frame < cap, unexplained-invulnerable 0; Bombs allowed; difficulty values == [d]
  at reset and every step) AND M104's stage check (stage values == [stage] at reset and every step, final stage_id ==
  stage). For the committed M103 / M107 REF dev episodes (CP2 REF on S4E / S2N) the stage check is their own record
  (<prefix>.stageobs.json: stage_values == [stage], configured stage, snapshots > 0) AND the M97 final stage_id.
STEP 0 CHECKS (<= 350,000 decisions, fail closed; before the preregistration):
  seed scan 156000-156999; REF identity: recompute committed M103 CP2 S4E dev 48600 / 42152, M107 CP2 S2N dev 48600 /
  42152 and M100 S3E 48600 / 125000 through this file's REF child -> equal on every field (report, decisions, value,
  cap, seed, stage, model sha, difficulty, guard rows, overrides, fallbacks, mechanism, trace, shield, Bomb record, M97
  record; stage observer values / snapshots where the committed episode has one); ARM identity: recompute committed
  M121 CP2 ARM S3N 48600 / 42152 -> equal on every field incl. learned, stage and comb records; ARM pipelines
  156990-156992 (stage + difficulty observers every step, comb record + v1 recompute sync checks, learned trace check;
  pooled over the three, >= 1 confirmed rule Bomb and >= 1 confirmed learned Bomb); open-loop replays of the three
  pipeline episodes digest-equal.
CRITERIA (brief 2026-12-14-d, M132, verbatim in substance):
  CP1 (val, both arms, 24 eps per stage per arm): ratio = ARM 20k mean / REF 20k mean; clears = genuine.
    Stage OPENS (unambiguous) iff ratio >= 1.04 AND ARM clears >= REF clears.
    Stage BORDERLINE iff it does not open but ratio >= 1.00 AND ARM clears >= REF clears - 1 -> closed INDETERMINATE
      (report only; no CP2).
    Stage FALSIFIED iff ratio < 1.00 OR ARM clears <= REF clears - 2.
    >= 1 stage opens -> self-continue to CP2 for the open stages only. No stage opens -> stop, record per-stage
    verdicts (FALSIFIED if all stages FALSIFIED), wake the supervisor. (A reported clear that is not genuine is an
    integrity stop: reported, no self-continue; not a criterion.)
  CP2 (dev 42152-42167 x 3, open stages only): ARM 48 per stage. REF: S2N / S4E = the committed M107 / M103 CP2 dev
    episodes (identity-gated in step 0; no rerun); S3E = REF run on dev (48).
    SUPPORTED per stage iff ARM genuine dev clears >= REF dev clears + 3 (of 48) AND ARM 20k mean >= 1.02 x REF AND
      every ARM reported clear genuine AND the lowest-seed ARM dev clear (ties: lowest lineage) replays open-loop
      digest-equal.
    FALSIFIED per stage iff ARM clears < REF clears OR ratio < 0.98; else INDETERMINATE.
  One measurement event per CP; one result event for M132 carrying the per-stage verdicts.
REPORT ONLY: Bombs by source (rule / learned) and stock at death, override rate, deaths by boss phase, per-lineage
  numbers, comb-record shares (guard != v1, telegraph seen).
BUDGET (brief): <= 5.0M decisions, hard stop 6.0M; jobs <= 330 min; <= 2 worker runs. Checks <= 350,000; CP1 3 jobs x
  961,000 (48 eps worst 960,720); CP2 launched only if used + 3 x per-job stop + replay reserve (3 x 20,015) <= 6.0M,
  per-job stop = min(the job's worst, (6.0M - used - reserve) // 3) AND each lineage's projection 2 x (its CP1
  decisions on the CP2 (stage, arm) pairs) x 1.05 <= the per-job stop; else stop for the supervisor.
Modes: episode / replay (children), step0, m132-cp1 / m132-cp2 (runner entries), cp2-launch, collect, recompute,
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
             'tti_fork_tele.py': '93599bb2b29c3b9fe9daff5bdf6c8818a82cfad19b72fe202a6ae5420c6faa6b',
             'm103_new_stages_bomb.py': 'd87ef01e6b5c8c041f3b5dbdc1a920aa5a7a29fba59b1118d4615d9d81f357e8',
             'm107_s24_normal_bomb.py': 'e1bb8f7d0aedeb57ee28fe2edf18ada66c3bea54f1fda894b570efdc2aa57148',
             'm100_s3_bomb.py': '648205c6fac23381c34329753e78e918db0e095269a281ef78eeeb828b2a2afc'}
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
        raise SystemExit(f'M132 pins differ: {bad}')


check_pins()
import m112_b89_combo as m112  # noqa: E402  (pinned)

_PRISTINE = dict(vars(m112))               # M112's own module namespace, before M121 / M119 rebind it at import
import m121_combined_fork as m121  # noqa: E402  (pinned; binds M112 for M121 at import -- undone by _restore)

m98, m104, m105, m115 = m112.m98, m112.m104, m112.m105, m121.m115
TASK_ID, PREREG_MARK, CP1_MARK = 'M132', 'M132 preregistration', 'M132 CP1'
OUT_DIR = HERE / 'evidence' / 'm132_old_rows_20261214'
RESULTS = _PRISTINE['RESULTS']
PARENTS = list(_PRISTINE['PARENTS'])
REF, ARM = 'bomb107', 'comb'
WHO = (REF, ARM)
BOMB = _PRISTINE['BOMB']
EASY, NORMAL = 1, 2
CAP20 = _PRISTINE['CAP20']
EP_WORST = _PRISTINE['EP_WORST'][CAP20]                    # 20,015
STAGES = {'s3e': (3, EASY, CAP20, list(range(156000, 156008))),
          's2n': (2, NORMAL, CAP20, list(range(156100, 156108))),
          's4e': (4, EASY, CAP20, list(range(156200, 156208))),
          's3n': (3, NORMAL, CAP20, [])}                   # identity-only group (ARM identity vs M121 CP2 S3N)
GROUPS = ('s3e', 's2n', 's4e')
DEV_SEEDS = list(range(42152, 42168))
PIPELINE_SEEDS = list(range(156990, 157000))
PIPE = {'s3e': 156990, 's2n': 156991, 's4e': 156992}
SCAN_BLOCK = (156000, 156999)
LANE_A = (150000, 159999)                  # brief 2026-12-14-d: lane A owns 150000-159999; M132 uses 156000-156999
SEALED = set(range(43000, 43100))
USED = [(104000, 109999), (120000, 149999), (150000, 155999), (42152, 42167), (43000, 43099)]
# seed-scan text hits that are NOT seeds (checked by event id, value AND the dotted metrics key that holds it; disclosed):
# T-92 (E-era PPO child run) metrics.decisions_per_candidate.child_48700 = 156999 decisions, not a seed.
TEXT_NOT_SEED = {('T-20261128-92', 156999): 'decisions_per_candidate.child_48700'}
# committed REF dev episodes (CP2 REF of S4E / S2N; identity in step 0), committed M100 S3E and M121 CP2 ARM episodes
M103_CP2, M107_CP2 = RESULTS / 'm103-cp2-20261211', RESULTS / 'm107-cp2-20261211'
M100_RUN, M121_CP2 = RESULTS / 'm100-run-20261211', RESULTS / 'm121-cp2-20261213'
REF_DEV = {'s4e': (M103_CP2, 'M103'), 's2n': (M107_CP2, 'M107')}
REF_DEV_CLEARS = {'s4e': 38, 's2n': 33}                    # brief (verified by the supervisor; recounted in compute)
ID_LINEAGE, ID_SEED = 48600, 42152


def ref_dev_prefix(g, p, seed):
    return REF_DEV[g][0] / f'cp2-{p}' / 'cp2' / g / f'm75_arm_of_{p}' / BOMB / str(seed)


IDENTITIES = {
    'ref_s4e': (f'm75_arm_of_{ID_LINEAGE}', 4, EASY, ID_SEED, ref_dev_prefix('s4e', ID_LINEAGE, ID_SEED)),
    'ref_s2n': (f'm75_arm_of_{ID_LINEAGE}', 2, NORMAL, ID_SEED, ref_dev_prefix('s2n', ID_LINEAGE, ID_SEED)),
    'ref_s3e': (f'm75_arm_of_{ID_LINEAGE}', 3, EASY, 125000,
                M100_RUN / f'run-{ID_LINEAGE}' / 'final' / 's3e' / f'm75_arm_of_{ID_LINEAGE}' / BOMB / '125000'),
    'arm_s3n': (f'm132_comb_of_{ID_LINEAGE}', 3, NORMAL, ID_SEED,
                M121_CP2 / f'cp2-{ID_LINEAGE}' / 'cp2' / 's3n' / f'm121_comb_of_{ID_LINEAGE}' / BOMB / str(ID_SEED))}
ID_MANIFEST_DIRS = {'ref_s4e': M103_CP2 / f'cp2-{ID_LINEAGE}', 'ref_s2n': M107_CP2 / f'cp2-{ID_LINEAGE}',
                    'ref_s3e': M100_RUN / f'run-{ID_LINEAGE}', 'arm_s3n': M121_CP2 / f'cp2-{ID_LINEAGE}'}
CHECKS_LIMIT = 350_000
CP1_JOB_WORST = 2 * sum(len(STAGES[g][3]) * EP_WORST for g in GROUPS)                # 960,720
CP1_JOB_STOP = 961_000
CP2_JOB_LINE = len(DEV_SEEDS) * (len(GROUPS) + 1) * EP_WORST                          # 1,280,960 (all open)
REPLAY_RESERVE = len(GROUPS) * EP_WORST                                                # 60,045
BUDGET, TOTAL_HARD_STOP = 5_000_000, 6_000_000
CP2_PROJECTION_MARGIN = Fraction(105, 100)
JOBS = {'cp1': 'm132-cp1-20261214', 'cp2': 'm132-cp2-20261214'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-14-d)
OPEN_RATIO, BORDER_RATIO, FALSIFY_CLEAR_GAP = Fraction(104, 100), Fraction(1), 2
CP2_CLEAR_GAIN, CP2_VALUE, CP2_FALSIFY_VALUE = 3, Fraction(102, 100), Fraction(98, 100)


def cand(p, who):
    return {REF: f'm75_arm_of_{p}', ARM: f'm132_comb_of_{p}'}[who]


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of_arm(c):
    c = str(c)
    for w, pre in ((REF, 'm75_arm_of_'), (ARM, 'm132_comb_of_')):
        if c.startswith(pre):
            return w
    raise ValueError(f'not an M132 candidate: {c}')


def lineage_of(c):
    return int(str(c).rsplit('_', 1)[1])


def model_path(c):
    if who_of_arm(c) == REF:
        return _PRISTINE['model_path'](c)                  # M112's REF gate: M85's committed M75 index-107
    return m115.model_path(f'm111_late_of_{lineage_of(c)}')


def committed_model_sha(c):
    if who_of_arm(c) == REF:
        return _PRISTINE['committed_model_sha'](c)
    return m115.committed_model_sha(f'm111_late_of_{lineage_of(c)}')


def _m112_who(c):
    """M112's view: REF = M112's REF arm (no learned layer, no learned record); ARM = a learned-Bomb arm."""
    return _PRISTINE['B89'] if who_of_arm(c) == ARM else _PRISTINE['REF']


# ------------------------------------------------------------------ ledger gates (tested)
def cp2_stages(events):
    """Stages opened for CP2 by the first succeeded M132 CP1 measurement event (metrics.cp2_stages), else []."""
    for e in events:
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) \
                and m.get('task') == TASK_ID and m.get('checkpoint') == 'CP1':
            if e.get('status') != 'succeeded':
                return []
            return [g for g in (m.get('cp2_stages') or []) if g in GROUPS]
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
        return seed in PIPELINE_SEEDS and not a.dev and w == ARM
    evs = m112._events() if events is None else events
    if m112.prereg_id(evs) is None:
        return False
    if a.dev:
        return seed in DEV_SEEDS and group in cp2_stages(evs) and (w == ARM or group == 's3e')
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
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, OUT_DIR=OUT_DIR, STAGES=STAGES,
                     GROUPS=GROUPS, DEV_SEEDS=DEV_SEEDS, PIPELINE_SEEDS=PIPELINE_SEEDS, SCAN_BLOCK=SCAN_BLOCK,
                     LANE_B=LANE_A, USED=USED, IDENTITIES=IDENTITIES, JOBS=JOBS, ME=list(ME),
                     STEP0_LIMIT=CHECKS_LIMIT, CP1_JOB_WORST=CP1_JOB_WORST, CP1_JOB_STOP=CP1_JOB_STOP,
                     CP2_JOB_WORST=CP2_JOB_LINE, CP2_JOB_STOP_A=CP2_JOB_LINE, REPLAY_RESERVE=REPLAY_RESERVE,
                     BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, CP2_PROJECTION_MARGIN=CP2_PROJECTION_MARGIN,
                     WHO=WHO, ALL_CANDS=list(ALL_CANDS), cand=cand, who_of=_m112_who, lineage_of=lineage_of,
                     model_path=model_path, committed_model_sha=committed_model_sha, seed_allowed=seed_allowed,
                     seed_scan=seed_scan).items():
        setattr(m112, k, v)
    return m112


# ------------------------------------------------------------------ pure rules (tested)
def mean(xs):
    xs = list(xs)
    return Fraction(sum(xs), len(xs))


def stage_cp1_rule(arm_vals, ref_vals, arm_clears, ref_clears):
    """One stage at CP1 -> OPEN (unambiguous; CP2) / BORDERLINE (closed INDETERMINATE) / FALSIFIED."""
    r = mean(arm_vals) / mean(ref_vals)
    if r >= OPEN_RATIO and arm_clears >= ref_clears:
        v = 'OPEN'
    elif r < BORDER_RATIO or arm_clears <= ref_clears - FALSIFY_CLEAR_GAP:
        v = 'FALSIFIED'
    else:
        v = 'BORDERLINE'
    return {'ratio': r, 'arm_clears': int(arm_clears), 'ref_clears': int(ref_clears), 'verdict': v,
            'means': {ARM: mean(arm_vals), REF: mean(ref_vals)}}


def cp1_rule(v, clears, all_clears_genuine):
    """v = {group: {REF: [values], ARM: [values]}}, clears = {group: {REF: n, ARM: n}} genuine."""
    st = {g: stage_cp1_rule(v[g][ARM], v[g][REF], clears[g][ARM], clears[g][REF]) for g in GROUPS}
    opened = [g for g in GROUPS if st[g]['verdict'] == 'OPEN']
    integrity_stop = not bool(all_clears_genuine)
    if opened:
        verdict = 'OPEN_CP2'
    elif all(s['verdict'] == 'FALSIFIED' for s in st.values()):
        verdict = 'FALSIFIED'
    else:
        verdict = 'NO_STAGE_OPENS'
    closed = {g: ('INDETERMINATE' if s['verdict'] == 'BORDERLINE' else 'FALSIFIED')
              for g, s in st.items() if s['verdict'] != 'OPEN'}
    return {'stages': st, 'cp2_stages': opened, 'closed_stage_verdicts': closed, 'verdict': verdict,
            'all_reported_clears_genuine': bool(all_clears_genuine), 'integrity_stop': integrity_stop,
            'self_continue': bool(opened and not integrity_stop),
            'thresholds': {'open_ratio': OPEN_RATIO, 'border_ratio': BORDER_RATIO,
                           'falsify_clear_gap': FALSIFY_CLEAR_GAP}}


def stage_cp2_rule(arm_vals, ref_vals, arm_clears, ref_clears, arm_all_genuine, replay_ok):
    r = mean(arm_vals) / mean(ref_vals)
    cond = {'clear_gain': arm_clears >= ref_clears + CP2_CLEAR_GAIN, 'value_ratio': r >= CP2_VALUE,
            'arm_all_clears_genuine': bool(arm_all_genuine), 'lowest_clear_replay': bool(replay_ok)}
    if all(cond.values()):
        verdict = 'SUPPORTED'
    elif arm_clears < ref_clears or r < CP2_FALSIFY_VALUE:
        verdict = 'FALSIFIED'
    else:
        verdict = 'INDETERMINATE'
    return {'ratio': r, 'arm_clears': int(arm_clears), 'ref_clears': int(ref_clears), 'conditions': cond,
            'verdict': verdict, 'means': {ARM: mean(arm_vals), REF: mean(ref_vals)},
            'thresholds': {'clear_gain': CP2_CLEAR_GAIN, 'value': CP2_VALUE, 'falsify_value_below': CP2_FALSIFY_VALUE}}


def final_verdicts(cp1, cp2_by_stage):
    """Per-stage M132 verdicts: CP1-closed stages keep their CP1 verdict; opened stages take their CP2 verdict
    (INCOMPLETE if missing)."""
    out = {}
    for g in GROUPS:
        if g in cp1['closed_stage_verdicts']:
            out[g] = cp1['closed_stage_verdicts'][g]
        else:
            out[g] = (cp2_by_stage.get(g) or {}).get('verdict', 'INCOMPLETE')
    return out


def cp2_job_specs(opened):
    """[(group, who)] run on dev per lineage job: ARM on every opened stage; REF on S3E only (when opened)."""
    return [(g, w) for g in GROUPS if g in opened for w in (REF, ARM) if w == ARM or g == 's3e']


def cp2_launch(used_so_far, cp1_by_pair, opened):
    """-> (ok, per-job stop, projections). cp1_by_pair = {lineage: {(group, who): CP1 decisions}}. stop = min(job worst,
    (6.0M - used - reserve) // 3); ok iff stop > 0, used + 3 x stop + reserve <= 6.0M and every lineage's projection
    2 x (its CP1 decisions on the CP2 pairs) x 1.05 <= stop."""
    pairs = cp2_job_specs(opened)
    worst = len(DEV_SEEDS) * len(pairs) * EP_WORST
    stop = min(worst, (TOTAL_HARD_STOP - int(used_so_far) - REPLAY_RESERVE) // 3)
    proj = {p: 2 * Fraction(sum(int(d.get(k, 0)) for k in pairs)) * CP2_PROJECTION_MARGIN
            for p, d in cp1_by_pair.items()}
    ok = bool(pairs) and stop > 0 and int(used_so_far) + 3 * stop + REPLAY_RESERVE <= TOTAL_HARD_STOP and \
        all(x <= stop for x in proj.values())
    return bool(ok), int(stop), proj, worst


# ------------------------------------------------------------------ seed scan (M123's rule, lane A block)
def _dotted(d, key):
    for k in key.split('.'):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def seed_scan(block=SCAN_BLOCK):
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m132_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m132-')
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


bind()   # every process (runner, children) rebinds M112 for M132 before use (after M121's import-time bind)


# ------------------------------------------------------------------ children
def cmd_episode(argv):
    """M112's child sequence (apply, seed gate, M104 stage observer, m98 child). REF = M112's REF child unchanged
    (no learned layer, no fork wrapper). ARM = M121's ARM child: + M112's learned layer + M121's install_comb."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M132: no forced Bomb steps')
    who = who_of_arm(a.cand)
    bind()
    g = group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M132: S3E / S2N / S4E (+ identity-only S3N) only')
    m112.apply(g, 'cp2' if a.dev else 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M132 episode: seed / model / gate refused')
    m104.install_stage_obs(a.stage)
    if who == ARM:
        m112.install_learned(a.out_prefix)
        m121.install_comb(a.out_prefix, True)
    return m98.cmd_episode(argv)


# ------------------------------------------------------------------ runner
def run_specs(cp, p, opened=()):
    """Seed-major queue [(group, cand, stage, diff, seed, dev, worst)]: CP1 = for each seed index, for each stage, REF then
    ARM; CP2 = dev, cp2_job_specs(opened) per seed."""
    out = []
    if cp == 'cp1':
        for i in range(8):
            for g in GROUPS:
                st, d, _, seeds = STAGES[g]
                out += [(g, cand(p, w), st, d, seeds[i], False, EP_WORST) for w in WHO]
        return out
    pairs = cp2_job_specs(opened)
    for x in DEV_SEEDS:
        for g, w in pairs:
            st, d, _, _ = STAGES[g]
            out.append((g, cand(p, w), st, d, x, True, EP_WORST))
    return out


def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


def cmd_runner(a, cp):
    m93 = m112.apply(GROUPS[0], cp)
    evs = m112._events()
    if m112.prereg_id(evs) is None:
        sys.exit('M132 needs its preregistration in the ledger')
    if not checks_passed():
        sys.exit('M132 needs passing step-0 checks (checks/checks.json)')
    opened = cp2_stages(evs)
    if cp == 'cp2' and not opened:
        sys.exit('M132 CP2 needs a succeeded M132 CP1 measurement event with cp2_stages')
    p = int(a.parent)
    if p not in PARENTS:
        sys.exit('unknown lineage')
    line = CP1_JOB_STOP if cp == 'cp1' else len(DEV_SEEDS) * len(cp2_job_specs(opened)) * EP_WORST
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
    errs = m93.pool_run([lambda s=s: job(*s) for s in run_specs(cp, p, opened)], a.nproc)
    (pathlib.Path(a.out_dir) / f'{cp}_summary.json').write_text(json.dumps(
        {'parent': p, 'errors': errs, 'cut': cut, 'cpu': m93.m85_cpu(), 'hard_stop': int(a.hard_stop),
         'cp2_stages': opened}, default=str) + '\n')
    return 1 if errs else 0


# ------------------------------------------------------------------ committed REF dev (M103 S4E / M107 S2N CP2)
def ref_committed_genuine(x, g):
    """-> (ok, fails): the pinned m98.genuine at 20k (M97's checks, Bombs allowed, difficulty == [d]) AND the committed
    episode's own stage record (M103 / M107 stageobs: values == [stage], configured stage, snapshots > 0) AND the M97
    final stage_id == stage."""
    st, d, _, _ = STAGES[g]
    ok, fails = m105._ORIG['m98_genuine'](x['ep'], x['obs'], BOMB, d)
    so = x.get('stageobs') or {}
    if not (so.get('stage_values') == [st] and so.get('configured_stage') == st and int(so.get('snapshots', 0)) > 0
            and x['obs'].get('final', {}).get('stage_id') == st):
        fails = sorted(set(fails) | {'stage_values'})
    return not fails, fails


def load_ref_committed(g):
    """The committed M103 (S4E) / M107 (S2N) CP2 REF dev episodes: runner manifests checked; M103's _load integrity
    checks (task, cand, seed, arm, stage, difficulty values, stage record, M97 final stage, Bomb record), plus value20 ==
    value, cap 20k, no inconsistent guard rows."""
    root, task = REF_DEV[g]
    st, d, cap, _ = STAGES[g]
    eps = []
    for p in PARENTS:
        bad = m115.check_manifest(root / f'cp2-{p}')
        if bad:
            raise RuntimeError(f'{task} CP2 manifest mismatch in cp2-{p}: {bad[:3]}')
        c = f'm75_arm_of_{p}'
        for s in DEV_SEEDS:
            pre = ref_dev_prefix(g, p, s)
            e = json.loads(pathlib.Path(f'{pre}.json').read_text())
            obs = json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text())
            so = json.loads(pathlib.Path(f'{pre}.stageobs.json').read_text())
            bomb = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
            if e['task'] != task or e['cand'] != c or e['seed'] != s or e['arm'] != BOMB or int(e['stage']) != st \
                    or e['difficulty_values'] != [d] or int(e['cap']) != cap \
                    or e['value20'] != m112.value_of(e['report'], cap) or e['guard_rows']['inconsistent'] \
                    or bomb['forced_step'] is not None or bomb['steps'] != e['decisions'] \
                    or pathlib.Path(f'{pre}.learned.json').exists() or pathlib.Path(f'{pre}.comb.json').exists():
                raise RuntimeError(f'integrity failure in committed REF episode {pre}')
            eps.append({'prefix': pre, 'ep': e, 'obs': obs, 'stageobs': so, 'bomb': bomb, 'learned': None, 'cand': c,
                        'who': REF, 'seed': s, 'committed': task})
    return eps


# ------------------------------------------------------------------ compute
def _check_arm_records(eps):
    for x in eps:
        has_comb = pathlib.Path(f"{x['prefix']}.comb.json").exists()
        if x['who'] == ARM:
            ok, r = m121.comb_record_ok(x)
            if not ok:
                raise RuntimeError(f"comb-record integrity failure in {x['prefix']}")
            x['comb'] = r
        elif has_comb or pathlib.Path(f"{x['prefix']}.fork2.json").exists():
            raise RuntimeError(f"REF episode with a fork record in {x['prefix']}")


def load(out_dir, cp, opened=()):
    """{group: [episodes]} (None if any is missing). CP1: both arms, every group. CP2: opened groups only -- ARM (+ REF
    on S3E) from out_dir, REF on S2N / S4E from the committed M107 / M103 CP2 episodes."""
    if cp == 'cp1':
        eps = m112.load(out_dir, 'cp1')
        if eps is None:
            return None
    else:
        eps = {}
        for g in GROUPS:
            if g not in opened:
                continue
            ws = [w for gg, w in cp2_job_specs(opened) if gg == g]
            with m115.rebound(GROUPS=(g,), ALL_CANDS=[cand(p, w) for w in ws for p in PARENTS]):
                own = m112.load(out_dir, 'cp2')
            if own is None:
                return None
            eps[g] = own[g] + ([] if REF in ws else load_ref_committed(g))
    for g in eps:
        for x in eps[g]:
            x['who'] = who_of_arm(x['cand'])
        _check_arm_records(eps[g])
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


def arm_report(eps, g):
    """M112's arm_report; for committed M103 / M107 REF episodes with their own genuine / stage check."""
    if eps and all(x.get('committed') for x in eps):
        with m115.rebound(genuine=ref_committed_genuine):
            r = m112.arm_report(eps, g)
        st = STAGES[g][0]
        r['all_episodes_stage_ok'] = all(
            x['stageobs']['stage_values'] == [st] and x['obs']['final']['stage_id'] == st for x in eps)
        r['ref_source'] = eps[0]['committed']
        return r
    if any(x.get('committed') for x in eps):
        raise RuntimeError('mixed committed / own episodes in one arm report')
    return m112.arm_report(eps, g)


def compute(out_dir, cp, opened=None):
    if cp == 'cp2' and opened is None:
        opened = json.loads((pathlib.Path(out_dir) / 'cp1.json').read_text())['rule']['cp2_stages']
    eps = load(out_dir, cp, opened or ())
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    rep, v, c, all_gen, arm_gen, mech = {}, {}, {}, True, {}, {}
    for g in eps:
        m112.apply(g, cp)
        rep[g] = {w: arm_report([x for x in eps[g] if x['who'] == w], g) for w in WHO}
        v[g] = {w: [x['ep']['value20'] for x in eps[g] if x['who'] == w] for w in WHO}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in WHO}
        all_gen = all_gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in WHO)
        arm_gen[g] = rep[g][ARM]['genuine_clears'] == rep[g][ARM]['reported_clears']
        mech[g] = {w: mech_group([x for x in eps[g] if x['who'] == w]) for w in WHO}
    out = {'report': rep, 'all_reported_clears_genuine': all_gen, 'genuine_clears': c, 'mechanism': mech}
    if cp == 'cp1':
        out['rule'] = cp1_rule(v, c, all_gen)
        out['verdict'] = out['rule']['verdict']
    else:
        rr, st = {}, {}
        for g in eps:
            low = rep[g][ARM]['lowest_clear']
            rp = pathlib.Path(out_dir) / f'replay_{ARM}_{g}' / 'replay.json'
            rj = json.loads(rp.read_text()) if rp.exists() else None
            ok = bool(rj and rj.get('pass') and low is not None and rj.get('digest_equal')
                      and [int(rj['seed']), lineage_of(rj['cand'])] == low and who_of_arm(rj['cand']) == ARM)
            rr[g] = {'lowest_clear': low, 'replayed': rj is not None, 'ok': ok,
                     'steps': None if rj is None else rj['steps']}
            st[g] = stage_cp2_rule(v[g][ARM], v[g][REF], c[g][ARM], c[g][REF], arm_gen[g], ok)
        out['replays'] = rr
        out['rule'] = {'stages': st, 'cp2_stages': list(opened)}
        out['ref_dev_clears_match_brief'] = {g: c[g][REF] == REF_DEV_CLEARS[g] for g in eps if g in REF_DEV_CLEARS}
        cp1 = json.loads((pathlib.Path(out_dir) / 'cp1.json').read_text())['rule']
        out['final_verdicts'] = final_verdicts(cp1, st)
        out['verdict'] = out['final_verdicts']
    b = pathlib.Path(out_dir) / cp / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def cmd_collect(a):
    """Copy committed runner outputs (manifests checked) into OUT_DIR/<cp>; CP2: replay the lowest-seed genuine ARM dev
    clear of every opened stage in a fresh process; write <cp>.json."""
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
        for g in (r0.get('report') or {}):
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
CORE_FIELDS = ('report', 'decisions', 'value20', 'cap', 'seed', 'stage', 'model_sha256', 'difficulty',
               'difficulty_values', 'guard_rows', 'overrides', 'fallbacks', 'mechanism')


def ref_identity_compare(pre, ref):
    """REF re-run vs a committed M75-107 BOMB episode (M103 / M107 / M100): every shared field, trace, shield, Bomb and
    M97 records; the stage observer's values / snapshots where the committed episode has M103's record; no learned /
    comb / fork record on either side."""
    mine, theirs = (json.loads(pathlib.Path(f'{x}.json').read_text()) for x in (pre, ref))
    eq = {k: mine[k] == theirs[k] for k in CORE_FIELDS}
    eq['trace'] = m98.read_gz(f'{pre}.trace.jsonl.gz') == m98.read_gz(f'{ref}.trace.jsonl.gz')
    eq['shield'] = m98.read_gz(f'{pre}.shield.jsonl.gz') == m98.read_gz(f'{ref}.shield.jsonl.gz')
    for suf in ('bomb', 'm97obs'):
        eq[f'{suf}_record'] = json.loads(pathlib.Path(f'{pre}.{suf}.json').read_text()) == json.loads(
            pathlib.Path(f'{ref}.{suf}.json').read_text())
    so = pathlib.Path(f'{ref}.stageobs.json')
    stg = json.loads(pathlib.Path(f'{pre}.stage.json').read_text())
    if so.exists():
        s = json.loads(so.read_text())
        eq['stage_record'] = s['stage_values'] == stg['values'] and s['snapshots'] == stg['snapshots'] and \
            s['configured_stage'] == stg['configured_stage']
    eq['stage_observer_ok'] = stg['values'] == [int(mine['stage'])] and stg['at_reset'] == int(mine['stage'])
    eq['no_arm_records'] = not any(pathlib.Path(f'{x}.{s}.json').exists() for x in (pre, ref)
                                   for s in ('learned', 'comb', 'fork2'))
    return eq


def arm_identity_compare(pre, ref):
    eq = m121.identity_compare(pre, ref)
    a, b = (pathlib.Path(f'{x}.comb.json') for x in (pre, ref))
    eq['comb_record'] = a.exists() and b.exists() and json.loads(a.read_text()) == json.loads(b.read_text())
    return eq


def cmd_step0(a):
    """Pins, model gates, committed-file manifests, seed scan; REF identity (M103 S4E / M107 S2N dev 48600 / 42152,
    M100 S3E 48600 / 125000); ARM identity (M121 CP2 ARM S3N 48600 / 42152); ARM pipelines 156990-156992 (lineage
    48600); open-loop replays of the pipeline episodes."""
    m93 = m112.apply(GROUPS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': {f: _sha256(HERE / f) for f in list(PIN_PREFIX) + list(FULL_PINS)},
           'seed_scan': seed_scan(),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'models': {c: {'path': str(model_path(c).relative_to(HERE)), 'sha256': m112.sha256(model_path(c)),
                          'committed': committed_model_sha(c)} for c in ALL_CANDS},
           'committed_manifests': {k: not m115.check_manifest(d) for k, d in ID_MANIFEST_DIRS.items()}}
    res['committed_manifests'].update({f'{REF_DEV[g][1]}/cp2-{p}': not m115.check_manifest(REF_DEV[g][0] / f'cp2-{p}')
                                       for g in REF_DEV for p in PARENTS})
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
                                                                      pre, check=True), p=pre: run(k, cm, p, EP_WORST))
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
        ok, cr = m121.comb_record_ok(x)
        stg = m104._stage_rec(pre)
        trace = m98.read_gz(f'{pre}.trace.jsonl.gz')
        srcs = m112.bomb_sources(bomb, learned)
        for kk in src_tot:
            src_tot[kk] += srcs[kk]['confirmed']
        res['pipeline'][g] = {
            'seed': PIPE[g], 'frames': e['report']['frames'], 'cleared': bool(e['report'].get('cleared')),
            'deaths': e['report']['deaths'], 'bombs_used': e['report'].get('bombs_used'),
            'difficulty_values': e['difficulty_values'], 'stage_ok': m104.stage_ok(stg, x['obs'], st),
            'learned_ok': learned['trace_checked'] == learned['decisions'] == e['decisions'],
            'bombs_by_source': srcs, 'comb_record_ok': ok,
            'comb': {k: cr[k] for k in ('decisions', 'sync_checks', 'n_proj', 'n_fd2', 'decisions_with_telegraph',
                                        'n_tele_segments', 'tele_changed', 'guard_differs_from_fork2',
                                        'guard_differs_from_v1', 'overrides', 'fork2_overrides', 'v1_overrides',
                                        'fallbacks')} if cr else None,
            'sync_checks_ok': bool(cr and cr['sync_checks'] == len(range(0, cr['decisions'], m121.CHECK_EVERY))),
            'override_rate': Fraction(int(e['overrides']), int(e['decisions'])),
            'mechanism': m121.mech_override_before_death(trace), 'fatal': e.get('fatal'),
            'genuine': m112.genuine(x, g) if e['report'].get('cleared') else None}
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
                               and v['difficulty_values'] == [STAGES[g][1]] for g, v in pl.items())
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
    opened = json.loads((pathlib.Path(a.out_dir) / 'cp1.json').read_text())['rule']['cp2_stages']
    by = {p: {} for p in PARENTS}
    for k, v in cp1.items():                    # key = f'{group}_{cand}_{seed}'
        g, rest = k.split('_', 1)
        c = rest.rsplit('_', 1)[0]
        by[lineage_of(c)][(g, who_of_arm(c))] = by[lineage_of(c)].get((g, who_of_arm(c)), 0) + int(v)
    used = sum(chk.values()) + sum(cp1.values())
    ok, stop, proj, worst = cp2_launch(used, by, opened)
    print(json.dumps({'ok': ok, 'per_job_stop': stop, 'job_worst': worst, 'used_so_far': used, 'cp2_stages': opened,
                      'pairs': cp2_job_specs(opened), 'projection': {str(k): str(v) for k, v in proj.items()}},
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
    for name, stop in (('m132-cp1', CP1_JOB_STOP), ('m132-cp2', CP2_JOB_LINE)):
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
    if a.mode in ('m132-cp1', 'm132-cp2'):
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
