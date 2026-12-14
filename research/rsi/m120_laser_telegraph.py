#!/usr/bin/env python3
"""M120 (lane B, LONG): laser telegraphs as fork hazards (tti_fork_tele.py) in the S30F shield of LATE-107-COMBO on
Stages 5/6 -- eval only.

Brief claude/taisei-rsi-worker-brief-20261213.md, lane B (supervisor Cycle 82; M120 text = brief 20261212-f "M120"
verbatim: "checkpoints and criteria identical to M119's table"). Criteria below are the brief's, verbatim in substance
(see cp1_rule / final_rule).
H120: M118 class A on S6 (24/77; 23 lasers that become collision-active at the fatal step) and S5 lasers (21 of 48 C +
  17 of 19 A) are a second fork blind spot: the v1 fork ignores a laser until it is collision-active. Treating a
  laser's not-yet-active segment as a hazard from the moment it is visible (its telegraph; no warm-up timer is
  observable -> active over the whole horizon within the laser's remaining life) lets the shield move out early.

STEP 0 (selection, committed separately): m120_step0_select.py + its declaration (commit 8e1a31af, before any metric);
  result evidence/m120_laser_telegraph_20261213/step0/selection.json. TELE below is the member it selected (checked
  against selection.json, which must record gate_pass true).

THIN WRAPPER over the M115 driver pinned by sha256 (m115_late_combo.py 6ac5d535..., itself over the pinned
m112_b89_combo.py 4f580ac7... -> pinned m98 f40ef906..., tti_shield_bomb c3c14a5b..., M93 / M97 / M104 / M105 children),
structured as lane A's M119 driver (m119_kinematic_fork.py, not imported). No pinned file is edited; tti_shield_ext.py
(4690b012...) and oracle_lookahead.py (558d2791...) are untouched; lane A's tti_fork2.py is NOT used (one variable).
Arms (identical stack, one variable), per lineage 48500 / 48600 / 48700:
  REF = LATE-107-COMBO exactly as M115's ARM: M111 ARM-L index-107 (cand m111_late_of_<p>, M115's pinned LATE sha AND
        the M111 runner manifest) + S30F (v1 fork) + pinned M98 rule + M112 learned-request layer (skill head
        unforced). Its episode child is M115's child sequence unchanged (m112.apply, seed gate, M104 stage observer,
        m112.install_learned, m98.cmd_episode).
  ARM = the same model and stack (pseudo-cand m120_tele_of_<p>, same model file and sha gate) with ONE change: the S30F
        guard (M93 ExtGuard semantics, rows [move, a, over, t_chosen, t_new, fallback]) feeds the UNCHANGED
        tti_shield_ext.shield_action_ext a copy of the policy's observation vector whose 18 TTI entries are the
        tti_fork_tele TELE first-hit frames (v1 hazards + telegraphs; tti_fork_tele.substitute_tti). The M98 rule reads
        that guard's row (t_new <= 10), so it reads the telegraph fork too. The policy's own input is unchanged (it
        already acted on the v1 observation).
        Plumbing (install_tele): a TaiseiEnv subclass (installed after TSKILL3, under M97 / M104 / Bomb / M56
        wrappers) computes the TELE frames from each decision snapshot at observation time (keyed by the observation
        object, as the TSKILL3 cache); every CHECK_EVERY-th decision it also computes tti_fork_tele 'v1' and the guard
        requires its decoding == tti_shield.predicted_first_hit(x) of the policy's own observation (snapshot sync;
        fail closed). Record <prefix>.tele.json: radius, decisions, sync checks, telegraph lasers / segments,
        decisions with a telegraph, actions whose frame the telegraphs changed, decisions whose guard action differs
        from the v1 guard's on the same observation (report), overrides vs v1 overrides.
  V1CHK (step 0 only; identity flag): the ARM wrapper with tti_fork_tele 'v1' (R None) -> must equal REF's committed
        episode exactly (proves the wrapper changes nothing but the fork).
Groups: s5e = Stage 5 Easy (30k cap; value 30,000 on clear), val 145000-145007; s6e = Stage 6 Easy (30k), val
  145100-145107; s3n = Stage 3 Normal (20k), val 145200-145207. Pipeline 145990-145999 (step 0 checks only). Dev
  42152-42167 only in CP2 (ARM only), only after a succeeded M120 CP1 measurement with cp1_unambiguous true (M112's
  cp2_gate with M120's marks) or an 'M120 Amendment A' plan event. Sealed never; lane A's 139000-139999 never
  (identity re-runs of committed lane-B episodes only: M115 CP1 LATE 48600 141000 / 141100 / 141200 and, for CP2,
  M115 CP2 LATE 48600 / 42152).
Genuine clear = M112's genuine (pinned m98.genuine at 20k / M105 genuine30 at 30k: M97's native checks, Bombs allowed,
  difficulty == [d]; AND M104's stage check).
CRITERIA (brief 2026-12-12-f M119 table, identical for M120):
  CP1 (val, both arms, 24 eps per arm per stage): PASS iff ARM/REF S6E 30k mean >= 1.08 AND S5E >= 1.00 AND S3N >= 0.97
    AND all reported clears genuine. Unambiguous (self-continue) iff S6E >= 1.15 AND S5E >= 1.03 AND S3N >= 1.00.
    Miss with S6E < 1.00 -> FALSIFIED (stop). Other misses -> stop, wake the supervisor. (A pass that is not
    unambiguous also stops.)
  CP2 (dev 42152-42167 x 3 lineages, ARM only: S5E 30k, S6E 30k, S3N 20k = 144 eps); REF = the committed M115 CP2
    LATE-107 dev episodes (S5E 17,462.00 / 11 clears, S6E 18,294.50 / 0, S3N 17,864.02 / 36) after a 3-episode
    identity gate (48600 / 42152 per stage through this file's REF child == the committed M115 CP2 files; M115
    Amendment A procedure; mismatch -> stop: running REF in full needs its own launch, hard stop + 1.5M).
    SUPPORTED iff ARM/REF (S5E+S6E pooled 30k mean) >= 1.08 AND S3N >= 0.97 AND ARM S5E genuine clears >= 11 - 2 = 9
    AND all reported clears genuine. First S6 capability (separate claim): ARM S6E genuine clears >= 3/48 AND the
    lowest-seed clear replays digest-equal. FALSIFIED iff pooled < 1.00. Else INDETERMINATE.
  Ratios = pooled mean value ARM / pooled mean value REF (value = cap if cleared else alive frames).
REPORT ONLY: per lineage; override rate (note any stage > 15 % of alive decisions); telegraph presence (share of
  decisions with a telegraph, share whose guard action differs from v1's); Bombs by source; stay share; mechanism:
  share of S6 life losses with a shield override in the 30 decisions before death (ARM vs REF).
BUDGET (brief): <= 6.5M, hard stop 7.8M. Step 0 selection + held-out + smoke (committed, STEP0_SELECT); checks <=
  300,000; CP1 3 jobs x 1,281,000 (48 eps worst 1,280,720); CP2 (ARM only) launched only if used + 3 x per-job stop +
  140,075 (identity 80,045 + replays 2 x 30,015) <= 7.8M, per-job stop = min(1,280,720, (7.8M - used - 140,075) // 3)
  AND each lineage's projection 2 x (its ARM CP1 decisions) x 1.05 <= the per-job stop; else stop for the supervisor.
  Jobs <= 330 min.
Modes: episode / replay (children), step0, m120-cp1 / m120-cp2 (runner entries), cp2-launch, cp2-identity, collect,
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
M115_SHA = '6ac5d535944b2bdec41a9f130e66684beb6c16e58b4d39251d526ac2fd3cd20f'
TFT_SHA = '93599bb2b29c3b9fe9daff5bdf6c8818a82cfad19b72fe202a6ae5420c6faa6b'
PIN_PREFIX = {'tti_shield_ext.py': '4690b012', 'oracle_lookahead.py': '558d2791', 'tti_shield_bomb.py': 'c3c14a5b',
              'm98_shield_bomb.py': 'f40ef906', 'm112_b89_combo.py': '4f580ac7', 'm115_late_combo.py': '6ac5d535'}


def _sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def check_pins():
    bad = [f for f, pre in PIN_PREFIX.items() if not _sha256(HERE / f).startswith(pre)]
    if _sha256(HERE / 'm115_late_combo.py') != M115_SHA:
        bad.append('m115_late_combo.py (full)')
    if _sha256(HERE / 'tti_fork_tele.py') != TFT_SHA:
        bad.append('tti_fork_tele.py')
    if bad:
        raise SystemExit(f'M120 pins differ: {bad}')


check_pins()
import m115_late_combo as m115  # noqa: E402  (pinned; binds the pinned m112 for M115 at import, rebound below)

m112 = m115.m112
m98, m104 = m112.m98, m112.m104
TASK_ID, PREREG_MARK, CP1_MARK = 'M120', 'M120 preregistration', 'M120 CP1'
AMEND_A_MARK = 'M120 Amendment A'          # no amendment exists; m112.cp2_gate also opens on an unambiguous CP1 pass
OUT_DIR = HERE / 'evidence' / 'm120_laser_telegraph_20261213'
RESULTS = m112.RESULTS
PARENTS = m112.PARENTS
REF, ARM, V1 = 'late', 'tele', 'v1chk'
WHO = (REF, ARM)
BOMB = m112.BOMB
EASY, NORMAL = 1, 2
CAP30, CAP20 = m112.CAP30, m112.CAP20
EP_WORST = m112.EP_WORST
TELE_R = 6.0                               # = step0/selection.json 'selected' (tele_r6; checked at use)
TELE_NAME = 'tele_r6'
CHECK_EVERY = 10
STAGES = {'s5e': (5, EASY, CAP30, list(range(145000, 145008))),
          's6e': (6, EASY, CAP30, list(range(145100, 145108))),
          's3n': (3, NORMAL, CAP20, list(range(145200, 145208)))}
GROUPS = ('s5e', 's6e', 's3n')
LATE_GROUPS = ('s5e', 's6e')
DEV_SEEDS = list(range(42152, 42168))
PIPELINE_SEEDS = list(range(145990, 146000))
PIPE = {'s5e': 145990, 's6e': 145991, 's3n': 145992}
SCAN_BLOCK = (145000, 145999)
LANE_B = (145000, 145999)                  # brief: lane B 145000-145999 (M120)
SEALED = set(range(43000, 43100))
USED = [(104000, 109999), (120000, 129999), (130000, 139999), (140000, 144999), (42152, 42167), (43000, 43099)]
_M115_CP1 = RESULTS / 'm115-cp1-20261212' / 'cp1-48600' / 'cp1'
IDENTITIES = {
    's5e': ('m111_late_of_48600', 5, EASY, 141000, _M115_CP1 / 's5e' / 'm111_late_of_48600' / 'bomb' / '141000'),
    's6e': ('m111_late_of_48600', 6, EASY, 141100, _M115_CP1 / 's6e' / 'm111_late_of_48600' / 'bomb' / '141100'),
    's3n': ('m111_late_of_48600', 3, NORMAL, 141200, _M115_CP1 / 's3n' / 'm111_late_of_48600' / 'bomb' / '141200'),
    'v1chk_s5e': ('m120_v1chk_of_48600', 5, EASY, 141000,
                  _M115_CP1 / 's5e' / 'm111_late_of_48600' / 'bomb' / '141000')}
STEP0_SELECT = 736_597 + 188_381 + 19_872  # step-0 selection + held-out report + plumbing smoke (committed)
CHECKS_LIMIT = 300_000
CP1_JOB_WORST = 2 * sum(len(v[3]) * EP_WORST[v[2]] for v in STAGES.values())          # 1,280,720
CP1_JOB_STOP = 1_281_000
CP2_ARM_JOB_WORST = sum(len(DEV_SEEDS) * EP_WORST[v[2]] for v in STAGES.values())       # 1,280,720
IDENTITY_WORST = sum(EP_WORST[v[2]] for v in STAGES.values())                           # 80,045
REPLAY_RESERVE = 2 * EP_WORST[CAP30]                                                     # 60,030
BUDGET, TOTAL_HARD_STOP = 6_500_000, 7_800_000
CP2_PROJECTION_MARGIN = Fraction(105, 100)
JOBS = {'cp1': 'm120-cp1-20261213', 'cp2': 'm120-cp2-20261213'}
M115_CP2 = RESULTS / 'm115-cp2-20261212'
M115_TASK = 'M115'
ID_LINEAGE, ID_SEED = 48600, 42152
ID_DIR = 'cp2_identity'
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-12-f)
CP1_S6, CP1_S5, CP1_S3N = Fraction(108, 100), Fraction(1), Fraction(97, 100)
UN_S6, UN_S5, UN_S3N = Fraction(115, 100), Fraction(103, 100), Fraction(1)
CP1_FALSIFY_S6 = Fraction(1)
CP2_POOLED, CP2_S3N = Fraction(108, 100), Fraction(97, 100)
CP2_S5_CLEARS = 11 - 2
FALSIFY_POOLED = Fraction(1)
CAPABILITY_MIN = 3
OVERRIDE_NOTE = Fraction(15, 100)
MECH_WINDOW = 30


def cand(p, who):
    return {REF: f'm111_late_of_{p}', ARM: f'm120_tele_of_{p}', V1: f'm120_v1chk_of_{p}'}[who]


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of_arm(c):
    c = str(c)
    for w, pre in ((REF, 'm111_late_of_'), (ARM, 'm120_tele_of_'), (V1, 'm120_v1chk_of_')):
        if c.startswith(pre):
            return w
    raise ValueError(f'not an M120 candidate: {c}')


def lineage_of(c):
    return int(str(c).rsplit('_', 1)[1])


def model_path(c):
    who_of_arm(c)
    return m115.model_path(f'm111_late_of_{lineage_of(c)}')


def committed_model_sha(c):
    who_of_arm(c)
    return m115.committed_model_sha(f'm111_late_of_{lineage_of(c)}')


def _m112_who(c):
    """M112's view: every M120 arm is a learned-Bomb arm (learned layer installed, learned record required)."""
    who_of_arm(c)
    return m112.B89


def bind(extra_cands=()):
    """Rebind M112's module constants / names for M120 (M112's / M115's code unchanged; children re-enter here)."""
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
    ok = bool(r['s6e'] >= CP1_S6 and r['s5e'] >= CP1_S5 and r['s3n'] >= CP1_S3N and all_clears_genuine)
    un = bool(ok and r['s6e'] >= UN_S6 and r['s5e'] >= UN_S5 and r['s3n'] >= UN_S3N)
    if ok:
        verdict = 'PASS_UNAMBIGUOUS' if un else 'PASS_STOP'
    else:
        verdict = 'FALSIFIED' if r['s6e'] < CP1_FALSIFY_S6 else 'MISS_STOP'
    return {'stage_ratios': r, 'pooled_s56_ratio': pooled, 'pass': ok, 'unambiguous_pass': un, 'verdict': verdict,
            'all_reported_clears_genuine': bool(all_clears_genuine),
            'means': {g: {w: mean(v[g][w]) for w in WHO} for g in GROUPS},
            'thresholds': {'s6e': CP1_S6, 's5e': CP1_S5, 's3n': CP1_S3N, 'un_s6e': UN_S6, 'un_s5e': UN_S5,
                           'un_s3n': UN_S3N, 'falsify_s6e_below': CP1_FALSIFY_S6}}


def final_rule(v, arm_s5_clears, all_clears_genuine):
    r, pooled = ratios_of(v)
    cond = {'pooled_s56': pooled >= CP2_POOLED, 's3n_min': r['s3n'] >= CP2_S3N,
            's5_clears': arm_s5_clears >= CP2_S5_CLEARS, 'all_clears_genuine': bool(all_clears_genuine)}
    verdict = 'SUPPORTED' if all(cond.values()) else 'FALSIFIED' if pooled < FALSIFY_POOLED else 'INDETERMINATE'
    return {'stage_ratios': r, 'pooled_s56_ratio': pooled, 'conditions': cond, 'verdict': verdict,
            'arm_s5_genuine_clears': arm_s5_clears,
            'means': {g: {w: mean(v[g][w]) for w in WHO} for g in GROUPS}}


def s6_capability(arm_s6_clears, replay_ok_s6):
    return bool(arm_s6_clears >= CAPABILITY_MIN and replay_ok_s6)


def cp2_launch(used_so_far, arm_cp1_per_job):
    """-> (ok, per-job stop, projections): used + 3 x stop + identity + replays <= 7.8M, stop = min(worst, (7.8M - used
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
    vals, files = m72.evidence_seed_values(skip_prefix='m120_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m120-')
    evs = [e for e in m112._events() if not str(e.get('intervention', '')).startswith(TASK_ID)]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    lo, hi = block
    pat = r'(?<![\d.])\d{6}(?![\d.])'
    txt, resv = [], []
    for e in evs:
        body = {k: v for k, v in e.items() if k != 'next_action'}
        txt += [(e['event_id'], int(x)) for x in re.findall(pat, json.dumps(body)) if lo <= int(x) <= hi]
        resv += [(e['event_id'], int(x)) for x in re.findall(pat, str(e.get('next_action', ''))) if lo <= int(x) <= hi]
    hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
    lh = [[i, v] for i, v in led if lo <= v <= hi]
    uo = [u for u in USED if u[0] <= hi and lo <= u[1]]
    return {'block': [lo, hi], 'n_block_value_hits': len(hits), 'block_value_hits': hits[:10],
            'ledger_seed_key_hits': lh, 'ledger_text_hits': txt[:10], 'reservation_mentions_next_action': resv,
            'used_overlaps': uo, 'files_scanned': files + rf, 'seed_integers_scanned': len(vals) + len(rv),
            'in_lane_b': LANE_B[0] <= lo and hi <= LANE_B[1],
            'free': not hits and not lh and not txt and not uo and LANE_B[0] <= lo and hi <= LANE_B[1]}


bind()   # every process (runner, children) rebinds M112 before use


# ------------------------------------------------------------------ telegraph selection (step 0)
def selection(out_dir=None):
    return json.loads((pathlib.Path(out_dir or OUT_DIR) / 'step0' / 'selection.json').read_text())


def check_selection(out_dir=None):
    s = selection(out_dir)
    if not s.get('gate_pass') or TELE_R is None or s.get('selected') != TELE_NAME or \
            f'tele_r{int(TELE_R)}' != TELE_NAME:
        raise SystemExit('M120: TELE differs from the step-0 selection or the step-0 gate did not pass')
    return s


# ------------------------------------------------------------------ children
def install_tele(prefix, radius):
    """ARM / V1CHK only, inside the episode process, before the pinned M98 child runs (see the module docstring)."""
    import m54_stage3_curriculum as m54
    import tti_fork_tele as ft
    import tti_shield
    import tti_shield_ext
    from native_rl import torch_ppo
    m93 = sys.modules['m93_shield_sweep']
    m54._install()                              # TSKILL3 first (idempotent; it refuses an already patched env)
    rec = {'radius': radius, 'check_every': CHECK_EVERY, 'observations': 0, 'decisions': 0, 'sync_checks': 0,
           'decisions_with_telegraph': 0, 'n_tele_lasers': 0, 'n_tele_segments': 0, 'tele_only_hits': 0,
           'guard_differs_from_v1': 0, 'overrides': 0, 'fallbacks': 0, 'v1_overrides': 0, 'v1_fallbacks': 0,
           't_chosen_v1_at_checks': []}
    cache = []

    def remember(obs, snap):
        i = rec['observations']
        rec['observations'] += 1
        first2, info = ft.first_hit(snap, radius)
        first1 = ft.first_hit(snap, None)[0] if i % CHECK_EVERY == 0 else None
        cache.append((obs, i, [int(v) for v in first2], None if first1 is None else [int(v) for v in first1], info))
        del cache[:-6]

    base = torch_ppo.TaiseiEnv
    path = f'{prefix}.tele.json'

    class TeleEnv(base):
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
    torch_ppo.TaiseiEnv = TeleEnv

    class TeleGuard(m93.ExtGuard):
        def __call__(self, obs, move):
            from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
            lg = apply_movement_mask(self.cap.logits, [movement_action_mask(obs)])
            if int(lg.argmax(dim=1).item()) != int(move):
                raise RuntimeError('guard: policy argmax != evaluate action (fail closed)')
            hit = [c for c in reversed(cache) if c[0] is obs]
            if not hit:
                raise RuntimeError('tele: no snapshot for this observation (fail closed)')
            _, i, first2, first1, info = hit[0]
            if i != rec['decisions']:
                raise RuntimeError('tele: decision / observation out of sync (fail closed)')
            x = self.cap.x[0].tolist()
            if first1 is not None:
                t1 = tti_shield.predicted_first_hit(x)
                if ft.decode(first1) != t1:
                    raise RuntimeError(f'tele: v1 recompute != policy observation TTI at decision {i} (fail closed)')
                rec['sync_checks'] += 1
                rec['t_chosen_v1_at_checks'].append([i, t1[int(move)]])
            x2 = ft.substitute_tti(x, first2)
            lgl = lg[0].tolist()
            a, over, inf = tti_shield_ext.shield_action_ext(x2, lgl, int(move), self.h, self.fallback)
            a1, over1, inf1 = tti_shield_ext.shield_action_ext(x, lgl, int(move), self.h, self.fallback)
            rec['decisions'] += 1
            rec['guard_differs_from_v1'] += int(a != a1)
            rec['overrides'] += int(over)
            rec['fallbacks'] += int(inf.get('reason') == 'fallback')
            rec['v1_overrides'] += int(over1)
            rec['v1_fallbacks'] += int(inf1.get('reason') == 'fallback')
            rec['decisions_with_telegraph'] += int(info['n_tele_segments'] > 0)
            for k in ('n_tele_lasers', 'n_tele_segments', 'tele_only_hits'):
                rec[k] += int(info[k])
            self.rows.append([int(move), int(a), int(over), inf.get('t_chosen'), inf.get('t_new'),
                              int(inf.get('reason') == 'fallback')])
            return int(a)
    m93.ExtGuard = TeleGuard
    return rec


def cmd_episode(argv):
    """M115's child sequence (m112.apply, seed gate, M104 stage observer, learned layer, m98 child); ARM / V1CHK add
    install_tele before the m98 child."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M120: no forced Bomb steps')
    who = who_of_arm(a.cand)
    if who == V1 and not a.identity:
        sys.exit('M120: the v1 wrapper check runs as an identity episode only')
    if who == ARM:
        check_selection()
    bind(extra_cands=[a.cand] if who == V1 else ())
    g = m112.group_of(a.stage, a.difficulty)
    m112.apply(g, 'cp2' if a.dev else 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M120 episode: seed / model / gate refused')
    if a.dev and who != ARM and not identity_dev_allowed(a):
        sys.exit('M120 CP2: dev episodes are ARM only (REF only in the 3-episode identity gate)')
    m104.install_stage_obs(a.stage)
    m112.install_learned(a.out_prefix)
    if who == ARM:
        install_tele(a.out_prefix, TELE_R)
    elif who == V1:
        install_tele(a.out_prefix, None)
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
    check_selection()
    if m112.prereg_id() is None:
        sys.exit('M120 needs its preregistration in the ledger')
    if cp == 'cp2' and m112.cp2_gate(m112._events()) is None:
        sys.exit('M120 CP2 needs an unambiguous CP1 pass measurement event')
    if cp == 'cp2' and not identity_passed():
        sys.exit('M120 CP2 needs a passing REF identity gate (cp2_identity/identity.json)')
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


# ------------------------------------------------------------------ CP2 REF reuse (M115 Amendment A procedure)
def ref_dev_dir(p):
    return M115_CP2 / f'cp2-{p}'


def ref_dev_prefix(g, p, seed):
    return ref_dev_dir(p) / 'cp2' / g / cand(p, REF) / BOMB / str(seed)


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


def identity_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / ID_DIR / 'identity.json'
    if not f.exists():
        return False
    j = json.loads(f.read_text())
    return bool(j.get('pass')) and sorted(j.get('identity', {})) == sorted(GROUPS) and \
        all(v.get('pass') and all(v['equal'].values()) for v in j['identity'].values())


def load_ref_dev():
    """REF dev = the committed M115 CP2 LATE-107 episodes: runner manifest checked, then M112's load (all integrity
    checks) under task 'M115' with only that lineage's LATE candidate."""
    res = {g: [] for g in GROUPS}
    for p in PARENTS:
        bad = m115.check_manifest(ref_dev_dir(p))
        if bad:
            raise RuntimeError(f'M115 CP2 manifest mismatch in cp2-{p}: {bad[:3]}')
        with m115.rebound(TASK_ID=M115_TASK, ALL_CANDS=[cand(p, REF)]):
            eps = m112.load(ref_dev_dir(p), 'cp2')
        if eps is None:
            return None
        for g in GROUPS:
            res[g] += eps[g]
    return res


def cmd_identity(a):
    if m112.cp2_gate(m112._events()) is None:
        sys.exit('identity gate needs an unambiguous M120 CP1 pass or an M120 Amendment A (CP2 gate closed)')
    bad = m115.check_manifest(ref_dev_dir(ID_LINEAGE))
    if bad:
        sys.exit(f'M115 CP2 manifest mismatch: {bad[:3]}')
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
    res = {'lineage': ID_LINEAGE, 'seed': ID_SEED, 'cand': c, 'm115_cp2_manifest_ok': True,
           'm115_cp2_runner_cpu': json.loads((ref_dev_dir(ID_LINEAGE) / 'runner_job.json').read_text())['cpu'],
           'local_cpu': m93.m85_cpu(),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'identity': {}}
    for g in GROUPS:
        pre, ref = out / g / c / BOMB / str(ID_SEED), ref_dev_prefix(g, ID_LINEAGE, ID_SEED)
        eq = identity_compare(pre, ref)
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
def tele_record_ok(x):
    f = pathlib.Path(f"{x['prefix']}.tele.json")
    if not f.exists():
        return False, None
    r = json.loads(f.read_text())
    ok = r['radius'] is not None and float(r['radius']) == float(TELE_R) and r['decisions'] == x['ep']['decisions'] \
        and r['sync_checks'] == len(range(0, r['decisions'], CHECK_EVERY))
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
                ok, r = tele_record_ok(x)
                if not ok:
                    raise RuntimeError(f"tele-record integrity failure in {x['prefix']}")
                x['tele'] = r
            elif pathlib.Path(f"{x['prefix']}.tele.json").exists():
                raise RuntimeError(f"REF episode with a tele record: {x['prefix']}")
    return eps


def tele_report(eps):
    rs = [x['tele'] for x in eps]
    dec = sum(r['decisions'] for r in rs)
    return {'decisions': dec, 'sync_checks': sum(r['sync_checks'] for r in rs),
            'decisions_with_telegraph_share': Fraction(sum(r['decisions_with_telegraph'] for r in rs), dec) if dec
            else None,
            'tele_segments_per_decision': Fraction(sum(r['n_tele_segments'] for r in rs), dec) if dec else None,
            'tele_changed_action_frames': sum(r['tele_only_hits'] for r in rs),
            'guard_differs_from_v1_share': Fraction(sum(r['guard_differs_from_v1'] for r in rs), dec) if dec else None,
            'v1_guard_override_rate_same_states': Fraction(sum(r['v1_overrides'] for r in rs), dec) if dec else None}


def compute(out_dir, cp):
    eps = load(out_dir, cp)
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    rep, v, c, all_gen, mech = {}, {}, {}, True, {}
    for g in GROUPS:
        m112.apply(g, cp)
        rep[g] = {w: m112.arm_report([x for x in eps[g] if x['who'] == w], g) for w in WHO}
        rep[g][ARM]['tele'] = tele_report([x for x in eps[g] if x['who'] == ARM])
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
    notes = [f'{g}/{w} override rate > 15 %' for g in GROUPS for w in WHO
             if rep[g][w]['override_rate'] is not None and rep[g][w]['override_rate'] > OVERRIDE_NOTE]
    out = {'report': rep, 'all_reported_clears_genuine': all_gen, 'genuine_clears': c, 'mechanism': mech,
           'override_notes': notes, 'tele': {'member': TELE_NAME, 'radius': TELE_R}}
    if cp == 'cp1':
        out['rule'] = cp1_rule(v, all_gen)
    else:
        rok, rr = {}, {}
        for g in LATE_GROUPS:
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
    clear on S6E (capability) and S5E (report) in a fresh process; write <cp>.json."""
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
        for g in LATE_GROUPS if 'report' in r0 else ():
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
    """Pins, selection, model gates, seed scan; REF identity with one committed M115 CP1 LATE episode per stage;
    V1CHK (ARM wrapper with fork 'v1') == the committed S5E episode; ARM (TELE, lineage 48600) on one pipeline seed per
    stage (tele record + sync checks, stage / difficulty, learned skill check, Bombs by source); replays."""
    sel = check_selection(a.out_dir)
    m93 = m112.apply(GROUPS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': {f: _sha256(HERE / f) for f in list(PIN_PREFIX) + ['tti_fork_tele.py']},
           'selection': {k: sel[k] for k in ('selected', 'selected_coverage', 'gate_pass')},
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
            bind(extra_cands=[c] if who_of_arm(c) == V1 else ())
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
        f2p = pathlib.Path(f'{pre}.tele.json')
        f2r = json.loads(f2p.read_text()) if f2p.exists() else None
        if who_of_arm(c) == V1:
            eq['tele_record_v1'] = bool(f2r and f2r['radius'] is None and f2r['guard_differs_from_v1'] == 0
                                        and f2r['decisions'] == mine['decisions'])
        else:
            eq['no_tele_record'] = f2r is None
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
        ok, f2r = tele_record_ok(x)
        stg = m104._stage_rec(pre)
        trace = m98.read_gz(f'{pre}.trace.jsonl.gz')
        res['pipeline'][g] = {
            'seed': PIPE[g], 'frames': e['report']['frames'], 'cleared': bool(e['report'].get('cleared')),
            'deaths': e['report']['deaths'], 'bombs_used': e['report'].get('bombs_used'),
            'difficulty_values': e['difficulty_values'], 'stage_ok': m104.stage_ok(stg, x['obs'], st),
            'learned_ok': learned['trace_checked'] == learned['decisions'] == e['decisions'],
            'bombs_by_source': m112.bomb_sources(bomb, learned), 'tele_record_ok': ok,
            'tele': {k: f2r[k] for k in ('decisions', 'sync_checks', 'decisions_with_telegraph', 'n_tele_segments',
                                         'tele_only_hits', 'guard_differs_from_v1', 'overrides', 'v1_overrides',
                                         'fallbacks', 'v1_fallbacks')} if f2r else None,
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
                       and all(v['stage_ok'] and v['learned_ok'] and v['tele_record_ok']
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
    for name, stop in (('m120-cp1', CP1_JOB_STOP), ('m120-cp2', CP2_ARM_JOB_WORST)):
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
    if a.mode in ('m120-cp1', 'm120-cp2'):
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
        used = STEP0_SELECT + sum(chk.values()) + sum(cp1.values())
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
