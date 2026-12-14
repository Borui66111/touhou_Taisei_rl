#!/usr/bin/env python3
"""M134 (lane B, LONG): stage-scoped moving-laser hazard (S5/S6 only) in the combined fork on the S5/S6 frontier stack
(M121 ARM = LATE-107-COMBO + combined fork) -- eval only.

Brief claude/taisei-rsi-worker-brief-20261214-e.md, lane B, M134 (supervisor Cycle 94). Criteria below are the brief's,
verbatim in substance (see cp1_rule / final_rule).
H134: adding tti_fork_lasermo moving-laser hazards to the combined fork ONLY on Stages 5 and 6 raises Stage 5 Easy
  survival and clears of the M121 ARM stack, with Stage 6 Easy held.

STEP 0 (offline, committed separately: m134_step0.py + declaration @ c9ffba8d before any metric) selects the member
  (lm_fd1_m0 / lm_fd1_m1) recorded in evidence/.../step0/selection.json; this driver reads it (fail closed unless
  verdict PASS) and the preregistration names it.

THIN WRAPPER over the pinned M129 driver (m129_laser_motion.py 8dc3f4ad...; through it m121 4c46d14c..., m115, m112,
  m119, m98, tti_fork_comb 6711c4e3..., tti_fork2, tti_fork_tele, tti_fork_lasermo 03ba8315...). No pinned file is
  edited; no episode / replay / learned / guard / runner / collect / identity / checks code is copied: M129's functions
  run with M134's constants rebound on the m129 module (then m129.bind() rebinds M112). Re-stated here (disclosed):
  cmd_episode (M129's child sequence + the stage scope), seed_scan (M129's rule, M134 block / skip prefix), the M134
  rules (cp1_rule needs the S5E clears, so M129's compute is wrapped and its rule replaced), main.
Arms (identical model and stack; deterministic, mask on; per lineage 48500 / 48600 / 48700; 30k cap on S5E / S6E):
  ARM1 = M121 ARM exactly (pseudo-cand m134_a1_of_<p>): m121.install_comb(prefix, True) + M112 learned layer + pinned
         M98 rule on the comb guard row.
  ARM  = ARM1 + M129's in-process wrap of tti_fork_comb.first_hit (m129.install_lasermo; selected step-0 member)
         ENABLED IFF THE CONFIGURED STAGE (the episode's --stage argument; no observation or oracle field) is 5 or 6
         (scope_on). On any other stage nothing is installed: ARM == ARM1 (pseudo-cand m134_lm_of_<p>).
  ALD (checks only): ARM's wrapper with the laser frames forced to 0 (m134_ald_of_<p>) == committed M121 CP1 ARM S5E.
Groups: s5e = Stage 5 Easy (30k cap; value 30,000 on a genuine clear) val 165000-165007; s6e = Stage 6 Easy (30k) val
  165100-165107. (s3n Stage 3 Normal: only the scope identity episode; no CP seed.) Pipeline 165990 / 165991 (checks
  only, both arms, lineage 48600). Dev 42152-42167 only in CP2 (ARM only; ARM1 only in the identity gate 48600 / 42152 x
  S5E / S6E), only after a succeeded M134 CP1 measurement with cp1_unambiguous true or an 'M134 Amendment A' plan.
  Sealed never. Lane B 147000-149999 + 160000-169999; this task 165000-165999 (164xxx stays M129's, unplayed).
  M121's 146xxx seeds only as identity re-runs of committed M121 episodes.
CHECKS (<= 250,000, fail closed): seed scan 165000-165999; ARM1 identity vs committed M121 CP1 ARM 48600 146000 (S5E) /
  146100 (S6E) on every field + comb record; SCOPE identity: ARM on S3N 48600 / 146200 == the committed M121 CP1 ARM
  episode on every field + comb record, no lasermo record (hazard inactive); ALD == committed S5E 146000; ARM + ARM1
  pipelines 165990 (S5E) / 165991 (S6E): lasermo record active, M121's v1-recompute == policy TTI check (CombEnv, fail
  closed), stage / difficulty, learned check, ARM1 / ARM prefix agreement up to the first changed decision, rule AND
  learned Bombs confirmed (pooled over the ARM pipelines), ARM replays digest-equal.
CRITERIA (brief 2026-12-14-e, M134; ratio = ARM 30k mean / ARM1 30k mean, value = 30,000 on a genuine clear):
  CP1 (val, both arms, 24 eps per stage per arm, 96 total): PASS iff S5E >= 1.04 AND S6E >= 0.97. Unambiguous
    (self-continue) iff S5E >= 1.08 AND S6E >= 1.00 AND ARM S5E clears >= ARM1 S5E clears. FALSIFIED iff S5E < 1.00
    (final). Anything else: stop, wake the supervisor (a pass that is not unambiguous also stops; a reported clear that
    is not genuine is an integrity stop).
  CP2 (dev 42152-42167 x 3, ARM only, S5E + S6E = 96 eps): identity gate first (ARM1 recompute 48600 / 42152 x S5E /
    S6E == committed M121 CP2 comb dev, every field); REF = the committed M121 CP2 comb dev episodes (S5E 22/48, S6E
    22,992.40).
    SUPPORTED iff S5E dev ratio >= 1.04 AND pooled (S5E+S6E) >= 1.02 AND ARM S5E genuine clears >= 25 (REF 22 + 3) AND
    every ARM reported clear genuine AND the lowest-seed ARM S5E clear (ties: lowest lineage) replays open-loop
    digest-equal. FALSIFIED iff S5E ratio < 1.00 OR ARM S5E clears < 22; else INDETERMINATE.
    Secondary (preregistered): ARM S6E genuine dev clears >= 3/48 with the lowest-seed S6E clear replaying digest-equal
    -> first Stage 6 Easy capability claim (after audit).
REPORT ONLY: override rate, lasermo-active share and guard != comb share per stage, Bombs by source and stock at death,
  life losses by killer class (M135 if it runs), per-lineage numbers.
BUDGET (brief): <= 4.5M decisions, hard stop 5.4M; jobs <= 330 min; fan-out one job per lineage; <= 2 worker runs.
  Step 0 944,166 (declared; over the brief's 0.6M step line with a written reason, see m134_step0.py); checks <= 250,000;
  CP1 3 jobs x 960,600 hard stop (32 eps worst 960,480); CP2 (ARM only) launched only if used + 3 x per-job stop +
  reserve (identity 60,030 + replays 60,030) <= 5.4M, per-job stop = min(960,480, (5.4M - used - reserve) // 3) AND each
  lineage's projection 2 x (its ARM CP1 decisions) x 1.05 <= the per-job stop; else stop for the supervisor.
Modes: episode / replay (children), step0 (checks), m134-cp1 / m134-cp2 (runner entries), cp2-launch, cp2-identity,
  collect, recompute, seed-scan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
FULL_PINS = {'m129_laser_motion.py': '8dc3f4ada9fd',
             'm129_step0.py': 'd8b0302697cb',
             'tti_fork_lasermo.py': '03ba83159b01699a6a67bd9e191b9f97a0d97d19f569828b4cf5cf957e490cc3',
             'm121_combined_fork.py': '4c46d14c87d8407984aa821f900fffe9858f284f86affa6a48c60a9801f3b695',
             'tti_fork_comb.py': '6711c4e340bf6a3aa1b9b9cd05df2ff610b42ea9df8c155282c3cf8c6f737896',
             'm128_s5_anatomy.py': '4ef75e660825'}


def _sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def check_pins():
    bad = [f for f, pre in FULL_PINS.items() if not _sha256(HERE / f).startswith(pre)]
    if bad:
        raise SystemExit(f'M134 pins differ: {bad}')


check_pins()
import m129_laser_motion as m129  # noqa: E402  (pinned; checks its own pins and binds M112 for M129 -- rebound below)

m121, m112, m115 = m129.m121, m129.m112, m129.m115
m98, m104 = m129.m98, m129.m104
TASK_ID, PREREG_MARK, CP1_MARK = 'M134', 'M134 preregistration', 'M134 CP1'
AMEND_A_MARK = 'M134 Amendment A'          # no amendment exists; M112's cp2_gate also opens on an unambiguous CP1 pass
OUT_DIR = HERE / 'evidence' / 'm134_scoped_lasermo_20261214'
SELECTION = OUT_DIR / 'step0' / 'selection.json'
A1, A2, ALD = m129.A1, m129.A2, m129.ALD
WHO = (A1, A2)
BOMB = m112.BOMB
EASY, NORMAL = 1, 2
CAP30, CAP20 = m112.CAP30, m112.CAP20
EP_WORST = m112.EP_WORST
SCOPE_STAGES = frozenset({5, 6})
STAGES = {'s5e': (5, EASY, CAP30, list(range(165000, 165008))),
          's6e': (6, EASY, CAP30, list(range(165100, 165108))),
          's3n': (3, NORMAL, CAP20, [])}          # scope identity episode only (no CP seed)
GROUPS = ('s5e', 's6e')
PIPE = {'s5e': 165990, 's6e': 165991}
PIPELINE_SEEDS = list(range(165990, 166000))
SCAN_BLOCK = (165000, 165999)
LANE_B = (160000, 169999)
USED = list(m129.USED) + [(164000, 164999)]
TEXT_NOT_SEED = {}                       # filled only with exact, disclosed non-seed ledger hits (none expected)
_M121_CP1_EP = m129._M121_CP1_EP
IDENTITIES = {
    'a1_s5e': ('m134_a1_of_48600', 5, EASY, 146000, _M121_CP1_EP / 's5e' / 'm121_comb_of_48600' / 'bomb' / '146000'),
    'a1_s6e': ('m134_a1_of_48600', 6, EASY, 146100, _M121_CP1_EP / 's6e' / 'm121_comb_of_48600' / 'bomb' / '146100'),
    'scope_s3n': ('m134_lm_of_48600', 3, NORMAL, 146200,
                  _M121_CP1_EP / 's3n' / 'm121_comb_of_48600' / 'bomb' / '146200'),
    'ald_s5e': ('m134_ald_of_48600', 5, EASY, 146000,
                _M121_CP1_EP / 's5e' / 'm121_comb_of_48600' / 'bomb' / '146000')}
CHECKS_LIMIT = 250_000
CP1_JOB_WORST = 2 * sum(len(STAGES[g][3]) * EP_WORST[STAGES[g][2]] for g in GROUPS)        # 960,480
CP1_JOB_STOP = 960_600
DEV_SEEDS = list(range(42152, 42168))
CP2_ARM_JOB_WORST = sum(len(DEV_SEEDS) * EP_WORST[STAGES[g][2]] for g in GROUPS)           # 960,480
IDENTITY_WORST = sum(EP_WORST[STAGES[g][2]] for g in GROUPS)                              # 60,030
REPLAY_RESERVE = sum(EP_WORST[STAGES[g][2]] for g in GROUPS)                              # 60,030
BUDGET, TOTAL_HARD_STOP = 4_500_000, 5_400_000
STEP0_DECLARED = 944_166
CP2_PROJECTION_MARGIN = Fraction(105, 100)
JOBS = {'cp1': 'm134-cp1-20261214', 'cp2': 'm134-cp2-20261214'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-14-e, M134)
CP1_S5, CP1_S6 = Fraction(104, 100), Fraction(97, 100)
UN_S5, UN_S6 = Fraction(108, 100), Fraction(1)
CP1_FALSIFY_S5 = Fraction(1)
CP2_S5, CP2_POOLED = Fraction(104, 100), Fraction(102, 100)
CP2_S5_CLEARS = 25
FALSIFY_S5, FALSIFY_S5_CLEARS = Fraction(1), 22
CAPABILITY_MIN = 3


def scope_on(stage):
    """The laser-motion layer is enabled iff the CONFIGURED stage (the episode's --stage argument) is 5 or 6."""
    return int(stage) in SCOPE_STAGES


def cand(p, who):
    return {A1: f'm134_a1_of_{p}', A2: f'm134_lm_of_{p}', ALD: f'm134_ald_of_{p}'}[who]


ALL_CANDS = [cand(p, w) for w in WHO for p in m112.PARENTS]


def who_of_arm(c):
    """M134 arm of a candidate name; M121's committed ARM (comb) episodes ('m121_comb_of_') are ARM1 (CP2 REF reuse)."""
    c = str(c)
    for w, pre in ((A1, 'm134_a1_of_'), (A2, 'm134_lm_of_'), (ALD, 'm134_ald_of_'), (A1, 'm121_comb_of_')):
        if c.startswith(pre):
            return w
    raise ValueError(f'not an M134 candidate: {c}')


# ------------------------------------------------------------------ pure rules (tested)
mean = m129.mean


def ratios_of(v):
    """v = {group: {A1: [values], A2: [values]}} -> per-stage ratios A2 / A1 of pooled means (S5E, S6E) and the pooled
    S5E+S6E ratio."""
    r = {g: mean(v[g][A2]) / mean(v[g][A1]) for g in GROUPS}
    pooled = mean(v['s5e'][A2] + v['s6e'][A2]) / mean(v['s5e'][A1] + v['s6e'][A1])
    return r, pooled


def cp1_rule(v, s5_clears, all_clears_genuine):
    """s5_clears = {A1: ARM1 S5E genuine clears, A2: ARM S5E genuine clears}."""
    r, pooled = ratios_of(v)
    ok = bool(r['s5e'] >= CP1_S5 and r['s6e'] >= CP1_S6)
    un = bool(r['s5e'] >= UN_S5 and r['s6e'] >= UN_S6 and int(s5_clears[A2]) >= int(s5_clears[A1]))
    if r['s5e'] < CP1_FALSIFY_S5:
        verdict = 'FALSIFIED'
    elif un:
        verdict = 'PASS_UNAMBIGUOUS'
    elif ok:
        verdict = 'PASS_STOP'
    else:
        verdict = 'MISS_STOP'
    integrity_stop = not bool(all_clears_genuine)
    return {'stage_ratios': r, 'pooled_s56_ratio': pooled, 'pass': ok or un, 'unambiguous_pass': un,
            'verdict': verdict, 'all_reported_clears_genuine': bool(all_clears_genuine),
            's5e_genuine_clears': {A1: int(s5_clears[A1]), A2: int(s5_clears[A2])},
            'integrity_stop': integrity_stop, 'self_continue': bool(un and not integrity_stop),
            'means': {g: {w: mean(v[g][w]) for w in WHO} for g in GROUPS},
            'thresholds': {'s5e': CP1_S5, 's6e': CP1_S6, 'un_s5e': UN_S5, 'un_s6e': UN_S6,
                           'un_s5e_clears': 'ARM >= ARM1', 'falsify_s5e_below': CP1_FALSIFY_S5}}


def final_rule(v, arm_s5_clears, all_clears_genuine, replays_ok):
    """replays_ok = {group: bool} for the lowest-seed ARM clear of each stage (True when the stage has no clear); only
    S5E's enters SUPPORTED (S6E's enters the secondary claim)."""
    r, pooled = ratios_of(v)
    cond = {'s5e_min': r['s5e'] >= CP2_S5, 'pooled_s56': pooled >= CP2_POOLED,
            's5_clears': arm_s5_clears >= CP2_S5_CLEARS, 'all_clears_genuine': bool(all_clears_genuine),
            's5e_replay': bool(replays_ok['s5e'])}
    if r['s5e'] < FALSIFY_S5 or arm_s5_clears < FALSIFY_S5_CLEARS:
        verdict = 'FALSIFIED'
    elif all(cond.values()):
        verdict = 'SUPPORTED'
    else:
        verdict = 'INDETERMINATE'
    return {'stage_ratios': r, 'pooled_s56_ratio': pooled, 'conditions': cond, 'verdict': verdict,
            'arm_s5_genuine_clears': arm_s5_clears,
            'means': {g: {w: mean(v[g][w]) for w in WHO} for g in GROUPS}}


def s6_capability(arm_s6_clears, replay_ok_s6):
    return bool(arm_s6_clears >= CAPABILITY_MIN and replay_ok_s6)


def cp2_launch(used_so_far, arm_cp1_per_job):
    """M129's rule on M134's lines (5.4M hard stop, 96-episode CP2): -> (ok, per-job stop, projections)."""
    return m129.cp2_launch(used_so_far, arm_cp1_per_job)


def bombs_confirmed(pipeline):
    """Checks: confirmed Bombs by source pooled over the ARM pipelines -> (rule incl. both, learned incl. both)."""
    r = sum(int(v[A2]['bombs_by_source']['rule']['confirmed']) + int(v[A2]['bombs_by_source']['both']['confirmed'])
            for v in pipeline.values())
    lr = sum(int(v[A2]['bombs_by_source']['learned']['confirmed']) + int(v[A2]['bombs_by_source']['both']['confirmed'])
             for v in pipeline.values())
    return r, lr


# ------------------------------------------------------------------ seed scan (M129's rule, M134 block / prefix)
def seed_scan(block=None):
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m134_')
    rv, rf = m72.evidence_seed_values(root=m112.RESULTS, skip_prefix='m134-')
    evs = [e for e in m112._events() if not str(e.get('intervention', '')).startswith(TASK_ID)]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    lo, hi = block or SCAN_BLOCK
    pat = r'(?<![\d.])\d{6}(?![\d.])'
    txt, resv, excused = [], [], []
    for e in evs:
        body = {k: v for k, v in e.items() if k != 'next_action'}
        bj = json.dumps(body)
        for x in re.findall(pat, bj):
            if lo <= int(x) <= hi:
                key = TEXT_NOT_SEED.get((e['event_id'], int(x)))
                if key is not None and m129.text_not_seed(e, bj, x, key):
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


# ------------------------------------------------------------------ compute wrapper (CP1 rule needs S5E clears)
_ORIG_COMPUTE = m129.compute
_STASH = {}


def _cp1_hook(v, all_clears_genuine):
    _STASH['v'] = v
    return {'verdict': 'PENDING'}


def compute(out_dir, cp):
    """M129's compute (unchanged; M134 constants) with the CP1 rule evaluated with the S5E genuine clears."""
    _STASH.clear()
    r = _ORIG_COMPUTE(out_dir, cp)
    if cp == 'cp1' and 'rule' in r:
        r['rule'] = cp1_rule(_STASH['v'], r['genuine_clears']['s5e'], r['all_reported_clears_genuine'])
        r['verdict'] = r['rule']['verdict']
    return r


# ------------------------------------------------------------------ rebinding of the pinned M129 module
REBIND = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR,
              SELECTION=SELECTION, STAGES=STAGES, GROUPS=GROUPS, DEV_SEEDS=DEV_SEEDS, PIPE=PIPE,
              PIPELINE_SEEDS=PIPELINE_SEEDS, SCAN_BLOCK=SCAN_BLOCK, LANE_B=LANE_B, USED=USED,
              TEXT_NOT_SEED=TEXT_NOT_SEED, IDENTITIES=IDENTITIES, CHECKS_LIMIT=CHECKS_LIMIT,
              CP1_JOB_WORST=CP1_JOB_WORST, CP1_JOB_STOP=CP1_JOB_STOP, CP2_ARM_JOB_WORST=CP2_ARM_JOB_WORST,
              IDENTITY_WORST=IDENTITY_WORST, REPLAY_RESERVE=REPLAY_RESERVE, BUDGET=BUDGET,
              TOTAL_HARD_STOP=TOTAL_HARD_STOP, STEP0_DECLARED=STEP0_DECLARED,
              CP2_PROJECTION_MARGIN=CP2_PROJECTION_MARGIN, JOBS=JOBS, ME=ME, WHO=WHO, CAPABILITY_MIN=CAPABILITY_MIN,
              cand=cand, ALL_CANDS=ALL_CANDS, who_of_arm=who_of_arm, seed_scan=seed_scan, ratios_of=ratios_of,
              cp1_rule=_cp1_hook, final_rule=final_rule, s6_capability=s6_capability, compute=compute)


def bind(extra_cands=()):
    for k, v in REBIND.items():
        setattr(m129, k, v)
    m129.bind(extra_cands)
    return m112


bind()


# ------------------------------------------------------------------ children
def cmd_episode(argv):
    """M129's child sequence (m112.apply, seed gate, M104 stage observer, learned layer, comb); ARM / ALD add M129's
    install_lasermo (selected step-0 member) iff scope_on(configured stage); then the pinned m98 child."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M134: no forced Bomb steps')
    who = who_of_arm(a.cand)
    if not str(a.cand).startswith('m134_'):
        sys.exit('M134: M134 candidates only')
    if who == ALD and not (a.identity and scope_on(a.stage)):
        sys.exit('M134: the disabled-lasermo wrapper check runs as an S5/S6 identity episode only')
    bind(extra_cands=[a.cand] if who == ALD else ())
    g = m112.group_of(a.stage, a.difficulty)
    m112.apply(g, 'cp2' if a.dev else 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M134 episode: seed / model / gate refused')
    if a.dev and who != A2 and not m129.identity_dev_allowed(a):
        sys.exit('M134 CP2: dev episodes are ARM only (ARM1 only in the identity gate)')
    m104.install_stage_obs(a.stage)
    m112.install_learned(a.out_prefix)
    m121.install_comb(a.out_prefix, True)
    if who in (A2, ALD) and scope_on(a.stage):
        mode, margin = m129.selected_member()
        m129.install_lasermo(a.out_prefix, mode, margin, enabled=(who == A2))
    return m98.cmd_episode(argv)


m129.cmd_episode = cmd_episode


# ------------------------------------------------------------------ checks (M129's, + Bombs confirmed)
def cmd_step0(a):
    rc = m129.cmd_step0(a)
    f = pathlib.Path(a.out_dir) / 'checks' / 'checks.json'
    res = json.loads(f.read_text())
    if 'pipeline' not in res:
        return rc
    rule, learned = bombs_confirmed(res['pipeline'])
    res['arm_pipeline_bombs_confirmed'] = {'rule_incl_both': rule, 'learned_incl_both': learned}
    sc = res['identity'].get('scope_s3n', {})
    res['scope_identity_s3n'] = bool(sc.get('pass') and sc.get('equal', {}).get('no_lasermo_record'))
    res['pass_m129_checks'] = res['pass']
    res['pass'] = bool(res['pass'] and rule > 0 and learned > 0 and res['scope_identity_s3n'])
    f.write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'pass_m129_checks', 'arm_pipeline_bombs_confirmed',
                                          'scope_identity_s3n', 'decisions')}))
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
    for name, stop in (('m134-cp1', CP1_JOB_STOP), ('m134-cp2', CP2_ARM_JOB_WORST)):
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
            s.add_argument('--results-dir', default=str(m112.RESULTS))
    s = sub.add_parser('cp2-launch')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return m112.cmd_replay(a)
    if a.mode in ('m134-cp1', 'm134-cp2'):
        return m129.cmd_runner(a, a.mode.split('-')[1])
    if a.mode == 'step0':
        return cmd_step0(a)
    if a.mode == 'cp2-identity':
        return m129.cmd_identity(a)
    if a.mode == 'collect':
        return m129.cmd_collect(a)
    if a.mode == 'cp2-launch':
        chk = json.loads((pathlib.Path(a.out_dir) / 'checks' / 'budget.json').read_text())['charged']
        cp1 = json.loads((pathlib.Path(a.out_dir) / 'cp1' / 'budget.json').read_text())['charged']
        per = {p: sum(v for k, v in cp1.items() if f'_{cand(p, A2)}_' in k) for p in m112.PARENTS}
        used = STEP0_DECLARED + sum(chk.values()) + sum(cp1.values())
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
