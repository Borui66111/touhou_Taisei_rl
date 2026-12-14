#!/usr/bin/env python3
"""M115 (lane B): M111 LATE-107 vs M106 ARM-B-89 as the base of the BOMB stack on the Stage 5/6 frontier -- eval only.

Brief claude/taisei-rsi-worker-brief-20261212-c.md task M115 (rank 2, lane B; supervisor Cycle 74).
H115: M111's late-stage exposure (learned-only S5+S6 1.73x over ARM-B-89) carries into the BOMB stack: LATE-107 + S30F
  + M98 rule survives Stage 5/6 Easy longer and clears Stage 5 more often than B89-COMBO (M112 dev S5 7/48, S6 0/48),
  without losing Stage 3 Normal.

THIN WRAPPER over the M112 driver, pinned by sha256 at its CP2 commit (m112_b89_combo.py 4f580ac7...); no pinned file
is edited and no episode / replay / learned-request code is copied:
  * Episode and replay children = M112's: the pinned M98 child (M93's child, M97's read-only observer, tti_shield_bomb
    BombGuard(ExtGuard h 30 fallback) + make_bomb_env), M104's stage observer, M105's 30k rebinds, and M112's
    learned-request layer (`install_learned`: own skill head unforced, executed Bomb = rule OR learned, evaluate's masked
    skill argmax checked at every decision, fail closed) -- installed for BOTH arms here, since both are learned-Bomb
    policies. `cmd_episode` below is m112.cmd_episode with that one difference (it calls m112's functions in the same
    order: apply, seed_allowed, install_stage_obs, install_learned, m98.cmd_episode).
  * Only M112 module constants / name bindings are rebound in every process (`bind()`): task id / marks, out dir, seeds,
    identities, scan block, job names, budgets, ME = this file, and the arm naming: cand / who_of / ALL_CANDS / WHO /
    model_path / committed_model_sha. Inside M112's code `who_of` maps both arms to M112's learned-arm label (so its
    `cmd_episode`-equivalent installs the learned layer and its `load` requires a learned record for every episode);
    this file splits arms with its own `who_of_arm`.
  * New code here (no episode code): the score-based CP1 / final rules (brief, verbatim), compute over M112's `load` /
    `arm_report`, the runner (M112's loop and queue), the CP2 launch check (M112's `cp2_launch` with M115's constants),
    step 0, collect (manifests checked; replays) and the seed scan (M112's rule; own dirs skipped).
Arms (per lineage 48500 / 48600 / 48700), both in the identical BOMB stack (S30F + pinned M98 rule, skill head unforced):
  REF = B89 = M106 ARM-B index-89 (cand m106_bomb_of_<p>; M112's pinned sha AND the M106 runner manifest) -- exactly
    M112's B89 arm.
  ARM = LATE-107 = M111 ARM-L index-107 (cand m111_late_of_<p> = fanout/results/m111-cp1-20261212/cp1-<p>/
    m111_late_of_<p>/cp2_model_phase107.pt; sha256 pinned below AND equal to the M111 runner manifest; read only).
Groups: s5e = Stage 5 Easy (30k cap, value 30,000 on clear), val 141000-141007; s6e = Stage 6 Easy (30k), val
  141100-141107; s3n = Stage 3 Normal (20k), val 141200-141207. Pipeline 141990-141999 (step 0 only, never counted).
  Dev 42152-42167 only in CP2, only after a succeeded M115 CP1 measurement with cp1_unambiguous true (M112's gate with
  M115's marks). Sealed never; lane A's 137000-139999 never.
Genuine clear = M112's genuine (pinned m98.genuine at 20k / M105 genuine30 at 30k: M97's native checks, Bombs allowed,
  difficulty == [d]; AND M104's stage check).
Criteria (brief 2026-12-12-c, verbatim):
  CP1 (val x 3 lineages, 24 eps per stage per arm; S5E/S6E 30k, S3N 20k): score = mean(S5E ratio, S6E ratio) of 30k
    clear-as-cap means ARM/REF >= 1.08 AND S3N ratio >= 0.95. Unambiguous iff score >= 1.15 AND S3N >= 1.00 AND both
    S5/S6 ratios >= 1.00. A non-unambiguous pass stops for the supervisor.
  CP2 (dev 42152-42167 x 3, both arms, three stages, 48 per stage per arm).
  SUPPORTED iff CP2 score >= 1.10 AND S3N >= 0.95x AND ARM S5 genuine clears >= REF's AND every reported clear genuine
    AND the lowest-seed ARM dev clear per cleared stage replays digest-equal. FALSIFIED iff CP1 or CP2 score < 1.00.
    Else INDETERMINATE. First-capability rule (report): Stage 6 Easy counts as a first capability iff ARM >= 3/48
    genuine dev clears + replay. (Ratio = ARM pooled mean value / REF pooled mean value per stage.)
Budget: <= 6.0M, hard stop 7.0M = step 0 <= 250,000; CP1 3 jobs x 1,281,000 (48 eps worst 1,280,720); CP2 launched
  only if decisions so far + 3 x CP2 per-job stop + 80,045 (replays: 2 x 30,015 + 20,015) <= 7,000,000, with the per-job
  stop = min(2,561,440, (7,000,000 - so far - 80,045) // 3) AND each lineage's projection 2 x (its CP1 decisions) x 1.05
  <= the per-job stop (M112's rule; M112's measured CP2/CP1 per job was 1.93-2.00); otherwise stop for the supervisor.

Amendment A (supervisor Cycle 76, brief claude/taisei-rsi-worker-brief-20261212-d.md rank 1; criteria UNCHANGED):
  CP2 halves its cost by reusing REF. M115's REF (B89 in the identical BOMB stack) was already played on exactly the CP2
  configuration (dev 42152-42167 x 3 lineages; S5E/S6E 30k, S3N 20k) as M112 CP2's B89 arm. The CP2 gate (pinned
  m112.cp2_gate with the mark 'M115 Amendment A') opens on CP1 T-20261128-378 (cp1_pass) + the 'M115 Amendment A'
  experiment_plan citing it. Then:
  * identity gate (`cp2-identity`, before any ARM dev episode): REF through this file's episode child on lineage 48600,
    dev seed 42152, one episode per stage; report, decisions, value, cap, trace, shield rows, Bomb record, learned
    record, M97 observer final and M104 stage record must equal the committed M112 CP2 files
    (fanout/results/m112-cp2-20261212/cp2-48600/cp2/<g>/m106_bomb_of_48600/bomb/42152.*); writes
    OUT_DIR/cp2_identity/identity.json. All equal -> REF dev = the 144 committed M112 CP2 B89 episodes (read only;
    every M112 runner SHA256SUMS line checked first; loaded with M112's own integrity checks under task 'M112').
    Any mismatch -> stop (the brief's fallback -- REF also on dev, hard stop 7.2M -- needs its own launch).
  * CP2 runner (`m115-cp2`): ARM = LATE-107 only (48 dev episodes per lineage, seed-major); refuses to start without a
    passing identity.json; per-job line = the ARM-only worst case 1,280,720 (<= (7.0M - used - identity) // 3).
  * compute / collect for CP2: ARM from this task's runs, REF from the M112 files; rules unchanged.

Modes: episode / replay (children), step0, m115-cp1 / m115-cp2 (runner entries), cp2-launch, cp2-identity, collect,
  recompute, seed-scan.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
M112_SHA = '4f580ac7a5ccdc1da50b246ae9357ec3b7bbaa364559a56e326c7ad76e0505a9'


def _sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


if _sha256(HERE / 'm112_b89_combo.py') != M112_SHA:
    raise SystemExit('m112_b89_combo.py differs from the pinned M112 driver (sha256)')
import m112_b89_combo as m112  # noqa: E402  (pinned above; imports the pinned m105 / m104 / m98 / m97 / tsb)

m98, m104 = m112.m98, m112.m104
TASK_ID, PREREG_MARK, CP1_MARK = 'M115', 'M115 preregistration', 'M115 CP1'
AMEND_A_MARK = 'M115 Amendment A'      # supervisor Cycle 76 (brief 2026-12-12-d rank 1): REF reused from M112 CP2
OUT_DIR = HERE / 'evidence' / 'm115_late_combo_20261212'
RESULTS = m112.RESULTS
M111_RESULTS = RESULTS / 'm111-cp1-20261212'
PARENTS = m112.PARENTS
REF, ARM = 'b89', 'late'               # REF label == M112's learned-arm label (m112.B89)
WHO = (REF, ARM)
BOMB = m112.BOMB
EASY, NORMAL = 1, 2
CAP30, CAP20 = m112.CAP30, m112.CAP20
EP_WORST = m112.EP_WORST
LATE_SHA = {48500: '4672d401da24900f560e380c3ed217a8ae9b18dce06329b071ae3fc9d4e9c65f',
            48600: '8995cd246ec3429c68a5a1c570a76c2e78f79ca4a00d4d45b9b9c879807d472a',
            48700: 'c3298e4a6ad21c7211be3ee3ab946e032c1c386ee414a71b2db5495b7896ca13'}
# group -> (stage, difficulty, cap, val seeds)
STAGES = {'s5e': (5, EASY, CAP30, list(range(141000, 141008))),
          's6e': (6, EASY, CAP30, list(range(141100, 141108))),
          's3n': (3, NORMAL, CAP20, list(range(141200, 141208)))}
GROUPS = ('s5e', 's6e', 's3n')
LATE_GROUPS = ('s5e', 's6e')
DEV_SEEDS = list(range(42152, 42168))
PIPELINE_SEEDS = list(range(141990, 142000))
PIPE = {'s5e': 141990, 's6e': 141991, 's3n': 141992}
PIPE_EXTRA_S3N = [141993, 141994]           # only if no learned AND rule Bomb was confirmed on the first three
SCAN_BLOCK = (141000, 141999)
LANE_B = (140000, 149999)
SEALED = set(range(43000, 43100))
USED = [(120000, 122999), (123000, 123299), (124000, 124099), (125000, 125099), (125500, 125899),
        (126000, 126399), (127000, 127999), (128000, 128999), (129000, 129999), (140000, 140999), (42152, 42167),
        (43000, 43099), (104000, 109999), (130000, 139999)]
# identity: REF (B89) through this binding == committed M112 CP1 B89 episodes (lineage 48600, AMD EPYC 7763 runner),
# one per stage (S5E 129001 1 Bomb; S6E 129106 0 Bombs; S3N 129205 1 Bomb); also compares the learned record
_M112_CP1 = RESULTS / 'm112-cp1-20261212' / 'cp1-48600' / 'cp1'
IDENTITIES = {
    's5e': ('m106_bomb_of_48600', 5, EASY, 129001, _M112_CP1 / 's5e' / 'm106_bomb_of_48600' / 'bomb' / '129001'),
    's6e': ('m106_bomb_of_48600', 6, EASY, 129106, _M112_CP1 / 's6e' / 'm106_bomb_of_48600' / 'bomb' / '129106'),
    's3n': ('m106_bomb_of_48600', 3, NORMAL, 129205, _M112_CP1 / 's3n' / 'm106_bomb_of_48600' / 'bomb' / '129205')}
STEP0_LIMIT = 250_000
CP1_JOB_WORST = 2 * sum(len(v[3]) * EP_WORST[v[2]] for v in STAGES.values())          # 1,280,720
CP1_JOB_STOP = 1_281_000
CP2_JOB_WORST = 2 * sum(len(DEV_SEEDS) * EP_WORST[v[2]] for v in STAGES.values())     # 2,561,440
REPLAY_RESERVE = sum(EP_WORST[v[2]] for v in STAGES.values())                         # 80,045
BUDGET, TOTAL_HARD_STOP = 6_000_000, 7_000_000
CP2_PROJECTION_MARGIN = Fraction(105, 100)
JOBS = {'cp1': 'm115-cp1-20261212', 'cp2': 'm115-cp2-20261212'}
# Amendment A: REF dev episodes = M112 CP2 B89 arm (committed runner outputs, read only)
M112_CP2 = RESULTS / 'm112-cp2-20261212'
M112_TASK = 'M112'
ID_LINEAGE, ID_SEED = 48600, 42152
CP2_ARM_JOB_WORST = sum(len(DEV_SEEDS) * EP_WORST[v[2]] for v in STAGES.values())       # 1,280,720
IDENTITY_WORST = REPLAY_RESERVE                                                          # 80,045 (one per stage)
ID_DIR = 'cp2_identity'
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# ledger text hits in the block that are not seeds (classified by reading the events; reported, never ignored silently)
NON_SEED_LEDGER_HITS = {('T-20261128-288', 141781): 'numerator of the fraction 141781/16 = 8,861.31 (M87 ARM-71 dev mean '
                                                     'threshold, metrics.cp2_ref_m87_arm71_dev)',
                        ('T-20261128-339', 141781): 'numerator of the fraction 141781/16 = 8,861.31 (M106 CP2 absolute '
                                                     'threshold, intervention text and metrics.cp2_abs)'}
# criteria (brief 2026-12-12-c, verbatim)
CP1_SCORE, CP1_S3N_MIN = Fraction(108, 100), Fraction(95, 100)
UN_SCORE, UN_S3N_MIN, UN_LATE_MIN = Fraction(115, 100), Fraction(1), Fraction(1)
CP2_SCORE, CP2_S3N_MIN = Fraction(110, 100), Fraction(95, 100)
FALSIFY_SCORE = Fraction(1)
CAPABILITY_MIN = 3


def cand(p, who):
    return f'm106_bomb_of_{p}' if who == REF else f'm111_late_of_{p}'


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of_arm(c):
    c = str(c)
    if c.startswith('m106_bomb_of_'):
        return REF
    if c.startswith('m111_late_of_'):
        return ARM
    raise ValueError(f'not an M115 candidate: {c}')


def lineage_of(c):
    return int(str(c).rsplit('_', 1)[1])


def model_path(c):
    if who_of_arm(c) == REF:
        return m112.M106_RESULTS / f'cp1-{lineage_of(c)}' / f'm106_bomb_of_{lineage_of(c)}' / 'cp2_model_phase89.pt'
    p = lineage_of(c)
    return M111_RESULTS / f'cp1-{p}' / f'm111_late_of_{p}' / 'cp2_model_phase107.pt'


def committed_model_sha(c):
    """REF: M112's B89 gate (pinned sha AND M106 runner manifest). ARM: the pinned LATE sha AND the M111 runner
    manifest line (else None)."""
    p = lineage_of(c)
    if who_of_arm(c) == REF:
        rel, sha, man_p = f'm106_bomb_of_{p}/cp2_model_phase89.pt', m112.B89_SHA[p], m112.M106_RESULTS
    else:
        rel, sha, man_p = f'm111_late_of_{p}/cp2_model_phase107.pt', LATE_SHA[p], M111_RESULTS
    man = {r: h for h, _, r in (l.partition('  ') for l in
                                (man_p / f'cp1-{p}' / 'SHA256SUMS').read_text().splitlines())}
    return sha if man.get(rel) == sha else None


def _m112_who(c):
    """M112's view: both M115 arms are learned-Bomb arms (learned layer installed, learned record required)."""
    who_of_arm(c)
    return m112.B89


def bind():
    """Rebind M112's module constants / names for M115 (M112's code is unchanged; children re-enter through this
    file)."""
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK,
                     OUT_DIR=OUT_DIR, STAGES=STAGES, GROUPS=GROUPS, DEV_SEEDS=DEV_SEEDS,
                     PIPELINE_SEEDS=PIPELINE_SEEDS, SCAN_BLOCK=SCAN_BLOCK, LANE_B=LANE_B, USED=USED,
                     IDENTITIES=IDENTITIES, JOBS=JOBS, ME=list(ME), STEP0_LIMIT=STEP0_LIMIT,
                     CP1_JOB_WORST=CP1_JOB_WORST, CP1_JOB_STOP=CP1_JOB_STOP, CP2_JOB_WORST=CP2_JOB_WORST,
                     REPLAY_RESERVE=REPLAY_RESERVE, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP,
                     CP2_PROJECTION_MARGIN=CP2_PROJECTION_MARGIN, WHO=WHO, ALL_CANDS=ALL_CANDS, cand=cand,
                     who_of=_m112_who, lineage_of=lineage_of, model_path=model_path,
                     committed_model_sha=committed_model_sha).items():
        setattr(m112, k, v)
    m112.seed_scan = seed_scan
    return m112


# ------------------------------------------------------------------ pure rules (tested)
def ratios_of(v):
    """v = {group: {'b89': [values], 'late': [values]}} -> per-stage ratios ARM/REF of pooled means, score = mean of the
    S5E and S6E ratios."""
    r = {g: m112.mean(v[g][ARM]) / m112.mean(v[g][REF]) for g in GROUPS}
    return r, (r['s5e'] + r['s6e']) / 2


def cp1_rule(v):
    """PASS iff score >= 1.08 AND S3N ratio >= 0.95; unambiguous iff score >= 1.15 AND S3N >= 1.00 AND S5E, S6E ratios
    both >= 1.00; FALSIFIED iff score < 1.00; any other non-pass is INDETERMINATE (stop); a non-unambiguous pass
    stops."""
    r, s = ratios_of(v)
    ok = s >= CP1_SCORE and r['s3n'] >= CP1_S3N_MIN
    un = bool(ok and s >= UN_SCORE and r['s3n'] >= UN_S3N_MIN and all(r[g] >= UN_LATE_MIN for g in LATE_GROUPS))
    verdict = ('PASS_UNAMBIGUOUS' if un else 'PASS_STOP') if ok else ('FALSIFIED' if s < FALSIFY_SCORE
                                                                       else 'INDETERMINATE')
    return {'stage_ratios': r, 'score': s, 'pass': bool(ok), 'unambiguous_pass': un, 'verdict': verdict,
            'means': {g: {w: m112.mean(v[g][w]) for w in WHO} for g in GROUPS},
            'thresholds': {'score': CP1_SCORE, 's3n_min': CP1_S3N_MIN, 'unambiguous_score': UN_SCORE,
                           'unambiguous_s3n_min': UN_S3N_MIN, 'unambiguous_late_min': UN_LATE_MIN,
                           'falsify_score': FALSIFY_SCORE}}


def final_rule(v, clears, all_clears_genuine, replay_ok):
    """CP2 (dev): SUPPORTED iff score >= 1.10 AND S3N >= 0.95 AND ARM S5 genuine clears >= REF's AND every reported
    clear genuine AND the lowest-seed ARM dev clear per cleared stage replays digest-equal (replay_ok = {group: bool}
    for the stages where ARM has >= 1 genuine clear); FALSIFIED iff score < 1.00; else INDETERMINATE."""
    r, s = ratios_of(v)
    cleared = [g for g in GROUPS if clears[g][ARM] > 0]
    cond = {'score': s >= CP2_SCORE, 's3n_min': r['s3n'] >= CP2_S3N_MIN,
            's5_clears': clears['s5e'][ARM] >= clears['s5e'][REF], 'all_clears_genuine': bool(all_clears_genuine),
            'replays_digest_equal': all(bool(replay_ok.get(g)) for g in cleared)}
    verdict = 'SUPPORTED' if all(cond.values()) else 'FALSIFIED' if s < FALSIFY_SCORE else 'INDETERMINATE'
    return {'stage_ratios': r, 'score': s, 'conditions': cond, 'verdict': verdict, 'clears': clears,
            'arm_cleared_stages': cleared, 'means': {g: {w: m112.mean(v[g][w]) for w in WHO} for g in GROUPS}}


def s6_capability(arm_s6_clears, replay_ok_s6):
    """First-capability rule (report): Stage 6 Easy iff ARM >= 3/48 genuine dev clears AND the lowest-seed clear
    replayed digest-equal."""
    return bool(arm_s6_clears >= CAPABILITY_MIN and replay_ok_s6)


def cp2_launch(used_so_far, cp1_per_job):
    """M112's rule with M115's constants (bound): -> (ok, per-job stop, projections)."""
    return m112.cp2_launch(used_so_far, cp1_per_job)


# ------------------------------------------------------------------ seed scan (M112's rule; own dirs skipped)
def seed_scan(block=SCAN_BLOCK):
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m115_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m115-')
    evs = [e for e in m112._events() if not str(e.get('intervention', '')).startswith(TASK_ID)]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    lo, hi = block
    pat = r'(?<![\d.])\d{6}(?![\d.])'
    raw_txt, resv = [], []
    for e in evs:
        body = {k: v for k, v in e.items() if k != 'next_action'}
        raw_txt += [(e['event_id'], int(x)) for x in re.findall(pat, json.dumps(body)) if lo <= int(x) <= hi]
        resv += [(e['event_id'], int(x)) for x in re.findall(pat, str(e.get('next_action', ''))) if lo <= int(x) <= hi]
    txt = [h for h in raw_txt if tuple(h) not in NON_SEED_LEDGER_HITS]
    classified = [[i, v, NON_SEED_LEDGER_HITS[(i, v)]] for i, v in raw_txt if (i, v) in NON_SEED_LEDGER_HITS]
    hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
    lh = [[i, v] for i, v in led if lo <= v <= hi]
    uo = [u for u in USED if u[0] <= hi and lo <= u[1]]
    return {'block': [lo, hi], 'n_block_value_hits': len(hits), 'block_value_hits': hits[:10],
            'ledger_seed_key_hits': lh, 'ledger_text_hits': txt[:10], 'reservation_mentions_next_action': resv,
            'ledger_text_hits_classified_non_seed': classified,
            'used_overlaps': uo, 'files_scanned': files + rf, 'seed_integers_scanned': len(vals) + len(rv),
            'in_lane_b': LANE_B[0] <= lo and hi <= LANE_B[1],
            'free': not hits and not lh and not txt and not uo and LANE_B[0] <= lo and hi <= LANE_B[1]}


bind()   # every process (runner, children) rebinds M112 before use


# ------------------------------------------------------------------ children
def cmd_episode(argv):
    """m112.cmd_episode with the learned layer installed for both M115 arms (M112's calls, same order)."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M115: no forced Bomb steps')
    g = m112.group_of(a.stage, a.difficulty)
    m112.apply(g, 'cp2' if a.dev else 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M115 episode: seed / model / gate refused')
    m104.install_stage_obs(a.stage)
    who_of_arm(a.cand)
    m112.install_learned(a.out_prefix)
    return m98.cmd_episode(argv)


# ------------------------------------------------------------------ Amendment A: REF reuse (pure parts tested)
def run_specs(cp, p):
    """M112's seed-major queue; CP2 (Amendment A): ARM only (REF comes from the M112 CP2 files)."""
    s = m112.specs(cp, p)
    return s if cp == 'cp1' else [x for x in s if who_of_arm(x[1]) == ARM]


@contextlib.contextmanager
def rebound(**kw):
    """Temporarily rebind M112 module names (restored on exit, also on error)."""
    old = {k: getattr(m112, k) for k in kw}
    for k, v in kw.items():
        setattr(m112, k, v)
    try:
        yield m112
    finally:
        for k, v in old.items():
            setattr(m112, k, v)


def check_manifest(d):
    """Every SHA256SUMS line of a committed runner output dir -> list of mismatches (empty = ok)."""
    bad = []
    for line in (pathlib.Path(d) / 'SHA256SUMS').read_text().splitlines():
        hsh, _, rel = line.partition('  ')
        if not (pathlib.Path(d) / rel).is_file() or _sha256(pathlib.Path(d) / rel) != hsh:
            bad.append(rel)
    return bad


def ref_dev_dir(p):
    return M112_CP2 / f'cp2-{p}'


def ref_dev_prefix(g, p, seed):
    return ref_dev_dir(p) / 'cp2' / g / cand(p, REF) / BOMB / str(seed)


def identity_compare(pre, ref):
    """Field-wise equality of one REF episode played here vs the committed M112 CP2 episode (task id excluded)."""
    mine, theirs = (json.loads(pathlib.Path(f'{x}.json').read_text()) for x in (pre, ref))
    eq = {k: mine[k] == theirs[k] for k in ('report', 'decisions', 'value20', 'cap', 'cand', 'seed', 'stage',
                                            'model_sha256', 'difficulty', 'difficulty_values', 'guard_rows')}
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
    """REF dev episodes = the committed M112 CP2 B89 episodes, per lineage: runner manifest checked, then M112's own
    load (all integrity checks) with task 'M112' and only that lineage's REF candidate. -> {group: [eps]} or None."""
    res = {g: [] for g in GROUPS}
    for p in PARENTS:
        bad = check_manifest(ref_dev_dir(p))
        if bad:
            raise RuntimeError(f'M112 CP2 manifest mismatch in cp2-{p}: {bad[:3]}')
        with rebound(TASK_ID=M112_TASK, ALL_CANDS=[cand(p, REF)]):
            eps = m112.load(ref_dev_dir(p), 'cp2')
        if eps is None:
            return None
        for g in GROUPS:
            res[g] += eps[g]
    return res


# ------------------------------------------------------------------ runner (M112's loop and queue)
def cmd_runner(a, cp):
    m93 = m112.apply(GROUPS[0], cp)
    if m112.prereg_id() is None:
        sys.exit('M115 needs its preregistration in the ledger')
    if cp == 'cp2' and m112.cp2_gate(m112._events()) is None:
        sys.exit('M115 CP2 needs an unambiguous CP1 pass measurement event')
    p = int(a.parent)
    if p not in PARENTS:
        sys.exit('unknown lineage')
    line = CP1_JOB_STOP if cp == 'cp1' else CP2_ARM_JOB_WORST
    if int(a.hard_stop) > line:
        sys.exit('per-job hard stop above the line')
    if cp == 'cp2' and not identity_passed():
        sys.exit('M115 CP2 (Amendment A) needs a passing REF identity gate (cp2_identity/identity.json)')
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
    if cp == 'cp1':
        eps = m112.load(out_dir, cp)      # integrity checks incl. a learned record for every episode (both arms)
    else:                                 # Amendment A: ARM from this task's dev runs, REF from the M112 CP2 files
        with rebound(ALL_CANDS=[cand(p, ARM) for p in PARENTS]):
            arm = m112.load(out_dir, cp)
        ref = load_ref_dev() if arm is not None else None
        eps = None if ref is None else {g: ref[g] + arm[g] for g in GROUPS}
    if eps is None:
        return None
    for g in eps:
        for x in eps[g]:
            x['who'] = who_of_arm(x['cand'])
    return eps


def compute(out_dir, cp):
    eps = load(out_dir, cp)
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    rep, v, c, all_gen = {}, {}, {}, True
    for g in GROUPS:
        m112.apply(g, cp)
        rep[g] = {w: m112.arm_report([x for x in eps[g] if x['who'] == w], g) for w in WHO}
        v[g] = {w: [x['ep']['value20'] for x in eps[g] if x['who'] == w] for w in WHO}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in WHO}
        all_gen = all_gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in WHO)
    out = {'report': rep, 'all_reported_clears_genuine': all_gen, 'genuine_clears': c}
    if cp == 'cp1':
        out['rule'] = cp1_rule(v)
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
        out['rule'] = final_rule(v, c, all_gen, rok)
        out['s6_first_capability'] = s6_capability(c['s6e'][ARM], rok['s6e'])
    out['verdict'] = out['rule']['verdict']
    b = pathlib.Path(out_dir) / cp / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def cmd_collect(a):
    """Copy committed runner outputs (manifests checked) into OUT_DIR/<cp>; for CP2 replay the lowest-seed genuine ARM
    dev clear per cleared stage (fresh process, open loop); write <cp>.json."""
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
                                              's6_first_capability')}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ Amendment A identity gate
def cmd_identity(a):
    """REF (B89, lineage 48600) on dev seed 42152, one episode per stage, through this file's episode child (gate
    open only after the Amendment A event); compare with the committed M112 CP2 files."""
    if m112.cp2_gate(m112._events()) is None:
        sys.exit('identity gate needs the M115 Amendment A event (CP2 gate closed)')
    bad = check_manifest(ref_dev_dir(ID_LINEAGE))
    if bad:
        sys.exit(f'M112 CP2 manifest mismatch: {bad[:3]}')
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
    res = {'lineage': ID_LINEAGE, 'seed': ID_SEED, 'cand': c, 'm112_cp2_manifest_ok': True,
           'm112_cp2_runner_cpu': json.loads((ref_dev_dir(ID_LINEAGE) / 'runner_job.json').read_text())['cpu'],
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


# ------------------------------------------------------------------ step 0
def cmd_step0(a):
    """Disclosed checks before the preregistration: pins, model gates (both arms), seed scan; REF (B89) identity with
    one committed M112 CP1 B89 episode per stage (report, trace, shield, Bomb record, M97 observer, learned record);
    ARM (LATE-107, lineage 48600) on one pipeline seed per stage: stage and difficulty reported at reset and every step,
    learned skill == evaluate's masked argmax at every decision, Bombs natively confirmed by source (extra S3N pipeline
    seeds only if no learned AND rule Bomb was confirmed); open-loop replay of every ARM pipeline episode."""
    m93 = m112.apply(GROUPS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'step0'
    out.mkdir(parents=True, exist_ok=True)
    res = {'m112_sha256': _sha256(HERE / 'm112_b89_combo.py'), 'seed_scan': seed_scan(),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'models': {c: {'path': str(model_path(c).relative_to(HERE)), 'sha256': m112.sha256(model_path(c)),
                          'committed': committed_model_sha(c)} for c in ALL_CANDS}}
    res['models_ok'] = all(v['sha256'] == v['committed'] for v in res['models'].values())
    if not (res['models_ok'] and res['seed_scan']['free']):
        (out / 'step0.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
        sys.exit('step 0: model gates or seed scan failed')
    bud = m93.Budget(out / 'budget.json', STEP0_LIMIT)
    lib = ['--library', a.library, '--resource-path', a.resource_path]

    def run(key, cmd, prefix, worst):
        if not bud.reserve(key, worst):
            raise RuntimeError(f'step 0 budget at {key}')
        pathlib.Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        rc, wall = m93._run(cmd, f'{prefix}.log')
        used = worst
        if rc == 0 and pathlib.Path(f'{prefix}.json').exists():
            j = json.loads(pathlib.Path(f'{prefix}.json').read_text())
            used = int(j.get('decisions', j.get('steps', worst)))
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')

    def pipe_pre(g, seed):
        return out / 'pipeline' / g / cand(48600, ARM) / BOMB / str(seed)

    def pipe_job(g, seed):
        st, d, cap, _ = STAGES[g]
        pre = pipe_pre(g, seed)
        if pathlib.Path(f'{pre}.json').exists():
            return []
        m93_ = m112.apply(g, 'cp1')
        return [lambda k=f'pipeline_{g}_{seed}', cm=m93_.episode_cmd(a, cand(48600, ARM), st, d, seed, BOMB, pre,
                                                                     check=True), p=pre: run(k, cm, p, EP_WORST[cap])]

    jobs = []
    for g, (c, st, d, seed, _) in IDENTITIES.items():
        pre = out / 'identity' / g / c / BOMB / str(seed)
        if not pathlib.Path(f'{pre}.json').exists():
            m93_ = m112.apply(g, 'cp1')
            jobs.append(lambda k=f'identity_{g}', cm=m93_.episode_cmd(a, c, st, d, seed, BOMB, pre, identity=True),
                        p=pre, w=EP_WORST[STAGES[g][2]]: run(k, cm, p, w))
    for g in GROUPS:
        jobs += pipe_job(g, PIPE[g])
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'step 0 episodes failed: {errs}')

    def pipe_rec(g, seed):
        st, d, _, _ = STAGES[g]
        m112.apply(g, 'cp1')
        pre = pipe_pre(g, seed)
        e = json.loads(pathlib.Path(f'{pre}.json').read_text())
        bomb = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
        lp = pathlib.Path(f'{pre}.learned.json')
        learned = json.loads(lp.read_text()) if lp.exists() else None
        x = {'prefix': pre, 'ep': e, 'obs': json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text())}
        stg = m104._stage_rec(pre)
        return {'group': g, 'seed': seed, 'frames': e['report']['frames'], 'cleared': bool(e['report'].get('cleared')),
                'deaths': e['report']['deaths'], 'bombs_used': e['report'].get('bombs_used'),
                'difficulty_values': e['difficulty_values'], 'stage': stg, 'stage_ok': m104.stage_ok(stg, x['obs'], st),
                'cap': e['cap'], 'bombs_by_source': m112.bomb_sources(bomb, learned),
                'rule_requests': len(bomb['requests']),
                'learned': None if learned is None else {
                    k: learned[k] for k in ('decisions', 'trace_checked', 'mask_version', 'learned_bomb_decisions',
                                            'learned_special_decisions', 'learned_only_injected', 'both')},
                'learned_ok': learned is not None and learned['trace_checked'] == learned['decisions']
                == e['decisions'],
                'genuine': m112.genuine(x, g) if e['report'].get('cleared') else None}

    def confirmed(recs):
        lrn = sum(r['bombs_by_source']['learned']['confirmed'] + r['bombs_by_source']['both']['confirmed']
                  for r in recs)
        rul = sum(r['bombs_by_source']['rule']['confirmed'] + r['bombs_by_source']['both']['confirmed'] for r in recs)
        return lrn, rul

    pipes = [('s5e', PIPE['s5e']), ('s6e', PIPE['s6e']), ('s3n', PIPE['s3n'])]
    for extra in PIPE_EXTRA_S3N:
        lrn, rul = confirmed([pipe_rec(g, s) for g, s in pipes])
        if lrn and rul:
            break
        errs = m93.pool_run(pipe_job('s3n', extra), 1)
        if errs:
            sys.exit(f'step 0 extra pipeline failed: {errs}')
        pipes.append(('s3n', extra))
    rjobs = []
    for g, s in pipes:
        rp = out / 'replay' / g / str(s) / 'replay'
        if not pathlib.Path(f'{rp}.json').exists():
            rjobs.append(lambda k=f'replay_{g}_{s}', cm=ME + ['replay', *lib, '--episode-prefix', str(pipe_pre(g, s)),
                                                               '--out-prefix', str(rp)], p=rp,
                         w=EP_WORST[STAGES[g][2]]: run(k, cm, p, w))
    errs = m93.pool_run(rjobs, a.nproc)
    if errs:
        sys.exit(f'step 0 replays failed: {errs}')
    res['identity'] = {}
    for g, (c, st, d, seed, ref) in IDENTITIES.items():
        pre = out / 'identity' / g / c / BOMB / str(seed)
        mine, theirs = (json.loads(pathlib.Path(f'{x}.json').read_text()) for x in (pre, ref))
        eq = {'report': mine['report'] == theirs['report'], 'decisions': mine['decisions'] == theirs['decisions'],
              'value20': mine['value20'] == theirs['value20'], 'cap': mine['cap'] == theirs['cap'],
              'trace': m98.read_gz(f'{pre}.trace.jsonl.gz') == m98.read_gz(f'{ref}.trace.jsonl.gz'),
              'shield': m98.read_gz(f'{pre}.shield.jsonl.gz') == m98.read_gz(f'{ref}.shield.jsonl.gz')}
        for suf in ('bomb', 'm97obs', 'learned'):
            eq[f'{suf}_record'] = json.loads(pathlib.Path(f'{pre}.{suf}.json').read_text()) == json.loads(
                pathlib.Path(f'{ref}.{suf}.json').read_text())
        res['identity'][g] = {'ref': str(pathlib.Path(ref).relative_to(HERE)), 'equal': eq, 'pass': all(eq.values()),
                              'frames': mine['report']['frames'], 'bombs': mine['report'].get('bombs_used'),
                              'cleared': bool(mine['report'].get('cleared')), 'digest': mine['report'].get('digest')}
    res['pipeline'] = {f'{g}/{s}': pipe_rec(g, s) for g, s in pipes}
    res['replay'] = {}
    for g, s in pipes:
        r = json.loads((out / 'replay' / g / str(s) / 'replay.json').read_text())
        res['replay'][f'{g}/{s}'] = {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths', 'won',
                                                            'bombs_used', 'bomb_steps')}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    pl = res['pipeline']
    res['learned_bombs_confirmed'], res['rule_bombs_confirmed'] = confirmed(pl.values())
    res['pass'] = bool(res['models_ok'] and res['seed_scan']['free']
                       and all(v['pass'] for v in res['identity'].values())
                       and all(v['stage_ok'] and v['learned_ok'] and v['difficulty_values'] == [STAGES[v['group']][1]]
                               for v in pl.values())
                       and all(v['pass'] and v['digest_equal'] for v in res['replay'].values()))
    res['bombs_confirmed_both_sources'] = bool(res['learned_bombs_confirmed'] and res['rule_bombs_confirmed'])
    (out / 'step0.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'learned_bombs_confirmed', 'rule_bombs_confirmed')}))
    print(json.dumps({'identity': {g: v['equal'] for g, v in res['identity'].items()},
                      'pipeline': pl, 'replay': res['replay']}, default=str, indent=1))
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
    for name, stop in (('m115-cp1', CP1_JOB_STOP), ('m115-cp2', CP2_ARM_JOB_WORST)):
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
    s = sub.add_parser('cp2-identity')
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
    if a.mode in ('m115-cp1', 'm115-cp2'):
        return cmd_runner(a, a.mode.split('-')[1])
    if a.mode == 'step0':
        return cmd_step0(a)
    if a.mode == 'cp2-identity':
        return cmd_identity(a)
    if a.mode == 'collect':
        return cmd_collect(a)
    if a.mode == 'cp2-launch':
        st0 = json.loads((pathlib.Path(a.out_dir) / 'step0' / 'budget.json').read_text())['charged']
        cp1 = json.loads((pathlib.Path(a.out_dir) / 'cp1' / 'budget.json').read_text())['charged']
        per = {p: sum(v for k, v in cp1.items() if f'_of_{p}_' in k) for p in PARENTS}
        used = sum(st0.values()) + sum(cp1.values())
        ok, stop, proj = cp2_launch(used, per)
        print(json.dumps({'ok': ok, 'per_job_stop': stop, 'used_so_far': used, 'cp1_per_job': per,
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
