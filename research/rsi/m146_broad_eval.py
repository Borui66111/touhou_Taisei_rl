#!/usr/bin/env python3
"""M146 (LONG, lane B): new kinds of training phases for the weak rows -- EVALUATION driver (training: m146_broad_exposure.py).

Brief claude/taisei-rsi-worker-brief-20261216-b.md, lane B 1 (supervisor Cycle 105).
THIN WRAPPER over the pinned M144 driver (m144_frontier_map.py 8c1314b1..., which pins m139_hard_eval and fresh_eval_common).
Both arms are played by M144's ARM child (M139's child: M112 harness + M104 stage observer + M112 learned-request layer +
m121.install_comb); ONLY the model differs:
  * REF = LATEH-125 (M139's committed sha AND T-20261128-456).
  * ARM = BROAD-143 = LATEH-125 + indices 126..143 with the M146 schedule (m146_broad_exposure.py; state == runner manifest).
ROWS (Bombs allowed, deterministic, wall mask on; caps 20k, S5N 30k): targets S2L, S3L, S4L, S2H, S5N; S3H = guard (CP1 only).
  CP1 (ARM only; REF = the committed M144 ARM episodes on the same seeds, on purpose, paired): S2L 180000-180031, S3L
    180200-180231, S4L 180100-180131, S2H 181000-181031, S3H 169200-169231 (96 episodes each), S5N 181100-181115 (48).
  CP2 (new seeds, both arms): S2L 184000-184023, S3L 184100-184123, S4L 184200-184223, S2H 184300-184323, S5N 184400-184423.
  Pipelines 183990 / 183991 (step 0). No dev seed, no sealed seed.
MEASURES. Value = cap if cleared else alive frames. D = ARM - REF genuine clears over the five target rows. R = mean over the five
  rows of (ARM mean value / REF mean value).
CRITERIA (brief, verbatim in substance).
  CP1 (432 pairs + guard 96): PASS -> self-continue iff D >= +18 AND R >= 1.04 AND S3H guard clears >= 36/96 (REF 44) with value
    ratio >= 0.92 AND every reported clear genuine. FALSIFIED (final) iff D <= 0 OR R < 1.00. Anything else, or any integrity
    failure -> END, wake.
  CP2 (360 pairs) = final: SUPPORTED iff D >= +16 AND R >= 1.03 AND every clear genuine AND the lowest-seed ARM clear of each row
    with a clear replays digest-equal. FALSIFIED iff D <= 0 or R < 1.00. Else INDETERMINATE.
  Row claims (separate): BROAD-143 holds a row iff its row D >= +10 of 96 at CP1 (S5N >= +5 of 48) AND > 0 at CP2 AND, on S2L / S4L /
    S2H, its CP1 clears also exceed B89-COMBO's committed 8 / 18 / 36 by >= 10.
STEP 0 (eval part): pins; REF gates; seed scan of 183000-184999; the CP1 seeds' committed hits belong only to the tasks named in
  SEED_OWNERS; REF recount from the committed M144 files (S2L 7, S3L 17, S4L 20, S2H 40, S3H 44 of 96, S5N 7 of 48); REF identity =
  committed M144 CP2 S2L 48600 / 180000; REF pipelines (48600) S2L 183990 and S5N 183991 + open-loop replays.
BUDGET: <= 18M decisions, hard 20M (step 0 + training + CP1 + CP2 + replays). A shard's stop = its own worst case (CP2: or the budget
  share if lower); jobs <= 330 min. An episode cut by a stop makes the checkpoint INCOMPLETE, never silently shorter.
Modes: episode / replay (children), step0, m146-cp1 / m146-cp2 (runner entries, --shard i), shard-stops, collect, recompute,
  seed-scan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
M144_SHA256 = '8c1314b13c1843e844b6043caa179fd47c35cd3f531d29095feaae68497c515f'


def check_pins():
    if hashlib.sha256((HERE / 'm144_frontier_map.py').read_bytes()).hexdigest() != M144_SHA256:
        raise SystemExit('M146: the pinned m144_frontier_map.py differs')


check_pins()
import m146_broad_exposure as tr  # noqa: E402  (training driver: model gate, train integrity; pins m143)
import m144_frontier_map as m144  # noqa: E402  (pinned; pins m139_hard_eval and fresh_eval_common itself)

fec, e9, m143 = m144.fec, m144.e9, tr.m143
m112, m115, m136, m104 = m144.m112, m144.m115, m144.m136, m144.m104
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M146', tr.PREREG_MARK, 'M146 CP1', 'M146 Amendment A'
OUT_DIR, RESULTS, PARENTS, BOMB = tr.OUT_DIR, m144.RESULTS, list(m144.PARENTS), m144.BOMB
REF, ARM, WHO = m144.REF, m144.ARM, m144.WHO
TARGETS, GUARD = ('s2l', 's3l', 's4l', 's2h', 's5n'), 's3h'
ROWS = GROUPS = TARGETS + (GUARD,)
STAGES = {g: m144.STAGES[g] for g in ROWS}                          # CP1 seeds
CP2_LO = {'s2l': 184000, 's3l': 184100, 's4l': 184200, 's2h': 184300, 's5n': 184400}
SEEDS2 = {g: list(range(lo, lo + 24)) for g, lo in CP2_LO.items()}
PIPE = {'s2l': 183990, 's5n': 183991}
SCAN_BLOCK = LANE_B = (183000, 184999)
USED = [(104000, 109999), (120000, 182999), (42152, 42167), (43000, 43099)]
ARM_PREFIX, REF_PREFIX = 'm146_broad143stack_of_', m144.ARM_PREFIX
REF_DIR = m144.OUT_DIR                                              # M144's committed evidence (manifest checked)
REF_CLEARS = {'s2l': 7, 's3l': 17, 's4l': 20, 's2h': 40, 's5n': 7, 's3h': 44}
B89_CLEARS = {'s2l': 8, 's4l': 18, 's2h': 36}
# the CP1 seeds are replayed on purpose: first player, M144, and the tasks of this week that replay them by design
SEED_OWNERS = {'s2l': {'M142', 'M144', 'M147'}, 's3l': {'M142', 'M144', 'M145'}, 's4l': {'M142', 'M144', 'M147'},
               's2h': {'M144', 'M147'}, 's5n': {'M144'}, 's3h': {'M141', 'M144', 'M145'}}
P0 = 48600
CHECKS_LIMIT = 250_000
SHARDS = {'cp1': 12, 'cp2': 18}
BUDGET, TOTAL_HARD_STOP = 18_000_000, 20_000_000
JOBS = {'cp1': 'm146-cp1-20261216', 'cp2': 'm146-cp2-20261216'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-16-b)
CP1_D, CP1_R, GUARD_CLEARS, GUARD_R = 18, Fraction(104, 100), 36, Fraction(92, 100)
CP2_D, CP2_R, FALS_R = 16, Fraction(103, 100), Fraction(1)
ROW_D, ROW_D_S5N, ROW_B89 = 10, 5, 10


def cand(p, who):
    return {REF: f'{REF_PREFIX}{p}', ARM: f'{ARM_PREFIX}{p}'}[who]


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]
IDENTITIES = {'ref_s2l': (cand(P0, REF), *STAGES['s2l'][:2], 180000,
                          REF_DIR / 'cp2' / 's2l' / cand(P0, REF) / BOMB / '180000')}
lineage_of = e9.lineage_of


def who_of_arm(c):
    for w, pre in ((ARM, ARM_PREFIX), (REF, REF_PREFIX)):
        if str(c).startswith(pre):
            return w
    raise ValueError(f'not an M146 candidate: {c}')


def model_path(c):
    return m143.model_file(lineage_of(c), tr.BROAD) if who_of_arm(c) == ARM else m144.model_path(c)


def committed_model_sha(c):
    return m143.committed_sha(lineage_of(c), tr.BROAD) if who_of_arm(c) == ARM else m144.committed_model_sha(c)


def epw(g):
    return e9.EPW[STAGES[g][2]]


# ------------------------------------------------------------------ pure rules (tested)
def measures(v, c):
    """{row: {who: [values]}}, {row: {who: genuine clears}} -> D, R and the row ratios over the five target rows."""
    return m144.measures(v, c, TARGETS)


def cp1_rule(v, c, all_genuine, integrity=True):
    m = measures(v, c)
    guard = {'arm_clears': int(c[GUARD][ARM]), 'ref_clears': int(c[GUARD][REF]), 'ratio': e9.ratio(v[GUARD][ARM], v[GUARD][REF])}
    guard['ok'] = guard['arm_clears'] >= GUARD_CLEARS and guard['ratio'] >= GUARD_R
    ok = bool(all_genuine and integrity)
    if not integrity:
        o = 'INTEGRITY_STOP'
    elif m['D'] <= 0 or m['R'] < FALS_R:
        o = 'FALSIFIED'
    elif m['D'] >= CP1_D and m['R'] >= CP1_R and guard['ok']:
        o = 'PASS' if ok else 'INTEGRITY_STOP'
    else:
        o = 'BORDERLINE'
    return {**m, 'guard': guard, 'verdict': o, 'self_continue': o == 'PASS', 'all_reported_clears_genuine': bool(all_genuine),
            'integrity_ok': bool(integrity), 'thresholds': {'D': CP1_D, 'R': CP1_R, 'guard_clears': GUARD_CLEARS,
                                                            'guard_ratio': GUARD_R, 'falsified': 'D <= 0 or R < 1'}}


def cp2_rule(v, c, all_genuine, replays_ok):
    m = measures(v, c)
    cond = {'D': m['D'] >= CP2_D, 'R': m['R'] >= CP2_R, 'all_clears_genuine': bool(all_genuine),
            'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= 0 or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'conditions': cond, 'verdict': o, 'thresholds': {'D': CP2_D, 'R': CP2_R, 'falsified': 'D <= 0 or R < 1'}}


def row_claims(c1, c2):
    """c1 / c2 = {row: {who: genuine clears}} at CP1 / CP2."""
    out = {}
    for g in TARGETS:
        d1, d2 = (int(c[g][ARM]) - int(c[g][REF]) for c in (c1, c2))
        cond = {'cp1_D': d1 >= (ROW_D_S5N if g == 's5n' else ROW_D), 'cp2_D_positive': d2 > 0,
                'cp1_beats_b89': g not in B89_CLEARS or int(c1[g][ARM]) >= B89_CLEARS[g] + ROW_B89}
        out[g] = {'cp1_D': d1, 'cp2_D': d2, 'conditions': cond, 'claim': 'BROAD_HOLDS' if all(cond.values()) else 'NO_CHANGE'}
    return out


# ------------------------------------------------------------------ queue and budget (tested)
def run_specs(cp):
    """Seed-major [(group, cand, stage, diff, seed, dev, worst)], the episode order rotated by the seed index so that every shard
    (every n-th spec) gets a mix of rows, lineages and arms."""
    if cp == 'cp1':
        seeds, per = {g: STAGES[g][3] for g in ROWS}, [(g, ARM, p) for p in PARENTS for g in ROWS]
    elif cp == 'cp2':
        seeds, per = SEEDS2, [(g, w, p) for p in PARENTS for w in WHO for g in TARGETS]
    else:
        raise SystemExit('M146: cp1 / cp2 only')
    out = []
    for i in range(max(len(x) for x in seeds.values())):
        for k in range(len(per)):
            g, w, p = per[(i + k) % len(per)]
            if i < len(seeds[g]):
                out.append((g, cand(p, w), STAGES[g][0], STAGES[g][1], seeds[g][i], False, epw(g)))
    return sorted(out, key=lambda s: -s[-1])                       # long episodes first: spread evenly, no late stragglers


def shard_worst(cp, i):
    return sum(s[-1] for s in fec.shard_of(run_specs(cp), i, SHARDS[cp]))


def shard_stops(cp, used, mean_by_cap=None):
    """stop = min(own worst, equal share of what is left of the hard budget after the replay reserve). mean_by_cap {cap: mean
    decisions at CP1}: each shard's projection x 1.05 must fit its stop."""
    n, reserve = SHARDS[cp], sum(epw(g) for g in TARGETS)
    share = (TOTAL_HARD_STOP - int(used) - reserve) // n
    stops, proj = {}, {}
    for i in range(n):
        stops[i] = min(shard_worst(cp, i), share)
        if mean_by_cap is not None:
            proj[i] = float(sum(Fraction(mean_by_cap[STAGES[s[0]][2]]) * Fraction(105, 100)
                                for s in fec.shard_of(run_specs(cp), i, n)))
    total = int(used) + sum(stops.values()) + reserve
    return {'ok': bool(share > 0 and total <= TOTAL_HARD_STOP and all(proj[i] <= stops[i] for i in proj)), 'stops': stops,
            'projected': proj, 'used': int(used), 'replay_reserve': reserve, 'total_if_all_stop': total}


# ------------------------------------------------------------------ gates (tested)
def cp2_open(events):
    """The first M146 CP1 measurement event: 'succeeded' with metrics.cp1_unambiguous true (the preregistered self-continue), or a
    later experiment_plan 'M146 Amendment A...' citing it (supervisor)."""
    for i, e in enumerate(events):
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) \
                and m.get('task') == TASK_ID and m.get('checkpoint') == 'CP1':
            return (e.get('status') == 'succeeded' and m.get('cp1_unambiguous') is True) or any(
                x.get('kind') == 'experiment_plan' and str(x.get('intervention', '')).startswith(AMEND_A_MARK)
                and e9._cites(x, e['event_id']) for x in events[i + 1:])
    return False


def seed_allowed(a, events=None):
    seed, g = int(a.seed), e9.group_of_sd(a.stage, a.difficulty)
    if seed in m144.SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or g not in ROWS:
        return False
    w = who_of_arm(a.cand)
    if a.identity:
        return any((a.cand, int(a.stage), int(a.difficulty), seed) == v[:4] for v in IDENTITIES.values()) and not a.check
    if a.check:
        return seed == PIPE.get(g) and w == REF and lineage_of(a.cand) == P0
    evs = m112._events() if events is None else events
    if m112.prereg_id(evs) is None:
        return False
    if seed in STAGES[g][3]:
        return w == ARM
    return seed in SEEDS2.get(g, []) and cp2_open(evs)


def seed_scan():
    return fec.seed_scan(SCAN_BLOCK, LANE_B, USED, TASK_ID, m112._events())


def ref_seed_owners():
    """Every evidence / fan-out file that holds a CP1 seed under a seed-named key must belong, by name, to SEED_OWNERS[row]."""
    import m72_s1_pickup_ppo as m72
    vals = [('evidence/' + f, v) for f, v in m72.evidence_seed_values(skip_prefix='m146_')[0]]
    vals += [('results/' + f, v) for f, v in m72.evidence_seed_values(root=RESULTS, skip_prefix='m146-')[0]]
    out = {}
    for g in ROWS:
        sd, by = set(STAGES[g][3]), {}
        for f, v in vals:
            if v in sd:
                t = f.split('/')[1][:4].upper()
                by[t] = by.get(t, 0) + 1
        out[g] = {'excused_tasks': sorted(SEED_OWNERS[g]), 'hits_by_task': by, 'ok': 'M144' in by and set(by) <= SEED_OWNERS[g]}
    return out


# ------------------------------------------------------------------ binding
REBIND = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR,
              STAGES=STAGES, GROUPS=GROUPS, PIPE=PIPE, PIPELINE_SEEDS=sorted(PIPE.values()), SCAN_BLOCK=SCAN_BLOCK,
              LANE_A=LANE_B, USED=USED, IDENTITIES=IDENTITIES, CHECKS_LIMIT=CHECKS_LIMIT, CP1_JOB_WORST=0, CP1_JOB_STOP=0,
              CP2_JOB_LINE=0, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME, WHO=WHO,
              ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path,
              committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan)


def bind():
    """Point M139's eval driver (hence M112's module names) at M146, after M144's own import-time bind."""
    missing = [k for k in REBIND if not hasattr(e9, k)]
    if missing:
        raise SystemExit(f'M146: names not in m139_hard_eval: {missing}')
    for k, v in REBIND.items():
        setattr(e9, k, v)
    return e9.bind()


bind()


# ------------------------------------------------------------------ runner
def cmd_runner(a, cp):
    m93 = m112.apply(ROWS[0], 'cp1')
    evs = m112._events()
    if m112.prereg_id(evs) is None or not tr.checks_passed():
        sys.exit('M146 needs its preregistration and passing step-0 checks')
    if cp == 'cp2' and not cp2_open(evs):
        sys.exit('M146 CP2 needs an unambiguous M146 CP1 event (or Amendment A)')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    if int(a.hard_stop) > shard_worst(cp, a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, fec.shard_of(run_specs(cp), a.shard, SHARDS[cp]), cp, int(a.shard))


# ------------------------------------------------------------------ load (M144's loader and integrity checks)
def load_own(out_dir, cp, g, who, parents=PARENTS, seeds=None):
    seeds = seeds if seeds is not None else STAGES[g][3] if cp == 'cp1' else SEEDS2[g]
    eps = m144._load(out_dir, cp, g, TASK_ID, [cand(p, who) for p in parents], seeds)
    shas = {p: committed_model_sha(cand(p, who)) for p in parents}
    return None if eps is None else m144._tag(eps, who, m144.COMB, shas)


_REF_MANIFEST = {}


def ref_manifest_ok():
    """M144's evidence files == its committed SHA256SUMS (cp1/, cp2/)."""
    if 'ok' not in _REF_MANIFEST:
        rows = [x.partition('  ') for x in (REF_DIR / 'SHA256SUMS').read_text().splitlines()]
        rows = [(h, rel) for h, _, rel in rows if rel.startswith(('cp1/', 'cp2/'))]
        _REF_MANIFEST.update(files=len(rows), bad=[rel for h, rel in rows if fec.sha256(REF_DIR / rel) != h][:5])
        _REF_MANIFEST['ok'] = len(rows) > 5_000 and not _REF_MANIFEST['bad']
    return _REF_MANIFEST


def load_ref(g):
    """The committed M144 ARM (= LATEH-125) episodes of one row."""
    if not ref_manifest_ok()['ok']:
        raise RuntimeError(f'M144 evidence manifest: {_REF_MANIFEST}')
    return m144.load_own(REF_DIR, m144._ep_dir(REF_DIR, g), g, ARM)


# ------------------------------------------------------------------ report / compute
def outside_boss(eps):
    """Mechanism check (brief): life losses outside a boss fight ([step, boss active, phase] per loss, M104's record), episodes that
    never reach a boss, confirmed Bombs."""
    ls = [q for x in m104._boss(eps).values() for q in x]
    return {'life_losses': len(ls), 'life_losses_outside_boss': sum(1 for q in ls if not q[1]),
            'episodes_never_at_a_boss': sum(1 for x in eps if int(x['obs'].get('boss_max_phase_index', -1)) < 0),
            'confirmed_bombs': sum(len(x['bomb']['confirmed']) if isinstance(x['bomb']['confirmed'], list)
                                   else int(x['bomb']['confirmed']) for x in eps)}


def _replay(out_dir, g, low):
    f = pathlib.Path(out_dir) / f'replay_{ARM}_{g}' / 'replay.json'
    j = json.loads(f.read_text()) if f.exists() else None
    ok = bool(j and j.get('pass') and j.get('digest_equal') and low is not None
              and [int(j['seed']), lineage_of(j['cand'])] == low and who_of_arm(j['cand']) == ARM)
    return {'lowest_clear': low, 'replayed': j is not None, 'steps': None if j is None else j['steps'],
            'ok': ok if low is not None else True}


def compute(out_dir, cp):
    out_dir = pathlib.Path(out_dir)
    rows = ROWS if cp == 'cp1' else TARGETS
    rep, v, c, pr, boot, gen, stage_ok = {}, {}, {}, {}, {}, True, True
    for g in rows:
        arm = load_own(out_dir, cp, g, ARM)
        ref = load_ref(g) if cp == 'cp1' else load_own(out_dir, cp, g, REF)
        if arm is None or ref is None:
            return {'verdict': 'INCOMPLETE'}
        by = {REF: ref, ARM: arm}
        rep[g] = {w: dict(m144.report(x, g), outside_boss=outside_boss(x)) for w, x in by.items()}
        o = {w: m144.outcomes(x, g) for w, x in by.items()}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in by}
        v[g] = {w: [o[w][k][1] for k in sorted(o[w])] for w in by}
        gen = gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in by)
        stage_ok = stage_ok and all(rep[g][w]['all_episodes_stage_ok'] for w in by)
        pr[g] = m144.paired(o[ARM], o[REF])
        if g != GUARD:
            boot[g] = {x: sum(int(o[ARM][(p, x)][0]) - int(o[REF][(p, x)][0]) for p in PARENTS)
                       for x in (STAGES[g][3] if cp == 'cp1' else SEEDS2[g])}
    out = {'report': rep, 'genuine_clears': c, 'seed_paired': pr, 'all_reported_clears_genuine': gen,
           'all_episodes_stage_ok': stage_ok, 'D_seed_cluster_bootstrap95_report_only': m144.cluster_bootstrap(boot, seed=146)}
    if cp == 'cp1':
        t = json.loads((out_dir / 'train' / 'train.json').read_text())
        out['train_integrity'] = {'pass': t['pass'], 'model_sha': {p: x['model_sha'] for p, x in t['per_lineage'].items()}}
        ok = bool(t['pass'] and stage_ok and all(x == committed_model_sha(cand(int(p), ARM))
                                                 for p, x in out['train_integrity']['model_sha'].items()))
        out['rule'] = cp1_rule(v, c, gen, ok)
    else:
        rr = {g: _replay(out_dir, g, rep[g][ARM]['lowest_clear']) for g in TARGETS}
        out['replays'] = rr
        out['rule'] = cp2_rule(v, c, gen and stage_ok, all(x['ok'] for x in rr.values()))
        out['row_claims'] = row_claims(json.loads((out_dir / 'cp1.json').read_text())['genuine_clears'], c)
    out['verdict'] = out['rule']['verdict']
    b = out_dir / cp / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def cmd_collect(a):
    """Committed runner outputs (manifests checked) -> OUT_DIR/<cp>; CP2: replay the lowest-seed genuine ARM clear of every row with
    a clear in a fresh process; write <cp>.json."""
    m93, od, rdec = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir), 0
    _, runners = fec.collect_outputs(pathlib.Path(a.results_dir) / JOBS[a.cp], a.cp, od / a.cp)
    if a.cp == 'cp2':
        r0 = compute(od, 'cp2')
        if 'replays' not in r0:
            sys.exit('M146 CP2 episodes incomplete')
        for g, r in r0['replays'].items():
            rd = od / f'replay_{ARM}_{g}'
            if r['lowest_clear'] is None or (rd / 'replay.json').exists():
                continue
            rd.mkdir(parents=True, exist_ok=True)
            pre = od / 'cp2' / g / cand(r['lowest_clear'][1], ARM) / BOMB / str(r['lowest_clear'][0])
            rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix',
                                   str(pre), '--out-prefix', str(rd / 'replay')], str(rd / 'replay.log'))
            if rc != 0:
                sys.exit(f'replay child rc {rc}')
            (rd / 'replay.log').unlink(missing_ok=True)
        rdec = sum(json.loads(f.read_text())['steps'] for f in od.glob('replay_*/replay.json'))
    res = compute(od, a.cp)
    res.update(runners=runners, replay_decisions=rdec)
    (od / f'{a.cp}.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'genuine_clears', 'seed_paired', 'row_claims', 'decisions',
                                              'replays', 'replay_decisions', 'D_seed_cluster_bootstrap95_report_only')},
                     default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def ref_recount():
    out = {}
    for g in ROWS:
        eps = load_ref(g)
        m112.apply(g, 'cp1')
        r = m112.arm_report(eps, g)
        out[g] = {'episodes': len(eps), 'genuine_clears': r['genuine_clears'], 'reported_clears': r['reported_clears'],
                  'per_lineage': r['per_lineage_genuine_clears'], 'mean_value': r['mean_value'], 'outside_boss': outside_boss(eps)}
    return out


def cmd_step0(a):
    m93 = m112.apply(ROWS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks' / 'eval'
    out.mkdir(parents=True, exist_ok=True)
    refs = [cand(p, REF) for p in PARENTS]
    res = {'pins': {f: fec.sha256(HERE / f) for f in ['m144_frontier_map.py', *m144.PINS, *e9.PIN_PREFIX, *e9.FULL_PINS]},
           'driver': {f: fec.sha256(HERE / f) for f in (pathlib.Path(__file__).name, 'm146_broad_exposure.py')},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'library_sha256': fec.sha256(a.library),
           'models': {c: {'sha256': fec.sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in refs},
           'ref_manifest': dict(ref_manifest_ok()), 'ref_recount': ref_recount(), 'seed_scan': seed_scan(),
           'ref_seed_owners': ref_seed_owners()}
    res['static'] = {
        'models': all(x['committed'] is not None and x['sha256'] == x['committed'] for x in res['models'].values()),
        'ref_manifest': res['ref_manifest']['ok'],
        'ref_recount': {g: r['genuine_clears'] for g, r in res['ref_recount'].items()} == REF_CLEARS
        and all(r['episodes'] == 3 * len(STAGES[g][3]) and r['reported_clears'] == r['genuine_clears']
                for g, r in res['ref_recount'].items()),
        'seed_block_free': res['seed_scan']['free'], 'ref_seed_owners': all(x['ok'] for x in res['ref_seed_owners'].values())}

    def save():
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    save()
    print(json.dumps({k: res[k] for k in ('static', 'ref_recount', 'ref_seed_owners', 'seed_scan')}, default=str), flush=True)
    if not all(res['static'].values()):
        sys.exit(f"M146 static checks failed: {res['static']}")
    ck, jobs = fec.Checks(m93, out / 'budget.json', CHECKS_LIMIT), []
    ident = {k: out / 'identity' / k / v[0] / BOMB / str(v[3]) for k, v in IDENTITIES.items()}
    pipe = {g: out / 'pipeline' / g / cand(P0, REF) / BOMB / str(x) for g, x in PIPE.items()}

    def add(key, g, c, seed, pre, **kw):
        if not pathlib.Path(f'{pre}.json').exists():
            m112.apply(g, 'cp1')
            cm = m93.episode_cmd(a, c, STAGES[g][0], STAGES[g][1], seed, BOMB, pre, **kw)
            jobs.append(lambda: ck.run(key, cm, pre, epw(g)))
    for k, (c, st, d, x, _) in IDENTITIES.items():
        add(f'identity_{k}', e9.group_of_sd(st, d), c, x, ident[k], identity=True)
    for g, x in PIPE.items():
        add(f'pipeline_{g}', g, cand(P0, REF), x, pipe[g], check=True)
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'checks episodes failed: {errs}')
    rp = {g: out / 'replay' / g / 'replay' for g in PIPE}
    errs = m93.pool_run([lambda g=g: ck.run(f'replay_{g}', ME + [
        'replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pipe[g]), '--out-prefix',
        str(rp[g])], rp[g], epw(g)) for g in PIPE if not pathlib.Path(f'{rp[g]}.json').exists()], a.nproc)
    if errs:
        sys.exit(f'checks replays failed: {errs}')
    res['identity'], res['pipeline'], res['replay'] = {}, {}, {}
    for k, v in IDENTITIES.items():
        eq = m136.k2_identity_compare(ident[k], v[4])
        e = json.loads(pathlib.Path(f'{ident[k]}.json').read_text())
        res['identity'][k] = {'ref': str(v[4].relative_to(HERE)), 'equal': eq, 'pass': all(eq.values()),
                              'decisions': e['decisions'], 'cleared': bool(e['report'].get('cleared'))}
    for g, x in PIPE.items():
        ep = load_own(out, 'pipeline', g, REF, [P0], [x])[0]
        m112.apply(g, 'cp1')
        e = ep['ep']
        res['pipeline'][g] = {'seed': x, 'decisions': e['decisions'], 'deaths': e['report']['deaths'],
                              'cleared': bool(e['report'].get('cleared')), 'cap': e['cap'],
                              'difficulty_ok': e['difficulty_values'] == [STAGES[g][1]],
                              'stage_ok': m104.stage_ok(m104._stage_rec(ep['prefix']), ep['obs'], STAGES[g][0]),
                              'genuine': m112.genuine(ep, g) if e['report'].get('cleared') else None}
        r = json.loads(pathlib.Path(f'{rp[g]}.json').read_text())
        res['replay'][g] = {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths', 'won', 'bombs_used')}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    res['pass'] = bool(all(x['pass'] for x in res['identity'].values())
                       and all(x['difficulty_ok'] and x['stage_ok'] for x in res['pipeline'].values())
                       and all(x['genuine'] is None or x['genuine'][0] for x in res['pipeline'].values())
                       and all(x['pass'] and x['digest_equal'] for x in res['replay'].values()))
    save()
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'identity', 'pipeline', 'replay')}, default=str, indent=1))
    return 0 if res['pass'] else 1


def used_before(out_dir, cp):
    """(decisions charged before `cp`, {cap: mean decisions per CP1 episode} for CP2)."""
    o = pathlib.Path(out_dir)

    def charged(f):
        return json.loads(f.read_text())['charged']
    n = sum(sum(charged(f).values()) for f in sorted((o / 'checks').glob('*/budget.json')))      # failed attempts included
    n += int(json.loads((o / 'train' / 'train.json').read_text())['decisions'])
    if cp == 'cp1':
        return n, None
    ch = charged(o / 'cp1' / 'budget.json')
    by = {}
    for k, x in ch.items():
        by.setdefault(STAGES[k.split('_', 1)[0]][2], []).append(x)
    return n + sum(ch.values()), {cap: Fraction(sum(x), len(x)) for cap, x in by.items()}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return e9.cmd_episode(argv)                       # M139's ARM child on the rebound names (both arms)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name in ('m146-cp1', 'm146-cp2'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--shard', type=int, required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, required=True)
    for name in ('step0', 'collect'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--nproc', type=int, default=2)
        if name == 'collect':
            s.add_argument('--cp', required=True, choices=['cp1', 'cp2'])
            s.add_argument('--results-dir', default=str(RESULTS))
    for name in ('recompute', 'shard-stops'):
        s = sub.add_parser(name)
        s.add_argument('--cp', required=True, choices=['cp1', 'cp2'])
        s.add_argument('--out-dir', default=str(OUT_DIR))
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return m112.cmd_replay(a)
    if a.mode in ('m146-cp1', 'm146-cp2'):
        return cmd_runner(a, a.mode.split('-')[1])
    if a.mode == 'shard-stops':
        r = shard_stops(a.cp, *used_before(a.out_dir, a.cp))
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    if a.mode == 'recompute':
        r, prev = compute(a.out_dir, a.cp), json.loads((pathlib.Path(a.out_dir) / f'{a.cp}.json').read_text())
        same = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), default=str, sort_keys=True)
                   for k in ('rule', 'genuine_clears', 'seed_paired', 'row_claims'))
        print(json.dumps({'verdict': r.get('verdict'), f'{a.cp}_reproduced': same}))
        return 0 if same else 1
    if a.mode == 'seed-scan':
        r = {'block': seed_scan(), 'ref_seed_owners': ref_seed_owners()}
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['block']['free'] and all(x['ok'] for x in r['ref_seed_owners'].values()) else 1
    return {'step0': cmd_step0, 'collect': cmd_collect}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
