#!/usr/bin/env python3
"""M143 (LONG, lane A): training episodes that reach the late stage halves -- EVALUATION driver (training: m143_long_caps.py).

Brief claude/taisei-rsi-worker-brief-20261215-c.md lane A 2 (supervisor Cycle 101).
THIN WRAPPER: rebinds the pinned M139 evaluation driver (m139_hard_eval.py 3d64f190..., never edited), whose episode child
(M121's ARM stack: M112 harness + M104 stage observer + M112 learned-request layer + m121.install_comb), namespace restore
and REF-dev loader run unchanged; runner shards / collection / seed scan = fresh_eval_common.py (pinned). ONLY the model differs:
  * REF = LATEH-125 (M139), * SHORT = LATEH-125 + 126..143 with 10k training caps, * LONG = the same with S4 20k, S5 / S6 30k.
Genuine clear = M112's genuine (pinned m98.genuine at 20k / M105 genuine30 at 30k) AND M104's stage check.
Value = cap if cleared else alive frames. CORE rows = S4H, S5E, S6E. R(X/Y) = mean over the CORE rows of
(mean value of X / mean value of Y). C = genuine clears over the CORE rows.

STEP 0 (eval part): pins; model gates; seed scans; REF identity = committed M139 CP1 ARM val episodes S4H 48600 / 159650 and S6E
  48600 / 159750 re-played equal on every field incl. the comb record; REF pipelines S4H 174990 / S6E 174991 + open-loop replays.
CRITERIA (brief, verbatim in substance):
  CP1 (val, 3 arms x 3 lineages x 44 seeds = 396). Chosen arm = higher R(arm/REF); tie -> more clears; tie -> LONG.
    PASS unambiguous -> self-continue: R(chosen/REF) >= 1.08 AND C >= REF + 4 AND S3H value ratio >= 0.92 AND every reported
    clear genuine. Borderline -> END, wake: R >= 1.04 AND C >= REF (S3H >= 0.92). FALSIFIED (final): R(chosen/REF) < 1.00.
    Anything else: miss -> END, wake. Any integrity failure -> END, wake.
  Cap claim (decided at CP1; LONG vs SHORT): SUPPORTED iff R(LONG/SHORT) >= 1.08 AND C(LONG) >= C(SHORT) + 3; FALSIFIED iff
    R <= 1.00; else INDETERMINATE. Mechanism gate: >= 25 % of LONG's S4H + S5E + S6E training decisions past frame 10,000,
    else INDETERMINATE whatever R says.
  CP2 (dev, chosen arm: S4H, S5E, S6E, S3H, 48 each; REF dev = committed M139 CP2 for S3H / S4H / S5E, REF S6E run here):
    SUPPORTED iff C >= REF + 6 of 144 AND R >= 1.05 AND S3H clears >= REF - 4 AND every reported clear genuine AND the
    lowest-seed clear of each row with a clear replays digest-equal. FALSIFIED iff C <= REF or R < 1.00. Else INDETERMINATE.
    Separate row claim: S6E first capability iff >= 3/48 genuine.
Modes: episode / replay (children), m143-eval-checks / m143-cp1 / m143-cp2 (runner entries), collect-step0, cp2-launch, collect,
  recompute, seed-scan.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m143_long_caps as tr  # noqa: E402  (training driver: pins m139_hard_exposure, model gates, train integrity)

PINS = {'m139_hard_eval.py': '3d64f190fb03ae6c928ca7c215f35c7551dc9681f8ec21717d0924f164cf8a34',
        'fresh_eval_common.py': 'bd8d40e5fffc5a6bb581a540c0f9b7f94b041be19064ddce519b53635929ff92'}
for _f, _h in PINS.items():
    if tr.sha256(HERE / _f) != _h:
        raise SystemExit(f'M143: the pinned {_f} differs')
import fresh_eval_common as fec  # noqa: E402  (pinned)
import m139_hard_eval as e9  # noqa: E402  (pinned; pins m112 / m115 / m121 / m136 / the forks itself)

m112, m115, m121, m136, m98, m104 = e9.m112, e9.m115, e9.m121, e9.m136, e9.m98, e9.m104
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M143', 'M143 preregistration', 'M143 CP1', 'M143 Amendment A'
OUT_DIR, RESULTS, PARENTS, BOMB = tr.OUT_DIR, e9.RESULTS, list(e9.PARENTS), e9.BOMB
REF, SHORT, LONG = 'ref', tr.SHORT, tr.LONG
WHO, TRAINED = (REF, SHORT, LONG), (SHORT, LONG)
EASY, HARD, CAP20, CAP30 = 1, 3, e9.CAP20, e9.CAP30
STAGES = {'s4h': (4, HARD, CAP20, list(range(174000, 174012))),
          's5e': (5, EASY, CAP30, list(range(174100, 174112))),
          's6e': (6, EASY, CAP30, list(range(174200, 174212))),
          's3h': (3, HARD, CAP20, list(range(174300, 174308)))}
GROUPS, CORE, GUARD = ('s4h', 's5e', 's6e', 's3h'), ('s4h', 's5e', 's6e'), 's3h'
DEV_SEEDS = list(range(42152, 42168))
PIPE = {'s4h': 174990, 's6e': 174991}
SCAN_BLOCKS = ((171000, 171599), (174000, 174999))
LANE_A = (170000, 179999)
USED = [(104000, 109999), (120000, 169999), (180000, 180999), (42152, 42167), (43000, 43099)]
PREFIX = {REF: 'm143_lateh125stack_of_', SHORT: 'm143_shortstack_of_', LONG: 'm143_longstack_of_'}
REF_DEV = {g: ('m139-cp2-20261215', 'M139', 'm139_lateh125stack_of_') for g in ('s3h', 's4h', 's5e')}
ID_LINEAGE = 48600
M139_CP1 = RESULTS / 'm139-cp1arm-20261215' / f'cp1-{ID_LINEAGE}'
ID_SEEDS = {'s4h': 159650, 's6e': 159750}


def cand(p, who):
    return f'{PREFIX[who]}{p}'


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of_arm(c):
    for w, pre in PREFIX.items():
        if str(c).startswith(pre):
            return w
    raise ValueError(f'not an M143 candidate: {c}')


lineage_of = e9.lineage_of


def model_path(c):
    w, p = who_of_arm(c), lineage_of(c)
    return tr.m139.lateh_path(p) if w == REF else tr.model_file(p, w)


def committed_model_sha(c):
    w, p = who_of_arm(c), lineage_of(c)
    if w != REF:
        return tr.committed_sha(p, w)
    h = tr.m139.lateh_committed_sha(p)
    return h if h == tr.LATEH_SHA[p] else None


def epw(g):
    return e9.EPW[STAGES[g][2]]


IDENTITIES = {g: (cand(ID_LINEAGE, REF), STAGES[g][0], STAGES[g][1], x,
                  M139_CP1 / 'cp1' / g / f'm139_lateh125stack_of_{ID_LINEAGE}' / BOMB / str(x)) for g, x in ID_SEEDS.items()}
CHECKS_LIMIT = 170_000                                                        # worst 3 x 20,015 + 3 x 30,015 = 150,090
CP1_JOB_WORST = CP1_JOB_STOP = sum(len(STAGES[g][3]) * epw(g) for g in GROUPS)   # 1,120,660 (one arm, one lineage, 44 eps)
CP2_JOB_LINE = len(DEV_SEEDS) * sum(epw(g) for g in GROUPS)                   # 1,600,960 (chosen arm, one lineage)
CP2_REF_LINE = len(DEV_SEEDS) * epw('s6e')                                    # 480,240 (REF S6E, one lineage)
REPLAY_RESERVE = sum(epw(g) for g in GROUPS)
BUDGET, TOTAL_HARD_STOP = 16_000_000, 19_000_000
JOBS = {'checks': tr.JOBS['checks'], 'cp1': 'm143-cp1-20261215', 'cp2': 'm143-cp2-20261215'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-15-c)
UN_R, UN_GAIN, BL_R, GUARD_R, FALS_R = Fraction(108, 100), 4, Fraction(104, 100), Fraction(92, 100), Fraction(1)
CAP_R, CAP_GAIN = Fraction(108, 100), 3
CP2_GAIN, CP2_R, CP2_GUARD_LOSS, S6E_FIRST = 6, Fraction(105, 100), 4, 3


# ------------------------------------------------------------------ pure rules (tested)
def ratio(x, y):
    return e9.ratio(x, y)


def R(v, x, y):
    """Mean over the CORE rows of (mean value of x / mean value of y); v = {row: {who: [values]}}."""
    return sum((ratio(v[g][x], v[g][y]) for g in CORE), Fraction(0)) / len(CORE)


def core_clears(c, w):
    return sum(int(c[g][w]) for g in CORE)


def cap_claim(v, c, mech_ok, integrity):
    r, a, b = R(v, LONG, SHORT), core_clears(c, LONG), core_clears(c, SHORT)
    raw = 'SUPPORTED' if r >= CAP_R and a >= b + CAP_GAIN else 'FALSIFIED' if r <= 1 else 'INDETERMINATE'
    return {'R_long_over_short': r, 'clears_long': a, 'clears_short': b, 'mechanism_gate_ok': bool(mech_ok),
            'verdict_without_gate': raw, 'verdict': raw if mech_ok and integrity else 'INDETERMINATE'}


def cp1_rule(v, c, all_clears_genuine, train_ok, mech_ok):
    """v = {row: {who: [values]}}, c = {row: {who: genuine val clears}}."""
    rs = {w: R(v, w, REF) for w in TRAINED}
    cs = {w: core_clears(c, w) for w in WHO}
    chosen = max(TRAINED, key=lambda w: (rs[w], cs[w], w == LONG))
    r, a, b, s3 = rs[chosen], cs[chosen], cs[REF], ratio(v[GUARD][chosen], v[GUARD][REF])
    integrity = bool(all_clears_genuine and train_ok)
    if r >= UN_R and a >= b + UN_GAIN and s3 >= GUARD_R:
        outcome = 'PASS_UNAMBIGUOUS'
    elif r >= BL_R and a >= b and s3 >= GUARD_R:
        outcome = 'PASS_BORDERLINE'
    elif r < FALS_R:
        outcome = 'FALSIFIED'
    else:
        outcome = 'MISS'
    return {'R_over_ref': rs, 'core_clears': cs, 'chosen_arm': chosen, 's3h_ratio_chosen': s3, 'outcome': outcome,
            'integrity_ok': integrity, 'verdict': outcome if integrity else 'INTEGRITY_STOP',
            'self_continue': bool(outcome == 'PASS_UNAMBIGUOUS' and integrity),
            'row_ratios': {w: {g: ratio(v[g][w], v[g][REF]) for g in GROUPS} for w in TRAINED},
            'cap_claim': cap_claim(v, c, mech_ok, integrity)}


def cp2_rule(v, c, all_clears_genuine, replays_ok, chosen):
    r, a, b = R(v, chosen, REF), core_clears(c, chosen), core_clears(c, REF)
    cond = {'clears': a >= b + CP2_GAIN, 'R': r >= CP2_R, 's3h_guard': int(c[GUARD][chosen]) >= int(c[GUARD][REF]) - CP2_GUARD_LOSS,
            'all_clears_genuine': bool(all_clears_genuine), 'lowest_clear_replays': bool(replays_ok)}
    verdict = 'FALSIFIED' if a <= b or r < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    n6 = int(c['s6e'][chosen])
    return {'chosen_arm': chosen, 'R_over_ref': r, 'core_clears': {chosen: a, REF: b}, 'conditions': cond, 'verdict': verdict,
            'row_ratios': {g: ratio(v[g][chosen], v[g][REF]) for g in GROUPS},
            's6e_first_capability': {'genuine_clears': n6, 'verdict': 'SUPPORTED' if n6 >= S6E_FIRST else 'NOT_SUPPORTED'}}


def loss_rates(eps):
    """[(decisions, [life-loss steps])] -> losses and frames before / from frame 10,000, and losses per 10k frames."""
    c = tr.CAP10
    n0, n1 = sum(min(d, c) for d, _ in eps), sum(max(0, d - c) for d, _ in eps)
    l0, l1 = (sum(1 for _, ls in eps for x in ls if (x >= c) is late) for late in (False, True))
    return {'losses_before': l0, 'losses_after': l1, 'frames_before': n0, 'frames_after': n1,
            'per_10k_before': round(l0 * 1e4 / n0, 3) if n0 else None, 'per_10k_after': round(l1 * 1e4 / n1, 3) if n1 else None}


def paired(genuine_x, genuine_y):
    """{(lineage, seed): bool} x 2 -> clears only x has / only y has / both."""
    if set(genuine_x) != set(genuine_y):
        raise ValueError('unpaired episodes')
    return {'only_first': sum(1 for k in genuine_x if genuine_x[k] and not genuine_y[k]),
            'only_second': sum(1 for k in genuine_x if genuine_y[k] and not genuine_x[k]),
            'both': sum(1 for k in genuine_x if genuine_x[k] and genuine_y[k])}


def cp2_launch(used_so_far):
    worst = 3 * CP2_JOB_LINE + 3 * CP2_REF_LINE + REPLAY_RESERVE
    return int(used_so_far) + worst <= TOTAL_HARD_STOP, worst


# ------------------------------------------------------------------ gates (tested)
def cp2_chosen(events):
    """The arm opened for dev by the first M143 CP1 measurement event: status 'succeeded' with cp1_unambiguous true (the
    preregistered self-continue), or a later experiment_plan 'M143 Amendment A' citing it (supervisor); else None."""
    for i, e in enumerate(events):
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) \
                and m.get('task') == TASK_ID and m.get('checkpoint') == 'CP1':
            ok = (e.get('status') == 'succeeded' and m.get('cp1_unambiguous') is True) or any(
                x.get('kind') == 'experiment_plan' and str(x.get('intervention', '')).startswith(AMEND_A_MARK)
                and e9._cites(x, e['event_id']) for x in events[i + 1:])
            return m.get('chosen_arm') if ok and m.get('chosen_arm') in TRAINED else None
    return None


def seed_allowed(a, events=None):
    seed, group = int(a.seed), e9.group_of_sd(a.stage, a.difficulty)
    if seed in e9.SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or group is None:
        return False
    w = who_of_arm(a.cand)
    if a.identity:
        return any((a.cand, int(a.stage), int(a.difficulty), seed) == v[:4] for v in IDENTITIES.values()) \
            and not a.dev and not a.check
    if a.check:
        return seed == PIPE.get(group) and not a.dev and w == REF and lineage_of(a.cand) == ID_LINEAGE
    evs = m112._events() if events is None else events
    if m112.prereg_id(evs) is None:
        return False
    if a.dev:
        chosen = cp2_chosen(evs)
        return chosen is not None and seed in DEV_SEEDS and (w == chosen or (w == REF and group == 's6e'))
    return seed in STAGES[group][3]


def seed_scan():
    return {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_A, USED, TASK_ID, m112._events()) for lo, hi in SCAN_BLOCKS}


# ------------------------------------------------------------------ binding
class _Tr:
    """What m139_hard_eval reads from its training module: here M143's gates and the LATEH-125 shas (REF dev models)."""
    OUT_DIR, LATE_SHA, JOBS = tr.OUT_DIR, tr.LATEH_SHA, tr.JOBS
    checks_passed = staticmethod(tr.checks_passed)


REBIND = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR,
              STAGES=STAGES, GROUPS=GROUPS, DEV_SEEDS=DEV_SEEDS, PIPE=PIPE, PIPELINE_SEEDS=sorted(PIPE.values()),
              SCAN_BLOCK=SCAN_BLOCKS[1], LANE_A=LANE_A, USED=USED, REF_DEV=REF_DEV, IDENTITIES=IDENTITIES,
              CHECKS_LIMIT=CHECKS_LIMIT, CP1_JOB_WORST=CP1_JOB_WORST, CP1_JOB_STOP=CP1_JOB_STOP, CP2_JOB_LINE=CP2_JOB_LINE,
              BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME, WHO=WHO, ALL_CANDS=ALL_CANDS, cand=cand,
              who_of_arm=who_of_arm, model_path=model_path, committed_model_sha=committed_model_sha,
              seed_allowed=seed_allowed, seed_scan=seed_scan, tr=_Tr)


def bind():
    """Point M139's eval driver (hence M112's module names) at M143. Every process runs this at import."""
    missing = [k for k in REBIND if not hasattr(e9, k)]
    if missing:
        raise SystemExit(f'M143: names not in m139_hard_eval: {missing}')
    for k, v in REBIND.items():
        setattr(e9, k, v)
    return e9.bind()


bind()


# ------------------------------------------------------------------ runner: CP1 / CP2
def run_specs(cp, p, who):
    """Seed-major queue [(group, cand, stage, diff, seed, dev, worst)]. CP1: one arm, every row's val seeds. CP2: dev; the
    chosen arm on the four rows, REF on S6E only."""
    rows = GROUPS if cp == 'cp1' or who != REF else ('s6e',)
    seeds = {g: STAGES[g][3] if cp == 'cp1' else DEV_SEEDS for g in rows}
    return [(g, cand(p, who), STAGES[g][0], STAGES[g][1], seeds[g][i], cp == 'cp2', epw(g))
            for i in range(max(map(len, seeds.values()))) for g in rows if i < len(seeds[g])]


def cmd_runner(a, cp):
    m93 = m112.apply(GROUPS[0], cp)
    evs = m112._events()
    if m112.prereg_id(evs) is None:
        sys.exit('M143 needs its preregistration in the ledger')
    if not tr.checks_passed():
        sys.exit('M143 needs passing step-0 checks')
    p, who = int(a.parent), a.who
    if p not in PARENTS or who not in WHO:
        sys.exit('unknown lineage / arm')
    if cp == 'cp2' and (cp2_chosen(evs) is None or who not in (REF, cp2_chosen(evs))):
        sys.exit('M143 CP2 needs an unambiguous M143 CP1 event (or Amendment A); chosen arm and REF S6E only')
    if committed_model_sha(cand(p, who)) is None:
        sys.exit('model not committed')
    specs = run_specs(cp, p, who)
    if int(a.hard_stop) > sum(s[-1] for s in specs):
        sys.exit('per-job hard stop above the line')
    return fec.run_shard(a, m93, specs, cp, f'{who}_{p}')


# ------------------------------------------------------------------ compute
def _check_mine(eps):
    shas = {c: committed_model_sha(c) for c in ALL_CANDS}
    for x in eps:
        x['who'] = who_of_arm(x['cand'])
        ok, r = m121.comb_record_ok(x)
        if not ok or shas[x['cand']] is None or x['ep']['model_sha256'] != shas[x['cand']]:
            raise RuntimeError(f"comb-record / model integrity failure in {x['prefix']}")
        x['comb'] = r
    return eps


def load(out_dir, cp, chosen=None):
    """{row: [episodes]} or None if any is missing. CP2: chosen arm + REF S6E (here) + REF S3H / S4H / S5E (M139 CP2)."""
    if cp == 'cp1':
        eps = m112.load(out_dir, 'cp1')
        return None if eps is None else {g: _check_mine(eps[g]) for g in eps}
    with m115.rebound(ALL_CANDS=[cand(p, chosen) for p in PARENTS]):
        mine = m112.load(out_dir, 'cp2')
    with m115.rebound(GROUPS=('s6e',), ALL_CANDS=[cand(p, REF) for p in PARENTS]):
        ref6 = m112.load(out_dir, 'cp2')
    ref = e9.load_ref_dev(('s3h', 's4h', 's5e'))
    if mine is None or ref6 is None or ref is None:
        return None
    return {g: _check_mine(mine[g]) + (_check_mine(ref6['s6e']) if g == 's6e' else ref[g]) for g in GROUPS}


def _late_report(xs):
    return loss_rates([(int(x['ep']['decisions']), [int(ll['step']) for ll in x['bomb']['life_losses']]) for x in xs])


def _replay_ok(out_dir, g, who, low):
    rp = pathlib.Path(out_dir) / f'replay_{who}_{g}' / 'replay.json'
    rj = json.loads(rp.read_text()) if rp.exists() else None
    ok = bool(rj and rj.get('pass') and low is not None and rj.get('digest_equal')
              and [int(rj['seed']), lineage_of(rj['cand'])] == low and who_of_arm(rj['cand']) == who)
    return {'lowest_clear': low, 'replayed': rj is not None, 'ok': ok, 'steps': None if rj is None else rj['steps'],
            'digest_equal': None if rj is None else rj.get('digest_equal')}


def compute(out_dir, cp):
    out_dir = pathlib.Path(out_dir)
    chosen = json.loads((out_dir / 'cp1.json').read_text())['rule']['chosen_arm'] if cp == 'cp2' else None
    eps = load(out_dir, cp, chosen)
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    whos = WHO if cp == 'cp1' else (REF, chosen)
    rep, mech, v, c, pairs, late, all_gen, stage_ok = {}, {}, {}, {}, {}, {}, True, True
    for g in GROUPS:
        m112.apply(g, cp)
        by = {w: sorted((x for x in eps[g] if x['who'] == w), key=lambda x: (lineage_of(x['cand']), x['seed'])) for w in whos}
        keys = {w: [(lineage_of(x['cand']), x['seed']) for x in by[w]] for w in whos}
        if any(keys[w] != keys[REF] or len(set(keys[w])) != len(keys[w]) for w in whos):
            raise RuntimeError(f'unpaired episodes on {g}')
        rep[g] = {w: m112.arm_report(by[w], g) for w in whos}
        v[g] = {w: [x['ep']['value20'] for x in by[w]] for w in whos}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in whos}
        gen = {w: {k: bool(x['ep']['report'].get('cleared')) and m112.genuine(x, g)[0] for k, x in zip(keys[w], by[w])}
               for w in whos}
        pairs[g] = {f'{x}_vs_{y}': paired(gen[x], gen[y]) for i, y in enumerate(whos) for x in whos[i + 1:]}
        all_gen = all_gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in whos)
        stage_ok = stage_ok and all(rep[g][w]['all_episodes_stage_ok'] for w in whos)
        mech[g] = {w: m136.mech_group(by[w]) for w in whos}
        late[g] = {w: _late_report(by[w]) for w in whos}
    out = {'report': rep, 'genuine_clears': c, 'mechanism': mech, 'late_losses': late, 'seed_paired_clears': pairs,
           'all_reported_clears_genuine': all_gen, 'all_episodes_stage_ok': stage_ok}
    if cp == 'cp1':
        t = json.loads((out_dir / 'train' / 'train.json').read_text())
        out['rule'] = cp1_rule(v, c, all_gen and stage_ok, t['pass'], t['mechanism_gate']['ok'])
    else:
        rr = {g: _replay_ok(out_dir, g, chosen, rep[g][chosen]['lowest_clear']) for g in GROUPS}
        out['replays'] = rr
        out['rule'] = cp2_rule(v, c, all_gen and stage_ok, all(rr[g]['ok'] for g in GROUPS if c[g][chosen] > 0), chosen)
    out['verdict'] = out['rule']['verdict']
    b = out_dir / cp / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def cmd_collect(a):
    """Copy the committed runner outputs (manifests checked) into OUT_DIR/<cp>; CP2: replay the lowest-seed genuine clear of
    the chosen arm on every row with a clear in a fresh process; write <cp>.json."""
    m93 = m112.apply(GROUPS[0], a.cp)
    out_dir = pathlib.Path(a.out_dir)
    _, runners = fec.collect_outputs(pathlib.Path(a.results_dir) / JOBS[a.cp], a.cp, out_dir / a.cp)
    if a.cp == 'cp2':
        r0 = compute(out_dir, 'cp2')
        for g in r0.get('report', {}):
            chosen = r0['rule']['chosen_arm']
            low, rd = r0['report'][g][chosen]['lowest_clear'], out_dir / f'replay_{chosen}_{g}'
            if low is None or (rd / 'replay.json').exists():
                continue
            rd.mkdir(parents=True, exist_ok=True)
            pre = out_dir / 'cp2' / g / cand(low[1], chosen) / BOMB / str(low[0])
            rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix',
                                   str(pre), '--out-prefix', str(rd / 'replay')], str(rd / 'replay.log'))
            if rc != 0:
                sys.exit(f'replay child rc {rc}')
            (rd / 'replay.log').unlink(missing_ok=True)
    res = compute(out_dir, a.cp)
    res.update(runners=runners, replay_decisions=sum(json.loads(f.read_text())['steps']
                                                     for f in out_dir.glob('replay_*/replay.json')) if a.cp == 'cp2' else 0)
    (out_dir / f'{a.cp}.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'genuine_clears', 'late_losses', 'seed_paired_clears',
                                              'decisions', 'replay_decisions', 'replays')}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0 (evaluation part; runner entry)
def cmd_eval_checks(a):
    m93 = m112.apply('s4h', 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    c0, scans = cand(ID_LINEAGE, REF), seed_scan()
    res = {'pins': {f: tr.sha256(HERE / f) for f in list(PINS) + list(e9.PIN_PREFIX) + list(e9.FULL_PINS)},
           'seed_scan': scans, 'cpu': m93.m85_cpu(),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'models': {cand(p, REF): {'sha256': tr.sha256(model_path(cand(p, REF))),
                                     'committed': committed_model_sha(cand(p, REF))} for p in PARENTS},
           'identity_source_manifest_ok': not m115.check_manifest(M139_CP1)}
    res['models_ok'] = all(x['sha256'] == x['committed'] for x in res['models'].values())

    def done(ok, why=None):
        res.update({'pass': bool(ok)}, **({'failed': why} if why else {}))
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
        return 0 if ok else 1
    if not (res['models_ok'] and res['identity_source_manifest_ok'] and all(s['free'] for s in scans.values())):
        return done(False, 'model gates, identity source manifest or seed scan')
    bud = m93.Budget(out / 'budget.json', min(int(a.hard_stop), CHECKS_LIMIT))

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
    idp = {g: out / 'identity' / g / c0 / BOMB / str(ID_SEEDS[g]) for g in ID_SEEDS}
    pip = {g: out / 'pipeline' / g / c0 / BOMB / str(PIPE[g]) for g in PIPE}
    jobs = []
    for g in PIPE:
        st, d = STAGES[g][:2]
        jobs.append(lambda k=f'identity_{g}', q=idp[g], w=epw(g), cm=m93.episode_cmd(
            a, c0, st, d, ID_SEEDS[g], BOMB, idp[g], identity=True): run(k, cm, q, w))
        jobs.append(lambda k=f'pipeline_{g}', q=pip[g], w=epw(g), cm=m93.episode_cmd(
            a, c0, st, d, PIPE[g], BOMB, pip[g], check=True): run(k, cm, q, w))
    errs = m93.pool_run(jobs, a.nproc)
    if not errs:
        errs = m93.pool_run([lambda k=f'replay_{g}', q=out / 'replay' / g / 'replay', w=epw(g), cm=ME + [
            'replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pip[g]),
            '--out-prefix', str(out / 'replay' / g / 'replay')]: run(k, cm, q, w) for g in PIPE], a.nproc)
    if errs:
        return done(False, [str(e) for e in errs])
    res['identity'], res['pipeline'], res['replay'] = {}, {}, {}
    for g in PIPE:
        st, d, cap, _ = STAGES[g]
        eq = m136.k2_identity_compare(idp[g], IDENTITIES[g][4])
        e, obs, learned, bomb = (json.loads(pathlib.Path(f'{pip[g]}{s}.json').read_text())
                                 for s in ('', '.m97obs', '.learned', '.bomb'))
        ok, _ = m121.comb_record_ok({'prefix': pip[g], 'ep': e, 'obs': obs})
        res['identity'][g] = {'ref': str(IDENTITIES[g][4].relative_to(HERE)), 'equal': eq, 'pass': all(eq.values())}
        res['pipeline'][g] = {'seed': PIPE[g], 'decisions': e['decisions'], 'cleared': bool(e['report'].get('cleared')),
                              'deaths': e['report']['deaths'], 'bombs_by_source': m112.bomb_sources(bomb, learned),
                              'difficulty_ok': e['difficulty_values'] == [d], 'cap_ok': int(e['cap']) == cap,
                              'stage_ok': m104.stage_ok(m104._stage_rec(pip[g]), obs, st),
                              'learned_ok': learned['trace_checked'] == learned['decisions'] == e['decisions'],
                              'comb_record_ok': ok}
        r = json.loads((out / 'replay' / g / 'replay.json').read_text())
        res['replay'][g] = {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'deaths', 'won', 'bombs_used')}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    rc = done(all(x['pass'] for x in res['identity'].values())
              and all(x[k] for x in res['pipeline'].values() for k in ('difficulty_ok', 'cap_ok', 'stage_ok', 'learned_ok',
                                                                       'comb_record_ok'))
              and all(x['pass'] and x['digest_equal'] for x in res['replay'].values()))
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'identity', 'pipeline', 'replay')}, default=str))
    return rc


def cmd_collect_step0(a):
    """Committed step-0 runner outputs (manifests checked) -> OUT_DIR/checks/{train,eval}."""
    for name in ('train', 'eval'):
        d = pathlib.Path(a.results_dir) / JOBS['checks'] / name
        bad = m115.check_manifest(d)
        if bad:
            sys.exit(f'manifest mismatch {d}: {bad[:3]}')
        dst = pathlib.Path(a.out_dir) / 'checks' / name
        dst.mkdir(parents=True, exist_ok=True)
        for f in ('checks/checks.json', 'checks/budget.json', 'runner_job.json'):
            shutil.copyfile(d / f, dst / pathlib.Path(f).name)
    ok = tr.checks_passed(a.out_dir)
    print(json.dumps({'checks_passed': ok, 'decisions': used_before(a.out_dir, ('checks',))}))
    return 0 if ok else 1


def used_before(out_dir, parts=('checks', 'train', 'cp1')):
    o, n = pathlib.Path(out_dir), 0
    if 'checks' in parts:
        n += sum(sum(json.loads((o / 'checks' / k / 'budget.json').read_text())['charged'].values()) for k in ('train', 'eval'))
    if 'train' in parts:
        n += json.loads((o / 'train' / 'train.json').read_text())['decisions']
    if 'cp1' in parts:
        n += sum(json.loads((o / 'cp1' / 'budget.json').read_text())['charged'].values())
    return n


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return e9.cmd_episode(argv)                       # M139's child on the rebound names (it re-binds M112 itself)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name in ('m143-eval-checks', 'm143-cp1', 'm143-cp2'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--parent', default=str(ID_LINEAGE))
        s.add_argument('--who', choices=list(WHO), default=REF)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, required=name != 'm143-eval-checks', default=CHECKS_LIMIT)
    for name in ('collect', 'recompute', 'collect-step0', 'cp2-launch'):
        s = sub.add_parser(name)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--results-dir', default=str(RESULTS))
        if name in ('collect', 'recompute'):
            s.add_argument('--cp', required=True, choices=['cp1', 'cp2'])
        if name == 'collect':
            s.add_argument('--library')
            s.add_argument('--resource-path')
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return m112.cmd_replay(a)
    if a.mode == 'm143-eval-checks':
        return cmd_eval_checks(a)
    if a.mode in ('m143-cp1', 'm143-cp2'):
        return cmd_runner(a, a.mode.split('-')[1])
    if a.mode == 'collect-step0':
        return cmd_collect_step0(a)
    if a.mode == 'collect':
        return cmd_collect(a)
    if a.mode == 'cp2-launch':
        used = used_before(a.out_dir)
        ok, worst = cp2_launch(used)
        print(json.dumps({'ok': ok, 'used_so_far': used, 'cp2_worst': worst, 'chosen_job_stop': CP2_JOB_LINE,
                          'ref_s6e_job_stop': CP2_REF_LINE}))
        return 0 if ok else 1
    if a.mode == 'recompute':
        r = compute(a.out_dir, a.cp)
        prev = json.loads((pathlib.Path(a.out_dir) / f'{a.cp}.json').read_text())
        same = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), default=str, sort_keys=True)
                   for k in ('rule', 'genuine_clears', 'late_losses', 'seed_paired_clears'))
        print(json.dumps({'verdict': r.get('verdict'), f'{a.cp}_reproduced': same}, default=str))
        return 0 if same else 1
    r = seed_scan()
    print(json.dumps(r, default=str, indent=1))
    return 0 if all(s['free'] for s in r.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
