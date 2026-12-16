#!/usr/bin/env python3
"""M148 (lane A, eval only, single run): on which stages should the comb fork be off?

Brief claude/taisei-rsi-worker-brief-20261216-c.md, lane A 2 (supervisor Cycle 106).
H148: with SHORT-143, the plain stack (v1 fork; NOFORK) clears more than the M121 ARM stack (COMB) on Stages 2 and 4.

THIN WRAPPER over the pinned M144 driver (m144_frontier_map.py 8c1314b1..., which pins m139_hard_eval and fresh_eval_common). SHORT-143 (M143;
sha of T-20261128-465 == state == runner manifest) plays BOTH arms; only the stack differs:
  * COMB = M139's ARM child (M112 harness + M104 stage observer + M112 learned-request layer + m121.install_comb), the M121 ARM stack;
  * NOFORK = the same sequence without m121.install_comb = M147's child (M144's REF child) with only the model swapped.
ROWS (Bombs allowed, deterministic, wall mask on, 20k; three lineages):
  PRIMARY, 408 pairs: S4H 169300-169331 and S4N 168000-168031 (COMB = the committed M145 ARM episodes, 39 and 79 of 96; NOFORK played
    here); new seeds, both arms played here: S2L 175000-175023, S2H 175100-175123, S4L 175200-175223 (72 pairs each).
  SECONDARY (Stage 3), 192 pairs: S3H 169200-169231, S3L 180200-180231 (COMB = M145, 51 and 32 of 96; NOFORK played here).
  816 episodes are played. Pipelines 175900 (S2L), 175901 (S3H), 175902 (S4H) of 175900-175909. No dev seed, no sealed seed.
STEP 0 (<= 200,000): pins; model gates; seed scan; the committed rows' seed hits belong only to the tasks named in SEED_OWNERS; COMB recount
  39 / 79 / 51 / 32 of 96; COMB identity = committed M145 S4N 48600 / 168000; NOFORK identity = committed M147 S2L 48600 / 180000 (LATEH-125);
  one NOFORK pipeline per stage (48600) + open-loop replay.
CRITERIA (brief, verbatim in substance). Value = cap if cleared else alive frames; D = NOFORK - COMB genuine clears; R = mean of the five
  primary row ratios of mean value.
  SUPPORTED iff D >= +18 of 408 AND R >= 1.02 AND every clear genuine AND the lowest-seed NOFORK clear of each row with a clear replays
  digest-equal. FALSIFIED iff D <= 0 or R < 1.00. Else INDETERMINATE.
  STAGE 3 CLAIM (separate): fork off on Stage 3 iff D >= +12 of 192 AND R >= 1.03 (and the same integrity conditions); otherwise it stays on.
  CONSEQUENCE (fixed now): SUPPORTED -> the standard stack has the fork OFF on Stages 2 and 4 (and on Stage 3 iff its own claim holds), ON for
  Stages 5 and 6. Otherwise the M121 stack stays everywhere.
BUDGET: <= 12M decisions, hard 14M. 18 shards of 45-46 episodes; a shard's stop = min(its own worst case, its equal share of what is left of the
  hard budget); jobs <= 330 min. An episode cut by a stop makes the task INCOMPLETE, never silently shorter. A crashed episode follows
  T-20261128-470 (one unchanged re-run, else not cleared; never dropped).
Modes: episode / replay (children), step0, m148-cp1 (runner entry, --shard i), shard-stops, collect, recompute, seed-scan.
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
        raise SystemExit('M148: the pinned m144_frontier_map.py differs')


check_pins()
import m144_frontier_map as m144  # noqa: E402  (pinned; pins m139_hard_eval and fresh_eval_common itself)

fec, e9 = m144.fec, m144.e9
m112, m115, m136, m104, m98 = m144.m112, m144.m115, m144.m136, m144.m104, m144.m98
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M148', 'M148 preregistration', 'M148 CP1', 'M148 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm148_fork_switch_20261216'
RESULTS, PARENTS, BOMB = m144.RESULTS, list(m144.PARENTS), m144.BOMB
REF, ARM, WHO = m144.REF, m144.ARM, m144.WHO                        # REF = COMB, ARM = NOFORK
OLD_PRIMARY, NEW_PRIMARY, STAGE3 = ('s4h', 's4n'), ('s2l', 's2h', 's4l'), ('s3h', 's3l')
PRIMARY = OLD_PRIMARY + NEW_PRIMARY
COMMITTED = OLD_PRIMARY + STAGE3                                    # rows whose COMB episodes are M145's
ROWS = GROUPS = PRIMARY + STAGE3
NEW_LO = {'s2l': 175000, 's2h': 175100, 's4l': 175200}
STAGES = {g: m144.STAGES[g] if g not in NEW_LO else (*m144.STAGES[g][:3], list(range(NEW_LO[g], NEW_LO[g] + 24))) for g in ROWS}
PIPE = {'s2l': 175900, 's3h': 175901, 's4h': 175902}
SCAN_BLOCKS = ((175000, 175023), (175100, 175123), (175200, 175223), (175900, 175909))
SCAN_BLOCK, LANE_A = SCAN_BLOCKS[0], (170000, 179999)
USED = [(104000, 109999), (120000, 174999), (175910, 175929), (175990, 178399), (179000, 181999), (183000, 184999), (42152, 42167),
        (43000, 43099)]
ARM_PREFIX, REF_PREFIX, OLD_PREFIX = 'm148_short143nofork_of_', 'm148_short143comb_of_', 'm147_lateh125nofork_of_'
REF_TASK, REF_CAND, REF_DIR = 'M145', 'm145_short143stack_of_', HERE / 'evidence' / 'm145_short_fresh_20261216'
M147_DIR = HERE / 'evidence' / 'm147_nofork_20261216'
REF_CLEARS = {'s4h': 39, 's4n': 79, 's3h': 51, 's3l': 32}           # T-20261128-479 / brief
SHORT_SHA = {48500: '130a2459d541f04322b915b3db9866bfbc91fd28617680248eff5b0a1d383c8a',          # T-20261128-465 / M145
             48600: 'bb66f088a85faed751b900f15518f1c68f3e17562f56a8b09b31da50486d3247',
             48700: '3b504f8dc4dd221bf0497f88a96f69d1a867d2dd9a86c638edd5394d9d2c56dc'}
SHORT_JOB = 'm143-train-20261215'
# the committed rows' seeds are replayed on purpose: first player, and the later tasks that replay them by design
SEED_OWNERS = {'s4h': {'M141', 'M144', 'M145', 'M149'}, 's4n': {'M140', 'M144', 'M145'},
               's3h': {'M141', 'M144', 'M145', 'M146', 'M149'}, 's3l': {'M142', 'M144', 'M145', 'M146', 'M149'}}
P0 = 48600
CHECKS_LIMIT, SHARDS = 200_000, 18
BUDGET, TOTAL_HARD_STOP = 12_000_000, 14_000_000
JOBS = {'cp1': 'm148-cp1-20261216'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-16-c)
SUP_D, SUP_R, FALS_R = 18, Fraction(102, 100), Fraction(1)
S3_D, S3_R = 12, Fraction(103, 100)


def cand(p, who):
    return {REF: f'{REF_PREFIX}{p}', ARM: f'{ARM_PREFIX}{p}'}[who]


OLD_CAND = f'{OLD_PREFIX}{P0}'                                      # step-0 identity only: M147's NOFORK (LATEH-125)
ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS] + [OLD_CAND]
IDENTITIES = {'comb_s4n': (cand(P0, REF), *STAGES['s4n'][:2], 168000,
                           REF_DIR / 'cp1' / 's4n' / f'{REF_CAND}{P0}' / BOMB / '168000'),
              'nofork_s2l': (OLD_CAND, *STAGES['s2l'][:2], 180000, M147_DIR / 'cp1' / 's2l' / OLD_CAND / BOMB / '180000')}
lineage_of = e9.lineage_of


def who_of_arm(c):
    for w, pre in ((ARM, ARM_PREFIX), (REF, REF_PREFIX), (ARM, OLD_PREFIX)):
        if str(c).startswith(pre):
            return w
    raise ValueError(f'not an M148 candidate: {c}')


def short_file(p):
    return RESULTS / SHORT_JOB / f'train-short-{p}' / f'm143_short_of_{p}' / 'cp1_model_phase143.pt'


def model_path(c):
    return m144.model_path(m144.cand(P0, ARM)) if c == OLD_CAND else short_file(lineage_of(c))


def committed_model_sha(c):
    """SHORT-143: state == runner manifest == pinned sha (T-20261128-465); M147's identity candidate: M144's own LATEH-125 gate."""
    if c == OLD_CAND:
        return m144.committed_model_sha(m144.cand(P0, ARM))
    p = lineage_of(c)
    mf = short_file(p)
    sf, man_f = mf.parent / 'cp1_state_phase143.json', mf.parents[1] / 'SHA256SUMS'
    if not (mf.exists() and sf.exists() and man_f.exists()):
        return None
    st = json.loads(sf.read_text())
    man = {rel: h for h, _, rel in (x.partition('  ') for x in man_f.read_text().splitlines())}
    h = man.get(f'{mf.parent.name}/{mf.name}')
    return h if st.get('phase') == 143 and st.get('model_sha256') == h == SHORT_SHA[p] else None


def epw(g):
    return e9.EPW[STAGES[g][2]]


# ------------------------------------------------------------------ pure rules (tested)
def final_rule(v, c, primary_ok, stage3_ok):
    """v = {row: {who: [values]}}, c = {row: {who: genuine clears}}, who = ARM (NOFORK) / REF (COMB). *_ok = {'all_clears_genuine',
    'lowest_clear_replays'} of the primary / the Stage 3 rows."""
    m, s3 = m144.measures(v, c, PRIMARY), m144.measures(v, c, STAGE3)
    cond = {'D': m['D'] >= SUP_D, 'R': m['R'] >= SUP_R, **primary_ok}
    o = 'FALSIFIED' if m['D'] <= 0 or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    c3 = {'D': s3['D'] >= S3_D, 'R': s3['R'] >= S3_R, **stage3_ok}
    off3 = all(c3.values())
    off = ([2, 4] if o == 'SUPPORTED' else []) + ([3] if o == 'SUPPORTED' and off3 else [])
    return {**m, 'conditions': cond, 'verdict': o, 'thresholds': {'D': SUP_D, 'R': SUP_R, 'falsified': 'D <= 0 or R < 1'},
            'stage3_claim': {**s3, 'conditions': c3, 'claim': 'FORK_OFF' if off3 else 'FORK_STAYS_ON', 'thresholds': {'D': S3_D, 'R': S3_R}},
            'standard_stack_fork_off_on_stages': sorted(off)}


# ------------------------------------------------------------------ queue and budget (tested)
def run_specs():
    """Seed-major [(group, cand, stage, diff, seed, dev, worst)]; the order rotates with the seed index (mix of rows, arms, lineages)."""
    per = [(g, w, p) for p in PARENTS for g in ROWS for w in WHO if w == ARM or g in NEW_PRIMARY]
    out = []
    for i in range(max(len(s[3]) for s in STAGES.values())):
        for k in range(len(per)):
            g, w, p = per[(i + k) % len(per)]
            if i < len(STAGES[g][3]):
                out.append((g, cand(p, w), STAGES[g][0], STAGES[g][1], STAGES[g][3][i], False, epw(g)))
    return out


def shard_worst(i):
    return sum(s[-1] for s in fec.shard_of(run_specs(), i, SHARDS))


def shard_stops(used):
    reserve = sum(epw(g) for g in ROWS)
    share = (TOTAL_HARD_STOP - int(used) - reserve) // SHARDS
    stops = {i: min(shard_worst(i), share) for i in range(SHARDS)}
    total = int(used) + sum(stops.values()) + reserve
    return {'ok': share > 0 and total <= TOTAL_HARD_STOP, 'stops': stops, 'used': int(used), 'replay_reserve': reserve,
            'total_if_all_stop': total}


# ------------------------------------------------------------------ gates (tested)
def seed_allowed(a, events=None):
    seed, g = int(a.seed), e9.group_of_sd(a.stage, a.difficulty)
    if seed in m144.SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or g not in ROWS:
        return False
    w = who_of_arm(a.cand)
    if a.identity:
        return any((a.cand, int(a.stage), int(a.difficulty), seed) == v[:4] for v in IDENTITIES.values()) and not a.check
    if a.cand == OLD_CAND:
        return False
    if a.check:
        return seed == PIPE.get(g) and w == ARM and lineage_of(a.cand) == P0
    evs = m112._events() if events is None else events
    return m112.prereg_id(evs) is not None and seed in STAGES[g][3] and (w == ARM or g in NEW_PRIMARY)


def seed_scan():
    """M149 (same lane, same brief) names this task's blocks only as reserved ranges, so its own events are excused like this task's."""
    evs = [e for e in m112._events() if not str(e.get('intervention', '')).startswith('M149')]
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_A, USED, TASK_ID, evs) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


def ref_seed_owners():
    import m72_s1_pickup_ppo as m72
    vals = [('evidence/' + f, v) for f, v in m72.evidence_seed_values(skip_prefix='m148_')[0]]
    vals += [('results/' + f, v) for f, v in m72.evidence_seed_values(root=RESULTS, skip_prefix='m148-')[0]]
    out = {}
    for g in COMMITTED:
        sd, by = set(STAGES[g][3]), {}
        for f, v in vals:
            if v in sd:
                t = f.split('/')[1][:4].upper()
                by[t] = by.get(t, 0) + 1
        out[g] = {'excused_tasks': sorted(SEED_OWNERS[g]), 'hits_by_task': by, 'ok': REF_TASK in by and set(by) <= SEED_OWNERS[g]}
    return out


# ------------------------------------------------------------------ binding
REBIND = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR,
              STAGES=STAGES, GROUPS=GROUPS, PIPE=PIPE, PIPELINE_SEEDS=sorted(PIPE.values()), SCAN_BLOCK=SCAN_BLOCK,
              LANE_A=LANE_A, USED=USED, IDENTITIES=IDENTITIES, CHECKS_LIMIT=CHECKS_LIMIT, CP1_JOB_WORST=0, CP1_JOB_STOP=0,
              CP2_JOB_LINE=0, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME, WHO=WHO,
              ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path,
              committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan)


def bind():
    """Point M139's eval driver (hence M112's module names) at M148, after M144's own import-time bind."""
    missing = [k for k in REBIND if not hasattr(e9, k)]
    if missing:
        raise SystemExit(f'M148: names not in m139_hard_eval: {missing}')
    for k, v in REBIND.items():
        setattr(e9, k, v)
    return e9.bind()


bind()


# ------------------------------------------------------------------ child
def cmd_episode(argv):
    """COMB: M139's ARM child unchanged. NOFORK: M147's child (the same sequence without the comb fork)."""
    a = m112._ns(argv[1:])
    if who_of_arm(a.cand) == REF:
        return e9.cmd_episode(argv)
    if a.force_step is not None:
        sys.exit('M148: no forced Bomb steps')
    bind()
    g = e9.group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M148: unknown row')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M148 episode: seed / model / gate refused')
    m104.install_stage_obs(a.stage)
    m112.install_learned(a.out_prefix)
    return m98.cmd_episode(argv)


# ------------------------------------------------------------------ runner
def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


def cmd_runner(a):
    m93 = m112.apply(ROWS[0], 'cp1')
    if m112.prereg_id(m112._events()) is None or not checks_passed():
        sys.exit('M148 needs its preregistration and passing step-0 checks')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    if int(a.hard_stop) > shard_worst(a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, fec.shard_of(run_specs(), a.shard, SHARDS), 'cp1', int(a.shard))


# ------------------------------------------------------------------ load (M144's loader and integrity checks)
def load_own(out_dir, cp, g, who, parents=PARENTS, seeds=None):
    eps = m144._load(out_dir, cp, g, TASK_ID, [cand(p, who) for p in parents], STAGES[g][3] if seeds is None else seeds)
    return None if eps is None else m144._tag(eps, who, m144.COMB if who == REF else m144.B89, SHORT_SHA)     # B89 = refuses any fork record


_MANIFEST = {}


def manifest_ok(d):
    """Evidence episodes (cp1/) == the committed SHA256SUMS of that evidence directory."""
    if d not in _MANIFEST:
        rows = [x.partition('  ') for x in (d / 'SHA256SUMS').read_text().splitlines()]
        rows = [(h, rel) for h, _, rel in rows if rel.startswith('cp1/')]
        bad = [rel for h, rel in rows if fec.sha256(d / rel) != h][:5]
        _MANIFEST[d] = {'files': len(rows), 'bad': bad, 'ok': len(rows) > 2_000 and not bad}
    return _MANIFEST[d]


def load_comb(g, out_dir=None):
    """COMB episodes of a row: the committed M145 ARM episodes, or (new rows) this task's own."""
    if g in NEW_PRIMARY:
        return load_own(out_dir, 'cp1', g, REF)
    if not manifest_ok(REF_DIR)['ok']:
        raise RuntimeError(f'M145 evidence manifest: {_MANIFEST}')
    return m144._tag(m144._load(REF_DIR, 'cp1', g, REF_TASK, [f'{REF_CAND}{p}' for p in PARENTS], STAGES[g][3]), REF, m144.COMB, SHORT_SHA)


# ------------------------------------------------------------------ compute
def outside_boss(eps):
    ls = [q for x in m104._boss(eps).values() for q in x]
    return {'life_losses': len(ls), 'life_losses_outside_boss': sum(1 for q in ls if not q[1]),
            'episodes_never_at_a_boss': sum(1 for x in eps if int(x['obs'].get('boss_max_phase_index', -1)) < 0),
            'confirmed_bombs': sum(len(x['bomb']['confirmed']) if isinstance(x['bomb']['confirmed'], list)
                                   else int(x['bomb']['confirmed']) for x in eps)}


FORK_KEYS = ('decisions', 'overrides', 'fork2_overrides', 'v1_overrides', 'guard_differs_from_fork2', 'guard_differs_from_v1',
             'decisions_with_telegraph')


def fork_halves(recs):
    """Report only (pure; tested). From the COMB episodes' committed fork records, on the SAME states: override counts of the plain v1 guard,
    of fork2 alone (accelerating-bullet paths) and of the full comb fork. fork2 - v1 = the accelerating-bullet half; comb - fork2 = the other
    half (telegraphs + exported constant-velocity paths next to fork2's); the second half is also split by whether the episode ever showed a
    telegraph, because without one only the constant-velocity paths can act."""
    def tot(rs):
        t = {k: sum(int(r[k]) for r in rs) for k in FORK_KEYS}
        d = t['decisions']
        t['rates'] = {k: round(t[k] / d, 5) for k in FORK_KEYS[1:]} if d else None
        t['extra_overrides_accelerating_half'] = t['fork2_overrides'] - t['v1_overrides']
        t['extra_overrides_telegraph_half'] = t['overrides'] - t['fork2_overrides']
        return t
    seen = [r for r in recs if int(r['decisions_with_telegraph']) > 0]
    return {'all': tot(recs), 'episodes_with_a_telegraph': len(seen), 'with_telegraph': tot(seen),
            'without_telegraph': tot([r for r in recs if int(r['decisions_with_telegraph']) == 0])}


def _replay(out_dir, g, low):
    f = pathlib.Path(out_dir) / f'replay_{ARM}_{g}' / 'replay.json'
    j = json.loads(f.read_text()) if f.exists() else None
    ok = bool(j and j.get('pass') and j.get('digest_equal') and low is not None
              and [int(j['seed']), lineage_of(j['cand'])] == low and who_of_arm(j['cand']) == ARM)
    return {'lowest_clear': low, 'replayed': j is not None, 'steps': None if j is None else j['steps'],
            'ok': ok if low is not None else True}


def compute(out_dir):
    out_dir = pathlib.Path(out_dir)
    rep, v, c, pr, boot, halves, good = {}, {}, {}, {}, {}, {}, {}
    for g in ROWS:
        arm, ref = load_own(out_dir, 'cp1', g, ARM), load_comb(g, out_dir)
        if arm is None or ref is None:
            return {'verdict': 'INCOMPLETE'}
        by = {REF: ref, ARM: arm}
        rep[g] = {w: dict(m144.report(x, g), outside_boss=outside_boss(x)) for w, x in by.items()}
        o = {w: m144.outcomes(x, g) for w, x in by.items()}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in by}
        v[g] = {w: [o[w][k][1] for k in sorted(o[w])] for w in by}
        good[g] = all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] and rep[g][w]['all_episodes_stage_ok'] for w in by)
        pr[g] = m144.paired(o[ARM], o[REF])
        boot[g] = {x: sum(int(o[ARM][(p, x)][0]) - int(o[REF][(p, x)][0]) for p in PARENTS) for x in STAGES[g][3]}
        halves[g] = fork_halves([x['comb'] for x in ref])
    rr = {g: _replay(out_dir, g, rep[g][ARM]['lowest_clear']) for g in ROWS}

    def ok(rows):
        return {'all_clears_genuine': all(good[g] for g in rows), 'lowest_clear_replays': all(rr[g]['ok'] for g in rows)}

    def part(rows):
        m = m144.measures(v, c, rows)
        return {k: m[k] for k in ('D', 'R', 'arm_clears', 'ref_clears', 'pairs')}
    out = {'report': rep, 'genuine_clears': c, 'seed_paired': pr, 'replays': rr, 'fork_halves_on_comb_states': halves,
           'parts_report_only': {'stage2': part(('s2l', 's2h')), 'stage4': part(('s4h', 's4n', 's4l')), 'new_seed_rows': part(NEW_PRIMARY),
                                 'committed_seed_rows': part(OLD_PRIMARY)},
           'D_seed_cluster_bootstrap95_report_only': {
               'primary': m144.cluster_bootstrap({g: boot[g] for g in PRIMARY}, seed=148),
               'stage3': m144.cluster_bootstrap({g: boot[g] for g in STAGE3}, seed=148)},
           'rule': final_rule(v, c, ok(PRIMARY), ok(STAGE3))}
    out['verdict'] = out['rule']['verdict']
    b = out_dir / 'cp1' / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def cmd_collect(a):
    """Committed runner outputs (manifests checked) -> OUT_DIR/cp1; replay the lowest-seed genuine NOFORK clear of every row with a
    clear in a fresh process; write cp1.json."""
    m93, od = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    _, runners = fec.collect_outputs(pathlib.Path(a.results_dir) / JOBS['cp1'], 'cp1', od / 'cp1')
    r0 = compute(od)
    if 'replays' not in r0:
        sys.exit('M148 episodes incomplete')
    for g, r in r0['replays'].items():
        rd = od / f'replay_{ARM}_{g}'
        if r['lowest_clear'] is None or (rd / 'replay.json').exists():
            continue
        rd.mkdir(parents=True, exist_ok=True)
        pre = od / 'cp1' / g / cand(r['lowest_clear'][1], ARM) / BOMB / str(r['lowest_clear'][0])
        rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix',
                               str(pre), '--out-prefix', str(rd / 'replay')], str(rd / 'replay.log'))
        if rc != 0:
            sys.exit(f'replay child rc {rc}')
        (rd / 'replay.log').unlink(missing_ok=True)
    res = compute(od)
    res.update(runners=runners, replay_decisions=sum(json.loads(f.read_text())['steps']
                                                     for f in od.glob('replay_*/replay.json')))
    (od / 'cp1.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'genuine_clears', 'seed_paired', 'decisions',
                                              'parts_report_only', 'fork_halves_on_comb_states', 'replays', 'replay_decisions',
                                              'D_seed_cluster_bootstrap95_report_only')}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def recount():
    out = {}
    for g in COMMITTED:
        eps = load_comb(g)
        m112.apply(g, 'cp1')
        r = m112.arm_report(eps, g)
        out[g] = {'episodes': len(eps), 'genuine_clears': r['genuine_clears'], 'reported_clears': r['reported_clears'],
                  'per_lineage': r['per_lineage_genuine_clears'], 'mean_value': r['mean_value']}
    return out


def cmd_step0(a):
    m93 = m112.apply(ROWS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': {f: fec.sha256(HERE / f) for f in ['m144_frontier_map.py', *m144.PINS, *e9.PIN_PREFIX, *e9.FULL_PINS]},
           'driver': {pathlib.Path(__file__).name: fec.sha256(__file__)},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'library_sha256': fec.sha256(a.library),
           'models': {c: {'sha256': fec.sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in ALL_CANDS},
           'manifests': {d.name: manifest_ok(d) for d in (REF_DIR, M147_DIR)},
           'recount': recount(), 'seed_scan': seed_scan(), 'ref_seed_owners': ref_seed_owners()}
    rc = res['recount']
    res['static'] = {
        'models': all(x['committed'] is not None and x['sha256'] == x['committed'] for x in res['models'].values()),
        'manifests': all(x['ok'] for x in res['manifests'].values()),
        'recount': {g: x['genuine_clears'] for g, x in rc.items()} == REF_CLEARS
        and all(x['episodes'] == 96 and x['reported_clears'] == x['genuine_clears'] for x in rc.values()),
        'seed_block_free': res['seed_scan']['free'], 'ref_seed_owners': all(x['ok'] for x in res['ref_seed_owners'].values())}

    def save():
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    save()
    print(json.dumps({k: res[k] for k in ('static', 'recount', 'ref_seed_owners', 'seed_scan')}, default=str), flush=True)
    if not all(res['static'].values()):
        sys.exit(f"M148 static checks failed: {res['static']}")
    ck, jobs = fec.Checks(m93, out / 'budget.json', CHECKS_LIMIT), []
    ident = {k: out / 'identity' / k / v[0] / BOMB / str(v[3]) for k, v in IDENTITIES.items()}
    pipe = {g: out / 'pipeline' / g / cand(P0, ARM) / BOMB / str(x) for g, x in PIPE.items()}

    def add(key, g, c, seed, pre, **kw):
        if not pathlib.Path(f'{pre}.json').exists():
            m112.apply(g, 'cp1')
            cm = m93.episode_cmd(a, c, STAGES[g][0], STAGES[g][1], seed, BOMB, pre, **kw)
            jobs.append(lambda: ck.run(key, cm, pre, epw(g)))
    for k, (c, st, d, x, _) in IDENTITIES.items():
        add(f'identity_{k}', e9.group_of_sd(st, d), c, x, ident[k], identity=True)
    for g, x in PIPE.items():
        add(f'pipeline_{g}', g, cand(P0, ARM), x, pipe[g], check=True)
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
        eq = (m136.k2_identity_compare if who_of_arm(v[0]) == REF else m136.k1_identity_compare)(ident[k], v[4])
        e = json.loads(pathlib.Path(f'{ident[k]}.json').read_text())
        res['identity'][k] = {'ref': str(v[4].relative_to(HERE)), 'equal': eq, 'pass': all(eq.values()),
                              'decisions': e['decisions'], 'cleared': bool(e['report'].get('cleared'))}
    for g, x in PIPE.items():
        ep = load_own(out, 'pipeline', g, ARM, [P0], [x])[0]
        m112.apply(g, 'cp1')
        e = ep['ep']
        res['pipeline'][g] = {'seed': x, 'decisions': e['decisions'], 'deaths': e['report']['deaths'],
                              'cleared': bool(e['report'].get('cleared')), 'cap': e['cap'],
                              'difficulty_ok': e['difficulty_values'] == [STAGES[g][1]],
                              'stage_ok': m104.stage_ok(m104._stage_rec(ep['prefix']), ep['obs'], STAGES[g][0]),
                              'bombs_by_source': m112.bomb_sources(ep['bomb'], ep['learned']),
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


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    s = sub.add_parser('m148-cp1')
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
        s.add_argument('--results-dir', default=str(RESULTS))
    for name in ('recompute', 'shard-stops'):
        sub.add_parser(name).add_argument('--out-dir', default=str(OUT_DIR))
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return m112.cmd_replay(a)
    if a.mode == 'm148-cp1':
        return cmd_runner(a)
    if a.mode == 'shard-stops':
        f = pathlib.Path(a.out_dir) / 'checks' / 'budget.json'
        r = shard_stops(sum(json.loads(f.read_text())['charged'].values()))
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    if a.mode == 'recompute':
        r, prev = compute(a.out_dir), json.loads((pathlib.Path(a.out_dir) / 'cp1.json').read_text())
        same = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), default=str, sort_keys=True)
                   for k in ('rule', 'genuine_clears', 'seed_paired', 'parts_report_only', 'fork_halves_on_comb_states'))
        print(json.dumps({'verdict': r.get('verdict'), 'cp1_reproduced': same}))
        return 0 if same else 1
    if a.mode == 'seed-scan':
        r = {'block': seed_scan(), 'ref_seed_owners': ref_seed_owners()}
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['block']['free'] and all(x['ok'] for x in r['ref_seed_owners'].values()) else 1
    return {'step0': cmd_step0, 'collect': cmd_collect}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
