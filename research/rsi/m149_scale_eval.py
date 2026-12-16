#!/usr/bin/env python3
"""M149 (LONG, lane A): the scale test on the current best base -- EVALUATION driver, step 0 + CP1 (training: m149_long_scale.py).

Brief claude/taisei-rsi-worker-brief-20261216-c.md, lane A 1 (supervisor Cycle 106).
THIN WRAPPER over the pinned M144 driver (m144_frontier_map.py 8c1314b1..., which pins m139_hard_eval and fresh_eval_common).
Both arms are played by M139's ARM child (M112 harness + M104 stage observer + M112 learned-request layer + m121.install_comb);
ONLY the model differs:
  * REF = SHORT-143 (M143; sha of T-20261128-465 == state == runner manifest): at CP1 the committed M145 ARM episodes, not re-played.
  * ARM = SCALE-179 = SHORT-143 + indices 144..179 (m149_long_scale.py segment 1; state == runner manifest).
CP1 (Bombs allowed, deterministic, wall mask on, 20k; 3 lineages x 32 seeds = 96 episodes per row; the committed M145 seeds on
  purpose, paired): S3H 169200-169231, S4H 169300-169331, S3L 180200-180231. REF clears 51 + 39 + 32 = 122 of 288.
MEASURES. Value = cap if cleared else alive frames. D = ARM - REF genuine clears. R = mean over the rows of (ARM mean value / REF
  mean value).
CRITERIA (brief, verbatim in substance).
  CP1: PASS iff D >= +8 AND R >= 1.02 AND every reported clear genuine. FALSIFIED (final) iff D <= -8 OR R < 0.97. Anything else, or any
    integrity failure -> END, wake the supervisor. A PASS does NOT open CP2 by itself: wake the supervisor.
  CP2 (index-215 model vs SHORT-143, both arms, seeds 179000-179999, nine rows x 16 seeds x 3 lineages = 432 pairs) = final: SUPPORTED iff
    D >= +18 AND R >= 1.03 AND every clear genuine AND the lowest-seed ARM clear of each row with a clear replays digest-equal. FALSIFIED
    iff D <= 0 or R < 1.00. Else INDETERMINATE. S6E first capability (separate) iff >= 3/48. Rule and seeds are fixed and tested here; the
    CP2 runner is written when the supervisor opens CP2, because its stack depends on M148's preregistered consequence rule.
STEP 0 (eval part, <= 100,000): pins; REF gates; M145 evidence manifest; seed scan of 176000-178399, 175910-175929, 179000-179999; the CP1
  seeds' committed hits belong only to the tasks named in SEED_OWNERS; REF recount 51 / 39 / 32 of 96; REF identity = committed M145
  S3H 48600 / 169200; one REF pipeline (48600, S3L 175910) + open-loop replay.
BUDGET of M149: <= 25M decisions, hard 29M. CP1 = 9 shards of 32 episodes, stop = the shard's own worst case; jobs <= 330 min. An episode cut
  by a stop makes the checkpoint INCOMPLETE, never silently shorter.
Modes: episode / replay (children), step0 / m149-eval-checks, m149-cp1 (runner entry, --shard i), shard-stops, collect, recompute,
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
        raise SystemExit('M149: the pinned m144_frontier_map.py differs')


check_pins()
import m149_long_scale as tr  # noqa: E402  (training driver: model gates, train integrity; pins m143)
import m144_frontier_map as m144  # noqa: E402  (pinned; pins m139_hard_eval and fresh_eval_common itself)

fec, e9 = m144.fec, m144.e9
m112, m115, m136, m104 = m144.m112, m144.m115, m144.m136, m144.m104
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M149', tr.PREREG_MARK, 'M149 CP1', 'M149 Amendment A'
OUT_DIR, RESULTS, PARENTS, BOMB = tr.OUT_DIR, m144.RESULTS, list(m144.PARENTS), m144.BOMB
REF, ARM, WHO = m144.REF, m144.ARM, m144.WHO
ROWS = GROUPS = ('s3h', 's4h', 's3l')
STAGES = {g: m144.STAGES[g] for g in ROWS}                          # the seeds of M144 CP1 / M145
N_SEEDS = m144.N_SEEDS
PIPE = {'s3l': 175910}
SCAN_BLOCKS = ((176000, 178399), (175910, 175929), (179000, 179999))
SCAN_BLOCK, LANE_A = SCAN_BLOCKS[0], (170000, 179999)
USED = [(104000, 109999), (120000, 174999), (175990, 175999), (180000, 181999), (183000, 184999), (42152, 42167), (43000, 43099)]
ARM_PREFIX, REF_PREFIX = 'm149_scale179stack_of_', 'm145_short143stack_of_'
REF_TASK, REF_CP, REF_DIR = 'M145', 'cp1', HERE / 'evidence' / 'm145_short_fresh_20261216'
REF_CLEARS = {'s3h': 51, 's4h': 39, 's3l': 32}                      # T-20261128-479 / brief
# the CP1 seeds are replayed on purpose: first player, and the later tasks that replay them by design (M146 = lane B's CP1)
SEED_OWNERS = {'s3h': {'M141', 'M144', 'M145', 'M146', 'M148'}, 's4h': {'M141', 'M144', 'M145', 'M148'},
               's3l': {'M142', 'M144', 'M145', 'M146', 'M148'}}
P0 = 48600
CHECKS_LIMIT, SHARDS = 100_000, 9
BUDGET, TOTAL_HARD_STOP = 25_000_000, 29_000_000
JOBS = {'cp1': 'm149-cp1-20261216'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-16-c)
CP1_D, CP1_R, CP1_FALS_D, CP1_FALS_R = 8, Fraction(102, 100), -8, Fraction(97, 100)
CP2_D, CP2_R, CP2_FALS_R, S6E_FIRST = 18, Fraction(103, 100), Fraction(1), 3
CP2_ROWS = ('s3h', 's4h', 's3l', 's4l', 's2h', 's2l', 's5e', 's5n', 's6e')
CP2_SD = {'s3h': (3, 3, 20_000), 's4h': (4, 3, 20_000), 's3l': (3, 4, 20_000), 's4l': (4, 4, 20_000), 's2h': (2, 3, 20_000),
          's2l': (2, 4, 20_000), 's5e': (5, 1, 30_000), 's5n': (5, 2, 30_000), 's6e': (6, 1, 30_000)}
CP2_SEEDS = {g: list(range(179000 + 100 * i, 179016 + 100 * i)) for i, g in enumerate(CP2_ROWS)}


def cand(p, who):
    return {REF: f'{REF_PREFIX}{p}', ARM: f'{ARM_PREFIX}{p}'}[who]


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]
IDENTITIES = {'ref_s3h': (cand(P0, REF), *STAGES['s3h'][:2], 169200, REF_DIR / REF_CP / 's3h' / cand(P0, REF) / BOMB / '169200')}
lineage_of = e9.lineage_of


def who_of_arm(c):
    for w, pre in ((ARM, ARM_PREFIX), (REF, REF_PREFIX)):
        if str(c).startswith(pre):
            return w
    raise ValueError(f'not an M149 candidate: {c}')


def model_path(c):
    p = lineage_of(c)
    return tr.model_file(p, 1) if who_of_arm(c) == ARM else tr.short_dir(p) / f'cp1_model_phase{tr.SHORT_HI}.pt'


def committed_model_sha(c):
    p = lineage_of(c)
    if who_of_arm(c) == ARM:
        return tr.committed_sha(p, 1)
    h = tr._gated_sha(model_path(c), tr.SHORT_HI)
    return h if h == tr.SHORT_SHA[p] else None


def epw(g):
    return e9.EPW[STAGES[g][2]]


# ------------------------------------------------------------------ pure rules (tested)
def cp1_rule(v, c, all_genuine, integrity=True):
    """v = {row: {who: [values]}}, c = {row: {who: genuine clears}}."""
    m = m144.measures(v, c, ROWS)
    if not integrity or not all_genuine:
        o = 'INTEGRITY_STOP'
    elif m['D'] <= CP1_FALS_D or m['R'] < CP1_FALS_R:
        o = 'FALSIFIED'
    elif m['D'] >= CP1_D and m['R'] >= CP1_R:
        o = 'PASS'
    else:
        o = 'BORDERLINE'
    return {**m, 'verdict': o, 'opens_cp2': False, 'all_reported_clears_genuine': bool(all_genuine), 'integrity_ok': bool(integrity),
            'thresholds': {'D': CP1_D, 'R': CP1_R, 'falsified': 'D <= -8 or R < 0.97'}}


def cp2_rule(v, c, all_genuine, replays_ok):
    m = m144.measures(v, c, CP2_ROWS)
    cond = {'D': m['D'] >= CP2_D, 'R': m['R'] >= CP2_R, 'all_clears_genuine': bool(all_genuine),
            'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= 0 or m['R'] < CP2_FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    s6 = int(c['s6e'][ARM])
    return {**m, 'conditions': cond, 'verdict': o, 'thresholds': {'D': CP2_D, 'R': CP2_R, 'falsified': 'D <= 0 or R < 1'},
            's6e_first_capability': {'genuine_clears_of_48': s6, 'verdict': 'SUPPORTED' if s6 >= S6E_FIRST else 'NOT_SUPPORTED'}}


# ------------------------------------------------------------------ queue and budget (tested)
def run_specs():
    """Seed-major, the row / lineage order rotated by the seed index: each of the nine shards gets an even mix."""
    per = [(g, p) for g in ROWS for p in PARENTS]
    out = []
    for i in range(N_SEEDS):
        for k in range(len(per)):
            g, p = per[(i + k) % len(per)]
            out.append((g, cand(p, ARM), STAGES[g][0], STAGES[g][1], STAGES[g][3][i], False, epw(g)))
    return out


def shard_worst(i):
    return sum(s[-1] for s in fec.shard_of(run_specs(), i, SHARDS))


def used_before(out_dir):
    """Decisions charged before CP1: every step-0 record + both segments as far as reported (segment 2 in flight = its worst case)."""
    o = pathlib.Path(out_dir)
    n = sum(sum(json.loads(f.read_text())['charged'].values()) for f in sorted((o / 'checks').glob('*/budget.json')))
    for s in tr.SEGMENTS:
        f = o / 'train' / f'seg{s}.json'
        n += int(json.loads(f.read_text())['decisions']) if f.exists() else len(PARENTS) * tr.TRAIN_JOB_STOP
    return n


def shard_stops(used):
    stops = {i: shard_worst(i) for i in range(SHARDS)}
    total = int(used) + sum(stops.values())
    return {'ok': total <= TOTAL_HARD_STOP, 'stops': stops, 'used': int(used), 'total_if_all_stop': total}


# ------------------------------------------------------------------ gates (tested)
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
    return m112.prereg_id(evs) is not None and w == ARM and seed in STAGES[g][3]


NOT_SEED = {('T-20261128-403', 179331): 'checks_decisions'}          # a decision count, checked to be exactly that metric


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_A, USED, TASK_ID, m112._events(), NOT_SEED) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


def ref_seed_owners():
    """Every evidence / fan-out file that holds a CP1 seed under a seed-named key must belong, by name, to SEED_OWNERS[row]."""
    import m72_s1_pickup_ppo as m72
    vals = [('evidence/' + f, v) for f, v in m72.evidence_seed_values(skip_prefix='m149_')[0]]
    vals += [('results/' + f, v) for f, v in m72.evidence_seed_values(root=RESULTS, skip_prefix='m149-')[0]]
    out = {}
    for g in ROWS:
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
    """Point M139's eval driver (hence M112's module names) at M149, after M144's own import-time bind."""
    missing = [k for k in REBIND if not hasattr(e9, k)]
    if missing:
        raise SystemExit(f'M149: names not in m139_hard_eval: {missing}')
    for k, v in REBIND.items():
        setattr(e9, k, v)
    return e9.bind()


bind()


# ------------------------------------------------------------------ runner
def cmd_runner(a):
    m93 = m112.apply(ROWS[0], 'cp1')
    if m112.prereg_id(m112._events()) is None or not tr.checks_passed() or not tr.segment1_passed():
        sys.exit('M149 CP1 needs its preregistration, passing step-0 checks and the passing segment-1 integrity report')
    if any(committed_model_sha(cand(p, ARM)) is None for p in PARENTS):
        sys.exit('model not committed')
    if int(a.hard_stop) > shard_worst(a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, fec.shard_of(run_specs(), a.shard, SHARDS), 'cp1', int(a.shard))


# ------------------------------------------------------------------ load (M144's loader and integrity checks)
def load_own(out_dir, cp, g, who, parents=PARENTS, seeds=None):
    eps = m144._load(out_dir, cp, g, TASK_ID, [cand(p, who) for p in parents], STAGES[g][3] if seeds is None else seeds)
    return None if eps is None else m144._tag(eps, who, m144.COMB, {p: committed_model_sha(cand(p, who)) for p in parents})


_REF_MANIFEST = {}


def ref_manifest_ok():
    """M145's evidence episodes == its committed SHA256SUMS (cp1/)."""
    if 'ok' not in _REF_MANIFEST:
        rows = [x.partition('  ') for x in (REF_DIR / 'SHA256SUMS').read_text().splitlines()]
        rows = [(h, rel) for h, _, rel in rows if rel.startswith('cp1/')]
        _REF_MANIFEST.update(files=len(rows), bad=[rel for h, rel in rows if fec.sha256(REF_DIR / rel) != h][:5])
        _REF_MANIFEST['ok'] = len(rows) > 3_000 and not _REF_MANIFEST['bad']
    return _REF_MANIFEST


def load_ref(g):
    """The committed M145 ARM (= SHORT-143) episodes of one row."""
    if not ref_manifest_ok()['ok']:
        raise RuntimeError(f'M145 evidence manifest: {_REF_MANIFEST}')
    return m144._tag(m144._load(REF_DIR, REF_CP, g, REF_TASK, [cand(p, REF) for p in PARENTS], STAGES[g][3]), REF, m144.COMB,
                     tr.SHORT_SHA)


# ------------------------------------------------------------------ compute
def compute(out_dir):
    out_dir = pathlib.Path(out_dir)
    rep, v, c, pr, boot, gen, stage_ok = {}, {}, {}, {}, {}, True, True
    for g in ROWS:
        arm = load_own(out_dir, 'cp1', g, ARM)
        if arm is None:
            return {'verdict': 'INCOMPLETE'}
        by = {REF: load_ref(g), ARM: arm}
        rep[g] = {w: m144.report(x, g) for w, x in by.items()}
        o = {w: m144.outcomes(x, g) for w, x in by.items()}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in by}
        v[g] = {w: [o[w][k][1] for k in sorted(o[w])] for w in by}
        gen = gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in by)
        stage_ok = stage_ok and all(rep[g][w]['all_episodes_stage_ok'] for w in by)
        pr[g] = m144.paired(o[ARM], o[REF])
        boot[g] = {x: sum(int(o[ARM][(p, x)][0]) - int(o[REF][(p, x)][0]) for p in PARENTS) for x in STAGES[g][3]}
    t = json.loads((out_dir / 'train' / 'seg1.json').read_text())
    shas = {p: x['model_sha'] for p, x in t['per_lineage'].items()}
    ok = bool(t['pass'] and stage_ok and all(x is not None and x == committed_model_sha(cand(int(p), ARM)) for p, x in shas.items()))
    out = {'report': rep, 'genuine_clears': c, 'seed_paired': pr, 'all_reported_clears_genuine': gen,
           'all_episodes_stage_ok': stage_ok, 'train_integrity': {'pass': t['pass'], 'model_sha': shas},
           'D_seed_cluster_bootstrap95_report_only': m144.cluster_bootstrap(boot, seed=149), 'rule': cp1_rule(v, c, gen, ok)}
    out['verdict'] = out['rule']['verdict']
    b = out_dir / 'cp1' / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def cmd_collect(a):
    """Committed runner outputs (manifests checked) -> OUT_DIR/cp1; write cp1.json."""
    m112.apply(ROWS[0], 'cp1')
    od = pathlib.Path(a.out_dir)
    _, runners = fec.collect_outputs(pathlib.Path(a.results_dir) / JOBS['cp1'], 'cp1', od / 'cp1')
    res = compute(od)
    res.update(runners=runners)
    (od / 'cp1.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'genuine_clears', 'seed_paired', 'decisions',
                                              'D_seed_cluster_bootstrap95_report_only')}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def ref_recount():
    out = {}
    for g in ROWS:
        eps = load_ref(g)
        m112.apply(g, 'cp1')
        r = m112.arm_report(eps, g)
        out[g] = {'episodes': len(eps), 'genuine_clears': r['genuine_clears'], 'reported_clears': r['reported_clears'],
                  'per_lineage': r['per_lineage_genuine_clears'], 'mean_value': r['mean_value']}
    return out


def cmd_step0(a):
    m93 = m112.apply(ROWS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks' / 'eval' if a.mode == 'step0' else pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    refs = [cand(p, REF) for p in PARENTS]
    res = {'pins': {f: fec.sha256(HERE / f) for f in ['m144_frontier_map.py', *m144.PINS, *e9.PIN_PREFIX, *e9.FULL_PINS]},
           'driver': {f: fec.sha256(HERE / f) for f in (pathlib.Path(__file__).name, 'm149_long_scale.py')},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'library_sha256': fec.sha256(a.library),
           'models': {c: {'sha256': fec.sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in refs},
           'ref_manifest': dict(ref_manifest_ok()), 'ref_recount': ref_recount(), 'seed_scan': seed_scan(),
           'ref_seed_owners': ref_seed_owners()}
    res['static'] = {
        'models': all(x['committed'] is not None and x['sha256'] == x['committed'] for x in res['models'].values()),
        'ref_manifest': res['ref_manifest']['ok'],
        'ref_recount': {g: r['genuine_clears'] for g, r in res['ref_recount'].items()} == REF_CLEARS
        and all(r['episodes'] == 96 and r['reported_clears'] == r['genuine_clears'] for r in res['ref_recount'].values()),
        'seed_blocks_free': res['seed_scan']['free'], 'ref_seed_owners': all(x['ok'] for x in res['ref_seed_owners'].values())}

    def save():
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    save()
    print(json.dumps({k: res[k] for k in ('static', 'ref_recount', 'ref_seed_owners', 'seed_scan')}, default=str), flush=True)
    if not all(res['static'].values()):
        sys.exit(f"M149 static checks failed: {res['static']}")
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


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return e9.cmd_episode(argv)                       # M139's ARM child on the rebound names (both arms)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name in ('m149-cp1', 'm149-eval-checks'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        if name == 'm149-cp1':
            s.add_argument('--shard', type=int, required=True)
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
    if a.mode == 'm149-cp1':
        return cmd_runner(a)
    if a.mode == 'shard-stops':
        r = shard_stops(used_before(a.out_dir))
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    if a.mode == 'recompute':
        r, prev = compute(a.out_dir), json.loads((pathlib.Path(a.out_dir) / 'cp1.json').read_text())
        same = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), default=str, sort_keys=True)
                   for k in ('rule', 'genuine_clears', 'seed_paired'))
        print(json.dumps({'verdict': r.get('verdict'), 'cp1_reproduced': same}))
        return 0 if same else 1
    if a.mode == 'seed-scan':
        r = {'block': seed_scan(), 'ref_seed_owners': ref_seed_owners()}
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['block']['free'] and all(x['ok'] for x in r['ref_seed_owners'].values()) else 1
    return {'step0': cmd_step0, 'm149-eval-checks': cmd_step0, 'collect': cmd_collect}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
