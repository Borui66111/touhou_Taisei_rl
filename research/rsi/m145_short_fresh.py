#!/usr/bin/env python3
"""M145 (lane A, eval only, single run): is SHORT-143 (M143) a better base than LATEH-125 (M139) on fresh seeds?

Brief claude/taisei-rsi-worker-brief-20261216.md, lane A 2 (supervisor Cycle 104).
H145: SHORT-143 (LATEH-125 + 18 more phases, 10k caps) in the M121 ARM stack clears more than LATEH-125 in the same stack on
S3H + S4H + S4N + S3L.

THIN WRAPPER over the pinned M144 driver (m144_frontier_map.py 8c1314b1..., which pins m139_hard_eval and fresh_eval_common) and
the M143 training module's model gate (m143_long_caps.py c87b3672...). Only the model differs between the arms:
  * ARM = SHORT-143 = fanout/results/m143-train-20261215/train-short-<L>/.../cp1_model_phase143.pt, played by M139's ARM child
    (M112 harness + M104 stage observer + M112 learned-request layer + m121.install_comb), the child of M143 CP1 SHORT.
  * REF = the committed M144 CP1 ARM episodes (LATEH-125, T-20261128-468): nothing is re-played except one step-0 identity.
ROWS (Bombs allowed, deterministic, wall mask on, 20k; 3 lineages x 32 seeds = 96 episodes per arm and row; the REF seeds on
  purpose, paired): S3H 169200-169231, S4H 169300-169331, S4N 168000-168031, S3L 180200-180231. Pipelines 175990 / 175991
  (block 175990-175999 scanned first). No dev seed, no sealed seed.
STEP 0 (<= 200,000): pins; model gates; seed scan of the pipeline block; the REF seeds' committed hits belong only to the task
  that first played them and to M144; REF recount 44 / 37 / 77 / 17 of 96; ARM identity = committed M143 CP1 SHORT S3H 48600 /
  174300; REF identity = committed M144 CP1 S4H 48600 / 169300; ARM pipelines (48600) on S4N and S3L + open-loop replays.
CRITERIA (brief, verbatim in substance). Value = cap if cleared else alive frames; D = ARM - REF genuine clears; R = mean over
  the four rows of (ARM mean value / REF mean value).
  SUPPORTED iff D >= +20 of 384 AND R >= 1.04 AND every reported clear genuine AND the lowest-seed ARM clear of each row with a
  clear replays digest-equal. FALSIFIED iff D <= 0 OR R < 1.00. Else INDETERMINATE.
  Row claims (separate): new holder iff row D >= +10 of 96 AND row ratio >= 1.03; old holder stays iff D <= -10; else tied.
BUDGET: <= 6M decisions, hard 8M. 12 shards of 32 episodes, stop = the shard's own worst case; jobs <= 330 min. An episode cut
  by a stop makes the task INCOMPLETE, never silently shorter.
Modes: episode / replay (children), step0, m145-cp1 (runner entry, --shard i), shard-stops, collect, recompute, seed-scan.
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
PINS = {'m144_frontier_map.py': '8c1314b13c1843e844b6043caa179fd47c35cd3f531d29095feaae68497c515f',
        'm143_long_caps.py': 'c87b36724364e1e425a74ba3a06721b69b2cdbf62d0218110359d30d71a87ab0'}


def check_pins():
    for f, h in PINS.items():
        if hashlib.sha256((HERE / f).read_bytes()).hexdigest() != h:
            raise SystemExit(f'M145: the pinned {f} differs')


check_pins()
import m143_long_caps as tr  # noqa: E402  (pinned; model gate of the SHORT arm)
import m144_frontier_map as m144  # noqa: E402  (pinned; pins m139_hard_eval and fresh_eval_common itself)

fec, e9 = m144.fec, m144.e9
m112, m115, m136, m104 = m144.m112, m144.m115, m144.m136, m144.m104
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M145', 'M145 preregistration', 'M145 CP1', 'M145 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm145_short_fresh_20261216'
RESULTS, PARENTS, BOMB = m144.RESULTS, list(m144.PARENTS), m144.BOMB
REF, ARM, WHO = m144.REF, m144.ARM, m144.WHO
ROWS = GROUPS = m144.CP1_ROWS                                                 # s3h, s4h, s4n, s3l
STAGES = {g: m144.STAGES[g] for g in ROWS}
N_SEEDS = m144.N_SEEDS
PIPE = {'s4n': 175990, 's3l': 175991}
SCAN_BLOCK, LANE_A = (175990, 175999), (170000, 179999)
USED = [(104000, 109999), (120000, 174999), (180000, 181999), (42152, 42167), (43000, 43099)]
ARM_PREFIX, REF_PREFIX = 'm145_short143stack_of_', m144.ARM_PREFIX
REF_JOB, REF_TASK, REF_CP = 'm144-cp1-20261216', 'M144', 'cp1'
REF_CLEARS = {'s3h': 44, 's4h': 37, 's4n': 77, 's3l': 17}                     # T-20261128-468 / brief
SEED_OWNERS = {g: {m144.REF_SRC[g][1], REF_TASK} for g in ROWS}               # the first player of the seeds and M144
SHORT_SHA = {48500: '130a2459d541f04322b915b3db9866bfbc91fd28617680248eff5b0a1d383c8a',
             48600: 'bb66f088a85faed751b900f15518f1c68f3e17562f56a8b09b31da50486d3247',
             48700: '3b504f8dc4dd221bf0497f88a96f69d1a867d2dd9a86c638edd5394d9d2c56dc'}
P0 = 48600
CHECKS_LIMIT, SHARDS = 200_000, 12
BUDGET, TOTAL_HARD_STOP = 6_000_000, 8_000_000
JOBS = {'cp1': 'm145-cp1-20261216'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-16)
SUP_D, SUP_R, FALS_R = 20, Fraction(104, 100), Fraction(1)


def cand(p, who):
    return {REF: f'{REF_PREFIX}{p}', ARM: f'{ARM_PREFIX}{p}'}[who]


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]
ID_DIRS = {'arm_s3h': RESULTS / 'm143-cp1-20261215' / f'cp1-short-{P0}', 'ref_s4h': RESULTS / REF_JOB / 'cp1-s4'}
IDENTITIES = {'arm_s3h': (cand(P0, ARM), *STAGES['s3h'][:2], 174300,
                          ID_DIRS['arm_s3h'] / 'cp1' / 's3h' / f'm143_shortstack_of_{P0}' / BOMB / '174300'),
              'ref_s4h': (cand(P0, REF), *STAGES['s4h'][:2], 169300,
                          ID_DIRS['ref_s4h'] / 'cp1' / 's4h' / cand(P0, REF) / BOMB / '169300')}
lineage_of = e9.lineage_of


def who_of_arm(c):
    for w, pre in ((ARM, ARM_PREFIX), (REF, REF_PREFIX)):
        if str(c).startswith(pre):
            return w
    raise ValueError(f'not an M145 candidate: {c}')


def model_path(c):
    return tr.model_file(lineage_of(c), tr.SHORT) if who_of_arm(c) == ARM else m144.model_path(c)


def committed_model_sha(c):
    if who_of_arm(c) == REF:
        return m144.committed_model_sha(c)
    h = tr.committed_sha(lineage_of(c), tr.SHORT)
    return h if h == SHORT_SHA[lineage_of(c)] else None


def epw(g):
    return e9.EPW[STAGES[g][2]]


# ------------------------------------------------------------------ pure rules (tested)
def final_rule(v, c, all_genuine, replays_ok):
    """v = {row: {who: [values]}}, c = {row: {who: genuine clears}}."""
    m = m144.measures(v, c, ROWS)
    cond = {'D': m['D'] >= SUP_D, 'R': m['R'] >= SUP_R, 'all_clears_genuine': bool(all_genuine),
            'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= 0 or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    claims = {g: m144.row_claim(m['row_D'][g], m['row_ratios'][g]) for g in ROWS}
    return {**m, 'conditions': cond, 'verdict': o, 'row_claims': claims,
            'base_of_next_training_task': 'SHORT-143' if o == 'SUPPORTED' else 'LATEH-125',
            'thresholds': {'D': SUP_D, 'R': SUP_R, 'falsified': 'D <= 0 or R < 1'}}


# ------------------------------------------------------------------ queue and budget (tested)
def run_specs():
    """M144 CP1's queue with the ARM's model: same order, hence the same rows / lineages / seeds in every shard."""
    per = [(g, p) for g in ROWS for p in PARENTS]
    out = []
    for i in range(N_SEEDS):
        for k in range(len(per)):
            g, p = per[(i + k) % len(per)]
            out.append((g, cand(p, ARM), STAGES[g][0], STAGES[g][1], STAGES[g][3][i], False, epw(g)))
    return out


def shard_worst(i):
    return sum(s[-1] for s in fec.shard_of(run_specs(), i, SHARDS))


def shard_stops(used):
    reserve = sum(epw(g) for g in ROWS)
    stops = {i: shard_worst(i) for i in range(SHARDS)}
    total = int(used) + sum(stops.values()) + reserve
    return {'ok': total <= TOTAL_HARD_STOP, 'stops': stops, 'used': int(used), 'replay_reserve': reserve,
            'total_if_all_stop': total}


# ------------------------------------------------------------------ gates (tested)
def seed_allowed(a, events=None):
    seed, g = int(a.seed), e9.group_of_sd(a.stage, a.difficulty)
    if seed in m144.SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or g not in ROWS:
        return False
    w = who_of_arm(a.cand)
    if a.identity:
        return any((a.cand, int(a.stage), int(a.difficulty), seed) == v[:4] for v in IDENTITIES.values()) and not a.check
    if a.check:
        return seed == PIPE.get(g) and w == ARM and lineage_of(a.cand) == P0
    evs = m112._events() if events is None else events
    return m112.prereg_id(evs) is not None and w == ARM and seed in STAGES[g][3]


def seed_scan():
    return fec.seed_scan(SCAN_BLOCK, LANE_A, USED, TASK_ID, m112._events())


def ref_seed_owners():
    """The ARM plays the committed REF seeds on purpose. Every evidence / fan-out file that holds one of them under a
    seed-named key must belong, by name, to the task that first played the row's seeds or to M144."""
    import m72_s1_pickup_ppo as m72
    vals = [('evidence/' + f, v) for f, v in m72.evidence_seed_values(skip_prefix='m145_')[0]]
    vals += [('results/' + f, v) for f, v in m72.evidence_seed_values(root=RESULTS, skip_prefix='m145-')[0]]
    out = {}
    for g in ROWS:
        sd, by = set(STAGES[g][3]), {}
        for f, v in vals:
            if v in sd:
                t = f.split('/')[1][:4].upper()
                by[t] = by.get(t, 0) + 1
        out[g] = {'excused_tasks': sorted(SEED_OWNERS[g]), 'hits_by_task': by, 'ok': set(by) == SEED_OWNERS[g]}
    return out


# ------------------------------------------------------------------ binding
REBIND = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR,
              STAGES=STAGES, GROUPS=GROUPS, PIPE=PIPE, PIPELINE_SEEDS=sorted(PIPE.values()), SCAN_BLOCK=SCAN_BLOCK,
              LANE_A=LANE_A, USED=USED, IDENTITIES=IDENTITIES, CHECKS_LIMIT=CHECKS_LIMIT, CP1_JOB_WORST=0, CP1_JOB_STOP=0,
              CP2_JOB_LINE=0, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME, WHO=WHO,
              ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path,
              committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan)


def bind():
    """Point M139's eval driver (hence M112's module names) at M145, after M144's own import-time bind."""
    missing = [k for k in REBIND if not hasattr(e9, k)]
    if missing:
        raise SystemExit(f'M145: names not in m139_hard_eval: {missing}')
    for k, v in REBIND.items():
        setattr(e9, k, v)
    return e9.bind()


bind()


# ------------------------------------------------------------------ runner
def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


def cmd_runner(a):
    m93 = m112.apply(ROWS[0], 'cp1')
    if m112.prereg_id(m112._events()) is None or not checks_passed():
        sys.exit('M145 needs its preregistration and passing step-0 checks')
    if any(committed_model_sha(cand(p, ARM)) is None for p in PARENTS):
        sys.exit('model not committed')
    if int(a.hard_stop) > shard_worst(a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, fec.shard_of(run_specs(), a.shard, SHARDS), 'cp1', int(a.shard))


# ------------------------------------------------------------------ load (M144's loader and integrity checks)
def load_arm(out_dir, cp, g, parents=PARENTS, seeds=None):
    eps = m144._load(out_dir, cp, g, TASK_ID, [cand(p, ARM) for p in parents], STAGES[g][3] if seeds is None else seeds)
    return None if eps is None else m144._tag(eps, ARM, m144.COMB, SHORT_SHA)


_MANIFEST_OK = set()


def load_ref(g, results=RESULTS):
    """The committed M144 CP1 ARM episodes of one row, each from the one runner shard that delivered it (manifest checked)."""
    out, dirs = [], sorted(x for x in (pathlib.Path(results) / REF_JOB).iterdir() if x.is_dir())
    for p in PARENTS:
        c, got = cand(p, REF), {}
        for d in dirs:
            for x in STAGES[g][3]:
                if (d / REF_CP / g / c / BOMB / f'{x}.json').exists():
                    if x in got:
                        raise RuntimeError(f'{REF_TASK} {g} {c} {x} delivered twice')
                    got[x] = d
        if sorted(got) != sorted(STAGES[g][3]):
            raise RuntimeError(f'{REF_TASK} REF episodes missing: {g} {c}')
        for d in sorted(set(got.values())):
            if d not in _MANIFEST_OK:
                bad = m115.check_manifest(d)
                if bad:
                    raise RuntimeError(f'{REF_TASK} manifest mismatch in {d}: {bad[:3]}')
                _MANIFEST_OK.add(d)
            out += m144._load(d, REF_CP, g, REF_TASK, [c], [x for x in STAGES[g][3] if got[x] == d])
    return m144._tag(out, REF, m144.COMB, m144.LATEH_SHA)


# ------------------------------------------------------------------ compute
def _replay(out_dir, g, low):
    f = pathlib.Path(out_dir) / f'replay_{ARM}_{g}' / 'replay.json'
    j = json.loads(f.read_text()) if f.exists() else None
    ok = bool(j and j.get('pass') and j.get('digest_equal') and low is not None
              and [int(j['seed']), lineage_of(j['cand'])] == low and who_of_arm(j['cand']) == ARM)
    return {'lowest_clear': low, 'replayed': j is not None, 'steps': None if j is None else j['steps'],
            'ok': ok if low is not None else True}


def compute(out_dir):
    out_dir = pathlib.Path(out_dir)
    rep, v, c, pr, boot, gen, stage_ok = {}, {}, {}, {}, {}, True, True
    for g in ROWS:
        arm = load_arm(out_dir, 'cp1', g)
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
    rr = {g: _replay(out_dir, g, rep[g][ARM]['lowest_clear']) for g in ROWS}
    out = {'report': rep, 'genuine_clears': c, 'seed_paired': pr, 'all_reported_clears_genuine': gen,
           'all_episodes_stage_ok': stage_ok, 'replays': rr,
           'D_seed_cluster_bootstrap95_report_only': m144.cluster_bootstrap(boot, seed=145),
           'rule': final_rule(v, c, gen and stage_ok, all(x['ok'] for x in rr.values()))}
    out['verdict'] = out['rule']['verdict']
    b = out_dir / 'cp1' / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def cmd_collect(a):
    """Committed runner outputs (manifests checked) -> OUT_DIR/cp1; replay the lowest-seed genuine ARM clear of every row with a
    clear in a fresh process; write cp1.json."""
    m93, od = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    _, runners = fec.collect_outputs(pathlib.Path(a.results_dir) / JOBS['cp1'], 'cp1', od / 'cp1')
    r0 = compute(od)
    if 'replays' not in r0:
        sys.exit('M145 episodes incomplete')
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
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'genuine_clears', 'seed_paired', 'decisions', 'replays',
                                              'replay_decisions', 'D_seed_cluster_bootstrap95_report_only')},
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
                  'per_lineage': r['per_lineage_genuine_clears'], 'mean_value': r['mean_value']}
    return out


def cmd_step0(a):
    m93 = m112.apply(ROWS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': {f: fec.sha256(HERE / f) for f in [*PINS, *m144.PINS, *e9.PIN_PREFIX, *e9.FULL_PINS]},
           'driver': {pathlib.Path(__file__).name: fec.sha256(__file__)},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'library_sha256': fec.sha256(a.library),
           'models': {c: {'sha256': fec.sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in ALL_CANDS},
           'identity_manifests_ok': {k: not m115.check_manifest(d) for k, d in ID_DIRS.items()},
           'ref_recount': ref_recount(), 'seed_scan': seed_scan(), 'ref_seed_owners': ref_seed_owners()}
    res['static'] = {
        'models': all(x['committed'] is not None and x['sha256'] == x['committed'] for x in res['models'].values()),
        'identity_manifests': all(res['identity_manifests_ok'].values()),
        'ref_recount': {g: r['genuine_clears'] for g, r in res['ref_recount'].items()} == REF_CLEARS
        and all(r['episodes'] == 96 and r['reported_clears'] == r['genuine_clears'] for r in res['ref_recount'].values()),
        'seed_block_free': res['seed_scan']['free'], 'ref_seed_owners': all(x['ok'] for x in res['ref_seed_owners'].values())}

    def save():
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    save()
    print(json.dumps({k: res[k] for k in ('static', 'ref_recount', 'ref_seed_owners', 'seed_scan')}, default=str), flush=True)
    if not all(res['static'].values()):
        sys.exit(f"M145 static checks failed: {res['static']}")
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
        eq = m136.k2_identity_compare(ident[k], v[4])
        e = json.loads(pathlib.Path(f'{ident[k]}.json').read_text())
        res['identity'][k] = {'ref': str(v[4].relative_to(HERE)), 'equal': eq, 'pass': all(eq.values()),
                              'decisions': e['decisions'], 'cleared': bool(e['report'].get('cleared'))}
    for g, x in PIPE.items():
        ep = load_arm(out, 'pipeline', g, [P0], [x])[0]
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
        return e9.cmd_episode(argv)                       # M139's ARM child on the rebound names (it re-binds M112 itself)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    s = sub.add_parser('m145-cp1')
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
    if a.mode == 'm145-cp1':
        return cmd_runner(a)
    if a.mode == 'shard-stops':
        f = pathlib.Path(a.out_dir) / 'checks' / 'budget.json'
        r = shard_stops(sum(json.loads(f.read_text())['charged'].values()))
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
    return {'step0': cmd_step0, 'collect': cmd_collect}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
