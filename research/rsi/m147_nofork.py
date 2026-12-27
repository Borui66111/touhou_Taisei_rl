#!/usr/bin/env python3
"""M147 (lane B, eval only, single run): is it the comb fork or the model that loses Stage 2 Lunatic?

Brief claude/taisei-rsi-worker-brief-20261216-b.md, lane B 2 (supervisor Cycle 105).
On S2L / S4L / S2H, M144 changed two things at once, the model and the comb fork. Three of the four cells of the 2 x 2 exist for a
decision; this task plays the missing one: LATEH-125 WITHOUT the comb fork, the stack it was trained in.
H147: LATEH-125 in the plain stack (v1 fork, exactly B89-COMBO's M112 child with only the model swapped; NOFORK) beats B89-COMBO on
S2L + S4L + S2H.

THIN WRAPPER over the pinned M144 driver (m144_frontier_map.py 8c1314b1..., which pins m139_hard_eval and fresh_eval_common).
  * NOFORK = LATEH-125 (M139's committed sha AND T-20261128-456) played by M144's REF child = M139's ARM child without
    m121.install_comb (B89-COMBO's sequence, M136 K1);
  * B89 = the committed B89-COMBO episodes (M142 for S2L / S4L, M144 CP2 for S2H), COMB = the committed M144 ARM episodes (LATEH-125
    with the comb fork). Nothing committed is re-played except one step-0 identity.
ROWS (Bombs allowed, deterministic, wall mask on, 20k; 3 lineages x 32 seeds = 96 per row; the committed seeds on purpose, paired):
  S2L 180000-180031, S4L 180100-180131, S2H 181000-181031. Pipelines 183980 (S2L), 183981 (S4L), 183982 (S2H) of 183980-183985.
  No dev seed outside the step-0 identity; no sealed seed.
STEP 0 (<= 150,000): pins; model gates; seed scan of 183980-183985; the rows' committed seed hits belong only to the tasks named in
  SEED_OWNERS; recount B89 8 / 18 / 36 and COMB 7 / 20 / 40 of 96; B89 identity = committed M136 CP2 S2H 48600 / 42152; one NOFORK
  pipeline per row (48600) + open-loop replay.
CRITERIA (brief, verbatim in substance). Value = cap if cleared else alive frames; D = NOFORK - B89 genuine clears; R = mean of the
  three row ratios of mean value.
  SUPPORTED iff D >= +16 of 288 AND R >= 1.04 AND every clear genuine AND the lowest-seed clear of each row replays digest-equal.
  FALSIFIED iff D <= 0 or R < 1.00. Else INDETERMINATE.
  Cause claim on S2L (separate; mean-value ratios): fork iff NOFORK / COMB >= 1.15 AND NOFORK / B89 >= 0.92; model iff
  NOFORK / COMB <= 1.08 AND NOFORK / B89 <= 0.90; else unresolved.
BUDGET: <= 3.6M decisions, hard 4.5M. 6 shards of 48 episodes; stop = min(the shard's own worst case, an equal share of what is left of
  the hard budget); jobs <= 330 min. An episode cut by a stop makes the task INCOMPLETE, never silently shorter.
Modes: episode / replay (children), step0, m147-cp1 (runner entry, --shard i), shard-stops, collect, recompute, seed-scan.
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
        raise SystemExit('M147: the pinned m144_frontier_map.py differs')


check_pins()
import m144_frontier_map as m144  # noqa: E402  (pinned; pins m139_hard_eval and fresh_eval_common itself)

fec, e9 = m144.fec, m144.e9
m112, m115, m136, m104, m98 = m144.m112, m144.m115, m144.m136, m144.m104, m144.m98
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M147', 'M147 preregistration', 'M147 CP1', 'M147 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm147_nofork_20261216'
RESULTS, PARENTS, BOMB = m144.RESULTS, list(m144.PARENTS), m144.BOMB
REF, ARM, WHO, COMB = m144.REF, m144.ARM, m144.WHO, 'comb'          # REF = B89-COMBO, ARM = NOFORK; COMB = M144's ARM
ROWS = GROUPS = ('s2l', 's4l', 's2h')
STAGES = {g: m144.STAGES[g] for g in ROWS}
N_SEEDS = m144.N_SEEDS
PIPE = {'s2l': 183980, 's4l': 183981, 's2h': 183982}
SCAN_BLOCK, LANE_B = (183980, 183985), (183000, 184999)
USED = [(104000, 109999), (120000, 182999), (183000, 183599), (183990, 183999), (184000, 184423), (42152, 42167), (43000, 43099)]
ARM_PREFIX, REF_PREFIX = 'm147_lateh125nofork_of_', m144.B89_PREFIX
B89_CLEARS, COMB_CLEARS = {'s2l': 8, 's4l': 18, 's2h': 36}, {'s2l': 7, 's4l': 20, 's2h': 40}
SEED_OWNERS = {'s2l': {'M142', 'M144', 'M146'}, 's4l': {'M142', 'M144', 'M146'}, 's2h': {'M144', 'M146'}}
P0 = 48600
CHECKS_LIMIT, SHARDS = 150_000, 6
BUDGET, TOTAL_HARD_STOP = 3_600_000, 4_500_000
JOBS = {'cp1': 'm147-cp1-20261216'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-16-b)
SUP_D, SUP_R, FALS_R = 16, Fraction(104, 100), Fraction(1)
FORK_COMB, FORK_B89 = Fraction(115, 100), Fraction(92, 100)
MODEL_COMB, MODEL_B89 = Fraction(108, 100), Fraction(90, 100)


def cand(p, who):
    return {REF: f'{REF_PREFIX}{p}', ARM: f'{ARM_PREFIX}{p}'}[who]


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]
IDENTITIES = {'b89_s2h': (cand(P0, REF), *STAGES['s2h'][:2], 42152,
                          RESULTS / 'm136-cp2-20261214' / f'cp2-{P0}' / 'cp2' / 's2h' / cand(P0, REF) / BOMB / '42152')}
ID_DIR = RESULTS / 'm136-cp2-20261214' / f'cp2-{P0}'
lineage_of = e9.lineage_of


def who_of_arm(c):
    for w, pre in ((ARM, ARM_PREFIX), (REF, REF_PREFIX)):
        if str(c).startswith(pre):
            return w
    raise ValueError(f'not an M147 candidate: {c}')


def _m144_cand(c):
    """NOFORK uses LATEH-125 = the model of M144's ARM; REF = M144's B89-COMBO."""
    return m144.cand(lineage_of(c), who_of_arm(c))


def model_path(c):
    return m144.model_path(_m144_cand(c))


def committed_model_sha(c):
    return m144.committed_model_sha(_m144_cand(c))


def epw(g):
    return e9.EPW[STAGES[g][2]]


# ------------------------------------------------------------------ pure rules (tested)
def final_rule(v, c, all_genuine, replays_ok):
    """v = {row: {who: [values]}}, c = {row: {who: genuine clears}} with who = ARM (NOFORK) / REF (B89-COMBO)."""
    m = m144.measures(v, c, ROWS)
    cond = {'D': m['D'] >= SUP_D, 'R': m['R'] >= SUP_R, 'all_clears_genuine': bool(all_genuine),
            'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= 0 or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'conditions': cond, 'verdict': o, 'thresholds': {'D': SUP_D, 'R': SUP_R, 'falsified': 'D <= 0 or R < 1'}}


def cause_claim(nofork, comb, b89):
    """S2L values of the three cells -> fork / model / unresolved."""
    rc, rb = e9.ratio(nofork, comb), e9.ratio(nofork, b89)
    claim = 'fork' if rc >= FORK_COMB and rb >= FORK_B89 else 'model' if rc <= MODEL_COMB and rb <= MODEL_B89 else 'unresolved'
    return {'nofork_over_comb': rc, 'nofork_over_b89': rb, 'claim': claim}


# ------------------------------------------------------------------ queue and budget (tested)
def run_specs():
    per = [(g, p) for p in PARENTS for g in ROWS]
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
    if a.check:
        return seed == PIPE.get(g) and w == ARM and lineage_of(a.cand) == P0
    evs = m112._events() if events is None else events
    return m112.prereg_id(evs) is not None and w == ARM and seed in STAGES[g][3]


def seed_scan():
    """The six pipeline seeds lie in lane B's reserved block; M146 (same lane, same brief) names them only in its reservation, so its
    own events / files are excused like this task's."""
    evs = [e for e in m112._events() if not str(e.get('intervention', '')).startswith('M146')]
    return fec.seed_scan(SCAN_BLOCK, LANE_B, USED, TASK_ID, evs)


def ref_seed_owners():
    import m72_s1_pickup_ppo as m72
    vals = [('evidence/' + f, v) for f, v in m72.evidence_seed_values(skip_prefix='m147_')[0]]
    vals += [('results/' + f, v) for f, v in m72.evidence_seed_values(root=RESULTS, skip_prefix='m147-')[0]]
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
    """Point M139's eval driver (hence M112's module names) at M147, after M144's own import-time bind."""
    missing = [k for k in REBIND if not hasattr(e9, k)]
    if missing:
        raise SystemExit(f'M147: names not in m139_hard_eval: {missing}')
    for k, v in REBIND.items():
        setattr(e9, k, v)
    return e9.bind()


bind()


# ------------------------------------------------------------------ child
def cmd_episode(argv):
    """M144's REF child (B89-COMBO's sequence, no comb fork) for both candidates; only the model differs."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M147: no forced Bomb steps')
    who_of_arm(a.cand)
    bind()
    g = e9.group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M147: unknown row')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M147 episode: seed / model / gate refused')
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
        sys.exit('M147 needs its preregistration and passing step-0 checks')
    if int(a.hard_stop) > shard_worst(a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, fec.shard_of(run_specs(), a.shard, SHARDS), 'cp1', int(a.shard))


# ------------------------------------------------------------------ load (M144's loader and integrity checks)
def load_arm(out_dir, cp, g, parents=PARENTS, seeds=None):
    eps = m144._load(out_dir, cp, g, TASK_ID, [cand(p, ARM) for p in parents], STAGES[g][3] if seeds is None else seeds)
    return None if eps is None else m144._tag(eps, ARM, m144.B89, m144.LATEH_SHA)      # refuses any fork record


_M144_MANIFEST = {}


def m144_manifest_ok():
    if 'ok' not in _M144_MANIFEST:
        rows = [x.partition('  ') for x in (m144.OUT_DIR / 'SHA256SUMS').read_text().splitlines()]
        rows = [(h, rel) for h, _, rel in rows if rel.startswith('cp2/')]
        _M144_MANIFEST.update(files=len(rows), bad=[rel for h, rel in rows if fec.sha256(m144.OUT_DIR / rel) != h][:5])
        _M144_MANIFEST['ok'] = len(rows) > 2_000 and not _M144_MANIFEST['bad']
    return _M144_MANIFEST


def load_b89(g):
    """S2L / S4L: M142's committed runner outputs (manifest checked by M144's loader); S2H: M144 CP2's own REF episodes."""
    if g != 's2h':
        return m144.load_ref(g)
    if not m144_manifest_ok()['ok']:
        raise RuntimeError(f'M144 evidence manifest: {_M144_MANIFEST}')
    return m144.load_own(m144.OUT_DIR, 'cp2', g, REF)


def load_comb(g):
    if not m144_manifest_ok()['ok']:
        raise RuntimeError(f'M144 evidence manifest: {_M144_MANIFEST}')
    return m144.load_own(m144.OUT_DIR, 'cp2', g, ARM)


# ------------------------------------------------------------------ compute
def outside_boss(eps):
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


def compute(out_dir):
    out_dir = pathlib.Path(out_dir)
    rep, v, c, pr, boot, gen, stage_ok = {}, {}, {}, {}, {}, True, True
    for g in ROWS:
        arm = load_arm(out_dir, 'cp1', g)
        if arm is None:
            return {'verdict': 'INCOMPLETE'}
        by = {REF: load_b89(g), COMB: load_comb(g), ARM: arm}
        rep[g] = {w: dict(m144.report(x, g), outside_boss=outside_boss(x)) for w, x in by.items()}
        o = {w: m144.outcomes(x, g) for w, x in by.items()}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in by}
        v[g] = {w: [o[w][k][1] for k in sorted(o[w])] for w in by}
        gen = gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in by)
        stage_ok = stage_ok and all(rep[g][w]['all_episodes_stage_ok'] for w in by)
        pr[g] = {'nofork_vs_b89': m144.paired(o[ARM], o[REF]), 'nofork_vs_comb': m144.paired(o[ARM], o[COMB])}
        boot[g] = {x: sum(int(o[ARM][(p, x)][0]) - int(o[REF][(p, x)][0]) for p in PARENTS) for x in STAGES[g][3]}
    rr = {g: _replay(out_dir, g, rep[g][ARM]['lowest_clear']) for g in ROWS}
    out = {'report': rep, 'genuine_clears': c, 'seed_paired': pr, 'all_reported_clears_genuine': gen,
           'all_episodes_stage_ok': stage_ok, 'replays': rr,
           'value_ratio_nofork_over_comb': {g: e9.ratio(v[g][ARM], v[g][COMB]) for g in ROWS},
           'D_seed_cluster_bootstrap95_report_only': m144.cluster_bootstrap(boot, seed=147),
           'rule': final_rule(v, c, gen and stage_ok, all(x['ok'] for x in rr.values())),
           'cause_claim_s2l': cause_claim(v['s2l'][ARM], v['s2l'][COMB], v['s2l'][REF])}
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
        sys.exit('M147 episodes incomplete')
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
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'cause_claim_s2l', 'genuine_clears', 'seed_paired', 'decisions',
                                              'value_ratio_nofork_over_comb', 'replays', 'replay_decisions',
                                              'D_seed_cluster_bootstrap95_report_only')}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def recount():
    out = {}
    for g in ROWS:
        out[g] = {}
        for k, f in (('b89', load_b89), ('comb', load_comb)):
            eps = f(g)
            m112.apply(g, 'cp1')
            r = m112.arm_report(eps, g)
            out[g][k] = {'episodes': len(eps), 'genuine_clears': r['genuine_clears'], 'reported_clears': r['reported_clears'],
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
           'identity_manifest_ok': not m115.check_manifest(ID_DIR), 'm144_manifest': dict(m144_manifest_ok()),
           'recount': recount(), 'seed_scan': seed_scan(), 'ref_seed_owners': ref_seed_owners()}
    rc = res['recount']
    res['static'] = {
        'models': all(x['committed'] is not None and x['sha256'] == x['committed'] for x in res['models'].values()),
        'manifests': res['identity_manifest_ok'] and res['m144_manifest']['ok'],
        'recount': {g: rc[g]['b89']['genuine_clears'] for g in ROWS} == B89_CLEARS
        and {g: rc[g]['comb']['genuine_clears'] for g in ROWS} == COMB_CLEARS
        and all(x['episodes'] == 96 and x['reported_clears'] == x['genuine_clears'] for g in ROWS for x in rc[g].values()),
        'seed_block_free': res['seed_scan']['free'], 'ref_seed_owners': all(x['ok'] for x in res['ref_seed_owners'].values())}

    def save():
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    save()
    print(json.dumps({k: res[k] for k in ('static', 'recount', 'ref_seed_owners', 'seed_scan')}, default=str), flush=True)
    if not all(res['static'].values()):
        sys.exit(f"M147 static checks failed: {res['static']}")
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
        eq = m136.k1_identity_compare(ident[k], v[4])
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
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    s = sub.add_parser('m147-cp1')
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
    if a.mode == 'm147-cp1':
        return cmd_runner(a)
    if a.mode == 'shard-stops':
        f = pathlib.Path(a.out_dir) / 'checks' / 'budget.json'
        r = shard_stops(sum(json.loads(f.read_text())['charged'].values()))
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    if a.mode == 'recompute':
        r, prev = compute(a.out_dir), json.loads((pathlib.Path(a.out_dir) / 'cp1.json').read_text())
        same = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), default=str, sort_keys=True)
                   for k in ('rule', 'genuine_clears', 'seed_paired', 'cause_claim_s2l'))
        print(json.dumps({'verdict': r.get('verdict'), 'cp1_reproduced': same}))
        return 0 if same else 1
    if a.mode == 'seed-scan':
        r = {'block': seed_scan(), 'ref_seed_owners': ref_seed_owners()}
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['block']['free'] and all(x['ok'] for x in r['ref_seed_owners'].values()) else 1
    return {'step0': cmd_step0, 'collect': cmd_collect}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
