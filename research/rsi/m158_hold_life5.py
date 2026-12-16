#!/usr/bin/env python3
"""M158 (lane A, single run, eval only): keep the last Bomb (HOLD1) on top of the free Stage 5 life (LIFE5).

Brief claude/taisei-rsi-worker-brief-20261217.md, lane A 2 (supervisor Cycle 114).
H158: on Stage 5, keeping the last Bomb for a death-bomb (HOLD1) still raises genuine clears when the free life is taken.

THIN WRAPPER over std_stack.py (which pins m150 / m152 / m156 / life5_layer and composes their installers). SHORT-143, three lineages, old shield, 30k cap.
  REF = DB + LIFE5. ARM = DB + LIFE5 + HOLD1. Both arms are played here, on new seeds.
  Primary (144 pairs): S5H 178620-178643, S5L 178650-178673. Guard (48 pairs): S5N 178680-178695. Pipelines 175960-175969. No dev seed, no sealed seed.
STEP 0 (<= 200,000): pins; model gates; seed scan; std_stack's committed identity check; one pipeline of the ARM per row + digest-equal open-loop replays.
CRITERIA (brief, verbatim in substance; final). Value = cap if cleared else alive frames; D = ARM - REF genuine clears; R = mean over the rows of the
  mean-value ratio; both on S5H + S5L.
  SUPPORTED iff D >= +14 of 144 AND R >= 1.03 AND S5N D >= -5 of 48 AND every clear genuine AND the lowest-seed ARM clear per row replays digest-equal.
  FALSIFIED iff D <= 0 OR R < 1.00. Else INDETERMINATE.
  First-capability claims on new seeds (separate, REF arm alone): S5H >= 5 of 72, S5L >= 5 of 72.
  CONSEQUENCE, fixed now: SUPPORTED or INDETERMINATE -> the standard stack is DB + HOLD1 + LIFE5 on every stage; FALSIFIED -> HOLD1 is off on Stage 5 only.
  INTEGRITY: pairs are equal up to the first cancelled request; > 5 % mismatches = integrity failure (then not SUPPORTED).
BUDGET: <= 7M decisions, hard 8.4M; a shard's stop = min(its own worst case, its equal share of what is left). Jobs <= 330 min. An episode cut by a stop makes
  the test INCOMPLETE. A crashed episode follows T-20261128-470 (one unchanged re-run, else not cleared; never dropped).
Modes: episode / replay (children), step0, m158-cp1 (runner entry, --shard i), shard-stops, collect, recompute, seed-scan.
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
STD_SHA256 = 'fe281b1cd0f1ede5f9204ec0eb0e91ca5575adbc2b0b62c973808361d07281e3'


def check_pins():
    if hashlib.sha256((HERE / 'std_stack.py').read_bytes()).hexdigest() != STD_SHA256:
        raise SystemExit('M158: the pinned std_stack.py differs')


check_pins()
import std_stack as std  # noqa: E402  (pinned; pins m150 / m152 / m156 / life5_layer)

m150, m152, m156, m145, fec, e9 = std.m150, std.m152, std.m156, std.m145, std.fec, std.e9
m144, m112, m104, m98 = m150.m144, std.m112, std.m104, std.m98
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M158', 'M158 preregistration', 'M158 CP1', 'M158 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm158_hold_life5_20261217'
RESULTS, PARENTS, BOMB = m150.RESULTS, list(m150.PARENTS), m150.BOMB
REF, ARM = 'life5', 'hold1life5'
WHO = (REF, ARM)
SWITCH = {REF: dict(db=True, hold1=False, life5=True), ARM: dict(db=True, hold1=True, life5=True)}
CAP30 = m150.CAP30
PRIMARY, GUARD = ('s5h', 's5l'), 's5n'
ROWS = GROUPS = (*PRIMARY, GUARD)
SEEDS = {'s5h': list(range(178620, 178644)), 's5l': list(range(178650, 178674)), 's5n': list(range(178680, 178696))}
SD = {'s5h': (5, 3, CAP30), 's5l': (5, 4, CAP30), 's5n': (5, 2, CAP30)}
STAGES = {g: (*SD[g], SEEDS[g]) for g in ROWS}
PIPE = {'s5h': 175960, 's5l': 175961, 's5n': 175962}
SCAN_BLOCKS = ((178620, 178643), (178650, 178673), (178680, 178695), (175960, 175969))
SCAN_BLOCK, LANE_A = SCAN_BLOCKS[0], (170000, 179999)
USED = [(104000, 109999), (120000, 175223), (175300, 175333), (175900, 175959), (175990, 178575), (178600, 178615), (179000, 181999), (183000, 187519),
        (188000, 188323), (42152, 42167), (43000, 43099)]
PREFIX = {REF: 'm158_life5_short143_of_', ARM: 'm158_hold1life5_short143_of_'}
P0 = 48600
CHECKS_LIMIT, SHARDS = 200_000, {'cp1': 12}
BUDGET, TOTAL_HARD_STOP = 7_000_000, 8_400_000
JOBS = {'cp1': 'm158-cp1-20261217'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
# criteria (brief 2026-12-17)
MIN_D, MIN_R, GUARD_D, FALS_D, FALS_R = 14, Fraction(103, 100), -5, 0, Fraction(1)
FIRST_MIN, MISMATCH_MAX = 5, Fraction(5, 100)


def cand(p, who):
    return f'{PREFIX[who]}{p}'


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]
lineage_of = e9.lineage_of


def who_of_arm(c):
    for w, pre in PREFIX.items():
        if str(c).startswith(pre):
            return w
    raise ValueError(f'not an M158 candidate: {c}')


def _c150(c):
    who_of_arm(c)
    return m150.cand(lineage_of(c), m150.ARM)


def model_path(c):
    return m150.model_path(_c150(c))


def committed_model_sha(c):
    return m150.committed_model_sha(_c150(c))                                 # SHORT-143: M143's gate AND the pinned sha


def epw(g):
    return e9.EPW[STAGES[g][2]]


# ------------------------------------------------------------------ pure rules (tested)
def final_rule(v, c, all_genuine, replays_ok, integrity_ok):
    m = m144.measures({g: {m144.REF: v[g][REF], m144.ARM: v[g][ARM]} for g in ROWS}, {g: {m144.REF: c[g][REF], m144.ARM: c[g][ARM]} for g in ROWS}, PRIMARY)
    gd = int(c[GUARD][ARM]) - int(c[GUARD][REF])
    cond = {'D': m['D'] >= MIN_D, 'R': m['R'] >= MIN_R, 'guard_s5n': gd >= GUARD_D, 'all_clears_genuine': bool(all_genuine),
            'lowest_clear_replays': bool(replays_ok), 'integrity': bool(integrity_ok)}
    o = 'FALSIFIED' if m['D'] <= FALS_D or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'guard_D': gd, 'guard_ratio': e9.ratio(v[GUARD][ARM], v[GUARD][REF]), 'conditions': cond, 'verdict': o,
            'consequence': 'HOLD1 off on Stage 5' if o == 'FALSIFIED' else 'standard stack = DB + HOLD1 + LIFE5 on every stage',
            'thresholds': {'D': MIN_D, 'R': MIN_R, 'guard_D': GUARD_D, 'falsified': f'D <= {FALS_D} or R < 1'}}


def first_capability(c, all_genuine, integrity_ok):
    """REF arm alone, new seeds."""
    return {g: {'genuine_clears': int(c[g][REF]), 'of': len(SEEDS[g]) * len(PARENTS),
                'claim': 'SUPPORTED' if int(c[g][REF]) >= FIRST_MIN and all_genuine and integrity_ok else 'NOT_SUPPORTED'} for g in PRIMARY}


# ------------------------------------------------------------------ queue and budget (tested)
def cp_seeds(g, cp):
    if cp != 'cp1':
        raise ValueError('M158 has one test')
    return SEEDS[g]


def run_specs():
    """Seed-major [(group, cand, stage, diff, seed, dev, worst)]; the order rotates with the seed index (mix of rows, arms and lineages)."""
    per = [(g, w, p) for p in PARENTS for g in ROWS for w in WHO]
    out = []
    for i in range(max(len(s) for s in SEEDS.values())):
        for k in range(len(per)):
            g, w, p = per[(i + k) % len(per)]
            if i < len(SEEDS[g]):
                out.append((g, cand(p, w), STAGES[g][0], STAGES[g][1], SEEDS[g][i], False, epw(g)))
    return out


def shard_worst(i):
    return sum(s[-1] for s in fec.shard_of(run_specs(), i, SHARDS['cp1']))


def shard_stops(used):
    reserve = sum(epw(g) for g in ROWS)
    share = (TOTAL_HARD_STOP - int(used) - reserve) // SHARDS['cp1']
    stops = {i: min(shard_worst(i), share) for i in range(SHARDS['cp1'])}
    total = int(used) + sum(stops.values()) + reserve
    return {'ok': share > 0 and total <= TOTAL_HARD_STOP, 'stops': stops, 'used': int(used), 'replay_reserve': reserve, 'total_if_all_stop': total}


# ------------------------------------------------------------------ gates (tested)
def seed_allowed(a, events=None):
    seed, g = int(a.seed), e9.group_of_sd(a.stage, a.difficulty)
    if seed in m144.SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or a.identity or g not in ROWS:
        return False
    if a.check:
        return seed == PIPE[g] and who_of_arm(a.cand) == ARM and lineage_of(a.cand) == P0
    evs = m112._events() if events is None else events
    return m112.prereg_id(evs) is not None and seed in SEEDS[g]


NOT_SEED = {}


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_A, USED, TASK_ID, m112._events(), NOT_SEED) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


# ------------------------------------------------------------------ binding
REBIND = {**m156.REBIND, **dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR, STAGES=STAGES,
                                GROUPS=GROUPS, PIPE=PIPE, PIPELINE_SEEDS=sorted(PIPE.values()), SCAN_BLOCK=SCAN_BLOCK, LANE_A=LANE_A, USED=USED,
                                IDENTITIES={}, CHECKS_LIMIT=CHECKS_LIMIT, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME, WHO=WHO,
                                ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path, committed_model_sha=committed_model_sha,
                                seed_allowed=seed_allowed, seed_scan=seed_scan)}


def bind():
    """Point M139's eval driver (hence M112's module names) at M158, after the import-time binds of M152 and M156."""
    for k, v in REBIND.items():
        setattr(e9, k, v)
    return e9.bind()


bind()


# ------------------------------------------------------------------ child
def cmd_episode(argv):
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M158: no forced Bomb steps')
    e9.bind()
    g = e9.group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M158: unknown row')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M158 episode: seed / model / gate refused')
    std.install(a.stage, a.out_prefix, **SWITCH[who_of_arm(a.cand)])
    return m98.cmd_episode(argv)


# ------------------------------------------------------------------ runner
def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


def cmd_runner(a):
    m93 = m112.apply(ROWS[0], 'cp1')
    if m112.prereg_id(m112._events()) is None or not checks_passed():
        sys.exit('M158 needs its preregistration and passing step-0 checks')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    if int(a.hard_stop) > shard_worst(a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, fec.shard_of(run_specs(), a.shard, SHARDS['cp1']), 'cp1', int(a.shard))


# ------------------------------------------------------------------ load, pairing, report
def load_own(out_dir, cp, g, who, parents=PARENTS, seeds=None):
    eps = m150._load(out_dir, cp, g, TASK_ID, [cand(p, who) for p in parents], cp_seeds(g, cp) if seeds is None else seeds)
    return None if eps is None else std.attach(eps, **SWITCH[who])


def prefix_equal(arm, ref):
    """M152's comparison (no cancelled request: every field equal; else equal up to the first one) + the same LIFE5 steering up to that decision."""
    can = arm['hold']['cancelled']
    i = int(can[0]) if can else None

    def life(x):
        r = x['life5']
        return r if i is None else ([q for q in r['changed'] if int(q[0]) <= i], [q for q in r['seek'] if int(q) <= i])
    return m152.prefix_equal(arm, ref) and life(arm) == life(ref)


def _key(x):
    return lineage_of(x['cand']), int(x['ep']['seed'])


def pairing(arm, ref):
    k = {_key(x): x for x in ref}
    if len(k) != len(arm) or set(k) != {_key(x) for x in arm}:
        raise RuntimeError('unpaired episodes')
    return {'pairs': len(arm), 'without_cancelled_request': sum(not x['hold']['cancelled'] for x in arm),
            'mismatches': [f'{_key(x)[0]}/{_key(x)[1]}' for x in arm if not prefix_equal(x, k[_key(x)])]}


def clears_after_three_losses(eps, g):
    """Report only: genuine clears that came after three or more real life losses (game over without an extra life)."""
    m112.apply(g, 'cp1')
    return sum(bool(x['ep']['report'].get('cleared') and m112.genuine(x, g)[0]
                    and sum(not h['saved'] for h in m150.hit_anatomy(x['bomb']['life_losses'], x['bomb']['bombs'])) >= 3) for x in eps)


def report(eps, g):
    return {**m150.report([std.view(x) for x in eps], g), 'mechanism_hold': m152.mechanism(eps), 'mechanism_life': m156.mechanism(eps),
            'clears_after_three_or_more_lost_lives': clears_after_three_losses(eps, g)}


def _replay(out_dir, g, low):
    f = pathlib.Path(out_dir) / f'replay_{ARM}_{g}' / 'replay.json'
    j = json.loads(f.read_text()) if f.exists() else None
    ok = bool(j and j.get('pass') and j.get('digest_equal') and low is not None
              and [int(j['seed']), lineage_of(j['cand'])] == low and who_of_arm(j['cand']) == ARM)
    return {'lowest_clear': low, 'replayed': j is not None, 'steps': None if j is None else j['steps'], 'ok': ok if low is not None else True}


# ------------------------------------------------------------------ compute
def compute(out_dir):
    out_dir = pathlib.Path(out_dir)
    rep, v, c, pr, boot, pair, per = {}, {}, {}, {}, {}, {}, {}
    gen = stage_ok = db_ok = True
    for g in ROWS:
        by = {w: load_own(out_dir, 'cp1', g, w) for w in WHO}
        if any(x is None for x in by.values()):
            return {'verdict': 'INCOMPLETE'}
        rep[g] = {w: report(x, g) for w, x in by.items()}
        o = {w: m144.outcomes(x, g) for w, x in by.items()}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in WHO}
        v[g] = {w: [o[w][k][1] for k in sorted(o[w])] for w in WHO}
        per[g] = {w: rep[g][w]['per_lineage_genuine_clears'] for w in WHO}
        gen = gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in WHO)
        stage_ok = stage_ok and all(rep[g][w]['all_episodes_stage_ok'] for w in WHO)
        db_ok = db_ok and not any(rep[g][w]['anatomy']['db_bad'] for w in WHO)
        pair[g], pr[g] = pairing(by[ARM], by[REF]), m144.paired(o[ARM], o[REF])
        if g in PRIMARY:
            boot[g] = {x: sum(int(o[ARM][(p, x)][0]) - int(o[REF][(p, x)][0]) for p in PARENTS) for x in SEEDS[g]}
    n, bad = sum(x['pairs'] for x in pair.values()), sum(len(x['mismatches']) for x in pair.values())
    integ = {'pairs': n, 'mismatches': bad, 'db_bombs_ok': db_ok, 'ok': bool(db_ok and bad <= MISMATCH_MAX * n)}
    rr = {g: _replay(out_dir, g, rep[g][ARM]['lowest_clear']) for g in ROWS}
    out = {'report': rep, 'genuine_clears': c, 'per_lineage': per, 'seed_paired': pr, 'pairing': pair, 'integrity': integ, 'replays': rr,
           'all_reported_clears_genuine': gen, 'all_episodes_stage_ok': stage_ok, 'values': v,
           'D_seed_cluster_bootstrap95_report_only': m144.cluster_bootstrap(boot, seed=158)}
    out['rule'] = final_rule(v, c, gen and stage_ok, all(x['ok'] for x in rr.values()), integ['ok'])
    out['first_capability_ref_arm'] = first_capability(c, gen and stage_ok, integ['ok'])
    out['verdict'] = out['rule']['verdict']
    b = out_dir / 'cp1' / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


SHOW = ('verdict', 'rule', 'first_capability_ref_arm', 'genuine_clears', 'per_lineage', 'seed_paired', 'integrity', 'decisions', 'replays', 'replay_decisions',
        'D_seed_cluster_bootstrap95_report_only')


def cmd_collect(a):
    """Committed runner outputs (manifests checked) -> OUT_DIR/cp1; replay each row's lowest-seed ARM clear in a fresh process; write cp1.json."""
    m93, od = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    _, runners = fec.collect_outputs(pathlib.Path(a.results_dir) / JOBS['cp1'], 'cp1', od / 'cp1')
    r0 = compute(od)
    if 'replays' not in r0:
        sys.exit('M158 episodes incomplete')
    for g, r in r0['replays'].items():
        rd = od / f'replay_{ARM}_{g}'
        if r['lowest_clear'] is None or (rd / 'replay.json').exists():
            continue
        rd.mkdir(parents=True, exist_ok=True)
        sd, p = r['lowest_clear']
        rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix',
                               str(od / 'cp1' / g / cand(p, ARM) / BOMB / str(sd)), '--out-prefix', str(rd / 'replay')], str(rd / 'replay.log'))
        if rc != 0:
            sys.exit(f'replay child rc {rc}')
        (rd / 'replay.log').unlink(missing_ok=True)
    res = compute(od)
    res.update(runners=runners, replay_decisions=sum(json.loads(f.read_text())['steps'] for f in od.glob('replay_*/replay.json')))
    (od / 'cp1.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in SHOW}, default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def cmd_step0(a):
    m93 = m112.apply(ROWS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    idc = json.loads((std.OUT_DIR / 'check.json').read_text())
    res = {'pins': {f: fec.sha256(HERE / f) for f in ['std_stack.py', *std.PIN, 'm145_short_fresh.py', *m145.PINS, *m144.PINS, *e9.PIN_PREFIX, *e9.FULL_PINS]},
           'driver': {'m158_hold_life5.py': fec.sha256(__file__)},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'library_sha256': fec.sha256(a.library),
           'models': {c: {'sha256': fec.sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in ALL_CANDS},
           'seed_scan': seed_scan(), 'std_stack_identity': {w: x['pass'] for w, x in idc['identity'].items()}}
    res['static'] = {'models': all(x['committed'] is not None and x['sha256'] == x['committed'] for x in res['models'].values()),
                     'seed_block_free': res['seed_scan']['free'],
                     'std_stack_identity': bool(idc['pass'] and idc['driver']['std_stack.py'] == STD_SHA256 and set(res['std_stack_identity']) == set(std.PLAYED))}

    def save():
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    save()
    print(json.dumps({k: res[k] for k in ('static', 'seed_scan', 'std_stack_identity')}, default=str), flush=True)
    if not all(res['static'].values()):
        sys.exit(f"M158 static checks failed: {res['static']}")
    ck, jobs = fec.Checks(m93, out / 'budget.json', CHECKS_LIMIT), []
    pipe = {g: out / 'pipeline' / g / cand(P0, ARM) / BOMB / str(x) for g, x in PIPE.items()}
    for g, x in PIPE.items():
        if not pathlib.Path(f'{pipe[g]}.json').exists():
            m112.apply(g, 'cp1')
            cm = m93.episode_cmd(a, cand(P0, ARM), STAGES[g][0], STAGES[g][1], x, BOMB, pipe[g], check=True)
            jobs.append(lambda g=g, cm=cm: ck.run(f'pipeline_{g}', cm, pipe[g], epw(g)))
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'checks episodes failed: {errs}')
    rp = {g: out / 'replay' / g / 'replay' for g in PIPE}
    errs = m93.pool_run([lambda g=g: ck.run(f'replay_{g}', ME + [
        'replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pipe[g]), '--out-prefix',
        str(rp[g])], rp[g], epw(g)) for g in PIPE if not pathlib.Path(f'{rp[g]}.json').exists()], a.nproc)
    if errs:
        sys.exit(f'checks replays failed: {errs}')
    res['pipeline'], res['replay'] = {}, {}
    for g, x in PIPE.items():
        ep = load_own(out, 'pipeline', g, ARM, [P0], [x])[0]
        m112.apply(g, 'cp1')
        e = ep['ep']
        res['pipeline'][g] = {'arm': ARM, 'seed': x, 'decisions': e['decisions'], 'cleared': bool(e['report'].get('cleared')), 'cap': e['cap'],
                              'difficulty_ok': e['difficulty_values'] == [STAGES[g][1]],
                              'stage_ok': m104.stage_ok(m104._stage_rec(ep['prefix']), ep['obs'], STAGES[g][0]),
                              'anatomy': m150.anatomy([std.view(ep)]), 'mechanism_hold': m152.mechanism([ep]), 'mechanism_life': m156.mechanism([ep]),
                              'cancelled': len(ep['hold']['cancelled']), 'life5_changed': len(ep['life5']['changed']),
                              'life_collected': any(q[6] for q in ep['life5']['items']),
                              'genuine': m112.genuine(ep, g) if e['report'].get('cleared') else None}
        r = json.loads(pathlib.Path(f'{rp[g]}.json').read_text())
        res['replay'][g] = {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths', 'won', 'bombs_used')}
    res['decisions'] = used_before(a.out_dir)
    res['pass'] = bool(all(x['difficulty_ok'] and x['stage_ok'] and not x['anatomy']['db_bad'] and (x['genuine'] is None or x['genuine'][0])
                           for x in res['pipeline'].values())
                       and any(x['cancelled'] for x in res['pipeline'].values()) and any(x['life_collected'] for x in res['pipeline'].values())
                       and all(x['pass'] and x['digest_equal'] for x in res['replay'].values()))
    save()
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'pipeline', 'replay')}, default=str, indent=1))
    return 0 if res['pass'] else 1


def used_before(out_dir):
    return m150.used_before(out_dir, 'cp1')                                    # the checks budget of OUT_DIR


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    m150.add_runner_args(sub.add_parser('m158-cp1'))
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
    if a.mode == 'shard-stops':
        r = shard_stops(used_before(a.out_dir))
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    if a.mode == 'recompute':
        r, prev = compute(a.out_dir), json.loads((pathlib.Path(a.out_dir) / 'cp1.json').read_text())
        same = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), default=str, sort_keys=True)
                   for k in ('rule', 'first_capability_ref_arm', 'genuine_clears', 'seed_paired', 'integrity'))
        print(json.dumps({'verdict': r.get('verdict'), 'cp1_reproduced': same}))
        return 0 if same else 1
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    return {'m158-cp1': cmd_runner, 'step0': cmd_step0, 'collect': cmd_collect}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
