#!/usr/bin/env python3
"""M149 (LONG, lane A): the scale test on the current best base -- CP2 driver (final checkpoint; training: m149_long_scale.py; step 0 + CP1:
m149_scale_eval.py).

Written after M148 was final (T-20261128-489, H148 FALSIFIED) and before any M149 evaluation episode. The preregistration (T-20261128-486) fixes
the rule, rows, seeds and the stack rule; M148's consequence (fork stays on everywhere) makes the stack of BOTH arms the M121 ARM stack on
all nine rows. The CP2 rule, rows and seeds are imported from the preregistered driver (m149_scale_eval.py, sha256-pinned), never restated.
  * REF = SHORT-143 (M143), ARM = SCALE-215 = SHORT-143 + indices 144..215 (segment 2 of m149_long_scale.py; state == runner manifest). Both are
    played by M139's ARM child; only the model differs.
  * ROWS x 16 seeds x 3 lineages = 432 pairs = 864 episodes: S3H, S4H, S3L, S4L, S2H, S2L at 20k; S5E, S5N, S6E at 30k; seeds 179000 + 100 x row.
GATE. CP2 needs the first M149 CP1 measurement event with verdict PASS AND a later experiment_plan 'M149 Amendment A...' citing it (the supervisor
  opens CP2; a PASS does not), and the committed, passing integrity reports of both segments.
BUDGET: M149 <= 25M, hard 29M. 24 shards of 36 episodes; stop = min(own worst case, equal share of what is left of the hard budget after the replay
  reserve). An episode cut by a stop makes CP2 INCOMPLETE. A crashed episode follows T-20261128-470.
Modes: episode / replay (children), m149-cp2 (runner entry, --shard i), shard-stops, collect, recompute.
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
CP1_DRIVER_SHA256 = 'f2fdf0922557cb00fb4b2f77a0b72b03d88e3e45e34f6530771c60f663b995ff'


def check_pins():
    if hashlib.sha256((HERE / 'm149_scale_eval.py').read_bytes()).hexdigest() != CP1_DRIVER_SHA256:
        raise SystemExit('M149 CP2: the preregistered m149_scale_eval.py differs')


check_pins()
import m149_scale_eval as c1  # noqa: E402  (preregistered; pins m144 and through it the evaluation stack)

tr, m144, fec, e9 = c1.tr, c1.m144, c1.fec, c1.e9
m112, m104 = c1.m112, c1.m104
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = c1.TASK_ID, c1.PREREG_MARK, c1.CP1_MARK, c1.AMEND_A_MARK
OUT_DIR, RESULTS, PARENTS, BOMB, REF, ARM, WHO = c1.OUT_DIR, c1.RESULTS, c1.PARENTS, c1.BOMB, c1.REF, c1.ARM, c1.WHO
ROWS = GROUPS = c1.CP2_ROWS
STAGES = {g: (*c1.CP2_SD[g], list(c1.CP2_SEEDS[g])) for g in ROWS}
ARM_PREFIX, REF_PREFIX = 'm149_scale215stack_of_', 'm149_short143stack_of_'
SHARDS, TOTAL_HARD_STOP, BUDGET = 24, c1.TOTAL_HARD_STOP, c1.BUDGET
JOBS = {'cp2': 'm149-cp2-20261216'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
lineage_of = e9.lineage_of


def cand(p, who):
    return {REF: f'{REF_PREFIX}{p}', ARM: f'{ARM_PREFIX}{p}'}[who]


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of_arm(c):
    for w, pre in ((ARM, ARM_PREFIX), (REF, REF_PREFIX)):
        if str(c).startswith(pre):
            return w
    raise ValueError(f'not an M149 CP2 candidate: {c}')


def model_path(c):
    p = lineage_of(c)
    return tr.model_file(p, 2) if who_of_arm(c) == ARM else c1.model_path(c1.cand(p, REF))


def committed_model_sha(c):
    p = lineage_of(c)
    return tr.committed_sha(p, 2) if who_of_arm(c) == ARM else c1.committed_model_sha(c1.cand(p, REF))


def epw(g):
    return e9.EPW[STAGES[g][2]]


# ------------------------------------------------------------------ queue and budget (tested)
def run_specs():
    """Seed-major, rotated by the seed index; the 30k rows first, so that every shard gets an even share of the long episodes."""
    out = []
    for rows in (tuple(g for g in ROWS if STAGES[g][2] == 30_000), tuple(g for g in ROWS if STAGES[g][2] == 20_000)):
        per = [(g, w, p) for p in PARENTS for w in WHO for g in rows]
        out += [(g, cand(p, w), STAGES[g][0], STAGES[g][1], STAGES[g][3][i], False, epw(g))
                for i in range(16) for g, w, p in per[i % len(per):] + per[:i % len(per)]]
    return out


def shard_worst(i):
    return sum(s[-1] for s in fec.shard_of(run_specs(), i, SHARDS))


def used_before(out_dir):
    """Step 0 + both segments + CP1 (+ the local restore check of step 0, 25,088)."""
    o = pathlib.Path(out_dir)
    n = 25_088 + sum(sum(json.loads(f.read_text())['charged'].values()) for f in sorted((o / 'checks').glob('*/budget.json')))
    n += sum(int(json.loads((o / 'train' / f'seg{s}.json').read_text())['decisions']) for s in tr.SEGMENTS)
    return n + sum(json.loads((o / 'cp1' / 'budget.json').read_text())['charged'].values())


def shard_stops(used):
    reserve = sum(epw(g) for g in ROWS)
    share = (TOTAL_HARD_STOP - int(used) - reserve) // SHARDS
    stops = {i: min(shard_worst(i), share) for i in range(SHARDS)}
    total = int(used) + sum(stops.values()) + reserve
    return {'ok': share > 0 and total <= TOTAL_HARD_STOP, 'stops': stops, 'used': int(used), 'replay_reserve': reserve,
            'total_if_all_stop': total}


# ------------------------------------------------------------------ gates (tested)
def cp2_open(events):
    """The first M149 CP1 measurement event has verdict PASS and a later experiment_plan 'M149 Amendment A...' cites it."""
    for i, e in enumerate(events):
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) and m.get('task') == TASK_ID \
                and m.get('checkpoint') == 'CP1':
            return m.get('verdict') == 'PASS' and any(
                x.get('kind') == 'experiment_plan' and str(x.get('intervention', '')).startswith(AMEND_A_MARK)
                and e9._cites(x, e['event_id']) for x in events[i + 1:])
    return False


def seed_allowed(a, events=None):
    seed, g = int(a.seed), e9.group_of_sd(a.stage, a.difficulty)
    if seed in m144.SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or a.identity or a.check or g not in ROWS:
        return False
    evs = m112._events() if events is None else events
    return m112.prereg_id(evs) is not None and seed in STAGES[g][3] and cp2_open(evs)


# ------------------------------------------------------------------ binding
REBIND = dict(c1.REBIND, STAGES=STAGES, GROUPS=GROUPS, PIPE={}, PIPELINE_SEEDS=[], IDENTITIES={}, JOBS=JOBS, ME=ME, ALL_CANDS=ALL_CANDS, cand=cand,
              who_of_arm=who_of_arm, model_path=model_path, committed_model_sha=committed_model_sha, seed_allowed=seed_allowed)


def bind():
    """Point M139's eval driver (hence M112's module names) at the CP2 rows and models; M144's loader learns the two Easy 30k rows."""
    for k, v in REBIND.items():
        if not hasattr(e9, k):
            raise SystemExit(f'M149 CP2: {k} not in m139_hard_eval')
        setattr(e9, k, v)
    for g in ROWS:
        m144.STAGES.setdefault(g, STAGES[g])
    return e9.bind()


bind()


# ------------------------------------------------------------------ runner
def segments_passed(out_dir=None):
    o = pathlib.Path(out_dir or OUT_DIR) / 'train'
    return all((o / f'seg{s}.json').exists() and json.loads((o / f'seg{s}.json').read_text()).get('pass') is True for s in tr.SEGMENTS)


def cmd_runner(a):
    m93, evs = m112.apply(ROWS[0], 'cp1'), m112._events()
    if m112.prereg_id(evs) is None or not cp2_open(evs) or not segments_passed():
        sys.exit('M149 CP2 needs the preregistration, a CP1 PASS opened by the supervisor (M149 Amendment A) and both integrity reports')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    if int(a.hard_stop) > shard_worst(a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, fec.shard_of(run_specs(), a.shard, SHARDS), 'cp2', int(a.shard))


# ------------------------------------------------------------------ load / compute
def load_own(out_dir, g, who):
    eps = m144._load(out_dir, 'cp2', g, TASK_ID, [cand(p, who) for p in PARENTS], STAGES[g][3])
    return None if eps is None else m144._tag(eps, who, m144.COMB, {p: committed_model_sha(cand(p, who)) for p in PARENTS})


def _replay(out_dir, g, low):
    f = pathlib.Path(out_dir) / f'replay_{ARM}_{g}' / 'replay.json'
    j = json.loads(f.read_text()) if f.exists() else None
    ok = bool(j and j.get('pass') and j.get('digest_equal') and low is not None
              and [int(j['seed']), lineage_of(j['cand'])] == low and who_of_arm(j['cand']) == ARM)
    return {'lowest_clear': low, 'replayed': j is not None, 'steps': None if j is None else j['steps'],
            'ok': ok if low is not None else True}


def compute(out_dir):
    out_dir = pathlib.Path(out_dir)
    rep, v, c, pr, boot, gen = {}, {}, {}, {}, {}, True
    for g in ROWS:
        by = {w: load_own(out_dir, g, w) for w in WHO}
        if any(x is None for x in by.values()):
            return {'verdict': 'INCOMPLETE'}
        rep[g] = {w: m144.report(x, g) for w, x in by.items()}
        o = {w: m144.outcomes(x, g) for w, x in by.items()}
        c[g] = {w: rep[g][w]['genuine_clears'] for w in by}
        v[g] = {w: [o[w][k][1] for k in sorted(o[w])] for w in by}
        gen = gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] and rep[g][w]['all_episodes_stage_ok'] for w in by)
        pr[g] = m144.paired(o[ARM], o[REF])
        boot[g] = {x: sum(int(o[ARM][(p, x)][0]) - int(o[REF][(p, x)][0]) for p in PARENTS) for x in STAGES[g][3]}
    rr = {g: _replay(out_dir, g, rep[g][ARM]['lowest_clear']) for g in ROWS}
    out = {'report': rep, 'genuine_clears': c, 'seed_paired': pr, 'all_clears_genuine_and_stages_ok': gen, 'replays': rr,
           'D_seed_cluster_bootstrap95_report_only': m144.cluster_bootstrap(boot, seed=149),
           'rule': c1.cp2_rule(v, c, gen, all(x['ok'] for x in rr.values()))}
    out['verdict'] = out['rule']['verdict']
    b = out_dir / 'cp2' / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def cmd_collect(a):
    """Committed runner outputs (manifests checked) -> OUT_DIR/cp2; replay the lowest-seed genuine ARM clear of every row with a clear in a
    fresh process; write cp2.json."""
    m93, od = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    _, runners = fec.collect_outputs(pathlib.Path(a.results_dir) / JOBS['cp2'], 'cp2', od / 'cp2')
    r0 = compute(od)
    if 'replays' not in r0:
        sys.exit('M149 CP2 episodes incomplete')
    for g, r in r0['replays'].items():
        rd = od / f'replay_{ARM}_{g}'
        if r['lowest_clear'] is None or (rd / 'replay.json').exists():
            continue
        rd.mkdir(parents=True, exist_ok=True)
        pre = od / 'cp2' / g / cand(r['lowest_clear'][1], ARM) / BOMB / str(r['lowest_clear'][0])
        rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pre), '--out-prefix',
                               str(rd / 'replay')], str(rd / 'replay.log'))
        if rc != 0:
            sys.exit(f'replay child rc {rc}')
        (rd / 'replay.log').unlink(missing_ok=True)
    res = compute(od)
    res.update(runners=runners, replay_decisions=sum(json.loads(f.read_text())['steps'] for f in od.glob('replay_*/replay.json')))
    (od / 'cp2.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'genuine_clears', 'seed_paired', 'decisions', 'replays', 'replay_decisions',
                                              'D_seed_cluster_bootstrap95_report_only')}, default=str, indent=1))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return e9.cmd_episode(argv)                       # M139's ARM child on the rebound names (both arms)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    s = sub.add_parser('m149-cp2')
    for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--shard', type=int, required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s.add_argument('--label-procs', type=int, default=1)
    s.add_argument('--hard-stop', type=int, required=True)
    s = sub.add_parser('collect')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--results-dir', default=str(RESULTS))
    for name in ('recompute', 'shard-stops'):
        sub.add_parser(name).add_argument('--out-dir', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return m112.cmd_replay(a)
    if a.mode == 'm149-cp2':
        return cmd_runner(a)
    if a.mode == 'shard-stops':
        r = shard_stops(used_before(a.out_dir))
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    if a.mode == 'recompute':
        r, prev = compute(a.out_dir), json.loads((pathlib.Path(a.out_dir) / 'cp2.json').read_text())
        same = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), default=str, sort_keys=True)
                   for k in ('rule', 'genuine_clears', 'seed_paired'))
        print(json.dumps({'verdict': r.get('verdict'), 'cp2_reproduced': same}))
        return 0 if same else 1
    return cmd_collect(a)


if __name__ == '__main__':
    sys.exit(main())
