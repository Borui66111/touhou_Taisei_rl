#!/usr/bin/env python3
"""M151 (lane B, single run, eval only; opened only by an M150 CP1 pass): first clears on rows nobody has cleared.

Brief claude/taisei-rsi-worker-brief-20261216-d.md, lane B 3 (supervisor Cycle 107).
H151: SHORT-143 in the DB stack (M150's death-bomb rule in the M121 ARM stack) clears Stage 5 Hard, Stage 6 Normal, Stage 5 Lunatic and Stage 6 Hard
at least sometimes.

THIN WRAPPER over the pinned M150 driver (m150_death_bomb.py): the same episode child, model gate, loader, record checks and hit anatomy. DB arm
only, 30k cap, 16 new seeds x 3 lineages = 48 episodes per row: S5H 186000-186015, S6N 186100-186115, S5L 186200-186215, S6H 186300-186315;
pipelines 186990-186993 of 186990-186999. No dev seed, no sealed seed.
STEP 0 (<= 250,000): pins; model gates; seed scan; one DB pipeline (48600) per row with stage and difficulty right at every state + open-loop replay.
CRITERIA (brief, verbatim in substance; per row, no pooling): SUPPORTED iff >= 3/48 genuine clears AND the lowest-seed clear replays digest-equal;
  FALSIFIED iff 0/48; else INDETERMINATE. The claim is a capability of the whole stack, not of the DB rule (there is no REF arm).
BUDGET: <= 4.5M decisions, hard 5.8M. 12 shards of 16 episodes; a shard's stop = min(its own worst case, its equal share of what is left). An episode
  cut by a stop makes the task INCOMPLETE. A crashed episode follows T-20261128-470.
Modes: episode / replay (children), step0, m151-cp1 (runner entry, --shard i), shard-stops, collect, recompute, seed-scan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
M150_SHA256 = '3cf500432de11b6ae1fe5b895ef8094563ebd3373b2018c698e989972347bd6f'


def check_pins():
    if hashlib.sha256((HERE / 'm150_death_bomb.py').read_bytes()).hexdigest() != M150_SHA256:
        raise SystemExit('M151: the pinned m150_death_bomb.py differs')


check_pins()
import m150_death_bomb as m150  # noqa: E402  (pinned)

m145, m144, fec, e9 = m150.m145, m150.m144, m150.fec, m150.e9
m112, m104, m98 = m150.m112, m150.m104, m150.m98
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M151', 'M151 preregistration', 'M151 CP1', 'M151 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm151_first_clears_20261216'
RESULTS, PARENTS, BOMB, CAP30 = m150.RESULTS, list(m150.PARENTS), m150.BOMB, m150.CAP30
ARM, WHO = m150.ARM, (m150.ARM,)
STAGES = {'s5h': (5, 3, CAP30, list(range(186000, 186016))), 's6n': (6, 2, CAP30, list(range(186100, 186116))),
          's5l': (5, 4, CAP30, list(range(186200, 186216))), 's6h': (6, 3, CAP30, list(range(186300, 186316)))}
ROWS = GROUPS = tuple(STAGES)
PIPE = {'s5h': 186990, 's6n': 186991, 's5l': 186992, 's6h': 186993}
SCAN_BLOCKS = ((186000, 186399), (186990, 186999))
SCAN_BLOCK, LANE_B = SCAN_BLOCKS[0], (180000, 189999)
USED = [(104000, 109999), (120000, 181999), (183000, 185299), (185990, 185999), (42152, 42167), (43000, 43099)]
ARM_PREFIX = 'm151_db_short143_of_'
P0 = 48600
CHECKS_LIMIT, SHARDS = 250_000, 12
BUDGET, TOTAL_HARD_STOP = 4_500_000, 5_800_000
JOBS = {'cp1': 'm151-cp1-20261216'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
FIRST = 3


def cand(p, who):
    if who != ARM:
        raise ValueError('M151 has the DB arm only')
    return f'{ARM_PREFIX}{p}'


ALL_CANDS = [cand(p, ARM) for p in PARENTS]
lineage_of = e9.lineage_of


def who_of_arm(c):
    if str(c).startswith(ARM_PREFIX):
        return ARM
    raise ValueError(f'not an M151 candidate: {c}')


def _c150(c):
    who_of_arm(c)
    return m150.cand(lineage_of(c), ARM)


def model_path(c):
    return m150.model_path(_c150(c))


def committed_model_sha(c):
    return m150.committed_model_sha(_c150(c))


def epw(g):
    return e9.EPW[STAGES[g][2]]


# ------------------------------------------------------------------ pure rules (tested)
def row_verdict(genuine, all_genuine, replay_ok):
    if int(genuine) == 0:
        return 'FALSIFIED'
    return 'SUPPORTED' if int(genuine) >= FIRST and all_genuine and replay_ok else 'INDETERMINATE'


# ------------------------------------------------------------------ queue, budget, gates (tested)
def run_specs():
    per = [(g, p) for p in PARENTS for g in ROWS]
    out = []
    for i in range(16):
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
    return {'ok': share > 0 and total <= TOTAL_HARD_STOP, 'stops': stops, 'used': int(used), 'replay_reserve': reserve, 'total_if_all_stop': total}


def seed_allowed(a, events=None):
    """Counted seeds need this task's preregistration AND an open M150 CP2 gate (the brief's condition: M150 CP1 passed)."""
    seed, g = int(a.seed), e9.group_of_sd(a.stage, a.difficulty)
    if seed in m144.SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or a.identity or g not in ROWS:
        return False
    evs = m112._events() if events is None else events
    if not m150.cp2_open(evs):
        return False
    if a.check:
        return seed == PIPE.get(g) and lineage_of(a.cand) == P0
    return m112.prereg_id(evs) is not None and seed in STAGES[g][3]


def seed_scan():
    """M150 (same lane, same brief) may name these blocks only as reserved ranges; its own events are excused like this task's."""
    evs = [e for e in m112._events() if not str(e.get('intervention', '')).startswith('M150')]
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_B, USED, TASK_ID, evs) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


REBIND = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR,
              STAGES=STAGES, GROUPS=GROUPS, PIPE=PIPE, PIPELINE_SEEDS=sorted(PIPE.values()), SCAN_BLOCK=SCAN_BLOCK,
              LANE_A=LANE_B, USED=USED, IDENTITIES={}, CHECKS_LIMIT=CHECKS_LIMIT, CP1_JOB_WORST=0, CP1_JOB_STOP=0,
              CP2_JOB_LINE=0, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME, WHO=WHO,
              ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path,
              committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan)


def bind():
    """Point M139's eval driver (hence M112's module names) at M151, after M150's own import-time bind."""
    missing = [k for k in REBIND if not hasattr(e9, k)]
    if missing:
        raise SystemExit(f'M151: names not in m139_hard_eval: {missing}')
    for k, v in REBIND.items():
        setattr(e9, k, v)
    return e9.bind()


bind()


# ------------------------------------------------------------------ runner
def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


def cmd_runner(a):
    m93, evs = m112.apply(ROWS[0], 'cp1'), m112._events()
    if m112.prereg_id(evs) is None or not checks_passed() or not m150.cp2_open(evs):
        sys.exit('M151 needs its preregistration, passing step-0 checks and an M150 CP1 pass')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    if int(a.hard_stop) > shard_worst(a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, fec.shard_of(run_specs(), a.shard, SHARDS), 'cp1', int(a.shard))


# ------------------------------------------------------------------ compute
def last_hits(eps, n=3):
    """Report only: the last n hits of every episode (frame, boss active, attack index, stock, saved)."""
    out = {}
    for x in eps:
        rows = m98.read_gz(f"{x['prefix']}.m56obs.jsonl.gz")
        hs = m150.hit_anatomy(x['bomb']['life_losses'], x['bomb']['bombs'])[-n:]
        out[f"{lineage_of(x['cand'])}/{x['ep']['seed']}"] = [[h['step'], *(rows[h['step']][:2] if h['step'] < len(rows) else [None, None]),
                                                              h['stock'], int(h['saved'])] for h in hs]
    return out


def compute(out_dir):
    out_dir, rep, rr, ver = pathlib.Path(out_dir), {}, {}, {}
    for g in ROWS:
        eps = m150.load_own(out_dir, 'cp1', g, ARM, seeds=STAGES[g][3])
        if eps is None:
            return {'verdict': 'INCOMPLETE'}
        r = m150.report(eps, g)
        rr[g] = m150._replay(out_dir, g, r['lowest_clear'])
        ok = r['genuine_clears'] == r['reported_clears'] and r['all_episodes_stage_ok'] and not r['anatomy']['db_bad']
        ver[g] = row_verdict(r['genuine_clears'], ok, rr[g]['ok'])
        rep[g] = {**r, 'integrity_ok': ok, 'last_hits': last_hits(eps)}
    b = out_dir / 'cp1' / 'budget.json'
    return {'report': rep, 'replays': rr, 'row_verdicts': ver, 'verdict': ver,
            'genuine_clears': {g: {'db': rep[g]['genuine_clears'], 'of': 48, 'per_lineage': rep[g]['per_lineage_genuine_clears']} for g in ROWS},
            'mean_value': {g: rep[g]['mean_value'] for g in ROWS},
            'decisions': sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None}


def cmd_collect(a):
    m93, od = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    _, runners = fec.collect_outputs(pathlib.Path(a.results_dir) / JOBS['cp1'], 'cp1', od / 'cp1')
    r0 = compute(od)
    if 'replays' not in r0:
        sys.exit('M151 episodes incomplete')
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
    print(json.dumps({k: res.get(k) for k in ('row_verdicts', 'genuine_clears', 'mean_value', 'replays', 'decisions', 'replay_decisions')},
                     default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def cmd_step0(a):
    m93 = m112.apply(ROWS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': {f: fec.sha256(HERE / f) for f in ['m150_death_bomb.py', 'm145_short_fresh.py', *m145.PINS, *m144.PINS, *e9.PIN_PREFIX, *e9.FULL_PINS]},
           'driver': {pathlib.Path(__file__).name: fec.sha256(__file__)},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'library_sha256': fec.sha256(a.library), 'm150_cp1_open': m150.cp2_open(m112._events()),
           'models': {c: {'sha256': fec.sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in ALL_CANDS}, 'seed_scan': seed_scan()}
    res['static'] = {'models': all(x['committed'] is not None and x['sha256'] == x['committed'] for x in res['models'].values()),
                     'seed_block_free': res['seed_scan']['free'], 'm150_cp1_open': res['m150_cp1_open']}

    def save():
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    save()
    print(json.dumps({k: res[k] for k in ('static', 'seed_scan')}, default=str), flush=True)
    if not all(res['static'].values()):
        sys.exit(f"M151 static checks failed: {res['static']}")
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
        ep = m150.load_own(out, 'pipeline', g, ARM, [P0], [x])[0]
        m112.apply(g, 'cp1')
        e = ep['ep']
        res['pipeline'][g] = {'seed': x, 'decisions': e['decisions'], 'deaths': e['report']['deaths'], 'cleared': bool(e['report'].get('cleared')),
                              'cap': e['cap'], 'difficulty_ok': e['difficulty_values'] == [STAGES[g][1]],
                              'stage_ok': m104.stage_ok(m104._stage_rec(ep['prefix']), ep['obs'], STAGES[g][0]), 'anatomy': m150.anatomy([ep]),
                              'genuine': m112.genuine(ep, g) if e['report'].get('cleared') else None}
        r = json.loads(pathlib.Path(f'{rp[g]}.json').read_text())
        res['replay'][g] = {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths', 'won', 'bombs_used')}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    res['pass'] = bool(all(x['difficulty_ok'] and x['stage_ok'] and not x['anatomy']['db_bad'] for x in res['pipeline'].values())
                       and all(x['genuine'] is None or x['genuine'][0] for x in res['pipeline'].values())
                       and all(x['pass'] and x['digest_equal'] for x in res['replay'].values()))
    save()
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'pipeline', 'replay')}, default=str, indent=1))
    return 0 if res['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return m150.cmd_episode(argv)                     # M150's child on the rebound names
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    m150.add_runner_args(sub.add_parser('m151-cp1'))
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
    if a.mode == 'm151-cp1':
        return cmd_runner(a)
    if a.mode == 'shard-stops':
        r = shard_stops(sum(json.loads((pathlib.Path(a.out_dir) / 'checks' / 'budget.json').read_text())['charged'].values()))
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    if a.mode == 'recompute':
        r, prev = compute(a.out_dir), json.loads((pathlib.Path(a.out_dir) / 'cp1.json').read_text())
        same = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), default=str, sort_keys=True)
                   for k in ('row_verdicts', 'genuine_clears', 'mean_value'))
        print(json.dumps({'row_verdicts': r.get('row_verdicts'), 'cp1_reproduced': same}))
        return 0 if same else 1
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    return {'step0': cmd_step0, 'collect': cmd_collect}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
