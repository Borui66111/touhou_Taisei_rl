#!/usr/bin/env python3
"""M142 (lane B, eval only): do the first Lunatic clears (M138) hold on fresh seeds? Calibration task: it corrects the
scoreboard and is not itself a verified improvement.

Brief claude/taisei-rsi-worker-brief-20261215-b.md, lane B section 2 (supervisor Cycle 100).
H142: all three Lunatic rows keep a genuine clear rate >= 6/96 on fresh seeds.

THIN WRAPPER around the pinned M138 driver (m138_lunatic_rows.py 6efd3484..., which rebinds the pinned M136 driver): rows,
seeds and names only. Stacks as chosen by M138 CP1: S2L and S4L = B89-COMBO (K1, cand m106_bomb_of_<p>), S3L = M121 ARM
(K2, cand m136_comb_of_<p>). Episode child, replay, loader checks, reports are M136's / M112's functions; the sharded queue,
collection and seed scan are fresh_eval_common.py's. No pinned file is edited.
Rows (difficulty 4 = Lunatic, checked at reset and every step; 20k cap, deterministic, wall mask on, Bombs allowed): 32 fresh
  seeds x 3 lineages = 96 episodes per row, 288 in total. S2L 180000-180031, S4L 180100-180131, S3L 180200-180231 (lane B
  block 180000-180999, scanned first). Pipelines 180990-180995 reserved by the brief, unused. No dev beyond the step-0
  identity re-runs of two committed episodes, no sealed.
STEP 0 (<= 250,000): pins, model gates, seed scan, M138 dev recount 3 / 4 / 7; one identity per stack vs committed M138 CP2
  episodes 48600 / 42152 (K1 on S2L, K2 on S3L), equal on every field.
CRITERIA (one checkpoint = final). Per row, genuine clears of 96: CONFIRMED >= 6; NOT_CONFIRMED <= 2; else WEAK. H142
  SUPPORTED iff all three rows are CONFIRMED; FALSIFIED iff any row is NOT_CONFIRMED; else INDETERMINATE.
REPORT: per-lineage clears, fresh vs dev rate with Wilson intervals, deaths, boss phase of deaths, Bombs, stock empty at death.
BUDGET: <= 3.6M decisions, hard 4.3M = checks 250,000 + 6 shards (48 eps) x 675,000; jobs <= 330 min. A shard's own worst
  case is 960,720 (M138 CP2 measured ~10.4k per episode = ~0.50M per shard); if a stop ever cut an episode the task would be
  INCOMPLETE, never silently shortened.
Modes: episode / replay (children), step0, m142-cp1 (runner entry, --shard i), collect, recompute, seed-scan.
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
M138_SHA = '6efd3484a66fa281e80091ad84e8e3feb6d80878a9984c4b336f58dc22fbce95'


def check_m138():
    if hashlib.sha256((HERE / 'm138_lunatic_rows.py').read_bytes()).hexdigest() != M138_SHA:
        raise SystemExit('M142: the pinned m138_lunatic_rows.py differs')


check_m138()
import fresh_eval_common as fec  # noqa: E402
import m138_lunatic_rows as m138  # noqa: E402  (pinned; pins m136, which pins m112 / m115 / m121 / the forks)

m136, m112, K1, K2, PARENTS = m138.m136, m138.m112, m138.K1, m138.K2, m138.PARENTS
m115, m121, BOMB, EP, LUNATIC, CAP20 = m136.m115, m136.m121, m136.BOMB, m138.EP, m138.LUNATIC, m138.CAP20
TASK_ID = 'M142'
OUT_DIR = HERE / 'evidence' / 'm142_lunatic_fresh_20261215'
N_SEEDS = 32
GROUPS = ('s2l', 's4l', 's3l')
STACK = {'s2l': K1, 's4l': K1, 's3l': K2}
STAGES = {'s2l': (2, LUNATIC, CAP20, list(range(180000, 180000 + N_SEEDS))),
          's4l': (4, LUNATIC, CAP20, list(range(180100, 180100 + N_SEEDS))),
          's3l': (3, LUNATIC, CAP20, list(range(180200, 180200 + N_SEEDS)))}
SCAN_BLOCK = LANE_B = (180000, 180999)
USED = [(104000, 109999), (120000, 179999), (42152, 42167), (43000, 43099)]
SEALED = set(range(43000, 43100))
DEV_CLEARS = {'s2l': 3, 's4l': 4, 's3l': 7}                # of 48 (M138 CP2)
M138_CP2 = m136.RESULTS / 'm138-cp2-20261215'
P0, S0 = m136.ID_LINEAGE, m136.ID_SEED                     # 48600, 42152
IDENTITIES = {f'{STACK[g]}_{g}': (m136.cand(P0, STACK[g]), STAGES[g][0], LUNATIC, S0,
                                  M138_CP2 / f'cp2-{P0}' / 'cp2' / g / m136.cand(P0, STACK[g]) / BOMB / str(S0))
              for g in ('s2l', 's3l')}
CHECKS_LIMIT, SHARDS, SHARD_STOP = 250_000, 6, 675_000
BUDGET, TOTAL_HARD_STOP = 3_600_000, 4_300_000
JOBS = {'cp1': 'm142-cp1-20261215', 'cp2': 'm142-no-cp2'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
CONFIRMED_MIN, NOT_CONFIRMED_MAX = 6, 2


# ------------------------------------------------------------------ pure rules (tested)
def row_rule(n):
    return 'CONFIRMED' if int(n) >= CONFIRMED_MIN else 'NOT_CONFIRMED' if int(n) <= NOT_CONFIRMED_MAX else 'WEAK'


def rule(clears):
    rows = {g: row_rule(clears[g]) for g in GROUPS}
    h = 'SUPPORTED' if all(v == 'CONFIRMED' for v in rows.values()) else \
        'FALSIFIED' if 'NOT_CONFIRMED' in rows.values() else 'INDETERMINATE'
    return {'rows': rows, 'genuine_clears_of_96': {g: int(clears[g]) for g in GROUPS}, 'H142': h,
            'thresholds': {'confirmed_min': CONFIRMED_MIN, 'not_confirmed_max': NOT_CONFIRMED_MAX}}


def run_specs():
    """Seed-major [(group, cand, stage, diff, seed, dev, worst)]: each row's fixed stack x 3 lineages."""
    return [(g, m136.cand(p, STACK[g]), STAGES[g][0], LUNATIC, STAGES[g][3][i], False, EP)
            for i in range(N_SEEDS) for g in GROUPS for p in PARENTS]


def seed_allowed(a, events=None):
    seed, g = int(a.seed), m136.group_of_sd(a.stage, a.difficulty)
    if seed in SEALED or a.arm != BOMB or a.cand not in m136.ALL_CANDS or a.dev or a.check or g not in GROUPS:
        return False
    if a.identity:
        return any((a.cand, int(a.stage), int(a.difficulty), seed) == v[:4] for v in IDENTITIES.values())
    evs = m112._events() if events is None else events
    return m112.prereg_id(evs) is not None and m136.who_of_arm(a.cand) == STACK[g] and seed in STAGES[g][3]


def seed_scan(block=SCAN_BLOCK):
    return fec.seed_scan(block, LANE_B, USED, TASK_ID, m112._events(), {})


REBIND = dict(TASK_ID=TASK_ID, PREREG_MARK='M142 preregistration', CP1_MARK='M142 CP1', AMEND_A_MARK='M142 Amendment A',
              OUT_DIR=OUT_DIR, STAGES=STAGES, GROUPS=GROUPS, NEW_ROWS=GROUPS, PIPE={}, PIPELINE_SEEDS=[],
              SCAN_BLOCK=SCAN_BLOCK, LANE_B=LANE_B, USED=USED, TEXT_NOT_SEED={}, IDENTITIES=IDENTITIES,
              ID_MANIFEST_DIRS={'m138_cp2': M138_CP2 / f'cp2-{P0}'}, CP1_JOB_WORST=0, CP1_JOB_STOP=0, CP2_JOB_LINE=0,
              REPLAY_RESERVE_ALL=0, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME,
              seed_allowed=seed_allowed, seed_scan=seed_scan, cp2_rows=lambda events: {})


def bind():
    missing = [k for k in REBIND if not hasattr(m136, k)]
    if missing:
        raise SystemExit(f'M142: names not in m136: {missing}')
    for k, v in REBIND.items():
        setattr(m136, k, v)
    return m136.bind()


bind()


# ------------------------------------------------------------------ runner / compute
def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


def cmd_runner(a):
    m93 = m112.apply(GROUPS[0], 'cp1')
    if m112.prereg_id(m112._events()) is None or not checks_passed():
        sys.exit('M142 needs its preregistration and passing step-0 checks')
    if int(a.hard_stop) > SHARD_STOP:
        sys.exit('per-shard hard stop above the line')
    return fec.run_shard(a, m93, fec.shard_of(run_specs(), a.shard, SHARDS), 'cp1', int(a.shard))


def load_row(d, cp, g, task=None, seeds=None, parents=None):
    """One row's episodes (its fixed stack) with M112's integrity checks + M136's record checks; None if any is missing."""
    cs = [m136.cand(p, STACK[g]) for p in (parents or PARENTS)]
    sd = seeds or STAGES[g][3]
    with m115.rebound(TASK_ID=task or TASK_ID, GROUPS=(g,), ALL_CANDS=cs, STAGES={g: (*STAGES[g][:3], sd)}, DEV_SEEDS=sd):
        eps = m112.load(d, cp)
    if eps is None:
        return None
    for x in eps[g]:
        x['who'] = m136.who_of_arm(x['cand'])
    m136._check_records(eps[g])
    return eps[g]


def dev_recount():
    """Genuine clears of the committed M138 CP2 dev episodes per row (runner manifests checked)."""
    out = {}
    for g in GROUPS:
        eps = []
        for p in PARENTS:
            bad = m115.check_manifest(M138_CP2 / f'cp2-{p}')
            if bad:
                raise RuntimeError(f'M138 manifest mismatch {bad[:3]}')
            eps += load_row(M138_CP2 / f'cp2-{p}', 'cp2', g, 'M138', list(range(42152, 42168)), [p])
        m112.apply(g, 'cp1')
        out[g] = m112.arm_report(eps, g)['genuine_clears']
    return out


def compute(out_dir):
    out_dir = pathlib.Path(out_dir)
    rep, gen = {}, True
    for g in GROUPS:
        eps = load_row(out_dir, 'cp1', g)
        if eps is None:
            return {'verdict': 'INCOMPLETE'}
        m112.apply(g, 'cp1')
        r = m112.arm_report(eps, g)
        n, k = len(eps), r['genuine_clears']
        gen = gen and k == r['reported_clears']
        r.update(stack=STACK[g], mechanism=m136.mech_group(eps), fresh_vs_dev={
            'fresh': [k, n], 'fresh_wilson95': fec.wilson(k, n), 'dev': [DEV_CLEARS[g], 48],
            'dev_wilson95': fec.wilson(DEV_CLEARS[g], 48),
            'distinct_seeds_cleared': len({int(x['ep']['seed']) for x in eps if x['ep']['report'].get('cleared')
                                           and m112.genuine(x, g)[0]})})
        rep[g] = r
    out = {'report': rep, 'all_reported_clears_genuine': gen, 'rule': rule({g: rep[g]['genuine_clears'] for g in GROUPS})}
    out['verdict'] = out['rule']['H142']
    b = out_dir / 'cp1' / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


def cmd_collect(a):
    od = pathlib.Path(a.out_dir)
    _, runners = fec.collect_outputs(pathlib.Path(a.results_dir) / JOBS['cp1'], 'cp1', od / 'cp1')
    res = dict(compute(od), runners=runners)
    (od / 'cp1.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'decisions', 'all_reported_clears_genuine')}, default=str,
                     indent=1))
    return 0


def cmd_step0(a):
    m93 = m112.apply(GROUPS[0], 'cp1')
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    cs = sorted({x[1] for x in run_specs()})
    res = {'pins': {x: fec.sha256(HERE / x) for x in ('m138_lunatic_rows.py', 'm136_new_rows.py', *m136.PIN_PREFIX,
                                                      *m136.FULL_PINS)},
           'driver': {x: fec.sha256(HERE / x) for x in (pathlib.Path(__file__).name, 'fresh_eval_common.py')},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'models': {c: {'sha256': fec.sha256(m136.model_path(c)), 'committed': m136.committed_model_sha(c)} for c in cs},
           'dev_recount': dev_recount(), 'seed_scan': seed_scan()}
    static = res['dev_recount'] == DEV_CLEARS and res['seed_scan']['free'] and \
        all(v['sha256'] == v['committed'] for v in res['models'].values())
    ck, jobs, pre = fec.Checks(m93, out / 'budget.json', CHECKS_LIMIT), [], {}
    for k, (c, st, d, seed, _) in IDENTITIES.items():
        g = m136.group_of_sd(st, d)
        pre[k] = out / 'identity' / k / c / BOMB / str(seed)
        if static and not pathlib.Path(f'{pre[k]}.json').exists():
            m112.apply(g, 'cp1')
            jobs.append(lambda k=k, cm=m93.episode_cmd(a, c, st, d, seed, BOMB, pre[k], identity=True):
                        ck.run(f'identity_{k}', cm, pre[k], EP))
    errs = m93.pool_run(jobs, a.nproc)
    if errs or not static:
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
        sys.exit(f'M142 checks failed: static {static}, {errs}')
    res['identity'] = {}
    for k, (c, _, _, _, ref) in IDENTITIES.items():
        eq = m121.identity_compare(pre[k], ref)
        fs = [pathlib.Path(f'{x}.comb.json') for x in (pre[k], ref)]
        eq['comb_record'] = [f.exists() for f in fs] == [True, True] and fs[0].read_text() == fs[1].read_text() \
            if m136.who_of_arm(c) == K2 else not any(f.exists() for f in fs)
        res['identity'][k] = {'ref': str(ref.relative_to(HERE)), 'equal': eq, 'pass': all(eq.values())}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    res['pass'] = bool(static and all(v['pass'] for v in res['identity'].values()))
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'dev_recount', 'identity')}, default=str, indent=1))
    return 0 if res['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ('episode', 'replay'):
        return m136.main(argv)                              # M136's children on the rebound names
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('m142-cp1')
    for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--shard', type=int, required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s.add_argument('--label-procs', type=int, default=1)
    s.add_argument('--hard-stop', type=int, default=SHARD_STOP)
    s = sub.add_parser('step0')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('collect')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--results-dir', default=str(m136.RESULTS))
    s = sub.add_parser('recompute')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'recompute':
        r, prev = compute(a.out_dir), json.loads((pathlib.Path(a.out_dir) / 'cp1.json').read_text())
        same = json.dumps(r.get('rule'), sort_keys=True) == json.dumps(prev.get('rule'), sort_keys=True)
        print(json.dumps({'verdict': r.get('verdict'), 'cp1_reproduced': same}))
        return 0 if same else 1
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    return {'m142-cp1': cmd_runner, 'step0': cmd_step0, 'collect': cmd_collect}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
