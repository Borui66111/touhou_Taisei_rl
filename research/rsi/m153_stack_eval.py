#!/usr/bin/env python3
"""M153 CP2 SECONDARY (lane B): does DBT-179 also help the best stack? ARM plays in M150's DB stack; opened only with M153 CP2.

Brief claude/taisei-rsi-worker-brief-20261216-f.md, lane B 1; criteria fixed in the M153 preregistration (T-20261128-504), runner written afterwards
as announced there. THIN WRAPPER over the pinned M150 driver in M151's pattern: the same episode child, loader, record checks and report; only the
model differs.
ARM = DBT-179 in the DB stack, REF = the committed M150 DB episodes of SHORT-143 on the same seeds: S3L 180200-180215 (M150 CP1), S4L 175200-175215 and
S5N 185100-185115 (M150 CP2); 3 lineages = 144 pairs.
RULE: "candidate for the stack" iff D >= +10 of 144 AND R >= 1.03 (it would still need fresh seeds). D <= -10 -> the stack keeps SHORT-143. Else open.
Modes: episode (child), m153-stack (runner entry, --shard i), shard-stops, collect, recompute.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m153_learned_eval as ev  # noqa: E402
import m150_death_bomb as m150  # noqa: E402

m144, m145, fec, e9, m112 = m150.m144, m150.m145, m150.fec, m150.e9, m150.m112
if fec.sha256(HERE / 'm150_death_bomb.py') != ev.tr.PINS['m150_death_bomb.py']:
    raise SystemExit('M153: the pinned m150_death_bomb.py differs')
TASK_ID, OUT_DIR, PARENTS, BOMB = ev.TASK_ID, ev.OUT_DIR / 'stack', ev.PARENTS, m150.BOMB
ARM, REF, WHO = m150.ARM, m150.REF, (m150.ARM,)
STAGES = {'s3l': (3, 4, 20_000, list(range(180200, 180216))), 's4l': (4, 4, 20_000, list(range(175200, 175216))),
          's5n': (5, 2, 30_000, list(range(185100, 185116)))}
REF_CP = {'s3l': 'cp1', 's4l': 'cp2', 's5n': 'cp2'}
ROWS = GROUPS = tuple(STAGES)
ARM_PREFIX = 'm153_db_dbt179_of_'
SHARDS, JOB = 6, 'm153-stack-20261216'
CAND_D, CAND_R, KEEP_D = 10, Fraction(103, 100), -10
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
lineage_of = e9.lineage_of


def cand(p, who=ARM):
    if who != ARM:
        raise ValueError('only the ARM plays here')
    return f'{ARM_PREFIX}{p}'


ALL_CANDS = [cand(p) for p in PARENTS]


def who_of_arm(c):
    if str(c).startswith(ARM_PREFIX):
        return ARM
    raise ValueError(f'not an M153 stack candidate: {c}')


def _learned(c):
    who_of_arm(c)
    return ev.cand(lineage_of(c), ev.ARM)


def model_path(c):
    return ev.model_path(_learned(c))


def committed_model_sha(c):
    return ev.committed_model_sha(_learned(c))


def epw(g):
    return e9.EPW[STAGES[g][2]]


# ------------------------------------------------------------------ pure rules (tested)
def stack_rule(v, c, all_genuine):
    """v[row][who] values, c[row][who] genuine clears."""
    per = {g: {'D': int(c[g][ARM]) - int(c[g][REF]), 'ratio': e9.ratio(v[g][ARM], v[g][REF]), 'pairs': len(v[g][ARM])} for g in v}
    d, r = sum(x['D'] for x in per.values()), fec.mean(x['ratio'] for x in per.values())
    o = 'INTEGRITY_STOP' if not all_genuine else 'CANDIDATE' if d >= CAND_D and r >= CAND_R else 'KEEP_SHORT143' if d <= KEEP_D else 'OPEN'
    return {'D': d, 'R': r, 'per_row': per, 'verdict': o}


def run_specs():
    per = [(g, p) for p in PARENTS for g in ROWS]
    out = []
    for i in range(16):
        for k in range(len(per)):
            g, p = per[(2 * i + k) % len(per)]
            out.append((g, cand(p), STAGES[g][0], STAGES[g][1], STAGES[g][3][i], False, epw(g)))
    return out


def shard_worst(i):
    return sum(s[-1] for s in fec.shard_of(run_specs(), i, SHARDS))


def seed_allowed(a, events=None):
    g = e9.group_of_sd(a.stage, a.difficulty)
    if int(a.seed) in m144.SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or a.identity or a.check or g not in ROWS:
        return False
    evs = m112._events() if events is None else events
    return ev.prereg_id(evs) is not None and ev.cp2_open(evs) and int(a.seed) in STAGES[g][3]


REBIND = dict(TASK_ID=TASK_ID, PREREG_MARK=ev.PREREG_MARK, CP1_MARK=ev.CP1_MARK, AMEND_A_MARK=ev.AMEND_A_MARK, OUT_DIR=OUT_DIR, STAGES=STAGES,
              GROUPS=GROUPS, PIPE={}, PIPELINE_SEEDS=[], SCAN_BLOCK=ev.SCAN_BLOCKS[0], LANE_A=ev.LANE_B, USED=ev.USED, IDENTITIES={}, CHECKS_LIMIT=0,
              CP1_JOB_WORST=0, CP1_JOB_STOP=0, CP2_JOB_LINE=0, BUDGET=ev.BUDGET, TOTAL_HARD_STOP=ev.TOTAL_HARD_STOP, JOBS={'cp2': JOB}, ME=ME, WHO=WHO,
              ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path, committed_model_sha=committed_model_sha,
              seed_allowed=seed_allowed, seed_scan=ev.seed_scan)


def bind():
    missing = [k for k in REBIND if not hasattr(e9, k)]
    if missing:
        raise SystemExit(f'M153: names not in m139_hard_eval: {missing}')
    for k, v in REBIND.items():
        setattr(e9, k, v)
    return e9.bind()


bind()


def cmd_runner(a):
    m93, evs = m112.apply(ROWS[0], 'cp1'), m112._events()
    if ev.prereg_id(evs) is None or not ev.cp2_open(evs) or not ev.training_passed():
        sys.exit('M153 stack episodes need the preregistration, a passing training report and an open CP2')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    if int(a.hard_stop) > shard_worst(a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, fec.shard_of(run_specs(), a.shard, SHARDS), 'stack', int(a.shard))


def load_arm(g):
    keep = m145.SHORT_SHA
    try:
        m145.SHORT_SHA = {p: committed_model_sha(cand(p)) for p in PARENTS}
        return m150.load_own(OUT_DIR, 'stack', g, ARM, seeds=STAGES[g][3])
    finally:
        m145.SHORT_SHA = keep


def load_ref(g):
    """Committed M150 DB episodes (audited): {(lineage, seed): (genuine clear, value)} from the evidence copy; every clear checked against M97's flags."""
    out = {}
    for p in PARENTS:
        for s in STAGES[g][3]:
            f = m150.OUT_DIR / REF_CP[g] / g / f'{m150.ARM_PREFIX}{p}' / BOMB / str(s)
            e, o = json.loads(pathlib.Path(f'{f}.json').read_text()), json.loads(pathlib.Path(f'{f}.m97obs.json').read_text())['final']
            if (e['seed'], e['stage'], e['difficulty'], e['cap'], e['model_sha256']) != (s, *STAGES[g][:3], m145.SHORT_SHA[p]):
                raise RuntimeError(f'REF record mismatch {f}')
            won = bool(e['report'].get('cleared'))
            if won and not (o['episode_status'] == 2 and o['stage_clear'] and not o['game_over'] and not o['continues_used']):
                raise RuntimeError(f'REF clear not genuine {f}')
            out[(p, s)] = (won, STAGES[g][2] if won else int(e['report']['alive_frames']))
    return out


def compute():
    v, c, rep, pr, gen = {}, {}, {}, {}, True
    for g in ROWS:
        eps = load_arm(g)
        if eps is None:
            return {'verdict': 'INCOMPLETE'}
        r, o, ref = m150.report(eps, g), m144.outcomes(eps, g), load_ref(g)
        gen = gen and r['genuine_clears'] == r['reported_clears'] and r['all_episodes_stage_ok'] and not r['anatomy']['db_bad']
        if sorted(o) != sorted(ref):
            raise RuntimeError('unpaired')
        v[g] = {ARM: [o[k][1] for k in sorted(o)], REF: [ref[k][1] for k in sorted(ref)]}
        c[g] = {ARM: r['genuine_clears'], REF: sum(x[0] for x in ref.values())}
        pr[g] = ev.paired({k: bool(x[0]) for k, x in o.items()}, {k: x[0] for k, x in ref.items()})
        rep[g] = {k: r[k] for k in ('per_lineage_genuine_clears', 'anatomy', 'mean_value')}
    return {**stack_rule(v, c, gen), 'genuine_clears': c, 'paired': pr, 'report': rep}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return m150.cmd_episode(argv)                               # M150's child on the rebound names
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('m153-stack')
    for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s.add_argument('--label-procs', type=int, default=1)
    s.add_argument('--shard', type=int, required=True)
    s.add_argument('--hard-stop', type=int, required=True)
    for name in ('collect', 'recompute'):
        sub.add_parser(name)
    a = ap.parse_args(argv)
    if a.mode == 'm153-stack':
        return cmd_runner(a)
    if a.mode == 'collect':
        fec.collect_outputs(ev.RESULTS / JOB, 'stack', OUT_DIR / 'stack')
    r, f = ev.jsonable(compute()), OUT_DIR / 'stack.json'
    if a.mode == 'collect':
        f.write_text(json.dumps(r, indent=1, sort_keys=True) + '\n')
    elif r != json.loads(f.read_text()):
        sys.exit('recompute differs')
    print(json.dumps({k: r.get(k) for k in ('verdict', 'D', 'R', 'genuine_clears', 'paired')}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
