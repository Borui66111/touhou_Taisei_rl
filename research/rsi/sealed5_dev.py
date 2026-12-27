#!/usr/bin/env python3
"""DEV side of SEALED-5 (brief claude/taisei-rsi-worker-brief-20261218.md, lane A 3). Report only: nothing is chosen from it and there is no verdict.

The agent of SEALED-5 was fixed by the supervisor in Cycle 122, before any number here existed: SHORT-143 lineage 48600 with the final stack (FULL + LASER if M166 is
SUPPORTED, else FULL: m167_hard_one_credit.COUNTED, checked against the ledger), Stage 5 Lunatic, 30,000-frame cap. This plays it on the 16 dev seeds 42152-42167 and
replays the lowest-seed clear. THIN: the episodes are M166's (m166_full_lasers.py, pinned: child, installers, record checks, loader); only names and the seed gate
change. Names no sealed seed; the sealed block is played in a later task by its own driver.
Budget <= 350,000 decisions, replay included. Modes: episode / replay (children), sealed5-dev (runner entry), collect, recompute."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m167_hard_one_credit as m167  # noqa: E402  (pins m166_full_lasers.py and the layers under it; owns the stack rule)

m166, fec, m112, e9, m150 = m167.m166, m167.fec, m167.m112, m167.e9, m167.m150
TASK_ID, LINEAGE, ROW, SEEDS = 'SEALED5-DEV', 48600, 's5l', list(range(42152, 42168))
OUT_DIR, JOB = HERE / 'evidence' / 'sealed5_dev_20261218', 'sealed5-dev-20261218'
LIMIT, CAP = 350_000, m166.CAP30
ME = [sys.executable, '-X', 'utf8', str(pathlib.Path(__file__).resolve())]


def who():
    return {m167.LASER: m166.ARM, m167.FULL: m166.REF}.get(m167.COUNTED)


def seed_allowed(a, events=None):
    return not a.identity and not a.check and not a.dev and a.arm == m166.BOMB and m167.stack_ok(events) and a.cand == m166.cand(LINEAGE, who()) \
        and (int(a.stage), int(a.difficulty)) == (5, 4) and int(a.seed) in SEEDS


def rebind():
    """M166's module under this task's names; M166's and M167's own names are not used after this."""
    m166.PREFIX = {w: f'sealed5dev_{w}_short143_of_' for w in m166.SWITCHES}
    new = dict(TASK_ID=TASK_ID, PREREG_MARK='SEALED5-DEV has no preregistration: report only', OUT_DIR=OUT_DIR, ME=ME, seed_allowed=seed_allowed,
               ALL_CANDS=[m166.cand(p, w) for w in m166.WHO for p in m166.PARENTS], SEEDS={ROW: SEEDS}, STAGES={g: (*m166.SD[g], SEEDS if g == ROW else []) for g in m166.SD})
    vars(m166).update(new)
    m166.REBIND = {**m166.REBIND, **{k: v for k, v in new.items() if k != 'SEEDS'}}
    return m166.bind()


rebind()


def specs():
    return [(ROW, m166.cand(LINEAGE, who()), 5, 4, x, False, CAP + 15) for x in SEEDS]


def cmd_runner(a):
    if not m167.stack_ok():
        sys.exit("SEALED5-DEV: the stack is not fixed by M166's result event yet")
    return fec.run_shard(a, m112.apply(ROW, 'cp1'), specs(), 'dev', int(a.shard))


def summary(eps):
    """The fields of the earlier sealed tables. value = cap if cleared, else alive frames."""
    m112.apply(ROW, 'cp1')
    per = [{'seed': int(x['ep']['seed']), 'cleared': bool(x['ep']['report'].get('cleared')), 'genuine': bool(x['ep']['report'].get('cleared') and m112.genuine(x, ROW)[0]),
            'deaths': int(x['ep']['report']['deaths']), 'bombs': int(x['ep']['report']['bombs_used']), 'alive': int(x['ep']['report']['alive_frames']),
            'frames': int(x['ep']['report']['frames']), 'alive_when_cut': bool(not x['ep']['report'].get('cleared') and int(x['obs']['final']['game_over']) == 0),
            'unexplained_invulnerable': int(x['obs']['invulnerable_unexplained_alive_frames'])} for x in sorted(eps, key=lambda x: int(x['ep']['seed']))]
    n = len(per)
    return {'per_seed': per, 'n': n, 'clears': sum(p['cleared'] for p in per), 'genuine_clears': sum(p['genuine'] for p in per), 'deaths': sum(p['deaths'] for p in per),
            'bombs': sum(p['bombs'] for p in per), 'mean_value30': math.fsum(CAP if p['cleared'] else p['alive'] for p in per) / n,
            'mean_alive_report_only': math.fsum(p['alive'] for p in per) / n, 'alive_when_cut': sum(p['alive_when_cut'] for p in per)}


def compute():
    eps = m166.load(OUT_DIR, 'dev', ROW, who(), parents=[LINEAGE], seeds=SEEDS)
    if eps is None:
        sys.exit('SEALED5-DEV: episodes missing')
    return summary(eps)


def cmd_collect(a):
    if not m167.stack_ok():
        sys.exit('SEALED5-DEV: stack not fixed')
    m93 = m112.apply(ROW, 'cp1')
    _, runners = fec.collect_outputs(m166.RESULTS / JOB, 'dev', OUT_DIR / 'dev')
    r = compute()
    low = min((p['seed'] for p in r['per_seed'] if p['genuine']), default=None)
    f = OUT_DIR / 'replay'
    if low is not None and not (f / 'replay.json').exists():
        f.mkdir(parents=True, exist_ok=True)
        rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix',
                               str(OUT_DIR / 'dev' / ROW / m166.cand(LINEAGE, who()) / m166.BOMB / str(low)), '--out-prefix', str(f / 'replay')], str(f / 'replay.log'))
        if rc != 0:
            sys.exit(f'replay child rc {rc}')
        (f / 'replay.log').unlink(missing_ok=True)
    rp = json.loads((f / 'replay.json').read_text()) if low is not None else None
    used = sum(json.loads((OUT_DIR / 'dev' / 'budget.json').read_text())['charged'].values()) + (rp['steps'] if rp else 0)
    r.update(task=TASK_ID, agent={'lineage': LINEAGE, 'stack': m167.COUNTED, 'switches': m167.SWITCHES[m167.COUNTED], 'by_event': m167.stack_of(m112._events())[1],
                                  'model_sha256': m166.committed_model_sha(m166.cand(LINEAGE, who()))}, row='Stage 5 Lunatic, 30k cap', runners=runners, lowest_clear=low,
             replay=None if rp is None else {k: rp.get(k) for k in ('pass', 'digest_equal', 'steps', 'seed', 'won', 'deaths')}, decisions=used, within_budget=used <= LIMIT)
    (OUT_DIR / 'dev.json').write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: v for k, v in r.items() if k != 'runners'}, indent=1, default=str))
    return 0


def cmd_recompute(_):
    r, prev = compute(), json.loads((OUT_DIR / 'dev.json').read_text())
    same = all(json.dumps(r[k], sort_keys=True) == json.dumps(prev[k], sort_keys=True) for k in r)
    print(json.dumps({'dev_reproduced': same}))
    return 0 if same else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return m166.cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    m150.add_runner_args(sub.add_parser('sealed5-dev'))
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    s = sub.add_parser('collect')
    for k in ('library', 'resource-path'):
        s.add_argument(f'--{k}', required=True)
    sub.add_parser('recompute')
    a = ap.parse_args(argv)
    return {'sealed5-dev': cmd_runner, 'replay': m112.cmd_replay, 'collect': cmd_collect, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
