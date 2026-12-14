#!/usr/bin/env python3
"""M99 (lane A): Stage 1 Lunatic probe with the M98 Bomb rule -- no training, no tuning.

Brief claude/taisei-rsi-worker-brief-20261210-g.md task M99 (unchanged in brief 2026-12-11, rank 4; supervisor
Cycle 63). Runs only if M98 is SUPPORTED or INDETERMINATE (the M98 result event on the ledger; skipped on FALSIFIED).

THIN WRAPPER over research/rsi/m98_shield_bomb.py (pinned by sha256, M98_SHA): M98's episode child (M93's child unchanged
+ M97's read-only observer + tti_shield_bomb's Bomb env; guard BombGuard(M93 ExtGuard h 30 fallback on)) runs with
only module constants rebound (task, out dir, stage / difficulty, seeds, seed gate, child path). Arms as M98: BOMB
(the M98 rule) and CONTROL = S30F (report-only here). Policy: M75 index-107 per lineage 48500 / 48600 / 48700.
Difficulty 4 (Lunatic), Stage 1, 20k cap, deterministic; M56 observer fails closed unless the simulator reports 4.
Genuine clear: M98's reading of M97's checks with difficulty values == [4].

CP1 (val, local): Lunatic 135500-135507 x 3 lineages; BOMB 24 episodes, then CONTROL 24 (report-only, cut first).
  PASS iff BOMB genuine clears >= 2 / 24 AND every BOMB reported clear is genuine. -> CP2.
CP2 (dev 42152-42167 Lunatic, BOMB only, 3 lineages = 48 episodes; only after a passed CP1 measurement event).
SUPPORTED iff dev BOMB genuine clears >= 3 / 48 AND the lowest-seed dev BOMB clear (ties: lowest lineage) replays
  digest-equal. FALSIFIED iff CP1 BOMB 0 / 24. Else INDETERMINATE.
Report: Bombs per episode, death times (decision index of each life loss), CONTROL numbers (CP1).
Budget: <= 1.2M expected, hard stop 1.5M = CP1 700,000 + CP2 750,000 + replay 25,000.
Modes: episode (child), replay (child), cp1, cp2 (local runs), compute, recompute.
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
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m98_shield_bomb as m98  # noqa: E402

M98_SHA = 'f40ef9069de5dfd080107e66b19f8fa14f929f2c8efc747872f3d2d7f781b797'
TASK_ID = 'M99'
PREREG_MARK = 'M99 preregistration'
OUT_DIR = HERE / 'evidence' / 'm99_lunatic_bomb_20261211'
LUNATIC = 4
GROUP = 's1l'
SEEDS = list(range(135500, 135508))
DEV_SEEDS = list(range(42152, 42168))
CP1_HARD_STOP, CP2_HARD_STOP, REPLAY_LIMIT = 700_000, 750_000, 25_000
BUDGET, TOTAL_HARD_STOP = 1_200_000, 1_500_000
CP1_MIN, CP2_MIN = 2, 3
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def m98_result():
    """The verdict of the M98 result event on the ledger (None if absent)."""
    for e in m98._events():
        m = e.get('metrics') or {}
        if m.get('task') == 'M98' and m.get('checkpoint') == 'result':
            return m.get('verdict')
    return None


def cp1_passed():
    for e in m98._events():
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and m.get('task') == TASK_ID and m.get('checkpoint') == 'CP1' \
                and e.get('status') == 'succeeded':
            return True
    return False


def seed_allowed(a):
    seed = int(a.seed)
    if seed in m98.SEALED or a.cand not in m98.CANDS or a.arm not in m98.ARMS or a.identity or a.check:
        return False
    if (int(a.stage), int(a.difficulty)) != (1, LUNATIC):
        return False
    if m98.prereg_id() is None or m98_result() not in ('SUPPORTED', 'INDETERMINATE'):
        return False
    if a.dev:
        return seed in DEV_SEEDS and a.arm == m98.BOMB and cp1_passed()
    return seed in SEEDS


def rebind():
    if m98.sha256(HERE / 'm98_shield_bomb.py') != M98_SHA:
        raise SystemExit('m98_shield_bomb.py differs from the pinned M98 driver (sha256)')
    m98.TASK_ID, m98.PREREG_MARK, m98.OUT_DIR = TASK_ID, PREREG_MARK, OUT_DIR
    m98.STAGE, m98.DIFF, m98.GROUP = 1, LUNATIC, GROUP
    m98.SEEDS = list(SEEDS)
    m98.CHECK_SEED = None
    m98.seed_allowed = seed_allowed
    m98.ME = list(ME)
    return m98                      # m98.check_pins then checks OUT_DIR/pins.json (= m98.pins() at the M99 prereg)


# ------------------------------------------------------------------ pure rules (tested)
def cp1_rule(bomb_genuine, bomb_reported):
    ok = bomb_genuine >= CP1_MIN and bomb_genuine == bomb_reported
    return {'pass': ok, 'bomb_genuine_clears': bomb_genuine, 'bomb_reported_clears': bomb_reported,
            'min': CP1_MIN, 'falsified': bomb_genuine == 0}


def final_rule(cp1_bomb_genuine, dev_genuine=None, replay_ok=False):
    if cp1_bomb_genuine == 0:
        return 'FALSIFIED'
    if dev_genuine is not None and dev_genuine >= CP2_MIN and replay_ok:
        return 'SUPPORTED'
    return 'INDETERMINATE'


# ------------------------------------------------------------------ runs (local)
def specs(cp):
    s = []
    if cp == 'cp1':
        for arm in (m98.BOMB, m98.CONTROL):            # BOMB first; CONTROL report-only is cut first
            for p in m98.PARENTS:
                s += [(GROUP, f'm75_arm_of_{p}', 1, LUNATIC, x, arm, False) for x in SEEDS]
    else:
        for p in m98.PARENTS:
            s += [(GROUP, f'm75_arm_of_{p}', 1, LUNATIC, x, m98.BOMB, True) for x in DEV_SEEDS]
    return s


def cmd_run(a, cp):
    m98m = rebind()
    m93 = m98m.bind()
    if m98m.prereg_id() is None:
        sys.exit('M99 needs its preregistration')
    if m98_result() not in ('SUPPORTED', 'INDETERMINATE'):
        sys.exit(f'M99 runs only if M98 is SUPPORTED or INDETERMINATE (ledger: {m98_result()})')
    if cp == 'cp2' and not cp1_passed():
        sys.exit('CP2 needs a passed CP1 measurement event')
    out = OUT_DIR / cp
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / 'budget.json', CP1_HARD_STOP if cp == 'cp1' else CP2_HARD_STOP)
    errs = m93.run_episodes(a, out, bud, specs(cp))
    print(json.dumps({'errors': errs, 'charged': sum(bud.meta['charged'].values())}))
    return 1 if errs else 0


def _eps(cp, arms, seeds):
    return m98.load_episodes(OUT_DIR, cp=cp, seeds=seeds, arms=arms)


def compute(cp1_only=False):
    rebind()
    out = {}
    eb = _eps('cp1', (m98.BOMB,), SEEDS)
    if eb is None:
        return {'verdict': 'INCOMPLETE'}
    rb, gb = m98.arm_report(eb, m98.BOMB, OUT_DIR)
    r1 = cp1_rule(rb['genuine_clears'], rb['reported_clears'])
    ec = _eps('cp1', (m98.CONTROL,), SEEDS)
    rc = m98.arm_report(ec, m98.CONTROL, OUT_DIR)[0] if ec is not None else None
    out['cp1'] = {'rule': r1, 'bomb': rb, 'control_report_only': rc, 'death_steps_bomb': _deaths(eb),
                  'decisions': _charged('cp1')}
    if cp1_only:
        return out
    dev_gen, low, replay_ok, rep2 = None, None, False, None
    e2 = _eps('cp2', (m98.BOMB,), DEV_SEEDS)
    if e2 is not None:
        rep2, g2 = m98.arm_report(e2, m98.BOMB, OUT_DIR)
        dev_gen = rep2['genuine_clears']
        low = m98.lowest_clear([(c, s, ok) for (c, s), (ok, _) in g2.items()])
        rp = OUT_DIR / 'replay' / 'replay.json'
        rj = json.loads(rp.read_text()) if rp.exists() else None
        replay_ok = bool(rj and rj.get('pass') and low and [int(rj['seed']), m98.lineage_of(rj['cand'])] == low)
        out['cp2'] = {'bomb': rep2, 'lowest_dev_clear': low, 'replay': rj, 'death_steps_bomb': _deaths(e2),
                      'decisions': _charged('cp2')}
    out['verdict'] = final_rule(rb['genuine_clears'], dev_gen, replay_ok)
    out['rule'] = {'cp1_bomb_genuine': rb['genuine_clears'], 'dev_bomb_genuine': dev_gen, 'replay_ok': replay_ok,
                   'cp1_min': CP1_MIN, 'cp2_min': CP2_MIN}
    return out


def _deaths(eps):
    return {f"{x['cand']}/{x['seed']}": [d['step'] for d in x['bomb']['life_losses']] for x in eps}


def _charged(cp):
    b = OUT_DIR / cp / 'budget.json'
    return sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None


def cmd_replay_dev(a):
    m93 = rebind().bind()
    e2 = _eps('cp2', (m98.BOMB,), DEV_SEEDS)
    if e2 is None:
        sys.exit('CP2 incomplete')
    g2 = {(x['cand'], x['seed']): m98.genuine(x['ep'], x['obs'], m98.BOMB, LUNATIC) for x in e2
          if x['ep']['report'].get('cleared')}
    low = m98.lowest_clear([(c, s, ok) for (c, s), (ok, _) in g2.items()])
    if low is None:
        print('no dev clear')
        return 0
    rd = OUT_DIR / 'replay'
    rd.mkdir(parents=True, exist_ok=True)
    pre = OUT_DIR / 'cp2' / GROUP / f'm75_arm_of_{low[1]}' / m98.BOMB / str(low[0])
    rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix',
                           str(pre), '--out-prefix', str(rd / 'replay')], str(rd / 'replay.log'))
    (rd / 'replay.log').unlink(missing_ok=True)
    print(json.loads((rd / 'replay.json').read_text()))
    return rc


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        rebind()
        return m98.cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name in ('cp1', 'cp2', 'replay-dev'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s = sub.add_parser('compute')
    s.add_argument('--cp1-only', action='store_true')
    sub.add_parser('recompute')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        rebind()
        return m98.cmd_replay(a)
    if a.mode in ('cp1', 'cp2'):
        return cmd_run(a, a.mode)
    if a.mode == 'replay-dev':
        return cmd_replay_dev(a)
    if a.mode == 'compute':
        r = compute(a.cp1_only)
        name = 'cp1.json' if a.cp1_only else 'final.json'
        (OUT_DIR / name).write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
        print(json.dumps({k: (r[k]['rule'] if k == 'cp1' else r[k]) for k in r if k in ('cp1', 'verdict', 'rule')},
                         default=str))
        return 0
    if a.mode == 'recompute':
        res = {}
        for name, only in (('cp1.json', True), ('final.json', False)):
            p = OUT_DIR / name
            if p.exists():
                new = json.loads(json.dumps(compute(only), sort_keys=True, default=str))
                old = json.loads(p.read_text())
                res[name] = new == old
        print(json.dumps(res))
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
