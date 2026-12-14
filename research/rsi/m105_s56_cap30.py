#!/usr/bin/env python3
"""M105 (lane B): Stage 5 + Stage 6 Easy at a 30k stage-length cap with the fixed M98 Bomb rule -- no training.

Brief claude/taisei-rsi-worker-brief-20261211-c.md task M105 (rank 2, lane B; supervisor Cycle 65 / dispatch Cycle 66).
H105: with a cap that fits the stage length, the BOMB agent (COMBO M75-107 + S30F + M98 rule, pinned, unchanged)
clears Stage 5 and Stage 6 Easy. One result per stage (M105-S5, M105-S6).

THIN WRAPPER over the pinned M104 driver (m104_s56_easy_bomb.py 3dac7351...), which itself is a thin wrapper over the
pinned M98 driver (f40ef906...; tti_shield_bomb.py c3c14a5b..., M93 child 3e2b8383..., M97 observer dfb0df97...) and the
pinned m89_hard_probe.py child (8235d43c..., NONE = policy alone, report only). No pinned file is edited; only module
constants are rebound, plus three cap-only rebinds (all stated in the preregistration and tested):
  1. the episode cap: m93.CAP, m89.CAP, m98.CAP = 30,000 (max_frames of the native env; the episode file's 'cap');
     per-episode worst case 30,015; replay limit 30,015;
  2. the per-episode value: m93.value20 -> value_cap (30,000 if cleared else alive frames, i.e. M85's clear-as-cap
     value with the cap 30,000; m89's value20 already reads m89.CAP). The pinned children keep the key name 'value20';
     in M105 files that key holds this 30k-cap value (checked fail-closed in every compute);
  3. the genuine-clear check: m98.genuine -> genuine30 = the pinned m98.genuine (M97's checks, Bombs allowed for BOMB,
     difficulty == [1]) except M97's 'before_cap' check (frames < 20,000) is replaced by frames < 30,000. Nothing else
     differs. Plus M104's stage observer / stage check (stage values == [stage] at reset and every step, final
     stage_id == stage), unchanged.
Stage 5 / Stage 6, Easy (1), Reimu A, deterministic, 30k cap.

Seeds (lane B; block 126000-126199 scanned in step 0): CP1 val Stage 5 126000-126007, Stage 6 126100-126107 (x 3
  lineages); pipelines 126090 (S5) / 126190 (S6) (step 0, not counted); CP2 dev 42152-42167 x 3 lineages, BOMB only,
  per passing stage. No sealed seed. Lane A's 136000-136999 never touched.
Step 0 per stage (before the preregistration; a stage whose step 0 fails is dropped, with the reason written): M104's
  step 0 at the 30k cap (stage + difficulty [1] reported every state for BOMB and NONE on the pipeline seed; native
  WON / stage_clear 1 / stage_id on a clear, or flags present and 0 if none clears -- disclosed; BOMB pipeline replays
  digest-equal), and the cap is 30,000 in every step-0 episode file.
CP1 per stage (runners, one job per lineage, both stages; BOMB first, then NONE, cut first): PASS iff BOMB >= 1/24
  genuine at 30k; >= 2/24 unambiguous (self-continue into CP2); exactly 1/24 borderline (stop, wake the supervisor).
CP2 per passing stage (dev 42152-42167, BOMB 48, 30k; only after a succeeded CP1 measurement event for that stage with
  cp1_pass and cp1_unambiguous true): SUPPORTED per stage iff dev >= 3/48 genuine AND the lowest-seed dev clear (ties:
  lowest lineage) replays digest-equal. FALSIFIED per stage iff CP1 0/24 AND BOMB CP1 30k mean < 1.20 x NONE CP1 30k
  mean. Else INDETERMINATE.
Report: clears under 20k as well as 30k; death times k and boss phase; Bombs per episode; alive-at-cap count; Bomb
  requests made while the player was dead (no native effect); plus a report-only diagnosis of M104 S6's 87 requests
  vs 21 confirmed Bombs from its committed files (mode diag-m104).
Budget: <= 4.0M expected, hard stop 4.5M: step 0 <= 185,000; CP1 3 jobs x 700,000 (16 BOMB x 30,015 = 480,240 worst
  first, then NONE, cut first); CP2 3 jobs x 490,000 per passing stage (16 x 30,015 = 480,240), launched only if
  decisions so far + n_stages x (3 x 490,000 + 30,015) <= 4,500,000.

Modes: episode / replay (children), step0, m105-cp1 / m105-cp2 (runner entries), collect, recompute, seed-scan,
diag-m104.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
import m104_s56_easy_bomb as m104  # noqa: E402  (pinned below)

m98, m89, m97 = m104.m98, m104.m89, m104.m97
M104_SHA = '3dac73515c14c7ea32edb440b00aad9be39491b156e14fd753118b4a8803392f'
M100_SHA = '648205c6fac23381c34329753e78e918db0e095269a281ef78eeeb828b2a2afc'
TASK_ID, PREREG_MARK = 'M105', 'M105 preregistration'
OUT_DIR = HERE / 'evidence' / 'm105_s56_cap30_20261211'
M104_DIR = HERE / 'evidence' / 'm104_s56_easy_bomb_20261211'
STAGES = {5: {'group': 's5e', 'val': list(range(126000, 126008)), 'check': 126090},
          6: {'group': 's6e', 'val': list(range(126100, 126108)), 'check': 126190}}
SCAN_BLOCK = (126000, 126199)
CAP, EP_SLACK = 30_000, 15
CAP20 = 20_000                                    # report only (clears under 20k)
EP_WORST = CAP + EP_SLACK
STEP0_LIMIT, CP1_JOB_STOP, CP2_JOB_STOP, REPLAY_LIMIT = 185_000, 700_000, 490_000, CAP + EP_SLACK
BUDGET, TOTAL_HARD_STOP = 4_000_000, 4_500_000
JOBS = {'cp1': 'm105-cp1-20261211', 'cp2': 'm105-cp2-20261211'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
USED = [(120000, 122999), (123000, 123299), (124000, 124099), (125000, 125099), (125500, 125899),
        (42152, 42167), (43000, 43099), (104000, 109999), (130000, 139999)]

_ORIG = {'apply': m104.apply, 'cp1_compute': m104.cp1_compute, 'cp2_compute': m104.cp2_compute,
         'm98_genuine': m98.genuine}


def check_pins():
    if m98.sha256(HERE / 'm104_s56_easy_bomb.py') != M104_SHA:
        raise SystemExit('m104_s56_easy_bomb.py differs from the pinned M104 driver (sha256)')
    if m98.sha256(HERE / 'm100_s3_bomb.py') != M100_SHA:
        raise SystemExit('m100_s3_bomb.py differs from its pin (sha256)')
    m104.check_drivers()


# ------------------------------------------------------------------ cap-only rebinds (tested)
def value_cap(rep):
    """M85's clear-as-cap value with the cap 30,000: 30,000 if cleared, else alive frames."""
    return CAP if rep.get('cleared') else int(rep['alive_frames'])


def genuine30(ep, obs, arm, diff=None):
    """The pinned m98.genuine with ONLY M97's 'before_cap' check moved from frames < 20,000 to frames < 30,000."""
    _, fails = _ORIG['m98_genuine'](ep, obs, arm, diff)
    rest = set(fails) - {'before_cap'}
    if not int(ep['report']['frames']) < CAP:
        rest.add('before_cap')
    rest = sorted(rest)
    return not rest, rest


def apply(stage=5, cp='cp1'):
    """M104's binding (constants rebound below) + the three cap-only rebinds."""
    check_pins()
    r = _ORIG['apply'](stage, cp)
    import m93_shield_sweep as m93
    m93.CAP, m89.CAP, m98.CAP, m98.EP_WORST, m98.REPLAY_LIMIT = CAP, CAP, CAP, EP_WORST, REPLAY_LIMIT
    m93.value20 = value_cap
    m98.genuine = genuine30
    return r


def bind_m104():
    """Rebind the pinned M104 driver's module constants and entry points to M105 (its code is unchanged)."""
    m104.TASK_ID, m104.PREREG_MARK, m104.OUT_DIR, m104.ME = TASK_ID, PREREG_MARK, OUT_DIR, list(ME)
    m104.STAGES, m104.SCAN_BLOCK, m104.JOBS = STAGES, SCAN_BLOCK, JOBS
    m104.CAP, m104.EP_WORST = CAP, EP_WORST
    m104.STEP0_LIMIT, m104.CP1_JOB_STOP, m104.CP2_JOB_STOP, m104.REPLAY_LIMIT = (STEP0_LIMIT, CP1_JOB_STOP,
                                                                                 CP2_JOB_STOP, REPLAY_LIMIT)
    m104.BUDGET, m104.TOTAL_HARD_STOP = BUDGET, TOTAL_HARD_STOP
    m104.apply, m104.seed_scan = apply, seed_scan
    m104.cp1_compute, m104.cp2_compute = cp1_compute, cp2_compute


# ------------------------------------------------------------------ seed scan (M104's rule on M105's block)
def seed_scan(block=SCAN_BLOCK):
    """M104's scan rule; own dirs / M105 events skipped. A six-digit number in a ledger event's 'next_action' that only
    names this task's reserved block (the M104-S5 result event points to M105) is listed, not counted as a use."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m105_')
    rv, rf = m72.evidence_seed_values(root=m104.RESULTS, skip_prefix='m105-')
    evs = [e for e in m104._events() if not str(e.get('intervention', '')).startswith(TASK_ID)]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    lo, hi = block
    pat = r'(?<![\d.])\d{6}(?![\d.])'
    txt, resv = [], []
    for e in evs:
        body = {k: v for k, v in e.items() if k != 'next_action'}
        txt += [(e['event_id'], int(x)) for x in re.findall(pat, json.dumps(body)) if lo <= int(x) <= hi]
        resv += [(e['event_id'], int(x)) for x in re.findall(pat, str(e.get('next_action', ''))) if lo <= int(x) <= hi]
    hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
    lh = [[i, v] for i, v in led if lo <= v <= hi]
    uo = [u for u in USED if u[0] <= hi and lo <= u[1]]
    return {'block': [lo, hi], 'n_block_value_hits': len(hits), 'block_value_hits': hits[:10],
            'ledger_seed_key_hits': lh, 'ledger_text_hits': txt[:10], 'reservation_mentions_next_action': resv,
            'used_overlaps': uo, 'files_scanned': files + rf, 'seed_integers_scanned': len(vals) + len(rv),
            'in_lane_b': m104.LANE_B[0] <= lo and hi <= m104.LANE_B[1],
            'free': not hits and not lh and not txt and not uo and m104.LANE_B[0] <= lo and hi <= m104.LANE_B[1]}


# ------------------------------------------------------------------ extra report (report only)
def _check_cap(x):
    e = x['ep']
    if int(e['cap']) != CAP or e['value20'] != value_cap(e['report']):
        raise RuntimeError(f"cap / value integrity failure in {x['prefix']} (fail closed)")


def bomb_request_breakdown(bomb_files):
    """Per Bomb step: alive before? native effect (bombs_used_delta > 0)? steps since the last life loss."""
    out = {'alive_confirmed': 0, 'alive_no_effect': 0, 'dead_confirmed': 0, 'dead_no_effect': 0,
           'dead_no_effect_steps_since_life_loss': [], 'dead_confirmed_steps_since_life_loss': []}
    for b in bomb_files:
        ll = [d['step'] for d in b['life_losses']]
        for x in b['bombs']:
            ok, alive = x['bombs_used_delta'] > 0, bool(x['alive'][0])
            out[f"{'alive' if alive else 'dead'}_{'confirmed' if ok else 'no_effect'}"] += 1
            if not alive:
                prev = [s for s in ll if s <= x['step']]
                out[f"dead_{'confirmed' if ok else 'no_effect'}_steps_since_life_loss"].append(
                    x['step'] - prev[-1] if prev else None)
    for k in ('dead_no_effect_steps_since_life_loss', 'dead_confirmed_steps_since_life_loss'):
        out[k] = sorted(out[k], key=lambda v: (v is None, v))
    out['requests'] = sum(len(b['requests']) for b in bomb_files)
    out['bomb_steps'] = sum(len(b['bombs']) for b in bomb_files)
    deaths = [(d, b) for b in bomb_files for d in b['life_losses']]
    out['life_losses'] = len(deaths)
    out['life_losses_stock_gt0_no_confirmed_bomb_prior_30'] = sum(
        1 for d, b in deaths if (d['stock_before'] or 0) > 0
        and not any(d['step'] - 30 <= y['step'] <= d['step'] for y in b['bombs'] if y['bombs_used_delta'] > 0))
    return out


def extra(eps, stage):
    for x in eps:
        _check_cap(x)
    cl = [x for x in eps if x['ep']['report'].get('cleared') and m104.genuine(x, stage)[0]]
    return {'cap': CAP, 'value_key_note': "key 'value20' in M105 files = clear-as-cap value at the 30k cap",
            'genuine_clears_30k': len(cl),
            'genuine_clears_under_20k': sum(1 for x in cl if int(x['ep']['report']['frames']) < CAP20),
            'clear_frames': sorted(int(x['ep']['report']['frames']) for x in cl),
            'alive_at_cap': sum(1 for x in eps if not x['ep']['report'].get('cleared')
                                and int(x['ep']['report']['frames']) >= CAP),
            'episodes_reaching_20k': sum(1 for x in eps if int(x['ep']['report']['frames']) >= CAP20),
            'confirmed_bombs_per_episode': {f"{x['cand']}/{x['seed']}": sum(
                1 for b in x['bomb']['bombs'] if b['bombs_used_delta'] > 0) for x in eps if x.get('bomb')},
            'bomb_requests': bomb_request_breakdown([x['bomb'] for x in eps if x.get('bomb')])}


def cp1_compute(out_dir=OUT_DIR, stage=5):
    r = _ORIG['cp1_compute'](out_dir, stage)
    if 'rule' not in r:
        return r
    eb = m98.load_episodes(out_dir, cp='cp1', seeds=STAGES[stage]['val'], arms=(m98.BOMB,))
    r['extra_bomb'] = extra(eb, stage)
    en = m104.load_none(out_dir, 'cp1', stage)
    if en is not None:
        for x in en:
            _check_cap(x)
        r['extra_none'] = {'alive_at_cap': sum(1 for x in en if not x['ep']['report'].get('cleared')
                                               and int(x['ep']['report']['frames']) >= CAP),
                           'max_frames': max(int(x['ep']['report']['frames']) for x in en)}
    return r


def cp2_compute(out_dir=OUT_DIR, stage=5):
    r = _ORIG['cp2_compute'](out_dir, stage)
    if 'rule' in r and 'bomb' in r:
        apply(stage, 'cp2')
        eps = m98.load_episodes(out_dir, cp='cp2', seeds=m104.DEV_SEEDS, arms=(m98.BOMB,))
        r['extra_bomb'] = extra(eps, stage)
    return r


# ------------------------------------------------------------------ M104 S6 request diagnosis (report only)
def cmd_diag_m104(a):
    res = {'source': str(M104_DIR.relative_to(ROOT)), 'note': 'report only; M104 committed CP1 files, no episodes'}
    for st, g in ((5, 's5e'), (6, 's6e')):
        files = sorted((M104_DIR / 'cp1' / g).glob('*/bomb/*.bomb.json'))
        res[f's{st}'] = dict(bomb_request_breakdown([json.loads(f.read_text()) for f in files]), episodes=len(files))
    out = pathlib.Path(a.out_dir) / 'diag_m104_bomb_requests.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: {kk: v[kk] for kk in ('requests', 'alive_confirmed', 'alive_no_effect', 'dead_confirmed',
                                              'dead_no_effect', 'life_losses',
                                              'life_losses_stock_gt0_no_confirmed_bomb_prior_30')}
                      for k, v in res.items() if k in ('s5', 's6')}))
    return 0


def cp2_launch_ok(used_so_far, n_stages):
    return used_so_far + n_stages * (3 * CP2_JOB_STOP + REPLAY_LIMIT) <= TOTAL_HARD_STOP


bind_m104()


# ------------------------------------------------------------------ main
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return m104.cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name, stop in (('m105-cp1', CP1_JOB_STOP), ('m105-cp2', 2 * CP2_JOB_STOP)):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=stop)
    s = sub.add_parser('step0')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('collect')
    for k in ('library', 'resource-path', 'cp'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--results-dir', default=str(m104.RESULTS))
    s = sub.add_parser('recompute')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s = sub.add_parser('diag-m104')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return m104.cmd_replay(a)
    if a.mode in ('m105-cp1', 'm105-cp2'):
        cp = a.mode.split('-')[1]
        apply(5, cp)
        if cp == 'cp2':
            n = sum(1 for st in STAGES if m104.cp1_unambiguous_pass(st))
            a.hard_stop = min(int(a.hard_stop), n * CP2_JOB_STOP)
        return m104.cmd_runner(a, cp)
    if a.mode == 'step0':
        apply(5, 'cp1')
        pf = pathlib.Path(a.out_dir) / m98.PIN_FILE_NAME
        pf.parent.mkdir(parents=True, exist_ok=True)
        pf.write_text(json.dumps(m104.pins_doc(), indent=1, sort_keys=True) + '\n')
        return m104.cmd_step0(a)
    if a.mode == 'collect':
        return m104.cmd_collect(a)
    if a.mode == 'diag-m104':
        return cmd_diag_m104(a)
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str))
        return 0 if r['free'] else 1
    if a.mode == 'recompute':
        res = {}
        for cp, fn in (('cp1', cp1_compute), ('cp2', cp2_compute)):
            p = pathlib.Path(a.out_dir) / f'{cp}.json'
            if p.exists():
                old = json.loads(p.read_text())
                for st in (5, 6):
                    if f's{st}' in old:
                        new = json.loads(json.dumps(fn(a.out_dir, st), sort_keys=True, default=str))
                        res[f'{cp}_s{st}_reproduced'] = all(new.get(k) == old[f's{st}'].get(k)
                                                            for k in ('rule', 'verdict', 'extra_bomb'))
        print(json.dumps(res))
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
