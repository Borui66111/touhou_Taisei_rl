#!/usr/bin/env python3
"""M100 (lane B): the fixed M98 shield-triggered Bomb rule on Stage 3 Easy -- no training, no tuning.

Brief claude/taisei-rsi-worker-brief-20261211.md task M100 (rank 2, lane B, after M101; supervisor Cycle 63).
H100: the fixed M98 Bomb rule turns Stage 3 Easy boss-phase life losses into clears.

THIN WRAPPER, no new episode code and no copy of the rule:
  * the Bomb rule = lane A's research/rsi/tti_shield_bomb.py, pinned by sha256 (TSB_SHA, committed with M98's passed
    plumbing check in 1229f79f; never edited here);
  * the driver = lane A's research/rsi/m98_shield_bomb.py, pinned by sha256 (M98_SHA), whose episode / replay / runner
    / collect / checks code runs unchanged; only its module constants are rebound here (task, prereg mark, out dir,
    child path, Stage 3 / Easy / group 's3e', seeds, pipeline seed, identity episode, the two brief ratio thresholds
    1.08 / 1.02) plus its seed-scan function (lane-B block, lane-B rule) -- exactly the binding pattern M93 / M97 use.
    Through it: M93's pinned episode child (3e2b8383..., deterministic argmax, wall mask on, TSKILL3 v1, M56 difficulty
    observer fail closed), M97's read-only observer + genuine_clear (pinned dfb0df97...), tti_shield_bomb.make_bomb_env
    and BombGuard(M93 ExtGuard(h 30, fallback on)).
Arms: base COMBO = M75 index-107 per lineage 48500 / 48600 / 48700 (sha-gated) + S30F. BOMB = Bomb iff shield reason
  'fallback' AND the fallback action's predicted first hit t <= 10 AND stock > 0 AND no Bomb active (movement = the
  fallback action); CONTROL = S30F unchanged (0 Bombs, fail closed).
Seeds (lane B; block 125000-125099 scanned before the preregistration): Stage 3 Easy 125000-125031 x 3 lineages x 2
  arms = 192 paired episodes, 20k cap; pipeline / plumbing seed 125090 (not counted). value20 = 20,000 if cleared
  else alive frames (QA-15).
Genuine clear = m98.genuine (M97's checks; difficulty values == [1] at reset and every step; 'no_bombs' waived for
  the BOMB arm only).
Single checkpoint = final (brief verbatim): SUPPORTED iff BOMB genuine clears >= CONTROL + 10 (of 96) AND BOMB 20k
  mean >= 1.08 x CONTROL AND every BOMB clear genuine AND the lowest-seed BOMB clear (ties: lowest lineage) replays
  digest-equal (fresh process, open loop: movement + Bomb steps). FALSIFIED iff clear gain <= +2 OR mean ratio < 1.02.
  Else INDETERMINATE.
Step 0 (0 decisions, before the preregistration): from M94's committed S30F Stage 3 Easy shield logs
  (fanout/results/m94-run-20261210/run-*/final/s3e/*/s30f/*, 48 episodes), the share of life losses with a shield
  fallback decision among the 30 decisions up to and including the fatal one (m98.step0_stats unchanged). Gate >= 25 %,
  else H100 FALSIFIED (mechanism absent).
Budget: <= 3.0M expected (~2.7M), hard stop 3.5M = checks 0.1M + runs 3 jobs x 1,125,000 (64 x 20,015 = 1,280,960
  worst; a cut removes the last pairs -> INCOMPLETE, reported as such) + replay 0.025M.

Modes: step0, episode / replay (children), checks, m100-run (runner entry, one lineage per job, both arms per seed),
collect, recompute, seed-scan, report-extra (report only: boss-phase deaths, death-time quartiles; added after the
preregistration, no criterion).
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m98_shield_bomb as m98  # noqa: E402  (pinned below)

M98_SHA = 'f40ef9069de5dfd080107e66b19f8fa14f929f2c8efc747872f3d2d7f781b797'   # @ 1229f79f (lane A)
TSB_SHA = 'c3c14a5b65377eda32ec18bdd0e3cb61cb44deb88661d5091b0548898b93ac1e'   # tti_shield_bomb.py @ 1229f79f
M97_SHA = 'dfb0df9710e2ee75e1844d8a3ac502134ab64fbae69d9b72e76c54eb4728f4cf'
M93_SHA = '3e2b8383c7fe181eac410b2d10fa4d1bda43e3bbf2dfe2a1b6415e9430e24d56'
TASK_ID, PREREG_MARK = 'M100', 'M100 preregistration'
OUT_DIR = HERE / 'evidence' / 'm100_s3_bomb_20261211'
RESULTS = HERE / 'fanout' / 'results'
STAGE, EASY, GROUP = 3, 1, 's3e'
SEEDS = list(range(125000, 125032))
CHECK_SEED = 125090
SCAN_BLOCK = (125000, 125099)
LANE_B = (120000, 129999)
# identity: M94's committed S30F Stage 3 Easy episode, Intel runner, lineage 48500, seed 134100 (as CONTROL)
IDENTITY_REF = HERE / 'fanout' / 'results' / 'm94-run-20261210' / 'run-48500' / 'final' / 's3e' / 'm75_arm_of_48500' \
    / 's30f' / '134100'
IDENTITY = ('m75_arm_of_48500', 3, EASY, 134100)
RATIO_SUPPORT, RATIO_FALSIFY = Fraction(108, 100), Fraction(102, 100)
CLEAR_MARGIN, FALSIFY_GAIN = 10, 2
RUN_JOB = 'm100-run-20261211'
STEP0_SRC = HERE / 'fanout' / 'results' / 'm94-run-20261210'
REFERENCE = {'m94_s30f_s3_easy_clears_of_48': 12, 'm94_s30_s3_easy_clears_of_48': 9,
             'm94_s3_easy_mean_value20': {'s30f': '13788.10', 's30': '12620.08'},
             'm97_s30_s3_easy_genuine_clears_of_96': 23, 'm97_s30_s3_easy_mean_value20': '13423.56'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_ORIG_COMPUTE = m98.compute


def check_drivers():
    bad = [f for f, h in (('m98_shield_bomb.py', M98_SHA), ('tti_shield_bomb.py', TSB_SHA),
                          ('m97_s3_clear_confirm.py', M97_SHA), ('m93_shield_sweep.py', M93_SHA))
           if m98.sha256(HERE / f) != h]
    if bad:
        raise SystemExit(f'pinned files changed: {bad}')


def pins_doc():
    return {'m93_shield_sweep.py': M93_SHA, 'm97_s3_clear_confirm.py': M97_SHA, 'tti_shield_bomb.py': TSB_SHA}


# ------------------------------------------------------------------ seed scan (lane B rule)
def seed_scan():
    """M97 / M98 scan rule on M100's block: evidence + fan-out result seed-keyed integers (own dirs skipped), ledger
    seed keys and raw 6-digit ledger text (own events skipped), used ranges of other tasks."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m100_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m100-')
    evs = [e for e in m98._events() if not str(e.get('intervention', '')).startswith(TASK_ID)]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    lo, hi = SCAN_BLOCK
    txt = [(e['event_id'], int(x)) for e in evs for x in re.findall(r'(?<![\d.])\d{6}(?![\d.])', json.dumps(e))
           if lo <= int(x) <= hi]
    used = [(120000, 122999), (123000, 123299), (124000, 124099), (125500, 125599), (42152, 42167), (43000, 43099),
            (104000, 109999), (130000, 139999)]
    hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
    lh = [[i, v] for i, v in led if lo <= v <= hi]
    uo = [u for u in used if u[0] <= hi and lo <= u[1]]
    return {'block': [lo, hi], 'n_block_value_hits': len(hits), 'block_value_hits': hits[:10],
            'ledger_seed_key_hits': lh, 'ledger_text_hits': txt[:10], 'used_overlaps': uo,
            'files_scanned': files + rf, 'seed_integers_scanned': len(vals) + len(rv),
            'in_lane_b': LANE_B[0] <= lo and hi <= LANE_B[1],
            'free': not hits and not lh and not txt and not uo and LANE_B[0] <= lo and hi <= LANE_B[1]}


def compute(out_dir=OUT_DIR):
    r = _ORIG_COMPUTE(out_dir)
    if 'report' in r:
        r['report']['reference'] = dict(REFERENCE)
    return r


def apply():
    """Rebind module constants of the pinned M98 driver (none of its code changes)."""
    check_drivers()
    m98.TASK_ID, m98.PREREG_MARK, m98.OUT_DIR, m98.ME = TASK_ID, PREREG_MARK, OUT_DIR, list(ME)
    m98.STAGE, m98.DIFF, m98.GROUP = STAGE, EASY, GROUP
    m98.SEEDS, m98.CHECK_SEED, m98.SCAN_BLOCKS = list(SEEDS), CHECK_SEED, [SCAN_BLOCK]
    m98.IDENTITY, m98.IDENTITY_REF = IDENTITY, IDENTITY_REF
    m98.RATIO_SUPPORT, m98.RATIO_FALSIFY = RATIO_SUPPORT, RATIO_FALSIFY
    m98.CLEAR_MARGIN, m98.FALSIFY_GAIN = CLEAR_MARGIN, FALSIFY_GAIN
    m98.RUN_JOB, m98.RESULTS = RUN_JOB, RESULTS
    m98.seed_scan = seed_scan
    m98.compute = compute


# ------------------------------------------------------------------ step 0 (0 decisions)
def step0_episodes():
    eps, files = [], []
    for js in sorted(STEP0_SRC.glob('run-*/final/s3e/*/s30f/*.json')):
        if js.name.endswith('.m56meta.json'):
            continue
        pre = str(js)[:-5]
        e = json.loads(js.read_text())
        if e['arm'] != 's30f' or e['difficulty'] != EASY or e['stage'] != STAGE:
            raise RuntimeError(f'unexpected episode {js}')
        eps.append((m98.read_gz(f'{pre}.trace.jsonl.gz'), m98.read_gz(f'{pre}.shield.jsonl.gz'), e['report']['deaths']))
        files.append([str(js.relative_to(HERE)), m98.sha256(js), m98.sha256(f'{pre}.trace.jsonl.gz'),
                      m98.sha256(f'{pre}.shield.jsonl.gz')])
    return eps, files


def cmd_step0(a):
    eps, files = step0_episodes()
    r = m98.step0_stats(eps)
    r.update(episodes=len(eps), source=str(STEP0_SRC.relative_to(HERE)) + '/run-*/final/s3e/*/s30f/', files=files,
             decisions=0, window=f'decisions i-{m98.STEP0_WINDOW - 1} .. i (i = the step with pre alive 1 -> post alive 0)')
    out = pathlib.Path(a.out_dir) / 'step0'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'step0.json').write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: v for k, v in r.items() if k != 'files'}, default=str))
    return 0 if r['pass'] else 1


# ------------------------------------------------------------------ report-only extra (no criterion)
def report_extra(out_dir=OUT_DIR):
    """Per arm: life losses with the M56 boss.active row set at the fatal decision, the boss phase-index histogram at
    those deaths, and the decision-index quartiles of all life losses (report only)."""
    eps = m98.load_episodes(out_dir)
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    res = {}
    for arm in (m98.BOMB, m98.CONTROL):
        boss, hist, ks = 0, {}, []
        for x in (e for e in eps if e['arm'] == arm):
            pre = x['prefix']
            losses = m98.life_loss_indices(m98.read_gz(f'{pre}.trace.jsonl.gz'))
            rows = m98.read_gz(f'{pre}.m56obs.jsonl.gz')
            ks += losses
            for i in losses:
                if i < len(rows) and rows[i][0]:
                    boss += 1
                    hist[str(rows[i][1])] = hist.get(str(rows[i][1]), 0) + 1
        ks.sort()
        res[arm] = {'life_losses': len(ks), 'life_losses_boss_active': boss,
                    'boss_phase_hist_at_death': dict(sorted(hist.items())),
                    'death_k_quartiles': [ks[len(ks) // 4], ks[len(ks) // 2], ks[3 * len(ks) // 4]] if ks else None}
    return res


# ------------------------------------------------------------------ main
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    apply()
    if argv and argv[0] == 'episode':
        return m98.cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    s = sub.add_parser('m100-run')
    for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s.add_argument('--label-procs', type=int, default=1)
    s.add_argument('--hard-stop', type=int, default=m98.JOB_HARD_STOP)
    s = sub.add_parser('checks')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('step0')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s = sub.add_parser('collect')
    for k in ('library', 'resource-path'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--job-id', default=RUN_JOB)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--results-dir', default=str(RESULTS))
    s = sub.add_parser('recompute')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    sub.add_parser('seed-scan')
    s = sub.add_parser('report-extra')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode == 'report-extra':
        r = report_extra(a.out_dir)
        (pathlib.Path(a.out_dir) / 'report_extra.json').write_text(json.dumps(r, indent=1, sort_keys=True) + '\n')
        print(json.dumps(r))
        return 0
    if a.mode == 'replay':
        return m98.cmd_replay(a)
    if a.mode == 'm100-run':
        return m98.cmd_runner(a)
    if a.mode == 'checks':
        pf = pathlib.Path(a.out_dir) / m98.PIN_FILE_NAME
        pf.parent.mkdir(parents=True, exist_ok=True)
        pf.write_text(json.dumps(pins_doc(), indent=1, sort_keys=True) + '\n')
        return m98.cmd_checks(a)
    if a.mode == 'step0':
        return cmd_step0(a)
    if a.mode == 'collect':
        return m98.cmd_collect(a)
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str))
        return 0 if r['free'] else 1
    if a.mode == 'recompute':
        p = pathlib.Path(a.out_dir) / f'{m98.CP}.json'
        new = json.loads(json.dumps(compute(a.out_dir), sort_keys=True, default=str))
        old = json.loads(p.read_text()) if p.exists() else {}
        print(json.dumps({'final_reproduced': new.get('rule') == old.get('rule') and
                          new.get('verdict') == old.get('verdict')}))
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
