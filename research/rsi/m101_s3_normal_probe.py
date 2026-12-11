#!/usr/bin/env python3
"""M101 (lane B): Stage 3 Normal first-capability probe -- COMBO (M75 index-107 + S30), no Bombs, no training.

Brief claude/taisei-rsi-worker-brief-20261211.md task M101 (rank 3, lane B, first in the lane-B session; supervisor
Cycle 63). H101: COMBO (M75 index-107 per lineage 48500 / 48600 / 48700, sha-gated, + S30, no Bombs) clears Stage 3 on
Normal (difficulty 2) -- a first capability on a new difficulty of Stage 3.

THIN WRAPPER, no new episode code:
  * COMBO episodes = m97_s3_clear_confirm.cmd_episode (sha M97_SHA, the audited M97 driver: M93's pinned episode child
    3e2b8383... unchanged, arm 's30' = m81.ShieldGuard(h* = 30), M56 difficulty observer fail closed, + M97's read-only
    native observer underneath) with the difficulty constant rebound to Normal (2) and the seed gate rebound to M101's
    seeds. M97's genuine_clear is reused unchanged; with m97.EASY rebound to 2 its 'difficulty_easy' check reads
    "difficulty values == [2]" (the key name is M97's).
  * NONE episodes (report-only reference) = m89_hard_probe.cmd_episode (sha M89_SHA; the policy alone, no shield, M56
    observer fail closed) with its stage / difficulty constants rebound to Stage 3 / Normal, M97's observer underneath.
  * Replay = m97_s3_clear_confirm.cmd_replay (open-loop, fresh process, executed movement actions, skill 0).
Stage 3, Normal (2), Reimu A, deterministic, 20k cap; value20 = 20,000 if cleared else alive frames (QA-15).

Seeds (lane B; block 125500-125599 scanned in step 0): CP1 val 125500-125507 x 3 lineages; pipeline 125590 (step 0,
not counted); CP2 dev 42152-42167 x 3 lineages, COMBO only. No sealed seed.
Step 0 (before the preregistration, fail closed): difficulty 2 accepted and reported 2 at reset and every pre-step
  state (M56 observer) for COMBO and NONE on 125590 (lineage 48500), M97 observer final difficulty 2; the M93 S30
  identity episode (M85 CP1 COMBO 48600 / S3 Easy 108000) reproduces through this binding; block scan 125500-125599.
CP1 pass iff >= 1/24 genuine COMBO clears AND Bombs 0 (24 COMBO episodes). Unambiguous (self-continue into CP2) iff
  >= 2/24 genuine clears AND Bombs 0 (brief header: unambiguous = >= 1 count above the bar); a 1/24 pass stops the
  session for supervisor review.
CP2 (only after a succeeded CP1 measurement event with cp1_pass and cp1_unambiguous true): SUPPORTED iff dev >= 3/48
  genuine clears AND the lowest-seed dev clear (ties: lowest lineage) replays digest-equal.
FALSIFIED iff CP1 0/24 genuine AND COMBO CP1 20k mean < 1.20 x NONE CP1 20k mean. Else INDETERMINATE.
Budget: <= 1.5M expected (~1.0M), hard stop 1.8M: step 0 <= 80,000; CP1 3 jobs x 330,000 (16 x 20,015 = 320,240);
  CP2 3 jobs x 330,000, launched only if decisions so far + 3 x 330,000 + 25,000 (replay) <= 1,800,000.

Modes: episode / replay (children), step0, m101-cp1 / m101-cp2 (runner entries, one lineage per job), collect,
recompute, seed-scan.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m97_s3_clear_confirm as m97  # noqa: E402  (pinned below)
import m89_hard_probe as m89  # noqa: E402  (pinned below)

M97_SHA = 'dfb0df9710e2ee75e1844d8a3ac502134ab64fbae69d9b72e76c54eb4728f4cf'   # @ 5db3ac55 (auditor run 19)
M93_SHA = '3e2b8383c7fe181eac410b2d10fa4d1bda43e3bbf2dfe2a1b6415e9430e24d56'
M89_SHA = '8235d43cd9c731927272ebb2b859fe6d150d2c4c82da9eb2756e9ff558b913bd'
TASK_ID, PREREG_MARK = 'M101', 'M101 preregistration'
OUT_DIR = HERE / 'evidence' / 'm101_s3_normal_probe_20261211'
RESULTS = HERE / 'fanout' / 'results'
PARENTS = [48500, 48600, 48700]
CANDS = [f'm75_arm_of_{p}' for p in PARENTS]
ARM, NONE = 's30', 'none'
STAGE, NORMAL = 3, 2
CP1_SEEDS = list(range(125500, 125508))
CHECK_SEED = 125590
SCAN_BLOCK = (125500, 125599)
DEV_SEEDS = list(range(42152, 42168))
LANE_B = (120000, 129999)
SEALED = set(range(43000, 43100))
CAP, EP_SLACK = 20_000, 15
EP_WORST = CAP + EP_SLACK
STEP0_LIMIT = 80_000
JOB_HARD_STOP = 330_000                       # 16 x 20,015 = 320,240
REPLAY_LIMIT = 25_000
BUDGET, TOTAL_HARD_STOP = 1_500_000, 1_800_000
CP1_MIN, CP1_UNAMB, CP2_SUPPORT, FALSIFY_RATIO = 1, 2, 3, Fraction(120, 100)
CP1_JOB, CP2_JOB = 'm101-cp1-20261211', 'm101-cp2-20261211'
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def check_drivers():
    bad = [n for n, f, h in (('m97', 'm97_s3_clear_confirm.py', M97_SHA), ('m93', 'm93_shield_sweep.py', M93_SHA),
                             ('m89', 'm89_hard_probe.py', M89_SHA)) if m97.sha256(HERE / f) != h]
    if bad:
        raise SystemExit(f'pinned drivers changed: {bad}')


# ------------------------------------------------------------------ ledger gates
def _events():
    return m97._events()


def prereg_id():
    for e in _events():
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK):
            return e['event_id']
    return None


def cp1_unambiguous_pass():
    for e in _events():
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and m.get('task') == TASK_ID and m.get('checkpoint') == 'CP1' \
                and e.get('status') == 'succeeded' and m.get('cp1_pass') is True and m.get('cp1_unambiguous') is True:
            return True
    return False


# ------------------------------------------------------------------ seed gates (tested)
def combo_allowed(a):
    seed = int(a.seed)
    if seed in SEALED or a.arm != ARM or a.cand not in CANDS:
        return False
    if a.identity:
        import m93_shield_sweep as m93
        return (a.cand, int(a.stage), int(a.difficulty), seed) == m93.IDENTITY and not a.dev and not a.check
    if (int(a.stage), int(a.difficulty)) != (STAGE, NORMAL):
        return False
    if a.check:
        return seed == CHECK_SEED and not a.dev
    if a.dev:
        return seed in DEV_SEEDS and prereg_id() is not None and cp1_unambiguous_pass()
    return seed in CP1_SEEDS and prereg_id() is not None


def none_allowed(a):
    seed = int(a.seed)
    if seed in SEALED or a.dev or a.identity or a.cand not in CANDS or (int(a.stage), int(a.difficulty)) != (STAGE, NORMAL):
        return False
    if a.check:
        return seed == CHECK_SEED
    return seed in CP1_SEEDS and prereg_id() is not None


def apply():
    """Rebind module constants of the pinned drivers (no code of theirs changes)."""
    check_drivers()
    m97.TASK_ID, m97.PREREG_MARK, m97.OUT_DIR, m97.ME = TASK_ID, PREREG_MARK, OUT_DIR, list(ME)
    m97.EASY = NORMAL                  # difficulty constant (seed gate + genuine_clear difficulty check -> [2])
    m97.SEEDS, m97.CHECK_SEED = list(CP1_SEEDS), CHECK_SEED
    m97.seed_allowed = combo_allowed
    m89.TASK_ID, m89.PREREG_MARK, m89.ME = TASK_ID, PREREG_MARK, list(ME)
    m89.STAGE, m89.HARD = STAGE, NORMAL
    m89.CP1_SEEDS, m89.CHECK_SEED, m89.DEV_SEEDS = list(CP1_SEEDS), CHECK_SEED, []


# ------------------------------------------------------------------ pure rules (tested)
def value20(rep):
    return CAP if rep.get('cleared') else int(rep['alive_frames'])


def cp1_rule(genuine, bombs, combo_mean, none_mean):
    ok = genuine >= CP1_MIN and bombs == 0
    un = genuine >= CP1_UNAMB and bombs == 0
    stop = None
    if not ok:
        stop = 'FALSIFIED' if genuine == 0 and none_mean is not None and combo_mean < FALSIFY_RATIO * none_mean \
            else 'INDETERMINATE'
    return {'pass': ok, 'unambiguous': un, 'verdict_if_stop': stop,
            'combo_over_none': (combo_mean / none_mean) if none_mean else None}


def cp2_rule(genuine, replay_ok):
    return 'SUPPORTED' if genuine >= CP2_SUPPORT and replay_ok else 'INDETERMINATE'


def death_decisions(trace):
    """Decision indices k where the player went from alive to dead (trace rows [.., pre_alive, post_alive, ..])."""
    return [k for k, r in enumerate(trace) if int(r[3]) == 1 and int(r[4]) == 0]


def cp2_launch_ok(used_so_far):
    return used_so_far + 3 * JOB_HARD_STOP + REPLAY_LIMIT <= TOTAL_HARD_STOP


# ------------------------------------------------------------------ children
def _episode_ns(argv):
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'cand', 'model', 'arm', 'out-prefix'):
        ap.add_argument(f'--{k}', required=True)
    for k in ('stage', 'difficulty', 'seed'):
        ap.add_argument(f'--{k}', type=int, required=True)
    for k in ('dev', 'identity', 'check'):
        ap.add_argument(f'--{k}', action='store_true')
    return ap.parse_args(argv)


def cmd_episode(argv):
    a = _episode_ns(argv[1:])
    if a.arm == NONE:
        if not none_allowed(a):
            sys.exit('M101 NONE: Stage 3 Normal, check seed 125590 / CP1 seeds after the prereg only')
        import m54_stage3_curriculum as m54
        from native_rl import torch_ppo
        m89.check_pins()
        pathlib.Path(a.out_prefix).parent.mkdir(parents=True, exist_ok=True)
        m54._install()
        torch_ppo.TaiseiEnv = m97.make_obs_class(torch_ppo.TaiseiEnv, f'{a.out_prefix}.m97obs.json')
        return m89.cmd_episode(a)
    return m97.cmd_episode(argv)       # m97.bind() -> M93 child with combo_allowed as the seed gate


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library, '--resource-path', a.resource_path]


def episode_cmd(a, cand, seed, arm, prefix, dev=False, check=False, identity=False, stage=STAGE, diff=NORMAL):
    import m93_shield_sweep as m93
    cmd = ME + ['episode', *_lib(a), '--cand', cand, '--model', str(m93.model_path(cand)), '--stage', str(stage),
                '--difficulty', str(diff), '--seed', str(seed), '--arm', arm, '--out-prefix', str(prefix)]
    return cmd + [f for f, on in (('--dev', dev), ('--check', check), ('--identity', identity)) if on]


def ep_job(bud, key, cmd, prefix, worst=EP_WORST):
    import m93_shield_sweep as m93

    def job():
        if pathlib.Path(f'{prefix}.json').exists():
            return
        if not bud.reserve(key, worst):
            raise RuntimeError(f'hard stop at {key}')
        pathlib.Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        rc, wall = m93._run(cmd, f'{prefix}.log')
        j = pathlib.Path(f'{prefix}.json')
        used = worst
        if rc == 0 and j.exists():
            d = json.loads(j.read_text())
            used = d.get('decisions') or d.get('steps')
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{prefix}.log').unlink(missing_ok=True)
    return job


def cp1_specs(p):
    c = f'm75_arm_of_{p}'
    return [(c, s, ARM, False) for s in CP1_SEEDS] + [(c, s, NONE, False) for s in CP1_SEEDS]   # COMBO first


def cp2_specs(p):
    return [(f'm75_arm_of_{p}', s, ARM, True) for s in DEV_SEEDS]


def cmd_runner(a, cp):
    import m93_shield_sweep as m93
    m97.bind()
    if prereg_id() is None:
        sys.exit('M101 needs the M101 preregistration in the ledger')
    if cp == 'cp2' and not cp1_unambiguous_pass():
        sys.exit('M101 CP2 needs a succeeded, unambiguous CP1 measurement')
    p = int(a.parent)
    if p not in PARENTS or int(a.hard_stop) > JOB_HARD_STOP:
        sys.exit('unknown lineage / per-job hard stop above the line')
    out = pathlib.Path(a.out_dir) / 'run'
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / f'budget_{cp}_{p}.json', int(a.hard_stop))
    specs = cp1_specs(p) if cp == 'cp1' else cp2_specs(p)
    jobs = []
    for cand, s, arm, dev in specs:
        pre = out / cp / cand / arm / str(s)
        jobs.append(ep_job(bud, f'{cp}_{cand}_{arm}_{s}', episode_cmd(a, cand, s, arm, pre, dev=dev), pre))
    errs = m93.pool_run(jobs, a.nproc)
    (pathlib.Path(a.out_dir) / 'run_summary.json').write_text(json.dumps(
        {'parent': p, 'cp': cp, 'errors': errs, 'cpu': m93.m85_cpu()}) + '\n')
    return 1 if errs else 0


# ------------------------------------------------------------------ collection / compute
def load(out_dir, cp, arm, seeds):
    import m93_shield_sweep as m93
    run = pathlib.Path(out_dir) / 'run' / cp
    eps = []
    for c in CANDS:
        for s in seeds:
            pre = run / c / arm / str(s)
            if not pathlib.Path(f'{pre}.json').exists():
                return None
            e = json.loads(pathlib.Path(f'{pre}.json').read_text())
            if e['task'] != TASK_ID or e['cand'] != c or e['seed'] != s or e['arm'] != arm or e['stage'] != STAGE \
                    or e['difficulty'] != NORMAL or e['difficulty_values'] != [NORMAL] \
                    or (arm == ARM and e['guard_rows']['inconsistent']):
                raise RuntimeError(f'integrity failure in {pre}')
            obs = json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text())
            if obs['final']['difficulty'] != NORMAL or obs['final']['stage_id'] != STAGE:
                raise RuntimeError(f'observer difficulty / stage mismatch in {pre}')
            tr = m93.read_gz(f'{pre}.trace.jsonl.gz')
            eps.append({'prefix': str(pre), 'ep': e, 'obs': obs, 'boss': m97._boss_reached(pre),
                        'death_k': death_decisions(tr)})
    return eps


def pool(eps, with_genuine=True):
    n = len(eps)
    gen = {}
    for x in eps:
        if x['ep']['report'].get('cleared') and with_genuine:
            gen[(x['ep']['cand'], x['ep']['seed'])] = m97.genuine_clear(x['ep'], x['obs'])
    fat = {k: sum(int(x['ep']['fatal'].get(k) or 0) for x in eps) for k in ('fatal_transitions', 'laser_proximate')}
    mech = [x['ep'].get('mechanism') or {} for x in eps]
    alive, ov = sum(m.get('alive_decisions', 0) for m in mech), sum(m.get('alive_overrides', 0) for m in mech)
    fails = [x for x in eps if not x['ep']['report'].get('cleared')]
    per = {}
    for c in CANDS:
        xs = [x for x in eps if x['ep']['cand'] == c]
        per[str(m97.lineage_of(c))] = {
            'episodes': len(xs), 'reported_clears': sum(1 for x in xs if x['ep']['report'].get('cleared')),
            'genuine_clears': sum(1 for (cc, _), (ok, _) in gen.items() if cc == c and ok),
            'deaths': sum(int(x['ep']['report']['deaths']) for x in xs),
            'mean_value20': Fraction(sum(value20(x['ep']['report']) for x in xs), len(xs)) if xs else None}
    return {'episodes': n, 'reported_clears': sum(1 for x in eps if x['ep']['report'].get('cleared')),
            'genuine_clears': sum(1 for ok, _ in gen.values() if ok),
            'genuine_check_failures': {f'{c}/{s}': f for (c, s), (ok, f) in gen.items() if not ok},
            'deaths': sum(int(x['ep']['report']['deaths']) for x in eps),
            'bombs': sum(int(x['ep']['bombs']) for x in eps) + sum(int(x['obs']['final']['bombs_used']) for x in eps),
            'mean_value20': Fraction(sum(value20(x['ep']['report']) for x in eps), n) if n else None,
            'per_lineage': per,
            'laser_proximate_fatal_share': Fraction(fat['laser_proximate'], fat['fatal_transitions'])
            if fat['fatal_transitions'] else None,
            'override_rate_alive': Fraction(ov, alive) if alive else None,
            'death_k': {f"{m97.lineage_of(x['ep']['cand'])}/{x['ep']['seed']}": x['death_k'] for x in eps},
            'boss_reached': sum(1 for x in eps if x['boss'] and x['boss']['boss_reached']),
            'non_clears_boss_reached': sum(1 for x in fails if x['boss'] and x['boss']['boss_reached']),
            'non_clears_max_phase_hist': m97._hist(x['boss']['max_phase_index'] for x in fails if x['boss']),
            'clears_frames': sorted(int(x['ep']['report']['frames']) for x in eps if x['ep']['report'].get('cleared')),
            'invulnerable_unexplained_alive_frames_total': sum(x['obs']['invulnerable_unexplained_alive_frames']
                                                               for x in eps)}


def _budget(out_dir, cp):
    b = pathlib.Path(out_dir) / 'run' / cp / 'budget.json'
    return json.loads(b.read_text()) if b.exists() else None


def cp1_compute(out_dir=OUT_DIR):
    combo = load(out_dir, 'cp1', ARM, CP1_SEEDS)
    none = load(out_dir, 'cp1', NONE, CP1_SEEDS)
    if combo is None or none is None:
        return {'verdict': 'INCOMPLETE'}
    c, n = pool(combo), pool(none)
    rule = cp1_rule(c['genuine_clears'], c['bombs'], c['mean_value20'], n['mean_value20'])
    b = _budget(out_dir, 'cp1')
    return {'verdict': 'PASS' if rule['pass'] else 'FAIL', 'rule': rule, 'combo': c, 'none': n,
            'decisions': sum(b['charged'].values()) if b else None}


def cp2_compute(out_dir=OUT_DIR):
    combo = load(out_dir, 'cp2', ARM, DEV_SEEDS)
    if combo is None:
        return {'verdict': 'INCOMPLETE'}
    c = pool(combo)
    low = m97.lowest_clear([(x['ep']['cand'], x['ep']['seed'],
                             m97.genuine_clear(x['ep'], x['obs'])[0] if x['ep']['report'].get('cleared') else False)
                            for x in combo])
    rp = pathlib.Path(out_dir) / 'replay' / 'replay.json'
    replay = json.loads(rp.read_text()) if rp.exists() else None
    replay_ok = bool(replay and replay.get('pass') and low is not None
                     and [replay.get('seed'), m97.lineage_of(replay.get('cand'))] == list(low))
    b = _budget(out_dir, 'cp2')
    return {'verdict': cp2_rule(c['genuine_clears'], replay_ok), 'combo': c, 'lowest_clear': low, 'replay': replay,
            'replay_ok': replay_ok, 'decisions': sum(b['charged'].values()) if b else None}


def cmd_collect(a):
    """Copy the committed runner outputs (manifests checked); for CP2 replay the lowest-seed genuine dev clear locally;
    compute -> <cp>/<cp>.json."""
    import m93_shield_sweep as m93
    m97.bind()
    cp = a.cp
    res_root = pathlib.Path(a.results_dir) / (CP1_JOB if cp == 'cp1' else CP2_JOB)
    out = pathlib.Path(a.out_dir) / 'run'
    charged, runners = {}, {}
    for d in sorted(res_root.iterdir()):
        for line in (d / 'SHA256SUMS').read_text().splitlines():
            hsh, _, rel = line.partition('  ')
            if m97.sha256(d / rel) != hsh:
                sys.exit(f'manifest mismatch {d}/{rel}')
        src = d / 'run'
        for f in src.rglob('*'):
            if f.is_file() and not f.name.startswith('budget_') and not f.name.endswith('.log'):
                dst = out / f.relative_to(src)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, dst)
        for b in src.glob('budget_*.json'):
            charged.update(json.loads(b.read_text())['charged'])
        rj = json.loads((d / 'runner_job.json').read_text())
        runners[d.name] = {'cpu': rj['cpu']['model_name'], 'run': rj['run'].get('GITHUB_RUN_ID'), 'rc': rj['rc'],
                           'wall_s': rj['wall_s']}
    (out / cp).mkdir(parents=True, exist_ok=True)
    (out / cp / 'budget.json').write_text(json.dumps({'charged': charged, 'runners': runners}, indent=1,
                                                     sort_keys=True) + '\n')
    rdec = 0
    if cp == 'cp2':
        combo = load(a.out_dir, 'cp2', ARM, DEV_SEEDS)
        if combo is None:
            sys.exit('incomplete CP2 outputs')
        low = m97.lowest_clear([(x['ep']['cand'], x['ep']['seed'], m97.genuine_clear(x['ep'], x['obs'])[0]
                                 if x['ep']['report'].get('cleared') else False) for x in combo])
        rd = pathlib.Path(a.out_dir) / 'replay'
        if low is not None and not (rd / 'replay.json').exists():
            pre = out / 'cp2' / f'm75_arm_of_{low[1]}' / ARM / str(low[0])
            rd.mkdir(parents=True, exist_ok=True)
            rc, _ = m93._run(ME + ['replay', *_lib(a), '--episode-prefix', str(pre), '--out-prefix',
                                   str(rd / 'replay')], str(rd / 'replay.log'))
            if rc != 0:
                sys.exit(f'replay child rc {rc}')
            pathlib.Path(rd / 'replay.log').unlink(missing_ok=True)
        if (rd / 'replay.json').exists():
            rdec = json.loads((rd / 'replay.json').read_text())['steps']
    res = cp1_compute(a.out_dir) if cp == 'cp1' else cp2_compute(a.out_dir)
    res.update(runners=runners, decisions={'run': sum(charged.values()), 'replay': rdec})
    (pathlib.Path(a.out_dir) / f'{cp}.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'decisions', 'lowest_clear', 'replay_ok')},
                     default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0
def seed_scan(block=SCAN_BLOCK, skip='m101'):
    """M97's scan rule on a lane-B block: evidence + fan-out result seed-keyed integers (this task's own dirs skipped),
    ledger seed keys and raw 6-digit ledger text (this task's events skipped), used ranges of other tasks."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix=f'{skip}_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix=f'{skip}-')
    evs = [e for e in _events() if not str(e.get('intervention', '')).startswith(TASK_ID)]
    lo, hi = block
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    txt = [(e['event_id'], int(x)) for e in evs for x in re.findall(r'(?<![\d.])\d{6}(?![\d.])', json.dumps(e))
           if lo <= int(x) <= hi]
    used = [(120000, 122999), (123000, 123299), (124000, 124099), (42152, 42167), (43000, 43099),
            (104000, 109999), (130000, 139999)]
    hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
    lh = [[i, v] for i, v in led if lo <= v <= hi]
    uo = [u for u in used if u[0] <= hi and lo <= u[1]]
    return {'block': list(block), 'block_value_hits': hits[:10], 'n_block_value_hits': len(hits),
            'ledger_seed_key_hits': lh, 'ledger_text_hits': txt[:10], 'used_overlaps': uo,
            'files_scanned': files + rf, 'seed_integers_scanned': len(vals) + len(rv),
            'in_lane_b': LANE_B[0] <= lo and hi <= LANE_B[1],
            'free': not hits and not lh and not txt and not uo and LANE_B[0] <= lo and hi <= LANE_B[1]}


def cmd_step0(a):
    import m93_shield_sweep as m93
    m97.bind()
    m89.check_pins()
    out = pathlib.Path(a.out_dir) / 'step0'
    scan = seed_scan()                              # before any output of this task exists
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / 'budget.json', STEP0_LIMIT)
    cand = CANDS[0]
    ic, ist, idf, isd = m93.IDENTITY
    pc, pn, pi = out / 'combo' / str(CHECK_SEED), out / 'none' / str(CHECK_SEED), out / 'identity' / str(isd)
    jobs = [ep_job(bud, 'combo_check', episode_cmd(a, cand, CHECK_SEED, ARM, pc, check=True), pc),
            ep_job(bud, 'none_check', episode_cmd(a, cand, CHECK_SEED, NONE, pn, check=True), pn),
            ep_job(bud, 'identity', episode_cmd(a, ic, isd, ARM, pi, identity=True, stage=ist, diff=idf), pi)]
    errs = m93.pool_run(jobs, a.nproc)
    eps = {}
    for k, p in (('combo', pc), ('none', pn)):
        if pathlib.Path(f'{p}.json').exists():
            e = json.loads(pathlib.Path(f'{p}.json').read_text())
            o = json.loads(pathlib.Path(f'{p}.m97obs.json').read_text())
            eps[k] = {'difficulty_values': e['difficulty_values'], 'observer_final': o['final'],
                      'config_stock': o['config_stock'], 'decisions': e['decisions'], 'cleared': e['report'].get('cleared'),
                      'deaths': e['report']['deaths'], 'value20': value20(e['report']), 'bombs': e['bombs'],
                      'genuine_if_cleared': m97.genuine_clear(e, o) if e['report'].get('cleared') else None,
                      'guard_rows': e.get('guard_rows')}
    ref = m93.M85_DIR / 'cp1' / 's3' / ic / 'combo' / str(isd)
    ident = {'error': 'missing'}
    if pathlib.Path(f'{pi}.json').exists():
        mine, theirs = json.loads(pathlib.Path(f'{pi}.json').read_text()), json.loads(pathlib.Path(f'{ref}.json').read_text())
        ident = {'reference': str(ref.relative_to(HERE)), 'report_identical': mine['report'] == theirs['report'],
                 'trace_identical': m93.read_gz(f'{pi}.trace.jsonl.gz') == m93.read_gz(f'{ref}.trace.jsonl.gz'),
                 'shield_identical': m93.read_gz(f'{pi}.shield.jsonl.gz') == m93.read_gz(f'{ref}.shield.jsonl.gz'),
                 'digest': mine['report'].get('digest'), 'decisions': mine['decisions']}
        ident['pass'] = all(ident[k] for k in ('report_identical', 'trace_identical', 'shield_identical'))
    res = {'drivers': {'m97': M97_SHA, 'm93': M93_SHA, 'm89': M89_SHA}, 'pins': m93.pins(), 'seed_scan': scan,
           'models_ok': all(m93.sha256(m93.model_path(c)) == m93.committed_model_sha(c) for c in CANDS),
           'episodes': eps, 'identity': ident, 'errors': errs, 'cpu': m93.m85_cpu(),
           'decisions': sum(json.loads((out / 'budget.json').read_text())['charged'].values())}
    res['normal_supported'] = bool(len(eps) == 2 and all(
        e['difficulty_values'] == [NORMAL] and e['observer_final']['difficulty'] == NORMAL
        and e['observer_final']['stage_id'] == STAGE and e['config_stock'] for e in eps.values()))
    res['pass'] = bool(res['normal_supported'] and scan['free'] and res['models_ok'] and not errs
                       and ident.get('pass') and all(e['bombs'] == 0 for e in eps.values())
                       and eps['combo']['guard_rows']['inconsistent'] == 0)
    (out / 'step0.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'normal_supported', 'episodes', 'identity', 'decisions', 'errors')},
                     indent=1, default=str))
    return 0 if res['pass'] else 1


# ------------------------------------------------------------------ main
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    apply()
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name in ('m101-cp1', 'm101-cp2'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=JOB_HARD_STOP)
    s = sub.add_parser('step0')
    for k in ('library', 'resource-path'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('collect')
    for k in ('library', 'resource-path'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--cp', choices=('cp1', 'cp2'), required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--results-dir', default=str(RESULTS))
    s = sub.add_parser('recompute')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return m97.cmd_replay(a)
    if a.mode in ('m101-cp1', 'm101-cp2'):
        return cmd_runner(a, a.mode[-3:])
    if a.mode == 'step0':
        return cmd_step0(a)
    if a.mode == 'collect':
        return cmd_collect(a)
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str))
        return 0 if r['free'] else 1
    if a.mode == 'recompute':
        r = {}
        for cp, fn in (('cp1', cp1_compute), ('cp2', cp2_compute)):
            p = pathlib.Path(a.out_dir) / f'{cp}.json'
            if p.exists():
                new = json.loads(json.dumps(fn(a.out_dir), sort_keys=True, default=str))
                old = json.loads(p.read_text())
                r[f'{cp}_reproduced'] = all(new.get(k) == old.get(k) for k in ('verdict', 'rule', 'combo', 'none'))
        print(json.dumps(r))
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
