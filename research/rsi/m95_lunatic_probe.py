#!/usr/bin/env python3
"""M95 (lane A): Stage 1 Lunatic first-capability probe -- COMBO, no training.

Brief claude/taisei-rsi-worker-brief-20261210-e.md task M95 (rank 2, lane A after M94, same session; supervisor
Cycle 60). H95: COMBO (M75 index-107 + the shield default after M94) clears Stage 1 Lunatic on some seeds -- a
first-ever capability.

No new episode code. Thin wrapper that sets a seed / difficulty configuration on pinned, unchanged drivers:
  * COMBO episodes  = m93_shield_sweep.cmd_episode (sha M93_SHA): M75 index-107 per lineage + shield arm SHIELD
    (S30 = m81.ShieldGuard(h = 30); S30F = tti_shield_ext h = 30 + least-bad fallback), M56 observer fail closed;
  * NONE episodes   = m89_hard_probe.cmd_episode (sha M89_SHA) with its difficulty constant set to Lunatic (4): the
    policy alone (no shield), M56 observer fail closed;
  * teacher episodes = m65_teacher_v4 (sha-pinned by m89) through M89's v4 setup with the phase difficulty set to
    Lunatic: v4 (base planner v3-m3 + oracle hit-backtracking, ceiling V4_CEIL incl. its from-scratch replay check)
    and, in step 0 only, the base planner v3-m3 alone (base_only).
Stage 1, difficulty Lunatic (4), Reimu A, no skills, deterministic, 20k cap; value20 = 20,000 if cleared else alive
frames (QA-15).

Step 0 (fail closed, before the preregistration): the env accepts difficulty 4 and the M56 observer reports 4 at reset
and every step (COMBO S30, COMBO S30F, NONE on 134350); v3-m3 and v4 run on it (134350); seed scan.
CP1 (val 134300-134307 x 3 lineages = 24 COMBO episodes; references on the same seeds, report-only: NONE x 24 and v4
  x 8): COMBO >= 1/24 clears AND Bombs 0 (all COMBO CP1 episodes) -> CP2. 0/24 -> stop, INDETERMINATE.
CP2 (dev 42152-42167 x 3 lineages, COMBO only): SUPPORTED iff >= 3/48 clears AND Bombs 0. FALSIFIED iff 0/48.
  Else INDETERMINATE.

Modes: episode / v4-episode / v4-replay (children), step0, cp1, cp2, recompute.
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
import m93_shield_sweep as m93  # noqa: E402  (pinned)
import m89_hard_probe as m89  # noqa: E402  (pinned)

M93_SHA = '3e2b8383c7fe181eac410b2d10fa4d1bda43e3bbf2dfe2a1b6415e9430e24d56'
M89_SHA = '8235d43cd9c731927272ebb2b859fe6d150d2c4c82da9eb2756e9ff558b913bd'
TASK_ID, PREREG_MARK = 'M95', 'M95 preregistration'
OUT_DIR = HERE / 'evidence' / 'm95_lunatic_probe_20261210'
CANDS = m93.CANDS
STAGE, LUNATIC, CAP, EP_SLACK = 1, 4, 20_000, 15
CP1_SEEDS = list(range(134300, 134308))
CHECK_SEED = 134350
DEV_SEEDS = list(range(42152, 42168))
SHIELD = 's30'           # M94's preregistered default rule: H94 INDETERMINATE (T-20261128-301) -> S30 stays
V4_CEIL = 100_000        # > m65's search-admission bound 87,152 at the start of a 20k episode (M89 used 60k)
CP1_MIN, CP2_SUPPORT = 1, 3
STEP0_LIMIT, CP1_LIMIT, CP2_LIMIT, M95_HARD_STOP = 300_000, 1_000_000, 700_000, 2_000_000
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def check_drivers():
    bad = [n for n, f, h in (('m93', 'm93_shield_sweep.py', M93_SHA), ('m89', 'm89_hard_probe.py', M89_SHA))
           if m93.sha256(HERE / f) != h]
    if bad:
        raise SystemExit(f'pinned drivers changed: {bad}')


def _events():
    return m93._events()


def prereg_id():
    for e in _events():
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK):
            return e['event_id']
    return None


def cp1_passed():
    for e in _events():
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and m.get('task') == TASK_ID and m.get('checkpoint') == 'CP1' \
                and e.get('status') == 'succeeded' and m.get('cp1_pass') is True:
            return True
    return False


# ------------------------------------------------------------------ seed gates (tested)
def combo_allowed(a):
    seed = int(a.seed)
    if seed in m93.SEALED or a.identity or (int(a.stage), int(a.difficulty)) != (STAGE, LUNATIC):
        return False
    if a.check:
        return seed == CHECK_SEED
    if a.arm != SHIELD:
        return False
    if a.dev:
        return seed in DEV_SEEDS and prereg_id() is not None and cp1_passed()
    return seed in CP1_SEEDS and prereg_id() is not None


def teacher_allowed(seed, base_only):
    seed = int(seed)
    if seed == CHECK_SEED:
        return True
    return (not base_only) and seed in CP1_SEEDS and prereg_id() is not None


def apply():
    check_drivers()
    # m93 (COMBO child)
    m93.TASK_ID, m93.PREREG_MARK, m93.ARMS, m93.ME = TASK_ID, PREREG_MARK, ('s30', 's30f'), ME
    m93.VAL = {'s1l': (STAGE, LUNATIC, CP1_SEEDS)}
    m93.seed_allowed = combo_allowed
    # m89 (NONE child + v4 setup): Lunatic, M95 seeds, NONE never on dev
    m89.TASK_ID, m89.PREREG_MARK, m89.HARD, m89.ME = TASK_ID, PREREG_MARK, LUNATIC, ME
    m89.CP1_SEEDS, m89.CHECK_SEED, m89.DEV_SEEDS, m89.V4_CEIL = CP1_SEEDS, CHECK_SEED, [], V4_CEIL


def v4_setup(seed, base_only):
    m65 = m89._v4_setup()            # sets PHASES['s1h'] with difficulty = m89.HARD (= Lunatic) and V4_CEIL
    if m65.PHASES[m89.V4_PHASE]['difficulty'] != LUNATIC or m65.PHASES[m89.V4_PHASE]['ceil'] != V4_CEIL:
        raise SystemExit('v4 phase not Lunatic / ceiling mismatch')

    def guard(a):
        if a.phase != m89.V4_PHASE or not teacher_allowed(a.seed, base_only):
            sys.exit('M95 teacher episodes: check seed 134350 (v3-m3 / v4), CP1 seeds after the prereg (v4 only)')
    m65._guard = guard
    return m65


# ------------------------------------------------------------------ pure rules (tested)
def value20(rep):
    return CAP if rep.get('cleared') else int(rep['alive_frames'])


def cp1_rule(combo):
    """combo = {'clears', 'bombs'} over the 24 COMBO CP1 episodes."""
    ok = combo['clears'] >= CP1_MIN and combo['bombs'] == 0
    return {'pass': ok, 'unambiguous': ok, 'verdict_if_stop': None if ok else 'INDETERMINATE'}


def cp2_rule(combo):
    if combo['clears'] >= CP2_SUPPORT and combo['bombs'] == 0:
        return 'SUPPORTED'
    if combo['clears'] == 0:
        return 'FALSIFIED'
    return 'INDETERMINATE'


# ------------------------------------------------------------------ orchestration
def combo_cmd(a, cand, seed, prefix, dev=False, check=False, arm=None):
    return m93.episode_cmd(a, cand, STAGE, LUNATIC, seed, arm or SHIELD, prefix, dev=dev, check=check)


def none_cmd(a, cand, seed, prefix, check=False):
    return ME + ['episode', *m93._lib(a), '--cand', cand, '--model', str(m93.model_path(cand)), '--stage',
                 str(STAGE), '--difficulty', str(LUNATIC), '--seed', str(seed), '--arm', 'none', '--out-prefix',
                 str(prefix)] + (['--check'] if check else [])


def ep_job(bud, key, cmd, prefix):
    def job():
        if pathlib.Path(f'{prefix}.json').exists():
            return
        worst = CAP + EP_SLACK
        if not bud.reserve(key, worst):
            raise RuntimeError(f'hard stop at {key}')
        prefix.parent.mkdir(parents=True, exist_ok=True)
        rc, wall = m93._run(cmd, f'{prefix}.log')
        used = json.loads(pathlib.Path(f'{prefix}.json').read_text())['decisions'] if rc == 0 else worst
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
    return job


def teacher_job(a, bud, prefix, seed, base_only, cut):
    def job():
        if pathlib.Path(f'{prefix}.replay_check.json').exists():
            return
        key = f'{"v3m3" if base_only else "v4"}_{seed}'
        if not bud.reserve(key, V4_CEIL):
            cut.append(key)
            return
        prefix.parent.mkdir(parents=True, exist_ok=True)
        shim = {**os.environ, 'TAISEI_LOG_ASYNC': '0', 'LD_PRELOAD': a.nothreads_shim}
        extra = ['--base-only'] if base_only else []
        rc1, w1 = m89._run(ME + ['v4-episode', *m93._lib(a), '--seed', str(seed), '--out-prefix', str(prefix)] + extra,
                           f'{prefix}.episode.log', env=shim)
        rc2, w2, used = None, 0, V4_CEIL
        if rc1 == 0:
            rc2, w2 = m89._run(ME + ['v4-replay', *m93._lib(a), '--seed', str(seed), '--out-prefix', str(prefix)]
                               + extra, f'{prefix}.replay.log')
            if rc2 == 0:
                ep = json.loads(pathlib.Path(f'{prefix}.v4.json').read_text())
                rp = json.loads(pathlib.Path(f'{prefix}.replay_check.json').read_text())
                used = int(ep['charged']) + int(rp['decisions'])
        bud.settle(key, used, {'job': key, 'rc': [rc1, rc2], 'wall_s': [w1, w2]})
    return job


def _ep(prefix):
    return json.loads(pathlib.Path(f'{prefix}.json').read_text())


def _teacher(prefix):
    p, r = pathlib.Path(f'{prefix}.v4.json'), pathlib.Path(f'{prefix}.replay_check.json')
    if not (p.exists() and r.exists()):
        return None
    ep, rp = json.loads(p.read_text()), json.loads(r.read_text())
    s = ep['summary']
    return {'cleared': s.get('cleared'), 'deaths': s.get('deaths'), 'alive_frames': s.get('alive_frames'),
            'decisions': s.get('decisions'), 'backtracks': ep.get('backtracks'), 'search_stop': ep.get('search_stop'),
            'charged': ep['charged'], 'replay_pass': rp.get('pass'), 'difficulty_values': rp.get('difficulty_values'),
            'base_only': ep.get('base_only'),
            'value20': CAP if s.get('cleared') else int(s.get('alive_frames') or 0)}


def ep_summary(e):
    r = e['report']
    return {'cand': e['cand'], 'arm': e['arm'], 'seed': e['seed'], 'cleared': bool(r.get('cleared')),
            'deaths': r['deaths'], 'alive_frames': r['alive_frames'], 'frames': r['frames'],
            'value20': value20(r), 'bombs': e['bombs'], 'overrides': e['overrides'],
            'fallbacks': e.get('fallbacks'), 'difficulty_values': e['difficulty_values'],
            'death_decisions': e.get('death_decisions'),
            'fatal': {k: e['fatal'].get(k) for k in ('fatal_transitions', 'laser_proximate', 'both', 'bullet_only',
                                                     'neither')},
            'mechanism': e.get('mechanism')}


def pool_stats(eps):
    n = len(eps)
    fat = {k: sum(int(e['fatal'].get(k) or 0) for e in eps) for k in ('fatal_transitions', 'laser_proximate')}
    alive = sum((e.get('mechanism') or {}).get('alive_decisions', 0) for e in eps)
    ov = sum((e.get('mechanism') or {}).get('alive_overrides', 0) for e in eps)
    return {'episodes': n, 'clears': sum(1 for e in eps if e['report'].get('cleared')),
            'deaths': sum(int(e['report']['deaths']) for e in eps), 'bombs': sum(int(e['bombs']) for e in eps),
            'mean_value20': Fraction(sum(value20(e['report']) for e in eps), n) if n else None,
            'laser_proximate_share': Fraction(fat['laser_proximate'], fat['fatal_transitions'])
            if fat['fatal_transitions'] else None,
            'override_rate_alive': Fraction(ov, alive) if alive else None,
            'fallbacks': sum(int(e.get('fallbacks') or 0) for e in eps)}


# ------------------------------------------------------------------ step 0
def seed_scan95():
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m95_')
    rv, rf = m72.evidence_seed_values(root=HERE / 'fanout' / 'results', skip_prefix='m95-')
    led = [(e['event_id'], v) for e in _events() for v in m64._seed_values(e)
           if not str(e.get('intervention', '')).startswith('M94 preregistration')]   # M94 reserved them for M95
    used = m93.used_ranges() + [(133000, 133299), (134000, 134299)]
    res = {}
    for b in [(CP1_SEEDS[0], CP1_SEEDS[-1]), (CHECK_SEED, CHECK_SEED)]:
        hits = [[f, v] for f, v in vals + rv if b[0] <= v <= b[1]]
        lh = [[i, v] for i, v in led if b[0] <= v <= b[1]]
        uo = [u for u in used if u[0] <= b[1] and b[0] <= u[1]]
        res[f'{b[0]}-{b[1]}'] = {'evidence_overlaps': len(hits), 'first': hits[:5], 'ledger_seed_key_hits': lh[:5],
                                  'used_or_forbidden_overlaps': uo, 'free': not hits and not lh and not uo}
    return {'blocks': res, 'files_scanned': files + rf, 'free': all(v['free'] for v in res.values())}


def cmd_step0(a):
    """Fail closed: Lunatic accepted and reported (4) at reset and every step for COMBO S30 / S30F and NONE on 134350
    (lineage 48500); v3-m3 and v4 run on 134350 Lunatic (from-scratch replay check, difficulty [4]); seed scan."""
    m93.check_pin()
    m89.check_pins()
    out = pathlib.Path(a.out_dir) / 'step0'
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / 'budget.json', STEP0_LIMIT)
    cand = CANDS[0]
    jobs, cut = [], []
    for arm in ('s30', 's30f'):
        p = out / 'combo' / arm / str(CHECK_SEED)
        jobs.append(ep_job(bud, f'combo_{arm}', combo_cmd(a, cand, CHECK_SEED, p, check=True, arm=arm), p))
    p = out / 'none' / str(CHECK_SEED)
    jobs.append(ep_job(bud, 'none', none_cmd(a, cand, CHECK_SEED, p, check=True), p))
    errs = m93.pool_run(jobs, a.nproc)
    tj = [teacher_job(a, bud, out / 'v3m3' / str(CHECK_SEED), CHECK_SEED, True, cut),
          teacher_job(a, bud, out / 'v4' / str(CHECK_SEED), CHECK_SEED, False, cut)]
    errs += m93.pool_run(tj, a.nproc)
    res = {'pins': m93.pins(), 'm89_pins': {f: m93.sha256(HERE / f) for f in m89.PINS},
           'drivers': {'m93': m93.sha256(HERE / 'm93_shield_sweep.py'), 'm89': m93.sha256(HERE / 'm89_hard_probe.py')},
           'seed_scan': seed_scan95(), 'errors': errs, 'cut': cut, 'cpu': m93.m85_cpu(),
           'models_ok': all(m93.sha256(m93.model_path(c)) == m93.committed_model_sha(c) for c in CANDS)}
    eps = {}
    for arm in ('s30', 's30f'):
        f = out / 'combo' / arm / f'{CHECK_SEED}.json'
        if f.exists():
            eps[f'combo_{arm}'] = ep_summary(_ep(out / 'combo' / arm / str(CHECK_SEED)))
    if (out / 'none' / f'{CHECK_SEED}.json').exists():
        eps['none'] = ep_summary(_ep(out / 'none' / str(CHECK_SEED)))
    teach = {k: _teacher(out / k / str(CHECK_SEED)) for k in ('v3m3', 'v4')}
    res.update(episodes=eps, teachers=teach,
               decisions=sum(json.loads((out / 'budget.json').read_text())['charged'].values()))
    res['lunatic_supported'] = bool(len(eps) == 3 and all(e['difficulty_values'] == [LUNATIC] for e in eps.values())
                                    and all(t and t['replay_pass'] and t['difficulty_values'] == [LUNATIC]
                                            for t in teach.values()))
    res['pass'] = bool(res['lunatic_supported'] and res['seed_scan']['free'] and res['models_ok'] and not errs
                       and not cut and all(e['bombs'] == 0 for e in eps.values()))
    (out / 'step0.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'lunatic_supported', 'episodes', 'teachers', 'decisions', 'errors',
                                          'cut')}, indent=1, default=str))
    return 0 if res['pass'] else 1


# ------------------------------------------------------------------ CP1 / CP2
def cmd_cp1(a):
    if prereg_id() is None or SHIELD not in ('s30', 's30f'):
        sys.exit('M95 CP1 needs the M95 preregistration (and SHIELD set)')
    out = pathlib.Path(a.out_dir) / 'cp1'
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / 'budget.json', CP1_LIMIT)
    jobs = []
    for s in CP1_SEEDS:                                    # COMBO first (primary), then NONE
        for c in CANDS:
            p = out / 'combo' / c / str(s)
            jobs.append(ep_job(bud, f'combo_{c}_{s}', combo_cmd(a, c, s, p), p))
    for s in CP1_SEEDS:
        for c in CANDS:
            p = out / 'none' / c / str(s)
            jobs.append(ep_job(bud, f'none_{c}_{s}', none_cmd(a, c, s, p), p))
    errs = m93.pool_run(jobs, a.nproc)
    cut = []
    errs += m93.pool_run([teacher_job(a, bud, out / 'v4' / str(s), s, False, cut) for s in CP1_SEEDS], a.nproc)
    res = cp1_compute(a.out_dir)
    res.update(errors=errs, cut=cut)
    (out / 'cp1.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'combo', 'none', 'decisions', 'errors', 'cut')},
                     indent=1, default=str))
    return 0


def _load(out, arm_dir, seeds):
    eps = []
    for c in CANDS:
        for s in seeds:
            f = out / arm_dir / c / f'{s}.json'
            if not f.exists():
                return None
            e = json.loads(f.read_text())
            if e['difficulty_values'] != [LUNATIC] or e['cand'] != c or e['seed'] != s:
                raise RuntimeError(f'integrity failure in {f}')
            if arm_dir == 'combo' and (e['arm'] != SHIELD or e['guard_rows']['inconsistent']):
                raise RuntimeError(f'integrity failure in {f}')
            eps.append(e)
    return eps


def cp1_compute(out_dir=OUT_DIR):
    out = pathlib.Path(out_dir) / 'cp1'
    combo = _load(out, 'combo', CP1_SEEDS)
    if combo is None:
        return {'verdict': 'INCOMPLETE'}
    st = pool_stats(combo)
    rule = cp1_rule(st)
    none = _load(out, 'none', CP1_SEEDS)
    b = out / 'budget.json'
    return {'verdict': 'PASS' if rule['pass'] else 'FAIL', 'rule': rule, 'shield': SHIELD, 'combo': st,
            'none': pool_stats(none) if none else None,
            'v4': {str(s): _teacher(out / 'v4' / str(s)) for s in CP1_SEEDS},
            'episodes': {'combo': [ep_summary(e) for e in combo], 'none': [ep_summary(e) for e in none or []]},
            'decisions': sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None}


def cmd_cp2(a):
    if prereg_id() is None or not cp1_passed():
        sys.exit('M95 CP2 needs a succeeded CP1 measurement with cp1_pass')
    out = pathlib.Path(a.out_dir) / 'cp2'
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / 'budget.json', CP2_LIMIT)
    jobs = []
    for s in DEV_SEEDS:
        for c in CANDS:
            p = out / 'combo' / c / str(s)
            jobs.append(ep_job(bud, f'combo_{c}_{s}', combo_cmd(a, c, s, p, dev=True), p))
    errs = m93.pool_run(jobs, a.nproc)
    res = cp2_compute(a.out_dir)
    res['errors'] = errs
    (out / 'cp2.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'combo', 'decisions', 'errors')}, indent=1, default=str))
    return 0


def cp2_compute(out_dir=OUT_DIR):
    out = pathlib.Path(out_dir) / 'cp2'
    combo = _load(out, 'combo', DEV_SEEDS)
    if combo is None:
        return {'verdict': 'INCOMPLETE'}
    st = pool_stats(combo)
    b = out / 'budget.json'
    return {'verdict': cp2_rule(st), 'shield': SHIELD, 'combo': st,
            'per_lineage': {c: pool_stats([e for e in combo if e['cand'] == c]) for c in CANDS},
            'episodes': [ep_summary(e) for e in combo],
            'decisions': sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None}


# ------------------------------------------------------------------ main
def cmd_episode(a):
    if a.arm == 'none':
        if a.dev or a.identity or (int(a.stage), int(a.difficulty)) != (STAGE, LUNATIC):
            sys.exit('NONE: Lunatic CP1 / check seeds only')
        return m89.cmd_episode(a)
    return m93.cmd_episode(a)


def cmd_teacher(a, which):
    m65 = v4_setup(a.seed, a.base_only)
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, phase=m89.V4_PHASE, seed=int(a.seed),
                            out_prefix=a.out_prefix, base_only=bool(a.base_only), record_prefixes=False)
    return m65.cmd_episode(ns) if which == 'episode' else m65.cmd_replay(ns)


def main(argv=None):
    apply()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('episode')
    for k in ('library', 'resource-path', 'cand', 'model', 'arm', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for k in ('stage', 'difficulty', 'seed'):
        s.add_argument(f'--{k}', type=int, required=True)
    for k in ('dev', 'identity', 'check'):
        s.add_argument(f'--{k}', action='store_true')
    for name in ('v4-episode', 'v4-replay'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'out-prefix'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--seed', type=int, required=True)
        s.add_argument('--base-only', action='store_true')
    for name in ('step0', 'cp1', 'cp2'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('recompute')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode == 'recompute':
        r = {}
        for cp, fn in (('cp1', cp1_compute), ('cp2', cp2_compute)):
            p = pathlib.Path(a.out_dir) / cp / f'{cp}.json'
            if p.exists():
                new = json.loads(json.dumps(fn(a.out_dir), sort_keys=True, default=str))
                old = json.loads(p.read_text())
                r[f'{cp}_reproduced'] = all(new.get(k) == old.get(k) for k in ('verdict', 'combo', 'none'))
        print(json.dumps(r))
        return 0
    if a.mode in ('v4-episode', 'v4-replay'):
        return cmd_teacher(a, a.mode[3:])
    return {'episode': cmd_episode, 'step0': cmd_step0, 'cp1': cmd_cp1, 'cp2': cmd_cp2}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
