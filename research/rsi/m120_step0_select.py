#!/usr/bin/env python3
"""M120 step 0 (lane B): offline selection of the telegraph-fork member on SPENT VAL logs (no training, no counted
episode, no dev seed). Brief claude/taisei-rsi-worker-brief-20261213.md, lane B, task M120 (= brief 20261212-f "M120"
verbatim + the Cycle-82 held-out report).

This file, tti_fork_tele.py and the declaration (`declare` -> evidence/m120_laser_telegraph_20261213/step0/
declaration.json) are committed BEFORE any step-0 metric is computed (as M108 / M118 / M119).

H120: M118 class A on S6 (23 lasers that become collision-active at the fatal step) and S5 lasers (21 of 48 C + 17 of
  19 A) are a second fork blind spot: the v1 fork ignores a laser until it is collision-active; treating its not-yet-
  active segment (its telegraph) as a hazard from the moment it is visible lets the shield move out early.
FAMILY (declared here; activation rule in tti_fork_tele's docstring: no warm-up timer is exported -> active over the
  whole horizon within the laser's remaining life): telegraph hazard radius R in {2, 4, 6} px = members tele_r2,
  tele_r4, tele_r6 (tti_fork_tele.first_hit(snapshot, R)); reference v1 = R None = the shield's fork.
SAMPLES (declared here, before any metric):
  DEATHS: M118's declared S5 + S6 sample (48 spent val BOMB episodes: M115 CP1 s5e/s6e 141000-141001 / 141100-141101,
    M112 CP1 129000-129001 / 129100-129101, lineages 48500 / 48600 / 48700, both arms), every life loss whose M118
    killer is a LASER and whose M118 PRIMARY class (committed evidence/m118_fork_fidelity_20261212/diag/*.json, script
    9be75736...) is A or C ("S5+S6 laser deaths (M118 A + laser C)", brief). By the committed diag files: S5 A 17 +
    C 21, S6 A 23 + C 3 = 64 life losses in 39 episodes (the denominator is whatever the diag files hold; disclosed).
  GUARD: = M119's guard: spent val BOMB logs on Stage 3 Easy + Stage 1 Hard, 8 episodes per lineage: M100 final s3e
    (M75-107 BOMB, seeds 125000-125003) + M98 final s1h (M75-107 BOMB, seeds 135000-135003), lineages 48500 / 48600 /
    48700 -> 24 episodes; every alive decision (trace col 3 pre-alive == 1).
  HELD-OUT (report only, not gated; Cycle-82 addition): spent S5/S6 val BOMB episodes NOT in M118's sample: M115 CP1
    LATE-107-COMBO (cand m111_late_of_<p> = the M120 REF stack) s5e 141002-141003 and s6e 141102-141103, lineages
    48500 / 48600 / 48700 -> 12 episodes. Their life losses are classified here with M118's own pure functions
    (m118_fork_fidelity: extract, find_killer, killer_present, fork_exact, classify; reference fork j0 = k - 10,
    d = k - j0 + 1, horizon min(60, d + 2), const fork = v1 decoded for the played action) -> held-out laser deaths
    = killer laser AND class A or C (same definition as DEATHS).
METRICS (horizon 30 = the S30F shield horizon; 'predicts a hit within 30' = first-hit frame in 1..30 for the played
  movement action HELD, the executed action trace col 0 at that decision):
  coverage(member, offset 5)  = share of DEATHS where the member at decision j = k - 5 (k = the fatal decision; snapshot
                                S_j) predicts a hit within 30;
  new-alarm rate(member)      = share of alive GUARD decisions where the member predicts a hit within 30 and v1 does
                                not;
  report: coverage at every offset 1..10 (incl. k - 10), v1 coverage, per stage / class (A vs C) / lineage, guard alarm
  rates per stage, telegraph counts; HELD-OUT coverage of every member at k - 5 (and k - 10) on its laser A/C deaths
  and on all its laser deaths.
SELECTION RULE (fixed; = M119's rule with the family's tie-break): among members with new-alarm rate <= 2.0 %, the
  highest coverage (ties: lower rate, then the smaller R). GATE (brief): selected coverage >= 0.30, else M120 FALSIFIED
  at step 0 (stop, report the table).
FIDELITY (fail closed per episode -> the episode is skipped and counted; no metric from it): open-loop re-simulation of
  the committed actions (trace col 0 + Bomb steps, = the committed replay child's input, M118's pipeline); before every
  step trace col 3 (pre-alive) == native player.alive; at every metric decision and every 10th decision:
  tti_fork_tele 'v1' (18 actions, 60 frames) encodes EXACTLY to obs_tskill3.tskill3_block's TTI entries AND decodes to
  the logged shield row (t of trace col 1 == row col 3; overridden / fallback rows: t of row col 1 == row col 4).
BUDGET: DEATHS + GUARD <= 1,200,000 re-simulation decisions (= M119's step-0 line); HELD-OUT <= 400,000; the exact cost
  is known before launch from the committed traces (DEATHS: last laser A/C fatal decision of each episode; GUARD: full
  trace; HELD-OUT: last fatal decision + 1), refused above the lines.
Modes: declare | child (one episode per process) | run | compute
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
RES = HERE / 'fanout' / 'results'
OUT = HERE / 'evidence' / 'm120_laser_telegraph_20261213' / 'step0'
M118_DIR = HERE / 'evidence' / 'm118_fork_fidelity_20261212'
TASK_ID = 'M120'
PARENTS = (48500, 48600, 48700)
RADII = (2.0, 4.0, 6.0)
H_SHIELD = 30
OFFSET = 5
OFFSETS = tuple(range(1, 11))
COVER_CLASSES = ('A', 'C')
RATE_MAX = 0.02
GATE = 0.30
CHECK_EVERY = 10
BUDGET = 1_200_000
HELDOUT_BUDGET = 400_000
GUARD = {'s3e': ('m100-run-20261211', 125000), 's1h': ('m98-run-20261211', 135000)}
GUARD_N = 4
HELDOUT = {'s5e': (141002, 141003), 's6e': (141102, 141103)}
HELDOUT_JOB, HELDOUT_ARM = 'm115-cp1-20261212', 'm111_late_of'


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def mname(radius):
    return 'v1' if radius is None else f'tele_r{int(radius)}'


MEMBERS = tuple(mname(r) for r in RADII)


# ------------------------------------------------------------------ declared samples
def guard_sample():
    out = []
    for g, (job, s0) in GUARD.items():
        for p in PARENTS:
            for s in range(s0, s0 + GUARD_N):
                out.append(f'{job}/run-{p}/final/{g}/m75_arm_of_{p}/bomb/{s}')
    return out


def heldout_sample():
    out = []
    for g, seeds in HELDOUT.items():
        for p in PARENTS:
            for s in seeds:
                out.append(f'{HELDOUT_JOB}/cp1-{p}/cp1/{g}/{HELDOUT_ARM}_{p}/bomb/{s}')
    return out


def is_laser_ac(death):
    """M118 death record -> laser death of class A or C (the DEATHS definition)."""
    return death['killer']['kind'] == 'laser' and death['class'] in COVER_CLASSES


def death_sample():
    """{episode: [fatal decisions k of laser deaths of class A / C]} from M118's committed diag files of its declared
    S5 + S6 sample."""
    dec = json.loads((M118_DIR / 'declaration.json').read_text())
    out = {}
    for g in ('s5e', 's6e'):
        for ep in dec['sample'][g]:
            d = json.loads((M118_DIR / 'diag' / f"{ep.replace('/', '__')}.json").read_text())
            if not d.get('pass_'):
                continue
            ks = [x['k'] for x in d['deaths'] if is_laser_ac(x)]
            if ks:
                out[ep] = ks
    return out


def m118_death(ep, k):
    d = json.loads((M118_DIR / 'diag' / f"{ep.replace('/', '__')}.json").read_text())
    return next(x for x in d['deaths'] if x['k'] == k)


def cost(ep, deaths=None, heldout=False):
    import m118_fork_fidelity as m118
    e = m118.load_episode(ep)
    if heldout:
        return (max(e['fatal']) + 1) if e['fatal'] else 0
    if deaths is not None:
        return max(deaths) - 1
    return len(e['trace'])


# ------------------------------------------------------------------ pure selection (tested)
def select(table):
    """table {member: {'coverage': float, 'rate': float}} -> (selected member or None, eligible list). Rule: rate <=
    2.0 %, highest coverage; ties: lower rate, then the smaller R."""
    elig = [m for m, v in table.items() if v['rate'] is not None and v['rate'] <= RATE_MAX]
    if not elig:
        return None, []
    key = lambda m: (-table[m]['coverage'], table[m]['rate'], int(m.rsplit('_r', 1)[1]))   # noqa: E731
    return sorted(elig, key=key)[0], elig


def gate(cov):
    return cov is not None and cov >= GATE


def within(f, h=H_SHIELD):
    return 1 <= int(f) <= h


# ------------------------------------------------------------------ child: one episode
def cmd_child(a):
    import m118_fork_fidelity as m118
    import tti_fork_tele as ft
    import tti_shield
    from native_rl import obs_tskill3 as t3
    from native_rl.env import EnvConfig, REWARD_PRESETS, TaiseiEnv
    if t3.SCHEMA != 'tskill3_v1':
        raise SystemExit('unexpected TSKILL3 schema')
    e = m118.load_episode(a.episode)
    if e['fmt'] != 'bomb':
        raise SystemExit('BOMB logs only')
    kind = a.kind
    deaths = json.loads(a.deaths) if kind == 'deaths' else (list(e['fatal']) if kind == 'heldout' else None)
    out = pathlib.Path(a.out_dir) / f"{a.episode.replace('/', '__')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tr, rows = e['trace'], e['rows']
    windows, snapneed = {}, set()
    if deaths is not None:
        for k in deaths:
            for o in OFFSETS:
                if k - o >= 0:
                    windows.setdefault(k - o, []).append((k, o))
            if kind == 'heldout':
                snapneed |= {max(0, k - 10), k, k + 1}
        last = (max(deaths) + 1) if kind == 'heldout' else max(deaths) - 1
    else:
        last = len(tr) - 1
    if kind == 'heldout' and not deaths:
        last = -1
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=e['stage'],
                    difficulty=e['difficulty'], practice=False, max_frames=e['cap'], **REWARD_PRESETS['v2.1'])
    names = ['v1'] + list(MEMBERS)
    radii = [None] + list(RADII)
    mism, checked, steps = [], 0, 0
    win_rec, snaps, tconst = {}, {}, {}
    guard = {n: 0 for n in names}
    guard_new = {n: 0 for n in names}
    guard_alive = 0
    tele = {'decisions_with_telegraph': 0, 'telegraph_lasers': 0, 'telegraph_segments': 0}
    t0 = time.time()
    with TaiseiEnv(cfg) as env:
        env.reset(seed=e['seed'])
        for i in range(last + 1):
            st = env.prev[0]
            if i < len(tr) and int(tr[i][3]) != int(st.player.alive):
                mism.append([i, 'pre_alive'])
                break
            snap = env.prev
            if i in snapneed:
                snaps[i] = m118.extract(snap)
            if i < len(tr) and (i % CHECK_EVERY == 0 or i in windows or i in snapneed):
                first, _ = ft.first_hit(snap, None)
                blk = t3.tskill3_block(snap)
                checked += 1
                if t3.encode_tti(list(first)) != blk[6:24]:
                    mism.append([i, 'v1_vs_obs'])
                    break
                t = tti_shield.predicted_first_hit([0.0] * tti_shield.TTI_OFFSET + list(blk[6:24]))
                row = rows[i]
                if t[int(tr[i][1])] != row[3] or ((int(row[2]) or int(row[5])) and t[int(row[1])] != row[4]):
                    mism.append([i, 'tti_vs_row'])
                    break
                tconst[i] = t[int(tr[i][0])]
            act = int(tr[i][0]) if i < len(tr) else None
            if i in windows:
                rec = {}
                for n, r in zip(names, radii):
                    f, info = ft.first_hit(snap, r, horizon=H_SHIELD, actions=[act])
                    rec[n] = int(f[0])
                    if n == MEMBERS[0]:
                        rec['_tele'] = [info['n_tele_lasers'], info['n_tele_segments']]
                for ko in windows[i]:
                    win_rec[f'{ko[0]}:{ko[1]}'] = rec
            elif deaths is None and int(tr[i][3]) == 1:
                guard_alive += 1
                v1hit = None
                for n, r in zip(names, radii):
                    f, info = ft.first_hit(snap, r, horizon=H_SHIELD, actions=[act])
                    hit = within(f[0])
                    if n == 'v1':
                        v1hit = hit
                    guard[n] += int(hit)
                    guard_new[n] += int(hit and not v1hit)
                    if n == MEMBERS[0] and info['n_tele_segments']:
                        tele['decisions_with_telegraph'] += 1
                        tele['telegraph_lasers'] += info['n_tele_lasers']
                        tele['telegraph_segments'] += info['n_tele_segments']
            if i == last:
                break
            _, _, term, trunc, _ = env.step(e['acts'][i])
            steps += 1
            if i + 1 in snapneed:
                snaps[i + 1] = m118.extract(env.prev)
            if term or trunc:
                break
    res = {'episode': a.episode, 'stage': e['stage'], 'difficulty': e['difficulty'], 'seed': e['seed'],
           'cand': e['cand'], 'steps': steps, 'last': last, 'checked': checked, 'mismatches': mism,
           'wall_s': round(time.time() - t0, 1), 'kind': kind}
    res['pass_'] = not mism and steps == max(last, 0)
    if kind == 'heldout' and res['pass_']:
        hd = []
        for k in deaths:
            sk, sk1 = snaps[k], snaps.get(k + 1)
            killer = m118.find_killer(sk, sk1, e['acts'][k][0])
            j0 = max(0, k - m118.WINDOW)
            if j0 < k:
                d = k - j0 + 1
                hz = min(t3.TTI_HORIZON, d + m118.TOL)
                seq = [x[0] for x in e['acts'][j0:j0 + hz]]
                ref = {'d': d, 't_const': tconst[j0], 't_exact': m118.fork_exact(snaps[j0], seq, hz),
                       'killer_present': m118.killer_present(killer, snaps[j0])}
            else:
                ref = {'d': 1, 't_const': None, 't_exact': None, 'killer_present': False}
            hd.append({'k': k, 'killer': killer, 'class': m118.classify(killer, ref), 'ref': ref,
                       'boss_phase': sk['boss_phase']})
        res['heldout_deaths'] = hd
    if deaths is not None:
        res['deaths'] = deaths
        res['windows'] = win_rec
    else:
        res.update(guard_alive=guard_alive, guard_hits=guard, guard_new_alarms=guard_new, telegraph=tele)
    out.write_text(json.dumps(res, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('episode', 'steps', 'pass_', 'checked', 'wall_s')}))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ declaration / runner / compute
def cmd_declare(a):
    OUT.mkdir(parents=True, exist_ok=True)
    ds, gs, hs = death_sample(), guard_sample(), heldout_sample()
    c_d = {ep: cost(ep, ks) for ep, ks in ds.items()}
    c_g = {ep: cost(ep) for ep in gs}
    c_h = {ep: cost(ep, heldout=True) for ep in hs}
    dec = {'task': TASK_ID, 'script': 'research/rsi/m120_step0_select.py', 'script_sha256': sha256(__file__),
           'tti_fork_tele_sha256': sha256(HERE / 'tti_fork_tele.py'),
           'pins': {f: sha256(HERE / f) for f in ('m118_fork_fidelity.py', 'tti_shield.py', 'tti_shield_ext.py',
                                                  'oracle_lookahead.py', 'tti_shield_bomb.py')},
           'obs_tskill3_sha256': sha256(ROOT / 'my_test' / 'native_rl' / 'obs_tskill3.py'),
           'members': list(MEMBERS), 'radii': list(RADII), 'h_shield': H_SHIELD, 'offset': OFFSET,
           'offsets': list(OFFSETS), 'cover_classes': list(COVER_CLASSES), 'rate_max': RATE_MAX, 'gate': GATE,
           'selection_rule': 'among members with new-alarm rate <= 2.0 %, the highest coverage at k-5 (ties: lower '
                             'rate, then the smaller R); gate: selected coverage >= 0.30 else FALSIFIED at step 0',
           'death_sample': ds, 'n_deaths': sum(len(v) for v in ds.values()), 'guard_sample': gs,
           'heldout_sample': hs,
           'cost': {'deaths': sum(c_d.values()), 'guard': sum(c_g.values()), 'total': sum(c_d.values()) +
                    sum(c_g.values()), 'heldout': sum(c_h.values())}, 'budget': BUDGET,
           'heldout_budget': HELDOUT_BUDGET, 'doc': __doc__}
    if dec['cost']['total'] > BUDGET or dec['cost']['heldout'] > HELDOUT_BUDGET:
        sys.exit(f'step 0 cost {dec["cost"]} above the lines')
    (OUT / 'declaration.json').write_text(json.dumps(dec, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: dec[k] for k in ('script_sha256', 'tti_fork_tele_sha256', 'n_deaths', 'cost')}))
    return 0


def cmd_run(a):
    dec = json.loads((OUT / 'declaration.json').read_text())
    if dec['script_sha256'] != sha256(__file__) or dec['tti_fork_tele_sha256'] != sha256(HERE / 'tti_fork_tele.py'):
        sys.exit('script / tti_fork_tele changed after the declaration')
    me = [sys.executable, str(pathlib.Path(__file__).resolve()), 'child', '--library', a.library, '--resource-path',
          a.resource_path]
    jobs = [(ep, 'deaths', json.dumps(ks)) for ep, ks in dec['death_sample'].items()] + \
        [(ep, 'guard', '') for ep in dec['guard_sample']] + [(ep, 'heldout', '') for ep in dec['heldout_sample']]
    jobs = [j for j in jobs if not (OUT / 'child' / f"{j[0].replace('/', '__')}.json").exists()]
    jobs.sort(key=lambda j: -(max(json.loads(j[2])) if j[2] else 20000))

    def one(j):
        r = subprocess.run(me + ['--episode', j[0], '--kind', j[1], '--deaths', j[2]], capture_output=True, text=True)
        return j[0], r.returncode, (r.stdout.strip().splitlines()[-1:] or [r.stderr[-800:]])[0]
    with ThreadPoolExecutor(a.nproc) as ex:
        res = list(ex.map(one, jobs))
    bad = [r for r in res if r[1] != 0]
    print(json.dumps({'ran': len(res), 'failed': bad}))
    return 1 if bad else 0


def _cov(ds, n, o):
    if not ds:
        return None
    return sum(1 for d in ds if d['f'].get(o) is not None and within(d['f'][o][n])) / len(ds)


def compute(out=OUT):
    dec = json.loads((out / 'declaration.json').read_text())
    names = ['v1'] + list(dec['members'])
    deaths, skipped, steps = [], [], 0
    for ep, ks in dec['death_sample'].items():
        j = json.loads((out / 'child' / f"{ep.replace('/', '__')}.json").read_text())
        steps += j['steps']
        if not j['pass_']:
            skipped.append(ep)
            continue
        g = 's6e' if '/s6e/' in ep else 's5e'
        p = next(q for q in PARENTS if f'cp1-{q}' in ep)
        for k in ks:
            md = m118_death(ep, k)
            deaths.append({'episode': ep, 'k': k, 'stage': g, 'lineage': p, 'class': md['class'],
                           'boss_phase': md.get('boss_phase'),
                           'f': {o: j['windows'].get(f'{k}:{o}') for o in dec['offsets']}})
    guard = {n: {'alive': 0, 'hits': 0, 'new': 0} for n in names}
    gstage = {}
    gskipped, tele = [], {'decisions_with_telegraph': 0, 'telegraph_lasers': 0, 'telegraph_segments': 0}
    for ep in dec['guard_sample']:
        j = json.loads((out / 'child' / f"{ep.replace('/', '__')}.json").read_text())
        steps += j['steps']
        if not j['pass_']:
            gskipped.append(ep)
            continue
        g = 's3e' if '/s3e/' in ep else 's1h'
        for n in names:
            for x in (guard[n], gstage.setdefault(g, {m: {'alive': 0, 'new': 0} for m in names})[n]):
                x['alive'] += j['guard_alive']
                x['new'] += j['guard_new_alarms'][n]
            guard[n]['hits'] += j['guard_hits'][n]
        for k_ in tele:
            tele[k_] += j['telegraph'][k_]
    hsteps, hskipped, held = 0, [], []
    for ep in dec['heldout_sample']:
        j = json.loads((out / 'child' / f"{ep.replace('/', '__')}.json").read_text())
        hsteps += j['steps']
        if not j['pass_']:
            hskipped.append(ep)
            continue
        g = 's6e' if '/s6e/' in ep else 's5e'
        for x in j.get('heldout_deaths', []):
            held.append({'episode': ep, 'k': x['k'], 'stage': g, 'class': x['class'], 'killer': x['killer']['kind'],
                         'f': {o: j['windows'].get(f"{x['k']}:{o}") for o in dec['offsets']}})
    jsn = lambda d: {int(k): v for k, v in d.items()}   # noqa: E731
    for d in deaths + held:
        d['f'] = jsn(d['f'])
    every = deaths
    table = {}
    for n in names:
        table[n] = {'coverage': _cov(every, n, OFFSET),
                    'rate': guard[n]['new'] / guard[n]['alive'] if guard[n]['alive'] else None,
                    'guard_hit_rate': guard[n]['hits'] / guard[n]['alive'] if guard[n]['alive'] else None,
                    'coverage_by_offset': {o: _cov(every, n, o) for o in dec['offsets']},
                    'coverage_s5': _cov([d for d in every if d['stage'] == 's5e'], n, OFFSET),
                    'coverage_s6': _cov([d for d in every if d['stage'] == 's6e'], n, OFFSET),
                    'coverage_class_A': _cov([d for d in every if d['class'] == 'A'], n, OFFSET),
                    'coverage_class_C': _cov([d for d in every if d['class'] == 'C'], n, OFFSET),
                    'coverage_per_lineage': {p: _cov([d for d in every if d['lineage'] == p], n, OFFSET)
                                             for p in PARENTS},
                    'rate_per_stage': {g: (v[n]['new'] / v[n]['alive'] if v[n]['alive'] else None)
                                       for g, v in gstage.items()},
                    'heldout_coverage_laser_AC': _cov([d for d in held if d['killer'] == 'laser'
                                                       and d['class'] in COVER_CLASSES], n, OFFSET),
                    'heldout_coverage_laser_AC_k10': _cov([d for d in held if d['killer'] == 'laser'
                                                           and d['class'] in COVER_CLASSES], n, 10),
                    'heldout_coverage_laser_all': _cov([d for d in held if d['killer'] == 'laser'], n, OFFSET),
                    'heldout_coverage_all_deaths': _cov(held, n, OFFSET)}
    mem = {m: {'coverage': table[m]['coverage'], 'rate': table[m]['rate']} for m in dec['members']}
    sel, elig = select(mem)
    hcls = {}
    for d in held:
        key = f"{d['stage']}/{d['killer']}/{d['class']}"
        hcls[key] = hcls.get(key, 0) + 1
    res = {'task': TASK_ID, 'n_deaths': len(deaths), 'n_deaths_declared': dec['n_deaths'], 'skipped_death_episodes':
           skipped, 'skipped_guard_episodes': gskipped, 'guard_alive_decisions': guard['v1']['alive'],
           'table': table, 'eligible': elig, 'selected': sel,
           'selected_coverage': None if sel is None else table[sel]['coverage'],
           'gate_pass': bool(sel is not None and gate(table[sel]['coverage'])),
           'deaths_by_stage_class': {g: {c: sum(1 for d in deaths if d['stage'] == g and d['class'] == c)
                                         for c in COVER_CLASSES} for g in ('s5e', 's6e')},
           'guard_telegraph': tele, 'decisions': steps,
           'heldout': {'episodes': len(dec['heldout_sample']), 'skipped': hskipped, 'decisions': hsteps,
                       'life_losses': len(held), 'classes': dict(sorted(hcls.items())),
                       'n_laser_AC': sum(1 for d in held if d['killer'] == 'laser' and d['class'] in COVER_CLASSES)}}
    res['verdict'] = 'PASS' if res['gate_pass'] else 'FALSIFIED at step 0'
    return res, deaths, held


def cmd_compute(a):
    res, deaths, held = compute()
    (OUT / 'selection.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    (OUT / 'deaths.json').write_text(json.dumps({'deaths': deaths, 'heldout': held}, sort_keys=True, default=str) +
                                     '\n')
    print(json.dumps({k: res[k] for k in ('selected', 'selected_coverage', 'gate_pass', 'n_deaths', 'decisions',
                                          'eligible')}))
    print(json.dumps({n: {'cov': v['coverage'], 'rate': v['rate'], 'k10': v['coverage_by_offset'][10],
                          'held': v['heldout_coverage_laser_AC']} for n, v in res['table'].items()}, default=str))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    sub.add_parser('declare')
    s = sub.add_parser('child')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--episode', required=True)
    s.add_argument('--kind', required=True, choices=['deaths', 'guard', 'heldout'])
    s.add_argument('--deaths', default='')
    s.add_argument('--out-dir', default=str(OUT / 'child'))      # plumbing smoke (outside every sample): OUT/../smoke
    s = sub.add_parser('run')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--nproc', type=int, default=2)
    sub.add_parser('compute')
    a = ap.parse_args(argv)
    return {'declare': cmd_declare, 'child': cmd_child, 'run': cmd_run, 'compute': cmd_compute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
