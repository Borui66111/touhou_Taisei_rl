#!/usr/bin/env python3
"""M121 step 0 (lane B): offline new-alarm gate and coverage report of the COMBINED fork (tti_fork_comb: fork2 fd2_m0 +
tele_r6 telegraphs, per-action first hit = min) on SPENT VAL logs (no training, no counted episode, no dev seed).
Brief claude/taisei-rsi-worker-brief-20261213-b.md, lane B, task M121.

This file, tti_fork_comb.py and the declaration (`declare` -> evidence/m121_combined_fork_20261213/step0/
declaration.json) are committed BEFORE any step-0 metric is computed (as M118 / M119 / M120).

H121: adding laser telegraph hazards (tele_r6, M120) on top of the kinematic fork (fd2_m0, M119) lifts Stage 6 Easy
  survival over fork2 alone without hurting Stage 5 Easy / Stage 3 Normal; the two forks cover different S6 killers.
MEMBERS (fixed by the brief; NO selection): comb = tti_fork_comb.first_hit (fork2 fd2_m0 + tele_r6, min); reported
  beside it: v1 (the S30F shield's own fork), fork2 = fd2_m0 alone (M119 ARM = M121 REF), tele = tele_r6 alone (M120 ARM).
SAMPLES (declared here, before any metric):
  GUARD: = M119's / M120's guard: spent val BOMB logs on Stage 3 Easy + Stage 1 Hard, 8 episodes per lineage: M100 final
    s3e (M75-107 BOMB, seeds 125000-125003) + M98 final s1h (M75-107 BOMB, seeds 135000-135003), lineages 48500 / 48600
    / 48700 -> 24 episodes; every alive decision (trace col 3 pre-alive == 1). (M119 / M120: 315,921 alive decisions.)
  DEATHS (report only): M118's declared S5 + S6 sample (48 spent val BOMB episodes), the UNION of M119's step-0 deaths
    (M118 primary class B or C, any killer: 104) and M120's (killer laser AND class A or C: 64), from M118's committed
    diag files (script 9be75736...); every death is tagged with the set(s) it belongs to.
METRICS (horizon 30 = the S30F shield horizon; 'predicts a hit within 30' = first-hit frame in 1..30 for the played
  movement action HELD, the executed action trace col 0 at that decision):
  new-alarm rate(member) = share of alive GUARD decisions where the member predicts a hit within 30 and v1 does not
    (M119's / M120's definition); also reported: comb new alarms vs fork2 (hit within 30 where fork2 has none), guard
    hit rates, per stage.
  coverage(member, offset o) = share of deaths where the member at decision j = k - o (k = the fatal decision; snapshot
    S_j; fork2's history = the observed decision snapshots before and at j) predicts a hit within 30; reported at o = 5
    (and every o in 1..10) on the M119 set, the M120 set and the union, per stage / M118 class / killer kind / lineage.
GATE (brief): comb new-alarm rate <= 2.5 % -> PASS (go on to the checks and the preregistration); else M121 FALSIFIED at
  step 0 (stop, report the table). Coverage is report only ("should be >= max of the two": by construction comb >= each
  component on every death; reported, not gated).
FIDELITY (fail closed per episode -> the episode is skipped and counted; no metric from it): open-loop re-simulation of
  the committed actions (trace col 0 + Bomb steps = the committed replay child's input, M118's pipeline); before every
  step trace col 3 (pre-alive) == native player.alive; at every metric window decision and every 10th decision: fork
  'v1' (tti_fork2 mode v1, 18 actions, 60 frames) encodes EXACTLY to obs_tskill3.tskill3_block's TTI entries AND
  decodes to the logged shield row (t of trace col 1 == row col 3; overridden / fallback rows: t of row col 1 ==
  row col 4). fork2's history is pushed at EVERY decision (as the M119 / M121 driver does).
BUDGET: <= 1,200,000 re-simulation decisions (= M119's / M120's step-0 line); exact cost known before launch from the
  committed traces (DEATHS: last fatal decision of the union in each episode - 1; GUARD: full trace), refused above.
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
OUT = HERE / 'evidence' / 'm121_combined_fork_20261213' / 'step0'
M118_DIR = HERE / 'evidence' / 'm118_fork_fidelity_20261212'
TASK_ID = 'M121'
PARENTS = (48500, 48600, 48700)
NAMES = ('v1', 'fork2', 'tele', 'comb')
H_SHIELD = 30
OFFSET = 5
OFFSETS = tuple(range(1, 11))
RATE_MAX = 0.025
CHECK_EVERY = 10
BUDGET = 1_200_000
GUARD = {'s3e': ('m100-run-20261211', 125000), 's1h': ('m98-run-20261211', 135000)}
GUARD_N = 4
M119_CLASSES = ('B', 'C')
M120_CLASSES = ('A', 'C')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ declared samples (pure set rules tested)
def guard_sample():
    out = []
    for g, (job, s0) in GUARD.items():
        for p in PARENTS:
            for s in range(s0, s0 + GUARD_N):
                out.append(f'{job}/run-{p}/final/{g}/m75_arm_of_{p}/bomb/{s}')
    return out


def in_m119_set(death):
    return death['class'] in M119_CLASSES


def in_m120_set(death):
    return death['killer']['kind'] == 'laser' and death['class'] in M120_CLASSES


def death_sample():
    """{episode: [fatal decisions k in the union]} from M118's committed diag files of its declared S5 + S6 sample."""
    dec = json.loads((M118_DIR / 'declaration.json').read_text())
    out = {}
    for g in ('s5e', 's6e'):
        for ep in dec['sample'][g]:
            d = json.loads((M118_DIR / 'diag' / f"{ep.replace('/', '__')}.json").read_text())
            if not d.get('pass_'):
                continue
            ks = [x['k'] for x in d['deaths'] if in_m119_set(x) or in_m120_set(x)]
            if ks:
                out[ep] = ks
    return out


def m118_death(ep, k):
    d = json.loads((M118_DIR / 'diag' / f"{ep.replace('/', '__')}.json").read_text())
    return next(x for x in d['deaths'] if x['k'] == k)


def cost(ep, deaths=None):
    import m118_fork_fidelity as m118
    if deaths is not None:
        return max(deaths) - 1
    return len(m118.load_episode(ep)['trace'])


def within(f, h=H_SHIELD):
    return 1 <= int(f) <= h


def gate(rate):
    return rate is not None and rate <= RATE_MAX


# ------------------------------------------------------------------ child: one episode
def frames_for(snap, hist, act, horizon=H_SHIELD):
    """{member: first-hit frame of the played action} for v1 / fork2 / tele / comb on one snapshot."""
    import tti_fork2 as f2
    import tti_fork_comb as fc
    c, info = fc.first_hit(snap, hist, horizon=horizon, actions=[act])
    v1 = f2.first_hit(snap, None, 'v1', horizon=horizon, actions=[act])[0]
    return {'v1': int(v1[0]), 'fork2': int(info['first_fork2'][0]), 'tele': int(info['first_tele'][0]),
            'comb': int(c[0])}, info


def cmd_child(a):
    import m118_fork_fidelity as m118
    import tti_fork2 as f2
    import tti_shield
    from native_rl import obs_tskill3 as t3
    from native_rl.env import EnvConfig, REWARD_PRESETS, TaiseiEnv
    if t3.SCHEMA != 'tskill3_v1':
        raise SystemExit('unexpected TSKILL3 schema')
    e = m118.load_episode(a.episode)
    if e['fmt'] != 'bomb':
        raise SystemExit('BOMB logs only')
    deaths = json.loads(a.deaths) if a.kind == 'deaths' else None
    out = pathlib.Path(a.out_dir) / f"{a.episode.replace('/', '__')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tr, rows = e['trace'], e['rows']
    windows = {}
    if deaths is not None:
        for k in deaths:
            for o in OFFSETS:
                if k - o >= 0:
                    windows.setdefault(k - o, []).append((k, o))
        last = max(deaths) - 1
    else:
        last = len(tr) - 1
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=e['stage'],
                    difficulty=e['difficulty'], practice=False, max_frames=e['cap'], **REWARD_PRESETS['v2.1'])
    mism, checked, steps = [], 0, 0
    hist = f2.ProjectileHistory()
    win_rec = {}
    guard = {n: 0 for n in NAMES}
    guard_new = {n: 0 for n in NAMES}
    comb_new_vs_fork2 = 0
    guard_alive = 0
    tele = {'decisions_with_telegraph': 0, 'telegraph_segments': 0}
    t0 = time.time()
    with TaiseiEnv(cfg) as env:
        env.reset(seed=e['seed'])
        for i in range(last + 1):
            st = env.prev[0]
            if int(tr[i][3]) != int(st.player.alive):
                mism.append([i, 'pre_alive'])
                break
            snap = env.prev
            hist.push(snap)
            if i % CHECK_EVERY == 0 or i in windows:
                first, _ = f2.first_hit(snap, None, 'v1')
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
            act = int(tr[i][0])
            if i in windows:
                rec, info = frames_for(snap, hist, act)
                rec['_tele_segments'] = info['n_tele_segments']
                for ko in windows[i]:
                    win_rec[f'{ko[0]}:{ko[1]}'] = rec
            elif deaths is None and int(tr[i][3]) == 1:
                guard_alive += 1
                rec, info = frames_for(snap, hist, act)
                hit = {n: within(rec[n]) for n in NAMES}
                for n in NAMES:
                    guard[n] += int(hit[n])
                    guard_new[n] += int(hit[n] and not hit['v1'])
                comb_new_vs_fork2 += int(hit['comb'] and not hit['fork2'])
                if info['n_tele_segments']:
                    tele['decisions_with_telegraph'] += 1
                    tele['telegraph_segments'] += info['n_tele_segments']
            if i == last:
                break
            _, _, term, trunc, _ = env.step(e['acts'][i])
            steps += 1
            if term or trunc:
                break
    res = {'episode': a.episode, 'stage': e['stage'], 'difficulty': e['difficulty'], 'seed': e['seed'],
           'cand': e['cand'], 'steps': steps, 'last': last, 'checked': checked, 'mismatches': mism,
           'wall_s': round(time.time() - t0, 1), 'kind': a.kind}
    res['pass_'] = not mism and steps == last
    if deaths is not None:
        res['deaths'] = deaths
        res['windows'] = win_rec
    else:
        res.update(guard_alive=guard_alive, guard_hits=guard, guard_new_alarms=guard_new,
                   comb_new_vs_fork2=comb_new_vs_fork2, telegraph=tele)
    out.write_text(json.dumps(res, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('episode', 'steps', 'pass_', 'checked', 'wall_s')}))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ declaration / runner / compute
def cmd_declare(a):
    OUT.mkdir(parents=True, exist_ok=True)
    ds, gs = death_sample(), guard_sample()
    c_d = {ep: cost(ep, ks) for ep, ks in ds.items()}
    c_g = {ep: cost(ep) for ep in gs}
    sets = {'m119': 0, 'm120': 0, 'both': 0}
    for ep, ks in ds.items():
        for k in ks:
            d = m118_death(ep, k)
            a1, a2 = in_m119_set(d), in_m120_set(d)
            sets['m119'] += int(a1)
            sets['m120'] += int(a2)
            sets['both'] += int(a1 and a2)
    dec = {'task': TASK_ID, 'script': 'research/rsi/m121_step0.py', 'script_sha256': sha256(__file__),
           'tti_fork_comb_sha256': sha256(HERE / 'tti_fork_comb.py'),
           'pins': {f: sha256(HERE / f) for f in ('tti_fork2.py', 'tti_fork_tele.py', 'm118_fork_fidelity.py',
                                                  'tti_shield.py', 'tti_shield_ext.py', 'oracle_lookahead.py',
                                                  'tti_shield_bomb.py')},
           'obs_tskill3_sha256': sha256(ROOT / 'my_test' / 'native_rl' / 'obs_tskill3.py'),
           'members': list(NAMES), 'h_shield': H_SHIELD, 'offset': OFFSET, 'offsets': list(OFFSETS),
           'rate_max': RATE_MAX,
           'gate_rule': 'comb new-alarm rate (hit within 30 for the played action where v1 has none, share of alive '
                        'GUARD decisions) <= 2.5 % -> PASS; else M121 FALSIFIED at step 0. Coverage is report only.',
           'death_sample': ds, 'n_deaths': sum(len(v) for v in ds.values()), 'death_sets': sets,
           'guard_sample': gs,
           'cost': {'deaths': sum(c_d.values()), 'guard': sum(c_g.values()),
                    'total': sum(c_d.values()) + sum(c_g.values())}, 'budget': BUDGET, 'doc': __doc__}
    if dec['cost']['total'] > BUDGET:
        sys.exit(f'step 0 cost {dec["cost"]} above the line')
    (OUT / 'declaration.json').write_text(json.dumps(dec, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: dec[k] for k in ('script_sha256', 'tti_fork_comb_sha256', 'n_deaths', 'death_sets',
                                          'cost')}))
    return 0


def cmd_run(a):
    dec = json.loads((OUT / 'declaration.json').read_text())
    if dec['script_sha256'] != sha256(__file__) or dec['tti_fork_comb_sha256'] != sha256(HERE / 'tti_fork_comb.py'):
        sys.exit('script / tti_fork_comb changed after the declaration')
    me = [sys.executable, str(pathlib.Path(__file__).resolve()), 'child', '--library', a.library, '--resource-path',
          a.resource_path]
    jobs = [(ep, 'deaths', json.dumps(ks)) for ep, ks in dec['death_sample'].items()] + \
        [(ep, 'guard', '') for ep in dec['guard_sample']]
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


def coverage_block(ds, offsets):
    out = {}
    for n in NAMES:
        out[n] = {'n': len(ds), 'k5': _cov(ds, n, OFFSET), 'k10': _cov(ds, n, 10),
                  'by_offset': {o: _cov(ds, n, o) for o in offsets},
                  'by_stage': {g: _cov([d for d in ds if d['stage'] == g], n, OFFSET) for g in ('s5e', 's6e')},
                  'by_class': {c: _cov([d for d in ds if d['class'] == c], n, OFFSET) for c in 'DSABC'},
                  'by_killer': {kk: _cov([d for d in ds if d['killer'] == kk], n, OFFSET)
                                for kk in sorted({d['killer'] for d in ds})},
                  'by_lineage': {p: _cov([d for d in ds if d['lineage'] == p], n, OFFSET) for p in PARENTS}}
    return out


def compute(out=OUT):
    dec = json.loads((out / 'declaration.json').read_text())
    deaths, skipped, steps = [], [], 0
    for ep, ks in dec['death_sample'].items():
        j = json.loads((out / 'child' / f"{ep.replace('/', '__')}.json").read_text())
        steps += j['steps']
        if not j['pass_']:
            skipped.append(ep)
            continue
        g = 's6e' if '/s6e/' in ep else 's5e'
        p = next(q for q in PARENTS if f'-{q}/' in ep)
        for k in ks:
            md = m118_death(ep, k)
            f = {int(o): j['windows'].get(f'{k}:{o}') for o in dec['offsets']}
            deaths.append({'episode': ep, 'k': k, 'stage': g, 'lineage': p, 'class': md['class'],
                           'killer': md['killer']['kind'], 'boss_phase': md.get('boss_phase'),
                           'm119': in_m119_set(md), 'm120': in_m120_set(md), 'f': f})
    guard = {n: {'alive': 0, 'hits': 0, 'new': 0} for n in NAMES}
    gstage, gskipped, cnv = {}, [], 0
    tele = {'decisions_with_telegraph': 0, 'telegraph_segments': 0}
    for ep in dec['guard_sample']:
        j = json.loads((out / 'child' / f"{ep.replace('/', '__')}.json").read_text())
        steps += j['steps']
        if not j['pass_']:
            gskipped.append(ep)
            continue
        g = 's3e' if '/s3e/' in ep else 's1h'
        gs = gstage.setdefault(g, {n: {'alive': 0, 'new': 0} for n in NAMES})
        for n in NAMES:
            for x in (guard[n], gs[n]):
                x['alive'] += j['guard_alive']
                x['new'] += j['guard_new_alarms'][n]
            guard[n]['hits'] += j['guard_hits'][n]
        cnv += j['comb_new_vs_fork2']
        for k_ in tele:
            tele[k_] += j['telegraph'][k_]
    alive = guard['v1']['alive']
    rates = {n: {'new_alarm_rate': guard[n]['new'] / alive if alive else None,
                 'hit_rate': guard[n]['hits'] / alive if alive else None,
                 'new_alarms': guard[n]['new'],
                 'per_stage': {g: (v[n]['new'] / v[n]['alive'] if v[n]['alive'] else None) for g, v in gstage.items()}}
             for n in NAMES}
    rate = rates['comb']['new_alarm_rate']
    res = {'task': TASK_ID, 'guard_alive_decisions': alive, 'skipped_guard_episodes': gskipped,
           'skipped_death_episodes': skipped, 'rates': rates,
           'comb_new_vs_fork2': {'alarms': cnv, 'rate': cnv / alive if alive else None},
           'guard_telegraph': tele, 'gate_rate': rate, 'gate_max': RATE_MAX, 'gate_pass': gate(rate),
           'n_deaths': len(deaths), 'n_deaths_declared': dec['n_deaths'],
           'coverage': {'m119_set': coverage_block([d for d in deaths if d['m119']], dec['offsets']),
                        'm120_set': coverage_block([d for d in deaths if d['m120']], dec['offsets']),
                        'union': coverage_block(deaths, dec['offsets'])},
           'decisions': steps}
    res['comb_ge_max_component_every_death'] = all(
        (not any(within(d['f'][o][n]) for n in ('fork2', 'tele'))) or within(d['f'][o]['comb'])
        for d in deaths for o in dec['offsets'] if d['f'].get(o) is not None)
    res['verdict'] = 'PASS' if res['gate_pass'] else 'FALSIFIED at step 0'
    return res, deaths


def cmd_compute(a):
    res, deaths = compute()
    (OUT / 'selection.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    (OUT / 'deaths.json').write_text(json.dumps({'deaths': deaths}, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('verdict', 'gate_rate', 'gate_pass', 'n_deaths', 'decisions',
                                          'comb_new_vs_fork2', 'comb_ge_max_component_every_death')}, default=str))
    print(json.dumps({s: {n: res['coverage'][s][n]['k5'] for n in NAMES} for s in res['coverage']}, default=str))
    print(json.dumps({n: res['rates'][n]['new_alarm_rate'] for n in NAMES}, default=str))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    sub.add_parser('declare')
    s = sub.add_parser('child')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--episode', required=True)
    s.add_argument('--kind', required=True, choices=['deaths', 'guard'])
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
