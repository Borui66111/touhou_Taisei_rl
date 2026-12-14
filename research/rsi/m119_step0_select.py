#!/usr/bin/env python3
"""M119 step 0 (lane A): offline selection of the kinematic fork v2 member on SPENT VAL logs (no training, no counted
episode, no dev seed). Brief claude/taisei-rsi-worker-brief-20261212-f.md, lane A, task M119.

This file, tti_fork2.py and the declaration (`declare` -> evidence/m119_kinematic_fork_20261212/step0/declaration.json)
are committed BEFORE any step-0 metric is computed (as M108 / M118).

FAMILY (declared by the brief): {FD1, FD2} x hitbox margin {0, +1 px} = members fd1_m0, fd1_m1, fd2_m0, fd2_m1
  (tti_fork2.first_hit(snapshot, history, mode, margin); reference v1 = mode 'v1', margin 0 = the shield's fork).
SAMPLES (declared here, before any metric):
  DEATHS: M118's declared S5 + S6 sample (48 spent val BOMB episodes: M115 CP1 s5e/s6e 141000-141001 / 141100-141101,
    M112 CP1 129000-129001 / 129100-129101, lineages 48500 / 48600 / 48700, both arms), every life loss whose M118
    PRIMARY class (committed evidence/m118_fork_fidelity_20261212/diag/*.json, script 9be75736...) is B or C. Expected
    from M118's result: S5 B 11 + C 48, S6 B 5 + C 40 = 104 life losses (the denominator is whatever the committed diag
    files hold; disclosed).
  GUARD: spent val BOMB logs on Stage 3 Easy + Stage 1 Hard, 8 episodes per lineage: M100 final s3e (M75-107 BOMB,
    seeds 125000-125003) + M98 final s1h (M75-107 BOMB, seeds 135000-135003), lineages 48500 / 48600 / 48700 -> 24
    episodes (318,976 decisions by their committed traces); every alive decision (trace col 3 pre-alive == 1).
METRICS (horizon 30 = the S30F shield horizon; 'predicts a hit within 30' = first-hit frame in 1..30 for the played
  movement action HELD, the executed action trace col 0 at that decision):
  coverage(member, offset 5)  = share of DEATHS where the member at decision j = k - 5 (k = the fatal decision; the
                                snapshot S_j, history S_{j-2}, S_{j-1}, S_j) predicts a hit within 30;
  new-alarm rate(member)      = share of alive GUARD decisions where the member predicts a hit within 30 and v1 does
                                not;
  report: coverage at every offset 1..10 (incl. k - 10), v1 coverage, coverage on S6 nonlinear NOCLEAR killers alone
  (M118 entity_type 'projectile/nonlinear' and killer flags & NOCLEAR (1 << 4; M118: flags 19 = NOSPAWNFLARE |
  NOSPAWNFADE | NOCLEAR)), per stage / per lineage / per M118 class, guard alarm rates per stage, fd fallback shares.
SELECTION RULE (brief, fixed): among members with new-alarm rate <= 2.0 %, the highest coverage (ties: lower rate,
  then FD1, then margin 0). GATE: selected coverage >= 0.30, else M119 FALSIFIED at step 0 (stop, report the table).
FIDELITY (fail closed per episode -> the episode is skipped and counted; no metric from it): open-loop re-simulation of
  the committed actions (trace col 0 + Bomb steps, = the committed replay child's input, M118's pipeline); before every
  step trace col 3 (pre-alive) == native player.alive; at every metric decision and every 10th decision:
  tti_fork2 'v1' (18 actions, 60 frames) encodes EXACTLY to obs_tskill3.tskill3_block's TTI entries AND decodes to the
  logged shield row (t of trace col 1 == row col 3; overridden / fallback rows: t of row col 1 == row col 4).
BUDGET: step 0 <= 1,200,000 re-simulation decisions (brief); the exact cost is known before launch from the committed
  traces (DEATHS: last B/C fatal decision of each episode; GUARD: full trace), refused above 1.2M.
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
OUT = HERE / 'evidence' / 'm119_kinematic_fork_20261212' / 'step0'
M118_DIR = HERE / 'evidence' / 'm118_fork_fidelity_20261212'
TASK_ID = 'M119'
PARENTS = (48500, 48600, 48700)
MEMBERS = (('fd1', 0.0), ('fd1', 1.0), ('fd2', 0.0), ('fd2', 1.0))
H_SHIELD = 30
OFFSET = 5
OFFSETS = tuple(range(1, 11))
COVER_CLASSES = ('B', 'C')
NOCLEAR = 1 << 4
RATE_MAX = 0.02
GATE = 0.30
CHECK_EVERY = 10
BUDGET = 1_200_000
GUARD = {'s3e': ('m100-run-20261211', 125000), 's1h': ('m98-run-20261211', 135000)}
GUARD_N = 4


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def mname(mode, margin):
    return f'{mode}_m{int(margin)}'


# ------------------------------------------------------------------ declared samples
def guard_sample():
    out = []
    for g, (job, s0) in GUARD.items():
        for p in PARENTS:
            for s in range(s0, s0 + GUARD_N):
                out.append(f'{job}/run-{p}/final/{g}/m75_arm_of_{p}/bomb/{s}')
    return out


def death_sample():
    """{episode: [fatal decisions k of class B / C]} from M118's committed diag files of its declared S5 + S6 sample."""
    dec = json.loads((M118_DIR / 'declaration.json').read_text())
    out = {}
    for g in ('s5e', 's6e'):
        for ep in dec['sample'][g]:
            d = json.loads((M118_DIR / 'diag' / f"{ep.replace('/', '__')}.json").read_text())
            if not d.get('pass_'):
                continue
            ks = [x['k'] for x in d['deaths'] if x['class'] in COVER_CLASSES]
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


# ------------------------------------------------------------------ pure selection (tested)
def select(table):
    """table {member: {'coverage': float, 'rate': float}} -> (selected member or None, eligible list). Rule: rate <=
    2.0 %, highest coverage; ties: lower rate, then FD1, then margin 0."""
    elig = [m for m, v in table.items() if v['rate'] <= RATE_MAX]
    if not elig:
        return None, []
    key = lambda m: (-table[m]['coverage'], table[m]['rate'], 0 if m.startswith('fd1') else 1,   # noqa: E731
                     0 if m.endswith('_m0') else 1)
    return sorted(elig, key=key)[0], elig


def gate(cov):
    return cov is not None and cov >= GATE


def within(f, h=H_SHIELD):
    return 1 <= int(f) <= h


# ------------------------------------------------------------------ child: one episode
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
    deaths = json.loads(a.deaths) if a.deaths else None
    out = pathlib.Path(a.out_dir) / f"{a.episode.replace('/', '__')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tr, rows = e['trace'], e['rows']
    if deaths is not None:
        last = max(deaths) - 1
        windows = {}
        for k in deaths:
            for o in OFFSETS:
                if k - o >= 0:
                    windows.setdefault(k - o, []).append((k, o))
        need = set()
        for j in windows:
            need |= {j - 2, j - 1, j}
    else:
        last = len(tr) - 1
        windows, need = {}, None
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=e['stage'],
                    difficulty=e['difficulty'], practice=False, max_frames=e['cap'], **REWARD_PRESETS['v2.1'])
    names = ['v1'] + [mname(*m) for m in MEMBERS]
    mism, checked, steps = [], 0, 0
    hist = f2.ProjectileHistory()
    win_rec = {}
    guard = {n: 0 for n in names}
    guard_new = {n: 0 for n in names}
    guard_alive = 0
    fb = {'n_proj': 0, 'n_fd1': 0, 'n_fd2': 0}
    t0 = time.time()
    with TaiseiEnv(cfg) as env:
        env.reset(seed=e['seed'])
        for i in range(last + 1):
            st = env.prev[0]
            if int(tr[i][3]) != int(st.player.alive):
                mism.append([i, 'pre_alive'])
                break
            snap = env.prev
            if need is None or i in need:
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
                rec = {}
                for n, (mode, mg) in zip(names, [('v1', 0.0)] + list(MEMBERS)):
                    f, info = f2.first_hit(snap, hist, mode, mg, horizon=H_SHIELD, actions=[act])
                    rec[n] = int(f[0])
                    if mode == 'fd2' and mg == 0.0:
                        rec['_fb'] = info
                for ko in windows[i]:
                    win_rec[f'{ko[0]}:{ko[1]}'] = rec
            elif need is None and int(tr[i][3]) == 1:
                guard_alive += 1
                v1hit = None
                for n, (mode, mg) in zip(names, [('v1', 0.0)] + list(MEMBERS)):
                    f, info = f2.first_hit(snap, hist, mode, mg, horizon=H_SHIELD, actions=[act])
                    hit = within(f[0])
                    if n == 'v1':
                        v1hit = hit
                    guard[n] += int(hit)
                    guard_new[n] += int(hit and not v1hit)
                    if mode == 'fd2' and mg == 0.0:
                        for k_ in fb:
                            fb[k_] += info[k_]
            if i == last:
                break
            _, _, term, trunc, _ = env.step(e['acts'][i])
            steps += 1
            if term or trunc:
                break
    res = {'episode': a.episode, 'stage': e['stage'], 'difficulty': e['difficulty'], 'seed': e['seed'],
           'cand': e['cand'], 'steps': steps, 'last': last, 'checked': checked, 'mismatches': mism,
           'wall_s': round(time.time() - t0, 1), 'kind': 'deaths' if deaths is not None else 'guard'}
    res['pass_'] = not mism and steps == last
    if deaths is not None:
        res['deaths'] = deaths
        res['windows'] = win_rec
    else:
        res.update(guard_alive=guard_alive, guard_hits=guard, guard_new_alarms=guard_new, fd2_fallback=fb)
    out.write_text(json.dumps(res, sort_keys=True) + '\n')
    print(json.dumps({k: res[k] for k in ('episode', 'steps', 'pass_', 'checked', 'wall_s')}))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ declaration / runner / compute
def cmd_declare(a):
    OUT.mkdir(parents=True, exist_ok=True)
    ds, gs = death_sample(), guard_sample()
    c_d = {ep: cost(ep, ks) for ep, ks in ds.items()}
    c_g = {ep: cost(ep) for ep in gs}
    dec = {'task': TASK_ID, 'script': 'research/rsi/m119_step0_select.py', 'script_sha256': sha256(__file__),
           'tti_fork2_sha256': sha256(HERE / 'tti_fork2.py'),
           'pins': {f: sha256(HERE / f) for f in ('m118_fork_fidelity.py', 'tti_shield.py', 'tti_shield_ext.py',
                                                  'oracle_lookahead.py', 'tti_shield_bomb.py')},
           'obs_tskill3_sha256': sha256(ROOT / 'my_test' / 'native_rl' / 'obs_tskill3.py'),
           'members': [mname(*m) for m in MEMBERS], 'h_shield': H_SHIELD, 'offset': OFFSET, 'offsets': list(OFFSETS),
           'cover_classes': list(COVER_CLASSES), 'noclear_bit': NOCLEAR, 'rate_max': RATE_MAX, 'gate': GATE,
           'selection_rule': 'among members with new-alarm rate <= 2.0 %, the highest coverage at k-5 (ties: lower '
                             'rate, then FD1, then margin 0); gate: selected coverage >= 0.30 else FALSIFIED at step 0',
           'death_sample': ds, 'n_deaths': sum(len(v) for v in ds.values()), 'guard_sample': gs,
           'cost': {'deaths': sum(c_d.values()), 'guard': sum(c_g.values()), 'total': sum(c_d.values()) +
                    sum(c_g.values())}, 'budget': BUDGET, 'doc': __doc__}
    if dec['cost']['total'] > BUDGET:
        sys.exit(f'step 0 cost {dec["cost"]["total"]} > {BUDGET}')
    (OUT / 'declaration.json').write_text(json.dumps(dec, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: dec[k] for k in ('script_sha256', 'tti_fork2_sha256', 'n_deaths', 'cost')}))
    return 0


def cmd_run(a):
    dec = json.loads((OUT / 'declaration.json').read_text())
    if dec['script_sha256'] != sha256(__file__) or dec['tti_fork2_sha256'] != sha256(HERE / 'tti_fork2.py'):
        sys.exit('script / tti_fork2 changed after the declaration')
    me = [sys.executable, str(pathlib.Path(__file__).resolve()), 'child', '--library', a.library, '--resource-path',
          a.resource_path]
    jobs = [(ep, json.dumps(ks)) for ep, ks in dec['death_sample'].items()] + [(ep, '') for ep in dec['guard_sample']]
    jobs = [j for j in jobs if not (OUT / 'child' / f"{j[0].replace('/', '__')}.json").exists()]
    jobs.sort(key=lambda j: -(max(json.loads(j[1])) if j[1] else 20000))

    def one(j):
        r = subprocess.run(me + ['--episode', j[0], '--deaths', j[1]], capture_output=True, text=True)
        return j[0], r.returncode, (r.stdout.strip().splitlines()[-1:] or [r.stderr[-800:]])[0]
    with ThreadPoolExecutor(a.nproc) as ex:
        res = list(ex.map(one, jobs))
    bad = [r for r in res if r[1] != 0]
    print(json.dumps({'ran': len(res), 'failed': bad}))
    return 1 if bad else 0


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
            flags = md['killer'].get('flags')
            nc = bool(md['entity_type'] == 'projectile/nonlinear' and flags is not None and int(flags) & NOCLEAR)
            deaths.append({'episode': ep, 'k': k, 'stage': g, 'lineage': p, 'class': md['class'],
                           'entity_type': md['entity_type'], 'noclear_nonlinear': nc,
                           'f': {o: j['windows'].get(f'{k}:{o}') for o in dec['offsets']}})
    guard = {n: {'alive': 0, 'hits': 0, 'new': 0} for n in names}
    gstage = {}
    gskipped, fb = [], {'n_proj': 0, 'n_fd1': 0, 'n_fd2': 0}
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
        for k_ in fb:
            fb[k_] += j['fd2_fallback'][k_]

    def cov(sel, n, o):
        ds = [d for d in deaths if sel(d)]
        if not ds:
            return None
        return sum(1 for d in ds if d['f'][o] is not None and within(d['f'][o][n])) / len(ds)
    every = lambda d: True                                         # noqa: E731
    table = {}
    for n in names:
        table[n] = {'coverage': cov(every, n, OFFSET), 'rate': guard[n]['new'] / guard[n]['alive'] if guard[n]['alive']
                    else None, 'guard_hit_rate': guard[n]['hits'] / guard[n]['alive'] if guard[n]['alive'] else None,
                    'coverage_by_offset': {o: cov(every, n, o) for o in dec['offsets']},
                    'coverage_s5': cov(lambda d: d['stage'] == 's5e', n, OFFSET),
                    'coverage_s6': cov(lambda d: d['stage'] == 's6e', n, OFFSET),
                    'coverage_s6_noclear_nonlinear': cov(lambda d: d['stage'] == 's6e' and d['noclear_nonlinear'],
                                                         n, OFFSET),
                    'coverage_s6_noclear_nonlinear_k10': cov(lambda d: d['stage'] == 's6e' and d['noclear_nonlinear'],
                                                             n, 10),
                    'coverage_class_B': cov(lambda d: d['class'] == 'B', n, OFFSET),
                    'coverage_class_C': cov(lambda d: d['class'] == 'C', n, OFFSET),
                    'coverage_per_lineage': {p: cov(lambda d, p=p: d['lineage'] == p, n, OFFSET) for p in PARENTS},
                    'rate_per_stage': {g: (v[n]['new'] / v[n]['alive'] if v[n]['alive'] else None)
                                       for g, v in gstage.items()}}
    mem = {m: {'coverage': table[m]['coverage'], 'rate': table[m]['rate']} for m in dec['members']}
    sel, elig = select(mem)
    res = {'task': TASK_ID, 'n_deaths': len(deaths), 'n_deaths_declared': dec['n_deaths'], 'skipped_death_episodes':
           skipped, 'skipped_guard_episodes': gskipped, 'guard_alive_decisions': guard['v1']['alive'],
           'table': table, 'eligible': elig, 'selected': sel,
           'selected_coverage': None if sel is None else table[sel]['coverage'],
           'gate_pass': bool(sel is not None and gate(table[sel]['coverage'])),
           'n_s6_noclear_nonlinear': sum(1 for d in deaths if d['stage'] == 's6e' and d['noclear_nonlinear']),
           'deaths_by_stage_class': {g: {c: sum(1 for d in deaths if d['stage'] == g and d['class'] == c)
                                         for c in COVER_CLASSES} for g in ('s5e', 's6e')},
           'fd2_m0_guard_projectiles': fb, 'decisions': steps}
    res['verdict'] = 'PASS' if res['gate_pass'] else 'FALSIFIED at step 0'
    return res, deaths


def cmd_compute(a):
    res, deaths = compute()
    (OUT / 'selection.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    (OUT / 'deaths.json').write_text(json.dumps(deaths, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('selected', 'selected_coverage', 'gate_pass', 'n_deaths', 'decisions',
                                          'eligible')}))
    print(json.dumps({n: {'cov': v['coverage'], 'rate': v['rate'], 'k10': v['coverage_by_offset'][10]}
                      for n, v in res['table'].items()}, default=str))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    sub.add_parser('declare')
    s = sub.add_parser('child')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--episode', required=True)
    s.add_argument('--deaths', default='')
    s.add_argument('--out-dir', default=str(OUT / 'child'))      # plumbing smoke (outside the sample): OUT/../smoke
    s = sub.add_parser('run')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--nproc', type=int, default=2)
    sub.add_parser('compute')
    a = ap.parse_args(argv)
    return {'declare': cmd_declare, 'child': cmd_child, 'run': cmd_run, 'compute': cmd_compute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
