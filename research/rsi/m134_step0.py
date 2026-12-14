#!/usr/bin/env python3
"""M134 step 0 (lane B): offline member selection + gate for the STAGE-SCOPED moving-laser hazard (tti_fork_lasermo
on top of the combined fork, Stages 5 / 6 only) on SPENT VAL logs (no training, no counted episode, no dev seed, no
sealed seed). Brief claude/taisei-rsi-worker-brief-20261214-e.md, lane B, M134 (supervisor dispatch Cycle 94).

This file and the declaration (`declare` -> evidence/m134_scoped_lasermo_20261214/step0/declaration.json) are committed
BEFORE any step-0 metric on the declared sample is computed (as M118 / M119 / M120 / M121 / M127 / M129).

REUSE: the pinned m129_step0.py (d8b03026...; unchanged) supplies the per-decision fork evaluation
  (`frames_for`: v1 / comb / laser-motion member frames of the PLAYED action; member = tti_fork_comb.combine(comb,
  tti_fork_lasermo.lasermo_first_hit(...))), the comb shield-row fidelity check (`row_ok`), `within`, the M128 R1 death
  set (`m128_losses`, `is_gated`), `coverage_block` and the selection rule `select`. Rebound module constants only:
  NAMES / MEMBER_OF (the two FD1 members), RATE_MAX (-> the increment line 2.5 points), COVERAGE_MIN (-> 0.50).
  The child below is m129_step0's 'deaths' child (comb-row fidelity) extended to the full trace with the M134 guard
  accounting (re-stated, disclosed).
MEMBERS (brief): lm_fd1_m0, lm_fd1_m1 only (FD2 dropped: path-advancing lasers over-alarm, M129); reported beside
  them: v1 (the S30F shield's own fork) and comb (tti_fork_comb, the M121 ARM's fork).
SAMPLES (declared here, before any metric):
  GUARD_S56: the spent M121 CP1 ARM (comb) val logs S5E 146000-146007 and S6E 146100-146107 x lineages 48500 / 48600 /
    48700 (48 episodes; fanout/results/m121-cp1-20261213/cp1-<p>/cp1/<g>/m121_comb_of_<p>/bomb/<seed>). Guard decisions
    = every decision i with trace col 3 (pre-alive) == 1 that is NOT within the 60 decisions before a life loss:
    excluded iff k - 60 <= i <= k for some life loss k of that episode (k = a decision with pre-alive 1 and post-alive 0,
    trace cols 3 / 4 = m118.load_episode()['fatal']; the fatal decision itself belongs to the death).
  DEATHS (GATED): M128's R1 life losses (M128's committed per_life_loss.jsonl.gz, T-20261128-425; sample 'primary',
    class U or E-sel, killer laser_sub 'laser_moving') -> 35 life losses inside the S5E episodes above.
  DEATHS (REPORT ONLY): every other M128 primary life loss (32).
METRICS (horizon 30 = the S30F shield horizon; 'predicts a hit within 30' = first-hit frame in 1..30 for the PLAYED
  movement action = trace col 0; fork histories pushed at every decision as the M119 / M121 / M129 drivers do):
  increment(member) = share of GUARD_S56 decisions where member+comb predicts a hit within 30 and comb does not
    (brief). Also reported: new-alarm rates vs v1 (member and comb), hit rates, per-stage (S5E / S6E) splits.
  coverage(member) = share of the 35 gated deaths where member+comb at decision j0 = k - 5 predicts a hit within 30
    (gated; as M129, horizon 59 at the windows -- the same first frame within 30); also every offset 1..10, within 59,
    per lineage / boss phase, the comb baseline, and the report deaths by class / killer.
SELECTION + GATE (brief, verbatim): select the member with the highest coverage at k - 5 of M128's 35 R1 deaths whose
  increment <= 2.5 points (= M121's comb allowance over v1); ties -> lower increment (then member order). Gate:
  selected coverage >= 0.50. No eligible member (or coverage < 0.50) -> M134 FALSIFIED at step 0 (final).
FIDELITY (fail closed per episode -> skipped and counted; no metric from it; any skip -> INCOMPLETE, no selection):
  open-loop re-simulation of the committed actions (trace col 0 + Bomb steps = m118.load_episode); before every step
  trace col 3 == native player.alive; at every window decision and every 10th decision fork 'v1' encodes EXACTLY to
  obs_tskill3.tskill3_block's TTI entries and the logged comb shield row is reproduced by tti_fork_comb.first_hit (all
  18 actions; m129_step0.row_ok); every M128 k of the episode is a fatal decision of the trace.
BUDGET: the brief's step-0 line is <= 0.6M, but the briefed GUARD_S56 sample costs exactly the committed trace lengths
  of its 48 episodes (944,166 decisions: S5E 376,279 + S6E 567,887; the 35 gated deaths sit inside the S5E episodes,
  so they add nothing). Written reason (disclosed, carried into the preregistration): the guard set is fixed by the
  brief and cannot be cut without changing the criterion; the whole M134 projection stays inside the 4.5M task budget
  (step 0 0.94M + checks <= 0.25M + CP1 ~1.9M + CP2 ~1.0M + replays <= 0.06M ~= 4.2M). Declared line: 960,000
  (refused above).
Modes: declare | child (one episode per process) | run | compute
"""
from __future__ import annotations

import argparse
import gzip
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
import m129_step0 as s0  # noqa: E402  (pinned; stdlib-only import)

S0_SHA = 'd8b0302697cb'           # m129_step0.py sha256 prefix (pinned; checked in declare / run / child)
OUT = HERE / 'evidence' / 'm134_scoped_lasermo_20261214' / 'step0'
M124_DIR = HERE / 'evidence' / 'm124_comb_anatomy_20261213'
M129_SEL = HERE / 'evidence' / 'm129_laser_motion_20261214' / 'step0' / 'selection.json'
TASK_ID = 'M134'
PARENTS = (48500, 48600, 48700)
GUARD_JOB = 'm121-cp1-20261213'
GUARD_SEEDS = {'s5e': list(range(146000, 146008)), 's6e': list(range(146100, 146108))}
NAMES = ('v1', 'comb', 'lm_fd1_m0', 'lm_fd1_m1')
MEMBER_OF = {'lm_fd1_m0': ('fd1', 0.0), 'lm_fd1_m1': ('fd1', 1.0)}
INC_MAX = 0.025
COVERAGE_MIN = 0.50
EXCLUDE = 60
H_SHIELD, H_U, OFFSET, OFFSETS, CHECK_EVERY = s0.H_SHIELD, s0.H_U, s0.OFFSET, s0.OFFSETS, s0.CHECK_EVERY
BUDGET = 960_000
BRIEF_LINE = 600_000
SMOKE = ['m126-cp1-20261214/cp1-48500/cp1/s5e/m126_a1_of_48500/bomb/162005']   # = M121 ARM exactly; outside the sample


def bind():
    """Rebind the pinned m129_step0's module constants for M134 (its code unchanged)."""
    s0.NAMES, s0.MEMBER_OF, s0.RATE_MAX, s0.COVERAGE_MIN = NAMES, dict(MEMBER_OF), INC_MAX, COVERAGE_MIN
    return s0


bind()


def sha256(p):
    return s0.sha256(p)


def check_s0():
    if not sha256(HERE / 'm129_step0.py').startswith(S0_SHA):
        raise SystemExit('m129_step0.py changed (pin)')


# ------------------------------------------------------------------ declared samples / pure rules (tested)
def episode_rel(g, p, s):
    return f'{GUARD_JOB}/cp1-{p}/cp1/{g}/m121_comb_of_{p}/bomb/{s}'


def guard_sample():
    return [episode_rel(g, p, s) for g in ('s5e', 's6e') for p in PARENTS for s in GUARD_SEEDS[g]]


def stage_of(ep):
    return 's5e' if '/s5e/' in ep else 's6e'


def death_sample(losses=None):
    """{episode: sorted M128 primary fatal decisions k} (gated + report; all in S5E guard episodes)."""
    return s0.death_sample(losses)


def excluded(fatal, n=EXCLUDE):
    """Decisions excluded from the guard: k - n <= i <= k for every life loss k."""
    out = set()
    for k in fatal:
        out |= set(range(max(0, int(k) - n), int(k) + 1))
    return out


def is_guard(i, pre_alive, excl):
    return int(pre_alive) == 1 and i not in excl


def select(increments, coverage):
    """Brief rule via the pinned m129_step0.select with M134's constants: highest coverage among members with increment
    <= 2.5 points (ties: lower increment, then member order); gate coverage >= 0.50."""
    bind()
    return s0.select(increments, coverage)


def cost(ep):
    import m118_fork_fidelity as m118
    return len(m118.load_episode(ep)['trace'])


# ------------------------------------------------------------------ child: one episode (full trace)
def cmd_child(a):
    check_s0()
    import m118_fork_fidelity as m118
    import tti_fork2 as f2
    import tti_fork_comb as fc
    import tti_fork_lasermo as lm
    from native_rl import obs_tskill3 as t3
    from native_rl.env import EnvConfig, REWARD_PRESETS, TaiseiEnv
    if t3.SCHEMA != 'tskill3_v1':
        raise SystemExit('unexpected TSKILL3 schema')
    e = m118.load_episode(a.episode)
    if e['fmt'] != 'bomb':
        raise SystemExit('BOMB logs only')
    deaths = json.loads(a.deaths) if a.deaths else []
    out = pathlib.Path(a.out_dir) / f"{a.episode.replace('/', '__')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tr, rows = e['trace'], e['rows']
    fatal = list(e['fatal'])
    excl = excluded(fatal)
    windows = {}
    for k in deaths:
        for o in OFFSETS:
            if k - o >= 0:
                windows.setdefault(k - o, []).append((k, o))
    last = len(tr) - 1
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=e['stage'],
                    difficulty=e['difficulty'], practice=False, max_frames=e['cap'], **REWARD_PRESETS['v2.1'])
    mism = [] if set(deaths) <= set(fatal) else [[-1, 'm128_k_not_fatal']]
    checked, steps = 0, 0
    hist = f2.ProjectileHistory()
    lhist = lm.LaserHistory()
    win_rec = {}
    hits = {n: 0 for n in NAMES}
    new_v1 = {n: 0 for n in NAMES}
    inc = {n: 0 for n in NAMES[2:]}
    guard_n, alive_n, moving_n = 0, 0, 0
    lin = {'n_lasers': 0, 'n_matched': 0, 'n_moving': 0}
    t0 = time.time()
    with TaiseiEnv(cfg) as env:
        env.reset(seed=e['seed'])
        for i in range(last + 1):
            if mism:
                break
            st = env.prev[0]
            if int(tr[i][3]) != int(st.player.alive):
                mism.append([i, 'pre_alive'])
                break
            snap = env.prev
            hist.push(snap)
            lhist.push(snap)
            if i % CHECK_EVERY == 0 or i in windows:
                first1, _ = f2.first_hit(snap, None, 'v1')
                blk = t3.tskill3_block(snap)
                checked += 1
                if t3.encode_tti(list(first1)) != blk[6:24]:
                    mism.append([i, 'v1_vs_obs'])
                    break
                if not s0.row_ok(fc.decode(fc.first_hit(snap, hist)[0]), tr[i], rows[i]):
                    mism.append([i, 'comb_vs_row'])
                    break
            act = int(tr[i][0])
            alive_n += int(int(tr[i][3]) == 1)
            if i in windows:
                rec, info = s0.frames_for(snap, hist, lhist, act)
                rec['_n_lasers'] = info['n_lasers']
                rec['_n_moving'] = info['n_moving']
                for ko in windows[i]:
                    win_rec[f'{ko[0]}:{ko[1]}'] = rec
            if is_guard(i, tr[i][3], excl):
                guard_n += 1
                rec, info = s0.frames_for(snap, hist, lhist, act, horizon=H_SHIELD)
                h = {n: s0.within(rec[n]) for n in NAMES}
                for n in NAMES:
                    hits[n] += int(h[n])
                    new_v1[n] += int(h[n] and not h['v1'])
                for n in NAMES[2:]:
                    inc[n] += int(h[n] and not h['comb'])
                moving_n += int(info['n_moving'] > 0)
                for k_ in lin:
                    lin[k_] += int(info[k_])
            if i == last:
                break
            _, _, term, trunc, _ = env.step(e['acts'][i])
            steps += 1
            if term or trunc:
                break
    res = {'episode': a.episode, 'stage': e['stage'], 'difficulty': e['difficulty'], 'seed': e['seed'],
           'cand': e['cand'], 'steps': steps, 'last': last, 'checked': checked, 'mismatches': mism,
           'wall_s': round(time.time() - t0, 1), 'fatal': fatal, 'n_excluded': len(excl), 'deaths': deaths,
           'windows': win_rec, 'alive': alive_n, 'guard': guard_n, 'guard_hits': hits, 'guard_new_vs_v1': new_v1,
           'increment': inc, 'guard_with_moving': moving_n, 'lasers': lin}
    res['pass_'] = not mism and steps == last
    out.write_text(json.dumps(res, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('episode', 'steps', 'pass_', 'checked', 'guard', 'wall_s')}))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ declaration / runner / compute
def cmd_declare(a):
    check_s0()
    OUT.mkdir(parents=True, exist_ok=True)
    losses = s0.m128_losses()
    ds, gs = death_sample(losses), guard_sample()
    if not set(ds) <= set(gs):
        sys.exit('M128 deaths outside the guard episodes')
    gated = [[d['episode'], int(d['k'])] for d in losses if s0.is_gated(d)]
    c_g = {ep: cost(ep) for ep in gs}
    by = {g: sum(v for ep, v in c_g.items() if stage_of(ep) == g) for g in ('s5e', 's6e')}
    dec = {'task': TASK_ID, 'script': 'research/rsi/m134_step0.py', 'script_sha256': sha256(__file__),
           'm129_step0_sha256': sha256(HERE / 'm129_step0.py'),
           'tti_fork_lasermo_sha256': sha256(HERE / 'tti_fork_lasermo.py'),
           'pins': {f: sha256(HERE / f) for f in ('tti_fork_comb.py', 'tti_fork2.py', 'tti_fork_tele.py',
                                                  'm118_fork_fidelity.py', 'tti_shield.py', 'tti_shield_ext.py',
                                                  'oracle_lookahead.py', 'm129_laser_motion.py')},
           'm128_per_life_loss_sha256': sha256(s0.M128_DIR / 'per_life_loss.jsonl.gz'),
           'obs_tskill3_sha256': sha256(ROOT / 'my_test' / 'native_rl' / 'obs_tskill3.py'),
           'members': list(NAMES), 'member_params': {n: list(v) for n, v in MEMBER_OF.items()},
           'h_shield': H_SHIELD, 'h_u': H_U, 'offset': OFFSET, 'offsets': list(OFFSETS), 'exclude_before_loss': EXCLUDE,
           'increment_max': INC_MAX, 'coverage_min': COVERAGE_MIN,
           'gate_rule': 'select the member with the highest coverage at k - 5 of M128\'s 35 R1 deaths (member+comb '
                        'predicts a hit within 30 for the played action) whose increment (share of GUARD_S56 decisions '
                        'where member+comb predicts a hit within 30 and comb does not; GUARD_S56 = alive decisions of '
                        'the spent M121 CP1 ARM val logs S5E 146000-146007 and S6E 146100-146107 x 3 lineages, '
                        'excluding the 60 decisions before each life loss) <= 2.5 points; ties -> lower increment; '
                        'gate: selected coverage >= 0.50. No eligible member -> M134 FALSIFIED at step 0 (final).',
           'gated_deaths': gated, 'n_gated': len(gated), 'death_sample': ds,
           'n_deaths': sum(len(v) for v in ds.values()), 'guard_sample': gs, 'smoke': SMOKE,
           'cost': {'guard_by_stage': by, 'total': sum(c_g.values())}, 'budget_line': BUDGET,
           'brief_step0_line': BRIEF_LINE, 'doc': __doc__}
    if dec['cost']['total'] > BUDGET:
        sys.exit(f'step 0 cost {dec["cost"]} above the declared line')
    (OUT / 'declaration.json').write_text(json.dumps(dec, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: dec[k] for k in ('script_sha256', 'n_gated', 'n_deaths', 'cost')}))
    return 0


def _run_jobs(jobs, lib, res_path, out_dir, nproc):
    me = [sys.executable, str(pathlib.Path(__file__).resolve()), 'child', '--library', lib, '--resource-path',
          res_path, '--out-dir', str(out_dir)]
    jobs = [j for j in jobs if not (pathlib.Path(out_dir) / f"{j[0].replace('/', '__')}.json").exists()]

    def one(j):
        r = subprocess.run(me + ['--episode', j[0], '--deaths', j[1]], capture_output=True, text=True)
        return j[0], r.returncode, (r.stdout.strip().splitlines()[-1:] or [r.stderr[-800:]])[0]
    with ThreadPoolExecutor(nproc) as ex:
        res = list(ex.map(one, jobs))
    bad = [r for r in res if r[1] != 0]
    print(json.dumps({'ran': len(res), 'failed': bad}))
    return 1 if bad else 0


def cmd_run(a):
    check_s0()
    dec = json.loads((OUT / 'declaration.json').read_text())
    if dec['script_sha256'] != sha256(__file__) or dec['tti_fork_lasermo_sha256'] != sha256(HERE / 'tti_fork_lasermo.py'):
        sys.exit('script / tti_fork_lasermo changed after the declaration')
    import m118_fork_fidelity as m118
    lens = {ep: len(m118.load_episode(ep)['trace']) for ep in dec['guard_sample']}
    jobs = [(ep, json.dumps(dec['death_sample'].get(ep, []))) for ep in dec['guard_sample']]
    jobs.sort(key=lambda j: -lens[j[0]])
    return _run_jobs(jobs, a.library, a.resource_path, OUT / 'child', a.nproc)


def cmd_smoke(a):
    return _run_jobs([(ep, '[]') for ep in SMOKE], a.library, a.resource_path, OUT.parent / 'smoke', a.nproc)


def compute(out=OUT):
    bind()
    dec = json.loads((out / 'declaration.json').read_text())
    losses = {(d['episode'], int(d['k'])): d for d in s0.m128_losses() if d.get('sample') == 'primary'}
    deaths, skipped, steps = [], [], 0
    st = {g: {'episodes': 0, 'alive': 0, 'guard': 0, 'excluded_alive': 0, 'fatal': 0, 'with_moving': 0,
              'hits': {n: 0 for n in NAMES}, 'new_vs_v1': {n: 0 for n in NAMES}, 'inc': {n: 0 for n in NAMES[2:]}}
          for g in ('s5e', 's6e')}
    fatal_vs_m128 = []
    for ep in dec['guard_sample']:
        j = json.loads((out / 'child' / f"{ep.replace('/', '__')}.json").read_text())
        steps += j['steps']
        if not j['pass_']:
            skipped.append(ep)
            continue
        g = stage_of(ep)
        x = st[g]
        x['episodes'] += 1
        x['alive'] += j['alive']
        x['guard'] += j['guard']
        x['excluded_alive'] += j['alive'] - j['guard']
        x['fatal'] += len(j['fatal'])
        x['with_moving'] += j['guard_with_moving']
        for n in NAMES:
            x['hits'][n] += j['guard_hits'][n]
            x['new_vs_v1'][n] += j['guard_new_vs_v1'][n]
        for n in NAMES[2:]:
            x['inc'][n] += j['increment'][n]
        ks = dec['death_sample'].get(ep, [])
        if g == 's5e' and sorted(j['fatal']) != sorted(ks):
            fatal_vs_m128.append([ep, len(j['fatal']), len(ks)])
        p = next(q for q in PARENTS if f'-{q}/' in ep)
        for k in ks:
            md = losses[(ep, k)]
            f = {int(o): j['windows'].get(f'{k}:{o}') for o in dec['offsets']}
            deaths.append({'episode': ep, 'k': k, 'lineage': p, 'class': md['class'], 'entity_type': md['entity_type'],
                           'boss_phase': md.get('boss_phase'),
                           'laser_sub': ((md.get('killer') or {}).get('laser_sub') or {}).get('sub'),
                           'gated': s0.is_gated(md), 'f': f})
    gated = [d for d in deaths if d['gated']]
    tot = {k: sum(st[g][k] for g in st) for k in ('alive', 'guard', 'excluded_alive', 'fatal', 'with_moving')}
    G = tot['guard']

    def share(a, b):
        return a / b if b else None
    rates = {n: {'hit_rate': share(sum(st[g]['hits'][n] for g in st), G),
                 'new_vs_v1_rate': share(sum(st[g]['new_vs_v1'][n] for g in st), G),
                 'increment_vs_comb': share(sum(st[g]['inc'][n] for g in st), G) if n in MEMBER_OF else None,
                 'per_stage': {g: {'hit_rate': share(st[g]['hits'][n], st[g]['guard']),
                                   'new_vs_v1_rate': share(st[g]['new_vs_v1'][n], st[g]['guard']),
                                   'increment_vs_comb': share(st[g]['inc'][n], st[g]['guard'])
                                   if n in MEMBER_OF else None} for g in st}}
             for n in NAMES}
    cov_g = s0.coverage_block(gated, dec['offsets'])
    complete = not skipped and len(gated) == dec['n_gated']
    increments = {n: rates[n]['increment_vs_comb'] for n in MEMBER_OF}
    sel, verdict = select(increments, {n: cov_g[n]['k5'] for n in MEMBER_OF})
    if not complete:
        sel, verdict = None, 'INCOMPLETE (skipped episodes; no selection)'
    m129 = json.loads(M129_SEL.read_text()) if M129_SEL.exists() else {}
    m129_cov = {n: (m129.get('coverage') or {}).get('gated_r1_moving_laser', {}).get(n, {}).get('k5')
                for n in ('comb',) + tuple(MEMBER_OF)}
    res = {'task': TASK_ID, 'guard': tot, 'per_stage': {g: {k: v for k, v in x.items()} for g, x in st.items()},
           'skipped_episodes': skipped, 'rates': rates, 'increments': increments,
           'selected': sel, 'selected_member': MEMBER_OF.get(sel), 'verdict': verdict,
           'gate_increment': increments.get(sel) if sel else None,
           'gate_coverage': cov_g[sel]['k5'] if sel else None, 'increment_max': INC_MAX, 'coverage_min': COVERAGE_MIN,
           'n_gated': len(gated), 'n_gated_declared': dec['n_gated'], 'n_deaths': len(deaths),
           's5e_fatal_vs_m128_k_mismatch': fatal_vs_m128,
           'm129_coverage_k5': m129_cov,
           'm129_coverage_reproduced': all(m129_cov[n] == cov_g[n]['k5'] for n in m129_cov),
           'coverage': {'gated_r1_moving_laser': cov_g,
                        'report_all': s0.coverage_block(deaths, dec['offsets']),
                        'report_by_class': {c: s0.coverage_block([d for d in deaths if d['class'] == c], (OFFSET,))
                                            for c in sorted({d['class'] for d in deaths})},
                        'report_by_laser_sub': {t: s0.coverage_block([d for d in deaths if d['laser_sub'] == t],
                                                                     (OFFSET,))
                                                for t in sorted({d['laser_sub'] for d in deaths if d['laser_sub']})}},
           'decisions': steps}
    return res, deaths


def cmd_compute(a):
    res, deaths = compute()
    (OUT / 'selection.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    (OUT / 'deaths.json').write_text(json.dumps({'deaths': deaths}, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('verdict', 'selected', 'gate_increment', 'gate_coverage', 'n_gated',
                                          'decisions', 'm129_coverage_reproduced')}, default=str))
    print(json.dumps({n: [res['rates'][n]['increment_vs_comb'], res['rates'][n]['new_vs_v1_rate'],
                          res['coverage']['gated_r1_moving_laser'][n]['k5']] for n in NAMES}, default=str))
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
    s.add_argument('--out-dir', default=str(OUT / 'child'))
    for name in ('run', 'smoke'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--nproc', type=int, default=2)
    sub.add_parser('compute')
    a = ap.parse_args(argv)
    return {'declare': cmd_declare, 'child': cmd_child, 'run': cmd_run, 'smoke': cmd_smoke,
            'compute': cmd_compute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
