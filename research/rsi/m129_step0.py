#!/usr/bin/env python3
"""M129 step 0 (lane B): offline member selection + gate for the laser-motion fork (tti_fork_lasermo: the combined
fork plus FD-extrapolated collision-active lasers) on SPENT VAL logs (no training, no counted episode, no dev seed, no
sealed seed). Brief claude/taisei-rsi-worker-brief-20261214-b.md lane B section 2 (supervisor dispatch Cycle 91).
Adapted from lane A's m127_step0.py (unchanged; same pipeline, fidelity checks and metric definitions).

This file, tti_fork_lasermo.py and the declaration (`declare` -> evidence/m129_laser_motion_20261214/step0/
declaration.json) are committed BEFORE any step-0 metric is computed (as M118 / M119 / M120 / M121 / M127).

H129: extrapolating collision-active lasers' exported points forward (finite differences over the observed history) as
  extra hazards in the comb fork's per-action TTI lets the shield see the moving lasers that kill on S5.
MEMBERS (brief): FD1 / FD2 on laser points x capsule margin {0, +1 px} = lm_fd1_m0, lm_fd1_m1, lm_fd2_m0, lm_fd2_m1
  (tti_fork_lasermo.first_hit = tti_fork_comb.combine(comb, moving-laser hazards)); reported beside them: v1 (the S30F
  shield's own fork) and comb (tti_fork_comb, the M121 ARM's fork).
SAMPLES (declared here, before any metric):
  GUARD: = M121's step-0 guard set (m121_step0.guard_sample(): spent val BOMB logs M100 final s3e 125000-125003 + M98
    final s1h 135000-135003 x lineages 48500 / 48600 / 48700 -> 24 episodes; every alive decision, trace col 3 == 1;
    M121: 315,921 alive decisions).
  DEATHS (GATED): M128's R1 life losses: M128's committed per_life_loss.jsonl.gz (T-20261128-425), sample 'primary',
    class 'U' or 'E-sel', killer laser_sub 'laser_moving' -> 35 life losses in M121 CP1 ARM (comb) S5E episodes.
  DEATHS (REPORT ONLY): every other M128 primary life loss (32; all 24 episodes), coverage by class / killer.
METRICS (horizon 30 = the S30F shield horizon; 'predicts a hit within 30' = first-hit frame in 1..30 for the PLAYED
  movement action HELD = trace col 0 at that decision; fork histories (projectiles: tti_fork2.ProjectileHistory; lasers:
  tti_fork_lasermo.LaserHistory) = every observed decision snapshot up to and including that decision, pushed at every
  decision as the M119 / M121 drivers do):
  new-alarm rate(member) = share of alive GUARD decisions where the member predicts a hit within 30 and v1 does not
    (M119's / M120's / M121's / M127's definition; M121 comb 2.11 %); also reported: new alarms vs comb, hit rates,
    per stage.
  coverage(member) = share of the 35 gated deaths where the member at decision j0 = k - 5 (k = the fatal decision)
    predicts a hit within 30 (gated); reported also at every offset 1..10, within 59, per lineage / boss phase, the comb
    baseline and the share that only the member (not comb) predicts, and on the report deaths by class / killer.
SELECTION + GATE (brief, verbatim): select the highest-coverage member with new-alarm rate <= 3.0 % (combined with comb);
  ties -> the lower new-alarm rate, then the member order above. Gate: coverage >= 0.30 -> PASS (go on to the checks
  and the preregistration); else -- or if no member has a new-alarm rate <= 3.0 % -- M129 FALSIFIED at step 0 (final).
FIDELITY (fail closed per episode -> the episode is skipped and counted; no metric from it): open-loop re-simulation of
  the committed actions (trace col 0 + Bomb steps = m118.load_episode, M118's / M121's pipeline); before every step
  trace col 3 (pre-alive) == native player.alive; at every window decision and every 10th decision: fork 'v1' encodes
  EXACTLY to obs_tskill3.tskill3_block's TTI entries (the policy's own observation), AND the logged shield row is
  reproduced by the ARM's fork: GUARD episodes (v1-shield logs) by v1, DEATH episodes (M121 ARM = comb-shield logs) by
  comb (tti_fork_comb.first_hit, all 18 actions): t of trace col 1 == row col 3; overridden / fallback rows: t of row
  col 1 == row col 4 (M118's check).
BUDGET: <= 1,200,000 re-simulation decisions (M121's / M127's step-0 line); the exact cost is known before launch from
  the committed traces (DEATHS: last fatal decision of each episode - 1; GUARD: full trace), refused above.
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
OUT = HERE / 'evidence' / 'm129_laser_motion_20261214' / 'step0'
M128_DIR = HERE / 'evidence' / 'm128_s5_anatomy_20261214'
TASK_ID = 'M129'
PARENTS = (48500, 48600, 48700)
MEMBERS = (('fd1', 0.0), ('fd1', 1.0), ('fd2', 0.0), ('fd2', 1.0))
NAMES = ('v1', 'comb', 'lm_fd1_m0', 'lm_fd1_m1', 'lm_fd2_m0', 'lm_fd2_m1')
MEMBER_OF = dict(zip(NAMES[2:], MEMBERS))
H_SHIELD = 30
H_U = 59
OFFSET = 5
OFFSETS = tuple(range(1, 11))
RATE_MAX = 0.030
COVERAGE_MIN = 0.30
CHECK_EVERY = 10
BUDGET = 1_200_000


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ declared samples / pure rules (tested)
def guard_sample():
    import m121_step0
    return m121_step0.guard_sample()


def m128_losses():
    with gzip.open(M128_DIR / 'per_life_loss.jsonl.gz', 'rt') as f:
        return [json.loads(x) for x in f if x.strip()]


def is_gated(d):
    """M128's R1 life losses: class U or E-sel, killer laser_sub 'laser_moving'."""
    k = d['killer']
    return (d.get('sample') == 'primary' and d['class'] in ('U', 'E-sel') and k['kind'] == 'laser'
            and (k.get('laser_sub') or {}).get('sub') == 'laser_moving')


def death_sample(losses=None):
    """{episode: sorted fatal decisions k} over every M128 primary life loss (gated + report)."""
    out = {}
    for d in (losses if losses is not None else m128_losses()):
        if d.get('sample') == 'primary':
            out.setdefault(d['episode'], set()).add(int(d['k']))
    return {ep: sorted(v) for ep, v in sorted(out.items())}


def within(f, h=H_SHIELD):
    return 1 <= int(f) <= h


def select(rates, coverage):
    """rates / coverage: {member name: value}. -> (selected member or None, verdict). Highest coverage among the
    members with new-alarm rate <= 3.0 % (ties: lower rate, then member order); gate: its coverage >= 0.30."""
    ok = [n for n in NAMES[2:] if rates.get(n) is not None and rates[n] <= RATE_MAX]
    if not ok:
        return None, 'FALSIFIED at step 0'
    sel = min(ok, key=lambda n: (-(coverage.get(n) or 0.0), rates[n], NAMES.index(n)))
    c = coverage.get(sel)
    return sel, ('PASS' if c is not None and c >= COVERAGE_MIN else 'FALSIFIED at step 0')


def cost(ep, deaths=None):
    import m118_fork_fidelity as m118
    if deaths is not None:
        return max(deaths) - 1
    return len(m118.load_episode(ep)['trace'])


# ------------------------------------------------------------------ child: one episode
def frames_for(snap, hist, lhist, act, horizon=H_U):
    """{member: first-hit frame of the played action} for v1 / comb / the four laser-motion members (death windows:
    horizon 59; guard decisions: horizon 30 -- 'hit within 30' is the same first frame under either horizon, as M121).
    member = tti_fork_comb.combine(comb, tti_fork_lasermo.lasermo_first_hit(...)) = tti_fork_lasermo.first_hit."""
    import tti_fork2 as f2
    import tti_fork_comb as fc
    import tti_fork_lasermo as lm
    out = {'v1': int(f2.first_hit(snap, None, 'v1', horizon=horizon, actions=[act])[0][0])}
    c0, _ = fc.first_hit(snap, hist, horizon=horizon, actions=[act])
    out['comb'] = int(c0[0])
    info0 = None
    for n in NAMES[2:]:
        mode, margin = MEMBER_OF[n]
        f, info = lm.lasermo_first_hit(snap, lhist, mode, margin, horizon=horizon, actions=[act])
        out[n] = int(fc.combine(c0, f)[0])
        if info0 is None:
            info0 = info
    return out, info0


def row_ok(t, trow, row):
    return not (t[int(trow[1])] != row[3] or ((int(row[2]) or int(row[5])) and t[int(row[1])] != row[4]))


def cmd_child(a):
    import m118_fork_fidelity as m118
    import tti_fork2 as f2
    import tti_fork_comb as fc
    import tti_fork_lasermo as lm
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
    lhist = lm.LaserHistory()
    win_rec = {}
    guard = {n: 0 for n in NAMES}
    guard_new = {n: 0 for n in NAMES}
    new_vs_comb = {n: 0 for n in NAMES[2:]}
    guard_alive = 0
    lin = {'decisions': 0, 'n_lasers': 0, 'n_matched': 0, 'n_moving': 0}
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
            lhist.push(snap)
            if i % CHECK_EVERY == 0 or i in windows:
                first1, _ = f2.first_hit(snap, None, 'v1')
                blk = t3.tskill3_block(snap)
                checked += 1
                if t3.encode_tti(list(first1)) != blk[6:24]:
                    mism.append([i, 'v1_vs_obs'])
                    break
                if deaths is None:
                    t = tti_shield.predicted_first_hit([0.0] * tti_shield.TTI_OFFSET + list(blk[6:24]))
                else:
                    t = fc.decode(fc.first_hit(snap, hist)[0])
                if not row_ok(t, tr[i], rows[i]):
                    mism.append([i, 'tti_vs_row'])
                    break
            act = int(tr[i][0])
            if i in windows:
                rec, info = frames_for(snap, hist, lhist, act)
                rec['_n_lasers'] = info['n_lasers']
                rec['_n_moving'] = info['n_moving']
                for ko in windows[i]:
                    win_rec[f'{ko[0]}:{ko[1]}'] = rec
            elif deaths is None and int(tr[i][3]) == 1:
                guard_alive += 1
                rec, info = frames_for(snap, hist, lhist, act, horizon=H_SHIELD)
                hit = {n: within(rec[n]) for n in NAMES}
                for n in NAMES:
                    guard[n] += int(hit[n])
                    guard_new[n] += int(hit[n] and not hit['v1'])
                for n in NAMES[2:]:
                    new_vs_comb[n] += int(hit[n] and not hit['comb'])
                lin['decisions'] += 1
                for k_ in ('n_lasers', 'n_matched', 'n_moving'):
                    lin[k_] += info[k_]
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
                   new_vs_comb=new_vs_comb, lasers=lin)
    out.write_text(json.dumps(res, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('episode', 'steps', 'pass_', 'checked', 'wall_s')}))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ declaration / runner / compute
def cmd_declare(a):
    OUT.mkdir(parents=True, exist_ok=True)
    losses = m128_losses()
    ds, gs = death_sample(losses), guard_sample()
    gated = [[d['episode'], int(d['k'])] for d in losses if is_gated(d)]
    c_d = {ep: cost(ep, ks) for ep, ks in ds.items()}
    c_g = {ep: cost(ep) for ep in gs}
    dec = {'task': TASK_ID, 'script': 'research/rsi/m129_step0.py', 'script_sha256': sha256(__file__),
           'tti_fork_lasermo_sha256': sha256(HERE / 'tti_fork_lasermo.py'),
           'pins': {f: sha256(HERE / f) for f in ('tti_fork_comb.py', 'tti_fork2.py', 'tti_fork_tele.py',
                                                  'm121_step0.py', 'm118_fork_fidelity.py', 'tti_shield.py',
                                                  'tti_shield_ext.py', 'oracle_lookahead.py', 'tti_shield_bomb.py')},
           'm128_per_life_loss_sha256': sha256(M128_DIR / 'per_life_loss.jsonl.gz'),
           'obs_tskill3_sha256': sha256(ROOT / 'my_test' / 'native_rl' / 'obs_tskill3.py'),
           'members': list(NAMES), 'member_params': {n: list(v) for n, v in MEMBER_OF.items()}, 'h_shield': H_SHIELD, 'h_u': H_U, 'offset': OFFSET,
           'offsets': list(OFFSETS), 'rate_max': RATE_MAX, 'coverage_min': COVERAGE_MIN,
           'gate_rule': 'select the highest-coverage member (coverage at k - 5 of the 35 M128 R1 deaths, hit within 30 '
                        'for the played action) whose new-alarm rate (hit within 30 for the played action where v1 '
                        'has none, share of alive GUARD decisions; member = combined with comb) <= 3.0 %; ties -> lower '
                        'rate, then member order; gate: its coverage >= 0.30 -> PASS; else (or no eligible member) M129 '
                        'FALSIFIED at step 0 (final).',
           'gated_deaths': gated, 'n_gated': len(gated), 'death_sample': ds,
           'n_deaths': sum(len(v) for v in ds.values()), 'guard_sample': gs,
           'cost': {'deaths': sum(c_d.values()), 'guard': sum(c_g.values()),
                    'total': sum(c_d.values()) + sum(c_g.values())}, 'budget': BUDGET, 'doc': __doc__}
    if dec['cost']['total'] > BUDGET:
        sys.exit(f'step 0 cost {dec["cost"]} above the line')
    (OUT / 'declaration.json').write_text(json.dumps(dec, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: dec[k] for k in ('script_sha256', 'tti_fork_lasermo_sha256', 'n_gated', 'n_deaths',
                                          'cost')}))
    return 0


def cmd_run(a):
    dec = json.loads((OUT / 'declaration.json').read_text())
    if dec['script_sha256'] != sha256(__file__) or \
            dec['tti_fork_lasermo_sha256'] != sha256(HERE / 'tti_fork_lasermo.py'):
        sys.exit('script / tti_fork_lasermo changed after the declaration')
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


def _cov(ds, n, o, h=H_SHIELD):
    if not ds:
        return None
    return sum(1 for d in ds if d['f'].get(o) is not None and within(d['f'][o][n], h)) / len(ds)


def coverage_block(ds, offsets):
    out = {}
    for n in NAMES:
        out[n] = {'n': len(ds), 'k5': _cov(ds, n, OFFSET), 'k5_h59': _cov(ds, n, OFFSET, H_U),
                  'by_offset': {o: _cov(ds, n, o) for o in offsets},
                  'by_lineage': {p: _cov([d for d in ds if d['lineage'] == p], n, OFFSET) for p in PARENTS},
                  'by_boss_phase': {ph: _cov([d for d in ds if d['boss_phase'] == ph], n, OFFSET)
                                    for ph in sorted({d['boss_phase'] for d in ds})}}
    return out


def compute(out=OUT):
    dec = json.loads((out / 'declaration.json').read_text())
    losses = {(d['episode'], int(d['k'])): d for d in m128_losses() if d.get('sample') == 'primary'}
    deaths, skipped, steps = [], [], 0
    for ep, ks in dec['death_sample'].items():
        j = json.loads((out / 'child' / f"{ep.replace('/', '__')}.json").read_text())
        steps += j['steps']
        if not j['pass_']:
            skipped.append(ep)
            continue
        p = next(q for q in PARENTS if f'-{q}/' in ep)
        for k in ks:
            md = losses[(ep, k)]
            f = {int(o): j['windows'].get(f'{k}:{o}') for o in dec['offsets']}
            deaths.append({'episode': ep, 'k': k, 'lineage': p, 'class': md['class'], 'entity_type': md['entity_type'],
                           'boss_phase': md.get('boss_phase'), 'metric': (md.get('killer') or {}).get('metric'),
                           'laser_sub': ((md.get('killer') or {}).get('laser_sub') or {}).get('sub'),
                           'played_j0_m128': md.get('played_j0'), 'gated': is_gated(md), 'f': f})
    gated = [d for d in deaths if d['gated']]
    guard = {n: {'alive': 0, 'hits': 0, 'new': 0} for n in NAMES}
    gstage, gskipped, nvc = {}, [], {n: 0 for n in NAMES[2:]}
    lin = {'decisions': 0, 'n_lasers': 0, 'n_matched': 0, 'n_moving': 0}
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
        for n in NAMES[2:]:
            nvc[n] += j['new_vs_comb'][n]
        for k_ in lin:
            lin[k_] += j['lasers'][k_]
    alive = guard['v1']['alive']
    rates = {n: {'new_alarm_rate': guard[n]['new'] / alive if alive else None,
                 'hit_rate': guard[n]['hits'] / alive if alive else None,
                 'new_alarms': guard[n]['new'],
                 'new_vs_comb_rate': (nvc[n] / alive if alive else None) if n in nvc else None,
                 'per_stage': {g: (v[n]['new'] / v[n]['alive'] if v[n]['alive'] else None) for g, v in gstage.items()}}
             for n in NAMES}
    cov_g = coverage_block(gated, dec['offsets'])
    complete = not skipped and not gskipped and len(gated) == dec['n_gated']
    sel, verdict = select({n: rates[n]['new_alarm_rate'] for n in NAMES}, {n: cov_g[n]['k5'] for n in NAMES})
    if not complete:
        verdict = 'INCOMPLETE (skipped episodes; no selection)'
        sel = None
    u_check = [[d['episode'], d['k']] for d in gated if d['class'] == 'U'
               and (d['f'].get(OFFSET) is None or within(d['f'][OFFSET]['comb'], H_U))]
    only = {n: (sum(1 for d in gated if d['f'].get(OFFSET) is not None and within(d['f'][OFFSET][n])
                    and not within(d['f'][OFFSET]['comb'])) / len(gated) if gated else None) for n in NAMES[2:]}
    res = {'task': TASK_ID, 'guard_alive_decisions': alive, 'skipped_guard_episodes': gskipped,
           'skipped_death_episodes': skipped, 'rates': rates, 'guard_lasers': lin,
           'selected': sel, 'selected_member': MEMBER_OF.get(sel), 'verdict': verdict,
           'coverage_only_member_not_comb_k5': only,
           'gate_rate': rates[sel]['new_alarm_rate'] if sel else None,
           'gate_coverage': cov_g[sel]['k5'] if sel else None, 'rate_max': RATE_MAX, 'coverage_min': COVERAGE_MIN,
           'n_gated': len(gated), 'n_gated_declared': dec['n_gated'], 'n_deaths': len(deaths),
           'comb_sees_gated_u_at_j0_within_59': u_check, 'u_classification_reproduced': not u_check,
           'coverage': {'gated_r1_moving_laser': cov_g,
                        'report_all': coverage_block(deaths, dec['offsets']),
                        'report_by_class': {c: coverage_block([d for d in deaths if d['class'] == c], (OFFSET,))
                                            for c in sorted({d['class'] for d in deaths})},
                        'report_by_entity': {t: coverage_block([d for d in deaths if d['entity_type'] == t],
                                                               (OFFSET,))
                                             for t in sorted({d['entity_type'] for d in deaths})},
                        'report_by_laser_sub': {t: coverage_block([d for d in deaths if d['laser_sub'] == t],
                                                                  (OFFSET,))
                                                for t in sorted({d['laser_sub'] for d in deaths if d['laser_sub']})}},
           'decisions': steps}
    return res, deaths


def cmd_compute(a):
    res, deaths = compute()
    (OUT / 'selection.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    (OUT / 'deaths.json').write_text(json.dumps({'deaths': deaths}, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('verdict', 'selected', 'gate_rate', 'gate_coverage', 'n_gated', 'decisions',
                                          'u_classification_reproduced')}, default=str))
    print(json.dumps({n: [res['rates'][n]['new_alarm_rate'], res['coverage']['gated_r1_moving_laser'][n]['k5']]
                      for n in NAMES}, default=str))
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
