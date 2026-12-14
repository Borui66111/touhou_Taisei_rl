#!/usr/bin/env python3
"""M108 (lane B): Bomb-rule coverage v2 on Stage 5 / Stage 6 Easy (30k cap) with a Stage 3 Easy guard (20k cap).

STATUS: prepared before the step-0 selection, NEVER RUN. M108 stopped at step 0 (no trigger met the preregistered
rate bound -> FALSIFIED at step 0; evidence/m108_bomb2_20261211/README.md), so EXTRA_FAMILY / EXTRA_T stay unset and
rule v2 fails closed. Kept for a possible re-brief; it is not allowlisted for runners and has no preregistration.

Brief claude/taisei-rsi-worker-brief-20261211-d.md task M108 (rank 3, lane B; supervisor Cycle 67).
H108: a Bomb trigger that also fires on imminent unavoidable hits the S30F fallback misses -- plus an alive gate --
turns the near-capabilities on Stage 5 / Stage 6 Easy (30k cap) into clears, without hurting the stages the M98 rule
already clears.

THIN WRAPPER, no new episode code:
  * Episodes = the pinned M105 driver (m105_s56_cap30.py acf74bbc...) -> pinned M104 driver (3dac7351...) -> pinned
    M98 episode child (f40ef906...; M93 child 3e2b8383..., M97 observer dfb0df97..., tti_shield_bomb c3c14a5b...),
    with M104's read-only stage observer. Only module constants are rebound (task, prereg mark, out dir, child path,
    stages / seeds / groups, scan block, jobs) and, per child process, the cap binding: Stages 5 / 6 use M105's
    three cap-only rebinds (cap 30,000, 30k clear-as-cap value, genuine before_cap < 30,000); the Stage 3 guard uses
    M104's original binding (20k cap, pinned m98.genuine).
  * Arms (both COMBO = M75 index-107 per lineage + S30F): BOMB = the pinned M98 rule, unchanged; BOMB2 = rule v2 of
    tti_shield_bomb2.py (alive gate + M98 rule OR the ONE extra trigger chosen in step 0), bound by replacing
    tti_shield_bomb.BombGuard with tti_shield_bomb2.BombGuard2 in the BOMB2 child process only. Both run the pinned
    child as arm 'bomb' (Bombs allowed, M98 execution and native confirmation record); the arm is the output folder
    (bomb2 / bomb) and BOMB2 episodes are recognised by their 4-field Bomb requests (source m98 / extra / both).
Seeds (lane B; block 126400-126799 scanned before the preregistration): val S5 126400-126407, S6 126500-126507,
  S3 Easy guard 126600-126607 (x 3 lineages); plumbing 126790 (Stage 6, BOMB2, step 0, not counted); dev 42152-42167
  (BOMB2 only, CP2 of a stage whose CP1 passed unambiguously). Identity checks re-simulate committed spent episodes.
CP1 (runners m108-cp1-20261211, one job per lineage): S5 + S6 (BOMB2 24 + BOMB 24 each, 30k), S3 Easy guard (BOMB2 24
  + BOMB 24, 20k). Per stage (5, 6): guard ok iff BOMB2 S3 genuine clears >= BOMB S3 genuine clears - 2; PASS iff
  BOMB2 >= 1/24 genuine AND guard ok; unambiguous iff >= 2/24 AND guard ok (-> CP2 for that stage); exactly 1/24 with
  guard ok = borderline (stop, wake the supervisor).
CP2 per unambiguous stage (runners m108-cp2-20261211): dev 42152-42167, BOMB2 48, 30k. SUPPORTED per stage iff dev >=
  3/48 genuine AND the lowest-seed dev clear (ties: lowest lineage) replays digest-equal. FALSIFIED per stage iff CP1
  BOMB2 genuine clears <= BOMB genuine clears AND BOMB2 30k mean < 1.05 x BOMB 30k mean. Else INDETERMINATE.
  Results M108-S5, M108-S6.
Mechanism (report): share of life losses with a confirmed Bomb in the prior 30 decisions (BOMB2 vs BOMB); Bombs per
  episode; wasted Bombs (post hoc: the played action had no predicted hit within the 60-frame window at the Bomb
  decision); dead-state Bomb steps (BOMB2 must be 0); request sources; non-clears by max boss phase (M97 observer).
Budget: <= 4.0M, hard stop 5.0M = step 0 (selection re-simulation <= 500,000 + plumbing / identity <= 120,000)
  + CP1 3 x 900,000 + CP2 3 x 490,000 per stage, launched only if used + its worst <= 5,000,000.
Modes: episode / replay (children), checks, m108-cp1 / m108-cp2 (runner entries), collect, compute, replay-dev,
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
import m105_s56_cap30 as m105  # noqa: E402  (pinned below)
import tti_shield_bomb as tsb  # noqa: E402  (pinned below)
import tti_shield_bomb2 as tsb2  # noqa: E402

m104, m98, m97 = m105.m104, m105.m98, m105.m97
M105_SHA = 'acf74bbcd680c5b75893d0452ff74aa121655d7f65c1f47bae1934532e374333'
TSB_SHA = 'c3c14a5b65377eda32ec18bdd0e3cb61cb44deb88661d5091b0548898b93ac1e'
TASK_ID, PREREG_MARK = 'M108', 'M108 preregistration'
OUT_DIR = HERE / 'evidence' / 'm108_bomb2_20261211'
RESULTS = HERE / 'fanout' / 'results'
EASY = 1
BOMB, BOMB2 = 'bomb', 'bomb2'
STAGES = {5: {'group': 's5e', 'val': list(range(126400, 126408)), 'check': 126790},
          6: {'group': 's6e', 'val': list(range(126500, 126508)), 'check': 126790},
          3: {'group': 's3e', 'val': list(range(126600, 126608)), 'check': 126790}}
MAIN_STAGES, GUARD_STAGE, CHECK_STAGE = (5, 6), 3, 6
CAPS = {5: 30_000, 6: 30_000, 3: 20_000}
DEV_SEEDS = list(range(42152, 42168))
SCAN_BLOCK = (126400, 126799)
USED = [(120000, 126399), (42152, 42167), (43000, 43099), (104000, 109999), (130000, 139999)]
SEALED = set(range(43000, 43100))
CHECKS_LIMIT, CP1_JOB_STOP, CP2_JOB_STOP = 120_000, 900_000, 490_000
STEP0_SELECTION_LIMIT, BUDGET, TOTAL_HARD_STOP = 500_000, 4_000_000, 5_000_000
CP1_MIN, CP1_UNAMB, CP2_MIN, GUARD_SLACK = 1, 2, 3, 2
FALSIFY_RATIO = Fraction(105, 100)
JOBS = {'cp1': 'm108-cp1-20261211', 'cp2': 'm108-cp2-20261211'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
WINDOW = 30


def check_pins():
    if m98.sha256(HERE / 'm105_s56_cap30.py') != M105_SHA:
        raise SystemExit('m105_s56_cap30.py differs from the pinned M105 driver (sha256)')
    if m98.sha256(HERE / 'tti_shield_bomb.py') != TSB_SHA:
        raise SystemExit('tti_shield_bomb.py differs from its pin (sha256)')
    m105.check_pins()


# ------------------------------------------------------------------ ledger gates
def _events():
    return m98._events()


def prereg_id():
    for e in _events():
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK):
            return e['event_id']
    return None


def cp1_unambiguous_pass(stage):
    for e in _events():
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and m.get('task') == TASK_ID and m.get('checkpoint') == f'CP1-S{stage}' \
                and e.get('status') == 'succeeded' and m.get('cp1_pass') is True and m.get('cp1_unambiguous') is True:
            return True
    return False


# ------------------------------------------------------------------ pure rules (tested)
def guard_ok(bomb2_s3, bomb_s3):
    return int(bomb2_s3) >= int(bomb_s3) - GUARD_SLACK


def cp1_rule(bomb2_genuine, bomb2_reported, bomb_genuine, bomb2_mean, bomb_mean, g_ok):
    return {'cp1_pass': bomb2_genuine >= CP1_MIN and bomb2_genuine == bomb2_reported and g_ok,
            'cp1_unambiguous': bomb2_genuine >= CP1_UNAMB and bomb2_genuine == bomb2_reported and g_ok,
            'guard_ok': g_ok, 'bomb2_genuine': bomb2_genuine, 'bomb2_reported': bomb2_reported,
            'bomb_genuine': bomb_genuine, 'bomb2_mean': bomb2_mean, 'bomb_mean': bomb_mean,
            'mean_ratio': (bomb2_mean / bomb_mean) if bomb_mean else None,
            'falsified': bomb2_genuine <= bomb_genuine and bomb_mean is not None
            and bomb2_mean < FALSIFY_RATIO * bomb_mean}


def final_rule(cp1, dev_genuine=None, replay_ok=False):
    if dev_genuine is not None and dev_genuine >= CP2_MIN and replay_ok:
        return 'SUPPORTED'
    if cp1['falsified']:
        return 'FALSIFIED'
    return 'INDETERMINATE'


def child_allowed(stage, seed, arm, dev=False, check=False, identity=False, prereg=None, opened=()):
    """Seed / arm gate of this driver's episode child (pure)."""
    stage, seed = int(stage), int(seed)
    if seed in SEALED or arm not in (BOMB, BOMB2) or stage not in STAGES:
        return False
    if identity:
        return False                                  # identity checks re-simulate committed episodes (replay mode)
    if check:
        return stage == CHECK_STAGE and seed == STAGES[stage]['check'] and arm == BOMB2 and not dev
    if prereg is None:
        return False
    if dev:
        return seed in DEV_SEEDS and arm == BOMB2 and stage in MAIN_STAGES and stage in opened
    return seed in STAGES[stage]['val']


# ------------------------------------------------------------------ binding
def bind(stage, cp='cp1'):
    """Rebind M105 / M104 constants to M108 and select the cap binding for this stage (this process only)."""
    check_pins()
    m105.bind_m104()
    m105.TASK_ID, m105.PREREG_MARK, m105.OUT_DIR, m105.ME = TASK_ID, PREREG_MARK, OUT_DIR, list(ME)
    m105.STAGES, m105.SCAN_BLOCK, m105.JOBS = STAGES, SCAN_BLOCK, JOBS
    m104.TASK_ID, m104.PREREG_MARK, m104.OUT_DIR, m104.ME = TASK_ID, PREREG_MARK, OUT_DIR, list(ME)
    m104.STAGES, m104.SCAN_BLOCK, m104.JOBS, m104.RESULTS = STAGES, SCAN_BLOCK, JOBS, RESULTS
    m104.seed_scan = seed_scan
    if int(stage) in MAIN_STAGES:
        m104.apply = m105.apply                     # M105's cap-only rebinds (30k)
    else:
        m104.apply = m105._ORIG['apply']            # M104's own binding (20k cap, pinned m98.genuine)
        m98.genuine = m105._ORIG['m98_genuine']
    return m104.apply(int(stage), cp)


def install_rule(arm):
    if arm == BOMB2:
        if tsb2.EXTRA_FAMILY is None:
            raise SystemExit('rule v2 extra trigger not set')
        tsb.BombGuard = tsb2.BombGuard2              # this child process only; tti_shield_bomb.py is not edited


def _ns(argv):
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'cand', 'model', 'arm', 'out-prefix'):
        ap.add_argument(f'--{k}', required=True)
    for k in ('stage', 'difficulty', 'seed'):
        ap.add_argument(f'--{k}', type=int, required=True)
    for k in ('dev', 'identity', 'check'):
        ap.add_argument(f'--{k}', action='store_true')
    ap.add_argument('--force-step')
    return ap.parse_args(argv)


def cmd_episode(argv):
    a = _ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M108: no forced Bombs')
    opened = [s for s in MAIN_STAGES if cp1_unambiguous_pass(s)]
    if not child_allowed(a.stage, a.seed, a.arm, a.dev, a.check, a.identity, prereg_id(), opened) \
            or int(a.difficulty) != EASY or a.cand not in m98.CANDS:
        sys.exit('M108 episode: seed / arm gate')
    bind(a.stage, 'cp2' if a.dev else 'cp1')
    install_rule(a.arm)
    argv = list(argv)
    argv[argv.index('--arm') + 1] = BOMB             # the pinned child runs arm 'bomb' (Bombs allowed)
    return m104.cmd_episode(argv)


def cmd_replay(a):
    ep = json.loads(pathlib.Path(f'{a.episode_prefix}.json').read_text())
    bind(int(ep['stage']), 'cp1')
    return m104.cmd_replay(a)


# ------------------------------------------------------------------ orchestration
def specs(cp, p, stages=MAIN_STAGES):
    c = f'm75_arm_of_{p}'
    if cp == 'cp1':
        s = []
        for st in MAIN_STAGES:
            for x in STAGES[st]['val']:
                s += [(STAGES[st]['group'], c, st, EASY, x, arm, False) for arm in (BOMB2, BOMB)]
        for x in STAGES[GUARD_STAGE]['val']:
            s += [(STAGES[GUARD_STAGE]['group'], c, GUARD_STAGE, EASY, x, arm, False) for arm in (BOMB2, BOMB)]
        return s
    return [(STAGES[st]['group'], c, st, EASY, x, BOMB2, True) for st in stages for x in DEV_SEEDS]


def cmd_runner(a, cp):
    bind(5, cp)
    import m93_shield_sweep as m93
    m98.bind()
    m93.CAP = max(CAPS.values())                   # budget reservations at the 30k worst case
    m93.ME = list(ME)
    if prereg_id() is None:
        sys.exit('M108 needs its preregistration in the ledger')
    stages = MAIN_STAGES if cp == 'cp1' else tuple(s for s in MAIN_STAGES if cp1_unambiguous_pass(s))
    if not stages:
        sys.exit('CP2 needs an unambiguous CP1 pass event for a stage')
    p = int(a.parent)
    if p not in m98.PARENTS:
        sys.exit('unknown lineage')
    stop = CP1_JOB_STOP if cp == 'cp1' else len(stages) * CP2_JOB_STOP
    out = pathlib.Path(a.out_dir) / cp
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / f'budget_{p}.json', stop)
    errs = m93.run_episodes(a, out, bud, specs(cp, p, stages))
    (pathlib.Path(a.out_dir) / f'{cp}_summary.json').write_text(json.dumps(
        {'parent': p, 'stages': list(stages), 'errors': errs, 'cpu': m93.m85_cpu()}) + '\n')
    return 1 if errs else 0


def cmd_collect(a):
    """Copy committed runner outputs (manifests checked) into OUT_DIR/<cp>."""
    cp = a.cp
    out = OUT_DIR / cp
    charged, runners = {}, {}
    for d in sorted((RESULTS / JOBS[cp]).iterdir()):
        for line in (d / 'SHA256SUMS').read_text().splitlines():
            hsh, _, rel = line.partition('  ')
            if m98.sha256(d / rel) != hsh:
                sys.exit(f'manifest mismatch {d}/{rel}')
        src = d / cp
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
    (out / 'budget.json').write_text(json.dumps({'charged': charged, 'runners': runners}, indent=1, sort_keys=True)
                                     + '\n')
    return 0


# ------------------------------------------------------------------ load / compute
def load(cp, stage, arm, seeds):
    run = OUT_DIR / cp / STAGES[stage]['group']
    eps = []
    for c in m98.CANDS:
        for s in seeds:
            pre = run / c / arm / str(s)
            if not pathlib.Path(f'{pre}.json').exists():
                return None
            e = json.loads(pathlib.Path(f'{pre}.json').read_text())
            obs = json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text())
            bomb = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
            sp = pathlib.Path(f'{pre}.stage.json')
            srec = json.loads(sp.read_text()) if sp.exists() else None
            if e['task'] != TASK_ID or e['cand'] != c or e['seed'] != s or e['arm'] != BOMB or int(e['stage']) != stage \
                    or e['difficulty_values'] != [EASY] or e['guard_rows']['inconsistent'] or int(e['cap']) != CAPS[stage]:
                raise RuntimeError(f'integrity failure in {pre}')
            if bomb['forced_step'] is not None or bomb['steps'] != e['decisions']:
                raise RuntimeError(f'bomb-record integrity failure in {pre}')
            want = 4 if arm == BOMB2 else 3
            if any(len(r) != want for r in bomb['requests']):
                raise RuntimeError(f'rule record does not match arm {arm} in {pre}')
            eps.append({'prefix': pre, 'ep': e, 'obs': obs, 'bomb': bomb, 'stage_rec': srec, 'arm': arm, 'cand': c,
                        'seed': s})
    return eps


def genuine(x, stage):
    if stage in MAIN_STAGES:
        ok, fails = m105.genuine30(x['ep'], x['obs'], BOMB, EASY)
    else:
        ok, fails = m105._ORIG['m98_genuine'](x['ep'], x['obs'], BOMB, EASY)
    if not m104.stage_ok(x['stage_rec'], x['obs'], stage):
        fails = sorted(set(fails) | {'stage_values'})
    return not fails, fails


def mechanism(eps):
    ll = cov = bsteps = conf = dead = wasted = 0
    src = {}
    for x in eps:
        b = x['bomb']
        rows = m98.read_gz(f"{x['prefix']}.shield.jsonl.gz")
        cb = [y['step'] for y in b['bombs'] if y['bombs_used_delta'] > 0]
        for d in b['life_losses']:
            ll += 1
            cov += any(d['step'] - WINDOW <= s < d['step'] for s in cb)
        for y in b['bombs']:
            bsteps += 1
            conf += y['bombs_used_delta'] > 0
            dead += not bool(y['alive'][0])
            if y['bombs_used_delta'] > 0 and tsb2.played_t(rows[y['step']]) is None:
                wasted += 1
        for r in b['requests']:
            k = r[3] if len(r) == 4 else 'm98'
            src[k] = src.get(k, 0) + 1
    n = len(eps)
    return {'life_losses': ll, 'life_losses_with_confirmed_bomb_prior_30': cov,
            'share': round(cov / ll, 4) if ll else None, 'bomb_steps': bsteps, 'confirmed_bombs': conf,
            'confirmed_bombs_per_episode': round(conf / n, 3) if n else None, 'dead_state_bomb_steps': dead,
            'wasted_bombs_no_predicted_hit_60': wasted, 'request_sources': src}


def boss_phase_deaths(eps):
    """Non-cleared episodes by the M97 observer's max boss phase index reached (None = boss never active)."""
    out = {}
    for x in eps:
        if not x['ep']['report'].get('cleared'):
            k = str(x['obs'].get('boss_max_phase_index'))
            out[k] = out.get(k, 0) + 1
    return out


def arm_stats(eps, stage):
    g = {(x['cand'], x['seed']): genuine(x, stage) for x in eps if x['ep']['report'].get('cleared')}
    return {'episodes': len(eps), 'reported_clears': len(g), 'genuine_clears': sum(1 for ok, _ in g.values() if ok),
            'per_lineage_genuine': {str(m98.lineage_of(c)): sum(1 for (cc, _), (ok, _) in g.items() if cc == c and ok)
                                    for c in m98.CANDS},
            'mean_value': Fraction(sum(int(x['ep']['value20']) for x in eps), len(eps)),
            'clear_frames': sorted(int(x['ep']['report']['frames']) for x in eps if x['ep']['report'].get('cleared')),
            'deaths': sum(int(x['ep']['report']['deaths']) for x in eps),
            'genuine_check_failures': {f'{c}/{s}': f for (c, s), (ok, f) in g.items() if not ok},
            'mechanism': mechanism(eps), 'boss_phase_deaths': boss_phase_deaths(eps)}, g


def compute_cp1():
    res = {}
    stats = {}
    for st in list(MAIN_STAGES) + [GUARD_STAGE]:
        e2, e1 = load('cp1', st, BOMB2, STAGES[st]['val']), load('cp1', st, BOMB, STAGES[st]['val'])
        if e2 is None or e1 is None:
            return {'verdict': 'INCOMPLETE', 'missing_stage': st}
        stats[st] = {BOMB2: arm_stats(e2, st)[0], BOMB: arm_stats(e1, st)[0]}
    g = stats[GUARD_STAGE]
    g_ok = guard_ok(g[BOMB2]['genuine_clears'], g[BOMB]['genuine_clears'])
    res['guard'] = {'stage': GUARD_STAGE, 'bomb2_genuine': g[BOMB2]['genuine_clears'],
                    'bomb_genuine': g[BOMB]['genuine_clears'], 'guard_ok': g_ok, 'bomb2': g[BOMB2], 'bomb': g[BOMB]}
    for st in MAIN_STAGES:
        s2, s1 = stats[st][BOMB2], stats[st][BOMB]
        res[str(st)] = {'rule': cp1_rule(s2['genuine_clears'], s2['reported_clears'], s1['genuine_clears'],
                                         s2['mean_value'], s1['mean_value'], g_ok), 'bomb2': s2, 'bomb': s1}
    res['cp2_stages'] = [st for st in MAIN_STAGES if res[str(st)]['rule']['cp1_unambiguous']]
    res['borderline_stages'] = [st for st in MAIN_STAGES if res[str(st)]['rule']['cp1_pass']
                                and not res[str(st)]['rule']['cp1_unambiguous']]
    res['decisions'] = _charged('cp1')
    return res


def compute_final():
    c1 = compute_cp1()
    out = {'cp1': c1, 'stages': {}}
    if 'guard' not in c1:
        return out
    for st in MAIN_STAGES:
        rule = c1[str(st)]['rule']
        dev, low, rp, ok = None, None, None, False
        if st in c1['cp2_stages'] and cp1_unambiguous_pass(st):
            e = load('cp2', st, BOMB2, DEV_SEEDS)
            if e is not None:
                dev, g = arm_stats(e, st)
                low = m98.lowest_clear([(c, s, okk) for (c, s), (okk, _) in g.items()])
                p = OUT_DIR / 'replay' / f'dev_s{st}.json'
                rp = json.loads(p.read_text()) if p.exists() else None
                ok = bool(rp and rp.get('pass') and low and [int(rp['seed']), m98.lineage_of(rp['cand'])] == low)
        out['stages'][str(st)] = {'verdict': final_rule(rule, dev['genuine_clears'] if dev else None, ok),
                                  'cp2': dev, 'lowest_dev_clear': low, 'replay': rp, 'replay_ok': ok}
    out['decisions'] = {'cp1': _charged('cp1'), 'cp2': _charged('cp2')}
    return out


def _charged(cp):
    b = OUT_DIR / cp / 'budget.json'
    return sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None


def cmd_replay_dev(a):
    import subprocess
    out = OUT_DIR / 'replay'
    out.mkdir(parents=True, exist_ok=True)
    for st in MAIN_STAGES:
        if not cp1_unambiguous_pass(st):
            continue
        e = load('cp2', st, BOMB2, DEV_SEEDS)
        if e is None:
            sys.exit(f'CP2 stage {st} incomplete')
        _, g = arm_stats(e, st)
        low = m98.lowest_clear([(c, s, ok) for (c, s), (ok, _) in g.items()])
        if low is None:
            continue
        pre = OUT_DIR / 'cp2' / STAGES[st]['group'] / f'm75_arm_of_{low[1]}' / BOMB2 / str(low[0])
        subprocess.run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path,
                             '--episode-prefix', str(pre), '--out-prefix', str(out / f'dev_s{st}')], check=True)
    return 0


# ------------------------------------------------------------------ seed scan (M104 / M105 rule on M108's block)
def seed_scan(block=SCAN_BLOCK):
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m108_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m108-')
    evs = [e for e in _events() if not str(e.get('intervention', '')).startswith(TASK_ID)]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    lo, hi = block
    txt = [(e['event_id'], int(x)) for e in evs for x in re.findall(r'(?<![\d.])\d{6}(?![\d.])', json.dumps(e))
           if lo <= int(x) <= hi]
    hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
    lh = [[i, v] for i, v in led if lo <= v <= hi]
    uo = [u for u in USED if u[0] <= hi and lo <= u[1]]
    return {'block': [lo, hi], 'n_block_value_hits': len(hits), 'block_value_hits': hits[:10],
            'ledger_seed_key_hits': lh, 'ledger_text_hits': txt[:10], 'used_overlaps': uo,
            'files_scanned': files + rf, 'seed_integers_scanned': len(vals) + len(rv),
            'free': not hits and not lh and not txt and not uo}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name in ('m108-cp1', 'm108-cp2'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
    s = sub.add_parser('collect')
    s.add_argument('--cp', choices=('cp1', 'cp2'), required=True)
    s = sub.add_parser('compute')
    s.add_argument('--cp1-only', action='store_true')
    s = sub.add_parser('replay-dev')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    sub.add_parser('seed-scan')
    sub.add_parser('recompute')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return cmd_replay(a)
    if a.mode in ('m108-cp1', 'm108-cp2'):
        return cmd_runner(a, a.mode[-3:])
    if a.mode == 'collect':
        return cmd_collect(a)
    if a.mode == 'replay-dev':
        bind(5)
        return cmd_replay_dev(a)
    if a.mode == 'seed-scan':
        bind(5)
        r = seed_scan()
        (OUT_DIR / 'step0').mkdir(parents=True, exist_ok=True)
        (OUT_DIR / 'step0' / 'seed_scan.json').write_text(json.dumps(r, indent=1, sort_keys=True) + '\n')
        print(json.dumps(r, default=str)[:600])
        return 0 if r['free'] else 1
    if a.mode == 'compute':
        bind(5)
        r = compute_cp1() if a.cp1_only else compute_final()
        name = 'cp1.json' if a.cp1_only else 'final.json'
        (OUT_DIR / name).write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
        print(json.dumps(r, default=str)[:3000])
        return 0
    if a.mode == 'recompute':
        bind(5)
        res = {}
        for name, fn in (('cp1.json', compute_cp1), ('final.json', compute_final)):
            p = OUT_DIR / name
            if p.exists():
                res[name] = json.loads(json.dumps(fn(), sort_keys=True, default=str)) == json.loads(p.read_text())
        print(json.dumps(res))
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
