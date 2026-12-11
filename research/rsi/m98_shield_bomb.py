#!/usr/bin/env python3
"""M98 (lane A): shield-triggered Bomb ("skills for nowhere to hide") on Stage 1 Hard -- a fixed rule, no training.

Brief claude/taisei-rsi-worker-brief-20261210-g.md task M98 (unchanged in brief 2026-12-11, rank 1; supervisor
Cycle 63). H98: when the TTI shield finds no escape and a hit is imminent, firing a Bomb converts a large share of
COMBO's Stage 1 Hard deaths into survival, raising Hard clears -- the first verified skill capability.

THIN WRAPPER over the pinned, byte-identical research/rsi/m93_shield_sweep.py (sha256 M93_SHA; its own pins
tti_shield / m81 / m56 and pins.json tti_shield_ext / m85 are checked in every child) and the pinned
m97_s3_clear_confirm.py (M97_SHA; its read-only native observer and its genuine-clear checks are reused unchanged).
The Bomb rule lives in research/rsi/tti_shield_bomb.py (new; pinned here by sha256 at the preregistration).
Episode child = M93's (torch_ppo.evaluate deterministic argmax, wall mask on, skills forced NONE by the harness, TSKILL3
v1, M56 difficulty observer fail-closed) with, underneath, M97's observer and tti_shield_bomb.make_bomb_env; the guard
is M93's ExtGuard(h = 30, fallback = True) wrapped by tti_shield_bomb.BombGuard (arm 'bomb': rule on; arm 's30f':
rule off = CONTROL, S30F unchanged).

Policy: M75 index-107 per lineage 48500 / 48600 / 48700 (sha-gated against M75's SHA256SUMS).
Seeds (lane A, scanned before the preregistration): Stage 1 Hard 135000-135031, each played by all 3 lineages and both
arms (192 paired episodes), 20k cap; pipeline / plumbing seed 135090 (Hard, not counted). value20 = 20,000 if cleared
else alive frames (QA-15).
Genuine clear (M97's observer and checks, readings fixed here): m97.genuine_clear(ep, obs) passes every check except
  'difficulty_easy' (replaced by: difficulty values == [3] at reset and every step) and, for the BOMB arm only,
  'no_bombs' (Bombs are the intervention) -> report cleared, native final status WON, stage_clear != 0, game_over 0,
  frames < 20,000, practice 0, continues 0, stock config.
Single checkpoint = final (brief verbatim):
  SUPPORTED iff BOMB genuine Hard clears >= CONTROL genuine clears + 10 (of 96) AND BOMB 20k mean >= 1.10 x CONTROL's
    AND every BOMB reported clear is genuine AND the lowest-seed BOMB clear (ties: lowest lineage) replays
    digest-equal (fresh process, open-loop: executed movement actions + Bomb steps; final digest, frames, deaths, won
    equal).
  FALSIFIED iff (BOMB genuine clears - CONTROL genuine clears) <= +2 OR BOMB 20k mean < 1.03 x CONTROL's.
  Else INDETERMINATE. (CONTROL must use 0 Bombs: integrity, fail closed.)
Step 0 (0 decisions, before the preregistration): from M94's committed S30F Hard logs (48 episodes), the share of life
  losses (trace pre alive 1 -> post alive 0 at decision i) with a shield fallback decision among decisions
  i-29 .. i (the 30 decisions up to and including the fatal one). Gate >= 25 %; else H98 FALSIFIED (mechanism absent).
Budget: <= 3.0M expected (~2.5M), hard stop 3.5M = checks 0.1M + run 3 jobs x 1,125,000 (64 x 20,015 = 1,280,960
  worst, so the per-job stop can cut the last pairs; Stage 1 Hard episodes end by ~13,500 frames) + replay 0.025M.

Modes: step0, episode (child), replay (child), checks, m98-run (runner entry: one lineage per job, both arms per seed),
collect, recompute, seed-scan.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
import tti_shield_bomb as tsb  # noqa: E402  (pure at import)

TASK_ID = 'M98'
PREREG_MARK = 'M98 preregistration'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm98_shield_bomb_20261211'
RESULTS = HERE / 'fanout' / 'results'
M93_SHA = '3e2b8383c7fe181eac410b2d10fa4d1bda43e3bbf2dfe2a1b6415e9430e24d56'
M97_SHA_FILE = 'm97_s3_clear_confirm.py'
PIN_FILE_NAME = 'pins.json'          # tti_shield_bomb.py + m97 sha, written into OUT_DIR at the preregistration
PARENTS = [48500, 48600, 48700]
CANDS = [f'm75_arm_of_{p}' for p in PARENTS]
ARMS = ('s30f', 'bomb')
CONTROL, BOMB = 's30f', 'bomb'
EASY, NORMAL, HARD, LUNATIC = 1, 2, 3, 4
STAGE, DIFF, GROUP = 1, HARD, 's1h'
SEEDS = list(range(135000, 135032))
DEV_SEEDS = list(range(42152, 42168))
CHECK_SEED = 135090
SCAN_BLOCKS = [(135000, 135099), (135500, 135599)]      # M98 block + M99's (reserved now, used only after its prereg)
LANE_A = (130000, 139999)
SEALED = set(range(43000, 43100))
# identity: a committed M94 S30F Hard episode (Intel runner, lineage 48500) re-simulated through this binding (CONTROL)
IDENTITY_REF = HERE / 'fanout' / 'results' / 'm94-run-20261210' / 'run-48500' / 'final' / 's1h' / 'm75_arm_of_48500' \
    / 's30f' / '134000'
IDENTITY = ('m75_arm_of_48500', 1, HARD, 134000)
CAP, EP_SLACK = 20_000, 15
EP_WORST = CAP + EP_SLACK
CHECKS_LIMIT, JOB_HARD_STOP, REPLAY_LIMIT = 100_000, 1_125_000, 25_000
BUDGET, TOTAL_HARD_STOP = 3_000_000, 3_500_000
CLEAR_MARGIN, RATIO_SUPPORT = 10, Fraction(110, 100)
FALSIFY_GAIN, RATIO_FALSIFY = 2, Fraction(103, 100)
STEP0_GATE, STEP0_WINDOW = Fraction(25, 100), 30
WASTE_WINDOW = 60
RUN_JOB = 'm98-run-20261211'
CP = 'final'
STEP0_SRC = HERE / 'fanout' / 'results' / 'm94-run-20261210'
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read_gz(p):
    with gzip.open(p, 'rt') as f:
        t = f.read()
    try:
        return json.loads(t)
    except ValueError:
        return [json.loads(l) for l in t.splitlines() if l.strip()]


def lineage_of(cand):
    return int(str(cand).rsplit('_', 1)[1])


def pins():
    return {'m93_shield_sweep.py': sha256(HERE / 'm93_shield_sweep.py'), M97_SHA_FILE: sha256(HERE / M97_SHA_FILE),
            'tti_shield_bomb.py': sha256(HERE / 'tti_shield_bomb.py')}


def check_pins():
    cur = pins()
    if cur['m93_shield_sweep.py'] != M93_SHA:
        raise SystemExit('m93_shield_sweep.py differs from the pinned M93 driver (sha256)')
    pf = OUT_DIR / PIN_FILE_NAME
    if pf.exists():
        bad = [f for f, h in json.loads(pf.read_text()).items() if cur.get(f) != h]
        if bad:
            raise SystemExit(f'pinned file changed: {bad}')


# ------------------------------------------------------------------ pure rules (tested)
def life_loss_indices(trace):
    """M93 trace rows [move, before_guard, applied, pre_alive, post_alive, pre_deaths] -> decision indices i with
    pre alive 1 and post alive 0 (a life loss on that step)."""
    return [i for i, r in enumerate(trace) if int(r[3]) == 1 and int(r[4]) == 0]


def fallback_before(shield_rows, i, window=STEP0_WINDOW, t_max=None):
    """Any fallback row among decisions i-window+1 .. i (t_new <= t_max if given)."""
    for j in range(max(0, i - window + 1), i + 1):
        r = shield_rows[j]
        if int(r[5]) and (t_max is None or (r[4] is not None and int(r[4]) <= t_max)):
            return True
    return False


def step0_stats(episodes):
    """episodes: [(trace, shield_rows, report_deaths)] -> counts + share (Fraction)."""
    n = fb = fb10 = rep = 0
    for trace, rows, d in episodes:
        if len(trace) != len(rows):
            raise ValueError('trace / shield rows length mismatch')
        rep += int(d)
        for i in life_loss_indices(trace):
            n += 1
            fb += int(fallback_before(rows, i))
            fb10 += int(fallback_before(rows, i, t_max=tsb.T_BOMB))
    return {'life_losses': n, 'report_deaths': rep, 'with_fallback_in_window': fb,
            'with_fallback_t_le_10_in_window': fb10, 'share': Fraction(fb, n) if n else None,
            'share_t_le_10': Fraction(fb10, n) if n else None, 'gate': STEP0_GATE,
            'pass': bool(n) and Fraction(fb, n) >= STEP0_GATE and n == rep}


def genuine(ep, obs, arm, diff=None):
    """M97's genuine_clear with the readings in the module doc. -> (bool, failed checks)."""
    import m97_s3_clear_confirm as m97
    diff = DIFF if diff is None else diff
    _, fails = m97.genuine_clear(ep, obs)
    allowed = {'difficulty_easy'} | ({'no_bombs'} if arm == BOMB else set())
    rest = sorted(set(fails) - allowed)
    if ep.get('difficulty_values') != [diff]:
        rest.append('difficulty_values')
    if not ep['report'].get('cleared'):
        rest.append('report_cleared')
    rest = sorted(set(rest))
    return not rest, rest


def lowest_clear(items):
    """items: [(cand, seed, genuine_cleared)] -> (seed, lineage) of the lowest seed (ties: lowest lineage) or None."""
    c = sorted((int(s), lineage_of(cand)) for cand, s, ok in items if ok)
    return list(c[0]) if c else None


def verdict(n_pairs, gen_bomb, gen_ctrl, mean_bomb, mean_ctrl, reported_bomb, replay_ok, ctrl_bombs):
    if ctrl_bombs:
        raise RuntimeError('CONTROL used a Bomb (integrity, fail closed)')
    ratio = mean_bomb / mean_ctrl if mean_ctrl else None
    cond = {'clears': gen_bomb >= gen_ctrl + CLEAR_MARGIN, 'mean_ratio': ratio is not None and ratio >= RATIO_SUPPORT,
            'all_bomb_clears_genuine': gen_bomb == reported_bomb, 'replay_digest_equal': bool(replay_ok),
            'episodes': n_pairs == len(SEEDS) * len(CANDS)}
    if all(cond.values()):
        v = 'SUPPORTED'
    elif gen_bomb - gen_ctrl <= FALSIFY_GAIN or (ratio is not None and ratio < RATIO_FALSIFY):
        v = 'FALSIFIED'
    else:
        v = 'INDETERMINATE'
    return {'verdict': v, 'conditions': cond, 'genuine_clears': {BOMB: gen_bomb, CONTROL: gen_ctrl},
            'clear_gain': gen_bomb - gen_ctrl, 'mean_value20': {BOMB: mean_bomb, CONTROL: mean_ctrl},
            'mean_ratio': ratio, 'reported_bomb_clears': reported_bomb,
            'thresholds': {'clear_margin': CLEAR_MARGIN, 'ratio_support': RATIO_SUPPORT,
                           'falsify_gain_max': FALSIFY_GAIN, 'ratio_falsify': RATIO_FALSIFY}}


def wasted_bombs(bomb_steps, loss_steps, window=WASTE_WINDOW):
    """Confirmed Bomb steps followed by a life loss within `window` frames (1 frame per step)."""
    return sum(1 for b in bomb_steps if any(b <= d <= b + window for d in loss_steps))


# ------------------------------------------------------------------ ledger gate
def _events():
    return [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()] if LEDGER.exists() else []


def prereg_id():
    for e in _events():
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK):
            return e['event_id']
    return None


# ------------------------------------------------------------------ binding into M93's child
def seed_allowed(a):
    seed = int(a.seed)
    if seed in SEALED or a.arm not in ARMS or a.cand not in CANDS or a.dev:
        return False
    if a.identity:
        return (a.cand, int(a.stage), int(a.difficulty), seed) == IDENTITY and a.arm == CONTROL
    if (int(a.stage), int(a.difficulty)) != (STAGE, DIFF):
        return False
    if seed in SEEDS:
        return prereg_id() is not None
    return bool(a.check) and seed == CHECK_SEED


def bind():
    import m93_shield_sweep as m93
    check_pins()
    m93.TASK_ID, m93.PREREG_MARK, m93.OUT_DIR = TASK_ID, PREREG_MARK, OUT_DIR
    m93.CANDS = list(CANDS)
    m93.ARMS = tuple(ARMS)
    m93.ARM_CFG = dict(m93.ARM_CFG, bomb=(tsb.H, tsb.FALLBACK))
    m93.seed_allowed = seed_allowed
    m93.ME = list(ME)
    m93.check_pin()
    return m93


def _pop_opt(argv, flag):
    if flag in argv:
        i = argv.index(flag)
        v = argv[i + 1]
        del argv[i:i + 2]
        return v
    return None


def cmd_episode(argv):
    """M93's episode child; underneath: M97's read-only observer, then the Bomb env; guard = BombGuard(ExtGuard)."""
    import m54_stage3_curriculum as m54
    import m97_s3_clear_confirm as m97
    from native_rl import torch_ppo
    argv = list(argv)
    force = _pop_opt(argv, '--force-step')
    m93 = bind()
    arm = argv[argv.index('--arm') + 1]
    if force is not None and '--check' not in argv:
        sys.exit('--force-step is for the plumbing check only')
    prefix = argv[argv.index('--out-prefix') + 1]
    pathlib.Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    m54._install()
    state = tsb.BombState(enabled=(arm == BOMB))
    torch_ppo.TaiseiEnv = m97.make_obs_class(torch_ppo.TaiseiEnv, f'{prefix}.m97obs.json')
    torch_ppo.TaiseiEnv = tsb.make_bomb_env(torch_ppo.TaiseiEnv, state, f'{prefix}.bomb.json',
                                            force_step=None if force is None else int(force))
    orig = m93.ExtGuard

    def guard_factory(cap, h, fb):
        if (int(h), bool(fb)) != (tsb.H, tsb.FALLBACK):
            raise RuntimeError('M98 arms use S30F only')
        return tsb.BombGuard(orig(cap, h, fb), state)
    m93.ExtGuard = guard_factory
    return m93.main(argv)


def cmd_replay(a):
    """Open-loop replay (fresh process): executed movement actions (trace col 0) + the episode's Bomb steps."""
    import m97_s3_clear_confirm as m97
    from native_rl.env import EnvConfig, REWARD_PRESETS, TaiseiEnv
    pre = pathlib.Path(a.episode_prefix)
    ep = json.loads(pathlib.Path(f'{pre}.json').read_text())
    trace = read_gz(f'{pre}.trace.jsonl.gz')
    bomb = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
    if len(trace) > REPLAY_LIMIT:
        sys.exit('replay longer than its limit')
    out = pathlib.Path(a.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    cls = m97.make_obs_class(TaiseiEnv, f'{out}.m97obs.json')
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=int(ep['stage']),
                    difficulty=int(ep['difficulty']), practice=False, max_frames=int(ep['cap']),
                    **REWARD_PRESETS['v2.1'])
    t0 = time.time()
    r = tsb.replay(cls, cfg, ep['seed'], [row[0] for row in trace], bomb['bomb_steps'])
    rep = ep['report']
    res = dict(r, episode=str(pre), seed=ep['seed'], cand=ep['cand'], arm=ep['arm'], trace_rows=len(trace),
               bomb_steps=bomb['bomb_steps'], committed_digest=str(rep.get('digest')),
               committed_frames=int(rep['frames']), committed_deaths=int(rep['deaths']),
               committed_won=bool(rep.get('won')), committed_bombs_used=int(rep.get('bombs_used', 0)),
               wall_s=round(time.time() - t0, 1), trace_sha256=sha256(f'{pre}.trace.jsonl.gz'),
               bomb_json_sha256=sha256(f'{pre}.bomb.json'), episode_json_sha256=sha256(f'{pre}.json'))
    res['digest_equal'] = res['final_digest'] == res['committed_digest']
    res['pass'] = bool(res['digest_equal'] and res['frames'] == res['committed_frames']
                       and res['steps'] == len(trace) and res['deaths'] == res['committed_deaths']
                       and res['won'] == res['committed_won'] and res['bombs_used'] == res['committed_bombs_used'])
    pathlib.Path(f'{out}.json').write_text(json.dumps(res, sort_keys=True) + '\n')
    print(json.dumps(res))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ runner
def run_specs(p, seeds=None, dev=False):
    s = []
    for x in (SEEDS if seeds is None else seeds):
        s += [(GROUP, f'm75_arm_of_{p}', STAGE, DIFF, x, arm, dev) for arm in (BOMB, CONTROL)]
    return s


def cmd_runner(a):
    m93 = bind()
    if prereg_id() is None:
        sys.exit(f'{TASK_ID} needs its preregistration in the ledger')
    p = int(a.parent)
    if p not in PARENTS:
        sys.exit('unknown lineage')
    if int(a.hard_stop) > JOB_HARD_STOP:
        sys.exit('per-job hard stop above the line')
    out = pathlib.Path(a.out_dir) / CP
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / f'budget_{p}.json', int(a.hard_stop))
    errs = m93.run_episodes(a, out, bud, run_specs(p))
    (pathlib.Path(a.out_dir) / f'{CP}_summary.json').write_text(json.dumps(
        {'parent': p, 'errors': errs, 'cpu': m93.m85_cpu()}) + '\n')
    return 1 if errs else 0


# ------------------------------------------------------------------ collection / compute
def load_episodes(out_dir, cp=None, seeds=None, arms=None):
    cp = CP if cp is None else cp
    run = pathlib.Path(out_dir) / cp
    eps = []
    for c in CANDS:
        for s in (SEEDS if seeds is None else seeds):
            for arm in (ARMS if arms is None else arms):
                pre = run / GROUP / c / arm / str(s)
                if not pathlib.Path(f'{pre}.json').exists():
                    return None
                e = json.loads(pathlib.Path(f'{pre}.json').read_text())
                if e['task'] != TASK_ID or e['cand'] != c or e['seed'] != s or e['arm'] != arm \
                        or e['stage'] != STAGE or e['difficulty'] != DIFF or e['guard_rows']['inconsistent'] \
                        or e['difficulty_values'] != [DIFF]:
                    raise RuntimeError(f'integrity failure in {pre}')
                obs = json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text())
                bomb = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
                if bomb['forced_step'] is not None or bomb['steps'] != e['decisions'] \
                        or (arm == CONTROL and (bomb['bomb_steps'] or bomb['requests'])):
                    raise RuntimeError(f'bomb-record integrity failure in {pre}')
                eps.append({'prefix': pre, 'ep': e, 'obs': obs, 'bomb': bomb, 'arm': arm, 'cand': c, 'seed': s})
    return eps


def _mean(xs):
    xs = list(xs)
    return Fraction(sum(xs), len(xs)) if xs else None


def arm_report(eps, arm, out_dir):
    import m93_shield_sweep as m93
    lst = [x for x in eps if x['arm'] == arm]
    gen = {(x['cand'], x['seed']): genuine(x['ep'], x['obs'], arm, x['ep']['difficulty']) for x in lst
           if x['ep']['report'].get('cleared')}
    clears = [x for x in lst if gen.get((x['cand'], x['seed']), (False,))[0]]
    deaths_fb = deaths_all = 0
    stock0 = 0
    wasted = confirmed = 0
    for x in lst:
        pre = x['prefix']
        trace, rows = read_gz(f'{pre}.trace.jsonl.gz'), read_gz(f'{pre}.shield.jsonl.gz')
        losses = life_loss_indices(trace)
        deaths_all += len(losses)
        deaths_fb += sum(1 for i in losses if fallback_before(rows, i))
        stock0 += sum(1 for d in x['bomb']['life_losses'] if d['stock_before'] == 0)
        conf = [b['step'] for b in x['bomb']['bombs'] if b['bombs_used_delta'] > 0]
        confirmed += len(conf)
        wasted += wasted_bombs(conf, [d['step'] for d in x['bomb']['life_losses']])
    native_bombs = sum(int(x['ep']['report'].get('bombs_used', 0)) for x in lst)
    rep = m93._report({GROUP: [x['ep'] for x in lst]})
    rep.update({
        'episodes': len(lst), 'reported_clears': sum(1 for x in lst if x['ep']['report'].get('cleared')),
        'genuine_clears': len(clears),
        'per_lineage_genuine_clears': {str(lineage_of(c)): sum(1 for x in clears if x['cand'] == c) for c in CANDS},
        'per_lineage_deaths': {str(lineage_of(c)): sum(int(x['ep']['report']['deaths']) for x in lst
                                                       if x['cand'] == c) for c in CANDS},
        'per_lineage_mean_value20': {str(lineage_of(c)): _mean(x['ep']['value20'] for x in lst if x['cand'] == c)
                                     for c in CANDS},
        'mean_value20': _mean(x['ep']['value20'] for x in lst),
        'deaths': sum(int(x['ep']['report']['deaths']) for x in lst),
        'native_bombs_used': native_bombs, 'bombs_per_episode': Fraction(native_bombs, len(lst)) if lst else None,
        'bombs_per_clear': Fraction(sum(int(x['ep']['report'].get('bombs_used', 0)) for x in clears), len(clears))
        if clears else None,
        'bomb_requests': sum(len(x['bomb']['requests']) for x in lst), 'bombs_confirmed': confirmed,
        'wasted_bombs_death_within_60': wasted,
        'fallback_decisions': sum(int(x['ep'].get('fallbacks', 0)) for x in lst),
        'life_losses': deaths_all, 'life_losses_with_fallback_in_prev_30': deaths_fb,
        'life_losses_at_stock_0': stock0,
        'share_life_losses_at_stock_0': Fraction(stock0, deaths_all) if deaths_all else None,
        'bomb_active_alive_frames': sum(x['bomb']['bomb_active_alive_frames'] for x in lst),
        'genuine_check_failures': {f'{c}/{s}': f for (c, s), (ok, f) in gen.items() if not ok}})
    return rep, gen


def compute(out_dir=OUT_DIR):
    eps = load_episodes(out_dir)
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    rb, gb = arm_report(eps, BOMB, out_dir)
    rc, gc = arm_report(eps, CONTROL, out_dir)
    low = lowest_clear([(c, s, ok) for (c, s), (ok, _) in gb.items()])
    rp = pathlib.Path(out_dir) / 'replay' / 'replay.json'
    replay = json.loads(rp.read_text()) if rp.exists() else None
    replay_ok = bool(replay and replay.get('pass') and low is not None and replay.get('arm') == BOMB
                     and [int(replay.get('seed')), lineage_of(replay.get('cand'))] == low)
    v = verdict(len(eps) // 2, rb['genuine_clears'], rc['genuine_clears'], rb['mean_value20'], rc['mean_value20'],
                rb['reported_clears'], replay_ok, rc['native_bombs_used'] + rc['bomb_requests'])
    by = {(x['cand'], x['seed'], x['arm']): x['ep']['value20'] for x in eps}
    hi = sum(1 for c in CANDS for s in SEEDS if by[(c, s, BOMB)] > by[(c, s, CONTROL)])
    lo = sum(1 for c in CANDS for s in SEEDS if by[(c, s, BOMB)] < by[(c, s, CONTROL)])
    paired = {'bomb_higher': hi, 'bomb_lower': lo, 'tie': len(CANDS) * len(SEEDS) - hi - lo,
              'clear_only_bomb': sum(1 for k in gb if gb[k][0] and not gc.get(k, (False,))[0]),
              'clear_only_control': sum(1 for k in gc if gc[k][0] and not gb.get(k, (False,))[0])}
    return {'verdict': v['verdict'], 'rule': v, 'lowest_bomb_clear': low, 'replay': replay,
            'report': {BOMB: rb, CONTROL: rc, 'paired': paired,
                       'reference': {'m94_s30f_hard_clears_of_48': 21, 'm94_s30_hard_clears_of_48': 16}}}


def cmd_collect(a):
    """Copy the committed runner outputs (manifests checked) into the evidence dir, replay the lowest-seed BOMB clear
    locally (fresh process), compute final.json."""
    import m93_shield_sweep as m93
    bind()
    res_root = pathlib.Path(a.results_dir) / a.job_id
    out = pathlib.Path(a.out_dir) / CP
    charged, runners = {}, {}
    for d in sorted(res_root.iterdir()):
        for line in (d / 'SHA256SUMS').read_text().splitlines():
            hsh, _, rel = line.partition('  ')
            if sha256(d / rel) != hsh:
                sys.exit(f'manifest mismatch {d}/{rel}')
        src = d / CP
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
    (out / 'budget.json').write_text(json.dumps({'charged': charged, 'runners': runners}, indent=1,
                                                sort_keys=True) + '\n')
    eps = load_episodes(a.out_dir)
    if eps is None:
        sys.exit('incomplete run outputs')
    gb = {(x['cand'], x['seed']): genuine(x['ep'], x['obs'], BOMB, x['ep']['difficulty']) for x in eps
          if x['arm'] == BOMB and x['ep']['report'].get('cleared')}
    low = lowest_clear([(c, s, ok) for (c, s), (ok, _) in gb.items()])
    rd = pathlib.Path(a.out_dir) / 'replay'
    if low is not None and not (rd / 'replay.json').exists():
        pre = out / GROUP / f'm75_arm_of_{low[1]}' / BOMB / str(low[0])
        rd.mkdir(parents=True, exist_ok=True)
        rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path,
                               '--episode-prefix', str(pre), '--out-prefix', str(rd / 'replay')], str(rd / 'replay.log'))
        if rc != 0:
            sys.exit(f'replay child rc {rc}')
        (rd / 'replay.log').unlink(missing_ok=True)
    rdec = json.loads((rd / 'replay.json').read_text())['steps'] if (rd / 'replay.json').exists() else 0
    res = compute(a.out_dir)
    res.update(runners=runners, decisions={'run': sum(charged.values()), 'replay': rdec})
    (pathlib.Path(a.out_dir) / f'{CP}.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'decisions', 'lowest_bomb_clear')}, default=str))
    print(json.dumps(res.get('rule'), default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0 / checks
def cmd_step0(a):
    eps, files = [], []
    for js in sorted(STEP0_SRC.glob('run-*/final/s1h/*/s30f/*.json')):
        if js.name.endswith('.m56meta.json'):
            continue
        pre = str(js)[:-5]
        e = json.loads(js.read_text())
        if e['arm'] != 's30f' or e['difficulty'] != HARD or e['stage'] != 1:
            raise RuntimeError(f'unexpected episode {js}')
        eps.append((read_gz(f'{pre}.trace.jsonl.gz'), read_gz(f'{pre}.shield.jsonl.gz'), e['report']['deaths']))
        files.append([str(js.relative_to(HERE)), sha256(js), sha256(f'{pre}.trace.jsonl.gz'),
                      sha256(f'{pre}.shield.jsonl.gz')])
    r = step0_stats(eps)
    r.update(episodes=len(eps), source=str(STEP0_SRC.relative_to(HERE)), files=files, decisions=0,
             window=f'decisions i-{STEP0_WINDOW - 1} .. i (i = the step with pre alive 1 -> post alive 0)')
    out = pathlib.Path(a.out_dir) / 'step0'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'step0.json').write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: v for k, v in r.items() if k != 'files'}, default=str))
    return 0 if r['pass'] else 1


def seed_scan():
    """M97 scan rule on M98's blocks: evidence + fan-out result seed-keyed integers (own dirs skipped), ledger seed
    keys and raw 6-digit ledger text (own events skipped), used ranges."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m98_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m98-')
    evs = [e for e in _events() if not str(e.get('intervention', '')).startswith(('M98', 'M99'))]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    used = [(130000, 134999), (42152, 42167), (43000, 43099), (120000, 129999)]
    res = {}
    for lo, hi in SCAN_BLOCKS:
        txt = [(e['event_id'], int(x)) for e in evs for x in re.findall(r'(?<![\d.])\d{6}(?![\d.])', json.dumps(e))
               if lo <= int(x) <= hi]
        hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
        lh = [[i, v] for i, v in led if lo <= v <= hi]
        uo = [u for u in used if u[0] <= hi and lo <= u[1]]
        res[f'{lo}-{hi}'] = {'n_block_value_hits': len(hits), 'block_value_hits': hits[:5], 'ledger_seed_key_hits': lh,
                             'ledger_text_hits': txt[:10], 'used_overlaps': uo,
                             'in_lane_a': LANE_A[0] <= lo and hi <= LANE_A[1],
                             'free': not hits and not lh and not txt and not uo and LANE_A[0] <= lo and hi <= LANE_A[1]}
    return {'blocks': res, 'files_scanned': files + rf, 'seed_integers_scanned': len(vals) + len(rv),
            'free': all(v['free'] for v in res.values())}


def cmd_checks(a):
    """Before the preregistration (local, fail closed): pins, seed scan, model gates; identity = M94's committed S30F
    Hard episode (48500 / 134000, Intel runner) re-simulated through this binding as CONTROL (BombGuard + Bomb env +
    M97 observer underneath; rule off) -> report / trace / shield rows identical; plumbing on 135090 (Hard, 48500):
    one BOMB-arm episode (rule on) and, only if the rule issued no confirmed Bomb there, one forced-Bomb episode
    (--force-step, check only) -> the Bomb is counted in bombs_used, the stock decrements, native bomb-active /
    invulnerable frames are visible, and the episode replays digest-equal (fresh process)."""
    m93 = bind()
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': pins(), 'seed_scan': seed_scan(),
           'source_sha256': {f: sha256(ROOT / 'my_test' / 'native_rl' / f) for f in ('taisei_ffi.py', 'env.py',
                                                                                    'torch_ppo.py')},
           'models': {c: {'sha256': sha256(m93.model_path(c)), 'committed': m93.committed_model_sha(c)} for c in CANDS}}
    res['models_ok'] = all(v['sha256'] == v['committed'] for v in res['models'].values())
    bud = m93.Budget(out / 'budget.json', CHECKS_LIMIT)
    lib = ['--library', a.library, '--resource-path', a.resource_path]

    def run(key, cmd, prefix, worst=EP_WORST):
        if pathlib.Path(f'{prefix}.json').exists():
            return
        if not bud.reserve(key, worst):
            raise RuntimeError(f'checks hard stop at {key}')
        pathlib.Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        rc, wall = m93._run(cmd, f'{prefix}.log')
        j = pathlib.Path(f'{prefix}.json')
        d = json.loads(j.read_text()) if rc == 0 and j.exists() else {}
        bud.settle(key, d.get('decisions') or d.get('steps') or worst, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
    cand, st, diff, seed = IDENTITY
    ip, bp, fp = out / 'identity' / str(seed), out / 'plumbing' / 'bomb' / str(CHECK_SEED), \
        out / 'plumbing' / 'forced' / str(CHECK_SEED)
    errs = m93.pool_run([lambda: run('identity', m93.episode_cmd(a, cand, st, diff, seed, CONTROL, ip, identity=True),
                                     ip),
                         lambda: run('plumbing_bomb', m93.episode_cmd(a, CANDS[0], STAGE, DIFF, CHECK_SEED, BOMB, bp,
                                                                      check=True), bp)], a.nproc)
    plumb_src = bp
    if not errs:
        b = json.loads(pathlib.Path(f'{bp}.bomb.json').read_text())
        if not any(x['bombs_used_delta'] > 0 for x in b['bombs']):
            cmd = m93.episode_cmd(a, CANDS[0], STAGE, DIFF, CHECK_SEED, BOMB, fp, check=True) + ['--force-step', '600']
            errs += m93.pool_run([lambda: run('plumbing_forced', cmd, fp)], 1)
            plumb_src = fp
    if not errs:
        errs += m93.pool_run([lambda: run('replay', ME + ['replay', *lib, '--episode-prefix', str(plumb_src),
                                                          '--out-prefix', str(out / 'replay_plumbing')],
                                          out / 'replay_plumbing', REPLAY_LIMIT)], 1)
    ident = {'error': 'missing'}
    if pathlib.Path(f'{ip}.json').exists():
        mine, theirs = json.loads(pathlib.Path(f'{ip}.json').read_text()), \
            json.loads(pathlib.Path(f'{IDENTITY_REF}.json').read_text())
        ident = {'reference': str(IDENTITY_REF.relative_to(HERE)), 'report_identical': mine['report'] == theirs['report'],
                 'trace_identical': read_gz(f'{ip}.trace.jsonl.gz') == read_gz(f'{IDENTITY_REF}.trace.jsonl.gz'),
                 'shield_identical': read_gz(f'{ip}.shield.jsonl.gz') == read_gz(f'{IDENTITY_REF}.shield.jsonl.gz'),
                 'decisions': mine['decisions'], 'digest': mine['report'].get('digest'),
                 'bomb_record': json.loads(pathlib.Path(f'{ip}.bomb.json').read_text())}
        ident['pass'] = all(ident[k] for k in ('report_identical', 'trace_identical', 'shield_identical')) \
            and not ident['bomb_record']['bomb_steps']
    plumb = {}
    for k, p in (('bomb_rule', bp), ('forced', fp)):
        if pathlib.Path(f'{p}.json').exists():
            e = json.loads(pathlib.Path(f'{p}.json').read_text())
            b = json.loads(pathlib.Path(f'{p}.bomb.json').read_text())
            o = json.loads(pathlib.Path(f'{p}.m97obs.json').read_text())
            conf = [x for x in b['bombs'] if x['bombs_used_delta'] > 0]
            plumb[k] = {'decisions': e['decisions'], 'cleared': e['report'].get('cleared'),
                        'deaths': e['report']['deaths'], 'frames': e['report']['frames'],
                        'difficulty_values': e['difficulty_values'], 'guard_rows': e['guard_rows'],
                        'fallbacks': e['fallbacks'], 'requests': b['requests'], 'bombs': b['bombs'][:10],
                        'report_bombs_used': e['report'].get('bombs_used'),
                        'report_bomb_attempts': e['report'].get('bomb_attempts'),
                        'report_bomb_uses_confirmed': e['report'].get('bomb_uses_confirmed'),
                        'observer_final_bombs_used': o['final']['bombs_used'],
                        'bomb_active_alive_frames': b['bomb_active_alive_frames'],
                        'invulnerable_alive_frames': b['invulnerable_alive_frames'],
                        'observer_invulnerable_unexplained_alive_frames': o['invulnerable_unexplained_alive_frames'],
                        'genuine_if_cleared': genuine(e, o, BOMB) if e['report'].get('cleared') else None}
                        # noqa: E127
            plumb[k]['ok'] = bool(conf and int(e['report'].get('bombs_used', 0)) == len(conf)
                                  and o['final']['bombs_used'] == len(conf)
                                  and all(x['bombs_after'] < x['bombs_before'] for x in conf)
                                  and b['bomb_active_alive_frames'] > 0 and b['invulnerable_alive_frames'] > 0
                                  and e['difficulty_values'] == [DIFF] and e['guard_rows']['inconsistent'] == 0)
    rp = out / 'replay_plumbing.json'
    replay = json.loads(rp.read_text()) if rp.exists() else None
    res.update(identity=ident, plumbing=plumb, plumbing_source=str(pathlib.Path(plumb_src).relative_to(out)),
               replay=replay, errors=errs, cpu=m93.m85_cpu(),
               decisions=sum(json.loads((out / 'budget.json').read_text())['charged'].values()))
    src_key = 'bomb_rule' if plumb_src == bp else 'forced'
    res['plumbing_pass'] = bool(plumb.get(src_key, {}).get('ok') and replay and replay.get('pass'))
    res['pass'] = bool(res['models_ok'] and res['seed_scan']['free'] and ident.get('pass') and not errs
                       and res['plumbing_pass'])
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'models_ok', 'plumbing_pass', 'plumbing_source', 'decisions')},
                     indent=1, default=str))
    print(json.dumps({'identity': {k: v for k, v in ident.items() if k != 'bomb_record'},
                      'seed_scan_free': res['seed_scan']['free'], 'plumbing': plumb, 'replay': replay},
                     indent=1, default=str))
    return 0 if res['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    s = sub.add_parser('m98-run')
    for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s.add_argument('--label-procs', type=int, default=1)
    s.add_argument('--hard-stop', type=int, default=JOB_HARD_STOP)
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
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return cmd_replay(a)
    if a.mode == 'm98-run':
        return cmd_runner(a)
    if a.mode == 'checks':
        return cmd_checks(a)
    if a.mode == 'step0':
        return cmd_step0(a)
    if a.mode == 'collect':
        return cmd_collect(a)
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str))
        return 0 if r['free'] else 1
    if a.mode == 'recompute':
        p = pathlib.Path(a.out_dir) / f'{CP}.json'
        new = json.loads(json.dumps(compute(a.out_dir), sort_keys=True, default=str))
        old = json.loads(p.read_text()) if p.exists() else {}
        print(json.dumps({'final_reproduced': new.get('rule') == old.get('rule') and
                          new.get('verdict') == old.get('verdict')}))
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
