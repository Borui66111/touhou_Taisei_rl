#!/usr/bin/env python3
"""M93 (lane A): COMBO shield horizon / fallback sweep -- decision-time only, no training.

Brief claude/taisei-rsi-worker-brief-20261210-d.md task M93 (rank 2, lane A after SEALED-2 + VID-2; supervisor
Cycle 57). H93: the M81 shield at h = 30 is not the best decision-time setting for COMBO on Stage 3 Easy and Stage 1
Hard; a longer horizon and/or a least-bad fallback raises COMBO survival there without hurting Normal / Easy.

Policy (all arms): M75 index-107 per lineage 48500 / 48600 / 48700 (evidence/m75_scale_ppo_20261209/
m75_arm_of_<p>/cp3_model_phase107.pt, sha-gated against M75's SHA256SUMS), the M85 / M89 COMBO harness
(torch_ppo.evaluate deterministic argmax, wall mask on, skills NONE, TSKILL3 v1 via m54._install), every episode under
M56's difficulty observer (fails closed at reset and at every pre-step state).
Arms (only the shield differs):
  S30  = reference: m81_tti_shield.ShieldGuard(h = 30) unchanged (tti_shield.py 1ceaa6d4..., m81 ac5913c9... pinned)
         = the M85 / M89 COMBO agent;
  S45  = tti_shield_ext.shield_action_ext(h = 45, fallback = False);
  S59  = tti_shield_ext.shield_action_ext(h = 59, fallback = False) (59 = largest decodable; t = 60 encodes as 0);
  S30F = tti_shield_ext.shield_action_ext(h = 30, fallback = True): when t(a*) <= 30 and NO valid action is free of a
         predicted hit within 30, play the valid action with the latest predicted first hit (ties: higher logit, then
         lower index) instead of a*.
tti_shield_ext reuses tti_shield.predicted_first_hit; with fallback False and h in {8, 15, 30} it equals
tti_shield.shield_action (tested on M85's committed fixture rows, step 0).

Seeds (lane A, scanned before the preregistration; 133500 is M91's): Stage 3 Easy val 133000-133007 and Stage 1 Hard
val 133100-133107, each played by all 3 lineages (24 episodes per arm per stage); Stage 1 Normal guard 133200-133203
(12 per arm). All 20k cap. Episode 20k value = 20,000 if cleared else alive frames (clear-as-cap, QA-15); 10k
reports use m87.value10 (frames >= 10,000 -> 10,000, else alive frames).

CP1 (val, all 4 arms; hard stop 3.4M = 3 jobs x 1,133,333): select ONE arm among S45 / S59 / S30F by score = pooled
  S3 20k mean + pooled Hard 20k mean (24 episodes each); ties -> the earlier of S45, S59, S30F. PASS iff (all)
  selected score >= 1.04 x S30's AND its S3 mean >= 1.00 x S30's AND its Hard mean >= 1.00 x S30's AND its Normal
  clears >= S30's - 1 AND its override rate <= 15 % of alive decisions (all its CP1 episodes) AND Bombs 0 (all CP1
  episodes). Unambiguous (self-continue): every ratio condition with > 2 % relative margin (score >= 1.04 x 1.02,
  S3 / Hard >= 1.02 x S30, override <= 0.15 / 1.02), Normal clears >= S30's (>= 1 count over the threshold), Bombs 0.
CP2 (dev 42152-42167, selected arm only, 3 lineages; hard stop 3.0M = 3 x 1,000,000): S3 Easy 20k, Stage 1 Hard 20k,
  Stage 1 Normal 20k, Stage 1 Easy 20k. SUPPORTED iff S3 dev 20k mean >= 1.05 x 13,247.15 = 13,909.5075 (M85 COMBO
  dev) AND Hard dev 20k mean >= 13,053.6 (M89 COMBO dev) AND Normal >= 47/48 AND Easy >= 46/48 with <= 12 deaths AND
  Bombs 0. FALSIFIED: CP1 FAIL or S3 dev < 1.00 x 13,247.15. Else INDETERMINATE.
Report: S3 and Hard dev clears (vs 12/48 and 12/48), deaths by class (m7.classify_fatal; laser-proximate share),
override and action-change rates, stay share (freeze check), fallback activations (S30F).
Budget: M93 <= 5.5M expected (checks <= 0.1M, CP1 ~2.9M, CP2 ~2.4M), hard stop 6.5M (checks 0.1M + CP1 3.4M + CP2
3.0M); <= 2 worker runs; by 2026-12-13 18:00 SGT.

Modes: episode (child), checks, m93-cp1 / m93-cp2 (runner entries, one lineage per job, all arms in the same job =
same CPU), collect, recompute.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
import tti_shield  # noqa: E402  (pure, pinned)
import tti_shield_ext  # noqa: E402  (pure)
import m81_tti_shield as m81  # noqa: E402  (pure at import)
import m85_combo_shield as m85  # noqa: E402  (pure at import)

TASK_ID = 'M93'
PREREG_MARK = 'M93 preregistration'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm93_shield_sweep_20261210'
RESULTS = HERE / 'fanout' / 'results'
PARENTS = m85.PARENTS
CANDS = m85.CANDS
ARMS = ('s30', 's45', 's59', 's30f')
ARM_CFG = {'s30': (30, False), 's45': (45, False), 's59': (59, False), 's30f': (30, True)}
CHALLENGERS = ('s45', 's59', 's30f')
PINS = {'tti_shield.py': '1ceaa6d46690fd9d2448f484c836268509b892a1388c30b9eafadb419f055ccd',
        'm81_tti_shield.py': 'ac5913c9b63656b18f6237b7eb5bbc184b5e2224f9942ed30586583d14450ea0',
        'm56_normal_gate.py': '7cfff7599295c0401f3e1ee7f5d279164fccb5264a2791b13fd028a74698f00b'}
PIN_FILE = OUT_DIR / 'pins.json'                   # + tti_shield_ext.py / m85_combo_shield.py at the preregistration
EASY, NORMAL, HARD = 1, 2, 3
VAL = {'s3e': (3, EASY, list(range(133000, 133008))),
       's1h': (1, HARD, list(range(133100, 133108))),
       's1n': (1, NORMAL, list(range(133200, 133204)))}
DEV_SEEDS = list(range(42152, 42168))
DEV = {'s3e': (3, EASY), 's1h': (1, HARD), 's1n': (1, NORMAL), 's1e': (1, EASY)}
BLOCK = (133000, 133299)
LANE_A = [(104000, 109999), (130000, 139999)]
SEALED = set(range(43000, 43100))
IDENTITY = ('m75_arm_of_48600', 3, EASY, 108000)   # M85 CP1 committed COMBO episode (Intel runner) -> S30 identity
CHECK_SEED = 133250                                # lane-A pipeline check seed (Hard, challengers), scanned
M85_DIR = m85.OUT_DIR
CAP, CAP10, EP_SLACK = 20_000, 10_000, 15
CHECKS_LIMIT, CP1_HARD_STOP, CP2_HARD_STOP, M93_HARD_STOP = 100_000, 3_400_000, 3_000_000, 6_500_000
SCORE_RATIO, OVERRIDE_MAX = Fraction(104, 100), Fraction(15, 100)
UNAMB = Fraction(102, 100)
M85_S3_DEV, M89_HARD_DEV = Fraction(1324715, 100), Fraction(130536, 10)
S3_SUPPORT = Fraction(105, 100) * M85_S3_DEV                # 13,909.5075
NORMAL_MIN, EASY_MIN, EASY_MAX_DEATHS = 47, 46, 12
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
sha256, read_gz, write_gz = m85.sha256, m81.read_gz, m81.write_gz
model_path, committed_model_sha = m85.model_path, m85.committed_model_sha
Budget, pool_run, _run, _lib = m81.Budget, m81.pool_run, m81._run, m81._lib


# ------------------------------------------------------------------ pins
def pins():
    p = {f: sha256(HERE / f) for f in PINS}
    p['tti_shield_ext.py'] = sha256(HERE / 'tti_shield_ext.py')
    p['m85_combo_shield.py'] = sha256(HERE / 'm85_combo_shield.py')
    return p


def check_pin():
    """Fixed pins (M81 shield, M56 observer) always; tti_shield_ext / m85 against pins.json once it is committed."""
    cur = pins()
    bad = [f for f, h in PINS.items() if cur[f] != h]
    if PIN_FILE.exists():
        bad += [f for f, h in json.loads(PIN_FILE.read_text()).items() if cur.get(f) != h]
    if bad:
        raise SystemExit(f'pinned file changed: {sorted(set(bad))}')


# ------------------------------------------------------------------ pure rules (tested)
value20 = m85.value20


def value10(rep):
    """m87.value10 / M86 rule: frames >= 10,000 -> 10,000, else alive frames."""
    return CAP10 if int(rep['frames']) >= CAP10 else int(rep['alive_frames'])


def bombs(rep):
    return int(rep.get('bomb_attempts') or 0) + int(rep.get('bomb_uses_confirmed') or 0) + int(rep.get('bombs_used') or 0)


def arm_stats(eps):
    """eps: {group: [episode json]} of one arm (all lineages) -> pooled stats (Fractions)."""
    out = {}
    for g, lst in eps.items():
        n = len(lst)
        out[g] = {'episodes': n, 'clears': sum(1 for e in lst if e['report'].get('cleared')),
                  'mean_value20': Fraction(sum(value20(e['report']) for e in lst), n) if n else None,
                  'deaths': sum(int(e['report']['deaths']) for e in lst),
                  'bombs': sum(bombs(e['report']) for e in lst)}
    alive = sum(e['mechanism']['alive_decisions'] for lst in eps.values() for e in lst)
    alive_ov = sum(e['mechanism']['alive_overrides'] for lst in eps.values() for e in lst)
    out['override_rate'] = Fraction(alive_ov, alive) if alive else None
    out['bombs'] = sum(v['bombs'] for k, v in out.items() if isinstance(v, dict))
    return out


def cp1_rule(st):
    """st[arm] = arm_stats(...) with groups s3e / s1h / s1n. Returns selection + pass + unambiguous."""
    score = {a: st[a]['s3e']['mean_value20'] + st[a]['s1h']['mean_value20'] for a in ARMS}
    sel = sorted(CHALLENGERS, key=lambda a: (-score[a], CHALLENGERS.index(a)))[0]
    ref, s = st['s30'], st[sel]
    bombs_all = sum(st[a]['bombs'] for a in ARMS)
    c = {'score': score[sel] >= SCORE_RATIO * score['s30'],
         's3': s['s3e']['mean_value20'] >= ref['s3e']['mean_value20'],
         'hard': s['s1h']['mean_value20'] >= ref['s1h']['mean_value20'],
         'normal': s['s1n']['clears'] >= ref['s1n']['clears'] - 1,
         'override': s['override_rate'] is not None and s['override_rate'] <= OVERRIDE_MAX,
         'bombs': bombs_all == 0}
    un = {'score': score[sel] >= SCORE_RATIO * UNAMB * score['s30'],
          's3': s['s3e']['mean_value20'] >= UNAMB * ref['s3e']['mean_value20'],
          'hard': s['s1h']['mean_value20'] >= UNAMB * ref['s1h']['mean_value20'],
          'normal': s['s1n']['clears'] >= ref['s1n']['clears'],
          'override': s['override_rate'] is not None and s['override_rate'] * UNAMB <= OVERRIDE_MAX,
          'bombs': bombs_all == 0}
    ok = all(c.values())
    return {'selected_arm': sel, 'score': {a: score[a] for a in ARMS},
            'score_ratio_selected_vs_s30': score[sel] / score['s30'] if score['s30'] else None,
            'conditions': c, 'pass': ok, 'unambiguous_by_condition': un,
            'unambiguous_pass': bool(ok and all(un.values())), 'bombs_all_cp1': bombs_all}


def cp2_rule(st, cp1_pass=True):
    """st = arm_stats of the selected arm on dev (groups s3e / s1h / s1n / s1e)."""
    if not cp1_pass:
        return {'verdict': 'FALSIFIED', 'reason': 'CP1 FAIL'}
    s3, hard = st['s3e']['mean_value20'], st['s1h']['mean_value20']
    c = {'s3': s3 >= S3_SUPPORT, 'hard': hard >= M89_HARD_DEV, 'normal': st['s1n']['clears'] >= NORMAL_MIN,
         'easy': st['s1e']['clears'] >= EASY_MIN and st['s1e']['deaths'] <= EASY_MAX_DEATHS, 'bombs': st['bombs'] == 0}
    if all(c.values()):
        v = 'SUPPORTED'
    elif s3 < M85_S3_DEV:
        v = 'FALSIFIED'
    else:
        v = 'INDETERMINATE'
    return {'verdict': v, 'conditions': c, 's3_ratio_vs_m85': s3 / M85_S3_DEV, 'hard_ratio_vs_m89': hard / M89_HARD_DEV}


# ------------------------------------------------------------------ ledger gates
def _events():
    return [json.loads(l) for l in LEDGER.read_text().splitlines()] if LEDGER.exists() else []


def prereg_id():
    for e in _events():
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK):
            return e['event_id']
    return None


def cp1_selected():
    """The CP1-selected arm, only if the committed CP1 measurement event succeeded (CP2 gate)."""
    for e in _events():
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and m.get('task') == TASK_ID and m.get('checkpoint') == 'CP1' \
                and e.get('status') == 'succeeded':
            return m.get('selected_arm')
    return None


# ------------------------------------------------------------------ guard
class ExtGuard:
    """m81.ShieldGuard with tti_shield_ext.shield_action_ext(h, fallback): rebuilds the policy's masked logits exactly
    as evaluate does, asserts the policy's argmax equals evaluate's chosen action (fail closed), calls the pure rule.
    Rows [move, a, over, t_chosen, t_new, fallback_flag]."""
    def __init__(self, cap, h, fallback):
        self.cap, self.h, self.fallback, self.rows = cap, int(h), bool(fallback), []

    def __call__(self, obs, move):
        from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
        lg = apply_movement_mask(self.cap.logits, [movement_action_mask(obs)])
        if int(lg.argmax(dim=1).item()) != int(move):
            raise RuntimeError('guard: policy argmax != evaluate action (fail closed)')
        x = self.cap.x[0].tolist()
        a, over, info = tti_shield_ext.shield_action_ext(x, lg[0].tolist(), int(move), self.h, self.fallback)
        self.rows.append([int(move), int(a), int(over), info.get('t_chosen'), info.get('t_new'),
                          int(info.get('reason') == 'fallback')])
        return int(a)


# ------------------------------------------------------------------ native child
def seed_allowed(a):
    seed = int(a.seed)
    if seed in SEALED:
        return False
    if a.identity:
        return (a.cand, int(a.stage), int(a.difficulty), seed) == IDENTITY and a.arm == 's30'
    if a.dev:
        return seed in DEV_SEEDS and prereg_id() is not None and cp1_selected() == a.arm
    for st, diff, seeds in VAL.values():
        if (int(a.stage), int(a.difficulty)) == (st, diff) and seed in seeds:
            return prereg_id() is not None
    return bool(a.check) and BLOCK[0] <= seed <= BLOCK[1] and seed not in [s for v in VAL.values() for s in v[2]]


def cmd_episode(a):
    import m54_stage3_curriculum as m54
    import m56_normal_gate as m56
    import m7_stage3_lasers as m7
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig, REWARD_PRESETS
    check_pin()
    m81._single_thread()
    if not seed_allowed(a):
        sys.exit('M93 episodes: val seeds after the preregistration; dev only for the CP1-selected arm after a passed '
                 'CP1 measurement; identity = the M85 committed episode only')
    if a.cand not in CANDS or a.arm not in ARMS or sha256(a.model) != committed_model_sha(a.cand) \
            or pathlib.Path(a.model).resolve() != model_path(a.cand).resolve():
        sys.exit('model / arm mismatch (M75 index-107 committed models only)')
    m54._install()
    prefix = pathlib.Path(a.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    diff = int(a.difficulty)
    torch_ppo.TaiseiEnv = m56.make_observer(torch_ppo.TaiseiEnv, prefix, diff, {})
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=int(a.stage), difficulty=diff,
                    practice=False, max_frames=CAP, **REWARD_PRESETS['v2.1'])
    holder = {'g': None}
    orig = torch_ppo.load_policy

    def load(path, device):
        model, meta = orig(path, device)
        holder['cap'] = m81.Capture(model)
        return model, meta
    torch_ppo.load_policy = load
    h, fb = ARM_CFG[a.arm]

    class G:
        def __call__(self, obs, move):
            if holder['g'] is None:
                holder['g'] = (m81.ShieldGuard(holder['cap'], h) if a.arm == 's30'
                               else ExtGuard(holder['cap'], h, fb))
            return holder['g'](obs, move)
    trace, full = [], []
    t0 = time.time()

    def cb(r):
        trace.append([r['movement_action'], r['movement_before_guard'], int(r['movement_guard_applied']),
                      int(r['pre']['alive']), int(r['post']['alive']), int(r['pre']['deaths'])])
        full.append({'pre': r['pre'], 'post': r['post'], 'seed': r['seed'], 'action_index': r['action_index']})
    reps = torch_ppo.evaluate(cfg, str(a.model), episodes=1, seed=int(a.seed), sampled=False, trace_callback=cb,
                              force_skill_none=True, movement_mask=True, movement_guard=G())
    rep = dict(reps[0])
    fatal = m7.classify_fatal(full)
    fatal.pop('events', None)
    rows = holder['g'].rows if holder['g'] is not None else []
    meta = json.loads(pathlib.Path(f'{prefix}.m56meta.json').read_text())
    if meta['reported_difficulty_values'] != [diff]:
        raise RuntimeError(f'difficulty values {meta["reported_difficulty_values"]} (fail closed)')
    if [t[0] for t in trace] != [r[1] for r in rows]:
        raise RuntimeError('shield rows != executed actions (fail closed)')
    res = {'task': TASK_ID, 'cand': a.cand, 'arm': a.arm, 'h': h, 'fallback': fb, 'stage': int(a.stage),
           'difficulty': diff, 'difficulty_values': meta['reported_difficulty_values'], 'seed': int(a.seed),
           'cap': CAP, 'report': rep, 'decisions': len(trace), 'overrides': sum(t[2] for t in trace),
           'fallbacks': sum(r[5] for r in rows) if a.arm != 's30' else 0,
           'wall_s': round(time.time() - t0, 1), 'fatal': fatal, 'model_sha256': sha256(a.model), 'pins': pins(),
           'mechanism': m85.mech_of(trace), 'guard_rows': m85.guard_rows_ok(rows), 'value20': value20(rep),
           'value10': value10(rep), 'bombs': bombs(rep)}
    write_gz(f'{prefix}.trace.jsonl.gz', trace)
    write_gz(f'{prefix}.shield.jsonl.gz', rows)
    pathlib.Path(f'{prefix}.json').write_text(json.dumps(res, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k not in ('report', 'pins')}, default=str))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ orchestration
def episode_cmd(a, cand, stage, diff, seed, arm, prefix, dev=False, identity=False, check=False):
    cmd = ME + ['episode', *_lib(a), '--cand', cand, '--model', str(model_path(cand)), '--stage', str(stage),
                '--difficulty', str(diff), '--seed', str(seed), '--arm', arm, '--out-prefix', str(prefix)]
    for flag, on in (('--dev', dev), ('--identity', identity), ('--check', check)):
        if on:
            cmd.append(flag)
    return cmd


def run_episodes(a, out, bud, specs):
    """specs: [(group, cand, stage, diff, seed, arm, dev)] in priority order."""
    def job(group, cand, stage, diff, seed, arm, dev):
        key = f'{group}_{cand}_{arm}_{seed}'
        prefix = out / group / cand / arm / str(seed)
        if pathlib.Path(f'{prefix}.json').exists():
            return
        worst = CAP + EP_SLACK
        if not bud.reserve(key, worst):
            raise RuntimeError(f'hard stop at {key}')
        prefix.parent.mkdir(parents=True, exist_ok=True)
        rc, wall = _run(episode_cmd(a, cand, stage, diff, seed, arm, prefix, dev=dev), f'{prefix}.log')
        used = json.loads(pathlib.Path(f'{prefix}.json').read_text())['decisions'] if rc == 0 else worst
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{prefix}.log').unlink(missing_ok=True)
    return pool_run([lambda s=s: job(*s) for s in specs], a.nproc)


def cp1_specs(cand):
    """S3 Easy and Hard interleaved per seed with all 4 arms side by side; Normal guard last."""
    s = []
    for i in range(8):
        for g in ('s3e', 's1h'):
            st, diff, seeds = VAL[g]
            s += [(g, cand, st, diff, seeds[i], arm, False) for arm in ARMS]
    st, diff, seeds = VAL['s1n']
    s += [('s1n', cand, st, diff, x, arm, False) for x in seeds for arm in ARMS]
    return s


def cp2_specs(cand, arm):
    s = []
    for g in ('s3e', 's1h', 's1n', 's1e'):
        st, diff = DEV[g]
        s += [(g, cand, st, diff, x, arm, True) for x in DEV_SEEDS]
    return s


def cmd_runner(a, cp):
    if prereg_id() is None:
        sys.exit('M93 checkpoints need the M93 preregistration in the ledger')
    sel = cp1_selected()
    if cp == 'cp2' and sel not in CHALLENGERS:
        sys.exit('CP2 needs a passed CP1 measurement (selected arm)')
    out = pathlib.Path(a.out_dir) / cp
    out.mkdir(parents=True, exist_ok=True)
    limit = (CP1_HARD_STOP if cp == 'cp1' else CP2_HARD_STOP) // 3
    bud = Budget(out / f'budget_{a.cand}.json', limit)
    specs = cp1_specs(a.cand) if cp == 'cp1' else cp2_specs(a.cand, sel)
    errs = run_episodes(a, out, bud, specs)
    (pathlib.Path(a.out_dir) / f'{cp}_summary.json').write_text(json.dumps({'cand': a.cand, 'errors': errs}) + '\n')
    return 1 if errs else 0


def _collect_eps(out, groups, arms, seeds_of):
    eps = {arm: {g: [] for g in groups} for arm in arms}
    for arm in arms:
        for g in groups:
            for c in CANDS:
                for s in seeds_of(g):
                    f = out / g / c / arm / f'{s}.json'
                    if not f.exists():
                        return None
                    e = json.loads(f.read_text())
                    if e['difficulty_values'] != [e['difficulty']] or e['guard_rows']['inconsistent'] \
                            or e['arm'] != arm or e['cand'] != c or e['seed'] != s:
                        raise RuntimeError(f'integrity failure in {f}')
                    eps[arm][g].append(e)
    return eps


def _report(eps_arm):
    """Report-only mechanism / deaths for one arm."""
    allm = [e['mechanism'] for lst in eps_arm.values() for e in lst]
    alive = sum(m['alive_decisions'] for m in allm)
    pairs = sum(m['alive_pairs'] for m in allm)
    fat = {k: sum(int(e['fatal'].get(k) or 0) for lst in eps_arm.values() for e in lst)
           for k in ('fatal_transitions', 'laser_proximate', 'both', 'bullet_only', 'neither')}
    per_group = {}
    for g, lst in eps_arm.items():
        n = len(lst)
        per_group[g] = {'clears': sum(1 for e in lst if e['report'].get('cleared')), 'episodes': n,
                        'mean_value10': Fraction(sum(e['value10'] for e in lst), n) if n else None,
                        'deaths_fatal': {k: sum(int(e['fatal'].get(k) or 0) for e in lst)
                                         for k in ('fatal_transitions', 'laser_proximate', 'bullet_only')},
                        'per_lineage_mean_value20': {c: Fraction(sum(e['value20'] for e in lst if e['cand'] == c),
                                                                 max(1, sum(1 for e in lst if e['cand'] == c)))
                                                     for c in CANDS}}
    return {'alive_decisions': alive, 'override_rate_alive': Fraction(sum(m['alive_overrides'] for m in allm), alive) if alive else None,
            'action_change_rate': Fraction(sum(m['action_changes'] for m in allm), pairs) if pairs else None,
            'stay_share': Fraction(sum(m['stay'] for m in allm), alive) if alive else None,
            'fallbacks': sum(e.get('fallbacks', 0) for lst in eps_arm.values() for e in lst),
            'fatal': fat, 'laser_proximate_share': Fraction(fat['laser_proximate'], fat['fatal_transitions'])
            if fat['fatal_transitions'] else None, 'per_group': per_group}


def _budget(out):
    b = out / 'budget.json'
    return sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None


def cp1_compute(out_dir=OUT_DIR):
    out = pathlib.Path(out_dir) / 'cp1'
    eps = _collect_eps(out, ('s3e', 's1h', 's1n'), ARMS, lambda g: VAL[g][2])
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    st = {arm: arm_stats(eps[arm]) for arm in ARMS}
    rule = cp1_rule(st)
    return {'verdict': 'PASS' if rule['pass'] else 'FAIL', 'rule': rule, 'stats': st,
            'report': {arm: _report(eps[arm]) for arm in ARMS}, 'decisions': _budget(out)}


def cp2_compute(out_dir=OUT_DIR):
    sel = cp1_selected()
    out = pathlib.Path(out_dir) / 'cp2'
    eps = _collect_eps(out, ('s3e', 's1h', 's1n', 's1e'), (sel,), lambda g: DEV_SEEDS)
    if eps is None:
        return {'verdict': 'INCOMPLETE', 'selected_arm': sel}
    st = arm_stats(eps[sel])
    r = cp2_rule(st)
    return {'verdict': r['verdict'], 'rule': r, 'selected_arm': sel, 'stats': st, 'report': _report(eps[sel]),
            'reference_clears_dev': {'s3e_m85_combo': 12, 's1h_m89_combo': 12}, 'decisions': _budget(out)}


def cmd_collect(a):
    """Copy the committed runner outputs of job <job_id> (manifests checked) into the evidence dir and compute."""
    import shutil
    cp = a.cp
    res_root = pathlib.Path(a.results_dir) / a.job_id
    out = pathlib.Path(a.out_dir) / cp
    charged, jobs, runners = {}, [], {}
    for d in sorted(res_root.iterdir()):
        for line in (d / 'SHA256SUMS').read_text().splitlines():
            hsh, _, rel = line.partition('  ')
            if sha256(d / rel) != hsh:
                sys.exit(f'manifest mismatch {d}/{rel}')
        src = d / cp
        for f in src.rglob('*'):
            if f.is_file() and not f.name.startswith('budget_') and not f.name.endswith('.log'):
                dst = out / f.relative_to(src)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, dst)
        for b in src.glob('budget_*.json'):
            m = json.loads(b.read_text())
            charged.update(m['charged'])
            jobs += m['jobs']
        rj = json.loads((d / 'runner_job.json').read_text())
        runners[d.name] = {'cpu': rj['cpu']['model_name'], 'run': rj['run'].get('GITHUB_RUN_ID'), 'rc': rj['rc'],
                           'wall_s': rj['wall_s']}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'budget.json').write_text(json.dumps({'charged': charged, 'jobs': jobs, 'runners': runners},
                                                indent=1, sort_keys=True) + '\n')
    res = cp1_compute(a.out_dir) if cp == 'cp1' else cp2_compute(a.out_dir)
    res['runners'] = runners
    (out / f'{cp}.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'decisions')}, default=str))
    if 'rule' in res:
        print(json.dumps(res['rule'], default=str, indent=1))
    return 0


# ------------------------------------------------------------------ step 0 / checks
def used_ranges():
    import m91_hard_curriculum as m91
    return m91.used_ranges() + [(130000, 132999), (133500, 133500), (133900, 133900)]


def seed_scan93():
    """M91 scan rule on M93's blocks: evidence + fan-out result seed-keyed integers, ledger seed keys, used ranges."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m93_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m93-')
    led = [(e['event_id'], v) for e in _events() for v in m64._seed_values(e)]
    res = {}
    for b in [(min(v[2]), max(v[2])) for v in VAL.values()] + [(CHECK_SEED, CHECK_SEED)]:
        hits = [[f, v] for f, v in vals + rv if b[0] <= v <= b[1]]
        lh = [[i, v] for i, v in led if b[0] <= v <= b[1]]
        uo = [u for u in used_ranges() if u[0] <= b[1] and b[0] <= u[1]]
        res[f'{b[0]}-{b[1]}'] = {'evidence_overlaps': len(hits), 'first': hits[:5], 'ledger_seed_key_hits': lh[:5],
                                  'used_or_forbidden_overlaps': uo,
                                  'in_lane_a': any(lo <= b[0] and b[1] <= hi for lo, hi in LANE_A),
                                  'free': not hits and not lh and not uo}
    return {'blocks': res, 'files_scanned': files + rf, 'seed_integers_scanned': len(vals) + len(rv),
            'free': all(v['free'] and v['in_lane_a'] for v in res.values())}


def fixture_check():
    """tti_shield_ext(h = 30, fallback False) == tti_shield.shield_action on M85's committed fixture rows; and the
    fallback / longer-h arms only ever differ where the M81 rule keeps a* or by a longer horizon (pure)."""
    rows = []
    for f in sorted((M85_DIR / 'checks').rglob('fixture*.jsonl.gz')):
        rows += read_gz(f)
    same, n, diff_fb, diff45, diff59 = 0, 0, 0, 0, 0
    for r in rows:
        lg = [float('-inf') if v is None else v for v in r['masked_logits']]
        x = [0.0] * tti_shield.TTI_OFFSET + list(r['x_tti'])
        ref = tti_shield.shield_action(x, lg, r['chosen'], 30)
        new = tti_shield_ext.shield_action_ext(x, lg, r['chosen'], 30, False)
        n += 1
        same += int(ref == new and ref[0] == r['a'])
        diff_fb += int(tti_shield_ext.shield_action_ext(x, lg, r['chosen'], 30, True)[0] != ref[0])
        diff45 += int(tti_shield_ext.shield_action_ext(x, lg, r['chosen'], 45, False)[0] != ref[0])
        diff59 += int(tti_shield_ext.shield_action_ext(x, lg, r['chosen'], 59, False)[0] != ref[0])
    return {'fixture_rows': n, 's30_identical_to_m81_and_committed': same, 'pass': n > 0 and same == n,
            'actions_differing_from_s30': {'s30f': diff_fb, 's45': diff45, 's59': diff59}}


def cmd_checks(a):
    """Step 0 (local, before the preregistration, fail closed): seed scan; pins; S30 = M81 on M85's fixture rows; the
    S30 arm through this harness reproduces M85's committed CP1 COMBO episode (m75_arm_of_48600, S3 Easy 108000,
    Intel runner) exactly (report incl. digest, trace, shield rows); one pipeline episode per challenger arm on the
    lane-A check seed CHECK_SEED (Hard, lineage 48500)."""
    check_pin()
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': pins(), 'seed_scan': seed_scan93(), 'fixture': fixture_check(),
           'models': {c: {'sha256': sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in CANDS}}
    res['models_ok'] = all(v['sha256'] == v['committed'] for v in res['models'].values())
    bud = Budget(out / 'budget.json', CHECKS_LIMIT)
    cand, st, diff, seed = IDENTITY
    jobs = []

    def ident():
        p = out / 'identity' / f'{seed}'
        if pathlib.Path(f'{p}.json').exists():
            return
        bud.reserve('identity', CAP + EP_SLACK)
        p.parent.mkdir(parents=True, exist_ok=True)
        rc, wall = _run(episode_cmd(a, cand, st, diff, seed, 's30', p, identity=True), f'{p}.log')
        used = json.loads(pathlib.Path(f'{p}.json').read_text())['decisions'] if rc == 0 else CAP + EP_SLACK
        bud.settle('identity', used, {'job': 'identity', 'rc': rc, 'wall_s': wall})
    jobs.append(ident)
    for arm in CHALLENGERS:
        def pipe(arm=arm):
            p = out / 'pipeline' / arm / str(CHECK_SEED)
            if pathlib.Path(f'{p}.json').exists():
                return
            bud.reserve(f'pipe_{arm}', CAP + EP_SLACK)
            p.parent.mkdir(parents=True, exist_ok=True)
            rc, wall = _run(episode_cmd(a, CANDS[0], 1, HARD, CHECK_SEED, arm, p, check=True), f'{p}.log')
            used = json.loads(pathlib.Path(f'{p}.json').read_text())['decisions'] if rc == 0 else CAP + EP_SLACK
            bud.settle(f'pipe_{arm}', used, {'job': f'pipe_{arm}', 'rc': rc, 'wall_s': wall})
        jobs.append(pipe)
    errs = pool_run(jobs, a.nproc)
    ip = out / 'identity' / f'{seed}'
    ref = M85_DIR / 'cp1' / 's3' / cand / 'combo' / f'{seed}'
    ident_res = {'error': 'missing'}
    if pathlib.Path(f'{ip}.json').exists():
        mine, theirs = json.loads(pathlib.Path(f'{ip}.json').read_text()), json.loads(pathlib.Path(f'{ref}.json').read_text())
        ident_res = {'report_identical': mine['report'] == theirs['report'],
                     'trace_identical': read_gz(f'{ip}.trace.jsonl.gz') == read_gz(f'{ref}.trace.jsonl.gz'),
                     'shield_identical': read_gz(f'{ip}.shield.jsonl.gz') == read_gz(f'{ref}.shield.jsonl.gz'),
                     'decisions': mine['decisions'], 'digest': mine['report'].get('digest')}
        ident_res['pass'] = all(ident_res[k] for k in ('report_identical', 'trace_identical', 'shield_identical'))
    pipe = {}
    for arm in CHALLENGERS:
        f = out / 'pipeline' / arm / f'{CHECK_SEED}.json'
        if f.exists():
            e = json.loads(f.read_text())
            pipe[arm] = {'difficulty_values': e['difficulty_values'], 'decisions': e['decisions'],
                         'cleared': e['report'].get('cleared'), 'deaths': e['report']['deaths'],
                         'overrides': e['overrides'], 'fallbacks': e['fallbacks'], 'guard_rows': e['guard_rows'],
                         'bombs': e['bombs']}
    res.update(identity=ident_res, pipeline=pipe, errors=errs, cpu=m85_cpu(),
               decisions=sum(json.loads((out / 'budget.json').read_text())['charged'].values()))
    res['pass'] = bool(res['models_ok'] and res['seed_scan']['free'] and res['fixture']['pass']
                       and ident_res.get('pass') and not errs and len(pipe) == 3
                       and all(p['difficulty_values'] == [HARD] and p['guard_rows']['inconsistent'] == 0
                               and p['bombs'] == 0 for p in pipe.values()))
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps(res, indent=1, default=str))
    return 0 if res['pass'] else 1


def m85_cpu():
    try:
        for line in pathlib.Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('episode')
    for k in ('library', 'resource-path', 'cand', 'model', 'arm', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for k in ('stage', 'difficulty', 'seed'):
        s.add_argument(f'--{k}', type=int, required=True)
    for k in ('dev', 'identity', 'check'):
        s.add_argument(f'--{k}', action='store_true')
    for name in ('m93-cp1', 'm93-cp2'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'cand'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
    s = sub.add_parser('checks')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('collect')
    s.add_argument('--cp', choices=('cp1', 'cp2'), required=True)
    s.add_argument('--job-id', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--results-dir', default=str(RESULTS))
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
                r[f'{cp}_reproduced'] = new.get('rule') == old.get('rule') and new.get('verdict') == old.get('verdict')
        print(json.dumps(r))
        return 0
    if a.mode in ('m93-cp1', 'm93-cp2'):
        return cmd_runner(a, a.mode[-3:])
    return {'episode': cmd_episode, 'checks': cmd_checks, 'collect': cmd_collect}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
