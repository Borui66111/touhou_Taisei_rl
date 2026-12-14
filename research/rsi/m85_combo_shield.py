#!/usr/bin/env python3
"""M85 (G6 LONG, lane A): best learned policy (M75 index-107) + M81's test-time TTI shield, Stage 3 Easy at 20k.

Brief claude/taisei-rsi-worker-brief-20261210.md task M85 (rank 1, supervisor Cycle 53) = brief 2026-12-09-f §M85 as
amended by brief 2026-12-09-g (Stage 3 at the 20k cap; CP1 criterion on the 20k value (clear-as-cap); 10k-truncated
value and clears reported; CP2 compares on the 10k-truncated value against the parents as written) and re-budgeted by
the supervisor in brief 2026-12-10 (CP1 <= 2.0M, CP2 <= 2.9M, task <= 4.5M expected, hard stop 6.0M; CP2 also reports
COMBO's Stage 3 Easy 20k value and clears on dev, report only).
H85: the test-time shield's survival gain adds to the scale-trained policy's.

Arms per lineage (the 3 M75 index-107 models m75_arm_of_<p>/cp3_model_phase107.pt, sha256 = M75's committed
SHA256SUMS; deterministic argmax, wall mask on, skills NONE; the M81 episode harness torch_ppo.evaluate with TSKILL3 v1
installed by m54._install, i.e. the models' training-time input schema):
  COMBO = model + m81_tti_shield.ShieldGuard(h* = 30) (imported unchanged; tti_shield.py sha256 pinned 1ceaa6d4...
          = M81 prereg commit 93d95acd; m81_tti_shield.py sha256 pinned at this task's preregistration)
  NONE  = the same model, no guard.
CP1 (<= 2.0M, hard stop 2.0M): Stage 3 Easy 20k, fresh 108000-108015, COMBO vs NONE same seeds; report Stage 1 Normal
  20k 108100-108107 both arms (report episodes are scheduled last and cut first by the budget). PASS (all): COMBO
  arm-mean 20k value >= 1.08 x NONE; >= 2/3 lineages improve; no lineage < 0.97 x; Bombs 0 (all CP1 episodes).
CP2 (<= 2.9M, hard stop 2.9M; only on an unambiguous CP1 pass): dev 42152-42167, COMBO only: Stage 3 Easy 20k +
  Stage 1 Normal 20k + Stage 1 Easy 20k guard. SUPPORTED iff COMBO dev S3 arm mean (10k-truncated value) >= 1.03 x
  max(M75 CP3 dev S3 arm mean, M81 CP3 dev SHIELD arm mean) AND Normal dev clears >= max of the two parents' AND Easy
  dev clears >= 46/48. FALSIFIED: CP1 FAIL or CP2 S3 < 1.00 x that max. Else INDETERMINATE. Report the 42160-42167
  split (h* was chosen on 42152-42159 states) and COMBO's dev Stage 3 20k value + clears (report only).
Episode values: 20k value = alive frames, a clear counts 20,000 (clear-as-cap, QA-15); 10k-truncated value = 10,000
if the episode lasted >= 10,000 decisions, else alive frames (M81 CP3 rule, = M86 value10).

Modes: episode (native child) / checks / m85-cp1 / m85-cp2 (runner entries, one lineage per job) / collect /
recompute.
"""
from __future__ import annotations

import argparse
import hashlib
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
import m81_tti_shield as m81  # noqa: E402  (pure at import)

TASK_ID = 'M85'
PREREG_MARK = 'M85 preregistration'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm85_combo_shield_20261210'
M75_DIR = HERE / 'evidence' / 'm75_scale_ppo_20261209'
M81_DIR = m81.OUT_DIR
PARENTS = [48500, 48600, 48700]
CANDS = [f'm75_arm_of_{p}' for p in PARENTS]
MODEL_REL = 'cp3_model_phase107.pt'
TTI_SHIELD_SHA256 = '1ceaa6d46690fd9d2448f484c836268509b892a1388c30b9eafadb419f055ccd'   # = 93d95acd (M81 prereg)
PIN_FILE = HERE / 'evidence' / 'm85_combo_shield_20261210' / 'pins.json'
H_STAR = 30
ARMS = ('none', 'combo')
CP1_S3 = list(range(108000, 108016))
CP1_N = list(range(108100, 108108))
CHECK_SEED = 108500
BLOCK = (108000, 108999)
LANE_A = (104000, 109999)
CP2_DEV = list(range(42152, 42168))
CP2_SPLIT = list(range(42160, 42168))
SEALED = set(range(43000, 43100))
IDENTITY = ('m75_arm_of_48500', 107000)           # M75's committed V episode val_phase107/s3_107000 (10k cap, NONE)
CAP, CAP10, EP_SLACK = 20_000, 10_000, 15
CP1_RATIO, CP1_FLOOR, CP1_MIN_IMPROVED = Fraction(108, 100), Fraction(97, 100), 2
CP2_RATIO, EASY_MIN_CLEARS = Fraction(103, 100), 46
CHECKS_LIMIT, CP1_HARD_STOP, CP2_HARD_STOP, M85_HARD_STOP = 100_000, 2_000_000, 2_900_000, 6_000_000
UNAMBIGUOUS_REL = Fraction(2, 100)
STAY = 0
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
read_gz, write_gz = m81.read_gz, m81.write_gz


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def pins():
    """tti_shield.py (pinned constant) + m81_tti_shield.py (pinned in pins.json at the preregistration commit)."""
    return {'tti_shield.py': sha256(HERE / 'tti_shield.py'), 'm81_tti_shield.py': sha256(HERE / 'm81_tti_shield.py')}


def check_pin():
    p = pins()
    if p['tti_shield.py'] != TTI_SHIELD_SHA256:
        raise RuntimeError('tti_shield.py changed (sha256 pin)')
    if PIN_FILE.exists():
        want = json.loads(PIN_FILE.read_text())
        if p['m81_tti_shield.py'] != want['m81_tti_shield.py']:
            raise RuntimeError('m81_tti_shield.py changed since the M85 preregistration (sha256 pin)')


def model_path(cand):
    return M75_DIR / cand / MODEL_REL


def committed_model_sha(cand):
    return m81.committed_sha(M75_DIR / 'SHA256SUMS', f'{cand}/{MODEL_REL}')


# ------------------------------------------------------------------ pure: values and rules
def value20(rep):
    """Clear-as-cap at the 20k cap (QA-15): 20,000 if cleared, else alive frames."""
    return CAP if rep.get('cleared') else int(rep['alive_frames'])


def value10(ep):
    """10k-truncated value (M81 CP3 rule): 10,000 if the episode lasted >= 10,000 decisions, else alive frames."""
    return CAP10 if int(ep['decisions']) >= CAP10 else int(ep['report']['alive_frames'])


bombs = m81.bombs


def arm_stats(values):
    """values: {cand: {'none': [...], 'combo': [...]}} -> per-lineage means, arm means, ratios, improved count."""
    means = {c: {a: Fraction(sum(v[a]), len(v[a])) for a in ARMS} for c, v in values.items()}
    arm = {a: sum(m[a] for m in means.values()) / len(means) for a in ARMS}
    ratio = {c: m['combo'] / m['none'] for c, m in means.items()}
    return means, arm, ratio, sum(1 for r in ratio.values() if r > 1)


def cp1_rule(values, bombs_total):
    """values: {cand: {'none': [16 S3 20k values], 'combo': [...]}}; bombs_total over every CP1 episode. PASS iff COMBO
    arm mean >= 1.08 x NONE, >= 2/3 lineages improve, no lineage < 0.97 x, Bombs 0. Unambiguous (self-continue):
    every condition clears by > 2 % relative (ratio > 1.08 x 1.02, floor > 0.97 x 1.02) or >= 1 count (improved 3/3)."""
    means, arm, ratio, improved = arm_stats(values)
    c = {'arm_ratio': arm['combo'] >= CP1_RATIO * arm['none'], 'improved': improved >= CP1_MIN_IMPROVED,
         'floor': all(r >= CP1_FLOOR for r in ratio.values()), 'bombs': bombs_total == 0}
    un = {'arm_ratio': arm['combo'] > CP1_RATIO * arm['none'] * (1 + UNAMBIGUOUS_REL),
          'improved': improved >= CP1_MIN_IMPROVED + 1,
          'floor': all(r > CP1_FLOOR * (1 + UNAMBIGUOUS_REL) for r in ratio.values()), 'bombs': bombs_total == 0}
    ok = all(c.values())
    return {'conditions': c, 'pass': bool(ok), 'unambiguous_by_condition': un,
            'unambiguous_pass': bool(ok and all(un.values())), 'arm_mean': arm, 'arm_ratio': arm['combo'] / arm['none'],
            'child_means': means, 'child_ratio': ratio, 'improved': improved, 'bombs': bombs_total}


def parents_reference():
    """From the committed files: M75 CP3 dev S3 arm mean (cp3.json final.S16) and Normal dev clears; M81 CP3 dev
    SHIELD S3 arm mean (cp3.json rule.s3_arm_mean) and Normal dev clears (normal_report)."""
    m75 = json.loads((M75_DIR / 'cp3' / 'cp3.json').read_text())['final']
    m75_s3 = sum(Fraction(str(v)) for v in m75['S16'].values()) / len(m75['S16'])
    m81c = json.loads((M81_DIR / 'cp3' / 'cp3.json').read_text())
    m81_s3 = Fraction(m81c['rule']['s3_arm_mean'])
    m81_n = sum(int(v['clears']) for v in m81c['normal_report'].values())
    return {'m75_s3': m75_s3, 'm75_normal_clears': int(m75['normal_sum_clears']), 'm81_s3': m81_s3,
            'm81_normal_clears': m81_n, 's3_max': max(m75_s3, m81_s3),
            'normal_max': max(int(m75['normal_sum_clears']), m81_n)}


def cp2_rule(s3, normal_clears, easy_clears, cp1_pass, ref=None):
    """s3: {cand: [16 dev S3 10k-truncated values]} (COMBO). SUPPORTED iff arm mean >= 1.03 x ref s3_max AND Normal
    clears >= ref normal_max AND Easy clears >= 46/48. FALSIFIED iff CP1 FAIL or arm mean < 1.00 x s3_max."""
    ref = ref or parents_reference()
    arm = sum(Fraction(sum(v), len(v)) for v in s3.values()) / len(s3)
    c = {'s3_ratio': arm >= CP2_RATIO * ref['s3_max'], 'normal_clears': normal_clears >= ref['normal_max'],
         'easy_clears': easy_clears >= EASY_MIN_CLEARS}
    falsified = (not cp1_pass) or arm < ref['s3_max']
    verdict = 'FALSIFIED' if falsified else ('SUPPORTED' if all(c.values()) else 'INDETERMINATE')
    return {'conditions': c, 'verdict': verdict, 's3_arm_mean': arm, 's3_ratio_vs_max': arm / ref['s3_max'],
            'normal_clears': normal_clears, 'easy_clears': easy_clears, 'reference': ref,
            'falsified_by': {'cp1': not cp1_pass, 'cp2_s3': arm < ref['s3_max']}}


def guard_rows_ok(rows):
    """m81.ShieldGuard rows [move, a, over, t_chosen, t_new]: no-override rows keep the policy action; override rows
    change it."""
    bad = sum(1 for r in rows if (r[2] == 0 and r[1] != r[0]) or (r[2] == 1 and r[1] == r[0]))
    return {'rows': len(rows), 'overrides': sum(r[2] for r in rows), 'inconsistent': bad, 'pass': bool(rows) and bad == 0}


def shield_replay(f):
    """Fixture row {'x_tti': [18], 'masked_logits': [...], 'chosen': a, 'a': shield action} -> the pure rule's action."""
    lg = [float('-inf') if v is None else v for v in f['masked_logits']]
    x = [0.0] * tti_shield.TTI_OFFSET + list(f['x_tti'])
    return tti_shield.shield_action(x, lg, f['chosen'], H_STAR)[0]


def mech_of(trace):
    m = m81.trace_mechanism(trace)
    m['alive_overrides'] = sum(1 for r in trace if r[2] and r[3])
    return m


def prereg_id():
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            e = json.loads(line)
            if e.get('kind') == 'experiment_plan' and PREREG_MARK in json.dumps(e) and TASK_ID in e.get('intervention', ''):
                return e['event_id']
    return None


def measurement_status(cp):
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            e = json.loads(line)
            m = e.get('metrics') or {}
            if e.get('kind') == 'measurement' and m.get('task') == TASK_ID and m.get('checkpoint') == cp:
                return e.get('status')
    return None


def used_ranges():
    """Seed ranges already used or reserved: lane A M75 rollouts / V (104000-107999), lane B 110000-129999, dev,
    sealed."""
    return [(104000, 104999), (105000, 105999), (106000, 106999), (107000, 107999), (110000, 129999),
            (42152, 42167), (43000, 43099)]


def seed_scan85(block=BLOCK, skip_prefix='m85_'):
    """M72 / M81 / M86 scan rule on `block` (evidence seed-keyed integers except this task's dir, ledger seed keys,
    used / forbidden ranges)."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    import m74_gate_teacher as m74
    vals, files = m72.evidence_seed_values(skip_prefix=skip_prefix)
    evs = [json.loads(l) for l in LEDGER.read_text().splitlines()]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    hits = [[f, v] for f, v in vals if block[0] <= v <= block[1]]
    lh = [[i, v] for i, v in led if block[0] <= v <= block[1]]
    uo = [u for u in used_ranges() if m74.overlaps(u, block)]
    return {'block': list(block), 'evidence_overlaps': len(hits), 'first': hits[:5], 'files_scanned': files,
            'seed_integers_scanned': len(vals), 'ledger_seed_key_hits': lh[:5], 'used_or_forbidden_overlaps': uo,
            'in_lane_a': LANE_A[0] <= block[0] and block[1] <= LANE_A[1], 'free': not hits and not lh and not uo}


# ------------------------------------------------------------------ run-time harness
def cmd_episode(a):
    """One episode of an M75 index-107 model through torch_ppo.evaluate (the M81 / M54 harness), arm NONE or COMBO."""
    import m54_stage3_curriculum as m54
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig, REWARD_PRESETS
    check_pin()
    m81._single_thread()
    m54._install()                                          # TSKILL3 v1 (the models' input schema)
    seed = int(a.seed)
    if seed in SEALED:
        sys.exit('sealed seed')
    allowed = (BLOCK[0] <= seed <= BLOCK[1]
               or (a.dev and seed in CP2_DEV and a.arm == 'combo' and measurement_status('CP1') == 'succeeded')
               or (a.identity and (a.cand, seed) == IDENTITY and a.arm == 'none'))
    if not allowed:
        sys.exit('M85 episodes: lane-A block 108000-108999; dev seeds only COMBO after a passed CP1; identity only')
    if a.cand not in CANDS or sha256(a.model) != committed_model_sha(a.cand):
        sys.exit('model sha256 mismatch')
    cap = CAP10 if a.identity else CAP
    diff = int(a.difficulty) if a.difficulty else (1 if a.stage == 3 else 2)
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=a.stage, difficulty=diff,
                    practice=False, max_frames=cap, **REWARD_PRESETS['v2.1'])
    holder = {'g': None}
    guard = None
    fixture = [] if a.fixture else None
    if a.arm == 'combo':
        orig = torch_ppo.load_policy

        def load(path, device):
            model, meta = orig(path, device)
            holder['cap'] = m81.Capture(model)
            return model, meta
        torch_ppo.load_policy = load

        class G:
            def __call__(self, obs, move):
                if holder['g'] is None:
                    holder['g'] = m81.ShieldGuard(holder['cap'], H_STAR)
                out = holder['g'](obs, move)
                if fixture is not None and len(fixture) < 2000:
                    from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
                    lg = apply_movement_mask(holder['cap'].logits, [movement_action_mask(obs)])[0].tolist()
                    x = holder['cap'].x[0].tolist()
                    fixture.append({'x_tti': x[tti_shield.TTI_OFFSET:tti_shield.TTI_OFFSET + 18],
                                    'masked_logits': [None if v == float('-inf') else v for v in lg],
                                    'chosen': int(move), 'a': int(out)})
                return out
        guard = G()
    trace, full = [], []
    t0 = time.time()

    def cb(r):
        trace.append([r['movement_action'], r['movement_before_guard'], int(r['movement_guard_applied']),
                      int(r['pre']['alive']), int(r['post']['alive']), int(r['pre']['deaths'])])
        full.append({'pre': r['pre'], 'post': r['post'], 'seed': r['seed'], 'action_index': r['action_index']})
    reps = torch_ppo.evaluate(cfg, str(a.model), episodes=1, seed=seed, sampled=False, trace_callback=cb,
                              force_skill_none=True, movement_mask=True, movement_guard=guard)
    rep = dict(reps[0])
    import m7_stage3_lasers as m7
    fatal = m7.classify_fatal(full)
    fatal.pop('events', None)
    rows = holder['g'].rows if holder['g'] is not None else []
    res = {'cand': a.cand, 'arm': a.arm, 'h': H_STAR if a.arm == 'combo' else None, 'stage': a.stage,
           'difficulty': diff, 'seed': seed, 'cap': cap, 'report': rep, 'decisions': len(trace),
           'overrides': sum(r[2] for r in trace), 'wall_s': round(time.time() - t0, 1), 'fatal': fatal,
           'model_sha256': sha256(a.model), 'pins': pins(), 'mechanism': mech_of(trace)}
    if a.arm == 'combo':
        res['guard_rows'] = guard_rows_ok(rows)
    prefix = pathlib.Path(a.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    write_gz(f'{prefix}.trace.jsonl.gz', trace)
    if rows:
        write_gz(f'{prefix}.shield.jsonl.gz', rows)
    if fixture is not None:
        write_gz(f'{prefix}.fixture.jsonl.gz', fixture)
    if a.identity:
        write_gz(f'{prefix}.full_actions.jsonl.gz', [[f['action_index'], t[0]] for f, t in zip(full, trace)])
    pathlib.Path(f'{prefix}.json').write_text(json.dumps(res, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'report'}, default=str))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ orchestration
Budget, pool_run, _run, _lib = m81.Budget, m81.pool_run, m81._run, m81._lib


def episode_cmd(a, cand, stage, seed, arm, prefix, difficulty=None, dev=False, identity=False, fixture=False):
    cmd = ME + ['episode', *_lib(a), '--cand', cand, '--model', str(model_path(cand)), '--stage', str(stage),
                '--seed', str(seed), '--arm', arm, '--out-prefix', str(prefix)]
    if difficulty:
        cmd += ['--difficulty', str(difficulty)]
    for flag, on in (('--dev', dev), ('--identity', identity), ('--fixture', fixture)):
        if on:
            cmd.append(flag)
    return cmd


def run_episodes(a, out, bud, specs, report_only=()):
    """specs: [(group, cand, stage, difficulty, seed, arm, dev)] in priority order (queue order = reservation order).
    Episodes whose group is in report_only are cut (not failed) when the budget cannot reserve them."""
    cut = []

    def job(group, cand, stage, diff, seed, arm, dev):
        key = f'{group}_{cand}_{arm}_{seed}'
        prefix = out / group / cand / arm / str(seed)
        if pathlib.Path(f'{prefix}.json').exists():
            return
        worst = CAP + EP_SLACK
        if not bud.reserve(key, worst):
            if group in report_only:
                cut.append(key)
                return
            raise RuntimeError(f'hard stop at {key}')
        prefix.parent.mkdir(parents=True, exist_ok=True)
        rc, wall = _run(episode_cmd(a, cand, stage, seed, arm, prefix, difficulty=diff, dev=dev), f'{prefix}.log')
        used = json.loads(pathlib.Path(f'{prefix}.json').read_text())['decisions'] if rc == 0 else worst
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{prefix}.log').unlink(missing_ok=True)
    errs = pool_run([lambda s=s: job(*s) for s in specs], a.nproc)
    return errs, cut


def cp1_specs(cand):
    s = [('s3', cand, 3, 1, x, arm, False) for x in CP1_S3 for arm in ARMS]
    s += [('s1n', cand, 1, 2, x, arm, False) for x in CP1_N for arm in ARMS]
    return s


def cp2_specs(cand):
    s = [('s3', cand, 3, 1, x, 'combo', True) for x in CP2_DEV]
    s += [('s1e', cand, 1, 1, x, 'combo', True) for x in CP2_DEV]
    s += [('s1n', cand, 1, 2, x, 'combo', True) for x in CP2_DEV]
    return s


def cmd_runner(a, cp):
    """Runner entry (fan-out, run_job.py): one lineage's checkpoint episodes (both arms in the same job, same CPU);
    budget = a third of the checkpoint hard stop. CP1: Stage 1 Normal report episodes are cut first; CP2: every
    episode is a criterion episode (worst case 48 x 20,015 = 960,720 <= 966,666)."""
    if prereg_id() is None:
        sys.exit('M85 checkpoints need the M85 preregistration in the ledger')
    if cp == 'cp2' and measurement_status('CP1') != 'succeeded':
        sys.exit('CP2 needs a passed CP1 measurement event')
    out = pathlib.Path(a.out_dir) / cp
    out.mkdir(parents=True, exist_ok=True)
    limit = (CP1_HARD_STOP if cp == 'cp1' else CP2_HARD_STOP) // 3
    bud = Budget(out / f'budget_{a.cand}.json', limit)
    specs = cp1_specs(a.cand) if cp == 'cp1' else cp2_specs(a.cand)
    errs, cut = run_episodes(a, out, bud, specs, report_only=('s1n',) if cp == 'cp1' else ())
    (pathlib.Path(a.out_dir) / f'{cp}_summary.json').write_text(json.dumps({'cand': a.cand, 'errors': errs,
                                                                           'cut_by_budget': cut}) + '\n')
    return 1 if errs else 0


def _ep(out, group, c, arm, s):
    p = out / group / c / arm / f'{s}.json'
    return json.loads(p.read_text()) if p.exists() else None


def _pool_mech(eps):
    tot = {}
    for e in eps:
        for k, v in e['mechanism'].items():
            tot[k] = tot.get(k, 0) + v
    if not tot:
        return {}
    tot['action_change_rate'] = round(tot['action_changes'] / max(1, tot['alive_pairs']), 4)
    tot['stay_share'] = round(tot['stay'] / max(1, tot['alive_decisions']), 4)
    tot['override_rate_alive'] = round(tot['alive_overrides'] / max(1, tot['alive_decisions']), 4)
    return tot


def _fatal(eps):
    f = {}
    for e in eps:
        for k, v in (e.get('fatal') or {}).items():
            if isinstance(v, int):
                f[k] = f.get(k, 0) + v
    f['laser_proximate_share'] = round((f.get('laser_proximate', 0) + f.get('both', 0)) /
                                       max(1, f.get('fatal_transitions', 0)), 4)
    return f


def _report(eps):
    return {'episodes': len(eps), 'clears': sum(int(bool(e['report']['cleared'])) for e in eps),
            'deaths': sum(int(e['report'].get('deaths', 0)) for e in eps),
            'mean_value20': round(sum(value20(e['report']) for e in eps) / max(1, len(eps)), 3),
            'mean_value10': round(sum(value10(e) for e in eps) / max(1, len(eps)), 3),
            'reach_10k': sum(1 for e in eps if int(e['decisions']) >= CAP10),
            'bombs': sum(bombs(e['report']) for e in eps), 'overrides': sum(e['overrides'] for e in eps),
            'decisions': sum(e['decisions'] for e in eps), 'fatal': _fatal(eps), 'mechanism': _pool_mech(eps),
            'death_decision_hist_2k': _death_hist(eps)}


def _death_hist(eps):
    """Report: where in the episode game-overs end (decision count bucket of 2,000) for non-clears."""
    h = {}
    for e in eps:
        if not e['report'].get('cleared') and int(e['decisions']) < CAP:
            b = int(e['decisions']) // 2000 * 2000
            h[b] = h.get(b, 0) + 1
    return {str(k): h[k] for k in sorted(h)}


def _budget(out):
    p = out / 'budget.json'
    if not p.exists():
        return {'decisions': None}
    b = json.loads(p.read_text())
    return {'decisions': sum(b['charged'].values()), 'runners': b.get('runners'), 'cut': b.get('cut')}


def cp1_compute(out_dir):
    out = pathlib.Path(out_dir) / 'cp1'
    values, s3eps, bombs_total, per_child, v10 = {}, {a: [] for a in ARMS}, 0, {}, {}
    for c in CANDS:
        values[c], v10[c] = {}, {}
        for arm in ARMS:
            eps = [_ep(out, 's3', c, arm, s) for s in CP1_S3]
            if any(e is None for e in eps):
                return {'verdict': 'INCOMPLETE', 'decisions': None}
            values[c][arm] = [value20(e['report']) for e in eps]
            v10[c][arm] = [value10(e) for e in eps]
            s3eps[arm] += eps
            bombs_total += sum(bombs(e['report']) for e in eps)
            per_child.setdefault(c, {})[arm] = _report(eps)
    normal = {}
    for c in CANDS:
        for arm in ARMS:
            eps = [e for e in (_ep(out, 's1n', c, arm, s) for s in CP1_N) if e is not None]
            bombs_total += sum(bombs(e['report']) for e in eps)
            normal.setdefault(c, {})[arm] = _report(eps) if eps else None
    rule = cp1_rule(values, bombs_total)
    _, arm10, ratio10, imp10 = arm_stats(v10)
    bud = _budget(out)
    return {'rule': rule, 'verdict': 'PASS' if rule['pass'] else 'FAIL', 'values20': values, 'values10': v10,
            'report_10k_truncated': {'arm_mean': arm10, 'ratio': arm10['combo'] / arm10['none'],
                                     'child_ratio': ratio10, 'improved': imp10},
            'stage3': {arm: _report(s3eps[arm]) for arm in ARMS}, 'stage3_per_child': per_child,
            'normal_report': normal, 'decisions': bud['decisions'], 'runners': bud.get('runners'),
            'cut_by_budget': bud.get('cut')}


def _cp1_pass(out_dir):
    r = cp1_compute(out_dir)
    return bool(r.get('rule', {}).get('pass'))


def cp2_compute(out_dir, cp1_pass):
    out = pathlib.Path(out_dir) / 'cp2'
    s3v10, s3eps, per_child, split = {}, [], {}, {}
    easy_eps, normal_eps = [], []
    for c in CANDS:
        eps = [_ep(out, 's3', c, 'combo', s) for s in CP2_DEV]
        ee = [_ep(out, 's1e', c, 'combo', s) for s in CP2_DEV]
        ne = [_ep(out, 's1n', c, 'combo', s) for s in CP2_DEV]
        if any(e is None for e in eps + ee + ne):
            return {'verdict': 'INCOMPLETE', 'decisions': None}
        s3v10[c] = [value10(e) for e in eps]
        split[c] = [value10(e) for e, s in zip(eps, CP2_DEV) if s in CP2_SPLIT]
        s3eps += eps
        easy_eps += ee
        normal_eps += ne
        per_child[c] = {'s3': _report(eps), 'easy': _report(ee), 'normal': _report(ne)}
    ref = parents_reference()
    n_clears = sum(int(bool(e['report']['cleared'])) for e in normal_eps)
    e_clears = sum(int(bool(e['report']['cleared'])) for e in easy_eps)
    rule = cp2_rule(s3v10, n_clears, e_clears, cp1_pass, ref)
    sp = sum(Fraction(sum(v), len(v)) for v in split.values()) / len(split)
    bud = _budget(out)
    return {'rule': rule, 'verdict': rule['verdict'], 'values10': s3v10,
            'split_42160_42167': {'arm_mean': sp, 'ratio_vs_s3_max': sp / ref['s3_max']},
            'stage3_report_20k': {'mean_value20_arm': sum(Fraction(sum(value20(e['report']) for e in s3eps if e['cand'] == c),
                                                                   len(CP2_DEV)) for c in CANDS) / len(CANDS),
                                  'clears': sum(int(bool(e['report']['cleared'])) for e in s3eps),
                                  'clears_per_lineage': {c: per_child[c]['s3']['clears'] for c in CANDS}},
            'stage3': _report(s3eps), 'easy_guard': _report(easy_eps), 'normal': _report(normal_eps),
            'per_lineage': per_child,
            'bombs': sum(bombs(e['report']) for e in s3eps + easy_eps + normal_eps),
            'decisions': bud['decisions'], 'runners': bud.get('runners'), 'cut_by_budget': bud.get('cut')}


def cmd_collect(a):
    """Copy the committed runner outputs of job <job_id> (manifests checked) into the evidence dir and compute."""
    import shutil
    cp = a.cp
    res_root = pathlib.Path(a.results_dir) / a.job_id
    out = pathlib.Path(a.out_dir) / cp
    charged, jobs, runners, cut = {}, [], {}, []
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
        summ = d / f'{cp}_summary.json'
        if summ.exists():
            cut += json.loads(summ.read_text()).get('cut_by_budget', [])
        rj = json.loads((d / 'runner_job.json').read_text())
        runners[d.name] = {'cpu': rj['cpu']['model_name'], 'run': rj['run'].get('GITHUB_RUN_ID'), 'rc': rj['rc'],
                           'wall_s': rj['wall_s']}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'budget.json').write_text(json.dumps({'charged': charged, 'jobs': jobs, 'runners': runners, 'cut': cut},
                                                indent=1, sort_keys=True) + '\n')
    res = cp1_compute(a.out_dir) if cp == 'cp1' else cp2_compute(a.out_dir, _cp1_pass(a.out_dir))
    (out / f'{cp}.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'decisions')}, default=str))
    if 'rule' in res:
        print(json.dumps(res['rule'], default=str, indent=1))
    return 0


def cmd_checks(a):
    """Step 0 (local, before the preregistration): pins, model sha256, seed scan, NONE identity vs M75's committed V
    episode, COMBO pipeline episode on the check seed (guard-row consistency + offline replay of the pure rule)."""
    check_pin()
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': pins(), 'pin_ok': True, 'seed_scan': seed_scan85(),
           'models': {c: {'sha256': sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in CANDS},
           'parents_reference': {k: str(v) for k, v in parents_reference().items()}}
    res['models_ok'] = all(v['sha256'] == v['committed'] for v in res['models'].values())
    bud = Budget(out / 'budget.json', CHECKS_LIMIT)
    # (b) identity: M85's NONE harness = M75's committed V episode (M75 val harness, 10k cap)
    c, s = IDENTITY
    pre = out / 'identity' / f'{c}_{s}'
    if not pathlib.Path(f'{pre}.json').exists():
        if not bud.reserve('identity', CAP10 + EP_SLACK):
            sys.exit('checks budget')
        pre.parent.mkdir(parents=True, exist_ok=True)
        rc, wall = _run(episode_cmd(a, c, 3, s, 'none', pre, identity=True), f'{pre}.log')
        used = json.loads(pathlib.Path(f'{pre}.json').read_text())['decisions'] if rc == 0 else CAP10 + EP_SLACK
        bud.settle('identity', used, {'job': 'identity', 'rc': rc, 'wall_s': wall})
        if rc != 0:
            sys.exit(f'identity episode rc {rc}')
    ref = M75_DIR / c / 'val_phase107' / f's3_{s}'
    mine = json.loads(pathlib.Path(f'{pre}.json').read_text())
    theirs = read_gz(f'{ref}.report.jsonl.gz')[0]
    ref_actions = [r['movement_action'] for r in read_gz(f'{ref}.trace.jsonl.gz')]
    my_actions = [r[0] for r in read_gz(f'{pre}.trace.jsonl.gz')]
    res['identity'] = {'episode': [c, s], 'actions_equal': my_actions == ref_actions,
                       'digest_equal': str(mine['report'].get('digest')) == str(theirs.get('digest')),
                       'alive_frames': [mine['report']['alive_frames'], theirs['alive_frames']],
                       'decisions': [mine['decisions'], len(ref_actions)]}
    res['identity']['pass'] = bool(res['identity']['actions_equal'] and res['identity']['digest_equal']
                                   and res['identity']['alive_frames'][0] == res['identity']['alive_frames'][1])
    # (c) COMBO pipeline episode (check seed, Stage 3 Easy, 20k cap, lineage 48500)
    c2 = CANDS[0]
    pre2 = out / 'pipeline' / f'{c2}_{CHECK_SEED}_combo'
    if not pathlib.Path(f'{pre2}.json').exists():
        if not bud.reserve('pipeline', CAP + EP_SLACK):
            sys.exit('checks budget')
        pre2.parent.mkdir(parents=True, exist_ok=True)
        rc, wall = _run(episode_cmd(a, c2, 3, CHECK_SEED, 'combo', pre2, fixture=True), f'{pre2}.log')
        used = json.loads(pathlib.Path(f'{pre2}.json').read_text())['decisions'] if rc == 0 else CAP + EP_SLACK
        bud.settle('pipeline', used, {'job': 'pipeline', 'rc': rc, 'wall_s': wall})
        if rc != 0:
            sys.exit(f'pipeline episode rc {rc}')
    ep = json.loads(pathlib.Path(f'{pre2}.json').read_text())
    rows = read_gz(f'{pre2}.shield.jsonl.gz')
    trace = read_gz(f'{pre2}.trace.jsonl.gz')
    fx = read_gz(f'{pre2}.fixture.jsonl.gz')
    over = [f for f in fx if f['a'] != f['chosen']]
    fixture = over[:300] + [f for f in fx if f['a'] == f['chosen']][:300]
    write_gz(out / 'fixture_combo.jsonl.gz', fixture)
    pathlib.Path(f'{pre2}.fixture.jsonl.gz').unlink(missing_ok=True)
    res['pipeline'] = {k: ep[k] for k in ('cand', 'seed', 'decisions', 'overrides', 'fatal', 'mechanism', 'guard_rows')}
    res['pipeline'].update(cleared=ep['report']['cleared'], alive=ep['report']['alive_frames'],
                           deaths=ep['report']['deaths'], value20=value20(ep['report']), bombs=bombs(ep['report']),
                           trace_matches_guard=[t[0] for t in trace] == [r[1] for r in rows]
                           and [t[1] for t in trace] == [r[0] for r in rows])
    res['fixture'] = {'rows': len(fixture), 'override_rows': sum(1 for f in fixture if f['a'] != f['chosen']),
                      'reproduced': sum(1 for f in fixture if shield_replay(f) == f['a'])}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    res['pass'] = bool(res['pin_ok'] and res['models_ok'] and res['seed_scan']['free'] and res['identity']['pass']
                       and ep['guard_rows']['pass'] and res['pipeline']['trace_matches_guard']
                       and res['fixture']['reproduced'] == res['fixture']['rows'] and res['pipeline']['bombs'] == 0)
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps(res, indent=1, default=str))
    return 0 if res['pass'] else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('episode')
    for k in ('library', 'resource-path', 'cand', 'model', 'arm', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--stage', type=int, required=True)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--difficulty', type=int, default=None)
    for k in ('dev', 'identity', 'fixture'):
        s.add_argument(f'--{k}', action='store_true')
    for name in ('m85-cp1', 'm85-cp2'):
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
    s.add_argument('--results-dir', default=str(HERE / 'fanout' / 'results'))
    s = sub.add_parser('recompute')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode == 'recompute':
        r = {}
        if (pathlib.Path(a.out_dir) / 'cp1').exists():
            r['cp1'] = cp1_compute(a.out_dir)
        if (pathlib.Path(a.out_dir) / 'cp2').exists():
            r['cp2'] = cp2_compute(a.out_dir, _cp1_pass(a.out_dir))
        print(json.dumps(r, default=str, indent=1))
        return 0
    if a.mode in ('m85-cp1', 'm85-cp2'):
        return cmd_runner(a, a.mode[-3:])
    return {'episode': cmd_episode, 'checks': cmd_checks, 'collect': cmd_collect}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
