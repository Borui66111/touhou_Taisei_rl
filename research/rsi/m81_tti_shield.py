#!/usr/bin/env python3
"""M81 (G6 LONG, lane B): test-time TTI shield on the student's own observation.

Brief claude/taisei-rsi-worker-brief-20261209-d.md task M81 (rank 3, supervisor Cycle 48).
H81: Stage 3 deaths are dodge errors, not traps (M59). A fixed reflex layer that uses only the policy's own TSKILL3
per-action first-hit predictions (the TSKILL3 v1 block the E24 / E28r children consume) -- override the student's
action with the action of latest predicted first hit when the chosen action's predicted first hit is <= h frames and
some action predicts none within h (ties: student's logit order; wall mask kept) -- cuts Stage 3 hits without
hurting Stage 1. The shield itself is research/rsi/tti_shield.py (pure; imports only `math`).

Step 0 (fail closed): the shield reads only the observation vector given to the policy and the policy's own masked
logits / chosen action (no get_state, no fork, no oracle, no environment object) -- test_m81_tti_shield.py checks the
module by AST and with poisoned inputs; at run time the harness (`ShieldGuard`) captures the exact input tensor the
network consumed and its output logits through a read-only model wrapper, applies the deployed wall mask exactly as
torch_ppo.evaluate does, asserts that the policy's argmax equals the action evaluate chose, and only then calls
tti_shield.shield_action(x, masked_logits, chosen, h).

CP1 (offline, <= 0.4M): M59's committed Stage 3 Easy student hit states (M54 E24 children e24_s3cur_of_<p>, dev seeds
42152-42159 replayed only, k = 1 / 15 / 60, per-hit safe sets from M59's per_hit.jsonl.gz) + 400 random alive states
from M59's committed student episodes (numpy default_rng(8100) over the sorted pool of (candidate, seed, decision)
with pre-state alive). Every planned state is reached by replaying the committed trace (pre / post rows checked, M57
replay), the student is the committed M54 model (sha256-checked), and its argmax must equal the committed executed
action at every planned state (fail closed). h* = argmax over h in {8, 15, 30} of the shield-safe count at k = 15
among h with override rate on the random alive states <= 15 % (ties -> the smaller h). PASS iff at h*: shield-safe
share at k = 15 >= executed share + 0.15 (absolute), shield-safe share at k = 1 and k = 60 >= executed share there, and
override rate <= 15 %.
CP2 (<= 2.0M): Stage 3 Easy (10k cap) on fresh 115000-115015, the 3 M63 E28r children, SHIELD(h*) vs NONE on the same
seeds through torch_ppo.evaluate (the M54 / M61 episode harness: wall mask on, deterministic argmax, skills NONE,
reward preset v2.1 report-only, TSKILL3 v1 installed by m54._install) with movement_guard = the shield (SHIELD) or
none (NONE); report-only Stage 1 Normal (20k) on 115100-115107 both arms. PASS iff SHIELD arm-mean alive >=
1.08 x NONE, >= 2/3 children improve, no child < 0.97 x, Bombs 0. Episode value = alive frames, a 10k truncation counts
10,000 (m61.episode_value).
CP3 (<= 2.6M): dev eval 42152-42167, SHIELD -- see the preregistration (not run without a passed CP2).

Modes: cp1-episode / episode (native children); checks / cp1 / cp2 / recompute (orchestration).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import threading
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
import tti_shield  # noqa: E402  (pure)
import m57_death_anatomy as m57  # noqa: E402  (pure at import)

TASK_ID = 'M81'
PREREG_MARK = 'M81 preregistration'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm81_tti_shield_20261209'
M59_DIR = HERE / 'evidence' / 'm59_stage3_death_anatomy_20261201'
M54_DIR = HERE / 'evidence' / 'm54_stage3_curriculum_20261201'
M63_DIR = HERE / 'evidence' / 'm63_e28r_replicate_20261203'
PARENTS = [48500, 48600, 48700]
E24 = [f'e24_s3cur_of_{p}' for p in PARENTS]
E28R = [f'e28r_s3ppo_of_{p}' for p in PARENTS]
DEV_SEEDS_M59 = list(range(42152, 42160))     # M59's committed episodes (replay only)
SEALED = set(range(43000, 43100))
OFFSETS = (1, 15, 60)
H_CHOICES = tti_shield.H_CHOICES
N_ALIVE, ALIVE_RNG = 400, 8100
MAX_OVERRIDE = Fraction(15, 100)
MARGIN_K15 = Fraction(15, 100)
CP2_S3 = list(range(115000, 115016))
CP2_N = list(range(115100, 115108))
CHECK_SEED = 115500
BLOCK = (115000, 115999)
S3_CAP, S1_CAP, EP_SLACK = 10_000, 20_000, 15
CP2_RATIO, CP2_FLOOR, CP2_MIN_IMPROVED = Fraction(108, 100), Fraction(97, 100), 2
CP1_HARD_STOP, CP2_HARD_STOP, CP3_BUDGET, M81_BUDGET = 400_000, 2_000_000, 2_600_000, 5_000_000
M63_S16_ARM_MEAN = Fraction(6754979, 1000)    # brief: M63 S16 arm mean 6,754.979
UNAMBIGUOUS_REL = Fraction(2, 100)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
read_gz, write_gz, sha256 = m57.read_gz, m57.write_gz, m57.sha256


# ------------------------------------------------------------------ pure: plans and rules
def committed_sha(sums, rel):
    for line in pathlib.Path(sums).read_text().splitlines():
        d, _, r = line.partition('  ')
        if r.strip() == rel:
            return d
    raise KeyError(rel)


def m59_trace(cand, seed):
    return M54_DIR / cand / 'eval_s3' / f's3_{seed}.trace.jsonl.gz'


def student_hits():
    """M59's per-hit rows of the student candidates (72 hits; safe[k] None where k was skipped)."""
    return [r for r in read_gz(M59_DIR / 'per_hit.jsonl.gz') if r['cand'] in E24]


def alive_pool():
    pool = []
    for c in E24:
        for s in DEV_SEEDS_M59:
            rows = read_gz(m59_trace(c, s))
            pool += [(c, s, i) for i, r in enumerate(rows) if r['pre']['alive']]
    return sorted(pool)


def alive_sample(pool=None, n=N_ALIVE, seed=ALIVE_RNG):
    import numpy as np
    pool = alive_pool() if pool is None else pool
    idx = np.random.default_rng(seed).choice(len(pool), size=n, replace=False)
    return sorted(pool[int(i)] for i in idx)


def cp1_plan(hits=None, sample=None):
    """{(cand, seed): sorted decision indices to record}: hit states s = hit - k (k not skipped) + the alive sample."""
    hits = student_hits() if hits is None else hits
    sample = alive_sample() if sample is None else sample
    plan = {}
    for r in hits:
        for k in OFFSETS:
            if r['safe'].get(str(k)) is not None:
                plan.setdefault((r['cand'], r['seed']), set()).add(r['hit'] - k)
    for c, s, i in sample:
        plan.setdefault((c, s), set()).add(i)
    return {key: sorted(v) for key, v in sorted(plan.items())}


def cp1_cost(plan):
    return sum(max(v) + 1 for v in plan.values())


def count_rule(n_ok, n, threshold_share):
    """count >= threshold_share * n, exact."""
    return Fraction(n_ok) >= Fraction(threshold_share) * n


def cp1_eval(hits, sample, states, h):
    """Shield-safe / executed counts at k = 1/15/60 and the override rate on the alive sample at horizon h.
    states: {(cand, seed, i): {'x_tti': [...18], 'masked_logits': [...], 'chosen': a}} (recorded in replay)."""
    def shield(key):
        st = states[key]
        x = [0.0] * tti_shield.TTI_OFFSET + list(st['x_tti'])
        lg = [float('-inf') if v is None else v for v in st['masked_logits']]
        return tti_shield.shield_action(x, lg, st['chosen'], h)
    out = {}
    for k in OFFSETS:
        n = ex = sh = ov = 0
        for r in hits:
            safe = r['safe'].get(str(k))
            if safe is None:
                continue
            key = (r['cand'], r['seed'], r['hit'] - k)
            a, o, _ = shield(key)
            if states[key]['chosen'] != r['executed'][str(k)]:
                raise RuntimeError(f'student argmax != committed executed action at {key}')
            n += 1
            ex += int(r['executed'][str(k)] in safe)
            sh += int(a in safe)
            ov += int(o)
        out[str(k)] = {'n': n, 'executed_safe': ex, 'shield_safe': sh, 'overrides': ov}
    ovr = sum(int(shield(tuple(s))[1]) for s in sample)
    out['alive'] = {'n': len(sample), 'overrides': ovr}
    return out


def cp1_select(per_h):
    """h* = argmax shield-safe count at k = 15 among h with override rate <= 15 % (ties -> smaller h); None if none."""
    ok = [h for h in H_CHOICES if Fraction(per_h[h]['alive']['overrides'], per_h[h]['alive']['n']) <= MAX_OVERRIDE]
    if not ok:
        return None
    return sorted(ok, key=lambda h: (-per_h[h]['15']['shield_safe'], h))[0]


def cp1_rule(r):
    """CP1 at h*: shield-safe share at k = 15 >= executed share + 0.15; >= executed share at k = 1 and 60; override
    rate <= 15 %. Unambiguous = every condition clears by >= 1 count (integer counts, brief G7 rule)."""
    k1, k15, k60, al = r['1'], r['15'], r['60'], r['alive']
    need15 = Fraction(k15['executed_safe']) + MARGIN_K15 * k15['n']
    c = {'k15_margin': Fraction(k15['shield_safe']) >= need15,
         'k1_not_lower': k1['shield_safe'] >= k1['executed_safe'],
         'k60_not_lower': k60['shield_safe'] >= k60['executed_safe'],
         'override_rate': Fraction(al['overrides'], al['n']) <= MAX_OVERRIDE}
    un = {'k15_margin': Fraction(k15['shield_safe']) >= need15 + 1,
          'k1_not_lower': k1['shield_safe'] >= k1['executed_safe'] + 1,
          'k60_not_lower': k60['shield_safe'] >= k60['executed_safe'] + 1,
          'override_rate': Fraction(al['overrides'] + 1, al['n']) <= MAX_OVERRIDE}
    ok = all(c.values())
    return {'conditions': c, 'pass': bool(ok), 'unambiguous_by_condition': un,
            'unambiguous_pass': bool(ok and all(un.values())),
            'shares': {k: (Fraction(r[k]['shield_safe'], r[k]['n']), Fraction(r[k]['executed_safe'], r[k]['n']))
                       for k in ('1', '15', '60')},
            'override_rate': Fraction(al['overrides'], al['n'])}


def episode_value(rep):
    """m61.episode_value on evaluate's report (m54 maps alive = alive_frames): alive frames; a truncation at the 10k cap
    counts 10,000."""
    return S3_CAP if rep.get('truncated') else int(rep['alive_frames'])


def bombs(rep):
    """Bomb evidence of one evaluate report (must be 0): attempts + confirmed uses + bombs_used."""
    return int(rep.get('bomb_attempts') or 0) + int(rep.get('bomb_uses_confirmed') or 0) + int(rep.get('bombs_used') or 0)


def cp2_rule(values):
    """values: {child: {'none': [16 values], 'shield': [16 values], 'bombs': int}}. CP2 (brief): SHIELD arm-mean alive
    >= 1.08 x NONE; >= 2/3 children improve; no child < 0.97 x; Bombs 0."""
    means = {c: {arm: Fraction(sum(v[arm]), len(v[arm])) for arm in ('none', 'shield')} for c, v in values.items()}
    arm = {a: sum(m[a] for m in means.values()) / len(means) for a in ('none', 'shield')}
    ratio = {c: m['shield'] / m['none'] for c, m in means.items()}
    bombs = sum(v.get('bombs', 0) for v in values.values())
    improved = sum(1 for c in ratio if ratio[c] > 1)
    c = {'arm_ratio': arm['shield'] >= CP2_RATIO * arm['none'], 'improved': improved >= CP2_MIN_IMPROVED,
         'floor': all(r >= CP2_FLOOR for r in ratio.values()), 'bombs': bombs == 0}
    un = {'arm_ratio': arm['shield'] > CP2_RATIO * arm['none'] * (1 + UNAMBIGUOUS_REL),
          'improved': improved >= CP2_MIN_IMPROVED + 1,
          'floor': all(r > CP2_FLOOR * (1 + UNAMBIGUOUS_REL) for r in ratio.values()), 'bombs': bombs == 0}
    ok = all(c.values())
    return {'conditions': c, 'pass': bool(ok), 'unambiguous_by_condition': un,
            'unambiguous_pass': bool(ok and all(un.values())), 'arm_mean': arm,
            'arm_ratio': arm['shield'] / arm['none'], 'child_means': means, 'child_ratio': ratio,
            'improved': improved, 'bombs': bombs}


def prereg_id():
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            e = json.loads(line)
            if e.get('kind') == 'experiment_plan' and PREREG_MARK in json.dumps(e) and TASK_ID in e.get('intervention', ''):
                return e['event_id']
    return None


def seed_scan81():
    """M72 / M74 / M76 / M77 / M79 scan rule on the block 115000-115999 (evidence seed-keyed integers except this task's
    dir, ledger seed keys, used / forbidden ranges incl. lane A 104000-109999 and lane B's 110000-114999 blocks)."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    import m74_gate_teacher as m74
    import m77_laser_tti as m77
    vals, files = m72.evidence_seed_values(skip_prefix='m81_')
    evs = [json.loads(l) for l in LEDGER.read_text().splitlines()]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    blk = BLOCK
    hits = [[f, v] for f, v in vals if blk[0] <= v <= blk[1]]
    lh = [[i, v] for i, v in led if blk[0] <= v <= blk[1]]
    used = m77.used_ranges() + [(112000, 112999), (113000, 113999), (114000, 114999)]
    uo = [u for u in used if m74.overlaps(u, blk)]
    return {'block': list(blk), 'evidence_overlaps': len(hits), 'first': hits[:5], 'files_scanned': files,
            'seed_integers_scanned': len(vals), 'ledger_seed_key_hits': lh[:5], 'used_or_forbidden_overlaps': uo,
            'in_lane_b': 110000 <= blk[0] and blk[1] <= 119999, 'free': not hits and not lh and not uo}


# ------------------------------------------------------------------ run-time harness (shield guard)
class Capture:
    """Read-only forward hook on the loaded policy network (the model object itself is unchanged, so evaluate's
    isinstance / feature path is untouched): records the exact input tensor and output movement logits of the last
    forward call."""
    def __init__(self, model):
        self.model, self.x, self.logits = model, None, None
        model.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.x = inputs[0].detach().clone()
        self.logits = output[0].detach().clone()


class ShieldGuard:
    """torch_ppo.evaluate movement_guard: rebuilds the policy's masked logits exactly as evaluate does (same mask
    call), asserts the policy's argmax equals evaluate's chosen action, then calls the pure shield on (x, masked
    logits, chosen). Records one row per decision."""
    def __init__(self, cap, h):
        self.cap, self.h, self.rows = cap, h, []

    def __call__(self, obs, move):
        from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
        lg = apply_movement_mask(self.cap.logits, [movement_action_mask(obs)])
        if int(lg.argmax(dim=1).item()) != int(move):
            raise RuntimeError('guard: policy argmax != evaluate action (fail closed)')
        x = self.cap.x[0].tolist()
        a, over, info = tti_shield.shield_action(x, lg[0].tolist(), int(move), self.h)
        self.rows.append([int(move), int(a), int(over), info.get('t_chosen'), info.get('t_new')])
        return int(a)


def _single_thread():
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def cmd_episode(a):
    """One episode of an E28r child through torch_ppo.evaluate (M54 / M61 harness), arm NONE or SHIELD(h)."""
    import torch  # noqa: F401
    import m54_stage3_curriculum as m54
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig, REWARD_PRESETS
    _single_thread()
    m54._install()                                          # TSKILL3 v1 (the children's input schema)
    seed = int(a.seed)
    if seed in SEALED or not BLOCK[0] <= seed <= BLOCK[1]:
        sys.exit('M81 episodes: lane-B block 115000-115999 only')
    if a.cand not in E28R or sha256(a.model) != committed_sha(M63_DIR / 'SHA256SUMS', f'{a.cand}/model.pt'):
        sys.exit('model sha256 mismatch')
    cap = S3_CAP if a.stage == 3 else S1_CAP
    diff = 1 if a.stage == 3 else 2
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=a.stage, difficulty=diff,
                    practice=False, max_frames=cap, **REWARD_PRESETS['v2.1'])
    orig = torch_ppo.load_policy
    holder = {}

    def load(path, device):
        model, meta = orig(path, device)
        holder['cap'] = Capture(model)
        return model, meta
    guard = None
    if a.arm == 'shield':
        torch_ppo.load_policy = load
        guard = lambda obs, move: holder['g'](obs, move)   # noqa: E731
        holder['g'] = None
    trace, full = [], []
    t0 = time.time()

    def cb(r):
        trace.append([r['movement_action'], r['movement_before_guard'], int(r['movement_guard_applied']),
                      int(r['pre']['alive']), int(r['post']['alive']), int(r['pre']['deaths'])])
        full.append({'pre': r['pre'], 'post': r['post'], 'seed': r['seed'], 'action_index': r['action_index']})
    if guard is not None:
        class G:
            def __call__(self, obs, move):
                if holder['g'] is None:
                    holder['g'] = ShieldGuard(holder['cap'], int(a.h))
                return holder['g'](obs, move)
        guard = G()
    reps = torch_ppo.evaluate(cfg, a.model, episodes=1, seed=seed, sampled=False, trace_callback=cb,
                              force_skill_none=True, movement_mask=True, movement_guard=guard)
    rep = dict(reps[0])
    import m7_stage3_lasers as m7
    fatal = m7.classify_fatal(full)
    fatal.pop('events', None)
    rows = holder['g'].rows if guard is not None and holder.get('g') else []
    res = {'cand': a.cand, 'arm': a.arm, 'h': int(a.h) if a.arm == 'shield' else None, 'stage': a.stage,
           'difficulty': diff, 'seed': seed, 'cap': cap, 'report': rep, 'decisions': len(trace),
           'overrides': sum(r[2] for r in trace), 'wall_s': round(time.time() - t0, 1), 'fatal': fatal,
           'model_sha256': sha256(a.model)}
    prefix = pathlib.Path(a.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    write_gz(f'{prefix}.trace.jsonl.gz', trace)
    if rows:
        write_gz(f'{prefix}.shield.jsonl.gz', rows)
    pathlib.Path(f'{prefix}.json').write_text(json.dumps(res, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'report'}))
    sys.stdout.flush()
    os._exit(0)


def cmd_cp1_episode(a):
    """Replay one committed M59 student episode (M54 E24 child, dev seed, replay only) to the planned states and record
    the shield's inputs there: x[552:570], the student's masked logits and argmax (must equal the executed action)."""
    import torch
    from native_rl import torch_ppo
    from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
    import m59_stage3_death_anatomy as m59
    if a.seed not in DEV_SEEDS_M59 or a.cand not in E24:
        sys.exit('M59 committed student episodes only')
    rows = read_gz(m59_trace(a.cand, a.seed))
    states = [int(x) for x in a.states.split(',')]
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, seed=a.seed)
    env, _ = m59._env_and_policies(ns, a.cand, need_student=False)   # M54 eval env, TSKILL3 v1 installed
    path = M54_DIR / a.cand / 'model.pt'
    if sha256(path) != m59.committed_model_sha(a.cand):
        sys.exit('student model sha256 mismatch')
    model, _ = torch_ppo.load_policy(str(path), 'cpu')
    model.eval()
    want, out = set(states), {}

    def on_state(i, obs):
        if i not in want:
            return
        with torch.no_grad():
            x = torch.as_tensor(torch_ppo.skill_features(obs), dtype=torch.float32).unsqueeze(0)
            lg = apply_movement_mask(model(x)[0], [movement_action_mask(obs)])
        chosen = int(lg.argmax(dim=1).item())
        if chosen != int(rows[i]['movement_action']):
            raise RuntimeError(f'student argmax {chosen} != committed action at decision {i}')
        out[i] = {'x_tti': [float(v) for v in x[0, tti_shield.TTI_OFFSET:tti_shield.TTI_OFFSET + 18].tolist()],
                  'masked_logits': [None if v == float('-inf') else float(v) for v in lg[0].tolist()],
                  'chosen': chosen}
    t0 = time.time()
    with env:
        m57.replay(env, a.seed, rows, max(states), on_state)
    write_gz(a.out, [dict(out[i], cand=a.cand, seed=a.seed, i=i) for i in sorted(out)])
    print(json.dumps({'cand': a.cand, 'seed': a.seed, 'states': len(out), 'replayed': max(states) + 1,
                      'wall_s': round(time.time() - t0, 1)}))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ orchestration
class Budget:
    def __init__(self, path, limit):
        self.path, self.limit, self.lock = pathlib.Path(path), int(limit), threading.Lock()
        self.meta = json.loads(self.path.read_text()) if self.path.exists() else {'charged': {}, 'jobs': []}
        self.reserved = {}

    def total(self):
        return sum(self.meta['charged'].values()) + sum(self.reserved.values())

    def reserve(self, k, worst):
        with self.lock:
            if self.total() + worst > self.limit:
                return False
            self.reserved[k] = worst
            return True

    def settle(self, k, used, job):
        with self.lock:
            self.reserved.pop(k, None)
            self.meta['charged'][k] = int(used)
            self.meta['jobs'].append(job)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.meta, indent=1, sort_keys=True) + '\n')


def _lib(a):
    return ['--library', a.library, '--resource-path', a.resource_path]


def _run(cmd, log, timeout=7200):
    import subprocess
    t0 = time.time()
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with open(log, 'w') as f:
        try:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = -9
    return rc, round(time.time() - t0, 1)


def pool_run(jobs, n):
    import queue
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    errs = []

    def work():
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            try:
                j()
            except Exception as exc:  # noqa: BLE001
                errs.append(repr(exc))
    ts = [threading.Thread(target=work) for _ in range(max(1, n))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return errs


def cmd_cp1(a):
    out = pathlib.Path(a.out_dir) / 'cp1'
    out.mkdir(parents=True, exist_ok=True)
    hits, sample = student_hits(), alive_sample()
    plan = cp1_plan(hits, sample)
    bud = Budget(out / 'budget.json', CP1_HARD_STOP)
    (out / 'plan.json').write_text(json.dumps({'alive_sample': sample, 'episodes': [[c, s, v] for (c, s), v in plan.items()],
                                               'replay_worst': cp1_cost(plan)}, sort_keys=True) + '\n')

    def job(c, s, st):
        key, worst = f'{c}_{s}', max(st) + 1
        dst = out / 'states' / f'{c}_{s}.jsonl.gz'
        if dst.exists():
            return
        if not bud.reserve(key, worst):
            raise RuntimeError('CP1 hard stop')
        dst.parent.mkdir(parents=True, exist_ok=True)
        rc, wall = _run(ME + ['cp1-episode', *_lib(a), '--cand', c, '--seed', str(s), '--states',
                              ','.join(map(str, st)), '--out', str(dst)], out / 'states' / f'{c}_{s}.log')
        bud.settle(key, worst, {'job': key, 'rc': rc, 'wall_s': wall, 'replayed': worst})
        if rc != 0:
            raise RuntimeError(f'cp1 episode {key} rc {rc}')
    errs = pool_run([lambda c=c, s=s, st=st: job(c, s, st) for (c, s), st in plan.items()], a.nproc)
    res = cp1_compute(a.out_dir)
    res['errors'] = errs
    (out / 'cp1.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('h_star', 'verdict', 'decisions')}, default=str, indent=1))
    return 0


def cp1_compute(out_dir):
    out = pathlib.Path(out_dir) / 'cp1'
    plan = json.loads((out / 'plan.json').read_text())
    sample = [tuple(x) for x in plan['alive_sample']]
    states = {}
    for c, s, st in plan['episodes']:
        p = out / 'states' / f'{c}_{s}.jsonl.gz'
        if not p.exists():
            return {'h_star': None, 'verdict': 'INCOMPLETE', 'decisions': None}
        for r in read_gz(p):
            states[(r['cand'], r['seed'], r['i'])] = r
    hits = student_hits()
    per_h = {h: cp1_eval(hits, sample, states, h) for h in H_CHOICES}
    hs = cp1_select(per_h)
    rule = cp1_rule(per_h[hs]) if hs is not None else {'pass': False, 'unambiguous_pass': False,
                                                         'reason': 'no h with override rate <= 15 %'}
    bud = json.loads((out / 'budget.json').read_text()) if (out / 'budget.json').exists() else {'charged': {}}
    return {'per_h': {str(h): v for h, v in per_h.items()}, 'h_star': hs, 'rule': rule,
            'verdict': 'PASS' if rule['pass'] else 'FAIL', 'decisions': sum(bud['charged'].values()),
            'alive_pool_size': len(alive_pool()), 'alive_rng': ALIVE_RNG, 'n_alive': N_ALIVE}


def cmd_cp2(a):
    out = pathlib.Path(a.out_dir) / 'cp2'
    out.mkdir(parents=True, exist_ok=True)
    cp1 = json.loads((pathlib.Path(a.out_dir) / 'cp1' / 'cp1.json').read_text())
    h = int(cp1['h_star'])
    bud = Budget(out / 'budget.json', CP2_HARD_STOP)
    jobs = []
    for stage, seeds in ((3, CP2_S3), (1, CP2_N)):
        for c in E28R:
            for s in seeds:
                for arm in ('none', 'shield'):
                    jobs.append((stage, c, s, arm))

    def job(stage, c, s, arm):
        key = f's{stage}_{c}_{s}_{arm}'
        prefix = out / f's{stage}' / c / arm / str(s)
        if pathlib.Path(f'{prefix}.json').exists():
            return
        worst = (S3_CAP if stage == 3 else S1_CAP) + EP_SLACK
        if not bud.reserve(key, worst):
            raise RuntimeError('CP2 hard stop')
        prefix.parent.mkdir(parents=True, exist_ok=True)
        model = M63_DIR / c / 'model.pt'
        rc, wall = _run(ME + ['episode', *_lib(a), '--cand', c, '--model', str(model), '--stage', str(stage),
                              '--seed', str(s), '--arm', arm, '--h', str(h), '--out-prefix', str(prefix)],
                        f'{prefix}.log')
        used = json.loads(pathlib.Path(f'{prefix}.json').read_text())['decisions'] if rc == 0 else worst
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{prefix}.log').unlink(missing_ok=True)
    errs = pool_run([lambda j=j: job(*j) for j in jobs], a.nproc)
    res = cp2_compute(a.out_dir)
    res['errors'] = errs
    (out / 'cp2.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('verdict', 'decisions')}, default=str))
    return 0


def _ep(out, stage, c, arm, s):
    p = out / f's{stage}' / c / arm / f'{s}.json'
    return json.loads(p.read_text()) if p.exists() else None


def cp2_compute(out_dir):
    out = pathlib.Path(out_dir) / 'cp2'
    vals, normal, mech = {}, {}, {}
    for c in E28R:
        v = {'none': [], 'shield': [], 'bombs': 0}
        for arm in ('none', 'shield'):
            for s in CP2_S3:
                e = _ep(out, 3, c, arm, s)
                if e is None:
                    return {'verdict': 'INCOMPLETE', 'decisions': None}
                v[arm].append(episode_value(e['report']))
                v['bombs'] += bombs(e['report'])
            mech.setdefault(c, {})[arm] = {
                'deaths': sum(int(_ep(out, 3, c, arm, s)['report'].get('deaths', 0)) for s in CP2_S3),
                'overrides': sum(_ep(out, 3, c, arm, s)['overrides'] for s in CP2_S3),
                'decisions': sum(_ep(out, 3, c, arm, s)['decisions'] for s in CP2_S3)}
        vals[c] = v
        for arm in ('none', 'shield'):
            eps = [_ep(out, 1, c, arm, s) for s in CP2_N]
            normal.setdefault(c, {})[arm] = None if any(e is None for e in eps) else {
                'clears': sum(int(bool(e['report']['cleared'])) for e in eps),
                'bombs': sum(bombs(e['report']) for e in eps),
                'deaths': sum(int(e['report'].get('deaths', 0)) for e in eps),
                'overrides': sum(e['overrides'] for e in eps)}
    rule = cp2_rule(vals)
    bud = json.loads((out / 'budget.json').read_text()) if (out / 'budget.json').exists() else {'charged': {}}
    return {'rule': rule, 'verdict': 'PASS' if rule['pass'] else 'FAIL', 'values': vals, 'normal_report': normal,
            'mechanism': mech, 'decisions': sum(bud['charged'].values())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('cp1-episode')
    for k in ('library', 'resource-path', 'cand', 'states', 'out'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--seed', type=int, required=True)
    s = sub.add_parser('episode')
    for k in ('library', 'resource-path', 'cand', 'model', 'arm', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--stage', type=int, required=True)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--h', type=int, default=15)
    for name in ('cp1', 'cp2'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s = sub.add_parser('recompute')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode == 'recompute':
        r = {'cp1': cp1_compute(a.out_dir)}
        if (pathlib.Path(a.out_dir) / 'cp2').exists():
            r['cp2'] = cp2_compute(a.out_dir)
        print(json.dumps(r, default=str, indent=1))
        return 0
    if a.mode in ('cp1', 'cp2') and prereg_id() is None:
        sys.exit('M81 checkpoints need the M81 preregistration in the ledger')
    return {'cp1-episode': cmd_cp1_episode, 'episode': cmd_episode, 'cp1': cmd_cp1, 'cp2': cmd_cp2}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
