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
CP3 (<= 2.6M): dev eval 42152-42167, SHIELD -- see the preregistration (not run without an unambiguous CP2 pass).
Run 2 (supervisor Cycle 50, brief 2026-12-09-e, G6 rule 3): continued after the CP1 first miss, criteria unchanged; CP3
split added by the supervisor (h* was chosen on states from dev seeds 42152-42159): SUPPORTED additionally needs the
Stage 3 SHIELD arm mean on the untouched dev seeds 42160-42167 >= 1.00 x the M63 E28r arm mean on those 8 seeds
(recomputed from M63's committed per-seed results: 20,879 / 3 = 6,959.667). Mechanism adds freeze / jitter
(action-change rate, stay share) SHIELD vs NONE and overrides followed by a hit within 60 decisions (report only).

Modes: cp1-episode / episode (native children); checks / cp1 / cp2 / cp3 / recompute (orchestration).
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
# ---- CP3 (run 2; written before any CP2 / CP3 episode of run 2)
CP3_DEV = list(range(42152, 42168))            # dev seeds, final eval only (preregistered CP3)
CP3_SPLIT = list(range(42160, 42168))          # supervisor split: untouched by CP1's h selection
M63_SPLIT_ARM_MEAN = Fraction(20879, 3)        # M63 E28r arm mean on 42160-42167 (recomputed: m63_split_arm_mean())
CP3_S3_RATIO = Fraction(108, 100)              # SUPPORTED: S3 arm mean >= 1.08 x M63 S16 = 7,295.37732
CP3_EASY_MIN_CLEARS, CP3_EASY_MAX_DEATHS = 47, 24
NORMAL_REF_CLEARS, NORMAL_REF_DEATHS = (29, 48), 94   # Stage 1 Normal report reference (brief)
STAY = 0                                       # movement action 0 = stay
HIT_WINDOW = 60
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


def trace_mechanism(trace, window=HIT_WINDOW):
    """Report-only mechanism of one episode trace (rows [action, action_before_guard, override, pre_alive, post_alive,
    pre_deaths]): alive decisions, action changes between consecutive alive decisions, stay share, fatal transitions
    (pre alive -> post not alive), overrides followed by a fatal transition within `window` decisions."""
    alive = [i for i, r in enumerate(trace) if r[3]]
    changes = sum(1 for i, j in zip(alive, alive[1:]) if j == i + 1 and trace[j][0] != trace[i][0])
    pairs = sum(1 for i, j in zip(alive, alive[1:]) if j == i + 1)
    hits = [i for i, r in enumerate(trace) if r[3] and not r[4]]
    ov = [i for i, r in enumerate(trace) if r[2]]
    ov_hit = sum(1 for i in ov if any(i <= h < i + window for h in hits))
    return {'alive_decisions': len(alive), 'action_changes': changes, 'alive_pairs': pairs,
            'stay': sum(1 for i in alive if trace[i][0] == STAY), 'hits': len(hits), 'overrides': len(ov),
            'overrides_then_hit_60': ov_hit}


def m63_split_arm_mean(seeds=CP3_SPLIT):
    """M63 E28r arm mean of the Stage 3 episode value on `seeds`, from M63's committed result.json per-seed rows."""
    d = json.loads((M63_DIR / 'result.json').read_text())
    means = []
    for c in E28R:
        ch = {r['seed']: (S3_CAP if r.get('truncated') else r['alive']) for r in d['candidates'][c]['eval_stage3']['per_seed']}
        means.append(Fraction(sum(ch[s] for s in seeds), len(seeds)))
    return sum(means) / len(means)


def cp3_rule(s3, split, easy, cp2_arm_ratio):
    """s3: {child: [16 dev values]}; split: {child: [8 values on 42160-42167]}; easy: {'clears', 'deaths', 'episodes'};
    cp2_arm_ratio: CP2 SHIELD / NONE. SUPPORTED iff S3 arm mean >= 1.08 x 6,754.979 AND Easy clears >= 47/48 with deaths
    <= 24 AND split arm mean >= 1.00 x M63 split arm mean (supervisor addendum). FALSIFIED iff CP2 or CP3 Stage 3 <
    1.00x (CP2: SHIELD / NONE; CP3: vs M63 S16 arm mean). Else INDETERMINATE."""
    arm = sum(Fraction(sum(v), len(v)) for v in s3.values()) / len(s3)
    sp = sum(Fraction(sum(v), len(v)) for v in split.values()) / len(split)
    c = {'s3_ratio': arm >= CP3_S3_RATIO * M63_S16_ARM_MEAN,
         'easy_clears': easy['clears'] >= CP3_EASY_MIN_CLEARS, 'easy_deaths': easy['deaths'] <= CP3_EASY_MAX_DEATHS,
         'split': sp >= M63_SPLIT_ARM_MEAN}
    falsified = Fraction(cp2_arm_ratio) < 1 or arm < M63_S16_ARM_MEAN
    verdict = 'SUPPORTED' if all(c.values()) and not falsified else ('FALSIFIED' if falsified else 'INDETERMINATE')
    return {'conditions': c, 'verdict': verdict, 's3_arm_mean': arm, 's3_ratio_vs_m63': arm / M63_S16_ARM_MEAN,
            'split_arm_mean': sp, 'split_ratio_vs_m63': sp / M63_SPLIT_ARM_MEAN, 'easy': easy,
            'falsified_by': {'cp2': Fraction(cp2_arm_ratio) < 1, 'cp3_s3': arm < M63_S16_ARM_MEAN}}


def prereg_id():
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            e = json.loads(line)
            if e.get('kind') == 'experiment_plan' and PREREG_MARK in json.dumps(e) and TASK_ID in e.get('intervention', ''):
                return e['event_id']
    return None


def addendum_id():
    """The run-2 experiment_plan addendum (supervisor Cycle 50 continuation + CP3 split), parent = the prereg."""
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            e = json.loads(line)
            if (e.get('kind') == 'experiment_plan' and 'M81 addendum' in e.get('intervention', '')
                    and prereg_id() in e.get('parent_ids', [])):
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
    if seed in SEALED:
        sys.exit('sealed seed')
    if not (BLOCK[0] <= seed <= BLOCK[1] or (getattr(a, 'cp3', False) and seed in CP3_DEV and a.arm == 'shield')):
        sys.exit('M81 episodes: lane-B block 115000-115999 (dev seeds only as CP3 SHIELD episodes)')
    if a.cand not in E28R or sha256(a.model) != committed_sha(M63_DIR / 'SHA256SUMS', f'{a.cand}/model.pt'):
        sys.exit('model sha256 mismatch')
    cap = S3_CAP if a.stage == 3 else S1_CAP
    diff = int(a.difficulty) if getattr(a, 'difficulty', None) else (1 if a.stage == 3 else 2)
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
            'mechanism': mech,
            'mechanism_run2': mechanism_report({(f's{st}', c, arm): [out / f's{st}' / c / arm / str(x) for x in seeds]
                                                for st, seeds in ((3, CP2_S3), (1, CP2_N)) for c in E28R
                                                for arm in ('none', 'shield')}),
            'decisions': sum(bud['charged'].values())}


def mechanism_report(groups):
    """Report-only (run 2): groups = {(stage_key, child, arm): [episode path prefixes]} -> per group sums of
    trace_mechanism + M54 fatal classes, with action-change rate (consecutive alive decisions) and stay share."""
    rep = {}
    for (sk, c, arm), prefixes in groups.items():
        tot, fat = {}, {}
        for prefix in prefixes:
            e, t = pathlib.Path(f'{prefix}.json'), pathlib.Path(f'{prefix}.trace.jsonl.gz')
            if not e.exists() or not t.exists():
                continue
            for k, v in trace_mechanism(read_gz(t)).items():
                tot[k] = tot.get(k, 0) + v
            for k, v in (json.loads(e.read_text()).get('fatal') or {}).items():
                if isinstance(v, int):
                    fat[k] = fat.get(k, 0) + v
        if tot:
            tot['action_change_rate'] = round(tot['action_changes'] / max(1, tot['alive_pairs']), 4)
            tot['stay_share'] = round(tot['stay'] / max(1, tot['alive_decisions']), 4)
            tot['fatal_classes'] = fat
            rep.setdefault(sk, {}).setdefault(c, {})[arm] = tot
    return rep


def _cp3_jobs(a, out, bud, h, cands):
    jobs = [(stage, diff, c, s) for stage, diff in ((3, 1), (1, 1), (1, 2)) for c in cands for s in CP3_DEV]

    def job(stage, diff, c, s):
        key = f's{stage}d{diff}_{c}_{s}'
        prefix = out / f's{stage}d{diff}' / c / 'shield' / str(s)
        if pathlib.Path(f'{prefix}.json').exists():
            return
        worst = (S3_CAP if stage == 3 else S1_CAP) + EP_SLACK
        if not bud.reserve(key, worst):
            raise RuntimeError('CP3 hard stop')
        prefix.parent.mkdir(parents=True, exist_ok=True)
        rc, wall = _run(ME + ['episode', *_lib(a), '--cand', c, '--model', str(M63_DIR / c / 'model.pt'),
                              '--stage', str(stage), '--difficulty', str(diff), '--seed', str(s), '--arm', 'shield',
                              '--h', str(h), '--cp3', '--out-prefix', str(prefix)], f'{prefix}.log')
        used = json.loads(pathlib.Path(f'{prefix}.json').read_text())['decisions'] if rc == 0 else worst
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{prefix}.log').unlink(missing_ok=True)
    return pool_run([lambda j=j: job(*j) for j in jobs], a.nproc)


def _cp3_gate():
    cp2 = cp2_compute(OUT_DIR)
    if cp2.get('verdict') != 'PASS' or not cp2['rule'].get('unambiguous_pass'):
        sys.exit('CP3 needs an unambiguous CP2 pass')
    return int(json.loads((OUT_DIR / 'cp1' / 'cp1.json').read_text())['h_star'])


def cmd_cp3(a):
    """CP3 dev eval, SHIELD(h*) only: Stage 3 Easy 10k + Stage 1 Easy 20k guard + Stage 1 Normal 20k report on dev
    seeds 42152-42167, 3 E28r children. Fail closed unless CP2 passed unambiguously."""
    h = _cp3_gate()
    out = pathlib.Path(a.out_dir) / 'cp3'
    out.mkdir(parents=True, exist_ok=True)
    errs = _cp3_jobs(a, out, Budget(out / 'budget.json', CP3_BUDGET), h, E28R)
    res = cp3_compute(a.out_dir)
    res['errors'] = errs
    (out / 'cp3.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('verdict', 'decisions')}, default=str))
    return 0


CP3_JOB = 'm81-cp3-20261209'


def cmd_runner_cp3(a):
    """Runner entry (fan-out, run_job.py): one child's 48 CP3 SHIELD episodes (same episode code); budget = a third of
    the CP3 line; CPU vendor recorded by run_job.py."""
    h = _cp3_gate()
    out = pathlib.Path(a.out_dir) / 'cp3'
    out.mkdir(parents=True, exist_ok=True)
    errs = _cp3_jobs(a, out, Budget(out / f'budget_{a.cand}.json', CP3_BUDGET // 3), h, [a.cand])
    (pathlib.Path(a.out_dir) / 'cp3_summary.json').write_text(json.dumps({'cand': a.cand, 'errors': errs}) + '\n')
    return 1 if errs else 0


def cmd_cp3_collect(a):
    """Copy the committed runner CP3 outputs (manifests checked) into the evidence dir and compute CP3."""
    import shutil
    res_root = pathlib.Path(a.results_dir) / CP3_JOB
    out = pathlib.Path(a.out_dir) / 'cp3'
    charged, jobs, runners = {}, [], {}
    for d in sorted(res_root.iterdir()):
        for line in (d / 'SHA256SUMS').read_text().splitlines():
            hsh, _, rel = line.partition('  ')
            if sha256(d / rel) != hsh:
                sys.exit(f'manifest mismatch {d}/{rel}')
        src = d / 'cp3'
        for f in src.rglob('*'):
            if f.is_file() and not f.name.startswith('budget_'):
                dst = out / f.relative_to(src)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, dst)
        for b in src.glob('budget_*.json'):
            m = json.loads(b.read_text())
            charged.update(m['charged'])
            jobs += m['jobs']
        rj = json.loads((d / 'runner_job.json').read_text())
        runners[d.name] = {'cpu': rj['cpu']['model_name'], 'run': rj['run'].get('GITHUB_RUN_ID'), 'rc': rj['rc']}
    (out / 'budget.json').write_text(json.dumps({'charged': charged, 'jobs': jobs, 'runners': runners}, indent=1,
                                                sort_keys=True) + '\n')
    res = cp3_compute(a.out_dir)
    res['runners'] = runners
    (out / 'cp3.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('verdict', 'decisions')}, default=str))
    return 0


def cp3_compute(out_dir):
    out = pathlib.Path(out_dir) / 'cp3'

    def ep(sd, c, s):
        p = out / sd / c / 'shield' / f'{s}.json'
        return json.loads(p.read_text()) if p.exists() else None
    s3, split, easy, normal, bombs_total = {}, {}, {'clears': 0, 'deaths': 0, 'episodes': 0}, {}, 0
    for c in E28R:
        e3 = [ep('s3d1', c, s) for s in CP3_DEV]
        ee = [ep('s1d1', c, s) for s in CP3_DEV]
        en = [ep('s1d2', c, s) for s in CP3_DEV]
        if any(e is None for e in e3 + ee + en):
            return {'verdict': 'INCOMPLETE', 'decisions': None}
        s3[c] = [episode_value(e['report']) for e in e3]
        split[c] = [episode_value(e['report']) for e in e3 if e['seed'] in CP3_SPLIT]
        easy['clears'] += sum(int(bool(e['report']['cleared'])) for e in ee)
        easy['deaths'] += sum(int(e['report'].get('deaths', 0)) for e in ee)
        easy['episodes'] += len(ee)
        normal[c] = {'clears': sum(int(bool(e['report']['cleared'])) for e in en),
                     'deaths': sum(int(e['report'].get('deaths', 0)) for e in en)}
        bombs_total += sum(bombs(e['report']) for e in e3 + ee + en)
    cp2 = cp2_compute(out_dir)
    rule = cp3_rule(s3, split, easy, cp2['rule']['arm_ratio'])
    bud = json.loads((out / 'budget.json').read_text()) if (out / 'budget.json').exists() else {'charged': {}}
    return {'rule': rule, 'verdict': rule['verdict'], 'values_s3': s3, 'normal_report': normal,
            'normal_reference': {'clears': NORMAL_REF_CLEARS, 'deaths': NORMAL_REF_DEATHS}, 'bombs': bombs_total,
            'm63_split_arm_mean_recomputed': m63_split_arm_mean(),
            'mechanism': mechanism_report({(sd, c, 'shield'): [out / sd / c / 'shield' / str(x) for x in CP3_DEV]
                                           for sd in ('s3d1', 's1d1', 's1d2') for c in E28R}),
            'decisions': sum(bud['charged'].values())}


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
    s.add_argument('--difficulty', type=int, default=None)
    s.add_argument('--cp3', action='store_true')
    s = sub.add_parser('m81-cp3')
    for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'cand'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s.add_argument('--label-procs', type=int, default=1)
    s = sub.add_parser('cp3-collect')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--results-dir', default=str(HERE / 'fanout' / 'results'))
    for name in ('cp1', 'cp2', 'cp3'):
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
        if (pathlib.Path(a.out_dir) / 'cp3').exists():
            r['cp3'] = cp3_compute(a.out_dir)
        print(json.dumps(r, default=str, indent=1))
        return 0
    if a.mode in ('cp1', 'cp2', 'cp3', 'm81-cp3') and prereg_id() is None:
        sys.exit('M81 checkpoints need the M81 preregistration in the ledger')
    if a.mode in ('cp2', 'cp3', 'm81-cp3') and addendum_id() is None:
        sys.exit('M81 run 2 needs the Cycle 50 experiment_plan addendum in the ledger')
    return {'cp1-episode': cmd_cp1_episode, 'episode': cmd_episode, 'cp1': cmd_cp1, 'cp2': cmd_cp2,
            'cp3': cmd_cp3,
            'm81-cp3': cmd_runner_cp3, 'cp3-collect': cmd_cp3_collect}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
