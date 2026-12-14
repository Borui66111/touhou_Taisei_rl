#!/usr/bin/env python3
"""M23 / E17: PPO v2.1 warm-started from the E8 children with a constant oracle-label auxiliary loss
(claude/taisei-rsi-worker-brief-20261129-i.md, task M23; strategy claude/taisei-rsi-strategy-ppo-v2.md §4 step 8).

Preregistration: ledger PREREGISTRATION below. Rebuilt simulator (public Taisei 5668c41b + patch), Stage 1
Easy, Reimu A, 1-frame actions, 10k-frame episode cap, skills forced NONE. One process per training run,
label job, evaluation episode and mechanism rollout; independent jobs run in parallel up to nproc.

H23: PPO v2.1 (W-1 fixed) warm-started from the E8 children with a constant auxiliary cross-entropy loss
toward hindsight-oracle labels on its own pre-hit states (teacher labels elsewhere) improves on its parent,
and beats the same PPO with an auxiliary loss toward teacher labels only.

Both arms (one candidate per E8 parent 48500 / 48600 / 48700, torch seed = parent id):
  init-from the E8 child.pt (sha256 checked), fresh Adam lr 1e-4, shared SkillActorCritic, reward
  REWARD_PRESETS['v2.1'], gamma 0.999, GAE 0.95, entropy 0.01, rollout 512, wall mask in rollout and
  update with the W-1 fix (legacy_stale_mask_obs=False), skills forced NONE, NO KL anchor, critic warm-up
  20,000 decisions (value head only; ends at the first rollout starting >= 20,000, i.e. 20,480) with E12's
  extension rule (EV of the first post-warm-up rollout < 0.2 -> warm-up and budget +20,000 once), then
  PPO_DECISIONS = 4 x 25,088 (= 4 x 49 rollouts) PPO decisions, training game seeds 47000 + k.
  Auxiliary loss: lambda_aux = 1.0 (constant, a priori), cross-entropy of the wall-masked movement logits
  toward the label buffer, one aux minibatch of 64 (uniform without replacement, own numpy Generator
  seeded with the parent id, so the PPO RNG streams are untouched) per PPO minibatch; an aux sample whose
  label is removed by that state's wall mask is excluded from the loss (counted). Buffer = every labelled
  rollout state so far (cap 200k, FIFO; never reached here).
  Label boundaries: (0) after the last critic-warm-up rollout (the policy is the frozen parent there), so
  the aux loss is active on every PPO minibatch; (1-3) after PPO phases 1-3 (every 25,088 PPO decisions).
  At each boundary all rollout states since the previous boundary get teacher labels (first argmax of
  risk_aware_scores, = E9's teacher) and enter the buffer. Phase 4's states are not labelled: no update
  follows them (written before the run). If the warm-up is extended, its end is one more boundary.
  AUX-ORACLE additionally: at each boundary, every pre-step-alive decision in the 120 decisions ending at
  a hit transition (hit_rule 'alive_drop') seen so far and not yet relabelled gets the M16 pruned oracle
  label (H = 60, K_HOLD = 8, PRUNE_TOP = 8 + stay, danger = teacher max < -1, non-danger keeps the teacher
  label), forking from a replay of the training episode in a separate single-threaded process with
  e13_oracle_relabel's labeller (run_label_job / label mode: oracle_nothreads.c, TAISEI_LOG_ASYNC=0,
  digests and teacher labels checked at every step, fail closed). A window that crosses a boundary is
  relabelled when its hit is seen (the earlier states' buffer labels are overwritten).
  AUX-TEACHER: the same code path with relabelling off.
Evaluation: deterministic argmax, mask ON, skills NONE, no noise, 16 dev seeds 42152-42167, risk-score
  traces with the pre-mask argmax; FREEZE gate v2 (idle_audit.analyze_v2, movement_mask=True),
  mask-intervention rate, audit v2, beyond-teacher count vs the T-66 teacher per-seed values.
References (committed, report only): E8 parents T-73, masked parents and E12 children from E12 (T-92).

Preregistered criteria (brief M23, unchanged; 16-seed means; change = (child - masked parent) / masked
parent, masked parent = E12 parent_masked means 5171.625 / 5320.3125 / 5314.5):
  H23a SUPPORTED  AUX-ORACLE >= its masked parent on >= 2/3 AND mean change >= +5% AND no change < -10%
                  AND the gate v2 jitter rule passes on >= 2/3 AND Bombs = 0 (AUX-ORACLE episodes).
       FALSIFIED  mean change <= 0.
  H23b SUPPORTED  mean change(AUX-ORACLE) - mean change(AUX-TEACHER) >= +5 points AND AUX-ORACLE's change
                  > AUX-TEACHER's on >= 2/3 parents AND the mechanism check passes.
       FALSIFIED  mean change(AUX-ORACLE) - mean change(AUX-TEACHER) <= 0.
  otherwise INDETERMINATE; any incomplete candidate -> INDETERMINATE.
  Mechanism (part of H23b SUPPORTED): M16 audit protocol on the final AUX-ORACLE-48600 and AUX-TEACHER-48600
  students (training seeds 47000-47003, deterministic, mask on, select_states anchor 'hit', 100 pre-hit +
  100 uniform states, full 18-action lookahead): student pre-hit oracle-fatal AUX-ORACLE <= 0.75 x AUX-TEACHER.
Budget: hard stop 5M decisions per candidate (training + replays + lookahead + evaluation + mechanism +
  dataset-card sample); relabelling cap LABEL_CAP (worst-case accounting as e13): most recent hits first.

Modes: fidelity-check / run (orchestration), train / eval-episode / mech-rollout (child processes),
finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import e8_dagger_finetune as e8  # noqa: E402
import e12_ppo_warmstart as e12  # noqa: E402
import e13_oracle_relabel as e13  # noqa: E402
import idle_audit  # noqa: E402
import oracle_lookahead as ol  # noqa: E402
import survival_dodge_audit  # noqa: E402

PREREGISTRATION = 'T-20261128-108'
TASK_ID = 'M23'
PARENTS = [48500, 48600, 48700]
ARMS = ('ORACLE', 'TEACHER')
E8_CHILDREN = e12.E8_CHILDREN
EVAL_SEEDS = list(range(42152, 42168))
FORBIDDEN = set(range(42152, 42168)) | set(range(43000, 43100))
GAME_SEED_BASE = 47000
LR, GAMMA, ENTROPY, ROLLOUT = 1e-4, 0.999, 0.01, 512
WARMUP, WARMUP_EXTEND = 20_000, (0.2, 20_000)
PHASE = 49 * ROLLOUT                 # 25,088 PPO decisions per phase
N_PHASES = 4
PPO_DECISIONS = N_PHASES * PHASE      # 100,352
TOTAL_STEPS = 20_480 + PPO_DECISIONS  # warm-up ends at 20,480 (first rollout start >= 20,000)
LAMBDA_AUX, AUX_BATCH, BUFFER_CAP = 1.0, 64, 200_000
WINDOW, HIT_RULE = e13.WINDOW, e13.HIT_RULE
BUDGET = 5_000_000
LABEL_CAP = 4_000_000
MAX_EPISODE = 10_000
JOB_TIMEOUT_S = int(3.5 * 3600)       # kill limit, below the 4 h tripwire
MECH_PARENT, MECH_SEEDS, MECH_REL_REDUCTION = 48600, ol.TRAIN_SEEDS, 0.25
SUPPORT_REL, REGRESS_REL, B_POINTS = 0.05, -0.10, 0.05
E12_DIR = ROOT / e12.E8_DIR.replace('e8_dagger_finetune', 'e12_ppo_warmstart')
TEACHER_FILE, TEACHER_ARM = e12.TEACHER_FILE, e12.TEACHER_ARM


def cand(arm, parent):
    return f'aux_{arm.lower()}_{parent}'


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs) if xs else None


def read_gz(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def read_jsonl(path):
    return [json.loads(l) for l in pathlib.Path(path).read_text().splitlines() if l.strip()]


def masked_parent_reference():
    """E12 committed parent_masked per-seed alive frames and means (T-20261128-92)."""
    r = json.loads((E12_DIR / 'result.json').read_text())
    out = {}
    for p in PARENTS:
        c = r['candidates'][f'parent_masked_{p}']
        if c['seeds'] != EVAL_SEEDS:
            raise ValueError('E12 masked parent seeds differ')
        out[p] = {'per_seed': dict(zip(c['seeds'], c['per_seed_alive_frames'])), 'mean': c['mean_alive_frames']}
    return out


# ------------------------------------------------------------------ pure helpers (tested)
class Boundaries:
    """Decides after each rollout update whether a label boundary is reached (see module doc)."""

    def __init__(self, phase=PHASE, n_phases=N_PHASES):
        self.phase, self.n_phases = phase, n_phases
        self.ppo_start = None
        self.phases_done = 0
        self.warmup_labelled_at = None

    def check(self, info):
        """info: steps, rollout_start, critic_only, critic_warmup, total_steps. Returns None or a label."""
        steps = info['steps']
        if info['critic_only']:
            if steps >= info['critic_warmup'] and self.warmup_labelled_at != info['critic_warmup']:
                self.warmup_labelled_at = info['critic_warmup']
                return f'warmup_end_{steps}'
            return None
        if self.ppo_start is None:
            self.ppo_start = info['rollout_start']
        k = (steps - self.ppo_start) // self.phase
        if k > self.phases_done and k < self.n_phases and steps < info['total_steps']:
            self.phases_done = k
            return f'ppo_phase_{k}'
        return None


def plan_targets(eps, done, cap_left, window=WINDOW):
    """eps: {ep: [rows in k order]} (all phases so far); done: set of (ep, k) already relabelled.
    Candidate targets = e13.relabel_targets of every episode minus `done`; admitted by hit recency (latest
    global hit first, e13.plan_relabel's order and worst-case cost: replay prefix + 540 frames per target);
    the first target that would pass cap_left stops admission. Returns (targets {ep: sorted [k]},
    worst_cost, n_candidates, n_dropped)."""
    cands = []
    for s, rows in eps.items():
        for k, j in e13.relabel_targets(rows, window).items():
            if (s, k) not in done:
                cands.append((rows[j]['g'], s, k))
    cands.sort(key=lambda t: (-t[0], t[1], -t[2]))
    chosen, cost, prefix, dropped, stop = {}, 0, {}, 0, False
    for _, s, k in cands:
        if stop:
            dropped += 1
            continue
        new_prefix = max(prefix.get(s, 0), k + 1)
        delta = e13.PRUNED_WORST_FRAMES + (new_prefix - prefix.get(s, 0))
        if cost + delta > cap_left:
            stop = True
            dropped += 1
            continue
        chosen.setdefault(s, []).append(k)
        prefix[s] = new_prefix
        cost += delta
    return {s: sorted(v) for s, v in chosen.items()}, cost, len(cands), dropped


class AuxBuffer:
    """Labelled rollout states (features, wall mask, label), FIFO capped; keyed by global step index."""

    def __init__(self, cap=BUFFER_CAP):
        import numpy as np
        self.np = np
        self.cap = cap
        self.X = self.M = self.Y = None
        self.G = np.zeros(0, dtype=np.int64)
        self.pos = {}

    def add(self, g, X, M, Y):
        np = self.np
        X, M, Y = np.asarray(X, np.float32), np.asarray(M, bool), np.asarray(Y, np.int64)
        g = np.asarray(g, np.int64)
        if self.X is None:
            self.X, self.M, self.Y, self.G = X, M, Y, g
        else:
            self.X, self.M = np.concatenate([self.X, X]), np.concatenate([self.M, M])
            self.Y, self.G = np.concatenate([self.Y, Y]), np.concatenate([self.G, g])
        if len(self.Y) > self.cap:
            cut = len(self.Y) - self.cap
            self.X, self.M, self.Y, self.G = self.X[cut:], self.M[cut:], self.Y[cut:], self.G[cut:]
        self.pos = {int(x): i for i, x in enumerate(self.G)}

    def relabel(self, g, y):
        i = self.pos.get(int(g))
        if i is None:
            return False
        self.Y[i] = int(y)
        return True

    def __len__(self):
        return 0 if self.Y is None else len(self.Y)


def aux_loss_factory(buf, rng, lam=LAMBDA_AUX, batch=AUX_BATCH):
    """aux_loss_fn for torch_ppo.optimize: CE(masked movement logits, label) on one uniform minibatch."""
    import torch
    from native_rl.ppo_v2 import apply_movement_mask

    def fn(model):
        n = len(buf)
        if n == 0:
            return None, {'n': 0, 'excluded_masked_label': 0}
        ix = rng.choice(n, size=min(batch, n), replace=False)
        y = buf.Y[ix]
        m = buf.M[ix]
        valid = m[buf.np.arange(len(ix)), y]
        excl = int((~valid).sum())
        if not valid.any():
            return None, {'n': 0, 'excluded_masked_label': excl}
        x = torch.as_tensor(buf.X[ix][valid])
        logits = apply_movement_mask(model(x)[0], m[valid].tolist())
        yt = torch.as_tensor(y[valid])
        loss = torch.nn.functional.cross_entropy(logits, yt)
        acc = float((logits.argmax(dim=1) == yt).float().mean())
        return lam * loss, {'n': int(valid.sum()), 'loss': float(loss.detach()), 'accuracy': acc,
                            'excluded_masked_label': excl}
    return fn


def verdict(changes_o, changes_t, jitter_pass_o, bombs_o, mech_ok, complete):
    """changes_*: {parent: (child_mean - masked_parent_mean) / masked_parent_mean}."""
    ev = {'change_aux_oracle': {str(p): v for p, v in changes_o.items()},
          'change_aux_teacher': {str(p): v for p, v in changes_t.items()},
          'evaluation_complete': complete}
    if not complete or len(changes_o) != 3 or len(changes_t) != 3:
        return {'H23a': 'INDETERMINATE', 'H23b': 'INDETERMINATE'}, ev
    mo, mt = mean(changes_o.values()), mean(changes_t.values())
    ev.update({'mean_change_aux_oracle': mo, 'mean_change_aux_teacher': mt, 'difference_points': mo - mt,
               'oracle_ge_masked_parent': sum(v >= 0 for v in changes_o.values()),
               'oracle_any_below_minus_10pct': any(v < REGRESS_REL for v in changes_o.values()),
               'jitter_rule_pass': sum(bool(v) for v in jitter_pass_o.values()),
               'bombs_aux_oracle': bombs_o, 'mechanism_ok': mech_ok,
               'oracle_beats_teacher_parents': sum(changes_o[p] > changes_t[p] for p in PARENTS)})
    if mo <= 0:
        a = 'FALSIFIED'
    elif (ev['oracle_ge_masked_parent'] >= 2 and mo >= SUPPORT_REL and not ev['oracle_any_below_minus_10pct']
          and ev['jitter_rule_pass'] >= 2 and bombs_o == 0):
        a = 'SUPPORTED'
    else:
        a = 'INDETERMINATE'
    d = mo - mt
    if d <= 0:
        b = 'FALSIFIED'
    elif d >= B_POINTS and ev['oracle_beats_teacher_parents'] >= 2 and mech_ok:
        b = 'SUPPORTED'
    else:
        b = 'INDETERMINATE'
    return {'H23a': a, 'H23b': b}, ev


def mechanism_pass(oracle_rate, teacher_rate):
    if oracle_rate is None or teacher_rate is None or teacher_rate <= 0:
        return False
    return oracle_rate <= (1.0 - MECH_REL_REDUCTION) * teacher_rate


def jitter_rule_pass(freeze):
    return freeze['jitter_rate'] <= freeze['freeze_v2']['jitter_limit']


# ------------------------------------------------------------------ child process: training
def _cfg(a):
    from native_rl.env import EnvConfig, REWARD_PRESETS
    return EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=1, difficulty=1,
                     practice=False, max_frames=MAX_EPISODE, **REWARD_PRESETS['v2.1'])


def cmd_train(a):
    import numpy as np
    import torch
    from native_rl import torch_ppo
    from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask, categorical_kl
    from risk_aware_teacher import risk_aware_scores
    torch.set_num_threads(1)
    arm, parent = a.arm, a.parent
    cdir = pathlib.Path(a.out_dir)
    (cdir / 'relabel').mkdir(parents=True, exist_ok=False)
    src = e12.e8_child_path(parent)
    if e8.sha256(src) != E8_CHILDREN[parent]:
        sys.exit('E8 child checkpoint sha256 mismatch')
    smoke = a.smoke_steps is not None
    total = TOTAL_STEPS if not smoke else a.smoke_steps
    phase = PHASE if not smoke else a.smoke_phase
    warm = WARMUP if not smoke else a.smoke_warmup
    seed_base = GAME_SEED_BASE if not smoke else 47900
    log = []           # one row per decision, global order
    feats = []

    class SpyEnv(torch_ppo.TaiseiEnv):
        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            self._ep = kw.get('seed', args[0] if args else None)
            if self._ep in FORBIDDEN:
                raise RuntimeError('forbidden game seed')
            self._k, self._obs = 0, obs
            return obs, info

        def step(self, action):
            o = self._obs
            out = super().step(action)
            o2, info = out[0], out[4]
            sc = risk_aware_scores(o)
            log.append({'ep': self._ep, 'k': self._k, 'move': int(action[0]), 'skill': int(action[1]),
                        'alive': bool(o['skill_state'][0]), 'invulnerable': bool(o['player'][7]),
                        'pre_deaths': int(o['deaths']), 'post_alive': bool(o2['skill_state'][0]),
                        'post_deaths': int(o2['deaths']), 'digest_after': int(info['digest']),
                        'teacher': ol.first_argmax(sc), 'mask': movement_action_mask(o)})
            feats.append(torch_ppo.skill_features(o))
            self._k += 1
            self._obs = o2
            return out

    torch_ppo.TaiseiEnv = SpyEnv
    buf = AuxBuffer()
    rng = np.random.default_rng(parent)
    bnd = Boundaries(phase=phase)
    parent_model, _ = torch_ppo.load_policy(str(src), 'cpu')
    for q in parent_model.parameters():
        q.requires_grad_(False)
    state = {'labelled_upto': 0, 'done': set(), 'spent': 0, 'boundary': 0, 'records': []}

    def label_boundary(name):
        lo, hi = state['labelled_upto'], len(log)
        if any(r['skill'] for r in log[lo:hi]):
            raise RuntimeError('a skill was used although skills are forced NONE')
        buf.add(range(lo, hi), feats[lo:hi], [r['mask'] for r in log[lo:hi]], [r['teacher'] for r in log[lo:hi]])
        for i in range(lo, hi):
            feats[i] = None          # free memory: features live in the buffer now
        state['labelled_upto'] = hi
        rec = {'boundary': state['boundary'], 'name': name, 'steps': hi, 'new_teacher_labels': hi - lo,
               'buffer': len(buf), 'relabelling': arm == 'ORACLE'}
        if arm == 'ORACLE':
            eps = {}
            for g, r in enumerate(log):
                eps.setdefault(r['ep'], []).append(dict(r, g=g))
            for s, rows in eps.items():
                if [r['k'] for r in rows] != list(range(len(rows))):
                    raise RuntimeError(f'episode {s}: non-contiguous steps (repeated seed?)')
            targets, worst, ncand, dropped = plan_targets(eps, state['done'], LABEL_CAP - state['spent'])
            rows_all, replayed, overwritten_older = [], 0, 0
            for ep in sorted(targets):
                rows = e13.run_label_job(a, cdir, state['boundary'], ep, eps[ep], targets[ep])
                replayed += max(targets[ep]) + 1
                for r in rows:
                    g = eps[ep][r['k']]['g']
                    if log[g]['teacher'] != r['teacher']:
                        raise RuntimeError(f'replayed teacher label differs at ep{ep} k{r["k"]}')
                    if not buf.relabel(g, r['oracle']):
                        raise RuntimeError('relabel target not in the buffer')
                    overwritten_older += int(g < lo)
                    state['done'].add((ep, r['k']))
                    r['boundary'], r['g'] = state['boundary'], g
                rows_all += rows
            st = e13.label_stats(rows_all)
            state['spent'] += replayed + st['lookahead_frames']
            rec.update(st, candidate_targets=ncand, dropped_at_cap=dropped, worst_case_cost=worst,
                       replay_decisions=replayed, label_spent_cumulative=state['spent'],
                       relabelled_states_from_earlier_boundaries=overwritten_older,
                       hits_seen_total=sum(len(e13.hit_steps(v)) for v in eps.values()))
        state['records'].append(rec)
        state['boundary'] += 1
        print(json.dumps(rec), flush=True)
        return rec

    def after_update(info):
        out = {}
        b = info['batch']
        with torch.no_grad():
            x = torch.as_tensor(np.stack(b['states']), dtype=torch.float32)
            m = b['movement_masks']
            lc = apply_movement_mask(info['model'](x)[0], m)
            lp = apply_movement_mask(parent_model(x)[0], m)
            out['kl_to_parent_on_rollout'] = float(categorical_kl(lc, lp).mean())
        if len(log) != info['steps']:
            raise RuntimeError('step log / decision count mismatch')
        name = bnd.check(info)
        if name is not None:
            out['label_boundary'] = label_boundary(name)
        out['buffer'] = len(buf)
        return out

    t0 = time.time()
    torch_ppo.train(_cfg(a), outfile=str(cdir / 'model.pt'), total_steps=total, rollout_steps=ROLLOUT,
                    learning_rate=LR, seed=parent, gamma=GAMMA, log_path=str(cdir / 'train.jsonl'),
                    policy_type='skill', skill_action_mask=True, entropy_coef=ENTROPY, movement_mask=True,
                    init=str(src), critic_warmup=warm, force_skill_none=True, game_seed_base=seed_base,
                    critic_warmup_extend=None if smoke else WARMUP_EXTEND, legacy_stale_mask_obs=False,
                    mask_telemetry=True,
                    aux_loss_fn=aux_loss_factory(buf, rng), after_update=after_update)
    # step log (no features) + final buffer labels
    e13.write_gz(cdir / 'steps.jsonl.gz', [{k: v for k, v in r.items() if k != 'mask'} for r in log])
    n = state['labelled_upto']
    np.savez_compressed(cdir / 'buffer_labels.npz', g=buf.G, final=buf.Y,
                        teacher=np.array([log[int(g)]['teacher'] for g in buf.G], dtype=np.int64),
                        episode=np.array([log[int(g)]['ep'] for g in buf.G]),
                        step=np.array([log[int(g)]['k'] for g in buf.G]))
    (cdir / 'boundaries.json').write_text(json.dumps({'records': state['records'], 'labelled_upto': n,
                                                      'decisions_logged': len(log),
                                                      'wall_s': round(time.time() - t0, 1)}, indent=1) + '\n')


# ------------------------------------------------------------------ child processes: evaluation / mechanism
def cmd_eval_episode(a):
    from native_rl import torch_ppo
    import torch
    torch.set_num_threads(1)
    if a.seed not in EVAL_SEEDS:
        sys.exit('development evaluation seeds 42152-42167 only')
    trace = []
    reports = torch_ppo.evaluate(_cfg(a), a.checkpoint, episodes=1, seed=a.seed, sampled=False,
                                 trace_callback=trace.append, force_skill_none=True, movement_mask=True,
                                 trace_scores=True, trace_unmasked_argmax=True)
    e13.write_gz(a.trace_out, [e12.compact_row(r) for r in trace])
    e13.write_gz(a.report_out, reports)


def cmd_mech_rollout(a):
    """e13.cmd_mech_rollout with the wall mask ON (as the students are trained and evaluated)."""
    import torch
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    from risk_aware_teacher import risk_aware_scores
    if a.seed not in MECH_SEEDS:
        sys.exit('not an M16 audit training seed')
    torch.set_num_threads(1)
    steps = []

    class SpyEnv(torch_ppo.TaiseiEnv):
        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            self._spy = obs
            return obs, info

        def step(self, action):
            obs = self._spy
            p = obs['player']
            sc = risk_aware_scores(obs)
            out = super().step(action)
            o2, info = out[0], out[4]
            steps.append({'i': len(steps), 'move': int(action[0]), 'skill': int(action[1]),
                          'alive': bool(obs['skill_state'][0]), 'invulnerable': bool(p[7]),
                          'pre_deaths': int(obs['deaths']), 'post_deaths': int(o2['deaths']),
                          'logical_frame': int(obs['logical_frame']),
                          'scores': [round(float(v), 4) for v in sc], 'teacher': ol.first_argmax(sc),
                          'digest_after': int(info['digest'])})
            self._spy = o2
            return out

    torch_ppo.TaiseiEnv = SpyEnv
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, **ol.TASK)
    reports = torch_ppo.evaluate(cfg, a.checkpoint, episodes=1, seed=a.seed, sampled=False, force_skill_none=True,
                                 movement_mask=True)
    e13.write_gz(a.out, steps)
    e13.write_gz(a.report_out, reports)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    fid = json.loads((out / 'fidelity.json').read_text())
    if not fid.get('pass'):
        sys.exit('fidelity check did not pass; refusing to relabel')
    (out / 'logs').mkdir(exist_ok=True)
    meta_path = out / 'jobs.json'
    prov = e13.provenance(a)
    prov['preregistration'] = PREREGISTRATION
    meta = {'provenance': prov, 'jobs': [], 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    sch = e13.Sched(a.nproc, meta, meta_path)
    me = [sys.executable, __file__]
    nt = e13._nothreads_env(a)

    def after_train(arm, parent):
        def f():
            c = cand(arm, parent)
            for s in EVAL_SEEDS:
                pre = out / c / f'eval_{s}'
                sch.add(f'eval_{c}_{s}', me + ['eval-episode', '--checkpoint', str(out / c / 'model.pt'),
                                              '--seed', str(s), '--trace-out', f'{pre}.trace.jsonl.gz',
                                              '--report-out', f'{pre}.report.jsonl.gz'] + _lib(a),
                        cand=c, out=f'{pre}.report.jsonl.gz')
            if parent == MECH_PARENT:
                mech(c)
            card(c)
        return f

    def mech(c):
        mdir = out / c / 'mech'
        (mdir / 'rollouts').mkdir(parents=True, exist_ok=True)
        (mdir / 'labels').mkdir(exist_ok=True)
        done = []

        def after_rollout():
            done.append(1)
            if len(done) < len(MECH_SEEDS):
                return
            rolls = {s: read_gz(mdir / f'rollouts/{s}.steps.jsonl.gz') for s in MECH_SEEDS}
            sel = ol.select_states(rolls, anchor='hit', n_bench=0)
            (mdir / 'selection.json').write_text(json.dumps(sel, indent=1, sort_keys=True))
            for s in MECH_SEEDS:
                sch.add(f'mechlabel_{c}_{s}', [sys.executable, str(HERE / 'oracle_lookahead.py'), 'label', '--seed',
                                               str(s), '--rollout', str(mdir / f'rollouts/{s}.steps.jsonl.gz'),
                                               '--selection', str(mdir / 'selection.json'), '--max-conc',
                                               str(e13.FORK_CONC),
                                               '--out', str(mdir / f'labels/{s}.audit.jsonl.gz'),
                                               '--bench-out', str(mdir / f'labels/{s}.bench.jsonl.gz'),
                                               '--meta-out', str(mdir / f'labels/{s}.meta.json'),
                                               '--hit-rule', HIT_RULE] + _lib(a),
                        cand=c, env=nt, out=str(mdir / f'labels/{s}.meta.json'))
        for s in MECH_SEEDS:
            sch.add(f'mechroll_{c}_{s}', me + ['mech-rollout', '--checkpoint', str(out / c / 'model.pt'), '--seed',
                                               str(s), '--out', str(mdir / f'rollouts/{s}.steps.jsonl.gz'),
                                               '--report-out', str(mdir / f'rollouts/{s}.report.jsonl.gz')] + _lib(a),
                    cand=c, then=after_rollout, out=str(mdir / f'rollouts/{s}.report.jsonl.gz'))

    def card(c):
        cd = out / c / 'card_sample'
        cd.mkdir(exist_ok=True)
        log = read_gz(out / c / 'steps.jsonl.gz')
        n = json.loads((out / c / 'boundaries.json').read_text())['labelled_upto']
        sample = e13.card_sample([log[:n]])
        (cd / 'sample.json').write_text(json.dumps(sample))
        by = {}
        for _, ep, k in sample:
            by.setdefault(ep, []).append(k)
        for ep, ks in sorted(by.items()):
            rows = [r for r in log if r['ep'] == ep]
            rp = cd / f'{ep}.replay.jsonl.gz'
            if not rp.exists():
                e13.write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after'],
                                   'teacher': r['teacher']} for r in rows[:max(ks) + 1]])
            tf = cd / f'{ep}.targets.json'
            tf.write_text(json.dumps({str(k): list(range(18)) for k in ks}))
            sch.add(f'card_{c}_{ep}', [sys.executable, str(HERE / 'e13_oracle_relabel.py'), 'label', '--seed', str(ep),
                                       '--replay', str(rp), '--targets', str(tf),
                                       '--out', str(cd / f'{ep}.labels.jsonl.gz')] + _lib(a),
                    cand=c, env=nt, out=str(cd / f'{ep}.labels.jsonl.gz'))

    order = [('ORACLE', 48500), ('ORACLE', 48600), ('ORACLE', 48700),
             ('TEACHER', 48500), ('TEACHER', 48600), ('TEACHER', 48700)]
    for arm, parent in order:
        c = cand(arm, parent)
        sch.add(f'train_{c}', me + ['train', '--arm', arm, '--parent', str(parent), '--out-dir', str(out / c),
                                    '--nothreads-shim', a.nothreads_shim] + _lib(a),
                cand=c, then=after_train(arm, parent), out=str(out / c / 'boundaries.json'))
    sch.loop()
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta_path.write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    return finalize(out)


# ------------------------------------------------------------------ aggregation (pure)
def _train_summary(rows):
    comp = {}
    for r in rows:
        for k, v in (r.get('reward_components') or {}).items():
            comp[k] = comp.get(k, 0.0) + v
    ev = [r.get('explained_variance') for r in rows if r.get('explained_variance') is not None]
    kl = [r['after_update']['kl_to_parent_on_rollout'] for r in rows if not r.get('critic_only')]
    aux = [r['aux'] for r in rows if r.get('aux')]
    check = next((r['critic_warmup_check'] for r in rows if 'critic_warmup_check' in r), None)
    tm = [r['train_mask_activity'] for r in rows if r.get('train_mask_activity')]
    return {'updates': len(rows), 'decisions': rows[-1]['steps'], 'episodes': rows[-1]['episodes'],
            'critic_only_updates': sum(bool(r.get('critic_only')) for r in rows), 'critic_warmup_check': check,
            'curve_mean_finished_episode_alive_frames': [r.get('mean_finished_episode_alive_frames') for r in rows],
            'reward_component_totals_unscaled': comp, 'shaping_share': e12.shaping_share(comp) if comp else None,
            'explained_variance_mean_last10': mean(ev[-10:]) if ev else None,
            'kl_to_parent': {'first': kl[0] if kl else None, 'last': kl[-1] if kl else None,
                             'mean': mean(kl), 'max': max(kl) if kl else None,
                             'curve_every_10_updates': kl[::10]},
            'aux_curve_every_10_updates': [{k: x.get(k) for k in ('loss', 'accuracy', 'n',
                                                                  'excluded_masked_label')} for x in aux[::10]],
            'aux_last10': {k: mean(x[k] for x in aux[-10:] if x.get(k) is not None) for k in ('loss', 'accuracy')}
            if aux else None,
            'aux_samples_total': sum(x.get('n', 0) for x in aux),
            'aux_excluded_masked_label_total': sum(x.get('excluded_masked_label', 0) for x in aux),
            'train_mask_activity_share': (sum(x['mask_removed_any'] for x in tm) / sum(x['decisions'] for x in tm))
            if tm else None}


def _card(out, c, arm, parent, log, n, bounds, label_of_dropped=None):
    """label_of_dropped (opt-in, M30/E21 aggregation fix): callable (global index g) -> the aux label the state
    carried while in the buffer, used only for sampled states that the FIFO cap removed from the final buffer.
    Default None = unchanged behaviour (E17/E19/E20/E22b/E23 cards)."""
    import numpy as np
    cd = pathlib.Path(out) / c / 'card_sample'
    sample = [tuple(x) for x in json.loads((cd / 'sample.json').read_text())] if (cd / 'sample.json').exists() else []
    if not sample or sample != e13.card_sample([log[:n]]):
        return None, 0
    bl = np.load(pathlib.Path(out) / c / 'buffer_labels.npz')
    final = {int(g): int(y) for g, y in zip(bl['g'], bl['final'])}
    gidx = {(r['ep'], r['k']): g for g, r in enumerate(log[:n])}
    rows, dec = [], 0
    for ep in sorted({ep for _, ep, _ in sample}):
        lp = cd / f'{ep}.labels.jsonl.gz'
        if not lp.exists():
            return None, 0
        for r in read_gz(lp):
            outc = {int(k): v for k, v in r['outcomes'].items()}
            safe = [x for x in range(18) if outc[x]['alive']]
            sc = sorted(r['scores'], reverse=True)
            gi = gidx[(ep, r['k'])]
            lab = final[gi] if (label_of_dropped is None or gi in final) else label_of_dropped(gi)
            rows.append({'label': lab, 'teacher': r['teacher'], 'safe': safe,
                         'margin': sc[0] - sc[1]})
            dec += r['frames']
        dec += len(read_gz(cd / f'{ep}.replay.jsonl.gz'))
    den = [r for r in rows if r['safe']]
    fv = bl['final'].tolist()
    tv = bl['teacher'].tolist()
    hist = [0] * 18
    for v in fv:
        hist[v] += 1
    win = 0
    eps = {}
    for g, r in enumerate(log[:n]):
        eps.setdefault(r['ep'], []).append(dict(r, g=g))
    for rows_ep in eps.values():
        win += len(e13.relabel_targets(rows_ep))
    card = {
        'name': f'{c}_final_aux_buffer', 'task': TASK_ID, 'arm': arm,
        'files': ['buffer_labels.npz', 'steps.jsonl.gz', 'relabel/'], 'features_saved': False,
        'features_note': f'features ({len(fv)} states x the skill_features vector, float32) exceed the 60 MB limit; states are reproducible by '
                         'replaying steps.jsonl.gz moves from each episode seed (digests checked)',
        'source_policy': f'PPO v2.1 student warm-started from the E8 child of {parent}, stochastic training '
                         'rollouts (critic warm-up rollouts = frozen parent policy), wall mask on',
        'source_checkpoint_sha256': E8_CHILDREN[parent],
        'labels': ('teacher (risk_aware_teacher E2 first argmax) everywhere except the 120-decision pre-hit '
                   'windows, which carry the M16 pruned oracle label' if arm == 'ORACLE'
                   else 'teacher (risk_aware_teacher E2 first argmax) everywhere'),
        'game_seeds': {'train': sorted({r['ep'] for r in log[:n]}), 'dev_eval_used': [], 'sealed_used': []},
        'episodes': len(eps), 'states': len(fv), 'label_boundaries': [b['name'] for b in bounds],
        'action_histogram': hist, 'stay_share': sum(hist[a] for a in (0, 9)) / len(fv),
        'teacher_label_stay_share': sum(1 for v in tv if v % 9 == 0) / len(tv),
        'labels_differing_from_teacher': sum(x != y for x, y in zip(fv, tv)),
        'share_within_120_decisions_before_a_hit_of_labelling_policy': win / len(fv),
        'near_tie_share_top2_margin_lt_1_on_sample': mean(float(r['margin'] < 1) for r in rows),
        'oracle_fatal_label_rate_sample': {
            'sample_size': len(rows), 'nonempty_safe_set': len(den),
            'final_label_fatal': sum(r['label'] not in r['safe'] for r in den),
            'final_label_fatal_rate': (sum(r['label'] not in r['safe'] for r in den) / len(den)) if den else None,
            'teacher_label_fatal_rate': (sum(r['teacher'] not in r['safe'] for r in den) / len(den)) if den else None,
            'sampling': f'uniform over pre-step-alive vulnerable buffer states, seed {e13.CARD_SAMPLE_SEED}; '
                        'full 18-action lookahead H=60, K_HOLD=8, alive_drop'},
        'known_defects': [
            'Oracle continuation = 8-frame hold then the E2 teacher: "safe" means safe under that continuation '
            '(QA-4; M19: the teacher policy itself is hit on 37% of pre-hit states within 120 frames).',
            'Horizon 60 frames (M19 found H = 120 changes 14.9% of danger-state safe sets).',
            'Pruned oracle: non-danger states inside windows keep the teacher label without lookahead.',
            'Labels for states that are not alive (respawn) are teacher labels and carry no information.',
        ],
    }
    return card, dec


def aggregate(out):
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text())
    fid = json.loads((out / 'fidelity.json').read_text())
    teacher_ref = json.loads((ROOT / TEACHER_FILE).read_text())['arms'][TEACHER_ARM]['per_seed_alive_frames']
    ref = masked_parent_reference()
    e12r = json.loads((E12_DIR / 'result.json').read_text())
    res = {'schema': 'e17_ppo_aux_oracle_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'spec': {'lr': LR, 'gamma': GAMMA, 'entropy': ENTROPY, 'rollout': ROLLOUT, 'warmup': WARMUP,
                    'warmup_extend': list(WARMUP_EXTEND), 'phase': PHASE, 'n_phases': N_PHASES,
                    'ppo_decisions': PPO_DECISIONS, 'lambda_aux': LAMBDA_AUX, 'aux_batch': AUX_BATCH,
                    'buffer_cap': BUFFER_CAP, 'window': WINDOW, 'hit_rule': HIT_RULE, 'K_hold': ol.K_HOLD,
                    'H': ol.HORIZON, 'prune_top': ol.PRUNE_TOP, 'danger_max_score': ol.DANGER_MAX_SCORE,
                    'label_cap': LABEL_CAP, 'budget': BUDGET, 'legacy_stale_mask_obs': False},
           'fidelity_check': {k: fid[k] for k in ('pairs', 'pass', 'decisions', 'reference')},
           'eval_seeds': EVAL_SEEDS, 'sealed_final_seeds_used': 0, 'candidates': {},
           'references': {'masked_parent_e12': {str(p): ref[p]['mean'] for p in PARENTS},
                          'e8_parent_t73': {str(p): e12.PARENT_MEANS_T73[p] for p in PARENTS},
                          'e12_children': {str(p): e12r['candidates'][f'child_{p}']['mean_alive_frames']
                                           for p in PARENTS}},
           'failed_jobs': [j for j in jobs['jobs'] if j.get('rc') not in (0, None)]}
    complete = not res['failed_jobs']
    changes = {a: {} for a in ARMS}
    jitter_o, bombs_o = {}, 0
    for arm in ARMS:
        for parent in PARENTS:
            c = cand(arm, parent)
            d = out / c
            ent = {'arm': arm, 'parent': parent}
            if not (d / 'boundaries.json').exists() or not (d / 'model.pt').exists():
                complete = False
                res['candidates'][c] = dict(ent, status='incomplete')
                continue
            rows_t = read_jsonl(d / 'train.jsonl')
            bjs = json.loads((d / 'boundaries.json').read_text())
            log = read_gz(d / 'steps.jsonl.gz')
            ent['training'] = _train_summary(rows_t)
            ent['label_boundaries'] = bjs['records']
            ent['model_sha256'] = e8.sha256(d / 'model.pt')
            reps, rows, per_seed, mi_n, mi_k = [], [], [], 0, 0
            for s in EVAL_SEEDS:
                rp = d / f'eval_{s}.report.jsonl.gz'
                if not rp.exists():
                    complete = False
                    per_seed.append({'seed': s, 'status': 'not_run'})
                    continue
                rep = read_gz(rp)[0]
                tr = [e12.expand_row(r) for r in read_gz(d / f'eval_{s}.trace.jsonl.gz')]
                if len(tr) != rep['frames']:
                    raise ValueError(f'{c} {s}: trace/report length mismatch')
                reps.append(rep)
                rows += tr
                mi = [r for r in tr if r.get('mask_intervened') is not None]
                mi_n += len(mi)
                mi_k += sum(bool(r['mask_intervened']) for r in mi)
                per_seed.append({'seed': s, 'alive': rep['alive_frames'], 'deaths': rep['deaths'],
                                 'masked_parent': ref[parent]['per_seed'][s],
                                 'beyond_teacher': rep['alive_frames'] > teacher_ref[s - 42152]})
            ent['per_seed'] = per_seed
            if reps:
                ent['mean_alive'] = mean(r['alive_frames'] for r in reps)
                ent['bombs_used'] = sum(r['bombs_used'] for r in reps)
                ent['clears'] = sum(bool(r['cleared']) for r in reps)
                ent['timeouts_10k_not_clears'] = sum(bool(r['truncated'] and not r['cleared']) for r in reps)
                ent['beyond_teacher_count'] = sum(p.get('beyond_teacher', False) for p in per_seed)
                ent['seeds_better_than_masked_parent'] = sum(p['alive'] > p['masked_parent'] for p in per_seed
                                                             if 'alive' in p)
                ent['mask_intervention'] = {'decisions': mi_n, 'intervened': mi_k,
                                            'rate': mi_k / mi_n if mi_n else None}
                audit = survival_dodge_audit.analyze(rows)['metrics']
                ent['audit_v2'] = {k: audit[k] for k in (
                    'hit_transitions', 'pre_vulnerable_death_transitions', 'fatal_boundary_decisions',
                    'fatal_outward_command_decisions', 'fraction_vulnerable_steps_near_boundary',
                    'fraction_vulnerable_steps_command_outward', 'fraction_vulnerable_steps_pinned')}
                fz = idle_audit.analyze_v2(rows, movement_mask=True)
                fz.pop('schema', None)
                ent['freeze'] = fz
                ent['m2_agreement'] = e12.agreement_summary(e12.steps_from_trace(rows))
            if len(reps) == len(EVAL_SEEDS):
                changes[arm][parent] = (ent['mean_alive'] - ref[parent]['mean']) / ref[parent]['mean']
                ent['change_vs_masked_parent'] = changes[arm][parent]
                if arm == 'ORACLE':
                    jitter_o[parent] = jitter_rule_pass(ent['freeze'])
                    bombs_o += ent['bombs_used']
            dec = {'train': ent['training']['decisions'],
                   'relabel_replay': sum(b.get('replay_decisions', 0) for b in bjs['records']),
                   'relabel_lookahead': sum(b.get('lookahead_frames', 0) for b in bjs['records']),
                   'eval': sum(r['frames'] for r in reps)}
            mech = e13._mechanism(out, c) if parent == MECH_PARENT else None
            if mech:
                ent['mechanism'] = mech
                dec['mechanism'] = sum(mech['decisions'].values())
            card, card_dec = _card(out, c, arm, parent, log, bjs['labelled_upto'], bjs['records'])
            if card:
                (d / 'DATASET_CARD.json').write_text(json.dumps(card, indent=1, sort_keys=True) + '\n')
                ent['dataset_card'] = f'{c}/DATASET_CARD.json'
            dec['dataset_card_sample'] = card_dec
            dec['total'] = sum(dec.values())
            dec['budget'] = BUDGET
            ent['decisions'] = dec
            if arm == 'ORACLE':
                ent['relabel_totals'] = {k: sum(b.get(k, 0) for b in bjs['records']) for k in (
                    'relabelled_states', 'danger_states', 'label_changed', 'changed_teacher_death_within_hold',
                    'changed_teacher_death_after_hold', 'changed_with_empty_safe_set', 'dropped_at_cap',
                    'relabelled_states_from_earlier_boundaries')}
                ent['relabel_totals']['hits_seen_total'] = bjs['records'][-1].get('hits_seen_total') if bjs['records'] else 0
            res['candidates'][c] = ent
    mo = res['candidates'].get(cand('ORACLE', MECH_PARENT), {}).get('mechanism')
    mt = res['candidates'].get(cand('TEACHER', MECH_PARENT), {}).get('mechanism')
    ro = mo['student_prehit']['oracle_fatal_rate'] if mo else None
    rt = mt['student_prehit']['oracle_fatal_rate'] if mt else None
    res['mechanism_check'] = {'aux_oracle_student_prehit_fatal_rate': ro, 'aux_teacher_student_prehit_fatal_rate': rt,
                              'required': f'aux_oracle <= {1 - MECH_REL_REDUCTION} x aux_teacher',
                              'relative_reduction': (1 - ro / rt) if (ro is not None and rt) else None,
                              'pass': mechanism_pass(ro, rt)}
    if not (mo and mt):
        complete = False
    v, ev = verdict(changes['ORACLE'], changes['TEACHER'], jitter_o, bombs_o, res['mechanism_check']['pass'], complete)
    res['verdict'], res['verdict_evidence'] = v, ev
    tot = {c: e['decisions']['total'] for c, e in res['candidates'].items() if 'decisions' in e}
    res['decisions'] = {'per_candidate': tot, 'fidelity_check': fid['decisions'],
                        'total': sum(tot.values()) + fid['decisions'],
                        'max_per_candidate': max(tot.values()) if tot else None}
    return res


def finalize(out):
    out = pathlib.Path(out)
    res = aggregate(out)
    (out / 'result.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    e8.write_manifest(out)
    print(json.dumps({'verdict': res['verdict'], 'evidence': res['verdict_evidence'],
                      'mechanism': res['mechanism_check'], 'decisions': res['decisions']}, indent=1))
    return 0


def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
           if e8.sha256(out / n) != d]
    cards = {p: p.read_text() for p in out.glob('*/DATASET_CARD.json')}
    again = aggregate(out)
    stored = json.loads((out / 'result.json').read_text())
    same = json.dumps(again, sort_keys=True) == json.dumps(stored, sort_keys=True)
    same_cards = all(p.read_text() == t for p, t in cards.items())
    print(json.dumps({'manifest_mismatches': bad, 'result_reproduced': same, 'cards_reproduced': same_cards,
                      'verdict': again['verdict']}, indent=2))
    return 0 if (same and same_cards and not bad) else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)

    def lib(s):
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
    s = sub.add_parser('fidelity-check'); lib(s); s.add_argument('--out-dir', required=True)
    s.add_argument('--nothreads-shim', required=True)
    s = sub.add_parser('run'); lib(s); s.add_argument('--out-dir', required=True)
    s.add_argument('--nothreads-shim', required=True); s.add_argument('--nproc', type=int, default=os.cpu_count() or 1)
    s = sub.add_parser('train'); lib(s); s.add_argument('--arm', choices=ARMS, required=True)
    s.add_argument('--parent', type=int, choices=PARENTS, required=True); s.add_argument('--out-dir', required=True)
    s.add_argument('--nothreads-shim', required=True)
    s.add_argument('--smoke-steps', type=int, help='engineering check only (game seeds 47900+)')
    s.add_argument('--smoke-phase', type=int, default=1024)
    s.add_argument('--smoke-warmup', type=int, default=512)
    s = sub.add_parser('eval-episode'); lib(s)
    for k in ('--checkpoint', '--trace-out', '--report-out'):
        s.add_argument(k, required=True)
    s.add_argument('--seed', type=int, required=True)
    s = sub.add_parser('mech-rollout'); lib(s); s.add_argument('--checkpoint', required=True)
    s.add_argument('--seed', type=int, required=True); s.add_argument('--out', required=True)
    s.add_argument('--report-out', required=True)
    for name in ('recompute', 'finalize'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = p.parse_args(argv)
    return {'fidelity-check': e13.cmd_fidelity_check, 'run': cmd_run, 'train': cmd_train,
            'eval-episode': cmd_eval_episode, 'mech-rollout': cmd_mech_rollout,
            'finalize': lambda x: finalize(x.evidence_dir), 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
