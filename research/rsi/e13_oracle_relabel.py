#!/usr/bin/env python3
"""E13 (brief 2026-11-29-h, task M17): hindsight oracle relabelling DAgger vs a fresh E9-ON control.

Hypothesis H17: replacing the teacher's labels with simulator-oracle labels on the student's own
pre-hit states makes on-policy DAgger improve survival beyond the same DAgger with teacher labels.

Recipe = E9-ON exactly (research/rsi/e9_dagger_continue.py, arm ON, T-20261128-76): start from the
three E8 children (weights + Adam state), 4 iterations x 20k student-driven decisions (beta = 0),
training seeds e9.train_seed('ON', parent) = 53500 / 54600 / 55700 onwards, Adam lr 1e-3, batch 512,
4 epochs, retrain on the aggregate after every iteration (e7_dagger.collect / e7_dagger.fit, called
unchanged). Stage 1 Easy, skills NONE, no movement mask.

Single factor = the labels inside pre-hit windows.
  ORACLE  after each iteration's rollouts, every hit transition (pre-step alive and post-step not
          alive, or the deaths counter rises: hit_rule 'alive_drop' of M16) defines a window of the
          120 decisions ending at the hit (same episode). Every decision in a window whose pre-step
          state is alive is relabelled by the M16 pruned oracle (oracle_lookahead: H = 60, K_HOLD = 8,
          PRUNE_TOP = 8 + stay, danger = teacher max score < -1, non-danger keeps the teacher label,
          'alive_drop'), forking from a replay of that rollout in a separate single-threaded process
          (oracle_nothreads.c + TAISEI_LOG_ASYNC=0); the replay's per-step gameplay digests must equal
          the training process's digests at every step, and the replayed teacher label must equal the
          collected label at every relabelled state (fail closed). All other states keep teacher labels.
  CONTROL the same code path with relabelling switched off (= E9-ON's procedure), run fresh.
The training process wraps its env in LoggingEnv (records each step; changes nothing) and calls
e7_dagger.collect unchanged, so CONTROL is E9-ON's procedure by construction.

Budget (strategy 4a / brief): hard stop 5M decisions per candidate (rollouts + replays + lookahead
frames + evaluation + mechanism audit + dataset-card sample). Relabelling cap per candidate:
LABEL_CAP (replay + worst-case 9 x 60 lookahead frames per target); if an iteration would exceed it,
windows of the most recent hits are labelled first and relabelling stops at the cap (count recorded).
Evaluation: deterministic argmax, 16 dev seeds 42152-42167, E9's eval path (reference = E8 child)
with risk-score traces for FREEZE gate v2 (wall mask off, as trained/evaluated in E9).
Mechanism (part of SUPPORTED): M16 audit protocol on final ORACLE-48600 and CONTROL-48600 students
(training seeds 47000-47003, deterministic, oracle_lookahead.select_states anchor 'hit': 100 pre-hit +
100 uniform states, full 18-action lookahead): student pre-hit oracle-fatal rate ORACLE <= 0.75 x CONTROL.

Modes: fidelity-check / run (orchestration), train / label / eval-episode / mech-rollout (child
processes), finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import pathlib
import random
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import e8_dagger_finetune as e8  # noqa: E402  (pure helpers; no torch at module level)
import e9_dagger_continue as e9  # noqa: E402
import e12_ppo_warmstart as e12  # noqa: E402  (compact_row / expand_row / steps helpers)
import idle_audit  # noqa: E402
import oracle_lookahead as ol  # noqa: E402
import survival_dodge_audit  # noqa: E402

PREREGISTRATION = 'T-20261128-97'
TASK_ID = 'M17'
PARENTS = [48500, 48600, 48700]
ARMS = ('ORACLE', 'CONTROL')
SPEC = dict(e9.ARMS['ON'])                     # iterations=4, steps=20_000, beta=0.0
EVAL_SEEDS = list(range(42152, 42168))
FORBIDDEN = set(range(42152, 42168)) | set(range(43000, 43100))
WINDOW = 120
HIT_RULE = 'alive_drop'
BUDGET = 5_000_000
MAX_EPISODE_DECISIONS = 10_015
LABEL_CAP = 4_200_000                          # replays + worst-case lookahead, per candidate
PRUNED_WORST_FRAMES = (ol.PRUNE_TOP + 1) * ol.HORIZON   # 540 per danger target
MECH_PARENT = 48600
MECH_SEEDS = ol.TRAIN_SEEDS                    # 47000-47003
MECH_REL_REDUCTION = 0.25
CARD_SAMPLE, CARD_SAMPLE_SEED = 100, 1717
FIDELITY_REF = 'research/rsi/evidence/m16_oracle_hitfix_20261129'
N_FIDELITY = 12
E9_DIR = 'research/rsi/evidence/e9_dagger_continue_20261129'
E9_ON_MEANS = {48500: 5950.6875, 48600: 4853.5, 48700: 6098.6875}   # T-20261128-77, 16 seeds
E9_REPRO_FLAG = 0.15
TEACHER_FILE, TEACHER_ARM = e12.TEACHER_FILE, e12.TEACHER_ARM
JOB_TIMEOUT_S = int(3.5 * 3600)   # kill limit (4 h tripwire); 2 h soft limit exceeded only as written in T-97
FORK_CONC = 2                      # lookahead children per label process (work-conserving on 2 cores)


def cand(arm, parent):
    return f'e13_{arm.lower()}_of_{parent}'


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs) if xs else None


def write_gz(path, rows):
    with gzip.GzipFile(path, 'xb', mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r, sort_keys=True) + '\n').encode())


def read_gz(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


# ------------------------------------------------------------------ pure helpers (tested)
def hit_steps(ep_steps):
    """Indices k (within one episode) of hit transitions: pre-step alive and (post-step not alive or the
    deaths counter rises) -- oracle_lookahead hit_rule 'alive_drop' applied to the executed rollout."""
    return [k for k, r in enumerate(ep_steps)
            if r['alive'] and (not r['post_alive'] or r['post_deaths'] > r['pre_deaths'])]


def relabel_targets(ep_steps, window=WINDOW):
    """{k: hit index} for every pre-step-alive decision k with a hit j, k <= j < k + window (same
    episode). Overlapping windows are assigned to the later hit (most recent)."""
    out = {}
    for j in hit_steps(ep_steps):
        for k in range(max(0, j - window + 1), j + 1):
            if ep_steps[k]['alive']:
                out[k] = j
    return out


def split_episodes(log):
    """Training-process step log (one row per decision, in order) -> {episode seed: [rows]} with the
    global decision index of every row."""
    eps = {}
    for g, r in enumerate(log):
        eps.setdefault(r['ep'], []).append(dict(r, g=g))
    for s, rows in eps.items():
        if [r['k'] for r in rows] != list(range(len(rows))):
            raise ValueError(f'episode {s}: non-contiguous steps')
    return eps


def plan_relabel(log, cap_left, window=WINDOW):
    """Choose relabel targets for one iteration under the remaining cap.

    Cost of an episode's label job = replay prefix (last target + 1) + 540 worst-case lookahead frames
    per target. Targets are admitted in order of hit recency (latest global hit first); a target whose
    admission would exceed cap_left is dropped, and so is every older one. Returns
    (targets {ep: sorted [k]}, worst_case_cost, n_candidate_targets, n_dropped)."""
    eps = split_episodes(log)
    cands = []  # (global hit index, ep, k)
    for s, rows in eps.items():
        for k, j in relabel_targets(rows, window).items():
            cands.append((rows[j]['g'], s, k))
    cands.sort(key=lambda t: (-t[0], t[1], -t[2]))
    chosen, cost, prefix = {}, 0, {}
    dropped = 0
    stop = False
    for gh, s, k in cands:
        if stop:
            dropped += 1
            continue
        new_prefix = max(prefix.get(s, 0), k + 1)
        delta = PRUNED_WORST_FRAMES + (new_prefix - prefix.get(s, 0))
        if cost + delta > cap_left:
            stop = True
            dropped += 1
            continue
        chosen.setdefault(s, []).append(k)
        prefix[s] = new_prefix
        cost += delta
    return {s: sorted(v) for s, v in chosen.items()}, cost, len(cands), dropped


def label_stats(rows, k_hold=ol.K_HOLD):
    """Per-iteration relabel statistics from label-job output rows."""
    changed = [r for r in rows if r['oracle'] != r['teacher']]
    within = after = empty = 0
    for r in changed:
        o = r['outcomes'].get(str(r['teacher']))
        if not r['safe']:
            empty += 1
        if o is None or o['alive']:
            continue
        if o['death_frame'] is not None and o['death_frame'] <= k_hold:
            within += 1
        else:
            after += 1
    return {'relabelled_states': len(rows), 'danger_states': sum(r['danger'] for r in rows),
            'label_changed': len(changed),
            'label_changed_share': (len(changed) / len(rows)) if rows else None,
            'changed_teacher_death_within_hold': within, 'changed_teacher_death_after_hold': after,
            'changed_with_empty_safe_set': empty,
            'lookahead_frames': sum(r['frames'] for r in rows)}


def mechanism_pass(oracle_rate, control_rate):
    if oracle_rate is None or control_rate is None or control_rate <= 0:
        return False
    return oracle_rate <= (1.0 - MECH_REL_REDUCTION) * control_rate


def verdict_h17(pairs, bombs_ok, mech_ok, complete):
    """Preregistered (T-20261128-97). pairs: {parent: (control_16seed_mean, oracle_16seed_mean)}.
    rel = (oracle - control) / control. Incomplete -> INDETERMINATE.
    FALSIFIED : mean rel <= 0.
    SUPPORTED : mean rel >= +0.10 AND >= 2 of 3 rel > 0 AND no rel < -0.10 AND Bombs = 0 (all ORACLE
                episodes) AND the mechanism check passes.
    INDETERMINATE otherwise."""
    rel = {p: (o - c) / c for p, (c, o) in pairs.items()}
    ev = {'relative_change': rel, 'mean_relative_change': mean(rel.values()),
          'parents_improved': sum(v > 0 for v in rel.values()),
          'any_below_minus_10pct': any(v < -0.10 for v in rel.values()),
          'bombs_ok': bombs_ok, 'mechanism_ok': mech_ok, 'evaluation_complete': complete}
    if not complete or len(pairs) != 3:
        return 'INDETERMINATE', ev
    if ev['mean_relative_change'] <= 0:
        return 'FALSIFIED', ev
    if (ev['mean_relative_change'] >= 0.10 and ev['parents_improved'] >= 2 and not ev['any_below_minus_10pct']
            and bombs_ok and mech_ok):
        return 'SUPPORTED', ev
    return 'INDETERMINATE', ev


def card_sample(logs, n=CARD_SAMPLE, seed=CARD_SAMPLE_SEED):
    """Uniform sample (without replacement) of pre-step-alive, vulnerable states over the whole final
    aggregate. logs: [iteration step logs]. Returns sorted [(iteration, ep, k)]."""
    pool = [(it, r['ep'], r['k']) for it, log in enumerate(logs) for r in log
            if r['alive'] and not r['invulnerable']]
    rng = random.Random(seed)
    return sorted(rng.sample(pool, min(n, len(pool))))


# ------------------------------------------------------------------ child process: training
class LoggingEnv:
    """Pass-through wrapper: records every step (executed move, alive/deaths/invulnerable, digest);
    changes nothing the wrapped env does."""

    def __init__(self, env):
        self.env, self.log = env, []

    def reset(self, seed):
        obs, info = self.env.reset(seed=seed)
        self._seed, self._k, self._obs = seed, 0, obs
        return obs, info

    def step(self, action):
        o = self._obs
        out = self.env.step(action)
        o2, info = out[0], out[4]
        self.log.append({'ep': self._seed, 'k': self._k, 'move': int(action), 'alive': bool(o['skill_state'][0]),
                         'invulnerable': bool(o['player'][7]), 'pre_deaths': int(o['deaths']),
                         'post_alive': bool(o2['skill_state'][0]), 'post_deaths': int(o2['deaths']),
                         'digest_after': int(info['digest'])})
        self._k += 1
        self._obs = o2
        return out


def run_label_job(a, cdir, it, ep, ep_rows, targets, extra=None):
    """Write the episode's replay file and run one single-threaded label process; returns its rows."""
    rp = cdir / 'relabel' / f'it{it}_{ep}.replay.jsonl.gz'
    lp = cdir / 'relabel' / f'it{it}_{ep}{extra or ""}.labels.jsonl.gz'
    upto = max(targets) + 1
    write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after'],
                   'teacher': r['teacher']} for r in ep_rows[:upto]])
    tf = cdir / 'relabel' / f'it{it}_{ep}{extra or ""}.targets.json'
    tf.write_text(json.dumps(targets))
    env = {**os.environ, 'TAISEI_LOG_ASYNC': '0', 'OMP_NUM_THREADS': '1',
           'LD_PRELOAD': a.nothreads_shim + (':' + os.environ['LD_PRELOAD'] if os.environ.get('LD_PRELOAD') else '')}
    p = subprocess.run([sys.executable, __file__, 'label', '--seed', str(ep), '--replay', str(rp),
                        '--targets', str(tf), '--out', str(lp)] + _lib(a),
                       capture_output=True, text=True, env=env, timeout=JOB_TIMEOUT_S)
    if p.returncode != 0:
        raise RuntimeError(f'label job it{it} ep{ep} failed rc={p.returncode}: {p.stderr[-1500:]}')
    return read_gz(lp)


def cmd_train(a):
    import numpy as np
    import torch
    import e7_dagger
    from native_rl.env import EnvConfig, TaiseiEnv
    from native_rl.torch_ppo import SkillActorCritic, checkpoint, load_policy, SKILL_ACTION_MASK_VERSION
    arm, parent = a.arm, a.parent
    cdir = pathlib.Path(a.out_dir)
    (cdir / 'relabel').mkdir(parents=True, exist_ok=False)
    src, want = e9.init_checkpoint('ON', parent)
    if e8.sha256(src) != want:
        sys.exit('initial checkpoint sha256 mismatch')
    seed = e9.train_seed('ON', parent) if a.smoke_seed is None else a.smoke_seed
    spec = dict(SPEC) if a.smoke_steps is None else dict(SPEC, iterations=1, steps=a.smoke_steps)
    if a.smoke_seed is not None and not 47900 <= a.smoke_seed <= 47999:
        sys.exit('smoke seeds must be in 47900-47999 (engineering checks only)')
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    model, _ = load_policy(str(src), 'cpu')
    if not isinstance(model, SkillActorCritic):
        sys.exit('initial checkpoint is not a SkillActorCritic')
    opt = torch.optim.Adam(model.parameters(), lr=e9.LR)
    blob = torch.load(src, map_location='cpu', weights_only=False)
    opt.load_state_dict(blob['optimizer'])
    for g in opt.param_groups:
        if g['lr'] != e9.LR:
            sys.exit(f'optimizer lr {g["lr"]} != {e9.LR}')
    model.eval()
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, **e9.TASK)
    Xs, Ys, Yt, next_seed, t0, spent_label = [], [], [], seed, time.time(), 0
    logs = []
    with TaiseiEnv(cfg) as raw, open(cdir / 'train.jsonl', 'x', encoding='utf-8') as lf:
        env = LoggingEnv(raw)
        for it in range(spec['iterations']):
            env.log = []
            X, Y, stats, next_seed = e7_dagger.collect(env, model, spec['beta'], spec['steps'], next_seed, rng)
            if any(s in FORBIDDEN for s in range(seed, next_seed)):
                sys.exit('training walked into a forbidden seed')
            log = env.log
            if len(log) != len(Y):
                sys.exit('step log / label length mismatch')
            for r, y in zip(log, Y.tolist()):
                r['teacher'] = int(y)
            write_gz(cdir / 'relabel' / f'it{it}.steps.jsonl.gz', log)
            logs.append(log)
            Y2 = Y.copy()
            rel = {'relabelling': arm == 'ORACLE'}
            if arm == 'ORACLE':
                targets, worst, ncand, dropped = plan_relabel(log, LABEL_CAP - spent_label)
                eps = split_episodes(log)
                rows_all, replayed = [], 0
                for ep in sorted(targets):
                    rows = run_label_job(a, cdir, it, ep, eps[ep], targets[ep])
                    replayed += max(targets[ep]) + 1
                    for r in rows:
                        g = eps[ep][r['k']]['g']
                        if int(Y[g]) != r['teacher']:
                            sys.exit(f'replayed teacher label differs at it{it} ep{ep} k{r["k"]}')
                        Y2[g] = r['oracle']
                        r['iteration'], r['g'] = it, g
                    rows_all += rows
                st = label_stats(rows_all)
                spent_label += replayed + st['lookahead_frames']
                rel.update(st, candidate_targets=ncand, dropped_at_cap=dropped, worst_case_cost=worst,
                           replay_decisions=replayed, label_spent_cumulative=spent_label,
                           hits=sum(len(hit_steps(v)) for v in eps.values()))
            Xs.append(X)
            Ys.append(Y2)
            Yt.append(Y)
            loss, acc = e7_dagger.fit(model, opt, np.concatenate(Xs), np.concatenate(Ys), e9.EPOCHS, e9.BATCH, gen)
            eps_stats = stats['episodes']
            rec = {'iteration': it, 'beta': spec['beta'], 'dataset': int(sum(len(y) for y in Ys)),
                   'train_loss': loss, 'train_accuracy': acc, 'elapsed_s': round(time.time() - t0, 1),
                   'rollout_completed_episodes': len(eps_stats),
                   'rollout_mean_alive_frames': float(np.mean([e['alive_frames'] for e in eps_stats])) if eps_stats else None,
                   'executed_teacher_agreement': stats['executed_teacher_agreement'],
                   'next_seed': next_seed, 'relabel': rel,
                   'episodes': eps_stats, 'teacher_action_histogram': np.bincount(Y, minlength=18).tolist(),
                   'label_action_histogram': np.bincount(Y2, minlength=18).tolist()}
            lf.write(json.dumps(rec) + '\n')
            lf.flush()
            print(json.dumps({k: v for k, v in rec.items() if k not in ('episodes', 'teacher_action_histogram',
                                                                        'label_action_histogram')}), flush=True)
    yt, yf = np.concatenate(Yt), np.concatenate(Ys)
    np.savez_compressed(cdir / 'aggregate_labels.npz', teacher=yt, final=yf,
                        iteration=np.repeat(np.arange(len(Yt)), [len(y) for y in Yt]),
                        episode=np.array([r['ep'] for lg in logs for r in lg]),
                        step=np.array([r['k'] for lg in logs for r in lg]))
    (cdir / 'aggregate_features_not_saved.json').write_text(json.dumps(
        {'reason': 'final aggregate features exceed the 60 MB limit', 'shape': [int(len(yf)), 546],
         'float32_bytes': int(len(yf)) * 546 * 4,
         'regenerate': 'replay relabel/it*.steps.jsonl.gz moves from each episode seed (digests checked)'}))
    steps = spec['iterations'] * spec['steps']
    checkpoint(model, opt, cdir / 'model.pt', cfg, updates=spec['iterations'], steps=steps,
               training_state={'algorithm': f'dagger_hindsight_{arm.lower()}_beta0',
                               'teacher': 'risk_aware_teacher.risk_aware_action',
                               'labels': ('pruned oracle in 120-decision pre-hit windows' if arm == 'ORACLE'
                                          else 'teacher'),
                               'init_checkpoint': str(src.relative_to(ROOT)), 'init_sha256': want,
                               'training_seed': seed, 'iterations': spec['iterations'],
                               'steps_per_iteration': spec['steps'], 'beta': spec['beta'],
                               'smoke': a.smoke_seed is not None,
                               'episode_seeds_last': next_seed - 1, 'preregistration': PREREGISTRATION},
               skill_action_mask_version=SKILL_ACTION_MASK_VERSION)


# ------------------------------------------------------------------ child process: labelling
def cmd_label(a):
    """Replay one episode (digests checked every step) and fork at the target states.
    targets: [k] (production pruned oracle) or {k: [actions]} (forced action set, full outcomes)."""
    from risk_aware_teacher import risk_aware_scores
    steps = read_gz(a.replay)
    tg = json.loads(pathlib.Path(a.targets).read_text())
    forced = isinstance(tg, dict)
    targets = {int(k): v for k, v in tg.items()} if forced else {int(k): None for k in tg}
    env = ol.make_env(a)
    obs, _ = env.reset(seed=a.seed)
    threads0 = ol.thread_count()
    out = []
    last = max(targets)
    for r in steps:
        k = r['k']
        if k > last:
            break
        if k in targets:
            sc = risk_aware_scores(obs)
            teacher = ol.first_argmax(sc)
            if 'teacher' in r and teacher != r['teacher']:
                raise RuntimeError(f'teacher label differs from the rollout at {k}')
            danger = ol.is_danger(sc)
            if forced:
                acts = targets[k]
            else:
                acts = ol.prune_candidates(sc) if danger else []
            res, cpu, _ = ol.fork_lookahead(env, obs, acts, FORK_CONC, HIT_RULE) if acts else ({}, 0.0, 0.0)
            if forced:
                lab, safe = None, None
            elif danger:
                lab, safe = ol.oracle_label(sc, res)
            else:
                lab, safe = teacher, None
            out.append({'k': k, 'teacher': teacher, 'danger': danger, 'oracle': lab, 'safe': safe,
                        'scores': [round(float(v), 4) for v in sc],
                        'outcomes': {str(x): v for x, v in sorted(res.items())},
                        'frames': sum(v['frames'] for v in res.values()), 'child_cpu_s': round(cpu, 4)})
        obs, _, _, _, info = env.step((r['move'], 0))
        if int(info['digest']) != r['digest_after']:
            raise RuntimeError(f'replay digest mismatch after decision {k}')
    write_gz(a.out, out)
    print(json.dumps({'seed': a.seed, 'targets': len(out), 'threads_at_start': threads0,
                      'lookahead_frames': sum(o['frames'] for o in out)}), flush=True)
    os._exit(0)


# ------------------------------------------------------------------ child process: evaluation
def cmd_eval_episode(a):
    """E9's eval-episode (reference = E8 child, shadow argmax) + risk-score traces for gate v2."""
    import torch
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    from risk_aware_teacher import risk_aware_action, risk_aware_scores
    if a.seed not in EVAL_SEEDS:
        sys.exit('not a development evaluation seed')
    ref = e9.reference_checkpoint(a.parent)
    if e8.sha256(ref) != e9.E8_CHILDREN[a.parent]:
        sys.exit('reference checkpoint sha256 mismatch')
    ref_model, _ = torch_ppo.load_policy(str(ref), 'cpu')
    ref_model.eval()
    shadow = []

    class SpyEnv(torch_ppo.TaiseiEnv):
        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            self._spy_obs = obs
            return obs, info

        def step(self, action):
            obs = self._spy_obs
            with torch.no_grad():
                pl, _, _ = ref_model(torch.as_tensor(torch_ppo.skill_features(obs), dtype=torch.float32).unsqueeze(0))
            p = obs['player']
            move = int(action[0] if isinstance(action, (tuple, list)) else action)
            sc = risk_aware_scores(obs)
            rec = {'teacher': risk_aware_action(obs), 'parent': int(pl.argmax(dim=1).item()), 'student': move,
                   'invulnerable': bool(p[7]) if len(p) > 7 else None}
            rec.update(e8.derived({'scores': sc, 'student': move}))
            shadow.append(rec)
            out = super().step(action)
            self._spy_obs = out[0]
            return out

    torch_ppo.TaiseiEnv = SpyEnv
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path,
                    stage_id=1, difficulty=1, practice=False, max_frames=10000)
    rows = []
    reports = torch_ppo.evaluate(cfg, a.checkpoint, episodes=1, seed=a.seed, sampled=False,
                                 trace_callback=rows.append, force_skill_none=True, trace_scores=True)
    if len(rows) != len(shadow):
        sys.exit('trace/shadow length mismatch')
    write_gz(a.trace_out, [e12.compact_row(r) for r in rows])
    write_gz(a.report_out, reports)
    write_gz(a.steps_out, [{'episode': row['seed'], 'action_index': row['action_index'],
                            'alive': bool(row['pre']['alive']), 'post_alive': bool(row['post']['alive']), **sh}
                           for sh, row in zip(shadow, rows)])


def cmd_mech_rollout(a):
    """oracle_lookahead.cmd_rollout for an arbitrary final student (M16 audit protocol, pass 1)."""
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
            move = int(action[0] if isinstance(action, (tuple, list)) else action)
            sc = risk_aware_scores(obs)
            out = super().step(action)
            o2, info = out[0], out[4]
            steps.append({'i': len(steps), 'move': move,
                          'skill': int(action[1]) if isinstance(action, (tuple, list)) else 0,
                          'alive': bool(obs['skill_state'][0]), 'invulnerable': bool(p[7]),
                          'pre_deaths': int(obs['deaths']), 'post_deaths': int(o2['deaths']),
                          'logical_frame': int(obs['logical_frame']),
                          'scores': [round(float(v), 4) for v in sc], 'teacher': ol.first_argmax(sc),
                          'digest_after': int(info['digest'])})
            self._spy = o2
            return out

    torch_ppo.TaiseiEnv = SpyEnv
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, **ol.TASK)
    reports = torch_ppo.evaluate(cfg, a.checkpoint, episodes=1, seed=a.seed, sampled=False, force_skill_none=True)
    write_gz(a.out, steps)
    write_gz(a.report_out, reports)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def provenance(a):
    p = e8.provenance(a)
    p['nothreads_shim'] = {'path': a.nothreads_shim, 'sha256': e8.sha256(a.nothreads_shim),
                           'source_sha256': e8.sha256(HERE / 'oracle_nothreads.c')}
    return p


def _nothreads_env(a):
    pre = os.environ.get('LD_PRELOAD', '')
    return {'TAISEI_LOG_ASYNC': '0', 'LD_PRELOAD': a.nothreads_shim + (':' + pre if pre else '')}


def cmd_fidelity_check(a):
    """Before relabelling: 12 fork-vs-fresh pairs on M16's committed rollouts (first 12 of its fidelity list).
    fork = this script's label mode (nothreads, forced action); fresh = oracle_lookahead fidelity mode;
    both must also equal M16's committed fork outcome."""
    out = pathlib.Path(a.out_dir)
    fdir = out / 'fidelity'
    fdir.mkdir(parents=True, exist_ok=False)
    ref = ROOT / FIDELITY_REF
    sel = json.loads((ref / 'selection.json').read_text())['fidelity'][:N_FIDELITY]
    committed = {(r['seed'], r['i']): r['outcomes'] for s in ol.TRAIN_SEEDS
                 for r in read_gz(ref / f'labels/{s}.audit.jsonl.gz')}
    keys = ('digest_end', 'digest_seq_sha256', 'alive', 'death_frame', 'frames')
    rows, decisions = [], 0
    for s in sorted({f['seed'] for f in sel}):
        mine = [f for f in sel if f['seed'] == s]
        steps = read_gz(ref / f'rollouts/{s}.steps.jsonl.gz')
        upto = max(f['i'] for f in mine) + 1
        rp = fdir / f'{s}.replay.jsonl.gz'
        write_gz(rp, [{'k': r['i'], 'move': r['move'], 'digest_after': r['digest_after']} for r in steps[:upto]])
        if any(r['skill'] for r in steps[:upto]):
            sys.exit('M16 rollout uses skills; replay assumes skill 0')
        tg = {}
        for f in mine:
            tg.setdefault(str(f['i']), []).append(f['action'])
        tf = fdir / f'{s}.targets.json'
        tf.write_text(json.dumps(tg))
        lp = fdir / f'{s}.fork.jsonl.gz'
        p = subprocess.run([sys.executable, __file__, 'label', '--seed', str(s), '--replay', str(rp), '--targets',
                            str(tf), '--out', str(lp)] + _lib(a), capture_output=True, text=True,
                           env={**os.environ, **_nothreads_env(a)})
        if p.returncode != 0:
            sys.exit(f'fork label job failed: {p.stderr[-1500:]}')
        fork = {r['k']: r['outcomes'] for r in read_gz(lp)}
        decisions += upto + sum(v['frames'] for o in fork.values() for v in o.values())
        for f in mine:
            fo = fdir / f'{s}_{f["i"]}_{f["action"]}.fresh.json'
            p = subprocess.run([sys.executable, str(HERE / 'oracle_lookahead.py'), 'fidelity', '--seed', str(s),
                                '--index', str(f['i']), '--action', str(f['action']), '--rollout',
                                str(ref / f'rollouts/{s}.steps.jsonl.gz'), '--out', str(fo),
                                '--hit-rule', HIT_RULE] + _lib(a), capture_output=True, text=True)
            if p.returncode != 0:
                sys.exit(f'fresh fidelity job failed: {p.stderr[-1500:]}')
            fr = json.loads(fo.read_text())
            fk = fork[f['i']][str(f['action'])]
            cm = committed[(s, f['i'])][str(f['action'])]
            decisions += f['i'] + fr['frames']
            rows.append({'seed': s, 'i': f['i'], 'action': f['action'],
                         'fork_eq_fresh': all(fk[k] == fr[k] for k in keys),
                         'fork_eq_m16_committed': all(fk[k] == cm[k] for k in keys),
                         'fork': {k: fk[k] for k in keys}, 'fresh': {k: fr[k] for k in keys}})
    res = {'pairs': len(rows), 'pass': len(rows) >= N_FIDELITY and all(r['fork_eq_fresh'] and r['fork_eq_m16_committed']
                                                                       for r in rows),
           'decisions': decisions, 'reference': FIDELITY_REF, 'rows': rows}
    (out / 'fidelity.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: res[k] for k in ('pairs', 'pass', 'decisions')}))
    return 0 if res['pass'] else 1


class Sched:
    """Up to n concurrent child processes; jobs may enqueue follow-up jobs on success."""

    def __init__(self, n, meta, meta_path):
        self.n, self.meta, self.meta_path, self.q, self.run = n, meta, meta_path, [], {}

    def add(self, name, argv, cand=None, env=None, then=None, out=None):
        self.q.append(dict(name=name, argv=argv, cand=cand, env=env, then=then, out=out))

    def loop(self):
        while self.q or self.run:
            while self.q and len(self.run) < self.n:
                j = self.q.pop(0)
                if j['out'] and pathlib.Path(j['out']).exists():  # resume: already done
                    self.meta['jobs'].append({'job': j['name'], 'cand': j['cand'], 'rc': 0, 'resumed': True})
                    if j['then']:
                        j['then']()
                    continue
                log = open(pathlib.Path(self.meta_path).parent / 'logs' / f'{j["name"]}.log', 'w')
                p = subprocess.Popen(j['argv'], stdout=log, stderr=subprocess.STDOUT,
                                     env={**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                                          **(j['env'] or {})})
                self.run[j['name']] = (p, time.time(), j, log)
            time.sleep(0.5)
            for name in list(self.run):
                p, t0, j, log = self.run[name]
                if p.poll() is None:
                    if time.time() - t0 > JOB_TIMEOUT_S:
                        p.kill()
                    continue
                log.close()
                del self.run[name]
                self.meta['jobs'].append({'job': name, 'cand': j['cand'], 'rc': p.returncode,
                                          'wall_s': round(time.time() - t0, 1)})
                pathlib.Path(self.meta_path).write_text(json.dumps(self.meta, indent=1, sort_keys=True) + '\n')
                print(json.dumps(self.meta['jobs'][-1]), flush=True)
                if p.returncode == 0 and j['then']:
                    j['then']()


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    fid = json.loads((out / 'fidelity.json').read_text())
    if not fid.get('pass'):
        sys.exit('fidelity check did not pass; refusing to relabel')
    (out / 'logs').mkdir(exist_ok=True)
    meta_path = out / 'jobs.json'
    meta = {'provenance': provenance(a), 'jobs': [], 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    sch = Sched(a.nproc, meta, meta_path)
    me = [sys.executable, __file__]

    def evals(arm, parent):
        def f():
            c = cand(arm, parent)
            for s in EVAL_SEEDS:
                pre = out / c / f'eval_{s}'
                sch.add(f'eval_{c}_{s}', me + ['eval-episode', '--parent', str(parent), '--checkpoint',
                                              str(out / c / 'model.pt'), '--seed', str(s),
                                              '--trace-out', f'{pre}.trace.jsonl.gz',
                                              '--report-out', f'{pre}.report.jsonl.gz',
                                              '--steps-out', f'{pre}.steps.jsonl.gz'] + _lib(a),
                        cand=c, out=f'{pre}.report.jsonl.gz')
            if parent == MECH_PARENT:
                mech(arm, parent)
            card(arm, parent)
        return f

    def mech(arm, parent):
        c = cand(arm, parent)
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
                sch.add(f'mechlabel_{c}_{s}', [sys.executable, str(HERE / 'oracle_lookahead.py'), 'label', '--seed', str(s),
                                               '--rollout', str(mdir / f'rollouts/{s}.steps.jsonl.gz'),
                                               '--selection', str(mdir / 'selection.json'), '--max-conc', str(FORK_CONC),
                                               '--out', str(mdir / f'labels/{s}.audit.jsonl.gz'),
                                               '--bench-out', str(mdir / f'labels/{s}.bench.jsonl.gz'),
                                               '--meta-out', str(mdir / f'labels/{s}.meta.json'),
                                               '--hit-rule', HIT_RULE] + _lib(a),
                        cand=c, env=_nothreads_env(a), out=str(mdir / f'labels/{s}.meta.json'))
        for s in MECH_SEEDS:
            sch.add(f'mechroll_{c}_{s}', me + ['mech-rollout', '--checkpoint', str(out / c / 'model.pt'), '--seed', str(s),
                                               '--out', str(mdir / f'rollouts/{s}.steps.jsonl.gz'),
                                               '--report-out', str(mdir / f'rollouts/{s}.report.jsonl.gz')] + _lib(a),
                    cand=c, then=after_rollout, out=str(mdir / f'rollouts/{s}.report.jsonl.gz'))

    def card(arm, parent):
        c = cand(arm, parent)
        cd = out / c / 'card_sample'
        cd.mkdir(exist_ok=True)
        logs = [read_gz(out / c / 'relabel' / f'it{it}.steps.jsonl.gz') for it in range(SPEC['iterations'])]
        sample = card_sample(logs)
        (cd / 'sample.json').write_text(json.dumps(sample))
        by = {}
        for it, ep, k in sample:
            by.setdefault((it, ep), []).append(k)
        for (it, ep), ks in sorted(by.items()):
            rows = [r for r in logs[it] if r['ep'] == ep]
            upto = max(ks) + 1
            rp = cd / f'it{it}_{ep}.replay.jsonl.gz'
            if not rp.exists():
                write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after'],
                               'teacher': r['teacher']} for r in rows[:upto]])
            tf = cd / f'it{it}_{ep}.targets.json'
            tf.write_text(json.dumps({str(k): list(range(18)) for k in ks}))
            sch.add(f'card_{c}_it{it}_{ep}', me + ['label', '--seed', str(ep), '--replay', str(rp), '--targets', str(tf),
                                                   '--out', str(cd / f'it{it}_{ep}.labels.jsonl.gz')] + _lib(a),
                    cand=c, env=_nothreads_env(a), out=str(cd / f'it{it}_{ep}.labels.jsonl.gz'))

    order = [(arm, p) for arm in ARMS for p in PARENTS] if a.order == 'arm' else [(arm, p) for p in PARENTS for arm in ARMS]
    for arm, parent in order:
        c = cand(arm, parent)
        sch.add(f'train_{c}', me + ['train', '--arm', arm, '--parent', str(parent), '--out-dir', str(out / c),
                                    '--nothreads-shim', a.nothreads_shim] + _lib(a),
                cand=c, then=evals(arm, parent), out=str(out / c / 'model.pt'))
    sch.loop()
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta_path.write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    return finalize(out)


# ------------------------------------------------------------------ aggregation (pure)
def _mechanism(out, c):
    mdir = pathlib.Path(out) / c / 'mech'
    if not (mdir / 'selection.json').exists():
        return None
    rolls = {s: read_gz(mdir / f'rollouts/{s}.steps.jsonl.gz') for s in MECH_SEEDS}
    if ol.select_states(rolls, anchor='hit', n_bench=0) != json.loads((mdir / 'selection.json').read_text()):
        raise RuntimeError(f'{c}: mechanism selection does not reproduce')
    states, frames, replay = [], 0, 0
    for s in MECH_SEEDS:
        lp = mdir / f'labels/{s}.audit.jsonl.gz'
        if not lp.exists():
            return None
        meta = json.loads((mdir / f'labels/{s}.meta.json').read_text())
        frames += meta['lookahead_frames']
        replay += meta['replayed_decisions']
        for r in read_gz(lp):
            outc = {int(k): v for k, v in r['outcomes'].items()}
            lab, safe = ol.oracle_label(r['scores'], outc)
            states.append({'stratum': r['stratum'], 'pre_hit': r['in_pre_hit_window'], 'teacher': r['teacher'],
                           'student': r['student'], 'oracle': lab, 'safe': safe})
    reps = {s: read_gz(mdir / f'rollouts/{s}.report.jsonl.gz')[0] for s in MECH_SEEDS}
    pre = [x for x in states if x['stratum'] == 'pre_hit']
    return {'states': len(states), 'student_prehit': ol.quality(pre, 'student'),
            'teacher_prehit': ol.quality(pre, 'teacher'),
            'student_uniform': ol.quality([x for x in states if x['stratum'] == 'uniform'], 'student'),
            'rollouts': {str(s): {'alive_frames': r['alive_frames'], 'deaths': r['deaths']} for s, r in reps.items()},
            'decisions': {'rollouts': sum(len(v) for v in rolls.values()), 'replay': replay, 'lookahead': frames}}


def _card(out, c, arm, logs, train_log):
    cd = pathlib.Path(out) / c / 'card_sample'
    sample = [tuple(x) for x in json.loads((cd / 'sample.json').read_text())] if (cd / 'sample.json').exists() else []
    if not sample or sample != card_sample(logs):
        return None, 0
    import numpy as np
    agg = np.load(pathlib.Path(out) / c / 'aggregate_labels.npz')
    final = agg['final'].tolist()
    gidx = {}
    off = 0
    for it, lg in enumerate(logs):
        for g, r in enumerate(lg):
            gidx[(it, r['ep'], r['k'])] = off + g
        off += len(lg)
    rows, dec = [], 0
    for it, ep in sorted({(it, ep) for it, ep, _ in sample}):
        lp = cd / f'it{it}_{ep}.labels.jsonl.gz'
        if not lp.exists():
            return None, 0
        for r in read_gz(lp):
            outc = {int(k): v for k, v in r['outcomes'].items()}
            safe = [x for x in range(18) if outc[x]['alive']]
            lab = final[gidx[(it, ep, r['k'])]]
            rows.append({'label': lab, 'teacher': r['teacher'], 'safe': safe,
                         'margin': sorted(r['scores'], reverse=True)[0] - sorted(r['scores'], reverse=True)[1]})
            dec += r['frames']
        dec += len(read_gz(cd / f'it{it}_{ep}.replay.jsonl.gz'))
    den = [r for r in rows if r['safe']]
    hist = [0] * 18
    for v in final:
        hist[v] += 1
    teacher = agg['teacher'].tolist()
    nrel = sum(rec.get('relabel', {}).get('relabelled_states', 0) for rec in train_log)
    card = {
        'name': f'{c}_final_aggregate', 'task': TASK_ID, 'arm': arm, 'files': ['aggregate_labels.npz', 'relabel/'],
        'features_saved': False,
        'features_note': 'features (80000 x 546 float32 = 175 MB) exceed the 60 MB limit; states are reproducible '
                         'from the episode seeds and the recorded moves (relabel/it*.steps.jsonl.gz, digests checked)',
        'source_policy': f'E8 child of {c.split("_")[-1]} (init), on-policy DAgger rollouts, beta = 0',
        'source_checkpoint_sha256': e9.E8_CHILDREN[int(c.split('_')[-1])],
        'labels': ('teacher (risk_aware_teacher E2) everywhere except the 120-decision pre-hit windows, which carry '
                   'the M16 pruned oracle label' if arm == 'ORACLE' else 'teacher (risk_aware_teacher E2) everywhere'),
        'game_seeds': {'train': sorted({r['ep'] for lg in logs for r in lg}), 'dev_eval_used': [], 'sealed_used': []},
        'episodes': len({r['ep'] for lg in logs for r in lg}), 'states': len(final),
        'action_histogram': hist, 'stay_share': sum(hist[a] for a in (0, 9)) / len(final),
        'teacher_label_stay_share': sum(1 for v in teacher if v % 9 == 0) / len(teacher),
        'relabelled_states': nrel, 'labels_differing_from_teacher': sum(x != y for x, y in zip(final, teacher)),
        'near_tie_share_top2_margin_lt_1_on_sample': mean(float(r['margin'] < 1) for r in rows),
        'oracle_fatal_label_rate_sample': {
            'sample_size': len(rows), 'nonempty_safe_set': len(den),
            'final_label_fatal': sum(r['label'] not in r['safe'] for r in den),
            'final_label_fatal_rate': (sum(r['label'] not in r['safe'] for r in den) / len(den)) if den else None,
            'teacher_label_fatal_rate': (sum(r['teacher'] not in r['safe'] for r in den) / len(den)) if den else None,
            'sampling': f'uniform over pre-step-alive vulnerable states of the aggregate, seed {CARD_SAMPLE_SEED}; '
                        'full 18-action lookahead H=60, K_HOLD=8, alive_drop'},
        'known_defects': [
            'Oracle continuation = 8-frame hold then the E2 teacher: "safe" means safe under that continuation (QA-4).',
            'Horizon 60 frames (M19 tests 120).',
            'Pruned oracle: non-danger states inside windows keep the teacher label without lookahead.',
        ],
    }
    win = 0
    for lg in logs:
        for s, rows_ep in split_episodes(lg).items():
            win += len(relabel_targets(rows_ep))
    card['share_within_120_decisions_before_a_hit_of_labelling_policy'] = win / len(final)
    return card, dec


def aggregate(out):
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text())
    fid = json.loads((out / 'fidelity.json').read_text())
    teacher_ref = json.loads((ROOT / TEACHER_FILE).read_text())['arms'][TEACHER_ARM]['per_seed_alive_frames']
    res = {'schema': 'e13_oracle_relabel_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'spec': {**SPEC, 'window': WINDOW, 'hit_rule': HIT_RULE, 'K_hold': ol.K_HOLD, 'H': ol.HORIZON,
                    'prune_top': ol.PRUNE_TOP, 'danger_max_score': ol.DANGER_MAX_SCORE, 'label_cap': LABEL_CAP,
                    'budget': BUDGET},
           'fidelity_check': {k: fid[k] for k in ('pairs', 'pass', 'decisions', 'reference')},
           'eval_seeds': EVAL_SEEDS, 'sealed_final_seeds_used': 0, 'candidates': {},
           'failed_jobs': [j for j in jobs['jobs'] if j.get('rc') not in (0, None)]}
    means, complete, bombs_oracle = {}, True, 0
    for arm in ARMS:
        for parent in PARENTS:
            c = cand(arm, parent)
            d = out / c
            ent = {'arm': arm, 'parent': parent}
            tl = d / 'train.jsonl'
            train_log = e8.read_jsonl(tl) if tl.exists() else []
            if len(train_log) != SPEC['iterations'] or not (d / 'model.pt').exists():
                complete = False
                res['candidates'][c] = dict(ent, status='incomplete')
                continue
            logs = [read_gz(d / 'relabel' / f'it{it}.steps.jsonl.gz') for it in range(SPEC['iterations'])]
            ent['training'] = [{k: v for k, v in r.items() if k not in ('episodes', 'teacher_action_histogram',
                                                                       'label_action_histogram')} for r in train_log]
            ent['training_episode_seeds'] = [e['seed'] for r in train_log for e in r['episodes']]
            ent['model_sha256'] = e8.sha256(d / 'model.pt')
            reps, rows, steps, per_seed = [], [], [], []
            for s in EVAL_SEEDS:
                rp = d / f'eval_{s}.report.jsonl.gz'
                if not rp.exists():
                    complete = False
                    per_seed.append({'seed': s, 'status': 'not_run'})
                    continue
                rep = read_gz(rp)[0]
                tr = [e12.expand_row(r) for r in read_gz(d / f'eval_{s}.trace.jsonl.gz')]
                st = e8.load_steps(d / f'eval_{s}.steps.jsonl.gz')
                if len(tr) != len(st) or len(tr) != rep['frames']:
                    raise ValueError(f'{c} {s}: trace/steps/report length mismatch')
                reps.append(rep)
                rows += tr
                steps += st
                per_seed.append({'seed': s, 'alive': rep['alive_frames'], 'deaths': rep['deaths'],
                                 'frames': rep['frames'], 'divergence_step_vs_e8_child': e8.divergence_step(st),
                                 'beyond_teacher': rep['alive_frames'] > teacher_ref[s - 42152]})
            ent['per_seed'] = per_seed
            if reps:
                alive = [r['alive_frames'] for r in reps]
                ent['mean_alive'] = mean(alive)
                ent['bombs_used'] = sum(r['bombs_used'] for r in reps)
                ent['clears'] = sum(bool(r['cleared']) for r in reps)
                ent['timeouts_10k_not_clears'] = sum(bool(r['truncated'] and not r['cleared']) for r in reps)
                ent['beyond_teacher_count'] = sum(p.get('beyond_teacher', False) for p in per_seed)
                audit = survival_dodge_audit.analyze(rows)['metrics']
                ent['audit_v2'] = {k: audit[k] for k in (
                    'hit_transitions', 'pre_vulnerable_death_transitions', 'fatal_boundary_decisions',
                    'fatal_outward_command_decisions', 'fraction_vulnerable_steps_near_boundary',
                    'fraction_vulnerable_steps_command_outward', 'fraction_vulnerable_steps_pinned')}
                fz = idle_audit.analyze_v2(rows, movement_mask=False)
                fz.pop('schema')
                ent['freeze'] = fz
                ent['m2_agreement'] = e12.agreement_summary(steps)
                if arm == 'ORACLE':
                    bombs_oracle += ent['bombs_used']
            if len(reps) == len(EVAL_SEEDS):
                means.setdefault(parent, {})[arm] = ent['mean_alive']
            # decisions (budget accounting)
            dec = {'train_rollouts': SPEC['iterations'] * SPEC['steps'],
                   'relabel_replay': sum(r['relabel'].get('replay_decisions', 0) for r in train_log),
                   'relabel_lookahead': sum(r['relabel'].get('lookahead_frames', 0) for r in train_log),
                   'eval': sum(r['frames'] for r in reps)}
            mech = _mechanism(out, c) if parent == MECH_PARENT else None
            if mech:
                ent['mechanism'] = mech
                dec['mechanism'] = sum(mech['decisions'].values())
            card, card_dec = _card(out, c, arm, logs, train_log)
            if card:
                (d / 'DATASET_CARD.json').write_text(json.dumps(card, indent=1, sort_keys=True) + '\n')
                ent['dataset_card'] = f'{c}/DATASET_CARD.json'
            dec['dataset_card_sample'] = card_dec
            dec['total'] = sum(dec.values())
            dec['budget'] = BUDGET
            ent['decisions'] = dec
            if arm == 'ORACLE':
                ent['relabel_totals'] = {k: sum(r['relabel'].get(k, 0) for r in train_log) for k in (
                    'hits', 'candidate_targets', 'relabelled_states', 'danger_states', 'label_changed',
                    'changed_teacher_death_within_hold', 'changed_teacher_death_after_hold',
                    'changed_with_empty_safe_set', 'dropped_at_cap')}
            res['candidates'][c] = ent
    # paired comparison
    pairs, paired = {}, {}
    for parent in PARENTS:
        m = means.get(parent, {})
        if 'ORACLE' in m and 'CONTROL' in m:
            pairs[parent] = (m['CONTROL'], m['ORACLE'])
            o = {p['seed']: p for p in res['candidates'][cand('ORACLE', parent)]['per_seed']}
            cc = {p['seed']: p for p in res['candidates'][cand('CONTROL', parent)]['per_seed']}
            paired[str(parent)] = [{'seed': s, 'oracle': o[s]['alive'], 'control': cc[s]['alive'],
                                    'diff': o[s]['alive'] - cc[s]['alive'],
                                    'divergence_step_oracle': o[s]['divergence_step_vs_e8_child'],
                                    'divergence_step_control': cc[s]['divergence_step_vs_e8_child']}
                                   for s in EVAL_SEEDS]
    res['paired_per_seed'] = paired
    mo = res['candidates'].get(cand('ORACLE', MECH_PARENT), {}).get('mechanism')
    mc = res['candidates'].get(cand('CONTROL', MECH_PARENT), {}).get('mechanism')
    ro = mo['student_prehit']['oracle_fatal_rate'] if mo else None
    rc = mc['student_prehit']['oracle_fatal_rate'] if mc else None
    res['mechanism_check'] = {'oracle_student_prehit_fatal_rate': ro, 'control_student_prehit_fatal_rate': rc,
                              'required': f'oracle <= {1 - MECH_REL_REDUCTION} x control',
                              'relative_reduction': (1 - ro / rc) if (ro is not None and rc) else None,
                              'pass': mechanism_pass(ro, rc)}
    if not (mo and mc):
        complete = False
    v, ev = verdict_h17(pairs, bombs_oracle == 0, res['mechanism_check']['pass'], complete)
    res['verdict'] = {'H17': v}
    res['verdict_evidence'] = ev
    res['control_vs_committed_e9_on'] = {
        str(p): {'control_mean': means.get(p, {}).get('CONTROL'), 'e9_on_committed_mean': E9_ON_MEANS[p],
                 'relative_difference': ((means[p]['CONTROL'] - E9_ON_MEANS[p]) / E9_ON_MEANS[p])
                 if 'CONTROL' in means.get(p, {}) else None}
        for p in PARENTS}
    res['control_vs_committed_e9_on_flag_gt_15pct'] = any(
        abs(x['relative_difference']) > E9_REPRO_FLAG for x in res['control_vs_committed_e9_on'].values()
        if x['relative_difference'] is not None)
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
    s.add_argument('--order', choices=['arm', 'parent'], default='arm')
    s = sub.add_parser('train'); lib(s); s.add_argument('--arm', choices=ARMS, required=True)
    s.add_argument('--parent', type=int, choices=PARENTS, required=True); s.add_argument('--out-dir', required=True)
    s.add_argument('--nothreads-shim', required=True)
    s.add_argument('--smoke-seed', type=int, help='engineering check only (47900-47999)')
    s.add_argument('--smoke-steps', type=int, help='engineering check only (1 iteration of N decisions)')
    s = sub.add_parser('label'); lib(s); s.add_argument('--seed', type=int, required=True)
    s.add_argument('--replay', required=True); s.add_argument('--targets', required=True); s.add_argument('--out', required=True)
    s = sub.add_parser('eval-episode'); lib(s); s.add_argument('--parent', type=int, choices=PARENTS, required=True)
    for k in ('--checkpoint', '--trace-out', '--report-out', '--steps-out'):
        s.add_argument(k, required=True)
    s.add_argument('--seed', type=int, required=True)
    s = sub.add_parser('mech-rollout'); lib(s); s.add_argument('--checkpoint', required=True)
    s.add_argument('--seed', type=int, required=True); s.add_argument('--out', required=True)
    s.add_argument('--report-out', required=True)
    for name in ('recompute', 'finalize'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = p.parse_args(argv)
    if getattr(a, 'seed', None) is not None and a.mode == 'label' and a.seed in FORBIDDEN:
        sys.exit('label: forbidden seed')
    return {'fidelity-check': cmd_fidelity_check, 'run': cmd_run, 'train': cmd_train, 'label': cmd_label,
            'eval-episode': cmd_eval_episode, 'mech-rollout': cmd_mech_rollout,
            'finalize': lambda x: finalize(x.evidence_dir), 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
