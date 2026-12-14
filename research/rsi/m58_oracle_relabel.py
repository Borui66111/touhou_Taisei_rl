#!/usr/bin/env python3
"""M58 / E26: targeted hindsight-oracle relabelling of the last 15 decisions before each training-rollout hit, on
the E24 students (claude/taisei-rsi-worker-brief-20261201-c.md task M58; strategy claude/taisei-rsi-strategy-ppo-v2.md).

Preregistration: ledger PREREGISTRATION below (committed and pushed before the native run).

H58: relabelling each training-rollout hit's last 15 pre-hit decisions with an oracle-safe action (loss weight 5)
  reduces Stage 1 Easy deaths of the E24 students relative to an identical teacher-label DAgger continuation.

Parents: the three committed M54 children evidence/m54_stage3_curriculum_20261201/e24_s3cur_of_{48500,48600,48700}/
  model.pt (612-input TSKILL3 v1, sha256 checked against that dir's SHA256SUMS), loaded through
  e23_tskill3_aux.install_tskill3 exactly as M54 evaluated them; their saved Adam state is continued (lr 1e-3 checked).
Arms (both from the same parent, same seed sequence, same RNG streams):
  CONTROL  the M54 driver's Stage 1 iteration path, Stage 1 Easy only: 4 iterations x 25,000 decisions, beta = 0
           (student-driven), wall mask ON in the rollouts (the student executes the argmax of its wall-masked
           movement logits), labels = teacher v3-m3 (first argmax of risk_aware_scores_geom(obs, raw bullets, margin
           3), M36/M37; on Stage 1 v3.1 == v3-m3, M49/M54), aggregate = these 4 iterations only, refit after every
           iteration with e7_dagger.fit unchanged (4 epochs, batch 512, lr 1e-3, hard CE + 0.1 x CE(skill NONE)).
           Written deviation (both arms): training episodes use a 20k cap (M54: 10k). At 10k the rollouts stop before
           most of the stage-boss fight, where M57 located 116/152 Stage 1 hits (17/40 E24 eval hits are after
           decision 10,000), and a 10,000-decision rollout of these students on 71600 had no hit at all.
  ORACLE   identical, plus a relabel step before each fit. For every hit (pre alive -> post not alive at one
           decision, b33a766 rule) in that iteration's rollout, the decision states k = 1..15 before the hit
           decision (same episode); an offset is SKIPPED and counted if s < 0 or s is before the previous hit's
           respawn end (first later decision whose pre-state is alive and not invulnerable; M57 rule). Oracle on each
           state = M57's code path: for each of the 18 moves, hold it K = 8 frames, then follow a continuation for
           H = 120 frames (m25.continuation_policy, hit rule alive_drop); continuation set {v3-m3 teacher (unmasked
           first argmax, margin 3), the current student = the model that produced the rollout (mask on, argmax)};
           the student continuation is run only for teacher-fatal moves (exact for the safe set). Label: the v3-m3
           label if oracle-safe; otherwise the highest-scoring v3-m3 action among the oracle-safe actions (first
           maximum); empty safe set -> keep the v3-m3 label and count the state. Weights: window states with a
           non-empty safe set ("relabelled states") get loss weight 5, all others 1; per minibatch the weights are
           normalised to mean 1 (w / mean(w) over the minibatch) and multiply the per-sample movement CE (the skill
           CE term is unweighted, as in e7_dagger.fit). The weight 5 and window 15 are fixed a priori.
  One process per rollout, per relabel episode and per fit (native Taisei is initialised once per process); the
  model, Adam state, torch / numpy / python RNG states, the fit generator and the next seed are carried in work-dir
  files. Relabel processes run single-threaded Taisei (oracle_nothreads shim, TAISEI_LOG_ASYNC=0, 1 torch thread).
Training seeds: 70500+ (48500), 71600+ (71600 = 48600), 72700+ (48700), block width 800; disjoint from dev
  42152-42167, sealed 43000-43099, 47000-47999, 50500-58799, M54 60500-66499 and E25 66500-69699 (fail closed).
Primary evaluation (the M51 / M54 eval path, run by m54_stage3_curriculum.py episode, unchanged): Stage 1 Easy, 16 dev
  seeds 42152-42167, 20k cap, wall mask on, deterministic argmax, skills NONE.
Criteria (brief M58 verbatim; per candidate p, ORACLE vs its own CONTROL; D = total deaths over the 16 episodes,
  C = clears):
  SUPPORTED     all of: sum_p D(ORACLE) <= 0.75 x sum_p D(CONTROL); D(ORACLE) < D(CONTROL) on >= 2/3 candidates;
                C(ORACLE) >= C(CONTROL) - 1 on every candidate; Bombs 0; fatal outward-wall 0 (both over all primary
                episodes of both arms).
  FALSIFIED     sum_p D(ORACLE) >= sum_p D(CONTROL).
  INDETERMINATE otherwise; any incomplete candidate (failed or missing training or eval episode, budget stop) ->
                INDETERMINATE.
Report only (decided before the run): relabelled-state count and share per iteration, label-change rate vs v3-m3
  inside the windows, empty-safe-set count, skipped offsets; on each arm's primary eval hits the M57 avoidable-error
  rate at k = 1 and k = 15 (continuations {v3-m3, the arm's child}; cap 0.6M oracle frames for both arms together,
  worst case 18 x 2 x 128 per state; if the full set exceeds it, a fixed random sample of 30 hits per arm, seed 58);
  hits by segment / boss phase (m51.segment_labels); clear-as-cap (20,000 if won else alive frames) and mean alive;
  distinct first-hit decisions (F2); Stage 3 retention (Stage 3 Easy dev 42152-42159, 10k cap, both arms, vs the
  parent's committed M54 Stage 3 eval); DATASET_CARD per arm and candidate (QA-12 collapsed near-tie field, relabel
  counts, oracle-fatal sample n = 100 = 50 window states + 50 other states, uniform within stratum, seed 1717,
  M25_BESTOF_H120 lazy query of the training label and the v3-m3 label via e13b, as the M54 card).
Budget: CONTROL <= 600,000 decisions per candidate, ORACLE <= 2,400,000 per candidate (rollouts + relabel replays and
  oracle frames + evaluation + card), hard stop 9,000,000 total; anatomy (report-only) <= 600,000 oracle frames, its
  replays charged to the total. An episode, relabel or card job starts only if spent + its worst case stays within
  the hard stops. After ORACLE iteration 1 (index 0) the projection spent + 3 x (25,000 + iteration-1 relabel cost)
  + 320,240 + 80,120 must be <= 2,400,000, else that candidate stops (INDETERMINATE by rule, no silent subsampling).
  Every job <= 2 h.

Modes: checks (before the preregistration) / run (parent) / rollout / relabel / fit / fresh / anatomy (children) /
  finalize / recompute (pure).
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
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

PREREGISTRATION = 'T-20261128-179'
TASK_ID = 'M58'
PARENTS = [48500, 48600, 48700]
ARMS = ('control', 'oracle')
M54_DIR = HERE / 'evidence' / 'm54_stage3_curriculum_20261201'
M54_SCRIPT = HERE / 'm54_stage3_curriculum.py'
ITERATIONS, STEPS, BETA = 4, 25_000, 0.0
LR, BATCH, EPOCHS = 1e-3, 512, 4
WINDOW, WEIGHT = 15, 5.0
TRAIN_CAP = 20_000      # deviation from M54's 10k, both arms (see the docstring)
BLOCK = {48500: 70500, 48600: 71600, 48700: 72700}
BLOCK_WIDTH = 800
S1_EVAL, S1_CAP = list(range(42152, 42168)), 20_000
S3_EVAL, S3_CAP = list(range(42152, 42160)), 10_000
SEALED = set(range(43000, 43100))
FORBIDDEN_RANGES = [(42152, 42167), (43000, 43099), (47000, 47999), (50500, 58799), (60500, 69699)]
HARD_STOP = {'control': 600_000, 'oracle': 2_400_000}
HARD_STOP_TOTAL = 9_000_000
K_HOLD, H = 8, 120
MARGIN = 3.0
PER_STATE_WORST = 18 * 2 * (K_HOLD + H)       # 4,608 lookahead frames per oracle state (both continuations)
EP_SLACK = 15
S1_EVAL_WORST, S3_EVAL_WORST = 16 * (S1_CAP + EP_SLACK), 8 * (S3_CAP + EP_SLACK)
SUPPORT_RATIO = 0.75
ANATOMY_OFFSETS = (1, 15)
ANATOMY_CAP, ANATOMY_SAMPLE, ANATOMY_SEED = 600_000, 30, 58
CARD_N_WINDOW, CARD_N_OTHER, CARD_SEED = 50, 50, 1717
CARD_WORST_PER_STATE = 2 * 2 * 120
JOB_TIMEOUT_S = 2 * 3600
CHECK_EVAL_SEED = 42152
N_FIDELITY, FIDELITY_SEED, N_FULL = 20, 5858, 5
FIDELITY_KEYS = ('digest_end', 'digest_seq_sha256', 'alive', 'death_frame', 'frames')


def cand(arm, parent):
    return f'{arm}_{parent}'


def parent_model(parent):
    return M54_DIR / f'e24_s3cur_of_{parent}' / 'model.pt'


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_gz(path, rows):
    with gzip.GzipFile(path, 'wb', mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r, sort_keys=True) + '\n').encode())


def read_gz(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def committed_sha(sums_dir, rel):
    for line in (sums_dir / 'SHA256SUMS').read_text().splitlines():
        d, n = line.split('  ', 1)
        if n == rel:
            return d
    raise KeyError(rel)


def parent_sha(parent):
    return committed_sha(M54_DIR, f'e24_s3cur_of_{parent}/model.pt')


# ------------------------------------------------------------------ pure helpers (tested)
def forbidden(seed):
    return any(lo <= seed <= hi for lo, hi in FORBIDDEN_RANGES)


def seed_ok(parent, seed):
    base = BLOCK[parent]
    return base <= seed < base + BLOCK_WIDTH and not forbidden(seed)


def by_episode(log):
    """Step-log rows grouped by episode seed, in order: {ep: [rows]} (each row's 'k' == its index)."""
    eps = {}
    for r in log:
        eps.setdefault(r['ep'], []).append(r)
    for ep, rows in eps.items():
        if [r['k'] for r in rows] != list(range(len(rows))):
            raise ValueError(f'episode {ep}: non-contiguous step indices')
    return eps


def hits(rows, alive=lambda r: r['alive'], post_alive=lambda r: r['post_alive']):
    return [i for i, r in enumerate(rows) if alive(r) and not post_alive(r)]


def respawn_end(rows, h, alive=lambda r: r['alive'], inv=lambda r: r['invulnerable']):
    return next((j for j in range(h + 1, len(rows)) if alive(rows[j]) and not inv(rows[j])), None)


def window_plan(rows, offsets=range(1, WINDOW + 1), alive=lambda r: r['alive'], post_alive=lambda r: r['post_alive'],
                inv=lambda r: r['invulnerable']):
    """[{'hit', 'hit_n', 'k', 's' (None if skipped), 'skip'}] for every hit and offset (M57's rule)."""
    hs = hits(rows, alive, post_alive)
    out = []
    for n, h in enumerate(hs):
        floor = 0
        if n > 0:
            re = respawn_end(rows, hs[n - 1], alive, inv)
            floor = re if re is not None else h + 1
        for k in offsets:
            s = h - k
            skip = 'before_frame0' if s < 0 else ('before_previous_respawn_end' if s < floor else None)
            out.append({'hit': h, 'hit_n': n, 'k': k, 's': None if skip else s, 'skip': skip})
    return out


def first_max(scores, among):
    """First action (in index order) among `among` with the maximum score."""
    best = None
    for a in sorted(among):
        if best is None or scores[a] > scores[best]:
            best = a
    return best


def relabel_decision(m3_label, scores, safe):
    """-> (label, kind) with kind in {'kept', 'changed', 'empty'} (brief M58 rule)."""
    if not safe:
        return int(m3_label), 'empty'
    if m3_label in safe:
        return int(m3_label), 'kept'
    return int(first_max(scores, safe)), 'changed'


def best_of_safe(teacher, student):
    """teacher: {a: outcome}; student: {a: outcome} for teacher-fatal actions only -> (safe, witness)."""
    safe, wit = [], {}
    for a in range(18):
        if teacher[str(a)]['alive']:
            safe.append(a)
            wit[a] = 'teacher'
        elif str(a) in student and student[str(a)]['alive']:
            safe.append(a)
            wit[a] = 'student'
    return safe, wit


def merge_relabel(log, m3, rows_by_state):
    """log: the iteration's step log; m3: v3-m3 labels (aligned with log); rows_by_state: {(ep, k): relabel row}.
    -> (final labels, weights, per-state window records, stats). Pure; fails closed on a missing window state."""
    final, weight = [int(x) for x in m3], [1.0] * len(m3)
    gidx = {(r['ep'], r['k']): g for g, r in enumerate(log)}
    stats = {'hits': 0, 'window_offsets': 0, 'skipped': 0, 'skipped_by_reason': {}, 'window_states': 0,
             'relabelled_states': 0, 'kept': 0, 'changed': 0, 'empty': 0}
    recs = []
    for ep, rows in by_episode(log).items():
        plan = window_plan(rows)
        stats['hits'] += len({p['hit'] for p in plan})
        for p in plan:
            stats['window_offsets'] += 1
            if p['s'] is None:
                stats['skipped'] += 1
                stats['skipped_by_reason'][p['skip']] = stats['skipped_by_reason'].get(p['skip'], 0) + 1
                continue
            key = (ep, p['s'])
            if key not in rows_by_state:
                raise KeyError(f'relabel row missing for {key}')
            row = rows_by_state[key]
            g = gidx[key]
            if int(row['m3']) != int(m3[g]):
                raise RuntimeError(f'relabel v3-m3 label differs from the rollout at {key}')
            lab, kind = relabel_decision(int(m3[g]), row['scores'], row['safe'])
            stats['window_states'] += 1
            stats[kind] += 1
            final[g] = lab
            if kind != 'empty':
                weight[g] = WEIGHT
                stats['relabelled_states'] += 1
            recs.append({'g': g, 'ep': ep, 'k': p['s'], 'hit': p['hit'], 'offset': p['k'], 'kind': kind,
                         'm3': int(m3[g]), 'label': lab, 'safe_n': len(row['safe'])})
    n = len(m3)
    stats['states'] = n
    stats['relabelled_share'] = stats['relabelled_states'] / n if n else None
    stats['label_change_rate_in_windows'] = stats['changed'] / stats['window_states'] if stats['window_states'] else None
    return final, weight, recs, stats


def window_targets(log):
    """{ep: sorted window states} of the iteration's step log (relabel jobs)."""
    out = {}
    for ep, rows in by_episode(log).items():
        ss = sorted({p['s'] for p in window_plan(rows) if p['s'] is not None})
        if ss:
            out[ep] = ss
    return out


def oracle_projection(spent, relabel_it0):
    return spent + (ITERATIONS - 1) * (STEPS + relabel_it0) + S1_EVAL_WORST + S3_EVAL_WORST


def verdict_h58(D, C, guard, complete):
    """D, C: {arm: {parent: deaths / clears over the 16 primary episodes}}; guard: {'bombs', 'fatal_outward'} summed
    over all primary episodes of both arms; complete: every candidate trained and evaluated in full."""
    ev = {'evaluation_complete': bool(complete)}
    if not complete or any(len(D.get(a, {})) != len(PARENTS) or len(C.get(a, {})) != len(PARENTS) for a in ARMS):
        return 'INDETERMINATE', dict(ev, reason='incomplete candidate (infrastructure failure or budget stop)')
    so, sc = sum(D['oracle'].values()), sum(D['control'].values())
    fewer = sum(D['oracle'][p] < D['control'][p] for p in PARENTS)
    clears_ok = all(C['oracle'][p] >= C['control'][p] - 1 for p in PARENTS)
    ev.update({'sum_deaths_oracle': so, 'sum_deaths_control': sc, 'ratio': so / sc if sc else None,
               'candidates_fewer_deaths': fewer, 'clears_within_1_every_candidate': clears_ok,
               'deaths': {a: {str(p): D[a][p] for p in PARENTS} for a in ARMS},
               'clears': {a: {str(p): C[a][p] for p in PARENTS} for a in ARMS}, 'guard': guard})
    if so >= sc:
        return 'FALSIFIED', ev
    if (so <= SUPPORT_RATIO * sc and fewer >= 2 and clears_ok and guard['bombs'] == 0
            and guard['fatal_outward'] == 0):
        return 'SUPPORTED', ev
    return 'INDETERMINATE', ev


def clear_as_cap(per_seed):
    return [S1_CAP if r.get('won') else r['alive'] for r in per_seed if 'alive' in r]


def anatomy_select(hit_lists, worst_total):
    """hit_lists: {arm: sorted [(cand, seed, hit)]}. Full set if worst_total <= cap, else 30 per arm (seed 58)."""
    if worst_total <= ANATOMY_CAP:
        return {a: list(v) for a, v in hit_lists.items()}, False
    out = {}
    for a in ARMS:
        v = sorted(hit_lists[a])
        out[a] = sorted(random.Random(ANATOMY_SEED).sample(v, min(ANATOMY_SAMPLE, len(v))))
    return out, True


def card_sample(window_mask, alive_vul, seed=CARD_SEED):
    """50 uniform window states + 50 uniform other states among pre-step-alive vulnerable aggregate states."""
    rng = random.Random(seed)
    win = [i for i, (w, ok) in enumerate(zip(window_mask, alive_vul)) if ok and w]
    oth = [i for i, (w, ok) in enumerate(zip(window_mask, alive_vul)) if ok and not w]
    a = sorted(rng.sample(win, min(CARD_N_WINDOW, len(win))))
    b = sorted(rng.sample(oth, min(CARD_N_OTHER, len(oth))))
    return a, b


def fit_weighted(model, opt, X, Y, W, epochs, batch, gen):
    """e7_dagger.fit with per-sample movement-CE weights normalised to mean 1 per minibatch."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    import e7_dagger
    model.train()
    Xt, Yt, Wt = torch.as_tensor(X), torch.as_tensor(Y), torch.as_tensor(np.asarray(W, np.float32))
    skill_target = torch.full((batch,), e7_dagger.SKILL_NONE, dtype=torch.long)
    n = len(Xt)
    losses = []
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n - batch + 1, batch):
            idx = perm[i:i + batch]
            move_logits, skill_logits, _ = model(Xt[idx])
            w = Wt[idx]
            w = w / w.mean()
            ce = F.cross_entropy(move_logits, Yt[idx], reduction='none')
            loss = (ce * w).mean() + 0.1 * F.cross_entropy(skill_logits, skill_target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
    model.eval()
    with torch.no_grad():
        acc = float((model(Xt[:200000])[0].argmax(-1) == Yt[:200000]).float().mean())
    return float(np.mean(losses[-50:])), acc


# ------------------------------------------------------------------ native helpers
def _install():
    import e23_tskill3_aux as e23
    e23.install_tskill3()
    import e7_dagger
    e7_dagger.INPUT_DIM = 612


def _train_cfg(a):
    from native_rl.env import EnvConfig
    return EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=1, difficulty=1,
                     practice=False, max_frames=TRAIN_CAP, frames_per_action=1)


def _eval_cfg(a):
    from native_rl.env import EnvConfig, REWARD_PRESETS
    return EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=1, difficulty=1,
                     practice=False, max_frames=S1_CAP, **REWARD_PRESETS['v2.1'])   # = m54 episode child


def v3m3(env, obs):
    import m36_teacher_geom as m36
    from risk_aware_teacher import risk_aware_scores_geom
    sc = [float(x) for x in risk_aware_scores_geom(obs, m36.raw_enemy_bullets(env, obs), MARGIN)]
    return m36.label_of(sc), sc


def _policies(env, model_path, model_sha):
    import torch
    from native_rl import torch_ppo
    from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
    if sha256(model_path) != model_sha:
        sys.exit('student model sha256 mismatch')
    model, meta = torch_ppo.load_policy(str(model_path), 'cpu')
    if int(meta['input_dim']) != 612:
        sys.exit('not a 612-input TSKILL3 checkpoint')
    model.eval()

    def teacher(obs):
        return v3m3(env, obs)[0]

    def student(obs):
        with torch.no_grad():
            x = torch.as_tensor(torch_ppo.skill_features(obs), dtype=torch.float32).unsqueeze(0)
            logits = apply_movement_mask(model(x)[0], [movement_action_mask(obs)])
            return int(logits.argmax(dim=1).item())
    return {'teacher': teacher, 'student': student}


def _single_thread_torch():
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def oracle_state(env, obs, pols, full=False):
    """M57 best-of oracle at one state: 18 teacher continuations, student continuations for teacher-fatal moves
    (all 18 if full). -> (safe, witness, teacher outcomes, student outcomes, frames)."""
    import m25_best_of_continuation as m25
    res_t, _, _ = m25.fork_jobs(env, obs, [(f't{x}', 'teacher', x) for x in range(18)], 1, pols)
    teach = {str(x): res_t[f't{x}'] for x in range(18)}
    todo = list(range(18)) if full else [x for x in range(18) if not teach[str(x)]['alive']]
    res_s, _, _ = m25.fork_jobs(env, obs, [(f's{x}', 'student', x) for x in todo], 1, pols)
    stud = {str(x): res_s[f's{x}'] for x in todo}
    safe, wit = best_of_safe(teach, {k: v for k, v in stud.items() if not teach[k]['alive']})
    frames = sum(o['frames'] for o in teach.values()) + sum(o['frames'] for o in stud.values())
    return safe, wit, teach, stud, frames


def _slim(o):
    return {k: o[k] for k in ('alive', 'death_frame', 'frames', 'digest_end', 'digest_seq_sha256')}


# ------------------------------------------------------------------ child: rollout of one iteration
def cmd_rollout(a):
    import numpy as np
    import torch
    _install()
    from native_rl import torch_ppo
    from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
    from risk_aware_teacher import risk_aware_action
    import e13_oracle_relabel as e13
    torch.set_num_threads(1)
    p, it = a.parent, a.it
    steps_n = a.steps or STEPS
    if a.steps and not a.check:
        sys.exit('--steps is for checks only')
    work, cdir = pathlib.Path(a.work_dir), pathlib.Path(a.cdir)
    (cdir / 'steps').mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    if it == 0:
        src = parent_model(p)
        if sha256(src) != parent_sha(p):
            sys.exit('parent sha256 mismatch')
        s0 = BLOCK[p]
        torch.manual_seed(s0)
        np.random.seed(s0)
        rng = random.Random(s0)
        gen = torch.Generator().manual_seed(s0)
        nxt = BLOCK[p]
    else:
        st = torch.load(work / f'state_it{it - 1}.pt', map_location='cpu', weights_only=False)
        src = work / f'model_it{it - 1}.pt'
        torch.set_rng_state(st['torch_rng'])
        np.random.set_state(st['numpy_rng'])
        rng = random.Random()
        rng.setstate(st['python_rng'])
        gen = torch.Generator()
        gen.set_state(st['fit_gen'])
        nxt = int(st['next_seed'])
    model, meta = torch_ppo.load_policy(str(src), 'cpu')
    if int(meta['input_dim']) != 612:
        sys.exit('not a 612-input TSKILL3 checkpoint')
    model.eval()
    cfg = _train_cfg(a)
    seed = nxt
    X, Y, S, extra, episodes = [], [], [], [], []
    t0 = time.time()
    with torch_ppo.TaiseiEnv(cfg) as raw:
        env = e13.LoggingEnv(raw)
        if not seed_ok(p, seed):
            sys.exit(f'training seed {seed} outside its block / forbidden')
        obs, _ = env.reset(seed=seed)
        ep_alive = 0
        for _ in range(steps_n):
            x = torch_ppo.skill_features(obs)
            if x.shape[0] != 612:
                raise RuntimeError('feature width mismatch')
            a3, s3 = v3m3(raw, obs)
            a_e2 = risk_aware_action(obs)
            mask = movement_action_mask(obs)
            with torch.no_grad():
                logits = model(torch.as_tensor(x).unsqueeze(0))[0]
                raw_arg = int(logits.argmax(-1).item())
                a_exec = int(apply_movement_mask(logits, [mask]).argmax(-1).item())
            if BETA >= 1.0 or rng.random() < BETA:   # beta = 0: never; same call order as e7_dagger.collect / M54
                a_exec = a3
            X.append(x)
            Y.append(a3)
            S.append(s3)
            extra.append({'m3': a3, 'teacher': a_e2, 'raw_argmax': raw_arg, 'mask_intervened': raw_arg != a_exec,
                          'label_mask_valid': bool(mask[a3])})
            obs, _, term, trunc, info = env.step(a_exec)
            ep_alive += int(info.get('alive', obs['skill_state'][0] > 0))
            if term or trunc:
                episodes.append({'seed': seed, 'alive_frames': ep_alive, 'deaths': obs['deaths'],
                                 'status': info['status'], 'truncated': bool(trunc)})
                seed += 1
                if not seed_ok(p, seed):
                    raise RuntimeError(f'training seed walked out of its block: {seed}')
                ep_alive = 0
                obs, _ = env.reset(seed=seed)
    nxt = seed + 1
    if len(env.log) != len(Y):
        sys.exit('step log / label length mismatch')
    for r, e in zip(env.log, extra):
        r.update(e)
    write_gz(cdir / 'steps' / f'it{it}.steps.jsonl.gz', env.log)
    np.save(work / f'X_it{it}.npy', np.asarray(X, np.float32))
    np.savez(work / f'labels_it{it}.npz', m3=np.asarray(Y, np.int64), m3_scores=np.asarray(S, np.float32))
    torch.save({'torch_rng': torch.get_rng_state(), 'numpy_rng': np.random.get_state(), 'python_rng': rng.getstate(),
                'fit_gen': gen.get_state(), 'next_seed': nxt, 'model_src': str(src), 'model_src_sha256': sha256(src)},
               work / f'roll_it{it}.pt')
    log = env.log
    rec = {'iteration': it, 'arm': a.arm, 'stage': 1, 'beta': BETA, 'labeller': 'v3-m3', 'steps': steps_n,
           'rollout_model_sha256': sha256(src), 'rollout_completed_episodes': len(episodes),
           'rollout_mean_alive_frames': float(np.mean([e['alive_frames'] for e in episodes])) if episodes else None,
           'rollout_hits': sum(1 for r in log if r['alive'] and not r['post_alive']),
           'executed_m3_agreement': sum(r['move'] == r['m3'] for r in log) / steps_n,
           'mask_intervened': sum(r['mask_intervened'] for r in log),
           'labels_mask_invalid': sum(not r['label_mask_valid'] for r in log),
           'episodes': episodes, 'next_seed': nxt, 'rollout_elapsed_s': round(time.time() - t0, 1)}
    (work / f'roll_it{it}.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in rec.items() if k != 'episodes'}), flush=True)
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ child: relabel one rollout episode
def cmd_relabel(a):
    _install()
    _single_thread_torch()
    from native_rl import torch_ppo
    rows = read_gz(a.replay)
    targets = {int(x) for x in a.states.split(',')}
    full = {int(x) for x in a.full_states.split(',')} if a.full_states else set()
    if not (seed_ok_any(a.seed)):
        sys.exit('relabel seed is not a training seed of this task')
    env = torch_ppo.TaiseiEnv(_train_cfg(a))
    pols = _policies(env, pathlib.Path(a.model), a.model_sha256)
    out, frames = [], 0
    t0 = time.time()
    with env:
        obs, _ = env.reset(seed=a.seed)
        last = max(targets | full)
        for r in rows:
            k = r['k']
            if k > last:
                break
            if k in targets or k in full:
                lab, sc = v3m3(env, obs)
                if lab != r['m3']:
                    raise RuntimeError(f'v3-m3 label differs from the rollout at {k}')
                safe, wit, teach, stud, fr = oracle_state(env, obs, pols, full=k in full)
                frames += fr
                row = {'ep': a.seed, 'k': k, 'm3': lab, 'scores': sc, 'safe': safe,
                       'witness': {str(x): v for x, v in wit.items()}, 'frames': fr, 'full': k in full,
                       'teacher': {x: _slim(o) for x, o in teach.items()},
                       'student': {x: _slim(o) for x, o in stud.items()}}
                row['label'], row['kind'] = relabel_decision(lab, sc, safe)
                out.append(row)
            obs, _, _, _, info = env.step(int(r['move']))
            if int(info['digest']) != int(r['digest_after']):
                raise RuntimeError(f'replay digest mismatch after decision {k}')
    write_gz(a.out, out)
    print(json.dumps({'seed': a.seed, 'states': len(out), 'replay': last + 1, 'oracle_frames': frames,
                      'wall_s': round(time.time() - t0, 1)}), flush=True)
    sys.stdout.flush()
    os._exit(0)


def seed_ok_any(seed):
    return any(seed_ok(p, seed) for p in PARENTS)


def cmd_fresh(a):
    """Fidelity: a normal (multi-threaded, no shim, no fork) process replays to state s and runs one continuation."""
    _install()
    import m25_best_of_continuation as m25
    from native_rl import torch_ppo
    rows = read_gz(a.replay)
    env = torch_ppo.TaiseiEnv(_train_cfg(a))
    pols = _policies(env, pathlib.Path(a.model), a.model_sha256)
    with env:
        obs, _ = env.reset(seed=a.seed)
        for r in rows[:a.s]:
            obs, _, _, _, info = env.step(int(r['move']))
            if int(info['digest']) != int(r['digest_after']):
                raise RuntimeError('replay digest mismatch')
        o = m25.continuation_policy(env, obs, int(a.action), int(obs['deaths']), pols[a.policy])
    print(json.dumps({k: o[k] for k in FIDELITY_KEYS}), flush=True)
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ child: fit after the (relabelled) rollout
def cmd_fit(a):
    import numpy as np
    import torch
    _install()
    import e7_dagger
    from native_rl import torch_ppo
    from native_rl.torch_ppo import SKILL_ACTION_MASK_VERSION
    torch.set_num_threads(1)
    p, it, arm = a.parent, a.it, a.arm
    work, cdir = pathlib.Path(a.work_dir), pathlib.Path(a.cdir)
    rs = torch.load(work / f'roll_it{it}.pt', map_location='cpu', weights_only=False)
    src = pathlib.Path(rs['model_src'])
    if sha256(src) != rs['model_src_sha256']:
        sys.exit('rollout model changed')
    model, _ = torch_ppo.load_policy(str(src), 'cpu')
    blob = torch.load(src, map_location='cpu', weights_only=False)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    opt.load_state_dict(blob['optimizer'])
    for g in opt.param_groups:
        if g['lr'] != LR:
            sys.exit(f'optimizer lr {g["lr"]} != {LR}')
    torch.set_rng_state(rs['torch_rng'])
    np.random.set_state(rs['numpy_rng'])
    gen = torch.Generator()
    gen.set_state(rs['fit_gen'])
    Xs = np.concatenate([np.load(work / f'X_it{i}.npy') for i in range(it + 1)])
    M3 = np.concatenate([np.load(work / f'labels_it{i}.npz')['m3'] for i in range(it + 1)])
    if arm == 'oracle':
        rl = [np.load(work / f'relabel_it{i}.npz') for i in range(it + 1)]
        Ys = np.concatenate([r['final'] for r in rl]).astype(np.int64)
        Ws = np.concatenate([r['weight'] for r in rl]).astype(np.float32)
        loss, acc = fit_weighted(model, opt, Xs, Ys, Ws, EPOCHS, BATCH, gen)
    else:
        Ys, Ws = M3, None
        loss, acc = e7_dagger.fit(model, opt, Xs, Ys, EPOCHS, BATCH, gen)
    with torch.no_grad():
        pred = model(torch.as_tensor(Xs))[0].argmax(-1).numpy()
    rec = json.loads((work / f'roll_it{it}.json').read_text())
    rec.update(dataset=int(len(Ys)), train_loss=loss, train_accuracy=acc,
               train_accuracy_vs_m3=float((pred == M3).mean()))
    if Ws is not None:
        win = Ws > 1
        rec.update(weighted_states=int(win.sum()),
                   train_accuracy_relabelled_states=float((pred[win] == Ys[win]).mean()) if win.any() else None)
        rs_path = cdir / 'relabel' / f'it{it}.summary.json'
        rec['relabel'] = json.loads(rs_path.read_text())['stats']
    torch_ppo.checkpoint(model, opt, work / f'model_it{it}.pt', _train_cfg(a), updates=it + 1,
                         steps=(it + 1) * STEPS,
                         training_state={'algorithm': f'dagger_beta0_v3m3_stage1_{arm}', 'task': TASK_ID,
                                         'iteration': it})
    torch.save({'torch_rng': torch.get_rng_state(), 'numpy_rng': np.random.get_state(), 'python_rng': rs['python_rng'],
                'fit_gen': gen.get_state(), 'next_seed': rs['next_seed']}, work / f'state_it{it}.pt')
    with open(cdir / 'train.jsonl', 'a', encoding='utf-8') as lf:
        lf.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in rec.items() if k not in ('episodes',)}), flush=True)
    if it == ITERATIONS - 1:
        torch_ppo.checkpoint(model, opt, cdir / 'model.pt', _train_cfg(a), updates=ITERATIONS, steps=ITERATIONS * STEPS,
                             training_state={'algorithm': f'dagger_beta0_v3m3_stage1_{arm}', 'task': TASK_ID,
                                             'preregistration': PREREGISTRATION, 'arm': arm,
                                             'parent_checkpoint': str(parent_model(p).relative_to(ROOT)),
                                             'parent_sha256': parent_sha(p), 'iterations': ITERATIONS,
                                             'steps_per_iteration': STEPS, 'beta': BETA, 'wall_mask_in_rollouts': True,
                                             'window': WINDOW if arm == 'oracle' else None,
                                             'relabel_weight': WEIGHT if arm == 'oracle' else None,
                                             'labeller': 'teacher v3-m3 (risk_aware_scores_geom margin 3)'},
                             skill_action_mask_version=SKILL_ACTION_MASK_VERSION)
        logs = [read_gz(cdir / 'steps' / f'it{i}.steps.jsonl.gz') for i in range(ITERATIONS)]
        flat = [r for lg in logs for r in lg]
        np.savez_compressed(cdir / 'aggregate_labels.npz', m3=M3.astype(np.int8), final=Ys.astype(np.int8),
                            weight=(Ws if Ws is not None else np.ones(len(M3), np.float32)),
                            m3_scores=np.concatenate([np.load(work / f'labels_it{i}.npz')['m3_scores']
                                                      for i in range(ITERATIONS)]),
                            e2=np.asarray([r['teacher'] for r in flat], np.int8),
                            iteration=np.concatenate([np.full(len(lg), i) for i, lg in enumerate(logs)]).astype(np.int8),
                            episode_seed_and_step=np.asarray([[r['ep'], r['k']] for r in flat], np.int64))
    return 0


# ------------------------------------------------------------------ child: anatomy of one primary eval episode
def cmd_anatomy(a):
    _install()
    _single_thread_torch()
    import m57_death_anatomy as m57
    from native_rl import torch_ppo
    if a.seed in SEALED or a.seed not in S1_EVAL:
        sys.exit('development evaluation seeds 42152-42167 only (replay)')
    rows = read_gz(a.trace)
    states = sorted(int(x) for x in a.states.split(','))
    env = torch_ppo.TaiseiEnv(_eval_cfg(a))
    pols = _policies(env, pathlib.Path(a.model), a.model_sha256)
    out, frames = [], 0

    def on_state(i, obs):
        nonlocal frames
        if i not in states:
            return
        safe, wit, teach, stud, fr = oracle_state(env, obs, pols)
        frames += fr
        out.append({'s': i, 'executed': int(rows[i]['movement_action']), 'safe': safe,
                    'witness': {str(x): v for x, v in wit.items()}, 'frames': fr})
    with env:
        m57.replay(env, a.seed, rows, max(states), on_state)
    write_gz(a.out, out)
    print(json.dumps({'seed': a.seed, 'states': len(out), 'replay': max(states) + 1, 'oracle_frames': frames}),
          flush=True)
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def _env(shim=None):
    e = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    if shim:
        e.update(TAISEI_LOG_ASYNC='0', LD_PRELOAD=shim + (':' + os.environ['LD_PRELOAD'] if os.environ.get('LD_PRELOAD') else ''))
    return e


def _run(cmd, log_path, env=None, timeout=JOB_TIMEOUT_S):
    t0 = time.time()
    with open(log_path, 'w') as ef:
        try:
            p = subprocess.run(cmd, stdout=ef, stderr=subprocess.STDOUT, env=env or _env(), timeout=timeout)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    return rc, round(time.time() - t0, 1)


def _last_json(log_path):
    lines = [l for l in pathlib.Path(log_path).read_text().splitlines() if l.startswith('{')]
    return json.loads(lines[-1])


ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def _episode_cmd(a, model, sha, stage, seed, prefix):
    cap = S3_CAP if stage == 3 else S1_CAP
    return [sys.executable, str(M54_SCRIPT), 'episode', *_lib(a), '--model', str(model), '--model-sha256', sha,
            '--stage', str(stage), '--seed', str(seed), '--cap', str(cap), '--out-prefix', str(prefix)]


class Budget:
    def __init__(self, meta, path):
        self.meta, self.path, self.lock = meta, path, threading.Lock()

    def _total(self):
        return sum(self.meta['charged'].values()) + sum(self.meta['reserved'].values())

    def reserve(self, name, worst, cap):
        with self.lock:
            spent = self.meta['charged'].get(name, 0) + self.meta['reserved'].get(name, 0)
            if spent + worst > cap or self._total() + worst > HARD_STOP_TOTAL:
                return False
            self.meta['reserved'][name] = self.meta['reserved'].get(name, 0) + worst
            return True

    def settle(self, name, worst, used, job):
        with self.lock:
            self.meta['reserved'][name] -= worst
            self.meta['charged'][name] = self.meta['charged'].get(name, 0) + used
            self.meta['jobs'].append(job)
            self.path.write_text(json.dumps(self.meta, indent=1, sort_keys=True) + '\n')

    def note(self, job):
        with self.lock:
            self.meta['jobs'].append(job)
            self.path.write_text(json.dumps(self.meta, indent=1, sort_keys=True) + '\n')

    def spent(self, name):
        with self.lock:
            return self.meta['charged'].get(name, 0)


def _relabel_iteration(a, bud, name, p, it, work, cdir, shim):
    import numpy as np
    log = read_gz(cdir / 'steps' / f'it{it}.steps.jsonl.gz')
    m3 = np.load(work / f'labels_it{it}.npz')['m3'].tolist()
    rs_meta = json.loads((work / f'roll_it{it}.json').read_text())
    import torch
    rs = torch.load(work / f'roll_it{it}.pt', map_location='cpu', weights_only=False)
    model_src, msha = rs['model_src'], rs['model_src_sha256']
    rd = cdir / 'relabel'
    rd.mkdir(exist_ok=True)
    targets = window_targets(log)
    eps = by_episode(log)
    rows_by_state, cost = {}, 0
    for ep, ss in sorted(targets.items()):
        worst = ss[-1] + 1 + len(ss) * PER_STATE_WORST
        job = f'relabel_{name}_it{it}_{ep}'
        if not bud.reserve(name, worst, HARD_STOP['oracle']):
            bud.note({'job': job, 'candidate': name, 'skipped': 'hard_stop'})
            return None
        rp, lp = rd / f'it{it}_{ep}.replay.jsonl.gz', rd / f'it{it}_{ep}.labels.jsonl.gz'
        write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after'], 'm3': r['m3'],
                       'teacher': r['teacher']} for r in eps[ep][:ss[-1] + 1]])
        cmd = ME + ['relabel', *_lib(a), '--seed', str(ep), '--replay', str(rp), '--states', ','.join(map(str, ss)),
                    '--model', model_src, '--model-sha256', msha, '--out', str(lp)]
        rc, wall = _run(cmd, str(rd / f'it{it}_{ep}.log'), env=_env(shim))
        ok = rc == 0 and lp.exists()
        used = (ss[-1] + 1 + sum(r['frames'] for r in read_gz(lp))) if ok else worst
        bud.settle(name, worst, used, {'job': job, 'candidate': name, 'rc': rc, 'wall_s': wall, 'decisions': used})
        if not ok:
            return None
        (rd / f'it{it}_{ep}.log').unlink()
        cost += used
        for r in read_gz(lp):
            rows_by_state[(ep, r['k'])] = r
    final, weight, recs, stats = merge_relabel(log, m3, rows_by_state)
    stats['relabel_decisions'] = cost
    np.savez(work / f'relabel_it{it}.npz', final=np.asarray(final, np.int64), weight=np.asarray(weight, np.float32))
    (rd / f'it{it}.summary.json').write_text(json.dumps({'stats': stats, 'windows': recs,
                                                          'rollout_model_sha256': rs_meta['rollout_model_sha256']},
                                                         sort_keys=True) + '\n')
    return cost


def _chain(a, bud, out, work, arm, p):
    """Train one candidate (4 iterations), then its primary Stage 1 evaluation."""
    name = cand(arm, p)
    cdir, wdir = out / name, work / name
    cdir.mkdir(parents=True, exist_ok=True)
    cap = HARD_STOP[arm]
    for it in range(ITERATIONS):
        if not bud.reserve(name, STEPS, cap):
            bud.note({'job': f'rollout_{name}_it{it}', 'candidate': name, 'skipped': 'hard_stop'})
            return False
        rc, wall = _run(ME + ['rollout', *_lib(a), '--arm', arm, '--parent', str(p), '--it', str(it),
                              '--work-dir', str(wdir), '--cdir', str(cdir)], str(cdir / f'rollout_it{it}.log'))
        bud.settle(name, STEPS, STEPS, {'job': f'rollout_{name}_it{it}', 'candidate': name, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            return False
        if arm == 'oracle':
            cost = _relabel_iteration(a, bud, name, p, it, wdir, cdir, a.nothreads_shim)
            if cost is None:
                return False
            if it == 0:
                proj = oracle_projection(bud.spent(name), cost)
                bud.note({'job': f'projection_{name}', 'candidate': name, 'spent_after_it0': bud.spent(name),
                          'relabel_it0': cost, 'projection': proj, 'limit': HARD_STOP['oracle'],
                          'stop': proj > HARD_STOP['oracle']})
                if proj > HARD_STOP['oracle']:
                    return False
        rc, wall = _run(ME + ['fit', *_lib(a), '--arm', arm, '--parent', str(p), '--it', str(it), '--work-dir',
                              str(wdir), '--cdir', str(cdir)], str(cdir / f'fit_it{it}.log'))
        bud.note({'job': f'fit_{name}_it{it}', 'candidate': name, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            return False
    ck = cdir / 'model.pt'
    sha = sha256(ck)
    d = cdir / 'eval_s1'
    d.mkdir(exist_ok=True)
    for s in S1_EVAL:
        _eval_job(a, bud, name, cap, ck, sha, 1, s, d)
    return True


def _eval_job(a, bud, name, cap, model, sha, stage, seed, d):
    job = f'{name}_eval_s{stage}_{seed}'
    worst = (S3_CAP if stage == 3 else S1_CAP) + EP_SLACK
    if not bud.reserve(name, worst, cap):
        bud.note({'job': job, 'candidate': name, 'skipped': 'hard_stop'})
        return
    prefix = d / f's{stage}_{seed}'
    rc, wall = _run(_episode_cmd(a, model, sha, stage, seed, prefix), str(prefix) + '.stderr.txt')
    rep = read_gz(str(prefix) + '.report.jsonl.gz')[0] if rc == 0 else None
    if rc == 0:
        pathlib.Path(str(prefix) + '.stderr.txt').unlink()
    else:
        for suf in ('trace', 'report', 'obs', 'lasers'):
            pathlib.Path(f'{prefix}.{suf}.jsonl.gz').unlink(missing_ok=True)
    bud.settle(name, worst, rep['frames'] if rep else worst,
               {'job': job, 'candidate': name, 'rc': rc, 'wall_s': wall, 'frames': rep['frames'] if rep else None})


def cmd_card_label(a):
    """e13b lazy-query label job on a training rollout episode with the training cap (20k). Added after the run: the
    m54 card-label path replays with oracle_lookahead.TASK's 10k cap and failed ('Time limit reached') on every
    sampled episode replayed past decision 10,000 (report-only DATASET_CARD jobs, rerun with this mode)."""
    import oracle_lookahead as ol
    import e13b_bestof_relabel as e13b
    ol.TASK = dict(ol.TASK, stage_id=1, max_frames=TRAIN_CAP)
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, seed=a.seed, replay=a.replay,
                            targets=a.targets, out=a.out, full_scores=False)
    return e13b.cmd_label(ns)


def _card_jobs(a, bud, out, arm, p, only_missing=False):
    import numpy as np
    name = cand(arm, p)
    cdir = out / name
    logs = [read_gz(cdir / 'steps' / f'it{i}.steps.jsonl.gz') for i in range(ITERATIONS)]
    flat = [(i, r) for i, lg in enumerate(logs) for r in lg]
    wmask = window_mask(logs)
    win, oth = card_sample(wmask, [r['alive'] and not r['invulnerable'] for _, r in flat])
    agg = np.load(cdir / 'aggregate_labels.npz')
    final, m3 = agg['final'].astype(int).tolist(), agg['m3'].astype(int).tolist()
    cd = cdir / 'card_sample'
    cd.mkdir(exist_ok=True)
    (cd / 'sample.json').write_text(json.dumps({'window': win, 'other': oth}) + '\n')
    by = {}
    for g in win + oth:
        it, r = flat[g]
        by.setdefault((it, r['ep']), []).append((r['k'], g))
    for (it, ep), ks in sorted(by.items()):
        if only_missing and (cd / f'it{it}_{ep}.labels.jsonl.gz').exists():
            continue
        rows = [r for r in logs[it] if r['ep'] == ep]
        upto = max(k for k, _ in ks) + 1
        worst = upto + len(ks) * CARD_WORST_PER_STATE
        job = f'card_{name}_it{it}_{ep}' + ('_rerun' if only_missing else '')
        if not bud.reserve(name, worst, HARD_STOP[arm]):
            bud.note({'job': job, 'candidate': name, 'skipped': 'hard_stop'})
            continue
        rp, tf, lp = (cd / f'it{it}_{ep}.replay.jsonl.gz', cd / f'it{it}_{ep}.targets.json',
                      cd / f'it{it}_{ep}.labels.jsonl.gz')
        lp.unlink(missing_ok=True)
        write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after'], 'teacher': r['teacher']}
                      for r in rows[:upto]])
        tf.write_text(json.dumps({str(k): {'query': sorted({final[g], m3[g]})} for k, g in ks}))
        cmd = ME + ['card-label', *_lib(a), '--seed', str(ep), '--replay', str(rp), '--targets', str(tf),
                    '--out', str(lp)]
        rc, wall = _run(cmd, str(cd / f'it{it}_{ep}.stderr.txt'), env=_env(a.nothreads_shim))
        ok = rc == 0 and lp.exists()
        used = (upto + sum(r['frames'] for r in read_gz(lp))) if ok else worst
        if ok:
            (cd / f'it{it}_{ep}.stderr.txt').unlink()
        else:
            lp.unlink(missing_ok=True)
        bud.settle(name, worst, used, {'job': job, 'candidate': name, 'rc': rc, 'wall_s': wall, 'decisions': used})


def window_mask(logs):
    """Per aggregate state: inside a hit window (k = 1..15 before a hit of its iteration's rollout, not skipped)."""
    m = []
    for lg in logs:
        inside = set()
        for ep, rows in by_episode(lg).items():
            inside |= {(ep, p['s']) for p in window_plan(rows) if p['s'] is not None}
        m += [(r['ep'], r['k']) in inside for r in lg]
    return m


def eval_hits(cdir):
    """[(seed, hit, [(k, s or None)])] on the candidate's primary eval traces (M57 rule, offsets 1 and 15)."""
    out = []
    for s in S1_EVAL:
        tp = cdir / 'eval_s1' / f's1_{s}.trace.jsonl.gz'
        if not tp.exists():
            continue
        rows = read_gz(tp)
        plan = window_plan(rows, ANATOMY_OFFSETS, alive=lambda r: r['pre']['alive'],
                           post_alive=lambda r: r['post']['alive'], inv=lambda r: r['pre']['invulnerable'])
        for h in sorted({q['hit'] for q in plan}):
            out.append((s, h, [(q['k'], q['s']) for q in plan if q['hit'] == h]))
    return out


def anatomy_plan(out):
    hl, worst = {}, 0
    for arm in ARMS:
        hl[arm] = []
        for p in PARENTS:
            for s, h, ks in eval_hits(out / cand(arm, p)):
                hl[arm].append((cand(arm, p), s, h))
                worst += sum(1 for _, st in ks if st is not None) * PER_STATE_WORST
    sel, sampled = anatomy_select(hl, worst)
    return sel, sampled, worst


def _anatomy(a, bud, out):
    sel, sampled, worst = anatomy_plan(out)
    ad = out / 'anatomy'
    ad.mkdir(exist_ok=True)
    (ad / 'selection.json').write_text(json.dumps({'sampled': sampled, 'worst_full_set': worst,
                                                   'selected': {k: v for k, v in sel.items()}}, sort_keys=True) + '\n')
    jobs = {}
    for arm in ARMS:
        for c, s, h in sel[arm]:
            jobs.setdefault((c, s), set()).add(h)
    for (c, s), hs in sorted(jobs.items()):
        tr = read_gz(out / c / 'eval_s1' / f's1_{s}.trace.jsonl.gz')
        plan = window_plan(tr, ANATOMY_OFFSETS, alive=lambda r: r['pre']['alive'],
                           post_alive=lambda r: r['post']['alive'], inv=lambda r: r['pre']['invulnerable'])
        states = sorted({q['s'] for q in plan if q['hit'] in hs and q['s'] is not None})
        if not states:
            continue
        worst_j = states[-1] + 1 + len(states) * PER_STATE_WORST
        job = f'anatomy_{c}_{s}'
        if not bud.reserve('anatomy', worst_j, HARD_STOP_TOTAL):
            bud.note({'job': job, 'candidate': 'anatomy', 'skipped': 'hard_stop'})
            continue
        model = out / c / 'model.pt'
        lp = ad / f'{c}_{s}.jsonl.gz'
        cmd = ME + ['anatomy', *_lib(a), '--seed', str(s), '--trace', str(out / c / 'eval_s1' / f's1_{s}.trace.jsonl.gz'),
                    '--states', ','.join(map(str, states)), '--model', str(model), '--model-sha256', sha256(model),
                    '--out', str(lp)]
        rc, wall = _run(cmd, str(ad / f'{c}_{s}.log'), env=_env(a.nothreads_shim))
        ok = rc == 0 and lp.exists()
        used = (states[-1] + 1 + sum(r['frames'] for r in read_gz(lp))) if ok else worst_j
        if ok:
            (ad / f'{c}_{s}.log').unlink()
        bud.settle('anatomy', worst_j, used, {'job': job, 'candidate': 'anatomy', 'rc': rc, 'wall_s': wall,
                                              'decisions': used})


def cmd_run(a):
    out, work = pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    mp = out / 'run_meta.json'
    meta = {'jobs': [], 'charged': {}, 'reserved': {}, 'parallel_jobs': a.nproc,
            'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'library_sha256': sha256(a.library), 'nothreads_shim_sha256': sha256(a.nothreads_shim)}
    if mp.exists():
        sys.exit('run_meta.json exists: refusing to restart over a partial run')
    bud = Budget(meta, mp)
    for p in PARENTS:
        if sha256(parent_model(p)) != parent_sha(p):
            sys.exit('parent sha256 mismatch')
    order = [(arm, p) for p in PARENTS for arm in ('oracle', 'control')]
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        trained = dict(zip(order, ex.map(lambda ap: _chain(a, bud, out, work, *ap), order)))
    meta['trained'] = {cand(*k): v for k, v in trained.items()}
    # report only, budget-gated: Stage 3 retention, dataset cards, eval-hit anatomy
    s3jobs = []
    for (arm, p), ok in trained.items():
        if ok:
            ck = out / cand(arm, p) / 'model.pt'
            d = out / cand(arm, p) / 'eval_s3'
            d.mkdir(exist_ok=True)
            s3jobs += [(cand(arm, p), HARD_STOP[arm], ck, sha256(ck), 3, s, d) for s in S3_EVAL]
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        list(ex.map(lambda j: _eval_job(a, bud, *j), s3jobs))
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        list(ex.map(lambda ap: _card_jobs(a, bud, out, *ap) if trained[ap] else None, order))
    if all(trained.values()):
        _anatomy(a, bud, out)
    meta['jobs'].sort(key=lambda j: j['job'])
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta.pop('reserved', None)
    mp.write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    return finalize(out)


def cmd_rerun_cards(a):
    """Post hoc infrastructure fix (report-only cards): rerun the failed card label jobs with cmd_card_label, charged
    to the same run_meta budget, then finalize."""
    out = pathlib.Path(a.out_dir)
    mp = out / 'run_meta.json'
    meta = json.loads(mp.read_text())
    meta['reserved'] = {}
    bud = Budget(meta, mp)
    order = [(arm, p) for p in PARENTS for arm in ('oracle', 'control')]
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        list(ex.map(lambda ap: _card_jobs(a, bud, out, *ap, only_missing=True)
                    if meta['trained'].get(cand(*ap)) else None, order))
    meta['jobs'].sort(key=lambda j: j['job'])
    meta['cards_rerun_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta.pop('reserved', None)
    mp.write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    return finalize(out)


# ------------------------------------------------------------------ aggregation (pure)
def _segments(d, seed):
    import m51_stage1_clears as m51
    obs = read_gz(d / f's1_{seed}.obs.jsonl.gz')
    rows = read_gz(d / f's1_{seed}.trace.jsonl.gz')
    seg = m51.segment_labels([o['boss'] for o in obs])
    return [seg[h] for h in hits(rows, lambda r: r['pre']['alive'], lambda r: r['post']['alive'])]


def _card(cdir, arm, p):
    import numpy as np
    import e22b_v3m3_aux as e22b
    agg = np.load(cdir / 'aggregate_labels.npz')
    final, m3, e2 = (agg[k].astype(int).tolist() for k in ('final', 'm3', 'e2'))
    wt = agg['weight'].tolist()
    sc = agg['m3_scores']
    logs = [read_gz(cdir / 'steps' / f'it{i}.steps.jsonl.gz') for i in range(ITERATIONS)]
    flat = [(i, r) for i, lg in enumerate(logs) for r in lg]
    if len(flat) != len(m3) or any(r['m3'] != m3[g] for g, (_, r) in enumerate(flat)):
        raise RuntimeError('aggregate / step logs disagree')
    wmask = window_mask(logs)
    sample_rows, card_dec, missing = {'window': [], 'other': []}, 0, 0
    cd = cdir / 'card_sample'
    if (cd / 'sample.json').exists():
        smp = json.loads((cd / 'sample.json').read_text())
        win, oth = card_sample(wmask, [r['alive'] and not r['invulnerable'] for _, r in flat])
        if smp != {'window': win, 'other': oth}:
            raise RuntimeError('card sample does not reproduce')
        gidx = {(it, r['ep'], r['k']): g for g, (it, r) in enumerate(flat)}
        stratum = {g: 'window' for g in win} | {g: 'other' for g in oth}
        for it, ep in sorted({(flat[g][0], flat[g][1]['ep']) for g in win + oth}):
            lp = cd / f'it{it}_{ep}.labels.jsonl.gz'
            if not lp.exists():
                missing += 1
                continue
            card_dec += len(read_gz(cd / f'it{it}_{ep}.replay.jsonl.gz'))
            for r in read_gz(lp):
                g = gidx[(it, ep, r['k'])]
                if r['teacher'] != e2[g]:
                    raise RuntimeError('card E2 label != aggregate E2 label')
                sample_rows[stratum[g]].append({'final': final[g], 'm3': m3[g], 'q': r['query']})
                card_dec += r['frames']

    def fatal(who, rows):
        den = [r for r in rows if r['q']['nonempty']]
        x = sum(not r['q']['alive'][str(r[who])] for r in den)
        return {'nonempty_safe_set': len(den), 'fatal': x, 'rate': x / len(den) if den else None}
    hist = [0] * 18
    for v in final:
        hist[v] += 1
    gaps = [e22b.collapsed_gap([float(x) for x in s]) for s in sc]
    srt = np.sort(sc, 1)
    n = len(final)
    rl = []
    for i in range(ITERATIONS):
        sp = cdir / 'relabel' / f'it{i}.summary.json'
        rl.append(json.loads(sp.read_text())['stats'] if sp.exists() else None)
    card = {
        'name': f'{cdir.name}_final_aggregate', 'task': TASK_ID, 'preregistration': PREREGISTRATION, 'arm': arm,
        'files': ['aggregate_labels.npz', 'steps/'] + (['relabel/'] if arm == 'oracle' else []),
        'features_saved': False,
        'features_note': 'TSKILL3 v1 features are reproducible by replaying steps/ (digests checked); not saved',
        'source_policy': f'E24 child {p} (M54; TSKILL3 v1, 612 inputs) -> E26 {arm} student; on-policy DAgger '
                         'rollouts, beta = 0, wall mask on, Stage 1 Easy only',
        'source_checkpoint_sha256': parent_sha(p),
        'labels': ('training label = teacher v3-m3 (first argmax of risk_aware_scores_geom, margin 3)' if arm == 'control'
                   else 'training label = teacher v3-m3, except inside the k = 1..15 pre-hit windows with a non-empty '
                        'best-of safe set ({v3-m3, rollout student}, K 8 + H 120): the v3-m3 label if safe, else the '
                        'best-scoring safe v3-m3 action; those states weight 5'),
        'game_seeds': {'train_stage1': sorted({r['ep'] for _, r in flat}), 'dev_eval_used': [], 'sealed_used': []},
        'episodes': len({r['ep'] for _, r in flat}), 'states': n, 'action_histogram': hist,
        'stay_share': sum(hist[x] for x in (0, 9)) / n,
        'label_change_rate_vs_m3': sum(x != y for x, y in zip(final, m3)) / n,
        'window_states_k1_15': sum(wmask), 'weighted_states': sum(w > 1 for w in wt),
        'label_change_rate_vs_m3_in_windows': (sum(x != y for x, y, w in zip(final, m3, wmask) if w) / sum(wmask)
                                               if sum(wmask) else None),
        'relabel_per_iteration': rl,
        'labels_mask_invalid': sum(not r['label_mask_valid'] for _, r in flat),
        'near_tie_share_top2_margin_lt_1': float(np.mean(srt[:, -1] - srt[:, -2] < 1)),
        'v3m3_near_tie_gap_lt_1_collapsed_17': sum(g < 1.0 for g in gaps) / n,
        'v3m3_near_tie_gap_lt_0.01_collapsed_17': sum(g < 0.01 for g in gaps) / n,
        'near_tie_note': 'QA-12: collapsed fields drop the duplicate stay (action 9); scores are v3-m3',
        'oracle_fatal_label_rate_sample': {
            'oracle': 'M25_BESTOF_H120', 'label_jobs_missing': missing,
            'window': {'sampled': len(sample_rows['window']), 'final_label': fatal('final', sample_rows['window']),
                       'v3m3_label': fatal('m3', sample_rows['window'])},
            'other': {'sampled': len(sample_rows['other']), 'final_label': fatal('final', sample_rows['other']),
                      'v3m3_label': fatal('m3', sample_rows['other'])},
            'sampling': f'50 uniform window states (k = 1..15 before a rollout hit, not skipped) + 50 uniform other '
                        f'states among pre-step-alive vulnerable aggregate states, seed {CARD_SEED}; '
                        'e13b_bestof_relabel.py lazy query of the training and v3-m3 labels + non-empty safe-set scan '
                        '(H = 120, K_HOLD = 8, continuations {E2 teacher, E13 ORACLE-48500 student})'},
        'known_defects': [
            'v3-m3 extrapolates bullets linearly (exact on Stage 1: M48 NEGLIGIBLE); lasers scored as points.',
            'Relabel safe sets are lower bounds (two continuations); the relabel oracle {v3-m3, student} differs from '
            'the card oracle M25_BESTOF_H120 {E2, E13 student}, so a relabelled label can be card-fatal.',
            'Non-alive (respawn) and invulnerable states are labelled and trained on (as E8-E24).'],
    }
    return card, card_dec


def _anatomy_result(out):
    ad = out / 'anatomy'
    if not (ad / 'selection.json').exists():
        return None
    sel = json.loads((ad / 'selection.json').read_text())
    res = {'sampled': sel['sampled'], 'worst_full_set': sel['worst_full_set'], 'arms': {}}
    for arm in ARMS:
        rows = []
        for c, s, h in sel['selected'][arm]:
            fp = ad / f'{c}_{s}.jsonl.gz'
            got = {r['s']: r for r in read_gz(fp)} if fp.exists() else {}
            tr = read_gz(out / c / 'eval_s1' / f's1_{s}.trace.jsonl.gz')
            plan = window_plan(tr, ANATOMY_OFFSETS, alive=lambda r: r['pre']['alive'],
                               post_alive=lambda r: r['post']['alive'], inv=lambda r: r['pre']['invulnerable'])
            r = {'cand': c, 'seed': s, 'hit': h}
            for q in (q for q in plan if q['hit'] == h):
                k = str(q['k'])
                if q['s'] is None or q['s'] not in got:
                    r[k] = None if q['s'] is None else 'missing'
                    continue
                st = got[q['s']]
                r[k] = {'safe_n': len(st['safe']), 'avoidable': bool(st['safe']) and st['executed'] not in st['safe']}
            rows.append(r)
        arm_res = {'hits': len(rows)}
        for k in map(str, ANATOMY_OFFSETS):
            ev = [r[k] for r in rows if isinstance(r.get(k), dict)]
            arm_res[k] = {'evaluable': len(ev), 'avoidable_error': sum(e['avoidable'] for e in ev),
                          'trap': sum(e['safe_n'] == 0 for e in ev),
                          'avoidable_rate': sum(e['avoidable'] for e in ev) / len(ev) if ev else None,
                          'missing': sum(1 for r in rows if r.get(k) == 'missing')}
        arm_res['per_hit'] = rows
        res['arms'][arm] = arm_res
    return res


def arm_divergence(out):
    """Post hoc, report only (added after launch): per parent and iteration, the first decision at which the ORACLE
    rollout's executed move differs from CONTROL's (None = identical rollouts)."""
    res = {}
    for p in PARENTS:
        res[str(p)] = {}
        for it in range(ITERATIONS):
            fa, fb = (out / cand(a, p) / 'steps' / f'it{it}.steps.jsonl.gz' for a in ARMS)
            if not (fa.exists() and fb.exists()):
                continue
            a, b = ([r['move'] for r in read_gz(f)] for f in (fa, fb))
            res[str(p)][str(it)] = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return res


def aggregate(out):
    import m54_stage3_curriculum as m54
    out = pathlib.Path(out)
    run = json.loads((out / 'run_meta.json').read_text())
    res = {'schema': 'm58_oracle_relabel_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'stage1_eval_seeds': S1_EVAL, 'stage3_eval_seeds': S3_EVAL, 'sealed_final_seeds_used': 0,
           'window': WINDOW, 'weight': WEIGHT, 'candidates': {}, 'run_meta': run}
    D, C, complete, total = {a: {} for a in ARMS}, {a: {} for a in ARMS}, True, 0
    guard = {'bombs': 0, 'fatal_outward': 0}
    m54res = json.loads((M54_DIR / 'result.json').read_text())
    for arm in ARMS:
        for p in PARENTS:
            name = cand(arm, p)
            cdir = out / name
            tl = cdir / 'train.jsonl'
            train = [json.loads(l) for l in tl.read_text().splitlines()] if tl.exists() else []
            c = {'arm': arm, 'parent': p, 'parent_sha256': parent_sha(p),
                 'train_log': [{k: v for k, v in r.items() if k != 'episodes'} for r in train],
                 'training_episodes': [e for r in train for e in r['episodes']]}
            if len(train) != ITERATIONS or not (cdir / 'model.pt').exists():
                complete = False
            else:
                c['model_sha256'] = sha256(cdir / 'model.pt')
                e1 = m54._episodes(cdir / 'eval_s1', 1, S1_EVAL)
                c['eval_stage1'] = e1
                if not e1['complete']:
                    complete = False
                else:
                    D[arm][p], C[arm][p] = e1['deaths'], e1['clears']
                    guard['bombs'] += e1['bombs']
                    guard['fatal_outward'] += e1['fatal_outward'] or 0
                    cac = clear_as_cap(e1['per_seed'])
                    c['clear_as_cap_mean'] = mean(cac)
                    c['hits_by_segment'] = {}
                    for s in S1_EVAL:
                        for sg in _segments(cdir / 'eval_s1', s):
                            c['hits_by_segment'][sg] = c['hits_by_segment'].get(sg, 0) + 1
                if (cdir / 'eval_s3').exists():
                    e3 = m54._episodes(cdir / 'eval_s3', 3, S3_EVAL)
                    ref = m54res['candidates'][f'e24_s3cur_of_{p}']['eval_stage3']['mean_alive']
                    c['eval_stage3_report_only'] = e3
                    c['stage3_retention_vs_m54'] = (e3['mean_alive'] / ref) if e3['mean_alive'] else None
                    c['m54_stage3_reference'] = ref
                if (cdir / 'card_sample').exists():
                    card, card_dec = _card(cdir, arm, p)
                    (cdir / 'DATASET_CARD.json').write_text(json.dumps(card, indent=1, sort_keys=True) + '\n')
                    c['dataset_card'] = f'{name}/DATASET_CARD.json'
                    c['card_decisions'] = card_dec
            c['decisions_charged'] = run['charged'].get(name, 0)
            total += c['decisions_charged']
            res['candidates'][name] = c
    total += run['charged'].get('anatomy', 0)
    v, ev = verdict_h58(D, C, guard, complete)
    res.update(decisions_total=total, decisions_anatomy=run['charged'].get('anatomy', 0),
               hard_stop_total=HARD_STOP_TOTAL, verdict=v, verdict_evidence=ev, anatomy=_anatomy_result(out),
               post_hoc_first_divergent_rollout_decision=arm_divergence(out))
    return res


def finalize(out):
    out = pathlib.Path(out)
    res = aggregate(out)
    (out / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    write_manifest(out)
    print(json.dumps({'verdict': res['verdict'], 'evidence': res['verdict_evidence']}, indent=2))
    return 0


def write_manifest(out, name='SHA256SUMS', sub=None):
    out = pathlib.Path(out)
    base = out / sub if sub else out
    files = sorted(p for p in base.rglob('*') if p.is_file() and not p.name.startswith('SHA256SUMS'))
    (out / name).write_text(''.join(f'{sha256(p)}  {p.relative_to(out)}\n' for p in files))


def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
           if sha256(out / n) != d]
    cards = {q: q.read_text() for q in out.glob('*/DATASET_CARD.json')}
    again = aggregate(out)
    same_cards = all(q.read_text() == t for q, t in cards.items())
    for q, t in cards.items():
        q.write_text(t)
    stored = json.loads((out / 'result.json').read_text())
    same = json.dumps(again, sort_keys=True) == json.dumps(stored, sort_keys=True)
    # the relabel decisions are recomputed from the committed oracle rows (pure)
    import numpy as np
    relabel_ok = True
    for p in PARENTS:
        cdir = out / cand('oracle', p)
        if not (cdir / 'aggregate_labels.npz').exists():
            continue
        agg = np.load(cdir / 'aggregate_labels.npz')
        off = 0
        for it in range(ITERATIONS):
            log = read_gz(cdir / 'steps' / f'it{it}.steps.jsonl.gz')
            m3 = [r['m3'] for r in log]
            rows = {}
            for f in sorted((cdir / 'relabel').glob(f'it{it}_*.labels.jsonl.gz')):
                for r in read_gz(f):
                    rows[(r['ep'], r['k'])] = r
            fin, w, _, _ = merge_relabel(log, m3, rows)
            n = len(log)
            relabel_ok &= agg['final'][off:off + n].astype(int).tolist() == fin
            relabel_ok &= agg['weight'][off:off + n].tolist() == w
            off += n
    print(json.dumps({'manifest_mismatches': bad, 'result_reproduced': same, 'cards_reproduced': same_cards,
                      'relabel_reproduced': bool(relabel_ok), 'verdict': again['verdict']}, indent=2))
    return 0 if (same and same_cards and not bad and relabel_ok) else 1


# ------------------------------------------------------------------ checks before the preregistration
def cmd_checks(a):
    """(a) each parent reproduces its committed M54 Stage 1 eval on 42152 (20k, mask on) row for row through the
    m54 episode child; (b) CONTROL iteration 0 rollout run twice (1,000 decisions, 48500) -> identical step logs,
    then fit + iteration 1 chained; (c) on the ORACLE iteration-0 rollout (25,000 decisions = the real one) of the
    first parent in (48600, 48700, 48500) with a hit
    the relabel step runs on the first hit's window; fork-vs-fresh fidelity on 20 (state, move, policy) pairs; the
    short-circuit safe set equals a full 18 x 2 evaluation on 5 window states; the anatomy replay reproduces a
    committed M54 eval trace up to its first hit. Engineering only."""
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=False)
    work = pathlib.Path(a.work_dir) / 'checks'
    res = {'decisions': {}}
    # (a)
    res['eval_path_identity'] = {}
    for p in PARENTS:
        pre = out / f'evalpath_{p}_{CHECK_EVAL_SEED}'
        rc, wall = _run(_episode_cmd(a, parent_model(p), parent_sha(p), 1, CHECK_EVAL_SEED, pre), str(pre) + '.stderr.txt')
        ref = M54_DIR / f'e24_s3cur_of_{p}' / 'eval_s1'
        r = {'rc': rc, 'wall_s': wall}
        if rc == 0:
            mine, rr = read_gz(f'{pre}.trace.jsonl.gz'), read_gz(ref / f's1_{CHECK_EVAL_SEED}.trace.jsonl.gz')
            rep, rref = read_gz(f'{pre}.report.jsonl.gz'), read_gz(ref / f's1_{CHECK_EVAL_SEED}.report.jsonl.gz')
            ob, obr = read_gz(f'{pre}.obs.jsonl.gz'), read_gz(ref / f's1_{CHECK_EVAL_SEED}.obs.jsonl.gz')
            r.update(rows=len(mine), m54_rows=len(rr), trace_identical=mine == rr, report_identical=rep == rref,
                     observer_identical=ob == obr, first_difference=next((i for i, (x, y) in enumerate(zip(mine, rr))
                                                                          if x != y), None),
                     won=rep[0].get('won'), deaths=rep[0]['deaths'])
            res['decisions'][f'evalpath_{p}'] = rep[0]['frames']
            pathlib.Path(str(pre) + '.stderr.txt').unlink()
        res['eval_path_identity'][str(p)] = r
    # (b)
    runs = {}
    for tag, it in (('det_a', 0), ('det_b', 0), ('chain', 0), ('chain', 1)):
        cdir = out / f'iter_{tag}'
        cmd = ME + ['rollout', *_lib(a), '--arm', 'control', '--parent', '48500', '--it', str(it),
                    '--work-dir', str(work / tag), '--cdir', str(cdir), '--steps', '1000', '--check']
        rc, wall = _run(cmd, str(out / f'rollout_{tag}_it{it}.log'))
        runs[f'rollout_{tag}_it{it}'] = {'rc': rc, 'wall_s': wall}
        res['decisions'][f'rollout_{tag}_it{it}'] = 1000
        if tag == 'chain':
            rc, wall = _run(ME + ['fit', *_lib(a), '--arm', 'control', '--parent', '48500', '--it', str(it),
                                  '--work-dir', str(work / tag), '--cdir', str(cdir)], str(out / f'fit_{tag}_it{it}.log'))
            runs[f'fit_{tag}_it{it}'] = {'rc': rc, 'wall_s': wall}
    la = read_gz(out / 'iter_det_a' / 'steps' / 'it0.steps.jsonl.gz')
    lb = read_gz(out / 'iter_det_b' / 'steps' / 'it0.steps.jsonl.gz')
    lc0 = read_gz(out / 'iter_chain' / 'steps' / 'it0.steps.jsonl.gz')
    lc1 = read_gz(out / 'iter_chain' / 'steps' / 'it1.steps.jsonl.gz')
    res['iterate'] = {'runs': runs, 'determinism_it0_identical': la == lb, 'chain_it0_equals_det': lc0 == la,
                      'chain_it0_first_seed': lc0[0]['ep'], 'chain_it1_first_seed': lc1[0]['ep'],
                      'train_log': [json.loads(l) for l in (out / 'iter_chain' / 'train.jsonl').read_text().splitlines()]}
    # (c)
    tg, q, rc = {}, None, None
    for q in (48600, 48700, 48500):          # first parent whose iteration-0 training-seed rollout has a hit
        cdir = out / f'relabel_check_{q}'
        rc, wall = _run(ME + ['rollout', *_lib(a), '--arm', 'oracle', '--parent', str(q), '--it', '0',
                              '--work-dir', str(work / f'relabel_{q}'), '--cdir', str(cdir), '--steps', str(STEPS),
                              '--check'], str(out / f'rollout_relabel_{q}_it0.log'))
        res['decisions'][f'rollout_relabel_{q}_it0'] = STEPS
        log = read_gz(cdir / 'steps' / 'it0.steps.jsonl.gz')
        tg = window_targets(log)
        if tg:
            break
    rc_info = {'parent': q, 'rollout_rc': rc, 'hits': sum(1 for r in log if r['alive'] and not r['post_alive']),
               'window_episodes': len(tg)}
    if tg:
        ep = sorted(tg)[0]
        ss = tg[ep]
        full = ss[-N_FULL:]
        eps = by_episode(log)
        rp, lp, lf = (cdir / f'it0_{ep}.replay.jsonl.gz', cdir / f'it0_{ep}.labels.jsonl.gz',
                      cdir / f'it0_{ep}.full.jsonl.gz')
        write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after'], 'm3': r['m3'],
                       'teacher': r['teacher']} for r in eps[ep][:ss[-1] + 1]])
        msrc, msha = str(parent_model(q)), parent_sha(q)
        rc2, wall2 = _run(ME + ['relabel', *_lib(a), '--seed', str(ep), '--replay', str(rp), '--states',
                                ','.join(map(str, ss)), '--model', msrc, '--model-sha256', msha, '--out', str(lp)],
                          str(cdir / 'relabel.log'), env=_env(a.nothreads_shim))
        rc4, _ = _run(ME + ['relabel', *_lib(a), '--seed', str(ep), '--replay', str(rp), '--states',
                            ','.join(map(str, full)), '--full-states', ','.join(map(str, full)), '--model', msrc,
                            '--model-sha256', msha, '--out', str(lf)], str(cdir / 'relabel_full.log'),
                      env=_env(a.nothreads_shim))
        rows = read_gz(lp) if rc2 == 0 else []
        frows = {r['k']: r for r in read_gz(lf)} if rc4 == 0 else {}
        summ = _last_json(cdir / 'relabel.log') if rc2 == 0 else None
        sf = _last_json(cdir / 'relabel_full.log') if rc4 == 0 else None
        res['decisions']['relabel'] = (summ['replay'] + summ['oracle_frames']) if summ else 0
        res['decisions']['relabel_full'] = (sf['replay'] + sf['oracle_frames']) if sf else 0
        full_ok = []
        for r in rows:
            if r['k'] in frows:
                f = frows[r['k']]
                safe_full = sorted(x for x in range(18) if f['teacher'][str(x)]['alive'] or f['student'][str(x)]['alive'])
                full_ok.append({'k': r['k'], 'safe_full_independent': safe_full, 'safe_production': r['safe'],
                                'equal': safe_full == sorted(r['safe'])})
        rng = random.Random(FIDELITY_SEED)
        t_pairs = [(r['k'], int(x), 'teacher') for r in rows for x in r['teacher']]
        s_pairs = [(r['k'], int(x), 'student') for r in rows for x in r['student']]
        ns = min(len(s_pairs), N_FIDELITY // 3)
        pairs = sorted(rng.sample(sorted(s_pairs), ns) + rng.sample(sorted(t_pairs), N_FIDELITY - ns))
        by = {r['k']: r for r in rows}
        fid, fdec = [], 0
        for (st_k, act, pol) in pairs:
            frc, _ = _run(ME + ['fresh', *_lib(a), '--seed', str(ep), '--replay', str(rp), '--s', str(st_k),
                                '--action', str(act), '--policy', pol, '--model', msrc, '--model-sha256', msha],
                          str(cdir / 'fresh.log'))
            fresh = _last_json(cdir / 'fresh.log') if frc == 0 else None
            forked = by[st_k][pol][str(act)]
            fid.append({'s': st_k, 'action': act, 'policy': pol, 'rc': frc,
                        'equal': fresh is not None and all(fresh[k] == forked[k] for k in FIDELITY_KEYS)})
            fdec += st_k + (fresh['frames'] if fresh else 0)
        (cdir / 'fresh.log').unlink(missing_ok=True)
        res['decisions']['fidelity'] = fdec
        rc_info.update(episode=ep, window_states=len(ss), relabel_rc=rc2, relabel_full_rc=rc4, relabel_wall_s=wall2,
                       kinds={k: sum(r['kind'] == k for r in rows) for k in ('kept', 'changed', 'empty')},
                       full_equal=sum(f['equal'] for f in full_ok), full_states=len(full_ok), full=full_ok,
                       fidelity={'pairs': len(fid), 'equal': sum(f['equal'] for f in fid),
                                 'student_pairs': sum(f['policy'] == 'student' for f in fid), 'rows': fid})
    res['relabel_check'] = rc_info
    # anatomy replay of a committed M54 eval trace up to its first hit (48600 / 42152)
    tp = M54_DIR / 'e24_s3cur_of_48600' / 'eval_s1' / f's1_{CHECK_EVAL_SEED}.trace.jsonl.gz'
    tr = read_gz(tp)
    hs = hits(tr, lambda r: r['pre']['alive'], lambda r: r['post']['alive'])
    if hs:
        st_ = hs[0] - 1
        rc3, wall3 = _run(ME + ['anatomy', *_lib(a), '--seed', str(CHECK_EVAL_SEED), '--trace', str(tp), '--states',
                                str(st_), '--model', str(parent_model(48600)), '--model-sha256', parent_sha(48600),
                                '--out', str(out / 'anatomy_check.jsonl.gz')], str(out / 'anatomy_check.log'),
                          env=_env(a.nothreads_shim))
        sm = _last_json(out / 'anatomy_check.log') if rc3 == 0 else None
        res['anatomy_replay'] = {'rc': rc3, 'state': st_, 'first_hit': hs[0], 'summary': sm}
        res['decisions']['anatomy_check'] = (sm['replay'] + sm['oracle_frames']) if sm else 0
    res['decisions']['total'] = sum(v for k, v in res['decisions'].items())
    epi = res['eval_path_identity']
    rcx = res['relabel_check']
    res['all_pass'] = bool(
        all(epi[str(p)].get('trace_identical') and epi[str(p)].get('report_identical') for p in PARENTS)
        and res['iterate']['determinism_it0_identical'] and res['iterate']['chain_it0_equals_det']
        and all(r['rc'] == 0 for r in runs.values())
        and rcx.get('relabel_rc') == 0 and rcx.get('full_equal') == rcx.get('full_states') == N_FULL
        and rcx.get('fidelity', {}).get('equal') == N_FIDELITY
        and res.get('anatomy_replay', {}).get('rc') == 0)
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    write_manifest(pathlib.Path(a.out_dir), 'SHA256SUMS.prereg', 'checks')
    print(json.dumps({k: v for k, v in res.items() if k not in ('relabel_check',)} |
                     {'relabel_check': {k: v for k, v in rcx.items() if k not in ('fidelity', 'full')}}, indent=1))
    return 0 if res['all_pass'] else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)

    def lib(s):
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
    s = sub.add_parser('checks'); lib(s); s.add_argument('--out-dir', required=True); s.add_argument('--work-dir', required=True)
    s.add_argument('--nothreads-shim', required=True)
    s = sub.add_parser('run'); lib(s); s.add_argument('--out-dir', required=True); s.add_argument('--work-dir', required=True)
    s.add_argument('--nothreads-shim', required=True); s.add_argument('--nproc', type=int, default=2)
    for name in ('rollout', 'fit'):
        s = sub.add_parser(name); lib(s)
        s.add_argument('--arm', choices=ARMS, required=True)
        s.add_argument('--parent', type=int, choices=PARENTS, required=True)
        s.add_argument('--it', type=int, choices=range(ITERATIONS), required=True)
        s.add_argument('--work-dir', required=True); s.add_argument('--cdir', required=True)
        if name == 'rollout':
            s.add_argument('--steps', type=int, default=0); s.add_argument('--check', action='store_true')
    s = sub.add_parser('relabel'); lib(s)
    for k in ('--replay', '--states', '--model', '--model-sha256', '--out'):
        s.add_argument(k, required=True)
    s.add_argument('--seed', type=int, required=True); s.add_argument('--full-states', default='')
    s = sub.add_parser('fresh'); lib(s)
    for k in ('--replay', '--model', '--model-sha256'):
        s.add_argument(k, required=True)
    for k in ('--seed', '--s', '--action'):
        s.add_argument(k, type=int, required=True)
    s.add_argument('--policy', choices=['teacher', 'student'], required=True)
    s = sub.add_parser('card-label'); lib(s)
    for k in ('--replay', '--targets', '--out'):
        s.add_argument(k, required=True)
    s.add_argument('--seed', type=int, required=True)
    s = sub.add_parser('rerun-cards'); lib(s); s.add_argument('--out-dir', required=True)
    s.add_argument('--nothreads-shim', required=True); s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('anatomy'); lib(s)
    for k in ('--trace', '--states', '--model', '--model-sha256', '--out'):
        s.add_argument(k, required=True)
    s.add_argument('--seed', type=int, required=True)
    for name in ('recompute', 'finalize'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = p.parse_args(argv)
    return {'checks': cmd_checks, 'run': cmd_run, 'rollout': cmd_rollout, 'fit': cmd_fit, 'relabel': cmd_relabel,
            'fresh': cmd_fresh, 'anatomy': cmd_anatomy, 'card-label': cmd_card_label, 'rerun-cards': cmd_rerun_cards, 'finalize': lambda x: finalize(x.evidence_dir),
            'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
