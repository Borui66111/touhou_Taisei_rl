#!/usr/bin/env python3
"""E10 (brief 2026-11-29-h M20 = brief 2026-11-29-c M9): cost-sensitive soft-target DAgger vs E8.

Hypothesis H10: replacing the argmax cross-entropy with a soft target built from the teacher's own
18 scores lowers high-regret errors and raises survival, with everything else identical to E8.

Design (single factor = the loss):
  For each E7 parent 48500 / 48600 / 48700 (weights + Adam state exactly as E8 loaded them) rerun the
  E8 recipe exactly: 6 DAgger iterations x 25k decisions at beta = 0, the same training episode seeds
  as E8 (e8.train_seed: 50500 / 51600 / 52700 onwards), lr 1e-3, batch 512, 4 epochs, retrain on the
  within-run aggregate after each iteration (same torch / numpy / random seeding and call order as
  e8_dagger_finetune.cmd_train, so iteration 0's rollout is identical to E8's).
  Only change: the movement target is q = softmax(risk_aware_scores(obs) / tau), tau = 2.0, and the
  movement loss is cross-entropy against q (soft targets; = KL(q || p) + H(q)). The skill head keeps
  E8's 0.1 x CE towards NONE. q is defined in float64 as exp(z - logsumexp(z)), z = scores / tau.
  Assertion on every training state: the first maximum of log q equals risk_aware_action(obs)
  (first-maximum tie rule); a single failure stops the run. The float32 copy of q used by torch is
  also checked and its first-argmax mismatches are counted (report only).
  Control = the committed E8 children (not rerun). Evaluation: each E10 child on dev seeds
  42152-42159 (8), Stage 1 Easy, 10k frames, deterministic argmax, skills NONE, through E9's eval
  path (one process per episode; the shadow reference is the E8 child of the same parent, so the
  divergence step vs E8 = F2), compared with the E8 child's committed per-seed values on the same
  seeds (8-seed means 5085.0 / 5909.375 / 5616.25).
  Mechanism (part of the verdict): E10-of-48700 on its own eval episodes 42152-42154 (uncompacted
  steps): high-regret rate (alive & vulnerable decisions with teacher regret > 5) <= 0.0933
  (E8-48700 0.1098, -15%); also mean regret and share of teacher-optimal actions (regret == 0).
  Data (strategy 6, brief -c "save the data"): per candidate the final aggregate is written as
  aggregate_full.npz (features float16 + 18 scores float32 + labels) and aggregate_labels.npz
  (scores + labels + episode seed / step index); the full file is committed only if all three
  together are <= 60 MB, otherwise its sha256 and size are recorded. DATASET_CARD.json per candidate
  with an oracle-fatal label sample: 100 uniform alive & vulnerable aggregate states (e13.card_sample,
  seed 1717), full 18-action lookahead with the M16 oracle (H = 60, K_HOLD = 8, alive_drop) run by
  e13_oracle_relabel.py label (single-threaded replay, digests and teacher labels checked).

Modes: g0 / run (parent), train / card-label (children; eval uses e9's eval-episode),
       finalize / recompute (pure, no simulator).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import e8_dagger_finetune as e8  # noqa: E402  (pure helpers; no torch at module level)
import e8a_imitation_gap as e8a  # noqa: E402
import e9_dagger_continue as e9  # noqa: E402
import e13_oracle_relabel as e13  # noqa: E402
import survival_dodge_audit  # noqa: E402

PREREGISTRATION = 'T-20261128-103'
TASK_ID = 'M20'
PARENTS = sorted(e8.PARENTS)
TAU = 2.0
ITERATIONS, STEPS_PER_ITERATION, BETA = e8.ITERATIONS, e8.STEPS_PER_ITERATION, e8.BETA   # 6, 25k, 0.0
LR, BATCH, EPOCHS = e8.LR, e8.BATCH, e8.EPOCHS
TRAIN_DECISIONS = ITERATIONS * STEPS_PER_ITERATION
EVAL_SEEDS = list(range(42152, 42160))
FORBIDDEN = e8.FORBIDDEN
TRAIN_EVAL_BUDGET = 250_000            # brief -c stop for training + evaluation per candidate
CARD_BUDGET = 300_000                  # dataset-card oracle sample per candidate (strategy 6; written reason in T-103)
MAX_EPISODE_DECISIONS = e8.MAX_EPISODE_DECISIONS
MECH_PARENT, MECH_SEEDS = 48700, [42152, 42153, 42154]
MECH_THRESHOLD = 0.0933
AGG_COMMIT_LIMIT = 60 * 1024 * 1024
JOB_TIMEOUT_S = 3600                   # brief -c: any job > 60 min -> stop that candidate


def cand(parent):
    return f'e10_of_{parent}'


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs)


def e8_mech_high_regret():
    return e9.e8_mechanism()['all']


def e8_reference_8(parent):
    ref = e9.e8_reference(parent)
    return {s: ref[s] for s in EVAL_SEEDS}


# ------------------------------------------------------------------ pure: soft target (tested)
def first_argmax(values):
    best, bi = None, 0
    for i, v in enumerate(values):
        if best is None or v > best:
            best, bi = v, i
    return bi


def soft_target(scores, tau=TAU):
    """float64 log q and q for q = softmax(scores / tau) (log-sum-exp form)."""
    z = [float(s) / tau for s in scores]
    m = max(z)
    lse = m + math.log(math.fsum(math.exp(v - m) for v in z))
    logq = [v - lse for v in z]
    return logq, [math.exp(v) for v in logq]


def check_target(scores, teacher, tau=TAU):
    """Preregistered assertion: first argmax of q (taken on log q, float64) == teacher label."""
    logq, q = soft_target(scores, tau)
    if first_argmax(logq) != teacher:
        raise AssertionError(f'argmax(q) {first_argmax(logq)} != teacher {teacher} for scores {scores}')
    return q


# ------------------------------------------------------------------ pure: verdict (tested)
def verdict_h10(pairs, mech_rate, guardrails_ok, complete):
    """Preregistered criteria (brief -c M9). pairs: {parent: (e8_child_8seed_mean, e10_8seed_mean)}.
    delta_p = (E10_p - E8_p) / E8_p. FALSIFIED (checked first): mean delta <= 0.
    SUPPORTED: mean delta >= +0.10 AND >= 2 of 3 delta > 0 AND no delta < -0.10 AND
               E10-48700 high-regret rate <= 0.0933 AND guardrails hold for every candidate.
    INDETERMINATE otherwise; any incomplete candidate (infrastructure) -> INDETERMINATE."""
    rel = {p: (c - b) / b for p, (b, c) in pairs.items()}
    ev = {'relative_change': rel, 'mean_relative_change': mean(rel.values()) if rel else None,
          'positive_deltas': sum(r > 0 for r in rel.values()),
          'any_delta_below_minus_10pct': any(r < -0.10 for r in rel.values()),
          'mechanism_high_regret_rate': mech_rate, 'mechanism_threshold': MECH_THRESHOLD,
          'guardrails_ok': guardrails_ok, 'evaluation_complete': complete}
    if not complete or len(pairs) != len(PARENTS):
        return 'INDETERMINATE', ev
    if ev['mean_relative_change'] <= 0:
        return 'FALSIFIED', ev
    if (ev['mean_relative_change'] >= 0.10 and ev['positive_deltas'] >= 2 and not ev['any_delta_below_minus_10pct']
            and mech_rate is not None and mech_rate <= MECH_THRESHOLD and guardrails_ok):
        return 'SUPPORTED', ev
    return 'INDETERMINATE', ev


def mech_summary(steps):
    v = [s for s in steps if s['alive'] and s['invulnerable'] is False]
    base = e8a.summarize(steps)
    return {'high_regret_rate': base.get('frac_regret_gt', {}).get('5.0'),
            'regret_mean': base.get('regret_mean'),
            'teacher_optimal_share': (sum(s['regret'] == 0 for s in v) / len(v)) if v else None,
            'exact_agreement': base.get('exact_agreement'), 'n': base.get('n'), 'summary': base}


# ------------------------------------------------------------------ child: training
def collect_soft(env, model, n_steps, next_seed, rng):
    """e7_dagger.collect (beta = 0) with the teacher's 18 scores recorded and the target asserted.
    Same call order on rng / env / model as e7_dagger.collect, so the rollouts match E8's procedure."""
    import numpy as np
    import e7_dagger
    from native_rl.torch_ppo import skill_features
    from risk_aware_teacher import risk_aware_action, risk_aware_scores
    X, Y, S, Q = [], [], [], []
    episodes, agree = [], 0
    obs, _ = env.reset(seed=next_seed)
    seed = next_seed
    ep_alive = 0
    for _ in range(n_steps):
        x = skill_features(obs)
        if x.shape[0] != e7_dagger.INPUT_DIM:
            raise RuntimeError('TSKILL2 feature width mismatch')
        a_teacher = risk_aware_action(obs)
        sc = risk_aware_scores(obs)
        q = check_target(sc, a_teacher)
        if BETA >= 1.0 or rng.random() < BETA:
            a_exec = a_teacher
        else:
            a_exec = e7_dagger.student_action(model, x)
        agree += int(a_exec == a_teacher)
        X.append(x)
        Y.append(a_teacher)
        S.append(sc)
        Q.append(q)
        obs, _, term, trunc, info = env.step(a_exec)
        ep_alive += int(info.get('alive', obs['skill_state'][0] > 0))
        if term or trunc:
            episodes.append({'seed': seed, 'alive_frames': ep_alive, 'deaths': obs['deaths'],
                             'status': info['status'], 'truncated': bool(trunc)})
            seed += 1
            if seed in FORBIDDEN:
                raise RuntimeError(f'training seed walked into a forbidden seed: {seed}')
            ep_alive = 0
            obs, _ = env.reset(seed=seed)
    return (np.asarray(X, np.float32), np.asarray(Y, np.int64), np.asarray(S, np.float64),
            np.asarray(Q, np.float64), {'episodes': episodes, 'executed_teacher_agreement': agree / n_steps},
            seed + 1)


def fit_soft(model, opt, X, Q, Y, epochs, batch, gen):
    """e7_dagger.fit with the movement CE against soft targets Q (float32 probabilities)."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from native_rl.torch_ppo import SKILL_NONE
    model.train()
    Xt, Qt, Yt = torch.as_tensor(X), torch.as_tensor(Q, dtype=torch.float32), torch.as_tensor(Y)
    skill_target = torch.full((batch,), SKILL_NONE, dtype=torch.long)
    n = len(Xt)
    losses = []
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n - batch + 1, batch):
            idx = perm[i:i + batch]
            move_logits, skill_logits, _ = model(Xt[idx])
            loss = F.cross_entropy(move_logits, Qt[idx]) + 0.1 * F.cross_entropy(skill_logits, skill_target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
    model.eval()
    with torch.no_grad():
        logits = model(Xt[:200000])[0]
        acc = float((logits.argmax(-1) == Yt[:200000]).float().mean())
        hard_ce = float(F.cross_entropy(logits, Yt[:200000]))
        soft_ce = float(F.cross_entropy(logits, Qt[:200000]))
    return float(np.mean(losses[-50:])), acc, hard_ce, soft_ce


def cmd_train(a):
    import random
    import numpy as np
    import torch
    from native_rl.env import EnvConfig, TaiseiEnv
    from native_rl.torch_ppo import SkillActorCritic, checkpoint, load_policy, SKILL_ACTION_MASK_VERSION
    parent = a.parent
    cdir = pathlib.Path(a.out_dir)
    (cdir / 'steps').mkdir(parents=True, exist_ok=False)
    src = ROOT / e8.CKPT_DIR / f'e7_dagger_seed{parent}.pt'
    if e8.sha256(src) != e8.PARENTS[parent]:
        sys.exit('parent checkpoint sha256 mismatch')
    seed = e8.train_seed(parent) if a.smoke_seed is None else a.smoke_seed
    iterations, steps_per = (ITERATIONS, STEPS_PER_ITERATION) if a.smoke_steps is None else (1, a.smoke_steps)
    if a.smoke_seed is not None and not 47900 <= a.smoke_seed <= 47999:
        sys.exit('smoke seeds must be in 47900-47999 (engineering checks only)')
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    model, _ = load_policy(str(src), 'cpu')
    if not isinstance(model, SkillActorCritic):
        sys.exit('parent is not a SkillActorCritic')
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    blob = torch.load(src, map_location='cpu', weights_only=False)
    opt.load_state_dict(blob['optimizer'])  # continue E7's Adam exactly as E8
    for g in opt.param_groups:
        if g['lr'] != LR:
            sys.exit(f'parent optimizer lr {g["lr"]} != {LR}')
    model.eval()
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, **e8.TASK)
    Xs, Ys, Ss, Qs, next_seed, t0 = [], [], [], [], seed, time.time()
    with TaiseiEnv(cfg) as raw, open(cdir / 'train.jsonl', 'x', encoding='utf-8') as lf:
        env = e13.LoggingEnv(raw)
        for it in range(iterations):
            env.log = []
            X, Y, S, Q, stats, next_seed = collect_soft(env, model, steps_per, next_seed, rng)
            if any(s in FORBIDDEN for s in range(seed, next_seed)):
                sys.exit('training walked into a forbidden seed')
            if len(env.log) != len(Y):
                sys.exit('step log / label length mismatch')
            for r, y in zip(env.log, Y.tolist()):
                r['teacher'] = int(y)
            e13.write_gz(cdir / 'steps' / f'it{it}.steps.jsonl.gz', env.log)
            q32 = Q.astype(np.float32)
            q32_mismatch = int(sum(first_argmax(row) != y for row, y in zip(q32.tolist(), Y.tolist())))
            Xs.append(X)
            Ys.append(Y)
            Ss.append(S)
            Qs.append(q32)
            loss, acc, hard_ce, soft_ce = fit_soft(model, opt, np.concatenate(Xs), np.concatenate(Qs),
                                                   np.concatenate(Ys), EPOCHS, BATCH, gen)
            eps = stats['episodes']
            ent = -(Q * np.log(np.clip(Q, 1e-300, None))).sum(1)
            rec = {'iteration': it, 'beta': BETA, 'tau': TAU, 'dataset': int(sum(len(y) for y in Ys)),
                   'train_loss': loss, 'train_accuracy': acc, 'hard_ce_on_aggregate': hard_ce,
                   'soft_ce_on_aggregate': soft_ce, 'elapsed_s': round(time.time() - t0, 1),
                   'rollout_completed_episodes': len(eps),
                   'rollout_mean_alive_frames': float(np.mean([e['alive_frames'] for e in eps])) if eps else None,
                   'executed_teacher_agreement': stats['executed_teacher_agreement'],
                   'next_seed': next_seed,
                   'target_assertion_states': int(len(Y)), 'target_assertion_failures': 0,
                   'q_float32_first_argmax_mismatches': q32_mismatch,
                   'target_mean_entropy_nats': float(ent.mean()),
                   'target_mean_max_prob': float(Q.max(1).mean()),
                   'episodes': eps, 'teacher_action_histogram': np.bincount(Y, minlength=18).tolist()}
            lf.write(json.dumps(rec) + '\n')
            lf.flush()
            print(json.dumps({k: v for k, v in rec.items() if k not in ('episodes', 'teacher_action_histogram')}),
                  flush=True)
    X, Y, S = np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Ss)
    ep_k = np.asarray([[r['ep'], r['k']] for it in range(iterations)
                       for r in e13.read_gz(cdir / 'steps' / f'it{it}.steps.jsonl.gz')], np.int64)
    np.savez_compressed(cdir / 'aggregate_labels.npz', scores=S.astype(np.float32), teacher=Y.astype(np.int8),
                        episode_seed_and_step=ep_k)
    np.savez_compressed(cdir / 'aggregate_full.npz', features=X.astype(np.float16), scores=S.astype(np.float32),
                        teacher=Y.astype(np.int8), episode_seed_and_step=ep_k)
    checkpoint(model, opt, cdir / 'model.pt', cfg, updates=iterations, steps=iterations * steps_per,
               training_state={'algorithm': 'dagger_finetune_beta0_soft_target', 'tau': TAU,
                               'teacher': 'risk_aware_teacher.risk_aware_scores (soft) / risk_aware_action (argmax)',
                               'parent_checkpoint': str(src.relative_to(ROOT)), 'parent_sha256': e8.PARENTS[parent],
                               'training_seed': seed, 'iterations': iterations, 'steps_per_iteration': steps_per,
                               'beta': BETA, 'data': 'new on-policy data only (as E8)',
                               'episode_seeds_last': next_seed - 1, 'preregistration': PREREGISTRATION},
               skill_action_mask_version=SKILL_ACTION_MASK_VERSION)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def step_logs(cdir):
    logs, it = [], 0
    while (cdir / 'steps' / f'it{it}.steps.jsonl.gz').exists():
        logs.append(e13.read_gz(cdir / 'steps' / f'it{it}.steps.jsonl.gz'))
        it += 1
    return logs


def _card_jobs(a, cdir):
    """Write replays + forced 18-action targets for the 100-state card sample; run e13 label jobs."""
    logs = step_logs(cdir)
    cd = cdir / 'card_sample'
    cd.mkdir(exist_ok=True)
    sample = e13.card_sample(logs)
    (cd / 'sample.json').write_text(json.dumps(sample))
    by = {}
    for it, ep, k in sample:
        by.setdefault((it, ep), []).append(k)
    jobs, spent = [], 0
    env = {**os.environ, **e13._nothreads_env(a), 'OMP_NUM_THREADS': '1'}
    for (it, ep), ks in sorted(by.items()):
        rows = [r for r in logs[it] if r['ep'] == ep]
        upto = max(ks) + 1
        rp = cd / f'it{it}_{ep}.replay.jsonl.gz'
        e13.write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after'],
                           'teacher': r['teacher']} for r in rows[:upto]])
        worst = upto + len(ks) * 18 * 60
        if spent + worst > CARD_BUDGET:
            jobs.append({'job': f'card_it{it}_{ep}', 'skipped': 'card_budget'})
            continue
        tf = cd / f'it{it}_{ep}.targets.json'
        tf.write_text(json.dumps({str(k): list(range(18)) for k in ks}))
        lp = cd / f'it{it}_{ep}.labels.jsonl.gz'
        t0 = time.time()
        p = subprocess.run([sys.executable, str(HERE / 'e13_oracle_relabel.py'), 'label', '--seed', str(ep),
                            '--replay', str(rp), '--targets', str(tf), '--out', str(lp)] + _lib(a),
                           capture_output=True, text=True, env=env, timeout=JOB_TIMEOUT_S)
        ok = p.returncode == 0
        used = (upto + sum(r['frames'] for r in e13.read_gz(lp))) if ok else worst
        spent += used
        jobs.append({'job': f'card_it{it}_{ep}', 'rc': p.returncode, 'decisions': used,
                     'wall_s': round(time.time() - t0, 1)})
        if not ok:
            (cd / f'it{it}_{ep}.stderr.txt').write_text(p.stderr[-5000:])
            lp.unlink(missing_ok=True)
    return jobs


def pipeline(a, out, parent, meta, lock):
    name = cand(parent)
    cdir = out / name
    jobs = []
    t0 = time.time()
    env = {**os.environ, 'OMP_NUM_THREADS': '1'}
    try:
        p = subprocess.run([sys.executable, __file__, 'train', '--parent', str(parent), '--out-dir', str(cdir)] + _lib(a),
                           capture_output=True, text=True, env=env, timeout=JOB_TIMEOUT_S)
        rc = p.returncode
        tail = p.stdout + p.stderr[-5000:]
    except subprocess.TimeoutExpired as ex:
        rc, tail = 'timeout', str(ex)[-2000:]
    jobs.append({'job': f'train_{name}', 'rc': rc, 'wall_s': round(time.time() - t0, 1)})
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / 'train.stdout.txt').write_text(tail)
    if rc == 0:
        spent = TRAIN_DECISIONS + (meta['g0_decisions'] if parent == e9.G0_PARENT else 0)
        for seed in EVAL_SEEDS:
            if spent + MAX_EPISODE_DECISIONS > TRAIN_EVAL_BUDGET:
                jobs.append({'job': f'eval_{name}_{seed}', 'skipped': 'budget'})
                continue
            job = e9._eval(a, parent, cdir / 'model.pt', seed, str(cdir / str(seed)))
            spent += job['frames'] or 0
            jobs.append({'job': f'eval_{name}_{seed}', **job})
        jobs += _card_jobs(a, cdir)
    with lock:
        meta['jobs'] += jobs
    print(json.dumps({'candidate': name, 'jobs': len(jobs), 'failed': [j['job'] for j in jobs
                                                                     if j.get('rc') not in (0, None)]}), flush=True)


def cmd_g0(a):
    return e9.cmd_g0(a)


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    g0 = json.loads((out / 'g0.json').read_text())
    if not g0.get('passed'):
        sys.exit('G0 did not pass; refusing to run')
    meta = {'provenance': e13.provenance(a), 'jobs': [], 'g0_decisions': g0['decisions'],
            'parallel_jobs': a.nproc, 'omp_num_threads_children': 1,
            'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        for f in [ex.submit(pipeline, a, out, p, meta, lock) for p in PARENTS]:
            f.result()
    meta['jobs'].sort(key=lambda j: j['job'])
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    (out / 'run_meta.json').write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    place_full_aggregates(out)
    return finalize(out)


def place_full_aggregates(out):
    """Preregistered data rule: commit aggregate_full.npz only if all three are <= 60 MB together;
    otherwise record sha256 + size (aggregate_full.json) and remove the file."""
    out = pathlib.Path(out)
    files = [out / cand(p) / 'aggregate_full.npz' for p in PARENTS]
    files = [f for f in files if f.exists()]
    total = sum(f.stat().st_size for f in files)
    for f in files:
        rec = {'file': f.name, 'sha256': e8.sha256(f), 'bytes': f.stat().st_size, 'total_bytes_all_three': total,
               'committed': total <= AGG_COMMIT_LIMIT, 'limit_bytes': AGG_COMMIT_LIMIT,
               'contents': 'features float16 (N x 546), scores float32 (N x 18), teacher int8, episode_seed_and_step'}
        (f.parent / 'aggregate_full.json').write_text(json.dumps(rec, indent=1, sort_keys=True) + '\n')
        if total > AGG_COMMIT_LIMIT:
            f.unlink()


# ------------------------------------------------------------------ aggregation (pure)
def _card(cdir, parent, train_log):
    import numpy as np
    cd = cdir / 'card_sample'
    logs = step_logs(cdir)
    if not (cd / 'sample.json').exists():
        return None, 0, logs
    sample = [tuple(x) for x in json.loads((cd / 'sample.json').read_text())]
    if sample != e13.card_sample(logs):
        raise RuntimeError(f'{cdir.name}: card sample does not reproduce')
    agg = np.load(cdir / 'aggregate_labels.npz')
    teacher = agg['teacher'].astype(int).tolist()
    scores = agg['scores']
    gidx, off = {}, 0
    for it, lg in enumerate(logs):
        for g, r in enumerate(lg):
            gidx[(it, r['ep'], r['k'])] = off + g
        off += len(lg)
    if off != len(teacher):
        raise RuntimeError('aggregate / step log length mismatch')
    rows, dec, missing = [], 0, 0
    for it, ep in sorted({(it, ep) for it, ep, _ in sample}):
        lp = cd / f'it{it}_{ep}.labels.jsonl.gz'
        if not lp.exists():
            missing += 1
            continue
        for r in e13.read_gz(lp):
            g = gidx[(it, ep, r['k'])]
            outc = {int(k): v for k, v in r['outcomes'].items()}
            safe = [x for x in range(18) if outc[x]['alive']]
            if r['teacher'] != teacher[g]:
                raise RuntimeError('card label job teacher != aggregate teacher')
            _, q = soft_target(scores[g].astype(float).tolist())
            srt = sorted(r['scores'], reverse=True)
            rows.append({'label': teacher[g], 'safe': safe, 'margin': srt[0] - srt[1],
                         'q_mass_fatal': math.fsum(q[x] for x in range(18) if x not in safe)})
            dec += r['frames']
        dec += len(e13.read_gz(cd / f'it{it}_{ep}.replay.jsonl.gz'))
    den = [r for r in rows if r['safe']]
    hist = [0] * 18
    for v in teacher:
        hist[v] += 1
    win = 0
    for lg in logs:
        for _, rows_ep in e13.split_episodes(lg).items():
            win += len(e13.relabel_targets(rows_ep))
    full = json.loads((cdir / 'aggregate_full.json').read_text()) if (cdir / 'aggregate_full.json').exists() else None
    card = {
        'name': f'{cdir.name}_final_aggregate', 'task': TASK_ID, 'preregistration': PREREGISTRATION,
        'files': ['aggregate_labels.npz', 'steps/'] + (['aggregate_full.npz'] if full and full['committed'] else []),
        'features_saved': bool(full and full['committed']),
        'features_record': full,
        'source_policy': f'E7 parent {parent} (init) -> E10 student, on-policy DAgger rollouts, beta = 0 '
                         '(iteration i rolled out by the student after i soft-target fits)',
        'source_checkpoint_sha256': e8.PARENTS[parent],
        'labels': f'targets q = softmax(risk_aware_scores / {TAU}) (E2 teacher scores, stored as float32 in '
                  'aggregate_labels.npz); hard label = risk_aware_action = first argmax of q',
        'game_seeds': {'train': sorted({r['ep'] for lg in logs for r in lg}), 'dev_eval_used': [], 'sealed_used': []},
        'episodes': len({r['ep'] for lg in logs for r in lg}), 'states': len(teacher),
        'action_histogram': hist, 'stay_share': sum(hist[x] for x in (0, 9)) / len(teacher),
        'near_tie_share_top2_margin_lt_1': float(np.mean(np.sort(scores, 1)[:, -1] - np.sort(scores, 1)[:, -2] < 1)),
        'near_tie_share_top2_margin_lt_1_on_sample': mean(float(r['margin'] < 1) for r in rows) if rows else None,
        'share_within_120_decisions_before_a_hit_of_labelling_policy': win / len(teacher),
        'oracle_fatal_label_rate_sample': {
            'sample_size': len(rows), 'nonempty_safe_set': len(den), 'label_jobs_missing': missing,
            'teacher_label_fatal': sum(r['label'] not in r['safe'] for r in den),
            'teacher_label_fatal_rate': (sum(r['label'] not in r['safe'] for r in den) / len(den)) if den else None,
            'mean_soft_target_mass_on_fatal_actions': mean(r['q_mass_fatal'] for r in den) if den else None,
            'sampling': f'uniform over pre-step-alive vulnerable states of the aggregate, seed {e13.CARD_SAMPLE_SEED} '
                        '(e13.card_sample); full 18-action lookahead H=60, K_HOLD=8, alive_drop (e13 label mode)'},
        'target_assertion': {'states': sum(r['target_assertion_states'] for r in train_log),
                             'failures': sum(r['target_assertion_failures'] for r in train_log),
                             'q_float32_first_argmax_mismatches': sum(r['q_float32_first_argmax_mismatches']
                                                                      for r in train_log)},
        'known_defects': [
            'Oracle continuation = 8-frame hold then the E2 teacher: "safe" means safe under that continuation (QA-4).',
            'Horizon 60 frames; M19 found H = 120 changes 14.9% of danger-state safe sets (the card keeps M16 H = 60).',
            'Soft targets inherit the E2 teacher score errors: M16/M19 measured the teacher label oracle-fatal on '
            '20% (H = 60) / 34% (H = 120) of pre-hit states.',
        ],
    }
    return card, dec, logs


def aggregate(out_dir):
    out_dir = pathlib.Path(out_dir)
    run = json.loads((out_dir / 'run_meta.json').read_text())
    res = {'schema': 'e10_soft_target_v1', 'brief_task': 'M20 (= M9 of brief 2026-11-29-c)',
           'preregistration': PREREGISTRATION, 'tau': TAU, 'eval_seeds': EVAL_SEEDS, 'sealed_final_seeds_used': 0,
           'candidates': {}, 'run_meta': run}
    g0p = out_dir / 'g0.json'
    res['g0'] = json.loads(g0p.read_text()) if g0p.exists() else None
    pairs, complete, guard, mech_rate = {}, True, True, None
    e8_train = {p: e8.read_jsonl(ROOT / e9.E8_DIR / f'e8_child_of_{p}' / 'train.jsonl') for p in PARENTS}
    for parent in PARENTS:
        name = cand(parent)
        cdir = out_dir / name
        ref = e8_reference_8(parent)
        tl = cdir / 'train.jsonl'
        train_log = e8.read_jsonl(tl) if tl.exists() else []
        if len(train_log) != ITERATIONS or not (cdir / 'model.pt').exists():
            complete = False
        reports, trace_rows, per_seed, mech_steps = [], [], [], []
        for seed in EVAL_SEEDS:
            rp = cdir / f'{seed}.report.jsonl.gz'
            if not rp.exists():
                complete = False
                per_seed.append({'seed': seed, 'status': 'not_run'})
                continue
            rep = e8.read_jsonl(rp)[0]
            rows = e8.read_jsonl(cdir / f'{seed}.trace.jsonl.gz')
            steps = e8.load_steps(cdir / f'{seed}.steps.jsonl.gz')
            if len(rows) != len(steps) or len(rows) != rep['frames']:
                raise ValueError(f'{name} {seed}: trace/steps/report length mismatch')
            reports.append(rep)
            trace_rows += rows
            if parent == MECH_PARENT and seed in MECH_SEEDS:
                mech_steps += steps
            per_seed.append({'seed': seed, 'e8_child_alive': ref[seed], 'alive': rep['alive_frames'],
                             'paired_diff_vs_e8_child': rep['alive_frames'] - ref[seed],
                             'divergence_step_vs_e8_child': e8.divergence_step(steps),
                             'deaths': rep['deaths'], 'frames': rep['frames'], 'cleared': bool(rep['cleared']),
                             'timeout_10k_not_clear': bool(rep['truncated'] and not rep['cleared']),
                             'high_regret_rate': e8a.summarize(steps).get('frac_regret_gt', {}).get('5.0')})
        audit = survival_dodge_audit.analyze(trace_rows) if trace_rows else None
        alive = [r['alive_frames'] for r in reports]
        bombs = sum(r['bombs_used'] for r in reports)
        fatal_out = audit['metrics']['fatal_outward_command_decisions'] if audit else None
        limit = e9.fatal_outward_limit(len(EVAL_SEEDS))
        ok = bombs == 0 and fatal_out is not None and fatal_out <= limit
        guard = guard and ok
        card, card_dec, _ = _card(cdir, parent, train_log) if train_log else (None, 0, None)
        if card:
            (cdir / 'DATASET_CARD.json').write_text(json.dumps(card, indent=1, sort_keys=True) + '\n')
        it0 = None
        if train_log:
            a0, b0 = train_log[0], e8_train[parent][0]
            keys = ('rollout_mean_alive_frames', 'executed_teacher_agreement', 'teacher_action_histogram',
                    'episodes', 'rollout_completed_episodes')
            it0 = {k: a0.get(k) == b0.get(k) for k in keys}
            it0['all_identical'] = all(it0.values())
        train_dec = STEPS_PER_ITERATION * len(train_log)
        pipeline_dec = res['g0']['decisions'] if (res['g0'] and parent == e9.G0_PARENT) else 0
        eval_dec = sum(r['frames'] for r in reports)
        cmean = mean(alive) if alive else None
        res['candidates'][name] = {
            'parent_checkpoint': f'{e8.CKPT_DIR}/e7_dagger_seed{parent}.pt', 'parent_sha256': e8.PARENTS[parent],
            'checkpoint': f'{name}/model.pt', 'training_seed_first': e8.train_seed(parent),
            'train_log': [{k: v for k, v in r.items() if k not in ('episodes', 'teacher_action_histogram')}
                          for r in train_log],
            'training_episode_seeds': [e['seed'] for r in train_log for e in r.get('episodes', [])],
            'iteration0_rollout_identical_to_e8': it0,
            'decisions': {'train': train_dec, 'pipeline_check': pipeline_dec, 'eval': eval_dec,
                          'train_eval_total': train_dec + pipeline_dec + eval_dec,
                          'train_eval_budget': TRAIN_EVAL_BUDGET, 'dataset_card_sample': card_dec,
                          'card_budget': CARD_BUDGET, 'total': train_dec + pipeline_dec + eval_dec + card_dec},
            'mean_alive': cmean, 'e8_child_mean_alive_same_seeds': mean(ref.values()),
            'relative_change_vs_e8': ((cmean - mean(ref.values())) / mean(ref.values())) if alive else None,
            'per_seed': per_seed,
            'seeds_above_e8_child': sum(s.get('paired_diff_vs_e8_child', 0) > 0 for s in per_seed),
            'seeds_below_e8_child': sum(s.get('paired_diff_vs_e8_child', 0) < 0 for s in per_seed),
            'deaths': sum(r['deaths'] for r in reports), 'bombs_used': bombs,
            'clears': sum(int(r['cleared']) for r in reports),
            'timeouts_10k_not_clears': sum(int(r['truncated'] and not r['cleared']) for r in reports),
            'fatal_outward_command_decisions': fatal_out, 'fatal_outward_limit': limit, 'guardrails_ok': ok,
            'dataset_card': f'{name}/DATASET_CARD.json' if card else None,
            'audit_v2': audit,
        }
        if alive and len(alive) == len(EVAL_SEEDS):
            pairs[parent] = (mean(ref.values()), cmean)
        if mech_steps:
            mech = {k: mech_summary(v) for k, v in (('all', mech_steps),
                                                     ('pre_hit_window', [s for s in mech_steps if s['pre_hit']]),
                                                     ('rest', [s for s in mech_steps if not s['pre_hit']]))}
            res['mechanism_check'] = {'policy': name, 'seeds': MECH_SEEDS, 'threshold': MECH_THRESHOLD,
                                      'e8_child_48700_t73': e8_mech_high_regret(),
                                      'e9_on_48700_reference': {'high_regret': 0.1065, 'teacher_optimal_share': 0.597},
                                      **mech}
            if all(s.get('status') != 'not_run' for s in per_seed if s['seed'] in MECH_SEEDS):
                mech_rate = mech['all']['high_regret_rate']
    v, ev = verdict_h10(pairs, mech_rate, guard, complete)
    res['verdict'], res['verdict_evidence'] = v, ev
    return res


def compact(out_dir):
    """Size control as E8/E9: outside the mechanism episodes keep only the 3 derived floats."""
    import gzip
    out_dir = pathlib.Path(out_dir)
    log_path = out_dir / 'compaction.json'
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    for path in sorted(out_dir.glob('e10_of_*/*.steps.jsonl.gz')):
        rel = path.relative_to(out_dir)
        if rel.parts[0] == cand(MECH_PARENT) and int(path.name.split('.')[0]) in MECH_SEEDS:
            continue
        rows = e8.read_jsonl(path)
        if not rows or 'scores' not in rows[0]:
            continue
        original = e8.sha256(path)
        tmp = path.with_suffix('.tmp')
        with gzip.GzipFile(tmp, 'xb', mtime=0) as f:
            for r in rows:
                c = {k: v for k, v in r.items() if k != 'scores'}
                c.update(e8.derived(r))
                f.write((json.dumps(c) + '\n').encode())
        tmp.replace(path)
        log[str(rel)] = {'original_sha256': original}
    log_path.write_text(json.dumps(log, indent=2, sort_keys=True) + '\n')


def finalize(out):
    out = pathlib.Path(out)
    before = aggregate(out)
    compact(out)
    res = aggregate(out)
    if json.dumps(before, sort_keys=True) != json.dumps(res, sort_keys=True):
        sys.exit('compaction changed the aggregate; refusing')
    (out / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    e8.write_manifest(out)
    print(json.dumps({'verdict': res['verdict'], 'evidence': res['verdict_evidence']}, indent=2))
    return 0


def cmd_recompute(a):
    out = pathlib.Path(a.evidence_dir)
    bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
           if e8.sha256(out / n) != d]
    cards = {p: p.read_text() for p in out.glob('*/DATASET_CARD.json')}
    again = aggregate(out)
    same_cards = all(p.read_text() == t for p, t in cards.items())
    for p, t in cards.items():
        p.write_text(t)
    stored = json.loads((out / 'result.json').read_text())
    same = json.dumps(again, sort_keys=True) == json.dumps(stored, sort_keys=True)
    print(json.dumps({'manifest_mismatches': bad, 'result_reproduced': same, 'cards_reproduced': same_cards,
                      'verdict': again['verdict']}, indent=2))
    return 0 if (same and same_cards and not bad) else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)

    def lib(s):
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
    s = sub.add_parser('g0'); lib(s); s.add_argument('--out-dir', required=True)
    s = sub.add_parser('run'); lib(s); s.add_argument('--out-dir', required=True)
    s.add_argument('--nothreads-shim', required=True); s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('train'); lib(s); s.add_argument('--parent', type=int, choices=PARENTS, required=True)
    s.add_argument('--out-dir', required=True)
    s.add_argument('--smoke-seed', type=int, help='engineering check only (47900-47999)')
    s.add_argument('--smoke-steps', type=int, help='engineering check only (1 iteration of N decisions)')
    for name in ('recompute', 'finalize'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = p.parse_args(argv)
    return {'g0': cmd_g0, 'run': cmd_run, 'train': cmd_train,
            'finalize': lambda x: finalize(x.evidence_dir), 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
