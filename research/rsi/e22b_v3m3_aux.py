#!/usr/bin/env python3
"""M40 / E22b: the anchored PPO recipe (E17 AUX-TEACHER) with v3-m3 aux labels, label source as the single factor
(claude/taisei-rsi-worker-brief-20261130-d.md, task M40; strategy claude/taisei-rsi-strategy-ppo-v2.md §1.1).

Preregistration: ledger PREREGISTRATION. Rebuilt simulator (public Taisei 5668c41b + patch), Stage 1 Easy, Reimu A,
1-frame actions, 10k-frame episode cap, skills forced NONE. One process per training run and evaluation episode.

H40: E17 AUX-TEACHER with v3-m3 aux labels beats the committed E17 AUX-TEACHER (E2 labels).

Single factor vs the committed E17 AUX-TEACHER control (T-20261128-112) = the aux label function.
  Arm V3M3-AUX (one candidate per E8 parent 48500 / 48600 / 48700): e17_ppo_aux_oracle.py's AUX-TEACHER training
  path verbatim (cmd_train with arm TEACHER: same E8 child init + sha256 check, fresh Adam lr 1e-4, shared
  SkillActorCritic, REWARD_PRESETS['v2.1'] (its conditional stay term keeps using the E2 scores), gamma 0.999,
  GAE 0.95, entropy 0.01, rollout 512, wall mask with the W-1 fix, skills NONE, critic warm-up 20k + E12's extension
  rule, 4 x 25,088 PPO-phase decisions, lambda_aux = 1.0, the same label boundaries / buffer / aux minibatch RNG /
  training game seeds 47000 + k), except that the label of every logged decision is
      v3-m3 = first argmax of risk_aware_teacher.risk_aware_scores_geom(obs, raw_bullets, margin=3)
  (M36, T-20261128-134; M37 H37a SUPPORTED, T-20261128-138) with the raw FFI bullet snapshot (angle,
  collision_size) from m36_teacher_geom.raw_enemy_bullets(env, obs) (M36's plumbing, unchanged; fails closed if it
  does not align with obs['bullets']), read from the pre-step snapshot env.prev before the native step. The swap
  happens inside the training child only: the env's own reward score function is pinned to the real E2
  risk_aware_scores, and the name e17.cmd_train binds for its label is a fail-closed dispatcher that only returns
  the v3-m3 scores computed for exactly that observation object. The E2 label and both score vectors are
  recorded for every decision (report only; buffer_scores.npz).
  Report-only additions (no effect on the update): torch_ppo grad_telemetry=True (QA-9: median clip factor per arm).
  Control: committed E17 AUX-TEACHER (16-seed means 6509.6875 / 5125.6875 / 6102.5625, mean 5912.65), valid because
  lane B's C0 (research/rsi/evidence/e17_control_detcheck_20261130/detcheck.json) is identical.
  Single-factor check (in the run, fail = INDETERMINATE): during the critic-only warm-up the actor is frozen and no
  aux update happens, so the candidate's warm-up train.jsonl rows (grad_telemetry stripped) and its warm-up step
  log (episode, step, move, digest, alive / deaths flags) and recorded E2 labels must equal the committed control's.
Evaluation exactly as E17: deterministic argmax, mask on, skills NONE, 16 dev seeds 42152-42167, risk-score traces
  with the pre-mask argmax; FREEZE gate v2 (movement_mask=True), mask-intervention, audit v2, beyond-teacher count,
  M2 agreement / high-regret. Mask-off evaluation on 42152-42159 (M26 / QA-7 rule; its outward-command rate is a
  SUPPORTED condition).
Criteria (brief M40 verbatim; rel_p = (cand_p - control_p) / control_p, paired by parent):
  H40 SUPPORTED  mean rel >= +0.05 AND >= 2 of 3 rel > 0 AND no rel < -0.10 AND Bombs = 0 AND mask-off outward-command
                 rate <= 0.05 (every candidate).
      FALSIFIED  evaluation complete AND mean rel <= 0.
  otherwise INDETERMINATE; any incomplete candidate (rc != 0, budget skip, failed single-factor check) -> INDETERMINATE.
Report only: gate v2 metrics; gate v3 U3 (M39 definition, idle_audit) from a <= N_V3-stay uniform sample per cell of
  each candidate's own deterministic masked rollouts on training seeds 47600-47603 (m33_stay_oracle_audit rollout /
  label children, M25_BESTOF_H120 over all 18 actions, digests + policy reproduction checked every decision), against
  M39's committed U3_ref; beyond-teacher seeds; DATASET_CARD.json per buffer (100-state uniform oracle-fatal sample,
  as E17) with v3-m3 vs E2 label change rate and the QA-12 collapsed near-tie share.
Budget: hard stop 800,000 decisions per candidate (training + evaluation + mask-off + dataset-card sample + gate v3
  rollouts / replays / lookahead), 2,400,000 in total. Gate v3 labelling starts only after everything else of the
  candidate finished, with lookahead cap = 800,000 - spent - replay prefixes (m33 label stops before a state whose
  worst case 4,440 frames would pass the cap), so the hard stop holds.

Modes: run (orchestration), train / eval-maskoff / v3-rollout / v3-label (children), finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import e8_dagger_finetune as e8  # noqa: E402
import e12_ppo_warmstart as e12  # noqa: E402
import e13_oracle_relabel as e13  # noqa: E402
import e17_ppo_aux_oracle as e17  # noqa: E402
import e19_aux_only as e19  # noqa: E402
import e20_regret_aux as e20  # noqa: E402
import idle_audit as ia  # noqa: E402
import oracle_lookahead as ol  # noqa: E402
import survival_dodge_audit  # noqa: E402

PREREGISTRATION = 'T-20261128-142'
TASK_ID = 'M40'
PARENTS = e17.PARENTS
EVAL_SEEDS = e17.EVAL_SEEDS
MASKOFF_SEEDS = e19.MASKOFF_SEEDS
SEALED = set(range(43000, 43100))
MARGIN = 3.0
LABELLER = 'v3-m3: first argmax of risk_aware_scores_geom(obs, m36.raw_enemy_bullets(env, obs), margin=3)'
SUPPORT_MEAN, SUPPORT_MIN, MASKOFF_OUTWARD_MAX = 0.05, -0.10, 0.05
BUDGET = 800_000
TOTAL_BUDGET = 2_400_000
E17_DIR = e19.E17_DIR
C0_DIR = e19.C0_DIR
M39_RESULT = HERE / 'evidence' / 'm39_gate_v3_backfill_20261130' / 'result.json'
CONTROL_MEANS = e19.CONTROL_MEANS
MASKED_PARENT = e19.MASKED_PARENT
V3_SEEDS = (47600, 47601, 47602, 47603)      # M33's training seeds (gate v3 definition, brief M40)
N_V3 = 20                                    # stays sampled per cell (brief: <= 100); fixed a priori
V3_SELECT_SEED = 4040
V3_WORST_PER_STATE = 18 * 2 * 120 + 120      # = m33.WORST_PER_STATE
REGRET_THRESHOLD = ia.REGRET_THRESHOLD


def cand(parent):
    return f'v3m3_aux_{parent}'


ctrl = e19.ctrl
mean = e19.mean
read_gz, read_jsonl = e17.read_gz, e17.read_jsonl


# ------------------------------------------------------------------ pure helpers (tested)
def verdict(survival, maskoff_outward, bombs, complete):
    """survival: {parent: 16-seed mean}; maskoff_outward: {parent: rate}; bombs: candidate episodes (mask on)."""
    rel = {p: (survival[p] - CONTROL_MEANS[p]) / CONTROL_MEANS[p] for p in survival}
    ev = {'evaluation_complete': complete, 'bombs': bombs, 'rel_change_vs_aux_teacher': {str(p): v for p, v in rel.items()},
          'mean_alive': {str(p): v for p, v in survival.items()},
          'maskoff_outward_command_rate': {str(p): v for p, v in maskoff_outward.items()},
          'control_means': {str(p): CONTROL_MEANS[p] for p in PARENTS}}
    if not complete or len(rel) != 3 or len(maskoff_outward) != 3:
        return 'INDETERMINATE', ev
    m = mean(rel.values())
    ev.update({'mean_rel': m, 'parents_improved': sum(v > 0 for v in rel.values()), 'min_rel': min(rel.values()),
               'max_maskoff_outward': max(maskoff_outward.values())})
    if m <= 0:
        return 'FALSIFIED', ev
    if (m >= SUPPORT_MEAN and ev['parents_improved'] >= 2 and ev['min_rel'] >= SUPPORT_MIN and bombs == 0
            and ev['max_maskoff_outward'] <= MASKOFF_OUTWARD_MAX):
        return 'SUPPORTED', ev
    return 'INDETERMINATE', ev


def collapsed_gap(scores):
    """Top-2 score gap over the 17 distinct actions (QA-12: drop the duplicate focused stay, action 9)."""
    s = sorted((v for a, v in enumerate(scores) if a != 9), reverse=True)
    return s[0] - s[1]


def is_stay(a):
    return int(a) % 9 == 0


def v3_cells(steps, anchor='hit'):
    """Gate v3 cell bookkeeping for one rollout (m33 step rows): returns (decisions for gate_v3_counts,
    {cell: [i, ...]} of the vulnerable stays). Flag rule = idle_audit v2 (stay, max(S) - S[a] > 5)."""
    ph = ol.pre_hit_indices(steps, anchor=anchor)
    dec, cells = [], {c: [] for c in ia.V3_CELLS}
    for r in steps:
        if not (bool(r['alive']) and not r['invulnerable']):
            continue
        stay = is_stay(r['move'])
        flagged = bool(stay and max(r['scores']) - r['scores'][int(r['move'])] > REGRET_THRESHOLD)
        if flagged != bool(r['flag']):
            raise ValueError(f'flag rule mismatch at {r["i"]}')
        pre = r['i'] in ph
        dec.append({'vulnerable': True, 'stay': stay, 'flagged': flagged, 'pre_hit': pre})
        if stay:
            cells[ia.gate_v3_cell(pre, flagged)].append(r['i'])
    return dec, cells


def v3_select(rollouts, n=N_V3, rng_seed=V3_SELECT_SEED):
    """rollouts: {seed: steps}. Pooled uniform sample of <= n stays per cell (keys (seed, i)). Returns
    (counts, {cell: [(seed, i), ...]}, {seed: [state dicts for m33 label]})."""
    decisions, keys = [], {c: [] for c in ia.V3_CELLS}
    pre_of = {}
    for seed in sorted(rollouts):
        d, cells = v3_cells(rollouts[seed])
        decisions += d
        ph = ol.pre_hit_indices(rollouts[seed], anchor='hit')
        for c, idx in cells.items():
            keys[c] += [(seed, i) for i in idx]
            for i in idx:
                pre_of[(seed, i)] = i in ph
    counts = ia.gate_v3_counts(decisions)
    sample = ia.gate_v3_sample(keys, n, rng_seed)
    per_seed = {s: [] for s in rollouts}
    for c, ks in sample.items():
        for seed, i in ks:
            per_seed[seed].append({'seed': seed, 'i': i, 'stratum': 'U' if c.endswith('flagged') and not
                                   c.endswith('not_flagged') else 'J', 'pre_hit': pre_of[(seed, i)], 'cell': c})
    for s in per_seed:
        per_seed[s].sort(key=lambda d: d['i'])
    return counts, sample, per_seed


def fatal_while_safe(row):
    safe = [int(a) for a, v in row['outcomes'].items() if v['alive']]
    return bool(safe) and int(row['move']) not in safe


# ------------------------------------------------------------------ child: training
class _V3State:
    env = None


def _real_e2():
    import risk_aware_teacher as rat
    return rat.risk_aware_scores


def cmd_train(a):
    """e17.cmd_train (arm TEACHER) with the v3-m3 label as the aux label (single factor)."""
    import numpy as np
    import risk_aware_teacher as rat
    import m36_teacher_geom as m36
    from native_rl import torch_ppo
    a.arm = 'TEACHER'
    real_e2 = rat.risk_aware_scores
    geom = rat.risk_aware_scores_geom
    rec = {'v3': [], 'e2': []}
    real_env = torch_ppo.TaiseiEnv

    class PreSnapEnv(real_env):
        """Computes the v3-m3 scores of the CURRENT observation from the pre-step raw snapshot (env.prev), before
        the native step; pins the env's own reward score function to the real E2 teacher."""

        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self._score_fn = real_e2
            self._v3_obs = None
            _V3State.env = self

        def step(self, action):
            o = self._obs
            v3 = [float(x) for x in geom(o, m36.raw_enemy_bullets(self, o), MARGIN)]
            e2 = [float(x) for x in real_e2(o)]
            self._v3_obs, self._v3_scores = o, v3
            rec['v3'].append(v3)
            rec['e2'].append(e2)
            return super().step(action)

    def dispatcher(obs):
        env = _V3State.env
        if env is None or env._v3_obs is None or obs is not env._v3_obs:
            raise RuntimeError('label dispatcher called for an observation without a pre-step v3-m3 snapshot')
        sc = env._v3_scores
        env._v3_obs = None          # consume exactly once per decision
        return sc

    def patched(orig):
        @functools.wraps(orig)
        def f(*args, **kw):
            if kw.get('entropy_coef') != e17.ENTROPY or 'policy_loss_coef' in kw or kw.get('aux_loss_fn') is None:
                raise RuntimeError('unexpected train() call')
            kw['grad_telemetry'] = True
            f.calls.append({k: kw[k] for k in ('entropy_coef', 'total_steps', 'seed', 'grad_telemetry')})
            return orig(*args, **kw)
        f.calls = []
        return f

    orig_train = torch_ppo.train
    wrapped = patched(orig_train)
    torch_ppo.TaiseiEnv, torch_ppo.train, rat.risk_aware_scores = PreSnapEnv, wrapped, dispatcher
    try:
        e17.cmd_train(a)
    finally:
        torch_ppo.TaiseiEnv, torch_ppo.train, rat.risk_aware_scores = real_env, orig_train, real_e2
    if len(wrapped.calls) != 1:
        raise RuntimeError('torch_ppo.train was not called exactly once')
    d = pathlib.Path(a.out_dir)
    log = read_gz(d / 'steps.jsonl.gz')
    if len(rec['v3']) != len(log) or len(rec['e2']) != len(log):
        raise RuntimeError(f'recorded scores {len(rec["v3"])} != step log {len(log)}')
    for g, r in enumerate(log):
        if ol.first_argmax(rec['v3'][g]) != r['teacher']:
            raise RuntimeError(f'step {g}: logged label is not the v3-m3 first argmax')
    bl = np.load(d / 'buffer_labels.npz')
    G = bl['g']
    np.savez_compressed(d / 'buffer_scores.npz', g=G,
                        v3m3_scores=np.asarray([rec['v3'][int(g)] for g in G], dtype=np.float32),
                        e2_scores=np.asarray([rec['e2'][int(g)] for g in G], dtype=np.float32),
                        e2_label=np.asarray([ol.first_argmax(rec['e2'][int(g)]) for g in G], dtype=np.int64))
    e13.write_gz(d / 'e2_labels.jsonl.gz', [{'g': g, 'e2': ol.first_argmax(s)} for g, s in enumerate(rec['e2'])])
    (d / 'arm_config.json').write_text(json.dumps(
        {'arm': 'V3M3-AUX', 'base': 'e17_ppo_aux_oracle.cmd_train arm TEACHER', 'labeller': LABELLER,
         'reward_score_fn': 'risk_aware_teacher.risk_aware_scores (E2, unchanged)',
         'train_call': wrapped.calls[0]}, indent=1, sort_keys=True) + '\n')


# ------------------------------------------------------------------ children: gate v3 (m33 children, our students)
def _m33_with(a):
    import m33_stay_oracle_audit as m33
    m33.STUDENTS = {int(a.v3_student): (str(pathlib.Path(a.v3_checkpoint).resolve().relative_to(ROOT)), a.v3_sha)}
    return m33


def cmd_v3_rollout(a):
    m33 = _m33_with(a)
    if a.seed not in V3_SEEDS:
        sys.exit('gate v3 rollouts run on training seeds 47600-47603 only')
    return m33.cmd_rollout(argparse.Namespace(library=a.library, resource_path=a.resource_path, student=a.v3_student,
                                              seed=a.seed, pipecheck=False, out=a.out, report_out=a.report_out))


def cmd_v3_label(a):
    m33 = _m33_with(a)
    if a.seed not in V3_SEEDS:
        sys.exit('gate v3 labelling runs on training seeds 47600-47603 only')
    return m33.cmd_label(argparse.Namespace(library=a.library, resource_path=a.resource_path, rollout=a.rollout,
                                            seed=a.seed, states=a.states, k0_student=a.v3_student, check_policy=True,
                                            cap=a.cap, out=a.out, meta_out=a.meta_out))


# ------------------------------------------------------------------ orchestration
def _spent_main(d):
    """Actual simulator decisions of one candidate's training, evaluations, mask-off and card sample."""
    n = len(read_gz(d / 'steps.jsonl.gz')) if (d / 'steps.jsonl.gz').exists() else 0
    for p in list(d.glob('eval_*.report.jsonl.gz')) + list((d / 'maskoff').glob('eval_*.report.jsonl.gz')):
        n += read_gz(p)[0]['frames']
    cd = d / 'card_sample'
    for p in cd.glob('*.labels.jsonl.gz'):
        n += sum(r['frames'] for r in read_gz(p))
    for p in cd.glob('*.replay.jsonl.gz'):
        n += len(read_gz(p))
    return n


def _v3_rollout_decisions(d):
    return sum(len(read_gz(p)) for p in (d / 'gate_v3' / 'rollouts').glob('*.steps.jsonl.gz'))


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    c0 = json.loads((C0_DIR / 'detcheck.json').read_text())
    if not c0.get('identical'):
        sys.exit('C0 not identical: the committed control cannot be reused')
    (out / 'logs').mkdir(parents=True, exist_ok=True)
    meta_path = out / 'jobs.json'
    prov = e13.provenance(a)
    prov['preregistration'] = PREREGISTRATION
    meta = {'provenance': prov, 'jobs': [], 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    sch = e13.Sched(a.nproc, meta, meta_path)
    me = [sys.executable, __file__]
    nt = e13._nothreads_env(a)

    def after_train(parent):
        def f():
            c = cand(parent)
            ck = str(out / c / 'model.pt')
            for s in EVAL_SEEDS:
                pre = out / c / f'eval_{s}'
                sch.add(f'eval_{c}_{s}', [sys.executable, str(HERE / 'e17_ppo_aux_oracle.py'), 'eval-episode',
                                          '--checkpoint', ck, '--seed', str(s), '--trace-out', f'{pre}.trace.jsonl.gz',
                                          '--report-out', f'{pre}.report.jsonl.gz'] + e17._lib(a),
                        cand=c, out=f'{pre}.report.jsonl.gz')
            (out / c / 'maskoff').mkdir(exist_ok=True)
            for s in MASKOFF_SEEDS:
                pre = out / c / 'maskoff' / f'eval_{s}'
                sch.add(f'maskoff_{c}_{s}', me + ['eval-maskoff', '--checkpoint', ck, '--seed', str(s),
                                                  '--trace-out', f'{pre}.trace.jsonl.gz',
                                                  '--report-out', f'{pre}.report.jsonl.gz'] + e17._lib(a),
                        cand=c, out=f'{pre}.report.jsonl.gz')
            card(c)
            sha = e8.sha256(ck)
            (out / c / 'gate_v3' / 'rollouts').mkdir(parents=True, exist_ok=True)
            for s in V3_SEEDS:
                pre = out / c / 'gate_v3' / 'rollouts' / f'{s}'
                sch.add(f'v3roll_{c}_{s}', me + ['v3-rollout', '--v3-student', str(parent), '--v3-checkpoint', ck,
                                                 '--v3-sha', sha, '--seed', str(s), '--out', f'{pre}.steps.jsonl.gz',
                                                 '--report-out', f'{pre}.report.jsonl.gz'] + e17._lib(a),
                        cand=c, out=f'{pre}.report.jsonl.gz')
        return f

    def card(c):   # = e20 card(), with the E2 label in the replay rows (e13 label checks the E2 teacher label)
        cd = out / c / 'card_sample'
        cd.mkdir(exist_ok=True)
        log = read_gz(out / c / 'steps.jsonl.gz')
        e2l = {r['g']: r['e2'] for r in read_gz(out / c / 'e2_labels.jsonl.gz')}
        n = json.loads((out / c / 'boundaries.json').read_text())['labelled_upto']
        sample = e13.card_sample([log[:n]])
        by = {}
        for _, ep, k in sample:
            by.setdefault(ep, []).append(k)
        bound = e19.card_worst_case(len(log), {ep: max(ks) + 1 for ep, ks in by.items()}, len(sample))
        if bound['total'] > BUDGET:
            (cd / 'card_skipped.json').write_text(json.dumps(bound, indent=1, sort_keys=True) + '\n')
            return
        (cd / 'sample.json').write_text(json.dumps(sample))
        gidx = {(r['ep'], r['k']): g for g, r in enumerate(log)}
        for ep, ks in sorted(by.items()):
            rows = [r for r in log if r['ep'] == ep]
            rp = cd / f'{ep}.replay.jsonl.gz'
            if not rp.exists():
                e13.write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after'],
                                   'teacher': e2l[gidx[(ep, r['k'])]]} for r in rows[:max(ks) + 1]])
            (cd / f'{ep}.targets.json').write_text(json.dumps({str(k): list(range(18)) for k in ks}))
            sch.add(f'card_{c}_{ep}', [sys.executable, str(HERE / 'e13_oracle_relabel.py'), 'label', '--seed', str(ep),
                                       '--replay', str(rp), '--targets', str(cd / f'{ep}.targets.json'),
                                       '--out', str(cd / f'{ep}.labels.jsonl.gz')] + e17._lib(a),
                    cand=c, env=nt, out=str(cd / f'{ep}.labels.jsonl.gz'))

    for parent in PARENTS:
        c = cand(parent)
        sch.add(f'train_{c}', me + ['train', '--parent', str(parent), '--out-dir', str(out / c),
                                    '--nothreads-shim', a.nothreads_shim] + e17._lib(a),
                cand=c, then=after_train(parent), out=str(out / c / 'boundaries.json'))
    sch.loop()

    # phase 2: gate v3 labelling (report only), cap from the actual remaining per-candidate budget;
    # one lane per candidate (its seeds in order), up to a.nproc lanes at once
    import threading
    sem = threading.Semaphore(max(1, a.nproc))
    errors = []

    def lane(parent):
        with sem:
            try:
                v3_lane(parent)
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))

    def v3_lane(parent):
        c = cand(parent)
        d = out / c
        g3 = d / 'gate_v3'
        ro = {s: read_gz(g3 / 'rollouts' / f'{s}.steps.jsonl.gz') for s in V3_SEEDS
              if (g3 / 'rollouts' / f'{s}.steps.jsonl.gz').exists()}
        if len(ro) != len(V3_SEEDS):
            return
        counts, sample, per_seed = v3_select(ro)
        (g3 / 'selection.json').write_text(json.dumps({'counts': counts, 'sample': {k: [list(x) for x in v]
                                                                                    for k, v in sample.items()},
                                                       'n_per_cell': N_V3, 'rng_seed': V3_SELECT_SEED},
                                                      indent=1, sort_keys=True) + '\n')
        spent = _spent_main(d) + _v3_rollout_decisions(d)
        left = BUDGET - spent - sum(len(v) for v in ro.values())   # replays of the 4 rollouts
        budget = {'spent_before_labels': spent, 'replays_worst': sum(len(v) for v in ro.values()), 'lookahead_cap': left}
        (g3 / 'labels').mkdir(exist_ok=True)
        ck = str(d / 'model.pt')
        sha = e8.sha256(ck)
        for s in V3_SEEDS:
            sp = g3 / 'labels' / f'{s}.states.json'
            sp.write_text(json.dumps(per_seed[s]))
            if left < V3_WORST_PER_STATE:
                budget.setdefault('skipped_seeds', []).append(s)
                continue
            m = {'jobs': []}
            ol.run_jobs([(f'v3label_{c}_{s}', me + ['v3-label', '--v3-student', str(parent), '--v3-checkpoint', ck,
                                                    '--v3-sha', sha, '--seed', str(s), '--rollout',
                                                    str(g3 / 'rollouts' / f'{s}.steps.jsonl.gz'), '--states', str(sp),
                                                    '--cap', str(left), '--out', str(g3 / 'labels' / f'{s}.labels.jsonl.gz'),
                                                    '--meta-out', str(g3 / 'labels' / f'{s}.meta.json')] + e17._lib(a))],
                        1, m, extra_env=ol.label_env(a))
            meta['jobs'] += [dict(j, cand=c) for j in m['jobs']]
            mp = g3 / 'labels' / f'{s}.meta.json'
            if mp.exists():
                left -= json.loads(mp.read_text())['lookahead_frames']
        (g3 / 'budget.json').write_text(json.dumps(budget, indent=1, sort_keys=True) + '\n')

    th = [threading.Thread(target=lane, args=(p,)) for p in PARENTS]
    for t in th:
        t.start()
    for t in th:
        t.join()
    meta['gate_v3_errors'] = errors
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta_path.write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    return finalize(out)


# ------------------------------------------------------------------ aggregation (pure)
def _gate_v3(d, u3_ref):
    import numpy as np  # noqa: F401
    g3 = d / 'gate_v3'
    if not (g3 / 'selection.json').exists():
        return None, 0
    sel = json.loads((g3 / 'selection.json').read_text())
    ro = {s: read_gz(g3 / 'rollouts' / f'{s}.steps.jsonl.gz') for s in V3_SEEDS}
    counts, sample, _ = v3_select(ro)
    if counts != sel['counts'] or {k: [list(x) for x in v] for k, v in sample.items()} != sel['sample']:
        raise ValueError('gate v3 selection does not reproduce')
    cell_of = {(s, i): c for c, ks in sample.items() for s, i in ks}
    samples = {c: [] for c in ia.V3_CELLS}
    dec = sum(len(v) for v in ro.values())
    metas, labelled, pre = {}, 0, {'stay': [0, 0]}
    for s in V3_SEEDS:
        lp, mp = g3 / 'labels' / f'{s}.labels.jsonl.gz', g3 / 'labels' / f'{s}.meta.json'
        if not lp.exists():
            continue
        m = json.loads(mp.read_text())
        metas[str(s)] = m
        dec += m['replayed_decisions'] + m['lookahead_frames']
        for r in read_gz(lp):
            c = cell_of[(s, r['i'])]
            f = fatal_while_safe(r)
            samples[c].append((int(f), 1.0))
            labelled += 1
            if r['pre_hit']:
                pre['stay'][0] += f
                pre['stay'][1] += 1
    est = ia.u3_estimate(counts, samples)
    out = {'policy_states': 'own deterministic masked-argmax rollouts, training seeds 47600-47603',
           'n_per_cell_target': N_V3, 'counts': counts, 'labelled': labelled,
           'sample_counts_per_cell': {c: {'fatal_while_safe': sum(f for f, _ in v), 'n': len(v)} for c, v in samples.items()},
           'estimate': est, 'gate_v3_report_only': ia.freeze_gate_v3(est['U3'], u3_ref),
           'pre_hit_sampled_stays': {'fatal_while_safe': pre['stay'][0], 'n': pre['stay'][1]},
           'label_meta': metas, 'rollout_alive_frames': {str(s): read_gz(g3 / 'rollouts' / f'{s}.report.jsonl.gz')[0]['alive_frames']
                                                         for s in V3_SEEDS},
           'budget': json.loads((g3 / 'budget.json').read_text()) if (g3 / 'budget.json').exists() else None}
    return out, dec


def warmup_identity(d, parent, n_warm_rows):
    """Single-factor check: warm-up step-log rows + E2 labels equal the committed control's."""
    old_log = read_gz(E17_DIR / ctrl(parent) / 'steps.jsonl.gz')
    new_log = read_gz(d / 'steps.jsonl.gz')
    e2 = [r['e2'] for r in read_gz(d / 'e2_labels.jsonl.gz')]
    n = n_warm_rows
    keys = ('ep', 'k', 'move', 'skill', 'alive', 'invulnerable', 'pre_deaths', 'post_alive', 'post_deaths',
            'digest_after')
    bad = next((g for g in range(n) if any(new_log[g][k] != old_log[g][k] for k in keys) or e2[g] != old_log[g]['teacher']),
               None)
    return {'warmup_decisions': n, 'rows_and_e2_labels_identical': bad is None, 'first_difference': bad,
            'v3m3_vs_e2_label_change_rate_warmup': sum(new_log[g]['teacher'] != e2[g] for g in range(n)) / n if n else None}


def aggregate(out):
    import numpy as np
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text())
    c0 = json.loads((C0_DIR / 'detcheck.json').read_text())
    e17r = json.loads((E17_DIR / 'result.json').read_text())
    u3_ref = json.loads(M39_RESULT.read_text())['U3_ref']
    teacher_ref = json.loads((ROOT / e17.TEACHER_FILE).read_text())['arms'][e17.TEACHER_ARM]['per_seed_alive_frames']
    res = {'schema': 'e22b_v3m3_aux_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'spec': {'base': 'e17_ppo_aux_oracle AUX-TEACHER training path', 'labeller': LABELLER,
                    'budget_per_candidate': BUDGET, 'eval_seeds': EVAL_SEEDS, 'maskoff_seeds': MASKOFF_SEEDS,
                    'gate_v3': {'seeds': list(V3_SEEDS), 'n_per_cell': N_V3, 'rng_seed': V3_SELECT_SEED,
                                'oracle': 'M25_BESTOF_H120', 'U3_ref_m39': u3_ref}},
           'c0': {k: c0[k] for k in ('identical', 'rows_compared', 'rows_identical', 'files')},
           'sealed_final_seeds_used': 0, 'candidates': {}, 'control': {},
           'references': {'masked_parent_e12': {str(p): MASKED_PARENT[p] for p in PARENTS},
                          'aux_teacher_e17': {str(p): CONTROL_MEANS[p] for p in PARENTS},
                          'm39_u3_aux_teacher': {str(p): json.loads(M39_RESULT.read_text())['students'][str(p)]['estimate']['U3']
                                                 for p in PARENTS}},
           'failed_jobs': [j for j in jobs['jobs'] if j.get('rc') not in (0, None)
                           and not str(j.get('job', j.get('name', ''))).startswith('v3label_')],
           'gate_v3_failed_jobs_report_only': [j for j in jobs['jobs'] if j.get('rc') not in (0, None)
                                               and str(j.get('job', j.get('name', ''))).startswith('v3label_')],
           'gate_v3_errors_report_only': jobs.get('gate_v3_errors', [])}
    complete = not res['failed_jobs'] and bool(c0.get('identical'))
    surv, mo_out, bombs = {}, {}, 0
    for parent in PARENTS:
        ce = e17r['candidates'][ctrl(parent)]
        if ce['mean_alive'] != CONTROL_MEANS[parent]:
            raise ValueError('committed control mean differs from the preregistered value')
        cm = e19._mech(ce)
        cm['stay_rate'] = ce['freeze']['stay_rate']
        res['control'][ctrl(parent)] = {'mean_alive': ce['mean_alive'], 'bombs_used': ce['bombs_used'],
                                        'model_sha256': ce['model_sha256'], 'mechanism_report': cm,
                                        'beyond_teacher_count': ce.get('beyond_teacher_count')}
        c = cand(parent)
        d = out / c
        ent = {'arm': 'V3M3-AUX', 'parent': parent}
        if not (d / 'boundaries.json').exists() or not (d / 'model.pt').exists():
            complete = False
            res['candidates'][c] = dict(ent, status='incomplete')
            continue
        rows_t = read_jsonl(d / 'train.jsonl')
        bjs = json.loads((d / 'boundaries.json').read_text())
        log = read_gz(d / 'steps.jsonl.gz')
        ent['arm_config'] = json.loads((d / 'arm_config.json').read_text())
        ent['training'] = e17._train_summary(rows_t)
        gt = [r['grad_telemetry'] for r in rows_t if not r.get('critic_only') and r.get('grad_telemetry')]
        if gt:
            ent['grad_telemetry_ppo_phase'] = {
                'updates': len(gt), 'clip_factor_mean': mean(g['clip_factor_mean'] for g in gt),
                'clip_factor_median_of_updates': float(np.median([g['clip_factor_mean'] for g in gt])),
                'total_norm_mean': mean(g['total_norm_mean'] for g in gt),
                'clipped_share_mean': mean(g['clipped_share'] for g in gt)}
        ent['label_boundaries'] = bjs['records']
        ent['model_sha256'] = e8.sha256(d / 'model.pt')
        old = read_jsonl(E17_DIR / ctrl(parent) / 'train.jsonl')
        warm_new = [r for r in rows_t if r.get('critic_only')]
        strip = ('grad_telemetry',)
        n, same, first = e19.compare_rows([{k: v for k, v in r.items() if k not in strip} for r in warm_new],
                                          [r for r in old if r.get('critic_only')])
        n_warm_dec = warm_new[-1]['steps'] if warm_new else 0
        wid = warmup_identity(d, parent, n_warm_dec)
        sf_ok = (same == n == len(warm_new) and n > 0 and wid['rows_and_e2_labels_identical'])
        ent['single_factor_check'] = {'critic_warmup_rows': len(warm_new), 'compared_with_control': n, 'identical': same,
                                      'first_difference': first, 'ignored_keys': list(strip), 'warmup_steps': wid,
                                      'pass': sf_ok}
        if not sf_ok:
            complete = False
        # labels on the final aux buffer
        bl = np.load(d / 'buffer_labels.npz')
        bs = np.load(d / 'buffer_scores.npz')
        if not (bs['g'] == bl['g']).all():
            raise ValueError('buffer_scores / buffer_labels misaligned')
        v3 = bl['final'].astype(int).tolist()
        e2 = bs['e2_label'].astype(int).tolist()
        if [ol.first_argmax([float(x) for x in s]) for s in bs['v3m3_scores'][:200]] != v3[:200]:
            raise ValueError('stored v3-m3 scores do not reproduce the buffer labels')
        nb = len(v3)
        gaps = [collapsed_gap([float(x) for x in s]) for s in bs['v3m3_scores']]
        ent['buffer_labels'] = {
            'states': nb, 'v3m3_vs_e2_label_change_rate': sum(x != y for x, y in zip(v3, e2)) / nb,
            'v3m3_stay_share': sum(is_stay(x) for x in v3) / nb, 'e2_stay_share': sum(is_stay(x) for x in e2) / nb,
            'v3m3_near_tie_gap_lt_1_collapsed_17': sum(g < 1.0 for g in gaps) / nb,
            'v3m3_near_tie_gap_lt_0.01_collapsed_17': sum(g < 0.01 for g in gaps) / nb}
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
            cps = next(x for x in ce['per_seed'] if x['seed'] == s)
            per_seed.append({'seed': s, 'alive': rep['alive_frames'], 'deaths': rep['deaths'],
                             'aux_teacher': cps['alive'], 'masked_parent': cps['masked_parent'],
                             'beyond_teacher': rep['alive_frames'] > teacher_ref[s - 42152]})
        ent['per_seed'] = per_seed
        if reps:
            ent['mean_alive'] = mean(r['alive_frames'] for r in reps)
            ent['bombs_used'] = sum(r['bombs_used'] for r in reps)
            ent['deaths'] = sum(r['deaths'] for r in reps)
            ent['clears'] = sum(bool(r['cleared']) for r in reps)
            ent['timeouts_10k_not_clears'] = sum(bool(r['truncated'] and not r['cleared']) for r in reps)
            ent['beyond_teacher_count'] = sum(p.get('beyond_teacher', False) for p in per_seed)
            ent['seeds_better_than_aux_teacher'] = sum(p['alive'] > p['aux_teacher'] for p in per_seed if 'alive' in p)
            ent['mask_intervention'] = {'decisions': mi_n, 'intervened': mi_k, 'rate': mi_k / mi_n if mi_n else None}
            audit = survival_dodge_audit.analyze(rows)['metrics']
            ent['audit_v2'] = {k: audit[k] for k in (
                'hit_transitions', 'pre_vulnerable_death_transitions', 'fatal_boundary_decisions',
                'fatal_outward_command_decisions', 'fraction_vulnerable_steps_near_boundary',
                'fraction_vulnerable_steps_command_outward', 'fraction_vulnerable_steps_pinned')}
            fz = ia.analyze_v2(rows, movement_mask=True)
            fz.pop('schema', None)
            ent['freeze'] = fz
            ent['unjustified_split'] = e20.unjustified_split(rows)
            ent['m2_agreement'] = e12.agreement_summary(e12.steps_from_trace(rows))
            ent['mechanism_report'] = e19._mech(ent)
        if len(reps) == len(EVAL_SEEDS):
            surv[parent] = ent['mean_alive']
            bombs += ent['bombs_used']
            ent['change_vs_aux_teacher'] = (ent['mean_alive'] - CONTROL_MEANS[parent]) / CONTROL_MEANS[parent]
            ent['change_vs_masked_parent'] = (ent['mean_alive'] - MASKED_PARENT[parent]) / MASKED_PARENT[parent]
        mo = e19._maskoff_block(d / 'maskoff')
        ent['maskoff'] = mo
        if mo is None:
            complete = False
        else:
            mo_out[parent] = mo['outward_command_rate']
        card, card_dec = e17._card(out, c, 'TEACHER', parent, log, bjs['labelled_upto'], bjs['records'])
        if card:
            e2b = {int(g): int(y) for g, y in zip(bs['g'], bs['e2_label'])}
            card.update({'name': f'{c}_final_aux_buffer', 'task': TASK_ID, 'arm': 'V3M3-AUX',
                         'source_policy': f'V3M3-AUX student (E17 AUX-TEACHER recipe with v3-m3 aux labels) '
                                          f'warm-started from the E8 child of {parent}, stochastic training rollouts '
                                          '(critic warm-up rollouts = frozen parent policy), wall mask on',
                         'labels': LABELLER + ' everywhere (no relabelling)',
                         'label_fields_note': ("'teacher' in buffer_labels.npz / steps.jsonl.gz and 'labels_differing_"
                                               "from_teacher' refer to the v3-m3 label (the training label); the E2 label "
                                               "is buffer_scores.npz e2_label; the card sample's 'teacher' oracle rows are E2"),
                         'v3m3_vs_e2': ent['buffer_labels'],
                         'card_sample_e2_label_oracle_fatal': None,
                         'buffer_scores': f'{c}/buffer_scores.npz (v3-m3 and E2 scores per buffer state, float32; E2 labels)'})
            # oracle-fatal of the E2 label on the same card states (report only)
            cd = out / c / 'card_sample'
            sample = [tuple(x) for x in json.loads((cd / 'sample.json').read_text())]
            gidx = {(r['ep'], r['k']): g for g, r in enumerate(log)}
            k_e2, k_n = 0, 0
            for ep in sorted({ep for _, ep, _ in sample}):
                for r in read_gz(cd / f'{ep}.labels.jsonl.gz'):
                    outc = {int(k): v for k, v in r['outcomes'].items()}
                    if not any(v['alive'] for v in outc.values()):
                        continue
                    k_n += 1
                    k_e2 += int(not outc[e2b[gidx[(ep, r['k'])]]]['alive'])
            card['card_sample_e2_label_oracle_fatal'] = {'fatal': k_e2, 'states_with_safe_action': k_n,
                                                         'rate': k_e2 / k_n if k_n else None}
            (d / 'DATASET_CARD.json').write_text(json.dumps(card, indent=1, sort_keys=True) + '\n')
            ent['dataset_card'] = f'{c}/DATASET_CARD.json'
        g3, g3_dec = _gate_v3(d, u3_ref)
        ent['gate_v3_report_only'] = g3
        dec = {'train': ent['training']['decisions'], 'eval': sum(r['frames'] for r in reps),
               'maskoff_eval': mo['frames'] if mo else 0, 'dataset_card_sample': card_dec, 'gate_v3': g3_dec}
        dec['total'] = sum(dec.values())
        dec['budget'] = BUDGET
        if dec['total'] > BUDGET:
            complete = False
        ent['decisions'] = dec
        res['candidates'][c] = ent
    v, ev = verdict(surv, mo_out, bombs, complete)
    res['verdict'], res['verdict_evidence'] = {'H40': v}, ev
    tot = {c: e['decisions']['total'] for c, e in res['candidates'].items() if 'decisions' in e}
    res['decisions'] = {'per_candidate': tot, 'total': sum(tot.values()),
                        'max_per_candidate': max(tot.values()) if tot else None}
    return res


def finalize(out):
    out = pathlib.Path(out)
    res = aggregate(out)
    (out / 'result.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    e8.write_manifest(out)
    print(json.dumps({'verdict': res['verdict'], 'evidence': res['verdict_evidence'], 'decisions': res['decisions']},
                     indent=1))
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
    s = sub.add_parser('run'); lib(s); s.add_argument('--out-dir', required=True)
    s.add_argument('--nothreads-shim', required=True); s.add_argument('--nproc', type=int, default=os.cpu_count() or 1)
    s = sub.add_parser('train'); lib(s)
    s.add_argument('--parent', type=int, choices=PARENTS, required=True); s.add_argument('--out-dir', required=True)
    s.add_argument('--nothreads-shim', required=True)
    s.add_argument('--smoke-steps', type=int, help='engineering check only (game seeds 47900+)')
    s.add_argument('--smoke-phase', type=int, default=1024)
    s.add_argument('--smoke-warmup', type=int, default=512)
    s = sub.add_parser('eval-maskoff'); lib(s)
    for k in ('--checkpoint', '--trace-out', '--report-out'):
        s.add_argument(k, required=True)
    s.add_argument('--seed', type=int, required=True)
    for name in ('v3-rollout', 'v3-label'):
        s = sub.add_parser(name); lib(s)
        for k in ('--v3-checkpoint', '--v3-sha', '--out'):
            s.add_argument(k, required=True)
        s.add_argument('--v3-student', type=int, choices=PARENTS, required=True)
        s.add_argument('--seed', type=int, required=True)
        if name == 'v3-rollout':
            s.add_argument('--report-out', required=True)
        else:
            for k in ('--rollout', '--states', '--meta-out'):
                s.add_argument(k, required=True)
            s.add_argument('--cap', type=int, required=True)
    for name in ('recompute', 'finalize'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = p.parse_args(argv)
    if getattr(a, 'seed', None) is not None and (a.seed in SEALED or a.seed in set(EVAL_SEEDS)) and a.mode != 'eval-maskoff':
        sys.exit('dev/sealed seeds are not allowed in this mode')
    return {'run': cmd_run, 'train': cmd_train, 'eval-maskoff': e19.cmd_eval_maskoff,
            'v3-rollout': cmd_v3_rollout, 'v3-label': cmd_v3_label,
            'finalize': lambda x: finalize(x.evidence_dir), 'recompute': cmd_recompute}[a.mode](a) or 0


if __name__ == '__main__':
    sys.exit(main())
