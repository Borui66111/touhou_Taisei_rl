#!/usr/bin/env python3
"""M31 / E20: regret-weighted aux CE against unjustified stays (claude/taisei-rsi-worker-brief-20261130-b.md,
task M31; strategy claude/taisei-rsi-strategy-ppo-v2.md §1.5 "no unjustified standing still", §5 idea
"regret-weighted aux CE").

Preregistration: ledger PREREGISTRATION. Rebuilt simulator (public Taisei 5668c41b + patch), Stage 1 Easy, Reimu A,
1-frame actions, 10k-frame episode cap, skills forced NONE. One process per training run and evaluation episode.

H31: weighting the aux CE by the teacher-score regret of the student's current choice cuts unjustified stays to the
gate limit without losing survival.

Single factor vs the committed E17 AUX-TEACHER control (T-20261128-112) = the aux sample weights.
  Arm REGRET-AUX (one candidate per E8 parent 48500 / 48600 / 48700): e17_ppo_aux_oracle.py's AUX-TEACHER training
  path verbatim (cmd_train with arm TEACHER: same E8 child init + sha256 check, fresh Adam lr 1e-4, shared
  SkillActorCritic, REWARD_PRESETS['v2.1'], gamma 0.999, GAE 0.95, entropy 0.01, rollout 512, wall mask with the
  W-1 fix, skills NONE, critic warm-up 20k + E12's extension rule, 4 x 25,088 PPO-phase decisions, lambda_aux = 1.0,
  the same label boundaries / buffer / aux minibatch RNG (same rng.choice draws) / training game seeds 47000 + k),
  except that the aux CE per sample is multiplied by
      w = 1 + min(r, 20) / 5,  r = S(label) - S(argmax of the current wall-masked movement logits),
  S = the teacher's risk_aware_scores for that state (recorded at the decision, i.e. the scores whose first argmax
  is the buffer label), argmax taken on the same forward pass, detached. r >= 0 by construction (label = first
  argmax of S; mask-invalid labels are excluded as in E17). w is normalised to mean 1 over the minibatch's valid
  samples (effective lambda_aux = 1). Constants 20 and 5 fixed a priori (brief).
  Report-only additions (no effect on the update): torch_ppo grad_telemetry=True (pre-clip norms read after
  backward), and per aux minibatch the gradient norms of the weighted and of the unweighted aux CE (torch.autograd.grad,
  which does not touch .grad) - QA-9's requested telemetry.
  Control: committed E17 AUX-TEACHER (16-seed means 6509.6875 / 5125.6875 / 6102.5625, mean 5912.65), valid because
  lane B's C0 (research/rsi/evidence/e17_control_detcheck_20261130/detcheck.json) is identical.
Evaluation exactly as E17: deterministic argmax, mask on, skills NONE, 16 dev seeds 42152-42167, risk-score traces
  with the pre-mask argmax; FREEZE gate v2 (movement_mask=True) per candidate on its own 16 seeds, mask-intervention,
  audit v2, beyond-teacher count, M2 agreement / high-regret. Report only: M26 mask-off evaluation on 42152-42159.
Criteria (brief M31 verbatim):
  H31 SUPPORTED  gate v2 unjustified-stay rule passes on >= 2/3 candidates AND the jitter rule passes on >= 2/3 AND
                 mean survival (mean of the 3 candidates' 16-seed means) >= 1.0 x 5912.65 AND Bombs = 0.
      FALSIFIED  unjustified-stay rate not lower than the paired AUX-TEACHER candidate on >= 2/3 parents, OR mean
                 survival < 0.9 x 5912.65.
  otherwise INDETERMINATE; any incomplete candidate -> INDETERMINATE.
Budget: hard stop 800,000 decisions per candidate (training + evaluation + mask-off + dataset-card sample).

Modes: run (orchestration), train / eval-maskoff (child processes), finalize / recompute (pure).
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
import idle_audit  # noqa: E402
import oracle_lookahead as ol  # noqa: E402
import survival_dodge_audit  # noqa: E402

PREREGISTRATION = 'T-20261128-124'
TASK_ID = 'M31'
PARENTS = e17.PARENTS
EVAL_SEEDS = e17.EVAL_SEEDS
MASKOFF_SEEDS = e19.MASKOFF_SEEDS
SEALED = set(range(43000, 43100))
R_CAP, R_SCALE = 20.0, 5.0
SURVIVAL_REF = 5912.65          # brief: mean of the committed E17 AUX-TEACHER 16-seed means
FALSIFY_SURVIVAL = 0.9
BUDGET = 800_000
MAX_EPISODE = e17.MAX_EPISODE
WINDOW = 120                    # pre-hit window (decisions ending at a hit), as e13/e17
E17_DIR = e19.E17_DIR
C0_DIR = e19.C0_DIR
CONTROL_MEANS = e19.CONTROL_MEANS
MASKED_PARENT = e19.MASKED_PARENT


def cand(parent):
    return f'regret_aux_{parent}'


ctrl = e19.ctrl
mean = e19.mean
read_gz, read_jsonl = e17.read_gz, e17.read_jsonl


# ------------------------------------------------------------------ pure helpers (tested)
def regret_weights(r):
    """w = 1 + min(r, 20)/5, then normalised to mean 1. r: 1-D numpy array (>= 0). Returns (w_raw, w_norm)."""
    import numpy as np
    r = np.asarray(r, dtype=np.float64)
    if (r < 0).any():
        raise ValueError('negative regret: label is not the first argmax of the stored scores')
    raw = 1.0 + np.minimum(r, R_CAP) / R_SCALE
    return raw, raw / raw.mean()


def unjustified_rule_pass(freeze):
    """Gate v1/v2 unjustified-stay rule (idle_audit.freeze_gate)."""
    return freeze['unjustified_stay_rate'] <= freeze['freeze']['unjustified_limit']


def verdict(survival, unjust, unjust_ctrl, unjust_pass, jitter_pass, bombs, complete):
    """survival / unjust / unjust_ctrl: {parent: value}; *_pass: {parent: bool}; bombs: E20 episodes."""
    ev = {'evaluation_complete': complete, 'bombs': bombs,
          'unjustified_stay_rate': {str(p): v for p, v in unjust.items()},
          'unjustified_stay_rate_aux_teacher': {str(p): v for p, v in unjust_ctrl.items()},
          'unjustified_rule_pass': {str(p): v for p, v in unjust_pass.items()},
          'jitter_rule_pass': {str(p): v for p, v in jitter_pass.items()},
          'mean_alive': {str(p): v for p, v in survival.items()}, 'survival_reference': SURVIVAL_REF}
    if not complete or len(survival) != 3 or len(unjust) != 3:
        return 'INDETERMINATE', ev
    ms = mean(survival.values())
    ev.update({'mean_survival': ms, 'mean_survival_ratio': ms / SURVIVAL_REF,
               'unjustified_lower_than_control_parents': sum(unjust[p] < unjust_ctrl[p] for p in PARENTS),
               'unjustified_rule_pass_count': sum(bool(unjust_pass[p]) for p in PARENTS),
               'jitter_rule_pass_count': sum(bool(jitter_pass[p]) for p in PARENTS)})
    not_lower = 3 - ev['unjustified_lower_than_control_parents']
    if not_lower >= 2 or ms < FALSIFY_SURVIVAL * SURVIVAL_REF:
        return 'FALSIFIED', ev
    if (ev['unjustified_rule_pass_count'] >= 2 and ev['jitter_rule_pass_count'] >= 2 and ms >= SURVIVAL_REF
            and bombs == 0):
        return 'SUPPORTED', ev
    return 'INDETERMINATE', ev


def unjustified_split(rows, window=WINDOW, threshold=idle_audit.REGRET_THRESHOLD):
    """Unjustified stays (idle_audit rule: vulnerable decision, stay command, max(S) - S[a] > 5) split into the
    `window` decisions ending at a hit transition (pre alive, post not alive) of the same episode vs elsewhere.
    rows: expanded trace rows of one or more episodes in order."""
    eps = {}
    for r in rows:
        eps.setdefault((r.get('seed'), r.get('episode_index')), []).append(r)
    out = {'pre_hit': {'vulnerable': 0, 'unjustified': 0}, 'elsewhere': {'vulnerable': 0, 'unjustified': 0}}
    for ep in eps.values():
        hits = [i for i, r in enumerate(ep) if r['pre'].get('alive') and not r['post'].get('alive')]
        near = set()
        for h in hits:
            near.update(range(max(0, h - window + 1), h + 1))
        for i, r in enumerate(ep):
            pre = r['pre']
            if not (pre.get('alive') and pre.get('invulnerable') is False):
                continue
            sc = pre['risk_scores']
            a = int(r['movement_action'])
            u = a % 9 == 0 and max(sc) - sc[a] > threshold
            k = 'pre_hit' if i in near else 'elsewhere'
            out[k]['vulnerable'] += 1
            out[k]['unjustified'] += int(u)
    for v in out.values():
        v['rate'] = v['unjustified'] / v['vulnerable'] if v['vulnerable'] else None
    tot = out['pre_hit']['unjustified'] + out['elsewhere']['unjustified']
    out['pre_hit_share_of_unjustified'] = out['pre_hit']['unjustified'] / tot if tot else None
    return out


class ScoreRecorder:
    """Stand-in for e17's `ol` module inside the training child: delegates everything to oracle_lookahead and
    records every scores vector passed to first_argmax (e17.cmd_train's SpyEnv calls ol.first_argmax(scores) exactly
    once per decision to form the teacher label, so row g of `scores` belongs to step-log row g)."""

    def __init__(self, ol):
        self._ol = ol
        self.scores = []

    def __getattr__(self, name):
        return getattr(self._ol, name)

    def first_argmax(self, sc):
        self.scores.append([float(v) for v in sc])
        return self._ol.first_argmax(sc)


class WeightStats:
    """Report-only accumulator of the aux weights and of the weighted vs unweighted aux gradient norms."""

    def __init__(self):
        self.n = self.n_rpos = self.n_rcap = 0
        self.sum_raw = {'stay': 0.0, 'move': 0.0}
        self.sum_norm = {'stay': 0.0, 'move': 0.0}
        self.cnt = {'stay': 0, 'move': 0}
        self.r_sum = 0.0
        self.hist = [0] * 6          # r bins: 0, (0,1], (1,5], (5,10], (10,20], >20
        self.gn = []                 # (weighted_norm, unweighted_norm) per minibatch

    def add(self, r, raw, norm, labels):
        import numpy as np
        self.n += len(r)
        self.n_rpos += int((r > 0).sum())
        self.n_rcap += int((r > R_CAP).sum())
        self.r_sum += float(r.sum())
        edges = [0.0, 1.0, 5.0, 10.0, 20.0]
        self.hist[0] += int((r == 0).sum())
        for j in range(4):
            self.hist[j + 1] += int(((r > edges[j]) & (r <= edges[j + 1])).sum())
        self.hist[5] += int((r > 20.0).sum())
        stay = (np.asarray(labels) % 9) == 0
        for k, m in (('stay', stay), ('move', ~stay)):
            self.cnt[k] += int(m.sum())
            self.sum_raw[k] += float(raw[m].sum())
            self.sum_norm[k] += float(norm[m].sum())

    def summary(self):
        import numpy as np
        g = np.asarray(self.gn, dtype=np.float64) if self.gn else np.zeros((0, 2))
        out = {'aux_samples': self.n, 'share_r_positive': self.n_rpos / self.n if self.n else None,
               'share_r_above_cap_20': self.n_rcap / self.n if self.n else None,
               'mean_r': self.r_sum / self.n if self.n else None,
               'r_histogram': dict(zip(['0', '(0,1]', '(1,5]', '(5,10]', '(10,20]', '>20'], self.hist)),
               'label_counts': dict(self.cnt),
               'mean_raw_w': {k: (self.sum_raw[k] / self.cnt[k] if self.cnt[k] else None) for k in self.cnt},
               'mean_normalised_w': {k: (self.sum_norm[k] / self.cnt[k] if self.cnt[k] else None) for k in self.cnt},
               'grad_norm_minibatches': len(g)}
        if len(g):
            out.update({'aux_grad_norm_weighted_median': float(np.median(g[:, 0])),
                        'aux_grad_norm_unweighted_median': float(np.median(g[:, 1])),
                        'aux_grad_norm_ratio_median': float(np.median(g[:, 0] / np.maximum(g[:, 1], 1e-12))),
                        'aux_grad_norm_weighted_mean': float(g[:, 0].mean()),
                        'aux_grad_norm_unweighted_mean': float(g[:, 1].mean())})
        return out


def weighted_aux_loss_factory(buf, rng, scores, stats, lam=e17.LAMBDA_AUX, batch=e17.AUX_BATCH):
    """e17.aux_loss_factory with per-sample regret weights. Same rng.choice draw, same valid filter, same masked
    logits; loss = lam * mean(w_norm * CE_i). `scores`: list indexed by global step g (ScoreRecorder.scores)."""
    import numpy as np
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
        yv = y[valid]
        yt = torch.as_tensor(yv)
        S = np.asarray([scores[int(g)] for g in buf.G[ix][valid]], dtype=np.float64)
        for s_row, lab in zip(S, yv):
            if ol.first_argmax(list(s_row)) != int(lab):   # the real module (e17.ol is the recorder)
                raise RuntimeError('stored scores do not reproduce the buffer label')
        am = logits.detach().argmax(dim=1).numpy()
        rows = np.arange(len(yv))
        r = S[rows, yv] - S[rows, am]
        raw, wn = regret_weights(r)
        ce = torch.nn.functional.cross_entropy(logits, yt, reduction='none')
        w_t = torch.as_tensor(wn, dtype=ce.dtype)
        loss = (w_t * ce).mean()
        params = [q for q in model.parameters() if q.requires_grad]
        gw = torch.autograd.grad(lam * loss, params, retain_graph=True, allow_unused=True)
        gu = torch.autograd.grad(lam * ce.mean(), params, retain_graph=True, allow_unused=True)

        def norm(gs):
            return float(torch.sqrt(sum((g.detach() ** 2).sum() for g in gs if g is not None)))
        stats.gn.append((norm(gw), norm(gu)))
        stats.add(r, raw, wn, yv)
        acc = float((logits.argmax(dim=1) == yt).float().mean())
        stay = (yv % 9) == 0
        return lam * loss, {'n': int(valid.sum()), 'loss': float(loss.detach()), 'accuracy': acc,
                            'excluded_masked_label': excl, 'unweighted_loss': float(ce.mean().detach()),
                            'share_r_positive': float((r > 0).mean()), 'mean_raw_w': float(raw.mean()),
                            'mean_norm_w_stay_labels': float(wn[stay].mean()) if stay.any() else None,
                            'mean_norm_w_move_labels': float(wn[~stay].mean()) if (~stay).any() else None}
    return fn


def patched_train(orig):
    """torch_ppo.train wrapper for the REGRET-AUX child: asserts the E17 TEACHER settings, adds grad_telemetry."""
    @functools.wraps(orig)
    def f(*args, **kw):
        if kw.get('entropy_coef') != e17.ENTROPY or 'policy_loss_coef' in kw or kw.get('aux_loss_fn') is None:
            raise RuntimeError('unexpected train() call')
        kw['grad_telemetry'] = True
        f.calls.append({k: kw[k] for k in ('entropy_coef', 'total_steps', 'seed', 'grad_telemetry')})
        return orig(*args, **kw)
    f.calls = []
    return f


# ------------------------------------------------------------------ child processes
def cmd_train(a):
    """e17.cmd_train (arm TEACHER = relabelling off) with regret-weighted aux CE."""
    import numpy as np
    from native_rl import torch_ppo
    a.arm = 'TEACHER'
    if e17.ol is not ol:
        raise RuntimeError('e17.ol is not oracle_lookahead')
    rec = ScoreRecorder(ol)
    stats = WeightStats()
    orig_factory = e17.aux_loss_factory
    e17.ol = rec
    e17.aux_loss_factory = lambda buf, rng: weighted_aux_loss_factory(buf, rng, rec.scores, stats)
    wrapped = patched_train(torch_ppo.train)
    torch_ppo.train = wrapped
    try:
        e17.cmd_train(a)
    finally:
        e17.ol, e17.aux_loss_factory = ol, orig_factory
    if len(wrapped.calls) != 1:
        raise RuntimeError('torch_ppo.train was not called exactly once')
    d = pathlib.Path(a.out_dir)
    log = read_gz(d / 'steps.jsonl.gz')
    if len(rec.scores) != len(log):
        raise RuntimeError(f'scores {len(rec.scores)} != step log {len(log)}')
    bl = np.load(d / 'buffer_labels.npz')
    S = np.asarray([rec.scores[int(g)] for g in bl['g']], dtype=np.float32)
    np.savez_compressed(d / 'buffer_scores.npz', g=bl['g'], scores=S)
    (d / 'weight_stats.json').write_text(json.dumps(stats.summary(), indent=1, sort_keys=True) + '\n')
    (d / 'arm_config.json').write_text(json.dumps(
        {'arm': 'REGRET-AUX', 'base': 'e17_ppo_aux_oracle.cmd_train arm TEACHER',
         'weight': 'w = 1 + min(r, 20)/5, r = S(label) - S(argmax wall-masked logits), normalised to minibatch mean 1',
         'train_call': wrapped.calls[0]}, indent=1, sort_keys=True) + '\n')


# ------------------------------------------------------------------ orchestration (= e19.cmd_run with our candidates)
def cmd_run(a):
    import subprocess  # noqa: F401  (children via e13.Sched)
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
        return f

    def card(c):   # = e19 / e17 card(): uniform 100-state oracle-fatal sample of the final aux buffer
        cd = out / c / 'card_sample'
        cd.mkdir(exist_ok=True)
        log = read_gz(out / c / 'steps.jsonl.gz')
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
        for ep, ks in sorted(by.items()):
            rows = [r for r in log if r['ep'] == ep]
            rp = cd / f'{ep}.replay.jsonl.gz'
            if not rp.exists():
                e13.write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after'],
                                   'teacher': r['teacher']} for r in rows[:max(ks) + 1]])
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
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta_path.write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    return finalize(out)


# ------------------------------------------------------------------ aggregation (pure)
def aggregate(out):
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text())
    c0 = json.loads((C0_DIR / 'detcheck.json').read_text())
    e17r = json.loads((E17_DIR / 'result.json').read_text())
    teacher_ref = json.loads((ROOT / e17.TEACHER_FILE).read_text())['arms'][e17.TEACHER_ARM]['per_seed_alive_frames']
    res = {'schema': 'e20_regret_aux_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'spec': {'base': 'e17_ppo_aux_oracle AUX-TEACHER training path', 'r_cap': R_CAP, 'r_scale': R_SCALE,
                    'weight': '1 + min(r, 20)/5 normalised to minibatch mean 1; r = S(label) - S(masked argmax)',
                    'budget_per_candidate': BUDGET, 'eval_seeds': EVAL_SEEDS, 'maskoff_seeds': MASKOFF_SEEDS},
           'c0': {k: c0[k] for k in ('identical', 'rows_compared', 'rows_identical', 'files')},
           'sealed_final_seeds_used': 0, 'candidates': {}, 'control': {},
           'references': {'masked_parent_e12': {str(p): MASKED_PARENT[p] for p in PARENTS},
                          'aux_teacher_e17': {str(p): CONTROL_MEANS[p] for p in PARENTS}},
           'failed_jobs': [j for j in jobs['jobs'] if j.get('rc') not in (0, None)]}
    complete = not res['failed_jobs'] and bool(c0.get('identical'))
    surv, unj, unj_c, unj_pass, jit_pass, bombs = {}, {}, {}, {}, {}, 0
    for parent in PARENTS:
        ce = e17r['candidates'][ctrl(parent)]
        if ce['mean_alive'] != CONTROL_MEANS[parent]:
            raise ValueError('committed control mean differs from the preregistered value')
        unj_c[parent] = ce['freeze']['unjustified_stay_rate']
        cm = e19._mech(ce)
        cm['unjustified_rule_pass'] = unjustified_rule_pass(ce['freeze'])
        cm['jitter_rule_pass'] = e17.jitter_rule_pass(ce['freeze'])
        cm['stay_rate'] = ce['freeze']['stay_rate']
        res['control'][ctrl(parent)] = {'mean_alive': ce['mean_alive'], 'bombs_used': ce['bombs_used'],
                                        'model_sha256': ce['model_sha256'], 'mechanism_report': cm,
                                        'beyond_teacher_count': ce.get('beyond_teacher_count')}
        c = cand(parent)
        d = out / c
        ent = {'arm': 'REGRET-AUX', 'parent': parent}
        if not (d / 'boundaries.json').exists() or not (d / 'model.pt').exists():
            complete = False
            res['candidates'][c] = dict(ent, status='incomplete')
            continue
        rows_t = read_jsonl(d / 'train.jsonl')
        bjs = json.loads((d / 'boundaries.json').read_text())
        log = read_gz(d / 'steps.jsonl.gz')
        ent['arm_config'] = json.loads((d / 'arm_config.json').read_text())
        ent['weight_stats'] = json.loads((d / 'weight_stats.json').read_text())
        ent['training'] = e17._train_summary(rows_t)
        gt = [r['grad_telemetry'] for r in rows_t if not r.get('critic_only') and r.get('grad_telemetry')]
        if gt:
            ent['grad_telemetry_ppo_phase'] = {
                'updates': len(gt), 'clip_factor_mean': mean(g['clip_factor_mean'] for g in gt),
                'total_norm_mean': mean(g['total_norm_mean'] for g in gt),
                'clipped_share_mean': mean(g['clipped_share'] for g in gt)}
        ent['label_boundaries'] = bjs['records']
        ent['model_sha256'] = e8.sha256(d / 'model.pt')
        old = read_jsonl(E17_DIR / ctrl(parent) / 'train.jsonl')
        nwarm = sum(bool(r.get('critic_only')) for r in rows_t)
        strip = ('grad_telemetry',)
        n, same, first = e19.compare_rows([{k: v for k, v in r.items() if k not in strip} for r in rows_t
                                           if r.get('critic_only')],
                                          [r for r in old if r.get('critic_only')])
        ent['single_factor_check'] = {'critic_warmup_rows': nwarm, 'compared_with_control': n, 'identical': same,
                                      'first_difference': first, 'ignored_keys': list(strip)}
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
            fz = idle_audit.analyze_v2(rows, movement_mask=True)
            fz.pop('schema', None)
            ent['freeze'] = fz
            ent['unjustified_split'] = unjustified_split(rows)
            ent['m2_agreement'] = e12.agreement_summary(e12.steps_from_trace(rows))
            mech = e19._mech(ent)
            mech['unjustified_rule_pass'] = unjustified_rule_pass(fz)
            mech['jitter_rule_pass'] = e17.jitter_rule_pass(fz)
            ent['mechanism_report'] = mech
        if len(reps) == len(EVAL_SEEDS):
            surv[parent] = ent['mean_alive']
            unj[parent] = ent['freeze']['unjustified_stay_rate']
            unj_pass[parent] = ent['mechanism_report']['unjustified_rule_pass']
            jit_pass[parent] = ent['mechanism_report']['jitter_rule_pass']
            bombs += ent['bombs_used']
            ent['change_vs_aux_teacher'] = (ent['mean_alive'] - CONTROL_MEANS[parent]) / CONTROL_MEANS[parent]
            ent['change_vs_masked_parent'] = (ent['mean_alive'] - MASKED_PARENT[parent]) / MASKED_PARENT[parent]
        mo = e19._maskoff_block(d / 'maskoff')
        ent['maskoff_report_only'] = mo
        card, card_dec = e17._card(out, c, 'TEACHER', parent, log, bjs['labelled_upto'], bjs['records'])
        if card:
            card.update({'name': f'{c}_final_aux_buffer', 'task': TASK_ID, 'arm': 'REGRET-AUX',
                         'source_policy': f'REGRET-AUX student (E17 AUX-TEACHER recipe with regret-weighted aux CE) '
                                          f'warm-started from the E8 child of {parent}, stochastic training rollouts '
                                          '(critic warm-up rollouts = frozen parent policy), wall mask on',
                         'aux_weights': {k: ent['weight_stats'][k] for k in (
                             'share_r_positive', 'mean_r', 'r_histogram', 'mean_raw_w', 'mean_normalised_w',
                             'aux_samples')},
                         'buffer_scores': f'{c}/buffer_scores.npz (teacher risk_aware_scores per buffer state, float32)'})
            (d / 'DATASET_CARD.json').write_text(json.dumps(card, indent=1, sort_keys=True) + '\n')
            ent['dataset_card'] = f'{c}/DATASET_CARD.json'
        dec = {'train': ent['training']['decisions'], 'eval': sum(r['frames'] for r in reps),
               'maskoff_eval': mo['frames'] if mo else 0, 'dataset_card_sample': card_dec}
        dec['total'] = sum(dec.values())
        dec['budget'] = BUDGET
        if dec['total'] > BUDGET:
            complete = False
        ent['decisions'] = dec
        res['candidates'][c] = ent
    v, ev = verdict(surv, unj, unj_c, unj_pass, jit_pass, bombs, complete)
    ev['change_vs_aux_teacher'] = {str(p): (surv[p] - CONTROL_MEANS[p]) / CONTROL_MEANS[p] for p in surv}
    res['verdict'], res['verdict_evidence'] = {'H31': v}, ev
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
    for name in ('recompute', 'finalize'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = p.parse_args(argv)
    return {'run': cmd_run, 'train': cmd_train, 'eval-maskoff': e19.cmd_eval_maskoff,
            'finalize': lambda x: finalize(x.evidence_dir), 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
