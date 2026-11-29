#!/usr/bin/env python3
"""M29 / E19: does the PPO policy gradient contribute to E17's gain? (claude/taisei-rsi-worker-brief-20261130-b.md,
task M29; strategy claude/taisei-rsi-strategy-ppo-v2.md §1.1 / §3 attribution).

Preregistration: ledger PREREGISTRATION. Rebuilt simulator (public Taisei 5668c41b + patch), Stage 1 Easy, Reimu A,
1-frame actions, 10k-frame episode cap, skills forced NONE. One process per training run and evaluation episode.

H29: the PPO policy-gradient terms (clipped surrogate + entropy bonus) add survival on top of the aux anchor.

Single factor vs the committed E17 AUX-TEACHER control (T-20261128-112) = the policy-gradient terms.
  Arm AUX-ONLY (one candidate per E8 parent 48500 / 48600 / 48700): e17_ppo_aux_oracle.py's AUX-TEACHER training
  path verbatim (cmd_train with arm TEACHER: same E8 child init + sha256 check, fresh Adam lr 1e-4, shared
  SkillActorCritic, REWARD_PRESETS['v2.1'], gamma 0.999, GAE 0.95, rollout 512, wall mask with the W-1 fix,
  skills NONE, critic warm-up 20k + E12's extension rule, 4 x 25,088 PPO-phase decisions, lambda_aux = 1.0, the
  same label boundaries / buffer / aux minibatch RNG / training game seeds 47000 + k), except that during the PPO
  phases the clipped-surrogate term gets weight 0 (torch_ppo policy_loss_coef = 0.0, opt-in; default 1.0 is
  bit-identical) and the entropy bonus gets weight 0 (entropy_coef = 0.0). Value loss, aux CE and stochastic
  rollout sampling are unchanged, so the state distribution is still on-policy.
  Control: committed E17 AUX-TEACHER (16-seed means 6509.6875 / 5125.6875 / 6102.5625), valid only if the C0
  determinism check (cmd_detcheck: aux_teacher_48500 re-trained with the current code, train.jsonl compared row by
  row on every key) is identical.
Evaluation exactly as E17: deterministic argmax, mask on, skills NONE, 16 dev seeds 42152-42167, risk-score traces
  with the pre-mask argmax; FREEZE gate v2 (movement_mask=True), mask-intervention, audit v2, beyond-teacher count,
  M2 agreement / high-regret. Report only: M26 mask-off evaluation on 42152-42159.
Criteria (brief M29 verbatim; 16-seed means, paired by parent; change = (AUX-TEACHER - AUX-ONLY) / AUX-ONLY):
  H29 SUPPORTED  mean change >= +5% AND AUX-TEACHER > AUX-ONLY on >= 2/3 parents AND Bombs = 0 (both arms).
      FALSIFIED  mean change <= 0.
  otherwise INDETERMINATE; any incomplete candidate -> INDETERMINATE.
Budget: hard stop 800,000 decisions per candidate (training + evaluation + mask-off + dataset-card sample).

Modes: detcheck (C0), run (orchestration), train / eval-episode / eval-maskoff (child processes),
finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import functools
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
import e17_ppo_aux_oracle as e17  # noqa: E402
import idle_audit  # noqa: E402
import survival_dodge_audit  # noqa: E402

PREREGISTRATION = 'T-20261128-122'
TASK_ID = 'M29'
PARENTS = e17.PARENTS
EVAL_SEEDS = e17.EVAL_SEEDS
MASKOFF_SEEDS = list(range(42152, 42160))
SEALED = set(range(43000, 43100))
POLICY_LOSS_COEF, ENTROPY_COEF = 0.0, 0.0
SUPPORT_REL = 0.05
BUDGET = 800_000
MAX_EPISODE = e17.MAX_EPISODE
E17_DIR = ROOT / 'research' / 'rsi' / 'evidence' / 'e17_ppo_aux_oracle_20261130'
C0_DIR = ROOT / 'research' / 'rsi' / 'evidence' / 'e17_control_detcheck_20261130'
C0_PARENT = 48500
CONTROL_MEANS = {48500: 6509.6875, 48600: 5125.6875, 48700: 6102.5625}   # T-20261128-112
MASKED_PARENT = {48500: 5171.625, 48600: 5320.3125, 48700: 5314.5}       # T-20261128-92


def cand(parent):
    return f'aux_only_{parent}'


def ctrl(parent):
    return e17.cand('TEACHER', parent)


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs) if xs else None


read_gz, read_jsonl = e17.read_gz, e17.read_jsonl


# ------------------------------------------------------------------ pure helpers (tested)
def verdict(aux_only, aux_teacher, bombs, complete):
    """aux_only / aux_teacher: {parent: 16-seed mean}. change = (AT - AO) / AO."""
    ch = {p: (aux_teacher[p] - aux_only[p]) / aux_only[p] for p in aux_only if p in aux_teacher}
    ev = {'change_teacher_vs_aux_only': {str(p): v for p, v in ch.items()}, 'evaluation_complete': complete,
          'bombs_both_arms': bombs}
    if not complete or len(ch) != 3:
        return 'INDETERMINATE', ev
    m = mean(ch.values())
    ev.update({'mean_change': m, 'aux_teacher_beats_aux_only_parents': sum(v > 0 for v in ch.values())})
    if m <= 0:
        return 'FALSIFIED', ev
    if m >= SUPPORT_REL and ev['aux_teacher_beats_aux_only_parents'] >= 2 and bombs == 0:
        return 'SUPPORTED', ev
    return 'INDETERMINATE', ev


def card_worst_case(train_decisions, replay_prefixes, n_states):
    """Worst-case candidate total if the dataset-card sample is launched (written before the run): actual
    training + 16 mask-on evals at the 10k cap + 8 mask-off evals at the cap + card replay prefixes + a full
    18-action lookahead of H = 60 frames per sampled state. The card sample runs only if this is <= BUDGET."""
    out = {'train': train_decisions, 'eval_cap': len(EVAL_SEEDS) * MAX_EPISODE,
           'maskoff_cap': len(MASKOFF_SEEDS) * MAX_EPISODE, 'card_replay': sum(replay_prefixes.values()),
           'card_lookahead_cap': n_states * 18 * e13.ol.HORIZON}
    out['total'] = sum(out.values())
    out['budget'] = BUDGET
    return out


def compare_rows(new, old):
    """Row-by-row comparison on every key. Returns (n_compared, n_identical, first_difference)."""
    n = min(len(new), len(old))
    same, first = 0, None
    for i in range(n):
        if json.dumps(new[i], sort_keys=True) == json.dumps(old[i], sort_keys=True):
            same += 1
        elif first is None:
            keys = sorted(set(new[i]) | set(old[i]))
            first = {'row': i, 'keys': [k for k in keys if new[i].get(k) != old[i].get(k)]}
    return n, same, first


def patched_train(orig, **override):
    """torch_ppo.train wrapper used by the AUX-ONLY child: injects policy_loss_coef and asserts entropy_coef."""
    @functools.wraps(orig)
    def f(*args, **kw):
        if kw.get('entropy_coef') != override['entropy_coef']:
            raise RuntimeError(f"entropy_coef {kw.get('entropy_coef')} != {override['entropy_coef']}")
        if 'policy_loss_coef' in kw:
            raise RuntimeError('policy_loss_coef already set')
        kw['policy_loss_coef'] = override['policy_loss_coef']
        f.calls.append({k: kw[k] for k in ('entropy_coef', 'policy_loss_coef', 'total_steps', 'seed')})
        return orig(*args, **kw)
    f.calls = []
    return f


# ------------------------------------------------------------------ child processes
def cmd_train(a):
    """e17.cmd_train (arm TEACHER = relabelling off) with the policy-gradient terms at weight 0."""
    from native_rl import torch_ppo
    a.arm = 'TEACHER'
    if e17.ENTROPY != 0.01:
        sys.exit('unexpected e17 entropy constant')
    e17.ENTROPY = ENTROPY_COEF
    wrapped = patched_train(torch_ppo.train, entropy_coef=ENTROPY_COEF, policy_loss_coef=POLICY_LOSS_COEF)
    torch_ppo.train = wrapped
    e17.cmd_train(a)
    if len(wrapped.calls) != 1:
        raise RuntimeError('torch_ppo.train was not called exactly once')
    (pathlib.Path(a.out_dir) / 'arm_config.json').write_text(json.dumps(
        {'arm': 'AUX-ONLY', 'base': 'e17_ppo_aux_oracle.cmd_train arm TEACHER', 'train_call': wrapped.calls[0]},
        indent=1, sort_keys=True) + '\n')


def cmd_eval_maskoff(a):
    """M26 protocol: deterministic, wall mask OFF, skills NONE (report only)."""
    import torch
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    if a.seed in SEALED or a.seed not in MASKOFF_SEEDS:
        sys.exit('development seeds 42152-42159 only')
    trace = []
    reports = torch_ppo.evaluate(e17._cfg(a), a.checkpoint, episodes=1, seed=a.seed, sampled=False,
                                 trace_callback=trace.append, force_skill_none=True, movement_mask=False,
                                 trace_scores=True)
    e13.write_gz(a.trace_out, [e12.compact_row(r) for r in trace])
    e13.write_gz(a.report_out, reports)


# ------------------------------------------------------------------ C0
def cmd_detcheck(a):
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    work = pathlib.Path(a.work_dir) / ctrl(C0_PARENT)
    t0 = time.time()
    if not (work / 'boundaries.json').exists():
        cmd = [sys.executable, str(HERE / 'e17_ppo_aux_oracle.py'), 'train', '--arm', 'TEACHER', '--parent',
               str(C0_PARENT), '--out-dir', str(work), '--nothreads-shim', a.nothreads_shim] + e17._lib(a)
        with open(out / 'detcheck_train.log', 'w') as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
        if rc != 0:
            sys.exit(f'detcheck training failed rc={rc}')
    new = read_jsonl(work / 'train.jsonl')
    old = read_jsonl(E17_DIR / ctrl(C0_PARENT) / 'train.jsonl')
    n, same, first = compare_rows(new, old)
    bj_new = json.loads((work / 'boundaries.json').read_text())
    bj_old = json.loads((E17_DIR / ctrl(C0_PARENT) / 'boundaries.json').read_text())
    for b in (bj_new, bj_old):
        b.pop('wall_s', None)
    files = {}
    for name in ('model.pt', 'buffer_labels.npz', 'steps.jsonl.gz'):
        files[name] = {'new': e8.sha256(work / name), 'committed': e8.sha256(E17_DIR / ctrl(C0_PARENT) / name)}
        files[name]['identical'] = files[name]['new'] == files[name]['committed']
    files['model.pt'].update(checkpoint_compare(work / 'model.pt', E17_DIR / ctrl(C0_PARENT) / 'model.pt'))
    res = {'task': TASK_ID, 'check': 'C0 (brief 2026-11-30-b): determinism of the committed E17 AUX-TEACHER control',
           'candidate': ctrl(C0_PARENT), 'scope': 'full re-train (all rows), more than the brief minimum '
                                                 '(critic warm-up + first PPO phase)',
           'rows_new': len(new), 'rows_committed': len(old), 'rows_compared': n, 'rows_identical': same,
           'first_difference': first, 'boundaries_identical_excluding_wall_s': bj_new == bj_old,
           'files': files, 'decisions': new[-1]['steps'] if new else 0,
           'provenance': e8.provenance(a), 'wall_s': round(time.time() - t0, 1)}
    res['identical'] = (len(new) == len(old) == n == same and res['boundaries_identical_excluding_wall_s'])
    res['checkpoint_tensors_identical'] = files['model.pt']['tensors_identical']
    (out / 'detcheck.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    (out / 'train.jsonl').write_text((work / 'train.jsonl').read_text())
    print(json.dumps({k: res[k] for k in ('rows_compared', 'rows_identical', 'identical', 'files', 'decisions')},
                     indent=1))
    return 0 if res['identical'] else 1


def checkpoint_compare(new_path, old_path):
    """Tensor-level comparison of two torch_ppo checkpoints: every tensor/array (model + optimizer state) must
    be equal; non-tensor metadata differences (e.g. config.library_path, config fields added later with
    defaults) are listed, not counted."""
    import numpy as np
    import torch
    a = torch.load(new_path, map_location='cpu', weights_only=False)
    b = torch.load(old_path, map_location='cpu', weights_only=False)
    out = {'tensors_compared': 0, 'tensor_differences': [], 'metadata_differences': []}

    def rec(x, y, path):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y), key=str):
                if k not in x or k not in y:
                    out['metadata_differences'].append({'path': path + str(k), 'only_in': 'new' if k in x else 'committed'})
                else:
                    rec(x[k], y[k], f'{path}{k}.')
        elif torch.is_tensor(x) or isinstance(x, np.ndarray):
            out['tensors_compared'] += 1
            same = torch.equal(x, y) if torch.is_tensor(x) else np.array_equal(x, y)
            if not same:
                out['tensor_differences'].append(path)
        elif isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)) and len(x) == len(y):
            for i, (u, v) in enumerate(zip(x, y)):
                rec(u, v, f'{path}{i}.')
        elif x != y:
            out['metadata_differences'].append({'path': path.rstrip('.'), 'new': repr(x)[:200], 'committed': repr(y)[:200]})
    rec(a, b, '')
    out['tensors_identical'] = out['tensors_compared'] > 0 and not out['tensor_differences']
    return out


# ------------------------------------------------------------------ orchestration
def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    c0 = json.loads((C0_DIR / 'detcheck.json').read_text())
    if not c0.get('identical'):
        sys.exit('C0 not identical: the committed control cannot be reused (run the control fresh)')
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

    def card(c):   # = e17.cmd_run's card(): uniform 100-state oracle-fatal sample of the final aux buffer
        cd = out / c / 'card_sample'
        cd.mkdir(exist_ok=True)
        log = read_gz(out / c / 'steps.jsonl.gz')
        n = json.loads((out / c / 'boundaries.json').read_text())['labelled_upto']
        sample = e13.card_sample([log[:n]])
        by = {}
        for _, ep, k in sample:
            by.setdefault(ep, []).append(k)
        bound = card_worst_case(len(log), {ep: max(ks) + 1 for ep, ks in by.items()}, len(sample))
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
def _maskoff_block(d):
    reps, rows = [], []
    for s in MASKOFF_SEEDS:
        p = d / f'eval_{s}.report.jsonl.gz'
        if not p.exists():
            return None
        reps.append(read_gz(p)[0])
        rows += [e12.expand_row(r) for r in read_gz(d / f'eval_{s}.trace.jsonl.gz')]
    audit = survival_dodge_audit.analyze(rows)['metrics']
    fz = idle_audit.analyze_v2(rows, movement_mask=False)
    return {'per_seed_alive_frames': [r['alive_frames'] for r in reps],
            'mean_alive_frames': mean(r['alive_frames'] for r in reps), 'bombs_used': sum(r['bombs_used'] for r in reps),
            'frames': sum(r['frames'] for r in reps), 'outward_command_rate': fz['outward_command_rate'],
            'gate_v2': fz['freeze_v2']['gate'], 'gate_v2_reasons': fz['freeze_v2']['reasons'],
            'unjustified_stay_rate': fz['unjustified_stay_rate'], 'jitter_rate': fz['jitter_rate'],
            'fatal_outward_command_decisions': audit['fatal_outward_command_decisions']}


def _mech(ent):
    t, fz = ent.get('training', {}), ent.get('freeze', {})
    return {'kl_to_parent_last': (t.get('kl_to_parent') or {}).get('last'),
            'kl_to_parent_max': (t.get('kl_to_parent') or {}).get('max'),
            'aux_accuracy_last10': (t.get('aux_last10') or {}).get('accuracy'),
            'explained_variance_last10': t.get('explained_variance_mean_last10'),
            'unjustified_stay_rate': fz.get('unjustified_stay_rate'), 'jitter_rate': fz.get('jitter_rate'),
            'stay_rate': fz.get('stay_rate'), 'gate_v2': (fz.get('freeze_v2') or {}).get('gate'),
            'gate_v2_reasons': (fz.get('freeze_v2') or {}).get('reasons'),
            'high_regret_rate_m2': (ent.get('m2_agreement') or {}).get('frac_regret_gt_5'),
            'exact_agreement_m2': (ent.get('m2_agreement') or {}).get('exact_agreement')}


def aggregate(out):
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text())
    c0 = json.loads((C0_DIR / 'detcheck.json').read_text())
    e17r = json.loads((E17_DIR / 'result.json').read_text())
    teacher_ref = json.loads((ROOT / e17.TEACHER_FILE).read_text())['arms'][e17.TEACHER_ARM]['per_seed_alive_frames']
    res = {'schema': 'e19_aux_only_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'spec': {'base': 'e17_ppo_aux_oracle AUX-TEACHER training path', 'policy_loss_coef': POLICY_LOSS_COEF,
                    'entropy_coef': ENTROPY_COEF, 'budget_per_candidate': BUDGET, 'eval_seeds': EVAL_SEEDS,
                    'maskoff_seeds': MASKOFF_SEEDS},
           'c0': {k: c0[k] for k in ('identical', 'rows_compared', 'rows_identical', 'files')},
           'sealed_final_seeds_used': 0, 'candidates': {}, 'control': {},
           'references': {'masked_parent_e12': {str(p): MASKED_PARENT[p] for p in PARENTS},
                          'aux_teacher_e17': {str(p): CONTROL_MEANS[p] for p in PARENTS}},
           'failed_jobs': [j for j in jobs['jobs'] if j.get('rc') not in (0, None)]}
    complete = not res['failed_jobs'] and bool(c0.get('identical'))
    ao, at, bombs = {}, {}, 0
    for parent in PARENTS:
        ce = e17r['candidates'][ctrl(parent)]
        if ce['mean_alive'] != CONTROL_MEANS[parent]:
            raise ValueError('committed control mean differs from the preregistered value')
        at[parent] = ce['mean_alive']
        bombs += ce['bombs_used']
        res['control'][ctrl(parent)] = {'mean_alive': ce['mean_alive'], 'bombs_used': ce['bombs_used'],
                                        'model_sha256': ce['model_sha256'], 'mechanism_report': _mech(ce)}
        c = cand(parent)
        d = out / c
        ent = {'arm': 'AUX-ONLY', 'parent': parent}
        if not (d / 'boundaries.json').exists() or not (d / 'model.pt').exists():
            complete = False
            res['candidates'][c] = dict(ent, status='incomplete')
            continue
        rows_t = read_jsonl(d / 'train.jsonl')
        bjs = json.loads((d / 'boundaries.json').read_text())
        log = read_gz(d / 'steps.jsonl.gz')
        ent['arm_config'] = json.loads((d / 'arm_config.json').read_text())
        ent['training'] = e17._train_summary(rows_t)
        ent['label_boundaries'] = bjs['records']
        ent['model_sha256'] = e8.sha256(d / 'model.pt')
        old = read_jsonl(E17_DIR / ctrl(parent) / 'train.jsonl')
        nwarm = sum(bool(r.get('critic_only')) for r in rows_t)
        n, same, first = compare_rows([r for r in rows_t if r.get('critic_only')],
                                      [r for r in old if r.get('critic_only')])
        ent['single_factor_check'] = {'critic_warmup_rows': nwarm, 'compared_with_control': n, 'identical': same,
                                      'first_difference': first}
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
            ent['seeds_aux_teacher_better'] = sum(p['aux_teacher'] > p['alive'] for p in per_seed if 'alive' in p)
            ent['mask_intervention'] = {'decisions': mi_n, 'intervened': mi_k, 'rate': mi_k / mi_n if mi_n else None}
            audit = survival_dodge_audit.analyze(rows)['metrics']
            ent['audit_v2'] = {k: audit[k] for k in (
                'hit_transitions', 'pre_vulnerable_death_transitions', 'fatal_boundary_decisions',
                'fatal_outward_command_decisions', 'fraction_vulnerable_steps_near_boundary',
                'fraction_vulnerable_steps_command_outward', 'fraction_vulnerable_steps_pinned')}
            fz = idle_audit.analyze_v2(rows, movement_mask=True)
            fz.pop('schema', None)
            ent['freeze'] = fz
            ent['m2_agreement'] = e12.agreement_summary(e12.steps_from_trace(rows))
            ent['mechanism_report'] = _mech(ent)
        if len(reps) == len(EVAL_SEEDS):
            ao[parent] = ent['mean_alive']
            bombs += ent['bombs_used']
            ent['change_vs_masked_parent'] = (ent['mean_alive'] - MASKED_PARENT[parent]) / MASKED_PARENT[parent]
        mo = _maskoff_block(d / 'maskoff')
        ent['maskoff_report_only'] = mo
        card, card_dec = e17._card(out, c, 'TEACHER', parent, log, bjs['labelled_upto'], bjs['records'])
        if card:
            card.update({'name': f'{c}_final_aux_buffer', 'task': TASK_ID, 'arm': 'AUX-ONLY',
                         'source_policy': f'AUX-ONLY student (E17 AUX-TEACHER recipe with the clipped surrogate and '
                                          f'entropy bonus at weight 0) warm-started from the E8 child of {parent}, '
                                          'stochastic training rollouts (critic warm-up rollouts = frozen parent '
                                          'policy), wall mask on'})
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
    v, ev = verdict(ao, at, bombs, complete)
    ev['aux_only_means'] = {str(p): v_ for p, v_ in ao.items()}
    ev['aux_teacher_means'] = {str(p): v_ for p, v_ in at.items()}
    ev['aux_only_change_vs_masked_parent'] = {str(p): (ao[p] - MASKED_PARENT[p]) / MASKED_PARENT[p] for p in ao}
    ev['aux_only_mean_change_vs_masked_parent'] = mean(ev['aux_only_change_vs_masked_parent'].values())
    res['verdict'], res['verdict_evidence'] = {'H29': v}, ev
    tot = {c: e['decisions']['total'] for c, e in res['candidates'].items() if 'decisions' in e}
    res['decisions'] = {'per_candidate': tot, 'total': sum(tot.values()), 'c0': c0.get('decisions'),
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
    s = sub.add_parser('detcheck'); lib(s); s.add_argument('--out-dir', required=True)
    s.add_argument('--work-dir', required=True); s.add_argument('--nothreads-shim', required=True)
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
    return {'detcheck': cmd_detcheck, 'run': cmd_run, 'train': cmd_train, 'eval-maskoff': cmd_eval_maskoff,
            'finalize': lambda x: finalize(x.evidence_dir), 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
