#!/usr/bin/env python3
"""M44 / E22c: TSKILL3 v1 inputs (612) in the v3-m3 DAgger recipe (E22a), observation as the single factor
(claude/taisei-rsi-worker-brief-20261130-e.md task M44, carried over unchanged by briefs -f and -g;
strategy claude/taisei-rsi-strategy-ppo-v2.md).

Preregistration: ledger PREREGISTRATION. Native run NOT BEFORE 00:00 SGT 2026-12-01 (brief -g); before the
preregistration only `precheck` (<= 0.05M decisions) runs. The full 3 x 25k iteration-0 identity check
(e22a it0check) is the first step of `run`, after 00:00, and the run refuses to train unless it passes.

H44: the E22a recipe with TSKILL3 v1 inputs beats committed E22a.

Design: research/rsi/e22a_v3m3_dagger.py verbatim (E7 parents + their Adam state, 6 x 25k beta = 0, E8 training
seed blocks, e7_dagger.fit unchanged, v3-m3 labels, unmasked student; same evaluation (16 dev seeds, unmasked,
deterministic, skills NONE, E2 shadow scores in the trace, E8-child + v3-m3 shadow) and the same 100-state
best-of dataset-card sample). This module only re-routes e22a's children to itself and, inside every child,
installs lane A's TSKILL3 v1 observation switch (e23_tskill3_aux.install_tskill3, unchanged: T3Env caches the
66-feature obs_tskill3 block per returned observation, skill_features -> 546 + block, SkillActorCritic(612) ->
546 net + expand_input, load_policy wraps every 546-input skill checkpoint with zero-init columns).
Two DAgger-specific adapters, both identity-preserving:
  * e7_dagger.INPUT_DIM -> 612 (e22a.collect_v3m3 asserts the feature width against it);
  * MappedAdam: e22a loads the E7 parent's Adam state into an optimizer over the wrapped model. The wrapped model
    has one extra parameter (base.0.w_new, ordered first inside the wrapped layer); every parent parameter keeps
    its exact Adam state (exp_avg, exp_avg_sq, step) and hyper-parameters, and w_new starts with no state (torch's
    default for a new parameter). Verified before preregistration: with the 66 new features set to 0, one fit
    epoch on the wrapped model leaves every parent parameter bit-identical to the unwrapped fit and w_new = 0.
Zero-init columns leave every parent bit-identical, so the iteration-0 rollouts must equal E22a's (= E8's,
via E10's committed it0 step logs; e22a.it0_compare) on 3/3 parents.
Control: committed E22a (T-20261128-141), 16-seed unmasked means 6508.1875 / 7289.125 / 6482.5625.
Criteria (brief M44 verbatim; M42 = INDETERMINATE (T-20261128-145), so the unmasked evaluation is the only primary
and the mask-on 16-seed evaluation is report-only; paired by parent, rel_p = (cand_p - E22a_p) / E22a_p):
  H44 SUPPORTED  mean rel >= +0.05 AND >= 2 of 3 rel > 0 AND no rel < -0.10 AND Bombs = 0 AND fatal outward-wall
                 commands <= 1 per 16 unmasked episodes for every candidate.
      FALSIFIED  evaluation complete AND mean rel <= 0.
  otherwise INDETERMINATE; any incomplete candidate (rc != 0, budget stop, failed iteration-0 identity check
  before or inside the run) -> INDETERMINATE.
Report only: training accuracy per iteration vs E22a's (label predictability); stay share; beyond-teacher seeds vs
  E2 (T-66, 10k cap) and vs v3-m3 (M37 per-seed values, 20k cap); won / cleared counts; DATASET_CARD with the QA-12
  collapsed near-tie fields (17 distinct actions) next to the old field; mask-on 16-seed evaluation (m42's episode
  path, E17 eval child, v3-m3 observer) with fatal outward, mask intervention, gate v2 with both shadows;
  mechanism: final ||W_new||, first-layer pre-activation variance share of the new columns, gradient x input
  saliency by block / per TTI action on 1,000 pre-hit aggregate states (e23_tskill3_aux.mechanism).
Limits named before the run: QA-13 (TSKILL3 laser TTI radius = visual half-width; Stage 1 Easy has no lasers, M5);
  M48: Stage 1 NEGLIGIBLE (0 / 13,031 vulnerable decisions with an inconsistent bullet within 48 px).
Budget: hard stop 600,000 decisions per candidate (it0 check 25,000 + training 150,000 + unmasked evaluation +
  card sample + mask-on report; e22a's gating, mask-on episodes start only if spent + 10,015 <= 600,000),
  1,800,000 in total.

Modes: run (parent), train / eval-episode / eval-maskon (children), precheck / precheck-pure (identity checks before
the preregistration), finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import gzip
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

import e8_dagger_finetune as e8  # noqa: E402
import e13_oracle_relabel as e13  # noqa: E402
import e22a_v3m3_dagger as e22a  # noqa: E402

PREREGISTRATION = 'T-20261128-155'
TASK_ID = 'M44'
SCHEMA_OBS = 'tskill3_v1'
PARENTS = e22a.PARENTS
EVAL_SEEDS = e22a.EVAL_SEEDS
E22A_DIR = HERE / 'evidence' / 'e22a_v3m3_dagger_20261130'
E22A_MEANS = {48500: 6508.1875, 48600: 7289.125, 48700: 6482.5625}      # T-20261128-141 (committed result.json)
SUPPORT_MEAN, SUPPORT_MIN, FATAL_OUTWARD_LIMIT = 0.05, -0.10, 1
HARD_STOP_PER_CANDIDATE = e22a.HARD_STOP_PER_CANDIDATE                   # 600,000
HARD_STOP_TOTAL = e22a.HARD_STOP_TOTAL                                   # 1,800,000
MAX_EPISODE_DECISIONS = e22a.MAX_EPISODE_DECISIONS                       # 10,015
LAUNCH_NOT_BEFORE = _dt.datetime(2026, 12, 1, 0, 0, tzinfo=_dt.timezone(_dt.timedelta(hours=8)))
N_NEW = 66
PRECHECK_IT0_STEPS = 3000
SMOKE_PARENT, SMOKE_ITERATIONS, SMOKE_STEPS = 48700, 2, 1000
mean = e22a.mean


def cand(parent):
    return f'e22c_t3_of_{parent}'


def e22a_cand(parent):
    return f'e22a_v3m3_of_{parent}'


# ------------------------------------------------------------------ pure helpers (tested)
def verdict_h44(survival, guard, complete):
    """survival: {parent: 16-seed unmasked mean}; guard: {parent: {'bombs', 'fatal_outward'}}."""
    rel = {p: (survival[p] - E22A_MEANS[p]) / E22A_MEANS[p] for p in survival}
    guard_ok = {p: (g['bombs'] == 0 and g['fatal_outward'] is not None and g['fatal_outward'] <= FATAL_OUTWARD_LIMIT)
                for p, g in guard.items()}
    ev = {'evaluation_complete': complete, 'rel_change_vs_e22a': {str(p): v for p, v in rel.items()},
          'mean_alive': {str(p): v for p, v in survival.items()},
          'control_means_e22a': {str(p): E22A_MEANS[p] for p in PARENTS},
          'guardrails': {str(p): g for p, g in guard.items()}, 'guardrails_ok': {str(p): v for p, v in guard_ok.items()}}
    if not complete or len(rel) != len(PARENTS):
        return 'INDETERMINATE', ev
    m = mean(rel.values())
    ev.update({'mean_rel': m, 'parents_improved': sum(v > 0 for v in rel.values()), 'min_rel': min(rel.values())})
    if m <= 0:
        return 'FALSIFIED', ev
    if (m >= SUPPORT_MEAN and ev['parents_improved'] >= 2 and ev['min_rel'] >= SUPPORT_MIN
            and len(guard_ok) == len(PARENTS) and all(guard_ok.values())):
        return 'SUPPORTED', ev
    return 'INDETERMINATE', ev


def map_adam_state(sd, n_params, new_index):
    """Map an optimizer state dict saved for the unwrapped model (n_params - 1 parameters, one group) onto the
    wrapped model's parameter list, where position `new_index` is the new zero-init parameter (no state).
    Parent parameter j keeps its order: wrapped position = j if j < new_index else j + 1."""
    if len(sd['param_groups']) != 1:
        raise ValueError('expected one parameter group')
    old_ids = list(sd['param_groups'][0]['params'])
    if len(old_ids) != n_params - 1:
        raise ValueError(f'parent optimizer has {len(old_ids)} params, wrapped model {n_params}')
    pos = [j if j < new_index else j + 1 for j in range(len(old_ids))]
    group = dict(sd['param_groups'][0])
    group['params'] = list(range(n_params))
    state = {pos[j]: sd['state'][pid] for j, pid in enumerate(old_ids) if pid in sd['state']}
    return {'state': state, 'param_groups': [group]}, dict(zip(old_ids, pos))


def prefix_compare(mine, ref, n, keys=e22a.IT0_KEYS):
    """First n step rows identical on `keys`?"""
    if len(mine) < n or len(ref) < n:
        return {'compared': min(len(mine), len(ref)), 'identical': False}
    bad = next((i for i in range(n) if any(mine[i][k] != ref[i][k] for k in keys)), None)
    return {'compared': n, 'identical': bad is None, 'first_difference': bad, 'keys': list(keys)}


# ------------------------------------------------------------------ child setup (TSKILL3 switch + adapters)
class _Reg:
    w_new = []
    last_fit = None
    installed = False


def install_child():
    if _Reg.installed:
        return
    import torch
    import e23_tskill3_aux as e23
    e23.install_tskill3()
    import e7_dagger
    from native_rl import torch_ppo
    e7_dagger.INPUT_DIM = 612
    patched_load = torch_ppo.load_policy

    def load_policy(path, device='cpu'):
        model, obj = patched_load(path, device)
        first = model.base[0]
        if hasattr(first, 'w_new'):
            _Reg.w_new.append(first.w_new)
        return model, obj
    torch_ppo.load_policy = load_policy
    real_adam = torch.optim.Adam

    class MappedAdam(real_adam):
        def load_state_dict(self, sd):
            params = self.param_groups[0]['params']
            idx = [i for i, p in enumerate(params) if any(p is w for w in _Reg.w_new)]
            if len(self.param_groups) != 1 or len(idx) != 1:
                raise RuntimeError('MappedAdam: expected exactly one wrapped new-column parameter')
            mapped, pos = map_adam_state(sd, len(params), idx[0])
            for j, (pid, k) in enumerate(pos.items()):
                st = sd['state'].get(pid)
                if st is not None and tuple(st['exp_avg'].shape) != tuple(params[k].shape):
                    raise RuntimeError(f'MappedAdam: shape mismatch at parent param {pid}')
            self.mapped_new_index = idx[0]
            return super().load_state_dict(mapped)
    torch.optim.Adam = MappedAdam
    orig_fit = e7_dagger.fit

    def fit(model, opt, X, Y, *args):
        _Reg.last_fit = (X, Y)
        return orig_fit(model, opt, X, Y, *args)
    e7_dagger.fit = fit
    _Reg.installed = True


def cmd_train(a):
    install_child()
    if a.steps or a.iterations:
        if not a.precheck:
            sys.exit('--steps / --iterations are for precheck only')
        e22a.STEPS_PER_ITERATION = a.steps or e22a.STEPS_PER_ITERATION
        e22a.ITERATIONS = a.iterations or e22a.ITERATIONS
    rc = e22a.cmd_train(a)
    import e23_tskill3_aux as e23
    d = pathlib.Path(a.out_dir)
    info = {'observation': SCHEMA_OBS + ' (612 = TSKILL2 546 + 66, obs_tskill3, M34)',
            'warm_start': 'E7 parent wrapped by obs_tskill3.expand_input on load (zero-init new columns); parent '
                          'Adam state mapped onto the old parameters, w_new without state (MappedAdam)',
            'tskill3_feature_calls': e23._T3.calls, 'tskill3_cache_misses': e23._T3.misses,
            'steps_per_iteration': e22a.STEPS_PER_ITERATION, 'iterations': 1 if a.it0_only else e22a.ITERATIONS}
    (d / 't3_config.json').write_text(json.dumps(info, indent=1, sort_keys=True) + '\n')
    if a.it0_only or rc:
        return rc
    import numpy as np
    import torch
    from native_rl import torch_ppo
    X, _ = _Reg.last_fit
    model, _ = torch_ppo.load_policy(str(d / 'model.pt'), 'cpu')
    log = [r for lg in e22a.step_logs(d) for r in lg]
    if len(log) != len(X):
        sys.exit('aggregate / step log length mismatch')
    mech = e23.mechanism(model, X, list(range(len(X))), log, np, torch)
    (d / 'mechanism.json').write_text(json.dumps(mech, indent=1, sort_keys=True) + '\n')
    return 0


def cmd_eval_episode(a):
    install_child()
    return e22a.cmd_eval_episode(a)


def cmd_eval_maskon(a):
    """Report-only mask-on episode: m42's episode child (E17 eval path, mask on, v3-m3 observer) on this run's model."""
    install_child()
    import m42_e22a_mask_on as m42
    if e8.sha256(a.checkpoint) != a.checkpoint_sha256:
        sys.exit('checkpoint sha256 mismatch')
    m42.model_path = lambda name: pathlib.Path(name)
    m42.committed_sha = lambda name: a.checkpoint_sha256
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, model=a.checkpoint,
                            eval_seed=a.seed, out_prefix=a.out_prefix)
    return m42.cmd_episode(ns)


# ------------------------------------------------------------------ orchestration
def _reroute():
    e22a.cand = cand
    e22a.TASK_ID = TASK_ID
    e22a.PREREGISTRATION = PREREGISTRATION
    e22a.__file__ = str(pathlib.Path(__file__).resolve())      # e22a._child runs this module's children


def cmd_run(a):
    now = _dt.datetime.now(_dt.timezone.utc)
    if now < LAUNCH_NOT_BEFORE and not a.allow_before_launch_for_tests:
        sys.exit(f'launch not before {LAUNCH_NOT_BEFORE.isoformat()} (brief -g)')
    _reroute()
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not (out / 'it0check' / 'it0check.json').exists():
        e22a.cmd_it0check(a)
    chk = json.loads((out / 'it0check' / 'it0check.json').read_text())
    if not chk.get('passed'):
        print('iteration-0 identity check FAILED: single-factor check failed -> INDETERMINATE; no training')
        return finalize(out)
    real_final = e22a.finalize
    e22a.finalize = lambda o: 0
    try:
        if not (out / 'run_meta.json').exists():
            e22a.cmd_run(a)
    finally:
        e22a.finalize = real_final
    maskon_phase(a, out)
    return finalize(out)


def maskon_phase(a, out):
    run = json.loads((out / 'run_meta.json').read_text())
    mp = out / 'maskon_meta.json'
    meta = json.loads(mp.read_text()) if mp.exists() else {'jobs': [], 'charged_decisions': {}}
    lock = threading.Lock()
    me = [sys.executable, str(pathlib.Path(__file__).resolve())]

    def one(parent):
        name = cand(parent)
        ck = out / name / 'model.pt'
        if not ck.exists():
            return
        d = out / name / 'maskon'
        d.mkdir(exist_ok=True)
        sha = e8.sha256(ck)
        with lock:
            spent = run['charged_decisions'].get(name, 0) + meta['charged_decisions'].get(name, 0)
        done = {j['job'] for j in meta['jobs'] if j.get('rc') == 0}
        for seed in EVAL_SEEDS:
            job = f'maskon_{name}_{seed}'
            if job in done:
                continue
            if spent + MAX_EPISODE_DECISIONS > HARD_STOP_PER_CANDIDATE:
                with lock:
                    meta['jobs'].append({'job': job, 'skipped': 'hard_stop'})
                continue
            prefix = str(d / f'eval_{seed}')
            for suffix in ('trace', 'report', 'v3m3'):
                pathlib.Path(f'{prefix}.{suffix}.jsonl.gz').unlink(missing_ok=True)
            t0 = time.time()
            try:
                p = subprocess.run(me + ['eval-maskon', '--checkpoint', str(ck), '--checkpoint-sha256', sha,
                                         '--seed', str(seed), '--out-prefix', prefix] + e22a._lib(a),
                                   capture_output=True, text=True, env={**os.environ, 'OMP_NUM_THREADS': '1'},
                                   timeout=3600)
                rc, err = p.returncode, p.stderr[-5000:]
            except subprocess.TimeoutExpired as ex:
                rc, err = 'timeout', str(ex)[-2000:]
            frames = e8.read_jsonl(f'{prefix}.report.jsonl.gz')[0]['frames'] if rc == 0 else None
            used = frames if rc == 0 else MAX_EPISODE_DECISIONS
            spent += used
            if rc != 0:
                pathlib.Path(f'{prefix}.stderr.txt').write_text(err)
                for suffix in ('trace', 'report', 'v3m3'):
                    pathlib.Path(f'{prefix}.{suffix}.jsonl.gz').unlink(missing_ok=True)
            with lock:
                meta['jobs'].append({'job': job, 'rc': rc, 'frames': frames, 'wall_s': round(time.time() - t0, 1)})
                meta['charged_decisions'][name] = meta['charged_decisions'].get(name, 0) + used
                mp.write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        list(ex.map(one, PARENTS))
    meta['jobs'].sort(key=lambda j: j['job'])
    mp.write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')


# ------------------------------------------------------------------ aggregation
def _e22a_committed():
    r = json.loads((E22A_DIR / 'result.json').read_text())['candidates']
    out = {}
    for p in PARENTS:
        c = r[e22a_cand(p)]
        if c['mean_alive'] != E22A_MEANS[p]:
            raise ValueError('committed E22a mean differs from the preregistered control')
        out[p] = {'mean': c['mean_alive'], 'per_seed': {s['seed']: s['alive'] for s in c['per_seed']},
                  'train_accuracy': [t['train_accuracy'] for t in c['train_log']],
                  'stay_share': c['own_state_label_agreement']['stay_share']}
    return out


def _augment_card(cdir, card_path):
    import numpy as np
    import e22b_v3m3_aux as e22b
    card = json.loads(card_path.read_text())
    agg = np.load(cdir / 'aggregate_labels.npz')
    gaps = [e22b.collapsed_gap([float(x) for x in s]) for s in agg['v3m3_scores']]
    n = len(gaps)
    card.update({
        'task': TASK_ID, 'preregistration': PREREGISTRATION,
        'source_policy': card['source_policy'].replace('E22a student', 'E22c student (TSKILL3 v1, 612 inputs)'),
        'observation_of_the_student': SCHEMA_OBS + ' (labels do not depend on it)',
        'v3m3_near_tie_gap_lt_1_collapsed_17': sum(g < 1.0 for g in gaps) / n,
        'v3m3_near_tie_gap_lt_0.01_collapsed_17': sum(g < 0.01 for g in gaps) / n,
        'near_tie_note': 'QA-12: collapsed fields drop the duplicate stay (action 9); the old field '
                         'near_tie_share_top2_margin_lt_1 is kept unchanged'})
    card_path.write_text(json.dumps(card, indent=1, sort_keys=True) + '\n')


def aggregate(out_dir):
    _reroute()
    import m42_e22a_mask_on as m42
    out_dir = pathlib.Path(out_dir)
    chk_path = out_dir / 'it0check' / 'it0check.json'
    chk = json.loads(chk_path.read_text()) if chk_path.exists() else None
    if chk is None or not chk.get('passed') or not (out_dir / 'run_meta.json').exists():
        res = {'schema': 'e22c_tskill3_dagger_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
               'it0check': chk, 'verdict': 'INDETERMINATE',
               'verdict_evidence': {'evaluation_complete': False,
                                    'reason': 'iteration-0 identity check failed or the run did not start'}}
        return res
    base = e22a.aggregate(out_dir)
    ctrl = _e22a_committed()
    e2ref, m3ref = m42.teacher_refs()
    e22b = m42.e22b_masked()
    mm_path = out_dir / 'maskon_meta.json'
    mm = json.loads(mm_path.read_text()) if mm_path.exists() else {'jobs': [], 'charged_decisions': {}}
    survival, guard, complete, total = {}, {}, True, 0
    for parent in PARENTS:
        name = cand(parent)
        c = base['candidates'][name]
        cdir = out_dir / name
        if (cdir / 'DATASET_CARD.json').exists():
            _augment_card(cdir, cdir / 'DATASET_CARD.json')
        it0 = c['iteration0_rollout_identical_to_e8']
        if not (it0 and it0.get('all_identical')):
            complete = False
        alive = [s['alive'] for s in c['per_seed'] if 'alive' in s]
        if len(alive) != len(EVAL_SEEDS) or c['mean_alive'] is None:
            complete = False
        else:
            survival[parent] = c['mean_alive']
        guard[parent] = {'bombs': c['bombs_used'], 'fatal_outward': c['fatal_outward_command_decisions']}
        won = 0
        for s in EVAL_SEEDS:
            rp = cdir / f'{s}.report.jsonl.gz'
            if rp.exists():
                rep = e8.read_jsonl(rp)[0]
                won += int(bool(rep.get('won', rep.get('cleared'))))
        per_seed = {s['seed']: s['alive'] for s in c['per_seed'] if 'alive' in s}
        mo = None
        if (cdir / 'maskon').exists() and c['mean_alive'] is not None:
            unm = {'mean': c['mean_alive'], 'per_seed': per_seed, 'fatal_outward': c['fatal_outward_command_decisions']}
            mo = m42._block(cdir / 'maskon', parent, unm, e22b[parent], e2ref, m3ref)
        mech_p = cdir / 'mechanism.json'
        t3_p = cdir / 't3_config.json'
        dec_maskon = mm['charged_decisions'].get(name, 0)
        c['decisions']['maskon_report_only'] = dec_maskon
        c['decisions']['total'] += dec_maskon
        total += c['decisions']['total']
        c.update({
            'control_e22a_mean': ctrl[parent]['mean'],
            'rel_change_vs_e22a': ((c['mean_alive'] - ctrl[parent]['mean']) / ctrl[parent]['mean']
                                   if c['mean_alive'] is not None else None),
            'seeds_above_e22a': sum(per_seed.get(s, -1) > v for s, v in ctrl[parent]['per_seed'].items()),
            'seeds_below_e22a': sum(s in per_seed and per_seed[s] < v for s, v in ctrl[parent]['per_seed'].items()),
            'e22a_train_accuracy_per_iteration': ctrl[parent]['train_accuracy'],
            'train_accuracy_per_iteration': [r.get('train_accuracy') for r in c['train_log']],
            'e22a_own_state_stay_share': ctrl[parent]['stay_share'],
            'beyond_v3m3_teacher_seeds_m37_20k_cap': sum(per_seed.get(s, -1) > m3ref[s] for s in EVAL_SEEDS),
            'won': won,
            'maskon_report_only': mo,
            'mechanism_report_only': json.loads(mech_p.read_text()) if mech_p.exists() else None,
            't3_config': json.loads(t3_p.read_text()) if t3_p.exists() else None})
        for k in ('relative_change_vs_e8_child',):
            c[f'report_only_{k}'] = c.pop(k)
    v, ev = verdict_h44(survival, guard, complete)
    base.update({'schema': 'e22c_tskill3_dagger_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
                 'observation': SCHEMA_OBS, 'decisions_total': total, 'hard_stop_total': HARD_STOP_TOTAL,
                 'maskon_meta': mm, 'verdict': v, 'verdict_evidence': ev,
                 'report_only_e22a_style_verdict_vs_e8_children': {'verdict': base['verdict'],
                                                                   'evidence': base['verdict_evidence']}})
    return base


def compact(out_dir):
    """e22a.compact with this run's directory names (eval step logs -> e8.derived floats; aggregate drops the E2
    score vectors); original sha256 kept in compaction.json."""
    import numpy as np
    out_dir = pathlib.Path(out_dir)
    log_path = out_dir / 'compaction.json'
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    for path in sorted(out_dir.glob('e22c_t3_of_*/*.steps.jsonl.gz')):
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
        log[str(path.relative_to(out_dir))] = {'original_sha256': original}
    for path in sorted(out_dir.glob('e22c_t3_of_*/aggregate_labels.npz')):
        agg = dict(np.load(path))
        if 'e2_scores' not in agg:
            continue
        original = e8.sha256(path)
        agg.pop('e2_scores')
        tmp = path.with_name('aggregate_labels.tmp.npz')
        np.savez_compressed(tmp, **agg)
        tmp.replace(path)
        log[str(path.relative_to(out_dir))] = {'original_sha256': original, 'dropped': ['e2_scores']}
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


# ------------------------------------------------------------------ identity checks before the preregistration
def cmd_precheck_pure(a):
    """No simulator. Per parent: (1) wrapped (load_policy on the 546 E7 checkpoint) outputs == unwrapped outputs;
    (2) MappedAdam: one fit epoch (e7_dagger.fit, same generator) on the wrapped model with the 66 new features = 0
    leaves every parent parameter bit-identical to the unwrapped fit and w_new = 0; with non-zero new features
    w_new moves; (3) torch_ppo.checkpoint / load_policy round trip of the wrapped model (612)."""
    install_child()
    import copy
    import numpy as np
    import torch
    import e7_dagger
    import e23_tskill3_aux as e23
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    out = pathlib.Path(a.out_dir)
    res = {}
    real_adam = torch.optim.Adam.__mro__[1]
    orig_load = e23._T3.originals[2]
    for p in PARENTS:
        src = ROOT / e8.CKPT_DIR / f'e7_dagger_seed{p}.pt'
        if e8.sha256(src) != e8.PARENTS[p]:
            sys.exit('parent sha256 mismatch')
        blob = torch.load(src, map_location='cpu', weights_only=False)
        g = torch.Generator().manual_seed(p)
        Xb = torch.randn(2048, 546, generator=g).numpy().astype(np.float32)
        Y = torch.randint(0, 18, (2048,), generator=g).numpy().astype(np.int64)
        Xz = np.concatenate([Xb, np.zeros((2048, N_NEW), np.float32)], axis=1)
        Xr = np.concatenate([Xb, torch.rand(2048, N_NEW, generator=g).numpy().astype(np.float32)], axis=1)
        plain, _ = orig_load(str(src), 'cpu')
        wrapped, _ = torch_ppo.load_policy(str(src), 'cpu')
        with torch.no_grad():
            outs_equal = all(torch.equal(u, v) for u, v in zip(plain(torch.as_tensor(Xb)), wrapped(torch.as_tensor(Xz))))
        op = real_adam(plain.parameters(), lr=e22a.LR)
        op.load_state_dict(copy.deepcopy(blob['optimizer']))  # no shared state tensors
        ow = torch.optim.Adam(wrapped.parameters(), lr=e22a.LR)
        ow.load_state_dict(copy.deepcopy(blob['optimizer']))
        names_w = [n for n, _ in wrapped.named_parameters()]
        torch.manual_seed(p)
        e7_dagger.fit(plain, op, Xb, Y, 1, 512, torch.Generator().manual_seed(p))
        torch.manual_seed(p)
        e7_dagger.fit(wrapped, ow, Xz, Y, 1, 512, torch.Generator().manual_seed(p))
        sp, sw = plain.state_dict(), wrapped.state_dict()
        same_params = all(torch.equal(sp[k], sw[k.replace('base.0.', 'base.0.old.', 1) if k.startswith('base.0.') else k])
                          for k in sp)
        w_zero = float(wrapped.base[0].w_new.abs().max()) == 0.0
        wrapped2, _ = torch_ppo.load_policy(str(src), 'cpu')
        ow2 = torch.optim.Adam(wrapped2.parameters(), lr=e22a.LR)
        ow2.load_state_dict(copy.deepcopy(blob['optimizer']))
        e7_dagger.fit(wrapped2, ow2, Xr, Y, 1, 512, torch.Generator().manual_seed(p))
        w_moves = float(wrapped2.base[0].w_new.abs().max()) > 0.0
        ck = out / f'pure_roundtrip_{p}.pt'
        from native_rl.env import EnvConfig
        torch_ppo.checkpoint(wrapped2, ow2, ck, EnvConfig(library_path=a.library, resource_path=a.resource_path), 0, 0)
        back, meta = torch_ppo.load_policy(str(ck), 'cpu')
        s1, s2 = wrapped2.state_dict(), back.state_dict()
        rt = s1.keys() == s2.keys() and all(torch.equal(s1[k], s2[k]) for k in s1)
        with torch.no_grad():
            rt_out = all(torch.equal(u, v) for u, v in zip(wrapped2(torch.as_tensor(Xr)), back(torch.as_tensor(Xr))))
        ck.unlink()
        res[str(p)] = {'outputs_equal_546_vs_wrapped': bool(outs_equal), 'wrapped_param_order_first3': names_w[:3],
                       'mapped_new_index': ow.mapped_new_index,
                       'fit_zero_new_features_parent_params_bit_identical': bool(same_params),
                       'fit_zero_new_features_w_new_stays_zero': w_zero,
                       'fit_nonzero_new_features_w_new_moves': w_moves,
                       'checkpoint_input_dim': int(meta['input_dim']), 'checkpoint_round_trip_identical': bool(rt and rt_out),
                       'pass': bool(outs_equal and same_params and w_zero and w_moves and rt and rt_out
                                    and int(meta['input_dim']) == 612)}
    (out / 'pure.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps(res, indent=1))
    return 0 if all(r['pass'] for r in res.values()) else 1


def cmd_precheck(a):
    """Before the preregistration (<= 0.05M decisions): pure checks; iteration-0 prefix (3,000 decisions per parent)
    == E10's committed it0 rows; smoke (48700, 2 x 1,000: fit with MappedAdam, checkpoint, mechanism; not
    committed beyond its summary); evaluation identity: committed E22a model.pt (546, wrapped on load) on dev 42152
    through this module's eval child == committed E22a trace / report / steps on 3/3 parents."""
    _reroute()
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    me = [sys.executable, str(pathlib.Path(__file__).resolve())]
    lib = e22a._lib(a)
    env = {**os.environ, 'OMP_NUM_THREADS': '1'}

    def run(args, log):
        t0 = time.time()
        p = subprocess.run(me + args + lib, capture_output=True, text=True, env=env, timeout=3600)
        (out / log).write_text(p.stdout[-20000:] + p.stderr[-5000:])
        return p.returncode, round(time.time() - t0, 1)
    res = {'task': TASK_ID, 'decisions': {}}
    rc, w = run(['precheck-pure', '--out-dir', str(out)], 'pure.log')
    res['pure'] = {'rc': rc, 'wall_s': w, 'result': json.loads((out / 'pure.json').read_text()) if rc in (0, 1) else None}
    jobs = []
    for p in PARENTS:
        jobs.append((f'it0prefix_{p}', ['train', '--parent', str(p), '--out-dir', str(out / f'it0prefix_{p}'),
                                        '--it0-only', '--precheck', '--steps', str(PRECHECK_IT0_STEPS)]))
        pre = out / f'eval_e22a_{p}_42152'
        jobs.append((f'eval_{p}', ['eval-episode', '--parent', str(p),
                                   '--checkpoint', str(E22A_DIR / e22a_cand(p) / 'model.pt'), '--seed', '42152',
                                   '--trace-out', f'{pre}.trace.jsonl.gz', '--report-out', f'{pre}.report.jsonl.gz',
                                   '--steps-out', f'{pre}.steps.jsonl.gz']))
    jobs.append(('smoke', ['train', '--parent', str(SMOKE_PARENT), '--out-dir', str(out / 'smoke'), '--precheck',
                           '--steps', str(SMOKE_STEPS), '--iterations', str(SMOKE_ITERATIONS)]))
    rcs = {}
    with ThreadPoolExecutor(max_workers=a.nproc) as ex:
        for name, (rc, w) in zip([j[0] for j in jobs], ex.map(lambda j: run(j[1], j[0] + '.log'), jobs)):
            rcs[name] = {'rc': rc, 'wall_s': w}
    res['jobs'] = rcs
    dec = 0
    for p in PARENTS:
        mine = e13.read_gz(out / f'it0prefix_{p}' / 'steps' / 'it0.steps.jsonl.gz') if rcs[f'it0prefix_{p}']['rc'] == 0 else []
        res.setdefault('it0_prefix', {})[str(p)] = prefix_compare(mine, e22a.e10_it0(p), PRECHECK_IT0_STEPS)
        dec += len(mine)
        pre = out / f'eval_e22a_{p}_42152'
        ok = rcs[f'eval_{p}']['rc'] == 0
        cdir = E22A_DIR / e22a_cand(p)
        if ok:
            t_new, t_old = e8.read_jsonl(f'{pre}.trace.jsonl.gz'), e8.read_jsonl(cdir / '42152.trace.jsonl.gz')
            r_new, r_old = e8.read_jsonl(f'{pre}.report.jsonl.gz'), e8.read_jsonl(cdir / '42152.report.jsonl.gz')
            s_new = [{**{k: v for k, v in r.items() if k != 'scores'}, **e8.derived(r)}
                     for r in e8.read_jsonl(f'{pre}.steps.jsonl.gz')]
            s_old = e8.read_jsonl(cdir / '42152.steps.jsonl.gz')
            res.setdefault('eval_identity', {})[str(p)] = {
                'frames': r_new[0]['frames'], 'alive': r_new[0]['alive_frames'],
                'trace_identical': t_new == t_old, 'report_identical': r_new == r_old,
                'steps_identical_after_e22a_compaction': s_new == s_old}
            dec += r_new[0]['frames']
        else:
            res.setdefault('eval_identity', {})[str(p)] = {'rc': rcs[f'eval_{p}']['rc']}
    smoke = out / 'smoke'
    if rcs['smoke']['rc'] == 0:
        mech = json.loads((smoke / 'mechanism.json').read_text())
        tl = e8.read_jsonl(smoke / 'train.jsonl')
        res['smoke'] = {'iterations': len(tl), 'train_accuracy': [r['train_accuracy'] for r in tl],
                        'w_new_fro_norm': mech['w_new_fro_norm'],
                        'preact_variance_share_uniform': mech['preact_variance_share_uniform'],
                        't3_config': json.loads((smoke / 't3_config.json').read_text()),
                        'checkpoint_input_dim': None, 'note': 'engineering smoke on E8 training seeds; not evidence'}
        import torch
        res['smoke']['checkpoint_input_dim'] = int(torch.load(smoke / 'model.pt', weights_only=False)['input_dim'])
        dec += SMOKE_ITERATIONS * SMOKE_STEPS
    res['decisions'] = {'total': dec, 'cap_brief_g_prep': 50_000}
    res['all_pass'] = bool(
        res['pure']['rc'] == 0 and all(v['identical'] for v in res['it0_prefix'].values())
        and all(v.get('trace_identical') and v.get('report_identical') and v.get('steps_identical_after_e22a_compaction')
                for v in res['eval_identity'].values()) and rcs['smoke']['rc'] == 0)
    (out / 'precheck.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: res[k] for k in ('all_pass', 'decisions', 'it0_prefix', 'eval_identity')}, indent=1))
    return 0 if res['all_pass'] else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)

    def lib(s):
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
    s = sub.add_parser('run'); lib(s); s.add_argument('--out-dir', required=True)
    s.add_argument('--nothreads-shim', required=True); s.add_argument('--nproc', type=int, default=2)
    s.add_argument('--allow-before-launch-for-tests', action='store_true', help=argparse.SUPPRESS)
    s = sub.add_parser('train'); lib(s); s.add_argument('--parent', type=int, choices=PARENTS, required=True)
    s.add_argument('--out-dir', required=True); s.add_argument('--it0-only', action='store_true')
    s.add_argument('--precheck', action='store_true'); s.add_argument('--steps', type=int, default=0)
    s.add_argument('--iterations', type=int, default=0)
    s = sub.add_parser('eval-episode'); lib(s); s.add_argument('--parent', type=int, choices=PARENTS, required=True)
    for k in ('--checkpoint', '--trace-out', '--report-out', '--steps-out'):
        s.add_argument(k, required=True)
    s.add_argument('--seed', type=int, required=True)
    s = sub.add_parser('eval-maskon'); lib(s)
    for k in ('--checkpoint', '--checkpoint-sha256', '--out-prefix'):
        s.add_argument(k, required=True)
    s.add_argument('--seed', type=int, required=True)
    s = sub.add_parser('precheck'); lib(s); s.add_argument('--out-dir', required=True)
    s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('precheck-pure'); lib(s); s.add_argument('--out-dir', required=True)
    for name in ('recompute', 'finalize'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = p.parse_args(argv)
    return {'run': cmd_run, 'train': cmd_train, 'eval-episode': cmd_eval_episode, 'eval-maskon': cmd_eval_maskon,
            'precheck': cmd_precheck, 'precheck-pure': cmd_precheck_pure,
            'finalize': lambda x: finalize(x.evidence_dir), 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
