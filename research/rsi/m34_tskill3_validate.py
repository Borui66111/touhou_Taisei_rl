#!/usr/bin/env python3
"""M34 (brief 2026-11-30-c): native validation of the TSKILL3 observation schema v1.

Tooling + measurement, no training. `my_test/native_rl/obs_tskill3.py` defines the schema (opt-in; the
546-feature TSKILL2 path is untouched). This driver measures its time-to-impact (TTI) block against the
simulator and checks the exported item positions.

Design (fixed in the plan event):
  policy     E17 AUX-TEACHER-48700 (committed model.pt, sha256 below), deterministic masked argmax, skills NONE
             (torch_ppo.evaluate exactly as its evaluation).
  pipecheck  the rollout code (TSKILL3 computed alongside at every decision) on dev seed 42152 reproduces the
             committed E17 evaluation (alive frames + full action sequence). Reproduction only, no tuning.
  rollouts   training seeds 47800-47809, stage 1 Easy, each capped at MAX_FRAMES = 4,000 frames; per decision
             alive / invulnerable / deaths / digest; per frame the exported items (spawn_id, position, velocity).
  states     per seed pool (vulnerable decisions); 100 pre-hit (<= 120 decisions before a hit, hit anchor) +
             100 others, uniform over the pooled seeds (random.Random(SELECT_SEED)); plus 1,000 uniform
             vulnerable states whose 612-feature TSKILL3 vectors are committed for the expand_input test.
  truth      at every sampled state, for each of the 18 movement actions held constant for up to 60 frames
             (fork of a single-threaded replay, oracle_nothreads.c + TAISEI_LOG_ASYNC=0, digests checked at
             every decision), the first frame t in 1..60 at which the player is hit (alive_drop rule); the
             fork stops at the hit.
  predictors TSKILL3 TTI (true rotated ellipse, all enemy bullets + collision-active laser segments) and the
             E2-geometry reference (disc of radius 6 + max(collision_size) at the bullet centre), both with
             the same linear extrapolation and the same player paths.
  metrics    per predictor: agreement P(pred <= 60 == true <= 60) over (state, action) pairs, confusion
             counts, precision / recall of "impact within 60", MAE and mean signed error of t where both hit,
             exact-t share; split pre-hit / other. Items: share of consecutive-frame pairs (same spawn_id)
             with |pos[t+1] - pos[t] - vel[t]| <= 1e-3 px and <= 0.5 px (also with vel[t+1]); max error.
  fidelity   6 (state, action) holds re-run in a fresh normal (multi-threaded) process must equal the fork.
  expandcheck expand_input on the E17 AUX-TEACHER-48700 model: logits / skill logits / values on the 1,000
             committed 612-vectors vs the original model on their 546-prefixes; max |delta| must be 0.

Stop: <= 400,000 decisions (rollouts + replays + holds + fidelity + pipecheck), <= 60 min.
Modes: run / rollout / label / fresh / expandcheck / finalize / recompute.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
import oracle_lookahead as ol  # noqa: E402
import m33_stay_oracle_audit as m33  # noqa: E402

TASK_ID = 'M34'
PLAN_EVENT = 'T-20261128-131'
MODEL = ('research/rsi/evidence/e17_ppo_aux_oracle_20261130/aux_teacher_48700/model.pt',
         'ba66eba0a85f5240db4181a2f1f0f13355cf6739419b5b32a13ee28ec9694e40')
SEEDS = tuple(range(47800, 47810))
DEV_SEALED = set(range(42152, 42168)) | set(range(43000, 43100))
PIPECHECK_SEED = 42152
MAX_FRAMES = 4000
HORIZON = 60
N_PRE, N_OTHER, N_EXPAND = 100, 100, 1000
SELECT_SEED, FIDELITY_SEED, N_FIDELITY = 3434, 3435, 6
STOP_DECISIONS = 400_000
TASK = dict(stage_id=1, difficulty=1, practice=False, max_frames=MAX_FRAMES, frames_per_action=1)
FID_KEYS = m33.FID_KEYS


# ------------------------------------------------------------------ pure helpers (tested)
def select_states(rollouts, rng_seed=SELECT_SEED):
    rng = random.Random(rng_seed)
    pre, other, vul = [], [], []
    for seed in sorted(rollouts):
        steps = rollouts[seed]
        ph = ol.pre_hit_indices(steps, anchor='hit')
        for r in steps:
            if r['alive'] and not r['invulnerable']:
                vul.append((seed, r['i']))
                (pre if r['i'] in ph else other).append((seed, r['i']))
    p = sorted(rng.sample(pre, min(N_PRE, len(pre))))
    o = sorted(rng.sample(other, N_OTHER))
    e = sorted(rng.sample(vul, N_EXPAND))
    tti = [{'seed': s, 'i': i, 'stratum': 'pre_hit'} for s, i in p] + [{'seed': s, 'i': i, 'stratum': 'other'} for s, i in o]
    tti.sort(key=lambda d: (d['seed'], d['i']))
    return {'tti': tti, 'expand': [{'seed': s, 'i': i} for s, i in e],
            'pool': {'vulnerable': len(vul), 'pre_hit': len(pre), 'other': len(other)}}


def confusion(pairs):
    """pairs: list of (pred_t, true_t), 0 = none within the horizon."""
    tp = fp = fn = tn = 0
    errs = []
    for p, t in pairs:
        if p and t:
            tp += 1
            errs.append(p - t)
        elif p:
            fp += 1
        elif t:
            fn += 1
        else:
            tn += 1
    n = len(pairs)
    return {'pairs': n, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'agreement': ol.rate(tp + tn, n), 'precision': ol.rate(tp, tp + fp), 'recall': ol.rate(tp, tp + fn),
            'true_hit_share': ol.rate(tp + fn, n), 'pred_hit_share': ol.rate(tp + fp, n),
            'mae_t_both_hit': ol.rate(math.fsum(abs(e) for e in errs), len(errs)),
            'mean_signed_error_t': ol.rate(math.fsum(errs), len(errs)),
            'exact_t_share_both_hit': ol.rate(sum(e == 0 for e in errs), len(errs))}


ITEM_LIM = (0.0, 2.0)          # src/item.c move_item: lim = 0 + 2.0*I
ITEM_OFFSETS = (-1, 0, 1)


def item_law_delta(vx, vy, t0, t1):
    """Displacement of a non-attracted item between move times t0 -> t1 under src/item.c move_item:
    pos = pos0 + log(t/5 + 1) * 5 * (v + lim) + lim * t (pos0 cancels)."""
    f = 5.0 * (math.log(t1 / 5.0 + 1.0) - math.log(t0 / 5.0 + 1.0))
    return (f * (vx + ITEM_LIM[0]) + ITEM_LIM[0] * (t1 - t0), f * (vy + ITEM_LIM[1]) + ITEM_LIM[1] * (t1 - t0))


def item_pairs_stats(per_frame):
    """per_frame: list of {spawn_id: (x, y, vx, vy, age, attracted)} for consecutive frames of one episode.
    (1) The brief's check, |pos[t+1] - pos[t] - vel[t]|; (2) the exported position against the source motion
    law with the exported launch vector, on pairs where the item is not attracted in either frame and its age
    advanced by exactly 1 (no wall-bounce reset), for move-time offsets -1/0/+1 relative to age_frames."""
    st = {'pairs': 0, 'vel_as_displacement_within_0.5': 0, 'max_err_vel_as_displacement': 0.0,
          'law_pairs': 0, 'attracted_pairs': 0, 'age_reset_pairs': 0}
    for o in ITEM_OFFSETS:
        st[f'law_within_1e-3_offset_{o}'] = 0
        st[f'law_max_err_offset_{o}'] = 0.0
    for a, b in zip(per_frame[:-1], per_frame[1:]):
        for k, (x, y, vx, vy, age, att) in a.items():
            if k not in b:
                continue
            x2, y2, vx2, vy2, age2, att2 = b[k]
            st['pairs'] += 1
            e = math.hypot(x2 - x - vx, y2 - y - vy)
            st['vel_as_displacement_within_0.5'] += e <= 0.5
            st['max_err_vel_as_displacement'] = max(st['max_err_vel_as_displacement'], e)
            if att or att2:
                st['attracted_pairs'] += 1
                continue
            if age2 != age + 1 or (vx2, vy2) != (vx, vy):
                st['age_reset_pairs'] += 1
                continue
            st['law_pairs'] += 1
            for o in ITEM_OFFSETS:
                dx, dy = item_law_delta(vx, vy, age + o, age + 1 + o)
                err = math.hypot(x2 - x - dx, y2 - y - dy)
                st[f'law_within_1e-3_offset_{o}'] += err <= 1e-3
                st[f'law_max_err_offset_{o}'] = max(st[f'law_max_err_offset_{o}'], err)
    for kk in [k for k in st if k.startswith('max') or k.startswith('law_max')]:
        st[kk] = round(st[kk], 6)
    return st


def merge_item_stats(rows):
    out = {}
    for r in rows:
        for k, v in r.items():
            if k == 'prefix_checked_decisions':
                continue
            out[k] = max(out.get(k, 0.0), v) if 'max' in k else out.get(k, 0) + v
    out['vel_as_displacement_share'] = ol.rate(out['vel_as_displacement_within_0.5'], out['pairs'])
    for o in ITEM_OFFSETS:
        out[f'law_share_offset_{o}'] = ol.rate(out[f'law_within_1e-3_offset_{o}'], out['law_pairs'])
    return out


def select_fidelity(labels, rng_seed=FIDELITY_SEED):
    rng = random.Random(rng_seed)
    keys = sorted((r['seed'], r['i'], a) for r in labels for a in range(18))
    return [{'seed': s, 'i': i, 'action': a} for s, i, a in rng.sample(keys, N_FIDELITY)]


# ------------------------------------------------------------------ child modes
def _cfg(a):
    from native_rl.env import EnvConfig
    task = dict(TASK)
    if getattr(a, 'pipecheck', False):
        task['max_frames'] = 10_000   # the E17 evaluation's episode cap
    return EnvConfig(library_path=a.library, resource_path=a.resource_path, **task)


def cmd_rollout(a):
    import torch
    import numpy as np
    from native_rl import torch_ppo
    from native_rl.obs_tskill3 import tskill3_features, N_TOTAL, N_BASE
    if a.pipecheck:
        if a.seed != PIPECHECK_SEED:
            sys.exit('pipecheck runs on the committed evaluation seed only')
    elif a.seed not in SEEDS:
        sys.exit('not an M34 training seed')
    torch.set_num_threads(1)
    path = ROOT / MODEL[0]
    if ol.sha256(path) != MODEL[1]:
        sys.exit('model sha256 mismatch')
    steps, items, prefix_ok = [], [], [0]

    class SpyEnv(torch_ppo.TaiseiEnv):
        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            self._spy = obs
            self._items()
            return obs, info

        def _items(self):
            items.append({str(it.spawn_id): (it.position.x, it.position.y, it.velocity.x, it.velocity.y,
                                             int(it.age_frames), bool(it.attracted))
                          for it in self.prev[1]['items']})

        def step(self, action):
            obs = self._spy
            x = tskill3_features(obs, self.prev)
            if x.shape != (N_TOTAL,) or not np.array_equal(x[:N_BASE], torch_ppo.skill_features(obs)):
                raise RuntimeError('TSKILL3 prefix differs from TSKILL2 skill_features')
            prefix_ok[0] += 1
            out = super().step(action)
            o2, info = out[0], out[4]
            steps.append({'i': len(steps), 'move': int(action[0]), 'skill': int(action[1]),
                          'alive': bool(obs['skill_state'][0]), 'invulnerable': bool(obs['player'][7]),
                          'pre_deaths': int(obs['deaths']), 'post_deaths': int(o2['deaths']),
                          'digest_after': int(info['digest'])})
            self._items()
            self._spy = o2
            return out

    torch_ppo.TaiseiEnv = SpyEnv
    reports = torch_ppo.evaluate(_cfg(a), str(path), episodes=1, seed=a.seed, sampled=False, force_skill_none=True,
                                 movement_mask=True)
    ol.write_gz(a.out, steps)
    ol.write_gz(a.report_out, reports)
    st = item_pairs_stats(items)
    st['prefix_checked_decisions'] = prefix_ok[0]
    pathlib.Path(a.items_out).write_text(json.dumps(st, sort_keys=True))
    print(json.dumps({'seed': a.seed, 'decisions': len(steps), 'alive_frames': reports[0]['alive_frames'],
                      'item_pairs': st['pairs']}))


def hold(env, obs, action, deaths0):
    return m33.continuation_early(env, obs, int(action), deaths0, lambda o: 0, k_hold=HORIZON, horizon=HORIZON)


def cmd_label(a):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from native_rl.obs_tskill3 import (tskill3_features, bullet_arrays, player_paths, first_hit_frames,
                                       laser_segments)
    steps = ol.read_gz(a.rollout)
    sel = json.loads(pathlib.Path(a.selection).read_text())
    tti = {d['i']: d for d in sel['tti'] if d['seed'] == a.seed}
    exp = {d['i'] for d in sel['expand'] if d['seed'] == a.seed}
    env = ol.make_env(type('A', (), {'library': a.library, 'resource_path': a.resource_path})())
    env.cfg.max_frames = MAX_FRAMES
    obs, _ = env.reset(seed=a.seed)
    threads = ol.thread_count()
    rows, feats, frames = [], [], 0
    for r in steps:
        i = r['i']
        if i in exp:
            feats.append((i, tskill3_features(obs, env.prev)))
        if i in tti:
            st, arrays = env.prev
            px, py = st.player.position.x, st.player.position.y
            b = bullet_arrays(arrays['projectiles'])
            paths = player_paths(px, py)
            las = laser_segments(arrays)
            pred = first_hit_frames(paths, b, 'true', las).tolist()
            pred_e2 = first_hit_frames(paths, b, 'e2', las).tolist()
            d0 = int(obs['deaths'])
            truth = {}
            for act in range(18):
                o, _ = m33.fork_one(env, obs, lambda e, ob, act=act: hold(e, ob, act, d0))
                frames += o['frames']
                truth[str(act)] = o
            rows.append({'seed': a.seed, 'i': i, 'stratum': tti[i]['stratum'], 'player': [px, py],
                         'enemy_bullets': int(len(b['pos'])), 'laser_segments': len(las),
                         'pred_true': pred, 'pred_e2': pred_e2,
                         'true_t': [truth[str(k)]['death_frame'] or 0 for k in range(18)], 'truth': truth})
        obs, _, _, _, info = env.step((r['move'], r['skill']))
        if int(info['digest']) != r['digest_after']:
            raise RuntimeError(f'replay digest mismatch after decision {i}')
    ol.write_gz(a.out, rows)
    np.savez_compressed(a.feat_out, index=np.asarray([k for k, _ in feats], dtype=np.int64),
                        x=np.stack([v for _, v in feats]).astype(np.float32) if feats else np.zeros((0, 612), np.float32))
    pathlib.Path(a.meta_out).write_text(json.dumps({'seed': a.seed, 'replayed_decisions': len(steps),
                                                    'hold_frames': frames, 'tti_states': len(rows),
                                                    'expand_states': len(feats), 'threads_at_start': threads,
                                                    'digests_match_pass1': True}, sort_keys=True))
    print(json.dumps({'seed': a.seed, 'tti': len(rows), 'expand': len(feats), 'hold_frames': frames}))


def cmd_fresh(a):
    steps = ol.read_gz(a.rollout)
    env = ol.make_env(type('A', (), {'library': a.library, 'resource_path': a.resource_path})())
    env.cfg.max_frames = MAX_FRAMES
    obs = ol.replay_to(env, a.seed, steps, a.index)
    out = hold(env, obs, a.action, int(obs['deaths']))
    with open(a.out, 'x', encoding='utf-8') as f:
        f.write(json.dumps(out, sort_keys=True))
        f.flush()
        os.fsync(f.fileno())
    os._exit(0)


def expandcheck(model_path, x):
    """Returns max |delta| of (move logits, skill logits, value) between the model on x[:, :546] and
    expand_input(model, 66) on x (612)."""
    import copy
    import torch
    from native_rl import torch_ppo
    from native_rl.obs_tskill3 import expand_input, N_BASE, N_NEW
    torch.set_num_threads(1)
    model, _ = torch_ppo.load_policy(str(model_path), 'cpu')
    model.eval()
    big = expand_input(copy.deepcopy(model), N_NEW)
    big.eval()
    xt = torch.as_tensor(x, dtype=torch.float32)
    with torch.no_grad():
        a = model(xt[:, :N_BASE])
        b = big(xt)
    deltas = [float((u - v).abs().max().item()) for u, v in zip(a, b)]
    bitwise = all(torch.equal(u, v) for u, v in zip(a, b))
    trainable = int(sum(p.numel() for p in big.parameters() if p.requires_grad) -
                    sum(p.numel() for p in model.parameters() if p.requires_grad))
    return {'states': int(x.shape[0]), 'max_abs_delta': {'move_logits': deltas[0], 'skill_logits': deltas[1],
            'value': deltas[2]}, 'bitwise_equal': bitwise, 'new_trainable_parameters': trainable}


def cmd_expandcheck(a):
    import numpy as np
    d = np.load(a.features)
    res = expandcheck(ROOT / MODEL[0], d['x'])
    res['model_sha256'] = ol.sha256(ROOT / MODEL[0])
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps(res))


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    for d in ('rollouts', 'labels', 'fidelity', 'pipecheck'):
        (out / d).mkdir()
    meta = {'jobs': [], 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'provenance': {**m33.m19.provenance(a), 'nothreads_shim_sha256': ol.sha256(a.nothreads_shim),
                           'model': MODEL[0], 'model_sha256': ol.sha256(ROOT / MODEL[0])}}
    base = [sys.executable, __file__]
    try:
        jobs = [('pipecheck', base + ['rollout', '--seed', str(PIPECHECK_SEED), '--pipecheck',
                                      '--out', str(out / 'pipecheck/steps.jsonl.gz'),
                                      '--report-out', str(out / 'pipecheck/report.jsonl.gz'),
                                      '--items-out', str(out / 'pipecheck/items.json')] + _lib(a))]
        jobs += [(f'rollout_{s}', base + ['rollout', '--seed', str(s), '--out', str(out / f'rollouts/{s}.steps.jsonl.gz'),
                                          '--report-out', str(out / f'rollouts/{s}.report.jsonl.gz'),
                                          '--items-out', str(out / f'rollouts/{s}.items.json')] + _lib(a)) for s in SEEDS]
        ol.run_jobs(jobs, os.cpu_count() or 1, meta)
        ro = {s: ol.read_gz(out / f'rollouts/{s}.steps.jsonl.gz') for s in SEEDS}
        sel = select_states(ro)
        (out / 'selection.json').write_text(json.dumps(sel, indent=1, sort_keys=True))
        ol.run_jobs([(f'label_{s}', base + ['label', '--seed', str(s), '--rollout', str(out / f'rollouts/{s}.steps.jsonl.gz'),
                                            '--selection', str(out / 'selection.json'),
                                            '--out', str(out / f'labels/{s}.jsonl.gz'),
                                            '--feat-out', str(out / f'labels/{s}.features.npz'),
                                            '--meta-out', str(out / f'labels/{s}.meta.json')] + _lib(a)) for s in SEEDS],
                    os.cpu_count() or 1, meta, extra_env=ol.label_env(a))
        labels = [r for s in SEEDS for r in ol.read_gz(out / f'labels/{s}.jsonl.gz')]
        fsel = select_fidelity(labels)
        (out / 'fidelity_selection.json').write_text(json.dumps(fsel, indent=1, sort_keys=True))
        ol.run_jobs([(f'fresh_{f["seed"]}_{f["i"]}_{f["action"]}',
                      base + ['fresh', '--seed', str(f['seed']), '--index', str(f['i']), '--action', str(f['action']),
                              '--rollout', str(out / f'rollouts/{f["seed"]}.steps.jsonl.gz'),
                              '--out', str(out / f'fidelity/{f["seed"]}_{f["i"]}_{f["action"]}.json')] + _lib(a))
                     for f in fsel], os.cpu_count() or 1, meta)
        import numpy as np
        xs = [np.load(out / f'labels/{s}.features.npz')['x'] for s in SEEDS]
        np.savez_compressed(out / 'expand_states.npz', x=np.concatenate(xs).astype(np.float32))
        ol.run_jobs([('expandcheck', base + ['expandcheck', '--features', str(out / 'expand_states.npz'),
                                             '--out', str(out / 'expandcheck.json')])], 1, meta)
        for s in SEEDS:
            (out / f'labels/{s}.features.npz').unlink()
        meta['status'] = 'completed'
    except Exception as exc:  # noqa: BLE001
        meta['status'] = 'failed'
        meta['error'] = repr(exc)
        raise
    finally:
        meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        (out / 'jobs.json').write_text(json.dumps(meta, indent=1, sort_keys=True))
    finalize(out)


def finalize(out, write=True):
    out = pathlib.Path(out)
    meta = json.loads((out / 'jobs.json').read_text())
    ro = {s: ol.read_gz(out / f'rollouts/{s}.steps.jsonl.gz') for s in SEEDS}
    sel = json.loads((out / 'selection.json').read_text())
    sel_ok = json.loads(json.dumps(select_states(ro))) == sel
    labels = [r for s in SEEDS for r in ol.read_gz(out / f'labels/{s}.jsonl.gz')]
    lmeta = [json.loads((out / f'labels/{s}.meta.json').read_text()) for s in SEEDS]
    fsel = json.loads((out / 'fidelity_selection.json').read_text())
    fid_rows = []
    for f in fsel:
        fr = json.loads((out / f'fidelity/{f["seed"]}_{f["i"]}_{f["action"]}.json').read_text())
        lab = next(r for r in labels if (r['seed'], r['i']) == (f['seed'], f['i']))['truth'][str(f['action'])]
        fid_rows.append({**f, 'match': all(fr[k] == lab[k] for k in FID_KEYS)})
    fid_ok = fsel == select_fidelity(labels) and len(fid_rows) == N_FIDELITY and all(r['match'] for r in fid_rows)
    # pipeline check vs the committed E17 evaluation
    ref = ROOT / pathlib.Path(MODEL[0]).parent
    tr = ol.read_gz(ref / f'eval_{PIPECHECK_SEED}.trace.jsonl.gz')
    rr = ol.read_gz(ref / f'eval_{PIPECHECK_SEED}.report.jsonl.gz')[0]
    ps = ol.read_gz(out / 'pipecheck/steps.jsonl.gz')
    pr = ol.read_gz(out / 'pipecheck/report.jsonl.gz')[0]
    pitems = json.loads((out / 'pipecheck/items.json').read_text())
    pipe = {'alive_frames': pr['alive_frames'], 'committed_alive_frames': rr['alive_frames'],
            'decisions': len(ps), 'committed_decisions': len(tr),
            'moves_identical': [r['move'] for r in ps] == [int(x['movement_action']) for x in tr],
            'tskill3_prefix_checked_decisions': pitems['prefix_checked_decisions']}
    pipe['pass'] = pipe['alive_frames'] == pipe['committed_alive_frames'] and pipe['moves_identical'] and \
        pipe['tskill3_prefix_checked_decisions'] == len(ps)
    exp = json.loads((out / 'expandcheck.json').read_text())
    exp_ok = exp['bitwise_equal'] and all(v == 0.0 for v in exp['max_abs_delta'].values()) and exp['states'] == N_EXPAND
    complete = len(labels) == len(sel['tti']) and len(sel['tti']) >= 200
    single = all(m['threads_at_start'] == 1 for m in lmeta)
    valid = bool(sel_ok and fid_ok and pipe['pass'] and exp_ok and complete and single and meta.get('status') == 'completed')
    tti = {}
    for name in ('pred_true', 'pred_e2'):
        tti[name] = {'all': confusion([(r[name][k], r['true_t'][k]) for r in labels for k in range(18)])}
        for st in ('pre_hit', 'other'):
            tti[name][st] = confusion([(r[name][k], r['true_t'][k]) for r in labels if r['stratum'] == st for k in range(18)])
    items = [json.loads((out / f'rollouts/{s}.items.json').read_text()) for s in SEEDS]
    item_stats = merge_item_stats(items)
    decisions = {'pipecheck': len(ps), 'rollouts': sum(len(v) for v in ro.values()),
                 'replays': sum(m['replayed_decisions'] for m in lmeta), 'holds': sum(m['hold_frames'] for m in lmeta),
                 'fidelity': sum(f['i'] + json.loads((out / f'fidelity/{f["seed"]}_{f["i"]}_{f["action"]}.json').read_text())['frames']
                                 for f in fsel)}
    decisions['total'] = sum(decisions.values())
    result = {
        'task': TASK_ID, 'plan_event': PLAN_EVENT, 'schema': 'tskill3_v1', 'n_features': 612,
        'config': {'model': MODEL[0], 'model_sha256': MODEL[1], 'seeds': list(SEEDS), 'max_frames': MAX_FRAMES,
                   'horizon': HORIZON, 'strata': {'pre_hit': N_PRE, 'other': N_OTHER}, 'expand_states': N_EXPAND,
                   'select_seed': SELECT_SEED, 'fidelity_seed': FIDELITY_SEED, 'hit_rule': 'alive_drop',
                   'stop_decisions': STOP_DECISIONS},
        'validity': {'selection_reproduces': sel_ok, 'fidelity': {'pairs': len(fid_rows), 'pass': fid_ok, 'rows': fid_rows},
                     'pipecheck': pipe, 'expandcheck_pass': exp_ok, 'complete': complete, 'single_thread_forks': single,
                     'run_status': meta.get('status'), 'valid': valid},
        'tti': tti, 'expandcheck': exp, 'items': item_stats, 'pool': sel['pool'],
        'states': {'tti': len(labels), 'with_laser_segments': sum(r['laser_segments'] > 0 for r in labels),
                   'mean_enemy_bullets': ol.rate(sum(r['enemy_bullets'] for r in labels), len(labels))},
        'rollouts': {str(s): {'decisions': len(ro[s]), 'alive_frames': ol.read_gz(out / f'rollouts/{s}.report.jsonl.gz')[0]['alive_frames']}
                     for s in SEEDS},
        'decisions': decisions, 'within_stop': decisions['total'] <= STOP_DECISIONS,
        'sealed_final_seeds_used': 0, 'dev_eval_seeds_used': [PIPECHECK_SEED], 'dev_seed_use': 'pipeline reproduction only',
    }
    if write:
        (out / 'result.json').write_text(json.dumps(result, indent=1, sort_keys=True) + '\n')
        ol.write_manifest(out)
    return result


def cmd_recompute(a):
    out = pathlib.Path(a.out_dir)
    result = finalize(out, write=False)
    ok = json.loads(json.dumps(result)) == json.loads((out / 'result.json').read_text())
    bad = [l for l in (out / 'SHA256SUMS').read_text().splitlines()
           if ol.sha256(out / l.split('  ', 1)[1]) != l.split('  ', 1)[0]]
    print(json.dumps({'recompute_identical': ok, 'manifest_mismatches': bad, 'valid': result['validity']['valid']}))
    return 0 if ok and not bad else 1


def main(argv=None):
    p0 = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sp = p0.add_subparsers(dest='cmd', required=True)

    def lib(p):
        p.add_argument('--library', required=True)
        p.add_argument('--resource-path')
    p = sp.add_parser('run'); lib(p); p.add_argument('--out-dir', required=True); p.add_argument('--nothreads-shim', required=True)
    p = sp.add_parser('rollout'); lib(p); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--pipecheck', action='store_true'); p.add_argument('--out', required=True)
    p.add_argument('--report-out', required=True); p.add_argument('--items-out', required=True)
    p = sp.add_parser('label'); lib(p); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--rollout', required=True); p.add_argument('--selection', required=True)
    p.add_argument('--out', required=True); p.add_argument('--feat-out', required=True); p.add_argument('--meta-out', required=True)
    p = sp.add_parser('fresh'); lib(p); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--index', type=int, required=True); p.add_argument('--action', type=int, required=True)
    p.add_argument('--rollout', required=True); p.add_argument('--out', required=True)
    p = sp.add_parser('expandcheck'); p.add_argument('--features', required=True); p.add_argument('--out', required=True)
    p = sp.add_parser('finalize'); p.add_argument('--out-dir', required=True)
    p = sp.add_parser('recompute'); p.add_argument('--out-dir', required=True)
    a = p0.parse_args(argv)
    if getattr(a, 'seed', None) is not None and a.seed in DEV_SEALED and not (a.cmd == 'rollout' and a.pipecheck):
        sys.exit('dev/sealed seed')
    if a.cmd == 'finalize':
        finalize(a.out_dir)
        return 0
    return {'run': cmd_run, 'rollout': cmd_rollout, 'label': cmd_label, 'fresh': cmd_fresh,
            'expandcheck': cmd_expandcheck, 'recompute': cmd_recompute}[a.cmd](a) or 0


if __name__ == '__main__':
    sys.exit(main())
