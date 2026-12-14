#!/usr/bin/env python3
"""M41 / E23: TSKILL3 v1 inputs (612) in the v3-m3 anchored PPO recipe (E22b), observation as the single factor
(claude/taisei-rsi-worker-brief-20261130-e.md task M41, carried over unchanged by briefs -f and -g;
strategy claude/taisei-rsi-strategy-ppo-v2.md).

Preregistration: ledger PREREGISTRATION. Native runs NOT BEFORE 00:00 SGT 2026-12-01 (brief -g); only the
identity checks below (`precheck`, <= 0.05M decisions) run before the preregistration.

H41: the E22b recipe with TSKILL3 v1 inputs (612) beats committed E22b (546 inputs).

Design: research/rsi/e22b_v3m3_aux.py verbatim (masked E8 parents from E12, PPO v2.1 preset, constant aux CE
lambda = 1 with v3-m3 labels, same boundaries, buffer, seeds, warm-up rules, evaluation, mask-off report, cards,
gate v3) -- this module only installs the observation switch inside every child process and re-routes the
children to itself:
  * torch_ppo.TaiseiEnv / native_rl.env.TaiseiEnv -> T3Env: after every reset / step it computes the 66-feature
    TSKILL3 v1 block (my_test/native_rl/obs_tskill3.tskill3_block, schema tskill3_v1, M34) from the raw snapshot
    env.prev that belongs to the returned observation and caches it under that observation object;
  * torch_ppo.skill_features -> the unchanged 546 TSKILL2 features + the cached block (612); fails closed for an
    observation without a cached block;
  * torch_ppo.SkillActorCritic -> T3SAC: input_dim 612 builds the 546 network and wraps its first Linear with
    obs_tskill3.expand_input (zero-initialised new columns), so 612-input checkpoints (state-dict keys
    base.0.old.* / base.0.w_new) load with the unchanged torch_ppo.load_policy;
  * torch_ppo.load_policy -> loads as before and wraps every 546-input skill checkpoint (the E8 parents, the E13
    student continuation of the gate-v3 oracle) with expand_input, so it takes the 612 vector with identical outputs.
Zero-init columns leave every parent bit-identical, so the critic-only warm-up (actor and trunk frozen) must
reproduce E22b's committed warm-up exactly (single-factor check, fail = INDETERMINATE).
Control: committed E22b (T-20261128-143), 16-seed means 6492.5 / 6456.4375 / 6405.8125 (mean 6451.58).
Criteria (brief M41 verbatim, paired by parent, rel_p = (cand_p - E22b_p) / E22b_p):
  H41 SUPPORTED  mean rel >= +0.05 AND >= 2 of 3 rel > 0 AND no rel < -0.10 AND Bombs = 0 AND mask-off outward-command
                 rate <= 0.05 (every candidate).
      FALSIFIED  evaluation complete AND mean rel <= 0.
  otherwise INDETERMINATE; any incomplete candidate (rc != 0, budget, failed single-factor check) -> INDETERMINATE.
Mechanism (report only): final ||W_new||; share of the first-layer pre-activation variance from the new columns
  (1,000 uniform + 1,000 pre-hit buffer states); gradient x input saliency of the 18 TTI features (and the other
  blocks) on 1,000 pre-hit buffer states; pre-hit stay share (eval traces, <= 120 decisions before a hit) vs E22b;
  gate v3 U3 (E22b's definition, 20 stays/cell on 47600-47603); DATASET_CARD with the QA-12 collapsed near-tie field
  next to the old one; cleared / won counts.
Limits named before the run: QA-13 (TSKILL3 laser TTI radius = visual half-width; Stage 1 Easy has no lasers, M5);
  M48: Stage 1 NEGLIGIBLE (0 / 13,031 vulnerable decisions with an inconsistent bullet within 48 px).
Budget: hard stop 800,000 decisions per candidate (E22b's accounting), 2,400,000 in total.

Modes: run, train / eval-episode / eval-maskoff / v3-rollout / v3-label (children), precheck (identity checks before
the preregistration), finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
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
import e22b_v3m3_aux as e22b  # noqa: E402

PREREGISTRATION = 'T-20261128-154'
TASK_ID = 'M41'
SCHEMA_OBS = 'tskill3_v1'
PARENTS = e17.PARENTS
EVAL_SEEDS = e17.EVAL_SEEDS
E22B_DIR = HERE / 'evidence' / 'e22b_v3m3_aux_20261130'
E22B_MEANS = {48500: 6492.5, 48600: 6456.4375, 48700: 6405.8125}      # T-20261128-143 (committed result.json)
E12_DIR = HERE / 'evidence' / 'e12_ppo_warmstart_20261129'
SUPPORT_MEAN, SUPPORT_MIN, MASKOFF_OUTWARD_MAX = 0.05, -0.10, 0.05
BUDGET = e22b.BUDGET
TOTAL_BUDGET = e22b.TOTAL_BUDGET
PRE_HIT_WINDOW = 120
MECH_N = 1000
MECH_SEED = 4141
FIRST_ROLLOUT = e17.ROLLOUT
read_gz, read_jsonl, mean = e17.read_gz, e17.read_jsonl, e19.mean
STAY = (0, 9)
BLOCKS = {'base546': (0, 546), 'walls': (546, 550), 'velocity': (550, 552), 'tti': (552, 570),
          'items': (570, 610), 'density': (610, 612)}


def cand(parent):
    return f'e23_t3_{parent}'


def e22b_cand(parent):
    return f'v3m3_aux_{parent}'


# ------------------------------------------------------------------ pure helpers (tested)
def verdict(survival, maskoff_outward, bombs, complete):
    rel = {p: (survival[p] - E22B_MEANS[p]) / E22B_MEANS[p] for p in survival}
    ev = {'evaluation_complete': complete, 'bombs': bombs, 'rel_change_vs_e22b': {str(p): v for p, v in rel.items()},
          'mean_alive': {str(p): v for p, v in survival.items()},
          'maskoff_outward_command_rate': {str(p): v for p, v in maskoff_outward.items()},
          'control_means_e22b': {str(p): E22B_MEANS[p] for p in PARENTS}}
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


def pre_hit_flags(rows, window=PRE_HIT_WINDOW, alive_key='alive', post_key='post_alive', ep_key='ep'):
    """rows in episode order; True for rows within `window` decisions up to (and including) a hit transition
    (alive -> not alive) of the same episode."""
    flags = [False] * len(rows)
    for i, r in enumerate(rows):
        if r[alive_key] and not r[post_key]:
            j = i
            while j >= 0 and i - j <= window and rows[j][ep_key] == r[ep_key]:
                flags[j] = True
                j -= 1
    return flags


def trace_pre_hit_stay(trace, window=PRE_HIT_WINDOW):
    """Eval trace rows (one episode): share of stay commands among alive, vulnerable decisions within `window`
    decisions before a hit, and the same share elsewhere."""
    rows = [{'ep': 0, 'alive': bool(r['pre']['alive']), 'post_alive': bool(r['post']['alive']),
             'vul': bool(r['pre']['alive']) and not bool(r['pre'].get('invulnerable')),
             'stay': int(r['movement_action']) in STAY} for r in trace]
    fl = pre_hit_flags(rows, window)
    pre = [r['stay'] for r, f in zip(rows, fl) if f and r['vul']]
    oth = [r['stay'] for r, f in zip(rows, fl) if not f and r['vul']]
    return {'pre_hit_vulnerable': len(pre), 'pre_hit_stays': sum(pre), 'other_vulnerable': len(oth),
            'other_stays': sum(oth)}


def merge_counts(cs):
    out = {}
    for c in cs:
        for k, v in c.items():
            out[k] = out.get(k, 0) + v
    out['pre_hit_stay_share'] = out['pre_hit_stays'] / out['pre_hit_vulnerable'] if out.get('pre_hit_vulnerable') else None
    out['other_stay_share'] = out['other_stays'] / out['other_vulnerable'] if out.get('other_vulnerable') else None
    return out


def compare_steps(new, old, n, keys=('ep', 'k', 'move', 'skill', 'alive', 'invulnerable', 'pre_deaths', 'post_alive',
                                     'post_deaths', 'digest_after', 'teacher')):
    """First n step-log rows identical on `keys` (teacher = the v3-m3 label)?"""
    if len(new) < n or len(old) < n:
        return {'compared': min(len(new), len(old), n), 'identical': False, 'first_difference': min(len(new), len(old))}
    bad = next((g for g in range(n) if any(new[g][k] != old[g][k] for k in keys)), None)
    return {'compared': n, 'identical': bad is None, 'first_difference': bad, 'keys': list(keys)}


# ------------------------------------------------------------------ the observation switch (children only)
class _T3:
    installed = False
    cache = []          # [(obs, block)] of the most recent observations (identity-checked)
    calls = 0
    misses = 0


def install_tskill3():
    """Install the TSKILL3 v1 observation switch into torch_ppo / native_rl.env (idempotent)."""
    if _T3.installed:
        return
    import numpy as np
    from native_rl import env as nenv
    from native_rl import torch_ppo
    from native_rl import obs_tskill3 as t3
    if t3.SCHEMA != SCHEMA_OBS or t3.N_TOTAL != 612:
        raise RuntimeError('unexpected TSKILL3 schema')
    real_env, real_sac, orig_load, orig_sf = (torch_ppo.TaiseiEnv, torch_ppo.SkillActorCritic, torch_ppo.load_policy,
                                              torch_ppo.skill_features)
    if real_env is not nenv.TaiseiEnv:
        raise RuntimeError('torch_ppo.TaiseiEnv is already patched')

    def remember(obs, snapshot):
        blk = np.asarray(t3.tskill3_block(snapshot), dtype=np.float32)
        _T3.cache.append((obs, blk))
        del _T3.cache[:-6]

    class T3Env(real_env):
        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            remember(obs, self.prev)
            return obs, info

        def step(self, action):
            out = super().step(action)
            remember(out[0], self.prev)
            return out

    def skill_features(obs):
        _T3.calls += 1
        for o, blk in reversed(_T3.cache):
            if o is obs:
                base = orig_sf(obs)
                if base.shape != (t3.N_BASE,):
                    raise AssertionError(base.shape)
                return np.concatenate((base, blk))
        _T3.misses += 1
        raise RuntimeError('TSKILL3 features requested for an observation without a cached snapshot block')

    class T3SAC(real_sac):
        def __init__(self, input_dim, actions=18, skills=3, width=128):
            if int(input_dim) == t3.N_TOTAL:
                super().__init__(t3.N_BASE, actions, skills, width)
                t3.expand_input(self, t3.N_NEW)
            else:
                super().__init__(input_dim, actions, skills, width)

    def load_policy(path, device='cpu'):
        model, obj = orig_load(path, device)
        if obj.get('policy_type') == 'skill' and int(obj['input_dim']) == t3.N_BASE:
            t3.expand_input(model, t3.N_NEW)
            model.eval()
            obj = dict(obj, input_dim=t3.N_TOTAL, tskill3_expanded_on_load=True)
        elif obj.get('policy_type') == 'skill' and int(obj['input_dim']) != t3.N_TOTAL:
            raise RuntimeError(f'unexpected input_dim {obj["input_dim"]}')
        return model, obj

    torch_ppo.TaiseiEnv = nenv.TaiseiEnv = T3Env
    torch_ppo.SkillActorCritic = T3SAC
    torch_ppo.load_policy = load_policy
    torch_ppo.skill_features = skill_features
    _T3.installed = True
    _T3.originals = (real_env, real_sac, orig_load, orig_sf)


def _reroute_e22b():
    """Point e22b's orchestration and aggregation at this module (names, children, preregistration)."""
    e22b.cand = cand
    e22b.PREREGISTRATION = PREREGISTRATION
    e22b.TASK_ID = TASK_ID
    e22b.__file__ = str(pathlib.Path(__file__).resolve())          # `me` in e22b.cmd_run -> this module
    e22b.finalize = finalize
    orig_add = e13.Sched.add
    if getattr(orig_add, '_e23', False):
        return

    def add(self, name, cmd, *args, **kw):
        if len(cmd) > 2 and str(cmd[1]).endswith('e17_ppo_aux_oracle.py') and cmd[2] == 'eval-episode':
            cmd = [cmd[0], str(pathlib.Path(__file__).resolve())] + list(cmd[2:])
        return orig_add(self, name, cmd, *args, **kw)
    add._e23 = True
    e13.Sched.add = add


# ------------------------------------------------------------------ children
class _Bufs:
    items = []


def cmd_train(a):
    install_tskill3()
    import numpy as np
    import torch
    orig_buf = e17.AuxBuffer

    class RecBuf(orig_buf):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            _Bufs.items.append(self)
    e17.AuxBuffer = RecBuf
    try:
        e22b.cmd_train(a)
    finally:
        e17.AuxBuffer = orig_buf
    if len(_Bufs.items) != 1:
        raise RuntimeError('expected exactly one aux buffer')
    d = pathlib.Path(a.out_dir)
    cfg = json.loads((d / 'arm_config.json').read_text())
    cfg.update({'arm': 'T3-V3M3-AUX', 'observation': SCHEMA_OBS + ' (612 = TSKILL2 546 + 66, obs_tskill3, M34)',
                'warm_start': 'E8 child wrapped by obs_tskill3.expand_input (zero-init new columns)',
                'tskill3_feature_calls': _T3.calls, 'tskill3_cache_misses': _T3.misses})
    (d / 'arm_config.json').write_text(json.dumps(cfg, indent=1, sort_keys=True) + '\n')
    buf = _Bufs.items[0]
    from native_rl import torch_ppo
    model, _ = torch_ppo.load_policy(str(d / 'model.pt'), 'cpu')
    log = read_gz(d / 'steps.jsonl.gz')
    (d / 'mechanism.json').write_text(json.dumps(mechanism(model, buf.X, [int(g) for g in buf.G], log, np, torch),
                                                 indent=1, sort_keys=True) + '\n')


def mechanism(model, X, G, log, np, torch):
    """Report-only mechanism block on the final model and the final aux buffer (features X, global indices G)."""
    fl = pre_hit_flags([{'ep': r['ep'], 'alive': r['alive'], 'post_alive': r['post_alive']} for r in log])
    X = np.asarray(X, dtype=np.float32)
    rng = np.random.default_rng(MECH_SEED)
    pre_ix = np.array([i for i, g in enumerate(G) if fl[g]], dtype=np.int64)
    uni = rng.choice(len(G), size=min(MECH_N, len(G)), replace=False)
    pre = rng.choice(pre_ix, size=min(MECH_N, len(pre_ix)), replace=False) if len(pre_ix) else pre_ix
    lin = model.base[0]
    w_new = lin.w_new.detach()
    out = {'w_new_fro_norm': float(w_new.norm()), 'w_old_fro_norm': float(lin.old.weight.detach().norm()),
           'w_new_col_norms_by_block': {}, 'buffer_states': len(G), 'pre_hit_buffer_states': int(len(pre_ix)),
           'sample_seed': MECH_SEED}
    for name, (lo, hi) in BLOCKS.items():
        if lo >= 546:
            out['w_new_col_norms_by_block'][name] = float(w_new[:, lo - 546:hi - 546].norm())

    def var_share(ix):
        if len(ix) == 0:
            return None
        x = torch.as_tensor(X[ix])
        with torch.no_grad():
            zo = lin.old(x[:, :546])
            zn = torch.nn.functional.linear(x[:, 546:], w_new)
        vo, vn, vt = zo.var(dim=0).sum(), zn.var(dim=0).sum(), (zo + zn).var(dim=0).sum()
        return {'n': int(len(ix)), 'var_new_over_total': float(vn / vt), 'var_new_over_old_plus_new': float(vn / (vo + vn))}

    out['preact_variance_share_uniform'] = var_share(uni)
    out['preact_variance_share_pre_hit'] = var_share(pre)
    sal = None
    if len(pre):
        x = torch.as_tensor(X[pre]).requires_grad_(True)
        logits = model(x)[0]
        top = logits.max(dim=1).values.sum()
        g, = torch.autograd.grad(top, x)
        gx = (g * x).abs().detach().numpy()
        sal = {'n': int(len(pre)), 'target': 'max movement logit (unmasked)',
               'mean_abs_grad_x_input_per_feature_by_block': {k: float(gx[:, lo:hi].mean()) for k, (lo, hi) in BLOCKS.items()},
               'sum_abs_grad_x_input_share_by_block': {k: float(gx[:, lo:hi].sum() / gx.sum()) for k, (lo, hi) in BLOCKS.items()},
               'tti_per_action_mean_abs': [float(v) for v in gx[:, 552:570].mean(axis=0)]}
    out['saliency_pre_hit'] = sal
    return out


def cmd_eval_episode(a):
    install_tskill3()
    return e17.cmd_eval_episode(a)


def _child(fn):
    def f(a):
        install_tskill3()
        return fn(a)
    return f


def cmd_run(a):
    _reroute_e22b()
    return _ORIG['run'](a)


# ------------------------------------------------------------------ identity checks before the preregistration
def cmd_precheck(a):
    """(1) save/load round trip of the wrapped parents; (2) [eval child] wrapped masked parent = committed E12 masked
    parent evaluation on 42152; (3) [it0 child] first warm-up rollout = committed E22b's on 3/3 parents."""
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    me = [sys.executable, str(pathlib.Path(__file__).resolve())]
    lib = e17._lib(a)
    import subprocess
    res = {'task': TASK_ID, 'checks': {}}
    jobs = []
    for p in PARENTS:
        jobs.append(('save_eval', p, me + ['precheck-eval', '--parent', str(p), '--out-dir', str(out)] + lib))
        jobs.append(('it0', p, me + ['precheck-it0', '--parent', str(p), '--out-dir', str(out),
                                     '--nothreads-shim', a.nothreads_shim] + lib))
    running = []
    for kind, p, cmd in jobs:
        while len(running) >= max(1, a.nproc):
            running[0][3].wait()
            running.pop(0)
        lf = open(out / f'{kind}_{p}.log', 'w')
        running.append((kind, p, cmd, subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)))
    for r in running:
        r[3].wait()
    return finalize_precheck(out)


def cmd_precheck_eval(a):
    """Checks (1)+(2): wrap the E8 child, save with torch_ppo.checkpoint, reload, compare, evaluate on 42152 masked."""
    install_tskill3()
    import torch
    import numpy as np
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    out = pathlib.Path(a.out_dir)
    p = a.parent
    src = e12.e8_child_path(p)
    if e8.sha256(src) != e17.E8_CHILDREN[p]:
        sys.exit('E8 child sha256 mismatch')
    m546, obj546 = _T3.originals[2](str(src), 'cpu')          # the unpatched loader: plain 546 network
    wrapped, meta = torch_ppo.load_policy(str(src), 'cpu')     # patched: expand_input on load
    ck = out / f'wrapped_parent_{p}.pt'
    torch_ppo.checkpoint(wrapped, torch.optim.Adam(wrapped.parameters(), lr=1e-4), ck, e17._cfg(a), 0, 0)
    back, meta2 = torch_ppo.load_policy(str(ck), 'cpu')
    sd1, sd2 = wrapped.state_dict(), back.state_dict()
    same_sd = sd1.keys() == sd2.keys() and all(torch.equal(sd1[k], sd2[k]) for k in sd1)
    g = torch.Generator().manual_seed(p)
    xb = torch.randn(256, 546, generator=g)
    xn = torch.rand(256, 66, generator=g)
    with torch.no_grad():
        o_old = m546(xb)
        o_w = wrapped(torch.cat([xb, xn], dim=1))
        o_b = back(torch.cat([xb, xn], dim=1))
    outputs_equal = all(torch.equal(u, v) and torch.equal(u, w) for u, v, w in zip(o_old, o_w, o_b))
    zero = float(back.base[0].w_new.abs().max()) == 0.0
    rt = {'parent': p, 'checkpoint_sha256': e8.sha256(ck), 'input_dim_saved': int(torch.load(ck, weights_only=False)['input_dim']),
          'state_dict_round_trip_identical': bool(same_sd), 'outputs_equal_546_vs_wrapped_vs_reloaded': bool(outputs_equal),
          'w_new_all_zero': zero, 'state_dict_keys_first_layer': sorted(k for k in sd2 if k.startswith('base.0.')),
          'pass': bool(same_sd and outputs_equal and zero)}
    (out / f'roundtrip_{p}.json').write_text(json.dumps(rt, indent=1, sort_keys=True) + '\n')
    # (2) evaluate the reloaded wrapped checkpoint exactly as E17/E22b's eval child (mask on, deterministic)
    pre = out / f'eval_wrapped_{p}_42152'
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, checkpoint=str(ck), seed=42152,
                            trace_out=f'{pre}.trace.jsonl.gz', report_out=f'{pre}.report.jsonl.gz')
    e17.cmd_eval_episode(ns)
    new_t = read_gz(f'{pre}.trace.jsonl.gz')
    new_r = read_gz(f'{pre}.report.jsonl.gz')[0]
    old_t = read_gz(E12_DIR / f'parent_masked_{p}' / 'eval_42152.trace.jsonl.gz')
    old_r = read_gz(E12_DIR / f'parent_masked_{p}' / 'eval_42152.report.jsonl.gz')[0]
    act_new = [(r['movement_action'], r['skill_action']) for r in new_t]
    act_old = [(r['movement_action'], r['skill_action']) for r in old_t]
    alive_new = [bool(r['post']['alive']) for r in new_t]
    alive_old = [bool(r['post']['alive']) for r in old_t]
    ev = {'parent': p, 'seed': 42152, 'decisions_new': len(new_t), 'decisions_committed': len(old_t),
          'alive_frames_new': new_r['alive_frames'], 'alive_frames_committed': old_r['alive_frames'],
          'digest_new': new_r['digest'], 'digest_committed': old_r['digest'],
          'actions_identical': act_new == act_old, 'alive_flags_identical': alive_new == alive_old,
          'first_action_difference': next((i for i, (u, v) in enumerate(zip(act_new, act_old)) if u != v), None),
          'tskill3_feature_calls': _T3.calls, 'tskill3_cache_misses': _T3.misses}
    ev['pass'] = bool(ev['actions_identical'] and ev['alive_flags_identical'] and len(new_t) == len(old_t)
                      and new_r['alive_frames'] == old_r['alive_frames'] and new_r['digest'] == old_r['digest'])
    (out / f'evalcheck_{p}.json').write_text(json.dumps(ev, indent=1, sort_keys=True) + '\n')


class _StopAfterFirst(Exception):
    pass


def cmd_precheck_it0(a):
    """Check (3): the real E22b training configuration (seed base 47000) under the TSKILL3 switch, stopped after the
    first rollout's update; its 512 step-log rows (incl. the v3-m3 label) must equal E22b's committed rows."""
    install_tskill3()
    import torch
    from native_rl import torch_ppo
    out = pathlib.Path(a.out_dir)
    p = a.parent
    rows = []

    real_env = torch_ppo.TaiseiEnv

    class RowEnv(real_env):
        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            self._ep_seed = kw.get('seed', args[0] if args else None)
            self._kk, self._o = 0, obs
            return obs, info

        def step(self, action):
            o = self._o
            res = super().step(action)
            o2, info = res[0], res[4]
            rows.append({'ep': self._ep_seed, 'k': self._kk, 'move': int(action[0]), 'skill': int(action[1]),
                         'alive': bool(o['skill_state'][0]), 'invulnerable': bool(o['player'][7]),
                         'pre_deaths': int(o['deaths']), 'post_alive': bool(o2['skill_state'][0]),
                         'post_deaths': int(o2['deaths']), 'digest_after': int(info['digest'])})
            self._kk += 1
            self._o = o2
            return res
    torch_ppo.TaiseiEnv = RowEnv
    orig_train = torch_ppo.train

    def train_first(*args, **kw):
        user = kw['after_update']

        def stop(info):
            user(info)
            raise _StopAfterFirst()
        kw['after_update'] = stop
        return orig_train(*args, **kw)
    torch_ppo.train = train_first
    work = out / f'it0_{p}'
    a2 = argparse.Namespace(library=a.library, resource_path=a.resource_path, parent=p, out_dir=str(work),
                            nothreads_shim=a.nothreads_shim, smoke_steps=None, smoke_phase=1024, smoke_warmup=512,
                            arm='TEACHER')
    stopped = False
    try:
        e22b.cmd_train(a2)
    except _StopAfterFirst:
        stopped = True
    finally:
        torch_ppo.train = orig_train
        torch_ppo.TaiseiEnv = real_env
    old = read_gz(E22B_DIR / e22b_cand(p) / 'steps.jsonl.gz')
    n = FIRST_ROLLOUT
    keys = ('ep', 'k', 'move', 'skill', 'alive', 'invulnerable', 'pre_deaths', 'post_alive', 'post_deaths', 'digest_after')
    cmp_ = compare_steps(rows, old, n, keys)
    res = {'parent': p, 'stopped_after_first_update': stopped, 'decisions': len(rows), 'first_rollout': n,
           'rows_vs_e22b_committed': cmp_, 'tskill3_feature_calls': _T3.calls, 'tskill3_cache_misses': _T3.misses,
           'pass': bool(stopped and cmp_['identical'] and len(rows) == n)}
    e13.write_gz(out / f'it0_{p}.steps.jsonl.gz', rows)
    (out / f'it0_{p}.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')


def finalize_precheck(out):
    out = pathlib.Path(out)
    res = {'task': TASK_ID, 'schema_obs': SCHEMA_OBS, 'per_parent': {}, 'decisions': 0}
    ok = True
    for p in PARENTS:
        ent = {}
        for name in ('roundtrip', 'evalcheck', 'it0'):
            f = out / f'{name}_{p}.json'
            ent[name] = json.loads(f.read_text()) if f.exists() else {'pass': False, 'missing': True}
            ok = ok and bool(ent[name].get('pass'))
        res['decisions'] += ent['evalcheck'].get('decisions_new', 0) + ent['it0'].get('decisions', 0)
        res['per_parent'][str(p)] = ent
    res['all_pass'] = ok
    (out / 'precheck.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'all_pass': ok, 'decisions': res['decisions']}))
    return 0 if ok else 1


# ------------------------------------------------------------------ aggregation (pure)
def aggregate(out):
    out = pathlib.Path(out)
    _reroute_e22b()
    res = e22b.aggregate(out)
    res['schema'] = 'e23_tskill3_aux_v1'
    res['brief_task'] = TASK_ID
    res['preregistration'] = PREREGISTRATION
    res['spec']['observation'] = SCHEMA_OBS + ' (612), warm start expand_input (zero-init)'
    res['spec']['control'] = 'committed E22b (T-20261128-143)'
    res['e22b_style_verdict_vs_e17_report_only'] = {'verdict': res.pop('verdict'),
                                                    'evidence': res.pop('verdict_evidence')}
    e22r = json.loads((E22B_DIR / 'result.json').read_text())
    complete = not res['failed_jobs']
    surv, mo_out, bombs = {}, {}, 0
    res['control_e22b'] = {}
    for p in PARENTS:
        ce = e22r['candidates'][e22b_cand(p)]
        if ce['mean_alive'] != E22B_MEANS[p]:
            raise ValueError('committed E22b mean differs from the preregistered value')
        c = cand(p)
        ent = res['candidates'].get(c, {})
        d = out / c
        ctl_pre = merge_counts([trace_pre_hit_stay([e12.expand_row(r) for r in read_gz(E22B_DIR / e22b_cand(p) / f'eval_{s}.trace.jsonl.gz')])
                                for s in EVAL_SEEDS])
        res['control_e22b'][e22b_cand(p)] = {'mean_alive': ce['mean_alive'], 'model_sha256': ce['model_sha256'],
                                             'pre_hit_stay': ctl_pre,
                                             'clears': ce.get('clears'), 'bombs_used': ce.get('bombs_used')}
        if ent.get('status') == 'incomplete' or 'mean_alive' not in ent:
            complete = False
            continue
        sf = ent.get('single_factor_check', {})
        # stronger single-factor check: the whole critic-only warm-up equals committed E22b (rows + v3-m3 labels)
        warm = [r for r in read_jsonl(d / 'train.jsonl') if r.get('critic_only')]
        n_warm = warm[-1]['steps'] if warm else 0
        e22_rows = [r for r in read_jsonl(E22B_DIR / e22b_cand(p) / 'train.jsonl') if r.get('critic_only')]
        nn_, same, first = e19.compare_rows(warm, e22_rows)
        st = compare_steps(read_gz(d / 'steps.jsonl.gz'), read_gz(E22B_DIR / e22b_cand(p) / 'steps.jsonl.gz'), n_warm)
        sf_e22b = {'critic_warmup_rows': len(warm), 'rows_compared': nn_, 'rows_identical': same,
                   'first_row_difference': first, 'warmup_step_rows': st,
                   'pass': bool(same == nn_ == len(warm) == len(e22_rows) and nn_ > 0 and st['identical'])}
        ent['single_factor_check_vs_e22b'] = sf_e22b
        if not (sf.get('pass') and sf_e22b['pass']):
            complete = False
        reps = [read_gz(d / f'eval_{s}.report.jsonl.gz')[0] for s in EVAL_SEEDS if (d / f'eval_{s}.report.jsonl.gz').exists()]
        ent['won'] = sum(bool(r['won']) for r in reps)
        ent['cleared'] = sum(bool(r['cleared']) for r in reps)
        ent['pre_hit_stay'] = merge_counts([trace_pre_hit_stay([e12.expand_row(r) for r in read_gz(d / f'eval_{s}.trace.jsonl.gz')])
                                            for s in EVAL_SEEDS if (d / f'eval_{s}.trace.jsonl.gz').exists()])
        mp = d / 'mechanism.json'
        ent['mechanism_tskill3'] = json.loads(mp.read_text()) if mp.exists() else None
        ent['change_vs_e22b'] = (ent['mean_alive'] - E22B_MEANS[p]) / E22B_MEANS[p]
        ent['seeds_better_than_e22b'] = sum(
            ps['alive'] > next(x['alive'] for x in ce['per_seed'] if x['seed'] == ps['seed'])
            for ps in ent['per_seed'] if 'alive' in ps)
        if len(reps) == len(EVAL_SEEDS):
            surv[p] = ent['mean_alive']
            bombs += ent['bombs_used']
        if ent.get('maskoff'):
            mo_out[p] = ent['maskoff']['outward_command_rate']
        else:
            complete = False
        if ent.get('decisions', {}).get('total', 0) > BUDGET:
            complete = False
        cp = d / 'DATASET_CARD.json'
        if cp.exists():
            card = json.loads(cp.read_text())
            card.update({'arm': 'T3-V3M3-AUX', 'observation': SCHEMA_OBS + ' (612 features: TSKILL2 546 + 66, M34)',
                         'source_policy': f'T3-V3M3-AUX student (E22b recipe with TSKILL3 v1 inputs) warm-started from '
                                          f'the E8 child of {p} wrapped by expand_input, stochastic training rollouts '
                                          '(critic warm-up rollouts = frozen parent policy), wall mask on',
                         'qa12_corrected_near_tie_field': 'v3m3_vs_e2.v3m3_near_tie_gap_lt_0.01_collapsed_17 (17 distinct '
                                                          'actions, action 9 dropped) next to the old top-2 field'})
            cp.write_text(json.dumps(card, indent=1, sort_keys=True) + '\n')
        res['candidates'][c] = ent
    v, ev = verdict(surv, mo_out, bombs, complete)
    res['verdict'], res['verdict_evidence'] = {'H41': v}, ev
    res['limits_named_before_run'] = [
        'QA-13: the TSKILL3 v1 laser time-to-impact radius is the visual half-width (Taisei collision radius is '
        'max(0.5 w - 4, 2)); Stage 1 Easy has no lasers (M5), so it does not affect this verdict.',
        'M48: Stage 1 NEGLIGIBLE (0 / 13,031 vulnerable decisions with an inconsistent bullet within 48 px).']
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
    stored = json.loads((out / 'result.json').read_text())
    again = aggregate(out)
    same = json.dumps(again, sort_keys=True) == json.dumps(stored, sort_keys=True)
    same_cards = all(p.read_text() == t for p, t in cards.items())
    print(json.dumps({'manifest_mismatches': bad, 'result_reproduced': same, 'cards_reproduced': same_cards,
                      'verdict': again['verdict']}, indent=2))
    return 0 if (same and same_cards and not bad) else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    mode = argv[0] if argv else None
    if mode in ('eval-episode', 'precheck', 'precheck-eval', 'precheck-it0'):
        p = argparse.ArgumentParser()
        sub = p.add_subparsers(dest='mode', required=True)

        def lib(s):
            s.add_argument('--library', required=True)
            s.add_argument('--resource-path')
        s = sub.add_parser('eval-episode'); lib(s)
        for k in ('--checkpoint', '--trace-out', '--report-out'):
            s.add_argument(k, required=True)
        s.add_argument('--seed', type=int, required=True)
        s = sub.add_parser('precheck'); lib(s)
        s.add_argument('--out-dir', required=True); s.add_argument('--nothreads-shim', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 1)
        for name in ('precheck-eval', 'precheck-it0'):
            s = sub.add_parser(name); lib(s)
            s.add_argument('--parent', type=int, choices=PARENTS, required=True)
            s.add_argument('--out-dir', required=True)
            if name == 'precheck-it0':
                s.add_argument('--nothreads-shim', required=True)
        a = p.parse_args(argv)
        return {'eval-episode': cmd_eval_episode, 'precheck': cmd_precheck, 'precheck-eval': cmd_precheck_eval,
                'precheck-it0': cmd_precheck_it0}[a.mode](a) or 0
    # every other mode: e22b's parser and dispatch, with this module's functions
    _reroute_e22b()
    e22b.cmd_run = cmd_run
    e22b.cmd_train = _train_entry
    e22b.cmd_v3_rollout = _child(_ORIG['v3_rollout'])
    e22b.cmd_v3_label = _child(_ORIG['v3_label'])
    e19.cmd_eval_maskoff = _child(_ORIG['maskoff'])
    e22b.cmd_recompute = cmd_recompute
    return e22b.main(argv)


_ORIG = {'train': e22b.cmd_train, 'run': e22b.cmd_run, 'v3_rollout': e22b.cmd_v3_rollout,
         'v3_label': e22b.cmd_v3_label, 'maskoff': e19.cmd_eval_maskoff}


def _train_entry(a):
    e22b.cmd_train = _ORIG['train']      # cmd_train() below calls the original e22b training child
    return cmd_train(a)


if __name__ == '__main__':
    sys.exit(main())
