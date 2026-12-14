#!/usr/bin/env python3
"""M52 (brief 2026-12-01): is the TSKILL3 gain used at decision time? + QA-14 Adam-preconditioned aux step.

Part (a), test-time mean ablation of the TSKILL3 blocks on the three committed E23 students (M41, T-20261128-160):
  * means: each candidate's FULL policy (E17/E23 eval path: deterministic argmax, wall mask ON, skills NONE, Stage 1
    Easy, 10k cap) on training seeds 47960-47963; per-feature mean of the 66 TSKILL3 features over its vulnerable
    decisions (alive and not invulnerable), pooled over the 4 seeds (float64 sums, stored as float32 means).
  * arms (each replaces a block at EVERY decision by the candidate's means; the other inputs unchanged):
      ABL_ALL  = features 546..611 (all 66),  ABL_TTI = 552..569 (tti_a0..a17),
      ABL_WALL = 546..549 (wall_left/right/top/bottom),  ABL_ITEM = 570..609 (item0..7 x dx,dy,power,point,other).
    (obs_tskill3.FIELDS order: wall x4, vel_x/vel_y, tti x18, item x40, bullets_within_64/128; the 2 velocity and the
    2 density features are ablated only in ABL_ALL.)
  * evaluation: dev seeds 42152-42159, same path and 10k cap as the committed references. FULL = committed E23 values,
    E22b = committed E22b values (not re-run).
  * per candidate g = E23_8 - E22b_8; f_X = (ABL_X_8 - E22b_8) / g.
  * H52: SUPPORTED iff f_ALL <= 0.5 on >= 2/3 candidates; FALSIFIED iff f_ALL >= 0.8 on >= 2/3; else INDETERMINATE.
    f_TTI / f_WALL / f_ITEM report only.
Part (b), QA-14 (report only; replay of committed training episodes, no new training):
  candidates E17 AUX-TEACHER x3, E19 AUX-ONLY x3, E20 x3, E22b x3, E23 x3 (final model.pt with Adam state). For each,
  a fixed batch of 1,024 aux-buffer states: rng = default_rng(5252 + parent) picks one buffer episode; its buffer states
  in step order, 1,024 evenly spaced (index floor(i * n / 1024)); the episode is replayed from its game seed with the
  logged actions (digest checked at every step) to recreate the features (546, or 612 via the TSKILL3 switch for E23)
  and wall masks. g_aux = gradient of the mean aux CE (wall-masked movement logits, buffer 'final' label, mask-invalid
  labels excluded; unweighted for E20 too) on that batch; Adam-preconditioned aux step = || lr * g_aux / (sqrt(v_hat) +
  eps) || with v_hat = exp_avg_sq / (1 - beta2^step) from the checkpoint's optimizer state. Labelled "Adam-
  preconditioned aux step (QA-14)". Ratios per parent: AUX-ONLY / AUX-TEACHER and E20 / AUX-TEACHER.
"""
import argparse
import datetime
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

import oracle_lookahead as ol  # noqa: E402
import e17_ppo_aux_oracle as e17  # noqa: E402

TASK_ID = 'M52'
PLAN_EVENT = None            # filled in the result (the preregistration event id is recorded in result.json)
PARENTS = (48500, 48600, 48700)
EV = HERE / 'evidence'
E23_DIR = EV / 'e23_tskill3_aux_20261201'
E22B_DIR = EV / 'e22b_v3m3_aux_20261130'
MEAN_SEEDS = (47960, 47961, 47962, 47963)
EVAL_SEEDS = tuple(range(42152, 42160))
DEV_SEALED = set(range(42152, 42168)) | set(range(43000, 43100))
MAX_EPISODE = e17.MAX_EPISODE          # 10,000
N_BASE, N_NEW = 546, 66
ARMS = {'ABL_ALL': (546, 612), 'ABL_TTI': (552, 570), 'ABL_WALL': (546, 550), 'ABL_ITEM': (570, 610)}
IDENTITY = 'IDENTITY'                  # pipeline check only: each feature replaced by itself
SUPPORT_F, FALSIFY_F = 0.5, 0.8
HARD_STOP = 1_200_000
PART_B_CAP = 200_000
B_SEED = 5252
B_N = 1024
LAUNCH_NOT_BEFORE_UTC = datetime.datetime(2026, 11, 30, 16, 0, tzinfo=datetime.timezone.utc)
QA14 = {   # family -> (evidence dir, candidate pattern)
    'E17_AUX_TEACHER': ('e17_ppo_aux_oracle_20261130', 'aux_teacher_{p}'),
    'E19_AUX_ONLY': ('e19_aux_only_20261130', 'aux_only_{p}'),
    'E20_REGRET': ('e20_regret_aux_20261130', 'regret_aux_{p}'),
    'E22B': ('e22b_v3m3_aux_20261130', 'v3m3_aux_{p}'),
    'E23': ('e23_tskill3_aux_20261201', 'e23_t3_{p}'),
}


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs)


def committed_alive(d, cand, seeds=EVAL_SEEDS):
    return [ol.read_gz(d / cand / f'eval_{s}.report.jsonl.gz')[0]['alive_frames'] for s in seeds]


def references():
    out = {}
    for p in PARENTS:
        full = committed_alive(E23_DIR, f'e23_t3_{p}')
        base = committed_alive(E22B_DIR, f'v3m3_aux_{p}')
        out[p] = {'full_e23_8': mean(full), 'e22b_8': mean(base), 'g': mean(full) - mean(base),
                  'full_per_seed': full, 'e22b_per_seed': base}
    return out


def fraction(abl_mean, ref):
    return (abl_mean - ref['e22b_8']) / ref['g']


def verdict(f_all):
    """f_all: {parent: f_ALL} (3 values) -> H52 verdict (preregistered rule)."""
    if len(f_all) != 3 or any(v is None for v in f_all.values()):
        return 'INDETERMINATE'
    if sum(v <= SUPPORT_F for v in f_all.values()) >= 2:
        return 'SUPPORTED'
    if sum(v >= FALSIFY_F for v in f_all.values()) >= 2:
        return 'FALSIFIED'
    return 'INDETERMINATE'


def b_select(episodes, steps_of, parent, n=B_N):
    """episodes: sorted list of buffer episode ids; steps_of(ep) -> sorted buffer steps. Returns (ep, chosen steps)."""
    import numpy as np
    rng = np.random.default_rng(B_SEED + parent)
    ep = int(episodes[int(rng.integers(len(episodes)))])
    st = steps_of(ep)
    if len(st) < n:
        raise ValueError('episode has fewer buffer states than the batch')
    return ep, [int(st[(i * len(st)) // n]) for i in range(n)]


def _check_seed(s, allowed):
    if s not in allowed:
        sys.exit(f'seed {s} not allowed here')


def _install_hook(arm, means):
    """TSKILL3 switch + an ablation wrapper around torch_ppo.skill_features (children only)."""
    import numpy as np
    from native_rl import torch_ppo
    import e23_tskill3_aux as e23
    e23.install_tskill3()
    inner = torch_ppo.skill_features
    stats = {'calls': 0, 'substituted': 0}
    if arm == IDENTITY:
        lo = hi = None
    else:
        lo, hi = ARMS[arm]
        mv = np.asarray(means, dtype=np.float32)
        if mv.shape != (N_NEW,):
            raise ValueError('means must have 66 values')

    def hooked(obs):
        x = inner(obs)
        stats['calls'] += 1
        if arm == IDENTITY:
            x = x.copy()
            x[N_BASE:] = x[N_BASE:]
        else:
            x = x.copy()
            x[lo:hi] = mv[lo - N_BASE:hi - N_BASE]
            stats['substituted'] += 1
        return x
    torch_ppo.skill_features = hooked
    return stats


# ------------------------------------------------------------------ children
def cmd_means(a):
    import numpy as np
    import torch
    from native_rl import torch_ppo
    import e23_tskill3_aux as e23
    torch.set_num_threads(1)
    _check_seed(a.seed, MEAN_SEEDS)
    e23.install_tskill3()
    inner = torch_ppo.skill_features
    acc = {'n': 0, 's': np.zeros(N_NEW, np.float64), 'calls': 0}

    def rec(obs):
        x = inner(obs)
        acc['calls'] += 1
        if bool(obs['skill_state'][0]) and not bool(obs['player'][7]):
            acc['n'] += 1
            acc['s'] += x[N_BASE:].astype(np.float64)
        return x
    torch_ppo.skill_features = rec
    reports = torch_ppo.evaluate(e17._cfg(a), a.checkpoint, episodes=1, seed=a.seed, sampled=False,
                                 force_skill_none=True, movement_mask=True)
    out = {'seed': a.seed, 'checkpoint_sha256': ol.sha256(a.checkpoint), 'vulnerable_decisions': acc['n'],
           'feature_calls': acc['calls'], 'sums': [float(v) for v in acc['s']], 'report': reports[0]}
    pathlib.Path(a.out).write_text(json.dumps(out, sort_keys=True) + '\n')


def cmd_eval(a):
    import torch
    torch.set_num_threads(1)
    _check_seed(a.seed, set(EVAL_SEEDS) if a.arm != IDENTITY else {42152})
    means = json.loads(pathlib.Path(a.means).read_text())['means'] if a.arm != IDENTITY else None
    stats = _install_hook(a.arm, means)
    e17.cmd_eval_episode(a)
    pathlib.Path(a.report_out + '.hook.json').write_text(json.dumps({'arm': a.arm, **stats}, sort_keys=True) + '\n')


def cmd_qa14(a):
    import numpy as np
    import torch
    from native_rl import torch_ppo
    from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
    torch.set_num_threads(1)
    d = EV / QA14[a.family][0] / QA14[a.family][1].format(p=a.parent)
    if a.family == 'E23':
        import e23_tskill3_aux as e23
        e23.install_tskill3()
    bl = np.load(d / 'buffer_labels.npz')
    eps_all = sorted(set(bl['episode'].tolist()))

    def steps_of(ep):
        return sorted(bl['step'][bl['episode'] == ep].tolist())
    ep, chosen = b_select(eps_all, steps_of, a.parent)
    lab = {int(s): int(f) for e, s, f in zip(bl['episode'], bl['step'], bl['final']) if int(e) == ep}
    log = [r for r in ol.read_gz(d / 'steps.jsonl.gz') if r['ep'] == ep]
    if [r['k'] for r in log] != list(range(len(log))) or ep in DEV_SEALED:
        sys.exit('episode log not contiguous or forbidden seed')
    want = set(chosen)
    last = max(chosen)
    X, M, Y = [], [], []
    with torch_ppo.TaiseiEnv(e17._cfg(a)) as env:
        obs, _ = env.reset(seed=ep)
        for r in log[:last + 1]:
            if r['k'] in want:
                X.append(torch_ppo.skill_features(obs))
                M.append(movement_action_mask(obs))
                Y.append(lab[r['k']])
            obs, _, _, _, info = env.step((int(r['move']), int(r['skill'])))
            if int(info['digest']) != int(r['digest_after']):
                sys.exit(f'replay digest mismatch at ep {ep} k {r["k"]}')
    model, meta = torch_ppo.load_policy(str(d / 'model.pt'), 'cpu')
    obj = torch.load(d / 'model.pt', map_location='cpu', weights_only=False)
    params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=obj['optimizer']['param_groups'][0]['lr'])
    opt.load_state_dict(obj['optimizer'])
    model.train()
    for p_ in params:
        p_.grad = None
    Xt = torch.as_tensor(np.asarray(X, np.float32))
    Mk = np.asarray(M, bool)
    Yt = np.asarray(Y, np.int64)
    valid = Mk[np.arange(len(Yt)), Yt]
    logits = apply_movement_mask(model(Xt[valid])[0], Mk[valid].tolist())
    loss = torch.nn.functional.cross_entropy(logits, torch.as_tensor(Yt[valid]))
    loss.backward()
    g = opt.param_groups[0]
    lr, (b1, b2), eps = g['lr'], g['betas'], g['eps']
    sq_step = sq_raw = 0.0
    steps = set()
    missing = 0
    for p_ in params:
        if p_.grad is None:
            continue
        st = opt.state.get(p_)
        if not st or 'exp_avg_sq' not in st:
            missing += 1
            continue
        t = float(st['step'])
        steps.add(t)
        vhat = st['exp_avg_sq'] / (1.0 - b2 ** t)
        u = lr * p_.grad / (vhat.sqrt() + eps)
        sq_step += float((u.double() ** 2).sum())
        sq_raw += float((p_.grad.double() ** 2).sum())
    out = {'family': a.family, 'parent': a.parent, 'candidate_dir': str(d.relative_to(ROOT)),
           'model_sha256': ol.sha256(d / 'model.pt'), 'episode': ep, 'batch': len(Y), 'valid_labels': int(valid.sum()),
           'replayed_decisions': last + 1, 'aux_ce': float(loss.detach()), 'lr': lr, 'beta2': b2, 'eps': eps,
           'adam_steps': sorted(steps), 'params_without_state': missing, 'input_dim': int(Xt.shape[1]),
           'raw_aux_grad_norm': math.sqrt(sq_raw), 'adam_preconditioned_aux_step_qa14': math.sqrt(sq_step)}
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + '\n')


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def cand_ckpt(p):
    return E23_DIR / f'e23_t3_{p}' / 'model.pt'


def cmd_precheck(a):
    """Identity substitution on E23-48500, dev 42152: must equal the committed eval exactly."""
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pre = out / 'identity_48500_42152'
    ol.run_jobs([('identity', [sys.executable, __file__, 'eval', '--arm', IDENTITY, '--checkpoint', str(cand_ckpt(48500)),
                               '--seed', '42152', '--trace-out', f'{pre}.trace.jsonl.gz',
                               '--report-out', f'{pre}.report.jsonl.gz'] + _lib(a))], 1, {'jobs': []})
    new_t, new_r = ol.read_gz(f'{pre}.trace.jsonl.gz'), ol.read_gz(f'{pre}.report.jsonl.gz')[0]
    old_t = ol.read_gz(E23_DIR / 'e23_t3_48500' / 'eval_42152.trace.jsonl.gz')
    old_r = ol.read_gz(E23_DIR / 'e23_t3_48500' / 'eval_42152.report.jsonl.gz')[0]
    res = {'decisions': len(new_t), 'committed_decisions': len(old_t), 'trace_identical': new_t == old_t,
           'report_identical': new_r == old_r, 'alive_frames': new_r['alive_frames'],
           'committed_alive_frames': old_r['alive_frames'],
           'hook': json.loads(pathlib.Path(f'{pre}.report.jsonl.gz.hook.json').read_text())}
    res['pass'] = bool(res['trace_identical'] and res['report_identical'])
    (out / 'precheck.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'hook'}))
    return 0 if res['pass'] else 1


def cmd_run(a):
    if datetime.datetime.now(datetime.timezone.utc) < LAUNCH_NOT_BEFORE_UTC:
        sys.exit('not before 00:00 SGT 2026-12-01')
    out = pathlib.Path(a.out_dir)
    for sub in ('means', 'eval', 'qa14'):
        (out / sub).mkdir(parents=True, exist_ok=False)
    meta = {'jobs': [], 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'library_sha256': ol.sha256(a.library)}
    base = [sys.executable, __file__]
    n = a.nproc or os.cpu_count() or 1
    try:
        ol.run_jobs([(f'means_{p}_{s}', base + ['means', '--checkpoint', str(cand_ckpt(p)), '--seed', str(s),
                                                '--out', str(out / f'means/{p}_{s}.json')] + _lib(a))
                     for p in PARENTS for s in MEAN_SEEDS], n, meta)
        for p in PARENTS:
            rows = [json.loads((out / f'means/{p}_{s}.json').read_text()) for s in MEAN_SEEDS]
            nv = sum(r['vulnerable_decisions'] for r in rows)
            mv = [math.fsum(r['sums'][j] for r in rows) / nv for j in range(N_NEW)]
            (out / f'means/means_{p}.json').write_text(json.dumps({'parent': p, 'vulnerable_decisions': nv,
                                                                   'means': mv}, indent=1, sort_keys=True) + '\n')
        jobs = []
        for p in PARENTS:
            (out / f'eval/{p}').mkdir()
            for arm in ARMS:
                for s in EVAL_SEEDS:
                    pre = out / f'eval/{p}/{arm}_{s}'
                    jobs.append((f'{arm}_{p}_{s}', base + ['eval', '--arm', arm, '--checkpoint', str(cand_ckpt(p)),
                                                           '--means', str(out / f'means/means_{p}.json'),
                                                           '--seed', str(s), '--trace-out', f'{pre}.trace.jsonl.gz',
                                                           '--report-out', f'{pre}.report.jsonl.gz'] + _lib(a)))
        ol.run_jobs(jobs, n, meta)
        ol.run_jobs([(f'qa14_{f}_{p}', base + ['qa14', '--family', f, '--parent', str(p),
                                               '--out', str(out / f'qa14/{f}_{p}.json')] + _lib(a))
                     for f in QA14 for p in PARENTS], n, meta)
        meta['status'] = 'completed'
    except Exception as exc:  # noqa: BLE001
        meta['status'] = 'failed'
        meta['error'] = repr(exc)
        raise
    finally:
        meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        (out / 'jobs.json').write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    finalize(out)


def finalize(out, write=True):
    out = pathlib.Path(out)
    meta = json.loads((out / 'jobs.json').read_text())
    refs = references()
    dec = {'means': 0, 'eval': 0, 'qa14_replay': 0}
    a_res = {}
    for p in PARENTS:
        mrows = [json.loads((out / f'means/{p}_{s}.json').read_text()) for s in MEAN_SEEDS]
        dec['means'] += sum(r['report']['frames'] for r in mrows)
        mfile = json.loads((out / f'means/means_{p}.json').read_text())
        per = {'means_alive_frames': [r['report']['alive_frames'] for r in mrows],
               'means_vulnerable_decisions': mfile['vulnerable_decisions'], 'arms': {}}
        for arm in ARMS:
            reps = [ol.read_gz(out / f'eval/{p}/{arm}_{s}.report.jsonl.gz')[0] for s in EVAL_SEEDS]
            trs = [ol.read_gz(out / f'eval/{p}/{arm}_{s}.trace.jsonl.gz') for s in EVAL_SEEDS]
            hooks = [json.loads((out / f'eval/{p}/{arm}_{s}.report.jsonl.gz.hook.json').read_text()) for s in EVAL_SEEDS]
            dec['eval'] += sum(r['frames'] for r in reps)
            alive = [r['alive_frames'] for r in reps]
            mi = [x.get('mask_intervened') for t in trs for x in t if x.get('mask_intervened') is not None]
            per['arms'][arm] = {'alive_per_seed': alive, 'mean_alive': mean(alive), 'f': fraction(mean(alive), refs[p]),
                                'deaths': sum(r['deaths'] for r in reps), 'bombs': sum(r['bombs_used'] for r in reps),
                                'won': sum(bool(r['won']) for r in reps),
                                'mask_intervention_rate': (sum(bool(v) for v in mi) / len(mi)) if mi else None,
                                'substitutions_equal_calls': all(h['substituted'] == h['calls'] for h in hooks)}
        a_res[str(p)] = {**per, 'reference': refs[p]}
    f_all = {p: a_res[str(p)]['arms']['ABL_ALL']['f'] for p in PARENTS}
    v = verdict(f_all)
    qa = {}
    for f in QA14:
        for p in PARENTS:
            r = json.loads((out / f'qa14/{f}_{p}.json').read_text())
            dec['qa14_replay'] += r['replayed_decisions']
            qa.setdefault(f, {})[str(p)] = r
    ratios = {}
    for p in PARENTS:
        t = qa['E17_AUX_TEACHER'][str(p)]['adam_preconditioned_aux_step_qa14']
        ratios[str(p)] = {'AUX_ONLY_over_AUX_TEACHER': qa['E19_AUX_ONLY'][str(p)]['adam_preconditioned_aux_step_qa14'] / t,
                          'E20_over_AUX_TEACHER': qa['E20_REGRET'][str(p)]['adam_preconditioned_aux_step_qa14'] / t}
    dec['total'] = dec['means'] + dec['eval'] + dec['qa14_replay']
    complete = meta.get('status') == 'completed'
    result = {'task': TASK_ID, 'verdict': v if complete else 'INDETERMINATE', 'f_ALL': {str(k): x for k, x in f_all.items()},
              'f_report_only': {str(p): {arm: a_res[str(p)]['arms'][arm]['f'] for arm in ('ABL_TTI', 'ABL_WALL', 'ABL_ITEM')}
                                for p in PARENTS},
              'criteria': {'SUPPORTED': 'f_ALL <= 0.5 on >= 2/3', 'FALSIFIED': 'f_ALL >= 0.8 on >= 2/3'},
              'part_a': a_res, 'arms_index_ranges': {k: list(v_) for k, v_ in ARMS.items()},
              'part_b_qa14': {'label': 'Adam-preconditioned aux step (QA-14)', 'per_candidate': qa, 'ratios': ratios},
              'decisions': dec, 'within_hard_stop': dec['total'] <= HARD_STOP, 'run_status': meta.get('status'),
              'config': {'mean_seeds': list(MEAN_SEEDS), 'eval_seeds': list(EVAL_SEEDS), 'max_episode': MAX_EPISODE,
                         'mask': True, 'deterministic': True, 'skills': 'NONE', 'b_seed': B_SEED, 'b_n': B_N},
              'sealed_final_seeds_used': 0}
    if write:
        (out / 'result.json').write_text(json.dumps(result, indent=1, sort_keys=True) + '\n')
        ol.write_manifest(out)
    return result


def cmd_recompute(a):
    out = pathlib.Path(a.out_dir)
    res = finalize(out, write=False)
    ok = json.loads(json.dumps(res)) == json.loads((out / 'result.json').read_text())
    bad = [l for l in (out / 'SHA256SUMS').read_text().splitlines() if ol.sha256(out / l.split('  ', 1)[1]) != l.split('  ', 1)[0]]
    print(json.dumps({'recompute_identical': ok, 'manifest_mismatches': bad, 'verdict': res['verdict']}))
    return 0 if ok and not bad else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sp = ap.add_subparsers(dest='cmd', required=True)

    def lib(p):
        p.add_argument('--library', required=True)
        p.add_argument('--resource-path', default=None)
    p = sp.add_parser('means'); lib(p); p.add_argument('--checkpoint', required=True); p.add_argument('--seed', type=int, required=True); p.add_argument('--out', required=True)
    p = sp.add_parser('eval'); lib(p); p.add_argument('--arm', required=True, choices=list(ARMS) + [IDENTITY])
    p.add_argument('--checkpoint', required=True); p.add_argument('--means', default=None); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--trace-out', required=True); p.add_argument('--report-out', required=True)
    p = sp.add_parser('qa14'); lib(p); p.add_argument('--family', required=True, choices=list(QA14)); p.add_argument('--parent', type=int, required=True); p.add_argument('--out', required=True)
    p = sp.add_parser('precheck'); lib(p); p.add_argument('--out-dir', required=True)
    p = sp.add_parser('run'); lib(p); p.add_argument('--out-dir', required=True); p.add_argument('--nproc', type=int, default=0)
    p = sp.add_parser('recompute'); p.add_argument('--out-dir', required=True)
    a = ap.parse_args(argv)
    return {'means': cmd_means, 'eval': cmd_eval, 'qa14': cmd_qa14, 'precheck': cmd_precheck, 'run': cmd_run,
            'recompute': cmd_recompute}[a.cmd](a) or 0


if __name__ == '__main__':
    sys.exit(main())
