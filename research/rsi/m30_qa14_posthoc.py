"""M30 / E21 post-hoc, report-only addition (brief claude/taisei-rsi-worker-brief-20261201.md, section M30):
the QA-14 Adam-preconditioned aux step, per arm, at the START and FINAL checkpoints, by M52(b)'s method.

Not part of the T-20261128-158 preregistration; labelled post hoc in result.json and README. No verdict uses it.

Method (identical to research/rsi/m52_tskill3_ablation.py cmd_qa14, reused function by function):
  for arm TEACHER (start = committed E17 AUX-TEACHER) / ONLY (start = committed E19 AUX-ONLY) and parent p,
  the batch is M52(b)'s batch for the START checkpoint: rng default_rng(5252 + p) picks one episode of the start
  run's aux buffer, 1,024 evenly spaced buffer states; the episode is replayed from its game seed with the logged
  actions (digest checked at every step) to recreate the 546 features and wall masks. g_aux = gradient of the mean
  aux CE (wall-masked movement logits, buffer 'final' label, mask-invalid labels excluded) on that batch;
  step = || lr * g_aux / (sqrt(v_hat) + eps) || with v_hat = exp_avg_sq / (1 - beta2^step) from the checkpoint's own
  optimizer state. The same batch is used for the start and the final checkpoint (controlled comparison: same
  states, same labels). The start numbers must equal M52's committed qa14 JSONs (consistency check).

Usage: m30_qa14_posthoc.py one --arm A --parent P --final <model.pt> --out <json> --library L --resource-path R
       m30_qa14_posthoc.py summarize <evidence_dir>
"""
import argparse
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m52_tskill3_ablation as m52  # noqa: E402

ARM_FAMILY = {'TEACHER': 'E17_AUX_TEACHER', 'ONLY': 'E19_AUX_ONLY'}
LABEL = 'Adam-preconditioned aux step (QA-14), post hoc, report only'


def adam_step(model_path, X, M, Y):
    import numpy as np
    import torch
    from native_rl import torch_ppo
    from native_rl.ppo_v2 import apply_movement_mask
    model, _ = torch_ppo.load_policy(str(model_path), 'cpu')
    obj = torch.load(model_path, map_location='cpu', weights_only=False)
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
    steps, missing = set(), 0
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
    return {'model_sha256': m52.ol.sha256(pathlib.Path(model_path)), 'aux_ce': float(loss.detach()),
            'valid_labels': int(valid.sum()), 'lr': lr, 'beta2': b2, 'eps': eps, 'adam_steps': sorted(steps),
            'params_without_state': missing, 'raw_aux_grad_norm': math.sqrt(sq_raw),
            'adam_preconditioned_aux_step_qa14': math.sqrt(sq_step)}


def cmd_one(a):
    import numpy as np
    import torch
    from native_rl import torch_ppo
    from native_rl.ppo_v2 import movement_action_mask
    torch.set_num_threads(1)
    fam = ARM_FAMILY[a.arm]
    d = m52.EV / m52.QA14[fam][0] / m52.QA14[fam][1].format(p=a.parent)
    bl = np.load(d / 'buffer_labels.npz')
    eps_all = sorted(set(bl['episode'].tolist()))

    def steps_of(ep):
        return sorted(bl['step'][bl['episode'] == ep].tolist())
    ep, chosen = m52.b_select(eps_all, steps_of, a.parent)
    lab = {int(s): int(f) for e, s, f in zip(bl['episode'], bl['step'], bl['final']) if int(e) == ep}
    log = [r for r in m52.ol.read_gz(d / 'steps.jsonl.gz') if r['ep'] == ep]
    if [r['k'] for r in log] != list(range(len(log))) or ep in m52.DEV_SEALED:
        sys.exit('episode log not contiguous or forbidden seed')
    want, last = set(chosen), max(chosen)
    X, M, Y = [], [], []
    with torch_ppo.TaiseiEnv(m52.e17._cfg(a)) as env:
        obs, _ = env.reset(seed=ep)
        for r in log[:last + 1]:
            if r['k'] in want:
                X.append(torch_ppo.skill_features(obs))
                M.append(movement_action_mask(obs))
                Y.append(lab[r['k']])
            obs, _, _, _, info = env.step((int(r['move']), int(r['skill'])))
            if int(info['digest']) != int(r['digest_after']):
                sys.exit(f'replay digest mismatch at ep {ep} k {r["k"]}')
    start = adam_step(d / 'model.pt', X, M, Y)
    final = adam_step(pathlib.Path(a.final), X, M, Y)
    m52_ref = json.loads((m52.EV / 'm52_tskill3_ablation_20261201/run/qa14' / f'{fam}_{a.parent}.json').read_text())
    same = (m52_ref['episode'] == ep and m52_ref['model_sha256'] == start['model_sha256']
            and abs(m52_ref['adam_preconditioned_aux_step_qa14'] - start['adam_preconditioned_aux_step_qa14'])
            <= 1e-9 * max(1.0, m52_ref['adam_preconditioned_aux_step_qa14'])
            and abs(m52_ref['raw_aux_grad_norm'] - start['raw_aux_grad_norm']) <= 1e-9 * max(1.0, m52_ref['raw_aux_grad_norm']))
    out = {'label': LABEL, 'arm': a.arm, 'parent': a.parent, 'start_dir': str(d.relative_to(ROOT)), 'episode': ep,
           'batch': len(Y), 'replayed_decisions': last + 1, 'start': start, 'final': final,
           'final_over_start': final['adam_preconditioned_aux_step_qa14'] / start['adam_preconditioned_aux_step_qa14'],
           'start_equals_m52_committed': bool(same)}
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: out[k] for k in ('arm', 'parent', 'final_over_start', 'start_equals_m52_committed')}))


def summarize(evdir):
    evdir = pathlib.Path(evdir)
    rows = {}
    for p in sorted((evdir / 'qa14_posthoc').glob('*_4????.json')):
        r = json.loads(p.read_text())
        rows[f"{r['arm']}_{r['parent']}"] = r
    per_arm = {}
    for arm in ARM_FAMILY:
        rs = [rows[k] for k in sorted(rows) if rows[k]['arm'] == arm]
        if rs:
            per_arm[arm] = {
                'start_step_mean': sum(r['start']['adam_preconditioned_aux_step_qa14'] for r in rs) / len(rs),
                'final_step_mean': sum(r['final']['adam_preconditioned_aux_step_qa14'] for r in rs) / len(rs),
                'start_raw_norm_mean': sum(r['start']['raw_aux_grad_norm'] for r in rs) / len(rs),
                'final_raw_norm_mean': sum(r['final']['raw_aux_grad_norm'] for r in rs) / len(rs),
                'n': len(rs)}
    ratios = {}
    for p in (48500, 48600, 48700):
        t, o = rows.get(f'TEACHER_{p}'), rows.get(f'ONLY_{p}')
        if t and o:
            ratios[str(p)] = {
                'start_ONLY_over_TEACHER': o['start']['adam_preconditioned_aux_step_qa14']
                / t['start']['adam_preconditioned_aux_step_qa14'],
                'final_ONLY_over_TEACHER': o['final']['adam_preconditioned_aux_step_qa14']
                / t['final']['adam_preconditioned_aux_step_qa14']}
    return {'label': LABEL, 'per_candidate': rows, 'per_arm': per_arm, 'ratios_per_parent': ratios,
            'replayed_decisions': sum(r['replayed_decisions'] for r in rows.values()),
            'all_start_equal_m52_committed': all(r['start_equals_m52_committed'] for r in rows.values()),
            'note': 'same batch (M52(b) selection on the start run buffer) for start and final; '
                    'qa9 effective_aux_step_median is the clipped-gradient magnitude, not Adam\'s step'}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest='mode', required=True)
    s = sp.add_parser('one')
    s.add_argument('--arm', choices=list(ARM_FAMILY), required=True)
    s.add_argument('--parent', type=int, choices=(48500, 48600, 48700), required=True)
    s.add_argument('--final', required=True)
    s.add_argument('--out', required=True)
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path')
    s = sp.add_parser('summarize')
    s.add_argument('evidence_dir')
    a = p.parse_args(argv)
    if a.mode == 'one':
        return cmd_one(a)
    print(json.dumps(summarize(a.evidence_dir), indent=1, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
