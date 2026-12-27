#!/usr/bin/env python3
"""M169 (LONG, lane B): SAFE-215 -- TRAINING driver, opened only by an unambiguous M169 CP1 PASS (games: m169_safe_eval.py; offline part: m169_safe_refit.py).

Brief claude/taisei-rsi-worker-brief-20261218-b.md, lane B 1 (supervisor Cycle 123), "Training after a PASS".
SAFE-215 = M165's recipe byte for byte (from DBT-179 + its Adam state, indices 180..215, M165's rollout seeds, own moves executed) + L_safe at weight 1.0 + a
zero-initialised 18 x 18 layer from the time-to-impact inputs to the movement logits.
THIN WRAPPER over the pinned M168 training driver (m168_safe_set.py; its training path was written and reviewed for M168 but never ran): its names are rebound to
M169's, its phase child gains ONE patch (`install_skip`): every policy object of the process carries the layer (after all old parameters, created without moving the
global random stream), a checkpoint without the layer is read as layer = 0 with a zero Adam state (= Adam's own fresh state), and checkpoints are written with it.
STEP 0 (`m169-checks`, Intel only, lineage 48600, <= 250,880 decisions): weight 0 AND the layer frozen at zero = M165's committed plumbing phase (index 180, S3 Hard,
own moves, 25,088 decisions) on every field incl. all update statistics; the same phase at weight 1 with the layer trained: equal up to the first update, all records
hold, the layer has moved. The files keep M168's plumbing names (m168_w0_..., m168_w1_...).
Record per phase <cdir>/skip/phase<j>.json: frozen, largest weight and norm before and after, Adam state present.
Modes: phase / restore (children), m169-checks, m169-train (runner), audit, train-report.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN_EV153 = '1ac358539665917edfd703724c5f0b46a850285b5b010421cce1eae65a122fa4'
if hashlib.sha256((HERE / 'm153_learned_eval.py').read_bytes()).hexdigest() != PIN_EV153:
    raise SystemExit('M169: the pinned m153_learned_eval.py differs')
import m169_safe_refit as rf  # noqa: E402  (pins m168_safe_set.py)

m168 = rf.m168
m165, m163, m149, m143 = m168.m165, m168.m163, m168.m149, m168.m143
_wj, read_gz = m168._wj, m168.read_gz
TASK_ID, EXPERIMENT, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M169', 'E61saferefit', rf.PREREG_MARK, 'M169 CP1', 'M169 Amendment A'
OUT_DIR, PARENTS, LO, HI, SAFE = rf.OUT_DIR, rf.PARENTS, m168.LO, m168.HI, m168.SAFE
JOBS = {'checks': 'm169-step0-train-20261218', 'train': 'm169-train-20261218'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
N_OLD = 11                                                          # parameter tensors of the recipe's policy


def cand(p, arm=SAFE):
    if arm != SAFE:
        raise ValueError(arm)
    return f'm169_{arm}_of_{p}'


def training_open(events):
    """The first M169 CP1 event is an unambiguous success, or a later 'M169 Amendment A' cites it (the rule of m169_safe_eval.cp1_passed, without its imports)."""
    for i, e in enumerate(events):
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) and m.get('checkpoint') == 'CP1':
            return (e.get('status') == 'succeeded' and m.get('cp1_unambiguous') is True) or any(
                x.get('kind') == 'experiment_plan' and str(x.get('intervention', '')).startswith(AMEND_A_MARK) and e['event_id'] in x.get('parent_ids', []) for x in events[i + 1:])
    return False


def skip_record_ok(r, frozen):
    """Pure (tested). Frozen: zero before and after. Trained: moved, finite, Adam state carried."""
    if r['frozen'] != frozen:
        return False
    return r['max_before'] == 0.0 == r['max_after'] if frozen else bool(r['finite'] and r['changed'] and r['adam_state'])


def checks_passed(out_dir=None):
    d = pathlib.Path(out_dir or OUT_DIR)
    f = [d / 'offline' / 'gate.json', d / 'checks' / 'train' / 'checks.json', d / 'checks' / 'eval' / 'checks.json', d / 'checks' / 'train' / 'skip.json']
    if not all(x.exists() for x in f):
        return False
    g, t, e, s = (json.loads(x.read_text()) for x in f)
    return bool(g.get('verdict') == 'PASS' and m168.train_part_ok(t) and e.get('pass') is True and s.get('pass') is True)


def rebind():
    """M169's names on the pinned M168 module; its wire168 hands them on to M163's and M149's."""
    for k, v in dict(TASK_ID=TASK_ID, EXPERIMENT=EXPERIMENT, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, JOBS=dict(JOBS), ME=list(ME), cand=cand, checks_passed=checks_passed).items():
        if not hasattr(m168, k):
            raise SystemExit(f'm168 has no {k}')
        setattr(m168, k, v)


rebind()


# ------------------------------------------------------------------ the layer in the training process
def widened(obj):
    """Pure (tested). A checkpoint of the recipe's policy -> the same with the layer at zero and a zero Adam state for it; one that has the layer is returned as it is."""
    import torch
    if 'skip.weight' in obj['model']:
        return obj
    o = obj['optimizer']
    if len(o['param_groups']) != 1 or o['param_groups'][0]['params'] != list(range(N_OLD)) or sorted(o['state']) != list(range(N_OLD)):
        raise RuntimeError('unexpected optimizer layout (fail closed)')
    z = torch.zeros(18, 18)
    fresh = {'step': torch.zeros_like(o['state'][0]['step']), 'exp_avg': z.clone(), 'exp_avg_sq': z.clone()}
    if sorted(fresh) != sorted(o['state'][0]):
        raise RuntimeError('unexpected Adam state (fail closed)')
    return dict(obj, model=dict(obj['model'], **{'skip.weight': z}),
                optimizer={'state': {**o['state'], N_OLD: fresh}, 'param_groups': [dict(o['param_groups'][0], params=list(range(N_OLD + 1)))]})


def install_skip(frozen):
    """After the recipe's own loader / class patches (m61._install), before torch_ppo.train."""
    import contextlib
    import tempfile
    import torch
    from native_rl import torch_ppo
    base, real_load, real_restore = torch_ppo.SkillActorCritic, torch_ppo.load_policy, torch_ppo._restore_init_optimizer

    class SkipPolicy(base):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            with torch.random.fork_rng(devices=[]):
                self.skip = torch.nn.Linear(18, 18, bias=False)
            torch.nn.init.zeros_(self.skip.weight)
            self.skip.weight.requires_grad_(not frozen)
            if [n for n, _ in self.named_parameters()][-1] != 'skip.weight':
                raise RuntimeError('the layer must be the last parameter')

        def forward(self, x):
            lg, sk, v = super().forward(x)
            return lg + self.skip(x[:, rf.TTI]), sk, v

    @contextlib.contextmanager
    def as_wide(path):
        obj = torch.load(path, map_location='cpu', weights_only=False)
        if 'skip.weight' in obj['model']:
            yield str(path)
            return
        with tempfile.NamedTemporaryFile(suffix='.pt') as f:
            torch.save(widened(obj), f.name)
            yield f.name

    def load_policy(path, device='cpu'):
        with as_wide(path) as f:
            return real_load(f, device)

    def restore(optimizer, init, learning_rate):
        with as_wide(init) as f:
            return real_restore(optimizer, f, learning_rate)
    torch_ppo.SkillActorCritic, torch_ppo.load_policy, torch_ppo._restore_init_optimizer = SkipPolicy, load_policy, restore


def skip_record(work, j, frozen):
    import torch
    a, b = (torch.load(pathlib.Path(work) / f'model_phase{i}.pt', map_location='cpu', weights_only=False) for i in (j - 1, j))
    u, v = a['model'].get('skip.weight', torch.zeros(18, 18)), b['model']['skip.weight']
    st = b['optimizer']['state'].get(N_OLD) or {}
    return {'frozen': frozen, 'max_before': float(u.abs().max()), 'max_after': float(v.abs().max()), 'norm_after': float(v.norm()), 'diagonal_mean_after': float(v.diagonal().mean()),
            'finite': bool(torch.isfinite(v).all()), 'changed': not torch.equal(u, v), 'adam_state': bool(st) and float(st['step']) > 0}


def cmd_phase(argv):
    """M168's phase child + the layer. Frozen only in the step-0 phase at weight 0."""
    argv = list(argv)
    frozen = '--weight' in argv and float(argv[argv.index('--weight') + 1]) == 0.0
    j, cdir = int(argv[argv.index('--phase') + 1]), pathlib.Path(argv[argv.index('--cdir') + 1])
    if '--smoke-stage' not in argv and not training_open(m168.m139._ledger_events()):
        sys.exit('M169 trains only after an unambiguous M169 CP1 PASS (or Amendment A)')
    import m67_v4_demo_ppo as m67
    real = m168.install_safe

    def install_safe(weight, inner, arm, p, jj, work, cd):
        out = real(weight, inner, arm, p, jj, work, cd)
        install_skip(frozen)

        def finish():
            r = skip_record(work, j, frozen)
            r['ok'] = skip_record_ok(r, frozen)
            d = cdir / 'skip'
            d.mkdir(parents=True, exist_ok=True)
            (d / f'phase{j}.json').write_text(json.dumps(r, sort_keys=True) + '\n')
            if not r['ok']:
                (pathlib.Path(work) / f'state_phase{j}.json').unlink(missing_ok=True)      # the chain sees a failed phase
        m67.EXIT_HOOKS.append(finish)
        return out
    m168.install_safe = install_safe
    return m168.cmd_phase(argv)


# ------------------------------------------------------------------ worker side
def checks_skip(out_dir=OUT_DIR):
    """After m168's own checks: the layer's records of the two plumbing phases -> checks/train/skip.json."""
    out = pathlib.Path(out_dir) / 'checks' / 'train'
    r = {k: json.loads((out / 'smoke' / f'm168_{k}_of_{m168.LINEAGE}' / 'skip' / f'phase{LO}.json').read_text()) for k in m168.PLUMBING}
    ok = skip_record_ok(r['w0_s3h'], True) and skip_record_ok(r['w1_s3h'], False)
    t = json.loads((out / 'checks.json').read_text())
    _wj(out / 'skip.json', {'pass': bool(ok and t['pass']), 'records': r, 'driver_sha256': rf.sha256(__file__)})
    return bool(ok and t['pass'])


def train_report():
    r = m168.train_integrity()
    for p in PARENTS:
        x, c = r['per_lineage'][str(p)], m168.chain_dir(p)
        x['skip'] = {str(j): json.loads((c / 'skip' / f'phase{j}.json').read_text()) for j in range(LO, HI + 1) if (c / 'skip' / f'phase{j}.json').exists()}
        x['skip_ok'] = len(x['skip']) == HI - LO + 1 and all(skip_record_ok(q, False) for q in x['skip'].values())
        x['pass'] = bool(x['pass'] and x['skip_ok'])
    r['pass'] = all(r['per_lineage'][str(p)]['pass'] for p in PARENTS)
    r['skip_norm_at_end'] = {str(p): r['per_lineage'][str(p)]['skip'].get(str(HI), {}).get('norm_after') for p in PARENTS}
    card = m168.dataset_card()
    card.update(name="M169 SAFE continuation training rollouts and labels (M165's recipe + a loss on the set of safe moves + a direct time-to-impact layer)", task=TASK_ID,
                source='GitHub-hosted runner jobs ' + JOBS['train'], policy='the recipe\'s network + a zero-initialised linear layer from the 18 time-to-impact inputs to the 18 movement logits')
    _wj(OUT_DIR / 'train' / 'train.json', r)
    _wj(OUT_DIR / 'train' / 'DATASET_CARD.json', card)
    print(json.dumps({'pass': r['pass'], 'decisions': r['decisions'], 'skip_norm_at_end': r['skip_norm_at_end'],
                      **{k: r[k] for k in ('rollouts_by_12_phases', 'unsafe_by_12_phases', 'entropy_by_12_phases')},
                      'per_lineage': {p: {**{k: v for k, v in x.items() if isinstance(v, (bool, int, float, str))}, 'audit': x['audit'], 'prefix': x['prefix_vs_own']}
                                      for p, x in r['per_lineage'].items()}}, indent=1))
    return 0 if r['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0
    if argv[0] == 'phase':
        return cmd_phase(argv)
    if argv[0] == 'm169-train':
        if not training_open(m168.m139._ledger_events()) or not checks_passed():
            sys.exit('M169 training needs an unambiguous M169 CP1 PASS (or Amendment A) and all step-0 checks')
        return m168.main(['m168-train'] + argv[1:])
    if argv[0] == 'm169-checks':
        rc = m168.main(['m168-checks'] + argv[1:])
        return rc or (0 if checks_skip(argv[argv.index('--out-dir') + 1]) else 1)
    if argv[0] == 'train-report':
        return train_report()
    if argv[0] in ('restore', 'audit'):
        return m168.main(argv)
    sys.exit('modes: phase, restore, m169-checks, m169-train, audit, train-report')


if __name__ == '__main__':
    sys.exit(main())
