#!/usr/bin/env python3
"""M169 (LONG, lane B): SAFE+SKIP against CE, refits of OWN-215 -- OFFLINE driver (replay, fits, gate, export); games: m169_safe_eval.py.

Brief claude/taisei-rsi-worker-brief-20261218-b.md, lane B 1 (supervisor Cycle 123).
H169: a policy refitted with the safe-set loss and the direct time-to-impact layer (M168's SAFE+SKIP) is hit less when it plays alone than the same refit without
them; trained that way from DBT-179 it clears more than OWN-215.
DISCLOSED: designed after M168's gate was read. 48600's offline numbers are known (0.473 x, 5.9 %) and do not count; 48500's and 48700's were not known to anyone.

THIN WRAPPER over the pinned M168 driver (m168_safe_set.py a6dc0233..., never edited): its replay, fit and measurement functions run with two names rebound per
lineage, LINEAGE (the start model, the rollouts, the random streams of the fit) and OUT_DIR. Arms ce and safe_skip exactly as M168: weight 1.0, 64 counting rows,
18,816 updates, fit on OWN-215's rollouts 204..209, hold out 210..215. 48600: M168's two committed fits, by sha256.
OFFLINE GATE (`gate`, read once, 48500 + 48700 pooled = summed row counts). Both or FALSIFIED at the gate; no other weight, size or arm:
  unsafe share of safe_skip <= 0.6 x CE's (counting held-out rows whose masked best move is not in S);
  moves of safe_skip differ from CE's on <= 10 % of the counting held-out rows where the start's move was in S (M168's post hoc definition, 5.9 % on 48600).
EXPORT (`export`): each fit as a policy checkpoint (OWN-215's file with the fitted weights, `skip.weight` added) that install_skip_loader() can read.
Modes: gate-replay / gate-arm (--lineage), gate, export.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN168 = 'a6dc023378f983a9571effed5cbad2c8453788ea26dc05a6729bda5117fab71a'
if hashlib.sha256((HERE / 'm168_safe_set.py').read_bytes()).hexdigest() != PIN168:
    raise SystemExit('M169: the pinned m168_safe_set.py differs')
import m168_safe_set as m168  # noqa: E402  (pinned; LINEAGE and OUT_DIR are rebound by at_lineage only)

_wj, sha256, TTI, PARENTS = m168._wj, m168.sha256, m168.TTI, m168.PARENTS
TASK_ID, PREREG_MARK = 'M169', 'M169 preregistration'
OUT_DIR = HERE / 'evidence' / 'm169_safe_refit_20261218'
M168_FITS = m168.OUT_DIR / 'gate' / 'fits'
CE, SKIP = 'ce', 'safe_skip'
ARMS = (CE, SKIP)
KNOWN, GATED = 48600, (48500, 48700)
KNOWN_SHA = {CE: 'f3c50d7565eed0550669bb3d7f0375d28f9d82c70f5eb93cf8ee420c7b1f2941', SKIP: 'b7b659b04fb1b63468d001a4d8bc9155d6b1a8aec91a34a80d45b0c98548bd10'}
GATE_RATIO, GATE_DIFF = 0.6, 0.10
COUNTS = ('counting', 'unsafe_ce', 'unsafe_skip', 'start_safe', 'differ')


# ------------------------------------------------------------------ pure rules (tested)
def gate_counts(start, ce, skip, S, counts):
    """Integer counts of one lineage's held-out rows: everything the gate needs."""
    import numpy as np
    ins = lambda m: S[np.arange(len(S)), m]                         # noqa: E731
    k = counts & ins(start)
    return {'counting': int(counts.sum()), 'unsafe_start': int((counts & ~ins(start)).sum()), 'unsafe_ce': int((counts & ~ins(ce)).sum()),
            'unsafe_skip': int((counts & ~ins(skip)).sum()), 'start_safe': int(k.sum()), 'differ': int((ce != skip)[k].sum())}


def gate_rule(per):
    """per = {lineage: gate_counts}; the two gated lineages pooled."""
    if sorted(int(p) for p in per) != sorted(GATED):
        raise ValueError('the gate reads 48500 and 48700')
    t = {k: sum(v[k] for v in per.values()) for k in COUNTS}
    ratio, diff = t['unsafe_skip'] / t['unsafe_ce'] if t['unsafe_ce'] else float('inf'), t['differ'] / t['start_safe']
    c = {'unsafe_ratio': t['unsafe_skip'] * 10 <= t['unsafe_ce'] * 6 and t['unsafe_ce'] > 0, 'differ_from_ce': t['differ'] * 10 <= t['start_safe']}
    return {'pooled': t, 'unsafe_ratio': ratio, 'differ_from_ce': diff, 'conditions': c, 'verdict': 'PASS' if all(c.values()) else 'FALSIFIED',
            'thresholds': {'unsafe_ratio': GATE_RATIO, 'differ_from_ce': GATE_DIFF}}


# ------------------------------------------------------------------ lineage, models
def at_lineage(p):
    """M168's functions on lineage p: start model, rollouts, fit streams default_rng([p, 168, 0 | 1]), output folder."""
    if p not in PARENTS:
        raise ValueError(p)
    m168.LINEAGE, m168.OUT_DIR = p, OUT_DIR / 'offline' / str(p)
    return m168


def fit_file(p, arm):
    return M168_FITS / f'gate_{arm}.pt' if p == KNOWN else OUT_DIR / 'offline' / str(p) / 'fits' / f'gate_{arm}.pt'


def fit_state(p, arm, path=None):
    """The fitted state dict; fails closed on an unfinished or foreign fit (48600: M168's committed files by sha256)."""
    import torch
    f = pathlib.Path(path or fit_file(p, arm))
    if p == KNOWN and sha256(f) != KNOWN_SHA[arm]:
        raise SystemExit(f'{f}: not M168\'s committed fit')
    z = torch.load(f, map_location='cpu', weights_only=False)
    if z['steps'] != m168.GATE_STEPS or z['start_sha256'] != at_lineage(p).own_model()[1] or z['arm'] != arm or z['fit_rows'] != 6 * 25_088:
        raise SystemExit(f'{p} {arm}: unfinished or foreign fit')
    return z


def fit_model(p, arm, path=None):
    """The model as the FIT code builds it (M168's own skip_policy)."""
    z, base = fit_state(p, arm, path), at_lineage(p).load_own()
    model = m168.skip_policy(base) if arm == SKIP else base
    model.load_state_dict(z['state'])
    model.eval()
    return model


def flat_state(state, arm):
    """M168's wrapper names (net.*, skip.weight) -> the policy class's own names + skip.weight."""
    if arm != SKIP:
        return dict(state)
    if [k for k in state if not (k.startswith('net.') or k == 'skip.weight')]:
        raise ValueError('unexpected keys')
    return {k[4:] if k.startswith('net.') else k: v for k, v in state.items()}


def attach_skip(model, weight=None):
    """The policy object itself gains the 18 x 18 layer; it stays a SkillActorCritic, so every isinstance check and checkpoint keeps working."""
    import torch
    base = type(model)

    class WithSkip(base):
        def forward(self, x):
            lg, sk, v = super().forward(x)
            return lg + self.skip(x[:, TTI]), sk, v
    with torch.random.fork_rng(devices=[]):                         # the layer's own (discarded) initialisation must not move the global stream
        model.skip = torch.nn.Linear(18, 18, bias=False)
    with torch.no_grad():
        model.skip.weight.zero_() if weight is None else model.skip.weight.copy_(weight)
    model.__class__ = WithSkip
    return model


def install_skip_loader():
    """torch_ppo.load_policy reads checkpoints with `skip.weight` (others unchanged)."""
    import torch
    from native_rl import torch_ppo
    real = torch_ppo.load_policy
    if getattr(real, 'm169', False):
        return

    def load_policy(path, device='cpu'):
        obj = torch.load(path, map_location=device, weights_only=False)
        if 'skip.weight' not in obj['model']:
            return real(path, device)
        import tempfile
        w = obj['model'].pop('skip.weight')
        with tempfile.NamedTemporaryFile(suffix='.pt') as f:
            torch.save(obj, f.name)
            model, meta = real(f.name, device)
        meta['model'] = dict(meta['model'], **{'skip.weight': w})
        model = attach_skip(model, w)
        model.eval()
        return model, meta
    load_policy.m169 = True
    torch_ppo.load_policy = load_policy


def model_file(p, arm):
    return OUT_DIR / 'models' / f'm169_{arm}_of_{p}.pt'


def models_record():
    f = OUT_DIR / 'models' / 'models.json'
    return json.loads(f.read_text()) if f.exists() else {}


# ------------------------------------------------------------------ modes
def cmd_gate_replay(a):
    if a.lineage not in GATED:
        sys.exit('48600 is not replayed: its fits are committed')
    return at_lineage(a.lineage).cmd_gate_replay(a)


def cmd_gate_arm(a):
    if a.lineage not in GATED or a.arm not in ARMS:
        sys.exit('fits: ce and safe_skip of 48500 and 48700 only')
    return at_lineage(a.lineage).cmd_gate_arm(a)


def cmd_gate(a):
    """The held-out phases of 48500 and 48700 are read here for the first time, once, after the four fits are finished."""
    import numpy as np
    import torch
    f = OUT_DIR / 'offline' / 'gate.json'
    if f.exists():
        sys.exit('the gate has been read')
    work = {p: pathlib.Path(a.work_dir) / str(p) for p in GATED}
    for p in GATED:
        if not json.loads((OUT_DIR / 'offline' / str(p) / 'gate' / 'replay.json').read_text())['ok']:
            sys.exit(f'{p}: the replay failed')
        for arm in ARMS:
            fit_state(p, arm, work[p] / f'gate_{arm}.pt')
    r = {'task': TASK_ID, 'driver_sha256': sha256(__file__), 'm168_safe_set_sha256': sha256(m168.__file__), 'cpu': m168.m143.bind().apply87().cpu_record(), 'torch': torch.__version__,
         'fit': m168.FIT, 'hold_out': m168.HOLD, 'steps': m168.GATE_STEPS, 'per_lineage': {}}
    for p in GATED:
        t = at_lineage(p)
        d = t.gate_rows(work[p], t.HOLD)
        S, counts = t.safe_set(d['X'][:, TTI], d['M'], d['A'])
        m = {'start': t.load_own(), **{arm: fit_model(p, arm, work[p] / f'gate_{arm}.pt') for arm in ARMS}}
        meas, g0 = t.gate_measure(m['start'], d, S, counts)
        q = {'start_model_sha256': t.own_model()[1], 'arms': {'start': meas}}
        g = {'start': g0}
        for arm in ARMS:
            q['arms'][arm], g[arm] = t.gate_measure(m[arm], d, S, counts, g0)
            q['arms'][arm]['fit_log'] = fit_state(p, arm, work[p] / f'gate_{arm}.pt')['log']
        zero, x = attach_skip(t.load_own()), torch.as_tensor(d['X'][:8192])
        with torch.no_grad():
            q['skip_zero_identity'] = all(torch.equal(u, v) for u, v in zip(m['start'](x), zero(x))) and bool(np.array_equal(t.greedy(t.skip_policy(t.load_own()), d['X'], d['M']), g0))
        q['counts'] = gate_counts(g0, g[CE], g[SKIP], S, counts)
        q['unsafe_ratio'] = q['arms'][SKIP]['unsafe'] / q['arms'][CE]['unsafe']
        r['per_lineage'][str(p)] = q
    r.update(gate_rule({p: r['per_lineage'][str(p)]['counts'] for p in GATED}))
    r['skip_zero_identity'] = all(q['skip_zero_identity'] for q in r['per_lineage'].values())
    _wj(f, r)
    print(json.dumps({**{k: r[k] for k in ('verdict', 'unsafe_ratio', 'differ_from_ce', 'conditions', 'pooled', 'skip_zero_identity')},
                      'per_lineage': {p: {**q, 'arms': {k: {z: w for z, w in v.items() if z != 'fit_log'} for k, v in q['arms'].items()}} for p, q in r['per_lineage'].items()}}, indent=1))
    return 0


def cmd_export(a):
    """Six policy checkpoints + models.json. Each is loaded again through install_skip_loader and must give the fit code's logits bit for bit."""
    import torch
    g = json.loads((OUT_DIR / 'offline' / 'gate.json').read_text())
    if g['verdict'] != 'PASS' or not g['skip_zero_identity']:
        sys.exit('no export without a gate PASS')
    from native_rl import torch_ppo
    out, x = {}, torch.rand(4096, 612, generator=torch.Generator().manual_seed(169))
    (OUT_DIR / 'models').mkdir(parents=True, exist_ok=True)
    for p in PARENTS:
        at_lineage(p).load_own()                                    # installs the recipe's widened input layer in this process
        install_skip_loader()
        src, h = m168.own_model()
        for arm in ARMS:
            obj, z = torch.load(src, map_location='cpu', weights_only=False), fit_state(p, arm)
            obj = {k: v for k, v in obj.items() if k not in ('optimizer', 'training_state')}
            obj['model'] = flat_state(z['state'], arm)
            f = model_file(p, arm)
            torch.save(obj, f)
            with torch.no_grad():
                same = all(torch.equal(u, v) for u, v in zip(torch_ppo.load_policy(str(f))[0](x), fit_model(p, arm)(x)))
            if not same:
                sys.exit(f'{p} {arm}: the exported policy differs from the fit')
            out[f'{p}_{arm}'] = {'file': str(f.relative_to(OUT_DIR)), 'sha256': sha256(f), 'fit_sha256': sha256(fit_file(p, arm)), 'start_sha256': h, 'steps': z['steps'], 'logits_equal': same}
    _wj(OUT_DIR / 'models' / 'models.json', out)
    print(json.dumps(out, indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('gate-replay')
    for k in ('library', 'resource-path', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s.add_argument('--lineage', type=int, required=True)
    s = sub.add_parser('gate-arm')
    s.add_argument('--work-dir', required=True)
    s.add_argument('--lineage', type=int, required=True)
    s.add_argument('--arm', choices=ARMS, required=True)
    s.add_argument('--steps', type=int, default=m168.GATE_STEPS)
    sub.add_parser('gate').add_argument('--work-dir', required=True)
    sub.add_parser('export')
    a = ap.parse_args(argv)
    return {'gate-replay': cmd_gate_replay, 'gate-arm': cmd_gate_arm, 'gate': cmd_gate, 'export': cmd_export}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
