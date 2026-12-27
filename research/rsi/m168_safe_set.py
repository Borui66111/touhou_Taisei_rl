#!/usr/bin/env python3
"""M168 (LONG, lane B): an extra loss on the SET of safe moves -- TRAINING driver + offline gate (evaluation: m168_safe_eval.py).

Brief claude/taisei-rsi-worker-brief-20261218.md, lane B 3 (supervisor Cycle 122).
H168: an extra loss on the set of safe moves makes the policy ALONE leave predicted hits, be hit less and clear more.

THIN WRAPPER over the pinned M165 driver (m165_own_moves.py 2510b99a..., never edited; through it M163's recipe). ARM = SAFE-215, three lineages: M165's recipe
byte for byte (parent DBT-179 + Adam, indices 180..215, schedule, caps, torch seeds, rollout seeds, own moves executed, the shield's move as the label on
overridden rows). REF = OWN-215 = M165's ARM (no new training here).
THE ONE CHANGE (`install_safe`): on every PPO minibatch  loss += WEIGHT * L_safe,  L_safe = mean over 64 rows of  -log sum_{a in S} pi(a),
  pi  the policy's movement distribution under the wall mask;
  S   the moves that the wall mask allows AND whose stored time to impact (the policy's own inputs x[552:570]) is free for the shield's 30 frames;
  a row counts only if the player is alive, S is not empty and at least one allowed move is not in S (else the loss is constant or undefined);
  the 64 rows are drawn without replacement from the counting rows of the recipe's OWN aux buffer (the label loss's buffer), with an own random stream
  default_rng([p, j, 168]), so every other draw of the process stays the same.
DISCLOSED: the brief calls that buffer "current rollouts + FIFO"; in the recipe (since M61) it is the FIFO of the last 200,000 decisions of COMPLETED phases,
  the rollouts of the running phase enter it when the phase ends. "The same buffer" is kept, so the label loss and the new loss see the same states.

OFFLINE GATE (`gate`, before any training; lineage 48600): replay of OWN-215's committed rollouts, phases 204..215; fit on 204..209, hold out 210..215; start =
OWN-215 + its Adam; 18,816 updates (= 12 phases) per arm, lr and clipping of the recipe:
  ce         the recipe's movement label loss alone;        safe   the same draws + L_safe;
  safe_skip  as safe, plus a zero-initialised linear layer (no bias) from the 18 time-to-impact inputs to the 18 movement logits.
  unsafe share = held-out counting rows whose masked best move is not in S.
  An arm passes iff its unsafe share <= 0.5 x the start's AND <= 0.5 x CE's, and on the held-out counting rows where the start's move was safe it changes
  <= 15 % of the moves. `safe` passes -> ARM. Else `safe_skip` passes -> it becomes the ARM. Neither -> H168 FALSIFIED at the gate. No other weight or size.
Step 0 (`m168-checks`; Intel only, lineage 48600): window 172..179; weight 0 (the whole new path runs, times 0) = M165's committed plumbing phase (index 180,
  S3 Hard, own moves, 25,088 decisions) on every field; the same phase at weight 1: equal up to the first update, all records hold.
Modes: phase / restore (children), gate-replay, gate-arm, gate, m168-checks, m168-train (runner), audit, train-report.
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
PIN165 = '2510b99aeed6895944cf8f4e53896f2475d93f02264442303a60d8f728465bf4'
if hashlib.sha256((HERE / 'm165_own_moves.py').read_bytes()).hexdigest() != PIN165:
    raise SystemExit('M168: the pinned m165_own_moves.py differs')
import m165_own_moves as m165  # noqa: E402  (pinned; its names are rebound by wire168 only, never at import)

m163 = m165.m163
m157, m153, m149, m143, m139 = m163.m157, m163.m153, m163.m149, m163.m143, m163.m139
_wj, read_gz, sha256 = m163._wj, m163.read_gz, m143.sha256
TASK_ID, EXPERIMENT, PREREG_MARK = 'M168', 'E60safeset', 'M168 preregistration'
OUT_DIR = HERE / 'evidence' / 'm168_safe_set_20261218'
RESULTS, PARENTS, START, LO, HI = m163.RESULTS, list(m163.PARENTS), m163.START, m163.LO, m163.HI
SAFE = 'safe'
WEIGHT, BATCH, H_FREE, STREAM = 1.0, 64, 30, 168                    # brief: fixed, no other value is tried
TTI = slice(552, 570)
JOBS = {'checks': 'm168-step0-20261218', 'train': 'm168-train-20261218'}
CTRL_DIR = {p: m165.chain_dir(p) for p in PARENTS}                  # M165's chains (OWN), captured before any rebinding
M165_SMOKE = m165.OUT_DIR / 'checks' / 'train' / 'smoke' / 'm165_own_s3h_of_48600'
M165_CHECKS = m165.OUT_DIR / 'checks' / 'train' / 'checks.json'
M165_ME = list(m165.ME)
LINEAGE, ROLLOUT = m163.IDENTITY_LINEAGE, 512
PLUMBING = {'w0_s3h': (3, 3, 25_088, 0.0), 'w1_s3h': (3, 3, 25_088, WEIGHT)}
CHECKS_STOP = 8 * 25_088 + sum(x[2] for x in PLUMBING.values())     # 250,880
FIT, HOLD = list(range(204, 210)), list(range(210, 216))
ARMS = ('ce', 'safe', 'safe_skip')
GATE_STEPS = 12 * (25_088 // ROLLOUT) * 4 * (ROLLOUT // 64)         # 18,816 minibatch updates = 12 phases
GATE_STOP = 12 * 25_088                                             # 301,056
GATE_RATIO, GATE_DRIFT = 0.5, 0.15
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_SAFE = {'buf': None, 'stats': None}


def cand(p, arm=SAFE):
    if arm != SAFE:
        raise ValueError(arm)
    return f'm168_{arm}_of_{p}'


def chain_dir(p, results=RESULTS):
    return pathlib.Path(results) / JOBS['train'] / f'train-{SAFE}-{p}' / cand(p)


# ------------------------------------------------------------------ pure rules (tested)
def safe_set(tti, masks, alive):
    """(S, counts). tti: (N, 18) stored inputs 1 - t / 60 (0 = no hit within 60 frames); masks: (N, 18) wall mask; alive: (N,)."""
    import numpy as np
    v, m, al = np.asarray(tti, np.float64), np.asarray(masks, bool), np.asarray(alive, bool)
    if v.ndim != 2 or v.shape[1] != 18 or v.shape != m.shape or len(al) != len(v):
        raise ValueError('safe_set: shapes')
    if len(v) and (not np.isfinite(v).all() or v.min() < -1e-6 or v.max() > 1 + 1e-6):
        raise ValueError('safe_set: time-to-impact input out of range')
    free = (v <= 1e-6) | (np.rint(60 * (1 - v)) > H_FREE)
    S = free & m
    return S, al & S.any(1) & (m & ~S).any(1)


def slow_safe_set(x, mask, alive):
    """One row through the shield's own pinned decoder (no shared code with safe_set): (S as a list of moves, counts)."""
    import tti_shield
    t = tti_shield.predicted_first_hit(x)
    allowed = [a for a in range(18) if mask[a]]
    S = [a for a in allowed if t[a] is None or t[a] > H_FREE]
    return S, bool(alive) and 0 < len(S) < len(allowed)


def safe_loss(masked_logits, S):
    """Mean over the rows of -log sum_{a in S} pi(a); masked_logits carry -inf on forbidden moves, S is a subset of the allowed ones."""
    import torch
    inside = masked_logits.masked_fill(~S, -torch.inf)
    return (torch.logsumexp(masked_logits, 1) - torch.logsumexp(inside, 1)).mean()


def safe_factory(X, M, S, counts, rng, weight, batch=BATCH):
    """aux_loss_fn(model) -> (weight * L_safe, stats) on `batch` counting rows of the buffer, own RNG only."""
    import numpy as np
    import torch
    from native_rl.ppo_v2 import apply_movement_mask
    rows = np.flatnonzero(counts)

    def fn(model):
        if len(rows) < batch:
            raise RuntimeError(f'only {len(rows)} counting rows in the buffer (fail closed)')
        ix = rng.choice(rows, size=batch, replace=False)
        st = torch.as_tensor(S[ix])
        lg = apply_movement_mask(model(torch.as_tensor(X[ix]))[0], M[ix].tolist())
        loss = safe_loss(lg, st)
        bad = float((~st[torch.arange(len(ix)), lg.argmax(1)]).float().mean())
        return weight * loss, {'safe_n': int(len(ix)), 'safe_loss': float(loss.detach()), 'safe_unsafe_share': bad}
    return fn


def add_losses(first, second):
    def fn(model):
        a, sa = first(model)
        b, sb = second(model)
        return (b if a is None else a + b), {**(sa or {}), **sb}
    return fn


def rows_agree(S, counts, rows, steps):
    """Pure. S against the shield's own decision on every row: the drawn move is outside S with S not empty <=> the shield overrode it with a free move;
    S empty and the drawn move in danger <=> fallback. rows = M106's [drawn, executed, over, t_chosen, t_new, fallback, ...]."""
    bad = 0
    for i, (r, s) in enumerate(zip(rows, steps)):
        drawn_in, any_free = bool(S[i][int(r[0])]), bool(S[i].any())
        danger = r[3] is not None and int(r[3]) <= H_FREE
        bad += int(drawn_in == danger or bool(r[5]) != (danger and not any_free) or (danger and any_free and not (r[2] and S[i][int(r[1])])))
        bad += int(bool(counts[i]) and not s['alive'])
    return {'rows': len(rows), 'mismatches': bad, 'ok': bad == 0 and len(rows) == len(steps) == len(S) == len(counts)}


def share(moves, S, counts):
    """Unsafe share: counting rows whose move is not in S."""
    import numpy as np
    n = int(np.sum(counts))
    return float((~S[np.arange(len(S)), moves])[counts].sum() / n) if n else None


def drift(start, moves, S, counts):
    """Of the counting rows where the start's move was in S: the share whose move changed."""
    import numpy as np
    k = counts & S[np.arange(len(S)), start]
    return float((moves[k] != start[k]).mean())


def gate_rule(r):
    """r = {'start': {'unsafe'}, 'ce': ..., 'safe': {'unsafe', 'drift'}, 'safe_skip': ...}."""
    def ok(a):
        c = {'half_of_start': r[a]['unsafe'] <= GATE_RATIO * r['start']['unsafe'], 'half_of_ce': r[a]['unsafe'] <= GATE_RATIO * r['ce']['unsafe'],
             'drift': r[a]['drift'] <= GATE_DRIFT}
        return dict(c, passes=all(c.values()))
    c = {a: ok(a) for a in ('safe', 'safe_skip')}
    arm = next((a for a in ('safe', 'safe_skip') if c[a]['passes']), None)
    return {'conditions': c, 'arm': arm, 'verdict': 'PASS' if arm else 'FALSIFIED', 'thresholds': {'ratio': GATE_RATIO, 'drift': GATE_DRIFT}}


def without_safe(stats):
    """Update statistics without the new loss's own entries."""
    return [{k: ({a: b for a, b in v.items() if not a.startswith('safe_')} if isinstance(v, dict) else v) for k, v in s.items()} for s in stats]


def train_part_ok(r):
    i, w = r.get('identity') or {}, (r.get('plumbing') or {})
    return bool((r.get('window_172_179') or {}).get('ok') and r.get('same_vendor') is True and sorted(w) == sorted(PLUMBING)
                and all(x.get('pass') is True and x['own'].get('ok') is True and x['safe'].get('ok') is True and x['safe'].get('weight') == PLUMBING[k][3] for k, x in w.items())
                and bool(i) and all(v is True for v in i.values()) and (r.get('prefix') or {}).get('ok') is True)


def checks_passed(out_dir=None):
    """Step 0 = gate/gate.json (PASS with the arm this driver trains), checks/train (this file) and checks/eval (m168_safe_eval.py)."""
    d = pathlib.Path(out_dir or OUT_DIR)
    f = [d / 'gate' / 'gate.json', d / 'checks' / 'train' / 'checks.json', d / 'checks' / 'eval' / 'checks.json']
    if not all(x.exists() for x in f):
        return False
    g, t, e = (json.loads(x.read_text()) for x in f)
    return bool(g.get('verdict') == 'PASS' and g.get('arm') == SAFE and train_part_ok(t) and e.get('pass') is True)


# ------------------------------------------------------------------ wiring
def wire168(seg=2):
    """M163's module under M168's names, then its own wiring; M165's child functions call this one."""
    for k, v in dict(TASK_ID=TASK_ID, EXPERIMENT=EXPERIMENT, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, DBS=SAFE, JOBS=dict(JOBS), ME=list(ME), cand=cand,
                     checks_passed=checks_passed, PLUMBING=((0, 0, 0),) + tuple(x[:3] for x in PLUMBING.values())).items():
        if not hasattr(m163, k):
            raise SystemExit(f'm163 has no {k}')
        setattr(m163, k, v)
    m165.wire165 = wire168
    if m163.chain_dir(PARENTS[0]) != chain_dir(PARENTS[0]):
        raise SystemExit('M168: unexpected chain directory')
    return m163.wire(seg)


# ------------------------------------------------------------------ children
def buffer_alive(p, j, cdir, work, n):
    """Alive flag (pre-step state) and movement label of the recipe's aux buffer at phase j, from the committed steps logs of the same slices."""
    import numpy as np
    import m61_stage3_ppo as m61
    sizes = [len(np.load(pathlib.Path(work) / f'phase{i}.Y.npy', mmap_mode='r')) for i in range(j)]
    al, y, parts = [], [], m61.buffer_plan(sizes)
    for i, s0, s1 in parts:
        d = m163.segment_dir(p, 1) if i < LO else pathlib.Path(cdir)
        steps = read_gz(d / 'steps' / f'phase{i}.steps.jsonl.gz')[s0:s1]
        al += [bool(s['alive']) for s in steps]
        y += [int(s['v31']) for s in steps]
    if len(al) != n:
        raise RuntimeError(f'aux buffer {n} rows, steps logs {len(al)} (fail closed)')
    return np.asarray(al, bool), np.asarray(y, np.int64), [list(x) for x in parts]


def install_safe(weight, real, arm, p, j, work, cdir):
    """Around M106's install106 (real): capture the recipe's aux buffer, add WEIGHT * L_safe inside M106's own train wrapper, the phase record."""
    import numpy as np
    import e17_ppo_aux_oracle as e17
    import m67_v4_demo_ppo as m67
    from native_rl import torch_ppo
    factory, train0, info = e17.aux_loss_factory, torch_ppo.train, {'weight': weight}

    def capture(buf, rng, **kw):
        if _SAFE['buf'] is not None:
            raise RuntimeError('two aux buffers in one phase (fail closed)')
        _SAFE['buf'] = buf
        return factory(buf, rng, **kw)
    e17.aux_loss_factory = capture

    def train(cfg, **kw):
        b = _SAFE['buf']
        if b is None or kw.get('aux_loss_fn') is None:
            raise RuntimeError('no aux buffer (fail closed)')
        al, y, parts = buffer_alive(p, j, cdir, work, len(b))
        if not np.array_equal(y, b.Y):
            raise RuntimeError('aux buffer and steps logs are not the same rows (fail closed)')
        S, counts = safe_set(b.X[:, TTI], b.M, al)
        slow = [slow_safe_set(b.X[i], b.M[i], al[i]) for i in range(len(b))]
        bad = sum(1 for i, (s, c) in enumerate(slow) if s != np.flatnonzero(S[i]).tolist() or c != bool(counts[i]))
        info.update(buffer=len(b), buffer_parts=parts, buffer_counting=int(counts.sum()), buffer_mismatches_with_the_shields_decoder=bad,
                    buffer_mean_safe_moves=float(S[counts].sum(1).mean()))
        if bad:
            raise RuntimeError(f'{bad} rows of S differ from the shield\'s decoder (fail closed)')
        kw['aux_loss_fn'] = add_losses(kw['aux_loss_fn'], safe_factory(b.X, b.M, S, counts, np.random.default_rng([p, j, STREAM]), weight))
        return train0(cfg, **kw)
    torch_ppo.train = train                                         # M106's wrapper calls it with the recipe's two aux losses already combined
    out = real(arm, p, j, work, cdir)

    def finish():
        import torch
        w = pathlib.Path(work)
        steps, rows = read_gz(pathlib.Path(cdir) / 'steps' / f'phase{j}.steps.jsonl.gz'), m157._rows_of(cdir, j)
        X, M = np.load(w / f'phase{j}.X.npy'), np.load(w / f'phase{j}.M.npy')
        al = np.asarray([bool(s['alive']) for s in steps])
        S, counts = safe_set(X[:, TTI], M, al)
        agree = rows_agree(S, counts, rows, steps)
        model, _ = torch_ppo.load_policy(str(w / f'model_phase{j - 1}.pt'), 'cpu')      # the policy this phase started from
        g = greedy(model, X, M)
        stats = m149.update_stats(w / f'train_phase{j}.jsonl', None)
        n_up = sum(int((s.get('aux') or {}).get('minibatches', 0)) for s in stats)
        r = dict(info, rows=len(steps), counting=int(counts.sum()), alive=int(al.sum()), shield_agreement=agree, drawn_unsafe_share=share(np.asarray(
            [int(r[0]) for r in rows]), S, counts), greedy_unsafe_share=share(g, S, counts), minibatches=n_up, updates=len(stats),
            loss_mean=float(np.mean([s['aux']['safe_loss'] for s in stats])), safe_n=sorted({s['aux']['safe_n'] for s in stats}))
        r['ok'] = bool(agree['ok'] and r['buffer_mismatches_with_the_shields_decoder'] == 0 and r['safe_n'] == [BATCH] and n_up == 32 * len(stats)
                       and len(stats) == len(steps) // ROLLOUT)
        d = pathlib.Path(cdir) / 'safe'
        d.mkdir(parents=True, exist_ok=True)
        (d / f'phase{j}.json').write_text(json.dumps(r, sort_keys=True) + '\n')
        if not r['ok']:
            (w / f'state_phase{j}.json').unlink(missing_ok=True)    # the chain sees a failed phase
    m67.EXIT_HOOKS.append(finish)                                   # after M106's own finish, which writes the rows
    return out


def cmd_phase(argv):
    """One M168 phase (180..215, weight 1, after the preregistration) or a step-0 plumbing phase (--weight 0 | 1)."""
    argv, w = list(argv), WEIGHT
    if '--weight' in argv:
        k = argv.index('--weight')
        w = float(argv[k + 1])
        del argv[k:k + 2]
        if w not in (0.0, WEIGHT) or '--smoke-stage' not in argv:
            sys.exit('--weight 0 | 1: step-0 plumbing phases only')
    j, cdir = int(argv[argv.index('--phase') + 1]), pathlib.Path(argv[argv.index('--cdir') + 1])
    if '--moves' in argv or '--identity' in argv or not LO <= j <= HI:
        sys.exit('M168 trains indices 180..215 of the three lineages, own moves executed')
    if (cdir / 'safe' / f'phase{j}.json').exists():
        sys.exit('phase already recorded')
    wire168(2)
    m106 = m139.m106mod()
    real = m106.install106
    m106.install106 = lambda arm, pp, jj, ww, cd: install_safe(w, real, arm, pp, jj, ww, cd)         # M165's and M163's children wrap around this one
    return m165.cmd_phase(argv)


def cmd_restore(argv, audit=False):
    wire168(2)
    return m163.cmd_restore(argv, audit=audit)


# ------------------------------------------------------------------ offline gate
def greedy(model, X, M, chunk=8192):
    """Masked best move of every row."""
    import numpy as np
    import torch
    from native_rl.ppo_v2 import apply_movement_mask
    out = []
    with torch.no_grad():
        for i in range(0, len(X), chunk):
            out.append(apply_movement_mask(model(torch.as_tensor(X[i:i + chunk]))[0], torch.as_tensor(M[i:i + chunk])).argmax(1).numpy())
    return np.concatenate(out)


def skip_policy(base):
    """base + a zero-initialised linear layer from the 18 time-to-impact inputs to the 18 movement logits."""
    import torch

    class Skip(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net, self.skip = base, torch.nn.Linear(18, 18, bias=False)
            torch.nn.init.zeros_(self.skip.weight)

        def forward(self, x):
            lg, sk, v = self.net(x)
            return lg + self.skip(x[:, TTI]), sk, v
    return Skip()


def gate_rows(work, phases):
    """X, M, Y, alive, override, phase index of replayed phases (gate-replay's outputs) and their committed logs."""
    import numpy as np
    c, z = CTRL_DIR[LINEAGE], {k: [] for k in 'XMYAOP'}
    for i in phases:
        for k in 'XMY':
            z[k].append(np.load(pathlib.Path(work) / f'phase{i}.{k}.npy'))
        steps, rows = read_gz(c / 'steps' / f'phase{i}.steps.jsonl.gz'), read_gz(c / 'skill' / f'phase{i}.rows.jsonl.gz')
        z['A'].append(np.asarray([bool(s['alive']) for s in steps]))
        z['O'].append(np.asarray([bool(r[2]) for r in rows]))
        z['P'].append(np.full(len(steps), i))
        S, counts = safe_set(z['X'][-1][:, TTI], z['M'][-1], z['A'][-1])
        if not rows_agree(S, counts, rows, steps)['ok']:
            sys.exit(f'phase {i}: S disagrees with the shield rows')
    return {k: np.concatenate(v) for k, v in z.items()}


def gate_measure(model, d, S, counts, start=None):
    import numpy as np
    import torch
    from native_rl.ppo_v2 import apply_movement_mask
    g = greedy(model, d['X'], d['M'])
    start = g if start is None else start
    ix = np.flatnonzero(counts)
    with torch.no_grad():
        lg = apply_movement_mask(model(torch.as_tensor(d['X'][ix]))[0], torch.as_tensor(d['M'][ix]))
        mass = float((torch.softmax(lg, 1) * torch.as_tensor(~S[ix])).sum(1).mean())
        loss = float(safe_loss(lg, torch.as_tensor(S[ix])))
        ent = float(torch.distributions.Categorical(logits=lg).entropy().mean())
    al, same = d['A'], lambda m: np.where(m == 9, 0, m)             # 0 and 9 are both "stay" (QA-12)
    sd = {int(i): m149.scale_sd(int(i)) for i in np.unique(d['P'])}
    key = np.asarray([f's{sd[int(i)][0]}d{sd[int(i)][1]}' for i in d['P']])
    k = counts & S[np.arange(len(S)), start]
    return {'unsafe': share(g, S, counts), 'drift': drift(start, g, S, counts), 'counting': int(counts.sum()), 'rows': len(g), 'unsafe_probability_mass': mass, 'loss_safe': loss,
            'entropy_counting': ent, 'drift_stay_merged': float((same(g)[k] != same(start)[k]).mean()), 'changed_all_alive': float((g != start)[al].mean()),
            'changed_alive_not_counting': float((g != start)[al & ~counts].mean()), 'label_accuracy_alive': float((g == d['Y'])[al].mean()),
            'label_accuracy_overridden': float((g == d['Y'])[al & d['O']].mean()), 'unsafe_by_stage': {q: share(g[key == q], S[key == q], counts[key == q]) for q in sorted(set(key))}}, g


def cmd_gate_replay(a):
    """M165's own pinned audit child on phases 204..215 of OWN-48600: digest-checked, inputs recomputed independently on every row."""
    m81 = __import__('m81_tti_shield')
    out, work = OUT_DIR / 'gate', pathlib.Path(a.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    def one(i):
        o = work / f'phase{i}'
        if (work / f'phase{i}.swept.json').exists():
            return
        rc, wall = m81._run(M165_ME + ['restore', '--audit', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(LINEAGE), '--phase', str(i),
                                       '--out', str(o)], f'{o}.log')
        print(i, rc, wall, flush=True)
        if rc:
            raise RuntimeError(f'phase {i} rc {rc}')
    errs = m81.pool_run([lambda i=i: one(i) for i in FIT + HOLD], a.nproc)
    r = {'lineage': LINEAGE, 'phases': FIT + HOLD, 'decisions': GATE_STOP, 'library_sha256': sha256(a.library), 'errors': [str(e) for e in errs], 'per_phase': {}}
    for i in FIT + HOLD if not errs else []:
        s, x = (json.loads((work / f'phase{i}.{k}.json').read_text()) for k in ('summary', 'swept'))
        t = json.loads((CTRL_DIR[LINEAGE] / 'swept' / f'phase{i}.json').read_text())
        r['per_phase'][str(i)] = {'digest_mismatches': s['digest_mismatches'], 'inputs_equal': x['inputs_sha256'] == t['inputs_sha256'], 'tti_equal': x['tti_sha256'] == t['tti_sha256'],
                                  'independent_mismatches': x['independent_mismatches'], 'features_sha256': s['features_sha256'], 'masks_sha256': s['masks_sha256']}
    r['ok'] = len(r['per_phase']) == 12 and all(v['digest_mismatches'] == 0 and v['inputs_equal'] and v['tti_equal'] and v['independent_mismatches'] == 0
                                                for v in r['per_phase'].values())
    _wj(out / 'replay.json', r)
    print(json.dumps({k: r[k] for k in ('ok', 'errors', 'decisions')}))
    return 0 if r['ok'] else 1


def own_model():
    f = CTRL_DIR[LINEAGE] / 'cp1_model_phase215.pt'
    h = m149._gated_sha(f, 215)
    if h is None or sha256(f) != h:
        sys.exit('OWN-215 model gate failed')
    return f, h


def load_own():
    """OWN-215 with the recipe's widened input layer (m61._install patches the loader in this process)."""
    import m61_stage3_ppo as m61
    from native_rl import torch_ppo
    m61._install()
    return torch_ppo.load_policy(str(own_model()[0]), 'cpu')[0]


def cmd_gate_arm(a):
    import numpy as np
    import torch
    import e17_ppo_aux_oracle as e17
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    f, h = own_model()
    model = load_own()
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=m143.bind().apply87().m61.LR)
    torch_ppo._restore_init_optimizer(opt, str(f), opt.param_groups[0]['lr'])
    d = gate_rows(a.work_dir, FIT)
    S, counts = safe_set(d['X'][:, TTI], d['M'], d['A'])
    buf = e17.AuxBuffer(cap=len(d['Y']))
    buf.add(np.arange(len(d['Y'])), d['X'], d['M'], d['Y'])
    if a.arm == 'safe_skip':
        model = skip_policy(model)
        opt.add_param_group({'params': list(model.skip.parameters())})
    fn = e17.aux_loss_factory(buf, np.random.default_rng([LINEAGE, STREAM, 0]))
    if a.arm != 'ce':
        fn = add_losses(fn, safe_factory(d['X'], d['M'], S, counts, np.random.default_rng([LINEAGE, STREAM, 1]), WEIGHT))
    log, every = [], GATE_STEPS // 12
    acc = []
    for n in range(1, a.steps + 1):
        loss, st = fn(model)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        acc.append([st.get('loss'), st.get('safe_loss'), float(norm)])
        if n % every == 0:
            log.append({'step': n, **{k: float(np.mean([x[i] for x in acc if x[i] is not None])) if any(x[i] is not None for x in acc) else None
                                      for i, k in enumerate(('label_loss', 'safe_loss', 'grad_norm_preclip'))}})
            acc = []
            print(json.dumps(log[-1]), flush=True)
    o = pathlib.Path(a.work_dir) / f'gate_{a.arm}.pt'
    torch.save({'state': model.state_dict(), 'arm': a.arm, 'steps': a.steps, 'log': log, 'start_sha256': h, 'fit_rows': len(d['Y']), 'fit_counting': int(counts.sum()),
                'lr': opt.param_groups[0]['lr'], 'adam_restored': True}, o)
    return 0


def cmd_gate(a):
    """Held-out phases are read here for the first time, once, after the three fits are finished."""
    import numpy as np
    import torch
    m75 = m143.bind().apply87()
    out, f = OUT_DIR / 'gate', own_model()
    if (out / 'gate.json').exists():
        sys.exit('the gate has been read')
    if not json.loads((out / 'replay.json').read_text())['ok']:
        sys.exit('the replay failed')
    d = gate_rows(a.work_dir, HOLD)
    S, counts = safe_set(d['X'][:, TTI], d['M'], d['A'])
    r = {'task': TASK_ID, 'driver_sha256': sha256(__file__), 'start_model_sha256': f[1], 'cpu': m75.cpu_record(), 'torch': torch.__version__, 'lineage': LINEAGE, 'fit': FIT, 'hold_out': HOLD,
         'steps': GATE_STEPS, 'held_out_alive': int(d['A'].sum()), 'held_out_counting': int(counts.sum()), 'arms': {}}
    base = load_own()
    r['arms']['start'], g0 = gate_measure(base, d, S, counts)
    zero = skip_policy(load_own())
    r['skip_zero_identity'] = bool(np.array_equal(greedy(zero, d['X'], d['M']), g0))
    for arm in ARMS:
        z = torch.load(pathlib.Path(a.work_dir) / f'gate_{arm}.pt', weights_only=False)
        if z['steps'] != GATE_STEPS or z['start_sha256'] != f[1] or z['arm'] != arm:
            sys.exit(f'{arm}: unfinished or foreign fit')
        model = skip_policy(load_own()) if arm == 'safe_skip' else load_own()
        model.load_state_dict(z['state'])
        r['arms'][arm], _ = gate_measure(model, d, S, counts, g0)
        r['arms'][arm].update(fit_log=z['log'], fit_rows=z['fit_rows'], fit_counting=z['fit_counting'])
    r.update(gate_rule(r['arms']))
    _wj(out / 'gate.json', r)
    print(json.dumps({**{k: r[k] for k in ('verdict', 'arm', 'conditions', 'held_out_counting', 'skip_zero_identity')},
                      'arms': {k: {q: w for q, w in v.items() if q != 'fit_log'} for k, v in r['arms'].items()}}, indent=1))
    return 0


# ------------------------------------------------------------------ step 0, training part
def cmd_checks(a):
    wire168(2)
    m75 = m143.bind().apply87()
    m67, vendor, p = m75.m67, m149.vendor_of(m75.cpu_record()['model_name']), LINEAGE
    theirs = json.loads(M165_CHECKS.read_text())
    if vendor != m163.IDENTITY_VENDOR or m149.vendor_of(theirs['cpu']['model_name']) != vendor:
        sys.exit(f'like for like needs {m163.IDENTITY_VENDOR}: {vendor}, {theirs["cpu"]}')
    out = pathlib.Path(a.out_dir) / 'checks' / 'train'
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, min(int(a.hard_stop), CHECKS_STOP))
    bud.write()
    R = m75.Run(a)
    rec = {'task': TASK_ID, 'part': 'train', 'cpu': m75.cpu_record(), 'lineage': p, 'm165_plumbing_cpu': theirs['cpu'], 'same_vendor': True,
           'parent_gates': {str(q): m163.parent_model(q, 2)[1] for q in PARENTS}, 'library_sha256': sha256(a.library),
           'pins': dict(m163.PINS, **m157.PINS, **{'m163_teach_both.py': m165.PIN163, 'm165_own_moves.py': PIN165}, **{f: sha256(HERE / f) for f in m149.PIN_FILES}),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')}}

    def done(ok, why=None):
        rec.update({'pass': bool(ok), 'driver_sha256': sha256(__file__)}, **({'failed': why} if why else {}))
        rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
        _wj(out / 'checks.json', rec)
        print(json.dumps({k: rec.get(k) for k in ('pass', 'failed', 'decisions', 'identity', 'prefix', 'report')}, indent=1, default=str))
        return 0 if ok else 1
    names = {k: f'm168_{k}_of_{p}' for k in PLUMBING}
    ws = m143.prepare143(a, R, bud, p, rec, list(names.values()))
    rec['window_172_179'] = rec.pop('window', None)
    if ws is None:
        return done(False, 'window restore 172..179 failed')
    keys, w = ('features_sha256', 'masks_sha256', 'labels_sha256', 'digest_mismatches', 'states'), rec['window_172_179']
    w['equal_to_m165'] = all({x: w['summaries'][i][x] for x in keys} == {x: theirs['window_172_179']['summaries'][i][x] for x in keys} for i in w['summaries'])
    w['ok'] = bool(w['ok'] and w['equal_to_m165'])
    m114, rc = m143.wire114(SAFE), {}

    def one(k):
        s, d, n, weight = PLUMBING[k]
        cmd = m114._phase_cmd(a, p, LO, ws[names[k]], out / 'smoke' / names[k], SAFE, ['--smoke-stage', str(s), '--smoke-difficulty', str(d), '--smoke-steps', str(n),
                                                                                      '--smoke-warmup', '0', '--weight', str(weight)])
        rc[k] = R.job(bud, names[k], n, cmd, str(out / f'{names[k]}.log'), 0)[0]
    m75._threads([(one, (k,)) for k in PLUMBING])
    rec['plumbing'] = {}
    for k, (s, d, n, _) in PLUMBING.items():
        c = out / 'smoke' / names[k]
        if rc[k] != 0:
            rec['plumbing'][k] = {'rc': rc[k], 'pass': False}
            continue
        x = rec['plumbing'][k] = m163.plumbing_result(c, s, d, n)
        x.update(own=json.loads((c / 'own' / f'phase{LO}.json').read_text()), safe=json.loads((c / 'safe' / f'phase{LO}.json').read_text()), driver_sha256=sha256(__file__))
    if any(v != 0 for v in rc.values()):
        return done(False, f'plumbing rc {rc}')
    c = {k: out / 'smoke' / names[k] for k in PLUMBING}
    u, v = m165.phase_files(c['w0_s3h'], LO), m165.phase_files(M165_SMOKE, LO)
    u['update_stats'], v['update_stats'] = without_safe(u['update_stats']), without_safe(v['update_stats'])
    rec['identity'] = {k: u[k] == v[k] for k in v}
    rec['identity']['own_record'] = json.loads((c['w0_s3h'] / 'own' / f'phase{LO}.json').read_text()) == json.loads((M165_SMOKE / 'own' / f'phase{LO}.json').read_text())
    rec['prefix'] = first_rollout(m165.steps_rows(c['w1_s3h'], LO), m165.steps_rows(M165_SMOKE, LO))
    rec['report'] = {k: {**m165.stats_of(c[k], LO), **{q: rec['plumbing'][k]['safe'][q] for q in ('drawn_unsafe_share', 'greedy_unsafe_share', 'loss_mean', 'counting')}} for k in PLUMBING}
    return done(train_part_ok(rec))


def first_rollout(mine, theirs):
    """Pure. Equal through the first rollout (512 decisions, played before the first update), and different somewhere later."""
    (sa, ra), (sb, rb) = mine, theirs
    d = next((i for i, (x, y) in enumerate(zip(sa, sb)) if x != y), None)
    ok = sa[:ROLLOUT] == sb[:ROLLOUT] and ra[:ROLLOUT] == rb[:ROLLOUT]
    return {'first_rollout_equal': ok, 'first_difference': d, 'ok': bool(ok and d is not None and d >= ROLLOUT)}


# ------------------------------------------------------------------ worker side
def prefix_vs_ctrl(p, results=RESULTS):
    """Phase 180 against OWN's: equal through the first rollout (same CPU vendor only; else reported)."""
    c = chain_dir(p, results)
    cpu = [json.loads((d.parent / 'runner_job.json').read_text())['cpu']['model_name'] for d in (c, CTRL_DIR[p])]
    same = m149.vendor_of(cpu[0]) == m149.vendor_of(cpu[1])
    r = first_rollout(m165.steps_rows(c, LO), m165.steps_rows(CTRL_DIR[p], LO))
    return dict(r, cpu=cpu, same_vendor=same, ok=r['ok'] if same else None)


def blocks12(per_phase):
    """Pure. {phase: value dict} -> the three blocks of 12 phases."""
    return {f'{lo}-{lo + 11}': [per_phase[str(j)] for j in range(lo, lo + 12) if str(j) in per_phase] for lo in (LO, LO + 12, LO + 24)}


def train_integrity(results=RESULTS):
    """M163's own integrity report on this chain + M165's own-move record + the safe-set record of every phase + phase 180 against OWN's; rollout statistics."""
    wire168(2)
    t = m163.train_integrity(results)
    n = HI - LO + 1
    for p in PARENTS:
        r, c = t['per_lineage'][str(p)], chain_dir(p, results)
        rec = {k: {str(j): json.loads((c / k / f'phase{j}.json').read_text()) for j in range(LO, HI + 1) if (c / k / f'phase{j}.json').exists()} for k in ('own', 'safe')}
        r['own'], r['own_ok'] = rec['own'], len(rec['own']) == n and all(x['ok'] and x['moves'] == m165.OWN for x in rec['own'].values())
        r['safe'], r['safe_ok'] = rec['safe'], len(rec['safe']) == n and all(x['ok'] and x['weight'] == WEIGHT for x in rec['safe'].values())
        r['prefix_vs_own'] = prefix_vs_ctrl(p, results)
        r['rollouts'] = {k: {str(j): m165.stats_of(d, j) for j in range(LO, HI + 1)} for k, d in ((SAFE, c), ('own', CTRL_DIR[p]))}
        r['pass'] = bool(r['pass'] and r['own_ok'] and r['safe_ok'] and r['prefix_vs_own']['ok'] is not False)
    per = t['per_lineage']
    t['rollouts_by_12_phases'] = {k: {b: m165.pool([x for p in PARENTS for x in blocks12(per[str(p)]['rollouts'][k])[b]]) for b in blocks12({})} for k in (SAFE, 'own')}
    t['unsafe_by_12_phases'] = {b: {q: sum(x[q] * x['counting'] for p in PARENTS for x in blocks12(per[str(p)]['safe'])[b]) / sum(
        x['counting'] for p in PARENTS for x in blocks12(per[str(p)]['safe'])[b]) for q in ('drawn_unsafe_share', 'greedy_unsafe_share')} for b in blocks12({})}
    ctrl = {str(p): m149.progress(CTRL_DIR[p], 2) for p in PARENTS}
    t['entropy_by_12_phases'] = {k: {b: sum(x['entropy'] for p in PARENTS for x in blocks12(s[str(p)])[b]) / (12 * len(PARENTS)) for b in blocks12({})}
                                 for k, s in ((SAFE, {q: per[q]['progress'] for q in per}), ('own', ctrl))}
    t['pass'] = all(r['pass'] for r in per.values())
    return t


def dataset_card(results=RESULTS):
    wire168(2)
    c = m163.dataset_card(results)
    c.update(name='M168 SAFE continuation training rollouts and labels (M165\'s recipe plus a loss on the set of safe moves)', task=TASK_ID, arm=SAFE, created_by='lane B worker',
             source='GitHub-hosted runner jobs ' + JOBS['train'], executed_moves='the move drawn from the policy\'s masked distribution on every decision (as M165)',
             extra_loss='1.0 x mean of -log sum_{a in S} pi(a) on 64 counting rows of the aux buffer; S from the stored inputs x[552:570] and the wall mask (free for 30 frames)',
             seeds_note='the same rollout seeds and torch seeds as M163 / M165 on purpose (matched control OWN-215)',
             excluded='dev 42152-42167, the sealed range, evaluation 175340-175435 and 182416-182495, pipelines 187550-187559')
    c['labels']['movement'] = 'v3.1 (Stage 3) / v3-m3 (Stages 2, 4, 5, 6), replaced by the shield\'s move wherever the shield WOULD have overridden the played move'
    c['labels']['skill'] += '; the M98 trigger is computed for the shield\'s best move, which is not the move played on overridden decisions'
    return c


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    audit = '--audit' in argv
    argv = [x for x in argv if x != '--audit']
    if argv and argv[0] == 'phase':
        return cmd_phase(argv)
    if argv and argv[0] == 'restore':
        return cmd_restore(argv, audit=audit)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m168-checks', 'm168-train'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=m149.TRAIN_JOB_STOP)
        s.add_argument('--wall-limit-s', type=float, default=m143.JOB_WALL_S)
        if name == 'm168-train':
            s.add_argument('--parent', required=True)
            s.add_argument('--arm', choices=[SAFE], default=SAFE)
    for name in ('gate-replay', 'audit'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    for name in ('gate-arm', 'gate'):
        s = sub.add_parser(name)
        s.add_argument('--work-dir', required=True)
        if name == 'gate-arm':
            s.add_argument('--arm', choices=ARMS, required=True)
            s.add_argument('--steps', type=int, default=GATE_STEPS)
    sub.add_parser('train-report')
    a = ap.parse_args(argv)
    if a.mode in ('gate-replay', 'gate-arm', 'gate', 'm168-checks'):
        return {'gate-replay': cmd_gate_replay, 'gate-arm': cmd_gate_arm, 'gate': cmd_gate, 'm168-checks': cmd_checks}[a.mode](a)
    if a.mode == 'm168-train':
        if a.hard_stop > m149.TRAIN_JOB_STOP:
            sys.exit('per-job hard stop above the line')
        wire168(2)
        return m143.cmd_train(a)
    if a.mode == 'audit':
        wire168(2)
        return m157.cmd_audit(a)
    r = train_integrity()
    _wj(OUT_DIR / 'train' / 'train.json', r)
    _wj(OUT_DIR / 'train' / 'DATASET_CARD.json', dataset_card())
    print(json.dumps({'pass': r['pass'], 'decisions': r['decisions'], **{k: r[k] for k in ('rollouts_by_12_phases', 'unsafe_by_12_phases', 'entropy_by_12_phases')},
                      'per_lineage': {p: {**{k: v for k, v in x.items() if isinstance(v, (bool, int, float, str))}, 'audit': x['audit'], 'prefix': x['prefix_vs_own']}
                                      for p, x in r['per_lineage'].items()}}, indent=1))
    return 0 if r['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
