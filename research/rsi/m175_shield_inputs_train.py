#!/usr/bin/env python3
"""M175 (LONG, lane B): the final shield's hit times as extra policy inputs, learned in closed loop -- TRAINING driver (CP1; CP2 games later, own driver).

Brief claude/taisei-rsi-worker-brief-20261218-e.md, lane B 4 (supervisor Cycle 131).
H175: M169's recipe (own moves executed, final shield labels, L_safe 1.0, skip layer trained) run from SAFE-215 WITH M172's new inputs (the final stack's
shield first-hit frames per held move) makes a policy SAFE-L-251 that clears more, alone, than lane A's M174 SAFE-251 (same start, same recipe, same phase
count, old inputs). Single switch = the inputs; M174 is the paid control.

THIN WRAPPER over lane A's pinned M174 training driver (m174_second_round.py 5002a6a7..., never edited; through it M169's training child, M168, M165, M163,
M149, M143 and the recipe's phase process) and lane A's pinned M172 module (m172_shield_inputs.py 17376711..., never edited: `Final`, `encoded`,
`reset_rows`). M174's globals are REBOUND to M175's names (`rebind175`, then M174's own `rebind174`), so the phase child is M169's child as M174 runs it,
with THREE read-only-or-additive patches installed in every child process:
  1. INPUTS (`install_append`, after M157's swept wrapper): the TSKILL3 block keeps its 66 values (x[546:612], swept inputs at x[552:570] exactly as M169)
     and gains 18 values = m172.encoded(m172.Final().first(snapshot)) -> the observation has 630 entries. Final's three histories restart whenever the
     snapshot frame goes back (an episode start; checked against the steps log on every phase).
  2. POLICY (`install_model`): the policy object gains `add_in`, a Linear(18 -> 128, no bias) added to the first layer's pre-activation, ZERO-INITIALISED,
     registered after the skip layer (last parameter, index 12). On a zero add_in the movement / skill logits and the value are those of the 612-input
     network bit for bit. A checkpoint without add_in (SAFE-215) is read as add_in = 0 with a zero Adam state (step 0) for it; every other parameter keeps
     its exact Adam state. Checkpoints are written with input_dim 630 and add_in.
  3. RECORDS (phase child only): per phase <cdir>/inputs175/phase<j>.json -- calls = M157's swept calls, resets = the steps log's episode starts, the
     stored X[:, 612:630] = encoded(Final's frames) on every row, Final's cost per call, add_in before / after (finite, moved, Adam state carried), and the
     killer (m155_contact_check.killer) of every alive -> not-alive step of the rollouts. Any failure deletes the phase's state file (the chain stops).
Everything else is M174's: start SAFE-215 (pinned shas), indices 216..251, window 208..215 of SAFE-215's chain (digest-checked replay; the restore child
computes the 18 new inputs on the replayed states), schedule, caps, L_safe 1.0, skip layer trained, audit offsets (+36 of M163's: 219 / 223 / 224).
ROLLOUT SEEDS: new lane-B block 188456-189355 (300 per lineage, counter from 0; scanned before use, named in the preregistration).
STEP 0 (`m175-checks`, local, Intel, <= 500,000 decisions):
  (a) identity: SAFE-215 under M169's evaluation child, with the new inputs and add_in = 0, replays M169's committed CP3 game s3h / 48600 / 182432 (made on an
      Intel runner): every record field and every per-decision row equal, and at every policy call the logits / value equal those of the unwidened 612-input
      SAFE-215 on the first 612 inputs (bitwise);
  (b) inputs: M172's step-0 shield check (M166's id160 identity episode S5N 48600 / 185113) run again with Final replaced by THIS driver's append path
      (encode -> decode of the 18 appended values): the shield's own frames = the new inputs on every observation, one reset, the episode identity holds;
  (c) M174's step 0 under M175's names: window 208..215 digest-equal; the plumbing phase at 216 (S3 Hard, 25,088 decisions) twice -> every committed file,
      every record (incl. inputs175) and the index-216 model equal; all records hold; add_in moved;
  (d) cost: the same plumbing phase once more with M175's child AND once with M174's own child (old inputs), side by side: wall(M175) / wall(M174) reported,
      bar <= 2.0.
CP1 (`train-report`, after the training): integrity as M169 (all 36 phases of 3 lineages, audit 3 of 3, death-bombs accepted) + every inputs175 record ok,
  AND laser + body hits per 1,000 alive decisions of the rollouts over 240..251 <= 0.85 x M174's same phases (same counter: alive -> not-alive steps, killer =
  m155.killer; for M174 from its committed train report if it has these counts, else by replay of its committed phases with the same counter, disclosed).
Modes: phase / restore / episode / episode-check (children), m175-checks, m175-train (runner), audit, train-report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN = {'m174_second_round.py': '5002a6a78358bd49b6d00d44ac52bf63a454c58e7c8d66252813175b33f04577',
       'm172_shield_inputs.py': '17376711b2b6e7c5186d60ddfb7033c98366eaad6da3947725dcd585f7099590',
       'm169_safe_eval.py': '8ebf80a9d4f51950d14fd6506653c6d279ea3c6a5f2c7a9dd0695fa5bf68f3e0',
       'm157_swept_inputs.py': '74ac9b78549b4bbaac4abe164126bf0517ad39b64d2878bfe65bc26adf53c3f0',
       'm155_contact_check.py': '9fd90faf746595aac8d968407fc2da3def66cf5299d7c799599e1c970b793ef6'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M175: the pinned {_f} differs')
import numpy as np  # noqa: E402
import m172_shield_inputs as m172  # noqa: E402  (first: Final's pinned first-hit functions are captured at its import, before any installer)

t3 = m172.t3
TASK_ID, EXPERIMENT, PREREG_MARK, CP1_MARK = 'M175', 'E63shieldinputs', 'M175 preregistration', 'M175 CP1'
OUT_DIR = HERE / 'evidence' / 'm175_shield_inputs_20261219'
PARENTS = (48500, 48600, 48700)
JOBS = {'checks': 'm175-step0-20261219', 'train': 'm175-train-20261219'}
BLOCK175 = {48500: 188456, 48600: 188756, 48700: 189056}                        # new lane-B rollout block 188456-189355 (brief; scanned)
BLOCK_WIDTH175 = 300
LANE_B = (180000, 189999)
N_OLD_IN, N_ADD = 612, 18
N_WIDE = N_OLD_IN + N_ADD                                                       # 630
ADD_KEY = 'add_in.weight'
N_PARAMS_OLD = 12                                                               # the recipe's 11 + the skip layer (index 11)
NEW = slice(N_OLD_IN, N_WIDE)
CP1_ARM = (240, 251)
CP1_RATIO = 0.85
KILLERS = ('laser', 'body')
COST_BAR = 2.0
IDENT_EP = ('s3h', 182432, 'm169_safe215_of_48600', 'm169-cp3-20261218')        # a committed M169 CP3 game of SAFE-215, made on an Intel runner
M174_JOB = 'm174-train-20261218'
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_ST = {'rec': None, 'final': None, 'model': False, 'killers': None}
_T0 = time.time()


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _wj(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + '\n')


def cand(p, arm='safe'):
    if arm != 'safe':
        raise ValueError(arm)
    return f'm175_{arm}_of_{p}'


# ------------------------------------------------------------------ pure rules (tested)
def block_ok175(blocks, width, forbidden):
    """Pure. Per-lineage blocks inside lane B 180000-189999, pairwise disjoint, outside every forbidden range."""
    rs = sorted((b, b + width - 1) for b in blocks.values())
    return bool(all(LANE_B[0] <= lo and hi <= LANE_B[1] for lo, hi in rs) and all(a[1] < b[0] for a, b in zip(rs, rs[1:]))
                and all(hi < f0 or f1 < lo for lo, hi in rs for f0, f1 in forbidden))


def lb_rate(x):
    """x = {'laser', 'body', 'alive'} -> laser + body hits per 1,000 alive decisions."""
    return 1000 * (x['laser'] + x['body']) / x['alive']


def cp1_rule(arm, ref, integrity_ok, ratio=CP1_RATIO):
    """Pure. arm / ref = pooled {'laser', 'body', 'alive'} over phases 240..251 of M175 / M174."""
    a, r = lb_rate(arm), lb_rate(ref)
    q = a / r if r else float('inf')
    return {'arm_lb_per_1000': a, 'ref_lb_per_1000': r, 'ratio': q, 'bar': ratio, 'integrity_ok': bool(integrity_ok),
            'pass': bool(integrity_ok and q <= ratio)}


def add_record_ok(r):
    """Pure. A trained phase: add_in finite, moved, Adam state carried."""
    return bool(r['finite'] and r['changed'] and r['adam_state'])


def cost_ratio(wall_s, final_s):
    """Pure. The phase process's wall time over the same without Final's own time: how much the new inputs slow the phase."""
    return wall_s / (wall_s - final_s) if wall_s > final_s else float('inf')


def inputs_record_ok(r):
    return bool(r['calls_equal_swept'] and r['resets_ok'] and r['inputs_equal_frames'] and r['x_cols'] == N_WIDE and add_record_ok(r['add_in'])
                and r['killers_total'] == r['hits_transitions'])


def widened175(obj):
    """Pure (tested). A checkpoint of the recipe's policy WITH the skip layer (input 612, 12 parameters) -> the same with add_in = 0, a zero Adam state
    (step 0) for it, input_dim 630. A checkpoint that already has add_in is returned as it is."""
    import torch
    if ADD_KEY in obj['model']:
        if obj.get('input_dim') != N_WIDE:
            raise RuntimeError('add_in without input_dim 630 (fail closed)')
        return obj
    if 'skip.weight' not in obj['model'] or obj.get('input_dim') != N_OLD_IN:
        raise RuntimeError('M175 widens the 612-input skip-layer policy only (fail closed)')
    o = obj['optimizer']
    if len(o['param_groups']) != 1 or o['param_groups'][0]['params'] != list(range(N_PARAMS_OLD)) or sorted(o['state']) != list(range(N_PARAMS_OLD)):
        raise RuntimeError('unexpected optimizer layout (fail closed)')
    width = obj['model']['base.0.old.weight'].shape[0]
    z = torch.zeros(width, N_ADD, dtype=obj['model']['base.0.old.weight'].dtype)
    ref = o['state'][N_PARAMS_OLD - 1]
    fresh = {'step': torch.zeros_like(ref['step']), 'exp_avg': z.clone(), 'exp_avg_sq': z.clone()}
    if sorted(fresh) != sorted(ref):
        raise RuntimeError('unexpected Adam state (fail closed)')
    return dict(obj, input_dim=N_WIDE, model=dict(obj['model'], **{ADD_KEY: z}),
                optimizer={'state': {**o['state'], N_PARAMS_OLD: fresh}, 'param_groups': [dict(o['param_groups'][0], params=list(range(N_PARAMS_OLD + 1)))]})


def narrowed(obj):
    """Pure. A 630 checkpoint -> its 612 form (add_in removed) for the inner loaders; returns (obj612, add_in weight)."""
    m = dict(obj['model'])
    w = m.pop(ADD_KEY)
    return dict(obj, model=m, input_dim=N_OLD_IN), w


# ------------------------------------------------------------------ patch 1: the inputs
class Rec175:
    def __init__(self):
        self.calls, self.frames, self.t = 0, [], 0.0


def make_append(inner, final, rec):
    """The TSKILL3 block (whatever the process installed: M157's swept block) + 18 values = encoded(Final's frames)."""
    def block(snapshot, *args, **kw):
        if args or kw:
            raise RuntimeError('the M175 block takes the snapshot only (fail closed)')
        out = inner(snapshot)
        if len(out) != t3.N_NEW:
            raise RuntimeError('unexpected TSKILL3 block length (fail closed)')
        t0 = time.perf_counter()
        f = final.first(snapshot)
        rec.t += time.perf_counter() - t0
        rec.frames.append(np.asarray(f, np.uint8))
        rec.calls += 1
        return list(out) + [float(v) for v in m172.encoded([f])[0]]
    return block


def make_record_only(inner, final, rec):
    """The replay child's block: unchanged output (m114's replay stores 612 columns), Final's frames recorded; the 18 columns are added to X afterwards."""
    def block(snapshot, *args, **kw):
        if args or kw:
            raise RuntimeError('the M175 block takes the snapshot only (fail closed)')
        out = inner(snapshot)
        t0 = time.perf_counter()
        f = final.first(snapshot)
        rec.t += time.perf_counter() - t0
        rec.frames.append(np.asarray(f, np.uint8))
        rec.calls += 1
        return out
    return block


def install_append(record_only=False):
    if _ST['rec'] is not None:
        raise RuntimeError('M175 inputs already installed')
    rec, final = Rec175(), m172.Final()
    _ST.update(rec=rec, final=final)
    t3.tskill3_block = (make_record_only if record_only else make_append)(t3.tskill3_block, final, rec)
    return rec, final


def hook_swept(m157, record_only=False):
    """M157's install_swept (called by every M163-family child) installs the swept block; the 18 values are appended right after it."""
    orig = m157.install_swept
    if getattr(orig, 'm175', False):
        return

    def install_swept(*a, **kw):
        r = orig(*a, **kw)
        install_append(record_only)
        return r
    install_swept.m175 = True
    m157.install_swept = install_swept


# ------------------------------------------------------------------ patch 2: the policy
def attach_add(model, weight=None):
    """The policy object gains add_in (last parameter); its first layer reads x[:612] as before plus add_in @ x[612:630]. Nothing else changes."""
    import torch
    first = model.base[0]
    if hasattr(model, 'add_in'):
        raise RuntimeError('add_in already attached')
    with torch.random.fork_rng(devices=[]):                                     # its (discarded) initialisation must not move the global stream
        model.add_in = torch.nn.Linear(N_ADD, first.out_features, bias=False)
    with torch.no_grad():
        model.add_in.weight.zero_() if weight is None else model.add_in.weight.copy_(weight)
    base = type(first)

    class AddFirst(base):
        def forward(self, x):
            return super().forward(x[..., :N_OLD_IN]) + torch.nn.functional.linear(x[..., N_OLD_IN:], self._m175_w)
    object.__setattr__(first, '_m175_w', model.add_in.weight)                  # not registered under base.0: the state-dict keys stay the recipe's
    first.__class__ = AddFirst
    first.in_features = N_WIDE
    if [n for n, _ in model.named_parameters()][-1] != ADD_KEY:
        raise RuntimeError('add_in must be the last parameter')
    return model


def install_model():
    """After the recipe's own class / loader patches and M169's skip layer: SkillActorCritic(630) = the 612 network + add_in; load_policy and the init
    optimizer restore read 612 checkpoints as add_in = 0 (zero Adam state)."""
    if _ST['model']:
        return
    import contextlib
    import tempfile
    import torch
    from native_rl import torch_ppo
    base, inner_load, inner_restore = torch_ppo.SkillActorCritic, torch_ppo.load_policy, torch_ppo._restore_init_optimizer

    class AddPolicy(base):
        def __init__(self, input_dim, actions=18, skills=3, width=128):
            wide = int(input_dim) == N_WIDE
            super().__init__(N_OLD_IN if wide else input_dim, actions, skills, width)
            if wide:
                attach_add(self)

    @contextlib.contextmanager
    def as_612(path):
        obj = torch.load(path, map_location='cpu', weights_only=False)
        if ADD_KEY not in obj['model']:
            yield str(path), None, obj
            return
        o612, w = narrowed(obj)
        with tempfile.NamedTemporaryFile(suffix='.pt') as f:
            torch.save(o612, f.name)
            yield f.name, w, obj

    def load_policy(path, device='cpu'):
        with as_612(path) as (f, w, obj):
            model, meta = inner_load(f, device)
        if obj.get('policy_type', 'legacy') != 'skill':
            return model, meta
        attach_add(model, w)
        model.eval()
        return model, dict(meta, input_dim=N_WIDE, model=model.state_dict(), m175_widened_on_load=w is None)

    def restore(optimizer, init, learning_rate):
        obj = torch.load(init, map_location='cpu', weights_only=False)
        with tempfile.NamedTemporaryFile(suffix='.pt') as f:
            torch.save(widened175(obj), f.name)
            return inner_restore(optimizer, f.name, learning_rate)
    torch_ppo.SkillActorCritic, torch_ppo.load_policy, torch_ppo._restore_init_optimizer = AddPolicy, load_policy, restore
    _ST['model'] = True


# ------------------------------------------------------------------ patch 3: records (phase child)
def install_killers():
    import m155_contact_check as cc
    from native_rl import torch_ppo
    hits = []

    class Killers(torch_ppo.TaiseiEnv):
        def step(self, action):
            before = self.prev
            r = super().step(action)
            if before[0].player.alive and not self.prev[0].player.alive:
                hits.append(cc.killer(cc.projectile_contacts(before, self.prev)[0], cc.body_contacts(before, self.prev), cc.laser_contacts(before, self.prev)))
            return r
    torch_ppo.TaiseiEnv = Killers
    _ST['killers'] = hits
    return hits


def add_record(work, j):
    import torch
    a, b = (torch.load(pathlib.Path(work) / f'model_phase{i}.pt', map_location='cpu', weights_only=False) for i in (j - 1, j))
    u, v = a['model'].get(ADD_KEY), b['model'][ADD_KEY]
    u = torch.zeros_like(v) if u is None else u
    st = b['optimizer']['state'].get(N_PARAMS_OLD) or {}
    return {'max_before': float(u.abs().max()), 'max_after': float(v.abs().max()), 'norm_after': float(v.norm()), 'finite': bool(torch.isfinite(v).all()),
            'changed': not torch.equal(u, v), 'adam_state': bool(st) and float(st['step']) > 0, 'input_dim': b.get('input_dim')}


def phase_inputs_record(X, steps, rec, final, swept_calls, hits, add):
    """Pure but for the m157 index. One phase of the new inputs."""
    import m157_swept_inputs as m157
    ix = m157.call_index(steps)
    F = np.stack(rec.frames)
    kill = {}
    for k in hits:
        kill[k] = kill.get(k, 0) + 1
    r = {'rows': len(steps), 'calls': rec.calls, 'calls_equal_swept': rec.calls == swept_calls, 'x_cols': int(X.shape[1]),
         'resets_ok': final.resets == m172.reset_rows(steps), 'resets': len(final.resets),
         'inputs_equal_frames': bool(X.shape[1] == N_WIDE and X.dtype == np.float32 and rec.calls > ix[-1] and np.array_equal(X[:, NEW], m172.encoded(F[ix]))),
         'inputs_sha256': hashlib.sha256(np.ascontiguousarray(X[:, NEW]).tobytes()).hexdigest(), 'final_ms_per_call': 1000 * rec.t / max(rec.calls, 1),
         'nonzero_rows': int((X[:, NEW] > 0).any(1).sum()), 'killers': kill, 'killers_total': len(hits),
         'hits_transitions': len(hits), 'add_in': add, 'final_s': rec.t}
    r['ok'] = inputs_record_ok(r)
    return r


def install_phase_records(cdir, work, j):
    import m67_v4_demo_ppo as m67
    import m157_swept_inputs as m157
    hits = install_killers()

    def finish():
        steps = m174().m168.read_gz(cdir / 'steps' / f'phase{j}.steps.jsonl.gz')
        X = np.load(pathlib.Path(work) / f'phase{j}.X.npy')
        r = phase_inputs_record(X, steps, _ST['rec'], _ST['final'], m157._SW['rec'].calls, hits, add_record(work, j))
        r['process_wall_s'] = time.time() - _T0
        r['cost_ratio'] = cost_ratio(r['process_wall_s'], r['final_s'])
        d = cdir / 'inputs175'
        d.mkdir(parents=True, exist_ok=True)
        (d / f'phase{j}.json').write_text(json.dumps(r, sort_keys=True) + '\n')
        if not r['ok']:
            (pathlib.Path(work) / f'state_phase{j}.json').unlink(missing_ok=True)       # the chain sees a failed phase
    m67.EXIT_HOOKS.append(finish)


# ------------------------------------------------------------------ M174 under M175's names
_M174 = {'mod': None}


def m174():
    if _M174['mod'] is None:
        import m174_second_round as d
        _M174['mod'] = d
    return _M174['mod']


def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return bool(f.exists() and json.loads(f.read_text()).get('pass') is True)


def chain_dir(p, results=None):
    d = m174()
    return pathlib.Path(results or d.RESULTS) / JOBS['train'] / f'train-safe-{p}' / cand(p)


def rebind175(old_block=False):
    """M175's names on M174's module globals (its functions read them at call time), then M174's own rebind174 hands them down the pinned stack."""
    d = m174()
    for k, v in dict(TASK_ID=TASK_ID, EXPERIMENT=EXPERIMENT, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, OUT_DIR=OUT_DIR, JOBS=dict(JOBS), ME=list(ME),
                     BLOCK174=dict(BLOCK175), BLOCK_WIDTH174=BLOCK_WIDTH175, cand=cand, chain_dir=chain_dir, checks_passed=checks_passed,
                     block_ok=lambda blocks, width, forbidden: block_ok175(blocks, width, [(42152, 42167), (43000, 43099)])).items():
        if not hasattr(d, k):
            raise SystemExit(f'm174 has no {k}')
        setattr(d, k, v)
    d.m149.LANE_A149 = LANE_B if not old_block else (170000, 179999)          # the recipe's rollout-range guard (named lane A since M143): lane B here
    d.rebind174(old_block=old_block)
    if d.m168.TASK_ID != TASK_ID or d.m168.PREREG_MARK != PREREG_MARK or d.m143.N_PHASES143 != 252 or d.m163.chain_dir(48600) != chain_dir(48600):
        raise SystemExit('M175: unexpected wiring')
    return d


# ------------------------------------------------------------------ children
def cmd_phase(argv):
    d = rebind175()
    hook_swept(d.m157)
    j, cdir, work = int(argv[argv.index('--phase') + 1]), pathlib.Path(argv[argv.index('--cdir') + 1]), pathlib.Path(argv[argv.index('--work-dir') + 1])
    real = d.m169.install_skip
    if not getattr(real, 'm175', False):
        def install_skip(frozen):
            real(frozen)
            install_model()
            install_phase_records(cdir, work, j)
        install_skip.m175 = True
        d.m169.install_skip = install_skip
    return d.cmd_phase(argv)


def widen_x(X, steps, rec, call_index):
    """Pure but for the index. The replay's 612-column X + the 18 encoded Final frames of each row's observation -> 630 columns (float32)."""
    ix = call_index(steps)
    F = np.stack(rec.frames)
    if X.shape != (len(steps), N_OLD_IN) or rec.calls <= ix[-1]:
        raise RuntimeError('unexpected replay inputs (fail closed)')
    return np.ascontiguousarray(np.concatenate([X.astype(np.float32), m172.encoded(F[ix])], axis=1))


def cmd_restore(argv, audit=False):
    """M174's restore child (M157's digest-checked replay). m114's replay stores 612 columns; Final's frames are recorded on every replayed observation
    and appended to X (630) before M157's own exit record is computed and before the window / audit reads the file. Exit check: Final's resets = the
    steps log's episode starts."""
    d = rebind175(old_block=not audit)
    hook_swept(d.m157, record_only=True)
    install_model()
    out = argv[argv.index('--out') + 1]
    real_pr, info = d.m157.phase_record, {}

    def phase_record(X, steps, rows, rec):
        X = widen_x(X, steps, _ST['rec'], d.m157.call_index)
        np.save(f'{out}.X.npy', X)
        final = _ST['final']
        info.update(calls=_ST['rec'].calls, rows=len(steps), resets_ok=final.resets == m172.reset_rows(steps), x_cols=int(X.shape[1]),
                    inputs_sha256=hashlib.sha256(np.ascontiguousarray(X[:, NEW]).tobytes()).hexdigest(),
                    final_ms_per_call=1000 * _ST['rec'].t / max(_ST['rec'].calls, 1))
        info['ok'] = bool(info['resets_ok'])
        r, F = real_pr(X, steps, rows, rec)
        r['m175'] = dict(info)
        r['ok'] = bool(r['ok'] and info['ok'])
        return r, F
    d.m157.phase_record = phase_record
    orig = os._exit

    def _exit(code):
        pathlib.Path(f'{out}.m175.json').write_text(json.dumps(info, sort_keys=True) + '\n')
        orig(code if info.get('ok') or code != 0 else 95)
    os._exit = _exit
    return d.cmd_restore(argv, audit=audit)


def cmd_episode(argv):
    """Step 0 (a) child: M169's evaluation child (pinned m169_safe_eval.py) with the new inputs and add_in = 0; at every policy call the logits / value
    are compared with the unwidened 612-input model on x[:612]."""
    import m157_swept_inputs as m157
    import m169_safe_eval as ev169
    import torch
    hook_swept(m157)
    prefix = argv[argv.index('--out-prefix') + 1]
    ev = ev169.ev
    real_rec = ev.install_window_recorder
    stats = {'calls': 0, 'differ': 0, 'widened': None, 'loads': 0}

    def install_recorders(pre):
        real_rec(pre)
        from native_rl import torch_ppo
        inner_load = torch_ppo.load_policy
        install_model()
        wide_load = torch_ppo.load_policy

        def load_policy(path, device='cpu'):
            model, meta = wide_load(path, device)
            ref, _ = inner_load(path, device)
            stats['widened'], stats['loads'] = meta.get('m175_widened_on_load'), stats['loads'] + 1

            def hook(mod, inp, out):
                with torch.no_grad():
                    o = ref(inp[0][..., :N_OLD_IN])
                stats['calls'] += 1
                stats['differ'] += int(not all(torch.equal(u, v) for u, v in zip(o, out)))
            model.register_forward_hook(hook)
            return model, meta
        torch_ppo.load_policy = load_policy
    ev.install_window_recorder = install_recorders
    orig = os._exit

    def _exit(code):
        rec = _ST['rec']
        pathlib.Path(f'{prefix}.m175id.json').write_text(json.dumps(dict(stats, input_calls=rec.calls if rec else None), sort_keys=True) + '\n')
        orig(code)
    os._exit = _exit
    return ev169.cmd_episode(argv)


def append_values(block, snapshot):
    """The 18 appended values of THIS driver's block on a snapshot."""
    return np.asarray(block(snapshot), dtype=np.float32)[t3.N_NEW:]


def cmd_episode_check(argv):
    """Step 0 (b) child: M172's shield-check child pattern (M166's ARM child, identity mode id160) with one read-only hook: at every observation the
    encoded frames of the shield's own first_hit (outermost tti_fork_comb.first_hit after M166's installers) against this driver's 18 appended values."""
    import m166_full_lasers as m166
    fc = m172.fc
    rec, final, r175 = {'observations': 0, 'differ': [], 'resets': None}, m172.Final(), Rec175()
    block = make_append(lambda s: [0.0] * t3.N_NEW, final, r175)
    real = m166.m98.cmd_episode
    prefix = argv[argv.index('--out-prefix') + 1]

    def episode(av):
        inner = fc.first_hit

        def hook(snapshot, *x, **kw):
            o = inner(snapshot, *x, **kw)
            if not np.array_equal(m172.encoded([o[0]])[0], append_values(block, snapshot)):
                rec['differ'].append(rec['observations'])
            rec['observations'] += 1
            return o
        fc.first_hit = hook
        orig = os._exit

        def _exit(code):
            rec['resets'] = final.resets
            rec['final_ms_per_call'] = 1000 * r175.t / max(r175.calls, 1)
            pathlib.Path(f'{prefix}.m172check.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
            orig(code)
        os._exit = _exit
        return real(av)
    m166.m98 = type('M98', (), {'cmd_episode': staticmethod(episode)})
    return m166.cmd_episode(['episode'] + list(argv[1:]))


# ------------------------------------------------------------------ step 0 (local)
def committed_ident():
    g, s, c, job = IDENT_EP
    hits = sorted((HERE / 'fanout' / 'results').glob(f'{job}/*/cp3/{g}/{c}/learned/{s}.json'))
    if len(hits) != 1:
        raise SystemExit(f'committed identity episode not found once: {hits}')
    return pathlib.Path(str(hits[0])[:-len('.json')])


def cmd_step0_identity(a):
    """(a), in its own process (M169's evaluation stack only)."""
    import m169_safe_eval as ev169
    g, s, c, _ = IDENT_EP
    th = committed_ident()
    out = OUT_DIR / 'checks' / 'identity'
    pre = out / g / str(s)
    pre.parent.mkdir(parents=True, exist_ok=True)
    cm = ev169.ev.episode_cmd(a.library, a.resource_path, c, g, s, pre, 'run')
    cm = ME + cm[cm.index('episode'):]
    t0, r = time.time(), {}
    if pathlib.Path(f'{pre}.json').exists():                                    # already played and assembled (see the README)
        rc = 0
        r['reused'] = True
    else:
        rc, _ = ev169.ev.shim('run')._run(cm, f'{pre}.log')                    # the runner's path: child, then M163's assemble of <prefix>.json
    r.update({'rc': rc, 'episode': str(th.relative_to(HERE)), 'wall_s': round(time.time() - t0, 1), 'command': cm[2:]})
    if rc == 0:
        m, t = (json.loads(pathlib.Path(f'{x}.json').read_text()) for x in (pre, th))
        rd = ev169.read_gz
        r.update(decisions=m['decisions'], task=m.get('task'), record_equal=all(m.get(x) == t[x] for x in t if x != 'task'),
                 fields_different=[x for x in t if x != 'task' and m.get(x) != t[x]], rows_equal=rd(f'{pre}.tti.jsonl.gz') == rd(f'{th}.tti.jsonl.gz'),
                 report_equal=rd(f'{pre}.report.jsonl.gz') == rd(f'{th}.report.jsonl.gz'), logits=json.loads(pathlib.Path(f'{pre}.m175id.json').read_text()))
        pathlib.Path(f'{pre}.log').unlink(missing_ok=True)
    r['pass'] = identity_ok(r)
    _wj(out / 'identity.json', r)
    print(json.dumps(r, indent=1, default=str))
    return 0 if r['pass'] else 1


def cmd_step0_shield(a):
    """(b), in its own process: M172's own local driver of the check, its child = this driver's episode-check, its output under M175's evidence."""
    m172.ME, m172.OUT_DIR = list(ME), OUT_DIR
    return m172.cmd_shield_check_local(a)


def identity_ok(i):
    lg = i.get('logits') or {}
    return bool(i.get('rc') == 0 and i.get('record_equal') is True and i.get('rows_equal') is True and i.get('report_equal') is True
                and lg.get('loads', 0) >= 1 and lg.get('calls', 0) >= i.get('decisions', 1) and lg.get('differ') == 0 and lg.get('widened') is True)


def strip_wall(r):
    """An inputs175 record without its wall-time fields."""
    return {k: v for k, v in r.items() if k not in ('final_ms_per_call', 'final_s', 'process_wall_s', 'cost_ratio')}


def step0_pass(rec):
    c = rec.get('cost') or {}
    return bool((rec.get('train') or {}).get('pass') is True and rec.get('inputs175_equal') is True and rec.get('inputs175_ok') is True
                and (rec.get('identity') or {}).get('pass') is True and (rec.get('inputs') or {}).get('pass') is True
                and c.get('ratio') is not None and c['ratio'] <= COST_BAR)


def cmd_checks(a):
    """Step 0: (c) M174's step 0 under M175's names, (a) identity, (b) inputs = the shield's frames, (d) cost; each part in its own process."""
    import subprocess
    out, work = OUT_DIR / 'checks', pathlib.Path(a.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec = {'task': TASK_ID, 'driver_sha256': sha256(__file__), 'pins': PIN, 'library_sha256': sha256(a.library),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA', 'LANG', 'PYTHONUTF8')}}
    common = ['--library', a.library, '--resource-path', a.resource_path]
    t0 = time.time()
    if not (out / 'train' / 'checks.json').exists():
        subprocess.call(ME + ['m174-checks-as-m175'] + common + ['--nothreads-shim', a.nothreads_shim, '--out-dir', str(OUT_DIR),
                                                                 '--work-dir', str(work / 'train'), '--nproc', str(a.nproc)])
    tc = json.loads((out / 'train' / 'checks.json').read_text()) if (out / 'train' / 'checks.json').exists() else {}
    rec['train'] = {'pass': tc.get('pass'), 'failed': tc.get('failed'), 'wall_s': round(time.time() - t0, 1), 'decisions': tc.get('decisions')}
    names = sorted(tc.get('plumbing') or {})
    if len(names) == 2:
        rs = [json.loads((out / 'train' / 'smoke' / n / 'inputs175' / 'phase216.json').read_text()) for n in names]
        rec['inputs175'] = dict(zip(names, rs))
        rec['inputs175_equal'] = strip_wall(rs[0]) == strip_wall(rs[1])
        rec['inputs175_ok'] = all(x['ok'] for x in rs)
        rec['cost'] = {'ratio': max(x['cost_ratio'] for x in rs), 'per_run': {n: {k: x[k] for k in ('process_wall_s', 'final_s', 'final_ms_per_call', 'cost_ratio')}
                                                                               for n, x in zip(names, rs)}, 'bar': COST_BAR}
    for part, mode in (('identity', 'step0-identity'), ('inputs', 'step0-shield')):
        f = out / ('identity/identity.json' if part == 'identity' else 'shield/shield.json')
        if not f.exists():
            subprocess.call(ME + [mode] + common)
        rec[part] = json.loads(f.read_text()) if f.exists() else {'pass': False, 'error': 'no output'}
    rec['decisions'] = int((tc.get('decisions') or 0) + (rec['identity'].get('decisions') or 0) + (rec['inputs'].get('observations') or 0))
    rec['pass'] = step0_pass(rec)
    _wj(out / 'checks.json', rec)
    print(json.dumps({k: rec.get(k) for k in ('pass', 'train', 'inputs175_equal', 'inputs175_ok', 'cost', 'decisions')}, indent=1, default=str))
    print(json.dumps({'identity': {k: v for k, v in rec['identity'].items() if k != 'command'}, 'inputs': rec['inputs']}, indent=1, default=str))
    return 0 if rec['pass'] else 1


# ------------------------------------------------------------------ worker side
def lb_of_chain(c, phases):
    """Pooled laser / body hits (inputs175 killers) and alive decisions (M165's stats) over the phases."""
    d = m174()
    tot = {'laser': 0, 'body': 0, 'alive': 0, 'hits': 0, 'killer_total': 0}
    for j in phases:
        r = json.loads((c / 'inputs175' / f'phase{j}.json').read_text())
        st = d.m165.stats_of(c, j)
        tot['laser'] += r['killers'].get('laser', 0)
        tot['body'] += r['killers'].get('body', 0)
        tot['killer_total'] += r['killers_total']
        tot['alive'] += st['alive']
        tot['hits'] += st['hits']
    return tot


REF_M174 = {'laser': 43, 'body': 29, 'alive': 895_344, 'event': 'T-20261128-582'}   # lane A's committed killer replay of M174's phases 240..251


def inputs_integrity(recs, life_losses):
    """Pure. recs = {phase: inputs175 record}, life_losses = {phase: committed life losses}: every record ok and its killer total = the life losses."""
    bad = sorted(j for j, r in recs.items() if not r.get('ok') or r['killers_total'] != life_losses.get(j))
    return {'phases': len(recs), 'bad': bad, 'ok': not bad and set(recs) == set(life_losses)}


def train_report():
    """M174's train report under M175's names (M163's lineage report, own / safe / skip records, audit, new seeds) + the inputs175 records of every phase,
    the killers per 12 phases and M175's CP1 rule. M174's own CP1 rule (0.95 x SAFE-215's hits) is kept in the file under `m174_rule_report_only`."""
    d = rebind175()
    try:
        d.train_report()
    except SystemExit:
        pass
    f = OUT_DIR / 'train' / 'train.json'
    t = json.loads(f.read_text())
    t['m174_rule_report_only'] = t.pop('cp1', None)
    lo, hi = d.LO, d.HI
    per = {}
    for p in PARENTS:
        c = chain_dir(p)
        recs = {j: json.loads((c / 'inputs175' / f'phase{j}.json').read_text()) for j in range(lo, hi + 1) if (c / 'inputs175' / f'phase{j}.json').exists()}
        ll = {j: d.m165.stats_of(c, j)['hits'] for j in range(lo, hi + 1) if (c / 'steps' / f'phase{j}.steps.jsonl.gz').exists()}
        per[str(p)] = dict(inputs_integrity(recs, ll), complete=len(recs) == hi - lo + 1)
        t['per_lineage'][str(p)]['inputs175'] = per[str(p)]
        t['per_lineage'][str(p)]['add_in_norm_at_end'] = recs.get(hi, {}).get('add_in', {}).get('norm_after')
    integrity = bool(t['pass'] and all(x['ok'] and x['complete'] for x in per.values()))
    blocks = {f'{a}-{a + 11}': range(a, a + 12) for a in (lo, lo + 12, lo + 24)}
    t['killers_by_12_phases'] = {b: lb_of_chains(js) for b, js in blocks.items()}
    arm = t['killers_by_12_phases'][f'{CP1_ARM[0]}-{CP1_ARM[1]}']
    t['cp1_m175'] = dict(cp1_rule(arm, REF_M174, integrity), arm=arm, ref=REF_M174, inputs175=per)
    t['pass_all'] = integrity
    _wj(f, t)
    card = json.loads((OUT_DIR / 'train' / 'DATASET_CARD.json').read_text())
    card.update(name="M175 SAFE-L training rollouts and labels (M169's recipe continued from SAFE-215 with 18 appended shield hit-time inputs, indices 216..251)",
                task=TASK_ID, created_by='lane B worker', source='GitHub-hosted runner jobs ' + JOBS['train'],
                policy='the recipe network + skip layer + add_in (Linear 18 -> 128, zero-initialised) on x[612:630] = m172.encoded(m172.Final frames)',
                seeds_note=f'new lane-B rollout block 188456-189355 {json.dumps({str(q): [b, b + BLOCK_WIDTH175 - 1] for q, b in BLOCK175.items()})}, counter from 0',
                excluded='dev 42152-42167, the sealed range, M175 CP2 182552-182631, pipelines 187570-187579, every lane-A block')
    _wj(OUT_DIR / 'train' / 'DATASET_CARD.json', card)
    print(json.dumps({'integrity': integrity, 'cp1_m175': {k: v for k, v in t['cp1_m175'].items() if k != 'inputs175'}, 'inputs175': per,
                      'killers_by_12_phases': t['killers_by_12_phases']}, indent=1, default=str))
    return 0 if t['cp1_m175']['pass'] else 1


def lb_of_chains(phases):
    tot = {'laser': 0, 'body': 0, 'alive': 0, 'hits': 0, 'killer_total': 0}
    for p in PARENTS:
        x = lb_of_chain(chain_dir(p), phases)
        for k in tot:
            tot[k] += x[k]
    return dict(tot, lb_per_1000=lb_rate(tot) if tot['alive'] else None)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0
    if argv[0] == 'phase':
        return cmd_phase(argv)
    if argv[0] == 'restore':
        audit = '--audit' in argv
        return cmd_restore([x for x in argv if x != '--audit'], audit=audit)
    if argv[0] == 'episode':
        return cmd_episode(argv)
    if argv[0] == 'episode-check':
        return cmd_episode_check(argv)
    if argv[0] in ('step0-identity', 'step0-shield'):
        ap = argparse.ArgumentParser()
        ap.add_argument('mode')
        ap.add_argument('--library', required=True)
        ap.add_argument('--resource-path', required=True)
        a = ap.parse_args(argv)
        return cmd_step0_identity(a) if a.mode == 'step0-identity' else cmd_step0_shield(a)
    if argv[0] == 'm174-checks-as-m175':
        d = rebind175()
        hook_swept(d.m157)
        return d.main(['m174-checks'] + argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m175-checks', 'm175-train'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=1_104_000)
        s.add_argument('--wall-limit-s', type=float, default=4.75 * 3600)
        if name == 'm175-train':
            s.add_argument('--parent', required=True)
            s.add_argument('--arm', choices=['safe'], default='safe')
    s = sub.add_parser('audit')
    for k in ('library', 'resource-path', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    sub.add_parser('train-report')
    a = ap.parse_args(argv)
    if a.mode == 'train-report':
        return train_report()
    if a.mode == 'm175-checks':
        return cmd_checks(a)
    d = rebind175()
    if a.mode == 'm175-train':
        if a.hard_stop > d.m149.TRAIN_JOB_STOP:
            sys.exit('per-job hard stop above the line')
        if d.m143.prereg_id() is None or not checks_passed():
            sys.exit('M175 training needs the M175 preregistration and the passing step-0 checks')
        return d.m143.cmd_train(a)
    return d.m157.cmd_audit(a)


if __name__ == '__main__':
    sys.exit(main())
