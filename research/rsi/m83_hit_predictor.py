#!/usr/bin/env python3
"""M83 (G6 LONG, lane B): learned hit predictor on the student's own observation.

Brief claude/taisei-rsi-worker-brief-20261209-e.md task M83 (rank 3, supervisor Cycle 50; M81's preregistered fallback).
H83 (brief): the TSKILL3 v1 observation the students already consume contains enough information to predict per-action
hits much better than its analytic first-hit features; a small learned head makes the obs-only shield reliable.

Data (oracle labels at training time only): the 3 M63 E28r children (TSKILL3 v1 students, sha256 vs M63 SHA256SUMS) play
Stage 3 Easy 10k deterministically through torch_ppo.evaluate (M54 / M61 / M81 harness: wall mask on, argmax, skills
NONE, TSKILL3 v1 installed by m54._install) -- train seeds 116000-116029 (10 per child), held-out 117000-117011 (4 per
child). A read-only spy records per decision: action, digest after the step, alive, invulnerable, the TSKILL3 v1
predicted first-hit frame per action (decoded from the policy's own input x[552:570]) and the nearest collision-active
laser distance. States: numpy default_rng(8300) over the eligible decisions (alive, not invulnerable, k > 0), sorted
(child, seed, k): 1,500 train hazard-proximate (some action's v1 predicted first hit <= 60, i.e. any x[552:570] > 0),
then 1,500 train uniform over the remaining eligible train decisions, then 300 held-out hazard-proximate, then 300
held-out uniform over the remaining eligible held-out decisions (all without replacement, in that order).
Label (M77's committed 18-action hold-60 fork ground truth, code unchanged: m77_laser_tti.hold_continuation through
oracle_lookahead.fork_lookahead, hit rule alive_drop) = first-hit frame per action (None = no hit within 60). Each label
process replays the committed rollout (digest checked every decision) and records at each selected state the exact
612-feature vector the policy consumes (torch_ppo.skill_features); its x[552:570] must equal the rollout's (fail closed).
Fidelity: 20 states (default_rng(8303) over the selection), one action each (the earliest true hit, else action 0):
a fresh plain process (no shim, no fork) replays to the state and holds the action -- digest sequence + hit frame
must equal the fork child's (m77.cmd_fresh, unchanged).
Model: MLP 612 -> 256 -> 256 -> 18 (ReLU), sigmoid outputs = P(hit within 30 frames | hold action); inputs standardised
with the fit-portion mean / std; torch CPU single thread, torch.manual_seed(8302); Adam lr 1e-3, batch 256, BCE, up to
200 epochs, early stopping (patience 20) on the slice = train states with selection index % 10 == 0 (never held-out);
best-slice-loss weights kept. Operating threshold (fixed on the slice): v1's false-alarm count F on the slice (v1
predicts a hit iff its predicted first-hit frame is 1..30); tau = the (F+1)-th largest learned probability among the
slice's true-negative (state, action) pairs (0 if fewer); learned predicts a hit iff p > tau.
CP1 (held-out 600 x 18, true hit = fork first-hit frame <= 30): PASS iff learned misses <= 0.60 x v1 misses AND learned
false alarms <= 1.10 x v1 false alarms. Report AUC, calibration, errors by state class (laser-proximate <= 100 px vs
not; the M54 fatal-class proxy available per state).
CP2 / CP3: see the preregistration in the evidence README (rule fixed there; code added before any CP2 episode).

Modes: rollout / label (native children); m83-rollouts / m83-labels (runner entries, run_job.py); checks / select /
train / cp1 / recompute (local orchestration).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import pathlib
import struct
import sys
import threading
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
import tti_shield  # noqa: E402  (pure)

TASK_ID = 'M83'
PREREG_MARK = 'M83 preregistration'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm83_hit_predictor_20261209'
RESULTS = HERE / 'fanout' / 'results'
M63_DIR = HERE / 'evidence' / 'm63_e28r_replicate_20261203'
PARENTS = [48500, 48600, 48700]
E28R = [f'e28r_s3ppo_of_{p}' for p in PARENTS]
TRAIN = {c: list(range(116000 + 10 * i, 116010 + 10 * i)) for i, c in enumerate(E28R)}
HELD = {c: list(range(117000 + 4 * i, 117004 + 4 * i)) for i, c in enumerate(E28R)}
CL_SEEDS = list(range(117500, 117516))
CHECK_SEED = 116500
BLOCK = (116000, 117999)
LANE_A = (104000, 109999)
SEALED = set(range(43000, 43100))
DEV = set(range(42152, 42168))
S3_CAP, EP_SLACK = 10_000, 15
N_TRAIN_H, N_TRAIN_U, N_HELD_H, N_HELD_U = 1500, 1500, 300, 300
SELECT_SEED, FIDELITY_SEED, TORCH_SEED, N_FIDELITY = 8300, 8303, 8302, 20
HIT_H, HOLD_H, HIT_RULE = 30, 60, 'alive_drop'
N_ACT, X_DIM, TTI0 = 18, 612, tti_shield.TTI_OFFSET
PROXIMITY_PX = 100.0
CP1_MISS, CP1_FA, UNAMBIGUOUS_REL = Fraction(60, 100), Fraction(110, 100), Fraction(2, 100)
LABEL_HARD_STOP, M83_BUDGET = 6_000_000, 9_000_000
ROLLOUT_JOB, LABEL_JOB = 'm83-rollouts-20261209', 'm83-labels-20261209'
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


# ------------------------------------------------------------------ pure helpers
def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read_gz(path):
    import gzip
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def write_gz(path, rows):
    import gzip
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(path, 'wb', mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r, sort_keys=True) + '\n').encode())


def pack_x(x):
    """612 float32 -> base64 (exact float32 bytes, little endian)."""
    return base64.b64encode(struct.pack(f'<{len(x)}f', *[float(v) for v in x])).decode()


def unpack_x(s):
    b = base64.b64decode(s)
    return list(struct.unpack(f'<{len(b) // 4}f', b))


def decode_tti(x_tti):
    """18 TSKILL3 v1 predicted first-hit frames (0 = none within 60) from x[552:570]."""
    x = [0.0] * TTI0 + list(x_tti)
    return [0 if t is None else int(t) for t in tti_shield.predicted_first_hit(x)]


def child_of_seed(seed):
    for c in E28R:
        if seed in TRAIN[c] or seed in HELD[c]:
            return c
    return None


def allowed_seed(seed, check=False):
    ok = seed == CHECK_SEED if check else child_of_seed(seed) is not None
    return ok and seed not in SEALED and seed not in DEV and not LANE_A[0] <= seed <= LANE_A[1]


def eligible(r):
    return bool(r['alive']) and not r['invulnerable'] and r['k'] > 0


def hazard(r):
    return any(t > 0 for t in r['tti'])


def select_states(rows):
    """rows: {(cand, seed): [step rows]} -> {'train': [[cand, seed, k, kind]], 'held': [...]} (brief: default_rng(8300);
    1,500 train hazard, 1,500 train uniform over the remaining eligible train decisions, 300 held-out hazard, 300 held-out
    uniform over the remaining eligible held-out decisions; pools sorted by (child index, seed, k))."""
    import numpy as np
    rng = np.random.default_rng(SELECT_SEED)
    out, pools = {}, {}
    for split, seeds, nh, nu in (('train', TRAIN, N_TRAIN_H, N_TRAIN_U), ('held', HELD, N_HELD_H, N_HELD_U)):
        el = sorted((E28R.index(c), s, r['k'], c) for c in E28R for s in seeds[c] for r in rows[(c, s)] if eligible(r))
        hz = [e for e in el if hazard(rows[(e[3], e[1])][e[2]])]
        if len(hz) < nh:
            raise ValueError(f'{split}: only {len(hz)} hazard states')
        ih = sorted(int(i) for i in rng.choice(len(hz), size=nh, replace=False))
        chosen = {hz[i][:3] for i in ih}
        rest = [e for e in el if e[:3] not in chosen]
        iu = sorted(int(i) for i in rng.choice(len(rest), size=nu, replace=False))
        sel = [[hz[i][3], hz[i][1], hz[i][2], 'hazard'] for i in ih] + [[rest[i][3], rest[i][1], rest[i][2], 'uniform']
                                                                        for i in iu]
        out[split] = sorted(sel, key=lambda e: (E28R.index(e[0]), e[1], e[2]))
        pools[split] = {'eligible': len(el), 'hazard': len(hz)}
    return out, pools


def fidelity_states(sel):
    import numpy as np
    allst = sel['train'] + sel['held']
    ix = sorted(int(i) for i in np.random.default_rng(FIDELITY_SEED).choice(len(allst), size=N_FIDELITY, replace=False))
    return [allst[i][:3] for i in ix]


def fidelity_action(true):
    hits = [(t, a) for a, t in enumerate(true) if t is not None]
    return min(hits)[1] if hits else 0


def slice_mask(n):
    return [i % 10 == 0 for i in range(n)]


def true_hit(t):
    return t is not None and t <= HIT_H


def v1_hit(t):
    return 0 < t <= HIT_H


def confusion(pred, true):
    """pred, true: flat lists of bools."""
    tp = sum(1 for p, t in zip(pred, true) if p and t)
    fn = sum(1 for p, t in zip(pred, true) if (not p) and t)
    fp = sum(1 for p, t in zip(pred, true) if p and not t)
    tn = sum(1 for p, t in zip(pred, true) if (not p) and not t)
    return {'tp': tp, 'misses': fn, 'false_alarms': fp, 'tn': tn}


def threshold_from_slice(p_neg, fa_target):
    """tau = the (F+1)-th largest learned probability among the slice's true negatives (0.0 if fewer); predict p > tau."""
    s = sorted((float(v) for v in p_neg), reverse=True)
    return s[fa_target] if fa_target < len(s) else 0.0


def cp1_rule(learned, v1):
    m_ok = Fraction(learned['misses']) <= CP1_MISS * v1['misses']
    f_ok = Fraction(learned['false_alarms']) <= CP1_FA * v1['false_alarms']
    un_m = Fraction(learned['misses']) < CP1_MISS * v1['misses'] * (1 - UNAMBIGUOUS_REL)
    un_f = Fraction(learned['false_alarms']) < CP1_FA * v1['false_alarms'] * (1 - UNAMBIGUOUS_REL)
    return {'learned': learned, 'v1': v1, 'misses_pass': bool(m_ok), 'false_alarms_pass': bool(f_ok),
            'miss_ratio': Fraction(learned['misses'], v1['misses']) if v1['misses'] else None,
            'false_alarm_ratio': Fraction(learned['false_alarms'], v1['false_alarms']) if v1['false_alarms'] else None,
            'pass': bool(m_ok and f_ok), 'unambiguous_pass': bool(m_ok and f_ok and un_m and un_f)}


def auc(scores, labels):
    """Mann-Whitney AUC with average ranks for ties."""
    pairs = sorted(zip(scores, labels))
    n1 = sum(1 for _, l in pairs if l)
    n0 = len(pairs) - n1
    if not n1 or not n0:
        return None
    ranks, i = [0.0] * len(pairs), 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        for q in range(i, j + 1):
            ranks[q] = (i + j) / 2 + 1
        i = j + 1
    r1 = sum(r for r, (_, l) in zip(ranks, pairs) if l)
    return (r1 - n1 * (n1 + 1) / 2) / (n1 * n0)


def preregistered():
    if not LEDGER.exists():
        return False
    for line in LEDGER.read_text().splitlines():
        e = json.loads(line)
        if e.get('kind') == 'experiment_plan' and PREREG_MARK in e.get('intervention', ''):
            return True
    return False


def model_path(cand):
    return M63_DIR / cand / 'model.pt'


def model_sha(cand):
    for line in (M63_DIR / 'SHA256SUMS').read_text().splitlines():
        d, _, r = line.partition('  ')
        if r.strip() == f'{cand}/model.pt':
            return d
    raise KeyError(cand)


# ------------------------------------------------------------------ native children
def _single_thread():
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def cmd_rollout(a):
    """One E28r child episode (Stage 3 Easy 10k) through torch_ppo.evaluate with a read-only spy env."""
    import m54_stage3_curriculum as m54
    import m77_laser_tti as m77
    seed = int(a.seed)
    if not allowed_seed(seed, a.check) or (not a.check and not preregistered()):
        sys.exit('seed not allowed / not preregistered')
    if not a.check and child_of_seed(seed) != a.cand:
        sys.exit('seed belongs to another child')
    if a.cand not in E28R or sha256(model_path(a.cand)) != model_sha(a.cand):
        sys.exit('model sha256 mismatch')
    _single_thread()
    m54._install()
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig, REWARD_PRESETS
    rows = []
    base = torch_ppo.TaiseiEnv

    class Spy(base):
        def reset(self, *args, **kw):
            out = super().reset(*args, **kw)
            self._o = out[0]
            st = self.prev[0]
            if int(st.difficulty) != 1 or int(st.stage_id) != 3:
                raise RuntimeError('stage / difficulty mismatch')
            return out

        def step(self, action):
            o = self._o
            st, arr = self.prev
            p = st.player
            x = torch_ppo.skill_features(o)
            out = super().step(action)
            rows.append({'k': len(rows), 'move': int(action[0]), 'skill': int(action[1]),
                         'alive': bool(o['skill_state'][0]), 'invulnerable': bool(o['player'][7]),
                         'tti': decode_tti([float(v) for v in x[TTI0:TTI0 + N_ACT]]),
                         'laser_px': m77.nearest_laser_px(arr, p.position.x, p.position.y),
                         'digest_after': int(out[4]['digest'])})
            self._o = out[0]
            return out
    torch_ppo.TaiseiEnv = Spy
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=3, difficulty=1, practice=False,
                    max_frames=S3_CAP, **REWARD_PRESETS['v2.1'])
    t0 = time.time()
    reps = torch_ppo.evaluate(cfg, str(model_path(a.cand)), episodes=1, seed=seed, sampled=False,
                              force_skill_none=True, movement_mask=True)
    write_gz(f'{a.out_prefix}.steps.jsonl.gz', rows)
    r = dict(reps[0])
    meta = {'cand': a.cand, 'seed': seed, 'decisions': len(rows), 'alive_frames': r['alive_frames'],
            'deaths': r['deaths'], 'frames': r['frames'], 'truncated': bool(r.get('truncated')),
            'bombs': int(r.get('bomb_attempts') or 0) + int(r.get('bomb_uses_confirmed') or 0),
            'hazard_decisions': sum(1 for x in rows if hazard(x)), 'wall_s': round(time.time() - t0, 1),
            'model_sha256': sha256(model_path(a.cand))}
    pathlib.Path(f'{a.out_prefix}.json').write_text(json.dumps(meta, sort_keys=True) + '\n')
    print(json.dumps(meta))
    sys.stdout.flush()
    os._exit(0)


def cmd_label(a):
    """Shim process (single-threaded): replay the committed rollout in the policy's environment (TSKILL3 v1 installed;
    digest_after checked at every decision); at each selected k record the 612-feature policy input and fork 18
    hold-60 children (M77's hold_continuation through oracle_lookahead.fork_lookahead, unchanged)."""
    import m54_stage3_curriculum as m54
    import m77_laser_tti as m77
    import oracle_lookahead as ol
    seed = int(a.seed)
    if not allowed_seed(seed, a.check) or (not a.check and not preregistered()):
        sys.exit('seed not allowed / not preregistered')
    _single_thread()
    m54._install()
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig, REWARD_PRESETS
    ol.continuation = m77.hold_continuation
    steps = read_gz(f'{a.rollout_prefix}.steps.jsonl.gz')
    ks = sorted(int(k) for k in a.ks.split(','))
    want = set(ks)
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=3, difficulty=1, practice=False,
                    max_frames=S3_CAP, **REWARD_PRESETS['v2.1'])
    out, look, t0 = [], 0, time.time()
    with torch_ppo.TaiseiEnv(cfg) as env:
        obs, _ = env.reset(seed=seed)
        for k in range(ks[-1] + 1):
            if k in want:
                x = [float(v) for v in torch_ppo.skill_features(obs)]
                if len(x) != X_DIM or decode_tti(x[TTI0:TTI0 + N_ACT]) != steps[k]['tti']:
                    raise RuntimeError(f'policy input differs from the rollout at decision {k}')
                res, _, _ = ol.fork_lookahead(env, obs, list(range(N_ACT)), 1, HIT_RULE)
                true = [res[q]['death_frame'] for q in range(N_ACT)]
                look += sum(res[q]['frames'] for q in range(N_ACT))
                out.append({'cand': a.cand, 'seed': seed, 'k': k, 'x': pack_x(x), 'tti': steps[k]['tti'],
                            'true': true, 'digests': [res[q]['digest_seq_sha256'] for q in range(N_ACT)],
                            'laser_px': steps[k]['laser_px']})
            r = steps[k]
            obs, _, _, _, info = env.step((r['move'], r['skill']))
            if int(info['digest']) != r['digest_after']:
                raise RuntimeError(f'replay digest mismatch at decision {k}')
    write_gz(a.out, out)
    meta = {'seed': seed, 'states': len(out), 'replayed': ks[-1] + 1, 'lookahead': look,
            'wall_s': round(time.time() - t0, 1)}
    print(json.dumps(meta))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ orchestration helpers
class Budget:
    def __init__(self, path, limit):
        self.path, self.limit, self.lock = pathlib.Path(path), int(limit), threading.Lock()
        self.meta = json.loads(self.path.read_text()) if self.path.exists() else {'charged': {}, 'jobs': []}
        self.reserved = {}

    def total(self):
        return sum(self.meta['charged'].values()) + sum(self.reserved.values())

    def reserve(self, k, worst):
        with self.lock:
            if self.total() + worst > self.limit:
                return False
            self.reserved[k] = worst
            return True

    def settle(self, k, used, job):
        with self.lock:
            self.reserved.pop(k, None)
            self.meta['charged'][k] = int(used)
            self.meta['jobs'].append(job)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.meta, indent=1, sort_keys=True) + '\n')


def _env(shim=None):
    e = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    if shim:
        e.update(TAISEI_LOG_ASYNC='0', LD_PRELOAD=shim + (':' + os.environ['LD_PRELOAD'] if os.environ.get('LD_PRELOAD') else ''))
    return e


def _run(cmd, log, env, timeout=4 * 3600):
    import subprocess
    t0 = time.time()
    pathlib.Path(log).parent.mkdir(parents=True, exist_ok=True)
    with open(log, 'w') as f:
        try:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = -9
    return rc, round(time.time() - t0, 1)


def _last_json(log):
    lines = [l for l in pathlib.Path(log).read_text().splitlines() if l.startswith('{')]
    return json.loads(lines[-1]) if lines else {}


def pool_run(jobs, n):
    import queue
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    errs = []

    def work():
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            try:
                j()
            except Exception as exc:  # noqa: BLE001
                errs.append(repr(exc))
    ts = [threading.Thread(target=work) for _ in range(max(1, n))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return errs


def _lib(a):
    return ['--library', a.library, '--resource-path', a.resource_path]


def rollout_dir(cand, results=RESULTS):
    return pathlib.Path(results) / ROLLOUT_JOB / cand.replace('e28r_s3ppo_of_', 'roll-')


def label_dir(cand, results=RESULTS):
    return pathlib.Path(results) / LABEL_JOB / cand.replace('e28r_s3ppo_of_', 'label-')


def check_manifest(d):
    d = pathlib.Path(d)
    bad = []
    for line in (d / 'SHA256SUMS').read_text().splitlines():
        h, _, rel = line.partition('  ')
        if not (d / rel).exists() or sha256(d / rel) != h:
            bad.append(rel)
    return bad


# ------------------------------------------------------------------ runner entries (run_job.py)
def cmd_runner_rollouts(a):
    """Runner job: the 14 rollouts (10 train + 4 held-out seeds) of one child, `nproc` processes."""
    if not preregistered():
        sys.exit('needs the M83 preregistration')
    out = pathlib.Path(a.out_dir)
    cand = a.cand
    seeds = TRAIN[cand] + HELD[cand]
    bud = Budget(out / 'budget.json', 14 * (S3_CAP + EP_SLACK))

    def job(s):
        pre = out / 'rollouts' / str(s)
        if not bud.reserve(str(s), S3_CAP + EP_SLACK):
            raise RuntimeError('rollout hard stop')
        rc, wall = _run(ME + ['rollout', *_lib(a), '--cand', cand, '--seed', str(s), '--out-prefix', str(pre)],
                        out / 'rollouts' / f'{s}.log', _env())
        used = json.loads(pathlib.Path(f'{pre}.json').read_text())['decisions'] if rc == 0 else S3_CAP + EP_SLACK
        bud.settle(str(s), used, {'seed': s, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'rollout {s} rc {rc}')
    errs = pool_run([lambda s=s: job(s) for s in seeds], a.nproc)
    (out / 'rollouts_summary.json').write_text(json.dumps({'cand': cand, 'errors': errs,
                                                           'decisions': sum(bud.meta['charged'].values())},
                                                          sort_keys=True) + '\n')
    return 1 if errs else 0


def cmd_runner_labels(a):
    """Runner job: label one child's selected states (committed selection + committed rollouts, manifests checked),
    `label_procs` shim processes; then the fidelity re-check for this child's fidelity states (plain processes)."""
    import m77_laser_tti as m77  # noqa: F401  (pinned module; imported by the children)
    if not preregistered():
        sys.exit('needs the M83 preregistration')
    out = pathlib.Path(a.out_dir)
    cand = a.cand
    sel = json.loads((OUT_DIR / 'cp1' / 'selection.json').read_text())
    rdir = rollout_dir(cand)
    bad = check_manifest(rdir)
    if bad:
        sys.exit(f'rollout manifest mismatch: {bad[:3]}')
    per_seed = {}
    for c, s, k, _ in sel['train'] + sel['held']:
        if c == cand:
            per_seed.setdefault(s, []).append(k)
    bud = Budget(out / 'budget.json', LABEL_HARD_STOP // 3)

    def job(s):
        ks = sorted(per_seed[s])
        worst = ks[-1] + 1 + len(ks) * N_ACT * HOLD_H
        if not bud.reserve(str(s), worst):
            raise RuntimeError('label hard stop')
        dst = out / 'labels' / f'{s}.jsonl.gz'
        rc, wall = _run(ME + ['label', *_lib(a), '--cand', cand, '--seed', str(s), '--ks', ','.join(map(str, ks)),
                              '--rollout-prefix', str(rdir / 'rollouts' / str(s)), '--out', str(dst)],
                        out / 'labels' / f'{s}.log', _env(a.nothreads_shim))
        meta = _last_json(out / 'labels' / f'{s}.log') if rc == 0 else {}
        used = meta.get('replayed', 0) + meta.get('lookahead', 0) if rc == 0 else worst
        bud.settle(str(s), used, {'seed': s, 'rc': rc, 'wall_s': wall, **meta})
        if rc != 0:
            raise RuntimeError(f'label {s} rc {rc}')
    errs = pool_run([lambda s=s: job(s) for s in sorted(per_seed)], a.label_procs)
    fid = []
    if not errs:
        fs = [f for f in fidelity_states(sel) if f[0] == cand]
        lab = {}
        for s in sorted(per_seed):
            for r in read_gz(out / 'labels' / f'{s}.jsonl.gz'):
                lab[(r['seed'], r['k'])] = r

        def fjob(c, s, k):
            r = lab[(s, k)]
            act = fidelity_action(r['true'])
            one = out / 'fidelity' / f'{s}_{k}.labels.jsonl.gz'
            write_gz(one, [{'k': k, 'digests': {str(act): r['digests'][act]}, 'true': {str(act): r['true'][act]}}])
            worst = k + HOLD_H + 1
            if not bud.reserve(f'fid_{s}_{k}', worst):
                raise RuntimeError('label hard stop (fidelity)')
            res = out / 'fidelity' / f'{s}_{k}.json'
            rc, wall = _run(ME + ['fresh', *_lib(a), '--seed', str(s), '--k', str(k), '--action', str(act),
                                  '--rollout-prefix', str(rdir / 'rollouts' / str(s)), '--labels', str(one),
                                  '--out', str(res)], out / 'fidelity' / f'{s}_{k}.log', _env())
            d = json.loads(res.read_text()) if rc == 0 else {}
            bud.settle(f'fid_{s}_{k}', d.get('frames', worst), {'fid': [s, k, act], 'rc': rc, 'wall_s': wall})
            fid.append({'seed': s, 'k': k, 'action': act, 'rc': rc, 'match': bool(d.get('match'))})
        errs += pool_run([lambda f=f: fjob(*f) for f in fs], a.nproc)
    (out / 'labels_summary.json').write_text(json.dumps({'cand': cand, 'errors': errs, 'fidelity': fid,
                                                         'decisions': sum(bud.meta['charged'].values())},
                                                        sort_keys=True) + '\n')
    return 1 if errs else 0


def cmd_fresh(a):
    """Fidelity child (plain process, no shim, no fork): replay to k, hold `action` with M77's hold_continuation;
    digest-sequence sha256 and hit frame must equal the fork child's."""
    import m77_laser_tti as m77
    from native_rl.env import EnvConfig, TaiseiEnv, REWARD_PRESETS
    steps = read_gz(f'{a.rollout_prefix}.steps.jsonl.gz')
    lab = read_gz(a.labels)[0]
    k, act = int(a.k), int(a.action)
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=3, difficulty=1, practice=False,
                    max_frames=S3_CAP, **REWARD_PRESETS['v2.1'])
    with TaiseiEnv(cfg) as env:
        obs, _ = env.reset(seed=int(a.seed))
        for r in steps[:k]:
            obs, _, _, _, info = env.step((r['move'], r['skill']))
            if int(info['digest']) != r['digest_after']:
                raise RuntimeError('replay digest mismatch')
        o = m77.hold_continuation(env, obs, act, int(obs['deaths']))
    res = {'k': k, 'action': act, 'frames': k + o['frames'], 'death_frame': o['death_frame'],
           'match': o['digest_seq_sha256'] == lab['digests'][str(act)] and o['death_frame'] == lab['true'][str(act)]}
    pathlib.Path(a.out).write_text(json.dumps(res, sort_keys=True) + '\n')
    print(json.dumps(res))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ local: selection, data, training, CP1
def load_rollouts(results=RESULTS):
    rows, meta = {}, {}
    for c in E28R:
        d = rollout_dir(c, results)
        bad = check_manifest(d)
        if bad:
            raise RuntimeError(f'{d}: manifest mismatch {bad[:3]}')
        for s in TRAIN[c] + HELD[c]:
            rows[(c, s)] = read_gz(d / 'rollouts' / f'{s}.steps.jsonl.gz')
            meta[(c, s)] = json.loads((d / 'rollouts' / f'{s}.json').read_text())
    return rows, meta


def cmd_select(a):
    rows, meta = load_rollouts(a.results_dir)
    sel, pools = select_states(rows)
    out = pathlib.Path(a.out_dir) / 'cp1'
    out.mkdir(parents=True, exist_ok=True)
    res = {'train': sel['train'], 'held': sel['held'], 'pools': pools, 'rng': SELECT_SEED,
           'fidelity_states': fidelity_states(sel),
           'rollouts': {f'{c}/{s}': {k: v for k, v in m.items() if k != 'model_sha256'} for (c, s), m in meta.items()},
           'rollout_decisions': sum(m['decisions'] for m in meta.values())}
    (out / 'selection.json').write_text(json.dumps(res, sort_keys=True) + '\n')
    print(json.dumps({'pools': pools, 'rollout_decisions': res['rollout_decisions']}))
    return 0


def load_labels(results=RESULTS):
    lab = {}
    for c in E28R:
        d = label_dir(c, results)
        bad = check_manifest(d)
        if bad:
            raise RuntimeError(f'{d}: manifest mismatch {bad[:3]}')
        for p in sorted((d / 'labels').glob('*.jsonl.gz')):
            for r in read_gz(p):
                lab[(r['cand'], r['seed'], r['k'])] = r
    return lab


def dataset(sel_rows, lab):
    X, T, V1, meta = [], [], [], []
    for c, s, k, kind in sel_rows:
        r = lab[(c, s, k)]
        X.append(unpack_x(r['x']))
        T.append([true_hit(t) for t in r['true']])
        V1.append([v1_hit(t) for t in r['tti']])
        meta.append({'cand': c, 'seed': s, 'k': k, 'kind': kind,
                     'laser': r['laser_px'] is not None and r['laser_px'] <= PROXIMITY_PX})
    return X, T, V1, meta


class MLP:
    @staticmethod
    def build():
        import torch
        return torch.nn.Sequential(torch.nn.Linear(X_DIM, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256),
                                   torch.nn.ReLU(), torch.nn.Linear(256, N_ACT))


def train_predictor(X, T, epochs=200, patience=20, batch=256, lr=1e-3):
    import numpy as np
    import torch
    _single_thread()
    torch.manual_seed(TORCH_SEED)
    X, T = np.asarray(X, dtype=np.float32), np.asarray(T, dtype=np.float32)
    sl = np.asarray(slice_mask(len(X)))
    Xf, Tf, Xs, Ts = X[~sl], T[~sl], X[sl], T[sl]
    mu, sd = Xf.mean(0), Xf.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
    net = MLP.build()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = torch.nn.BCEWithLogitsLoss()
    xf, tf = torch.from_numpy((Xf - mu) / sd), torch.from_numpy(Tf)
    xs, ts = torch.from_numpy((Xs - mu) / sd), torch.from_numpy(Ts)
    g = torch.Generator().manual_seed(TORCH_SEED)
    best, best_state, bad, hist = None, None, 0, []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xf), generator=g)
        for i in range(0, len(xf), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = lossf(net(xf[idx]), tf[idx])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(lossf(net(xs), ts))
            trl = float(lossf(net(xf), tf))
        hist.append([ep, round(trl, 6), round(vl, 6)])
        if best is None or vl < best:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    return net, mu, sd, {'history': hist, 'best_slice_loss': best, 'epochs_run': len(hist),
                         'n_fit': int((~sl).sum()), 'n_slice': int(sl.sum())}


def predict(net, mu, sd, X):
    import numpy as np
    import torch
    with torch.no_grad():
        x = torch.from_numpy((np.asarray(X, dtype=np.float32) - mu) / sd)
        return torch.sigmoid(net(x)).numpy()


def save_predictor(path, net, mu, sd, tau, info):
    import torch
    torch.save({'state_dict': net.state_dict(), 'mu': mu.tolist(), 'sd': sd.tolist(), 'tau': float(tau),
                'arch': [X_DIM, 256, 256, N_ACT], 'info': info}, path)


def load_predictor(path):
    import numpy as np
    import torch
    d = torch.load(path, map_location='cpu', weights_only=False)
    net = MLP.build()
    net.load_state_dict(d['state_dict'])
    net.eval()
    return net, np.asarray(d['mu'], dtype=np.float32), np.asarray(d['sd'], dtype=np.float32), d['tau'], d


def flat(rows):
    return [v for r in rows for v in r]


def cmd_train(a):
    sel = json.loads((pathlib.Path(a.out_dir) / 'cp1' / 'selection.json').read_text())
    lab = load_labels(a.results_dir)
    X, T, V1, meta = dataset(sel['train'], lab)
    net, mu, sd, info = train_predictor(X, T)
    sl = slice_mask(len(X))
    Xs = [x for x, m in zip(X, sl) if m]
    Ts = [t for t, m in zip(T, sl) if m]
    V1s = [v for v, m in zip(V1, sl) if m]
    P = predict(net, mu, sd, Xs)
    fa_v1 = confusion(flat(V1s), flat(Ts))['false_alarms']
    p_neg = [float(P[i][q]) for i in range(len(Ts)) for q in range(N_ACT) if not Ts[i][q]]
    tau = threshold_from_slice(p_neg, fa_v1)
    lc = confusion([float(p) > tau for p in P.reshape(-1)], flat(Ts))
    info.update(tau=tau, slice_v1=confusion(flat(V1s), flat(Ts)), slice_learned=lc)
    out = pathlib.Path(a.out_dir) / 'cp1'
    save_predictor(out / 'predictor.pt', net, mu, sd, tau, {k: v for k, v in info.items() if k != 'history'})
    (out / 'train.json').write_text(json.dumps(info, sort_keys=True, default=float) + '\n')
    print(json.dumps({k: v for k, v in info.items() if k != 'history'}, default=float))
    return 0


def cp1_compute(out_dir, results=RESULTS):
    out = pathlib.Path(out_dir) / 'cp1'
    if not (out / 'predictor.pt').exists():
        return {'verdict': 'INCOMPLETE'}
    sel = json.loads((out / 'selection.json').read_text())
    lab = load_labels(results)
    X, T, V1, meta = dataset(sel['held'], lab)
    net, mu, sd, tau, _ = load_predictor(out / 'predictor.pt')
    P = predict(net, mu, sd, X)
    learned = [[float(P[i][q]) > tau for q in range(N_ACT)] for i in range(len(X))]
    rule = cp1_rule(confusion(flat(learned), flat(T)), confusion(flat(V1), flat(T)))
    # report only
    v1_score = [[(1 - t / 60) if t > 0 else 0.0 for t in lab[(c, s, k)]['tti']] for c, s, k, _ in sel['held']]
    bins = []
    pf, tf = [float(p) for p in P.reshape(-1)], flat(T)
    for b in range(10):
        lo, hi = b / 10, (b + 1) / 10
        ix = [i for i, p in enumerate(pf) if lo <= p < hi or (b == 9 and p == 1.0)]
        bins.append({'bin': [lo, hi], 'n': len(ix), 'mean_p': round(sum(pf[i] for i in ix) / len(ix), 4) if ix else None,
                     'hit_rate': round(sum(tf[i] for i in ix) / len(ix), 4) if ix else None})
    by_class = {}
    for name, f in (('laser_proximate', lambda m: m['laser']), ('not_laser_proximate', lambda m: not m['laser']),
                    ('hazard_sampled', lambda m: m['kind'] == 'hazard'), ('uniform_sampled', lambda m: m['kind'] == 'uniform')):
        ix = [i for i, m in enumerate(meta) if f(m)]
        by_class[name] = {'states': len(ix),
                          'learned': confusion(flat([learned[i] for i in ix]), flat([T[i] for i in ix])),
                          'v1': confusion(flat([V1[i] for i in ix]), flat([T[i] for i in ix]))}
    return {'rule': rule, 'verdict': 'PASS' if rule['pass'] else 'FAIL', 'tau': tau, 'held_states': len(X),
            'pairs': len(X) * N_ACT, 'true_hits': sum(tf),
            'auc': {'learned': auc(pf, tf), 'v1': auc(flat(v1_score), tf)}, 'calibration': bins,
            'errors_by_class': by_class}


def cmd_cp1(a):
    res = cp1_compute(a.out_dir, a.results_dir)
    (pathlib.Path(a.out_dir) / 'cp1' / 'cp1.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'tau', 'true_hits')}, default=str))
    print(json.dumps(res.get('rule'), default=str))
    return 0


# ------------------------------------------------------------------ checks (before the preregistration)
def used_ranges():
    import m77_laser_tti as m77
    return m77.used_ranges() + [(112000, 112999), (113000, 113999), (114000, 114999), (115000, 115999)]


def seed_scan():
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    import m74_gate_teacher as m74
    vals, files = m72.evidence_seed_values(skip_prefix='m83_')
    evs = [json.loads(l) for l in LEDGER.read_text().splitlines()]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    blk = BLOCK
    hits = [[f, v] for f, v in vals if blk[0] <= v <= blk[1]]
    lh = [[i, v] for i, v in led if blk[0] <= v <= blk[1]]
    uo = [u for u in used_ranges() if m74.overlaps(u, blk)]
    return {'block': list(blk), 'evidence_overlaps': len(hits), 'first': hits[:5], 'files_scanned': files,
            'seed_integers_scanned': len(vals), 'ledger_seed_key_hits': lh[:5], 'used_or_forbidden_overlaps': uo,
            'in_lane_b': 110000 <= blk[0] and blk[1] <= 119999, 'free': not hits and not lh and not uo}


def cmd_checks(a):
    """Seed scan + pipeline check on CHECK_SEED (child 48500): rollout, label 4 states (2 hazard, 2 uniform by
    default_rng(8399) over its eligible decisions), fresh fidelity on 2 of them; no CP1 seed, no criterion."""
    import numpy as np
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    scan = seed_scan()
    (out / 'seed_scan.json').write_text(json.dumps(scan, indent=1, sort_keys=True) + '\n')
    c, s = E28R[0], CHECK_SEED
    w = pathlib.Path(a.work_dir)
    w.mkdir(parents=True, exist_ok=True)
    pre = w / f'check_{s}'
    rc, wall_r = _run(ME + ['rollout', *_lib(a), '--cand', c, '--seed', str(s), '--check', '--out-prefix', str(pre)],
                      w / 'check_rollout.log', _env())
    if rc != 0:
        sys.exit(f'check rollout rc {rc}')
    rows = read_gz(f'{pre}.steps.jsonl.gz')
    el = [r for r in rows if eligible(r)]
    hz = [r['k'] for r in el if hazard(r)]
    un = [r['k'] for r in el if not hazard(r)]
    rng = np.random.default_rng(8399)
    ks = sorted([hz[int(i)] for i in rng.choice(len(hz), 2, replace=False)] +
                [un[int(i)] for i in rng.choice(len(un), 2, replace=False)])
    rc, wall_l = _run(ME + ['label', *_lib(a), '--cand', c, '--seed', str(s), '--check', '--ks', ','.join(map(str, ks)),
                            '--rollout-prefix', str(pre), '--out', str(w / 'check_labels.jsonl.gz')],
                      w / 'check_label.log', _env(a.nothreads_shim))
    if rc != 0:
        sys.exit(f'check label rc {rc}')
    lmeta = _last_json(w / 'check_label.log')
    lab = read_gz(w / 'check_labels.jsonl.gz')
    fid, fframes = [], 0
    for r in lab[:2]:
        act = fidelity_action(r['true'])
        one = w / f'check_fid_{r["k"]}.labels.jsonl.gz'
        write_gz(one, [{'k': r['k'], 'digests': {str(act): r['digests'][act]}, 'true': {str(act): r['true'][act]}}])
        res = w / f'check_fid_{r["k"]}.json'
        rc, _ = _run(ME + ['fresh', *_lib(a), '--seed', str(s), '--k', str(r['k']), '--action', str(act),
                           '--rollout-prefix', str(pre), '--labels', str(one), '--out', str(res)],
                     w / f'check_fid_{r["k"]}.log', _env())
        d = json.loads(res.read_text()) if rc == 0 else {}
        fframes += d.get('frames', 0)
        fid.append({'k': r['k'], 'action': act, 'rc': rc, 'match': bool(d.get('match'))})
    rmeta = json.loads(pathlib.Path(f'{pre}.json').read_text())
    x0 = unpack_x(lab[0]['x'])
    res = {'seed_scan_free': scan['free'], 'check_seed': s, 'child': c,
           'rollout': {k: v for k, v in rmeta.items() if k != 'model_sha256'},
           'label_states': ks, 'label_meta': lmeta, 'x_dim': len(x0),
           'x_tti_equals_rollout': all(decode_tti(unpack_x(r['x'])[TTI0:TTI0 + N_ACT]) == r['tti'] for r in lab),
           'true_hits_per_state': [sum(1 for t in r['true'] if t is not None) for r in lab],
           'fidelity': fid,
           'decisions': rmeta['decisions'] + lmeta.get('replayed', 0) + lmeta.get('lookahead', 0) + fframes,
           'note': 'pipeline check on lane-B check seed 116500 (not a CP1 seed); no criterion uses it'}
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps(res))
    return 0



# ------------------------------------------------------------------ CP2 / CP3 (closed loop; rule fixed in the prereg)
CP2_RATIO, CP2_VS_SHIELD = Fraction(108, 100), Fraction(103, 100)
CP2_HARD_STOP, CP3_HARD_STOP = 1_500_000, 1_500_000
S1_CAP = 20_000
M81_H_STAR = 30


def learned_shield_action(p, masked_logits, chosen, tau):
    """(action, overridden). p: 18 predicted P(hit within 30 | hold a); masked_logits: the policy's wall-masked
    logits (-inf = masked); chosen: the policy's action. If p(chosen) > tau and some valid action has p <= tau, play the
    valid action of lowest p (ties: higher logit first, then lower index); else chosen."""
    import math
    lg = [float(v) for v in masked_logits]
    valid = [a for a in range(N_ACT) if lg[a] != -math.inf]
    chosen = int(chosen)
    if chosen not in valid:
        raise ValueError('chosen action is masked')
    if not float(p[chosen]) > tau or not any(float(p[a]) <= tau for a in valid):
        return chosen, False
    best = sorted(valid, key=lambda a: (float(p[a]), -lg[a], a))[0]
    return best, best != chosen


class LearnedGuard:
    """torch_ppo.evaluate movement_guard: M81's ShieldGuard with the predictor swapped (same capture, same mask call,
    same fail-closed argmax assertion)."""
    def __init__(self, cap, predictor_path):
        self.cap, self.rows = cap, []
        self.net, self.mu, self.sd, self.tau, _ = load_predictor(predictor_path)

    def __call__(self, obs, move):
        import torch
        from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
        lg = apply_movement_mask(self.cap.logits, [movement_action_mask(obs)])
        if int(lg.argmax(dim=1).item()) != int(move):
            raise RuntimeError('guard: policy argmax != evaluate action (fail closed)')
        x = self.cap.x[0].numpy()
        with torch.no_grad():
            p = torch.sigmoid(self.net(torch.from_numpy((x - self.mu) / self.sd).unsqueeze(0)))[0].tolist()
        a, over = learned_shield_action(p, lg[0].tolist(), int(move), self.tau)
        self.rows.append([int(move), int(a), int(over), round(p[int(move)], 5), round(p[int(a)], 5)])
        return int(a)


def cmd_episode(a):
    """One closed-loop episode of an E28r child (M81's harness): arm none / shield (M81, h* = 30) / learned."""
    import m54_stage3_curriculum as m54
    import m81_tti_shield as m81
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig, REWARD_PRESETS
    _single_thread()
    m54._install()
    seed = int(a.seed)
    ok = (seed in CL_SEEDS or (a.check and seed == CHECK_SEED) or (a.cp3 and seed in DEV and a.arm == 'learned'))
    if seed in SEALED or not ok:
        sys.exit('M83 episodes: 117500-117515 (CP2), 116500 (check), dev seeds only as CP3 LEARNED episodes')
    if a.cand not in E28R or sha256(model_path(a.cand)) != model_sha(a.cand):
        sys.exit('model sha256 mismatch')
    cap_frames = S3_CAP if a.stage == 3 else S1_CAP
    diff = int(a.difficulty)
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=a.stage, difficulty=diff,
                    practice=False, max_frames=cap_frames, **REWARD_PRESETS['v2.1'])
    orig, holder = torch_ppo.load_policy, {}

    def load(path, device):
        model, meta = orig(path, device)
        holder['cap'] = m81.Capture(model)
        return model, meta
    guard = None
    if a.arm in ('shield', 'learned'):
        torch_ppo.load_policy = load

        class G:
            def __call__(self, obs, move):
                if 'g' not in holder:
                    holder['g'] = (m81.ShieldGuard(holder['cap'], M81_H_STAR) if a.arm == 'shield'
                                   else LearnedGuard(holder['cap'], a.predictor))
                return holder['g'](obs, move)
        guard = G()
    trace, full = [], []
    t0 = time.time()

    def cb(r):
        trace.append([r['movement_action'], r['movement_before_guard'], int(r['movement_guard_applied']),
                      int(r['pre']['alive']), int(r['post']['alive']), int(r['pre']['deaths'])])
        full.append({'pre': r['pre'], 'post': r['post'], 'seed': r['seed'], 'action_index': r['action_index']})
    reps = torch_ppo.evaluate(cfg, str(model_path(a.cand)), episodes=1, seed=seed, sampled=False, trace_callback=cb,
                              force_skill_none=True, movement_mask=True, movement_guard=guard)
    rep = dict(reps[0])
    import m7_stage3_lasers as m7
    fatal = m7.classify_fatal(full)
    fatal.pop('events', None)
    rows = holder['g'].rows if 'g' in holder else []
    res = {'cand': a.cand, 'arm': a.arm, 'stage': a.stage, 'difficulty': diff, 'seed': seed, 'cap': cap_frames,
           'report': rep, 'decisions': len(trace), 'overrides': sum(r[2] for r in trace), 'fatal': fatal,
           'wall_s': round(time.time() - t0, 1), 'model_sha256': sha256(model_path(a.cand)),
           'predictor_sha256': sha256(a.predictor) if a.arm == 'learned' else None}
    prefix = pathlib.Path(a.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    write_gz(f'{prefix}.trace.jsonl.gz', trace)
    if rows:
        write_gz(f'{prefix}.guard.jsonl.gz', rows)
    pathlib.Path(f'{prefix}.json').write_text(json.dumps(res, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'report'}, default=str))
    sys.stdout.flush()
    os._exit(0)


def _episode_jobs(a, out, bud, specs, predictor):
    def job(stage, diff, c, s, arm):
        key = f's{stage}d{diff}_{c}_{s}_{arm}'
        prefix = out / f's{stage}d{diff}' / c / arm / str(s)
        if pathlib.Path(f'{prefix}.json').exists():
            return
        worst = (S3_CAP if stage == 3 else S1_CAP) + EP_SLACK
        if not bud.reserve(key, worst):
            raise RuntimeError('hard stop')
        prefix.parent.mkdir(parents=True, exist_ok=True)
        cmd = ME + ['episode', *_lib(a), '--cand', c, '--stage', str(stage), '--difficulty', str(diff), '--seed',
                    str(s), '--arm', arm, '--predictor', str(predictor), '--out-prefix', str(prefix)]
        if s in DEV:
            cmd.append('--cp3')
        rc, wall = _run(cmd, f'{prefix}.log', _env())
        used = json.loads(pathlib.Path(f'{prefix}.json').read_text())['decisions'] if rc == 0 else worst
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{prefix}.log').unlink(missing_ok=True)
    return pool_run([lambda j=j: job(*j) for j in specs], a.nproc)


def cmd_cp2(a):
    root = pathlib.Path(a.out_dir)
    cp1 = json.loads((root / 'cp1' / 'cp1.json').read_text())
    if not cp1.get('rule', {}).get('unambiguous_pass'):
        sys.exit('CP2 needs an unambiguous CP1 pass')
    out = root / 'cp2'
    bud = Budget(out / 'budget.json', CP2_HARD_STOP)
    specs = [(3, 1, c, s, arm) for c in E28R for s in CL_SEEDS for arm in ('none', 'learned', 'shield')]
    errs = _episode_jobs(a, out, bud, specs, root / 'cp1' / 'predictor.pt')
    res = cp2_compute(a.out_dir)
    res['errors'] = errs
    (out / 'cp2.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('verdict', 'decisions')}, default=str))
    return 0


def m81_cp2_verdict():
    p = HERE / 'evidence' / 'm81_tti_shield_20261209' / 'cp2' / 'cp2.json'
    return json.loads(p.read_text()).get('verdict') if p.exists() else None


def cp2_compute(out_dir):
    import m81_tti_shield as m81
    out = pathlib.Path(out_dir) / 'cp2'
    vals, shield_means = {}, {}
    for c in E28R:
        v = {'none': [], 'shield': [], 'bombs': 0}
        sh = []
        for s in CL_SEEDS:
            eps = {arm: out / 's3d1' / c / arm / f'{s}.json' for arm in ('none', 'learned', 'shield')}
            if not all(p.exists() for p in eps.values()):
                return {'verdict': 'INCOMPLETE', 'decisions': None}
            e = {arm: json.loads(p.read_text()) for arm, p in eps.items()}
            v['none'].append(m81.episode_value(e['none']['report']))
            v['shield'].append(m81.episode_value(e['learned']['report']))     # cp2_rule's 'shield' = LEARNED here
            v['bombs'] += m81.bombs(e['none']['report']) + m81.bombs(e['learned']['report'])
            sh.append(m81.episode_value(e['shield']['report']))
        vals[c], shield_means[c] = v, Fraction(sum(sh), len(sh))
    rule = m81.cp2_rule(vals)
    learned_arm = rule['arm_mean']['shield']
    shield_arm = sum(shield_means.values()) / len(shield_means)
    m81v = m81_cp2_verdict()
    vs = {'applies': m81v == 'PASS', 'm81_cp2_verdict': m81v, 'ratio': learned_arm / shield_arm,
          'pass': learned_arm >= CP2_VS_SHIELD * shield_arm,
          'unambiguous': learned_arm > CP2_VS_SHIELD * shield_arm * (1 + UNAMBIGUOUS_REL)}
    ok = rule['pass'] and (vs['pass'] or not vs['applies'])
    un = rule['unambiguous_pass'] and (vs['unambiguous'] or not vs['applies'])
    import m81_tti_shield as m81b
    mech = m81b.mechanism_report({('s3', c, arm): [out / 's3d1' / c / arm / str(x) for x in CL_SEEDS]
                                  for c in E28R for arm in ('none', 'learned', 'shield')})
    bud = json.loads((out / 'budget.json').read_text()) if (out / 'budget.json').exists() else {'charged': {}}
    return {'rule_learned_vs_none': rule, 'note': "cp2_rule keys: 'shield' = LEARNED arm", 'vs_m81_shield': vs,
            'm81_shield_arm_mean': shield_arm, 'm81_shield_child_means': shield_means, 'pass': bool(ok),
            'unambiguous_pass': bool(un), 'verdict': 'PASS' if ok else 'FAIL', 'mechanism': mech,
            'decisions': sum(bud['charged'].values())}


def cmd_cp3(a):
    root = pathlib.Path(a.out_dir)
    cp2 = cp2_compute(a.out_dir)
    if not cp2.get('unambiguous_pass'):
        sys.exit('CP3 needs an unambiguous CP2 pass')
    out = root / 'cp3'
    bud = Budget(out / 'budget.json', CP3_HARD_STOP)
    dev = sorted(DEV)
    errs = _episode_jobs(a, out, bud, [(3, 1, c, s, 'learned') for c in E28R for s in dev] +
                         [(1, 1, c, s, 'learned') for c in E28R for s in dev], root / 'cp1' / 'predictor.pt')
    if not errs:   # Normal report only while the reservation still fits (report only)
        errs_n = _episode_jobs(a, out, bud, [(1, 2, c, s, 'learned') for c in E28R for s in dev],
                               root / 'cp1' / 'predictor.pt')
    else:
        errs_n = []
    res = cp3_compute(a.out_dir)
    res['errors'], res['normal_report_errors'] = errs, errs_n
    (out / 'cp3.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('verdict', 'decisions')}, default=str))
    return 0


def cp3_compute(out_dir):
    import m81_tti_shield as m81
    out = pathlib.Path(out_dir) / 'cp3'
    dev = sorted(DEV)

    def ep(sd, c, s):
        p = out / sd / c / 'learned' / f'{s}.json'
        return json.loads(p.read_text()) if p.exists() else None
    s3, split, easy, normal = {}, {}, {'clears': 0, 'deaths': 0, 'episodes': 0}, {}
    for c in E28R:
        e3, ee = [ep('s3d1', c, s) for s in dev], [ep('s1d1', c, s) for s in dev]
        if any(e is None for e in e3 + ee):
            return {'verdict': 'INCOMPLETE', 'decisions': None}
        s3[c] = [m81.episode_value(e['report']) for e in e3]
        split[c] = [m81.episode_value(e['report']) for e in e3 if e['seed'] in m81.CP3_SPLIT]
        easy['clears'] += sum(int(bool(e['report']['cleared'])) for e in ee)
        easy['deaths'] += sum(int(e['report'].get('deaths', 0)) for e in ee)
        easy['episodes'] += len(ee)
        en = [e for e in (ep('s1d2', c, s) for s in dev) if e is not None]
        normal[c] = {'episodes': len(en), 'clears': sum(int(bool(e['report']['cleared'])) for e in en),
                     'deaths': sum(int(e['report'].get('deaths', 0)) for e in en)}
    cp2 = cp2_compute(out_dir)
    rule = m81.cp3_rule(s3, split, easy, cp2['rule_learned_vs_none']['arm_ratio'])
    if not json.loads((pathlib.Path(out_dir) / 'cp1' / 'cp1.json').read_text())['rule']['pass']:
        rule['verdict'] = 'FALSIFIED'
    bud = json.loads((out / 'budget.json').read_text()) if (out / 'budget.json').exists() else {'charged': {}}
    return {'rule': rule, 'verdict': rule['verdict'], 'values_s3': s3, 'normal_report': normal,
            'decisions': sum(bud['charged'].values())}


def card_compute(out_dir, results=RESULTS):
    """DATASET_CARD (strategy section 6) for the M83 labelled dataset."""
    sel = json.loads((pathlib.Path(out_dir) / 'cp1' / 'selection.json').read_text())
    lab = load_labels(results)
    fid, runners, label_dec = [], {}, 0
    for c in E28R:
        d = label_dir(c, results)
        sm = json.loads((d / 'labels_summary.json').read_text())
        fid += sm['fidelity']
        label_dec += sm['decisions']
        rj = json.loads((d / 'runner_job.json').read_text())
        rr = json.loads((rollout_dir(c, results) / 'runner_job.json').read_text())
        runners[c] = {'labels_cpu': rj['cpu']['model_name'], 'labels_run': rj['run'].get('GITHUB_RUN_ID'),
                      'rollouts_cpu': rr['cpu']['model_name'], 'rollouts_run': rr['run'].get('GITHUB_RUN_ID')}
    split = {}
    for name in ('train', 'held'):
        rows = [lab[(c, s, k)] for c, s, k, _ in sel[name]]
        T = [[true_hit(t) for t in r['true']] for r in rows]
        V = [[v1_hit(t) for t in r['tti']] for r in rows]
        split[name] = {'states': len(rows), 'pairs': len(rows) * N_ACT,
                       'true_hit30_pairs': sum(map(sum, T)), 'true_hit60_pairs': sum(1 for r in rows for t in r['true'] if t is not None),
                       'states_with_any_hit30': sum(1 for t in T if any(t)), 'v1_hit30_pairs': sum(map(sum, V)),
                       'v1_vs_true': confusion(flat(V), flat(T)),
                       'per_action_hit30': [sum(t[q] for t in T) for q in range(N_ACT)],
                       'laser_proximate_states': sum(1 for r in rows if r['laser_px'] is not None and r['laser_px'] <= PROXIMITY_PX),
                       'hazard_sampled': sum(1 for e in sel[name] if e[3] == 'hazard')}
    return {'dataset': 'M83 hit-predictor states (E28r children, Stage 3 Easy 10k)', 'task': TASK_ID,
            'features': '612-float policy input (torch_ppo.skill_features with TSKILL3 v1), float32 bytes (base64) per state',
            'label': "per action first-hit frame under hold-60 (M77 hold_continuation via oracle_lookahead.fork_lookahead, alive_drop); target hit within 30",
            'sampling': 'default_rng(8300): 1,500 train hazard + 1,500 train uniform + 300 held hazard + 300 held uniform (eligible = alive, not invulnerable, k > 0)',
            'game_seeds': {'train': sorted(s for c in E28R for s in TRAIN[c]), 'held_out': sorted(s for c in E28R for s in HELD[c]),
                           'dev_eval_used': [], 'sealed_used': []},
            'pools': sel['pools'], 'splits': split,
            'fidelity': {'states': len(fid), 'matches': sum(1 for f in fid if f['match']), 'rows': fid},
            'runners': runners, 'decisions': {'rollouts': sel['rollout_decisions'], 'labels_incl_fidelity': label_dec},
            'known_defects': ['Hold-60 ground truth: the action is held for the whole horizon (no reaction); "safe" means safe under holding.',
                              'Selection over-represents hazard states (half of the sample by design).',
                              'Rollouts include the policy forward on runner CPUs (per-vendor numerics); labels re-simulate the committed actions.',
                              'The "M54 fatal class" is reported via the per-state laser-proximity proxy.']}


def cmd_card(a):
    res = card_compute(a.out_dir, a.results_dir)
    (pathlib.Path(a.out_dir) / 'DATASET_CARD.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'fidelity': [res['fidelity']['matches'], res['fidelity']['states']],
                      'splits': {k: {q: v[q] for q in ('true_hit30_pairs', 'v1_vs_true')} for k, v in res['splits'].items()},
                      'decisions': res['decisions']}))
    return 0 if res['fidelity']['matches'] == res['fidelity']['states'] == N_FIDELITY else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('rollout')
    for k in ('library', 'resource-path', 'cand', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--check', action='store_true')
    s = sub.add_parser('label')
    for k in ('library', 'resource-path', 'cand', 'ks', 'rollout-prefix', 'out'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--check', action='store_true')
    s = sub.add_parser('fresh')
    for k in ('library', 'resource-path', 'rollout-prefix', 'labels', 'out'):
        s.add_argument(f'--{k}', required=True)
    for k in ('seed', 'k', 'action'):
        s.add_argument(f'--{k}', type=int, required=True)
    for name in ('m83-rollouts', 'm83-labels', 'checks'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=os.cpu_count() or 2)
        s.add_argument('--cand', default=None)
    for name in ('select', 'train', 'cp1', 'card'):
        s = sub.add_parser(name)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--results-dir', default=str(RESULTS))
    s = sub.add_parser('episode')
    for k in ('library', 'resource-path', 'cand', 'arm', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--predictor', default=str(OUT_DIR / 'cp1' / 'predictor.pt'))
    for k in ('stage', 'seed', 'difficulty'):
        s.add_argument(f'--{k}', type=int, required=True)
    s.add_argument('--check', action='store_true')
    s.add_argument('--cp3', action='store_true')
    for name in ('cp2', 'cp3'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s = sub.add_parser('recompute')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--results-dir', default=str(RESULTS))
    a = ap.parse_args(argv)
    if a.mode in ('m83-rollouts', 'm83-labels'):
        cand = {f'roll-{p}': f'e28r_s3ppo_of_{p}' for p in PARENTS} | {f'label-{p}': f'e28r_s3ppo_of_{p}' for p in PARENTS}
        a.cand = a.cand or cand.get(pathlib.Path(a.out_dir).name)
        if a.cand not in E28R:
            sys.exit('unknown child')
    if a.mode in ('cp2', 'cp3', 'm83-rollouts', 'm83-labels', 'select', 'train', 'cp1', 'card') and not preregistered():
        sys.exit('needs the M83 preregistration')
    if a.mode == 'recompute':
        out = pathlib.Path(a.out_dir) / 'cp1'
        r = cp1_compute(a.out_dir, a.results_dir)
        committed = json.loads((out / 'cp1.json').read_text()) if (out / 'cp1.json').exists() else None
        r['cp1_reproduced'] = committed is not None and json.loads(json.dumps(r, sort_keys=True, default=str)) == committed
        print(json.dumps({'verdict': r.get('verdict'), 'cp1_reproduced': r['cp1_reproduced']}))
        return 0
    return {'rollout': cmd_rollout, 'label': cmd_label, 'fresh': cmd_fresh, 'm83-rollouts': cmd_runner_rollouts,
            'm83-labels': cmd_runner_labels, 'checks': cmd_checks, 'select': cmd_select, 'train': cmd_train,
            'cp1': cmd_cp1, 'card': cmd_card, 'episode': cmd_episode, 'cp2': cmd_cp2, 'cp3': cmd_cp3}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
