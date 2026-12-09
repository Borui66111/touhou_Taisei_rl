#!/usr/bin/env python3
"""M89 (G6 LONG, lane B): Stage 1 Hard probe -- a first capability on a new difficulty?

Brief claude/taisei-rsi-worker-brief-20261210.md task M89 (rank 4, lane B queued after M87; supervisor Cycle 53),
carried over unchanged by brief 2026-12-10-b (supervisor Cycle 54).
H89: the best learned agents (M75 index-107, with and without the M81 shield) already survive Stage 1 on Hard well
enough to clear some games -- a first capability on a new difficulty.

Agents (read only): M75's committed index-107 models evidence/m75_scale_ppo_20261209/m75_arm_of_<p>/
cp3_model_phase107.pt (sha256 = M75's SHA256SUMS line), p in 48500 / 48600 / 48700. Arms:
  * NONE  = the policy alone (torch_ppo.evaluate, deterministic argmax, wall mask on, skills NONE; the M81 / M85
    harness, TSKILL3 v1 via m54._install);
  * COMBO = the same + M81's test-time shield (research/rsi/tti_shield.py sha256-pinned, h* = 30, via
    m81_tti_shield.Capture / ShieldGuard, pinned) -- the M85 COMBO agent.
Stage 1, difficulty Hard (3), 20,000-decision cap, Bombs 0 (skill NONE every step). Every episode runs under M56's
difficulty observer (fails closed if State.difficulty != 3 at reset or at any pre-step state; values recorded).
Reference (report only): teacher v4 (research/rsi/m65_teacher_v4.py unchanged, sha256-pinned; base planner v3-m3,
oracle hit-backtracking) on the CP1 seeds, Stage 1 Hard 20k, with a 60,000-decision ceiling per episode (incl. its
from-scratch replay check); run after the arm episodes, each only if its ceiling still fits the CP1 line (cut first).

Checkpoints (brief, verbatim):
  CP1 (<= 1.2M) fresh 120000-120007, Stage 1 Hard 20k: NONE and COMBO x 3 lineages; v4 teacher report.
      PASS iff the best arm (pick rule: more clears, tie -> higher mean 20k value; fixed here: a further tie -> NONE)
      has >= 3/24 clears; Bombs 0 (all CP1 arm episodes).
  CP2 (<= 1.5M) dev 42152-42167 Stage 1 Hard 20k, the CP1-selected arm only (3 lineages).
      SUPPORTED (new capability) iff >= 8/48 clears. FALSIFIED: CP1 FAIL or CP2 < 3/48. Else INDETERMINATE.
      Report deaths, mean 20k value; v4 reference not run on dev.
Episode 20k value = 20,000 if cleared, else alive frames (clear-as-cap, QA-15). Self-continue to CP2 only on an
unambiguous CP1 pass (best arm >= 4/24 clears, i.e. >= 1 count over the threshold, and Bombs 0).

Modes: episode / v4-episode / v4-replay (children), checks, cp1, cp2, recompute.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pathlib
import sys
import threading
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

TASK_ID, PREREG_MARK = 'M89', 'M89 preregistration'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm89_hard_probe_20261210'
M75_DIR = HERE / 'evidence' / 'm75_scale_ppo_20261209'
MODEL_REL = 'cp3_model_phase107.pt'
PARENTS = [48500, 48600, 48700]
CANDS = [f'm75_arm_of_{p}' for p in PARENTS]
ARMS = ('none', 'combo')
H_STAR = 30
HARD, STAGE, CAP, EP_SLACK = 3, 1, 20_000, 15
BLOCK = (120000, 120999)
CP1_SEEDS = list(range(120000, 120008))
CHECK_SEED = 120500
DEV_SEEDS = list(range(42152, 42168))
SEALED = range(43000, 43100)
LANE_B = (120000, 129999)
PINS = {'tti_shield.py': '1ceaa6d46690fd9d2448f484c836268509b892a1388c30b9eafadb419f055ccd',
        'm81_tti_shield.py': 'ac5913c9b63656b18f6237b7eb5bbc184b5e2224f9942ed30586583d14450ea0',
        'm65_teacher_v4.py': '93ccb7d126be93ca81ac0321afc1498ad84c41dd28cb2b0d6df59aabe89ea03c',
        'm56_normal_gate.py': '7cfff7599295c0401f3e1ee7f5d279164fccb5264a2791b13fd028a74698f00b'}
V4_PHASE = 's1h'
V4_CEIL = 60_000
CP1_MIN, CP2_SUPPORT, CP2_FALSIFY = 3, 8, 3
CHECKS_LIMIT, CP1_LIMIT, CP2_LIMIT, M89_BUDGET = 60_000, 1_200_000, 1_500_000, 3_000_000
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read_gz(p):
    with gzip.open(p, 'rt') as f:
        return [json.loads(l) for l in f if l.strip()]


def write_gz(p, rows):
    pathlib.Path(p).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(p, 'wt') as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + '\n')


def _wj(path, obj):
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(path).write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + '\n')


def check_pins():
    bad = {f: sha256(HERE / f) for f, h in PINS.items() if sha256(HERE / f) != h}
    if bad:
        raise SystemExit(f'pinned file changed: {sorted(bad)}')


def model_path(cand):
    return M75_DIR / cand / MODEL_REL


def committed_model_sha(cand):
    for line in (M75_DIR / 'SHA256SUMS').read_text().splitlines():
        d, _, r = line.partition('  ')
        if r.strip() in (f'{cand}/{MODEL_REL}', f'./{cand}/{MODEL_REL}'):
            return d
    raise KeyError(cand)


# ------------------------------------------------------------------ pure rules (tested)
def value20(rep):
    """Clear-as-cap at the 20k cap (QA-15): 20,000 if cleared, else alive frames."""
    return CAP if rep.get('cleared') else int(rep['alive_frames'])


def bombs(rep):
    return int(rep.get('bomb_attempts') or 0) + int(rep.get('bomb_uses_confirmed') or 0) + int(rep.get('bombs_used') or 0)


def arm_stats(reps):
    """reps: [evaluate report] of one arm -> clears, mean 20k value (Fraction), deaths, bombs."""
    return {'episodes': len(reps), 'clears': sum(1 for r in reps if r.get('cleared')),
            'mean_value20': Fraction(sum(value20(r) for r in reps), len(reps)) if reps else None,
            'deaths': sum(int(r['deaths']) for r in reps), 'bombs': sum(bombs(r) for r in reps)}


def select_arm(stats):
    """Pick rule (fixed in the preregistration): more clears; tie -> higher mean 20k value; tie -> NONE."""
    a, b = stats['none'], stats['combo']
    if b['clears'] != a['clears']:
        return 'combo' if b['clears'] > a['clears'] else 'none'
    return 'combo' if b['mean_value20'] > a['mean_value20'] else 'none'


def cp1_rule(stats):
    sel = select_arm(stats)
    bombs_all = stats['none']['bombs'] + stats['combo']['bombs']
    c = {'best_arm_clears': stats[sel]['clears'] >= CP1_MIN, 'bombs': bombs_all == 0}
    ok = all(c.values())
    un = {'best_arm_clears': stats[sel]['clears'] >= CP1_MIN + 1, 'bombs': bombs_all == 0}
    return {'selected_arm': sel, 'conditions': c, 'pass': ok, 'unambiguous_by_condition': un,
            'unambiguous_pass': bool(ok and all(un.values())), 'bombs': bombs_all,
            'clears': {a: stats[a]['clears'] for a in ARMS}}


def cp2_rule(clears, cp1_pass=True):
    if not cp1_pass:
        return 'FALSIFIED'
    if clears >= CP2_SUPPORT:
        return 'SUPPORTED'
    if clears < CP2_FALSIFY:
        return 'FALSIFIED'
    return 'INDETERMINATE'


# ------------------------------------------------------------------ ledger gates
def _events():
    return [json.loads(l) for l in LEDGER.read_text().splitlines()] if LEDGER.exists() else []


def prereg_id():
    for e in _events():
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK):
            return e['event_id']
    return None


def cp1_selected():
    """The CP1-selected arm, only if the committed CP1 measurement event succeeded (CP2 gate)."""
    for e in _events():
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and m.get('task') == TASK_ID and m.get('checkpoint') == 'CP1' \
                and e.get('status') == 'succeeded':
            return m.get('selected_arm')
    return None


# ------------------------------------------------------------------ children
def cmd_episode(a):
    """One Stage 1 Hard 20k episode of an M75 index-107 model through torch_ppo.evaluate, arm NONE or COMBO, under
    M56's difficulty observer."""
    import m54_stage3_curriculum as m54
    import m56_normal_gate as m56
    import m81_tti_shield as m81
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig, REWARD_PRESETS
    check_pins()
    m81._single_thread()
    seed = int(a.seed)
    if seed in SEALED:
        sys.exit('sealed seed')
    if a.check:
        ok = seed == CHECK_SEED
    elif a.dev:
        ok = seed in DEV_SEEDS and prereg_id() is not None and cp1_selected() == a.arm
    else:
        ok = seed in CP1_SEEDS and prereg_id() is not None
    if not ok:
        sys.exit('M89 episodes: check seed 120500; CP1 seeds 120000-120007 after the prereg; dev seeds only for the '
                 'CP1-selected arm after a succeeded CP1 measurement')
    if a.cand not in CANDS or a.arm not in ARMS or sha256(a.model) != committed_model_sha(a.cand) \
            or pathlib.Path(a.model).resolve() != model_path(a.cand).resolve():
        sys.exit('model / arm mismatch (M75 index-107 committed models only)')
    m54._install()                                          # TSKILL3 v1 (the models' input schema)
    prefix = pathlib.Path(a.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    torch_ppo.TaiseiEnv = m56.make_observer(torch_ppo.TaiseiEnv, prefix, HARD, {})
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=STAGE, difficulty=HARD,
                    practice=False, max_frames=CAP, **REWARD_PRESETS['v2.1'])
    holder = {'g': None}
    guard = None
    if a.arm == 'combo':
        orig = torch_ppo.load_policy

        def load(path, device):
            model, meta = orig(path, device)
            holder['cap'] = m81.Capture(model)
            return model, meta
        torch_ppo.load_policy = load

        class G:
            def __call__(self, obs, move):
                if holder['g'] is None:
                    holder['g'] = m81.ShieldGuard(holder['cap'], H_STAR)
                return holder['g'](obs, move)
        guard = G()
    trace, full = [], []
    t0 = time.time()

    def cb(r):
        trace.append([r['movement_action'], r['movement_before_guard'], int(r['movement_guard_applied']),
                      int(r['pre']['alive']), int(r['post']['alive']), int(r['pre']['deaths'])])
        full.append({'pre': r['pre'], 'post': r['post'], 'seed': r['seed'], 'action_index': r['action_index']})
    reps = torch_ppo.evaluate(cfg, str(a.model), episodes=1, seed=seed, sampled=False, trace_callback=cb,
                              force_skill_none=True, movement_mask=True, movement_guard=guard)
    rep = dict(reps[0])
    import m7_stage3_lasers as m7
    fatal = m7.classify_fatal(full)
    events = fatal.pop('events', [])
    rows = holder['g'].rows if holder['g'] is not None else []
    meta = json.loads(pathlib.Path(f'{prefix}.m56meta.json').read_text())
    res = {'task': TASK_ID, 'cand': a.cand, 'arm': a.arm, 'h': H_STAR if a.arm == 'combo' else None, 'stage': STAGE,
           'difficulty': HARD, 'difficulty_values': meta['reported_difficulty_values'], 'seed': seed, 'cap': CAP,
           'report': rep, 'decisions': len(trace), 'overrides': sum(r[2] for r in trace),
           'wall_s': round(time.time() - t0, 1), 'fatal': fatal,
           'death_decisions': [e['action_index'] for e in events], 'model_sha256': sha256(a.model),
           'value20': value20(rep), 'bombs': bombs(rep)}
    if rows and [t[0] for t in trace] != [r[1] for r in rows]:
        raise RuntimeError('shield rows != executed actions (fail closed)')
    write_gz(f'{prefix}.trace.jsonl.gz', trace)
    if rows:
        write_gz(f'{prefix}.shield.jsonl.gz', rows)
    pathlib.Path(f'{prefix}.json').write_text(json.dumps(res, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'report'}, default=str))
    sys.stdout.flush()
    os._exit(0)


def _v4_setup():
    import m65_teacher_v4 as m65
    check_pins()
    m65.PHASES[V4_PHASE] = {'stage': STAGE, 'difficulty': HARD, 'cap': CAP, 'planner': 'v3m3', 'ceil': V4_CEIL}

    def guard(a):
        if a.phase != V4_PHASE or int(a.seed) not in CP1_SEEDS or prereg_id() is None:
            sys.exit('M89 v4 report: CP1 seeds 120000-120007, Stage 1 Hard, after the preregistration')
    m65._guard = guard
    return m65


def cmd_v4(a, which):
    m65 = _v4_setup()
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, phase=V4_PHASE, seed=int(a.seed),
                            out_prefix=a.out_prefix, base_only=False, record_prefixes=False)
    return m65.cmd_episode(ns) if which == 'episode' else m65.cmd_replay(ns)


# ------------------------------------------------------------------ orchestration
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


def _lib(a):
    return ['--library', a.library, '--resource-path', a.resource_path]


def _run(cmd, log, env=None, timeout=7200):
    import subprocess
    t0 = time.time()
    env = dict(env or os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with open(log, 'w') as f:
        try:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = -9
    return rc, round(time.time() - t0, 1)


def pool(jobs, n):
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


def episode_job(a, bud, out, cand, arm, seed, flag=None):
    prefix = out / arm / cand / str(seed)

    def job():
        if pathlib.Path(f'{prefix}.json').exists():
            return
        key = f'{arm}_{cand}_{seed}'
        worst = CAP + EP_SLACK
        if not bud.reserve(key, worst):
            raise RuntimeError(f'hard stop at {key}')
        prefix.parent.mkdir(parents=True, exist_ok=True)
        cmd = ME + ['episode', *_lib(a), '--cand', cand, '--model', str(model_path(cand)), '--arm', arm, '--seed',
                    str(seed), '--out-prefix', str(prefix)] + ([flag] if flag else [])
        rc, wall = _run(cmd, f'{prefix}.log')
        used = json.loads(pathlib.Path(f'{prefix}.json').read_text())['decisions'] if rc == 0 else worst
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc == 0:
            pathlib.Path(f'{prefix}.log').unlink(missing_ok=True)
        else:
            raise RuntimeError(f'{key} rc {rc}')
    return job


def v4_job(a, bud, out, seed, cut):
    prefix = out / 'v4' / str(seed)

    def job():
        if pathlib.Path(f'{prefix}.replay_check.json').exists():
            return
        key = f'v4_{seed}'
        if not bud.reserve(key, V4_CEIL):
            cut.append(key)
            return
        prefix.parent.mkdir(parents=True, exist_ok=True)
        shim = {**os.environ, 'TAISEI_LOG_ASYNC': '0', 'LD_PRELOAD': a.nothreads_shim}
        rc1, w1 = _run(ME + ['v4-episode', *_lib(a), '--seed', str(seed), '--out-prefix', str(prefix)],
                       f'{prefix}.episode.log', env=shim)
        rc2, w2 = (None, 0)
        used = V4_CEIL
        if rc1 == 0:
            rc2, w2 = _run(ME + ['v4-replay', *_lib(a), '--seed', str(seed), '--out-prefix', str(prefix)],
                           f'{prefix}.replay.log')
            if rc2 == 0:
                ep = json.loads(pathlib.Path(f'{prefix}.v4.json').read_text())
                rp = json.loads(pathlib.Path(f'{prefix}.replay_check.json').read_text())
                used = int(ep['charged']) + int(rp['decisions'])
        bud.settle(key, used, {'job': key, 'rc': [rc1, rc2], 'wall_s': [w1, w2]})
    return job


def collect_arm(out, arm, seeds):
    reps, recs = [], {}
    for c in CANDS:
        for s in seeds:
            f = out / arm / c / f'{s}.json'
            if not f.exists():
                return None, None
            r = json.loads(f.read_text())
            if r['difficulty_values'] != [HARD]:
                raise RuntimeError(f'difficulty values {r["difficulty_values"]} in {f}')
            reps.append(r['report'])
            recs.setdefault(c, []).append({'seed': s, 'cleared': bool(r['report'].get('cleared')),
                                           'deaths': r['report']['deaths'], 'alive': r['report']['alive_frames'],
                                           'frames': r['report']['frames'], 'value20': r['value20'],
                                           'overrides': r['overrides'], 'bombs': r['bombs'],
                                           'death_decisions': r['death_decisions'],
                                           'fatal': {k: r['fatal'].get(k) for k in ('bullet_only', 'both', 'neither',
                                                                                     'fatal_transitions')}})
    return arm_stats(reps), recs


def cmd_checks(a):
    """Step 0 (local, before the preregistration, fail closed)."""
    check_pins()
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    src = {f: (ROOT / 'my_test' / 'native_rl' / f).read_text() for f in ('obs_tskill3.py', 'torch_ppo.py', 'ppo_v2.py')}
    res = {'pins': {f: sha256(HERE / f) for f in PINS}, 'seed_scan': seed_scan89(),
           'models': {c: {'sha256': sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in CANDS},
           'inputs_difficulty_free': {f: 'difficulty' not in s for f, s in src.items()}}
    res['models_ok'] = all(v['sha256'] == v['committed'] for v in res['models'].values())
    bud = Budget(out / 'budget.json', CHECKS_LIMIT)
    errs = pool([episode_job(a, bud, out, CANDS[0], arm, CHECK_SEED, '--check') for arm in ARMS], 2)
    pipe = {}
    for arm in ARMS:
        f = out / arm / CANDS[0] / f'{CHECK_SEED}.json'
        r = json.loads(f.read_text()) if f.exists() else None
        pipe[arm] = None if r is None else {
            'difficulty_values': r['difficulty_values'], 'decisions': r['decisions'], 'cleared': r['report']['cleared'],
            'deaths': r['report']['deaths'], 'alive': r['report']['alive_frames'], 'overrides': r['overrides'],
            'bombs': r['bombs'], 'm56_rows': len(read_gz(out / arm / CANDS[0] / f'{CHECK_SEED}.m56obs.jsonl.gz'))}
    res['pipeline'] = pipe
    res['errors'] = errs
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    res['pass'] = bool(res['models_ok'] and res['seed_scan']['free'] and all(res['inputs_difficulty_free'].values())
                       and not errs and all(p and p['difficulty_values'] == [HARD] and p['bombs'] == 0
                                            and p['m56_rows'] == p['decisions'] for p in pipe.values()))
    _wj(out / 'checks.json', res)
    print(json.dumps(res, indent=1, default=str))
    return 0 if res['pass'] else 1


def seed_scan89():
    """Lane-B scan rule (M86 / M83): evidence seed-keyed integers (except this task's dir), ledger seed keys, used /
    forbidden ranges incl. lane A 104000-109999 and lane B's used 110000-119999, on the block 120000-120999."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    import m74_gate_teacher as m74
    import m77_laser_tti as m77
    vals, files = m72.evidence_seed_values(skip_prefix='m89_')
    led = [(e['event_id'], v) for e in _events() for v in m64._seed_values(e)]
    blk = BLOCK
    hits = [[f, v] for f, v in vals if blk[0] <= v <= blk[1]]
    lh = [[i, v] for i, v in led if blk[0] <= v <= blk[1]]
    used = m77.used_ranges() + [(104000, 109999), (110000, 119999)]
    uo = [u for u in used if m74.overlaps(u, blk)]
    return {'block': list(blk), 'evidence_overlaps': len(hits), 'first': hits[:5], 'files_scanned': files,
            'seed_integers_scanned': len(vals), 'ledger_seed_key_hits': lh[:5], 'used_or_forbidden_overlaps': uo,
            'in_lane_b': LANE_B[0] <= blk[0] and blk[1] <= LANE_B[1], 'free': not hits and not lh and not uo}


def cmd_cp1(a):
    if prereg_id() is None:
        sys.exit('M89 CP1 needs the preregistration in the ledger')
    check_pins()
    out = pathlib.Path(a.out_dir) / 'cp1'
    bud = Budget(out / 'budget.json', CP1_LIMIT)
    jobs = [episode_job(a, bud, out, c, arm, s) for s in CP1_SEEDS for c in CANDS for arm in ARMS]
    errs = pool(jobs, a.nproc)
    cut = []
    if not errs:
        errs += pool([v4_job(a, bud, out, s, cut) for s in CP1_SEEDS], a.nproc)
    res = cp1_compute(a.out_dir)
    res.update(errors=errs, v4_cut=cut)
    _wj(out / 'cp1.json', res)
    print(json.dumps({k: res.get(k) for k in ('verdict', 'rule', 'decisions', 'errors')}, default=str, indent=1))
    return 0


def cp1_compute(out_dir=OUT_DIR):
    out = pathlib.Path(out_dir) / 'cp1'
    stats, recs = {}, {}
    for arm in ARMS:
        stats[arm], recs[arm] = collect_arm(out, arm, CP1_SEEDS)
        if stats[arm] is None:
            return {'verdict': 'INCOMPLETE'}
    rule = cp1_rule(stats)
    v4 = {}
    for s in CP1_SEEDS:
        f, g = out / 'v4' / f'{s}.replay_check.json', out / 'v4' / f'{s}.v4.json'
        if f.exists() and g.exists():
            chk, ep = json.loads(f.read_text()), json.loads(g.read_text())
            v4[str(s)] = {'replay_pass': chk['pass'], 'difficulty_values': chk['difficulty_values'],
                          'cleared': ep['summary']['cleared'], 'deaths': ep['summary']['deaths'],
                          'alive': ep['summary']['alive_frames'], 'frames': ep['summary']['frames'],
                          'backtracks': ep['backtracks'], 'search_stop': ep['search_stop'],
                          'charged': int(ep['charged']) + int(chk['decisions'])}
    b = out / 'budget.json'
    dec = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else 0
    return {'verdict': 'PASS' if rule['pass'] else 'FAIL', 'rule': rule, 'stats': stats, 'per_lineage': recs,
            'v4_report': v4, 'decisions': dec}


def cmd_cp2(a):
    sel = cp1_selected()
    if prereg_id() is None or sel not in ARMS:
        sys.exit('M89 CP2 needs a succeeded CP1 measurement (selected arm) in the ledger')
    check_pins()
    out = pathlib.Path(a.out_dir) / 'cp2'
    bud = Budget(out / 'budget.json', CP2_LIMIT)
    errs = pool([episode_job(a, bud, out, c, sel, s, '--dev') for s in DEV_SEEDS for c in CANDS], a.nproc)
    res = cp2_compute(a.out_dir)
    res['errors'] = errs
    _wj(out / 'cp2.json', res)
    print(json.dumps({k: res.get(k) for k in ('verdict', 'stats', 'decisions', 'errors')}, default=str, indent=1))
    return 0


def cp2_compute(out_dir=OUT_DIR):
    sel = cp1_selected()
    out = pathlib.Path(out_dir) / 'cp2'
    st, recs = collect_arm(out, sel, DEV_SEEDS)
    if st is None:
        return {'verdict': 'INCOMPLETE', 'selected_arm': sel}
    b = out / 'budget.json'
    return {'verdict': cp2_rule(st['clears']), 'selected_arm': sel, 'stats': st, 'per_lineage': recs,
            'decisions': sum(json.loads(b.read_text())['charged'].values()) if b.exists() else 0}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('episode')
    for k in ('library', 'resource-path', 'cand', 'model', 'arm', 'seed', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--check', action='store_true')
    s.add_argument('--dev', action='store_true')
    for name in ('v4-episode', 'v4-replay'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'seed', 'out-prefix'):
            s.add_argument(f'--{k}', required=True)
    for name in ('checks', 'cp1', 'cp2'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nothreads-shim', default='')
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('recompute')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode == 'episode':
        return cmd_episode(a)
    if a.mode == 'v4-episode':
        return cmd_v4(a, 'episode')
    if a.mode == 'v4-replay':
        return cmd_v4(a, 'replay')
    if a.mode == 'checks':
        return cmd_checks(a)
    if a.mode == 'cp1':
        return cmd_cp1(a)
    if a.mode == 'cp2':
        return cmd_cp2(a)
    r1 = cp1_compute(a.out_dir)
    old = json.loads((pathlib.Path(a.out_dir) / 'cp1' / 'cp1.json').read_text())
    out = {'cp1_reproduced': json.dumps(r1['rule'], default=str, sort_keys=True) == json.dumps(old['rule'], default=str, sort_keys=True)}
    p2 = pathlib.Path(a.out_dir) / 'cp2' / 'cp2.json'
    if p2.exists():
        r2 = cp2_compute(a.out_dir)
        out['cp2_reproduced'] = r2['verdict'] == json.loads(p2.read_text())['verdict']
    print(json.dumps(out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
