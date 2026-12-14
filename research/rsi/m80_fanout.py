#!/usr/bin/env python3
"""M80 (G6 LONG, lane B): F0 fan-out runner + M78 as designed on GitHub-hosted runners.

claude/taisei-rsi-worker-brief-20261209-c.md task M80 (rank 2, supervisor Cycle 47). M78's criteria and design are
brief 2026-12-09-b section M78 verbatim (driver research/rsi/m78_t76_student.py, T76 = m76_safe_pickup_teacher.py
unchanged and sha256-pinned through m78).

What this module adds (no core module is changed):
  * parallel T76 labelling inside a phase process: at a decision where a_B != a_3 the process forks ONE child that
    plays oracle_lookahead.continuation (bound to a_B then T_B by m76.bind, alive_drop), exactly as
    oracle_lookahead.fork_lookahead does, but does not wait for it; up to `--label-procs` children run while the
    process keeps stepping. Results are reaped asynchronously and written into the m61 step-log row (field v31 and
    label_mask_valid) before anything reads them: every outstanding child is drained before each PPO update hook
    (m61's after_update adds the phase-0 critic warm-up states to the aux buffer there) and after training returns
    (before m61 writes the phase files). A fork child's outcome depends only on the state at the fork, so the labels,
    fork log, aux buffer and model are identical to the serial labeller (checked by f0-smoke against M78's committed
    smoke). Children exit through posix._exit (no M67 exit hooks run in a child).
  * F0 entry points for .github/workflows/rsi-fanout.yml (push-triggered by a job spec under research/rsi/fanout/jobs/):
    f0-replay (a committed M76 CP1 T76 episode replayed in a fresh process, post states and the final digest
    checked), f0-smoke (M78's 2-chunk smoke A with the parallel labeller, rate measured).
  * M78 CP1 per-runner chain (one lineage per runner: aux rebuild, phases 0-5, validation on 96400-96403 with M72's
    val code, fresh-process label fidelity check), and the local CP1 collection / compute.

F0' (brief 2026-12-09-d): `chain` first runs the per-job CPU-vendor gate (vendor_gate); phase reservations are capped
by the chain's remaining budget after the validation / fidelity tail and passed to the phase process as its lookahead
ceiling (phase_reservation).

Modes: f0-replay / f0-smoke / chain / cp1 / recompute; children: phase / rebuild / val-episode / cp2-fresh /
replay-child.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import posix
import random
import shutil
import sys
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m78_t76_student as m78  # noqa: E402
import m76_safe_pickup_teacher as m76  # noqa: E402
import m73_poc_teacher as m73  # noqa: E402
import m72_s1_pickup_ppo as m72  # noqa: E402
import m70_pickup_ppo as m70  # noqa: E402
import m67_v4_demo_ppo as m67  # noqa: E402
import m61_stage3_ppo as m61  # noqa: E402
import oracle_lookahead as ol  # noqa: E402
from m58_oracle_relabel import sha256, read_gz, write_gz  # noqa: E402

TASK_ID = 'M80'
PREREGISTRATION = 'T-20261128-2xx'            # placeholder; prereg_id() reads the M78 preregistration event
EVIDENCE = HERE / 'evidence'
OUT_DIR = EVIDENCE / 'm80_fanout_m78_20261209'
M76_CP1 = EVIDENCE / 'm76_safe_pickup_teacher_20261209' / 'cp1' / 't76'
F0_REPLAY_SEED = 110000
LOOKAHEAD_H = 60                              # T76's veto horizon (decisions); worst case per fork
# ---- M78 CP1 (brief 2026-12-09-b section M78 verbatim; CONTROL = M72's committed children on 96400-96403)
CP1_MIN_PICKUPS, CP1_MAX_LOST, CP1_MIN_CLEARS, CP1_MAX_DEATHS = 13403, 3763, 11, 9
M72_CONTROL_VAL = {'pickups': 12644, 'lost': 4427, 'clears': 12, 'deaths': 3}
UNAMBIGUOUS_REL = Fraction(2, 100)
# ---- budgets (brief 2026-12-09-c): M80 <= 26M; CP1 <= 24M (lookahead charged) = 3 runner chains x 8.0M; CP2 <= 2.0M
M80_BUDGET, CP1_HARD_STOP, CP2_HARD_STOP = 26_000_000, 24_000_000, 2_000_000
# per runner job: rebuild 150k + phases 0-5 (+ lookahead) + val + fidelity. F0' (written in the M78 prereg): capped so
# that M80 as a whole stays <= 26M in the worst case: (26M - F0 1,202,280 - local F0' gate check 191,503
# - 3 gates x 215,000) / 3 = 7,987,072 -> 7,985,000 (3 x 7,985,000 = 23,955,000 <= the CP1 line 24M)
CHAIN_HARD_STOP = 7_985_000
MAX_CHAIN_WALL_H = 5.0                        # brief: projected per-chain wall <= 5 h on a 4-core runner
FIDELITY_PER_CHAIN = 7                        # fresh-process label checks per chain (>= 20 over the 3 chains)
FIDELITY_SEED = 8001
# ---- F0' (brief 2026-12-09-d, supervisor decision replacing F0 (c)): per-job CPU-vendor gate before any training. The
# job records /proc/cpuinfo vendor + model, runs M78 smoke A once (cmd_f0_smoke, unchanged) and requires its
# path-independent model-state digest to equal the committed reference of that vendor: GenuineIntel = the local pinned
# smoke / f0b-20261209 smoke-b1, AuthenticAMD = f0b-20261209 smoke-b2 (= smoke-b3). Otherwise vendor_gate_fail, stop.
# The gate's decisions (48500 aux rebuild if not yet done + smoke) are charged to M80 (F0'), not to the CP1 line.
VENDOR_REF = {'GenuineIntel': 'f2b8dee6750b2a2487d6925f49bfca5af5a1bc561edf97a0e6f695691b80ceda',
              'AuthenticAMD': 'af8f5be65ca076e1c4ad3410e0fb8281e98747cf7c3110a26f1236db92b07623'}
GATE_HARD_STOP = 215_000                      # per job: rebuild 150,000 + smoke reservation 1,024 + 61,440 (worst)
# per chain, reserved for validation (4 x 20,015) and the fresh-process label fidelity check (7 x (20,000 + 61))
TAIL_RESERVE = 4 * 20_015 + FIDELITY_PER_CHAIN * (m61.TRAIN_CAP[1] + LOOKAHEAD_H + 1)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def phase_ceiling(decisions):
    """Worst-case lookahead decisions of a phase process: every decision forks and plays the full horizon."""
    return int(decisions) * LOOKAHEAD_H


def phase_reservation(base, total, limit, tail=None):
    """F0': a phase reserves its worst case (every decision forks the full horizon) capped by what the chain's hard
    stop leaves after the validation / fidelity tail; None if not even the phase's own decisions fit. The cap is passed
    to the phase process as its lookahead ceiling (fail closed above it)."""
    tail = TAIL_RESERVE if tail is None else tail
    avail = int(limit) - int(total) - int(tail)
    if avail < int(base):
        return None
    return min(int(base) + phase_ceiling(base), avail)


def cpu_vendor(text=None):
    """(vendor_id, model name) of the first CPU in /proc/cpuinfo."""
    if text is None:
        try:
            text = pathlib.Path('/proc/cpuinfo').read_text()
        except OSError:
            text = ''
    vendor = model = None
    for line in text.splitlines():
        k, _, v = line.partition(':')
        k = k.strip()
        if k == 'vendor_id' and vendor is None:
            vendor = v.strip()
        elif k == 'model name' and model is None:
            model = v.strip()
    return vendor, model


def gate_verdict(vendor, smoke):
    """F0' (ii): pass iff the vendor has a committed reference, the smoke ran (rc 0, rebuild ok) and its
    path-independent model-state digest equals that reference."""
    ref = VENDOR_REF.get(vendor)
    got = (smoke or {}).get('model_state_sha256')
    ok = bool(ref and smoke and smoke.get('rc') == 0 and smoke.get('rebuild_ok') and got == ref)
    return {'vendor': vendor, 'reference': ref, 'model_state_sha256': got, 'pass': ok,
            'reason': None if ok else ('unknown vendor' if not ref else 'smoke failed' if not smoke or smoke.get('rc') != 0
                                       or not smoke.get('rebuild_ok') else 'digest differs from the vendor reference')}


# ------------------------------------------------------------------ parallel T76 labeller (phase processes)
ASYNC = {'n': 1, 'running': {}, 'results': {}, 'cells': None, 'ceiling': None, 'max_in_flight': 0, 'drains': 0,
         'spawned': 0, 'reaped': 0}


def find_step_lists(env):
    """(log, masks) of m61.cmd_phase's SpyEnv.step closure (the step log rows and movement masks it appends)."""
    for cls in type(env).__mro__:
        fn = cls.__dict__.get('step')
        code = getattr(fn, '__code__', None)
        if code is None or not fn.__closure__ or not code.co_filename.endswith('m61_stage3_ppo.py'):
            continue
        fv = code.co_freevars
        if 'log' in fv and 'masks' in fv:
            return fn.__closure__[fv.index('log')].cell_contents, fn.__closure__[fv.index('masks')].cell_contents
    raise RuntimeError('m61 phase step log not found on the env class (fail closed)')


def label_from_outcome(a_t, a3, hit):
    return m78.t76_rule(a_t, a3, hit)


def apply_results(log, masks):
    """Write every reaped label whose step-log row and mask already exist (rows are appended after teacher_label)."""
    done = [i for i in ASYNC['results'] if i < len(log) and i < len(masks)]
    for i in done:
        lab = ASYNC['results'].pop(i)
        log[i]['v31'] = int(lab)
        log[i]['label_mask_valid'] = bool(masks[i][lab])
    return len(done)


def _spawn(i, env, obs, a_t, a3, g):
    deaths0 = int(obs['deaths'])
    ol.assert_single_thread()
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:  # child: one T76 continuation from the live state (same call as oracle_lookahead.fork_lookahead)
        code = 0
        try:
            os.close(r)
            out = ol.continuation(env, obs, a_t, deaths0, m78.HIT_RULE)
            data = json.dumps(out).encode()
            while data:
                data = data[os.write(w, data):]
        except BaseException as exc:  # noqa: BLE001
            try:
                sys.stderr.write(f'label child error: {exc!r}\n')
            finally:
                code = 3
        finally:
            posix._exit(code)      # no M67 exit hooks in a child
    os.close(w)
    ASYNC['running'][pid] = (i, r, a_t, a3, g)
    ASYNC['spawned'] += 1
    ASYNC['max_in_flight'] = max(ASYNC['max_in_flight'], len(ASYNC['running']))


def _finish(pid, status, i, r, a_t, a3, g):
    with os.fdopen(r, 'rb') as f:
        data = f.read()
    if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0 or not data:
        raise RuntimeError(f'label child for decision {i} failed (status {status})')
    out = json.loads(data)
    hit = m78.outcome_hit(out)
    lab = label_from_outcome(a_t, a3, hit)
    m78.FORK_LOG.append([int(i), int(a_t), int(a3), int(hit), out['death_frame'], out['frames'],
                         out['digest_seq_sha256'], out['moves_sha256'], int(g)])
    tel = m78.T76_TEL
    tel['vetoes'] += int(hit)
    tel['lookahead_frames'] += int(out['frames'])
    tel['label_differs_v3m3'] += int(lab != a3)
    m73.GATE_TEL['label_differs'] += int(lab != a3)
    m73.GATE_TEL['label_differs_on_gate'] += int(g and lab != a3)
    if ASYNC['ceiling'] is not None and tel['lookahead_frames'] > ASYNC['ceiling']:
        raise RuntimeError(f'phase lookahead ceiling {ASYNC["ceiling"]} reached (fail closed)')
    ASYNC['results'][int(i)] = lab
    ASYNC['reaped'] += 1


def reap(block):
    while ASYNC['running']:
        pid, status, _ = os.wait4(-1, 0 if block else os.WNOHANG)
        if pid == 0:
            return
        if pid not in ASYNC['running']:
            raise RuntimeError(f'unexpected child {pid} reaped')
        _finish(pid, status, *ASYNC['running'].pop(pid))
        if block:
            return


def drain(log, masks):
    while ASYNC['running']:
        reap(block=True)
    apply_results(log, masks)
    if ASYNC['results']:
        raise RuntimeError('labels left without a step-log row')
    ASYNC['drains'] += 1


def async_teacher_label(env, obs, stage):
    """m61.teacher_label replacement (stage 1): returns the v3-m3 label as a placeholder on forked decisions; the T76
    label is written into the step-log row when the child is reaped (always before it is read)."""
    if stage != 1:
        raise RuntimeError('M78 trains on Stage 1 only')
    log, masks = ASYNC['cells'] or find_step_lists(env)
    ASYNC['cells'] = (log, masks)
    i = m78.T76_TEL['decisions']
    if len(log) != i:
        raise RuntimeError(f'label index {i} != step log length {len(log)}')
    apply_results(log, masks)
    a_t, s_t, a3, s3, g = m73.tpoc_label(env, obs)
    if a_t != a3:
        while len(ASYNC['running']) >= ASYNC['n']:
            reap(block=True)
        _spawn(i, env, obs, a_t, a3, g)
        m78.T76_TEL['forks'] += 1
    reap(block=False)
    m78.T76_TEL['decisions'] += 1
    m78.T76_TEL['gate_true'] += int(g)
    m73.GATE_TEL['decisions'] += 1
    m73.GATE_TEL['gate_true'] += int(g)
    m73.GATE_TEL['rows'].append(int(g))
    return a3, s_t, a3, None, None


def install_async(n, ceiling):
    """Phase process: parallel labeller with n concurrent children; drain hooks around torch_ppo.train."""
    from native_rl import torch_ppo
    ASYNC['n'], ASYNC['ceiling'] = max(1, int(n)), ceiling
    m73.poc_teacher_label = async_teacher_label
    orig = torch_ppo.train

    def train(cfg, **kw):
        hook = kw.get('after_update')

        def after_update(info):
            if ASYNC['cells'] is not None:
                drain(*ASYNC['cells'])
            return hook(info) if hook is not None else None
        kw['after_update'] = after_update
        res = orig(cfg, **kw)
        if ASYNC['cells'] is not None:
            drain(*ASYNC['cells'])
        m78.FORK_LOG.sort(key=lambda r: r[0])                       # serial labeller order (by decision index)
        return res
    torch_ppo.train = train


# ------------------------------------------------------------------ binding
def prereg_id():
    """Event ID of the M78 preregistration (kind experiment_plan carrying m78.PREREG_MARK and the task ID M78)."""
    if m78.LEDGER.exists():
        for line in m78.LEDGER.read_text().splitlines():
            e = json.loads(line)
            if e.get('kind') == 'experiment_plan' and m78.PREREG_MARK in json.dumps(e) and 'M78' in json.dumps(e):
                return e['event_id']
    return PREREGISTRATION


def apply80():
    global PREREGISTRATION
    PREREGISTRATION = prereg_id()
    m78.ME = list(ME)
    m78.PREREGISTRATION = PREREGISTRATION
    m78.apply76()


def _lib(a):
    return ['--library', a.library, '--resource-path', a.resource_path]


def _env(a, shim, label_procs=None):
    import m58_oracle_relabel as m58
    e = m58._env(a.nothreads_shim if shim else None)
    if label_procs is not None:
        e['M80_LABEL_PROCS'] = str(int(label_procs))
    return e


def _run(cmd, log, env, timeout=6 * 3600):
    import m58_oracle_relabel as m58
    return m58._run(cmd, str(log), env=env, timeout=timeout)


def _w(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + '\n')


def file_sha(p):
    p = pathlib.Path(p)
    return sha256(p) if p.exists() else None


def model_state_sha256(path):
    """Path-independent digest of a torch_ppo checkpoint: model + optimizer state tensors and the non-path keys (the
    checkpoint's config embeds library / resource path strings, so file sha256 differs between machines)."""
    import torch
    path = pathlib.Path(path)
    if not path.exists():
        return None
    ck = torch.load(path, map_location='cpu', weights_only=False)
    h = hashlib.sha256()

    def feed(x):
        if isinstance(x, torch.Tensor):
            h.update(str(tuple(x.shape)).encode() + str(x.dtype).encode())
            h.update(x.detach().contiguous().numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                h.update(str(k).encode())
                feed(x[k])
        elif isinstance(x, (list, tuple)):
            for v in x:
                feed(v)
        else:
            h.update(repr(x).encode())
    feed({k: v for k, v in ck.items() if k != 'config'})
    feed({k: v for k, v in (ck.get('config') or {}).items() if 'path' not in k})
    return h.hexdigest()


def provenance(a):
    import torch
    return {'library_sha256': sha256(a.library), 'shim_sha256': sha256(a.nothreads_shim) if a.nothreads_shim else None,
            'python': sys.version.split()[0], 'torch': torch.__version__, 'nproc_os': os.cpu_count(),
            'm80_sha256': sha256(HERE / 'm80_fanout.py'), 'm78_sha256': sha256(HERE / 'm78_t76_student.py'),
            'm76_sha256': sha256(HERE / 'm76_safe_pickup_teacher.py'),
            'oracle_lookahead_sha256': sha256(HERE / 'oracle_lookahead.py'),
            'cpu_capability': torch.backends.cpu.get_cpu_capability(),
            'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
            'runner': {k: os.environ.get(k) for k in ('GITHUB_RUN_ID', 'GITHUB_RUN_ATTEMPT', 'GITHUB_JOB', 'GITHUB_SHA',
                                                     'RUNNER_OS', 'RUNNER_ARCH', 'ImageOS', 'ImageVersion')}}


# ------------------------------------------------------------------ F0 (b): replay a committed M76 CP1 T76 episode
def cmd_replay_child(a):
    from native_rl.env import EnvConfig, TaiseiEnv
    seed = int(a.seed)
    pre = M76_CP1 / f's1_{seed}'
    trace = read_gz(f'{pre}.trace.jsonl.gz')
    rep = read_gz(f'{pre}.report.jsonl.gz')[0]
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=1, difficulty=m76.EASY,
                    practice=False, max_frames=m76.CAP)
    mism, first, digest, steps, t0 = 0, None, None, 0, time.time()
    with TaiseiEnv(cfg) as env:
        obs, info = env.reset(seed=seed)
        for i, row in enumerate(trace):
            obs, _, term, trunc, info = env.step((int(row['movement_action']), 0))
            steps += 1
            if not m76._post_ok(obs, row):
                mism += 1
                first = i if first is None else first
            if term or trunc:
                break
        digest = int(info['digest'])
        res = {'seed': seed, 'trace_rows': len(trace), 'steps': steps, 'post_state_mismatches': mism,
               'first_mismatch': first, 'final_digest': str(digest), 'committed_digest': str(rep['digest']),
               'digest_equal': digest == int(rep['digest']), 'frames_equal': steps == int(rep['frames']),
               'deaths': int(obs['deaths']), 'committed_deaths': int(rep['deaths']),
               'terminated': bool(term), 'wall_s': round(time.time() - t0, 1),
               'trace_sha256': file_sha(f'{pre}.trace.jsonl.gz'), 'report_sha256': file_sha(f'{pre}.report.jsonl.gz')}
    res['pass'] = bool(res['digest_equal'] and res['frames_equal'] and mism == 0 and res['deaths'] == res['committed_deaths'])
    pathlib.Path(a.out).write_text(json.dumps(res, sort_keys=True) + '\n')
    print(json.dumps(res))
    sys.stdout.flush()
    os._exit(0)


def cmd_f0_replay(a):
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rc, wall = _run(ME + ['replay-child', *_lib(a), '--seed', str(a.seed), '--out', str(out / 'replay.json')],
                    out / 'replay.log', _env(a, False), timeout=3600)
    res = json.loads((out / 'replay.json').read_text()) if (out / 'replay.json').exists() else {'pass': False}
    res.update(rc=rc, process_wall_s=wall, provenance=provenance(a))
    _w(out / 'replay.json', res)
    return 0 if res.get('pass') else 1


# ------------------------------------------------------------------ F0 (c): M78 smoke A with the parallel labeller
def cmd_f0_smoke(a):
    """M78's CP0 smoke A (parent 48500, one Stage 1 phase of 2 x 512 decisions, no warm-up, game seeds from lane B's
    check block 113000+) with the parallel labeller; the aux aggregate of 48500 is rebuilt first (M78 CP0 code)."""
    apply80()
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    R = m70.Run(a)
    bud = m67.Budget(out / 'budget.json', 0, getattr(a, 'gate_limit', 1_000_000))
    t0 = time.time()
    m72.Pool(a.nproc).run([lambda it=it: m70.rebuild_job(R, bud, m78.SMOKE_PARENT, it) for it in range(m61.M54_ITERS)])
    ok, _ = m61.rebuild_ok(a.work_dir, m78.SMOKE_PARENT)
    rebuild_wall = round(time.time() - t0, 1)
    res = {'rebuild_ok': bool(ok), 'rebuild_wall_s': rebuild_wall, 'label_procs': a.label_procs,
           'provenance': provenance(a)}
    if not ok:
        _w(out / 'smoke.json', res)
        return 1
    work = pathlib.Path(a.work_dir) / 'smoke_A'
    cdir = out / 'smoke_A'
    for d in (work, cdir):
        if d.exists():
            shutil.rmtree(d)
    work.mkdir(parents=True)
    cmd = m61._phase_cmd(a, m78.SMOKE_PARENT, 0, work, cdir, smoke=(1, m78.SMOKE_STEPS, m78.SMOKE_WARMUP)) + ['--arm', 'ctrl']
    bud.reserve('smoke_A', m78.SMOKE_STEPS + phase_ceiling(m78.SMOKE_STEPS))
    rc, wall = _run(cmd, work / 'phase0.log', _env(a, True, a.label_procs))
    tel = json.loads((cdir / 't76' / 'phase0.json').read_text()) if (cdir / 't76' / 'phase0.json').exists() else {}
    used = m78.SMOKE_STEPS + int(tel.get('lookahead_frames', 0))
    bud.settle('smoke_A', used, {'job': 'smoke_A', 'rc': rc, 'wall_s': wall})
    if (work / 'train_phase0.jsonl').exists():
        shutil.copyfile(work / 'train_phase0.jsonl', cdir / 'train_phase0.jsonl')
    if (work / 'phase0.log').exists():
        shutil.copyfile(work / 'phase0.log', cdir / 'phase0.log')
    res.update({'rc': rc, 'wall_s': wall, 't76': tel, 'decisions_incl_lookahead': used,
                'decisions_per_s': round(used / wall, 2) if wall else None,
                'model_sha256': file_sha(work / 'model_phase0.pt'),
                'model_state_sha256': model_state_sha256(work / 'model_phase0.pt'),
                'step_log_sha256': file_sha(cdir / 'steps' / 'phase0.steps.jsonl.gz'),
                'fork_log_sha256': file_sha(cdir / 't76' / 'phase0.forks.jsonl.gz'),
                'train_log_sha256': file_sha(cdir / 'train_phase0.jsonl'),
                'decisions_charged': sum(json.loads((out / 'budget.json').read_text())['charged'].values())})
    if res['model_sha256'] and (work / 'model_phase0.pt').exists():
        shutil.copyfile(work / 'model_phase0.pt', cdir / 'model_phase0.pt')
    if tel.get('decisions'):
        share = tel['forks'] / tel['decisions']
        per_fork = tel['lookahead_frames'] / tel['forks'] if tel['forks'] else 0.0
        res['projection'] = chain_projection(share, per_fork, res['decisions_per_s'])
    _w(out / 'smoke.json', res)
    print(json.dumps({k: v for k, v in res.items() if k != 'provenance'}, indent=1, default=float))
    return 0 if rc == 0 else 1


def chain_decisions(share, per_fork):
    """One lineage: phase 0 (critic warm-up 25,088 + 25,088) + 5 phases x 25,088, every lookahead decision charged."""
    base = m61.phase_total(0) + 5 * m61.PHASE
    return base * (1 + share * per_fork)


def chain_projection(share, per_fork, rate, rebuild_s=0.0, val_s=0.0):
    d = chain_decisions(share, per_fork)
    wall = d / rate if rate else None
    return {'fork_share': share, 'lookahead_per_fork': per_fork, 'decisions_per_s': rate,
            'chain_training_incl_lookahead': round(d),
            'chain_training_wall_h': round(wall / 3600, 3) if wall else None,
            'chain_wall_h_incl_rebuild_val': round((wall + rebuild_s + val_s) / 3600, 3) if wall else None,
            'max_chain_wall_h': MAX_CHAIN_WALL_H,
            'cp1_total_incl_rebuild_val': round(3 * (d + 150_000 + 4 * 20_015))}


def f0_compare(a_dir, b_dir, local_smoke=EVIDENCE / 'm78_t76_student_20261209' / 'checks'):
    """F0 (c): two runner smokes identical (step logs incl. labels, fork logs, train logs, model sha256); equality with
    M78's committed local smoke A is report-only."""
    A, B = pathlib.Path(a_dir), pathlib.Path(b_dir)
    sa, sb = json.loads((A / 'smoke.json').read_text()), json.loads((B / 'smoke.json').read_text())
    same = {
        'step_logs': read_gz(A / 'smoke_A' / 'steps' / 'phase0.steps.jsonl.gz') == read_gz(B / 'smoke_A' / 'steps' / 'phase0.steps.jsonl.gz'),
        'fork_logs': read_gz(A / 'smoke_A' / 't76' / 'phase0.forks.jsonl.gz') == read_gz(B / 'smoke_A' / 't76' / 'phase0.forks.jsonl.gz'),
        'train_logs': (A / 'smoke_A' / 'train_phase0.jsonl').read_text() == (B / 'smoke_A' / 'train_phase0.jsonl').read_text(),
        'final_model': sa['model_sha256'] is not None and sa['model_sha256'] == sb['model_sha256'],
        'final_model_state': sa.get('model_state_sha256') is not None
        and sa.get('model_state_sha256') == sb.get('model_state_sha256')}
    L = pathlib.Path(local_smoke)
    rep = {}
    if (L / 'smoke.json').exists():
        sl = json.loads((L / 'smoke.json').read_text())
        rep = {'model_equals_local': sa['model_sha256'] == sl['runs']['A']['model_sha256'],
               'fork_log_equals_local': read_gz(A / 'smoke_A' / 't76' / 'phase0.forks.jsonl.gz')
               == read_gz(L / 'smoke_A' / 't76' / 'phase0.forks.jsonl.gz'),
               'step_log_equals_local': read_gz(A / 'smoke_A' / 'steps' / 'phase0.steps.jsonl.gz')
               == read_gz(L / 'smoke_A' / 'steps' / 'phase0.steps.jsonl.gz'),
               'local_model_sha256': sl['runs']['A']['model_sha256']}
    return {'identical': same, 'pass': bool(all(same.values()) and sa.get('rc') == 0 and sb.get('rc') == 0),
            'report_only_vs_local': rep}


# ------------------------------------------------------------------ M78 CP1: one lineage per runner job
def chain80(a, R, bud, p, t0):
    name = m78.arm_name(p)
    cdir, work = pathlib.Path(a.out_dir) / name, pathlib.Path(a.work_dir) / name
    cdir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    for j in range(m73.LAST_PHASE + 1):
        if (work / f'state_phase{j}.json').exists():
            continue
        if time.time() - t0 > a.wall_limit_s:
            bud.note({'job': f'{name}_phase{j}', 'skipped': 'wall_limit'})
            return False
        base = m61.phase_total(j)
        key = f'train_{name}_phase{j}'
        res = phase_reservation(base, bud.total(), bud.limit)
        if res is None or not bud.reserve(key, res):
            bud.note({'job': key, 'skipped': 'hard_stop'})
            return False
        cmd = m61._phase_cmd(a, p, j, work, cdir) + ['--arm', 'ctrl']
        env = _env(a, True, a.label_procs)
        env['M80_LOOKAHEAD_CEIL'] = str(res - base)      # the phase process fails closed above this lookahead
        rc, wall = _run(cmd, work / f'phase{j}.log', env)
        ok = rc == 0 and (work / f'state_phase{j}.json').exists()
        tq = cdir / 't76' / f'phase{j}.json'
        la = json.loads(tq.read_text())['lookahead_frames'] if tq.exists() else res - base
        bud.settle(key, base + la, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': base, 'lookahead': la})
        print(f'{time.strftime("%H:%M:%S")} {key} rc {rc} wall {wall} lookahead {la} total {bud.total()}', flush=True)
        if (work / f'phase{j}.log').exists():
            shutil.copyfile(work / f'phase{j}.log', cdir / f'phase{j}.process.log')
        if not ok:
            return False
    last = m73.LAST_PHASE
    model = work / f'model_phase{last}.pt'
    shutil.copyfile(model, cdir / f'cp1_model_phase{last}.pt')
    shutil.copyfile(work / f'state_phase{last}.json', cdir / f'cp1_state_phase{last}.json')
    for j in range(last + 1):
        if (work / f'train_phase{j}.jsonl').exists():
            shutil.copyfile(work / f'train_phase{j}.jsonl', cdir / f'train_phase{j}.jsonl')
    sha = sha256(model)
    m72.Pool(min(a.nproc, len(m73.VAL_SEEDS))).run([
        lambda s=s: m70.episode_job(R, bud, 'val', name, model, sha, 1, s, cdir / f'val_phase{last}', 1)
        for s in m73.VAL_SEEDS])
    return True


def select_fidelity(out, p, n=FIDELITY_PER_CHAIN, seed=FIDELITY_SEED):
    rows = []
    for j in range(m73.LAST_PHASE + 1):
        q = pathlib.Path(out) / m78.arm_name(p) / 't76' / f'phase{j}.forks.jsonl.gz'
        if q.exists():
            rows += [(p, j, r[0], r[3]) for r in read_gz(q)]
    take = []
    for h in (1, 0):
        c = [r for r in rows if r[3] == h]
        if c:
            take.append(c[0])
    rest = [r for r in rows if r not in take]
    rng = random.Random(seed + p)
    take += rng.sample(rest, max(0, min(len(rest), n - len(take))))
    return sorted((r[0], r[1], r[2]) for r in take)


def chain_fidelity(a, bud, p):
    out = pathlib.Path(a.out_dir)
    fo = out / m78.arm_name(p) / 'fidelity.json'
    st = select_fidelity(out, p)
    if len(st) < FIDELITY_PER_CHAIN:
        _w(fo, {'rows': [], 'error': f'only {len(st)} forked states'})
        return
    worst = sum(i + LOOKAHEAD_H + 1 for _, _, i in st) + 20_000 * len(st)
    if not bud.reserve('fidelity', worst):
        bud.note({'job': 'fidelity', 'skipped': 'hard_stop'})
        return
    rc, wall = _run(ME + ['cp2-fresh', *_lib(a), '--out-dir', str(out), '--states', json.dumps(st), '--out', str(fo)],
                    out / m78.arm_name(p) / 'fidelity.log', _env(a, False))
    fr = json.loads(fo.read_text())['frames'] if fo.exists() else worst
    bud.settle('fidelity', fr, {'job': 'fidelity', 'rc': rc, 'wall_s': wall})


def vendor_gate(a):
    """F0' (i)+(ii): record the CPU, run M78 smoke A once (cmd_f0_smoke unchanged, own budget file, charged to M80
    F0'), compare its model-state digest with the committed reference of this vendor. Writes vendor_gate.json (and
    vendor_gate_fail on a miss) in the job's output directory."""
    out = pathlib.Path(a.out_dir)
    vendor, model = cpu_vendor()
    g = argparse.Namespace(**vars(a))
    g.out_dir = str(out / 'vendor_gate')
    g.gate_limit = GATE_HARD_STOP
    t0 = time.time()
    rc = cmd_f0_smoke(g)
    sp = out / 'vendor_gate' / 'smoke.json'
    smoke = json.loads(sp.read_text()) if sp.exists() else None
    res = gate_verdict(vendor, smoke)
    bp = out / 'vendor_gate' / 'budget.json'
    res.update({'cpu_model_name': model, 'smoke_rc': rc, 'wall_s': round(time.time() - t0, 1),
                'decisions_charged': sum(json.loads(bp.read_text())['charged'].values()) if bp.exists() else None,
                'gate_hard_stop': GATE_HARD_STOP})
    _w(out / 'vendor_gate.json', res)
    if not res['pass']:
        (out / 'vendor_gate_fail').write_text(json.dumps(res, sort_keys=True) + '\n')
    return res


def cmd_chain(a):
    if not m78.preregistered():
        sys.exit('M78 CP1 chains need the M78 preregistration in the ledger')
    apply80()
    p = int(a.parent)
    if p not in m78.PARENTS:
        sys.exit('unknown parent')
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    gate = vendor_gate(a)
    R = m70.Run(a)
    bud = m67.Budget(out / f'budget_{p}.json', 0, CHAIN_HARD_STOP)
    meta = {'parent': p, 'start_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'label_procs': a.label_procs,
            'chain_hard_stop': CHAIN_HARD_STOP, 'provenance': provenance(a), 'vendor_gate': gate}
    if not gate['pass']:
        meta['stopped'] = 'vendor_gate_fail'
        _w(out / f'chain_{p}.json', meta)
        sys.exit(f'vendor_gate_fail: {gate}')
    m72.Pool(a.nproc).run([lambda it=it: m70.rebuild_job(R, bud, p, it) for it in range(m61.M54_ITERS)])
    ok, sums = m61.rebuild_ok(a.work_dir, p)
    meta['rebuild_ok'], meta['rebuild_wall_s'] = bool(ok), round(time.time() - t0, 1)
    _w(out / f'chain_{p}.json', meta)
    if not ok:
        sys.exit(f'aux-buffer rebuild of {p} failed')
    done = chain80(a, R, bud, p, t0)
    meta['chain_complete'] = bool(done)
    meta['training_wall_s'] = round(time.time() - t0, 1)
    if done:
        chain_fidelity(a, bud, p)
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta['wall_s'] = round(time.time() - t0, 1)
    meta['decisions_charged'] = sum(json.loads((out / f'budget_{p}.json').read_text())['charged'].values())
    _w(out / f'chain_{p}.json', meta)
    return 0 if done else 1


# ------------------------------------------------------------------ M78 CP1 compute (local, on the collected chains)
def cp1_rule(pick, lost, clears, deaths, bombs, fatal_outward):
    """Brief 2026-12-09-b M78 CP1 (verbatim): ARM pooled val pickups >= 13,403; pooled lost <= 3,763; clears >= 11/12;
    deaths <= 9; Bombs 0, fatal outward 0. Unambiguous = every condition clears by > 2 % relative (>= 1 count for
    integer counts)."""
    c = {'pickups': pick >= CP1_MIN_PICKUPS, 'lost': lost <= CP1_MAX_LOST, 'clears': clears >= CP1_MIN_CLEARS,
         'deaths': deaths <= CP1_MAX_DEATHS, 'bombs': bombs == 0, 'fatal_outward': fatal_outward == 0}
    un = {'pickups': pick > Fraction(CP1_MIN_PICKUPS) * (1 + UNAMBIGUOUS_REL),
          'lost': lost < Fraction(CP1_MAX_LOST) * (1 - UNAMBIGUOUS_REL),
          'clears': clears >= CP1_MIN_CLEARS + 1, 'deaths': deaths <= CP1_MAX_DEATHS - 1,
          'bombs': bombs == 0, 'fatal_outward': fatal_outward == 0}
    ok = all(c.values())
    return {'conditions': c, 'pass': bool(ok), 'unambiguous_by_condition': un,
            'unambiguous_pass': bool(ok and all(un.values())),
            'values': {'pickups': pick, 'lost': lost, 'clears': clears, 'deaths': deaths, 'bombs': bombs,
                       'fatal_outward': fatal_outward},
            'pickup_ratio_vs_m72_control': pick / M72_CONTROL_VAL['pickups'],
            'lost_ratio_vs_m72_control': lost / M72_CONTROL_VAL['lost']}


def cp1_compute(out):
    out = pathlib.Path(out)
    vals = {m78.arm_name(p): m70.val_summary(out / m78.arm_name(p) / f'val_phase{m73.LAST_PHASE}', stages=(1,))
            for p in m78.PARENTS}
    fid = {}
    for p in m78.PARENTS:
        fo = out / m78.arm_name(p) / 'fidelity.json'
        rows = json.loads(fo.read_text()).get('rows', []) if fo.exists() else []
        fid[p] = {'n': len(rows), 'matches': sum(r['match'] for r in rows)}
    fid_ok = all(v['n'] >= FIDELITY_PER_CHAIN and v['n'] == v['matches'] for v in fid.values())
    if not all(v is not None for v in vals.values()):
        return vals, {'pass': False, 'complete': False, 'label_fidelity': fid,
                      'reason': 'incomplete (infrastructure failure, budget or wall stop)'}

    def tot(k):
        return sum(vals[m78.arm_name(p)]['s1'][k] for p in m78.PARENTS)
    g = cp1_rule(tot('pickups'), tot('lost'), tot('clears'), tot('deaths'), tot('bombs'), tot('fatal_outward'))
    g['complete'] = True
    g['difficulty_ok'] = all(v['s1']['difficulty_ok'] for v in vals.values())
    g['label_fidelity'] = {'per_parent': {str(k): v for k, v in fid.items()}, 'pass': bool(fid_ok)}
    if not g['difficulty_ok']:
        g['pass'] = g['unambiguous_pass'] = False
        g['reason'] = 'difficulty check failed'
    if g['pass'] and not fid_ok:
        g['pass'] = g['unambiguous_pass'] = False
        g['reason'] = 'label fidelity check failed (infrastructure; CP1 INDETERMINATE)'
    g['m72_control_val'] = dict(M72_CONTROL_VAL)
    return vals, g


def check_manifest(d):
    """Re-check a committed-back job output directory against its SHA256SUMS: (n files, mismatches)."""
    d = pathlib.Path(d)
    bad, n = [], 0
    for line in (d / 'SHA256SUMS').read_text().splitlines():
        h, _, rel = line.partition('  ')
        n += 1
        if not (d / rel).exists() or sha256(d / rel) != h:
            bad.append(rel)
    return n, bad


def merge_results(job_dir, dst):
    """Symlink view of the per-runner chain outputs (results/<job>/chain-<p>/...) as one CP1 directory: dst/<arm>/ and
    dst/chain_<p>.json, so cp1_compute reads all three lineages. Returns the manifest check per runner."""
    job_dir, dst = pathlib.Path(job_dir), pathlib.Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    checks = {}
    for p in m78.PARENTS:
        src = job_dir / f'chain-{p}'
        if not src.exists():
            checks[str(p)] = None
            continue
        n, bad = check_manifest(src)
        checks[str(p)] = {'files': n, 'mismatches': bad}
        for name in (m78.arm_name(p), f'chain_{p}.json', f'budget_{p}.json'):
            link = dst / name
            if (src / name).exists() and not link.exists():
                link.symlink_to((src / name).resolve())
    return checks


def cmd_cp1(a):
    global PREREGISTRATION
    PREREGISTRATION = prereg_id()
    if getattr(a, 'results_dir', None):
        merged = pathlib.Path(a.work_dir if getattr(a, 'work_dir', None) else '/tmp') / 'm78_cp1_merged'
        manifests = merge_results(a.results_dir, merged)
        vals, g = cp1_compute(merged)
        res = {'task': 'M78', 'run_under': TASK_ID, 'checkpoint': 'CP1', 'preregistration': PREREGISTRATION, 'cp1': g,
               'val_seeds': m73.VAL_SEEDS, 'val': vals, 't76_training': {}, 'chains': {}, 'manifests': manifests,
               'results_dir': str(pathlib.Path(a.results_dir).resolve().relative_to(ROOT))}
        for p in m78.PARENTS:
            cdir = merged / m78.arm_name(p)
            res['t76_training'][m78.arm_name(p)] = m78.t76_training_summary(cdir) if cdir.exists() else None
            cj = merged / f'chain_{p}.json'
            res['chains'][str(p)] = json.loads(cj.read_text()) if cj.exists() else None
        res['decisions_cp1'] = sum((c or {}).get('decisions_charged', 0) for c in res['chains'].values())
        res['hard_stop'] = CP1_HARD_STOP
        _w(pathlib.Path(a.out_dir) / 'cp1' / 'cp1.json', res)
        print(json.dumps({'cp1': g, 'decisions_cp1': res['decisions_cp1'], 'manifests': manifests}, indent=1, default=float))
        return 0
    out = pathlib.Path(a.out_dir)
    vals, g = cp1_compute(out)
    res = {'task': 'M78', 'run_under': TASK_ID, 'checkpoint': 'CP1', 'preregistration': PREREGISTRATION, 'cp1': g,
           'val_seeds': m73.VAL_SEEDS, 'val': vals, 't76_training': {}, 'chains': {}}
    for p in m78.PARENTS:
        cdir = out / m78.arm_name(p)
        res['t76_training'][m78.arm_name(p)] = m78.t76_training_summary(cdir) if cdir.exists() else None
        cj = out / f'chain_{p}.json'
        res['chains'][str(p)] = json.loads(cj.read_text()) if cj.exists() else None
    res['decisions_cp1'] = sum((c or {}).get('decisions_charged', 0) for c in res['chains'].values())
    res['hard_stop'] = CP1_HARD_STOP
    _w(out / 'cp1' / 'cp1.json', res)
    print(json.dumps({'cp1': g, 'decisions_cp1': res['decisions_cp1']}, indent=1, default=float))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        sys.exit(__doc__)
    mode = argv[0]
    if mode == 'phase':
        apply80()
        j = int(argv[argv.index('--phase') + 1])
        steps = int(argv[argv.index('--smoke-steps') + 1]) if '--smoke-steps' in argv else m61.phase_total(j)
        ceil = phase_ceiling(steps)
        if os.environ.get('M80_LOOKAHEAD_CEIL'):
            ceil = min(ceil, int(os.environ['M80_LOOKAHEAD_CEIL']))
        install_async(int(os.environ.get('M80_LABEL_PROCS', '1')), ceil)
        return m78.cmd_phase_child76(argv)
    if mode == 'rebuild':
        apply80()
        return m61.main(argv)
    if mode == 'val-episode':
        apply80()
        return m73.cmd_val_episode_child(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('f0-replay', 'f0-smoke', 'chain'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--nothreads-shim', required=True)
        s.add_argument('--out-dir', required=True)
        s.add_argument('--work-dir', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=max(1, (os.cpu_count() or 2)))
        s.add_argument('--wall-limit-s', type=int, default=int(5.2 * 3600))
        s.add_argument('--seed', type=int, default=F0_REPLAY_SEED)
        s.add_argument('--parent', type=int, default=None)
    s = sub.add_parser('replay-child')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--out', required=True)
    s = sub.add_parser('cp2-fresh')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--out-dir', required=True)
    s.add_argument('--states', required=True)
    s.add_argument('--out', required=True)
    s = sub.add_parser('cp1')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--results-dir', default=None, help='committed-back runner outputs results/<job_id> (F0\')')
    s.add_argument('--work-dir', default=None)
    a = ap.parse_args(argv)
    if a.mode == 'cp2-fresh':
        return m78.cmd_cp2_fresh(a)
    return {'f0-replay': cmd_f0_replay, 'f0-smoke': cmd_f0_smoke, 'chain': cmd_chain, 'replay-child': cmd_replay_child,
            'cp1': cmd_cp1}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
