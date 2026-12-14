#!/usr/bin/env python3
"""M13: simulator-verified lookahead oracle, fidelity check, teacher/student label-quality audit,
and the pruned-oracle benchmark (briefs 2026-11-29-e and -f, task M13).

The simulator is deterministic, so the real engine can say which moves survive. At a decision
state the labelling process fork()s once per candidate action. Each child holds its action for
K = 8 frames, then follows the E2 risk teacher (risk_aware_teacher.risk_aware_action) for the
remaining H - K = 52 frames, reports (alive at H, first death frame, minimum bullet centre
distance, final gameplay_digest, sha256 of the per-frame digest sequence) through a pipe and
leaves with os._exit. The labelling process runs Taisei single-threaded (TAISEI_LOG_ASYNC=0 plus the
LD_PRELOAD shim research/rsi/oracle_nothreads.c, which makes the optional task-manager worker threads
fail to start, so Taisei uses its synchronous fallback); its per-step digests must equal the normal
multi-threaded pass-1 rollout. The parent waits for every child and continues unchanged (checked: its
own per-step digests must equal the pass-1 rollout's). Before every fork the process must have
exactly one thread (/proc/self/task); otherwise it fails closed.

Oracle label (full):   safe set = actions alive at H; oracle action = teacher-score argmax
                       (first maximum) within the safe set; empty safe set -> the action with the
                       latest death frame (ties: higher teacher score, then lower index).
Pruned oracle (-f):    danger state = teacher max score < -1. Non-danger -> the teacher's label,
                       no lookahead. Danger -> the same rule restricted to the teacher's top 8
                       actions (by score, ties to the lower index) plus stay (action 0).

Pipeline (one native process per job; independent jobs in parallel up to nproc):
  pass 1  rollout       E8 child-48600, deterministic argmax, skills NONE, Stage 1 Easy, 10k
                        frames, training game seeds 47000-47003 (exact torch_ppo.evaluate path).
  select  (pure)        200 audit states (>= 100 vulnerable states in the 120 decisions before a
                        death, rest uniform over vulnerable states), 36 fidelity (state, action)
                        pairs drawn from them, 300 uniform benchmark decisions (any state).
  pass 2  label         replay the recorded action sequence (no torch, no numpy), full 18-action
                        lookahead at audit states, production-mode pruned lookahead at benchmark
                        states (timed, child CPU via wait4).
  fidelity              fresh process: reset(seed) + replay the prefix + the same continuation;
                        must match the fork child's digest, digest-sequence hash, alive flag and
                        death frame. One mismatch invalidates the oracle.
  finalize/recompute    pure aggregation -> result.json, DATASET_CARD.json, SHA256SUMS.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import pathlib
import platform
import random
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

PREREGISTRATION = 'T-20261128-85'
TASK_ID = 'M13'
K_HOLD, HORIZON = 8, 60
PRE_HIT_WINDOW = 120
N_AUDIT, N_PRE_HIT, N_FIDELITY, N_BENCH = 200, 100, 36, 300
DANGER_MAX_SCORE = -1.0
PRUNE_TOP = 8
STAY = 0
TRAIN_SEEDS = [47000, 47001, 47002, 47003]
FORBIDDEN = set(range(42152, 42168)) | set(range(43000, 43100))
TASK = dict(stage_id=1, difficulty=1, practice=False, max_frames=10000, frames_per_action=1)
STUDENT = ('research/rsi/evidence/e8_dagger_finetune_20261129/e8_child_of_48600/child.pt',
           'bdd4270578e97a2a2317169517b10423e20d936ac0931dcad13aee1d88e53ee9')
M10_TEACHER_TRACES = 'research/rsi/evidence/m10_ppo_v2_tooling_20261129/s_rollouts'
SELECT_SEED = 1313
BUDGET_DECISIONS = 1_500_000      # preregistered hard stop for the whole M13 run (one candidate)
# Hit rules. 'counter' = M13 as preregistered in T-20261128-85 (deaths counter / LOST; lags the hit by
# the 12-frame deathbomb window, supervisor finding SV-1). 'alive_drop' = M16 fix (brief 2026-11-29-g):
# first frame where the alive flag skill_state[0] drops, or the counter increases, or LOST.
HIT_RULES = ('counter', 'alive_drop')
ANCHORS = ('counter', 'hit')
# Per-run configuration (oracle_config.json in the evidence dir). Absent file = the M13 run.
M13_CONFIG = {'task': 'M13', 'preregistration': 'T-20261128-85', 'hit_rule': 'counter', 'anchor': 'counter',
              'n_bench': 300, 'budget': 1_500_000, 'compare_to': None}
M16_CONFIG = {'task': 'M16', 'preregistration': 'T-20261128-89', 'hit_rule': 'alive_drop', 'anchor': 'hit',
              'n_bench': 100, 'budget': 450_000,
              'compare_to': 'research/rsi/evidence/m13_oracle_lookahead_20261129'}
CONFIGS = {'M13': M13_CONFIG, 'M16': M16_CONFIG}


def load_config(out):
    f = pathlib.Path(out) / 'oracle_config.json'
    return json.loads(f.read_text()) if f.exists() else dict(M13_CONFIG)
JOB_TIMEOUT_S = 2 * 3600          # strategy 4a: <= 2 h per job
# Decision rule thresholds (brief -e / -f).
MATERIAL, FINE, PRUNE_OK = 0.10, 0.03, 0.02


# ------------------------------------------------------------------ pure helpers (tested)
def is_stay(a):
    return int(a) % 9 == 0


def first_argmax(scores, allowed=None):
    best, best_s = None, float('-inf')
    for a, s in enumerate(scores):
        if allowed is not None and a not in allowed:
            continue
        if s > best_s:
            best, best_s = a, s
    return best


def oracle_label(scores, outcomes, candidates=None):
    """outcomes: {action: {'alive': bool, 'death_frame': int|None}}. Returns (action, safe_set)."""
    cand = sorted(outcomes) if candidates is None else sorted(candidates)
    safe = [a for a in cand if outcomes[a]['alive']]
    if safe:
        return first_argmax(scores, set(safe)), safe
    # empty safe set: latest death frame, then higher teacher score, then lower index
    best = max(cand, key=lambda a: (outcomes[a]['death_frame'] or 0, scores[a], -a))
    return best, safe


def prune_candidates(scores):
    order = sorted(range(len(scores)), key=lambda a: (-scores[a], a))
    return sorted(set(order[:PRUNE_TOP]) | {STAY})


def is_danger(scores):
    return max(scores) < DANGER_MAX_SCORE


def pruned_label(scores, outcomes):
    """Pruned oracle on a state with full outcomes known (audit comparison)."""
    if not is_danger(scores):
        return first_argmax(scores), None
    cand = prune_candidates(scores)
    a, safe = oracle_label(scores, outcomes, cand)
    return a, safe


def hit_decisions(steps, anchor='counter'):
    """'counter': decisions j with post.deaths > pre.deaths (M13). 'hit': the hit transition, i.e. j with
    pre-step alive and post-step not alive; post-step alive of j is the pre-step alive of j + 1 (the last
    decision, which has no successor, counts as a hit only if its counter rises while alive)."""
    if anchor == 'counter':
        return [r['i'] for r in steps if r['post_deaths'] > r['pre_deaths']]
    if anchor != 'hit':
        raise ValueError(anchor)
    out = []
    for k, r in enumerate(steps):
        post_alive = steps[k + 1]['alive'] if k + 1 < len(steps) else not (r['post_deaths'] > r['pre_deaths'])
        if r['alive'] and not post_alive:
            out.append(r['i'])
    return out


def pre_hit_indices(steps, window=PRE_HIT_WINDOW, anchor='counter'):
    """Decision indices i with a hit at decision j (see hit_decisions), i <= j < i + window."""
    hits = hit_decisions(steps, anchor)
    out = set()
    for j in hits:
        out.update(range(max(0, j - window + 1), j + 1))
    return out


def select_states(rollouts, rng_seed=SELECT_SEED, anchor='counter', n_bench=N_BENCH):
    """rollouts: {seed: [step dicts]}. Deterministic selection (pure)."""
    rng = random.Random(rng_seed)
    vuln, pre = [], []
    for seed in sorted(rollouts):
        steps = rollouts[seed]
        ph = pre_hit_indices(steps, anchor=anchor)
        for r in steps:
            if r['alive'] and not r['invulnerable']:
                vuln.append((seed, r['i']))
                if r['i'] in ph:
                    pre.append((seed, r['i']))
    if len(pre) < N_PRE_HIT:
        raise ValueError(f'only {len(pre)} pre-hit vulnerable states')
    pre_sel = rng.sample(pre, N_PRE_HIT)
    rest_pool = sorted(set(vuln) - set(pre_sel))
    uni_sel = rng.sample(rest_pool, N_AUDIT - N_PRE_HIT)
    pre_set = set(pre)
    audit = [{'seed': s, 'i': i, 'stratum': 'pre_hit', 'in_pre_hit_window': True} for s, i in pre_sel] + \
            [{'seed': s, 'i': i, 'stratum': 'uniform', 'in_pre_hit_window': (s, i) in pre_set} for s, i in uni_sel]
    fid = rng.sample(range(len(audit)), N_FIDELITY)
    fidelity = [{'seed': audit[k]['seed'], 'i': audit[k]['i'], 'action': rng.randrange(18)} for k in sorted(fid)]
    allsteps = [(s, r['i']) for s in sorted(rollouts) for r in rollouts[s]]
    bench = rng.sample(allsteps, n_bench)
    benchmark = [{'seed': s, 'i': i} for s, i in sorted(bench)]
    audit.sort(key=lambda d: (d['seed'], d['i']))
    return {'audit': audit, 'fidelity': fidelity, 'benchmark': benchmark,
            'pool_sizes': {'vulnerable': len(vuln), 'pre_hit_vulnerable': len(pre), 'all_decisions': len(allsteps)}}


def rate(num, den):
    return None if not den else num / den


def decision_rule(prehit_fatal_rate):
    if prehit_fatal_rate is None:
        return 'INDETERMINATE'
    if prehit_fatal_rate >= MATERIAL:
        return 'MATERIAL'
    if prehit_fatal_rate < FINE:
        return 'FINE'
    return 'BETWEEN'


def m14_oracle_choice(disagreement):
    return None if disagreement is None else ('pruned' if disagreement <= PRUNE_OK else 'full')


def quality(states, who):
    """Oracle-fatal rate of `who` ('teacher'|'student') labels over states with a non-empty safe set."""
    den = [s for s in states if s['safe']]
    fatal = [s for s in den if s[who] not in s['safe']]
    return {'states': len(states), 'nonempty_safe_set': len(den), 'oracle_fatal': len(fatal),
            'oracle_fatal_rate': rate(len(fatal), len(den)),
            'oracle_fatal_that_are_stays': sum(is_stay(s[who]) for s in fatal),
            'oracle_fatal_stay_share': rate(sum(is_stay(s[who]) for s in fatal), len(fatal))}


# ------------------------------------------------------------------ IO helpers
def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def write_gz(path, rows):
    with gzip.GzipFile(path, 'xb', mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r, sort_keys=True) + '\n').encode())


def read_gz(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def thread_count():
    return len(os.listdir('/proc/self/task'))


def assert_single_thread():
    n = thread_count()
    if n != 1:
        raise RuntimeError(f'fail closed: {n} threads before fork (oracle requires 1)')


def make_env(a):
    from native_rl.env import EnvConfig, TaiseiEnv
    return TaiseiEnv(EnvConfig(library_path=a.library, resource_path=a.resource_path, **TASK))


def min_bullet_distance(obs):
    best = None
    for b in obs['bullets']:
        if len(b) >= 7 and b[6]:
            d = math.hypot(b[0] * 480.0, b[1] * 560.0)
            best = d if best is None or d < best else best
    return best


def is_hit(obs, info, deaths0, hit_rule, status_lost):
    if hit_rule not in HIT_RULES:
        raise ValueError(hit_rule)
    if obs['deaths'] > deaths0 or info['status'] == status_lost:
        return True
    return hit_rule == 'alive_drop' and not obs['skill_state'][0]


def continuation(env, obs, action, deaths0, hit_rule='alive_drop'):
    """Hold `action` for K_HOLD frames, then follow the teacher up to HORIZON frames."""
    from native_rl.taisei_ffi import STATUS_RUNNING, STATUS_LOST
    from risk_aware_teacher import risk_aware_action
    env.cfg.max_frames = env.elapsed + HORIZON + 1  # this copy only: do not stop at the time limit
    digests, death_frame, mind, frames = [], None, min_bullet_distance(obs), 0
    for t in range(1, HORIZON + 1):
        move = action if t <= K_HOLD else risk_aware_action(obs)
        obs, _, term, trunc, info = env.step((int(move), 0))
        frames += 1
        digests.append(int(obs['gameplay_digest']))
        d = min_bullet_distance(obs)
        if d is not None and (mind is None or d < mind):
            mind = d
        if death_frame is None and is_hit(obs, info, deaths0, hit_rule, STATUS_LOST):
            death_frame = t
        if term or info['status'] != STATUS_RUNNING:
            break
    return {'alive': death_frame is None and frames == HORIZON, 'death_frame': death_frame,
            'frames': frames, 'min_bullet_distance_px': None if mind is None else round(mind, 3),
            'digest_end': digests[-1] if digests else None,
            'digest_seq_sha256': hashlib.sha256(json.dumps(digests).encode()).hexdigest()}


def fork_lookahead(env, obs, actions, max_conc, hit_rule='alive_drop'):
    """Fork one child per action; returns ({action: outcome}, child_cpu_s, wall_s)."""
    deaths0 = int(obs['deaths'])
    results, running, cpu, t0 = {}, {}, 0.0, time.time()
    pending = list(actions)

    def reap():
        nonlocal cpu
        pid, status, ru = os.wait4(-1, 0)
        a, fd = running.pop(pid)
        with os.fdopen(fd, 'rb') as f:
            data = f.read()
        cpu += ru.ru_utime + ru.ru_stime
        if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0 or not data:
            raise RuntimeError(f'lookahead child for action {a} failed (status {status})')
        results[a] = json.loads(data)

    while pending or running:
        while pending and len(running) < max_conc:
            a = pending.pop(0)
            assert_single_thread()
            r, w = os.pipe()
            pid = os.fork()
            if pid == 0:  # child
                code = 0
                try:
                    os.close(r)
                    out = continuation(env, obs, a, deaths0, hit_rule)
                    os.write(w, json.dumps(out).encode())
                except BaseException as exc:  # noqa: BLE001
                    try:
                        sys.stderr.write(f'child error: {exc!r}\n')
                    finally:
                        code = 3
                finally:
                    os._exit(code)
            os.close(w)
            running[pid] = (a, r)
        reap()
    return results, cpu, time.time() - t0


# ------------------------------------------------------------------ native modes
def cmd_rollout(a):
    import torch
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    from risk_aware_teacher import risk_aware_scores
    if a.seed in FORBIDDEN or a.seed not in TRAIN_SEEDS:
        sys.exit('not an M13 training seed')
    torch.set_num_threads(1)
    ck = ROOT / STUDENT[0]
    if sha256(ck) != STUDENT[1]:
        sys.exit('student checkpoint sha256 mismatch')
    steps = []

    class SpyEnv(torch_ppo.TaiseiEnv):
        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            self._spy = obs
            self._digest0 = int(obs['gameplay_digest'])
            return obs, info

        def step(self, action):
            obs = self._spy
            p = obs['player']
            move = int(action[0] if isinstance(action, (tuple, list)) else action)
            sc = risk_aware_scores(obs)
            out = super().step(action)
            o2, info = out[0], out[4]
            steps.append({'i': len(steps), 'move': move, 'skill': int(action[1]) if isinstance(action, (tuple, list)) else 0,
                          'alive': bool(obs['skill_state'][0]), 'invulnerable': bool(p[7]),
                          'pre_deaths': int(obs['deaths']), 'post_deaths': int(o2['deaths']),
                          'logical_frame': int(obs['logical_frame']),
                          'scores': [round(float(v), 4) for v in sc], 'teacher': first_argmax(sc),
                          'digest_after': int(info['digest'])})
            self._spy = o2
            return out

    torch_ppo.TaiseiEnv = SpyEnv
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, **TASK)
    reports = torch_ppo.evaluate(cfg, str(ck), episodes=1, seed=a.seed, sampled=False, force_skill_none=True)
    write_gz(a.out, steps)
    write_gz(a.report_out, reports)
    print(json.dumps({'seed': a.seed, 'decisions': len(steps), 'alive_frames': reports[0]['alive_frames'],
                      'deaths': reports[0]['deaths']}))


def replay_to(env, seed, steps, upto, check=True):
    obs, _ = env.reset(seed=seed)
    for r in steps[:upto]:
        obs, _, _, _, info = env.step((r['move'], r['skill']))
        if check and int(info['digest']) != r['digest_after']:
            raise RuntimeError(f'replay digest mismatch at decision {r["i"]}')
    return obs


def cmd_label(a):
    from risk_aware_teacher import risk_aware_scores
    steps = read_gz(a.rollout)
    sel = json.loads(pathlib.Path(a.selection).read_text())
    audit = {d['i']: d for d in sel['audit'] if d['seed'] == a.seed}
    bench = {d['i'] for d in sel['benchmark'] if d['seed'] == a.seed}
    conc = max(1, a.max_conc)
    out_audit, out_bench, frames = [], [], 0
    env = make_env(a)
    obs, _ = env.reset(seed=a.seed)
    threads_seen = thread_count()
    for r in steps:
        i = r['i']
        if i in audit or i in bench:
            sc = risk_aware_scores(obs)
            if [round(float(v), 4) for v in sc] != r['scores']:
                raise RuntimeError(f'teacher scores differ from pass 1 at {i}')
        if i in audit:
            res, cpu, wall = fork_lookahead(env, obs, list(range(18)), conc, a.hit_rule)
            frames += sum(v['frames'] for v in res.values())
            out_audit.append({'seed': a.seed, 'i': i, 'stratum': audit[i]['stratum'],
                              'in_pre_hit_window': audit[i]['in_pre_hit_window'], 'scores': r['scores'],
                              'teacher': r['teacher'], 'student': r['move'],
                              'outcomes': {str(k): v for k, v in sorted(res.items())},
                              'child_cpu_s': round(cpu, 4), 'wall_s': round(wall, 4)})
        if i in bench:
            t0, c0 = time.time(), time.process_time()
            sc = r['scores']
            if is_danger(sc):
                res, cpu, _ = fork_lookahead(env, obs, prune_candidates(sc), conc, a.hit_rule)
                lab, _ = oracle_label(sc, res)
                fr = sum(v['frames'] for v in res.values())
            else:
                res, cpu, lab, fr = {}, 0.0, first_argmax(sc), 0
            frames += fr
            out_bench.append({'seed': a.seed, 'i': i, 'danger': is_danger(sc), 'label': lab,
                              'teacher': r['teacher'], 'lookahead_frames': fr, 'child_cpu_s': round(cpu, 4),
                              'parent_cpu_s': round(time.process_time() - c0, 4),
                              'wall_s': round(time.time() - t0, 4)})
        obs, _, _, _, info = env.step((r['move'], r['skill']))
        if int(info['digest']) != r['digest_after']:
            raise RuntimeError(f'parent disturbed: digest mismatch after decision {i}')
    write_gz(a.out, out_audit)
    write_gz(a.bench_out, out_bench)
    pathlib.Path(a.meta_out).write_text(json.dumps({
        'seed': a.seed, 'replayed_decisions': len(steps), 'lookahead_frames': frames,
        'parent_digests_match_pass1': True, 'threads_at_start': threads_seen, 'max_concurrent_children': conc}))
    print(json.dumps({'seed': a.seed, 'audit': len(out_audit), 'bench': len(out_bench), 'lookahead_frames': frames}))


def cmd_fidelity(a):
    steps = read_gz(a.rollout)
    env = make_env(a)
    obs = replay_to(env, a.seed, steps, a.index)
    out = continuation(env, obs, a.action, int(obs['deaths']), a.hit_rule)
    out.update({'seed': a.seed, 'i': a.index, 'action': a.action, 'prefix_decisions': a.index})
    with open(a.out, 'x', encoding='utf-8') as f:
        f.write(json.dumps(out))
        f.flush()
        os.fsync(f.fileno())
    print(json.dumps(out), flush=True)
    sys.stderr.flush()
    # Attempt 1 (T-20261128-85 run): one fidelity process segfaulted (rc -11) during native
    # teardown at interpreter exit, after writing its output; the multi-threaded Taisei teardown
    # races its task-manager threads. Leave without native teardown once the output is on disk.
    os._exit(0)


# ------------------------------------------------------------------ orchestration
def provenance(a):
    lock = dict(l.split('=', 1) for l in (ROOT / 'my_test/sim_rebuild/UPSTREAM_PUBLIC.lock').read_text().splitlines()
                if '=' in l)
    try:
        import torch
        tv = {'version': torch.__version__, 'git_version': torch.version.git_version}
    except Exception:  # noqa: BLE001
        tv = None
    return {'repo_head_at_run': subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True,
                                               text=True).stdout.strip(),
            'library_sha256': sha256(a.library), 'upstream_public_lock': lock, 'torch': tv,
            'student_checkpoint': {'path': STUDENT[0], 'sha256': STUDENT[1]},
            'nothreads_shim': {'path': a.nothreads_shim, 'sha256': sha256(a.nothreads_shim),
                               'source_sha256': sha256(HERE / 'oracle_nothreads.c')},
            'python': sys.version.split()[0], 'platform': platform.platform(), 'cpu_count': os.cpu_count()}


def run_jobs(jobs, nproc, meta, extra_env=None):
    """jobs: list of (name, argv). Runs up to nproc at once; any failure aborts (fail closed)."""
    pending, running = list(jobs), {}
    while pending or running:
        while pending and len(running) < nproc:
            name, argv = pending.pop(0)
            t0 = time.time()
            p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 env={**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                                      'MKL_NUM_THREADS': '1', **(extra_env or {})})
            running[name] = (p, t0)
        time.sleep(0.2)
        for name in list(running):
            p, t0 = running[name]
            if p.poll() is None:
                if time.time() - t0 > JOB_TIMEOUT_S:
                    p.kill()
                continue
            out = p.stdout.read()
            del running[name]
            meta['jobs'].append({'job': name, 'rc': p.returncode, 'seconds': round(time.time() - t0, 1),
                                 'tail': out[-1500:]})
            if p.returncode != 0:
                for q, _ in running.values():
                    q.kill()
                raise RuntimeError(f'job {name} failed rc={p.returncode}: {out[-1500:]}')


def label_env(a):
    """Labelling processes only: single-threaded Taisei (oracle_nothreads.c shim + sync log)."""
    pre = os.environ.get('LD_PRELOAD', '')
    return {'TAISEI_LOG_ASYNC': '0', 'LD_PRELOAD': a.nothreads_shim + (':' + pre if pre else '')}


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'rollouts').mkdir()
    (out / 'labels').mkdir()
    (out / 'fidelity').mkdir()
    base = [sys.executable, __file__]
    lib = ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])
    nproc = os.cpu_count() or 1
    cfg = dict(CONFIGS[a.task])
    (out / 'oracle_config.json').write_text(json.dumps(cfg, indent=1, sort_keys=True))
    hr = ['--hit-rule', cfg['hit_rule']]
    meta = {'provenance': provenance(a), 'jobs': [], 'nproc': nproc, 'oracle_config': cfg,
            'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    try:
        run_jobs([(f'rollout_{s}', base + ['rollout', '--seed', str(s), '--out', str(out / f'rollouts/{s}.steps.jsonl.gz'),
                                          '--report-out', str(out / f'rollouts/{s}.report.jsonl.gz')] + lib)
                  for s in TRAIN_SEEDS], nproc, meta)
        rollouts = {s: read_gz(out / f'rollouts/{s}.steps.jsonl.gz') for s in TRAIN_SEEDS}
        pass1 = sum(len(v) for v in rollouts.values())
        if cfg.get('compare_to'):
            ref = {s: read_gz(ROOT / cfg['compare_to'] / f'rollouts/{s}.steps.jsonl.gz') for s in TRAIN_SEEDS}
            if ref != rollouts:
                raise RuntimeError('pass-1 rollouts do not reproduce the reference run')
            meta['pass1_identical_to_reference'] = True
        sel = select_states(rollouts, anchor=cfg['anchor'], n_bench=cfg['n_bench'])
        worst = (pass1 * 2 + N_AUDIT * 18 * HORIZON + cfg['n_bench'] * 9 * HORIZON
                 + sum(f['i'] + HORIZON for f in sel['fidelity']))
        meta['budget_check'] = {'pass1_decisions': pass1, 'worst_case_total': worst, 'budget': cfg['budget']}
        if worst > cfg['budget']:
            raise RuntimeError(f'worst-case decisions {worst} exceed the preregistered budget')
        (out / 'selection.json').write_text(json.dumps(sel, indent=1, sort_keys=True))
        # label: one process per seed; children concurrency shares the cores
        conc = max(1, nproc // 2) if nproc >= 4 else nproc
        lab_par = max(1, nproc // conc)
        run_jobs([(f'label_{s}', base + ['label', '--seed', str(s), '--rollout', str(out / f'rollouts/{s}.steps.jsonl.gz'),
                                        '--selection', str(out / 'selection.json'), '--max-conc', str(conc),
                                        '--out', str(out / f'labels/{s}.audit.jsonl.gz'),
                                        '--bench-out', str(out / f'labels/{s}.bench.jsonl.gz'),
                                        '--meta-out', str(out / f'labels/{s}.meta.json')] + lib + hr)
                  for s in TRAIN_SEEDS], lab_par, meta, extra_env=label_env(a))
        run_jobs([(f'fidelity_{f["seed"]}_{f["i"]}_{f["action"]}',
                   base + ['fidelity', '--seed', str(f['seed']), '--index', str(f['i']), '--action', str(f['action']),
                           '--rollout', str(out / f'rollouts/{f["seed"]}.steps.jsonl.gz'),
                           '--out', str(out / f'fidelity/{f["seed"]}_{f["i"]}_{f["action"]}.json')] + lib + hr)
                  for f in sel['fidelity']], nproc, meta)
        meta['status'] = 'completed'
    except Exception as exc:  # noqa: BLE001
        meta['status'] = 'failed'
        meta['error'] = repr(exc)
        raise
    finally:
        meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        (out / 'jobs.json').write_text(json.dumps(meta, indent=1, sort_keys=True))
    finalize(out)


def fidelity_jobs(a, out, sel, lib):
    base = [sys.executable, __file__]
    return [(f'fidelity_{f["seed"]}_{f["i"]}_{f["action"]}',
             base + ['fidelity', '--seed', str(f['seed']), '--index', str(f['i']), '--action', str(f['action']),
                     '--rollout', str(out / f'rollouts/{f["seed"]}.steps.jsonl.gz'),
                     '--out', str(out / f'fidelity/{f["seed"]}_{f["i"]}_{f["action"]}.json')] + lib
                    + ['--hit-rule', load_config(out)['hit_rule']])
            for f in sel['fidelity']]


def cmd_fidelity_stage(a):
    """Re-run only the fidelity stage of a run whose rollout and label jobs all completed (rc 0).

    Used once after attempt 1's fidelity stage failed on an exit-time segfault (infrastructure).
    The failed attempt's jobs.json and partial fidelity outputs are kept as *_attempt1."""
    out = pathlib.Path(a.out_dir)
    old = json.loads((out / 'jobs.json').read_text())
    if not all(j['rc'] == 0 for j in old['jobs'] if not j['job'].startswith('fidelity_')):
        sys.exit('rollout/label jobs did not all complete; re-run everything instead')
    (out / 'jobs.json').rename(out / 'jobs_attempt1.json')
    (out / 'fidelity').rename(out / 'fidelity_attempt1')
    (out / 'fidelity').mkdir()
    sel = json.loads((out / 'selection.json').read_text())
    lib = ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])
    meta = {'provenance': provenance(a), 'jobs': [], 'nproc': os.cpu_count() or 1, 'stage': 'fidelity_only (attempt 2)',
            'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    try:
        run_jobs(fidelity_jobs(a, out, sel, lib), meta['nproc'], meta)
        meta['status'] = 'completed'
    except Exception as exc:  # noqa: BLE001
        meta['status'] = 'failed'
        meta['error'] = repr(exc)
        raise
    finally:
        meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        (out / 'jobs.json').write_text(json.dumps(meta, indent=1, sort_keys=True))
    finalize(out)


def hindsight_teacher(anchor='counter'):
    """Share of M10 teacher labels (seeds 47000-47003) within 120 decisions before a teacher death."""
    tot = vul = tot_ph = vul_ph = deaths = 0
    for s in TRAIN_SEEDS:
        rows = read_gz(ROOT / M10_TEACHER_TRACES / f'teacher_{s}.trace.jsonl.gz')
        steps = [{'i': k, 'pre_deaths': r['pre']['deaths'], 'post_deaths': r['post']['deaths'],
                  'alive': bool(r['pre']['alive'])} for k, r in enumerate(rows)]
        ph = pre_hit_indices(steps, anchor=anchor)
        deaths += sum(r['post_deaths'] > r['pre_deaths'] for r in steps)
        for k, r in enumerate(rows):
            v = r['pre']['alive'] and not r['pre']['invulnerable']
            tot += 1
            vul += v
            tot_ph += k in ph
            vul_ph += v and k in ph
    return {'source': M10_TEACHER_TRACES, **({'anchor': anchor} if anchor != 'counter' else {}),
            'episodes': len(TRAIN_SEEDS), 'decisions': tot, 'teacher_deaths': deaths,
            'share_within_120_before_death': rate(tot_ph, tot), 'vulnerable_decisions': vul,
            'vulnerable_share_within_120_before_death': rate(vul_ph, vul)}


def h16_verdict(cmp, prehit_rate):
    """Preregistered in T-20261128-89. SUPPORTED: mean safe-set size change on the shared states < 0 AND the
    teacher pre-hit oracle-fatal rate > M13's; FALSIFIED: no shared (state, action) flips safe -> fatal;
    otherwise INDETERMINATE."""
    m13 = cmp['m13_decision_rule']['teacher_prehit_oracle_fatal_rate']
    if cmp['flips_safe_to_fatal'] == 0:
        return 'FALSIFIED'
    if (cmp['mean_safe_set_size_change_on_overlap'] or 0) < 0 and prehit_rate is not None and prehit_rate > m13:
        return 'SUPPORTED'
    return 'INDETERMINATE'


def compare_with(out, cfg, rollouts, states):
    """M16 vs M13: pass-1 identity, audit overlap, per-(state, action) outcome flips, before/after rates."""
    ref = ROOT / cfg['compare_to']
    ref_roll = {s: read_gz(ref / f'rollouts/{s}.steps.jsonl.gz') for s in TRAIN_SEEDS}
    ref_res = json.loads((ref / 'result.json').read_text())
    ref_out = {(r['seed'], r['i']): {int(k): v for k, v in r['outcomes'].items()}
               for s in TRAIN_SEEDS for r in read_gz(ref / f'labels/{s}.audit.jsonl.gz')}
    ref_states = {(x['seed'], x['i']): x for x in read_gz(ref / 'oracle_labels.jsonl.gz')}
    new_out = {(r['seed'], r['i']): {int(k): v for k, v in r['outcomes'].items()}
               for s in TRAIN_SEEDS for r in read_gz(pathlib.Path(out) / f'labels/{s}.audit.jsonl.gz')}
    overlap = sorted(set(ref_out) & set(new_out))
    flips_sf, flips_fs, new_df, shift, digest_same, safe_delta, label_changed = 0, 0, {}, {}, 0, [], 0
    by_new = {(x['seed'], x['i']): x for x in states}
    for key in overlap:
        for a in range(18):
            o, n = ref_out[key][a], new_out[key][a]
            digest_same += o['digest_seq_sha256'] == n['digest_seq_sha256']
            if o['alive'] and not n['alive']:
                flips_sf += 1
                new_df[str(n['death_frame'])] = new_df.get(str(n['death_frame']), 0) + 1
            if not o['alive'] and n['alive']:
                flips_fs += 1
            if not o['alive'] and not n['alive'] and o['death_frame'] and n['death_frame']:
                d = str(o['death_frame'] - n['death_frame'])
                shift[d] = shift.get(d, 0) + 1
        safe_delta.append(len(by_new[key]['safe']) - len(ref_states[key]['safe']))
        label_changed += by_new[key]['oracle'] != ref_states[key]['oracle']
    bins = {'<=48': sum(v for k, v in new_df.items() if k != 'None' and int(k) <= 48),
            '49-60': sum(v for k, v in new_df.items() if k != 'None' and int(k) >= 49)}
    return {'reference': cfg['compare_to'], 'pass1_identical_to_reference': ref_roll == rollouts,
            'audit_overlap_states': len(overlap),
            'pre_hit_stratum_overlap': sum(1 for x in states if x['stratum'] == 'pre_hit'
                                           and (x['seed'], x['i']) in ref_states
                                           and ref_states[(x['seed'], x['i'])]['stratum'] == 'pre_hit'),
            'outcomes_compared': 18 * len(overlap), 'continuation_digest_sequences_identical': digest_same,
            'flips_safe_to_fatal': flips_sf, 'flips_fatal_to_safe': flips_fs,
            'flip_new_death_frame_histogram': dict(sorted(new_df.items(), key=lambda kv: int(kv[0]))),
            'flip_new_death_frame_bins': bins, 'fatal_both_death_frame_shift_histogram': shift,
            'mean_safe_set_size_change_on_overlap': rate(sum(safe_delta), len(safe_delta)),
            'oracle_label_changed_on_overlap': label_changed,
            'm13_teacher_label_quality': ref_res['teacher_label_quality'],
            'm13_student_label_quality': ref_res['student_label_quality'],
            'm13_decision_rule': ref_res['decision_rule']}


def finalize(out, write=True):
    out = pathlib.Path(out)
    rollouts = {s: read_gz(out / f'rollouts/{s}.steps.jsonl.gz') for s in TRAIN_SEEDS}
    reports = {s: read_gz(out / f'rollouts/{s}.report.jsonl.gz')[0] for s in TRAIN_SEEDS}
    cfg = load_config(out)
    sel = json.loads((out / 'selection.json').read_text())
    if select_states(rollouts, anchor=cfg['anchor'], n_bench=cfg['n_bench']) != sel:
        raise RuntimeError('selection.json does not reproduce')
    audit = [r for s in TRAIN_SEEDS for r in read_gz(out / f'labels/{s}.audit.jsonl.gz')]
    bench = [r for s in TRAIN_SEEDS for r in read_gz(out / f'labels/{s}.bench.jsonl.gz')]
    lmeta = {s: json.loads((out / f'labels/{s}.meta.json').read_text()) for s in TRAIN_SEEDS}
    # fidelity
    fid_rows, mism = [], 0
    by_state = {(r['seed'], r['i']): r for r in audit}
    for f in sel['fidelity']:
        fr = json.loads((out / f'fidelity/{f["seed"]}_{f["i"]}_{f["action"]}.json').read_text())
        child = by_state[(f['seed'], f['i'])]['outcomes'][str(f['action'])]
        keys = ('digest_end', 'digest_seq_sha256', 'alive', 'death_frame', 'frames')
        ok = all(fr[k] == child[k] for k in keys)
        mism += not ok
        fid_rows.append({'seed': f['seed'], 'i': f['i'], 'action': f['action'], 'match': ok,
                         'fork': {k: child[k] for k in keys}, 'fresh': {k: fr[k] for k in keys}})
    fidelity_pass = mism == 0 and len(fid_rows) >= 30
    # labels
    states = []
    for r in audit:
        outc = {int(k): v for k, v in r['outcomes'].items()}
        lab, safe = oracle_label(r['scores'], outc)
        plab, _ = pruned_label(r['scores'], outc)
        states.append({'seed': r['seed'], 'i': r['i'], 'stratum': r['stratum'], 'pre_hit': r['in_pre_hit_window'],
                       'teacher': r['teacher'], 'student': r['student'], 'oracle': lab, 'pruned': plab,
                       'safe': safe, 'danger': is_danger(r['scores']),
                       'survive_flags': [bool(outc[k]['alive']) for k in range(18)]})
    strata = {'all': states, 'pre_hit_stratum': [s for s in states if s['stratum'] == 'pre_hit'],
              'uniform_stratum': [s for s in states if s['stratum'] == 'uniform'],
              'pre_hit_window_any': [s for s in states if s['pre_hit']]}
    teacher_q = {k: quality(v, 'teacher') for k, v in strata.items()}
    student_q = {k: quality(v, 'student') for k, v in strata.items()}
    pre_rate = teacher_q['pre_hit_stratum']['oracle_fatal_rate']
    disagree = sum(s['pruned'] != s['oracle'] for s in states)
    stays = {'teacher_stay_rate': rate(sum(is_stay(s['teacher']) for s in states), len(states)),
             'oracle_stay_rate': rate(sum(is_stay(s['oracle']) for s in states), len(states)),
             'student_stay_rate': rate(sum(is_stay(s['student']) for s in states), len(states)),
             'teacher_oracle_agreement': rate(sum(s['teacher'] == s['oracle'] for s in states), len(states)),
             'student_oracle_agreement': rate(sum(s['student'] == s['oracle'] for s in states), len(states))}
    # benchmark (production-mode pruned oracle)
    alld = [r for s in TRAIN_SEEDS for r in rollouts[s]]
    danger_all = sum(is_danger(r['scores']) for r in alld)
    bf = sum(r['lookahead_frames'] for r in bench)
    bcpu = sum(r['child_cpu_s'] + r['parent_cpu_s'] for r in bench)
    bwall = sum(r['wall_s'] for r in bench)
    acpu = sum(r['child_cpu_s'] for r in audit)
    benchmark = {
        'benchmark_decisions': len(bench), 'benchmark_danger_fraction': rate(sum(r['danger'] for r in bench), len(bench)),
        'danger_fraction_all_rollout_decisions': rate(danger_all, len(alld)),
        'danger_fraction_vulnerable_rollout_decisions': rate(
            sum(is_danger(r['scores']) for r in alld if r['alive'] and not r['invulnerable']),
            sum(1 for r in alld if r['alive'] and not r['invulnerable'])),
        'pruned_lookahead_frames_per_label': rate(bf, len(bench)),
        'pruned_labels_per_cpu_second': rate(len(bench), bcpu),
        'pruned_labels_per_wall_second': rate(len(bench), bwall),
        'pruned_label_teacher_disagreement': rate(sum(r['label'] != r['teacher'] for r in bench), len(bench)),
        'full_lookahead_frames_per_label': 18 * HORIZON,
        'full_labels_per_cpu_second_children_only': rate(len(audit), acpu),
        'full_lookahead_frames_per_cpu_second': rate(sum(sum(v['frames'] for v in r['outcomes'].values()) for r in audit), acpu),
    }
    decisions = {'pass1_rollouts': len(alld), 'pass2_replay': sum(m['replayed_decisions'] for m in lmeta.values()),
                 'lookahead_frames_label_processes': sum(m['lookahead_frames'] for m in lmeta.values()),
                 'fidelity_processes': sum(f['i'] + json.loads((out / f'fidelity/{f["seed"]}_{f["i"]}_{f["action"]}.json').read_text())['frames']
                                           for f in sel['fidelity'])}
    decisions['total'] = sum(decisions.values())
    failed = None
    if (out / 'jobs_attempt1.json').exists():  # attempt 1's fidelity stage failed (infrastructure)
        j1 = json.loads((out / 'jobs_attempt1.json').read_text())
        f1 = sorted((out / 'fidelity_attempt1').glob('*.json'))
        same = all(json.loads(f.read_text()) == json.loads((out / 'fidelity' / f.name).read_text()) for f in f1)
        failed = {'status': j1.get('status'), 'error_head': (j1.get('error') or '')[:120],
                  'failed_jobs': [j['job'] for j in j1['jobs'] if j['rc'] != 0],
                  'fidelity_outputs_written': len(f1),
                  'fidelity_decisions_written': sum(json.loads(f.read_text())['prefix_decisions'] +
                                                    json.loads(f.read_text())['frames'] for f in f1),
                  'killed_in_flight_upper_bound_decisions': TASK['max_frames'] + HORIZON,
                  'attempt1_outputs_identical_to_attempt2': same,
                  'note': 'rollout and label jobs of attempt 1 completed (rc 0) and are the ones used; only the '
                          'fidelity stage was re-run (fidelity-stage) after an exit-time segfault.'}
        decisions['failed_attempt_fidelity_decisions'] = failed['fidelity_decisions_written']
        decisions['total_including_failed_attempt_upper_bound'] = (decisions['total'] + failed['fidelity_decisions_written']
                                                                   + failed['killed_in_flight_upper_bound_decisions'])
    result = {
        'task': cfg['task'], 'preregistration': cfg['preregistration'],
        **({'oracle_config': cfg} if (out / 'oracle_config.json').exists() else {}),
        'config': {'K_hold': K_HOLD, 'H': HORIZON, 'pre_hit_window': PRE_HIT_WINDOW, 'danger_max_score': DANGER_MAX_SCORE,
                   'prune_top': PRUNE_TOP, 'stay_action': STAY, 'train_seeds': TRAIN_SEEDS, 'task': TASK,
                   'student': STUDENT[0], 'student_sha256': STUDENT[1], 'select_seed': SELECT_SEED},
        'rollouts': {str(s): {'decisions': len(rollouts[s]), 'alive_frames': reports[s]['alive_frames'],
                              'deaths': reports[s]['deaths'], 'cleared': reports[s].get('cleared')} for s in TRAIN_SEEDS},
        'selection_pools': sel['pool_sizes'],
        'fidelity': {'checked': len(fid_rows), 'mismatches': mism, 'pass': fidelity_pass,
                     'parent_undisturbed_all_seeds': all(m['parent_digests_match_pass1'] for m in lmeta.values()),
                     'threads_at_start': {str(s): m['threads_at_start'] for s, m in lmeta.items()}, 'rows': fid_rows},
        'teacher_label_quality': teacher_q, 'student_label_quality': student_q, 'stay_and_agreement': stays,
        'empty_safe_set_states': sum(not s['safe'] for s in states),
        'mean_safe_set_size': rate(sum(len(s['safe']) for s in states), len(states)),
        'hindsight_teacher_labels': hindsight_teacher(cfg['anchor']),
        **({'hindsight_teacher_labels_counter_anchor': hindsight_teacher('counter'),
            'comparison_with_m13': compare_with(out, cfg, rollouts, states)} if cfg.get('compare_to') else {}),
        'pruned_vs_full': {'audit_states': len(states), 'disagreements': disagree,
                           'disagreement_rate': rate(disagree, len(states)),
                           'danger_states_in_audit': sum(s['danger'] for s in states),
                           'm14_oracle': m14_oracle_choice(rate(disagree, len(states)))},
        'benchmark': benchmark, 'decisions': decisions, 'failed_attempt': failed,
        'decision_rule': {'teacher_prehit_oracle_fatal_rate': pre_rate, 'outcome': decision_rule(pre_rate),
                          'thresholds': {'material_ge': MATERIAL, 'fine_lt': FINE}},
        'acceptance': {'fidelity_pass': fidelity_pass, 'dataset_card': True, 'sha256sums': True},
        'sealed_final_seeds_used': 0, 'dev_eval_seeds_used': 0,
    }
    if 'comparison_with_m13' in result:
        result['h16'] = {'verdict': h16_verdict(result['comparison_with_m13'], pre_rate),
                         'teacher_prehit_rate': pre_rate,
                         'm13_teacher_prehit_rate': result['comparison_with_m13']['m13_decision_rule'][
                             'teacher_prehit_oracle_fatal_rate'],
                         'mean_safe_set_size_change_on_overlap':
                             result['comparison_with_m13']['mean_safe_set_size_change_on_overlap'],
                         'flips_safe_to_fatal': result['comparison_with_m13']['flips_safe_to_fatal']}
    card = dataset_card(states, rollouts, result)
    if write:
        (out / 'result.json').write_text(json.dumps(result, indent=1, sort_keys=True))
        (out / 'oracle_labels.jsonl.gz').unlink(missing_ok=True)  # derived file; finalize is a pure rewrite
        write_gz(out / 'oracle_labels.jsonl.gz', states)
        (out / 'DATASET_CARD.json').write_text(json.dumps(card, indent=1, sort_keys=True))
        write_manifest(out)
    return result, states, card


def dataset_card(states, rollouts, result):
    hist = [0] * 18
    for s in states:
        hist[s['oracle']] += 1
    near = 0
    for s in states:
        sc = sorted((v for v in next(r['scores'] for r in rollouts[s['seed']] if r['i'] == s['i'])), reverse=True)
        near += (sc[0] - sc[1]) < 1
    return {
        'name': f"{result['task'].lower()}_oracle_audit_labels", 'file': 'oracle_labels.jsonl.gz', 'task': result['task'],
        'source_policy': 'E8 child-48600 (state distribution); labels: simulator lookahead oracle '
                         f'(K={K_HOLD} hold + teacher to H={HORIZON}); teacher = risk_aware_teacher E2',
        'source_checkpoint_sha256': STUDENT[1],
        'game_seeds': {'train': TRAIN_SEEDS, 'dev_eval_used': [], 'sealed_used': []},
        'episodes': len(rollouts), 'states': len(states),
        'strata': {'pre_hit': sum(s['stratum'] == 'pre_hit' for s in states),
                   'uniform': sum(s['stratum'] == 'uniform' for s in states)},
        'oracle_action_histogram': hist, 'oracle_stay_share': result['stay_and_agreement']['oracle_stay_rate'],
        'teacher_near_tie_share_top2_margin_lt_1': near / len(states),
        'share_within_120_frames_before_death_of_labelling_policy': rate(sum(s['pre_hit'] for s in states), len(states)),
        'oracle_fatal_label_rate_teacher': result['teacher_label_quality']['all']['oracle_fatal_rate'],
        'oracle_fatal_label_rate_oracle': 0.0,
        'oracle_fatal_sample_size': result['teacher_label_quality']['all']['nonempty_safe_set'],
        'known_defects': [
            'Stratified sample (100 pre-hit + 100 uniform): rates are not population rates.',
            'Oracle continuation follows the E2 teacher after the 8-frame hold, so "safe" means safe under the '
            'teacher continuation, not under an optimal continuation; it under-counts safe actions.',
            'Horizon 60 frames: deaths later than 60 frames are not seen.',
            'Minimum bullet distance is a centre distance over the 64 observed projectiles, not a hitbox clearance.',
        ],
    }


def write_manifest(out):
    out = pathlib.Path(out)
    files = sorted(p for p in out.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
    (out / 'SHA256SUMS').write_text(''.join(f'{sha256(p)}  {p.relative_to(out)}\n' for p in files))


def cmd_recompute(a):
    out = pathlib.Path(a.out_dir)
    result, states, card = finalize(out, write=False)
    ok = (json.loads(json.dumps(result)) == json.loads((out / 'result.json').read_text())
          and json.loads(json.dumps(states)) == read_gz(out / 'oracle_labels.jsonl.gz')
          and json.loads(json.dumps(card)) == json.loads((out / 'DATASET_CARD.json').read_text()))
    bad = [l for l in (out / 'SHA256SUMS').read_text().splitlines()
           if sha256(out / l.split('  ', 1)[1]) != l.split('  ', 1)[0]]
    print(json.dumps({'recompute_identical': ok, 'manifest_mismatches': bad}))
    if not ok or bad:
        sys.exit(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)

    def lib(p):
        p.add_argument('--library', required=True)
        p.add_argument('--resource-path')
    p = sp.add_parser('run'); lib(p); p.add_argument('--out-dir', required=True)
    p.add_argument('--nothreads-shim', required=True, help='built research/rsi/oracle_nothreads.c (.so)')
    p.add_argument('--task', choices=sorted(CONFIGS), required=True)
    p = sp.add_parser('rollout'); lib(p); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--out', required=True); p.add_argument('--report-out', required=True)
    p = sp.add_parser('label'); lib(p); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--rollout', required=True); p.add_argument('--selection', required=True)
    p.add_argument('--max-conc', type=int, default=os.cpu_count() or 1)
    p.add_argument('--out', required=True); p.add_argument('--bench-out', required=True); p.add_argument('--meta-out', required=True)
    p.add_argument('--hit-rule', choices=HIT_RULES, required=True)
    p = sp.add_parser('fidelity'); lib(p); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--index', type=int, required=True); p.add_argument('--action', type=int, required=True)
    p.add_argument('--rollout', required=True); p.add_argument('--out', required=True)
    p.add_argument('--hit-rule', choices=HIT_RULES, required=True)
    p = sp.add_parser('fidelity-stage'); lib(p); p.add_argument('--out-dir', required=True)
    p.add_argument('--nothreads-shim', required=True)
    p = sp.add_parser('finalize'); p.add_argument('--out-dir', required=True)
    p = sp.add_parser('recompute'); p.add_argument('--out-dir', required=True)
    a = ap.parse_args(argv)
    {'run': cmd_run, 'rollout': cmd_rollout, 'label': cmd_label, 'fidelity': cmd_fidelity,
     'fidelity-stage': cmd_fidelity_stage,
     'finalize': lambda x: finalize(x.out_dir), 'recompute': cmd_recompute}[a.cmd](a)


if __name__ == '__main__':
    main()
