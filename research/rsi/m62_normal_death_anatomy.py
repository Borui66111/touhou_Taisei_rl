#!/usr/bin/env python3
"""M62 (brief 2026-12-03 / 2026-12-03-b rank 2): Normal-difficulty teacher death anatomy — dodging errors or
"nowhere to hide"? Measurement only (no training, no tuning; M56's committed dev-seed episodes 42152-42167 are only
REPLAYED; no sealed seeds).

Method = M57 / M59 applied to the v3-m3 teacher on Stage 1 Normal; the pure state plan, replay checker and best-of
rule are imported from m57 unchanged, and the M25 fork path (m25.fork_jobs / m25.continuation_policy) is used
unchanged. Changes vs M57 / M59 (stated as the brief asks):
  * states: every hit (pre alive -> post not alive at one decision; the alive-flag rule) in M56's committed v3-m3
    Stage 1 Normal evaluation episodes `m56_normal_gate_20261201/eval/v3m3/eval_<seed>.trace.jsonl.gz` (16 dev seeds
    42152-42167, 20k cap; 46 hits); offsets k = 1 / 15 / 60 with M57's skip rules (before frame 0; before the
    previous hit's respawn end);
  * environment: M56's teacher evaluation environment (EnvConfig stage 1, difficulty 2 = Normal, practice off,
    max_frames 20,000, default reward fields; no TSKILL3); the simulator's own State.difficulty must read 2 at reset
    (fail closed); every replayed row is checked against the committed trace (pre and post: logical frame, player
    x/y, alive, deaths; fail closed);
  * continuation set = {v3-m3 teacher} only (first argmax of risk_aware_scores_geom(obs, m36.raw_enemy_bullets,
    margin 3), unmasked — M37 / M56's planner); hold K = 8 then the continuation up to H = 120 frames (hit rule
    'alive_drop'). An action is SAFE if the continuation survives H. With one continuation policy the safe sets are a
    LOWER bound and p_trap an UPPER bound on true traps (as M57's / M59's teacher tables).
  * avoidable error at k: the executed (committed) action at s is fatal while the safe set is non-empty.
  * segments: m51.segment_labels on M56's committed observer rows (m56obs [boss.active, phase_index, attack_id, ...],
    pre-step, one per decision): opening / midboss_a<p> / post_midboss / boss_a<p>; rollup without the phase.
  * Bomb-rescue (report-only, brief: only if <= 1 h of new code): in every state planned at k = 1 or k = 15 whose
    safe set is empty, fork once more and step (v3-m3 move, skill 1 = Bomb) on the first frame, then follow v3-m3 with
    skill NONE to H = 120 (same hit rule). Rescued = survives H. bomb_use_confirmed (bombs_used increased on that
    step) and the bombs held before are recorded.

Verdict (preregistered, k = 15, pooled over the teacher hits with k = 15 not skipped; p_trap = share with an empty
safe set, Wilson 95% reported): DODGE-LIMITED iff p_trap <= 0.10 (H62 FALSIFIED); SKILL-NEEDED iff p_trap >= 0.30
(H62 SUPPORTED); else MIXED. Any failed or missing episode job -> INDETERMINATE.

Pipeline checks before preregistration: (1) replay of v3-m3 / 42152 reproduces the committed trace on every row up
to and including its first hit, and the v3-m3 planner as reconstructed here reproduces the committed pre-guard and
executed action on every one of those decisions; (2) fork-vs-fresh fidelity on >= 20 (state, action) pairs of that
episode (all 20 must be equal).

Modes: replaycheck / episode / fresh (native children) / checks / run (orchestration) / finalize / recompute.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import random
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
import m51_stage1_clears as m51  # noqa: E402  (pure at import)
import m57_death_anatomy as m57  # noqa: E402  (pure at import)

TASK_ID = 'M62'
OFFSETS = m57.OFFSETS
VERDICT_K = m57.VERDICT_K
K_HOLD, H = m57.K_HOLD, m57.H
BOMB_KS = (1, 15)
MARGIN = 3.0
NORMAL = 2
P_SUPPORT, P_FALSIFY = 0.10, 0.30
HARD_STOP = 1_500_000
JOB_TIMEOUT_S = 2 * 3600
M56_DIR = HERE / 'evidence' / 'm56_normal_gate_20261201'
TEACHER = 'v3m3'
SEEDS = list(range(42152, 42168))
SEALED = set(range(43000, 43100))
CAP = 20_000
CHECK_SEED = 42152
N_FIDELITY, FIDELITY_SEED = 20, 6262
N_BOMB_FIDELITY = 3
FIDELITY_KEYS = m57.FIDELITY_KEYS

read_gz, write_gz, sha256 = m57.read_gz, m57.write_gz, m57.sha256
hits, state_plan, wilson, best_of_safe, share = m57.hits, m57.state_plan, m57.wilson, m57.best_of_safe, m57.share


# ------------------------------------------------------------------ pure: files, states, labels, verdicts
def check_seed(seed):
    if seed in SEALED or seed not in SEEDS:
        raise SystemExit('development evaluation seeds 42152-42167 only (replay)')
    return seed


def trace_path(seed):
    return M56_DIR / 'eval' / TEACHER / f'eval_{seed}.trace.jsonl.gz'


def obs_path(seed):
    return M56_DIR / 'eval' / TEACHER / f'eval_{seed}.m56obs.jsonl.gz'


def verdict(p_trap):
    if p_trap is None:
        return 'INDETERMINATE'
    if p_trap <= P_SUPPORT:
        return 'DODGE-LIMITED (H62 FALSIFIED)'
    if p_trap >= P_FALSIFY:
        return 'SKILL-NEEDED (H62 SUPPORTED)'
    return 'MIXED'


def segments(m56obs):
    """m51.segment_labels on M56's observer rows ([active, phase_index, attack_id, n_enemy, difficulty])."""
    return m51.segment_labels([r[:3] for r in m56obs])


def bomb_states(rows):
    """States planned at k in BOMB_KS (the Bomb-rescue candidates if their safe set is empty)."""
    return sorted({p['s'] for p in state_plan(rows) if p['s'] is not None and p['k'] in BOMB_KS})


def aggregate(per_hit, complete=True):
    """per_hit rows: 'safe_n' {k: int|None}, 'avoidable' {k: bool|None}, 'segment', 'hit_n', 'seed',
    'bomb' {k: {'rescued', 'confirmed', 'bombs_before'}|None} (only for trapped states at k in BOMB_KS)."""
    def at(k):
        return [r for r in per_hit if r['safe_n'][str(k)] is not None]

    def trap15(r):
        return r['safe_n'][str(VERDICT_K)] == 0
    res = {'hits': len(per_hit), 'offsets': {}}
    for k in OFFSETS:
        rows = at(k)
        res['offsets'][str(k)] = {
            'evaluable': len(rows), 'skipped': len(per_hit) - len(rows),
            'trap': share(rows, lambda r: r['safe_n'][str(k)] == 0),
            'avoidable_error': share(rows, lambda r: bool(r['avoidable'][str(k)])),
            'safe_n_hist': {str(v): sum(1 for r in rows if r['safe_n'][str(k)] == v)
                            for v in sorted({r['safe_n'][str(k)] for r in rows})}}
    v = at(VERDICT_K)
    p = res['offsets'][str(VERDICT_K)]['trap']['p']
    res['p_trap'] = p
    res['p_trap_wilson95'] = res['offsets'][str(VERDICT_K)]['trap']['wilson95']
    res['complete'] = bool(complete)
    res['verdict'] = verdict(p) if complete else 'INDETERMINATE'
    segs = sorted({m51.rollup(r['segment']) for r in per_hit})
    res['by_segment'] = {sg: share([r for r in v if m51.rollup(r['segment']) == sg], trap15) for sg in segs}
    res['by_segment_hits'] = {sg: sum(1 for r in per_hit if m51.rollup(r['segment']) == sg) for sg in segs}
    res['by_segment_phase_hits'] = dict(sorted(collections.Counter(r['segment'] for r in per_hit).items()))
    res['by_segment_avoidable'] = {str(k): {sg: share([r for r in at(k) if m51.rollup(r['segment']) == sg],
                                                      lambda r, k=k: bool(r['avoidable'][str(k)])) for sg in segs}
                                   for k in OFFSETS}
    res['by_hit_number'] = {str(n): share([r for r in v if r['hit_n'] == n], trap15)
                            for n in sorted({r['hit_n'] for r in per_hit})}
    both = [r for r in per_hit if r['safe_n']['1'] is not None and r['safe_n']['15'] is not None]
    res['late_recoverability'] = share([r for r in both if r['safe_n']['1'] == 0], lambda r: r['safe_n']['15'] > 0)
    res['late_recoverability_of_all'] = share(both, lambda r: r['safe_n']['1'] == 0 and r['safe_n']['15'] > 0)
    res['avoidable_by_k'] = {str(k): res['offsets'][str(k)]['avoidable_error']['p'] for k in OFFSETS}
    res['distinct_hit_decisions'] = len({r['hit'] for r in per_hit})
    bomb = {}
    for k in BOMB_KS:
        tr = [r for r in at(k) if r['safe_n'][str(k)] == 0]
        att = [r for r in tr if (r.get('bomb') or {}).get(str(k)) is not None]
        bomb[str(k)] = {'trapped': len(tr), 'attempted': len(att),
                        'confirmed': sum(1 for r in att if r['bomb'][str(k)]['confirmed']),
                        'rescued': share(att, lambda r, k=k: bool(r['bomb'][str(k)]['rescued'])),
                        'rescued_given_confirmed': share([r for r in att if r['bomb'][str(k)]['confirmed']],
                                                         lambda r, k=k: bool(r['bomb'][str(k)]['rescued']))}
    res['bomb_rescue_report_only'] = bomb
    return res


def planned_episodes():
    eps = []
    for s in SEEDS:
        rows = read_gz(trace_path(s))
        hs = hits(rows)
        plan = [p for p in state_plan(rows) if p['s'] is not None]
        if hs:
            eps.append({'seed': s, 'states': len({p['s'] for p in plan}), 'bomb_states': len(bomb_states(rows)),
                        'replay_to': max([p['s'] for p in plan] + hs)})
    return eps


def worst_case(eps):
    """Replay decisions + 18 x (K + H) per state + H per Bomb-candidate state (if trapped)."""
    return sum(e['replay_to'] + 1 + e['states'] * 18 * (K_HOLD + H) + e['bomb_states'] * H for e in eps)


def select_pairs(fork_rows, n, seed):
    rng = random.Random(seed)
    pairs = sorted((r['s'], int(x)) for r in fork_rows for x in r['teacher'])
    return sorted(rng.sample(pairs, n))


# ------------------------------------------------------------------ native: env, policy, Bomb fork
def _env_and_policy(a):
    import torch
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    check_seed(a.seed)
    import m36_teacher_geom as m36
    from risk_aware_teacher import risk_aware_scores_geom
    from native_rl.env import EnvConfig
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=1, difficulty=NORMAL,
                    practice=False, max_frames=CAP)                                    # = M56 cmd_episode (teacher)
    if int(cfg.difficulty) != NORMAL or int(cfg.stage_id) != 1:
        sys.exit('Stage 1 Normal only')
    env = torch_ppo.TaiseiEnv(cfg)
    holder = {'env': env}

    def teacher(obs):
        sc = risk_aware_scores_geom(obs, m36.raw_enemy_bullets(holder['env'], obs), MARGIN)
        return m36.label_of([float(x) for x in sc])
    return env, teacher


def _assert_normal(env):
    d = int(env.prev[0].difficulty)
    if d != NORMAL:
        raise RuntimeError(f'simulator reports difficulty {d}, expected {NORMAL}')


def bomb_continuation(env, obs, deaths0, policy, horizon=H):
    """Frame 1: (policy move, skill 1 = Bomb); frames 2..H: policy move, skill NONE. Same hit rule and summary as
    m25.continuation_policy."""
    import m19_oracle_horizon as m19
    import oracle_lookahead as ol
    from native_rl.taisei_ffi import STATUS_RUNNING, STATUS_LOST
    env.cfg.max_frames = env.elapsed + horizon + 1  # this copy only: do not stop at the time limit
    digests, death_frame, mind, frames, tel = [], None, ol.min_bullet_distance(obs), 0, {}
    for t in range(1, horizon + 1):
        move = policy(obs)
        obs, _, term, trunc, info = env.step((int(move), 1 if t == 1 else 0))
        if t == 1:
            tel = {'confirmed': bool(info['bomb_use_confirmed']), 'bombs_before': int(info['bombs_before']),
                   'bombs_after': int(info['bombs_after'])}
        frames += 1
        digests.append(int(obs['gameplay_digest']))
        d = ol.min_bullet_distance(obs)
        if d is not None and (mind is None or d < mind):
            mind = d
        if death_frame is None and ol.is_hit(obs, info, deaths0, 'alive_drop', STATUS_LOST):
            death_frame = t
        if term or info['status'] != STATUS_RUNNING:
            break
    out = m19.summarize(digests, death_frame, frames, mind, horizon)
    out.update(tel)
    return out


def fork_bomb(env, obs, policy):
    """One forked child running bomb_continuation (pattern of m25.fork_jobs)."""
    import oracle_lookahead as ol
    deaths0 = int(obs['deaths'])
    ol.assert_single_thread()
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:  # child
        code = 0
        try:
            os.close(r)
            os.write(w, json.dumps(bomb_continuation(env, obs, deaths0, policy)).encode())
        except BaseException as exc:  # noqa: BLE001
            try:
                sys.stderr.write(f'bomb child error: {exc!r}\n')
            finally:
                code = 3
        finally:
            os._exit(code)
    os.close(w)
    _, status = os.waitpid(pid, 0)
    with os.fdopen(r, 'rb') as f:
        data = f.read()
    if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0 or not data:
        raise RuntimeError(f'bomb child failed (status {status})')
    return json.loads(data)


# ------------------------------------------------------------------ native children
def cmd_replaycheck(a):
    rows = read_gz(trace_path(a.seed))
    h = hits(rows)
    upto = h[0] + 1 if h else len(rows) - 1
    env, teacher = _env_and_policy(a)
    mism_pre, mism_exec = [], []

    def on_state(i, obs):
        if i == 0:
            _assert_normal(env)
        if i < upto:
            act = teacher(obs)
            if act != int(rows[i]['movement_before_guard']):
                mism_pre.append([i, act, int(rows[i]['movement_before_guard'])])
            if act != int(rows[i]['movement_action']):
                mism_exec.append([i, act, int(rows[i]['movement_action'])])
    with env:
        m57.replay(env, a.seed, rows, upto, on_state)
    print(json.dumps({'seed': a.seed, 'rows_checked': upto + 1, 'first_hit': h[0] if h else None,
                      'keys': m57.ROW_KEYS, 'difficulty_at_reset': NORMAL, 'teacher_actions_checked': upto,
                      'n_pre_guard_mismatches': len(mism_pre), 'n_executed_mismatches': len(mism_exec),
                      'mismatches': (mism_pre + mism_exec)[:20], 'pass': not mism_pre and not mism_exec}))
    sys.stdout.flush()
    os._exit(0)


def cmd_episode(a):
    import m25_best_of_continuation as m25
    rows = read_gz(trace_path(a.seed))
    plan = state_plan(rows)
    states = sorted({p['s'] for p in plan if p['s'] is not None})
    bset = set(bomb_states(rows))
    out_rows, cost = [], {'replay': 0, 'oracle_frames': 0, 'bomb_frames': 0}
    env, teacher = _env_and_policy(a)
    pols = {'teacher': teacher}
    t0 = time.time()

    def on_state(i, obs):
        if i == 0:
            _assert_normal(env)
        if i not in states:
            return
        res_t, _, _ = m25.fork_jobs(env, obs, [(f't{x}', 'teacher', x) for x in range(18)], 1, pols)
        teach = {str(x): res_t[f't{x}'] for x in range(18)}
        safe, wit = best_of_safe(teach, {})
        cost['oracle_frames'] += sum(o['frames'] for o in teach.values())
        bomb = None
        if not safe and i in bset and not a.no_bomb:
            bomb = fork_bomb(env, obs, teacher)
            cost['bomb_frames'] += bomb['frames']
        slim = lambda o: {k: o[k] for k in ('alive', 'death_frame', 'frames', 'digest_end', 'digest_seq_sha256')}  # noqa: E731
        out_rows.append({'seed': a.seed, 's': i, 'logical_frame': int(obs['logical_frame']),
                         'executed': int(rows[i]['movement_action']), 'safe': safe,
                         'teacher': {k: slim(v) for k, v in teach.items()}, 'bomb': bomb})
    upto = max(states)
    with env:
        m57.replay(env, a.seed, rows, upto, on_state)
    cost['replay'] = upto + 1
    write_gz(a.out, out_rows)
    print(json.dumps({'seed': a.seed, 'states': len(out_rows), 'cost': cost, 'wall_s': round(time.time() - t0, 1)}))
    sys.stdout.flush()
    os._exit(0)


def cmd_fresh(a):
    """Fidelity: a normal (multi-threaded, no shim, no fork) process replays to state s and runs the continuation
    in-process; must equal the fork child's outcome."""
    import m25_best_of_continuation as m25
    rows = read_gz(trace_path(a.seed))
    env, teacher = _env_and_policy(a)
    with env:
        obs = m57.replay(env, a.seed, rows, a.s)
        _assert_normal(env)
        if a.bomb:
            out = bomb_continuation(env, obs, int(obs['deaths']), teacher)
        else:
            out = m25.continuation_policy(env, obs, int(a.action), int(obs['deaths']), teacher)
    print(json.dumps({k: out[k] for k in FIDELITY_KEYS}))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library, '--resource-path', a.resource_path]


def _run(cmd, env, timeout=JOB_TIMEOUT_S):
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f'{cmd[2:6]} rc={p.returncode}: {p.stderr[-1500:]}')
    return json.loads(p.stdout.strip().splitlines()[-1])


def shim_env(a):
    pre = os.environ.get('LD_PRELOAD', '')
    return {**os.environ, 'TAISEI_LOG_ASYNC': '0', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
            'LD_PRELOAD': a.nothreads_shim + (':' + pre if pre else '')}


def plain_env():
    return {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}


def cmd_checks(a):
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    s = CHECK_SEED
    res = {'replaycheck': _run([sys.executable, __file__, 'replaycheck', *_lib(a), '--seed', str(s)], shim_env(a))}
    fork_out = out / f'{TEACHER}_{s}.fork.jsonl.gz'
    res['fork_episode'] = _run([sys.executable, __file__, 'episode', *_lib(a), '--seed', str(s),
                                '--out', str(fork_out)], shim_env(a))
    fork_rows = read_gz(fork_out)
    by = {r['s']: r for r in fork_rows}
    fid = []
    for (st, act) in select_pairs(fork_rows, N_FIDELITY, FIDELITY_SEED):
        fresh = _run([sys.executable, __file__, 'fresh', *_lib(a), '--seed', str(s), '--s', str(st),
                      '--action', str(act)], plain_env())
        forked = by[st]['teacher'][str(act)]
        fid.append({'s': st, 'action': act, 'fresh': fresh, 'equal': all(fresh[k] == forked[k] for k in FIDELITY_KEYS)})
    bfid = []
    for r in [r for r in fork_rows if r['bomb'] is not None][:N_BOMB_FIDELITY]:   # report-only
        fresh = _run([sys.executable, __file__, 'fresh', *_lib(a), '--seed', str(s), '--s', str(r['s']),
                      '--action', '0', '--bomb'], plain_env())
        bfid.append({'s': r['s'], 'fresh': fresh, 'equal': all(fresh[k] == r['bomb'][k] for k in FIDELITY_KEYS)})
    res['fidelity'] = {'pairs': len(fid), 'equal': sum(f['equal'] for f in fid), 'rows': fid}
    res['bomb_fidelity_report_only'] = {'pairs': len(bfid), 'equal': sum(f['equal'] for f in bfid), 'rows': bfid}
    res['pass'] = bool(res['replaycheck']['pass'] and len(fid) >= N_FIDELITY and res['fidelity']['equal'] == len(fid))
    (out / 'checks.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k not in ('fidelity', 'bomb_fidelity_report_only')} |
                     {'fidelity': {k: v for k, v in res['fidelity'].items() if k != 'rows'},
                      'bomb_fidelity': {k: v for k, v in res['bomb_fidelity_report_only'].items() if k != 'rows'}}))


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    (out / 'states').mkdir(parents=True, exist_ok=True)
    eps = planned_episodes()
    wc = worst_case(eps)
    if wc + a.spent > HARD_STOP:
        sys.exit(f'worst case {wc} + spent {a.spent} exceeds the hard stop {HARD_STOP}')
    jobs_path = out / 'jobs.json'
    jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else {}
    pending = [e for e in sorted(eps, key=lambda e: -e['replay_to'])
               if not (out / 'states' / f"{TEACHER}_{e['seed']}.jsonl.gz").exists()]
    running = []
    env = shim_env(a)
    while pending or running:
        while pending and len(running) < a.nproc:
            e = pending.pop(0)
            key = f"{TEACHER}_{e['seed']}"
            cmd = [sys.executable, __file__, 'episode', *_lib(a), '--seed', str(e['seed']),
                   '--out', str(out / 'states' / f'{key}.jsonl.gz')]
            errf = open(out / 'states' / f'{key}.stderr.txt', 'w')
            p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=errf, text=True)
            running.append((e, p, time.time(), errf))
        time.sleep(1.0)
        for item in list(running):
            e, p, t0, errf = item
            if p.poll() is None:
                if time.time() - t0 > JOB_TIMEOUT_S:
                    p.kill()
                continue
            running.remove(item)
            errf.close()
            outp = p.stdout.read()
            key = f"{TEACHER}_{e['seed']}"
            jobs[key] = {'rc': p.returncode, 'wall_s': round(time.time() - t0, 1),
                         'summary': json.loads(outp.strip().splitlines()[-1]) if p.returncode == 0 and outp.strip() else None}
            jobs_path.write_text(json.dumps(jobs, indent=1, sort_keys=True) + '\n')
            if p.returncode != 0:
                print(f'FAILED {key}', file=sys.stderr)
    print(json.dumps({'episodes': len(eps), 'worst_case': wc, 'failed': [k for k, v in jobs.items() if v['rc'] != 0]}))


# ------------------------------------------------------------------ finalize (pure)
def per_hit_rows(state_dir, seed):
    rows = read_gz(trace_path(seed))
    hs = hits(rows)
    if not hs:
        return []
    plan = state_plan(rows)
    got = {r['s']: r for r in read_gz(pathlib.Path(state_dir) / f'{TEACHER}_{seed}.jsonl.gz')}
    seg = segments(read_gz(obs_path(seed)))
    out = []
    for n, h in enumerate(hs):
        r = {'seed': seed, 'hit': h, 'hit_n': n, 'logical_frame': int(rows[h]['pre']['logical_frame']),
             'segment': seg[h], 'safe_n': {}, 'avoidable': {}, 'safe': {}, 'executed': {}, 'bomb': {}}
        for p in (p for p in plan if p['hit'] == h):
            k = str(p['k'])
            if p['s'] is None:
                r['safe_n'][k] = r['avoidable'][k] = r['safe'][k] = r['executed'][k] = None
                r.setdefault('skips', {})[k] = p['skip']
                continue
            st = got[p['s']]
            r['safe'][k] = st['safe']
            r['safe_n'][k] = len(st['safe'])
            r['executed'][k] = st['executed']
            r['avoidable'][k] = bool(st['safe']) and st['executed'] not in st['safe']
            if p['k'] in BOMB_KS:
                b = st.get('bomb')
                r['bomb'][k] = None if b is None else {'rescued': bool(b['alive']), 'confirmed': bool(b['confirmed']),
                                                       'bombs_before': b['bombs_before'],
                                                       'death_frame': b['death_frame']}
        out.append(r)
    return out


def dataset_card(per, state_rows, cost, n_eps):
    ex = collections.Counter(str(r['executed']) for r in state_rows)
    return {
        'dataset': 'M62 oracle safe-set labels at k = 1/15/60 decisions before each v3-m3 Stage 1 Normal hit '
                   '(M56 committed teacher episodes), + report-only Bomb-rescue outcomes in trapped k = 1/15 states',
        'purpose': 'measurement only (death anatomy); not a training dataset',
        'source_policies': {TEACHER: {'planner': 'v3-m3: first argmax of risk_aware_scores_geom(obs, '
                                                 'm36.raw_enemy_bullets, margin 3), unmasked (M37 / M56)'}},
        'source_episodes': 'research/rsi/evidence/m56_normal_gate_20261201/eval/v3m3/eval_<seed>.trace.jsonl.gz',
        'environment': 'Stage 1, difficulty 2 (Normal), Reimu A, practice off, 20k cap, skill NONE (replay)',
        'game_seeds': {'dev_replayed_only': SEEDS, 'sealed': 'none', 'training': []},
        'episodes': n_eps, 'hits': len(per), 'states': len(state_rows),
        'empty_safe_sets': sum(1 for r in state_rows if not r['safe']),
        'executed_action_histogram': dict(sorted(ex.items(), key=lambda kv: int(kv[0]))),
        'executed_stay_share': round(ex.get('0', 0) / len(state_rows), 4) if state_rows else None,
        'oracle_fatal_executed_action_rate': round(sum(1 for r in state_rows if r['executed'] not in r['safe'])
                                                   / len(state_rows), 4) if state_rows else None,
        'oracle': 'M25 best-of path, hold 8 + H 120, alive_drop; continuation set {v3-m3} only',
        'pre_death_share': 1.0,
        'pre_death_note': 'by construction every state is 1, 15 or 60 decisions before a hit',
        'near_tie_share': 'n/a (labels are simulator outcomes, not teacher scores)',
        'decisions': cost,
        'known_defects': [
            'Safe sets are witnessed by one continuation policy (v3-m3) only: a lower bound on true safe sets; '
            'p_trap is an upper bound.',
            'Actions are held constant for 8 frames before the continuation (M16/M25 action model).',
            'Skill NONE in the safe-set oracle (Bomb only in the report-only rescue fork).',
            'Bomb-rescue: one Bomb press on the first frame, v3-m3 movement throughout; no other Bomb timing.']}


def finalize(out_dir, write=True):
    d = pathlib.Path(out_dir)
    jobs = json.loads((d / 'jobs.json').read_text()) if (d / 'jobs.json').exists() else {}
    per, missing, state_rows, n_eps = [], [], [], 0
    for s in SEEDS:
        if not hits(read_gz(trace_path(s))):
            continue
        n_eps += 1
        key = f'{TEACHER}_{s}'
        if jobs.get(key, {}).get('rc') != 0 or not (d / 'states' / f'{key}.jsonl.gz').exists():
            missing.append(key)
            continue
        per.extend(per_hit_rows(d / 'states', s))
        state_rows.extend(read_gz(d / 'states' / f'{key}.jsonl.gz'))
    agg = aggregate(per, complete=not missing)
    cost = {'replay': 0, 'oracle_frames': 0, 'bomb_frames': 0}
    for r in state_rows:
        cost['oracle_frames'] += sum(o['frames'] for o in r['teacher'].values())
        cost['bomb_frames'] += r['bomb']['frames'] if r['bomb'] else 0
    for k, v in sorted(jobs.items()):
        if v.get('rc') == 0 and v.get('summary'):
            cost['replay'] += v['summary']['cost']['replay']
    cost['total'] = cost['replay'] + cost['oracle_frames'] + cost['bomb_frames']
    res = {'task': TASK_ID, 'aggregate': agg, 'missing_or_failed_jobs': missing, 'decisions_run': cost,
           'continuation_set': ['v3-m3 teacher (unmasked first argmax, margin 3)'],
           'difficulty': NORMAL, 'offsets': list(OFFSETS), 'k_hold': K_HOLD, 'horizon': H, 'bomb_ks': list(BOMB_KS)}
    card = dataset_card(per, state_rows, cost, n_eps)
    if write:
        write_gz(d / 'per_hit.jsonl.gz', per)
        (d / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
        (d / 'DATASET_CARD.json').write_text(json.dumps(card, indent=2, sort_keys=True) + '\n')
    return res, card


def cmd_finalize(a):
    r, _ = finalize(a.out_dir)
    ag = r['aggregate']
    print(json.dumps({'verdict': ag['verdict'], 'p_trap': ag['p_trap'], 'wilson95': ag['p_trap_wilson95'],
                      'hits': ag['hits'], 'missing': r['missing_or_failed_jobs'], 'decisions': r['decisions_run']}))


def cmd_recompute(a):
    d = pathlib.Path(a.out_dir)
    r, card = finalize(d, write=False)
    ok_r = r == json.loads((d / 'result.json').read_text())
    ok_c = card == json.loads((d / 'DATASET_CARD.json').read_text())
    print(json.dumps({'result_reproduced': ok_r, 'card_reproduced': ok_c, 'verdict': r['aggregate']['verdict']}))
    if not (ok_r and ok_c):
        sys.exit(1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    for name in ('replaycheck', 'episode', 'fresh', 'checks', 'run'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        if name in ('replaycheck', 'episode', 'fresh'):
            s.add_argument('--seed', type=int, required=True)
        if name == 'episode':
            s.add_argument('--out', required=True)
            s.add_argument('--no-bomb', action='store_true')
        if name == 'fresh':
            s.add_argument('--s', type=int, required=True)
            s.add_argument('--action', type=int, required=True)
            s.add_argument('--bomb', action='store_true')
        if name in ('checks', 'run'):
            s.add_argument('--out-dir', required=True)
            s.add_argument('--nothreads-shim', required=True)
        if name == 'run':
            s.add_argument('--nproc', type=int, default=os.cpu_count() or 1)
            s.add_argument('--spent', type=int, default=0)
    for name in ('finalize', 'recompute'):
        s = sub.add_parser(name)
        s.add_argument('out_dir')
    a = p.parse_args(argv)
    {'replaycheck': cmd_replaycheck, 'episode': cmd_episode, 'fresh': cmd_fresh, 'checks': cmd_checks,
     'run': cmd_run, 'finalize': cmd_finalize, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    main()
