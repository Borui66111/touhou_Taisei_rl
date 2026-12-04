#!/usr/bin/env python3
"""M65: teacher v4 = base planner + oracle hit-backtracking (capability gate).

claude/taisei-rsi-worker-brief-20261203-d.md task M65 (rank 2; supervisor Cycle 30 dispatch). Privileged teacher, no
learning; not a verified improvement by itself (it is the label / demo source for the next student task).

Hypothesis H65 (brief): a privileged teacher that plays the base planner and, at each hit, rewinds k decisions and
  takes an oracle-safe action passes the deterministic death points that cap v3-m3 on Normal (2/16) and v3.1 on
  Stage 3 Easy (7,367.25, all game over).
Mechanism: M62 (Normal, 0/46 trapped, median 9/18 safe at k = 15) and M59 (Stage 3, 1/71 trapped) say a surviving
  action almost always exists 15-60 decisions earlier.

Design (brief, made concrete here; written in the preregistration):
  * Base planner: v3-m3 on Stage 1 (first argmax of risk_aware_scores_geom(obs, m36.raw_enemy_bullets, margin 3),
    unmasked = M37 / M56 / M62), v3.1 on Stage 3 (risk_aware_scores_geom(obs, m49.raw_enemy_bullets_v31[:6], 3,
    velocity_mode='fd_nomove') = M49 / M59). One decision = one frame; skill NONE on every step (Bombs 0).
  * Hit = M57 rule: decision t whose pre state is alive and whose post state is not (alive flag; post alive =
    info['player_alive_after'] as in the evaluator's trace).
  * Play: from the current committed state, a forked PROBE child plays the base planner until the next hit t or the
    episode end. On a hit, for k in 15, 30, 60: s = t - k (skipped if s < 0 or s < floor, floor = the decision after
    the last ACCEPTED hit); the safe set at s is computed in a forked child (M62 method: each of the 18 movement
    actions held 8 frames, then the base planner, H = 120 frames, hit rule alive_drop; m25.fork_jobs /
    m25.continuation_policy unchanged; SAFE = survives H, or the episode ends without a hit inside H). If non-empty:
    take the safe action with the best base-planner score at s (tie -> lowest index), hold it 8 frames, continue with
    the base planner (= exactly the verified continuation, so hit t is passed). If the safe set is empty at every k,
    the hit is ACCEPTED (trapped; floor moves past it) and play continues.
  * Cap: 60 backtracks per episode (backtrack = one applied safe action); after the cap every hit is accepted.
    Search budget: before every probe the episode checks that its worst case still fits its ceiling
    (EP_CEIL: 100k decisions on Stage 1, 80k on Stage 3, incl. the replay check); otherwise search stops and the base
    planner plays on (counted, like the cap).
  * State restore: forward = stepping the committed actions in the same process (the forked children prove what they
    will produce); backward (s before the parent's position) = reset + re-simulation of the committed prefix, every
    replayed post state checked against the stored one (fail closed).
  * Outcome counts only after a from-scratch re-simulation of the final action sequence (separate process, no fork,
    no shim, through torch_ppo.evaluate + M56's State.difficulty observer) reproduces the driver's per-decision post
    states (logical frame, x, y, alive, deaths) on every row, and the report agrees (won, deaths, alive frames,
    frames, Bombs 0). The replay's report is what is counted.
  * Difficulty passed explicitly and checked against State.difficulty at reset and every pre-step state of the
    parent and the probe (Stage 1 Normal = 2, Stage 3 Easy = 1); the replay checks it on every step (M56 observer).

Gate seeds: Stage 1 Normal 16 dev seeds 42152-42167, 20k cap; Stage 3 Easy 42152-42159, 10k cap (42160-42167
  report-only, run only if the budget allows after the primary episodes, in seed order).
Criteria (brief verbatim, component verdicts):
  Normal:  SUPPORTED clears >= 12/16; FALSIFIED clears <= 6/16; else INDETERMINATE.
  Stage 3: SUPPORTED S8 >= 8,840 (1.20 x 7,367) or >= 2 clears; FALSIFIED S8 < 7,735 (1.05 x); else INDETERMINATE.
  Bombs 0 in both (a Bomb in any gate episode -> that component INDETERMINATE). Any gate episode failed or not
  reproduced by the replay check -> that component INDETERMINATE. S = 10,000 if truncated else alive frames
  (S8 = mean over 42152-42159); clears = report 'cleared'.
Report only: backtracks per episode; hits avoided vs accepted; trapped states; cap / search-budget stops; wall time
  per backtrack; Stage 3 42160-42167; Stage 1 Easy v4 only if <= 0.3M (cut: the projection exceeds it).
Budget: hard stop 3.0M decisions incl. checks and oracle frames; every process <= 2 h; whole run <= 3.5 h.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pathlib
import random
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

TASK_ID = 'M65'
PREREG_MARK = 'M65 preregistration'
EVIDENCE = HERE / 'evidence'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
K_LIST = (15, 30, 60)
K_HOLD, H = 8, 120
BT_CAP = 60
MARGIN = 3.0
HARD_STOP = 3_000_000
JOB_TIMEOUT_S = 2 * 3600
PHASES = {
    's1n': {'stage': 1, 'difficulty': 2, 'cap': 20_000, 'planner': 'v3m3', 'ceil': 100_000},
    's3e': {'stage': 3, 'difficulty': 1, 'cap': 10_000, 'planner': 'v31', 'ceil': 80_000},
}
DEV = list(range(42152, 42168))
S1N_GATE = DEV
S3E_GATE = list(range(42152, 42160))
S3E_REPORT = list(range(42160, 42168))
SEALED = range(43000, 43100)
CHECK_SEEDS = {'s1n': 95000, 's3e': 95001}
# every block used so far (brief 2026-12-03-d standing decisions + M66's replication block 44000-44015)
USED_BLOCKS = [(42152, 42167), (43000, 43099), (44000, 44015), (47000, 47999), (50500, 58799), (60500, 69499),
               (70500, 83199), (86100, 88199), (93100, 94099)]
N_FIDELITY_PER_CHECK, FIDELITY_SEED, FIDELITY_MAX_S = 10, 6565, 6000
FIDELITY_KEYS = ('digest_end', 'digest_seq_sha256', 'alive', 'death_frame', 'frames')
ROW_KEYS = ('logical_frame', 'player_x', 'player_y', 'alive', 'deaths')
M56_TRACE = EVIDENCE / 'm56_normal_gate_20261201' / 'eval' / 'v3m3' / 'eval_{seed}.trace.jsonl.gz'
M49_TRACE = EVIDENCE / 'm49_teacher_v31_20261201' / 'eval' / 'p2_s3_v31' / '{seed}.trace.jsonl.gz'
BASE_REF = {'s1n_clears': 2, 's3e_S8': 7367.25}
S3_SUPPORT, S3_FALSIFY = 8840.0, 7735.0
N_SUPPORT, N_FALSIFY = 12, 6


# ------------------------------------------------------------------ pure helpers (tested)
def read_gz(p):
    with gzip.open(p, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_gz(p, rows):
    with gzip.GzipFile(p, 'wb', mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r, sort_keys=True) + '\n').encode())


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def in_used(seed):
    return any(lo <= int(seed) <= hi for lo, hi in USED_BLOCKS)


def allowed_seed(phase, seed, gate_ok):
    """Gate seeds (dev) only after the preregistration (gate_ok), except the two base-planner identity episodes
    (dev 42152, base-only); check seeds 95000 / 95001 always; sealed never."""
    seed = int(seed)
    if seed in SEALED:
        return False
    if seed == CHECK_SEEDS[phase]:
        return True
    pool = S1N_GATE if phase == 's1n' else S3E_GATE + S3E_REPORT
    return seed in pool and gate_ok


def choose(scores, safe):
    """Best base-planner score among the safe actions; ties -> lowest index."""
    if not safe:
        return None
    best = None
    for a in sorted(safe):
        if best is None or scores[a] > scores[best]:
            best = a
    return best


def is_safe(outcome):
    return bool(outcome['alive'] or (outcome.get('ended_before_horizon_without_hit') and outcome['death_frame'] is None))


def targets(t, floor):
    """[(k, s or None, skip)] for the hit at decision t."""
    out = []
    for k in K_LIST:
        s = t - k
        skip = 'before_frame0' if s < 0 else ('before_floor' if s < floor else None)
        out.append((k, None if skip else s, skip))
    return out


def eval_cost_bound():
    return 60 + 18 * (K_HOLD + H)


def search_allowed(charged, pos, cap, ceil, backtracks):
    """Worst case of one more search round without rewinds (probe <= cap - pos, advance <= cap - pos, three
    safe-set evaluations) plus the base-only tail (<= cap - pos + 60) plus the replay check (<= cap) must fit the
    ceiling. Rewinds are checked separately (rewind_allowed)."""
    if backtracks >= BT_CAP:
        return False
    rest = max(0, cap - pos)
    return charged + 3 * rest + 60 + 3 * eval_cost_bound() + cap <= ceil


def rewind_allowed(charged, target, pos, cap, ceil):
    """A rewind costs `target` re-simulated decisions; after it, the same worst case as search_allowed (from the
    current position, with the remaining evaluations) must still fit."""
    rest = max(0, cap - pos)
    return charged + target + 3 * rest + 60 + 2 * eval_cost_bound() + cap <= ceil


def first_argmax(scores):
    best = 0
    for i, v in enumerate(scores):
        if v > scores[best]:
            best = i
    return best


def stage_s(rep, cap):
    return float(cap) if rep.get('truncated') else float(rep['alive_frames'])


def verdict_normal(clears, complete, bombs):
    if not complete or bombs:
        return 'INDETERMINATE'
    if clears >= N_SUPPORT:
        return 'SUPPORTED'
    if clears <= N_FALSIFY:
        return 'FALSIFIED'
    return 'INDETERMINATE'


def verdict_stage3(s8, clears, complete, bombs):
    if not complete or bombs:
        return 'INDETERMINATE'
    if s8 >= S3_SUPPORT or clears >= 2:
        return 'SUPPORTED'
    if s8 < S3_FALSIFY:
        return 'FALSIFIED'
    return 'INDETERMINATE'


def compare_rows(views, trace_rows):
    """Driver post views vs replay trace rows (post): first mismatch index or None; lengths must agree."""
    if len(views) != len(trace_rows):
        return {'index': min(len(views), len(trace_rows)), 'reason': f'length {len(views)} != {len(trace_rows)}'}
    for i, (v, r) in enumerate(zip(views, trace_rows)):
        for k in ROW_KEYS:
            if v[k] != r['post'][k]:
                return {'index': i, 'reason': f'{k} {v[k]!r} != {r["post"][k]!r}'}
    return None


def hits_of(views, first_alive=True):
    """Hit decisions from a sequence of post views (pre of row i = post of row i - 1; pre of row 0 = reset)."""
    out, prev = [], first_alive
    for i, v in enumerate(views):
        if prev and not v['alive']:
            out.append(i)
        prev = v['alive']
    return out


def preregistered():
    if not LEDGER.exists():
        return False
    for line in LEDGER.read_text(encoding='utf-8').splitlines():
        e = json.loads(line)
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK):
            return True
    return False


# ------------------------------------------------------------------ native: env + planner
def make_env(a, phase, max_frames=None):
    import torch
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    ph = PHASES[phase]
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=ph['stage'],
                    difficulty=ph['difficulty'], practice=False, max_frames=int(max_frames or ph['cap']))
    if int(cfg.difficulty) != ph['difficulty'] or int(cfg.stage_id) != ph['stage']:
        sys.exit('configuration mismatch')
    env = torch_ppo.TaiseiEnv(cfg)
    return env, make_scorer(env, phase)


def make_scorer(env, phase):
    import m36_teacher_geom as m36
    from risk_aware_teacher import risk_aware_scores_geom
    if PHASES[phase]['planner'] == 'v3m3':
        def scorer(obs):
            return [float(x) for x in risk_aware_scores_geom(obs, m36.raw_enemy_bullets(env, obs), MARGIN)]
    else:
        import m49_teacher_v31 as m49

        def scorer(obs):
            raw = m49.raw_enemy_bullets_v31(env, obs)
            return [float(x) for x in risk_aware_scores_geom(obs, [r[:6] for r in raw], MARGIN,
                                                             velocity_mode='fd_nomove')]
    return scorer


def view(obs):
    p = obs['player']
    return {'logical_frame': int(obs['logical_frame']), 'player_x': float(p[0]), 'player_y': float(p[1]),
            'alive': bool(obs['skill_state'][0]), 'deaths': int(obs['deaths'])}


def check_difficulty(env, phase):
    st = env.prev[0]
    if int(st.difficulty) != PHASES[phase]['difficulty']:
        raise RuntimeError(f'simulator reports difficulty {st.difficulty}, expected {PHASES[phase]["difficulty"]}')


def fork_call(fn):
    """Run fn() in a forked child (single-threaded process required); return its JSON result."""
    import oracle_lookahead as ol
    ol.assert_single_thread()
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:  # child
        code = 0
        try:
            os.close(r)
            data = json.dumps(fn()).encode()
            view_ = memoryview(data)
            while view_:
                n = os.write(w, view_)
                view_ = view_[n:]
        except BaseException as exc:  # noqa: BLE001
            try:
                sys.stderr.write(f'fork child error: {exc!r}\n')
            finally:
                code = 3
        finally:
            os._exit(code)
    os.close(w)
    with os.fdopen(r, 'rb') as f:
        data = f.read()
    _, status = os.waitpid(pid, 0)
    if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0 or not data:
        raise RuntimeError(f'fork child failed (status {status})')
    return json.loads(data)


class Episode:
    """The committed line of play in this process (parent)."""

    def __init__(self, env, phase, seed, scorer):
        self.env, self.phase, self.seed, self.scorer = env, phase, int(seed), scorer
        self.cost = {'parent_forward': 0, 'rewind': 0, 'probe': 0, 'eval_advance': 0, 'oracle_frames': 0}
        self.reset()

    def planner(self, obs):
        import oracle_lookahead as ol
        return ol.first_argmax(self.scorer(obs))

    def reset(self):
        obs, _ = self.env.reset(seed=self.seed)
        st = self.env.prev[0]
        if int(st.difficulty) != PHASES[self.phase]['difficulty'] or int(st.stage_id) != PHASES[self.phase]['stage']:
            raise RuntimeError(f'reset: difficulty {st.difficulty} stage {st.stage_id}')
        self.obs, self.first, self.path, self.views = obs, obs, [], []
        self.done, self.end = False, None

    @property
    def pos(self):
        return len(self.path)

    def step(self, a, counter='parent_forward'):
        if self.done:
            raise RuntimeError('step after episode end')
        check_difficulty(self.env, self.phase)
        obs, _, term, trunc, info = self.env.step((int(a), 0))
        self.path.append(int(a))
        v = view(obs)
        v['alive'] = bool(info.get('player_alive_after', v['alive']))
        self.views.append(v)
        self.obs = obs
        self.cost[counter] += 1
        if term or trunc:
            self.done = True
            self.end = {'term': bool(term), 'trunc': bool(trunc), 'won': bool(info['won']), 'frames': int(info['frames']),
                        'status': int(info['status'])}

    def goto(self, target, line):
        """Move the committed state to decision `target` along `line` (line[:pos] == path)."""
        if target < self.pos:
            old = self.views[:target]
            self.reset()
            for i in range(target):
                self.step(line[i], 'rewind')
                if self.views[i] != old[i]:
                    raise RuntimeError(f'rewind replay mismatch at decision {i}')
        while self.pos < target:
            self.step(line[self.pos])

    def probe(self):
        """Forked: base planner from here until the next hit or the episode end."""
        env, phase = self.env, self.phase
        obs0 = self.obs

        def run():
            obs, acts, hit = obs0, [], None
            while True:
                check_difficulty(env, phase)
                a = self.planner(obs)
                pre_alive = bool(obs['skill_state'][0])
                obs, _, term, trunc, info = env.step((int(a), 0))
                acts.append(int(a))
                post_alive = bool(info.get('player_alive_after', obs['skill_state'][0]))
                if pre_alive and not post_alive:
                    hit = len(acts) - 1
                    break
                if term or trunc:
                    break
            return {'actions': acts, 'hit': hit}
        out = fork_call(run)
        self.cost['probe'] += len(out['actions'])
        return out

    def safe_set(self, adv):
        """Forked: step `adv` committed actions, then the 18-action safe set (m25 fork path) + base scores there."""
        import m25_best_of_continuation as m25
        env, obs0 = self.env, self.obs

        def run():
            obs = obs0
            for a in adv:
                obs, _, term, trunc, info = env.step((int(a), 0))
                if term or trunc:
                    raise RuntimeError('episode ended while advancing to the rewind target')
            scores = self.scorer(obs)
            res, _, _ = m25.fork_jobs(env, obs, [(f't{x}', 'base', x) for x in range(18)], 1, {'base': self.planner})
            slim = {str(x): {k: res[f't{x}'][k] for k in FIDELITY_KEYS + ('ended_before_horizon_without_hit',)}
                    for x in range(18)}
            return {'scores': scores, 'outcomes': slim, 'logical_frame': int(obs['logical_frame'])}
        out = fork_call(run)
        self.cost['eval_advance'] += len(adv)
        self.cost['oracle_frames'] += sum(o['frames'] for o in out['outcomes'].values())
        return out

    def charged(self):
        return sum(self.cost.values())


def play_v4(ep, base_only=False, record_prefixes=False, log=None):
    ph = PHASES[ep.phase]
    floor, bt, events, prefixes = 0, 0, [], []
    stop_reason, t_search = None, 0.0
    while not ep.done:
        if base_only or not search_allowed(ep.charged(), ep.pos, ph['cap'], ph['ceil'], bt):
            if not base_only and stop_reason is None:
                stop_reason = 'backtrack_cap' if bt >= BT_CAP else 'search_budget'
            ep.step(ep.planner(ep.obs))
            continue
        pr = ep.probe()
        if pr['hit'] is None:
            for a in pr['actions']:
                ep.step(a)
            if not ep.done:
                raise RuntimeError('probe ended without a hit but the parent is not done')
            break
        t0 = time.time()
        line = ep.path + pr['actions']
        t = ep.pos + pr['hit']
        ev = {'hit': t, 'probe_from': ep.pos, 'tries': [], 'resolved_k': None, 'chosen': None}
        for k, s, skip in targets(t, floor):
            if s is None:
                ev['tries'].append({'k': k, 'skip': skip})
                continue
            if s < ep.pos:
                if not rewind_allowed(ep.charged(), s, ep.pos, ph['cap'], ph['ceil']):
                    ev['tries'].append({'k': k, 's': s, 'skip': 'rewind_budget'})
                    continue
                ep.goto(s, line)
            ss = ep.safe_set(line[ep.pos:s])
            safe = [x for x in range(18) if is_safe(ss['outcomes'][str(x)])]
            a = choose(ss['scores'], safe)
            ev['tries'].append({'k': k, 's': s, 'safe_n': len(safe), 'safe': safe, 'chosen': a,
                                'base_action': first_argmax(ss['scores']),
                                'executed_on_line': line[s]})
            if record_prefixes:
                prefixes.append({'s': s, 'prefix': line[:s], 'outcomes': ss['outcomes']})
            if a is not None:
                ep.goto(s, line)
                for _ in range(K_HOLD):
                    if ep.done:
                        break
                    ep.step(a)
                bt += 1
                ev['resolved_k'], ev['chosen'] = k, a
                break
        if ev['resolved_k'] is None:
            ep.goto(t + 1, line)
            floor = t + 1
            ev['trapped'] = True
        else:
            ev['trapped'] = False
        ev['wall_s'] = round(time.time() - t0, 3)
        t_search += time.time() - t0
        events.append(ev)
        if log:
            log(ev)
    return {'events': events, 'backtracks': bt, 'search_stop': stop_reason, 'search_wall_s': round(t_search, 1),
            'prefixes': prefixes}


def summary_of(ep):
    if not ep.done:
        raise RuntimeError('episode not finished')
    alive = sum(1 for v in ep.views if v['alive'])
    return {'won': ep.end['won'], 'cleared': bool(ep.end['term'] and ep.end['won']), 'truncated': ep.end['trunc'],
            'terminated': ep.end['term'], 'frames': ep.end['frames'], 'alive_frames': alive,
            'deaths': int(ep.obs['deaths']) - int(ep.first['deaths']), 'bombs_used': int(ep.obs.get('bombs_used', 0)),
            'decisions': ep.pos, 'final_digest': int(ep.obs['gameplay_digest']),
            'hits_on_final_path': hits_of(ep.views)}


# ------------------------------------------------------------------ native children
def _guard(a):
    gate_ok = preregistered()
    if a.base_only and int(a.seed) == 42152:
        return
    if not allowed_seed(a.phase, a.seed, gate_ok):
        sys.exit(f'seed {a.seed} not allowed for {a.phase} (gate seeds need the {TASK_ID} preregistration in the '
                 f'ledger; sealed refused)')


def cmd_episode(a):
    _guard(a)
    out = pathlib.Path(a.out_prefix)
    env, scorer = make_env(a, a.phase)
    t0 = time.time()
    with env:
        ep = Episode(env, a.phase, a.seed, scorer)
        res = play_v4(ep, base_only=a.base_only, record_prefixes=a.record_prefixes)
        summ = summary_of(ep)
    rec = {'task': TASK_ID, 'phase': a.phase, 'seed': int(a.seed), 'base_only': bool(a.base_only),
           'summary': summ, 'backtracks': res['backtracks'], 'search_stop': res['search_stop'],
           'search_wall_s': res['search_wall_s'], 'cost': ep.cost, 'charged': ep.charged(),
           'wall_s': round(time.time() - t0, 1), 'events': res['events'],
           'k_list': list(K_LIST), 'k_hold': K_HOLD, 'horizon': H, 'bt_cap': BT_CAP, 'ceil': PHASES[a.phase]['ceil']}
    (pathlib.Path(str(out) + '.v4.json')).write_text(json.dumps(rec, sort_keys=True) + '\n')
    write_gz(str(out) + '.actions.jsonl.gz', [{'seed': int(a.seed), 'phase': a.phase, 'actions': ep.path}])
    write_gz(str(out) + '.views.jsonl.gz', ep.views)
    if a.record_prefixes:
        write_gz(str(out) + '.prefixes.jsonl.gz', res['prefixes'])
    print(json.dumps({'seed': int(a.seed), 'phase': a.phase, 'charged': ep.charged(), 'backtracks': res['backtracks'],
                      'summary': {k: summ[k] for k in ('won', 'cleared', 'deaths', 'alive_frames', 'frames')},
                      'wall_s': rec['wall_s']}))
    sys.stdout.flush()
    os._exit(0)


def cmd_replay(a):
    """From-scratch re-simulation of the committed action sequence (plain process, no fork, no shim)."""
    _guard(a)
    import m56_normal_gate as m56
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    import torch
    torch.set_num_threads(1)
    out = pathlib.Path(a.out_prefix)
    acts = read_gz(str(out) + '.actions.jsonl.gz')[0]['actions']
    views = read_gz(str(out) + '.views.jsonl.gz')
    ph = PHASES[a.phase]
    holder = {}
    torch_ppo.TaiseiEnv = m56.make_observer(torch_ppo.TaiseiEnv, out, ph['difficulty'], holder)
    idx = [0]

    def planner(obs):
        i = idx[0]
        if i >= len(acts):
            raise RuntimeError('replay asked for more actions than committed')
        idx[0] += 1
        return int(acts[i])
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=ph['stage'],
                    difficulty=ph['difficulty'], practice=False, max_frames=ph['cap'])
    trace = []
    reps = torch_ppo.evaluate(cfg, None, episodes=1, seed=int(a.seed), planner=planner, trace_callback=trace.append)
    rep = reps[0]
    meta = json.loads(pathlib.Path(str(out) + '.m56meta.json').read_text())
    mism = compare_rows(views, trace)
    rec = json.loads(pathlib.Path(str(out) + '.v4.json').read_text())
    s = rec['summary']
    agree = {k: rep[k] == s[k] for k in ('won', 'cleared', 'deaths', 'alive_frames', 'frames', 'bombs_used')}
    diffs = sorted(set(meta['reported_difficulty_values']))
    ok = (mism is None and idx[0] == len(acts) and all(agree.values()) and diffs == [ph['difficulty']]
          and rep['bombs_used'] == 0 and rep['bomb_attempts'] == 0)
    compact = [[r['post']['logical_frame'], r['post']['player_x'], r['post']['player_y'], int(r['post']['alive']),
                r['post']['deaths'], r['movement_action'], int(bool(r['pre']['invulnerable']))] for r in trace]
    write_gz(str(out) + '.replay_trace.jsonl.gz', compact)
    write_gz(str(out) + '.report.jsonl.gz', reps)
    chk = {'seed': int(a.seed), 'phase': a.phase, 'pass': bool(ok), 'rows': len(trace), 'actions': len(acts),
           'actions_consumed': idx[0], 'first_mismatch': mism, 'report_agrees': agree,
           'difficulty_values': diffs, 'decisions': len(trace)}
    pathlib.Path(str(out) + '.replay_check.json').write_text(json.dumps(chk, sort_keys=True) + '\n')
    print(json.dumps(chk))
    sys.stdout.flush()
    os._exit(0)


def cmd_fresh(a):
    """Fidelity: plain process steps the committed prefix, then runs m25.continuation_policy in-process."""
    import m25_best_of_continuation as m25
    if int(a.seed) not in CHECK_SEEDS.values():
        sys.exit('fidelity on check seeds only')
    rec = read_gz(a.prefixes)[a.index]
    env, scorer = make_env(a, a.phase)
    import oracle_lookahead as ol
    with env:
        obs, _ = env.reset(seed=int(a.seed))
        for x in rec['prefix']:
            check_difficulty(env, a.phase)
            obs, _, term, trunc, _ = env.step((int(x), 0))
        out = m25.continuation_policy(env, obs, int(a.action), int(obs['deaths']),
                                      lambda o: ol.first_argmax(scorer(o)))
    print(json.dumps({'decisions': len(rec['prefix']) + out['frames'], **{k: out[k] for k in FIDELITY_KEYS}}))
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library, '--resource-path', a.resource_path]


def shim_env(a):
    pre = os.environ.get('LD_PRELOAD', '')
    return {**os.environ, 'TAISEI_LOG_ASYNC': '0', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
            'LD_PRELOAD': a.nothreads_shim + (':' + pre if pre else '')}


def plain_env():
    return {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}


def _run(cmd, env, log, timeout=JOB_TIMEOUT_S):
    t0 = time.time()
    with open(log, 'w') as errf:
        p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=errf, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f'{cmd[2:8]} rc={p.returncode} (see {log})')
    out = json.loads(p.stdout.strip().splitlines()[-1])
    out['_wall_s'] = round(time.time() - t0, 1)
    return out


def episode_cmds(a, phase, seed, prefix, base_only=False, record_prefixes=False):
    ep = [sys.executable, __file__, 'episode', *_lib(a), '--phase', phase, '--seed', str(seed),
          '--out-prefix', str(prefix)] + (['--base-only'] if base_only else []) + \
         (['--record-prefixes'] if record_prefixes else [])
    rp = [sys.executable, __file__, 'replay', *_lib(a), '--phase', phase, '--seed', str(seed),
          '--out-prefix', str(prefix)] + (['--base-only'] if base_only else [])
    return ep, rp


def run_job(a, phase, seed, prefix, base_only=False, record_prefixes=False):
    ep_cmd, rp_cmd = episode_cmds(a, phase, seed, prefix, base_only, record_prefixes)
    e = _run(ep_cmd, shim_env(a), str(prefix) + '.episode.stderr.txt')
    r = _run(rp_cmd, plain_env(), str(prefix) + '.replay.stderr.txt')
    return {'episode': e, 'replay': r, 'charged': e['charged'] + r['decisions']}


def identity(prefix, phase, seed):
    """Base-only driver output vs the committed base-planner trace (M56 v3-m3 Normal / M49 v3.1 Stage 3)."""
    ref = read_gz(str(M56_TRACE if phase == 's1n' else M49_TRACE).format(seed=seed))
    acts = read_gz(str(prefix) + '.actions.jsonl.gz')[0]['actions']
    views = read_gz(str(prefix) + '.views.jsonl.gz')
    n = min(len(ref), len(acts))
    act_mism = [i for i in range(n) if int(ref[i]['movement_action']) != acts[i]]
    row_mism = compare_rows(views[:n], ref[:n])
    return {'phase': phase, 'seed': seed, 'committed_rows': len(ref), 'driver_rows': len(acts),
            'action_mismatches': act_mism[:10], 'n_action_mismatches': len(act_mism), 'row_mismatch': row_mism,
            'pass': len(ref) == len(acts) and not act_mism and row_mism is None}


def evidence_seed_scan(root=EVIDENCE, seeds=tuple(CHECK_SEEDS.values())):
    import m64_e29_normal_ppo as m64
    hits, files, n = [], 0, 0
    for q in sorted(pathlib.Path(root).rglob('*')):
        if q.suffix not in ('.json', '.jsonl') or not q.is_file() or q.relative_to(root).parts[0].startswith('m65_'):
            continue
        files += 1
        try:
            text = q.read_text()
            objs = [json.loads(text)] if q.suffix == '.json' else [json.loads(l) for l in text.splitlines() if l.strip()]
        except (ValueError, UnicodeDecodeError):
            continue
        for o in objs:
            for v in m64._seed_values(o):
                n += 1
                if v in seeds:
                    hits.append([str(q.relative_to(root)), v])
    return {'seeds': list(seeds), 'files_scanned': files, 'seed_integers_scanned': n, 'overlaps': hits[:50],
            'pass': not hits and not any(in_used(s) for s in seeds)}


def select_fidelity(prefix_rows, n, seed):
    idx = [i for i, r in enumerate(prefix_rows) if r['s'] <= FIDELITY_MAX_S] or list(range(len(prefix_rows)))
    pairs = sorted((i, x) for i in idx for x in range(18))
    rng = random.Random(seed)
    return sorted(rng.sample(pairs, min(n, len(pairs))))


def cmd_checks(a):
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'seed_scan': evidence_seed_scan(), 'identity': {}, 'check_episodes': {}, 'fidelity': {}}
    spent = 0
    for phase in ('s1n', 's3e'):          # (a) base-planner identity on dev 42152 vs the committed traces
        pre = out / f'identity_{phase}_42152'
        j = run_job(a, phase, 42152, pre, base_only=True)
        spent += j['charged']
        res['identity'][phase] = {**identity(pre, phase, 42152), 'replay_pass': j['replay']['pass'],
                                  'charged': j['charged'], 'wall_s': j['episode']['_wall_s'] + j['replay']['_wall_s']}
    for phase, seed in CHECK_SEEDS.items():   # (b) full v4 episodes on fresh check seeds (projection + fidelity)
        pre = out / f'check_{phase}_{seed}'
        j = run_job(a, phase, seed, pre, record_prefixes=True)
        spent += j['charged']
        rec = json.loads(pathlib.Path(str(pre) + '.v4.json').read_text())
        res['check_episodes'][phase] = {'seed': seed, 'replay_pass': j['replay']['pass'], 'charged': j['charged'],
                                        'episode_wall_s': j['episode']['_wall_s'], 'replay_wall_s': j['replay']['_wall_s'],
                                        'backtracks': rec['backtracks'], 'search_stop': rec['search_stop'],
                                        'hits_seen': len(rec['events']),
                                        'trapped': sum(1 for e in rec['events'] if e['trapped']),
                                        'cost': rec['cost']}
        prows = read_gz(str(pre) + '.prefixes.jsonl.gz')
        fid = []
        for i, x in select_fidelity(prows, N_FIDELITY_PER_CHECK, FIDELITY_SEED + seed):
            f = _run([sys.executable, __file__, 'fresh', *_lib(a), '--phase', phase, '--seed', str(seed),
                      '--prefixes', str(pre) + '.prefixes.jsonl.gz', '--index', str(i), '--action', str(x)],
                     plain_env(), str(out / f'fresh_{phase}_{i}_{x}.stderr.txt'))
            spent += f['decisions']
            forked = prows[i]['outcomes'][str(x)]
            fid.append({'index': i, 's': prows[i]['s'], 'action': x, 'equal': all(f[k] == forked[k] for k in FIDELITY_KEYS),
                        'fresh': {k: f[k] for k in FIDELITY_KEYS}})
        res['fidelity'][phase] = {'pairs': len(fid), 'equal': sum(r['equal'] for r in fid), 'rows': fid}
    res['decisions_checks'] = spent
    # (c) projection: worst case = every gate episode at its ceiling; expected = check-episode cost x episodes
    worst = len(S1N_GATE) * PHASES['s1n']['ceil'] + len(S3E_GATE) * PHASES['s3e']['ceil']
    ce = res['check_episodes']
    wall = (len(S1N_GATE) * (ce['s1n']['episode_wall_s'] + ce['s1n']['replay_wall_s'])
            + len(S3E_GATE) * (ce['s3e']['episode_wall_s'] + ce['s3e']['replay_wall_s'])) / 2.0
    res['projection'] = {'primary_worst_case_decisions': worst, 'checks_plus_worst': spent + worst,
                         'expected_primary_decisions': len(S1N_GATE) * ce['s1n']['charged'] + len(S3E_GATE) * ce['s3e']['charged'],
                         'expected_primary_wall_h_2cores': round(wall / 3600, 2),
                         'fits_hard_stop': spent + worst <= HARD_STOP}
    res['pass'] = bool(res['seed_scan']['pass'] and all(v['pass'] and v['replay_pass'] for v in res['identity'].values())
                       and all(v['replay_pass'] for v in ce.values())
                       and sum(v['pairs'] for v in res['fidelity'].values()) >= 20
                       and all(v['equal'] == v['pairs'] for v in res['fidelity'].values())
                       and res['projection']['fits_hard_stop'])
    (out / 'checks.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'fidelity'} |
                     {'fidelity': {p: {k: v[k] for k in ('pairs', 'equal')} for p, v in res['fidelity'].items()}},
                     indent=1, sort_keys=True))


def cmd_run(a):
    if not preregistered():
        sys.exit('run needs the M65 preregistration in the ledger')
    import threading
    from concurrent.futures import ThreadPoolExecutor
    out = pathlib.Path(a.out_dir)
    jobs_path = out / 'jobs.json'
    jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else {}
    lock = threading.Lock()
    primary = [('s1n', s) for s in S1N_GATE] + [('s3e', s) for s in S3E_GATE]
    report = [('s3e', s) for s in S3E_REPORT]
    state = {'reserved': 0}

    def spent():
        return a.spent_checks + sum(v.get('charged', 0) for v in jobs.values())

    def job(phase, seed, optional):
        key = f'{phase}_{seed}'
        ceil = PHASES[phase]['ceil']
        with lock:
            if key in jobs and jobs[key].get('rc') == 0:
                return
            if spent() + state['reserved'] + ceil > HARD_STOP:
                jobs[key] = {'rc': None, 'skipped': 'hard_stop' if optional else 'hard_stop_PRIMARY', 'charged': 0}
                jobs_path.write_text(json.dumps(jobs, indent=1, sort_keys=True) + '\n')
                return
            state['reserved'] += ceil
        d = out / phase
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            j = run_job(a, phase, seed, d / str(seed))
            rec = {'rc': 0, 'charged': j['charged'], 'wall_s': round(time.time() - t0, 1),
                   'replay_pass': j['replay']['pass'], 'optional': optional}
        except Exception as exc:  # noqa: BLE001  (infrastructure failure -> recorded, never evidence)
            rec = {'rc': 1, 'error': repr(exc)[:500], 'charged': ceil, 'wall_s': round(time.time() - t0, 1),
                   'optional': optional}
        with lock:
            state['reserved'] -= ceil
            jobs[key] = rec
            jobs_path.write_text(json.dumps(jobs, indent=1, sort_keys=True) + '\n')
            print(f'{time.strftime("%H:%M:%S")} {key} {rec}', flush=True)

    # primary first (Stage 1 Normal longest first is irrelevant: all same cap), then report-only in seed order
    with ThreadPoolExecutor(a.nproc) as pool:
        list(pool.map(lambda x: job(x[0], x[1], False), primary))
    with ThreadPoolExecutor(a.nproc) as pool:
        list(pool.map(lambda x: job(x[0], x[1], True), report))
    print(json.dumps({'spent': spent(), 'failed': [k for k, v in jobs.items() if v.get('rc') not in (0, None)]}))


# ------------------------------------------------------------------ finalize (pure)
def _episode(out, phase, seed):
    pre = pathlib.Path(out) / phase / str(seed)
    try:
        chk = json.loads(pathlib.Path(str(pre) + '.replay_check.json').read_text())
        rec = json.loads(pathlib.Path(str(pre) + '.v4.json').read_text())
        rep = read_gz(str(pre) + '.report.jsonl.gz')[0]
    except FileNotFoundError:
        return None
    ev = rec['events']
    return {'seed': seed, 'replay_pass': chk['pass'], 'won': rep['won'], 'cleared': rep['cleared'],
            'deaths': rep['deaths'], 'alive_frames': rep['alive_frames'], 'frames': rep['frames'],
            'truncated': bool(rep['truncated']), 'bombs_used': rep['bombs_used'], 'bomb_attempts': rep['bomb_attempts'],
            'S': stage_s(rep, PHASES[phase]['cap']), 'backtracks': rec['backtracks'], 'search_stop': rec['search_stop'],
            'hits_seen': len(ev), 'hits_avoided': sum(1 for e in ev if not e['trapped']),
            'hits_accepted': sum(1 for e in ev if e['trapped']),
            'resolved_by_k': {str(k): sum(1 for e in ev if e['resolved_k'] == k) for k in K_LIST},
            'hits_on_final_path': len(rec['summary']['hits_on_final_path']),
            'charged': rec['charged'] + chk['decisions'], 'episode_wall_s': rec['wall_s'],
            'search_wall_s': rec['search_wall_s'],
            'wall_per_backtrack_s': round(rec['search_wall_s'] / len(ev), 2) if ev else None,
            'difficulty_values': chk['difficulty_values']}


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def aggregate(out):
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text()) if (out / 'jobs.json').exists() else {}
    res = {'task': TASK_ID, 'components': {}}

    def comp(phase, seeds):
        eps, missing = [], []
        for s in seeds:
            e = _episode(out, phase, s) if jobs.get(f'{phase}_{s}', {}).get('rc') == 0 else None
            if e is None or not e['replay_pass']:
                missing.append(s)
            if e is not None:
                eps.append(e)
        ok = [e for e in eps if e['replay_pass']]
        return eps, ok, missing
    eps, ok, miss = comp('s1n', S1N_GATE)
    clears = sum(e['cleared'] for e in ok)
    bombs = sum(e['bombs_used'] + e['bomb_attempts'] for e in ok)
    res['components']['normal'] = {
        'seeds': S1N_GATE, 'complete': not miss, 'missing_or_not_reproduced': miss, 'clears': clears,
        'deaths': sum(e['deaths'] for e in ok), 'bombs': bombs,
        'S_N_clear_as_cap': _mean(20000.0 if e['won'] else e['alive_frames'] for e in ok),
        'verdict': verdict_normal(clears, not miss, bombs), 'base_planner_reference_clears': BASE_REF['s1n_clears'],
        'per_seed': eps}
    eps, ok, miss = comp('s3e', S3E_GATE)
    s8 = _mean(e['S'] for e in ok) if not miss else None
    c3 = sum(e['cleared'] for e in ok)
    bombs = sum(e['bombs_used'] + e['bomb_attempts'] for e in ok)
    res['components']['stage3'] = {
        'seeds': S3E_GATE, 'complete': not miss, 'missing_or_not_reproduced': miss, 'S8': s8, 'clears': c3,
        'deaths': sum(e['deaths'] for e in ok), 'bombs': bombs,
        'verdict': verdict_stage3(s8 if s8 is not None else 0.0, c3, not miss, bombs),
        'base_planner_reference_S8': BASE_REF['s3e_S8'], 'ratio_vs_base': (s8 / BASE_REF['s3e_S8']) if s8 else None,
        'per_seed': eps}
    eps, ok, miss = comp('s3e', S3E_REPORT)
    res['report_only_stage3_42160_42167'] = {
        'run': [e['seed'] for e in eps], 'skipped_or_missing': miss, 'S_mean_of_run': _mean(e['S'] for e in ok),
        'clears': sum(e['cleared'] for e in ok), 'deaths': sum(e['deaths'] for e in ok), 'per_seed': eps}
    allg = res['components']['normal']['per_seed'] + res['components']['stage3']['per_seed']
    res['report_only_search'] = {
        'backtracks_total': sum(e['backtracks'] for e in allg), 'hits_seen': sum(e['hits_seen'] for e in allg),
        'hits_avoided': sum(e['hits_avoided'] for e in allg), 'hits_accepted_trapped': sum(e['hits_accepted'] for e in allg),
        'episodes_at_backtrack_cap': sum(1 for e in allg if e['search_stop'] == 'backtrack_cap'),
        'episodes_search_budget_stop': sum(1 for e in allg if e['search_stop'] == 'search_budget'),
        'resolved_by_k': {str(k): sum(e['resolved_by_k'][str(k)] for e in allg) for k in K_LIST},
        'mean_wall_per_hit_s': _mean(e['wall_per_backtrack_s'] for e in allg if e['wall_per_backtrack_s'] is not None)}
    res['decisions_run'] = sum(v.get('charged', 0) for v in jobs.values())
    res['jobs'] = jobs
    res['stage1_easy_v4'] = 'cut before the preregistration (projected > 0.3M; brief: only if <= 0.3M)'
    return res


def dataset_card(res):
    return {
        'dataset': 'M65 teacher v4 demonstrations: final action sequences (re-simulatable) of the v4 teacher '
                   '(base planner + oracle hit-backtracking) on Stage 1 Normal (16 dev seeds) and Stage 3 Easy '
                   '(8 + report-only dev seeds), with per-decision post states of the from-scratch replay',
        'purpose': 'capability gate of a privileged teacher; label / demonstration source for a later student task',
        'source_policies': {'v4_s1n': 'v3-m3 base (first argmax risk_aware_scores_geom, margin 3) + backtracking',
                            'v4_s3e': 'v3.1 base (fd_nomove) + backtracking'},
        'environment': 'Stage 1 Normal (difficulty 2) 20k cap; Stage 3 Easy (difficulty 1) 10k cap; Reimu A, '
                       'practice off, skill NONE; difficulty checked every step',
        'game_seeds': {'dev_gate': S1N_GATE, 'stage3_gate': S3E_GATE, 'stage3_report_only': S3E_REPORT,
                       'check': list(CHECK_SEEDS.values()), 'sealed': 'none', 'training': []},
        'files': '<phase>/<seed>.actions.jsonl.gz (actions), .replay_trace.jsonl.gz ([logical_frame, x, y, alive, '
                 'deaths, action, invulnerable_pre] per decision), .report.jsonl.gz, .v4.json (search log), '
                 '.replay_check.json',
        'label_semantics': 'executed movement action 0..17 of v4 at every decision of the final line of play',
        'pre_death_share': 'see v4.json events; backtracked windows replace the base planner action for 8 frames',
        'near_tie_share': 'n/a',
        'known_defects': [
            'Privileged: uses simulator forks (future information); not a deployable policy.',
            'Safe sets witnessed by one continuation (the base planner): lower bound on true safe sets.',
            'Backtracking only at hits (k = 15 / 30 / 60); no Bomb; cap 60 backtracks and a per-episode search '
            'ceiling.',
            'Gate seeds are the dev seeds 42152-42167: demonstrations on them must not be used to evaluate a '
            'student trained on them.'],
        'decisions': res['decisions_run']}


def write_manifest(out, name='SHA256SUMS'):
    out = pathlib.Path(out)
    files = sorted(q for q in out.rglob('*') if q.is_file() and not q.name.startswith('SHA256SUMS'))
    (out / name).write_text(''.join(f'{sha256(q)}  {q.relative_to(out)}\n' for q in files))


def cmd_finalize(a):
    out = pathlib.Path(a.out_dir)
    res = aggregate(out)
    (out / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    (out / 'DATASET_CARD.json').write_text(json.dumps(dataset_card(res), indent=2, sort_keys=True) + '\n')
    write_manifest(out)
    c = res['components']
    print(json.dumps({'normal': {k: c['normal'][k] for k in ('verdict', 'clears', 'deaths', 'complete')},
                      'stage3': {k: c['stage3'][k] for k in ('verdict', 'S8', 'clears', 'complete')},
                      'search': res['report_only_search'], 'decisions_run': res['decisions_run']}, indent=1))


def cmd_recompute(a):
    out = pathlib.Path(a.out_dir)
    bad = [n for d, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
           if sha256(out / n) != d]
    again = json.loads(json.dumps(aggregate(out), sort_keys=True))
    same = again == json.loads((out / 'result.json').read_text())
    card = dataset_card(again) == json.loads((out / 'DATASET_CARD.json').read_text())
    print(json.dumps({'manifest_mismatches': bad, 'result_reproduced': same, 'card_reproduced': card,
                      'normal': again['components']['normal']['verdict'],
                      'stage3': again['components']['stage3']['verdict']}))
    return 0 if (same and card and not bad) else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    for name in ('episode', 'replay', 'fresh', 'checks', 'run'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        if name in ('episode', 'replay', 'fresh'):
            s.add_argument('--phase', choices=sorted(PHASES), required=True)
            s.add_argument('--seed', type=int, required=True)
        if name in ('episode', 'replay'):
            s.add_argument('--out-prefix', required=True)
            s.add_argument('--base-only', action='store_true')
        if name == 'episode':
            s.add_argument('--record-prefixes', action='store_true')
        if name == 'fresh':
            s.add_argument('--prefixes', required=True)
            s.add_argument('--index', type=int, required=True)
            s.add_argument('--action', type=int, required=True)
        if name in ('checks', 'run'):
            s.add_argument('--out-dir', required=True)
            s.add_argument('--nothreads-shim', required=True)
        if name == 'run':
            s.add_argument('--nproc', type=int, default=2)
            s.add_argument('--spent-checks', type=int, required=True)
    for name in ('finalize', 'recompute'):
        s = sub.add_parser(name)
        s.add_argument('out_dir')
    a = p.parse_args(argv)
    if a.mode in ('episode', 'replay') and a.base_only and a.seed != 42152:
        sys.exit('base-only identity episodes on dev 42152 only')
    rc = {'episode': cmd_episode, 'replay': cmd_replay, 'fresh': cmd_fresh, 'checks': cmd_checks, 'run': cmd_run,
          'finalize': cmd_finalize, 'recompute': cmd_recompute}[a.mode](a)
    sys.exit(rc or 0)


if __name__ == '__main__':
    main()
