#!/usr/bin/env python3
"""M33 (brief 2026-11-30-c): are the FREEZE gate v2 "unjustified stays" actually dangerous?

Measurement only (no training). The gate calls a stay unjustified when the E2 teacher rates some move > 5
better (idle_audit: chosen movement % 9 == 0 and max(scores) - scores[chosen] > 5). This module measures
those flagged stays against the simulator oracle `M25_BESTOF_H120`.

Design (fixed in the preregistration):
  students   the three committed E17 AUX-TEACHER candidates (aux_teacher_48500/48600/48700, sha256 below);
             deterministic masked argmax (wall mask margin 12), skills NONE: torch_ppo.evaluate exactly as
             their evaluation (pass 1), and the same masked argmax re-computed at EVERY replayed decision of
             pass 2 (must reproduce the pass-1 move, fail closed).
  seeds      training seeds 47600-47603 (fallback 47604-47607 once if < 150 flagged stays pooled); disjoint
             from the candidates' own PPO training seeds 47000-47017 (DATASET_CARD.json of each), the
             dev seeds 42152-42167 and the sealed seeds 43000-43099 (checked, fail closed).
  pass 1     one rollout per (student, seed), stage 1 Easy, max 10,000 frames; per decision the teacher's
             18 risk_aware_scores of the pre-step state (as gate v2's trace scores), the move, alive /
             invulnerable / deaths and the gameplay digest.
  strata     per student, over vulnerable decisions (pre-step alive and not invulnerable):
               U  up to 100 flagged stays (stay chosen, regret > 5), uniform (random.Random(SELECT_SEED));
               J  100 non-flagged stays (regret <= 5), matched to U by decile of the teacher's best score
                  (decile edges = U's 10..90% quantiles; per bin the same count as U; a bin shortfall is
                  filled from the nearest bins, lower first; the shortfall is reported);
               M  50 student moves (non-stay), uniform.
  oracle     M25_BESTOF_H120: hold the action K = 8 frames, then continuation up to H = 120 frames;
             continuations {E2 teacher (risk_aware_action), E13 ORACLE-48500 student (masked argmax)};
             hit = alive-flag drop / deaths counter / LOST ('alive_drop'). Lazy per action: the teacher
             continuation first, the student continuation only if the teacher continuation is hit.
             Every continuation stops at its first hit (the outcome alive / death_frame is fixed there;
             cost-saving only, verified against the committed M19 / M25 outcomes before preregistration).
             Full 18-action outcomes per sampled state. K = 0 reference: the audited E17 student's own
             policy from t = 1 for H = 120 frames (hit or not).
  fidelity   fork-vs-fresh spot-check of 12 continuations (4 teacher, 4 E13 student, 4 K = 0) on the
             labelled M33 states: a fresh, normal (multi-threaded) process replays to the state and runs the
             same continuation; it must agree on alive / death_frame / frames / digest_end / digest sequence.

Metrics per stratum (per student and pooled over the 3): f = share of states whose chosen action is
oracle-fatal while >= 1 action is oracle-safe ("truly unjustified"); share with an empty safe set; share
whose teacher label is oracle-fatal (non-empty safe set); raw P(chosen fatal); pre-hit (<= 120 decisions
before a student hit, hit anchor) vs elsewhere; K = 0 hit rate; QA-4 split of chosen-fatal deaths.

Preregistered decision rule (brief M33, pooled over the 3 students):
  TEACHER-DISAGREEMENT (H33 SUPPORTED): f_U <= 0.10.
  REAL-DANGER          (H33 FALSIFIED): f_U >= 0.25 AND f_U >= 2 * f_J.
  otherwise MIXED. Invalid run (fidelity / replay / policy-reproduction mismatch, incomplete strata,
  hard stop hit) -> INDETERMINATE.

Modes: run (orchestration) / rollout / label / fresh (child processes) / precheck / finalize / recompute.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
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
import oracle_lookahead as ol  # noqa: E402
import m19_oracle_horizon as m19  # noqa: E402
import m25_best_of_continuation as m25  # noqa: E402

TASK_ID = 'M33'
PREREGISTRATION = 'T-20261128-129'
CONFIG_NAME = m25.FUTURE_CONFIG            # 'M25_BESTOF_H120'
E17 = 'research/rsi/evidence/e17_ppo_aux_oracle_20261130'
STUDENTS = {
    48500: (f'{E17}/aux_teacher_48500/model.pt', 'd72ca9de8266192d4275c1ffd7a5c2c915f1c1d6f0be2392a463b7219ad11248'),
    48600: (f'{E17}/aux_teacher_48600/model.pt', 'e77cfddb1065d0ddfbefda1a1d7e26e852cb58b8daf1d13aa72add4fe8dcec8f'),
    48700: (f'{E17}/aux_teacher_48700/model.pt', 'ba66eba0a85f5240db4181a2f1f0f13355cf6739419b5b32a13ee28ec9694e40'),
}
STUDENT_TRAIN_SEEDS = tuple(range(47000, 47018))   # union of the three DATASET_CARD.json 'train' lists
SEEDS = (47600, 47601, 47602, 47603)
FALLBACK_SEEDS = (47604, 47605, 47606, 47607)
FALLBACK_MIN_FLAGGED_POOLED = 150
DEV_SEALED = set(range(42152, 42168)) | set(range(43000, 43100))
FORBIDDEN = DEV_SEALED | set(STUDENT_TRAIN_SEEDS)
PIPECHECK_SEED = 42152                     # reproduction of the committed E17 evaluation only (no tuning)
H, K_HOLD, HIT_RULE = m25.H, m25.K_HOLD, m25.HIT_RULE      # 120, 8, 'alive_drop'
K0 = 'k0'
REGRET_THRESHOLD = 5.0                     # idle_audit.REGRET_THRESHOLD
N_U, N_J, N_M = 100, 100, 50
SELECT_SEED = 3333
FIDELITY_SEED = 3334
N_FID_EACH = 4                             # teacher / student / k0
PRECHECK_SEED = 3335
N_PRECHECK_STATES = 6
WORST_PER_STATE = 18 * 2 * H + H           # 4,440 lookahead frames
HARD_STOP = 2_500_000                      # brief: hard stop 2.5M total (incl. engineering checks)
SUPPORTED_MAX_F, REAL_MIN_F, REAL_RATIO = 0.10, 0.25, 2.0
FID_KEYS = ('alive', 'death_frame', 'frames', 'digest_end', 'digest_seq_sha256')
STRATA = ('U', 'J', 'M')


# ------------------------------------------------------------------ pure helpers (tested)
def is_stay(a):
    return int(a) % 9 == 0


def regret(scores, a):
    return max(scores) - scores[int(a)]


def is_flagged(scores, a, threshold=REGRET_THRESHOLD):
    """idle_audit's unjustified-stay rule for one decision."""
    return is_stay(a) and regret(scores, a) > threshold


def vulnerable(r):
    return bool(r['alive']) and not r['invulnerable']


def quantile_edges(values, n_bins=10):
    """Edges e_1..e_{n-1} at the k/n quantiles (nearest-rank on the sorted values)."""
    v = sorted(values)
    if not v:
        raise ValueError('empty')
    return [v[min(len(v) - 1, max(0, math.ceil(k * len(v) / n_bins) - 1))] for k in range(1, n_bins)]


def bin_of(edges, x):
    """Bin 0..len(edges): bin b holds edges[b-1] < x <= edges[b]."""
    return bisect.bisect_left(edges, x)


def matched_sample(u_best, pool, rng, n_target):
    """pool: list of (key, best). Returns (keys, info). Per decile bin of U the same count as U;
    shortfalls are filled from the nearest bins (lower bin first on equal distance)."""
    edges = quantile_edges(u_best)
    nb = len(edges) + 1
    want = [0] * nb
    for b in u_best:
        want[bin_of(edges, b)] += 1
    scale_extra = n_target - len(u_best)          # if U < n_target, J still targets n_target (proportional)
    if scale_extra > 0:
        base = list(want)
        tot = sum(base)
        # largest-remainder apportionment of n_target by U's bin shares
        quota = [n_target * w / tot for w in base]
        want = [int(q) for q in quota]
        rem = n_target - sum(want)
        for b in sorted(range(nb), key=lambda b: (-(quota[b] - int(quota[b])), b))[:rem]:
            want[b] += 1
    by_bin = {b: [] for b in range(nb)}
    for k, best in sorted(pool):
        by_bin[bin_of(edges, best)].append(k)
    chosen, short = [], 0
    for b in range(nb):
        take = min(want[b], len(by_bin[b]))
        pick = rng.sample(by_bin[b], take)
        chosen += pick
        by_bin[b] = sorted(set(by_bin[b]) - set(pick))
        short += want[b] - take
    filled = 0
    if short:
        order = sorted(range(nb), key=lambda b: (min(abs(b - c) for c in range(nb) if want[c]), b))
        for b in order:
            while short and by_bin[b]:
                k = rng.choice(by_bin[b])
                by_bin[b].remove(k)
                chosen.append(k)
                short -= 1
                filled += 1
    return sorted(chosen), {'edges': edges, 'want_per_bin': want, 'filled_from_other_bins': filled,
                            'unfilled': short}


def select_student(rollouts, rng_seed=SELECT_SEED):
    """rollouts: {seed: [step dicts]} of ONE student. Deterministic strata selection (pure)."""
    rng = random.Random(rng_seed)
    flagged, unflagged, moves = [], [], []
    pre = {}
    for seed in sorted(rollouts):
        steps = rollouts[seed]
        ph = ol.pre_hit_indices(steps, anchor='hit')
        for r in steps:
            if not vulnerable(r):
                continue
            key = (seed, r['i'])
            pre[key] = r['i'] in ph
            if is_stay(r['move']):
                (flagged if r['flag'] else unflagged).append((key, r['best']))
            else:
                moves.append(key)
    u_keys = sorted(k for k, _ in flagged)
    u_sel = sorted(rng.sample(u_keys, N_U)) if len(u_keys) > N_U else u_keys
    best = dict(flagged)
    j_sel, j_info = matched_sample([best[k] for k in u_sel], unflagged, rng, N_J)
    m_sel = sorted(rng.sample(sorted(moves), N_M))
    out = []
    for st, keys in (('U', u_sel), ('J', j_sel), ('M', m_sel)):
        out += [{'seed': s, 'i': i, 'stratum': st, 'pre_hit': pre[(s, i)]} for s, i in keys]
    out.sort(key=lambda d: (d['seed'], d['i']))
    return out, {'flagged_stays': len(flagged), 'unflagged_stays': len(unflagged), 'moves': len(moves),
                 'vulnerable': len(flagged) + len(unflagged) + len(moves),
                 'pre_hit_vulnerable': sum(pre.values()), 'U_all_taken': len(u_keys) <= N_U,
                 'J_matching': j_info}


def bestof(o_teacher, o_student):
    """Lazy best-of: o_student is None iff the teacher continuation survived."""
    if o_teacher['alive']:
        return {'alive': True, 'death_frame': None, 'witness': 'teacher'}
    if o_student is None:
        raise ValueError('teacher continuation hit: the student continuation is required')
    b = m25.best_of(o_teacher, o_student)
    return {'alive': b['alive'], 'death_frame': b['death_frame'], 'witness': b['witness']}


def state_metrics(row):
    """Per labelled state: safe set, chosen-fatal, f indicator, teacher-label fatal, oracle label."""
    oc = {int(a): v for a, v in row['outcomes'].items()}
    safe = sorted(a for a in range(18) if oc[a]['alive'])
    sc = row['scores']
    teacher = ol.first_argmax(sc)
    lab, _ = ol.oracle_label(sc, {a: {'alive': oc[a]['alive'], 'death_frame': oc[a]['death_frame']} for a in range(18)})
    chosen = int(row['move'])
    chosen_fatal = chosen not in safe
    return {'safe': safe, 'empty': not safe, 'chosen_fatal': chosen_fatal, 'f': chosen_fatal and bool(safe),
            'teacher': teacher, 'teacher_fatal': bool(safe) and teacher not in safe, 'oracle_label': lab,
            'chosen_death_frame': oc[chosen]['death_frame'] if chosen_fatal else None,
            'k0_hit': not row['k0']['alive'], 'stay_safe_any_move_safe': (not chosen_fatal) and any(
                a in safe for a in range(18) if not is_stay(a))}


def summarize_states(states):
    n = len(states)
    def cnt(k):
        return sum(1 for s in states if s[k])
    nonempty = n - cnt('empty')
    cf = [s for s in states if s['chosen_fatal'] and not s['empty']]
    within = sum(1 for s in cf if s['chosen_death_frame'] is not None and s['chosen_death_frame'] <= K_HOLD)
    return {'states': n, 'f': cnt('f'), 'f_rate': ol.rate(cnt('f'), n),
            'f_rate_nonempty': ol.rate(cnt('f'), nonempty),
            'empty_safe_set': cnt('empty'), 'empty_rate': ol.rate(cnt('empty'), n),
            'chosen_fatal': cnt('chosen_fatal'), 'chosen_fatal_rate': ol.rate(cnt('chosen_fatal'), n),
            'teacher_label_fatal': cnt('teacher_fatal'), 'teacher_label_fatal_rate_nonempty': ol.rate(cnt('teacher_fatal'), nonempty),
            'k0_hit': cnt('k0_hit'), 'k0_hit_rate': ol.rate(cnt('k0_hit'), n),
            'f_chosen_death_within_hold': within, 'f_chosen_death_after_hold': len(cf) - within,
            'mean_safe_set_size': ol.rate(sum(len(s['safe']) for s in states), n),
            'oracle_label_is_stay': sum(1 for s in states if is_stay(s['oracle_label'])),
            'teacher_label_is_stay': sum(1 for s in states if is_stay(s['teacher']))}


def h33_verdict(f_u, f_j, valid):
    if not valid or f_u is None or f_j is None:
        return 'INDETERMINATE'
    if f_u <= SUPPORTED_MAX_F:
        return 'TEACHER-DISAGREEMENT'
    if f_u >= REAL_MIN_F and f_u >= REAL_RATIO * f_j:
        return 'REAL-DANGER'
    return 'MIXED'


def select_fidelity(labels, rng_seed=FIDELITY_SEED):
    """labels: list of label rows (all students). 4 teacher + 4 student continuations + 4 K0."""
    rng = random.Random(rng_seed)
    t = sorted((r['student_id'], r['seed'], r['i'], a) for r in labels for a in range(18))
    s = sorted((r['student_id'], r['seed'], r['i'], int(a)) for r in labels for a, v in r['outcomes'].items()
               if v['student'] is not None)
    k = sorted((r['student_id'], r['seed'], r['i'], K0) for r in labels)
    pick = [('teacher',) + x for x in rng.sample(t, N_FID_EACH)] + [('student',) + x for x in rng.sample(s, N_FID_EACH)] + \
           [('k0',) + x for x in rng.sample(k, N_FID_EACH)]
    return [{'continuation': c, 'student_id': sid, 'seed': seed, 'i': i, 'action': a} for c, sid, seed, i, a in pick]


def fork_value(labels, f):
    r = next(r for r in labels if (r['student_id'], r['seed'], r['i']) == (f['student_id'], f['seed'], f['i']))
    if f['continuation'] == 'k0':
        return r['k0']
    return r['outcomes'][str(f['action'])][f['continuation']]


def top2_margin(scores):
    a, b = sorted(scores, reverse=True)[:2]
    return round(a - b, 4)


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs) if xs else None


# ------------------------------------------------------------------ native helpers
def continuation_early(env, obs, action, deaths0, policy, k_hold=K_HOLD, horizon=H):
    """m25.continuation_policy, stopping at the first hit (alive / death_frame are then fixed)."""
    from native_rl.taisei_ffi import STATUS_RUNNING, STATUS_LOST
    env.cfg.max_frames = env.elapsed + horizon + 1
    digests, death_frame, mind, frames = [], None, ol.min_bullet_distance(obs), 0
    for t in range(1, horizon + 1):
        move = action if t <= k_hold else policy(obs)
        obs, _, term, trunc, info = env.step((int(move), 0))
        frames += 1
        digests.append(int(obs['gameplay_digest']))
        d = ol.min_bullet_distance(obs)
        if d is not None and (mind is None or d < mind):
            mind = d
        if ol.is_hit(obs, info, deaths0, HIT_RULE, STATUS_LOST):
            death_frame = t
            break
        if term or info['status'] != STATUS_RUNNING:
            break
    out = m19.summarize(digests, death_frame, frames, mind, horizon)
    out['ended_before_horizon_without_hit'] = death_frame is None and frames < horizon
    return out


class MaskedArgmaxPolicy:
    """Deterministic masked argmax (skill NONE) of a SkillActorCritic checkpoint, as torch_ppo.evaluate."""

    def __init__(self, path, sha):
        import torch
        from native_rl import torch_ppo
        torch.set_num_threads(1)
        if sha and ol.sha256(path) != sha:
            raise RuntimeError(f'checkpoint sha256 mismatch: {path}')
        self.torch, self.tp = torch, torch_ppo
        self.model, self.meta = torch_ppo.load_policy(str(path), 'cpu')
        if not isinstance(self.model, torch_ppo.SkillActorCritic):
            raise RuntimeError('expected a SkillActorCritic checkpoint')
        self.model.eval()

    def __call__(self, obs):
        from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
        with self.torch.no_grad():
            x = self.torch.as_tensor(self.tp.skill_features(obs), dtype=self.torch.float32).unsqueeze(0)
            logits = self.model(x)[0]
            logits = apply_movement_mask(logits, [movement_action_mask(obs)])
            return int(logits.argmax(dim=1).item())


def fork_one(env, obs, fn):
    """Run fn(env, obs) in a forked child (single-threaded parent); returns (outcome, cpu_s)."""
    ol.assert_single_thread()
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        code = 0
        try:
            os.close(r)
            os.write(w, json.dumps(fn(env, obs)).encode())
        except BaseException as exc:  # noqa: BLE001
            try:
                sys.stderr.write(f'child error: {exc!r}\n')
            finally:
                code = 3
        finally:
            os._exit(code)
    os.close(w)
    _, status, ru = os.wait4(pid, 0)
    with os.fdopen(r, 'rb') as f:
        data = f.read()
    if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0 or not data:
        raise RuntimeError(f'lookahead child failed (status {status})')
    return json.loads(data), ru.ru_utime + ru.ru_stime


def label_state(env, obs, policies):
    """Full 18-action lazy best-of outcomes + K0 audited-student reference at one state."""
    deaths0 = int(obs['deaths'])
    outcomes, frames, cpu = {}, 0, 0.0
    for a in range(18):
        t, c = fork_one(env, obs, lambda e, o, a=a: continuation_early(e, o, a, deaths0, policies['teacher']))
        frames += t['frames']; cpu += c
        s = None
        if not t['alive']:
            s, c = fork_one(env, obs, lambda e, o, a=a: continuation_early(e, o, a, deaths0, policies['student']))
            frames += s['frames']; cpu += c
        b = bestof(t, s)
        outcomes[str(a)] = {'alive': b['alive'], 'death_frame': b['death_frame'], 'witness': b['witness'],
                            'teacher': t, 'student': s}
    k0, c = fork_one(env, obs, lambda e, o: continuation_early(e, o, 0, deaths0, policies['k0'], k_hold=0))
    frames += k0['frames']; cpu += c
    return outcomes, k0, frames, cpu


# ------------------------------------------------------------------ child modes
def _check_seed(seed, allow_pipecheck=False):
    if allow_pipecheck and seed == PIPECHECK_SEED:
        return
    if seed in FORBIDDEN or seed not in SEEDS + FALLBACK_SEEDS:
        sys.exit(f'seed {seed} is not an M33 training seed')


def _student(sid):
    path, sha = STUDENTS[int(sid)]
    return ROOT / path, sha


def cmd_rollout(a):
    import torch
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    from risk_aware_teacher import risk_aware_scores
    _check_seed(a.seed, allow_pipecheck=a.pipecheck)
    torch.set_num_threads(1)
    path, sha = _student(a.student)
    if ol.sha256(path) != sha:
        sys.exit('student checkpoint sha256 mismatch')
    steps = []

    class SpyEnv(torch_ppo.TaiseiEnv):
        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            self._spy = obs
            return obs, info

        def step(self, action):
            obs = self._spy
            p = obs['player']
            sc = [float(v) for v in risk_aware_scores(obs)]
            move = int(action[0])
            out = super().step(action)
            o2, info = out[0], out[4]
            steps.append({'i': len(steps), 'move': move, 'skill': int(action[1]),
                          'alive': bool(obs['skill_state'][0]), 'invulnerable': bool(p[7]),
                          'pre_deaths': int(obs['deaths']), 'post_deaths': int(o2['deaths']),
                          'logical_frame': int(obs['logical_frame']),
                          'scores': [round(v, 4) for v in sc], 'best': round(max(sc), 6),
                          'regret': round(regret(sc, move), 6), 'flag': bool(is_flagged(sc, move)),
                          'teacher': ol.first_argmax(sc), 'digest_after': int(info['digest'])})
            self._spy = o2
            return out

    torch_ppo.TaiseiEnv = SpyEnv
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, **ol.TASK)
    reports = torch_ppo.evaluate(cfg, str(path), episodes=1, seed=a.seed, sampled=False, force_skill_none=True,
                                 movement_mask=True)
    ol.write_gz(a.out, steps)
    ol.write_gz(a.report_out, reports)
    print(json.dumps({'student': a.student, 'seed': a.seed, 'decisions': len(steps),
                      'alive_frames': reports[0]['alive_frames'], 'deaths': reports[0]['deaths']}))


def _policies(k0_student):
    from risk_aware_teacher import risk_aware_action
    pk, shk = _student(k0_student)
    return {'teacher': risk_aware_action, 'student': m25.StudentPolicy(), 'k0': MaskedArgmaxPolicy(pk, shk)}


def cmd_label(a):
    """Replay one rollout single-threaded (digests checked at every decision); label the selected states."""
    from risk_aware_teacher import risk_aware_scores
    steps = ol.read_gz(a.rollout)
    sel = {d['i']: d for d in json.loads(pathlib.Path(a.states).read_text())}
    policies = _policies(a.k0_student)
    check_policy = policies['k0'] if a.check_policy else None
    env = ol.make_env(a)
    obs, _ = env.reset(seed=a.seed)
    threads = ol.thread_count()
    rows, frames, cpu, stopped, policy_checked = [], 0, 0.0, False, 0
    t0 = time.time()
    for r in steps:
        i = r['i']
        if check_policy is not None and r['alive'] is not None:
            if check_policy(obs) != r['move']:
                raise RuntimeError(f'audited student does not reproduce the pass-1 move at {i}')
            policy_checked += 1
        if i in sel and not stopped:
            if frames + WORST_PER_STATE > a.cap:
                stopped = True
            else:
                sc = risk_aware_scores(obs)
                if [round(float(v), 4) for v in sc] != r['scores']:
                    raise RuntimeError(f'teacher scores differ from pass 1 at {i}')
                oc, k0, fr, c = label_state(env, obs, policies)
                frames += fr; cpu += c
                rows.append({'student_id': int(a.k0_student), 'seed': a.seed, 'i': i, 'stratum': sel[i]['stratum'],
                             'pre_hit': sel[i]['pre_hit'], 'scores': r['scores'], 'move': r['move'],
                             'flag': r.get('flag'), 'regret': r.get('regret'), 'best': r.get('best'),
                             'outcomes': oc, 'k0': k0, 'lookahead_frames': fr})
        obs, _, _, _, info = env.step((r['move'], r['skill']))
        if int(info['digest']) != r['digest_after']:
            raise RuntimeError(f'parent disturbed / replay mismatch: digest after decision {i}')
    ol.write_gz(a.out, rows)
    pathlib.Path(a.meta_out).write_text(json.dumps({
        'student_id': int(a.k0_student), 'seed': a.seed, 'replayed_decisions': len(steps), 'lookahead_frames': frames,
        'selected': len(sel), 'labelled': len(rows), 'cap': a.cap, 'cap_hit': stopped,
        'digests_match_pass1': True, 'policy_reproduced_decisions': policy_checked,
        'threads_at_start': threads, 'threads_after_policy_load': ol.thread_count(),
        'child_cpu_s': round(cpu, 2), 'wall_s': round(time.time() - t0, 1)}, sort_keys=True))
    print(json.dumps({'student': a.k0_student, 'seed': a.seed, 'labelled': len(rows), 'lookahead_frames': frames,
                      'cap_hit': stopped}))


def cmd_fresh(a):
    """Fresh normal process: replay to (seed, i) and run one continuation (fidelity reference)."""
    steps = ol.read_gz(a.rollout)
    pol = _policies(a.k0_student)
    env = ol.make_env(a)
    obs = ol.replay_to(env, a.seed, steps, a.index)
    d0 = int(obs['deaths'])
    if a.continuation == 'k0':
        out = continuation_early(env, obs, 0, d0, pol['k0'], k_hold=0)
    else:
        out = continuation_early(env, obs, int(a.action), d0, pol[a.continuation])
    out.update({'seed': a.seed, 'i': a.index, 'continuation': a.continuation, 'action': a.action})
    with open(a.out, 'x', encoding='utf-8') as f:
        f.write(json.dumps(out, sort_keys=True))
        f.flush()
        os.fsync(f.fileno())
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)  # as oracle_lookahead.cmd_fidelity: skip the racy multi-threaded native teardown


# ------------------------------------------------------------------ orchestration helpers
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def check_seed_lists():
    for sid, (path, _) in STUDENTS.items():
        card = json.loads((ROOT / pathlib.Path(path).parent / 'DATASET_CARD.json').read_text())
        tr = set(card['game_seeds']['train'])
        if not tr <= set(STUDENT_TRAIN_SEEDS):
            raise RuntimeError(f'{sid}: training seeds outside the declared list')
        if tr & set(SEEDS + FALLBACK_SEEDS):
            raise RuntimeError(f'{sid}: M33 seeds overlap its training seeds')
    if set(SEEDS + FALLBACK_SEEDS) & FORBIDDEN:
        raise RuntimeError('M33 seeds overlap forbidden seeds')
    return True


def run_fidelity(out, labels, a, rollout_path):
    fsel = select_fidelity(labels)
    (out / 'fidelity_selection.json').write_text(json.dumps(fsel, indent=1, sort_keys=True))
    fdir = out / 'fidelity'
    fdir.mkdir(exist_ok=True)
    rows, dec = [], 0
    for f in fsel:
        name = f"{f['student_id']}_{f['seed']}_{f['i']}_{f['continuation']}{f['action']}"
        fo = fdir / f'{name}.fresh.json'
        p = subprocess.run([sys.executable, __file__, 'fresh', '--rollout', str(rollout_path(f['student_id'], f['seed'])),
                            '--seed', str(f['seed']), '--index', str(f['i']), '--continuation', f['continuation'],
                            '--action', str(f['action']), '--k0-student', str(f['student_id']), '--out', str(fo)] + _lib(a),
                           capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f'fresh job {name} failed: {p.stderr[-1500:]}')
        fr = json.loads(fo.read_text())
        fk = fork_value(labels, f)
        dec += f['i'] + fr['frames']
        rows.append({**f, 'match': all(fk[k] == fr[k] for k in FID_KEYS),
                     'fork': {k: fk[k] for k in FID_KEYS}, 'fresh': {k: fr[k] for k in FID_KEYS}})
    res = {'pairs': len(rows), 'pass': len(rows) == 3 * N_FID_EACH and all(r['match'] for r in rows),
           'decisions': dec, 'rows': rows}
    (out / 'fidelity.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    return res


def cmd_precheck(a):
    """Before preregistration (engineering): (1) identity of this module's lazy early-stop continuations with
    the committed M19 (teacher) / M25 (E13 student) H = 120 outcomes on N_PRECHECK_STATES M16 audit states
    (alive + death_frame for all 18 actions; student outcome compared where it was evaluated);
    (2) 12 fork-vs-fresh pairs (4 teacher, 4 student, 4 K0 with E17 aux_teacher_48700) on those states;
    (3) pipeline check: pass-1 rollout code reproduces the committed E17 evaluation on dev seed 42152
    (alive frames, full movement-action sequence and the gate's flag count) for all three students."""
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    meta = {'jobs': []}
    ref16 = ROOT / m25.REF16
    audit = m25.audit_rows()
    rng = random.Random(PRECHECK_SEED)
    pick = sorted(rng.sample(sorted((d['seed'], d['i']) for d in audit), N_PRECHECK_STATES))
    t19 = {(r['seed'], r['i']): r['outcomes_h120'] for s in ol.TRAIN_SEEDS
           for r in ol.read_gz(ROOT / m25.REF19 / f'labels/{s}.h120.jsonl.gz')}
    m25lab = {(r['seed'], r['i']): r['student_h120'] for s in ol.TRAIN_SEEDS
              for r in ol.read_gz(ROOT / 'research/rsi/evidence/m25_best_of_continuation_20261130' /
                                  f'labels/{s}.student_h120.jsonl.gz')}
    (out / 'labels').mkdir()
    sid = 48700
    jobs = []
    for seed in sorted({s for s, _ in pick}):
        st = [{'i': i, 'stratum': 'precheck', 'pre_hit': None} for s, i in pick if s == seed]
        sp = out / f'labels/{seed}.states.json'
        sp.write_text(json.dumps(st))
        jobs.append((f'precheck_label_{seed}', [sys.executable, __file__, 'label', '--rollout', str(ref16 / f'rollouts/{seed}.steps.jsonl.gz'),
                     '--seed', str(seed), '--states', str(sp), '--k0-student', str(sid), '--cap', str(10 ** 9),
                     '--out', str(out / f'labels/{seed}.labels.jsonl.gz'), '--meta-out', str(out / f'labels/{seed}.meta.json')] + _lib(a)))
    ol.run_jobs(jobs, os.cpu_count() or 1, meta, extra_env=ol.label_env(a))
    labels = [r for seed in sorted({s for s, _ in pick}) for r in ol.read_gz(out / f'labels/{seed}.labels.jsonl.gz')]
    ident = []
    for r in labels:
        key = (r['seed'], r['i'])
        bad = []
        for act in range(18):
            o = r['outcomes'][str(act)]
            t = t19[key][str(act)]
            if (o['teacher']['alive'], o['teacher']['death_frame']) != (t['alive'], t['death_frame']):
                bad.append(f'teacher{act}')
            if o['student'] is not None:
                s = m25lab[key][str(act)]
                if (o['student']['alive'], o['student']['death_frame']) != (s['alive'], s['death_frame']):
                    bad.append(f'student{act}')
        ident.append({'seed': key[0], 'i': key[1], 'student_outcomes_compared': sum(r['outcomes'][str(x)]['student'] is not None for x in range(18)),
                      'mismatches': bad})
    roll = lambda sid_, seed: ref16 / f'rollouts/{seed}.steps.jsonl.gz'  # noqa: E731
    fid = run_fidelity(out, labels, a, roll)
    # pipeline check on the committed E17 evaluation (dev seed 42152; reproduction only)
    pc = []
    (out / 'pipecheck').mkdir()
    jobs = [(f'pipecheck_{s}', [sys.executable, __file__, 'rollout', '--student', str(s), '--seed', str(PIPECHECK_SEED), '--pipecheck',
                                '--out', str(out / f'pipecheck/{s}.steps.jsonl.gz'),
                                '--report-out', str(out / f'pipecheck/{s}.report.jsonl.gz')] + _lib(a)) for s in STUDENTS]
    ol.run_jobs(jobs, os.cpu_count() or 1, meta)
    import idle_audit
    import e12_ppo_warmstart as e12
    for s in STUDENTS:
        steps = ol.read_gz(out / f'pipecheck/{s}.steps.jsonl.gz')
        rep = ol.read_gz(out / f'pipecheck/{s}.report.jsonl.gz')[0]
        ref_dir = ROOT / pathlib.Path(STUDENTS[s][0]).parent
        tr = ol.read_gz(ref_dir / f'eval_{PIPECHECK_SEED}.trace.jsonl.gz')
        rr = ol.read_gz(ref_dir / f'eval_{PIPECHECK_SEED}.report.jsonl.gz')[0]
        gate = idle_audit.analyze([e12.expand_row(r) for r in tr])
        mine = sum(1 for r in steps if vulnerable(r) and r['flag'])
        pc.append({'student': s, 'alive_frames': rep['alive_frames'], 'committed_alive_frames': rr['alive_frames'],
                   'decisions': len(steps), 'committed_decisions': len(tr),
                   'moves_identical': [r['move'] for r in steps] == [int(x['movement_action']) for x in tr],
                   'flagged_vulnerable_stays': mine, 'gate_unjustified_count': gate['counts']['unjustified_stay'],
                   'pass': rep['alive_frames'] == rr['alive_frames'] and [r['move'] for r in steps] == [int(x['movement_action']) for x in tr]
                   and mine == gate['counts']['unjustified_stay']})
    lmeta = [json.loads((out / f'labels/{s}.meta.json').read_text()) for s in sorted({s for s, _ in pick})]
    decisions = {'precheck_replay': sum(m['replayed_decisions'] for m in lmeta),
                 'precheck_lookahead': sum(m['lookahead_frames'] for m in lmeta),
                 'precheck_fidelity': fid['decisions'],
                 'pipecheck': sum(r['decisions'] for r in pc)}
    decisions['total'] = sum(decisions.values())
    res = {'identity': {'states': len(ident), 'rows': ident, 'pass': len(ident) == N_PRECHECK_STATES and all(not r['mismatches'] for r in ident)},
           'fidelity': {k: fid[k] for k in ('pairs', 'pass', 'decisions')},
           'pipecheck': {'rows': pc, 'pass': all(r['pass'] for r in pc)},
           'threads': [[m['threads_at_start'], m['threads_after_policy_load']] for m in lmeta],
           'decisions': decisions, 'jobs': meta['jobs']}
    res['pass'] = res['identity']['pass'] and fid['pass'] and res['pipecheck']['pass'] and all(t == [1, 1] for t in res['threads'])
    (out / 'precheck.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    ol.write_manifest(out)
    print(json.dumps({'pass': res['pass'], 'identity': res['identity']['pass'], 'fidelity': fid['pass'],
                      'pipecheck': res['pipecheck']['pass'], 'decisions': decisions}))
    return 0 if res['pass'] else 1


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)       # may already hold checks/ (precheck, before preregistration)
    for d in ('rollouts', 'labels', 'selection'):
        (out / d).mkdir()                        # fails if a previous run exists
    check_seed_lists()
    pre = json.loads(pathlib.Path(a.precheck).read_text())
    if not pre['pass']:
        sys.exit('precheck did not pass')
    meta = {'provenance': provenance(a), 'jobs': [], 'nproc': os.cpu_count(), 'precheck_decisions': pre['decisions']['total'],
            'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'seeds': list(SEEDS)}
    try:
        seeds = list(SEEDS)
        def rollouts(seed_list):
            ol.run_jobs([(f'rollout_{s}_{seed}', [sys.executable, __file__, 'rollout', '--student', str(s), '--seed', str(seed),
                          '--out', str(out / f'rollouts/{s}_{seed}.steps.jsonl.gz'),
                          '--report-out', str(out / f'rollouts/{s}_{seed}.report.jsonl.gz')] + _lib(a))
                         for s in STUDENTS for seed in seed_list], os.cpu_count() or 1, meta)
        rollouts(seeds)
        flagged = sum(sum(1 for r in ol.read_gz(out / f'rollouts/{s}_{seed}.steps.jsonl.gz') if vulnerable(r) and r['flag'])
                      for s in STUDENTS for seed in seeds)
        meta['flagged_pooled_initial'] = flagged
        if flagged < FALLBACK_MIN_FLAGGED_POOLED:
            rollouts(FALLBACK_SEEDS)
            seeds += list(FALLBACK_SEEDS)
            meta['fallback_seeds_used'] = True
        meta['seeds'] = seeds
        sel_all = {}
        for s in STUDENTS:
            ro = {seed: ol.read_gz(out / f'rollouts/{s}_{seed}.steps.jsonl.gz') for seed in seeds}
            sel, info = select_student(ro)
            sel_all[s] = sel
            (out / f'selection/{s}.json').write_text(json.dumps({'states': sel, 'info': info}, indent=1, sort_keys=True))
        rollout_dec = sum(len(ol.read_gz(out / f'rollouts/{s}_{seed}.steps.jsonl.gz')) for s in STUDENTS for seed in seeds)
        fid_worst = 3 * N_FID_EACH * (10_000 + 2 * H)
        look_budget = HARD_STOP - pre['decisions']['total'] - 2 * rollout_dec - fid_worst
        cap_per_student = look_budget // len(STUDENTS)
        meta['budget'] = {'hard_stop': HARD_STOP, 'precheck': pre['decisions']['total'], 'rollouts': rollout_dec,
                          'replays': rollout_dec, 'fidelity_worst': fid_worst, 'lookahead_budget': look_budget,
                          'cap_per_student': cap_per_student}
        # one lane per student (3 in parallel); its seed jobs run in order, each gets the student's remaining cap
        import threading
        errors = []

        def lane(s):
            try:
                left = cap_per_student
                for seed in seeds:
                    st = [d for d in sel_all[s] if d['seed'] == seed]
                    sp = out / f'selection/{s}_{seed}.states.json'
                    sp.write_text(json.dumps(st))
                    m = {'jobs': []}
                    ol.run_jobs([(f'label_{s}_{seed}', [sys.executable, __file__, 'label', '--rollout',
                                  str(out / f'rollouts/{s}_{seed}.steps.jsonl.gz'), '--seed', str(seed), '--states', str(sp),
                                  '--k0-student', str(s), '--check-policy', '--cap', str(left),
                                  '--out', str(out / f'labels/{s}_{seed}.labels.jsonl.gz'),
                                  '--meta-out', str(out / f'labels/{s}_{seed}.meta.json')] + _lib(a))], 1, m,
                                extra_env=ol.label_env(a))
                    meta['jobs'] += m['jobs']
                    left -= json.loads((out / f'labels/{s}_{seed}.meta.json').read_text())['lookahead_frames']
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))
        th = [threading.Thread(target=lane, args=(s,)) for s in STUDENTS]
        for t in th:
            t.start()
        for t in th:
            t.join()
        if errors:
            raise RuntimeError('; '.join(errors))
        labels = load_labels(out, seeds)
        run_fidelity(out, labels, a, lambda sid, seed: out / f'rollouts/{sid}_{seed}.steps.jsonl.gz')
        meta['status'] = 'completed'
    except Exception as exc:  # noqa: BLE001
        meta['status'] = 'failed'
        meta['error'] = repr(exc)
        raise
    finally:
        meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        (out / 'jobs.json').write_text(json.dumps(meta, indent=1, sort_keys=True))
    finalize(out)


def provenance(a):
    p = m19.provenance(a)
    import torch
    p.update({'torch': torch.__version__, 'continuation_student': m25.STUDENT_CKPT, 'continuation_student_sha256': m25.STUDENT_SHA256,
              'audited_students': {str(k): {'path': v[0], 'sha256': v[1]} for k, v in STUDENTS.items()},
              'nothreads_shim_sha256': ol.sha256(a.nothreads_shim)})
    return p


def load_labels(out, seeds):
    return [r for s in STUDENTS for seed in seeds for r in ol.read_gz(out / f'labels/{s}_{seed}.labels.jsonl.gz')]


# ------------------------------------------------------------------ finalize
def finalize(out, write=True):
    out = pathlib.Path(out)
    meta = json.loads((out / 'jobs.json').read_text())
    seeds = meta['seeds']
    labels = load_labels(out, seeds)
    lmeta = {(s, seed): json.loads((out / f'labels/{s}_{seed}.meta.json').read_text()) for s in STUDENTS for seed in seeds}
    selections = {s: json.loads((out / f'selection/{s}.json').read_text()) for s in STUDENTS}
    # selection must reproduce from the committed rollouts
    sel_ok = True
    for s in STUDENTS:
        ro = {seed: ol.read_gz(out / f'rollouts/{s}_{seed}.steps.jsonl.gz') for seed in seeds}
        sel, info = select_student(ro)
        sel_ok &= sel == selections[s]['states'] and json.loads(json.dumps(info)) == selections[s]['info']
    fid = json.loads((out / 'fidelity.json').read_text())
    fid_ok = fid['pass'] and select_fidelity(labels) == json.loads((out / 'fidelity_selection.json').read_text())
    complete = all(len(labels_for(labels, s)) == len(selections[s]['states']) for s in STUDENTS) and \
        not any(m['cap_hit'] for m in lmeta.values())
    strata_full = all(sum(d['stratum'] == 'J' for d in selections[s]['states']) == N_J and
                      sum(d['stratum'] == 'M' for d in selections[s]['states']) == N_M for s in STUDENTS)
    single = all(m['threads_at_start'] == 1 and m['threads_after_policy_load'] == 1 for m in lmeta.values())
    policy_ok = all(m['policy_reproduced_decisions'] == m['replayed_decisions'] for m in lmeta.values())
    valid = bool(sel_ok and fid_ok and complete and strata_full and single and policy_ok and meta.get('status') == 'completed')
    states = []
    for r in labels:
        sm = state_metrics(r)
        states.append({'student_id': r['student_id'], 'seed': r['seed'], 'i': r['i'], 'stratum': r['stratum'],
                       'pre_hit': r['pre_hit'], 'move': r['move'], 'regret': r['regret'], 'best': r['best'],
                       'top2_margin': top2_margin(r['scores']), **sm,
                       'safe_by_teacher_cont': sorted(a for a in range(18) if r['outcomes'][str(a)]['teacher']['alive']),
                       'witness_student_only': sorted(a for a in range(18) if r['outcomes'][str(a)]['witness'] == 'student')})
    per = {}
    for s in [*STUDENTS, 'pooled']:
        sub = [x for x in states if s == 'pooled' or x['student_id'] == s]
        per[str(s)] = {}
        for st in STRATA:
            ss = [x for x in sub if x['stratum'] == st]
            per[str(s)][st] = {'all': summarize_states(ss),
                               'pre_hit': summarize_states([x for x in ss if x['pre_hit']]),
                               'elsewhere': summarize_states([x for x in ss if not x['pre_hit']])}
    pooled = per['pooled']
    f_u, f_j = pooled['U']['all']['f_rate'], pooled['J']['all']['f_rate']
    verdict = h33_verdict(f_u, f_j, valid)
    rollout_rows = {(s, seed): ol.read_gz(out / f'rollouts/{s}_{seed}.steps.jsonl.gz') for s in STUDENTS for seed in seeds}
    reports = {(s, seed): ol.read_gz(out / f'rollouts/{s}_{seed}.report.jsonl.gz')[0] for s in STUDENTS for seed in seeds}
    rollout_summary = {str(s): {'per_seed': {str(seed): {'decisions': len(rollout_rows[(s, seed)]),
                                                         'alive_frames': reports[(s, seed)]['alive_frames'],
                                                         'deaths': reports[(s, seed)]['deaths']} for seed in seeds},
                                'pool': selections[s]['info']} for s in STUDENTS}
    for s in STUDENTS:
        v = [r for seed in seeds for r in rollout_rows[(s, seed)] if vulnerable(r)]
        rollout_summary[str(s)]['gate_rates_on_these_seeds'] = {
            'vulnerable': len(v), 'stay_rate': ol.rate(sum(is_stay(r['move']) for r in v), len(v)),
            'unjustified_stay_rate': ol.rate(sum(r['flag'] for r in v), len(v)),
            'teacher_shadow_stay_rate': ol.rate(sum(is_stay(r['teacher']) for r in v), len(v))}
    decisions = {'precheck': meta['precheck_decisions'],
                 'rollouts': sum(len(v) for v in rollout_rows.values()),
                 'replays': sum(m['replayed_decisions'] for m in lmeta.values()),
                 'lookahead': sum(m['lookahead_frames'] for m in lmeta.values()),
                 'fidelity': fid['decisions']}
    decisions['total'] = sum(decisions.values())
    # population-weighted estimate of the share of ALL flagged stays that are truly unjustified (report only)
    est = {}
    for s in STUDENTS:
        u = per[str(s)]['U']['all']
        est[str(s)] = {'flagged_pool': selections[s]['info']['flagged_stays'], 'f_U': u['f_rate']}
    result = {
        'task': TASK_ID, 'preregistration': PREREGISTRATION, 'oracle': CONFIG_NAME,
        'config': {'H': H, 'K_hold': K_HOLD, 'hit_rule': HIT_RULE, 'continuations': ['E2 teacher (risk_aware_action)',
                   f'E13 ORACLE-48500 student {m25.STUDENT_SHA256[:12]} (masked argmax)'], 'lazy': 'teacher first; student iff teacher hit',
                   'early_stop_at_hit': True, 'k0': 'audited E17 student policy from t = 1', 'regret_threshold': REGRET_THRESHOLD,
                   'strata': {'U': N_U, 'J': N_J, 'M': N_M}, 'select_seed': SELECT_SEED, 'fidelity_seed': FIDELITY_SEED,
                   'seeds': seeds, 'students': {str(k): v[1] for k, v in STUDENTS.items()}, 'hard_stop': HARD_STOP},
        'validity': {'selection_reproduces': sel_ok, 'fidelity_pass': fid_ok, 'fidelity_pairs': fid['pairs'],
                     'complete': complete, 'strata_full': strata_full, 'single_thread_forks': single,
                     'policy_reproduced_every_decision': policy_ok, 'run_status': meta.get('status'), 'valid': valid},
        'h33': {'verdict': verdict, 'f_U_pooled': f_u, 'f_J_pooled': f_j,
                'rule': 'TEACHER-DISAGREEMENT if f_U <= 0.10; REAL-DANGER if f_U >= 0.25 and f_U >= 2 f_J; else MIXED',
                'hypothesis_H33': {'TEACHER-DISAGREEMENT': 'SUPPORTED', 'REAL-DANGER': 'FALSIFIED'}.get(verdict, verdict)},
        'per_student': per, 'flag_precision': {str(s): {'P_chosen_fatal_given_U': per[str(s)]['U']['all']['chosen_fatal_rate'],
                                                        'P_chosen_fatal_given_J': per[str(s)]['J']['all']['chosen_fatal_rate'],
                                                        'P_chosen_fatal_given_M': per[str(s)]['M']['all']['chosen_fatal_rate']}
                                               for s in [*STUDENTS, 'pooled']},
        'rollouts': rollout_summary, 'f_U_by_student': est,
        'decisions': decisions, 'budget': meta.get('budget'), 'fallback_seeds_used': bool(meta.get('fallback_seeds_used')),
        'sealed_final_seeds_used': 0, 'dev_eval_seeds_used_in_run': 0,
    }
    card = dataset_card(states, result)
    if write:
        (out / 'result.json').write_text(json.dumps(result, indent=1, sort_keys=True) + '\n')
        (out / 'oracle_states.jsonl.gz').unlink(missing_ok=True)
        ol.write_gz(out / 'oracle_states.jsonl.gz', states)
        (out / 'DATASET_CARD.json').write_text(json.dumps(card, indent=1, sort_keys=True) + '\n')
        ol.write_manifest(out)
    return result, states, card


def labels_for(labels, s):
    return [r for r in labels if r['student_id'] == s]


def dataset_card(states, result):
    hist = [0] * 18
    for s in states:
        hist[s['oracle_label']] += 1
    ne = [s for s in states if not s['empty']]
    return {
        'name': 'm33_stay_oracle_audit', 'file': 'oracle_states.jsonl.gz', 'task': TASK_ID,
        'source_policy': 'E17 AUX-TEACHER students 48500/48600/48700 (deterministic masked argmax, skills NONE); '
                         f'labels: simulator lookahead oracle {CONFIG_NAME} (K = 8 hold, H = 120, best of E2 teacher / '
                         'E13 ORACLE-48500 student continuations, lazy, stop at first hit) + K = 0 audited-student reference',
        'source_checkpoint_sha256': {str(k): v[1] for k, v in STUDENTS.items()},
        'continuation_checkpoint_sha256': m25.STUDENT_SHA256,
        'game_seeds': {'train': result['config']['seeds'], 'dev_eval_used': [], 'sealed_used': []},
        'episodes': len(STUDENTS) * len(result['config']['seeds']), 'states': len(states),
        'strata': {st: sum(s['stratum'] == st for s in states) for st in STRATA},
        'student_action_stay_share': ol.rate(sum(is_stay(s['move']) for s in states), len(states)),
        'oracle_action_histogram': hist,
        'oracle_stay_share': ol.rate(sum(is_stay(s['oracle_label']) for s in states), len(states)),
        'near_tie_share_teacher_top2_lt_1': ol.rate(sum(s['top2_margin'] < 1 for s in states), len(states)),
        'share_within_120_decisions_before_hit_of_labelling_policy': ol.rate(sum(bool(s['pre_hit']) for s in states), len(states)),
        'oracle_fatal_label_rate_teacher': ol.rate(sum(s['teacher_fatal'] for s in ne), len(ne)),
        'oracle_fatal_label_rate_student_choice': ol.rate(sum(s['chosen_fatal'] for s in ne), len(ne)),
        'oracle_fatal_sample_size': len(ne),
        'known_defects': [
            'Stratified sample (per student up to 100 flagged stays, 100 matched non-flagged stays, 50 moves): '
            'rates are not population rates.',
            '"Safe" = the teacher or the E13 ORACLE-48500 continuation survives H = 120 after the 8-frame hold; safe sets '
            'are lower bounds of true survivability, "fatal" is not proven fatal.',
            'Horizon 120 frames: later deaths are not seen. A continuation that ends before H without a hit counts as not alive.',
            m19.HOLD_CAVEAT,
            'Teacher scores: E2 geometry (QA-10: collision radius 6 px + full axis).',
            'Continuations stop at the first hit (alive/death_frame exact; frames/digests of fatal outcomes cover the '
            'prefix to the hit only).',
        ],
    }


def cmd_recompute(a):
    out = pathlib.Path(a.out_dir)
    result, states, card = finalize(out, write=False)
    ok = (json.loads(json.dumps(result)) == json.loads((out / 'result.json').read_text())
          and json.loads(json.dumps(states)) == ol.read_gz(out / 'oracle_states.jsonl.gz')
          and json.loads(json.dumps(card)) == json.loads((out / 'DATASET_CARD.json').read_text()))
    bad = [l for l in (out / 'SHA256SUMS').read_text().splitlines()
           if ol.sha256(out / l.split('  ', 1)[1]) != l.split('  ', 1)[0]]
    print(json.dumps({'recompute_identical': ok, 'manifest_mismatches': bad, 'h33': result['h33']['verdict']}))
    return 0 if ok and not bad else 1


def main(argv=None):
    p0 = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sp = p0.add_subparsers(dest='cmd', required=True)

    def lib(p):
        p.add_argument('--library', required=True)
        p.add_argument('--resource-path')
    p = sp.add_parser('run'); lib(p); p.add_argument('--out-dir', required=True)
    p.add_argument('--nothreads-shim', required=True); p.add_argument('--precheck', required=True)
    p = sp.add_parser('precheck'); lib(p); p.add_argument('--out-dir', required=True)
    p.add_argument('--nothreads-shim', required=True)
    p = sp.add_parser('rollout'); lib(p); p.add_argument('--student', type=int, required=True)
    p.add_argument('--seed', type=int, required=True); p.add_argument('--pipecheck', action='store_true')
    p.add_argument('--out', required=True); p.add_argument('--report-out', required=True)
    p = sp.add_parser('label'); lib(p); p.add_argument('--rollout', required=True)
    p.add_argument('--seed', type=int, required=True); p.add_argument('--states', required=True)
    p.add_argument('--k0-student', type=int, required=True); p.add_argument('--check-policy', action='store_true')
    p.add_argument('--cap', type=int, required=True)
    p.add_argument('--out', required=True); p.add_argument('--meta-out', required=True)
    p = sp.add_parser('fresh'); lib(p); p.add_argument('--rollout', required=True)
    p.add_argument('--seed', type=int, required=True); p.add_argument('--index', type=int, required=True)
    p.add_argument('--continuation', choices=('teacher', 'student', 'k0'), required=True)
    p.add_argument('--action', required=True); p.add_argument('--k0-student', type=int, required=True)
    p.add_argument('--out', required=True)
    p = sp.add_parser('finalize'); p.add_argument('--out-dir', required=True)
    p = sp.add_parser('recompute'); p.add_argument('--out-dir', required=True)
    a = p0.parse_args(argv)
    if getattr(a, 'seed', None) is not None:
        if a.cmd == 'rollout':
            _check_seed(a.seed, allow_pipecheck=a.pipecheck)
        elif a.seed in DEV_SEALED:
            sys.exit('dev/sealed seed: label/fresh modes run on training seeds only')
    if a.cmd == 'finalize':
        finalize(a.out_dir)
        return 0
    return {'run': cmd_run, 'precheck': cmd_precheck, 'rollout': cmd_rollout, 'label': cmd_label, 'fresh': cmd_fresh,
            'recompute': cmd_recompute}[a.cmd](a) or 0


if __name__ == '__main__':
    sys.exit(main())
