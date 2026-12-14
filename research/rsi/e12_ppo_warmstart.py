#!/usr/bin/env python3
"""M12 / E12: PPO v2.1 warm-started from the E8 DAgger students with a decaying KL anchor.
(claude/taisei-rsi-worker-brief-20261129-e.md, task M12; standing strategy claude/taisei-rsi-strategy-ppo-v2.md)

Preregistration: ledger T-20261128-86. Rebuilt simulator (public Taisei 5668c41b + patch), Stage 1 Easy
(stage 1, difficulty 1), Reimu A, 1-frame actions, 10k-frame episode cap, no skills.

H12: PPO fine-tuning from the E8 DAgger students, with a decaying KL anchor, survives longer than its parent
and freezes less (PPO can improve on imitation).

Children (one per E8 parent 48500 / 48600 / 48700; torch seed = parent id):
  init-from the E8 child.pt (sha256 checked), fresh Adam lr 1e-4, SkillActorCritic (skills forced NONE),
  reward v2.1: survival +1, death -300, Bomb -100, potential shaping w = 250 with S = 29.4489 (M10, T-81),
  conditional stay penalty -3.0 (stay while max - score[stay] > 5), x0.01; gamma 0.999 (= shaping gamma),
  GAE lambda 0.95, entropy 0.01, the wall mask (ppo_v2, margin 12) in rollout and update,
  critic warm-up 20,000 decisions (value head only; rollouts start every 512 decisions, so the
  warm-up ends at the first rollout starting at >= 20,000, i.e. 20,480), then PPO to 80,000 total,
  KL(pi || parent) anchor decayed linearly 0.1 -> 0.01 over the post-warm-up decisions,
  training game seeds 47000 + k (cycled in 47000-47999).
  Fallback (brief): if the critic's explained variance on the first post-warm-up rollout is < 0.2, the
  warm-up and the budget are extended once by 20,000 decisions (recorded in train.jsonl before any
  evaluation; torch_ppo.train critic_warmup_extend).
Evaluation: deterministic argmax, skills NONE, no noise, the wall mask ON, risk scores in the trace,
  16 dev seeds 42152-42167.
Report-only references (not in the verdict): each E8 parent re-evaluated (a) unmasked exactly as T-73
  (pipeline check: per-seed alive frames must equal T-73) and (b) with the wall mask (mask-only control),
  both with risk-score traces, for the freeze metrics and the secondary outcome.

Preregistered criteria (brief -e, unchanged). Parent means = T-73 16-seed means 5173.75 / 5547.0625 / 5392.3125.
  FALSIFIED  mean over the 3 pairs of (child - parent) / parent < +0.03, OR any child < 0.9 * parent.
  SUPPORTED  all 3 children >= their parent AND mean of child means >= 5900 AND every child PASSES
             FREEZE gate v2 (idle_audit.analyze_v2, mask on) AND Bombs = 0 (all child episodes).
  otherwise INDETERMINATE; any incomplete child (failed/timeout job, budget skip) -> INDETERMINATE.
  Secondary (preregistered, report only): unjustified-stay rate child vs its parent (unmasked re-eval).
Budget: <= 250,000 decisions per candidate incl. failed attempts (80k training (+20k if the fallback
  fires) + 16 episodes <= 10k each); every job <= 60 min (timeout = failure, not evidence).
  Independent jobs run in up to nproc parallel processes (strategy §7); the decision budget is unchanged.

Modes: run (parent) / train / episode (children) / finalize / recompute (pure) / backfill (gate v2 on
committed M10 and E11 traces, information only).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import hashlib
import json
import math
import os
import pathlib
import platform
import subprocess
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import e8a_imitation_gap as e8a  # noqa: E402
import idle_audit  # noqa: E402
import survival_dodge_audit  # noqa: E402

PREREGISTRATION = 'T-20261128-86'
TASK_ID = 'M12'
STAGE, EASY = 1, 1
PARENTS = [48500, 48600, 48700]
E8_DIR = 'research/rsi/evidence/e8_dagger_finetune_20261129'
E8_CHILDREN = {
    48500: 'c483c4eafc4bec28e23503205a0c2b02101b07ee4f8d7ace44694cec3d8477da',
    48600: 'bdd4270578e97a2a2317169517b10423e20d936ac0931dcad13aee1d88e53ee9',
    48700: '3a0725a1325a82ee5f9bd64d95b801ef9a9b9a5526451b0d7e528b525c523480',
}
PARENT_MEANS_T73 = {48500: 5173.75, 48600: 5547.0625, 48700: 5392.3125}
TEACHER_ARM = 'e2_risk_teacher'
TEACHER_FILE = 'research/rsi/evidence/e7_dagger_a3_baselines_20261127.json'
EVAL_SEEDS = list(range(42152, 42168))
SEALED = set(range(43000, 43100))
MECH_PARENT, MECH_SEEDS = 48700, [42152, 42153, 42154]
GAME_SEED_BASE = 47000
S = 29.4489
W = 250.0
STAY_PENALTY = -3.0
GAMMA = 0.999
LR = 1e-4
ENTROPY = 0.01
KL_ANCHOR = (0.1, 0.01)
WARMUP = 20_000
TRAIN_DECISIONS = 80_000
WARMUP_EXTEND = (0.2, 20_000)
ROLLOUT = 512
CAP = 250_000
MAX_EPISODE = 10_000
JOB_TIMEOUT_S = 3600
SHAPING_FLAG = 0.25
SUPPORT_MEAN, FALSIFY_REL, REGRESS = 5900.0, 0.03, 0.9
ENV_V21 = dict(reward_version='v2', shaping_scale=S, shaping_weight=W, shaping_gamma=GAMMA,
               stay_penalty=STAY_PENALTY)
# candidate kind -> (movement mask at evaluation, trained?)
KINDS = {'child': (True, True), 'parent': (False, False), 'parent_masked': (True, False)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_gz(path, rows):
    with gzip.GzipFile(path, 'wb', mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r) + '\n').encode())


def read_gz(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def cand(kind, parent):
    return f'{kind}_{parent}'


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs)


# ------------------------------------------------------------------ pure (tested)
def verdict(pairs, freeze_v2, bombs, complete):
    """pairs: {parent: (parent_mean_T73, child_mean)}; freeze_v2: {parent: 'PASS'|'FAIL'}; bombs: total
    Bombs over all child episodes. FALSIFIED is checked first."""
    rel = {p: (c - b) / b for p, (b, c) in pairs.items()}
    ev = {'relative_change': {str(p): v for p, v in rel.items()},
          'mean_relative_change': mean(rel.values()) if rel else None,
          'child_mean_of_means': mean(c for _, c in pairs.values()) if pairs else None,
          'children_at_or_above_parent': sum(c >= b for b, c in pairs.values()),
          'freeze_v2': {str(p): g for p, g in (freeze_v2 or {}).items()}, 'bombs': bombs,
          'evaluation_complete': complete}
    if not complete or len(pairs) != 3:
        return 'INDETERMINATE', ev
    if ev['mean_relative_change'] < FALSIFY_REL or any(c < REGRESS * b for b, c in pairs.values()):
        return 'FALSIFIED', ev
    if (ev['children_at_or_above_parent'] == 3 and ev['child_mean_of_means'] >= SUPPORT_MEAN
            and all(freeze_v2[p] == 'PASS' for p in pairs) and bombs == 0):
        return 'SUPPORTED', ev
    return 'INDETERMINATE', ev


# per-step policy diagnostics that no reported number uses; dropped from compacted traces (size control)
DIAGNOSTIC_FIELDS = ('movement_entropy', 'movement_max_probability', 'skill_entropy', 'skill_max_probability',
                     'skill_argmax', 'movement_argmax', 'movement_before_guard', 'movement_guard_applied')


def compact_row(r):
    """Drop DIAGNOSTIC_FIELDS and replace pre.risk_scores (18 floats) by the three values every reported freeze metric uses:
    the max, the score of the chosen movement and the teacher's first argmax. `expand_row` restores an
    18-vector with exactly those three properties, so idle_audit results are unchanged."""
    r = {k: v for k, v in r.items() if k not in DIAGNOSTIC_FIELDS}
    pre = r.get('pre')
    if not isinstance(pre, dict) or not isinstance(pre.get('risk_scores'), list):
        return r
    sc = pre['risk_scores']
    a = int(r['movement_action'])
    pre = dict(pre)
    del pre['risk_scores']
    pre['risk_compact'] = {'best': max(sc), 'chosen': sc[a], 'argmax': idle_audit.first_argmax(sc)}
    return dict(r, pre=pre)


def expand_row(r):
    pre = r.get('pre')
    if not isinstance(pre, dict) or 'risk_compact' not in pre:
        return r
    c = pre['risk_compact']
    v = [-1e30] * 18
    v[c['argmax']] = c['best']
    a = int(r['movement_action'])
    if a != c['argmax']:
        v[a] = c['chosen']
    pre = dict(pre)
    del pre['risk_compact']
    pre['risk_scores'] = v
    return dict(r, pre=pre)


def shaping_share(components):
    keys = ('survival', 'death', 'bomb', 'graze', 'damage', 'win', 'shaping', 'stay')
    denom = math.fsum(abs(components.get(k, 0.0)) for k in keys)  # fsum: Python-version independent
    return abs(components.get('shaping', 0.0)) / denom if denom else 0.0


def steps_from_trace(rows):
    """e8a step dicts from a risk-score trace (student = executed movement, teacher = first argmax)."""
    steps = []
    for r in rows:
        pre, post = r['pre'], r['post']
        sc = pre.get('risk_scores')
        if not isinstance(sc, list) or len(sc) != 18:
            continue
        s = int(r['movement_action'])
        steps.append({'episode': r['seed'], 'action_index': r['action_index'], 'alive': bool(pre['alive']),
                      'invulnerable': pre.get('invulnerable'), 'hit': bool(pre['alive']) and not bool(post['alive']),
                      'student': s, 'teacher': idle_audit.first_argmax(sc), 'regret': max(sc) - sc[s],
                      'margin': e8a.top2_margin(sc), 'dir_margin': e8a.direction_margin(sc)})
    return e8a.mark_pre_hit(steps)


def agreement_summary(steps):
    """Compaction-robust subset of e8a.summarize (agreement and regret only; no score margins)."""
    v = [s for s in steps if s['alive'] and s['invulnerable'] is False]
    n = len(v)
    if not n:
        return {'n': 0}
    return {'n': n, 'exact_agreement': sum(s['student'] == s['teacher'] for s in v) / n,
            'direction_agreement': sum(s['student'] % 9 == s['teacher'] % 9 for s in v) / n,
            'frac_regret_gt_5': sum(s['regret'] > e8a.HIGH_REGRET for s in v) / n}


# ------------------------------------------------------------------ native children
def _cfg(a, **extra):
    from native_rl.env import EnvConfig
    return EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=STAGE, difficulty=EASY,
                     practice=False, max_frames=MAX_EPISODE, **extra)


def e8_child_path(parent):
    return ROOT / E8_DIR / f'e8_child_of_{parent}' / 'child.pt'


def cmd_train(a):
    from native_rl import torch_ppo
    src = e8_child_path(a.parent)
    if sha256(src) != E8_CHILDREN[a.parent]:
        sys.exit('E8 child checkpoint sha256 mismatch')
    torch_ppo.train(_cfg(a, **ENV_V21), outfile=a.out, total_steps=TRAIN_DECISIONS, rollout_steps=ROLLOUT,
                    learning_rate=LR, seed=a.parent, gamma=GAMMA, log_path=a.log, policy_type='skill',
                    skill_action_mask=True, entropy_coef=ENTROPY, movement_mask=True, init=str(src),
                    kl_anchor=KL_ANCHOR, critic_warmup=WARMUP, force_skill_none=True,
                    game_seed_base=GAME_SEED_BASE, critic_warmup_extend=WARMUP_EXTEND,
                    legacy_stale_mask_obs=True)  # W-1: reproduce the committed E12 run


def cmd_episode(a):
    from native_rl import torch_ppo
    if a.eval_seed in SEALED or a.eval_seed not in EVAL_SEEDS:
        sys.exit('development evaluation seeds 42152-42167 only')
    trace = []
    reports = torch_ppo.evaluate(_cfg(a), a.model, episodes=1, seed=a.eval_seed, sampled=False,
                                 trace_callback=trace.append, force_skill_none=True,
                                 movement_mask=bool(a.mask), trace_scores=True)
    write_gz(a.out_prefix + '.trace.jsonl.gz', trace)
    write_gz(a.out_prefix + '.report.jsonl.gz', reports)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def _run(cmd, err_path, timeout=JOB_TIMEOUT_S):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        rc, err = p.returncode, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, err = 'timeout', str(e)
    if rc != 0:
        pathlib.Path(err_path).write_text(str(err)[-5000:])
    return rc, round(time.time() - t0, 1)


def provenance(a):
    import torch
    lock = dict(l.split('=', 1) for l in (ROOT / 'my_test/sim_rebuild/UPSTREAM_PUBLIC.lock').read_text().splitlines()
                if '=' in l)
    return {'preregistration': PREREGISTRATION,
            'repo_head_at_run': subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True,
                                               text=True).stdout.strip(),
            'library_sha256': sha256(a.library), 'upstream_public_lock': lock,
            'torch': {'version': torch.__version__, 'num_threads': torch.get_num_threads(), 'device': 'cpu'},
            'python': sys.version.split()[0], 'platform': platform.platform(), 'cpu_count': os.cpu_count(),
            'parallel_jobs': a.jobs}


class Ledger:
    """Thread-safe job log (jobs.json) and per-candidate decision accounting."""

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.jobs = json.loads(path.read_text()) if path.exists() else []

    def add(self, rec):
        with self.lock:
            self.jobs.append(rec)
            self.path.write_text(json.dumps(self.jobs, indent=1) + '\n')
        print(json.dumps(rec), flush=True)

    def spent(self, c):
        with self.lock:
            return sum(j.get('decisions') or 0 for j in self.jobs if j['candidate'] == c)


def _train_decisions(log):
    rows = [json.loads(line) for line in pathlib.Path(log).read_text().splitlines() if line.strip()]
    return rows[-1]['steps'] if rows else 0


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'provenance.json').write_text(json.dumps(provenance(a), indent=1) + '\n')
    led = Ledger(out / 'jobs.json')
    me = [sys.executable, __file__]

    def episode(kind, parent, model, es):
        c = cand(kind, parent)
        prefix = out / c / f'eval_{es}'
        rc, wall = _run(me + ['episode', '--model', str(model), '--eval-seed', str(es), '--out-prefix', str(prefix)]
                        + (['--mask'] if KINDS[kind][0] else []) + _lib(a), f'{prefix}.stderr.txt')
        rep = read_gz(f'{prefix}.report.jsonl.gz')[0] if rc == 0 else None
        led.add({'candidate': c, 'job': f'eval_{es}', 'rc': rc, 'wall_s': wall,
                 'decisions': rep['frames'] if rep else MAX_EPISODE,  # a failed job is charged its cap
                 'alive_frames': rep['alive_frames'] if rep else None})

    def done(c, job):
        return any(j['candidate'] == c and j['job'] == job and (j.get('rc') == 0 or j.get('skipped'))
                   for j in led.jobs)

    def tail(kind, parent, model, futs, rest):
        """Budget-gated remainder of a candidate's episodes (runs in the `tails` executor, so it never
        blocks training)."""
        c = cand(kind, parent)
        cf.wait(futs)
        for es in rest:
            if done(c, f'eval_{es}'):
                continue
            if led.spent(c) + MAX_EPISODE > CAP:
                led.add({'candidate': c, 'job': f'eval_{es}', 'skipped': 'budget'})
            else:
                episode(kind, parent, model, es)

    def evaluate_candidate(pool, tails, kind, parent, model):
        """Submit the episodes not yet done; an episode starts only if spent + in-flight caps + 10k <= 250k."""
        c = cand(kind, parent)
        (out / c).mkdir(exist_ok=True)
        todo = [es for es in EVAL_SEEDS if not done(c, f'eval_{es}')]
        guaranteed = max(0, (CAP - led.spent(c)) // MAX_EPISODE)
        futs = [pool.submit(episode, kind, parent, model, es) for es in todo[:guaranteed]]
        if todo[guaranteed:]:
            futs.append(tails.submit(tail, kind, parent, model, list(futs), todo[guaranteed:]))
        return futs

    def trained(parent):
        return done(cand('child', parent), 'train')

    def train_then_eval(pool, tails, parent):
        c = cand('child', parent)
        d = out / c
        d.mkdir(exist_ok=True)
        if not trained(parent):
            rc, wall = _run(me + ['train', '--parent', str(parent), '--out', str(d / 'model.pt'),
                                  '--log', str(d / 'train.jsonl')] + _lib(a), d / 'train.stderr.txt')
            dec = _train_decisions(d / 'train.jsonl') if (d / 'train.jsonl').exists() else 0
            led.add({'candidate': c, 'job': 'train', 'rc': rc, 'wall_s': wall,
                     'decisions': dec if rc == 0 else max(dec, TRAIN_DECISIONS)})
            if rc != 0:
                return []
        return evaluate_candidate(pool, tails, 'child', parent, d / 'model.pt')

    # resume-safe: jobs recorded with rc 0 (or skipped) in jobs.json are not repeated. One training process
    # at a time (ctl) next to `jobs` evaluation processes (pool); already trained children are evaluated first.
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as pool, cf.ThreadPoolExecutor(max_workers=1) as ctl, \
            cf.ThreadPoolExecutor(max_workers=6) as tails:
        waits = []
        for p in PARENTS:
            if trained(p):
                waits += evaluate_candidate(pool, tails, 'child', p, out / cand('child', p) / 'model.pt')
        trains = [ctl.submit(train_then_eval, pool, tails, p) for p in PARENTS if not trained(p)]
        for p in PARENTS:
            for kind in ('parent', 'parent_masked'):
                waits += evaluate_candidate(pool, tails, kind, p, e8_child_path(p))
        cf.wait(waits)
        for t in trains:
            cf.wait(t.result())
    res = finalize(out, compact_after=True)
    print(json.dumps({k: res[k] for k in ('verdict', 'verdict_evidence')}, indent=1))
    return 0


def _train_summary(log):
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    comp, post = {}, {}
    check = next((r['critic_warmup_check'] for r in rows if 'critic_warmup_check' in r), None)
    for r in rows:
        for k, v in (r.get('reward_components') or {}).items():
            comp[k] = comp.get(k, 0.0) + v
            if not r.get('critic_only'):
                post[k] = post.get(k, 0.0) + v
    ev = [r.get('explained_variance') for r in rows if r.get('explained_variance') is not None]
    kl = [r['kl_to_parent'] for r in rows if not r.get('critic_only') and r.get('kl_to_parent') is not None]
    share = shaping_share(comp) if comp else None
    return {'updates': len(rows), 'decisions': rows[-1]['steps'] if rows else 0,
            'episodes': rows[-1]['episodes'] if rows else 0,
            'critic_only_updates': sum(bool(r.get('critic_only')) for r in rows),
            'critic_warmup_check': check,
            'curve_mean_finished_episode_alive_frames': [r.get('mean_finished_episode_alive_frames') for r in rows],
            'reward_component_totals_unscaled': comp, 'reward_component_totals_post_warmup': post,
            'shaping_share': share, 'shaping_share_post_warmup': shaping_share(post) if post else None,
            'shaping_share_flag_gt_0.25': bool(share is not None and share > SHAPING_FLAG),
            'explained_variance_mean_last10': mean(ev[-10:]) if ev else None,
            'kl_to_parent': {'first': kl[0] if kl else None, 'last': kl[-1] if kl else None,
                             'mean': mean(kl) if kl else None, 'max': max(kl) if kl else None}}


def _load_trace(path):
    return [expand_row(r) for r in read_gz(path)]


def finalize(out, compact_after=False):
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text())
    teacher = json.loads((ROOT / TEACHER_FILE).read_text())['arms'][TEACHER_ARM]['per_seed_alive_frames']
    e8res = json.loads((ROOT / E8_DIR / 'result.json').read_text())
    res = {'schema': 'e12_ppo_warmstart_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'reward': dict(ENV_V21, death=-300.0, bomb=-100.0, reward_scale=0.01), 'gamma': GAMMA, 'lr': LR,
           'kl_anchor': list(KL_ANCHOR), 'critic_warmup': WARMUP, 'train_decisions': TRAIN_DECISIONS,
           'eval_seeds': EVAL_SEEDS, 'sealed_final_seeds_used': 0, 'candidates': {},
           'failed_jobs': [j for j in jobs if j.get('rc') not in (0, None)],
           'skipped_jobs': [j for j in jobs if j.get('skipped')]}
    complete = True
    traces = {}
    for parent in PARENTS:
        t73 = {s['seed']: s['child_alive'] for s in e8res['children'][f'e8_child_of_{parent}']['per_seed']}
        for kind, (masked, trained) in KINDS.items():
            c = cand(kind, parent)
            d = out / c
            ent = {'decisions': sum(j.get('decisions') or 0 for j in jobs if j['candidate'] == c),
                   'eval_movement_mask': masked}
            if trained and (d / 'train.jsonl').exists():
                ent['training'] = _train_summary(d / 'train.jsonl')
            reps, rows = [], []
            for es in EVAL_SEEDS:
                p = d / f'eval_{es}.report.jsonl.gz'
                if p.exists():
                    reps.append(read_gz(p)[0])
                    tr = _load_trace(d / f'eval_{es}.trace.jsonl.gz')
                    traces[(c, es)] = tr
                    rows += tr
            if kind == 'child' and len(reps) != len(EVAL_SEEDS):
                complete = False
            if reps:
                alive = [r['alive_frames'] for r in reps]
                seeds = [r['seed'] for r in reps]
                ent.update({'seeds': seeds, 'per_seed_alive_frames': alive, 'mean_alive_frames': mean(alive),
                            'deaths': [r['deaths'] for r in reps], 'clears': sum(bool(r['cleared']) for r in reps),
                            'timeouts_10k_not_clears': sum(bool(r['truncated']) for r in reps),
                            'bombs_used': sum(r['bombs_used'] for r in reps),
                            'paired_diff_vs_parent_t73': [x - t73[s] for s, x in zip(seeds, alive)],
                            'beyond_teacher_seeds': [s for s, x in zip(seeds, alive) if x > teacher[s - 42152]]})
                ent['beyond_teacher_count'] = len(ent['beyond_teacher_seeds'])
                if kind == 'parent':
                    ent['pipeline_check_matches_t73'] = all(x == t73[s] for s, x in zip(seeds, alive))
                audit = survival_dodge_audit.analyze(rows)['metrics']
                ent['audit_v2'] = {k: audit[k] for k in (
                    'hit_transitions', 'pre_vulnerable_death_transitions', 'fatal_boundary_decisions',
                    'fatal_outward_command_decisions', 'fraction_vulnerable_steps_near_boundary',
                    'fraction_vulnerable_steps_command_outward', 'fraction_vulnerable_steps_pinned')}
                fz = idle_audit.analyze_v2(rows, movement_mask=masked)
                fz.pop('schema')
                ent['freeze'] = fz
                if parent == MECH_PARENT:
                    st = steps_from_trace(rows)
                    mech = [s for s in st if s['episode'] in MECH_SEEDS]
                    ent['m2_agreement'] = {
                        'seeds_42152_42154': {'all': e8a.summarize(mech),
                                              'pre_hit_window': e8a.summarize([s for s in mech if s['pre_hit']]),
                                              'rest': e8a.summarize([s for s in mech if not s['pre_hit']])},
                        'all_16_seeds': agreement_summary(st)}
            res['candidates'][c] = ent
    # divergence step (F2) child vs parent (unmasked) on each seed
    for parent in PARENTS:
        div = {}
        for es in EVAL_SEEDS:
            ka, kb = (cand('parent', parent), es), (cand('child', parent), es)
            if ka in traces and kb in traces:
                div[str(es)] = next((x['action_index'] for x, y in zip(traces[ka], traces[kb])
                                     if x['movement_action'] != y['movement_action']), None)
        res['candidates'][cand('child', parent)]['divergence_step_vs_parent'] = div
    pairs, freeze, bombs = {}, {}, 0
    for parent in PARENTS:
        ch = res['candidates'][cand('child', parent)]
        if 'mean_alive_frames' in ch:
            pairs[parent] = (PARENT_MEANS_T73[parent], ch['mean_alive_frames'])
            freeze[parent] = ch['freeze']['freeze_v2']['gate']
            bombs += ch['bombs_used']
    child_problems = [j for j in res['failed_jobs'] + res['skipped_jobs'] if j['candidate'].startswith('child')]
    res['verdict'], res['verdict_evidence'] = verdict(pairs, freeze, bombs, complete and not child_problems)
    res['secondary_unjustified_stay'] = {
        str(p): {'child': res['candidates'][cand('child', p)].get('freeze', {}).get('unjustified_stay_rate'),
                 'parent_unmasked': res['candidates'][cand('parent', p)].get('freeze', {}).get('unjustified_stay_rate'),
                 'parent_masked': res['candidates'][cand('parent_masked', p)].get('freeze', {}).get('unjustified_stay_rate')}
        for p in PARENTS}
    (out / 'result.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    if compact_after:
        compact_traces(out)
    return res


def compact_traces(out):
    """Size control: keep full risk-score traces for the mechanism candidates (child/parent 48700) on
    42152-42154; compact all others (exact for every reported number; finalize reproduces)."""
    log = {}
    for p in sorted(pathlib.Path(out).glob('*/eval_*.trace.jsonl.gz')):
        c, es = p.parent.name, int(p.name.split('_')[1].split('.')[0])
        if c.endswith(str(MECH_PARENT)) and es in MECH_SEEDS:
            continue
        before = sha256(p)
        rows = read_gz(p)
        write_gz(p, [compact_row(r) for r in rows])
        log[str(p.relative_to(out))] = {'sha256_before': before, 'sha256_after': sha256(p), 'rows': len(rows)}
    path = pathlib.Path(out) / 'compaction.json'
    prev = json.loads(path.read_text()) if path.exists() else []
    path.write_text(json.dumps(prev + [{'fields_dropped': list(DIAGNOSTIC_FIELDS),
                                        'risk_scores': 'replaced by risk_compact {best, chosen, argmax}',
                                        'files': log}], indent=1) + '\n')
    return len(log)


def cmd_recompute(a):
    out = pathlib.Path(a.out_dir)
    committed = json.loads((out / 'result.json').read_text())
    again = json.loads(json.dumps(finalize(out), sort_keys=True))
    ok = again == committed
    print(json.dumps({'result_reproduced': ok}))
    return 0 if ok else 1


# ------------------------------------------------------------------ gate v2 backfill (information only)
def backfill():
    m10 = HERE / 'evidence/m10_ppo_v2_tooling_20261129/freeze'
    e11 = HERE / 'evidence/e11_ppo_v1_vs_v2_20261129'
    arms = {}
    for name in ('teacher', 'heuristic', 'e1repro_control', 'e7_48700', 'e8_child_48600'):
        arms[f'm10/{name}'] = (sorted(m10.glob(f'{name}_*.trace.jsonl.gz')), False)
    for arm in ('v1', 'v2'):
        for seed in (48800, 48900, 49000):
            arms[f'e11/{arm}_{seed}'] = (sorted((e11 / f'{arm}_{seed}').glob('eval_*.trace.jsonl.gz')), arm == 'v2')
    res = {}
    for k, (files, masked) in arms.items():
        rows = [r for f in files for r in read_gz(f)]
        m = idle_audit.analyze_v2(rows, movement_mask=masked)
        res[k] = {'files': len(files), 'movement_mask': masked, 'stay_rate': m['stay_rate'],
                  'teacher_shadow_stay_rate': m['teacher_shadow_stay_rate'],
                  'unjustified_stay_rate': m['unjustified_stay_rate'], 'jitter_rate': m['jitter_rate'],
                  'teacher_shadow_jitter_rate': m['teacher_shadow_jitter_rate'],
                  'outward_command_rate': m['outward_command_rate'],
                  'gate_v1': m['freeze']['gate'], 'gate_v2': m['freeze_v2']['gate'],
                  'gate_v2_reasons': m['freeze_v2']['reasons']}
    return {'schema': 'freeze_gate_v2_backfill_v1', 'note': 'information only; recomputed from committed traces',
            'arms': res}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    for name in ('run', 'train', 'episode'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
        if name == 'run':
            s.add_argument('--out-dir', required=True)
            s.add_argument('--jobs', type=int, default=min(3, os.cpu_count() or 1))
        if name == 'train':
            s.add_argument('--parent', type=int, choices=PARENTS, required=True)
            s.add_argument('--out', required=True)
            s.add_argument('--log', required=True)
        if name == 'episode':
            s.add_argument('--model', required=True)
            s.add_argument('--eval-seed', type=int, required=True)
            s.add_argument('--out-prefix', required=True)
            s.add_argument('--mask', action='store_true')
    s = sub.add_parser('compact')
    s.add_argument('out_dir')
    for name in ('finalize', 'recompute'):
        s = sub.add_parser(name)
        s.add_argument('out_dir')
    s = sub.add_parser('backfill')
    s.add_argument('--out', required=True)
    a = p.parse_args(argv)
    if a.mode == 'finalize':
        res = finalize(a.out_dir)
        print(json.dumps({k: res[k] for k in ('verdict', 'verdict_evidence')}, indent=1))
        return 0
    if a.mode == 'compact':
        print(json.dumps({'compacted_files': compact_traces(a.out_dir)}))
        return 0
    if a.mode == 'backfill':
        res = backfill()
        pathlib.Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
        print(json.dumps({k: (v['gate_v1'], v['gate_v2']) for k, v in res['arms'].items()}, indent=1))
        return 0
    return {'run': cmd_run, 'train': cmd_train, 'episode': cmd_episode, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
