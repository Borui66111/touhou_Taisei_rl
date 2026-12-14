#!/usr/bin/env python3
"""M28 / E18: PPO v2.2 -- a displacement-based stay penalty that dithering cannot game
(claude/taisei-rsi-worker-brief-20261130.md, task M28).

Preregistration: ledger PREREGISTRATION below. Rebuilt simulator (public Taisei 5668c41b + patch),
Stage 1 Easy, Reimu A, 1-frame actions, 10k-frame episode cap. One process per training run and per
evaluation episode; independent jobs run in parallel up to nproc (strategy §7).

Hypothesis H28: keying the conditional stay penalty on realised net displacement over a short window
removes the dither loophole (QA-8), so PPO v2.2 passes the gate v2 jitter rule without losing
survival.

Single factor vs E16 FIXED = the stay-term definition. Arm V22: REWARD_PRESETS['v2.2'] = v2.1 field
  for field except the stay term: -3.0 on a step when (i) the pre-step state is vulnerable and alive,
  (ii) max(pre_scores) - pre_scores[0] > 5 (the stay action, regardless of the command), and (iii) the
  player's net displacement over the last W = 16 frames (incl. this step) is < d = 5.625 px (Reimu's
  unfocused per-frame speed, src/plrmodes/reimu.c:39-41; src/player.c:171-179 and :1350-1351).
  Positions are the native realised positions (wall-clamped commands count by realised position);
  the window holds only consecutive pre-step-alive steps (reset at reset and on death/respawn) and the
  term cannot fire until it holds W steps. Everything else exactly as e16_w1_fixed.py FIXED (shared
  SkillActorCritic, wall mask on with the W-1 fix, force_skill_none, entropy 0.01, gamma 0.999,
  rollout 512, lr 3e-4, training game seeds 47000+ cycled in 47000-47999, 1,000,000 decisions, torch
  seeds 48800 / 48900 / 49000, torch threads 1, mask_telemetry on).
Control: committed E16 FIXED (T-20261128-109; 8-seed means 1401.375 / 1982.25 / 1973.0 on
  42152-42159, arm mean 1785.54), valid only because the determinism check (`checks`) passed before
  the preregistration: E16 fixed_48800 re-trained with the current code (v2.1) for its first 40
  rollouts = 20,480 decisions; every committed train-log key identical row by row (incl.
  reward_components and train_mask_activity). This is also the native v2.1 bit-identity regression
  for the env.py change.
Evaluation: deterministic argmax, skills NONE, wall mask ON, no noise, 10k cap, traces with risk
  scores and the pre-mask argmax; 42152-42159 (matched, used by the criteria) and 42160-42167
  (reported separately). Gate v2 (idle_audit.analyze_v2, movement_mask=True), audit v2. Report only:
  mask-OFF deterministic evaluation on 42152-42159 (as M26: gate v2 with the outward rule applied,
  outward-command rate, fatal outward-wall deaths, survival).
Budget: <= 1,200,000 actual decisions per candidate incl. failed attempts (1M + mask-on 16 x <= 10k;
  mask-off episodes run only while the candidate's actual total + 10k <= 1.2M; mask-off is report
  only, so a budget skip there does not make the candidate incomplete); every job <= 2 h.

Preregistered criteria (brief M28, unchanged; 8-seed means 42152-42159, paired by torch seed):
  SUPPORTED   gate v2 jitter rule passes on >= 2/3 candidates AND the unjustified-stay rule passes on
              >= 2/3 AND mean survival >= 1.0 x E16 FIXED mean (1785.54) AND Bombs = 0.
  FALSIFIED   jitter rule fails on 3/3 OR mean survival < 0.9 x E16 FIXED mean.
  otherwise INDETERMINATE; any incomplete candidate -> INDETERMINATE.
Mechanism (reported with the verdict): per-frame jitter (= per-decision reversal at k = 1) vs E16;
  share of training decisions where the v2.2 stay term fires (per-rollout curve; expected to fall);
  share where the v2.1 term would have fired (counterfactual, same components); stay-component share
  of the return.
Fallback statements (brief): SUPPORTED -> leave-one-out ablations start on v2.2; jitter passes but
  survival falls -> record the trade-off (next: regret-of-realised-move penalty, QA-8); FALSIFIED with
  jitter still failing -> "dithering is not a reward loophole either".

Modes: checks (pre-preregistration) / run (parent) / train / episode (children) / finalize /
recompute (pure).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import idle_audit  # noqa: E402
import survival_dodge_audit  # noqa: E402

PREREGISTRATION = 'T-20261128-116'
TASK_ID = 'M28'
STAGE, EASY = 1, 1
TRAIN_SEEDS = [48800, 48900, 49000]
EVAL_MAIN = list(range(42152, 42160))
EVAL_EXTRA = list(range(42160, 42168))
EVAL_SEEDS = EVAL_MAIN + EVAL_EXTRA
SEALED = set(range(43000, 43100))
GAME_SEED_BASE = 47000
TRAIN_DECISIONS = 1_000_000
ROLLOUT = 512
CAP = 1_200_000
MAX_EPISODE = 10_000
JOB_TIMEOUT_S = 2 * 3600
GAMMA, ENTROPY = 0.999, 0.01
DETCHECK_ROLLOUTS = 40
E16_DIR = HERE / 'evidence' / 'e16_w1_fixed_20261129'
M26_DIR = HERE / 'evidence' / 'm26_mask_off_eval_20261130'
E16_CONTROL = {48800: 1401.375, 48900: 1982.25, 49000: 1973.0}   # T-20261128-109
CONTROL_ARM_MEAN = math.fsum(E16_CONTROL.values()) / 3
SUPPORT_RATIO, FALSIFY_RATIO = 1.0, 0.9
TELE_KEYS = ('tele_v22_stay_fired', 'tele_v22_window_full', 'tele_v21_stay_would_fire')
RETURN_KEYS = ('survival', 'death', 'bomb', 'graze', 'damage', 'win', 'shaping', 'stay')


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


def read_jsonl(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text().splitlines() if line.strip()]


def preset(name):
    from native_rl.env import REWARD_PRESETS
    return dict(REWARD_PRESETS[name])


def cand(seed):
    return f'v22_{seed}'


# ------------------------------------------------------------------ pure (tested)
def _mean(v):
    v = [x for x in v if x is not None]
    return math.fsum(v) / len(v) if v else None


def jitter_rule_pass(freeze):
    return freeze['jitter_rate'] <= freeze['freeze_v2']['jitter_limit']


def unjustified_rule_pass(freeze):
    return freeze['unjustified_stay_rate'] <= freeze['freeze']['unjustified_limit']


def verdict(means, jitter_pass, unjust_pass, bombs, complete):
    """means: {seed: 8-seed mean 42152-42159}; jitter_pass/unjust_pass: {seed: bool}; bombs: V22
    Bombs on 42152-42159."""
    if not complete:
        return 'INDETERMINATE', 'incomplete candidate (failed/timeout job or budget skip)'
    m = math.fsum(means[s] for s in TRAIN_SEEDS) / 3
    jp = sum(bool(jitter_pass[s]) for s in TRAIN_SEEDS)
    up = sum(bool(unjust_pass[s]) for s in TRAIN_SEEDS)
    ratio = m / CONTROL_ARM_MEAN
    desc = (f'mean {m:.2f} vs E16 FIXED {CONTROL_ARM_MEAN:.2f} (ratio {ratio:.3f}); jitter rule pass '
            f'{jp}/3; unjustified-stay rule pass {up}/3; Bombs {bombs}')
    if jp >= 2 and up >= 2 and m >= SUPPORT_RATIO * CONTROL_ARM_MEAN and bombs == 0:
        return 'SUPPORTED', desc
    if jp == 0 or m < FALSIFY_RATIO * CONTROL_ARM_MEAN:
        return 'FALSIFIED', desc
    return 'INDETERMINATE', desc


def fallback(verdict_label, jitter_pass_count, mean_ratio):
    if verdict_label == 'SUPPORTED':
        return 'leave-one-out ablations start on v2.2'
    if jitter_pass_count >= 2 and mean_ratio < 1.0:
        return 'trade-off: jitter passes but survival falls (next: regret-of-realised-move penalty, QA-8)'
    if verdict_label == 'FALSIFIED' and jitter_pass_count == 0:
        return 'dithering is not a reward loophole either'
    return None


def detcheck_compare(new_rows, committed_rows, n=DETCHECK_ROLLOUTS):
    """Exact comparison of the first n train-log rows on every key (no keys ignored)."""
    if len(new_rows) < n or len(committed_rows) < n:
        return {'identical': False, 'reason': f'too few rows ({len(new_rows)} new, {len(committed_rows)} committed)'}
    for i in range(n):
        if new_rows[i] != committed_rows[i]:
            a, b = new_rows[i], committed_rows[i]
            keys = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
            return {'identical': False, 'first_mismatch_row': i + 1, 'mismatch_keys': keys}
    return {'identical': True, 'rows_compared': n, 'decisions_compared': new_rows[n - 1]['steps'],
            'keys_compared': sorted(new_rows[0])}


def stay_telemetry(rows):
    """Per-rollout v2.2 firing share (and the v2.1 counterfactual) from the summed telemetry
    components of each train-log row (one row = one rollout of 512 decisions)."""
    curve_fire, curve_cf = [], []
    tot = {k: 0.0 for k in TELE_KEYS}
    n, prev = 0, 0
    for r in rows:
        c = r.get('reward_components') or {}
        d = r['steps'] - prev
        prev = r['steps']
        n += d
        for k in TELE_KEYS:
            tot[k] += float(c.get(k, 0.0))
        curve_fire.append(float(c.get('tele_v22_stay_fired', 0.0)) / d if d else None)
        curve_cf.append(float(c.get('tele_v21_stay_would_fire', 0.0)) / d if d else None)
    tenth = max(1, len(rows) // 10)
    return {'decisions': n,
            'v22_fired_share': tot['tele_v22_stay_fired'] / n if n else None,
            'v21_counterfactual_share': tot['tele_v21_stay_would_fire'] / n if n else None,
            'window_full_share': tot['tele_v22_window_full'] / n if n else None,
            'v22_fired_share_first_10pct': _mean(curve_fire[:tenth]),
            'v22_fired_share_last_10pct': _mean(curve_fire[-tenth:]),
            'v21_counterfactual_share_first_10pct': _mean(curve_cf[:tenth]),
            'v21_counterfactual_share_last_10pct': _mean(curve_cf[-tenth:]),
            'curve_every_n_rollouts': max(1, len(rows) // 100),
            'v22_fired_share_curve': curve_fire[::max(1, len(rows) // 100)],
            'v21_counterfactual_share_curve': curve_cf[::max(1, len(rows) // 100)]}


def component_share(components, key):
    denom = math.fsum(abs(components.get(k, 0.0)) for k in RETURN_KEYS)
    return abs(components.get(key, 0.0)) / denom if denom else 0.0


def ols_slope(points):
    pts = [(float(x), float(y)) for x, y in points if y is not None]
    if len(pts) < 2:
        return None
    mx = math.fsum(x for x, _ in pts) / len(pts)
    my = math.fsum(y for _, y in pts) / len(pts)
    sxx = math.fsum((x - mx) ** 2 for x, _ in pts)
    if sxx == 0:
        return None
    return math.fsum((x - mx) * (y - my) for x, y in pts) / sxx


def last_quarter_slope(rows, total=TRAIN_DECISIONS):
    return ols_slope([(r['steps'] / 100_000, r.get('mean_finished_episode_alive_frames')) for r in rows
                      if r['steps'] >= 0.75 * total])


def mask_intervention(rows):
    d = [r for r in rows if r.get('mask_intervened') is not None]
    hit = sum(bool(r['mask_intervened']) for r in d)
    return {'decisions': len(d), 'intervened': hit, 'rate': hit / len(d) if d else None}


def train_mask_activity(rows):
    t = [r['train_mask_activity'] for r in rows if r.get('train_mask_activity')]
    n = sum(x['decisions'] for x in t)
    k = sum(x['mask_removed_any'] for x in t)
    return {'decisions': n, 'mask_removed_any': k, 'share': k / n if n else None}


def budget_ok(spent_actual, reserved_running, cap=CAP, need=MAX_EPISODE):
    return spent_actual + reserved_running + need <= cap


# ------------------------------------------------------------------ native children
def _cfg(a, preset_name):
    from native_rl.env import EnvConfig
    return EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=STAGE, difficulty=EASY,
                     practice=False, max_frames=MAX_EPISODE, **preset(preset_name))


def cmd_train(a):
    import torch
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    common = dict(rollout_steps=ROLLOUT, learning_rate=3e-4, seed=a.seed, gamma=GAMMA, log_path=a.log,
                  policy_type='skill', skill_action_mask=True, entropy_coef=ENTROPY, movement_mask=True,
                  force_skill_none=True, game_seed_base=GAME_SEED_BASE, architecture='shared',
                  mask_telemetry=True, legacy_stale_mask_obs=False)
    if a.arm == 'v22':
        torch_ppo.train(_cfg(a, 'v2.2'), outfile=a.out, total_steps=TRAIN_DECISIONS, **common)
    elif a.arm == 'detcheck':    # E16 fixed_48800, first 40 rollouts, current code, v2.1
        torch_ppo.train(_cfg(a, 'v2.1'), outfile=a.out, total_steps=DETCHECK_ROLLOUTS * ROLLOUT, **common)
    elif a.arm == 'smoke':       # engineering only: v2.2 path on training game seeds 47900+
        torch_ppo.train(_cfg(a, 'v2.2'), outfile=a.out, total_steps=a.steps,
                        **{**common, 'game_seed_base': 47900})
    else:
        raise SystemExit('unknown arm')


def compact(rows):
    import e12_ppo_warmstart as e12
    return [e12.compact_row(r) for r in rows]


def expand(rows):
    import e12_ppo_warmstart as e12
    return [e12.expand_row(r) for r in rows]


def cmd_episode(a):
    import torch
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    if a.eval_seed in SEALED or a.eval_seed not in EVAL_SEEDS:
        sys.exit('development evaluation seeds 42152-42167 only')
    mask = a.mask == 'on'
    if not mask and a.eval_seed not in EVAL_MAIN:
        sys.exit('mask-off evaluation is on 42152-42159 only')
    trace = []
    reports = torch_ppo.evaluate(_cfg(a, 'v2.2'), a.model, episodes=1, seed=a.eval_seed, sampled=False,
                                 trace_callback=trace.append, force_skill_none=True, movement_mask=mask,
                                 trace_scores=True, trace_unmasked_argmax=mask)
    write_gz(a.out_prefix + '.trace.jsonl.gz', trace if mask else compact(trace))
    write_gz(a.out_prefix + '.report.jsonl.gz', reports)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def run_queue(specs, nproc, jobs, jobs_path):
    """specs: dicts with candidate, job, cmd, err, after(rc), ready(), optional gate() (False -> record
    'skipped' with reason gate_reason) and reserve (decisions reserved while running)."""
    pending, running = list(specs), []
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}

    def reserved(c):
        return sum(sp.get('reserve', 0) for sp, *_ in running if sp['candidate'] == c)

    while pending or running:
        while len(running) < nproc:
            sp = next((s for s in pending if s['ready']()), None)
            if sp is None:
                break
            pending.remove(sp)
            if sp.get('gate') and not sp['gate'](reserved(sp['candidate'])):
                jobs.append({'candidate': sp['candidate'], 'job': sp['job'], 'skipped': sp.get('gate_reason', 'gate')})
                jobs_path.write_text(json.dumps(jobs, indent=1) + '\n')
                continue
            errf = open(sp['err'], 'w')
            p = subprocess.Popen(sp['cmd'], stdout=subprocess.DEVNULL, stderr=errf, env=env)
            running.append((sp, p, time.time(), errf))
        if not running and pending:
            for sp in pending:
                jobs.append({'candidate': sp['candidate'], 'job': sp['job'], 'skipped': 'dependency_failed'})
            jobs_path.write_text(json.dumps(jobs, indent=1) + '\n')
            break
        time.sleep(1.0)
        for item in list(running):
            sp, p, t0, errf = item
            rc = p.poll()
            if rc is None and time.time() - t0 > JOB_TIMEOUT_S:
                p.kill()
                p.wait()
                rc = 'timeout'
            if rc is None:
                continue
            errf.close()
            running.remove(item)
            rec = {'candidate': sp['candidate'], 'job': sp['job'], 'rc': rc, 'wall_s': round(time.time() - t0, 1)}
            rec.update(sp['after'](rc))
            if rc == 0 and pathlib.Path(sp['err']).stat().st_size == 0:
                pathlib.Path(sp['err']).unlink()
            jobs.append(rec)
            jobs_path.write_text(json.dumps(jobs, indent=1) + '\n')
            print(json.dumps(rec), flush=True)


def _eval_after(prefix):
    def after(rc):
        rep = read_gz(prefix + '.report.jsonl.gz')[0] if rc == 0 else None
        return {'decisions': rep['frames'] if rep else MAX_EPISODE,
                'alive_frames': rep['alive_frames'] if rep else None}
    return after


def cmd_checks(a):
    """Pre-preregistration: determinism check of E16 fixed_48800 (v2.1 regression)."""
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    jobs_path = out / 'jobs.json'
    jobs = []
    log = out / 'detcheck_fixed_48800.train.jsonl'
    log.unlink(missing_ok=True)
    specs = [{'candidate': 'detcheck', 'job': 'train', 'err': str(out / 'detcheck.stderr.txt'),
              'cmd': [sys.executable, __file__, 'train', '--arm', 'detcheck', '--seed', '48800',
                      '--out', str(out / 'detcheck_model.pt'), '--log', str(log)] + _lib(a),
              'after': lambda rc: {'decisions': DETCHECK_ROLLOUTS * ROLLOUT}, 'ready': lambda: True}]
    run_queue(specs, 1, jobs, jobs_path)
    (out / 'detcheck_model.pt').unlink(missing_ok=True)
    res = checks_summary(pathlib.Path(a.out_dir))
    res['library_sha256'] = sha256(a.library)
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps(res['detcheck'], indent=1))
    return 0 if res['detcheck'].get('identical') else 1


def checks_summary(root):
    out = pathlib.Path(root) / 'checks'
    jobs = json.loads((out / 'jobs.json').read_text())
    res = {'jobs': len(jobs), 'failed_jobs': [j for j in jobs if j.get('rc') != 0],
           'decisions': sum(j.get('decisions') or 0 for j in jobs),
           'committed_e16_log_sha256': sha256(E16_DIR / 'fixed_48800' / 'train.jsonl')}
    log = out / 'detcheck_fixed_48800.train.jsonl'
    if log.exists():
        res['detcheck'] = detcheck_compare(read_jsonl(log), read_jsonl(E16_DIR / 'fixed_48800' / 'train.jsonl'))
    else:
        res['detcheck'] = {'identical': False, 'reason': 'no log'}
    return res


def cmd_run(a):
    import torch
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    checks = json.loads((out / 'checks' / 'checks.json').read_text())
    if not checks['detcheck'].get('identical'):
        sys.exit('determinism check did not pass: the control must be run fresh (not implemented)')
    jobs_path = out / 'jobs.json'
    jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else []
    nproc = os.cpu_count() or 1
    prov = {'library_sha256': sha256(a.library), 'preregistration': PREREGISTRATION, 'torch': torch.__version__,
            'torch_threads_per_process': 1, 'nproc': nproc, 'python': sys.version.split()[0],
            'v22_env': preset('v2.2'),
            'repo_head_at_run': subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                                               capture_output=True, text=True).stdout.strip()}
    (out / 'provenance.json').write_text(json.dumps(prov, indent=1) + '\n')
    done = {(j['candidate'], j['job']) for j in jobs}

    def spent(c):
        return sum(j.get('decisions') or 0 for j in jobs if j['candidate'] == c)

    def trained(c):
        return lambda: any(j['candidate'] == c and j['job'] == 'train' and j.get('rc') == 0 for j in jobs)

    def train_failed(c):
        return any(j['candidate'] == c and j['job'] == 'train' and j.get('rc') not in (0, None) for j in jobs)

    specs = []
    for seed in TRAIN_SEEDS:
        c = cand(seed)
        d = out / c
        d.mkdir(exist_ok=True)
        if (c, 'train') not in done:
            specs.append({'candidate': c, 'job': 'train', 'err': str(d / 'train.stderr.txt'),
                          'cmd': [sys.executable, __file__, 'train', '--arm', 'v22', '--seed', str(seed),
                                  '--out', str(d / 'model.pt'), '--log', str(d / 'train.jsonl')] + _lib(a),
                          'after': lambda rc: {'decisions': TRAIN_DECISIONS}, 'ready': lambda: True,
                          'reserve': TRAIN_DECISIONS})
    if a.train_only:   # phase 1 (launch-time SGT-day check covers training only; evals resume later)
        run_queue(specs, nproc, jobs, jobs_path)
        jobs_path.write_text(json.dumps(jobs, indent=1) + '\n')
        print(json.dumps({'phase': 'train_only', 'jobs': len(jobs)}))
        return 0
    for mask, seeds in (('on', EVAL_SEEDS), ('off', EVAL_MAIN)):
        for seed in TRAIN_SEEDS:
            c = cand(seed)
            d = out / c
            for es in seeds:
                job = f'eval_{es}' if mask == 'on' else f'maskoff_{es}'
                if (c, job) in done:
                    continue
                prefix = str(d / job)
                ready = trained(c)
                specs.append({'candidate': c, 'job': job, 'err': prefix + '.stderr.txt', 'reserve': MAX_EPISODE,
                              'cmd': [sys.executable, __file__, 'episode', '--model', str(d / 'model.pt'),
                                      '--eval-seed', str(es), '--mask', mask, '--out-prefix', prefix] + _lib(a),
                              'after': _eval_after(prefix),
                              'ready': (lambda r=ready, c=c: r() or train_failed(c)),
                              'gate': (lambda res, r=ready, c=c: r() and budget_ok(spent(c), res)),
                              'gate_reason': 'dependency_failed_or_budget'})
    run_queue(specs, nproc, jobs, jobs_path)
    jobs_path.write_text(json.dumps(jobs, indent=1) + '\n')
    res = finalize(out)
    print(json.dumps({k: res[k] for k in ('verdict', 'reason', 'means')}, indent=1))
    return 0


def _train_summary(log):
    rows = read_jsonl(log)
    comp = {}
    for r in rows:
        for k, v in (r.get('reward_components') or {}).items():
            comp.setdefault(k, []).append(v)
    comp = {k: math.fsum(v) for k, v in comp.items()}
    ev = [r.get('explained_variance') for r in rows if r.get('explained_variance') is not None]
    ent = [r.get('movement_entropy') for r in rows if r.get('movement_entropy') is not None]
    curve = [r.get('mean_finished_episode_alive_frames') for r in rows]
    every = max(1, len(rows) // 100)
    return {'updates': len(rows), 'decisions': rows[-1]['steps'] if rows else 0,
            'episodes': rows[-1]['episodes'] if rows else 0, 'curve_every_n_rollouts': every,
            'curve_mean_finished_episode_alive_frames': curve[::every],
            'curve_steps': [r['steps'] for r in rows][::every],
            'last_quarter_slope_alive_frames_per_100k': last_quarter_slope(rows),
            'reward_component_totals_unscaled': comp,
            'stay_share_of_return': component_share(comp, 'stay') if comp else None,
            'shaping_share_of_return': component_share(comp, 'shaping') if comp else None,
            'stay_telemetry': stay_telemetry(rows),
            'explained_variance_mean_last10': _mean(ev[-10:]), 'explained_variance_curve': ev[::every],
            'movement_entropy_mean_last10': _mean(ent[-10:]), 'movement_entropy_curve': ent[::every],
            'train_mask_activity': train_mask_activity(rows)}


def _eval_block(d, seeds, prefix='eval', mask_on=True):
    reps, rows = [], []
    for es in seeds:
        p = d / f'{prefix}_{es}.report.jsonl.gz'
        if not p.exists():
            return None
        reps.append(read_gz(p)[0])
        tr = read_gz(d / f'{prefix}_{es}.trace.jsonl.gz')
        rows += tr if mask_on else expand(tr)   # mask-off traces are compacted (E12/M26 format)
    alive = [r['alive_frames'] for r in reps]
    audit = survival_dodge_audit.analyze(rows)['metrics']
    fz = idle_audit.analyze_v2(rows, movement_mask=mask_on)
    fz.pop('schema', None)
    out = {'per_seed_alive_frames': alive, 'mean_alive_frames': math.fsum(alive) / len(alive),
           'deaths': [r['deaths'] for r in reps], 'clears': sum(bool(r['cleared']) for r in reps),
           'timeouts_10k_not_clears': sum(bool(r['truncated']) for r in reps),
           'bombs_used': sum(r['bombs_used'] for r in reps),
           'audit_v2': {k: audit[k] for k in (
               'hit_transitions', 'pre_vulnerable_death_transitions', 'fatal_boundary_decisions',
               'fatal_outward_command_decisions', 'fraction_vulnerable_steps_near_boundary',
               'fraction_vulnerable_steps_command_outward', 'fraction_vulnerable_steps_pinned')},
           'freeze': fz, 'jitter_rule_pass': jitter_rule_pass(fz), 'unjustified_rule_pass': unjustified_rule_pass(fz),
           'gate_v2': fz['freeze_v2']['gate']}
    if mask_on:
        out['mask_intervention'] = mask_intervention(rows)
    return out


def _m26_reference():
    """Committed M26 mask-off values of E16 FIXED (T-20261128-114), for the report-only comparison."""
    r = json.loads((M26_DIR / 'result.json').read_text())
    ref = {}
    for seed in TRAIN_SEEDS:
        v = r['models'][f'fixed_{seed}']['mask_off']
        ref[str(seed)] = {'mean_alive_frames': v['mean_alive_frames'],
                          'outward_command_rate': v['outward_command_rate'],
                          'fatal_outward_command_decisions': v['audit_v2'].get('fatal_outward_command_decisions'),
                          'gate_v2': v['gate_v2']}
    return ref


def finalize(out):
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text())
    checks = json.loads((out / 'checks' / 'checks.json').read_text())
    e16 = json.loads((E16_DIR / 'result.json').read_text())
    res = {'schema': 'e18_stay_displacement_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'v22_env': preset('v2.2'), 'gamma': GAMMA, 'entropy': ENTROPY, 'candidates': {},
           'failed_jobs': [j for j in jobs if j.get('rc') not in (0, None)],
           'skipped_jobs': [j for j in jobs if j.get('skipped')],
           'control_source': 'e16_committed_T-20261128-109',
           'control_means_42152_42159': {str(k): v for k, v in E16_CONTROL.items()},
           'control_arm_mean': CONTROL_ARM_MEAN,
           'checks': {'detcheck': checks['detcheck'], 'decisions': checks['decisions']}}
    required_jobs = {(cand(s), 'train') for s in TRAIN_SEEDS} | {(cand(s), f'eval_{es}') for s in TRAIN_SEEDS
                                                                for es in EVAL_SEEDS}
    complete = not any((j['candidate'], j['job']) in required_jobs for j in res['failed_jobs'] + res['skipped_jobs'])
    means, jp, up, bombs = {}, {}, {}, 0
    for seed in TRAIN_SEEDS:
        c = cand(seed)
        d = out / c
        ent = {'decisions': sum(j.get('decisions') or 0 for j in jobs if j['candidate'] == c)}
        if (d / 'model.pt').exists():
            ent['model_sha256'] = sha256(d / 'model.pt')
        if (d / 'train.jsonl').exists():
            ent['training'] = _train_summary(d / 'train.jsonl')
        main = _eval_block(d, EVAL_MAIN)
        extra = _eval_block(d, EVAL_EXTRA)
        ent['eval_42152_42159'] = main
        ent['eval_42160_42167'] = extra
        ent['mask_off_42152_42159_report_only'] = _eval_block(d, EVAL_MAIN, prefix='maskoff', mask_on=False)
        if main is None or extra is None:
            complete = False
        if main is not None:
            means[seed] = main['mean_alive_frames']
            jp[seed], up[seed] = main['jitter_rule_pass'], main['unjustified_rule_pass']
            bombs += main['bombs_used']
            ec = e16['candidates'][f'fixed_{seed}']
            ef = ec['eval_42152_42159']['freeze']
            ent['vs_e16_fixed'] = {
                'control_mean': E16_CONTROL[seed], 'ratio': main['mean_alive_frames'] / E16_CONTROL[seed],
                'paired_diff_v22_minus_control': [x - y for x, y in zip(main['per_seed_alive_frames'],
                                                                         ec['eval_42152_42159']['per_seed_alive_frames'])],
                'control_jitter_rate': ef['jitter_rate'], 'v22_jitter_rate': main['freeze']['jitter_rate'],
                'control_unjustified_stay_rate': ef['unjustified_stay_rate'],
                'v22_unjustified_stay_rate': main['freeze']['unjustified_stay_rate'],
                'control_stay_rate': ef['stay_rate'], 'v22_stay_rate': main['freeze']['stay_rate'],
                'control_gate_v2': ef['freeze_v2']['gate'],
                'control_stay_share_of_return': component_share(ec['training']['reward_component_totals_unscaled'], 'stay'),
                'control_ev_last10': ec['training']['explained_variance_mean_last10']}
        res['candidates'][c] = ent
    res['means_42152_42159'] = {str(s): v for s, v in means.items()}
    res['arm_mean_v22'] = _mean(list(means.values())) if len(means) == 3 else None
    res['bombs_v22_42152_42159'] = bombs
    res['m26_e16_mask_off_reference'] = _m26_reference()
    if complete:
        res['verdict'], res['reason'] = verdict(means, jp, up, bombs, True)
        res['jitter_rule_pass_count'] = sum(bool(jp[s]) for s in TRAIN_SEEDS)
        res['unjustified_rule_pass_count'] = sum(bool(up[s]) for s in TRAIN_SEEDS)
        res['fallback'] = fallback(res['verdict'], res['jitter_rule_pass_count'],
                                   res['arm_mean_v22'] / CONTROL_ARM_MEAN)
    else:
        res['verdict'], res['reason'] = verdict(None, None, None, None, False)
    res['means'] = res['means_42152_42159']
    res['decisions_total'] = sum(j.get('decisions') or 0 for j in jobs)
    (out / 'result.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    return res


def cmd_recompute(a):
    out = pathlib.Path(a.out_dir)
    committed = json.loads((out / 'result.json').read_text())
    again = json.loads(json.dumps(finalize(out), sort_keys=True))
    ok = again == committed
    print(json.dumps({'result_reproduced': ok}))
    return 0 if ok else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    for name in ('checks', 'run', 'train', 'episode'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
        if name in ('checks', 'run'):
            s.add_argument('--out-dir', required=True)
        if name == 'run':
            s.add_argument('--train-only', action='store_true',
                           help='phase 1: train the 3 candidates only; a later plain `run` resumes with the evals')
        if name == 'train':
            s.add_argument('--arm', choices=['v22', 'detcheck', 'smoke'], required=True)
            s.add_argument('--seed', type=int, choices=TRAIN_SEEDS, required=True)
            s.add_argument('--out', required=True)
            s.add_argument('--log', required=True)
            s.add_argument('--steps', type=int, default=2048)
        if name == 'episode':
            s.add_argument('--model', required=True)
            s.add_argument('--eval-seed', type=int, required=True)
            s.add_argument('--mask', choices=['on', 'off'], required=True)
            s.add_argument('--out-prefix', required=True)
    for name in ('finalize', 'recompute'):
        s = sub.add_parser(name)
        s.add_argument('out_dir')
    a = p.parse_args(argv)
    if a.mode == 'finalize':
        res = finalize(a.out_dir)
        print(json.dumps({k: res[k] for k in ('verdict', 'reason', 'means')}, indent=1))
        return 0
    return {'checks': cmd_checks, 'run': cmd_run, 'train': cmd_train, 'episode': cmd_episode,
            'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
