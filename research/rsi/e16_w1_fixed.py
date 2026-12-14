#!/usr/bin/env python3
"""M22 / E16: PPO v2.1 from scratch with the wall mask really on in training (W-1 fix re-test)
(claude/taisei-rsi-worker-brief-20261129-i.md, task M22).

Preregistration: ledger PREREGISTRATION below. Rebuilt simulator (public Taisei 5668c41b + patch),
Stage 1 Easy, Reimu A, 1-frame actions, 10k-frame episode cap. One process per training run and per
evaluation episode; independent jobs run in parallel up to nproc (strategy §7).

Hypothesis H22: with the wall mask applied to the current state during training, PPO v2.1 from
scratch survives longer and relies far less on the evaluation mask than the same PPO trained with
the stale mask (defect W-1, fixed in T-20261128-106).

Single factor = the W-1 fix. Arm FIXED: E14's shared arm settings exactly (REWARD_PRESETS['v2.1'],
  shared SkillActorCritic, wall mask (ppo_v2, margin 12) in rollout/update, skills forced NONE,
  entropy 0.01, gamma 0.999, rollout 512, lr 3e-4, torch_ppo PPO defaults, training game seeds 47000+
  cycled in 47000-47999, torch threads 1) with legacy_stale_mask_obs=False, 1,000,000 decisions,
  torch seeds 48800 / 48900 / 49000. mask_telemetry=True (report only: per-rollout count of
  decisions where the applied mask removed >= 1 action).
Control: committed E14 shared_48800/48900/49000 (T-20261128-94; 1585.25 / 2012.875 / 2689.875 on
  42152-42159), valid only because the determinism check (`checks`) passed before the
  preregistration: E14 shared_48800 re-trained with the current code and legacy_stale_mask_obs=True
  for its first 40 rollouts = 20,480 decisions; every committed log key identical row by row (the
  check also logs training-time mask activity under the legacy flag, compared separately).
Control mechanism reference (`checks`): the committed E14 shared models re-evaluated on 42152-42159
  with trace_unmasked_argmax (deterministic): survival and the movement-action sequence must equal
  the committed traces exactly (pipeline check); gives the control mask-intervention rate.
Evaluation: deterministic argmax, skills NONE, wall mask ON, no noise, 10k cap, traces with risk
  scores and the pre-mask argmax; dev seeds 42152-42159 (matched with E14, used by the criteria)
  and 42160-42167 (reported separately). FREEZE gate v2 (idle_audit.analyze_v2, movement_mask=True),
  mask-intervention rate (share of evaluation decisions whose unmasked argmax was masked; per
  candidate pooled over its 8 seeds 42152-42159; arm value = mean of the 3 candidates), audit v2.
Budget: <= 1,200,000 decisions per candidate incl. failed attempts (1M + 16 x <= 10k); every job
  <= 2 h (timeout = failure, not evidence).

Preregistered criteria (brief M22, unchanged; 8-seed means 42152-42159, FIXED vs control, paired by
torch seed):
  SUPPORTED   mean(FIXED) >= 1.2 x mean(control) AND FIXED > control on >= 2/3 seeds AND mean
              mask-intervention rate of FIXED <= 0.5 x control's AND Bombs = 0.
  FALSIFIED   mean(FIXED) <= 1.05 x mean(control) OR FIXED loses (FIXED < control) on >= 2/3.
  otherwise INDETERMINATE; any incomplete candidate -> INDETERMINATE.
Reported regardless: gate v2 per candidate (stay / unjustified stay / jitter / streak), jitter vs E14,
  EV curve, last-25% slope, fatal outward-wall commands (must stay 0), training-time mask activity.
Fallback statements (brief): FIXED passes the gate v2 jitter rule but not survival -> next step is
  the leave-one-out ablations on the fixed code; FIXED jitter > teacher + 0.10 -> record "dithering
  is not a wall artefact".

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

PREREGISTRATION = 'T-20261128-107'
TASK_ID = 'M22'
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
E14_DIR = HERE / 'evidence' / 'e14_ppo_core_20261129'
E14_CONTROL = {48800: 1585.25, 48900: 2012.875, 49000: 2689.875}   # T-20261128-94
HEURISTIC_42152_42159 = 1654.75
SUPPORT_RATIO, FALSIFY_RATIO, MI_RATIO = 1.2, 1.05, 0.5
TELEMETRY_KEY = 'train_mask_activity'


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


def v21_env():
    from native_rl.env import REWARD_PRESETS
    return dict(REWARD_PRESETS['v2.1'])


def cand(seed):
    return f'fixed_{seed}'


# ------------------------------------------------------------------ pure (tested)
def _mean(v):
    v = [x for x in v if x is not None]
    return math.fsum(v) / len(v) if v else None


def verdict(fixed, control, mi_fixed, mi_control, bombs, complete):
    """fixed/control: {seed: 8-seed mean}; mi_*: {seed: mask-intervention rate}; bombs: FIXED Bombs
    on 42152-42159."""
    if not complete:
        return 'INDETERMINATE', 'incomplete candidate (failed/timeout job or budget skip)'
    f = [fixed[s] for s in TRAIN_SEEDS]
    c = [control[s] for s in TRAIN_SEEDS]
    mf, mc = math.fsum(f) / 3, math.fsum(c) / 3
    wins = sum(x > y for x, y in zip(f, c))
    losses = sum(x < y for x, y in zip(f, c))
    ratio = mf / mc if mc else float('inf')
    mif, mic = _mean([mi_fixed[s] for s in TRAIN_SEEDS]), _mean([mi_control[s] for s in TRAIN_SEEDS])
    mi_ok = mif is not None and mic is not None and mif <= MI_RATIO * mic
    if mf >= SUPPORT_RATIO * mc and wins >= 2 and mi_ok and bombs == 0:
        return 'SUPPORTED', (f'ratio {ratio:.3f} >= 1.2, FIXED wins {wins}/3, mask-intervention '
                             f'{mif:.4f} <= 0.5 x {mic:.4f}, Bombs 0')
    if mf <= FALSIFY_RATIO * mc or losses >= 2:
        return 'FALSIFIED', f'ratio {ratio:.3f} (<= 1.05?) ; FIXED loses {losses}/3'
    return 'INDETERMINATE', (f'ratio {ratio:.3f}, FIXED wins {wins}/3, mask-intervention '
                             f'{mif} vs {mic} (ok={mi_ok}), Bombs {bombs}')


def mask_intervention(rows):
    d = [r for r in rows if r.get('mask_intervened') is not None]
    hit = sum(bool(r['mask_intervened']) for r in d)
    return {'decisions': len(d), 'intervened': hit, 'rate': hit / len(d) if d else None}


def detcheck_compare(new_rows, committed_rows, n=DETCHECK_ROLLOUTS, ignore=(TELEMETRY_KEY,)):
    """Exact comparison of the first n train-log rows on every committed key; keys in `ignore`
    (report-only telemetry absent from the committed log) are excluded and must be new."""
    if len(new_rows) < n or len(committed_rows) < n:
        return {'identical': False, 'reason': f'too few rows ({len(new_rows)} new, {len(committed_rows)} committed)'}
    for i in range(n):
        a = {k: v for k, v in new_rows[i].items() if k not in ignore}
        if any(k in committed_rows[i] for k in ignore) or a != committed_rows[i]:
            keys = sorted(k for k in set(a) | set(committed_rows[i]) if a.get(k) != committed_rows[i].get(k))
            return {'identical': False, 'first_mismatch_row': i + 1, 'mismatch_keys': keys}
    return {'identical': True, 'rows_compared': n, 'decisions_compared': new_rows[n - 1]['steps'],
            'ignored_report_only_keys': list(ignore)}


def train_mask_activity(rows):
    t = [r[TELEMETRY_KEY] for r in rows if r.get(TELEMETRY_KEY)]
    n = sum(x['decisions'] for x in t)
    k = sum(x['mask_removed_any'] for x in t)
    tenth = max(1, len(t) // 10)
    share = lambda xs: (sum(x['mask_removed_any'] for x in xs) / sum(x['decisions'] for x in xs)
                        if xs and sum(x['decisions'] for x in xs) else None)
    return {'decisions': n, 'mask_removed_any': k, 'share': k / n if n else None,
            'share_first_10pct_rollouts': share(t[:tenth]), 'share_last_10pct_rollouts': share(t[-tenth:])}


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


def shaping_share(components):
    keys = ('survival', 'death', 'bomb', 'graze', 'damage', 'win', 'shaping', 'stay')
    denom = math.fsum(abs(components.get(k, 0.0)) for k in keys)
    return abs(components.get('shaping', 0.0)) / denom if denom else 0.0


def jitter_rule_pass(freeze):
    return freeze['jitter_rate'] <= freeze['freeze_v2']['jitter_limit']


def gate_summary(rows):
    fz = idle_audit.analyze_v2(rows, movement_mask=True)
    fz.pop('schema', None)
    return fz


# ------------------------------------------------------------------ native children
def _cfg(a):
    from native_rl.env import EnvConfig
    return EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=STAGE, difficulty=EASY,
                     practice=False, max_frames=MAX_EPISODE, **v21_env())


def cmd_train(a):
    import torch
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    common = dict(rollout_steps=ROLLOUT, learning_rate=3e-4, seed=a.seed, gamma=GAMMA, log_path=a.log,
                  policy_type='skill', skill_action_mask=True, entropy_coef=ENTROPY, movement_mask=True,
                  force_skill_none=True, game_seed_base=GAME_SEED_BASE, architecture='shared',
                  mask_telemetry=True)
    if a.arm == 'fixed':
        torch_ppo.train(_cfg(a), outfile=a.out, total_steps=TRAIN_DECISIONS, legacy_stale_mask_obs=False, **common)
    elif a.arm == 'detcheck':    # E14 shared_48800, first 40 rollouts, current code, legacy flag
        torch_ppo.train(_cfg(a), outfile=a.out, total_steps=DETCHECK_ROLLOUTS * ROLLOUT,
                        legacy_stale_mask_obs=True, **common)
    else:
        raise SystemExit('unknown arm')


def cmd_episode(a):
    import torch
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    if a.eval_seed in SEALED or a.eval_seed not in EVAL_SEEDS:
        sys.exit('development evaluation seeds 42152-42167 only')
    if a.arm == 'control' and a.eval_seed not in EVAL_MAIN:
        sys.exit('control re-evaluation is on 42152-42159 only')
    trace = []
    reports = torch_ppo.evaluate(_cfg(a), a.model, episodes=1, seed=a.eval_seed, sampled=False,
                                 trace_callback=trace.append, force_skill_none=True, movement_mask=True,
                                 trace_scores=(a.arm == 'fixed'), trace_unmasked_argmax=True)
    if a.arm == 'control':   # compact: only what the pipeline check and the mask rate need
        trace = [{k: r.get(k) for k in ('action_index', 'movement_action', 'movement_argmax_unmasked',
                                        'mask_intervened')} for r in trace]
    write_gz(a.out_prefix + '.trace.jsonl.gz', trace)
    write_gz(a.out_prefix + '.report.jsonl.gz', reports)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def run_queue(specs, nproc, jobs, jobs_path):
    """specs: dicts with candidate, job, cmd, err, after(rc), ready() -> bool. Starts the first ready
    pending spec whenever a slot is free (an eval waits for its candidate's training)."""
    pending, running = list(specs), []
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    while pending or running:
        while len(running) < nproc:
            sp = next((s for s in pending if s['ready']()), None)
            if sp is None:
                break
            pending.remove(sp)
            if sp.get('gate') and not sp['gate']():
                jobs.append({'candidate': sp['candidate'], 'job': sp['job'], 'skipped': 'dependency_failed'})
                jobs_path.write_text(json.dumps(jobs, indent=1) + '\n')
                continue
            errf = open(sp['err'], 'w')
            p = subprocess.Popen(sp['cmd'], stdout=subprocess.DEVNULL, stderr=errf, env=env)
            running.append((sp, p, time.time(), errf))
        if not running and pending:
            for sp in pending:   # dependencies failed: never runnable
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
    """Pre-preregistration: determinism check + control re-evaluation (pipeline check)."""
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    jobs_path = out / 'jobs.json'
    jobs = []
    log = out / 'detcheck_shared_48800.train.jsonl'
    log.unlink(missing_ok=True)
    specs = [{'candidate': 'detcheck', 'job': 'train', 'err': str(out / 'detcheck.stderr.txt'),
              'cmd': [sys.executable, __file__, 'train', '--arm', 'detcheck', '--seed', '48800',
                      '--out', str(out / 'detcheck_model.pt'), '--log', str(log)] + _lib(a),
              'after': lambda rc: {'decisions': DETCHECK_ROLLOUTS * ROLLOUT}, 'ready': lambda: True}]
    for seed in TRAIN_SEEDS:
        d = out / f'control_shared_{seed}'
        d.mkdir(exist_ok=True)
        for es in EVAL_MAIN:
            prefix = str(d / f'eval_{es}')
            specs.append({'candidate': f'control_shared_{seed}', 'job': f'eval_{es}', 'err': prefix + '.stderr.txt',
                          'cmd': [sys.executable, __file__, 'episode', '--arm', 'control', '--model',
                                  str(E14_DIR / f'shared_{seed}' / 'model.pt'), '--eval-seed', str(es),
                                  '--out-prefix', prefix] + _lib(a),
                          'after': _eval_after(prefix), 'ready': lambda: True})
    run_queue(specs, os.cpu_count() or 1, jobs, jobs_path)
    (out / 'detcheck_model.pt').unlink(missing_ok=True)
    res = checks_summary(pathlib.Path(a.out_dir))
    res['library_sha256'] = sha256(a.library)
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: res[k] for k in ('detcheck', 'control_pipeline_check_pass', 'control_mask_intervention')}, indent=1))
    return 0 if res['detcheck'].get('identical') and res['control_pipeline_check_pass'] else 1


def checks_summary(root):
    out = pathlib.Path(root) / 'checks'
    jobs = json.loads((out / 'jobs.json').read_text())
    res = {'jobs': len(jobs), 'failed_jobs': [j for j in jobs if j.get('rc') != 0],
           'decisions': sum(j.get('decisions') or 0 for j in jobs),
           'committed_e14_log_sha256': sha256(E14_DIR / 'shared_48800' / 'train.jsonl')}
    log = out / 'detcheck_shared_48800.train.jsonl'
    if log.exists():
        new = read_jsonl(log)
        res['detcheck'] = detcheck_compare(new, read_jsonl(E14_DIR / 'shared_48800' / 'train.jsonl'))
        res['detcheck']['legacy_train_mask_activity'] = train_mask_activity(new)
    else:
        res['detcheck'] = {'identical': False, 'reason': 'no log'}
    committed = json.loads((E14_DIR / 'result.json').read_text())
    ok, cm, mi = True, {}, {}
    for seed in TRAIN_SEEDS:
        d = out / f'control_shared_{seed}'
        c = committed['candidates'][f'shared_{seed}']
        alive, acts_equal, rows = [], [], []
        for es in EVAL_MAIN:
            rep = read_gz(d / f'eval_{es}.report.jsonl.gz')[0]
            tr = read_gz(d / f'eval_{es}.trace.jsonl.gz')
            ref = read_gz(E14_DIR / f'shared_{seed}' / f'eval_{es}.trace.jsonl.gz')
            alive.append(rep['alive_frames'])
            acts_equal.append([r['movement_action'] for r in tr] == [r['movement_action'] for r in ref])
            rows += tr
        same = alive == c['per_seed_alive_frames'] and all(acts_equal)
        ok = ok and same
        m = mask_intervention(rows)
        mi[str(seed)] = m
        cm[str(seed)] = {'per_seed_alive_frames': alive, 'committed': c['per_seed_alive_frames'],
                         'movement_action_sequences_identical': sum(acts_equal), 'pass': same,
                         'model_sha256': sha256(E14_DIR / f'shared_{seed}' / 'model.pt'),
                         'model_sha256_matches_e14': sha256(E14_DIR / f'shared_{seed}' / 'model.pt') == c['model_sha256']}
        ok = ok and cm[str(seed)]['model_sha256_matches_e14']
    res['control_reeval'] = cm
    res['control_pipeline_check_pass'] = ok and not res['failed_jobs']
    res['control_mask_intervention'] = mi
    res['control_mask_intervention_mean'] = _mean([mi[str(s)]['rate'] for s in TRAIN_SEEDS])
    return res


def cmd_run(a):
    import torch
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    checks = json.loads((out / 'checks' / 'checks.json').read_text())
    if not (checks['detcheck'].get('identical') and checks['control_pipeline_check_pass']):
        sys.exit('pre-preregistration checks did not pass: the control must be run fresh (not implemented)')
    jobs_path = out / 'jobs.json'
    jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else []
    nproc = os.cpu_count() or 1
    prov = {'library_sha256': sha256(a.library), 'preregistration': PREREGISTRATION, 'torch': torch.__version__,
            'torch_threads_per_process': 1, 'nproc': nproc, 'python': sys.version.split()[0],
            'repo_head_at_run': subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                                               capture_output=True, text=True).stdout.strip()}
    (out / 'provenance.json').write_text(json.dumps(prov, indent=1) + '\n')
    done = {(j['candidate'], j['job']) for j in jobs}
    spent = {cand(s): sum(j.get('decisions') or 0 for j in jobs if j['candidate'] == cand(s)) for s in TRAIN_SEEDS}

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
            spent[c] += TRAIN_DECISIONS
            specs.append({'candidate': c, 'job': 'train', 'err': str(d / 'train.stderr.txt'),
                          'cmd': [sys.executable, __file__, 'train', '--arm', 'fixed', '--seed', str(seed),
                                  '--out', str(d / 'model.pt'), '--log', str(d / 'train.jsonl')] + _lib(a),
                          'after': lambda rc: {'decisions': TRAIN_DECISIONS}, 'ready': lambda: True})
    for seed in TRAIN_SEEDS:
        c = cand(seed)
        d = out / c
        for es in EVAL_SEEDS:
            if (c, f'eval_{es}') in done:
                continue
            if spent[c] + MAX_EPISODE > CAP:
                jobs.append({'candidate': c, 'job': f'eval_{es}', 'skipped': 'budget'})
                continue
            spent[c] += MAX_EPISODE   # reserve the cap; the record holds the actual frames
            prefix = str(d / f'eval_{es}')
            ready = trained(c)
            specs.append({'candidate': c, 'job': f'eval_{es}', 'err': prefix + '.stderr.txt',
                          'cmd': [sys.executable, __file__, 'episode', '--arm', 'fixed', '--model',
                                  str(d / 'model.pt'), '--eval-seed', str(es), '--out-prefix', prefix] + _lib(a),
                          'after': _eval_after(prefix),
                          'ready': (lambda r=ready, c=c: r() or train_failed(c)),
                          'gate': (lambda r=ready: r())})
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
            'reward_component_totals_unscaled': comp, 'shaping_share': shaping_share(comp) if comp else None,
            'explained_variance_mean_last10': _mean(ev[-10:]), 'explained_variance_curve': ev[::every],
            'movement_entropy_mean_last10': _mean(ent[-10:]), 'movement_entropy_curve': ent[::every],
            'train_mask_activity': train_mask_activity(rows)}


def _eval_block(d, seeds, traces_out=None):
    reps, rows = [], []
    for es in seeds:
        p = d / f'eval_{es}.report.jsonl.gz'
        if not p.exists():
            return None
        reps.append(read_gz(p)[0])
        rows += read_gz(d / f'eval_{es}.trace.jsonl.gz')
    alive = [r['alive_frames'] for r in reps]
    audit = survival_dodge_audit.analyze(rows)['metrics']
    fz = gate_summary(rows)
    return {'per_seed_alive_frames': alive, 'mean_alive_frames': math.fsum(alive) / len(alive),
            'deaths': [r['deaths'] for r in reps], 'clears': sum(bool(r['cleared']) for r in reps),
            'timeouts_10k_not_clears': sum(bool(r['truncated']) for r in reps),
            'bombs_used': sum(r['bombs_used'] for r in reps),
            'audit_v2': {k: audit[k] for k in (
                'hit_transitions', 'pre_vulnerable_death_transitions', 'fatal_boundary_decisions',
                'fatal_outward_command_decisions', 'fraction_vulnerable_steps_near_boundary',
                'fraction_vulnerable_steps_command_outward', 'fraction_vulnerable_steps_pinned')},
            'freeze': fz, 'jitter_rule_pass': jitter_rule_pass(fz), 'mask_intervention': mask_intervention(rows)}


def finalize(out):
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text())
    checks = json.loads((out / 'checks' / 'checks.json').read_text())
    e14 = json.loads((E14_DIR / 'result.json').read_text())
    res = {'schema': 'e16_w1_fixed_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'v21_env': v21_env(), 'gamma': GAMMA, 'entropy': ENTROPY, 'candidates': {},
           'failed_jobs': [j for j in jobs if j.get('rc') not in (0, None)],
           'skipped_jobs': [j for j in jobs if j.get('skipped')],
           'control_source': 'e14_committed_T-20261128-94', 'control_means_42152_42159': {str(k): v for k, v in E14_CONTROL.items()},
           'checks': {'detcheck': checks['detcheck'], 'control_pipeline_check_pass': checks['control_pipeline_check_pass'],
                      'control_mask_intervention': checks['control_mask_intervention'],
                      'control_mask_intervention_mean': checks['control_mask_intervention_mean'],
                      'decisions': checks['decisions']},
           'references_42152_42159': {'heuristic': HEURISTIC_42152_42159}}
    complete = not res['failed_jobs'] and not res['skipped_jobs']
    fixed, mi_fixed, bombs = {}, {}, 0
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
        if main is None or extra is None:
            complete = False
        ent['eval_42152_42159'] = main
        ent['eval_42160_42167'] = extra
        if main is not None:
            fixed[seed] = main['mean_alive_frames']
            mi_fixed[seed] = main['mask_intervention']['rate']
            bombs += main['bombs_used']
            ec = e14['candidates'][f'shared_{seed}']
            ent['vs_control'] = {
                'control_mean': E14_CONTROL[seed], 'ratio': main['mean_alive_frames'] / E14_CONTROL[seed],
                'paired_diff_fixed_minus_control': [x - y for x, y in zip(main['per_seed_alive_frames'],
                                                                           ec['per_seed_alive_frames'])],
                'control_jitter_rate': ec['freeze']['jitter_rate'], 'fixed_jitter_rate': main['freeze']['jitter_rate'],
                'control_gate_v2': ec['freeze']['freeze_v2']['gate'],
                'control_mask_intervention_rate': checks['control_mask_intervention'][str(seed)]['rate'],
                'control_ev_last10': ec['training']['explained_variance_mean_last10'],
                'control_last_quarter_slope': ec['training']['last_quarter_slope_alive_frames_per_100k']}
        res['candidates'][c] = ent
    mi_control = {s: checks['control_mask_intervention'][str(s)]['rate'] for s in TRAIN_SEEDS}
    res['means_42152_42159'] = {str(s): v for s, v in fixed.items()}
    res['arm_mean_fixed'] = _mean(list(fixed.values())) if len(fixed) == 3 else None
    res['arm_mean_control'] = math.fsum(E14_CONTROL.values()) / 3
    res['mask_intervention_mean_fixed'] = _mean(list(mi_fixed.values())) if len(mi_fixed) == 3 else None
    res['mask_intervention_mean_control'] = _mean(list(mi_control.values()))
    res['bombs_fixed_42152_42159'] = bombs
    if complete:
        res['verdict'], res['reason'] = verdict(fixed, E14_CONTROL, mi_fixed, mi_control, bombs, True)
        gp = [res['candidates'][cand(s)]['eval_42152_42159']['jitter_rule_pass'] for s in TRAIN_SEEDS]
        res['fallback'] = {
            'jitter_rule_pass_count': sum(gp),
            'dithering_is_not_a_wall_artefact': sum(gp) == 0,
            'fixed_passes_jitter_but_not_survival': (sum(gp) >= 2 and res['verdict'] != 'SUPPORTED')}
    else:
        res['verdict'], res['reason'] = verdict(None, None, None, None, None, False)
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
        if name == 'train':
            s.add_argument('--arm', choices=['fixed', 'detcheck'], required=True)
            s.add_argument('--seed', type=int, choices=TRAIN_SEEDS, required=True)
            s.add_argument('--out', required=True)
            s.add_argument('--log', required=True)
        if name == 'episode':
            s.add_argument('--arm', choices=['fixed', 'control'], required=True)
            s.add_argument('--model', required=True)
            s.add_argument('--eval-seed', type=int, required=True)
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
