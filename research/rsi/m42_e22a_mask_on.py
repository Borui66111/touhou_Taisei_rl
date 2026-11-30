#!/usr/bin/env python3
"""M42: E22a with the wall mask at evaluation (claude/taisei-rsi-worker-brief-20261130-e.md, task M42).

New hypothesis on committed checkpoints (no training). The committed M38 verdict (H38 INDETERMINATE,
T-20261128-141) is not changed by this task. Preregistration: ledger PREREGISTRATION below.
Rebuilt simulator (public Taisei 5668c41b + patch), Stage 1 Easy, Reimu A, 1-frame actions, 10k-frame episode cap,
skills forced NONE. One process per episode; independent episodes run in parallel up to nproc (strategy §7).

H42: with the eval-time wall mask, the E22a children keep their survival and lose their wall deaths.

Arms: the three committed E22a model.pt files (research/rsi/evidence/e22a_v3m3_dagger_20261130/
  e22a_v3m3_of_{48500,48600,48700}/model.pt; sha256 checked against that dir's SHA256SUMS before every episode).
Evaluation = E17's evaluation path exactly (e17_ppo_aux_oracle.cmd_eval_episode, unchanged: torch_ppo.evaluate,
  REWARD_PRESETS['v2.1'] env config (reward does not affect actions), deterministic argmax, movement_mask=True,
  force_skill_none=True, trace_scores=True (E2 shadow scores), trace_unmasked_argmax=True, rows compacted with
  e12.compact_row), all 16 dev seeds 42152-42167, 10k cap.
  Read-only observer (report only, does not change actions): at every step the v3-m3 scores
  (risk_aware_scores_geom(obs, m36.raw_enemy_bullets(env, obs), margin=3), the M36/E22a plumbing, fail-closed
  alignment) are computed from the pre-step snapshot and stored compacted (best, chosen, first argmax) next to
  the trace, so gate v2 can be computed with BOTH shadows (brief -e).
Pipeline check (`checks`, before the preregistration): the same child (observer on) re-evaluates committed E22b
  v3m3_aux_48600 on seed 42152 and must reproduce its committed report (alive frames) and its committed
  compacted trace row for row (identical trace).
Report: mean alive, deaths, Bombs, truncations, clears, mask-intervention rate, fatal outward-wall commands
  (survival_dodge_audit, as E22a), beyond-teacher seeds vs E2 (T-66 per seed, 10k cap) and vs v3-m3 (M37 per-seed
  values, which were measured at a 20k cap), gate v2 (idle_audit.analyze_v2, movement_mask=True) with the E2 and
  the v3-m3 shadow, paired change vs E22b (same 16 seeds, both mask on; report only, not a matched comparison).

Criteria (brief M42 verbatim; paired by parent against E22a's committed unmasked means
  6508.1875 / 7289.125 / 6482.5625):
  SUPPORTED   mean_masked >= 0.95 x mean_unmasked on 3/3 parents AND 0 fatal outward-wall commands in all 48
              episodes AND Bombs 0.
  FALSIFIED   mean_masked < 0.90 x mean_unmasked on >= 2/3 parents.
  otherwise INDETERMINATE. Any missing / failed / budget-skipped episode -> INDETERMINATE (incomplete; an
  infrastructure failure is not evidence).
Budget: 48 episodes x 10k = 0.48M worst case; hard stop 0.5M decisions (episodes still running are charged at
  their 10k cap before a new one is launched). Every job <= 2 h.

Modes: checks (pre-preregistration) / run / episode (child) / finalize / recompute (pure).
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

PREREGISTRATION = 'T-20261128-144'
TASK_ID = 'M42'
EVAL_SEEDS = list(range(42152, 42168))
SEALED = set(range(43000, 43100))
PARENTS = [48500, 48600, 48700]
MAX_EPISODE = 10_000
JOB_TIMEOUT_S = 2 * 3600
HARD_STOP = 500_000
MARGIN = 3
KEEP_RATIO = 0.95
FALSIFY_RATIO = 0.90
E22A_DIR = HERE / 'evidence' / 'e22a_v3m3_dagger_20261130'
E22B_DIR = HERE / 'evidence' / 'e22b_v3m3_aux_20261130'
M37_DIR = HERE / 'evidence' / 'm37_teacher_policy_20261130'
T66 = HERE / 'evidence' / 'e7_dagger_a3_baselines_20261127.json'
PIPELINE_MODEL = 'pipe_v3m3_aux_48600'
PIPELINE_SEED = 42152


def models():
    """name -> (source evidence dir, candidate dir name)."""
    m = {f'e22a_{p}': (E22A_DIR, f'e22a_v3m3_of_{p}') for p in PARENTS}
    m[PIPELINE_MODEL] = (E22B_DIR, 'v3m3_aux_48600')
    return m


MODELS = models()
ARMS = [f'e22a_{p}' for p in PARENTS]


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


def committed_sha(name):
    d, cdir = MODELS[name]
    for line in (d / 'SHA256SUMS').read_text().splitlines():
        digest, _, rel = line.partition('  ')
        if rel.strip() == f'{cdir}/model.pt':
            return digest
    raise KeyError(f'{cdir}/model.pt not in {d}/SHA256SUMS')


def model_path(name):
    d, cdir = MODELS[name]
    return d / cdir / 'model.pt'


# ------------------------------------------------------------------ pure (tested)
def _mean(v):
    v = list(v)
    return math.fsum(v) / len(v) if v else None


def first_argmax(values):
    best, bi = None, 0
    for i, v in enumerate(values):
        if best is None or v > best:
            best, bi = v, i
    return bi


def compact_scores(scores, move):
    return {'best': max(scores), 'chosen': scores[int(move)], 'argmax': first_argmax(scores)}


def with_shadow(rows, shadow):
    """Trace rows (compacted) with pre.risk_compact replaced by another shadow's compact scores (same 3 values
    e12.expand_row needs). Rows without risk_compact (non-vulnerable) are left as they are."""
    if len(rows) != len(shadow):
        raise ValueError('trace / shadow length mismatch')
    out = []
    for r, s in zip(rows, shadow):
        pre = r.get('pre')
        if isinstance(pre, dict) and 'risk_compact' in pre:
            if int(s['move']) != int(r['movement_action']):
                raise ValueError('shadow move does not match the trace movement action')
            r = dict(r, pre=dict(pre, risk_compact={k: s[k] for k in ('best', 'chosen', 'argmax')}))
        out.append(r)
    return out


def verdict(unmasked, masked, fatal_outward_total, bombs_total, complete):
    """unmasked / masked: {parent: 16-seed mean}."""
    ratio = {p: masked[p] / unmasked[p] for p in masked if p in unmasked}
    ev = {'ratio_masked_over_unmasked': {str(p): r for p, r in ratio.items()},
          'parents_ge_0.95': sum(r >= KEEP_RATIO for r in ratio.values()),
          'parents_lt_0.90': sum(r < FALSIFY_RATIO for r in ratio.values()),
          'fatal_outward_total': fatal_outward_total, 'bombs_total': bombs_total, 'evaluation_complete': complete}
    if not complete or len(ratio) != len(PARENTS):
        return 'INDETERMINATE', dict(ev, reason='incomplete evaluation (infrastructure failure is not evidence)')
    if ev['parents_ge_0.95'] == len(PARENTS) and fatal_outward_total == 0 and bombs_total == 0:
        return 'SUPPORTED', dict(ev, reason='ratio >= 0.95 on 3/3, 0 fatal outward-wall commands, Bombs 0')
    if ev['parents_lt_0.90'] >= 2:
        return 'FALSIFIED', dict(ev, reason='ratio < 0.90 on >= 2/3 parents')
    return 'INDETERMINATE', dict(ev, reason='neither SUPPORTED nor FALSIFIED')


# ------------------------------------------------------------------ references
def e22a_unmasked():
    r = json.loads((E22A_DIR / 'result.json').read_text())['candidates']
    out = {}
    for p in PARENTS:
        c = r[f'e22a_v3m3_of_{p}']
        out[p] = {'mean': c['mean_alive'], 'per_seed': {s['seed']: s['alive'] for s in c['per_seed']},
                  'fatal_outward': c['fatal_outward_command_decisions'], 'bombs': c['bombs_used'],
                  'deaths': c['deaths']}
    return out


def e22b_masked():
    r = json.loads((E22B_DIR / 'result.json').read_text())['candidates']
    return {p: {'mean': r[f'v3m3_aux_{p}']['mean_alive'],
                'per_seed': {s['seed']: s['alive'] for s in r[f'v3m3_aux_{p}']['per_seed']}} for p in PARENTS}


def teacher_refs():
    t66 = json.loads(T66.read_text())['arms']['e2_risk_teacher']['per_seed_alive_frames']
    e2 = {s: t66[i] for i, s in enumerate(EVAL_SEEDS)}
    a = json.loads((M37_DIR / 'result.json').read_text())['arms']
    m3 = {}
    for arm in ('s1_m36seeds_m3', 's1_primary_m3'):
        for s, v in zip(a[arm]['seeds'], a[arm]['per_seed_alive_frames']):
            m3[int(s)] = v
    if sorted(m3) != EVAL_SEEDS:
        raise ValueError('M37 v3-m3 per-seed values do not cover the 16 dev seeds')
    return e2, m3


# ------------------------------------------------------------------ native child
def cmd_episode(a):
    import torch
    from native_rl import torch_ppo
    import e17_ppo_aux_oracle as e17
    import m36_teacher_geom as m36
    from risk_aware_teacher import risk_aware_scores_geom
    torch.set_num_threads(1)
    if a.eval_seed in SEALED or a.eval_seed not in EVAL_SEEDS:
        sys.exit('development evaluation seeds 42152-42167 only')
    path = model_path(a.model)
    if sha256(path) != committed_sha(a.model):
        sys.exit(f'model sha256 mismatch for {path}')
    shadow = []

    class SpyEnv(torch_ppo.TaiseiEnv):  # read-only observer: computes v3-m3 scores, never changes the action
        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            self._spy_obs = obs
            return obs, info

        def step(self, action):
            obs = self._spy_obs
            sc = [float(x) for x in risk_aware_scores_geom(obs, m36.raw_enemy_bullets(self, obs), MARGIN)]
            move = int(action[0] if isinstance(action, (tuple, list)) else action)
            shadow.append(dict(compact_scores(sc, move), move=move))
            out = super().step(action)
            self._spy_obs = out[0]
            return out

    torch_ppo.TaiseiEnv = SpyEnv  # evaluate() looks the class up in its module globals
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, checkpoint=str(path),
                            seed=a.eval_seed, trace_out=a.out_prefix + '.trace.jsonl.gz',
                            report_out=a.out_prefix + '.report.jsonl.gz')
    e17.cmd_eval_episode(ns)
    rows = read_gz(ns.trace_out)
    if len(rows) != len(shadow):
        sys.exit('trace / v3-m3 shadow length mismatch')
    write_gz(a.out_prefix + '.v3m3.jsonl.gz', shadow)
    return 0


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def run_queue(specs, nproc, jobs, jobs_path, budget_ok):
    pending, running = list(specs), []
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    while pending or running:
        while len(running) < nproc and pending:
            sp = pending.pop(0)
            if not budget_ok(sp, len(running)):
                jobs.append({'model': sp['model'], 'job': sp['job'], 'skipped': 'budget_hard_stop'})
                jobs_path.write_text(json.dumps(jobs, indent=1) + '\n')
                continue
            errf = open(sp['err'], 'w')
            p = subprocess.Popen(sp['cmd'], stdout=subprocess.DEVNULL, stderr=errf, env=env)
            running.append((sp, p, time.time(), errf))
        time.sleep(0.5)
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
            rep = read_gz(sp['prefix'] + '.report.jsonl.gz')[0] if rc == 0 else None
            rec = {'model': sp['model'], 'job': sp['job'], 'rc': rc, 'wall_s': round(time.time() - t0, 1),
                   'decisions': rep['frames'] if rep else MAX_EPISODE,
                   'alive_frames': rep['alive_frames'] if rep else None}
            if rc == 0 and pathlib.Path(sp['err']).stat().st_size == 0:
                pathlib.Path(sp['err']).unlink()
            jobs.append(rec)
            jobs_path.write_text(json.dumps(jobs, indent=1) + '\n')
            print(json.dumps(rec), flush=True)


def _spec(a, name, seed, d, job):
    prefix = str(d / f'eval_{seed}')
    return {'model': name, 'job': job, 'prefix': prefix, 'err': prefix + '.stderr.txt',
            'cmd': [sys.executable, __file__, 'episode', *_lib(a), '--model', name, '--eval-seed', str(seed),
                    '--out-prefix', prefix]}


def cmd_checks(a):
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=False)
    d = out / PIPELINE_MODEL
    d.mkdir()
    jobs = []
    run_queue([_spec(a, PIPELINE_MODEL, PIPELINE_SEED, d, f'pipeline_{PIPELINE_SEED}')], 1, jobs,
              out / 'jobs.json', lambda sp, n: True)
    res = checks_summary(out)
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps(res, indent=1))
    return 0 if res['pipeline_check_pass'] else 1


def checks_summary(out):
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text())
    src, cdir = MODELS[PIPELINE_MODEL]
    com_rep = read_gz(src / cdir / f'eval_{PIPELINE_SEED}.report.jsonl.gz')
    com_tr = read_gz(src / cdir / f'eval_{PIPELINE_SEED}.trace.jsonl.gz')
    p = out / PIPELINE_MODEL / f'eval_{PIPELINE_SEED}'
    res = {'model': f'{src.name}/{cdir}/model.pt', 'model_sha256': committed_sha(PIPELINE_MODEL),
           'seed': PIPELINE_SEED, 'decisions': sum(j.get('decisions') or 0 for j in jobs)}
    try:
        rep = read_gz(str(p) + '.report.jsonl.gz')
        tr = read_gz(str(p) + '.trace.jsonl.gz')
        sh = read_gz(str(p) + '.v3m3.jsonl.gz')
    except FileNotFoundError:
        res.update(pipeline_check_pass=False, reason='missing output')
        return res
    mism = sum(x != y for x, y in zip(tr, com_tr)) + abs(len(tr) - len(com_tr))
    res.update({'alive_frames': rep[0]['alive_frames'], 'committed_alive_frames': com_rep[0]['alive_frames'],
                'trace_rows': len(tr), 'committed_trace_rows': len(com_tr), 'trace_row_mismatches': mism,
                'report_identical': rep == com_rep, 'v3m3_shadow_rows': len(sh),
                'shadow_moves_match_trace': all(int(s['move']) == int(r['movement_action'])
                                                for s, r in zip(sh, tr)) and len(sh) == len(tr)})
    res['pipeline_check_pass'] = (res['alive_frames'] == res['committed_alive_frames'] and mism == 0
                                  and res['report_identical'] and res['shadow_moves_match_trace'])
    return res


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    checks = json.loads((out / 'checks' / 'checks.json').read_text())
    if not checks['pipeline_check_pass']:
        sys.exit('pipeline check failed; not launching')
    jobs_path = out / 'jobs.json'
    jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else []
    done = {(j['model'], j['job']) for j in jobs if j.get('rc') == 0}
    specs = []
    for name in ARMS:
        d = out / name
        d.mkdir(exist_ok=True)
        for s in EVAL_SEEDS:
            if (name, f'maskon_{s}') not in done:
                specs.append(_spec(a, name, s, d, f'maskon_{s}'))

    def budget_ok(sp, n_running):
        spent = sum(j.get('decisions') or 0 for j in jobs)
        return spent + (n_running + 1) * MAX_EPISODE <= HARD_STOP
    run_queue(specs, a.nproc, jobs, jobs_path, budget_ok)
    res = finalize(out)
    print(json.dumps({k: res[k] for k in ('verdict', 'verdict_evidence')}, indent=1))
    return 0


def _block(d, parent, unm, e22b, e2ref, m3ref):
    import e12_ppo_warmstart as e12
    import idle_audit
    import survival_dodge_audit
    reps, rows, rows_m3, per_seed = [], [], [], []
    mi_n = mi_k = 0
    for s in EVAL_SEEDS:
        p = d / f'eval_{s}.report.jsonl.gz'
        if not p.exists():
            return None
        rep = read_gz(p)[0]
        tr = read_gz(d / f'eval_{s}.trace.jsonl.gz')
        sh = read_gz(d / f'eval_{s}.v3m3.jsonl.gz')
        if len(tr) != rep['frames']:
            raise ValueError(f'{d.name} {s}: trace/report length mismatch')
        reps.append(rep)
        ex = [e12.expand_row(r) for r in tr]
        rows += ex
        rows_m3 += [e12.expand_row(r) for r in with_shadow(tr, sh)]
        mi = [r for r in tr if r.get('mask_intervened') is not None]
        mi_n += len(mi)
        mi_k += sum(bool(r['mask_intervened']) for r in mi)
        fo = survival_dodge_audit.analyze(ex)['metrics']['fatal_outward_command_decisions']
        per_seed.append({'seed': s, 'alive': rep['alive_frames'], 'deaths': rep['deaths'], 'frames': rep['frames'],
                         'bombs_used': rep['bombs_used'], 'cleared': bool(rep['cleared']),
                         'truncated': bool(rep['truncated']), 'fatal_outward_command_decisions': fo,
                         'unmasked_committed': unm['per_seed'][s], 'e22b_masked': e22b['per_seed'][s],
                         'e2_teacher_t66': e2ref[s], 'v3m3_teacher_m37_20k_cap': m3ref[s],
                         'beyond_e2_teacher': rep['alive_frames'] > e2ref[s],
                         'beyond_v3m3_teacher': rep['alive_frames'] > m3ref[s]})
    audit = survival_dodge_audit.analyze(rows)['metrics']
    fz = idle_audit.analyze_v2(rows, movement_mask=True)
    fz.pop('schema', None)
    fz3 = idle_audit.analyze_v2(rows_m3, movement_mask=True)
    fz3.pop('schema', None)
    alive = [r['alive_frames'] for r in reps]
    m = _mean(alive)
    return {'per_seed': per_seed, 'mean_alive': m, 'deaths': sum(r['deaths'] for r in reps),
            'bombs_used': sum(r['bombs_used'] for r in reps), 'clears': sum(bool(r['cleared']) for r in reps),
            'truncations': sum(bool(r['truncated']) for r in reps),
            'timeouts_10k_not_clears': sum(bool(r['truncated'] and not r['cleared']) for r in reps),
            'decisions': sum(r['frames'] for r in reps),
            'fatal_outward_command_decisions': audit['fatal_outward_command_decisions'],
            'mask_intervention': {'decisions': mi_n, 'intervened': mi_k, 'rate': mi_k / mi_n if mi_n else None},
            'unmasked_committed_mean': unm['mean'], 'unmasked_committed_fatal_outward': unm['fatal_outward'],
            'ratio_masked_over_unmasked': m / unm['mean'],
            'seeds_masked_better': sum(x['alive'] > x['unmasked_committed'] for x in per_seed),
            'seeds_masked_worse': sum(x['alive'] < x['unmasked_committed'] for x in per_seed),
            'report_only_vs_e22b': {'e22b_mean': e22b['mean'], 'relative_change': (m - e22b['mean']) / e22b['mean'],
                                    'seeds_better': sum(x['alive'] > x['e22b_masked'] for x in per_seed),
                                    'note': 'not a matched recipe comparison (parents and training differ)'},
            'beyond_e2_teacher_seeds': sum(x['beyond_e2_teacher'] for x in per_seed),
            'beyond_v3m3_teacher_seeds': sum(x['beyond_v3m3_teacher'] for x in per_seed),
            'audit_v2': {k: audit[k] for k in (
                'hit_transitions', 'pre_vulnerable_death_transitions', 'fatal_boundary_decisions',
                'fatal_outward_command_decisions', 'fraction_vulnerable_steps_near_boundary',
                'fraction_vulnerable_steps_command_outward', 'fraction_vulnerable_steps_pinned')},
            'gate_v2_e2_shadow_report_only': fz, 'gate_v2_v3m3_shadow_report_only': fz3}


def finalize(out):
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text())
    checks = json.loads((out / 'checks' / 'checks.json').read_text())
    unm, e22b = e22a_unmasked(), e22b_masked()
    e2ref, m3ref = teacher_refs()
    res = {'schema': 'm42_e22a_mask_on_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'eval_seeds': EVAL_SEEDS, 'sealed_final_seeds_used': 0, 'movement_mask': True, 'skills': 'NONE',
           'deterministic': True, 'max_episode_frames': MAX_EPISODE, 'checks': checks,
           'failed_jobs': [j for j in jobs if j.get('rc') not in (0, None)],
           'skipped_jobs': [j for j in jobs if j.get('skipped')], 'candidates': {},
           'references': {'e22a_unmasked_committed_t141': {str(p): unm[p]['mean'] for p in PARENTS},
                          'e22b_masked_committed_t143': {str(p): e22b[p]['mean'] for p in PARENTS},
                          'e2_teacher_t66': 'e7_dagger_a3_baselines_20261127.json (10k cap)',
                          'v3m3_teacher_m37': 'm37_teacher_policy_20261130 s1_m36seeds_m3 + s1_primary_m3 (20k cap)'}}
    complete = not res['failed_jobs'] and not res['skipped_jobs']
    masked, fo_total, bombs_total = {}, 0, 0
    for p in PARENTS:
        name = f'e22a_{p}'
        blk = _block(out / name, p, unm[p], e22b[p], e2ref, m3ref)
        ent = {'parent': p, 'source': f'{E22A_DIR.name}/e22a_v3m3_of_{p}/model.pt', 'model_sha256': committed_sha(name)}
        if blk is None:
            complete = False
            res['candidates'][name] = dict(ent, status='incomplete')
            continue
        res['candidates'][name] = dict(ent, **blk)
        masked[p] = blk['mean_alive']
        fo_total += blk['fatal_outward_command_decisions']
        bombs_total += blk['bombs_used']
    res['verdict'], res['verdict_evidence'] = verdict({p: unm[p]['mean'] for p in PARENTS}, masked, fo_total,
                                                      bombs_total, complete)
    if masked:
        res['arm_mean_masked'] = _mean(masked.values())
        res['arm_mean_unmasked_committed'] = _mean(unm[p]['mean'] for p in PARENTS)
    res['decisions'] = {'checks': checks['decisions'], 'run': sum(j.get('decisions') or 0 for j in jobs),
                        'hard_stop': HARD_STOP}
    res['decisions']['total'] = res['decisions']['checks'] + res['decisions']['run']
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
    for name in ('checks', 'run', 'episode'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
        if name in ('checks', 'run'):
            s.add_argument('--out-dir', required=True)
            s.add_argument('--nproc', type=int, default=os.cpu_count() or 1)
        if name == 'episode':
            s.add_argument('--model', choices=sorted(MODELS), required=True)
            s.add_argument('--eval-seed', type=int, required=True)
            s.add_argument('--out-prefix', required=True)
    for name in ('finalize', 'recompute'):
        s = sub.add_parser(name)
        s.add_argument('out_dir')
    a = p.parse_args(argv)
    if a.mode == 'finalize':
        res = finalize(a.out_dir)
        print(json.dumps({k: res[k] for k in ('verdict', 'verdict_evidence')}, indent=1))
        return 0
    return {'checks': cmd_checks, 'run': cmd_run, 'episode': cmd_episode, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
