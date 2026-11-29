#!/usr/bin/env python3
"""M26: mask-OFF evaluation of mask-trained PPO (QA-7) (claude/taisei-rsi-worker-brief-20261130.md, task M26).

Report-only measurement with a preregistered decision rule (ledger PREREGISTRATION below). No training.
Rebuilt simulator (public Taisei 5668c41b + patch), Stage 1 Easy, Reimu A, 1-frame actions, 10k-frame
episode cap, reward preset v2.1 (reward does not affect evaluation). One process per episode; independent
episodes run in parallel up to nproc (strategy §7).

Question Q26: does training with the current-state wall mask (W-1 fixed; E16 FIXED) lower the mask-OFF
outward-command rate compared with stale-mask training (E14 shared, the W-1 control)?

Why (QA-7): masked logits get exactly zero gradient, so the mask-intervention rate of a mask-trained
policy does not show whether it learned where the wall is. The direct test is gate v2's existing outward
rule: evaluate the same model with the wall mask OFF.

Models (committed model.pt, sha256 checked against their evidence SHA256SUMS before every episode):
  FIXED   = E16 fixed_48800 / fixed_48900 / fixed_49000  (research/rsi/evidence/e16_w1_fixed_20261129)
  CONTROL = E14 shared_48800 / shared_48900 / shared_49000 (research/rsi/evidence/e14_ppo_core_20261129)
  E17     = E17 aux_oracle_* / aux_teacher_* (research/rsi/evidence/e17_ppo_aux_oracle_20261130),
            REPORT ONLY (not part of the decision rule).
Evaluation: deterministic argmax, skills forced NONE, wall mask OFF (movement_mask=False), no noise,
  10k cap, traces with risk scores (compacted as in E12/E17, analysis-equivalent); dev seeds 42152-42159.
Pipeline check (`checks`, before the preregistration): per family, one committed mask-ON episode
  (seed 42152; E14 shared_48800, E16 fixed_48800, E17 aux_oracle_48500) re-evaluated with the current code
  must reproduce the committed alive frames AND the committed movement-action sequence exactly.
Per model (mask OFF): survival (mean alive frames), deaths, Bombs, outward-command rate (gate v2
  definition: share of alive vulnerable decisions whose command the wall mask would remove;
  idle_audit.analyze_v2), fatal outward-wall deaths (audit v2), gate v2 verdict with the outward rule
  active; alongside the committed mask-ON values (survival, gate v2, mask-intervention).

Decision rule (preregistered, brief M26 verbatim):
  mean mask-off outward rate of FIXED (3 candidates, each pooled over its 8 seeds) <= 0.5 x CONTROL's
  -> "current-state mask training partly teaches wall avoidance";
  otherwise -> "mask training does not teach the wall" (masked-probability penalty / TSKILL3
  wall-distance inputs become candidate tasks).
  Any FIXED or CONTROL episode missing or failed -> INCOMPLETE (no decision recorded).
Budget: core (FIXED + CONTROL, 48 episodes) ~0.1M decisions, hard stop 0.3M; E17 add-on (48 episodes,
  report only) cap 0.5M (written reason in the preregistration). Every job <= 2 h.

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

import idle_audit  # noqa: E402
import survival_dodge_audit  # noqa: E402

PREREGISTRATION = 'T-20261128-113'
TASK_ID = 'M26'
EVAL_SEEDS = list(range(42152, 42160))
SEALED = set(range(43000, 43100))
MAX_EPISODE = 10_000
JOB_TIMEOUT_S = 2 * 3600
CORE_HARD_STOP = 300_000
E17_CAP = 500_000
OUTWARD_RATIO = 0.5
TORCH_SEEDS = [48800, 48900, 49000]
E14_DIR = HERE / 'evidence' / 'e14_ppo_core_20261129'
E16_DIR = HERE / 'evidence' / 'e16_w1_fixed_20261129'
E17_DIR = HERE / 'evidence' / 'e17_ppo_aux_oracle_20261130'
FAMILY_DIR = {'control': E14_DIR, 'fixed': E16_DIR, 'e17': E17_DIR}
PIPELINE_CHECK = {'control': 'shared_48800', 'fixed': 'fixed_48800', 'e17': 'aux_oracle_48500'}
PIPELINE_SEED = 42152


def models():
    """name -> (family, candidate directory name)."""
    m = {}
    for s in TORCH_SEEDS:
        m[f'fixed_{s}'] = ('fixed', f'fixed_{s}')
        m[f'control_{s}'] = ('control', f'shared_{s}')
    for arm in ('aux_oracle', 'aux_teacher'):
        for p in (48500, 48600, 48700):
            m[f'{arm}_{p}'] = ('e17', f'{arm}_{p}')
    return m


MODELS = models()
CORE = [n for n, (f, _) in MODELS.items() if f in ('fixed', 'control')]
E17 = [n for n, (f, _) in MODELS.items() if f == 'e17']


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


def committed_sha(family, cdir):
    for line in (FAMILY_DIR[family] / 'SHA256SUMS').read_text().splitlines():
        digest, _, rel = line.partition('  ')
        if rel.strip() == f'{cdir}/model.pt':
            return digest
    raise KeyError(f'{cdir}/model.pt not in {FAMILY_DIR[family]}/SHA256SUMS')


def model_path(name):
    family, cdir = MODELS[name]
    return FAMILY_DIR[family] / cdir / 'model.pt'


# ------------------------------------------------------------------ pure (tested)
def _mean(v):
    return math.fsum(v) / len(v) if v else None


def decision(fixed_outward, control_outward, complete):
    """fixed_outward / control_outward: per-candidate mask-off outward-command rates (3 each)."""
    if not complete or len(fixed_outward) != 3 or len(control_outward) != 3:
        return 'INCOMPLETE', 'a FIXED or CONTROL episode is missing or failed; no decision recorded'
    f, c = _mean(fixed_outward), _mean(control_outward)
    if f <= OUTWARD_RATIO * c:
        return ('current-state mask training partly teaches wall avoidance',
                f'mean FIXED outward {f:.4f} <= {OUTWARD_RATIO} x CONTROL {c:.4f}')
    return ('mask training does not teach the wall',
            f'mean FIXED outward {f:.4f} > {OUTWARD_RATIO} x CONTROL {c:.4f}')


def expand(rows):
    import e12_ppo_warmstart as e12
    return [e12.expand_row(r) for r in rows]


def compact(rows):
    import e12_ppo_warmstart as e12
    return [e12.compact_row(r) for r in rows]


def movement_sequence(rows):
    return [int(r['movement_action']) for r in rows]


def committed_mask_on(name):
    """Committed mask-ON values on 42152-42159 for the comparison columns."""
    family, cdir = MODELS[name]
    res = json.loads((FAMILY_DIR[family] / 'result.json').read_text())
    if family == 'control':
        c = res['candidates'][cdir]
        alive = c['per_seed_alive_frames']
        fz = c['freeze']
        return {'per_seed_alive_frames': alive, 'mean_alive_frames': _mean(alive),
                'gate_v2': fz['freeze_v2']['gate'], 'jitter_rate': fz['jitter_rate'],
                'unjustified_stay_rate': fz['unjustified_stay_rate'],
                'fatal_outward_command_decisions': c['audit_v2']['fatal_outward_command_decisions'],
                'mask_intervention_rate': json.loads((E16_DIR / 'checks' / 'checks.json').read_text())
                ['control_mask_intervention'][cdir.split('_')[1]]['rate'],
                'source': 'e14 result.json (T-20261128-94); MI from e16 checks (T-20261128-107)'}
    if family == 'fixed':
        b = res['candidates'][cdir]['eval_42152_42159']
        return {'per_seed_alive_frames': b['per_seed_alive_frames'], 'mean_alive_frames': b['mean_alive_frames'],
                'gate_v2': b['freeze']['freeze_v2']['gate'], 'jitter_rate': b['freeze']['jitter_rate'],
                'unjustified_stay_rate': b['freeze']['unjustified_stay_rate'],
                'fatal_outward_command_decisions': b['audit_v2']['fatal_outward_command_decisions'],
                'mask_intervention_rate': b['mask_intervention']['rate'],
                'source': 'e16 result.json (T-20261128-109)'}
    c = res['candidates'][cdir]
    alive = [p['alive'] for p in c['per_seed'] if p['seed'] in EVAL_SEEDS]
    mi = c['mask_intervention']
    return {'per_seed_alive_frames': alive, 'mean_alive_frames': _mean(alive),
            'gate_v2_16_seeds': c['freeze']['freeze_v2']['gate'], 'jitter_rate_16_seeds': c['freeze']['jitter_rate'],
            'unjustified_stay_rate_16_seeds': c['freeze']['unjustified_stay_rate'],
            'fatal_outward_command_decisions_16_seeds': c['audit_v2']['fatal_outward_command_decisions'],
            'mask_intervention_rate_16_seeds': mi['rate'] if isinstance(mi, dict) else mi,
            'source': 'e17 result.json (T-20261128-112); 8-seed survival from per_seed, gate/MI over 16 seeds'}


# ------------------------------------------------------------------ native child
def _cfg(a):
    from native_rl.env import EnvConfig, REWARD_PRESETS
    return EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=1, difficulty=1,
                     practice=False, max_frames=MAX_EPISODE, **REWARD_PRESETS['v2.1'])


def cmd_episode(a):
    import torch
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    if a.eval_seed in SEALED or a.eval_seed not in EVAL_SEEDS:
        sys.exit('development evaluation seeds 42152-42159 only')
    family, cdir = MODELS[a.model]
    path = model_path(a.model)
    if sha256(path) != committed_sha(family, cdir):
        sys.exit(f'model sha256 mismatch for {path}')
    mask = a.mask == 'on'
    trace = []
    reports = torch_ppo.evaluate(_cfg(a), str(path), episodes=1, seed=a.eval_seed, sampled=False,
                                 trace_callback=trace.append, force_skill_none=True, movement_mask=mask,
                                 trace_scores=True)
    write_gz(a.out_prefix + '.trace.jsonl.gz', compact(trace))
    write_gz(a.out_prefix + '.report.jsonl.gz', reports)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def run_queue(specs, nproc, jobs, jobs_path, budget_ok):
    pending, running = list(specs), []
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    while pending or running:
        while len(running) < nproc and pending:
            sp = pending.pop(0)
            if not budget_ok(sp):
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


def _spec(a, name, seed, mask, d, job):
    prefix = str(d / f'eval_{seed}')
    return {'model': name, 'job': job, 'prefix': prefix, 'err': prefix + '.stderr.txt',
            'cmd': [sys.executable, __file__, 'episode', *_lib(a), '--model', name, '--eval-seed', str(seed),
                    '--mask', mask, '--out-prefix', prefix]}


def cmd_checks(a):
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=False)
    jobs, specs = [], []
    for family, cdir in PIPELINE_CHECK.items():
        name = next(n for n, v in MODELS.items() if v == (family, cdir))
        d = out / name
        d.mkdir()
        specs.append(_spec(a, name, PIPELINE_SEED, 'on', d, f'pipeline_{PIPELINE_SEED}'))
    run_queue(specs, a.nproc, jobs, out / 'jobs.json', lambda sp: True)
    res = checks_summary(out)
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps(res, indent=1))
    return 0 if res['pipeline_check_pass'] else 1


def checks_summary(out):
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text())
    res = {'seed': PIPELINE_SEED, 'per_family': {}, 'decisions': sum(j.get('decisions') or 0 for j in jobs)}
    ok = True
    for family, cdir in PIPELINE_CHECK.items():
        name = next(n for n, v in MODELS.items() if v == (family, cdir))
        p = out / name / f'eval_{PIPELINE_SEED}'
        cdirp = FAMILY_DIR[family] / cdir
        com_rep = read_gz(cdirp / f'eval_{PIPELINE_SEED}.report.jsonl.gz')[0]
        com_tr = read_gz(cdirp / f'eval_{PIPELINE_SEED}.trace.jsonl.gz')
        try:
            rep = read_gz(str(p) + '.report.jsonl.gz')[0]
            tr = read_gz(str(p) + '.trace.jsonl.gz')
        except FileNotFoundError:
            res['per_family'][family] = {'model': name, 'pass': False, 'reason': 'missing output'}
            ok = False
            continue
        same_alive = rep['alive_frames'] == com_rep['alive_frames']
        same_seq = movement_sequence(tr) == movement_sequence(com_tr)
        res['per_family'][family] = {'model': name, 'alive_frames': rep['alive_frames'],
                                     'committed_alive_frames': com_rep['alive_frames'],
                                     'actions': len(tr), 'committed_actions': len(com_tr),
                                     'alive_identical': same_alive, 'movement_sequence_identical': same_seq,
                                     'pass': same_alive and same_seq}
        ok = ok and same_alive and same_seq
    res['pipeline_check_pass'] = ok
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
    for name in CORE + E17:      # core first; E17 add-on after
        d = out / name
        d.mkdir(exist_ok=True)
        for s in EVAL_SEEDS:
            if (name, f'maskoff_{s}') not in done:
                specs.append(_spec(a, name, s, 'off', d, f'maskoff_{s}'))

    def budget_ok(sp):
        # charge running/pending episodes at their 10k cap (conservative)
        group = CORE if sp['model'] in CORE else E17
        cap = CORE_HARD_STOP if sp['model'] in CORE else E17_CAP
        spent = sum(j.get('decisions') or 0 for j in jobs if j.get('model') in group)
        return spent + 2 * MAX_EPISODE <= cap
    run_queue(specs, a.nproc, jobs, jobs_path, budget_ok)
    res = finalize(out)
    print(json.dumps({k: res[k] for k in ('decision', 'reason', 'outward_mean_fixed', 'outward_mean_control')}, indent=1))
    return 0


def _block(d):
    reps, rows = [], []
    for es in EVAL_SEEDS:
        p = d / f'eval_{es}.report.jsonl.gz'
        if not p.exists():
            return None
        reps.append(read_gz(p)[0])
        rows += expand(read_gz(d / f'eval_{es}.trace.jsonl.gz'))
    alive = [r['alive_frames'] for r in reps]
    audit = survival_dodge_audit.analyze(rows)['metrics']
    fz = idle_audit.analyze_v2(rows, movement_mask=False)
    fz.pop('schema', None)
    return {'per_seed_alive_frames': alive, 'mean_alive_frames': _mean(alive),
            'deaths': [r['deaths'] for r in reps], 'clears': sum(bool(r['cleared']) for r in reps),
            'timeouts_10k_not_clears': sum(bool(r['truncated']) for r in reps),
            'bombs_used': sum(r['bombs_used'] for r in reps),
            'outward_command_rate': fz['outward_command_rate'],
            'gate_v2': fz['freeze_v2']['gate'], 'gate_v2_reasons': fz['freeze_v2']['reasons'],
            'outward_rule': fz['freeze_v2']['outward_rule'],
            'audit_v2': {k: audit[k] for k in (
                'hit_transitions', 'pre_vulnerable_death_transitions', 'fatal_boundary_decisions',
                'fatal_outward_command_decisions', 'fraction_vulnerable_steps_near_boundary',
                'fraction_vulnerable_steps_command_outward', 'fraction_vulnerable_steps_pinned')},
            'freeze': fz}


def finalize(out):
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text())
    checks = json.loads((out / 'checks' / 'checks.json').read_text())
    res = {'schema': 'm26_mask_off_eval_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'eval_seeds': EVAL_SEEDS, 'movement_mask': False, 'checks': checks,
           'failed_jobs': [j for j in jobs if j.get('rc') not in (0, None)],
           'skipped_jobs': [j for j in jobs if j.get('skipped')], 'models': {}}
    for name in CORE + E17:
        family, cdir = MODELS[name]
        ent = {'family': family, 'source': f'{FAMILY_DIR[family].name}/{cdir}/model.pt',
               'model_sha256': committed_sha(family, cdir),
               'decisions': sum(j.get('decisions') or 0 for j in jobs if j.get('model') == name),
               'mask_off': _block(out / name), 'mask_on_committed': committed_mask_on(name)}
        mo, mon = ent['mask_off'], ent['mask_on_committed']
        if mo is not None and mon['mean_alive_frames']:
            ent['survival_ratio_off_vs_on'] = mo['mean_alive_frames'] / mon['mean_alive_frames']
        res['models'][name] = ent
    bad = {j['model'] for j in res['failed_jobs'] + res['skipped_jobs']}
    complete = all(res['models'][n]['mask_off'] is not None for n in CORE) and not (bad & set(CORE))
    fo = [res['models'][f'fixed_{s}']['mask_off']['outward_command_rate'] for s in TORCH_SEEDS
          if res['models'][f'fixed_{s}']['mask_off']]
    co = [res['models'][f'control_{s}']['mask_off']['outward_command_rate'] for s in TORCH_SEEDS
          if res['models'][f'control_{s}']['mask_off']]
    res['outward_mean_fixed'] = _mean(fo) if len(fo) == 3 else None
    res['outward_mean_control'] = _mean(co) if len(co) == 3 else None
    res['decision'], res['reason'] = decision(fo, co, complete)
    e17_ok = all(res['models'][n]['mask_off'] is not None for n in E17) and not (bad & set(E17))
    res['e17_report_only_complete'] = e17_ok
    if e17_ok:
        res['outward_mean_e17'] = {arm: _mean([res['models'][f'{arm}_{p}']['mask_off']['outward_command_rate']
                                               for p in (48500, 48600, 48700)]) for arm in ('aux_oracle', 'aux_teacher')}
    res['decisions'] = {'core': sum(j.get('decisions') or 0 for j in jobs if j.get('model') in CORE),
                        'e17': sum(j.get('decisions') or 0 for j in jobs if j.get('model') in E17),
                        'checks': checks['decisions']}
    res['decisions']['total'] = sum(res['decisions'].values())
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
            s.add_argument('--mask', choices=['on', 'off'], required=True)
            s.add_argument('--out-prefix', required=True)
    for name in ('finalize', 'recompute'):
        s = sub.add_parser(name)
        s.add_argument('out_dir')
    a = p.parse_args(argv)
    if a.mode == 'finalize':
        res = finalize(a.out_dir)
        print(json.dumps({k: res[k] for k in ('decision', 'reason')}, indent=1))
        return 0
    return {'checks': cmd_checks, 'run': cmd_run, 'episode': cmd_episode, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
