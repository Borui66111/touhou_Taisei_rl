#!/usr/bin/env python3
"""M51: can a learned student clear Stage 1? (claude/taisei-rsi-worker-brief-20261201.md, task M51).

Measurement on committed checkpoints (no training). Preregistration: ledger PREREGISTRATION below.
Rebuilt simulator (public Taisei 5668c41b + patch), Stage 1 Easy, Reimu A, 1-frame actions, skills forced NONE,
deterministic argmax, **20,000-frame cap** (brief standing decision 2). One process per episode; independent
episodes run in parallel up to nproc (strategy §7).

H51: the TSKILL3 students already survive to the boss; at a 20k cap at least one family defeats the Stage 1 boss on
  most dev seeds with 0 Bombs.

Models (sha256 checked against each evidence dir's SHA256SUMS before every episode):
  E23  family: evidence/e23_tskill3_aux_20261201/e23_t3_{48500,48600,48700}/model.pt   (M41, T-20261128-160)
  E22c family: evidence/e22c_tskill3_dagger_20261201/e22c_t3_of_{48500,48600,48700}/model.pt (M44, T-20261128-161)
  Loaded exactly as their own eval children load them: E23 -> e23_tskill3_aux.install_tskill3() (TSKILL3 v1 switch;
  612-input checkpoints build the expand_input wrapper); E22c -> e22c_tskill3_dagger.install_child() (the same switch
  + its DAgger adapters, which do not act at evaluation).

Primary evaluation (both families, brief: "the E17/E23 eval path"): e17_ppo_aux_oracle.cmd_eval_episode unchanged
  (torch_ppo.evaluate, deterministic, movement_mask=True, force_skill_none=True, trace_scores=True (E2 shadow),
  trace_unmasked_argmax=True, rows compacted with e12.compact_row), all 16 dev seeds 42152-42167. The only change is
  the cap: a wrapper replaces the EnvConfig's max_frames 10,000 by 20,000 (fails closed on any other value).
  Read-only observer per decision (does not change actions): v3-m3 compact scores (risk_aware_scores_geom(...,
  margin=3) via m36.raw_enemy_bullets, as M42) and the pre-step boss state [active, phase_index, attack_id]
  (as M48). Every episode's replay is saved; the .tsr is kept only for episodes that end won.
Report-only (budget-gated last): E22c unmasked at the 20k cap = E22c's own committed eval child
  (e22c_tskill3_dagger.cmd_eval_episode -> e22a_v3m3_dagger.cmd_eval_episode, unmasked) with the same cap wrapper
  and the boss observer; its per-step shadow file goes to --work-dir (not committed); its trace is compacted.

Pipeline check (`checks`, before the preregistration; <= 30k decisions): with the env cap set to 20,000, E23-48500
  (primary path) and E22c-48500 (unmasked path) on seed 42152 must reproduce their committed 10k-cap traces row for
  row for every decision up to frame 10,000. Each check episode is stopped after its 10,000th trace row (the
  comparison window), so the check costs ~20k decisions.

Metrics per candidate: clears /16 (report 'cleared', as M37), won, mean alive, deaths, Bombs, fatal outward-wall
  commands (survival_dodge_audit, primary measure), mask-intervention rate, boss damage, death segment per hit
  (opening / midboss / post_midboss / boss phase k / post_boss: the k-th maximal run of boss.active is the midboss
  (k = 0) or the stage boss (k = 1); Stage 1 has exactly these two, M46), distinct first-hit decisions (F2), seeds
  beyond the v3-m3 teacher (M37 per-seed 20k values: s1_m36seeds_m3 for 42152-42159, s1_primary_m3 for
  42160-42167), gate v2 with the v3-m3 shadow (and the E2 shadow) report-only.

Criteria per family F in {E23, E22c}, primary (mask on), brief M51 verbatim:
  SUPPORTED   >= 2/3 candidates clear >= 8/16 seeds AND Bombs 0 AND fatal outward-wall 0 (both summed over the
              family's 48 primary episodes).
  FALSIFIED   every candidate clears <= 2/16.
  otherwise INDETERMINATE. Any missing / failed / budget-skipped primary episode of F -> INDETERMINATE for F
  (incomplete; an infrastructure failure is not evidence).
Also reported, not criteria: family mean alive / 12,446.0 (v3-m3 teacher, M37) and family clears vs the teacher's
  15/16.
Budget: hard stop 3.0M decisions (primary 96 x 20k = 1.92M worst case; E22c unmasked 48 x 20k = 0.96M, last);
  running episodes are charged at their 20k cap before a new one launches. Every job <= 2 h.

Modes: checks (pre-preregistration) / run / episode (child) / finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import dataclasses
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

PREREGISTRATION = 'T-20261128-165'
TASK_ID = 'M51'
EVAL_SEEDS = list(range(42152, 42168))
SEALED = set(range(43000, 43100))
PARENTS = [48500, 48600, 48700]
CAP = 20_000
COMMITTED_CAP = 10_000
CHECK_STOP = 10_000
JOB_TIMEOUT_S = 2 * 3600
HARD_STOP = 3_000_000
CHECK_BUDGET = 30_000
MARGIN = 3
CLEAR_MIN = 8
FALSIFY_MAX = 2
TEACHER_MEAN = 12446.0
TEACHER_CLEARS = 15
E23_DIR = HERE / 'evidence' / 'e23_tskill3_aux_20261201'
E22C_DIR = HERE / 'evidence' / 'e22c_tskill3_dagger_20261201'
M37_DIR = HERE / 'evidence' / 'm37_teacher_policy_20261130'
FAMILIES = ['E23', 'E22c']


def models():
    """name -> (evidence dir, candidate dir, family, parent)."""
    m = {}
    for p in PARENTS:
        m[f'e23_{p}'] = (E23_DIR, f'e23_t3_{p}', 'E23', p)
        m[f'e22c_{p}'] = (E22C_DIR, f'e22c_t3_of_{p}', 'E22c', p)
    return m


MODELS = models()
PRIMARY = [f'e23_{p}' for p in PARENTS] + [f'e22c_{p}' for p in PARENTS]
UNMASKED = [f'e22c_{p}' for p in PARENTS]
CHECKS = [('e23_48500', 'maskon'), ('e22c_48500', 'unmasked')]
CHECK_SEED = 42152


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
    d, cdir, _, _ = MODELS[name]
    for line in (d / 'SHA256SUMS').read_text().splitlines():
        digest, _, rel = line.partition('  ')
        if rel.strip() == f'{cdir}/model.pt':
            return digest
    raise KeyError(f'{cdir}/model.pt not in {d}/SHA256SUMS')


def model_path(name):
    d, cdir, _, _ = MODELS[name]
    return d / cdir / 'model.pt'


def committed_trace(name, mode, seed):
    d, cdir, _, _ = MODELS[name]
    if mode == 'maskon':
        return d / cdir / f'eval_{seed}.trace.jsonl.gz'
    return d / cdir / f'{seed}.trace.jsonl.gz'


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
    """Trace rows with pre.risk_compact replaced by the v3-m3 shadow's compact scores (as M42)."""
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


def boss_runs(active):
    """Maximal runs of boss.active as (start, end) decision indices."""
    runs, i = [], 0
    while i < len(active):
        if active[i]:
            j = i
            while j + 1 < len(active) and active[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def segment_labels(boss):
    """boss: per-decision [active, phase_index, attack_id] (pre-step). The k-th boss.active run is 'midboss' (k = 0),
    'boss' (k = 1) or 'boss_seg<k>' (k >= 2); gaps are 'opening' (before run 0), 'post_midboss', 'post_boss',
    'interlude<k>'. Boss-run decisions carry '_a<phase_index>'. Unlike M48's rule this names run 0 'midboss' even
    when the episode ends before the stage boss (Stage 1 = midboss then stage boss, M46)."""
    runs = boss_runs([bool(b[0]) for b in boss])
    lab = [None] * len(boss)
    for idx in range(len(boss)):
        pos = None
        for k, (a, b) in enumerate(runs):
            if a <= idx <= b:
                pos = ('run', k)
                break
        if pos is None:
            pos = ('gap', sum(1 for (a, b) in runs if b < idx))
        kind, k = pos
        if kind == 'run':
            name = {0: 'midboss', 1: 'boss'}.get(k, f'boss_seg{k}')
            name = f'{name}_a{int(boss[idx][1])}'
        else:
            name = {0: 'opening', 1: 'post_midboss', 2: 'post_boss'}.get(k, f'interlude{k}')
        lab[idx] = name
    return lab


def rollup(label):
    head, sep, tail = label.rpartition('_a')
    return head if sep and tail.lstrip('-').isdigit() else label


def hit_indices(rows):
    """Decision indices where the alive flag drops (pre alive, post not alive)."""
    return [i for i, r in enumerate(rows) if r['pre']['alive'] and not r['post']['alive']]


def first_hit(rows):
    h = hit_indices(rows)
    return rows[h[0]]['action_index'] if h else None


def verdict_family(cands, complete):
    """cands: list of {'clears', 'bombs_used', 'fatal_outward_command_decisions'} for the family's 3 candidates."""
    clears = [c['clears'] for c in cands]
    bombs = sum(c['bombs_used'] for c in cands)
    fo = sum(c['fatal_outward_command_decisions'] for c in cands)
    ev = {'clears_per_candidate': clears, 'candidates_clearing_ge_8': sum(c >= CLEAR_MIN for c in clears),
          'candidates_clearing_le_2': sum(c <= FALSIFY_MAX for c in clears), 'bombs_total': bombs,
          'fatal_outward_total': fo, 'evaluation_complete': complete}
    if not complete or len(cands) != len(PARENTS):
        return 'INDETERMINATE', dict(ev, reason='incomplete evaluation (infrastructure failure is not evidence)')
    if ev['candidates_clearing_ge_8'] >= 2 and bombs == 0 and fo == 0:
        return 'SUPPORTED', dict(ev, reason='>= 2/3 candidates clear >= 8/16, Bombs 0, fatal outward-wall 0')
    if ev['candidates_clearing_le_2'] == len(PARENTS):
        return 'FALSIFIED', dict(ev, reason='every candidate clears <= 2/16')
    return 'INDETERMINATE', dict(ev, reason='neither SUPPORTED nor FALSIFIED')


def budget_ok(spent, n_running, cap=CAP, hard_stop=HARD_STOP):
    """Launch only if every running episode and the new one can still reach the cap within the hard stop."""
    return spent + (n_running + 1) * cap <= hard_stop


# ------------------------------------------------------------------ references
def teacher_refs():
    a = json.loads((M37_DIR / 'result.json').read_text())['arms']
    m3, clr = {}, {}
    for arm in ('s1_m36seeds_m3', 's1_primary_m3'):
        for s, v, ps in zip(a[arm]['seeds'], a[arm]['per_seed_alive_frames'], a[arm]['per_seed']):
            m3[int(s)] = v
            clr[int(s)] = bool(ps['cleared'])
    if sorted(m3) != EVAL_SEEDS:
        raise ValueError('M37 v3-m3 per-seed values do not cover the 16 dev seeds')
    return m3, clr


def committed_10k():
    e23 = json.loads((E23_DIR / 'result.json').read_text())['candidates']
    e22c = json.loads((E22C_DIR / 'result.json').read_text())['candidates']
    out = {}
    for p in PARENTS:
        out[f'e23_{p}'] = e23[f'e23_t3_{p}']['mean_alive']
        out[f'e22c_{p}'] = e22c[f'e22c_t3_of_{p}']['mean_alive']
    return out


# ------------------------------------------------------------------ native child
class _Stop(Exception):
    pass


def _install(name):
    fam = MODELS[name][2]
    if fam == 'E23':
        import e23_tskill3_aux as e23
        e23.install_tskill3()
    else:
        import e22c_tskill3_dagger as e22c
        e22c.install_child()


def _cap_wrapper(stop_after):
    """torch_ppo.evaluate with the EnvConfig cap raised 10,000 -> 20,000 (fails closed otherwise); in check mode the
    episode is stopped after `stop_after` trace rows (the comparison window)."""
    from native_rl import torch_ppo
    orig = torch_ppo.evaluate

    def evaluate(cfg, *args, **kw):
        if int(cfg.max_frames) != COMMITTED_CAP:
            raise RuntimeError(f'unexpected committed cap {cfg.max_frames}')
        cfg = dataclasses.replace(cfg, max_frames=CAP)
        if stop_after is None:
            return orig(cfg, *args, **kw)
        cb = kw.get('trace_callback')
        n = [0]

        def counted(row):
            cb(row)
            n[0] += 1
            if n[0] >= stop_after:
                raise _Stop()
        kw['trace_callback'] = counted
        try:
            return orig(cfg, *args, **kw)
        except _Stop:
            return [{'stopped_after_trace_rows': n[0], 'max_frames': CAP, 'frames': n[0]}]
    torch_ppo.evaluate = evaluate


def cmd_episode(a):
    import torch
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    if a.eval_seed in SEALED or a.eval_seed not in EVAL_SEEDS:
        sys.exit('development evaluation seeds 42152-42167 only')
    path = model_path(a.model)
    if sha256(path) != committed_sha(a.model):
        sys.exit(f'model sha256 mismatch for {path}')
    fam, parent = MODELS[a.model][2], MODELS[a.model][3]
    if a.mode == 'unmasked' and fam != 'E22c':
        sys.exit('the unmasked report covers the E22c family only')
    _install(a.model)
    _cap_wrapper(a.stop_after)
    import m36_teacher_geom as m36
    from risk_aware_teacher import risk_aware_scores_geom
    obs_rows, holder = [], {}
    prefix = pathlib.Path(a.out_prefix)
    want_v3 = a.mode == 'maskon'

    class Obs(torch_ppo.TaiseiEnv):  # read-only observer: v3-m3 shadow, boss state, replay save
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            holder['env'] = self

        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            self._m51_obs = obs
            return obs, info

        def step(self, action):
            obs = self._m51_obs
            move = int(action[0] if isinstance(action, (tuple, list)) else action)
            b = self.prev[0].boss
            row = {'move': move, 'boss': [int(b.active), int(b.phase_index), int(b.attack_id)]}
            if want_v3:
                sc = [float(x) for x in risk_aware_scores_geom(obs, m36.raw_enemy_bullets(self, obs), MARGIN)]
                row.update(compact_scores(sc, move))
            obs_rows.append(row)
            out = super().step(action)
            self._m51_obs = out[0]
            return out

        def __exit__(self, *exc):
            self.native.save_replay(str(prefix) + '.tsr')
            return super().__exit__(*exc)

    torch_ppo.TaiseiEnv = Obs  # evaluate() looks the class up in its module globals
    trace_out, report_out = str(prefix) + '.trace.jsonl.gz', str(prefix) + '.report.jsonl.gz'
    if a.mode == 'maskon':
        import e17_ppo_aux_oracle as e17
        ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, checkpoint=str(path),
                                seed=a.eval_seed, trace_out=trace_out, report_out=report_out)
        e17.cmd_eval_episode(ns)
    else:
        import e22c_tskill3_dagger as e22c
        import e12_ppo_warmstart as e12
        work = pathlib.Path(a.work_dir)
        work.mkdir(parents=True, exist_ok=True)
        steps_out = work / f'{prefix.name}.{a.model}.steps.jsonl.gz'
        if steps_out.exists():
            steps_out.unlink()
        ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, checkpoint=str(path),
                                seed=a.eval_seed, parent=parent, trace_out=trace_out, report_out=report_out,
                                steps_out=str(steps_out))
        rc = e22c.cmd_eval_episode(ns)
        if rc:
            return rc
        if a.compact_trace:
            write_gz(trace_out, [e12.compact_row(r) for r in read_gz(trace_out)])
    rows = read_gz(trace_out)
    if len(rows) != len(obs_rows):
        sys.exit('trace / observer length mismatch')
    if any(int(o['move']) != int(r['movement_action']) for o, r in zip(obs_rows, rows)):
        sys.exit('observer move does not match the trace')
    write_gz(str(prefix) + '.obs.jsonl.gz', obs_rows)
    rep = read_gz(report_out)[0]
    tsr = pathlib.Path(str(prefix) + '.tsr')
    if tsr.exists() and not rep.get('won'):
        tsr.unlink()
    return 0


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def _spec(a, name, mode, seed, d, job, stop_after=None, compact=True):
    prefix = str(d / f'eval_{seed}')
    cmd = [sys.executable, __file__, 'episode', *_lib(a), '--model', name, '--mode', mode,
           '--eval-seed', str(seed), '--out-prefix', prefix, '--work-dir', a.work_dir]
    if stop_after is not None:
        cmd += ['--stop-after', str(stop_after)]
    if compact:
        cmd += ['--compact-trace']
    return {'model': name, 'mode': mode, 'job': job, 'prefix': prefix, 'err': prefix + '.stderr.txt', 'cmd': cmd}


def run_queue(specs, nproc, jobs, jobs_path, can_launch):
    pending, running = list(specs), []
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    while pending or running:
        while len(running) < nproc and pending:
            sp = pending.pop(0)
            if not can_launch(sp, len(running)):
                jobs.append({'model': sp['model'], 'mode': sp['mode'], 'job': sp['job'], 'skipped': 'budget_hard_stop'})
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
            rec = {'model': sp['model'], 'mode': sp['mode'], 'job': sp['job'], 'rc': rc,
                   'wall_s': round(time.time() - t0, 1), 'decisions': rep['frames'] if rep else CAP,
                   'alive_frames': rep.get('alive_frames') if rep else None,
                   'won': rep.get('won') if rep else None}
            if rc == 0 and pathlib.Path(sp['err']).stat().st_size == 0:
                pathlib.Path(sp['err']).unlink()
            jobs.append(rec)
            jobs_path.write_text(json.dumps(jobs, indent=1) + '\n')
            print(json.dumps(rec), flush=True)


def cmd_checks(a):
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=False)
    specs = []
    for name, mode in CHECKS:
        d = out / f'{name}_{mode}'
        d.mkdir()
        specs.append(_spec(a, name, mode, CHECK_SEED, d, f'check_{CHECK_SEED}', stop_after=CHECK_STOP,
                           compact=False))
    jobs = []
    run_queue(specs, a.nproc, jobs, out / 'jobs.json', lambda sp, n: True)
    res = checks_summary(out)
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps(res, indent=1))
    return 0 if res['pipeline_check_pass'] else 1


def checks_summary(out):
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text())
    res = {'seed': CHECK_SEED, 'cap_configured': CAP, 'stop_after_trace_rows': CHECK_STOP,
           'decisions': sum(j.get('decisions') or 0 for j in jobs), 'budget': CHECK_BUDGET, 'checks': {}}
    ok = True
    for name, mode in CHECKS:
        p = out / f'{name}_{mode}' / f'eval_{CHECK_SEED}'
        ent = {'model': f'{MODELS[name][0].name}/{MODELS[name][1]}/model.pt', 'model_sha256': committed_sha(name),
               'path': mode, 'committed_trace': str(committed_trace(name, mode, CHECK_SEED).relative_to(HERE))}
        try:
            tr = read_gz(str(p) + '.trace.jsonl.gz')
            rep = read_gz(str(p) + '.report.jsonl.gz')[0]
            ob = read_gz(str(p) + '.obs.jsonl.gz')
        except FileNotFoundError:
            ent.update(pass_=False, reason='missing output')
            res['checks'][f'{name}_{mode}'] = ent
            ok = False
            continue
        com = read_gz(committed_trace(name, mode, CHECK_SEED))
        upto = [r for r in com if r['post']['logical_frame'] <= COMMITTED_CAP + 1]
        n = len(upto)
        mism = sum(x != y for x, y in zip(tr[:n], upto)) + max(0, n - len(tr))
        first = next((i for i, (x, y) in enumerate(zip(tr, upto)) if x != y), None)
        ent.update({'committed_rows': len(com), 'compared_rows': n, 'new_rows': len(tr), 'row_mismatches': mism,
                    'first_mismatch': first, 'report': rep, 'observer_rows': len(ob),
                    'observer_moves_match': len(ob) == len(tr) and all(int(o['move']) == int(r['movement_action'])
                                                                       for o, r in zip(ob, tr))})
        ent['pass'] = bool(mism == 0 and n == COMMITTED_CAP and ent['observer_moves_match'])
        ok = ok and ent['pass']
        res['checks'][f'{name}_{mode}'] = ent
    res['within_budget'] = res['decisions'] <= CHECK_BUDGET
    res['pipeline_check_pass'] = bool(ok and res['within_budget'])
    return res


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    checks = json.loads((out / 'checks' / 'checks.json').read_text())
    if not checks['pipeline_check_pass']:
        sys.exit('pipeline check failed; not launching')
    jobs_path = out / 'jobs.json'
    jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else []
    done = {(j['model'], j['mode'], j['job']) for j in jobs if j.get('rc') == 0}
    specs = []
    for s in EVAL_SEEDS:                      # primary first, interleaved over candidates
        for name in PRIMARY:
            d = out / 'maskon' / name
            d.mkdir(parents=True, exist_ok=True)
            if (name, 'maskon', f'maskon_{s}') not in done:
                specs.append(_spec(a, name, 'maskon', s, d, f'maskon_{s}'))
    for s in EVAL_SEEDS:                      # report-only, last
        for name in UNMASKED:
            d = out / 'unmasked' / name
            d.mkdir(parents=True, exist_ok=True)
            if (name, 'unmasked', f'unmasked_{s}') not in done:
                specs.append(_spec(a, name, 'unmasked', s, d, f'unmasked_{s}'))

    def can_launch(sp, n_running):
        spent = checks['decisions'] + sum(j.get('decisions') or 0 for j in jobs if not j.get('skipped'))
        return budget_ok(spent, n_running)
    run_queue(specs, a.nproc, jobs, jobs_path, can_launch)
    res = finalize(out)
    print(json.dumps({k: res[k] for k in ('verdict', 'verdict_evidence')}, indent=1))
    return 0


def _block(d, name, mode, m3ref, m3clr):
    import e12_ppo_warmstart as e12
    import idle_audit
    import survival_dodge_audit
    reps, rows, rows_m3, per_seed = [], [], [], []
    mi_n = mi_k = 0
    seg_counts, seg_roll = {}, {}
    for s in EVAL_SEEDS:
        p = d / f'eval_{s}.report.jsonl.gz'
        if not p.exists():
            return None
        rep = read_gz(p)[0]
        tr = read_gz(d / f'eval_{s}.trace.jsonl.gz')
        ob = read_gz(d / f'eval_{s}.obs.jsonl.gz')
        if len(tr) != rep['frames'] or len(ob) != len(tr):
            raise ValueError(f'{d.name} {s}: trace/report/observer length mismatch')
        reps.append(rep)
        ex = [e12.expand_row(r) for r in tr]
        rows += ex
        if mode == 'maskon':
            rows_m3 += [e12.expand_row(r) for r in with_shadow(tr, ob)]
        mi = [r for r in tr if r.get('mask_intervened') is not None]
        mi_n += len(mi)
        mi_k += sum(bool(r['mask_intervened']) for r in mi)
        lab = segment_labels([o['boss'] for o in ob])
        hits = hit_indices(tr)
        hit_segs = [lab[i] for i in hits]
        for h in hit_segs:
            seg_counts[h] = seg_counts.get(h, 0) + 1
            seg_roll[rollup(h)] = seg_roll.get(rollup(h), 0) + 1
        runs = boss_runs([bool(o['boss'][0]) for o in ob])
        fo = survival_dodge_audit.analyze(ex)['metrics']['fatal_outward_command_decisions']
        per_seed.append({'seed': s, 'alive': rep['alive_frames'], 'frames': rep['frames'], 'deaths': rep['deaths'],
                         'bombs_used': rep['bombs_used'], 'cleared': bool(rep['cleared']), 'won': bool(rep['won']),
                         'truncated': bool(rep['truncated']), 'boss_damage': rep['boss_damage'],
                         'fatal_outward_command_decisions': fo, 'first_hit_decision': first_hit(tr),
                         'hit_decisions': [tr[i]['action_index'] for i in hits], 'hit_segments': hit_segs,
                         'boss_runs': [[tr[a0]['pre']['logical_frame'], tr[b0]['pre']['logical_frame']]
                                       for a0, b0 in runs],
                         'end_segment': lab[-1] if lab else None,
                         'v3m3_teacher_m37_20k': m3ref[s], 'v3m3_teacher_cleared': m3clr[s],
                         'beyond_v3m3_teacher_alive': rep['alive_frames'] > m3ref[s],
                         'tsr_saved': (d / f'eval_{s}.tsr').exists()})
    audit = survival_dodge_audit.analyze(rows)['metrics']
    fz = idle_audit.analyze_v2(rows, movement_mask=(mode == 'maskon'))
    fz.pop('schema', None)
    alive = [r['alive_frames'] for r in reps]
    res = {'per_seed': per_seed, 'mean_alive': _mean(alive), 'clears': sum(bool(r['cleared']) for r in reps),
           'won': sum(bool(r['won']) for r in reps), 'deaths': sum(r['deaths'] for r in reps),
           'bombs_used': sum(r['bombs_used'] for r in reps),
           'truncations_not_clears': sum(bool(r['truncated'] and not r['cleared']) for r in reps),
           'decisions': sum(r['frames'] for r in reps),
           'fatal_outward_command_decisions': audit['fatal_outward_command_decisions'],
           'mask_intervention': {'decisions': mi_n, 'intervened': mi_k, 'rate': mi_k / mi_n if mi_n else None},
           'boss_damage_mean': _mean(r['boss_damage'] for r in reps),
           'hits_by_segment': dict(sorted(seg_counts.items())), 'hits_by_segment_rollup': dict(sorted(seg_roll.items())),
           'first_hit_decisions': [x['first_hit_decision'] for x in per_seed],
           'distinct_first_hit_decisions': len({x['first_hit_decision'] for x in per_seed}),
           'seeds_without_hit': sum(x['first_hit_decision'] is None for x in per_seed),
           'beyond_v3m3_teacher_alive_seeds': sum(x['beyond_v3m3_teacher_alive'] for x in per_seed),
           'cleared_where_teacher_did_not': sum(x['cleared'] and not x['v3m3_teacher_cleared'] for x in per_seed),
           'teacher_cleared_student_did_not': sum(x['v3m3_teacher_cleared'] and not x['cleared'] for x in per_seed),
           'audit_v2': {k: audit[k] for k in (
               'hit_transitions', 'pre_vulnerable_death_transitions', 'fatal_boundary_decisions',
               'fatal_outward_command_decisions', 'fraction_vulnerable_steps_near_boundary',
               'fraction_vulnerable_steps_command_outward', 'fraction_vulnerable_steps_pinned')},
           'gate_v2_e2_shadow_report_only': fz}
    if mode == 'maskon':
        fz3 = idle_audit.analyze_v2(rows_m3, movement_mask=True)
        fz3.pop('schema', None)
        res['gate_v2_v3m3_shadow_report_only'] = fz3
    return res


def finalize(out):
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text())
    checks = json.loads((out / 'checks' / 'checks.json').read_text())
    m3ref, m3clr = teacher_refs()
    ref10 = committed_10k()
    res = {'schema': 'm51_stage1_clears_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'eval_seeds': EVAL_SEEDS, 'sealed_final_seeds_used': 0, 'skills': 'NONE', 'deterministic': True,
           'max_episode_frames': CAP, 'checks': checks,
           'references': {'v3m3_teacher_m37_20k': {'mean_alive': TEACHER_MEAN, 'clears': TEACHER_CLEARS,
                                                   'per_seed_alive': {str(s): m3ref[s] for s in EVAL_SEEDS}},
                          'committed_10k_means': ref10},
           'primary_failed_jobs': [j for j in jobs if j.get('mode') == 'maskon' and j.get('rc') not in (0, None)],
           'primary_skipped_jobs': [j for j in jobs if j.get('mode') == 'maskon' and j.get('skipped')],
           'report_only_failed_or_skipped': [j for j in jobs if j.get('mode') == 'unmasked'
                                             and (j.get('skipped') or j.get('rc') not in (0, None))],
           'primary_maskon': {}, 'report_only_unmasked': {}, 'families': {}}
    for name in PRIMARY:
        d, cdir, fam, p = MODELS[name]
        ent = {'family': fam, 'parent': p, 'source': f'{d.name}/{cdir}/model.pt', 'model_sha256': committed_sha(name)}
        blk = _block(out / 'maskon' / name, name, 'maskon', m3ref, m3clr) if (out / 'maskon' / name).exists() else None
        if blk is None:
            res['primary_maskon'][name] = dict(ent, status='incomplete')
            continue
        blk['committed_10k_mean'] = ref10[name]
        res['primary_maskon'][name] = dict(ent, **blk)
    for name in UNMASKED:
        d, cdir, fam, p = MODELS[name]
        blk = _block(out / 'unmasked' / name, name, 'unmasked', m3ref, m3clr) if (out / 'unmasked' / name).exists() else None
        res['report_only_unmasked'][name] = (dict(blk, committed_10k_unmasked_mean=ref10[name]) if blk else
                                            {'status': 'incomplete'})
    for fam in FAMILIES:
        names = [n for n in PRIMARY if MODELS[n][2] == fam]
        cands = [res['primary_maskon'][n] for n in names if 'clears' in res['primary_maskon'][n]]
        complete = (len(cands) == len(names) and not any(MODELS[j['model']][2] == fam for j in
                                                          res['primary_failed_jobs'] + res['primary_skipped_jobs']))
        v, ev = verdict_family(cands, complete)
        fe = {'verdict': v, 'verdict_evidence': ev}
        if cands:
            fm = _mean(c['mean_alive'] for c in cands)
            fe['report_only'] = {'family_mean_alive': fm, 'teacher_gap_ratio': fm / TEACHER_MEAN,
                                 'family_clears': sum(c['clears'] for c in cands), 'family_episodes': 16 * len(cands),
                                 'teacher_clears_per_16': TEACHER_CLEARS,
                                 'family_clears_per_16_mean': _mean(c['clears'] for c in cands)}
        res['families'][fam] = fe
    res['verdict'] = {f: res['families'][f]['verdict'] for f in FAMILIES}
    res['verdict_evidence'] = {f: res['families'][f]['verdict_evidence'] for f in FAMILIES}
    run_dec = sum(j.get('decisions') or 0 for j in jobs if not j.get('skipped'))
    res['decisions'] = {'checks': checks['decisions'], 'run': run_dec, 'hard_stop': HARD_STOP,
                        'primary': sum(j.get('decisions') or 0 for j in jobs if j.get('mode') == 'maskon'
                                       and not j.get('skipped')),
                        'report_only_unmasked': sum(j.get('decisions') or 0 for j in jobs if j.get('mode') == 'unmasked'
                                                    and not j.get('skipped')),
                        'total': checks['decisions'] + run_dec}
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
        s.add_argument('--work-dir', default='/tmp/m51_work')
        if name in ('checks', 'run'):
            s.add_argument('--out-dir', required=True)
            s.add_argument('--nproc', type=int, default=os.cpu_count() or 1)
        if name == 'episode':
            s.add_argument('--model', choices=sorted(MODELS), required=True)
            s.add_argument('--mode', dest='ep_mode', choices=['maskon', 'unmasked'], required=True)
            s.add_argument('--eval-seed', type=int, required=True)
            s.add_argument('--out-prefix', required=True)
            s.add_argument('--stop-after', type=int)
            s.add_argument('--compact-trace', action='store_true')
    for name in ('finalize', 'recompute'):
        s = sub.add_parser(name)
        s.add_argument('out_dir')
    a = p.parse_args(argv)
    if a.mode == 'finalize':
        res = finalize(a.out_dir)
        print(json.dumps({k: res[k] for k in ('verdict', 'verdict_evidence')}, indent=1))
        return 0
    if a.mode == 'episode':
        a.mode = a.ep_mode
        return cmd_episode(a)
    return {'checks': cmd_checks, 'run': cmd_run, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
