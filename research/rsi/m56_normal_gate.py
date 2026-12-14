#!/usr/bin/env python3
"""M56: Normal-difficulty gate, teacher-first (claude/taisei-rsi-worker-brief-20261201-b.md task M56, carried
unchanged by brief 2026-12-01-c rank 1). Measurement only, no training. Preregistration: PREREGISTRATION below.

Rebuilt simulator (public Taisei 5668c41b + patch), Stage 1, Reimu A, 1-frame actions, skills NONE, deterministic.
**Difficulty is passed explicitly on every child command line (`--difficulty`, required, 1 = Easy, 2 = Normal) and
recorded in every report**: the configured value and the value the simulator reports in its state export
(`State.difficulty`, read at reset and at every pre-step state; any mismatch fails closed). One process per episode;
independent episodes run in parallel up to nproc.

H56a (teacher gate): the v3-m3 teacher clears Stage 1 Normal on >= 8/16 dev seeds with 0 Bombs.
H56b (zero-shot transfer): the better student family (by Normal clears) reaches >= 0.5 x the teacher's Normal clears.

Policies (Stage 1 Normal, 16 dev seeds 42152-42167, 20k cap):
  v3m3   = the v3-m3 teacher through the M37 path (first argmax of risk_aware_scores_geom(obs,
           m36.raw_enemy_bullets(env, obs), 3), torch_ppo.evaluate planner path, unmasked, trace_scores=True;
           = v3.1 on Stage 1, M49). EnvConfig(stage_id=1, difficulty=D, practice=False, max_frames=20000).
  E23 x3 and E22c x3 = the M51 primary path unchanged (m51_stage1_clears.cmd_episode mode maskon: e17 eval child,
           wall mask on, deterministic argmax, skills NONE, v3-m3 shadow + boss observer, .tsr kept for wins). The
           only change is m51's cap wrapper: it replaces the committed EnvConfig (max_frames 10,000, difficulty 1;
           anything else fails closed) by max_frames 20,000 and difficulty D. With D = 1 it is m51's wrapper.
  v31    = teacher v3.1 (M49: velocity_mode='fd_nomove', m49.raw_enemy_bullets_v31), report-only second teacher arm,
           run ONLY if the motion audit is MATERIAL (brief), last, budget-gated.
A read-only observer per decision logs the pre-step [boss.active, phase_index, attack_id, enemy bullets
(category PROJECTILE_ENEMY), State.difficulty].

Motion audit first (strategy §5 Cycle 15 rule; M48 method unchanged, m48_velocity_audit.cmd_episode with the
EnvConfig difficulty replaced 1 -> 2 and its seed check replaced by the M56 audit seeds): v3-m3-driven, Stage 1
Normal, training seeds 47970-47973, 10k cap each. Verdict = m48.verdict on table (c) pooled over the 4 seeds
(share of vulnerable decisions with an exported-velocity-inconsistent collision-active enemy bullet within 48 px):
MATERIAL >= 1%, NEGLIGIBLE < 0.1%, else MINOR; any failed episode or reported difficulty != 2 -> INCONCLUSIVE.
Reported before the dev evaluation. MATERIAL -> the evaluation still runs; the teacher result is labelled
"v3-m3 without the motion fix" and v31 is added as a report-only arm.

Pipeline checks (before the preregistration):
  c1 difficulty 1, e22c_48500, 42152, 20k: trace, observer and report identical to M51's committed mask-on episode.
  c2 difficulty 1, v3m3, 42160, 20k: trace rows and report identical to M37's committed eval/s1_m3/42160.
  c3 difficulty 2, v3m3, 42160, cap 600: State.difficulty == 2 at every state; the per-decision enemy-bullet
     counts of the first 600 decisions differ from c2's.
  c4 difficulty 2, e22c_48500, 42152, stopped after 600 rows: State.difficulty == 2; enemy-bullet counts differ
     from c1's first 600.

Criteria (brief M56 verbatim):
  H56a SUPPORTED iff teacher clears >= 8/16 and Bombs 0; FALSIFIED iff clears <= 2/16; else INDETERMINATE.
  H56b SUPPORTED iff the best family's mean clears per candidate >= 0.5 x teacher clears (and teacher clears >= 4);
       FALSIFIED iff <= 0.2 x; else INDETERMINATE. Teacher clears < 4 -> UNTESTED.
  Any failed / missing / budget-skipped primary episode of the teacher -> H56a INDETERMINATE (and H56b
  INDETERMINATE unless UNTESTED cannot be decided); of a student -> H56b INDETERMINATE (infrastructure failure is not
  evidence).
Report-only: mean alive, clear-as-cap (20,000 if won else alive; QA-15), deaths, death segment / boss phase,
  distinct first-hit decisions (F2), score, point_item_value, graze, enemy bullets per decision; the same Easy
  numbers extracted from the committed M51 (mask-on) and M37 (s1_m3) Easy reports and traces (no new runs);
  fatal outward-wall commands (teacher unmasked; students mask on, 0 by construction).
Budget: hard stop 2,500,000 decisions in total (checks + audit + evaluation); an episode launches only if actual
  spent + (running + 1) x its cap <= the hard stop. Every job <= 2 h.

Modes: checks / audit / run (parents), episode / audit-episode (children), finalize / recompute (pure).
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

import m51_stage1_clears as m51  # noqa: E402  (pure at import)

TASK_ID = 'M56'
PREREGISTRATION = 'T-20261128-177'
EASY, NORMAL = 1, 2
DIFFICULTIES = (EASY, NORMAL)
EVAL_SEEDS = list(range(42152, 42168))
SEALED = set(range(43000, 43100))
AUDIT_SEEDS = (47970, 47971, 47972, 47973)
AUDIT_CAP = 10_000
CAP = 20_000
COMMITTED_CAP = 10_000
CHECK_FRAMES = 600
HARD_STOP = 2_500_000
JOB_TIMEOUT_S = 2 * 3600
MARGIN = 3.0
H56A_SUPPORT, H56A_FALSIFY = 8, 2
H56B_SUPPORT, H56B_FALSIFY, H56B_MIN_TEACHER = 0.5, 0.2, 4
TEACHER = 'v3m3'
TEACHER_V31 = 'v31'
STUDENTS = list(m51.PRIMARY)
FAMILIES = ['E23', 'E22c']
POLICIES = [TEACHER] + STUDENTS + [TEACHER_V31]
M37_DIR = HERE / 'evidence' / 'm37_teacher_policy_20261130'
M51_DIR = HERE / 'evidence' / 'm51_stage1_clears_20261201'


def write_gz(path, rows):
    with gzip.GzipFile(path, 'wb', mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r) + '\n').encode())


def read_gz(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _mean(v):
    v = list(v)
    return math.fsum(v) / len(v) if v else None


# ------------------------------------------------------------------ pure (tested)
def check_difficulty(d):
    if int(d) not in DIFFICULTIES:
        raise SystemExit(f'--difficulty must be 1 (Easy) or 2 (Normal), got {d}')
    return int(d)


def check_eval_seed(seed):
    if seed in SEALED or seed not in EVAL_SEEDS:
        raise SystemExit('development evaluation seeds 42152-42167 only')


def check_audit_seed(seed):
    if seed in SEALED or seed in EVAL_SEEDS or seed not in AUDIT_SEEDS:
        raise SystemExit(f'seed {seed} is not an M56 audit training seed')


def replace_cfg(cfg, difficulty, max_frames=CAP):
    """The committed student EnvConfig (10k cap, Easy) -> (max_frames, difficulty); fails closed otherwise."""
    if int(cfg.max_frames) != COMMITTED_CAP or int(cfg.difficulty) != EASY:
        raise RuntimeError(f'unexpected committed EnvConfig max_frames={cfg.max_frames} difficulty={cfg.difficulty}')
    return dataclasses.replace(cfg, max_frames=int(max_frames), difficulty=check_difficulty(difficulty))


def clear_as_cap(rep):
    return CAP if rep.get('won') else rep['alive_frames']


def verdict_h56a(clears, bombs, complete):
    ev = {'teacher_clears': clears, 'teacher_bombs': bombs, 'complete': complete}
    if not complete:
        return 'INDETERMINATE', dict(ev, reason='incomplete teacher evaluation (infrastructure failure is not evidence)')
    if clears >= H56A_SUPPORT and bombs == 0:
        return 'SUPPORTED', dict(ev, reason=f'teacher clears {clears}/16 >= 8 and Bombs 0')
    if clears <= H56A_FALSIFY:
        return 'FALSIFIED', dict(ev, reason=f'teacher clears {clears}/16 <= 2')
    return 'INDETERMINATE', dict(ev, reason='neither SUPPORTED nor FALSIFIED')


def verdict_h56b(teacher_clears, teacher_complete, family_clears, students_complete):
    """family_clears: {family: [clears per candidate]}."""
    means = {f: (_mean(c) if len(c) == len(m51.PARENTS) else None) for f, c in family_clears.items()}
    ev = {'teacher_clears': teacher_clears, 'family_mean_clears_per_candidate': means,
          'teacher_complete': teacher_complete, 'students_complete': students_complete}
    if not teacher_complete:
        return 'INDETERMINATE', dict(ev, reason='incomplete teacher evaluation')
    if teacher_clears < H56B_MIN_TEACHER:
        return 'UNTESTED', dict(ev, reason=f'teacher clears {teacher_clears} < 4')
    if not students_complete or any(v is None for v in means.values()):
        return 'INDETERMINATE', dict(ev, reason='incomplete student evaluation')
    best = max(means, key=lambda f: (means[f], -FAMILIES.index(f)))
    ratio = means[best] / teacher_clears
    ev.update(best_family=best, ratio=ratio)
    if ratio >= H56B_SUPPORT - 1e-12:
        return 'SUPPORTED', dict(ev, reason=f'{best} mean clears {means[best]:.3f} >= 0.5 x {teacher_clears}')
    if ratio <= H56B_FALSIFY + 1e-12:
        return 'FALSIFIED', dict(ev, reason=f'{best} mean clears {means[best]:.3f} <= 0.2 x {teacher_clears}')
    return 'INDETERMINATE', dict(ev, reason=f'ratio {ratio:.3f} between 0.2 and 0.5')


def budget_ok(spent, n_running, cap, hard_stop=HARD_STOP):
    return spent + (n_running + 1) * cap <= hard_stop


def plan_eval(include_v31):
    """(policy, seed) in the fixed order: teacher first, then students interleaved by seed, then v31 (if any)."""
    jobs = [(TEACHER, s) for s in EVAL_SEEDS]
    for s in EVAL_SEEDS:
        jobs += [(n, s) for n in STUDENTS]
    if include_v31:
        jobs += [(TEACHER_V31, s) for s in EVAL_SEEDS]
    return jobs


def counts_differ(a, b, n=CHECK_FRAMES):
    a, b = list(a)[:n], list(b)[:n]
    return len(a) == n and len(b) == n and a != b


# ------------------------------------------------------------------ native: read-only observer
def make_observer(base, prefix, difficulty, holder):
    from native_rl.taisei_ffi import PROJECTILE_ENEMY
    rows, meta = [], {'configured_difficulty': int(difficulty), 'reported_difficulty_at_reset': None,
                      'reported_difficulty_values': [], 'stage_id': None}

    class M56Env(base):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            holder['env'] = self

        def reset(self, *args, **kw):
            out = super().reset(*args, **kw)
            st = self.prev[0]
            meta['reported_difficulty_at_reset'] = int(st.difficulty)
            meta['stage_id'] = int(st.stage_id)
            if int(st.difficulty) != int(difficulty):
                raise RuntimeError(f'simulator reports difficulty {st.difficulty}, configured {difficulty}')
            return out

        def step(self, action):
            st, arr = self.prev
            b = st.boss
            n_enemy = sum(1 for z in arr['projectiles'] if z.category == PROJECTILE_ENEMY)
            if int(st.difficulty) != int(difficulty):
                raise RuntimeError('reported difficulty changed during the episode')
            rows.append([int(b.active), int(b.phase_index), int(b.attack_id), n_enemy, int(st.difficulty)])
            return super().step(action)

        def __exit__(self, *exc):
            meta['reported_difficulty_values'] = sorted({r[4] for r in rows} | {meta['reported_difficulty_at_reset']})
            meta['decisions'] = len(rows)
            write_gz(str(prefix) + '.m56obs.jsonl.gz', rows)
            pathlib.Path(str(prefix) + '.m56meta.json').write_text(json.dumps(meta, sort_keys=True) + '\n')
            return super().__exit__(*exc)
    return M56Env


def _student_cap_wrapper(difficulty, prefix, holder):
    def _cw(stop_after):
        from native_rl import torch_ppo
        torch_ppo.TaiseiEnv = make_observer(torch_ppo.TaiseiEnv, prefix, difficulty, holder)
        orig = torch_ppo.evaluate

        def evaluate(cfg, *args, **kw):
            cfg = replace_cfg(cfg, difficulty)
            if stop_after is None:
                return orig(cfg, *args, **kw)
            cb = kw.get('trace_callback')
            n = [0]

            def counted(row):
                cb(row)
                n[0] += 1
                if n[0] >= stop_after:
                    raise m51._Stop()
            kw['trace_callback'] = counted
            try:
                return orig(cfg, *args, **kw)
            except m51._Stop:  # the env's with-block was left by the exception, so __exit__ already ran
                return [{'stopped_after_trace_rows': n[0], 'max_frames': CAP, 'frames': n[0]}]
        torch_ppo.evaluate = evaluate
    return _cw


def cmd_episode(a):
    d = check_difficulty(a.difficulty)
    check_eval_seed(a.seed)
    prefix = pathlib.Path(a.out_prefix)
    holder = {}
    if a.policy in STUDENTS:
        m51._cap_wrapper = _student_cap_wrapper(d, prefix, holder)
        ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, model=a.policy, mode='maskon',
                                eval_seed=a.seed, out_prefix=str(prefix), work_dir=a.work_dir,
                                stop_after=a.stop_after, compact_trace=True)
        rc = m51.cmd_episode(ns)
        _stamp_report(prefix, d)
        return rc
    import torch
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    import m36_teacher_geom as m36
    from risk_aware_teacher import risk_aware_scores_geom
    torch.set_num_threads(1)
    obs_cls = make_observer(torch_ppo.TaiseiEnv, prefix, d, holder)

    class Saver(obs_cls):
        def __exit__(self, *exc):
            self.native.save_replay(str(prefix) + '.tsr')
            return super().__exit__(*exc)

    if a.policy == TEACHER:
        def planner(obs):
            sc = risk_aware_scores_geom(obs, m36.raw_enemy_bullets(holder['env'], obs), MARGIN)
            return m36.label_of([float(x) for x in sc])
    else:
        import m49_teacher_v31 as m49

        def planner(obs):
            raw = m49.raw_enemy_bullets_v31(holder['env'], obs)
            sc = risk_aware_scores_geom(obs, [r[:6] for r in raw], MARGIN, velocity_mode='fd_nomove')
            return m36.label_of([float(x) for x in sc])

    torch_ppo.TaiseiEnv = Saver  # evaluate() looks the class up in its module globals
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=1, difficulty=d,
                    practice=False, max_frames=int(a.max_frames))
    trace = []
    reports = torch_ppo.evaluate(cfg, None, episodes=1, seed=a.seed, planner=planner,
                                 trace_callback=trace.append, trace_scores=True)
    write_gz(str(prefix) + '.trace.jsonl.gz', trace)
    write_gz(str(prefix) + '.report.jsonl.gz', reports)
    tsr = pathlib.Path(str(prefix) + '.tsr')
    if tsr.exists() and not reports[0].get('won') and not a.keep_tsr:
        tsr.unlink()
    _stamp_report(prefix, d)
    sys.stdout.flush()
    os._exit(0)


def _stamp_report(prefix, d):
    """Configured + reported difficulty into <prefix>.difficulty.json (the report file itself stays the evaluator's
    output, so it remains comparable to the committed M37 / M51 reports)."""
    meta = json.loads(pathlib.Path(str(prefix) + '.m56meta.json').read_text())
    out = {'configured_difficulty': d, 'difficulty_name': {1: 'Easy', 2: 'Normal'}[d],
           'reported_difficulty_values': meta['reported_difficulty_values'],
           'reported_field': 'taisei_ffi.State.difficulty (pre-step snapshot env.prev[0], every decision)',
           'stage_id_reported': meta['stage_id']}
    if out['reported_difficulty_values'] != [d]:
        raise RuntimeError('reported difficulty mismatch')
    pathlib.Path(str(prefix) + '.difficulty.json').write_text(json.dumps(out, sort_keys=True) + '\n')


def cmd_audit_episode(a):
    d = check_difficulty(a.difficulty)
    check_audit_seed(a.seed)
    import m48_velocity_audit as m48
    from native_rl import env as env_mod
    from native_rl import torch_ppo
    real = env_mod.EnvConfig

    def cfg_factory(*args, **kw):
        if kw.get('difficulty') != EASY or kw.get('stage_id') != 1:
            raise RuntimeError('unexpected M48 EnvConfig')
        kw['difficulty'] = d
        return real(*args, **kw)
    env_mod.EnvConfig = cfg_factory
    m48.check_seed = check_audit_seed
    prefix = pathlib.Path(a.out_prefix)
    holder = {}
    torch_ppo.TaiseiEnv = make_observer(torch_ppo.TaiseiEnv, prefix, d, holder)
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, stage=1, seed=a.seed,
                            max_frames=AUDIT_CAP, out_prefix=str(prefix), pipecheck=False)
    _orig_exit = os._exit

    def _exit(code):
        _stamp_report(prefix, d)
        _orig_exit(code)
    os._exit = _exit
    m48.cmd_episode(ns)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def ep_cmd(a, policy, difficulty, seed, prefix, max_frames=CAP, stop_after=None, keep_tsr=False):
    cmd = [sys.executable, __file__, 'episode', *_lib(a), '--policy', policy, '--difficulty', str(difficulty),
           '--seed', str(seed), '--max-frames', str(max_frames), '--out-prefix', str(prefix),
           '--work-dir', a.work_dir]
    if stop_after is not None:
        cmd += ['--stop-after', str(stop_after)]
    if keep_tsr:
        cmd += ['--keep-tsr']
    return cmd


def run_queue(specs, nproc, jobs, jobs_path, spent0):
    """specs: dicts with cmd, prefix, cap, key. Budget-gated launch; records rc / decisions / wall."""
    pending, running = list(specs), []
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}

    def spent():
        return spent0 + sum(j.get('decisions') or 0 for j in jobs if not j.get('skipped'))
    while pending or running:
        while len(running) < nproc and pending:
            sp = pending.pop(0)
            if not budget_ok(spent(), len(running), sp['cap']):
                jobs.append(dict(sp['key'], skipped='budget_hard_stop'))
                jobs_path.write_text(json.dumps(jobs, indent=1) + '\n')
                continue
            errf = open(sp['prefix'] + '.stderr.txt', 'w')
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
            rp = pathlib.Path(sp['prefix'] + '.report.jsonl.gz')
            rep = read_gz(rp)[0] if rc == 0 and rp.exists() else None
            if rc == 0 and rep is None:
                rc = 'no_report'
            rec = dict(sp['key'], rc=rc, wall_s=round(time.time() - t0, 1),
                       decisions=rep['frames'] if rep else sp['cap'],
                       alive_frames=rep.get('alive_frames') if rep else None, won=rep.get('won') if rep else None)
            err = pathlib.Path(sp['prefix'] + '.stderr.txt')
            if rc == 0 and err.exists() and err.stat().st_size == 0:
                err.unlink()
            jobs.append(rec)
            jobs_path.write_text(json.dumps(jobs, indent=1) + '\n')
            print(json.dumps(rec), flush=True)


def cmd_checks(a):
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=False)
    specs = [
        ('c1', 'e22c_48500', EASY, 42152, CAP, None),
        ('c2', TEACHER, EASY, 42160, CAP, None),
        ('c3', TEACHER, NORMAL, 42160, CHECK_FRAMES, None),
        ('c4', 'e22c_48500', NORMAL, 42152, CAP, CHECK_FRAMES),
    ]
    sp = []
    for cid, pol, d, s, cap, stop in specs:
        prefix = str(out / f'{cid}_{pol}_d{d}_{s}')
        sp.append({'cmd': ep_cmd(a, pol, d, s, prefix, max_frames=cap, stop_after=stop), 'prefix': prefix,
                   'cap': stop or cap, 'key': {'check': cid, 'policy': pol, 'difficulty': d, 'seed': s}})
    jobs = []
    run_queue(sp, a.nproc, jobs, out / 'jobs.json', 0)
    res = checks_summary(out)
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'detail'}, indent=1))
    return 0 if res['pipeline_check_pass'] else 1


def _enemy_counts(prefix):
    return [r[3] for r in read_gz(str(prefix) + '.m56obs.jsonl.gz')]


def checks_summary(out):
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text())
    res = {'decisions': sum(j.get('decisions') or 0 for j in jobs), 'jobs': jobs, 'detail': {}}
    p = {j['check']: out / f"{j['check']}_{j['policy']}_d{j['difficulty']}_{j['seed']}" for j in jobs}
    ok = all(j.get('rc') == 0 for j in jobs) and len(jobs) == 4
    det = res['detail']
    try:
        # c1: student, Easy, identical to M51
        mine_tr = read_gz(f"{p['c1']}.trace.jsonl.gz")
        ref_tr = read_gz(M51_DIR / 'maskon' / 'e22c_48500' / 'eval_42152.trace.jsonl.gz')
        mine_ob = read_gz(f"{p['c1']}.obs.jsonl.gz")
        ref_ob = read_gz(M51_DIR / 'maskon' / 'e22c_48500' / 'eval_42152.obs.jsonl.gz')
        mine_rep = read_gz(f"{p['c1']}.report.jsonl.gz")
        ref_rep = read_gz(M51_DIR / 'maskon' / 'e22c_48500' / 'eval_42152.report.jsonl.gz')
        det['c1'] = {'rows': len(mine_tr), 'ref_rows': len(ref_tr), 'trace_identical': mine_tr == ref_tr,
                     'observer_identical': mine_ob == ref_ob, 'report_identical': mine_rep == ref_rep,
                     'difficulty': json.loads(pathlib.Path(f"{p['c1']}.difficulty.json").read_text())}
        det['c1']['pass'] = bool(det['c1']['trace_identical'] and det['c1']['observer_identical']
                                 and det['c1']['report_identical'] and det['c1']['difficulty']['reported_difficulty_values'] == [1])
        # c2: teacher, Easy, identical to M37
        mine_tr = read_gz(f"{p['c2']}.trace.jsonl.gz")
        ref_tr = read_gz(M37_DIR / 'eval' / 's1_m3' / '42160.trace.jsonl.gz')
        mine_rep = read_gz(f"{p['c2']}.report.jsonl.gz")
        ref_rep = read_gz(M37_DIR / 'eval' / 's1_m3' / '42160.report.jsonl.gz')
        det['c2'] = {'rows': len(mine_tr), 'ref_rows': len(ref_tr), 'trace_identical': mine_tr == ref_tr,
                     'report_identical': mine_rep == ref_rep,
                     'difficulty': json.loads(pathlib.Path(f"{p['c2']}.difficulty.json").read_text())}
        det['c2']['pass'] = bool(det['c2']['trace_identical'] and det['c2']['report_identical']
                                 and det['c2']['difficulty']['reported_difficulty_values'] == [1])
        # c3 / c4: Normal reported, bullet counts differ from Easy in the first 600 decisions
        for cid, easy in (('c3', 'c2'), ('c4', 'c1')):
            dn = json.loads(pathlib.Path(f"{p[cid]}.difficulty.json").read_text())
            n, e = _enemy_counts(p[cid]), _enemy_counts(p[easy])
            first = next((i for i, (x, y) in enumerate(zip(n, e)) if x != y), None)
            det[cid] = {'difficulty': dn, 'decisions_logged': len(n), 'counts_differ_first_600': counts_differ(n, e),
                        'first_differing_decision': first,
                        'enemy_bullets_sum_first_600': {'normal': sum(n[:CHECK_FRAMES]), 'easy': sum(e[:CHECK_FRAMES])},
                        'enemy_bullets_max_first_600': {'normal': max(n[:CHECK_FRAMES]), 'easy': max(e[:CHECK_FRAMES])}}
            det[cid]['pass'] = bool(dn['reported_difficulty_values'] == [2] and det[cid]['counts_differ_first_600'])
        ok = ok and all(det[c]['pass'] for c in ('c1', 'c2', 'c3', 'c4'))
    except (FileNotFoundError, KeyError) as exc:
        det['error'] = repr(exc)
        ok = False
    res['pipeline_check_pass'] = bool(ok)
    return res


def cmd_audit(a):
    out = pathlib.Path(a.out_dir)
    checks = json.loads((out / 'checks' / 'checks.json').read_text())
    if not checks['pipeline_check_pass']:
        sys.exit('pipeline check failed; not launching')
    ad = out / 'audit'
    ad.mkdir(exist_ok=False)
    sp = []
    for s in AUDIT_SEEDS:
        prefix = str(ad / str(s))
        cmd = [sys.executable, __file__, 'audit-episode', *_lib(a), '--difficulty', str(NORMAL), '--seed', str(s),
               '--out-prefix', prefix]
        sp.append({'cmd': cmd, 'prefix': prefix, 'cap': AUDIT_CAP, 'key': {'audit_seed': s}})
    jobs = []
    run_queue(sp, a.nproc, jobs, ad / 'jobs.json', checks['decisions'])
    res = audit_summary(ad)
    (ad / 'audit.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: res[k] for k in ('verdict', 'c_share', 'vulnerable_decisions', 'vul_with_incons_near48')}))
    return 0


def audit_summary(ad):
    import m48_velocity_audit as m48
    ad = pathlib.Path(ad)
    jobs = json.loads((ad / 'jobs.json').read_text())
    eps, valid = [], len(jobs) == len(AUDIT_SEEDS) and all(j.get('rc') == 0 for j in jobs)
    diffs = {}
    for s in AUDIT_SEEDS:
        try:
            frames = read_gz(ad / f'{s}.frames.jsonl.gz')
            incons = read_gz(ad / f'{s}.incons.jsonl.gz')
            meta = json.loads((ad / f'{s}.meta.json').read_text())
            diffs[str(s)] = json.loads((ad / f'{s}.difficulty.json').read_text())
        except FileNotFoundError:
            valid = False
            continue
        eps.append((s, frames, incons, meta))
        valid = valid and diffs[str(s)]['reported_difficulty_values'] == [NORMAL]
    rep = m48.stage_report(eps) if eps else {}
    valid = valid and rep.get('vulnerable_decisions', 0) > 0
    c = rep.get('c_share')
    return {'stage': 1, 'difficulty': NORMAL, 'seeds': list(AUDIT_SEEDS), 'cap': AUDIT_CAP,
            'decisions': sum(j.get('decisions') or 0 for j in jobs), 'valid': bool(valid),
            'verdict': m48.verdict(c, valid), 'c_share': c,
            'vulnerable_decisions': rep.get('vulnerable_decisions'),
            'vul_with_incons_near48': rep.get('vul_with_incons_near48'), 'difficulty_records': diffs,
            'thresholds': {'MATERIAL_ge': m48.MATERIAL, 'NEGLIGIBLE_lt': m48.NEGLIGIBLE}, 'stage_report': rep}


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    checks = json.loads((out / 'checks' / 'checks.json').read_text())
    audit = json.loads((out / 'audit' / 'audit.json').read_text())
    if not checks['pipeline_check_pass']:
        sys.exit('pipeline check failed; not launching')
    if PREREGISTRATION is None:
        sys.exit('not preregistered')
    include_v31 = audit['verdict'] == 'MATERIAL'
    ed = out / 'eval'
    jobs_path = ed / 'jobs.json'
    ed.mkdir(exist_ok=True)
    jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else []
    done = {(j['policy'], j['seed']) for j in jobs if j.get('rc') == 0}
    sp = []
    for pol, s in plan_eval(include_v31):
        if (pol, s) in done:
            continue
        d = ed / pol
        d.mkdir(exist_ok=True)
        prefix = str(d / f'eval_{s}')
        sp.append({'cmd': ep_cmd(a, pol, NORMAL, s, prefix), 'prefix': prefix, 'cap': CAP,
                   'key': {'policy': pol, 'seed': s, 'difficulty': NORMAL}})
    run_queue(sp, a.nproc, jobs, jobs_path, checks['decisions'] + audit['decisions'])
    res = finalize(out)
    print(json.dumps({k: res[k] for k in ('verdict', 'verdict_evidence')}, indent=1))
    return 0


# ------------------------------------------------------------------ analysis (pure over committed files)
def _seed_row(rep, tr, ob, compact):
    import e12_ppo_warmstart as e12
    import survival_dodge_audit
    rows = [e12.expand_row(r) for r in tr] if compact else tr
    lab = m51.segment_labels([o[:3] for o in ob])
    hits = m51.hit_indices(tr)
    fo = survival_dodge_audit.analyze(rows)['metrics']['fatal_outward_command_decisions']
    return {'alive': rep['alive_frames'], 'frames': rep['frames'], 'deaths': rep['deaths'],
            'bombs_used': rep['bombs_used'], 'cleared': bool(rep['cleared']), 'won': bool(rep['won']),
            'truncated': bool(rep['truncated']), 'boss_damage': rep['boss_damage'], 'score': rep.get('score'),
            'point_item_value': rep.get('point_item_value'), 'graze': rep.get('graze'),
            'clear_as_cap': clear_as_cap(rep), 'fatal_outward_command_decisions': fo,
            'first_hit_decision': m51.first_hit(tr), 'hit_segments': [lab[i] for i in hits],
            'end_segment': lab[-1] if lab else None,
            'enemy_bullets_mean': _mean(o[3] for o in ob) if ob else None,
            'projectile_count_mean': _mean(r['pre']['projectile_count'] for r in tr) if tr else None}


def summarize(per_seed):
    seg = {}
    for x in per_seed:
        for h in x['hit_segments']:
            k = m51.rollup(h)
            seg[k] = seg.get(k, 0) + 1
    fh = [x['first_hit_decision'] for x in per_seed]
    nonclear = [x['alive'] for x in per_seed if not x['cleared']]
    return {'episodes': len(per_seed), 'clears': sum(x['cleared'] for x in per_seed),
            'won': sum(x['won'] for x in per_seed), 'deaths': sum(x['deaths'] for x in per_seed),
            'bombs_used': sum(x['bombs_used'] for x in per_seed),
            'fatal_outward_command_decisions': sum(x['fatal_outward_command_decisions'] for x in per_seed),
            'mean_alive': _mean(x['alive'] for x in per_seed),
            'mean_alive_non_cleared': _mean(nonclear), 'clear_as_cap_mean': _mean(x['clear_as_cap'] for x in per_seed),
            'boss_damage_mean': _mean(x['boss_damage'] for x in per_seed),
            'score_mean': _mean(x['score'] for x in per_seed if x['score'] is not None),
            'point_item_value_mean': _mean(x['point_item_value'] for x in per_seed
                                           if x['point_item_value'] is not None),
            'graze_mean': _mean(x['graze'] for x in per_seed if x['graze'] is not None),
            'enemy_bullets_per_decision_mean': _mean(x['enemy_bullets_mean'] for x in per_seed
                                                     if x['enemy_bullets_mean'] is not None),
            'projectile_count_per_decision_mean': _mean(x['projectile_count_mean'] for x in per_seed
                                                        if x['projectile_count_mean'] is not None),
            'hits_by_segment_rollup': dict(sorted(seg.items())),
            'distinct_first_hit_decisions': len(set(fh)), 'seeds_without_hit': sum(f is None for f in fh)}


def easy_baseline():
    """Report-only Easy numbers from the committed M51 mask-on and M37 s1_m3 reports + traces (no new runs)."""
    out = {}
    per = []
    for s in EVAL_SEEDS:
        rep = read_gz(M37_DIR / 'eval' / 's1_m3' / f'{s}.report.jsonl.gz')[0]
        tr = read_gz(M37_DIR / 'eval' / 's1_m3' / f'{s}.trace.jsonl.gz')
        per.append({'seed': s, 'alive': rep['alive_frames'], 'deaths': rep['deaths'], 'cleared': bool(rep['cleared']),
                    'won': bool(rep['won']), 'score': rep.get('score'), 'point_item_value': rep.get('point_item_value'),
                    'graze': rep.get('graze'), 'clear_as_cap': clear_as_cap(rep),
                    'projectile_count_mean': _mean(r['pre']['projectile_count'] for r in tr)})
    out[TEACHER] = _easy_sum(per, 'M37 eval/s1_m3 (T-20261128-138)')
    for name in STUDENTS:
        per = []
        for s in EVAL_SEEDS:
            rep = read_gz(M51_DIR / 'maskon' / name / f'eval_{s}.report.jsonl.gz')[0]
            tr = read_gz(M51_DIR / 'maskon' / name / f'eval_{s}.trace.jsonl.gz')
            per.append({'seed': s, 'alive': rep['alive_frames'], 'deaths': rep['deaths'],
                        'cleared': bool(rep['cleared']), 'won': bool(rep['won']), 'score': rep.get('score'),
                        'point_item_value': rep.get('point_item_value'), 'graze': rep.get('graze'),
                        'clear_as_cap': clear_as_cap(rep),
                        'projectile_count_mean': _mean(r['pre']['projectile_count'] for r in tr)})
        out[name] = _easy_sum(per, f'M51 maskon/{name} (T-20261128-167)')
    return out


def _easy_sum(per, source):
    return {'source': source, 'clears': sum(x['cleared'] for x in per), 'deaths': sum(x['deaths'] for x in per),
            'mean_alive': _mean(x['alive'] for x in per), 'clear_as_cap_mean': _mean(x['clear_as_cap'] for x in per),
            'score_mean': _mean(x['score'] for x in per if x['score'] is not None),
            'point_item_value_mean': _mean(x['point_item_value'] for x in per if x['point_item_value'] is not None),
            'graze_mean': _mean(x['graze'] for x in per if x['graze'] is not None),
            'projectile_count_per_decision_mean': _mean(x['projectile_count_mean'] for x in per)}


def finalize(out):
    out = pathlib.Path(out)
    checks = json.loads((out / 'checks' / 'checks.json').read_text())
    audit = json.loads((out / 'audit' / 'audit.json').read_text())
    jobs = json.loads((out / 'eval' / 'jobs.json').read_text())
    res = {'schema': 'm56_normal_gate_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'stage': 1, 'difficulty': NORMAL, 'difficulty_name': 'Normal', 'eval_seeds': EVAL_SEEDS,
           'sealed_final_seeds_used': 0, 'skills': 'NONE', 'deterministic': True, 'max_episode_frames': CAP,
           'checks_pass': checks['pipeline_check_pass'],
           'motion_audit': {k: audit[k] for k in ('verdict', 'c_share', 'vulnerable_decisions',
                                                  'vul_with_incons_near48', 'valid', 'decisions', 'seeds')},
           'teacher_label': ('v3-m3 without the motion fix' if audit['verdict'] == 'MATERIAL' else 'v3-m3'),
           'policies': {}, 'failed_jobs': [j for j in jobs if j.get('rc') not in (0, None)],
           'skipped_jobs': [j for j in jobs if j.get('skipped')]}
    ok_jobs = {(j['policy'], j['seed']) for j in jobs if j.get('rc') == 0}
    for pol in POLICIES:
        d = out / 'eval' / pol
        if not d.exists():
            continue
        per = []
        for s in EVAL_SEEDS:
            if (pol, s) not in ok_jobs:
                continue
            pre = d / f'eval_{s}'
            rep = read_gz(f'{pre}.report.jsonl.gz')[0]
            tr = read_gz(f'{pre}.trace.jsonl.gz')
            ob = read_gz(f'{pre}.m56obs.jsonl.gz')
            dif = json.loads(pathlib.Path(f'{pre}.difficulty.json').read_text())
            if dif['reported_difficulty_values'] != [NORMAL] or len(ob) != len(tr) or len(tr) != rep['frames']:
                raise ValueError(f'{pol} {s}: difficulty / length check failed')
            per.append(dict(_seed_row(rep, tr, ob, compact=pol in STUDENTS), seed=s,
                            configured_difficulty=dif['configured_difficulty'],
                            reported_difficulty=dif['reported_difficulty_values'][0],
                            tsr_saved=pathlib.Path(f'{pre}.tsr').exists()))
        ent = {'complete': len(per) == len(EVAL_SEEDS), 'per_seed': per, **summarize(per)}
        if pol in STUDENTS:
            dd, cdir, fam, p = m51.MODELS[pol]
            ent.update(family=fam, parent=p, source=f'{dd.name}/{cdir}/model.pt', model_sha256=m51.committed_sha(pol),
                       path='M51 primary (mask on)')
        else:
            ent.update(path='M37 planner path (unmasked)' if pol == TEACHER else 'M49 v3.1 planner (report-only)')
        res['policies'][pol] = ent
    t = res['policies'].get(TEACHER, {'complete': False, 'clears': 0, 'bombs_used': 0})
    va, eva = verdict_h56a(t.get('clears', 0), t.get('bombs_used', 0), t['complete'])
    fam_clears, st_complete = {}, True
    for name in STUDENTS:
        e = res['policies'].get(name)
        if not e or not e['complete']:
            st_complete = False
            continue
        fam_clears.setdefault(e['family'], []).append(e['clears'])
    for f in FAMILIES:
        fam_clears.setdefault(f, [])
    vb, evb = verdict_h56b(t.get('clears', 0), t['complete'], fam_clears, st_complete)
    res['verdict'] = {'H56a': va, 'H56b': vb}
    res['verdict_evidence'] = {'H56a': eva, 'H56b': evb}
    res['families'] = {f: {'clears_per_candidate': fam_clears[f], 'clears_total': sum(fam_clears[f]),
                           'deaths_total': sum(res['policies'][n]['deaths'] for n in STUDENTS
                                               if n in res['policies'] and m51.MODELS[n][2] == f)}
                       for f in FAMILIES}
    res['easy_baseline_report_only'] = easy_baseline()
    res['normal_vs_easy_check_counts'] = {c: checks['detail'][c].get('enemy_bullets_sum_first_600')
                                          for c in ('c3', 'c4')}
    ev_dec = sum(j.get('decisions') or 0 for j in jobs if not j.get('skipped'))
    res['decisions'] = {'checks': checks['decisions'], 'audit': audit['decisions'], 'eval': ev_dec,
                        'total': checks['decisions'] + audit['decisions'] + ev_dec, 'hard_stop': HARD_STOP}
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
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('checks', 'audit', 'run', 'episode', 'audit-episode'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
        s.add_argument('--work-dir', default='/tmp/m56_work')
        if name in ('checks', 'audit', 'run'):
            s.add_argument('--out-dir', required=True)
            s.add_argument('--nproc', type=int, default=os.cpu_count() or 1)
        if name in ('episode', 'audit-episode'):
            s.add_argument('--difficulty', type=int, required=True)
            s.add_argument('--seed', type=int, required=True)
            s.add_argument('--out-prefix', required=True)
        if name == 'episode':
            s.add_argument('--policy', choices=POLICIES, required=True)
            s.add_argument('--max-frames', type=int, default=CAP)
            s.add_argument('--stop-after', type=int)
            s.add_argument('--keep-tsr', action='store_true')
    for name in ('finalize', 'recompute'):
        s = sub.add_parser(name)
        s.add_argument('out_dir')
    a = p.parse_args(argv)
    if a.cmd == 'finalize':
        res = finalize(a.out_dir)
        print(json.dumps({k: res[k] for k in ('verdict', 'verdict_evidence')}, indent=1))
        return 0
    if a.cmd == 'episode':
        return cmd_episode(a)
    if a.cmd == 'audit-episode':
        return cmd_audit_episode(a)
    return {'checks': cmd_checks, 'audit': cmd_audit, 'run': cmd_run, 'recompute': cmd_recompute}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
