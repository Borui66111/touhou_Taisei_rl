#!/usr/bin/env python3
"""M7: Stage 3 Easy laser coverage, render-vs-export check, zero-shot laser baseline (brief M7).

Preregistration: ledger T-20261128-78 (claude/taisei-rsi-worker-brief-20261129-c.md, task M7).
Measurement only, no training. Rebuilt simulator (public Taisei 5668c41b + patch), Reimu A,
1-frame actions, 10k-frame cap, deterministic, skills NONE, one process per episode.

Step 1 (coverage): E2 risk teacher on Stage 3 Easy (stage 3, difficulty 1), dev seeds 42152 and
    42153, via `m5_laser_coverage.py episode` UNCHANGED (raw laser export logged on every
    observation; .tsr saved). Fallback, only if both have 0 lasers: one Stage 3 Normal episode
    (seed 42152), then stop (steps 2-3 are not run).
Step 2 (export vs renderer): `m5_laser_coverage.py render` + `check` UNCHANGED on the first
    laser-bearing survey episode: 3 frames (10/50/90% quantiles of the frames with >= 1
    collision-active laser), PASS rules of T-20261128-74. Label: self-consistent vs renderer.
Step 3 (zero-shot baseline, only if step 2 is not FAIL): teacher, heuristic, E8 child-48600,
    E8 child-48700 on Stage 3 Easy dev seeds 42152-42159 through native_rl.torch_ppo.evaluate
    (planners: risk_aware_action / heuristic_action; children: deterministic argmax,
    force_skill_none). The teacher's 42152/42153 episodes ARE the step-1 survey episodes (same
    deterministic evaluate path; the m5 spy only reads observations), so the teacher runs 6 new
    episodes. Every fatal transition (pre-step alive & vulnerable, then a hit / death increment;
    as survival_dodge_audit v2) is classified by its PRE-step state:
      laser-near  = nearest collision-active laser point clearance (separation - half_width) < 24 px
      bullet-near = survival_dodge_audit._threat_proxy(pre) (linear bullet proxy, 18 px / 20 frames)
      laser_proximate (laser-near and not bullet-near) | both | bullet_only | neither
H7 (students untrained on lasers are laser-blind), share = laser_proximate / fatal transitions
    (share = 0 for an arm with no fatal transition):
    SUPPORTED  if share(child-48600) >= share(teacher) + 0.15 AND share(child-48700) >= share(teacher) + 0.15
    FALSIFIED  if share(child-48600) <= share(teacher) AND share(child-48700) <= share(teacher)
    otherwise INDETERMINATE. If the teacher has 0 fatal transitions, compare raw counts: FALSIFIED
    if both children have 0 laser-proximate deaths; SUPPORTED if both have >= 1 AND share >= 0.15;
    otherwise INDETERMINATE. Any incomplete arm (budget, > 60 min job, infrastructure) ->
    INDETERMINATE (infrastructure failures are not evidence).
Budget: teacher <= 100k decisions (survey + eval), every other arm <= 80k; an episode starts only
    if spent + 10,000 <= cap (env.py caps an episode at max_frames). Ride-along (separate, not H7): E8 child-48600 Stage 1 Easy seed
    42152, replay saved and >= 3 frames rendered; <= 10,000 decisions.

Modes: survey / render / check / eval / rideon (parent), eval-episode (child), finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m5_laser_coverage as m5  # noqa: E402  (pure helpers; no native code at module level)
import survival_dodge_audit  # noqa: E402

PREREGISTRATION = 'T-20261128-78'
TASK_ID = 'M7'
M5 = HERE / 'm5_laser_coverage.py'
STAGE, EASY, NORMAL = 3, 1, 2
SURVEY = [('S1', STAGE, EASY, 42152), ('S2', STAGE, EASY, 42153)]
FALLBACK = [('N1', STAGE, NORMAL, 42152)]
EVAL_SEEDS = list(range(42152, 42160))
SEALED = set(range(43000, 43100))
MAX_EPISODE_DECISIONS = 10_000  # env.py: an episode never exceeds max_frames (10k) one-frame decisions
CAPS = {'teacher': 100_000, 'heuristic': 80_000, 'e8_child_48600': 80_000, 'e8_child_48700': 80_000}
ARMS = list(CAPS)
LASER_CLEARANCE_PX = 24.0
SHARE_MARGIN = 0.15
E8_DIR = 'research/rsi/evidence/e8_dagger_finetune_20261129'
E8_CHILDREN = {
    48600: 'bdd4270578e97a2a2317169517b10423e20d936ac0931dcad13aee1d88e53ee9',
    48700: '3a0725a1325a82ee5f9bd64d95b801ef9a9b9a5526451b0d7e528b525c523480',
}
RIDE = dict(parent=48600, stage=1, difficulty=1, seed=42152, expected_alive=8268, expected_frames=8468)


def sha256(path):
    return m5.sha256(path)


def read_jsonl(path):
    return m5.read_jsonl(path)


def write_gz(path, rows):
    m5.write_gz(path, rows)


def checkpoint(arm):
    parent = int(arm.rsplit('_', 1)[1])
    return ROOT / E8_DIR / f'e8_child_of_{parent}' / 'child.pt', E8_CHILDREN[parent]


# ------------------------------------------------------------------ pure analysis (tested)
def classify_fatal(rows, clearance_px=LASER_CLEARANCE_PX):
    """Fatal transitions of one arm's trace rows, classified by the PRE-step state.

    Fatal = pre alive & vulnerable (invulnerable is False) and (deaths increments or alive -> not alive),
    exactly the audit v2 'pre_vulnerable_death_transitions' set."""
    out = {'fatal_transitions': 0, 'laser_proximate': 0, 'both': 0, 'bullet_only': 0, 'neither': 0,
           'lasers_present_unmeasured': 0, 'events': []}
    for r in rows:
        pre, post = r['pre'], r['post']
        if not (pre['alive'] and pre.get('invulnerable') is False):
            continue
        if not (post['deaths'] > pre['deaths'] or not post['alive']):
            continue
        q = pre.get('nearest_laser_point')
        clearance = (q['current_separation_px'] - q['half_width_px']) if q else None
        laser = clearance is not None and clearance < clearance_px
        bullet = survival_dodge_audit._threat_proxy(pre)
        cls = 'both' if laser and bullet else 'laser_proximate' if laser else 'bullet_only' if bullet else 'neither'
        out['fatal_transitions'] += 1
        out[cls] += 1
        out['lasers_present_unmeasured'] += int(q is None and (pre.get('laser_count') or 0) > 0)
        out['events'].append({'seed': r['seed'], 'action_index': r['action_index'], 'class': cls,
                              'laser_clearance_px': clearance, 'laser_count': pre.get('laser_count'),
                              'bullet_proxy': bool(bullet)})
    n = out['fatal_transitions']
    out['laser_proximate_share'] = out['laser_proximate'] / n if n else 0.0
    return out


def verdict_h7(cls, complete):
    """cls: arm -> classify_fatal output. Returns (verdict, reason)."""
    if not complete:
        return 'INDETERMINATE', 'incomplete arm (budget, >60 min job or infrastructure failure)'
    t = cls['teacher']
    kids = [cls['e8_child_48600'], cls['e8_child_48700']]
    if t['fatal_transitions'] == 0:
        if all(k['laser_proximate'] == 0 for k in kids):
            return 'FALSIFIED', 'teacher 0 deaths; both children 0 laser-proximate deaths'
        if all(k['laser_proximate'] >= 1 and k['laser_proximate_share'] >= SHARE_MARGIN for k in kids):
            return 'SUPPORTED', 'teacher 0 deaths; both children >= 1 laser-proximate death and share >= 0.15'
        return 'INDETERMINATE', 'teacher 0 deaths; children mixed'
    ts = t['laser_proximate_share']
    if all(k['laser_proximate_share'] >= ts + SHARE_MARGIN - 1e-12 for k in kids):
        return 'SUPPORTED', f'both child shares >= teacher share {ts:.4f} + 0.15'
    if all(k['laser_proximate_share'] <= ts + 1e-12 for k in kids):
        return 'FALSIFIED', f'both child shares <= teacher share {ts:.4f}'
    return 'INDETERMINATE', f'child shares between teacher share {ts:.4f} and +0.15, or split'


def active_segments(rows):
    """Contiguous logical-frame ranges with >= 1 collision-active laser."""
    fake = [{'logical_frame': r['logical_frame'],
             'laser_count': sum(1 for l in r.get('lasers', []) if l['collision_active'])} for r in rows]
    return m5.laser_segments(fake)


# ------------------------------------------------------------------ native child: one eval episode
def cmd_eval_episode(a):
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    if a.seed in SEALED or not (42152 <= a.seed <= 42167):
        sys.exit('development seeds only')
    planner, ckpt = None, None
    if a.arm == 'teacher':
        from risk_aware_teacher import risk_aware_action as planner
    elif a.arm == 'heuristic':
        from native_rl.planner import heuristic_action as planner
    else:
        ckpt, want = checkpoint(a.arm)
        if sha256(ckpt) != want:
            sys.exit('checkpoint sha256 mismatch')
    out = pathlib.Path(a.out_prefix)
    lasers = []

    class SpyEnv(torch_ppo.TaiseiEnv):
        def _observe(self, snapshot):
            st, arr = snapshot
            active = [l for l in arr['lasers'] if l.collision_active] if st.laser_count else []
            lasers.append([int(st.logical_frame), int(st.laser_count), len(active),
                           sum(int(l.point_count) for l in active)])
            return super()._observe(snapshot)

        def __exit__(self, *exc):
            self.native.save_replay(str(out) + '.tsr')
            return super().__exit__(*exc)

    torch_ppo.TaiseiEnv = SpyEnv  # evaluate() looks the class up in its module globals
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=a.stage,
                    difficulty=a.difficulty, practice=False, max_frames=10000)
    trace = []
    if planner:
        reports = torch_ppo.evaluate(cfg, None, episodes=1, seed=a.seed, planner=planner,
                                     trace_callback=trace.append)
    else:
        reports = torch_ppo.evaluate(cfg, str(ckpt), episodes=1, seed=a.seed, sampled=False,
                                     trace_callback=trace.append, force_skill_none=True)
    write_gz(str(out) + '.trace.jsonl.gz', trace)
    write_gz(str(out) + '.report.jsonl.gz', reports)
    write_gz(str(out) + '.lasercount.jsonl.gz', lasers)  # [logical_frame, laser_count, active, active_points]


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def _run(cmd, err_path, timeout=3600):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        rc, err = p.returncode, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, err = 'timeout', str(e)
    if rc != 0:
        pathlib.Path(err_path).write_text(str(err)[-5000:])
    return rc, round(time.time() - t0, 1)


def cmd_survey(a):
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'survey.json').exists() or (out / 'S1.tsr').exists():
        sys.exit('survey already run in this directory')
    res = {'schema': 'm7_stage3_lasers_survey_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'library_sha256': sha256(a.library), 'episodes': {}, 'jobs': [], 'teacher_decisions': 0}

    def run(plan):
        for name, stage, diff, seed in plan:
            if res['teacher_decisions'] + MAX_EPISODE_DECISIONS > CAPS['teacher']:
                res['jobs'].append({'episode': name, 'skipped': 'budget'})
                continue
            rc, wall = _run([sys.executable, str(M5), 'episode', '--stage', str(stage), '--difficulty', str(diff),
                             '--seed', str(seed), '--out-prefix', str(out / name)] + _lib(a), out / f'{name}.stderr.txt')
            res['jobs'].append({'episode': name, 'rc': rc, 'wall_s': wall})
            if rc != 0:
                continue
            s = m5.summarize_episode(out / name)
            rows = read_jsonl(out / f'{name}.lasers.jsonl.gz')
            s.update(stage_id=stage, difficulty=diff, seed=seed, tsr_bytes=(out / f'{name}.tsr').stat().st_size,
                     active_laser_segments=[list(x) for x in active_segments(rows)])
            res['teacher_decisions'] += s['decisions']
            res['episodes'][name] = s
            print(json.dumps({name: {k: s[k] for k in ('decisions', 'alive_frames', 'frames_with_lasers',
                                                         'first_laser_frame', 'first_active_laser_frame')}}), flush=True)

    run(SURVEY)
    if not any(e['frames_with_lasers'] for e in res['episodes'].values()):
        run(FALLBACK)
        res['fallback_run'] = True
    laser_eps = [n for n in ('S1', 'S2') if res['episodes'].get(n, {}).get('frames_with_active_laser')]
    res['first_laser_episode'] = laser_eps[0] if laser_eps else None
    if laser_eps:  # keys read by m5_laser_coverage.py render/check
        res['render_frames_sim'] = m5.pick_frames(read_jsonl(out / f'{laser_eps[0]}.lasers.jsonl.gz'))
    (out / 'survey.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'first_laser_episode': res['first_laser_episode'], 'teacher_decisions': res['teacher_decisions'],
                      'render_frames_sim': res.get('render_frames_sim')}))


def cmd_eval(a):
    out = pathlib.Path(a.out_dir)
    survey = json.loads((out / 'survey.json').read_text())
    chk = out / 'render_check.json'
    if chk.exists() and json.loads(chk.read_text()).get('pass') is False:
        sys.exit('step 2 FAIL: step 3 is not run')
    edir = out / 'eval'
    edir.mkdir(exist_ok=True)
    jobs = json.loads((edir / 'jobs.json').read_text()) if (edir / 'jobs.json').exists() else []
    spent = {arm: 0 for arm in ARMS}
    spent['teacher'] = survey['teacher_decisions']
    for j in jobs:
        spent[j['arm']] += j.get('decisions') or 0
    done = {(j['arm'], j['seed']) for j in jobs}
    for arm in ARMS:  # sequential: one native job at a time
        (edir / arm).mkdir(exist_ok=True)
        for seed in EVAL_SEEDS:
            if (arm, seed) in done:
                continue
            if arm == 'teacher' and seed in (42152, 42153):
                continue  # = survey episodes S1/S2
            if spent[arm] + MAX_EPISODE_DECISIONS > CAPS[arm]:
                jobs.append({'arm': arm, 'seed': seed, 'skipped': 'budget'})
                continue
            prefix = edir / arm / str(seed)
            rc, wall = _run([sys.executable, __file__, 'eval-episode', '--arm', arm, '--stage', str(STAGE),
                             '--difficulty', str(EASY), '--seed', str(seed), '--out-prefix', str(prefix)] + _lib(a),
                            f'{prefix}.stderr.txt')
            dec = read_jsonl(f'{prefix}.report.jsonl.gz')[0]['frames'] if rc == 0 else 0
            spent[arm] += dec
            jobs.append({'arm': arm, 'seed': seed, 'rc': rc, 'wall_s': wall, 'decisions': dec})
            print(json.dumps(jobs[-1]), flush=True)
            (edir / 'jobs.json').write_text(json.dumps(jobs, indent=1) + '\n')
    (edir / 'jobs.json').write_text(json.dumps(jobs, indent=1) + '\n')
    print(json.dumps(finalize(out), indent=2, sort_keys=True)[:4000])


def arm_rows(out, arm):
    """(reports, trace rows, lasercount rows) for the arm, seeds in order; teacher 42152/3 from the survey."""
    reps, rows, lc = [], [], []
    for seed in EVAL_SEEDS:
        if arm == 'teacher' and seed in (42152, 42153):
            name = 'S1' if seed == 42152 else 'S2'
            p = out / name
            if not (out / f'{name}.report.jsonl.gz').exists():
                return None
            reps += read_jsonl(f'{p}.report.jsonl.gz')
            rows += read_jsonl(f'{p}.trace.jsonl.gz')
            lc += [[r['logical_frame'], r['laser_count'],
                    sum(1 for l in r.get('lasers', []) if l['collision_active']), None]
                   for r in read_jsonl(f'{p}.lasers.jsonl.gz')]
            continue
        p = out / 'eval' / arm / str(seed)
        if not pathlib.Path(f'{p}.report.jsonl.gz').exists():
            return None
        reps += read_jsonl(f'{p}.report.jsonl.gz')
        rows += read_jsonl(f'{p}.trace.jsonl.gz')
        lc += read_jsonl(f'{p}.lasercount.jsonl.gz')
    return reps, rows, lc


def finalize(out):
    out = pathlib.Path(out)
    survey = json.loads((out / 'survey.json').read_text())
    res = {'schema': 'm7_stage3_lasers_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'stage_id': STAGE, 'difficulty': EASY, 'eval_seeds': EVAL_SEEDS, 'arms': {}}
    jobs = json.loads((out / 'eval' / 'jobs.json').read_text())
    cls, complete = {}, True
    for arm in ARMS:
        got = arm_rows(out, arm)
        if got is None:
            complete = False
            res['arms'][arm] = {'complete': False}
            continue
        reps, rows, lc = got
        c = classify_fatal(rows)
        cls[arm] = c
        alive = [r['alive_frames'] for r in reps]
        dec = sum(r['frames'] for r in reps)
        res['arms'][arm] = {
            'complete': True, 'seeds': [r['seed'] for r in reps], 'per_seed_alive_frames': alive,
            'per_seed_deaths': [r['deaths'] for r in reps], 'per_seed_frames': [r['frames'] for r in reps],
            'mean_alive_frames': sum(alive) / len(alive), 'deaths_total': sum(r['deaths'] for r in reps),
            'clears': sum(int(r['cleared']) for r in reps),
            'timeouts_10k_not_clears': sum(int(r['truncated'] and not r['cleared']) for r in reps),
            'bombs_used': sum(r['bombs_used'] for r in reps), 'eval_decisions': dec,
            'frames_with_active_laser': sum(1 for x in lc if x[2] > 0),
            'fatal': c, 'audit_v2': survival_dodge_audit.analyze(rows)}
    if any(j.get('skipped') or j.get('rc') not in (0, None) for j in jobs):
        complete = False
    res['spent_decisions'] = {arm: (survey['teacher_decisions'] if arm == 'teacher' else 0)
                              + sum(j.get('decisions') or 0 for j in jobs if j['arm'] == arm) for arm in ARMS}
    res['complete'] = complete
    res['h7_verdict'], res['h7_reason'] = verdict_h7(cls, complete) if len(cls) == len(ARMS) else (
        'INDETERMINATE', 'incomplete arm')
    res['jobs'] = jobs
    (out / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    return {k: v for k, v in res.items() if k not in ('jobs',)} | {
        'arms': {k: {kk: vv for kk, vv in v.items() if kk not in ('audit_v2',)} for k, v in res['arms'].items()}}


def cmd_rideon(a):
    """Ride-along (not H7): E8 child-48600, Stage 1 Easy, seed 42152, replay saved; must match E8's committed value."""
    out = pathlib.Path(a.out_dir) / 'rideon'
    out.mkdir(parents=True, exist_ok=False)  # once per directory
    prefix = out / str(RIDE['seed'])
    rc, wall = _run([sys.executable, __file__, 'eval-episode', '--arm', 'e8_child_48600', '--stage', str(RIDE['stage']),
                     '--difficulty', str(RIDE['difficulty']), '--seed', str(RIDE['seed']),
                     '--out-prefix', str(prefix)] + _lib(a), f'{prefix}.stderr.txt')
    rec = {'rc': rc, 'wall_s': wall, **RIDE}
    if rc == 0:
        rep = read_jsonl(f'{prefix}.report.jsonl.gz')[0]
        committed = read_jsonl(ROOT / E8_DIR / 'e8_child_of_48600' / f"{RIDE['seed']}.trace.jsonl.gz")
        mine = read_jsonl(f'{prefix}.trace.jsonl.gz')
        rec.update(decisions=rep['frames'], alive=rep['alive_frames'], deaths=rep['deaths'],
                   trace_identical_to_t73=committed == mine, tsr_bytes=(out / f"{RIDE['seed']}.tsr").stat().st_size,
                   reproduced=rep['alive_frames'] == RIDE['expected_alive'] and committed == mine)
    (out / 'rideon.json').write_text(json.dumps(rec, indent=2, sort_keys=True) + '\n')
    print(json.dumps(rec))


def cmd_recompute(a):
    out = pathlib.Path(a.out_dir)
    committed = json.loads((out / 'result.json').read_text())
    finalize(out)
    again = json.loads((out / 'result.json').read_text())
    ok = committed == again
    print(json.dumps({'result_reproduced': ok}))
    return 0 if ok else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    for name in ('survey', 'eval', 'rideon', 'eval-episode'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
        if name == 'eval-episode':
            s.add_argument('--arm', choices=ARMS, required=True)
            s.add_argument('--stage', type=int, required=True)
            s.add_argument('--difficulty', type=int, required=True)
            s.add_argument('--seed', type=int, required=True)
            s.add_argument('--out-prefix', required=True)
        else:
            s.add_argument('--out-dir', required=True)
    for name in ('finalize', 'recompute'):
        s = sub.add_parser(name)
        s.add_argument('out_dir')
    a = p.parse_args(argv)
    if a.mode == 'finalize':
        print(json.dumps(finalize(a.out_dir), indent=2, sort_keys=True))
        return 0
    return {'survey': cmd_survey, 'eval': cmd_eval, 'rideon': cmd_rideon, 'eval-episode': cmd_eval_episode,
            'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
