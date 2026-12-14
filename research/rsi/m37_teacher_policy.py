#!/usr/bin/env python3
"""M37 (brief 2026-11-30-d): does the v3-m3 teacher POLICY really beat E2? Held-out replication + Stage 3.

Preregistration: the ledger experiment_plan event citing M37 (PREREGISTRATION below).
Measurement only, no training. Rebuilt simulator (public Taisei 5668c41b + patch), Reimu A, Easy,
1-frame actions, deterministic teacher policies, wall mask OFF (as the committed E2 teacher), skills NONE
(planner actions are movement only), one process per episode, up to `nproc` in parallel.

Teacher policies (first maximum of the 18 scores):
  e2  = risk_aware_teacher.risk_aware_action (the committed E2 teacher, unchanged);
  m3  = v3-m3 = first argmax of risk_aware_scores_geom(obs, raw_bullets, margin=3) (M36, T-20261128-134);
        the raw FFI bullet snapshot (angle, collision_size) comes from m36_teacher_geom.raw_enemy_bullets
        (M36's plumbing, reused unchanged; fails closed if it does not align with obs['bullets']);
  m0  = the same with margin 0 (report only, Stage 1 only; dropped first under the budget).
Every episode goes through native_rl.torch_ppo.evaluate (planner path, trace_scores=True so the gate v2
metrics have the E2 shadow scores; trace_scores does not change actions) inside a read-only SpyEnv that
logs laser counts, keeps the env handle for the raw snapshot and saves the .tsr.

Part a (Stage 1 Easy, stage_id 1): e2, m3, m0 on dev seeds 42152-42167, max_frames = 20,000 (passed
  explicitly in EnvConfig; env.py truncates at elapsed >= max_frames). PRIMARY seeds 42160-42167 (held
  out from M36's dev reference 42152-42159); 42152-42159 reported separately.
Part b (Stage 3 Easy, stage_id 3): e2, m3 on 42152-42159, M7 step-3 protocol (max_frames 10,000;
  fatal transitions classified by m7_stage3_lasers.classify_fatal unchanged: laser-near = nearest
  collision-active laser point clearance < 24 px, bullet-near = survival_dodge_audit._threat_proxy).
Pipeline checks (before preregistration): this driver's e2 child on Stage 1 seed 42152 at the 10k cap must
  reproduce the committed T-66 / M10 value 3,184 alive frames (and the committed M10 teacher_42152 trace's
  movement actions); on Stage 3 seed 42152 it must reproduce M7's committed 3,929 (and M7 S1's actions).

H37a (Stage 1, PRIMARY seeds 42160-42167, 20k cap):
  SUPPORTED  mean_alive(m3) >= 1.2 * mean_alive(e2) AND total_deaths(m3) < total_deaths(e2)
             AND deaths(m3) <= deaths(e2) on >= 6/8 seeds AND Bombs(m3) = 0
  FALSIFIED  mean_alive(m3) <= mean_alive(e2)
  otherwise INDETERMINATE; an incomplete e2 or m3 primary episode (budget skip, rc != 0, timeout) ->
  INDETERMINATE (infrastructure failures are not evidence).
H37b (Stage 3 Easy, 42152-42159):
  SUPPORTED  mean_alive(m3) >= 1.2 * mean_alive(e2) AND laser_share(m3) <= laser_share(e2) + 0.05
  FALSIFIED  mean_alive(m3) <= 1.0 * mean_alive(e2)
  otherwise INDETERMINATE; incomplete -> INDETERMINATE.
  laser_share = laser_proximate / fatal transitions (0 if no fatal transition), as M7.
Report for every arm: mean alive, deaths per seed, Bombs, clears / truncations, first-hit / first-death
  decision index per seed (F2 seed correlation), gate v2 freeze metrics (idle_audit.analyze_v2,
  movement_mask=False) and stay share.
Budget: hard stop 1,000,000 simulator decisions in total, pipeline checks included. An episode starts
  only if spent + reserved + its max_frames <= 1,000,000 (reservation released to the actual count on
  finish). Order (fixed): Stage 1 primary e2/m3 -> Stage 3 e2/m3 -> Stage 1 42152-42159 e2/m3 -> m0
  (so m0 is dropped first).

Modes: pipecheck / run (parent), episode (child), finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m7_stage3_lasers as m7  # noqa: E402  (pure helpers; no native code at module level)
import idle_audit  # noqa: E402
import survival_dodge_audit  # noqa: E402

TASK_ID = 'M37'
PREREGISTRATION = 'T-20261128-137'
SEALED = set(range(43000, 43100))
DEV_ALL = tuple(range(42152, 42168))
PRIMARY_SEEDS = tuple(range(42160, 42168))
M36_SEEDS = tuple(range(42152, 42160))
STAGE3_SEEDS = tuple(range(42152, 42160))
CAP_S1, CAP_S3 = 20_000, 10_000
MARGINS = {'m0': 0.0, 'm3': 3.0}
HARD_STOP = 1_000_000
SUPPORT_RATIO = 1.2
SEED_WINS_NEEDED = 6
LASER_SLACK = 0.05
PIPE = {
    's1': dict(stage=1, seed=42152, max_frames=10_000, expected_alive=3184, expected_frames=3384,
               trace='research/rsi/evidence/m10_ppo_v2_tooling_20261129/freeze/teacher_42152.trace.jsonl.gz'),
    's3': dict(stage=3, seed=42152, max_frames=10_000, expected_alive=3929, expected_frames=4129,
               trace='research/rsi/evidence/m7_stage3_lasers_20261129/S1.trace.jsonl.gz'),
}


# ------------------------------------------------------------------ job plan (pure, tested)
def plan_jobs():
    """(part, variant, seed, max_frames) in the fixed priority order."""
    jobs = []
    for s in PRIMARY_SEEDS:
        jobs += [('s1', 'e2', s, CAP_S1), ('s1', 'm3', s, CAP_S1)]
    for s in STAGE3_SEEDS:
        jobs += [('s3', 'e2', s, CAP_S3), ('s3', 'm3', s, CAP_S3)]
    for s in M36_SEEDS:
        jobs += [('s1', 'e2', s, CAP_S1), ('s1', 'm3', s, CAP_S1)]
    jobs += [('s1', 'm0', s, CAP_S1) for s in PRIMARY_SEEDS + M36_SEEDS]
    return jobs


def check_seed(part, variant, seed):
    if seed in SEALED:
        raise SystemExit('sealed seed')
    allowed = DEV_ALL if part == 's1' else STAGE3_SEEDS
    if seed not in allowed or (part == 's3' and variant == 'm0'):
        raise SystemExit(f'seed {seed} / variant {variant} not allowed in part {part}')


# ------------------------------------------------------------------ pure analysis (tested)
def first_events(rows):
    """First hit (alive -> not alive, pre vulnerable or not) and first death-counter increment, as
    action indices (None if absent)."""
    hit = death = None
    for r in rows:
        pre, post = r['pre'], r['post']
        if hit is None and pre['alive'] and not post['alive']:
            hit = r['action_index']
        if death is None and post['deaths'] > pre['deaths']:
            death = r['action_index']
        if hit is not None and death is not None:
            break
    return hit, death


def mean(xs):
    return math.fsum(xs) / len(xs) if xs else None


def verdict_h37a(e2, m3, complete):
    """e2 / m3: per-seed lists (PRIMARY_SEEDS order) of dicts with alive_frames, deaths, bombs_used."""
    if not complete:
        return 'INDETERMINATE', 'incomplete primary episode (budget, rc != 0 or timeout)'
    me, mm = mean([r['alive_frames'] for r in e2]), mean([r['alive_frames'] for r in m3])
    de, dm = sum(r['deaths'] for r in e2), sum(r['deaths'] for r in m3)
    wins = sum(1 for a, b in zip(e2, m3) if b['deaths'] <= a['deaths'])
    bombs = sum(r['bombs_used'] for r in m3)
    if mm >= SUPPORT_RATIO * me - 1e-9 and dm < de and wins >= SEED_WINS_NEEDED and bombs == 0:
        return 'SUPPORTED', (f'mean alive m3 {mm:.2f} >= 1.2 x e2 {me:.2f}; deaths {dm} < {de}; '
                             f'deaths <= e2 on {wins}/8 seeds; Bombs 0')
    if mm <= me + 1e-9:
        return 'FALSIFIED', f'mean alive m3 {mm:.2f} <= e2 {me:.2f}'
    return 'INDETERMINATE', (f'mean alive m3 {mm:.2f} vs e2 {me:.2f} (ratio {mm / me:.3f}); deaths {dm} vs {de}; '
                             f'seed wins {wins}/8; Bombs {bombs}')


def verdict_h37b(mean_e2, mean_m3, share_e2, share_m3, complete):
    if not complete:
        return 'INDETERMINATE', 'incomplete Stage 3 episode (budget, rc != 0 or timeout)'
    if mean_m3 >= SUPPORT_RATIO * mean_e2 - 1e-9 and share_m3 <= share_e2 + LASER_SLACK + 1e-12:
        return 'SUPPORTED', (f'Stage 3 mean alive m3 {mean_m3:.2f} >= 1.2 x e2 {mean_e2:.2f}; laser share '
                             f'{share_m3:.4f} <= {share_e2:.4f} + 0.05')
    if mean_m3 <= mean_e2 + 1e-9:
        return 'FALSIFIED', f'Stage 3 mean alive m3 {mean_m3:.2f} <= e2 {mean_e2:.2f}'
    return 'INDETERMINATE', (f'Stage 3 mean alive m3 {mean_m3:.2f} vs e2 {mean_e2:.2f} (ratio '
                             f'{mean_m3 / mean_e2:.3f}); laser share {share_m3:.4f} vs {share_e2:.4f}')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ native child: one episode
def cmd_episode(a):
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    check_seed(a.part, a.variant, a.seed)
    stage = 1 if a.part == 's1' else 3
    out = pathlib.Path(a.out_prefix)
    lasers, holder = [], {}

    class SpyEnv(torch_ppo.TaiseiEnv):  # read-only: laser log, env handle, replay save (as m7 / m35)
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            holder['env'] = self

        def _observe(self, snapshot):
            st, arr = snapshot
            active = [l for l in arr['lasers'] if l.collision_active] if st.laser_count else []
            lasers.append([int(st.logical_frame), int(st.laser_count), len(active),
                           sum(int(l.point_count) for l in active)])
            return super()._observe(snapshot)

        def __exit__(self, *exc):
            self.native.save_replay(str(out) + '.tsr')
            return super().__exit__(*exc)

    if a.variant == 'e2':
        from risk_aware_teacher import risk_aware_action as planner
    else:
        import m36_teacher_geom as m36
        from risk_aware_teacher import risk_aware_scores_geom
        margin = MARGINS[a.variant]

        def planner(obs):
            sc = risk_aware_scores_geom(obs, m36.raw_enemy_bullets(holder['env'], obs), margin)
            return m36.label_of([float(x) for x in sc])

    torch_ppo.TaiseiEnv = SpyEnv  # evaluate() looks the class up in its module globals
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=stage, difficulty=1,
                    practice=False, max_frames=int(a.max_frames))
    trace = []
    reports = torch_ppo.evaluate(cfg, None, episodes=1, seed=a.seed, planner=planner,
                                 trace_callback=trace.append, trace_scores=True)
    m7.write_gz(str(out) + '.trace.jsonl.gz', trace)
    m7.write_gz(str(out) + '.report.jsonl.gz', reports)
    m7.write_gz(str(out) + '.lasercount.jsonl.gz', lasers)
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def _episode_cmd(a, part, variant, seed, max_frames, prefix):
    return [sys.executable, __file__, 'episode', '--part', part, '--variant', variant, '--seed', str(seed),
            '--max-frames', str(max_frames), '--out-prefix', str(prefix)] + _lib(a)


def cmd_pipecheck(a):
    out = pathlib.Path(a.out_dir) / 'pipecheck'
    out.mkdir(parents=True, exist_ok=False)
    recs = {}
    for name, p in PIPE.items():
        prefix = out / f'{name}_e2_{p["seed"]}'
        rc, wall = m7._run(_episode_cmd(a, name, 'e2', p['seed'], p['max_frames'], prefix), f'{prefix}.stderr.txt')
        rec = {'rc': rc, 'wall_s': wall, **{k: v for k, v in p.items()}}
        if rc == 0:
            rep = m7.read_jsonl(f'{prefix}.report.jsonl.gz')[0]
            mine = m7.read_jsonl(f'{prefix}.trace.jsonl.gz')
            ref = m7.read_jsonl(ROOT / p['trace'])
            acts_mine = [r['movement_action'] for r in mine]
            acts_ref = [r['movement_action'] for r in ref]
            pos_mine = [(r['post']['player_x'], r['post']['player_y'], r['post']['alive'], r['post']['deaths'])
                        for r in mine]
            pos_ref = [(r['post']['player_x'], r['post']['player_y'], r['post']['alive'], r['post']['deaths'])
                       for r in ref]
            rec.update(decisions=rep['frames'], alive=rep['alive_frames'], deaths=rep['deaths'],
                       actions_identical=acts_mine == acts_ref, post_states_identical=pos_mine == pos_ref,
                       n_rows=len(mine), n_rows_ref=len(ref))
            rec['reproduced'] = (rep['alive_frames'] == p['expected_alive'] and rep['frames'] == p['expected_frames']
                                 and rec['actions_identical'] and rec['post_states_identical'])
        recs[name] = rec
        print(json.dumps({name: rec}), flush=True)
    res = {'library_sha256': sha256(a.library), 'checks': recs,
           'reproduced': all(r.get('reproduced') for r in recs.values()),
           'decisions': sum(r.get('decisions', 0) for r in recs.values())}
    (out / 'pipecheck.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    return 0 if res['reproduced'] else 1


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    pc = json.loads((out / 'pipecheck' / 'pipecheck.json').read_text())
    if not pc.get('reproduced'):
        sys.exit('pipeline checks did not reproduce: not running')
    edir = out / 'eval'
    edir.mkdir(exist_ok=False)
    for part, variant, _, _ in plan_jobs():
        (edir / f'{part}_{variant}').mkdir(exist_ok=True)
    lock = threading.Lock()
    state = {'spent': pc['decisions'], 'reserved': 0, 'jobs': []}

    def dump():
        (edir / 'jobs.json').write_text(json.dumps(state['jobs'], indent=1) + '\n')

    def one(job):
        part, variant, seed, cap = job
        with lock:
            if state['spent'] + state['reserved'] + cap > HARD_STOP:
                rec = {'part': part, 'variant': variant, 'seed': seed, 'max_frames': cap, 'skipped': 'budget'}
                state['jobs'].append(rec)
                dump()
                return rec
            state['reserved'] += cap
        prefix = edir / f'{part}_{variant}' / str(seed)
        rc, wall = m7._run(_episode_cmd(a, part, variant, seed, cap, prefix), f'{prefix}.stderr.txt', timeout=7200)
        dec = m7.read_jsonl(f'{prefix}.report.jsonl.gz')[0]['frames'] if rc == 0 else cap
        rec = {'part': part, 'variant': variant, 'seed': seed, 'max_frames': cap, 'rc': rc, 'wall_s': wall,
               'decisions': dec}
        with lock:
            state['reserved'] -= cap
            state['spent'] += dec
            state['jobs'].append(rec)
            dump()
        print(json.dumps(rec), flush=True)
        return rec

    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(one, plan_jobs()))
    dump()
    print(json.dumps(finalize(out), indent=2, sort_keys=True)[:6000])


def _arm(out, part, variant, seeds):
    """(per-seed summaries, trace rows) or (None, None) if any seed is missing."""
    per, rows = [], []
    for seed in seeds:
        p = out / 'eval' / f'{part}_{variant}' / str(seed)
        if not pathlib.Path(f'{p}.report.jsonl.gz').exists():
            return None, None
        rep = m7.read_jsonl(f'{p}.report.jsonl.gz')[0]
        tr = m7.read_jsonl(f'{p}.trace.jsonl.gz')
        lc = m7.read_jsonl(f'{p}.lasercount.jsonl.gz')
        hit, death = first_events(tr)
        per.append({'seed': seed, 'alive_frames': rep['alive_frames'], 'frames': rep['frames'],
                    'deaths': rep['deaths'], 'bombs_used': rep['bombs_used'], 'cleared': bool(rep['cleared']),
                    'truncated': bool(rep['truncated']), 'first_hit_decision': hit, 'first_death_decision': death,
                    'frames_with_active_laser': sum(1 for x in lc if x[2] > 0)})
        rows += tr
    return per, rows


def _summ(per, rows, laser):
    alive = [r['alive_frames'] for r in per]
    fz = idle_audit.analyze_v2(rows, movement_mask=False)
    audit = survival_dodge_audit.analyze(rows)
    s = {'seeds': [r['seed'] for r in per], 'per_seed': per, 'mean_alive_frames': mean(alive),
         'per_seed_alive_frames': alive, 'per_seed_deaths': [r['deaths'] for r in per],
         'deaths_total': sum(r['deaths'] for r in per), 'bombs_used': sum(r['bombs_used'] for r in per),
         'clears': sum(int(r['cleared']) for r in per),
         'truncations_not_clears': sum(int(r['truncated'] and not r['cleared']) for r in per),
         'decisions': sum(r['frames'] for r in per),
         'first_hit_decisions': [r['first_hit_decision'] for r in per],
         'first_death_decisions': [r['first_death_decision'] for r in per],
         'distinct_first_hit_decisions': len({r['first_hit_decision'] for r in per}),
         'stay_rate': fz['stay_rate'], 'gate_v2': {k: fz[k] for k in (
             'stay_rate', 'teacher_shadow_stay_rate', 'unjustified_stay_rate', 'teacher_shadow_unjustified_stay_rate',
             'jitter_rate', 'teacher_shadow_jitter_rate', 'outward_command_rate',
             'max_identical_action_streak_under_threat', 'vulnerable_decisions')},
         'gate_v2_pass': fz['freeze_v2']['gate'] == 'PASS', 'gate_v2_reasons': fz['freeze_v2']['reasons'],
         'fatal_outward_wall': audit['metrics'].get('fatal_outward_command_decisions')}
    s['gate_v2_full'] = fz
    if laser:
        c = m7.classify_fatal(rows)
        s['fatal'] = {k: v for k, v in c.items() if k != 'events'}
        s['fatal_events'] = c['events']
        s['laser_proximate_share'] = c['laser_proximate_share']
        s['seeds_reaching_active_laser'] = sum(1 for r in per if r['frames_with_active_laser'] > 0)
    return s


def finalize(out):
    out = pathlib.Path(out)
    pc = json.loads((out / 'pipecheck' / 'pipecheck.json').read_text())
    jobs = json.loads((out / 'eval' / 'jobs.json').read_text())
    ok = {(j['part'], j['variant'], j['seed']) for j in jobs if not j.get('skipped') and j.get('rc') == 0}
    res = {'schema': 'm37_teacher_policy_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'library_sha256': pc['library_sha256'], 'pipecheck': pc, 'caps': {'s1': CAP_S1, 's3': CAP_S3},
           'primary_seeds': list(PRIMARY_SEEDS), 'm36_seeds': list(M36_SEEDS), 'stage3_seeds': list(STAGE3_SEEDS),
           'movement_mask': False, 'skills': 'NONE', 'deterministic': True, 'arms': {}}
    blocks = [('s1_primary', 's1', v, PRIMARY_SEEDS) for v in ('e2', 'm3', 'm0')] + \
             [('s1_m36seeds', 's1', v, M36_SEEDS) for v in ('e2', 'm3', 'm0')] + \
             [('s3', 's3', v, STAGE3_SEEDS) for v in ('e2', 'm3')]
    for name, part, v, seeds in blocks:
        complete = all((part, v, s) in ok for s in seeds)
        per, rows = _arm(out, part, v, seeds) if complete else (None, None)
        res['arms'][f'{name}_{v}'] = ({'complete': True, **_summ(per, rows, laser=(part == 's3'))} if per is not None
                                      else {'complete': False})
    A = res['arms']
    if A['s1_primary_e2']['complete'] and A['s1_primary_m3']['complete']:
        res['h37a_verdict'], res['h37a_reason'] = verdict_h37a(A['s1_primary_e2']['per_seed'],
                                                                A['s1_primary_m3']['per_seed'], True)
        res['h37a_ratio'] = A['s1_primary_m3']['mean_alive_frames'] / A['s1_primary_e2']['mean_alive_frames']
        res['h37a_seed_wins'] = sum(1 for x, y in zip(A['s1_primary_e2']['per_seed'], A['s1_primary_m3']['per_seed'])
                                    if y['deaths'] <= x['deaths'])
    else:
        res['h37a_verdict'], res['h37a_reason'] = verdict_h37a(None, None, False)
    if A['s3_e2']['complete'] and A['s3_m3']['complete']:
        res['h37b_verdict'], res['h37b_reason'] = verdict_h37b(
            A['s3_e2']['mean_alive_frames'], A['s3_m3']['mean_alive_frames'],
            A['s3_e2']['laser_proximate_share'], A['s3_m3']['laser_proximate_share'], True)
        res['h37b_ratio'] = A['s3_m3']['mean_alive_frames'] / A['s3_e2']['mean_alive_frames']
    else:
        res['h37b_verdict'], res['h37b_reason'] = verdict_h37b(None, None, None, None, False)
    # all-16-seed Stage 1 view (report only)
    s16 = {}
    for v in ('e2', 'm3', 'm0'):
        a, b = A[f's1_primary_{v}'], A[f's1_m36seeds_{v}']
        if a['complete'] and b['complete']:
            s16[v] = {'mean_alive_frames': mean(b['per_seed_alive_frames'] + a['per_seed_alive_frames']),
                      'deaths_total': a['deaths_total'] + b['deaths_total']}
    res['s1_all16_report_only'] = s16
    res['skipped_jobs'] = [j for j in jobs if j.get('skipped')]
    res['failed_jobs'] = [j for j in jobs if not j.get('skipped') and j.get('rc') != 0]
    eval_dec = sum(j.get('decisions') or 0 for j in jobs if not j.get('skipped'))
    res['decisions'] = {'pipecheck': pc['decisions'], 'eval': eval_dec, 'total': pc['decisions'] + eval_dec,
                        'hard_stop': HARD_STOP}
    res['jobs'] = sorted(jobs, key=lambda j: (j['part'], j['variant'], j['seed']))
    (out / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    return {k: v for k, v in res.items() if k not in ('jobs', 'arms', 'pipecheck')} | {
        'arms': {k: {kk: vv for kk, vv in v.items() if kk in (
            'mean_alive_frames', 'per_seed_alive_frames', 'per_seed_deaths', 'deaths_total', 'bombs_used', 'clears',
            'truncations_not_clears', 'first_hit_decisions', 'stay_rate', 'laser_proximate_share', 'fatal',
            'gate_v2', 'gate_v2_pass', 'complete')} for k, v in res['arms'].items()}}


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
    for name in ('pipecheck', 'run', 'episode'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
        if name == 'episode':
            s.add_argument('--part', choices=('s1', 's3'), required=True)
            s.add_argument('--variant', choices=('e2', 'm3', 'm0'), required=True)
            s.add_argument('--seed', type=int, required=True)
            s.add_argument('--max-frames', type=int, required=True)
            s.add_argument('--out-prefix', required=True)
        else:
            s.add_argument('--out-dir', required=True)
        if name == 'run':
            s.add_argument('--workers', type=int, default=os.cpu_count() or 2)
    for name in ('finalize', 'recompute'):
        s = sub.add_parser(name)
        s.add_argument('out_dir')
    a = p.parse_args(argv)
    if a.mode == 'finalize':
        print(json.dumps(finalize(a.out_dir), indent=2, sort_keys=True)[:6000])
        return 0
    return {'pipecheck': cmd_pipecheck, 'run': cmd_run, 'episode': cmd_episode, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
