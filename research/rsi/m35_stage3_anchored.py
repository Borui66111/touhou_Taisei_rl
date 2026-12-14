#!/usr/bin/env python3
"""M35: anchored E17 AUX-ORACLE students on Stage 3 Easy (lasers), zero-shot (brief 2026-11-30-c, M35).

Preregistration: the ledger experiment_plan event citing M35 (PREREGISTRATION below).
Measurement only, no training. Rebuilt simulator (public Taisei 5668c41b + patch), Reimu A,
1-frame actions, 10k-frame cap, one process per episode.

Candidates (fixed a priori): the three committed E17 AUX-ORACLE students
    research/rsi/evidence/e17_ppo_aux_oracle_20261130/aux_oracle_{48500,48600,48700}/model.pt
    (sha256 checked before every episode).
Protocol = M7 step 3 (m7_stage3_lasers.py, T-20261128-78), with the students' own evaluation
    settings: Stage 3 Easy (stage 3, difficulty 1), dev seeds 42152-42159, deterministic argmax,
    wall mask ON (movement_mask=True, as E17 trains and evaluates), skills NONE
    (force_skill_none=True), EnvConfig as M7 (practice=False, max_frames=10000). Fatal transitions
    are classified by m7.classify_fatal UNCHANGED (laser-near: nearest collision-active laser point
    clearance < 24 px; bullet-near: survival_dodge_audit._threat_proxy; classes laser_proximate /
    both / bullet_only / neither).
Pipeline check (before preregistration): `m7_stage3_lasers.py eval-episode --arm e8_child_48600`
    (M7 code unchanged) on Stage 3 Easy seed 42152 must reproduce M7's committed alive frames (1786)
    and its committed trace.
H35 (8-seed means; reference R = mean of M7's two E8 children = (1897.875 + 1735.875) / 2 = 1816.875):
    SUPPORTED     arm mean >= 1.2 * R (= 2180.25) AND >= 2 of 3 candidates have mean > 1897.875
                  AND Bombs = 0
    FALSIFIED     arm mean <= R
    otherwise INDETERMINATE. Any incomplete candidate (skipped episode, rc != 0, timeout,
    checkpoint mismatch) -> INDETERMINATE (infrastructure failures are not evidence).
Laser-blindness (H7 rule, report only): candidate laser-proximate share >= teacher's (M7 committed,
    0.0 of 24 fatal transitions) + 0.15.
Budget: <= 150,000 simulator decisions in total (pipeline check included). An episode starts only if
    total spent + 10,000 <= 150,000 (env caps an episode at 10k decisions). Episodes run seed-major
    (42152 for all three candidates, then 42153, ...), two processes in parallel.

Modes: pipecheck / eval (parent), eval-episode (child), finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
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
import survival_dodge_audit  # noqa: E402

PREREGISTRATION = 'T-20261128-135'
TASK_ID = 'M35'
STAGE, EASY = 3, 1
EVAL_SEEDS = list(range(42152, 42160))
SEALED = set(range(43000, 43100))
MAX_EPISODE_DECISIONS = 10_000
TOTAL_CAP = 150_000
E17_DIR = 'research/rsi/evidence/e17_ppo_aux_oracle_20261130'
CANDIDATES = {
    'aux_oracle_48500': '8d214e3ff83584919e1b8c8e5a2bfc0860b19384af31ef6cdb42e4fcc6e77865',
    'aux_oracle_48600': '61dddd21cdd18fb63f94aba04e5561e4bc3ac954aaa31026deb8fe903dd44558',
    'aux_oracle_48700': '9e74437ac1a1eeac65ea91615149f81d1a0a88c7da86908697de01013d9d9272',
}
M7_DIR = 'research/rsi/evidence/m7_stage3_lasers_20261129'
M7_CHILD_MEANS = {'e8_child_48600': 1897.875, 'e8_child_48700': 1735.875}
REF = (M7_CHILD_MEANS['e8_child_48600'] + M7_CHILD_MEANS['e8_child_48700']) / 2  # 1816.875
SUPPORT_FACTOR = 1.2
BEAT = M7_CHILD_MEANS['e8_child_48600']  # 1897.875
TEACHER_SHARE = 0.0  # M7 committed teacher laser-proximate share (0 of 24 fatal transitions)
TEACHER_FATAL = 24
PIPE = dict(arm='e8_child_48600', seed=42152, expected_alive=1786, expected_frames=1986)


# ------------------------------------------------------------------ pure analysis (tested)
def verdict_h35(means, bombs, complete):
    """means: candidate -> 8-seed mean alive frames. Returns (verdict, reason)."""
    if not complete or len(means) != len(CANDIDATES):
        return 'INDETERMINATE', 'incomplete candidate (budget, rc != 0, timeout or checkpoint mismatch)'
    arm = sum(means.values()) / len(means)
    beat = sum(1 for v in means.values() if v > BEAT)
    if arm >= SUPPORT_FACTOR * REF - 1e-9 and beat >= 2 and bombs == 0:
        return 'SUPPORTED', f'arm mean {arm:.2f} >= {SUPPORT_FACTOR * REF:.2f}, {beat}/3 > {BEAT}, Bombs 0'
    if arm <= REF + 1e-9:
        return 'FALSIFIED', f'arm mean {arm:.2f} <= {REF}'
    return 'INDETERMINATE', (f'arm mean {arm:.2f} in ({REF}, {SUPPORT_FACTOR * REF:.2f}) or other SUPPORTED '
                             f'condition missing ({beat}/3 > {BEAT}, Bombs {bombs})')


def laser_blind(share):
    return share >= TEACHER_SHARE + m7.SHARE_MARGIN - 1e-12


def plan_jobs():
    """Seed-major order: every candidate on 42152, then 42153, ..."""
    return [(c, s) for s in EVAL_SEEDS for c in CANDIDATES]


def mask_intervention(rows):
    """Share of decisions whose unmasked argmax was a wall-masked action (report only)."""
    vals = [bool(r['mask_intervened']) for r in rows if r.get('mask_intervened') is not None]
    return (sum(vals) / len(vals)) if vals else None


# ------------------------------------------------------------------ native child: one eval episode
def cmd_eval_episode(a):
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig
    import torch
    torch.set_num_threads(1)
    if a.seed in SEALED or a.seed not in EVAL_SEEDS:
        sys.exit('development seeds 42152-42159 only')
    ckpt = ROOT / E17_DIR / a.candidate / 'model.pt'
    if m7.sha256(ckpt) != CANDIDATES[a.candidate]:
        sys.exit('checkpoint sha256 mismatch')
    out = pathlib.Path(a.out_prefix)
    lasers = []

    class SpyEnv(torch_ppo.TaiseiEnv):  # as m7: read-only laser log + replay save
        def _observe(self, snapshot):
            st, arr = snapshot
            active = [l for l in arr['lasers'] if l.collision_active] if st.laser_count else []
            lasers.append([int(st.logical_frame), int(st.laser_count), len(active),
                           sum(int(l.point_count) for l in active)])
            return super()._observe(snapshot)

        def __exit__(self, *exc):
            self.native.save_replay(str(out) + '.tsr')
            return super().__exit__(*exc)

    torch_ppo.TaiseiEnv = SpyEnv
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=STAGE,
                    difficulty=EASY, practice=False, max_frames=10000)
    trace = []
    reports = torch_ppo.evaluate(cfg, str(ckpt), episodes=1, seed=a.seed, sampled=False,
                                 trace_callback=trace.append, force_skill_none=True, movement_mask=True,
                                 trace_unmasked_argmax=True)
    m7.write_gz(str(out) + '.trace.jsonl.gz', trace)
    m7.write_gz(str(out) + '.report.jsonl.gz', reports)
    m7.write_gz(str(out) + '.lasercount.jsonl.gz', lasers)


# ------------------------------------------------------------------ orchestration
def _lib(a):
    return ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])


def cmd_pipecheck(a):
    out = pathlib.Path(a.out_dir) / 'pipecheck'
    out.mkdir(parents=True, exist_ok=False)
    prefix = out / str(PIPE['seed'])
    rc, wall = m7._run([sys.executable, str(HERE / 'm7_stage3_lasers.py'), 'eval-episode', '--arm', PIPE['arm'],
                        '--stage', str(STAGE), '--difficulty', str(EASY), '--seed', str(PIPE['seed']),
                        '--out-prefix', str(prefix)] + _lib(a), f'{prefix}.stderr.txt')
    rec = {'rc': rc, 'wall_s': wall, **PIPE, 'library_sha256': m7.sha256(a.library)}
    if rc == 0:
        rep = m7.read_jsonl(f'{prefix}.report.jsonl.gz')[0]
        committed = m7.read_jsonl(ROOT / M7_DIR / 'eval' / PIPE['arm'] / f"{PIPE['seed']}.trace.jsonl.gz")
        mine = m7.read_jsonl(f'{prefix}.trace.jsonl.gz')
        rec.update(decisions=rep['frames'], alive=rep['alive_frames'], deaths=rep['deaths'],
                   trace_identical_to_m7=committed == mine,
                   reproduced=rep['alive_frames'] == PIPE['expected_alive'] and committed == mine)
    (out / 'pipecheck.json').write_text(json.dumps(rec, indent=2, sort_keys=True) + '\n')
    print(json.dumps(rec))
    return 0 if rec.get('reproduced') else 1


def cmd_eval(a):
    out = pathlib.Path(a.out_dir)
    pc = json.loads((out / 'pipecheck' / 'pipecheck.json').read_text())
    if not pc.get('reproduced'):
        sys.exit('pipeline check did not reproduce M7: not running')
    edir = out / 'eval'
    edir.mkdir(exist_ok=False)
    for c in CANDIDATES:
        (edir / c).mkdir()
    lock = threading.Lock()
    state = {'spent': pc['decisions'], 'jobs': []}

    def one(job):
        c, seed = job
        with lock:
            if state['spent'] + MAX_EPISODE_DECISIONS > TOTAL_CAP:
                rec = {'candidate': c, 'seed': seed, 'skipped': 'budget'}
                state['jobs'].append(rec)
                return rec
            state['spent'] += MAX_EPISODE_DECISIONS  # reserve
        prefix = edir / c / str(seed)
        rc, wall = m7._run([sys.executable, __file__, 'eval-episode', '--candidate', c, '--seed', str(seed),
                            '--out-prefix', str(prefix)] + _lib(a), f'{prefix}.stderr.txt')
        dec = m7.read_jsonl(f'{prefix}.report.jsonl.gz')[0]['frames'] if rc == 0 else MAX_EPISODE_DECISIONS
        rec = {'candidate': c, 'seed': seed, 'rc': rc, 'wall_s': wall, 'decisions': dec}
        with lock:
            state['spent'] += dec - MAX_EPISODE_DECISIONS
            state['jobs'].append(rec)
            (edir / 'jobs.json').write_text(json.dumps(sorted(state['jobs'], key=lambda j: (j['seed'], j['candidate'])),
                                                       indent=1) + '\n')
        print(json.dumps(rec), flush=True)
        return rec

    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(one, plan_jobs()))
    (edir / 'jobs.json').write_text(json.dumps(sorted(state['jobs'], key=lambda j: (j['seed'], j['candidate'])),
                                               indent=1) + '\n')
    print(json.dumps(finalize(out), indent=2, sort_keys=True)[:5000])


def finalize(out):
    out = pathlib.Path(out)
    pc = json.loads((out / 'pipecheck' / 'pipecheck.json').read_text())
    jobs = json.loads((out / 'eval' / 'jobs.json').read_text())
    res = {'schema': 'm35_stage3_anchored_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'stage_id': STAGE, 'difficulty': EASY, 'eval_seeds': EVAL_SEEDS, 'movement_mask': True,
           'force_skill_none': True, 'deterministic': True, 'reference': {
               'm7_child_means': M7_CHILD_MEANS, 'R': REF, 'support_threshold': SUPPORT_FACTOR * REF,
               'beat_threshold': BEAT, 'teacher_laser_proximate_share': TEACHER_SHARE,
               'teacher_fatal_transitions': TEACHER_FATAL}, 'pipecheck': pc, 'candidates': {}}
    complete = all(not j.get('skipped') and j.get('rc') == 0 for j in jobs) and len(jobs) == len(plan_jobs())
    means, bombs = {}, 0
    for c in CANDIDATES:
        reps, rows, lc = [], [], []
        ok = True
        for seed in EVAL_SEEDS:
            p = out / 'eval' / c / str(seed)
            if not pathlib.Path(f'{p}.report.jsonl.gz').exists():
                ok = False
                continue
            reps += m7.read_jsonl(f'{p}.report.jsonl.gz')
            rows += m7.read_jsonl(f'{p}.trace.jsonl.gz')
            lc += m7.read_jsonl(f'{p}.lasercount.jsonl.gz')
        if not ok:
            complete = False
            res['candidates'][c] = {'complete': False}
            continue
        cls = m7.classify_fatal(rows)
        alive = [r['alive_frames'] for r in reps]
        means[c] = sum(alive) / len(alive)
        bombs += sum(r['bombs_used'] for r in reps)
        audit = survival_dodge_audit.analyze(rows)
        res['candidates'][c] = {
            'complete': True, 'model_sha256': CANDIDATES[c], 'seeds': [r['seed'] for r in reps],
            'per_seed_alive_frames': alive, 'per_seed_deaths': [r['deaths'] for r in reps],
            'per_seed_frames': [r['frames'] for r in reps], 'mean_alive_frames': means[c],
            'beats_e8_child_48600': means[c] > BEAT, 'deaths_total': sum(r['deaths'] for r in reps),
            'clears': sum(int(r['cleared']) for r in reps),
            'timeouts_10k_not_clears': sum(int(r['truncated'] and not r['cleared']) for r in reps),
            'bombs_used': sum(r['bombs_used'] for r in reps), 'eval_decisions': sum(r['frames'] for r in reps),
            'frames_with_active_laser': sum(1 for x in lc if x[2] > 0),
            'seeds_reaching_first_laser': sum(1 for seed in EVAL_SEEDS if any(
                x[2] > 0 for x in m7.read_jsonl(out / 'eval' / c / f'{seed}.lasercount.jsonl.gz'))),
            'fatal': cls, 'laser_blind_report': laser_blind(cls['laser_proximate_share']),
            'mask_intervention_rate': mask_intervention(rows),
            'fatal_outward_wall': audit['metrics'].get('fatal_outward_command_decisions'),
            'audit_v2': audit}
    res['arm_mean_alive_frames'] = (sum(means.values()) / len(means)) if means else None
    res['arm_mean_over_R'] = res['arm_mean_alive_frames'] / REF if means else None
    res['candidates_beating_1897_875'] = sum(1 for v in means.values() if v > BEAT)
    res['bombs_total'] = bombs
    res['complete'] = complete
    res['h35_verdict'], res['h35_reason'] = verdict_h35(means, bombs, complete)
    res['laser_blind_candidates'] = [c for c, v in res['candidates'].items() if v.get('laser_blind_report')]
    res['decisions'] = {'pipecheck': pc.get('decisions', 0),
                        'eval': sum(j.get('decisions') or 0 for j in jobs if not j.get('skipped')),
                        'total': pc.get('decisions', 0) + sum(j.get('decisions') or 0 for j in jobs
                                                               if not j.get('skipped'))}
    res['jobs'] = jobs
    (out / 'result.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    return {k: v for k, v in res.items() if k not in ('jobs',)} | {
        'candidates': {k: {kk: vv for kk, vv in v.items() if kk not in ('audit_v2', 'fatal')}
                       for k, v in res['candidates'].items()}}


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
    for name in ('pipecheck', 'eval', 'eval-episode'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
        if name == 'eval-episode':
            s.add_argument('--candidate', choices=list(CANDIDATES), required=True)
            s.add_argument('--seed', type=int, required=True)
            s.add_argument('--out-prefix', required=True)
        else:
            s.add_argument('--out-dir', required=True)
        if name == 'eval':
            s.add_argument('--workers', type=int, default=2)
    for name in ('finalize', 'recompute'):
        s = sub.add_parser(name)
        s.add_argument('out_dir')
    a = p.parse_args(argv)
    if a.mode == 'finalize':
        print(json.dumps(finalize(a.out_dir), indent=2, sort_keys=True)[:5000])
        return 0
    return {'pipecheck': cmd_pipecheck, 'eval': cmd_eval, 'eval-episode': cmd_eval_episode,
            'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
