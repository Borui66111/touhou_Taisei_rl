#!/usr/bin/env python3
"""E8a: diagnose the E7 student-teacher gap before any width sweep (brief M2; T-20261128-68).

No training. One checkpoint (E7 DAgger seed 48700), two arms on the rebuilt simulator, both
run through native_rl.torch_ppo.evaluate (the exact evaluation loop of T-66/M1), Stage 1 Easy,
10k frames, deterministic argmax:

  student-driven: the student's argmax drives (seeds 42152-42154); the teacher scores every state.
  teacher-driven: the risk teacher drives (seed 42152); the student's shadow argmax is logged.

Validity gate: per-episode alive frames must equal T-66 (student 4797/2035/6211, teacher 3184),
which proves the planner wrapper reproduces the evaluated policy. Additionally the refactored
risk_aware_action is checked against the frozen pre-refactor loop on every native state.

Metrics on every alive & vulnerable decision (pre-state alive, invulnerable is False):
  (a) exact 18-way agreement (b) 9-direction agreement (focus collapsed)
  (c) regret = max(score) - score[student]; distribution + fraction > 1, 5, 20
  (d) (a)-(c) for the 60 decisions ending at each hit transition vs all others
  (e) teacher top-2 margin; fraction < 1 (near-tie labels)
Verdict rules are fixed in the preregistration and implemented in verdict().
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(ROOT / 'research' / 'rsi'))

CKPT = ROOT / 'research/rsi/checkpoints/e7_20261127/e7_dagger_seed48700.pt'
CKPT_SHA256 = '85c480bcc27519f015fb9ebf5fc8fe4d007a3a159c61051235b42deaad68a71d'
EXPECTED_ALIVE = {'student_driven': {42152: 4797, 42153: 2035, 42154: 6211},
                  'teacher_driven': {42152: 3184}}
PRE_HIT_WINDOW = 60
REGRET_THRESHOLDS = (1.0, 5.0, 20.0)
HIGH_REGRET = 5.0
NEAR_TIE_MARGIN = 1.0


# ---------------------------------------------------------------- pure analysis (tested)
def top2_margin(scores):
    s = sorted(scores, reverse=True)
    return s[0] - s[1]


def direction_margin(scores):
    """Top-2 margin after collapsing focus/unfocus of the same direction (max of the pair)."""
    return top2_margin([max(scores[d], scores[d + 9]) for d in range(9)])


def mark_pre_hit(steps, window=PRE_HIT_WINDOW):
    """Flag steps within `window` decisions ending at each hit (alive -> not alive), per episode."""
    for i, st in enumerate(steps):
        st['pre_hit'] = False
    for i, st in enumerate(steps):
        if st['hit']:
            j = i
            while j >= 0 and i - j < window and steps[j]['episode'] == st['episode']:
                steps[j]['pre_hit'] = True
                j -= 1
    return steps


def summarize(steps):
    """Metrics (a)-(c), (e) over alive & vulnerable steps."""
    v = [s for s in steps if s['alive'] and s['invulnerable'] is False]
    n = len(v)
    if not n:
        return {'n': 0}
    regrets = sorted(s['regret'] for s in v)
    dis = [s for s in v if s['student'] != s['teacher']]
    q = lambda p: regrets[min(n - 1, int(p * n))]
    out = {
        'n': n,
        'exact_agreement': sum(s['student'] == s['teacher'] for s in v) / n,
        'direction_agreement': sum(s['student'] % 9 == s['teacher'] % 9 for s in v) / n,
        'regret_mean': math.fsum(regrets) / n,
        'regret_quantiles': {'p50': q(.5), 'p90': q(.9), 'p99': q(.99), 'max': regrets[-1]},
        'frac_regret_gt': {str(t): sum(r > t for r in regrets) / n for t in REGRET_THRESHOLDS},
        'teacher_margin_median': statistics.median(s['margin'] for s in v),
        'frac_teacher_margin_lt_1': sum(s['margin'] < NEAR_TIE_MARGIN for s in v) / n,
        'frac_direction_margin_lt_1': sum(s['dir_margin'] < NEAR_TIE_MARGIN for s in v) / n,
        'disagreements': len(dis),
    }
    if dis:
        out['disagreement'] = {
            'frac_low_regret_lt_1': sum(s['regret'] < 1.0 for s in dis) / len(dis),
            'frac_high_regret_gt_5': sum(s['regret'] > HIGH_REGRET for s in dis) / len(dis),
            'teacher_margin_median': statistics.median(s['margin'] for s in dis),
            'frac_teacher_margin_lt_1': sum(s['margin'] < NEAR_TIE_MARGIN for s in dis) / len(dis),
            'frac_focus_only': sum(s['student'] % 9 == s['teacher'] % 9 for s in dis) / len(dis),
            'regret_share_from_high_regret': (math.fsum(s['regret'] for s in dis if s['regret'] > HIGH_REGRET)
                                              / max(1e-12, math.fsum(s['regret'] for s in dis))),
        }
    return out


def verdict(student_all, student_prehit, student_rest, teacher_all):
    """Preregistered rules (T-20261128-68), evaluated in order; exactly one verdict.

    R1 LABEL_AMBIGUITY: among student-driven vulnerable disagreements, >= 50% have regret < 1
       AND their median teacher top-2 margin < 1.
    R2 COMPOUNDING_BEFORE_HITS: high-regret (>5) rate in the pre-hit window >= 3x the rate
       elsewhere AND the rate elsewhere <= 0.05.
    R3 GENERALISATION_OR_CAPACITY otherwise; sub-label CAPACITY if the high-regret rate on
       teacher-driven states is within [0.5, 2]x the student-driven rate, else
       GENERALISATION (covariate shift to the student's own states).
    """
    d = student_all.get('disagreement', {})
    hr = lambda m: m.get('frac_regret_gt', {}).get(str(HIGH_REGRET), 0.0)
    evidence = {
        'R1_frac_low_regret_disagreements': d.get('frac_low_regret_lt_1'),
        'R1_disagreement_median_margin': d.get('teacher_margin_median'),
        'R2_high_regret_rate_pre_hit': hr(student_prehit), 'R2_high_regret_rate_rest': hr(student_rest),
        'R3_high_regret_rate_teacher_driven': hr(teacher_all), 'R3_high_regret_rate_student_driven': hr(student_all),
    }
    if d and d['frac_low_regret_lt_1'] >= 0.5 and d['teacher_margin_median'] < 1.0:
        return 'LABEL_AMBIGUITY', None, evidence
    rest = hr(student_rest)
    if hr(student_prehit) >= 3 * rest and rest <= 0.05 and hr(student_prehit) > 0:
        return 'COMPOUNDING_BEFORE_HITS', None, evidence
    s, t = hr(student_all), hr(teacher_all)
    ratio = (t / s) if s > 0 else None
    evidence['R3_teacher_over_student_ratio'] = ratio
    sub = 'CAPACITY' if ratio is not None and 0.5 <= ratio <= 2.0 else 'GENERALISATION'
    return 'GENERALISATION_OR_CAPACITY', sub, evidence


# ---------------------------------------------------------------- native run
ARM_SPECS = {'student_driven': (42152, 3), 'teacher_driven': (42152, 1)}


def run_arm(args):
    """Child process: one arm, one TaiseiEnv (Taisei cannot re-initialise video in-process)."""
    import gzip
    import torch
    from native_rl.env import EnvConfig
    from native_rl.torch_ppo import evaluate, load_policy, skill_features
    from risk_aware_teacher import risk_aware_action, risk_aware_scores
    from test_risk_aware_scores import legacy_risk_aware_action

    if hashlib.sha256(CKPT.read_bytes()).hexdigest() != CKPT_SHA256:
        sys.exit('checkpoint sha256 mismatch')
    model, _ = load_policy(str(CKPT), 'cpu')
    model.eval()
    cfg = EnvConfig(library_path=args.library, resource_path=args.resource_path,
                    stage_id=1, difficulty=1, practice=False, max_frames=10000)
    arm = args.arm
    first, n = ARM_SPECS[arm]
    records, rows, legacy_mismatch = [], [], 0

    def planner(obs):
        nonlocal legacy_mismatch
        scores = risk_aware_scores(obs)
        teacher = risk_aware_action(obs)
        legacy_mismatch += int(teacher != legacy_risk_aware_action(obs))
        with torch.no_grad():
            logits, _, _ = model(torch.as_tensor(skill_features(obs), dtype=torch.float32).unsqueeze(0))
        student = int(logits.argmax(dim=1).item())
        p = obs['player']
        records.append({'scores': scores, 'teacher': teacher, 'student': student,
                        'invulnerable': bool(p[7]) if len(p) > 7 else None})
        return student if arm == 'student_driven' else teacher

    t0 = time.time()
    reports = evaluate(cfg, None, episodes=n, seed=first, planner=planner, trace_callback=rows.append)
    if len(rows) != len(records):
        sys.exit(f'{arm}: trace/planner length mismatch {len(rows)} != {len(records)}')
    with gzip.GzipFile(args.steps_out, 'xb', mtime=0) as f:
        for rec, row in zip(records, rows):
            f.write((json.dumps({'episode': row['seed'], 'action_index': row['action_index'],
                                 'alive': bool(row['pre']['alive']), 'post_alive': bool(row['post']['alive']),
                                 **rec}) + '\n').encode())
    meta = {'arm': arm, 'reports': reports, 'legacy_mismatch': legacy_mismatch,
            'wall_seconds': round(time.time() - t0, 1), 'torch': torch.__version__}
    pathlib.Path(args.steps_out + '.meta.json').write_text(json.dumps(meta, sort_keys=True))


def load_steps(path):
    import gzip
    steps = []
    with gzip.open(path, 'rt') as f:
        for line in f:
            r = json.loads(line)
            sc = r['scores']
            steps.append({'episode': r['episode'], 'alive': r['alive'], 'invulnerable': r['invulnerable'],
                          'hit': r['alive'] and not r['post_alive'], 'student': r['student'],
                          'teacher': r['teacher'], 'regret': max(sc) - sc[r['student']],
                          'margin': top2_margin(sc), 'dir_margin': direction_margin(sc)})
    return mark_pre_hit(steps)


def aggregate(step_dir, library_sha256=None):
    """Pure recomputation of the report from committed per-step files (no simulator)."""
    step_dir = pathlib.Path(step_dir)
    out = {'schema': 'e8a_imitation_gap_v1', 'event': 'T-20261128-69', 'preregistration': 'T-20261128-68',
           'brief_task': 'M2', 'checkpoint': str(CKPT.relative_to(ROOT)), 'checkpoint_sha256': CKPT_SHA256,
           'library_sha256': library_sha256, 'arms': {}}
    legacy, total = 0, 0
    for arm in ARM_SPECS:
        meta = json.loads((step_dir / f'{arm}.steps.jsonl.gz.meta.json').read_text())
        steps = load_steps(step_dir / f'{arm}.steps.jsonl.gz')
        alive = {str(r['seed']): r['alive_frames'] for r in meta['reports']}
        legacy += meta['legacy_mismatch']
        total += len(steps)
        out['torch'] = meta['torch']
        out['arms'][arm] = {
            'alive_frames': alive, 'decisions': len(steps), 'hits': sum(s['hit'] for s in steps),
            'wall_seconds': meta['wall_seconds'],
            'alive_frames_match_t66': all(alive[str(s)] == v for s, v in EXPECTED_ALIVE[arm].items()),
            'all': summarize(steps),
            'pre_hit_window': summarize([s for s in steps if s['pre_hit']]),
            'rest': summarize([s for s in steps if not s['pre_hit']]),
        }
    out['total_decisions'] = total
    out['teacher_refactor_mismatches_on_native_states'] = legacy
    sa, ta = out['arms']['student_driven'], out['arms']['teacher_driven']
    v, sub, ev = verdict(sa['all'], sa['pre_hit_window'], sa['rest'], ta['all'])
    out['validity_gate_passed'] = sa['alive_frames_match_t66'] and ta['alive_frames_match_t66'] and legacy == 0
    out['verdict'] = v if out['validity_gate_passed'] else 'INVALID_RUN'
    out['verdict_sublabel'] = sub
    out['verdict_evidence'] = ev
    return out


def run(args):
    import subprocess
    step_dir = pathlib.Path(args.step_dir)
    step_dir.mkdir(parents=True, exist_ok=False)
    for arm in ARM_SPECS:  # sequential: one native job at a time
        cmd = [sys.executable, __file__, '--library', args.library, '--arm', arm,
               '--steps-out', str(step_dir / f'{arm}.steps.jsonl.gz')]
        if args.resource_path:
            cmd += ['--resource-path', args.resource_path]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            sys.exit(f'{arm} failed rc={proc.returncode}: {proc.stderr[-2000:]}')
    out = aggregate(step_dir, hashlib.sha256(pathlib.Path(args.library).read_bytes()).hexdigest())
    with pathlib.Path(args.out).open('x') as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write('\n')
    print(json.dumps({'verdict': out['verdict'], 'sub': out['verdict_sublabel'],
                      'evidence': out['verdict_evidence'], 'decisions': out['total_decisions']}, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--library')
    p.add_argument('--resource-path')
    p.add_argument('--out', help='report JSON (parent mode)')
    p.add_argument('--step-dir', help='per-step gzip output directory (parent mode)')
    p.add_argument('--arm', choices=sorted(ARM_SPECS), help='child mode: run one arm')
    p.add_argument('--steps-out', help='child mode: per-step gzip output')
    p.add_argument('--recompute', help='recompute report from a committed step directory (no simulator)')
    a = p.parse_args(argv)
    if a.recompute:
        print(json.dumps(aggregate(a.recompute), indent=2, sort_keys=True))
    elif a.arm:
        run_arm(a)
    else:
        if not (a.out and a.step_dir):
            p.error('--out and --step-dir required')
        run(a)


if __name__ == '__main__':
    main()
