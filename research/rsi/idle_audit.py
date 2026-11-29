#!/usr/bin/env python3
"""Freeze check (brief M10, strategy ppo-v2 §3): test-time stay / jitter metrics and FREEZE gate.

Read-only analysis of real native evaluation traces written by
`evaluate_native.py --trace-out ... --trace-scores` (each row's `pre.risk_scores` holds the 18 E2
risk-teacher scores of the pre-step state; index = movement action, 9-17 Focus). It never runs
the game. Per alive, vulnerable decision (pre alive and invulnerable is False, as audit v2):

  stay_rate                      chosen movement is a stay (action % 9 == 0)
  teacher_shadow_stay_rate       the teacher's first-argmax on the same state is a stay
  unjustified_stay_rate          a stay chosen while max(scores) - scores[chosen] > 5 (M2 threshold)
  teacher_shadow_unjustified_stay_rate   same rule for the teacher's argmax (0 by construction:
                                 the argmax has zero regret; reported, not assumed)
  jitter_rate                    x or y direction reverses between consecutive decisions of the
                                 same episode (both alive & vulnerable); denominator = such pairs
  max_identical_action_streak_under_threat   longest run of one movement action over consecutive
                                 decisions that are all under threat (survival_dodge_audit linear
                                 bullet proxy: 18 px within 20 frames)
  outward_command_rate           command points outward within 12 px of a verified wall (ppo_v2)

FREEZE gate: FAIL if unjustified_stay_rate > 2 * max(teacher_shadow_unjustified_stay_rate, 0.01)
             or stay_rate - teacher_shadow_stay_rate > 0.20; PASS otherwise.
(The floor 0.01 is applied to the teacher-shadow rate, giving a 0.02 threshold when the shadow
rate is 0; `gate_alt_floor_on_threshold` also reports the reading max(2 * shadow, 0.01).)

FREEZE gate v2 (brief 2026-11-29-e; `analyze_v2`, v1 output kept unchanged): the v1 rules, plus FAIL
if jitter_rate > teacher-shadow jitter (teacher argmax reversals on the same decision pairs) + 0.10,
plus FAIL if outward_command_rate > 0.05 when the wall mask is off.
"""
from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))

import survival_dodge_audit  # noqa: E402
from native_rl.ppo_v2 import DIRECTIONS, movement_mask_px  # noqa: E402

SCHEMA = 'taisei_idle_audit_v1'
REGRET_THRESHOLD = 5.0
UNJUSTIFIED_FACTOR = 2.0
UNJUSTIFIED_FLOOR = 0.01
STAY_MARGIN = 0.20


class InvalidTrace(ValueError):
    pass


def first_argmax(scores):
    best, best_i = float('-inf'), 0
    for i, v in enumerate(scores):
        if v > best:
            best, best_i = v, i
    return best_i


def _vulnerable(pre):
    return bool(pre.get('alive')) and pre.get('invulnerable') is False


def _reverses(a, b):
    (ax, ay), (bx, by) = DIRECTIONS[a % 9], DIRECTIONS[b % 9]
    return ax * bx < 0 or ay * by < 0


def freeze_gate(m):
    shadow_u = m['teacher_shadow_unjustified_stay_rate']
    limit = UNJUSTIFIED_FACTOR * max(shadow_u, UNJUSTIFIED_FLOOR)
    alt_limit = max(UNJUSTIFIED_FACTOR * shadow_u, UNJUSTIFIED_FLOOR)
    stay_excess = m['stay_rate'] - m['teacher_shadow_stay_rate']
    reasons = []
    if m['unjustified_stay_rate'] > limit:
        reasons.append(f"unjustified_stay_rate {m['unjustified_stay_rate']:.4f} > {limit:.4f}")
    if stay_excess > STAY_MARGIN:
        reasons.append(f'stay_rate exceeds teacher shadow by {stay_excess:.4f} > {STAY_MARGIN}')
    alt_fail = m['unjustified_stay_rate'] > alt_limit or stay_excess > STAY_MARGIN
    return {'gate': 'FAIL' if reasons else 'PASS', 'reasons': reasons,
            'unjustified_limit': limit, 'stay_excess': stay_excess,
            'gate_alt_floor_on_threshold': 'FAIL' if alt_fail else 'PASS',
            'unjustified_limit_alt': alt_limit}


def analyze(rows, *, regret_threshold=REGRET_THRESHOLD):
    if not rows:
        raise InvalidTrace('empty trace')
    n = stay = shadow_stay = unjust = shadow_unjust = outward = 0
    pairs = jitter = 0
    best_streak = 0
    streak, streak_action = 0, None
    prev_streak_key = prev_streak_idx = None
    prev_key = None  # (seed, episode_index, action_index, movement) of previous vulnerable decision
    for r in rows:
        pre = r.get('pre')
        if not isinstance(pre, dict):
            raise InvalidTrace('trace row lacks pre-step state')
        key = (r.get('seed'), r.get('episode_index'), r.get('action_index'))
        if not _vulnerable(pre):
            prev_key = None
            streak, streak_action = 0, None
            continue
        scores = pre.get('risk_scores')
        if not isinstance(scores, list) or len(scores) != 18:
            raise InvalidTrace('vulnerable decision without 18 risk_scores (run with --trace-scores)')
        a = int(r['movement_action'])
        if not 0 <= a < 18:
            raise InvalidTrace('movement action out of range')
        n += 1
        best = max(scores)
        t = first_argmax(scores)
        is_stay = a % 9 == 0
        stay += is_stay
        shadow_stay += t % 9 == 0
        unjust += is_stay and best - scores[a] > regret_threshold
        shadow_unjust += t % 9 == 0 and best - scores[t] > regret_threshold
        px, py = float(pre['player_x']) * 480.0, float(pre['player_y']) * 560.0
        outward += not movement_mask_px(px, py)[a]
        if prev_key is not None and prev_key[:2] == key[:2] and prev_key[2] == key[2] - 1:
            pairs += 1
            jitter += _reverses(prev_key[3], a)
        prev_key = key + (a,)
        threat = bool(survival_dodge_audit._threat_proxy(pre))
        if threat and a == streak_action and prev_streak_key == key[:2] and prev_streak_idx == key[2] - 1:
            streak += 1
        elif threat:
            streak, streak_action = 1, a
        else:
            streak, streak_action = 0, None
        prev_streak_key, prev_streak_idx = key[:2], key[2]
        best_streak = max(best_streak, streak)
    if n == 0:
        raise InvalidTrace('no alive vulnerable decisions')
    m = {'schema': SCHEMA, 'regret_threshold': regret_threshold,
         'vulnerable_decisions': n,
         'stay_rate': stay / n, 'teacher_shadow_stay_rate': shadow_stay / n,
         'unjustified_stay_rate': unjust / n, 'teacher_shadow_unjustified_stay_rate': shadow_unjust / n,
         'jitter_pairs': pairs, 'jitter_rate': jitter / pairs if pairs else 0.0,
         'max_identical_action_streak_under_threat': best_streak,
         'outward_command_rate': outward / n,
         'counts': {'stay': stay, 'teacher_shadow_stay': shadow_stay, 'unjustified_stay': unjust,
                    'teacher_shadow_unjustified_stay': shadow_unjust, 'jitter': jitter,
                    'outward': outward}}
    m['freeze'] = freeze_gate(m)
    return m


# ------------------------------------------------------------------ FREEZE gate v2 (brief 2026-11-29-e)
SCHEMA_V2 = 'taisei_idle_audit_v2'
JITTER_MARGIN = 0.10
OUTWARD_LIMIT = 0.05


def teacher_shadow_jitter(rows):
    """Direction-reversal rate of the teacher's first-argmax over the SAME consecutive alive,
    vulnerable decision pairs that `analyze` uses for the policy's jitter_rate."""
    pairs = jitter = 0
    prev = None  # (seed, episode_index, action_index, teacher argmax)
    for r in rows:
        pre = r.get('pre')
        key = (r.get('seed'), r.get('episode_index'), r.get('action_index'))
        if not isinstance(pre, dict) or not _vulnerable(pre):
            prev = None
            continue
        t = first_argmax(pre['risk_scores'])
        if prev is not None and prev[:2] == key[:2] and prev[2] == key[2] - 1:
            pairs += 1
            jitter += _reverses(prev[3], t)
        prev = key + (t,)
    return (jitter / pairs if pairs else 0.0), pairs, jitter


def freeze_gate_v2(m, movement_mask):
    """Gate v1 rules plus (strategy ppo-v2 §3, brief -e):
    FAIL if jitter_rate > teacher_shadow_jitter_rate + 0.10;
    FAIL if outward_command_rate > 0.05 when the wall mask is OFF (movement_mask False).
    With the mask ON the outward rule is not applicable (outward commands are impossible);
    a nonzero outward rate under the mask is reported as `mask_violation` (an implementation
    defect, not a gate reason)."""
    if movement_mask not in (True, False):
        raise ValueError('freeze gate v2 needs movement_mask True/False (was the wall mask on?)')
    v1 = freeze_gate(m)
    reasons = list(v1['reasons'])
    jitter_limit = m['teacher_shadow_jitter_rate'] + JITTER_MARGIN
    if m['jitter_rate'] > jitter_limit:
        reasons.append(f"jitter_rate {m['jitter_rate']:.4f} > teacher shadow {m['teacher_shadow_jitter_rate']:.4f} + {JITTER_MARGIN}")
    outward_rule = 'not_applicable_mask_on' if movement_mask else 'applied'
    if not movement_mask and m['outward_command_rate'] > OUTWARD_LIMIT:
        reasons.append(f"outward_command_rate {m['outward_command_rate']:.4f} > {OUTWARD_LIMIT} (mask off)")
    return {'gate': 'FAIL' if reasons else 'PASS', 'reasons': reasons, 'gate_v1': v1['gate'],
            'jitter_limit': jitter_limit, 'outward_rule': outward_rule, 'movement_mask': movement_mask,
            'mask_violation': bool(movement_mask and m['outward_command_rate'] > 0)}


def analyze_v2(rows, *, movement_mask, regret_threshold=REGRET_THRESHOLD):
    """`analyze` (v1 metrics and v1 gate, unchanged) plus teacher-shadow jitter and gate v2."""
    m = analyze(rows, regret_threshold=regret_threshold)
    m['schema'] = SCHEMA_V2
    rate, pairs, jit = teacher_shadow_jitter(rows)
    m['teacher_shadow_jitter_rate'] = rate
    m['teacher_shadow_jitter_pairs'] = pairs
    m['counts']['teacher_shadow_jitter'] = jit
    m['freeze_v2'] = freeze_gate_v2(m, movement_mask)
    return m


def read_rows(path):
    path = pathlib.Path(path)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('traces', nargs='+', help='trace JSONL(.gz) files of ONE arm (concatenated)')
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    out = pathlib.Path(a.out)
    if out.exists():
        sys.exit(f'refusing to overwrite {out}')
    rows = [r for t in a.traces for r in read_rows(t)]
    m = analyze(rows)
    out.write_text(json.dumps(m, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: m[k] for k in ('stay_rate', 'teacher_shadow_stay_rate', 'unjustified_stay_rate',
                                         'jitter_rate', 'max_identical_action_streak_under_threat')}
                     | {'gate': m['freeze']['gate']}))


if __name__ == '__main__':
    main()
