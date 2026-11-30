#!/usr/bin/env python3
"""M39 (brief 2026-11-30-d): gate v3 backfill from COMMITTED data only (0 simulator decisions).

Gate v3 (idle_audit.u3_estimate / freeze_gate_v3, report-only): U3 = sum over cells c in {pre_hit, elsewhere} x
{v2-flagged, not flagged} of (N_stay,c / N_vulnerable) * u_c, u_c = share of the cell's stays that the simulator
oracle M25_BESTOF_H120 shows fatal while >= 1 action is safe. Proposed rule: FAIL if U3 > max(2 * U3_ref, 0.005).

Sources (QA-11 recommendations a-d adopted before any number was computed):
  students  M33 (T-20261128-130): the 3 E17 AUX-TEACHER students on their OWN deterministic masked-argmax
            rollouts of training seeds 47600-47603. Cell counts from rollouts/*.steps.jsonl.gz (vulnerable =
            alive and not invulnerable; pre-hit = oracle_lookahead.pre_hit_indices(steps, anchor='hit'), the
            anchor M33's selection used; flag = the step's gate-v2 flag). Samples from labels/*.labels.jsonl.gz:
              U (100 flagged stays, a uniform sample of all flagged stays) -> both flagged cells, weight
                N_flagged / n_U (constant: within a cell the plain share);
              J (100 unflagged stays, stratified by decile of the teacher's best score with U's edges) -> both
                unflagged cells, weight N_unflagged,bin / n_J,bin (inverse inclusion probability per bin), so u_c
                is the design-weighted share; the unweighted share is reported next to it.
            M (50 moves) is not a stay sample; it gives the pre-hit move-fatal rate only.
  U3_ref    M36 set B (T-20261128-134): the E2 teacher on its OWN rollouts of 47004-47007 (pass 1 = risk_aware_action,
            unmasked, skill NONE). Counts from rollouts/*.steps.jsonl.gz; samples = set-B rows of
            oracle_labels_teacher_variants.jsonl.gz whose E2 label (= the executed action, checked) is a stay:
            the pre-hit stratum (a uniform sample of pre-hit vulnerable decisions) -> pre_hit/not_flagged; the
            uniform stratum restricted to states outside pre-hit windows (a uniform sample of those) ->
            elsewhere/not_flagged. Uniform-stratum states inside a pre-hit window (2) are not used. E2 executes its
            own first argmax, so its regret is 0 and both flagged cells are EMPTY BY CONSTRUCTION (checked on every
            vulnerable decision).
  off-policy (no U3, reported separately, never pooled): M36 set A = E2 / v3-m3 labels on E8 child-48600 states (M16
            pass 1); v3-m3 labels on set B (E2-driven states). v3-m3 never drove a committed training-seed rollout.

Usage: python3 research/rsi/m39_gate_v3_backfill.py compute --out-dir <dir>
       python3 research/rsi/m39_gate_v3_backfill.py recompute --out-dir <dir>   (exit 1 on any difference)
"""
from __future__ import annotations

import argparse
import bisect
import gzip
import hashlib
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))

import idle_audit as ia  # noqa: E402
import oracle_lookahead as ol  # noqa: E402

TASK = 'M39'
M33 = 'research/rsi/evidence/m33_stay_oracle_audit_20261130'
M36 = 'research/rsi/evidence/m36_teacher_geom_20261130'
STUDENTS = ('48500', '48600', '48700')
M33_SEEDS = (47600, 47601, 47602, 47603)
M36_SEEDS_B = (47004, 47005, 47006, 47007)
REGRET_THRESHOLD = 5.0
OFFPOLICY_VARIANTS = ('e2', 'm3')


# ------------------------------------------------------------------ pure helpers (tested)
def is_stay(a):
    return int(a) % 9 == 0


def fatal_while_safe(chosen, safe):
    """The chosen action is oracle-fatal while at least one action is oracle-safe."""
    safe = set(int(a) for a in safe)
    return bool(safe) and int(chosen) not in safe


def safe_from_outcomes(outcomes):
    return sorted(int(a) for a, v in outcomes.items() if v['alive'])


def bin_of(edges, x):
    """m33.bin_of: bin b holds edges[b-1] < x <= edges[b]."""
    return bisect.bisect_left(edges, x)


def zero_event_n_needed(share, target=None):
    """Smallest n such that a cell holding `share` of the vulnerable decisions, sampled n times with 0 fatal
    stays, bounds its U3 contribution (share x Wilson 95% upper bound) at or below `target` (default: the
    gate's 0.005 floor)."""
    target = ia.V3_FLOOR if target is None else target
    if share <= target:
        return 0
    n = 1
    while share * ia.wilson_interval(0.0, n)[1] > target:
        n *= 2
    lo, hi = n // 2, n
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if share * ia.wilson_interval(0.0, mid)[1] > target:
            lo = mid
        else:
            hi = mid
    return hi


def rate(k, n):
    return k / n if n else None


def _read_jsonl_gz(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def _sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


class Inputs:
    """Records sha256 of every committed input file that is read."""

    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.files = {}

    def path(self, rel):
        p = self.root / rel
        self.files[rel] = _sha(p)
        return p

    def jsonl(self, rel):
        return _read_jsonl_gz(self.path(rel))

    def json(self, rel):
        return json.loads(self.path(rel).read_text())


ZERO_CHECKS = ('flag_rule_mismatches', 'executed_regret_gt_1e-3', 'regret_gt_threshold_stays')


def checks_pass(checks):
    """Boolean checks must be True; mismatch counters must be 0; other integers are informational."""
    return all((v == 0) if k in ZERO_CHECKS else (v is True) if isinstance(v, bool) else True
               for k, v in checks.items())


def cell_of(pre_hit, flagged):
    return ia.gate_v3_cell(pre_hit, flagged)


# ------------------------------------------------------------------ students (M33)
def student_backfill(inp, sid):
    sel_info = inp.json(f'{M33}/selection/{sid}.json')['info']
    edges = sel_info['J_matching']['edges']
    decisions, flagged_total, unflagged_by_bin = [], 0, {}
    pre_hit_of, checks = {}, {'flag_rule_matches': 0, 'flag_rule_mismatches': 0}
    for seed in M33_SEEDS:
        steps = inp.jsonl(f'{M33}/rollouts/{sid}_{seed}.steps.jsonl.gz')
        ph = ol.pre_hit_indices(steps, anchor='hit')
        for r in steps:
            vul = bool(r['alive']) and not r['invulnerable']
            if not vul:
                continue
            stay = is_stay(r['move'])
            rule = stay and max(r['scores']) - r['scores'][int(r['move'])] > REGRET_THRESHOLD
            checks['flag_rule_matches' if rule == bool(r['flag']) else 'flag_rule_mismatches'] += 1
            flagged = bool(r['flag'])
            pre = r['i'] in ph
            pre_hit_of[(seed, r['i'])] = pre
            decisions.append({'vulnerable': True, 'stay': stay, 'flagged': flagged, 'pre_hit': pre})
            if stay and flagged:
                flagged_total += 1
            elif stay:
                b = bin_of(edges, r['best'])
                unflagged_by_bin[b] = unflagged_by_bin.get(b, 0) + 1
    counts = ia.gate_v3_counts(decisions)
    checks['vulnerable_equals_selection'] = counts['vulnerable'] == sel_info['vulnerable']
    checks['flagged_equals_selection'] = flagged_total == sel_info['flagged_stays']
    checks['unflagged_equals_selection'] = sum(unflagged_by_bin.values()) == sel_info['unflagged_stays']
    checks['pre_hit_vulnerable_equals_selection'] = sum(pre_hit_of.values()) == sel_info['pre_hit_vulnerable']

    rows = []
    for seed in M33_SEEDS:
        rows += inp.jsonl(f'{M33}/labels/{sid}_{seed}.labels.jsonl.gz')
    n_u = sum(1 for r in rows if r['stratum'] == 'U')
    j_by_bin = {}
    for r in rows:
        if r['stratum'] == 'J':
            b = bin_of(edges, r['best'])
            j_by_bin[b] = j_by_bin.get(b, 0) + 1
    checks['j_bins_equal_want'] = [j_by_bin.get(b, 0) for b in range(len(edges) + 1)] == sel_info['J_matching']['want_per_bin']
    samples = {c: [] for c in ia.V3_CELLS}
    pre_stats = {'stay': [0, 0], 'move': [0, 0]}   # [fatal_while_safe, n] over pre-hit sampled states
    f_check = {'U': [0, 0], 'J': [0, 0], 'M': [0, 0]}
    pre_flag_mismatch = 0
    for r in rows:
        key = (r['seed'], r['i'])
        if pre_hit_of.get(key) != bool(r['pre_hit']):
            pre_flag_mismatch += 1
        f = fatal_while_safe(r['move'], safe_from_outcomes(r['outcomes']))
        f_check[r['stratum']][0] += f
        f_check[r['stratum']][1] += 1
        if r['pre_hit']:
            k = 'move' if r['stratum'] == 'M' else 'stay'
            pre_stats[k][0] += f
            pre_stats[k][1] += 1
        if r['stratum'] == 'M':
            if is_stay(r['move']):
                raise ValueError('M stratum holds a stay')
            continue
        if not is_stay(r['move']) or bool(r['flag']) != (r['stratum'] == 'U'):
            raise ValueError(f'stratum/flag mismatch at {key}')
        if r['stratum'] == 'U':
            w = flagged_total / n_u
        else:
            b = bin_of(edges, r['best'])
            w = unflagged_by_bin[b] / j_by_bin[b]
        samples[cell_of(r['pre_hit'], r['flag'])].append((int(f), w))
    checks['pre_hit_flags_match_labels'] = pre_flag_mismatch == 0
    committed = inp.json(f'{M33}/result.json')['per_student'][sid]
    checks['f_counts_equal_committed_result'] = all(
        f_check[s][0] == committed[s]['all']['f'] and f_check[s][1] == committed[s]['all']['states'] for s in ('U', 'J', 'M'))
    est = ia.u3_estimate(counts, samples)
    unweighted = {c: (sum(f for f, _ in v), len(v)) for c, v in samples.items()}
    est_unweighted = ia.u3_estimate(counts, {c: [(f, 1.0) for f, _ in v] for c, v in samples.items()})
    return {'policy': f'E17 AUX-TEACHER-{sid}', 'states': 'own deterministic masked-argmax rollouts, training seeds 47600-47603 (M33)',
            'counts': counts, 'estimate': est,
            'U3_unweighted_report_only': est_unweighted['U3'],
            'sample_counts_per_cell': {c: {'fatal_while_safe': k, 'n': n} for c, (k, n) in unweighted.items()},
            'pre_hit_sampled': {'stays_fatal_while_safe': pre_stats['stay'][0], 'stays': pre_stats['stay'][1],
                                'stay_rate': rate(*pre_stats['stay']), 'moves_fatal_while_safe': pre_stats['move'][0],
                                'moves': pre_stats['move'][1], 'move_rate': rate(*pre_stats['move'])},
            'f_by_stratum': {s: {'f': v[0], 'states': v[1]} for s, v in f_check.items()},
            'checks': checks}


def pool_students(per):
    """Arm-level U3: N_vulnerable-weighted mean of the students' U3 (= pooled cell totals / pooled N_vulnerable)."""
    nv = sum(p['counts']['vulnerable'] for p in per.values())
    u3 = math.fsum(p['estimate']['U3'] * p['counts']['vulnerable'] for p in per.values()) / nv
    lo = math.fsum(p['estimate']['U3_ci95_bound_sum'][0] * p['counts']['vulnerable'] for p in per.values()) / nv
    hi = math.fsum(p['estimate']['U3_ci95_bound_sum'][1] * p['counts']['vulnerable'] for p in per.values()) / nv
    pre = {k: sum(p['pre_hit_sampled'][k] for p in per.values())
           for k in ('stays_fatal_while_safe', 'stays', 'moves_fatal_while_safe', 'moves')}
    return {'vulnerable': nv, 'U3': u3, 'U3_ci95_bound_sum': [lo, hi],
            'pre_hit_sampled': pre | {'stay_rate': rate(pre['stays_fatal_while_safe'], pre['stays']),
                                      'move_rate': rate(pre['moves_fatal_while_safe'], pre['moves'])}}


# ------------------------------------------------------------------ E2 reference (M36 set B) + off-policy
def e2_reference(inp):
    cfg = inp.json(f'{M36}/result.json')
    oracle_rows = inp.jsonl(f'{M36}/oracle_labels_teacher_variants.jsonl.gz')
    sel = inp.json(f'{M36}/selection_b.json')['audit']
    decisions, moves_at, pre_hit_of = [], {}, {}
    checks = {'executed_is_first_argmax': 0, 'executed_not_first_argmax_tie_at_log_precision': 0,
              'executed_regret_gt_1e-3': 0, 'regret_gt_threshold_stays': 0}
    for seed in M36_SEEDS_B:
        steps = inp.jsonl(f'{M36}/rollouts/{seed}.steps.jsonl.gz')
        ph = ol.pre_hit_indices(steps, anchor='hit')
        for r in steps:
            vul = bool(r['alive']) and not r['invulnerable']
            if not vul:
                continue
            a = int(r['move'])
            if a == ol.first_argmax(r['scores']):
                checks['executed_is_first_argmax'] += 1
            elif max(r['scores']) - r['scores'][a] <= 1e-3:
                checks['executed_not_first_argmax_tie_at_log_precision'] += 1   # logged scores are rounded
            else:
                checks['executed_regret_gt_1e-3'] += 1
            flagged = is_stay(a) and max(r['scores']) - r['scores'][a] > REGRET_THRESHOLD
            checks['regret_gt_threshold_stays'] += flagged
            pre = r['i'] in ph
            pre_hit_of[(seed, r['i'])] = pre
            moves_at[(seed, r['i'])] = a
            decisions.append({'vulnerable': True, 'stay': is_stay(a), 'flagged': flagged, 'pre_hit': pre})
    counts = ia.gate_v3_counts(decisions)
    pool = cfg['set_b_pass1']['pool_sizes']
    checks['vulnerable_equals_m36'] = counts['vulnerable'] == pool['vulnerable']
    checks['pre_hit_vulnerable_equals_m36'] = sum(pre_hit_of.values()) == pool['pre_hit_vulnerable']
    checks['selection_window_flags_match'] = all(pre_hit_of[(s['seed'], s['i'])] == s['in_pre_hit_window'] for s in sel)
    rows_b = [r for r in oracle_rows if r['set'] == 'B']
    checks['set_b_rows'] = len(rows_b)
    checks['e2_label_equals_executed'] = all(r['labels']['e2'] == moves_at[(r['seed'], r['i'])] for r in rows_b)
    samples = {c: [] for c in ia.V3_CELLS}
    pre_stats = {'stay': [0, 0], 'move': [0, 0]}
    unused_uniform_in_window = 0
    for r in rows_b:
        a = r['labels']['e2']
        f = fatal_while_safe(a, r['safe'])
        if r['stratum'] == 'pre_hit':
            if not r['pre_hit']:
                raise ValueError('pre-hit stratum row outside a pre-hit window')
            k = 'stay' if is_stay(a) else 'move'
            pre_stats[k][0] += f
            pre_stats[k][1] += 1
            if is_stay(a):
                samples['pre_hit/not_flagged'].append((int(f), 1.0))
        elif r['pre_hit']:
            unused_uniform_in_window += 1
        elif is_stay(a):
            samples['elsewhere/not_flagged'].append((int(f), 1.0))
    checks['uniform_rows_inside_window_not_used'] = unused_uniform_in_window
    est = ia.u3_estimate(counts, samples, empty_by_construction=('pre_hit/flagged', 'elsewhere/flagged'))
    return {'policy': 'E2 teacher (risk_aware_action)', 'states': 'own rollouts, training seeds 47004-47007 (M36 set B pass 1)',
            'counts': counts, 'estimate': est,
            'pre_hit_sampled': {'stays_fatal_while_safe': pre_stats['stay'][0], 'stays': pre_stats['stay'][1],
                                'stay_rate': rate(*pre_stats['stay']), 'moves_fatal_while_safe': pre_stats['move'][0],
                                'moves': pre_stats['move'][1], 'move_rate': rate(*pre_stats['move'])},
            'checks': checks}


def offpolicy(inp):
    """Label-level stay statistics on states the labelling policy did not drive (no U3)."""
    rows = inp.jsonl(f'{M36}/oracle_labels_teacher_variants.jsonl.gz')
    out = {}
    names = {'A': 'M36 set A: labels on E8 child-48600 states (M16 pass 1), off-policy for every teacher',
             'B': 'M36 set B: labels on E2-driven states; off-policy for v3-m3'}
    for st in ('A', 'B'):
        for v in OFFPOLICY_VARIANTS:
            if st == 'B' and v == 'e2':
                continue   # on-policy: the reference above
            rec = {}
            for stratum in ('pre_hit', 'uniform'):
                rs = [r for r in rows if r['set'] == st and r['stratum'] == stratum]
                stays = [r for r in rs if is_stay(r['labels'][v])]
                moves = [r for r in rs if not is_stay(r['labels'][v])]
                fs = sum(fatal_while_safe(r['labels'][v], r['safe']) for r in stays)
                fm = sum(fatal_while_safe(r['labels'][v], r['safe']) for r in moves)
                rec[stratum] = {'states': len(rs), 'stay_labels': len(stays), 'stay_labels_fatal_while_safe': fs,
                                'stay_fatal_rate': rate(fs, len(stays)), 'move_labels': len(moves),
                                'move_labels_fatal_while_safe': fm, 'move_fatal_rate': rate(fm, len(moves)),
                                'stay_label_share': rate(len(stays), len(rs))}
            out[f'set_{st}_{v}'] = {'source': names[st], 'variant': v, **rec}
    return out


def compute(root=ROOT):
    inp = Inputs(root)
    per = {sid: student_backfill(inp, sid) for sid in STUDENTS}
    ref = e2_reference(inp)
    u3_ref = ref['estimate']['U3']
    for p in per.values():
        p['gate_v3'] = ia.freeze_gate_v3(p['estimate']['U3'], u3_ref)
    arm = pool_students(per)
    arm['gate_v3'] = ia.freeze_gate_v3(arm['U3'], u3_ref)
    off = offpolicy(inp)
    ok = all(checks_pass(p['checks']) for p in list(per.values()) + [ref])
    return {
        'task': TASK, 'brief': 'claude/taisei-rsi-worker-brief-20261130-d.md',
        'schema': ia.SCHEMA_V3, 'simulator_decisions': 0,
        'definition': {'cells': list(ia.V3_CELLS), 'pre_hit_window_decisions': ol.PRE_HIT_WINDOW, 'pre_hit_anchor': 'hit',
                       'flag': 'gate v2 unjustified-stay rule (stay and E2 max - score[chosen] > 5)',
                       'oracle': 'M25_BESTOF_H120 (K_hold 8, H 120, alive_drop, best-of {E2 teacher, E13 ORACLE-48500 student})',
                       'u_c': 'design-weighted share of sampled stays that are oracle-fatal while >= 1 action is safe',
                       'U3': 'sum_c (N_stay,c / N_vulnerable) * u_c',
                       'interval': 'Wilson 95% per cell (Kish effective n); U3 = weighted sum of cell bounds (conservative); normal delta-method interval also reported',
                       'rule_report_only': f'FAIL if U3 > max({ia.V3_FACTOR} * U3_ref, {ia.V3_FLOOR})'},
        'qa11': {'a': 'U3_ref = E2 on M36 set B only (own states)', 'b': 'set A reported separately as off-policy, not pooled',
                 'c': 'v3-m3 reported off-policy on E2 states, no U3', 'd': 'E2 v2-flagged cells marked empty_by_construction'},
        'students': per, 'students_arm': arm, 'e2_reference': ref, 'U3_ref': u3_ref,
        'offpolicy_label_stats': off, 'all_checks_pass': ok,
        'resolution_note': {
            'zero_event_samples_needed_for_floor': {
                name: {c: zero_event_n_needed(v['share_of_vulnerable']) for c, v in p['estimate']['cells'].items()}
                for name, p in list(per.items()) + [('e2', ref)]},
            'text': 'Samples per cell needed, with 0 fatal stays observed, for that cell alone to bound its U3 '
                    'contribution at or below the 0.005 floor (Wilson 95% upper bound x cell share).'},
        'inputs_sha256': dict(sorted(inp.files.items())),
    }


def _dump(obj):
    return json.dumps(obj, indent=1, sort_keys=True) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('compute', 'recompute'):
        s = sub.add_parser(name)
        s.add_argument('--out-dir', required=True)
    a = p.parse_args(argv)
    out = pathlib.Path(a.out_dir)
    res = _dump(compute())
    if a.cmd == 'compute':
        out.mkdir(parents=True, exist_ok=True)
        if (out / 'result.json').exists():
            sys.exit(f'refusing to overwrite {out / "result.json"}')
        (out / 'result.json').write_text(res)
        print(json.dumps({'U3_ref': json.loads(res)['U3_ref'], 'all_checks_pass': json.loads(res)['all_checks_pass']}))
        return 0
    same = (out / 'result.json').read_text() == res
    print(json.dumps({'recompute_identical': same}))
    return 0 if same else 1


if __name__ == '__main__':
    sys.exit(main())
