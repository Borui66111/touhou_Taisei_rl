#!/usr/bin/env python3
"""Pure tests for M199 (the phase-targeted Bomb release over M195's DBONLY guard).

No game, no native library, no model: every test here is over pure functions and committed JSON. Like test_m195_wg_dbonly.py and
test_m194_hold_threshold.py this module MUST run in its own process (importing M199 imports M200 and M195, and M195's import rebinds M192's names)."""
from __future__ import annotations

import json
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:                                                                          # the numpy-less validation job: this file reaches m195 / m200 -> m192 -> ... -> numpy
    import numpy  # noqa: F401
except ImportError:
    raise unittest.SkipTest('numpy missing')
import m199_phase_release as m199  # noqa: E402

m200, m195, m192 = m199.m200, m199.m195, m199.m192
MIX = m199.MIX


def cell(stage, role, attack, fatal, frames, ptype=3, sid=7):
    return {'stage': stage, 'role': role, 'attack_index': attack, 'fatal': fatal, 'saved': 0, 'frames': frames, 'spell_active_frames': frames,
            'phase_type': ptype, 'phase_type_name': m200.PHASE_TYPE_NAME.get(ptype, str(ptype)), 'spell_id': sid, 'spell': ptype in (3, 4, 5)}


class Pins(unittest.TestCase):
    def test_the_two_pinned_files_are_the_committed_ones(self):
        for f, h in m199.PIN.items():
            self.assertEqual(m199.fec.sha256(HERE / f), h, f)

    def test_this_file_edits_no_pinned_file(self):
        self.assertEqual(m199.PIN['m195_wg_dbonly.py'], '0718da09ed17b0086f65ae699eb01f6262f050ce45ad616e6b9b785ee7d726c4')
        self.assertEqual(m199.PIN['m200_boss_phase.py'], 'b761223b07e253b5e55f1276fccb6fba85cd54b5c1d97ac94117ba69b66d2a9e')

    def test_the_pinned_hold_layer_is_installed_as_ref(self):
        self.assertFalse(m199.switches()['hold1'])
        self.assertEqual(m199.switches(), dict(m199.m176.STACK, hold1=False))


class Panel(unittest.TestCase):
    def test_fitting_and_heldout_partition_the_panel(self):
        f, h, q = m199.fitting(), m199.heldout(), m199.queue()
        self.assertEqual(len(f), 12)
        self.assertEqual(len(h), 36)
        self.assertEqual(len(q), 48)
        self.assertEqual(set(f) | set(h), set(q))
        self.assertEqual(set(f) & set(h), set())

    def test_both_keep_m192_queue_order(self):
        q = m199.queue()
        self.assertEqual(m199.fitting(), [g for g in q if g in set(m199.FITTING)])
        self.assertEqual(m199.heldout(), [g for g in q if g not in set(m199.FITTING)])

    def test_the_fitting_set_is_m200s_committed_per_game(self):
        r = m199.fitting_matches_m200()
        self.assertTrue(r['equal'], r)
        self.assertEqual(r['games'], 12)
        self.assertEqual(r['m200_verdict'], 'SUPPORTED')

    def test_the_fitting_starts_are_the_lowest_four_of_each_lineage(self):
        self.assertEqual(sorted({x for _, x in m199.FITTING}), [173192, 173198, 173204, 173210])
        self.assertEqual(sorted({p for p, _ in m199.FITTING}), sorted(m199.PARENTS))

    def test_shard_map_is_stable_and_bounded(self):
        self.assertEqual(m199.shard_games('cp1', 0), [m199.fitting()[0]])
        self.assertEqual(m199.shard_games('cp2', 35), [m199.heldout()[35]])
        self.assertRaises(ValueError, m199.shard_games, 'cp1', 12)
        self.assertRaises(ValueError, m199.shard_games, 'cp2', 36)
        self.assertRaises(ValueError, m199.shard_games, 'cp2', -1)

    def test_phase_games(self):
        self.assertEqual(m199.phase_games('cp1'), m199.fitting())
        self.assertEqual(m199.phase_games('cp2'), m199.heldout())

    def test_rest_shards_are_the_missing_cp2_games(self):
        have = set(m199.heldout()[:34])
        self.assertEqual(m199.shard_games('rest2', 0, have), [m199.heldout()[34]])
        self.assertEqual(m199.shard_games('rest2', 1, have), [m199.heldout()[35]])
        self.assertRaises(ValueError, m199.shard_games, 'rest2', 2, have)


class Rule(unittest.TestCase):
    def test_rate_is_exact(self):
        self.assertEqual(m199.rate(11, 15009), Fraction(110000, 15009))
        self.assertEqual(m199.rate(3, 0), Fraction(0))
        self.assertNotEqual(m199.rate(1, 3), Fraction(3333, 10000))

    def test_the_restriction_drops_thin_cells(self):
        cells = {'s5:boss:a1': cell(5, 'boss', 1, 2, 9000), 's5:boss:a2': cell(5, 'boss', 2, 3, 4999),
                 's5:boss:a3': cell(5, 'boss', 3, 3, 5000), 's5:none:a-1': cell(5, 'none', -1, 9, 9000),
                 's4:boss:a1': cell(4, 'boss', 1, 9, 9000)}
        self.assertEqual([c['key'] for c in m199.qualifying(cells)], ['s5:boss:a3'])

    def test_ranking_is_by_rate_then_count_then_stage_then_attack(self):
        cells = {'s6:boss:a1': cell(6, 'boss', 1, 10, 10000),      # 10.0
                 's5:boss:a1': cell(5, 'boss', 1, 5, 10000),       # 5.0
                 's5:boss:a2': cell(5, 'boss', 2, 10, 20000),      # 5.0, more raw hits -> ahead of s5:boss:a1
                 's6:boss:a0': cell(6, 'boss', 0, 5, 10000)}       # 5.0, same count as s5:boss:a1 -> lower stage first
        got = [c['key'] for c in m199.qualifying(cells)]
        self.assertEqual(got, ['s6:boss:a1', 's5:boss:a2', 's5:boss:a1', 's6:boss:a0'])

    def test_exact_tie_breaks_on_lower_attack_index(self):
        cells = {'s5:boss:a7': cell(5, 'boss', 7, 4, 10000), 's5:boss:a2': cell(5, 'boss', 2, 4, 10000),
                 's6:boss:a1': cell(6, 'boss', 1, 4, 10000)}
        self.assertEqual([c['key'] for c in m199.qualifying(cells)], ['s5:boss:a2', 's5:boss:a7', 's6:boss:a1'])

    def test_select_targets_takes_the_top_three(self):
        cells = {'s6:boss:a1': cell(6, 'boss', 1, 10, 10000), 's5:boss:a1': cell(5, 'boss', 1, 5, 10000),
                 's5:boss:a2': cell(5, 'boss', 2, 10, 20000), 's6:boss:a0': cell(6, 'boss', 0, 3, 10000)}
        t, ranked, enough = m199.select_targets(cells)
        self.assertTrue(enough)
        self.assertEqual(list(t), ['s6:boss:a1', 's5:boss:a2', 's5:boss:a1'])
        self.assertEqual(len(ranked), 4)

    def test_fewer_than_three_qualify_means_stop(self):
        cells = {'s6:boss:a1': cell(6, 'boss', 1, 10, 10000), 's5:boss:a1': cell(5, 'boss', 1, 5, 10000)}
        t, ranked, enough = m199.select_targets(cells)
        self.assertFalse(enough)
        self.assertEqual(t, ())
        self.assertEqual(len(ranked), 2)

    def test_the_restriction_constants_are_the_briefs(self):
        self.assertEqual((m199.TOP_N, m199.MIN_FATAL, m199.MIN_FRAMES), (3, 3, 5000))
        self.assertEqual(tuple(m199.LATE_STAGES), (5, 6))

    def test_m200s_own_panel_reproduces_the_plumbing_set(self):
        """The plumbing target set of step-0 Part B is the frozen rule applied to M200's committed exposure.json (and is never counted)."""
        rows = json.loads((m199.M200_OUT / 'exposure.json').read_text())['rows']
        cells = {r['cell']: {'stage': r['stage'], 'role': r['role'], 'attack_index': r['attack_index'], 'fatal': r['fatal_hits'], 'saved': r['saved_hits'],
                             'frames': r['frames_over_12_games'], 'spell_active_frames': r['spell_active_frames'], 'phase_type': r['phase_type'],
                             'phase_type_name': r['phase_type_name'], 'spell_id': r['spell_id'], 'spell': r['spell']} for r in rows}
        t, _, enough = m199.select_targets(cells)
        self.assertTrue(enough)
        self.assertEqual(list(t), list(m199.PLUMB_TARGETS))


class ReleaseRule(unittest.TestCase):
    ON = {'active': 1}
    OFF = {'active': 0}

    def test_released_only_inside_a_target_at_stock_two_or_more(self):
        t = ('s6:midboss:a4',)
        self.assertTrue(m199.release_rule(t, True, 2, self.ON, 's6:midboss:a4'))
        self.assertTrue(m199.release_rule(t, True, 6, self.ON, 's6:midboss:a4'))
        self.assertFalse(m199.release_rule(t, True, 1, self.ON, 's6:midboss:a4'))
        self.assertFalse(m199.release_rule(t, True, 0, self.ON, 's6:midboss:a4'))
        self.assertFalse(m199.release_rule(t, True, 3, self.ON, 's6:midboss:a5'))
        self.assertFalse(m199.release_rule(t, True, 3, self.OFF, 's6:midboss:a4'))
        self.assertFalse(m199.release_rule(t, False, 3, self.ON, 's6:midboss:a4'))

    def test_an_empty_target_set_is_exactly_m195s_dbonly(self):
        for stock in range(0, 9):
            for c in ('s6:midboss:a4', 's1:none:a-1'):
                self.assertFalse(m199.release_rule((), True, stock, self.ON, c))

    def test_the_minimum_stock_is_two(self):
        self.assertEqual(m199.MIN_STOCK, 2)


class Cells(unittest.TestCase):
    def test_cell_of_box_uses_m200s_names(self):
        self.assertEqual(m199.cell_of_box(6, {'active': 0, 'phase_index': -1}, -1), 's6:none:a-1')
        self.assertEqual(m199.cell_of_box(6, {'active': 1, 'phase_index': 4}, 0), 's6:midboss:a4')
        self.assertEqual(m199.cell_of_box(5, {'active': 1, 'phase_index': 3}, 1), 's5:boss:a3')
        self.assertEqual(m199.cell_of_box(5, {'active': 1, 'phase_index': 0}, 2), 's5:boss2:a0')

    def test_role_and_key_come_from_the_pinned_m200(self):
        self.assertEqual(m200.role_of(0), 'midboss')
        self.assertEqual(m200.role_of(1), 'boss')
        self.assertEqual(m199.cell_of_box(6, {'active': 1, 'phase_index': 4}, 0), m200.cell_key(6, m200.role_of(0), 4))


class Hold3(unittest.TestCase):
    def rec(self, **kw):
        base = {'task': 'M199', 'stage': 6, 'targets': ['s6:midboss:a4'], 'min_stock': 2, 'decisions': 100,
                'alive_requests': [[10, 'rule', 3, None, None, 0, 's6:midboss:a4', 1, 3, 7],
                                   [20, 'rule', 1, None, None, 0, 's6:midboss:a4', 1, 3, 7],
                                   [30, 'rule', 4, None, None, 0, 's6:midboss:a9', 1, 3, 15]],
                'cancelled': [20, 30], 'released': [10], 'not_alive_requests': [[40, None]], 'runs': [],
                'cell_frames': {}, 'boss_active_decisions': 50, 'runs_seen': 1,
                'box': {'frame_mismatch': 0, 'active_mismatch': 0, 'phase_type_mismatch': 0, 'missing': 0}}
        base.update(kw)
        return base

    PIN = {'arm': 'ref', 'cancelled': [], 'alive_requests': [[10, 'rule', 3, None, None, 0]]}
    BOMBS = [{'step': 10, 'alive': [True, True]}, {'step': 40, 'alive': [False, True]}]

    def test_a_clean_record_passes(self):
        self.assertEqual(m199.check_hold3(self.rec(), ('s6:midboss:a4',), 100, {10, 20, 30}, set(), self.BOMBS, self.PIN), [])

    def test_a_wrong_decision_count_is_a_header_failure(self):
        self.assertIn('header', m199.check_hold3(self.rec(), ('s6:midboss:a4',), 99, {10, 20, 30}, set(), self.BOMBS, self.PIN))

    def test_a_release_that_is_not_the_rule_fails(self):
        r = self.rec(cancelled=[10, 20], released=[30])
        bad = m199.check_hold3(r, ('s6:midboss:a4',), 100, {10, 20, 30}, set(), [{'step': 30, 'alive': [True, True]}], self.PIN)
        self.assertTrue(any('the release is not the rule' in x for x in bad), bad)

    def test_every_alive_request_is_cancelled_or_released_exactly_once(self):
        bad = m199.check_hold3(self.rec(released=[10, 20]), ('s6:midboss:a4',), 100, {10, 20, 30}, set(), self.BOMBS, self.PIN)
        self.assertTrue(any('exactly one of the two' in x for x in bad), bad)

    def test_a_cancelled_request_while_not_alive_fails(self):
        bad = m199.check_hold3(self.rec(cancelled=[20, 30, 40]), ('s6:midboss:a4',), 100, {10, 20, 30}, set(), self.BOMBS, self.PIN)
        self.assertTrue(any('not alive' in x for x in bad), bad)

    def test_executed_while_alive_must_equal_released(self):
        bad = m199.check_hold3(self.rec(), ('s6:midboss:a4',), 100, {10, 20, 30}, set(),
                               [{'step': 10, 'alive': [True, True]}, {'step': 30, 'alive': [True, True]}], self.PIN)
        self.assertIn('executed while alive != released', bad)

    def test_a_box_assertion_counter_is_a_failure(self):
        r = self.rec(box={'frame_mismatch': 1, 'active_mismatch': 0, 'phase_type_mismatch': 0, 'missing': 0})
        self.assertTrue(any('box assertions' in x for x in m199.check_hold3(r, ('s6:midboss:a4',), 100, {10, 20, 30}, set(), self.BOMBS, self.PIN)))

    def test_the_pinned_layer_must_be_ref_with_nothing_cancelled(self):
        bad = m199.check_hold3(self.rec(), ('s6:midboss:a4',), 100, {10, 20, 30}, set(), self.BOMBS, {**self.PIN, 'cancelled': [10]})
        self.assertIn('the pinned hold layer is not REF with nothing cancelled', bad)

    def test_the_pinned_record_logs_exactly_the_released_requests(self):
        bad = m199.check_hold3(self.rec(), ('s6:midboss:a4',), 100, {10, 20, 30}, set(), self.BOMBS, {**self.PIN, 'alive_requests': []})
        self.assertIn('the pinned REF record does not log exactly the released requests', bad)

    def test_a_missing_pinned_record_fails(self):
        self.assertIn('no pinned hold record', m199.check_hold3(self.rec(), ('s6:midboss:a4',), 100, {10, 20, 30}, set(), self.BOMBS, None))

    def test_the_source_must_match_the_episodes_own_records(self):
        self.assertIn('source', m199.check_hold3(self.rec(), ('s6:midboss:a4',), 100, set(), set(), self.BOMBS, self.PIN))


class Mechanism(unittest.TestCase):
    def games(self, released_by_cell):
        return [{'per_stage_release': [{'stage': 6, 'released_by_cell': released_by_cell}]}]

    def test_a_release_outside_the_targets_fails(self):
        r = m199.mechanism_gate(self.games({'s6:midboss:a4': 2, 's6:midboss:a9': 1}), ('s6:midboss:a4',))
        self.assertFalse(r['pass'])
        self.assertEqual(r['released_outside_targets'], {'s6:midboss:a9': 1})

    def test_no_release_at_all_fails(self):
        self.assertFalse(m199.mechanism_gate(self.games({}), ('s6:midboss:a4',))['pass'])

    def test_releases_only_inside_the_targets_pass(self):
        r = m199.mechanism_gate(self.games({'s6:midboss:a4': 3}), ('s6:midboss:a4', 's5:boss:a3'))
        self.assertTrue(r['pass'])
        self.assertEqual(r['releases'], 3)


class Verdict(unittest.TestCase):
    def lineages(self, d=(0, 0, 0)):
        return {p: {MIX: 12 + d[i], 'comparator': 12} for i, p in enumerate(m199.PARENTS)}

    def rule(self, pairs, clears=None, **kw):
        kw = {'all_genuine': True, 'replays_ok': True, 'per_lineage': self.lineages(), 'handover_ok': True, 'guard_ok': True, 'mechanism_ok': True, **kw}
        return m199.final_rule(pairs, clears or {MIX: 36, 'comparator': 36}, kw['all_genuine'], kw['replays_ok'], kw['per_lineage'], kw['handover_ok'],
                              kw['guard_ok'], kw['mechanism_ok'])

    def test_a_clear_win_is_supported(self):
        r = self.rule([(5, 8)] * 36)
        self.assertEqual(r['verdict'], 'SUPPORTED')
        self.assertEqual(r['ratio'], Fraction(5, 8))
        self.assertTrue(r['conditions']['bootstrap_upper'])

    def test_a_loss_is_falsified(self):
        self.assertEqual(self.rule([(9, 8)] * 36)['verdict'], 'FALSIFIED')

    def test_two_clears_lost_is_falsified(self):
        self.assertEqual(self.rule([(5, 8)] * 36, {MIX: 34, 'comparator': 36})['verdict'], 'FALSIFIED')

    def test_one_clear_lost_is_not_supported(self):
        self.assertEqual(self.rule([(5, 8)] * 36, {MIX: 35, 'comparator': 36})['verdict'], 'INDETERMINATE')

    def test_a_ratio_just_above_the_bar_is_indeterminate(self):
        self.assertEqual(self.rule([(94, 100)] * 36)['verdict'], 'INDETERMINATE')

    def test_a_failing_mechanism_gate_is_indeterminate_whatever_the_lives_say(self):
        self.assertEqual(self.rule([(5, 8)] * 36, mechanism_ok=False)['verdict'], 'INDETERMINATE')

    def test_a_failing_guard_gate_is_indeterminate(self):
        self.assertEqual(self.rule([(5, 8)] * 36, guard_ok=False)['verdict'], 'INDETERMINATE')

    def test_a_lineage_losing_two_clears_is_indeterminate(self):
        self.assertEqual(self.rule([(5, 8)] * 36, per_lineage=self.lineages((-2, 1, 1)))['verdict'], 'INDETERMINATE')

    def test_a_lineage_losing_one_clear_still_passes_the_guard(self):
        self.assertTrue(self.rule([(5, 8)] * 36, per_lineage=self.lineages((-1, 0, 1)))['conditions']['lineage_guard'])

    def test_the_wrong_number_of_pairs_cannot_be_supported(self):
        self.assertEqual(self.rule([(5, 8)] * 35)['verdict'], 'INDETERMINATE')

    def test_the_bars_are_the_briefs(self):
        self.assertEqual((m199.MAX_RATIO, m199.MAX_UPPER, m199.MIN_D, m199.GUARD_LOSS), (Fraction(93, 100), Fraction(1), 0, 1))
        self.assertEqual((m199.FALS_RATIO, m199.FALS_D), (Fraction(1), -2))

    def test_the_bootstrap_is_m176s_pinned_one(self):
        up, lo = m199.m176.bootstrap_upper([(5, 8)] * 36)
        self.assertEqual([float(lo), float(up)], self.rule([(5, 8)] * 36)['bootstrap95'])


class Budget(unittest.TestCase):
    def test_the_worst_case_fits_inside_the_hard_stop(self):
        r = m199.fits(450_000)
        self.assertTrue(r['ok'], r)
        self.assertEqual(r['stop_each'], 150_090)
        self.assertLessEqual(r['total_if_all_stop'], m199.TOTAL_HARD_STOP)

    def test_a_phase_is_incomplete_rather_than_cut(self):
        self.assertTrue(m199.phase_fits('cp2', 4_600_000)['ok'])
        self.assertFalse(m199.phase_fits('cp2', 4_600_001)['ok'])
        self.assertTrue(m199.phase_fits('cp1', 1_277_000)['ok'])

    def test_the_budget_constants_are_the_briefs(self):
        # Supervisor RULING 1 (brief 20261225-c, quoted verbatim in the amendment event T-20261128-668): the step-0 allowance is corrected to 700,000 (Part B's
        # own limit 320,000 -> 600,000) because Part B charges its pipeline game AND its pipeline replay, which is why M195's own step-0 allowance was 600,000
        # for the same two pieces of work; 700,000 is that precedent plus the one charged failure. The HARD STOP IS NOT RAISED and the PHASE CAPS gate.
        self.assertEqual((m199.BUDGET, m199.TOTAL_HARD_STOP), (6_500_000, 7_500_000))
        self.assertEqual((m199.CHECKS_A_LIMIT, m199.CHECKS_B_LIMIT, m199.CHECKS_LIMIT), (250_000, 600_000, 700_000))
        self.assertLessEqual(m199.CHECKS_A_LIMIT + m199.CHECKS_B_LIMIT, m199.CHECKS_LIMIT + 150_000)
        self.assertEqual(m199.PHASE_CAP, {'cp1': 1_450_000, 'cp2': 4_600_000})

    def test_the_phase_caps_bound_the_realistic_maximum_inside_the_hard_stop(self):
        # 676,104 (step 0 after the Part B re-run) + 1,277,000 (CP1, charged) + 4,600,000 (the CP2 cap) + 150,090 (the replay reserve) = 6,703,194.
        self.assertLessEqual(676_104 + m199.CP1_EXACT + m199.PHASE_CAP['cp2'] + m199.REPLAY_RESERVE, m199.TOTAL_HARD_STOP)
        self.assertFalse(m199.fits(676_104)['ok'])            # the all-36-stopped hypothetical does NOT fit, and is REPORT-only under RULING 1
        self.assertTrue(m199.phase_fits('cp2', m199.PHASE_CAP['cp2'])['ok'])

    def test_cp1s_exact_charge_is_the_committed_games_own_counts(self):
        r = m199.cp1_exact_committed()
        self.assertTrue(r['equal'], r)
        self.assertTrue(r['inside_cp1_cap'], r)
        self.assertEqual(r['total'], m199.CP1_EXACT)
        self.assertEqual(len(r['per_game']), 12)

    def test_the_caps_sum_inside_the_soft_budget(self):
        self.assertLessEqual(450_000 + m199.PHASE_CAP['cp1'] + m199.PHASE_CAP['cp2'] + m199.REPLAY_RESERVE, m199.TOTAL_HARD_STOP)


class Gates(unittest.TestCase):
    def plan(self, cells, eid='T-1'):
        return {'event_id': eid, 'kind': 'experiment_plan', 'intervention': f'{m199.CELLS_MARK} (lane A)', 'metrics': {'target_cells': list(cells)}}

    def test_only_the_first_target_cells_event_counts(self):
        evs = [self.plan(['a'], 'T-1'), self.plan(['b'], 'T-2')]
        self.assertEqual(m199.cells_event(evs)['event_id'], 'T-1')

    def test_no_event_means_no_counted_target_set(self):
        self.assertEqual(m199.counted_targets([])[0], None)

    def test_the_ledger_and_the_committed_cp1_must_agree(self):
        import tempfile
        d = pathlib.Path(tempfile.mkdtemp())
        (d / 'cp1.json').write_text(json.dumps({'verdict': 'PASS', 'targets': ['x', 'y', 'z']}))
        self.assertEqual(m199.counted_targets([self.plan(['x', 'y', 'z'])], d)[0], ('x', 'y', 'z'))
        self.assertEqual(m199.counted_targets([self.plan(['x', 'y'])], d)[0], None)
        (d / 'cp1.json').write_text(json.dumps({'verdict': 'MISS', 'targets': ['x', 'y', 'z']}))
        self.assertEqual(m199.counted_targets([self.plan(['x', 'y', 'z'])], d)[0], None)

    def test_seed_allowed_refuses_a_fitting_start_and_every_sealed_or_dev_seed(self):
        class A:
            arm, dev, identity, check = m199.BOMB, False, False, False
            cand, stage, difficulty, seed = m199.cand(48500, MIX), 1, 4, 173192
        self.assertFalse(m199.seed_allowed(A(), []))                           # a fitting start is never played by this task
        b = A()
        b.seed = 43000
        self.assertFalse(m199.seed_allowed(b, []))
        c = A()
        c.dev = True
        self.assertFalse(m199.seed_allowed(c, []))

    def test_seed_allowed_takes_the_pipeline_start_only_with_check(self):
        class A:
            arm, dev, identity, check = m199.BOMB, False, False, True
            cand, stage, difficulty, seed = m199.cand(48600, MIX), 1, 4, 190724
        self.assertTrue(m199.seed_allowed(A(), []))
        b = A()
        b.seed = 190730
        self.assertFalse(m199.seed_allowed(b, []))
        c = A()
        c.cand = m199.cand(48500, MIX)
        self.assertFalse(m199.seed_allowed(c, []))

    def test_a_counted_game_needs_the_preregistration_and_the_cells_event(self):
        class A:
            arm, dev, identity, check = m199.BOMB, False, False, False
            cand, stage, difficulty, seed = m199.cand(48600, MIX), 1, 4, 173216
        self.assertIn((48600, 173216), set(m199.heldout()))
        self.assertFalse(m199.seed_allowed(A(), []))                           # no preregistration, no cells event
        evs = [{'event_id': 'T-0', 'kind': 'experiment_plan', 'intervention': m199.PREREG_MARK, 'metrics': {}}, self.plan(['a', 'b', 'c'])]
        self.assertTrue(m199.seed_allowed(A(), evs))

    def test_the_switch_is_m195s(self):
        self.assertEqual([m199.child_of(MIX, k) for k in sorted(m199.CAPS)], [m199.MOVE] * 5 + [m199.SAFE])
        self.assertEqual(m199.child_of(m199.IDREL, 6), m199.SAFE)

    def test_the_candidate_prefix_is_this_tasks_own(self):
        self.assertEqual(m199.PREFIX[MIX], 'm199_wgdbt_of_')
        self.assertEqual(m199.cand(48500, MIX), 'm199_wgdbt_of_48500')
        self.assertEqual(m199.who_of('m199_wgdbt_of_48500'), MIX)

    def test_m195s_own_names_come_back_inside_as_m195(self):
        with m199.as_m195():
            self.assertEqual(m192.PREFIX[MIX], 'm195_wgdb_of_')
            self.assertEqual(m192.TASK_ID, 'M195')
        self.assertEqual(m192.PREFIX[MIX], 'm199_wgdbt_of_')
        self.assertEqual(m192.TASK_ID, 'M199')


class Comparator(unittest.TestCase):
    def test_m195s_committed_result_is_the_verified_one(self):
        r = m199.m195_result()
        self.assertEqual(r['verdict'], 'SUPPORTED')
        self.assertEqual(r['lives_lost'][MIX], 281)
        self.assertEqual(r['clears'][MIX], 48)

    def test_every_held_out_comparator_game_is_committed_and_verifies(self):
        man = m199.m195_manifest()
        for p, x in m199.heldout()[:6] + m199.fitting()[:2]:
            self.assertTrue(m199.m195_manifest_ok(p, x, man)['pass'], f'{p}_{x}')

    def test_the_committed_games_carry_the_per_stage_models_the_switch_names(self):
        self.assertTrue(m199.stage_models(*m199.fitting()[0])['pass'])

    def test_the_comparator_is_never_replayed(self):
        src = (HERE / 'm199_phase_release.py').read_text()
        self.assertNotIn("m195_reference(want)\n    for", src)
        self.assertIn('Never replayed, never re-run', src)


class Wiring(unittest.TestCase):
    def test_the_runner_entries_and_jobs_line_up(self):
        self.assertEqual(sorted(m199.JOBS), ['cp1', 'cp2', 'rest2'])
        self.assertEqual(sorted(m199.CP), sorted(m199.JOBS))
        for k, v in m199.JOBS.items():
            self.assertTrue(v.startswith('m199-'), v)

    def test_the_plumbing_target_set_is_not_the_counted_one(self):
        src = (HERE / 'm199_phase_release.py').read_text()
        self.assertIn("if a.check:\n        _TARGETS['t'] = tuple(PLUMB_TARGETS)", src)
        self.assertIn('counted_targets()', src)

    def test_the_runner_builds_the_whole_game_library(self):
        src = (HERE / 'm199_phase_release.py').read_text()
        body = src.split('def cmd_runner', 1)[1].split('\ndef cmd_stops', 1)[0]
        self.assertEqual(body.count('g61.game_library(a)'), 2)                 # CP1's replays and CP2's games (M198's pinned lesson)
        self.assertNotIn('--library\', a.library', body)

    def test_play_stage_calls_m192s_stage_and_not_m195s(self):
        """The one defect this task found in itself: M195's play_stage installs M194's DBONLY guard on the same pinned call, it nests BELOW this file's
        guard and cancels every alive request before the release rule can look at it."""
        src = (HERE / 'm199_phase_release.py').read_text()
        body = src.split('def play_stage', 1)[1].split('\ndef seed_allowed', 1)[0]
        self.assertIn('_M192_PLAY(argv, row, sw)', body)
        self.assertNotIn('_M195_PLAY(argv, row, sw)', body)
        self.assertIs(m199._M192_PLAY, m195._M192_PLAY)
        self.assertIsNot(m199._M192_PLAY, m199._M195_PLAY)

    def test_only_this_files_guard_is_installed_on_the_pinned_call(self):
        """After this file's wrapper and the pinned full_stack.install, the Bomb-guard chain carries ReleaseGuard and NOT M194's ThresholdGuard."""
        import tempfile
        import m93_shield_sweep  # noqa: F401  (install_comb looks it up in sys.modules, as the real stage child has it imported)
        m199.m112.apply(m199.g61.ROWS[0], 'cp1')
        pre = str(pathlib.Path(tempfile.mkdtemp()) / 'pre')
        m199.install_hold_wrapper(('s6:midboss:a4',), 6)
        m199.g61.full.install(6, pre, **m199.switches())
        names = [c.__name__ for c in m199.tsb.BombGuard.__mro__]
        self.assertIn('ReleaseGuard', names)
        self.assertNotIn('ThresholdGuard', names)
        cls = m199.tsb.make_bomb_env(m199.m195.m192.m190.m82.torch_ppo.TaiseiEnv if False else __import__('native_rl.torch_ppo', fromlist=['x']).TaiseiEnv,
                                     m199.tsb.BombState(enabled=True), pre + '.bomb.json')
        self.assertIn('ReleaseRecordEnv', [c.__name__ for c in cls.__mro__])
        self.assertEqual(next(c.__name__ for c in cls.__mro__ if '_observe' in c.__dict__), 'ReleaseRecordEnv')

    def test_the_gating_and_reporting_lists_are_explicit(self):
        self.assertEqual(len(m199.GATING), 9)
        self.assertEqual(len(m199.CP1_GATING), 6)
        self.assertTrue(all(isinstance(x, str) for x in m199.REPORTING))

    def test_the_seed_scan_claims_only_this_lanes_pipelines(self):
        self.assertEqual(m199.SCAN_BLOCKS, ((190724, 190729),))
        r = m199.seed_scan()
        b = r['blocks']['190724-190729']
        # NOBODY HAS PLAYED THESE SEEDS: no evidence or results file carries one as a seed value, no ledger event carries one under a seed key, and the block
        # does not overlap a used range. The aggregate `free` additionally goes false on a ledger TEXT hit, and since lane B's M202 preregistration
        # (T-20261128-667) quotes "lane A holds 190724-190729" the aggregate now flags that reservation note -- which is a mention, not a use. Under supervisor
        # RULING 2 (brief 20261225-c, quoted in T-20261128-668) a8_seed_scan gates on these NO-USE conditions and REPORTS the aggregate beside them; the shared
        # fec.seed_scan is deliberately NOT changed.
        self.assertEqual(b['n_block_value_hits'], 0, b)
        self.assertEqual(b['ledger_seed_key_hits'], [], b)
        self.assertEqual(b['used_overlaps'], [], b)
        self.assertTrue(b['in_lane_block'], b)
        self.assertTrue(all(int(e[1]) in range(190724, 190730) for e in b['ledger_text_hits']), b)
        self.assertEqual(len(r['fitting']), 12)
        self.assertEqual(len(r['heldout']), 36)
        self.assertTrue(r['no_use'], r['no_use_by_block'])
        self.assertIn('free_is_report_only', r)

    def test_block_no_use_is_the_five_conditions_and_nothing_weaker(self):
        ok = {'block': [190724, 190729], 'n_block_value_hits': 0, 'ledger_seed_key_hits': [], 'used_overlaps': [], 'in_lane_block': True,
              'ledger_text_hits': [['T-20261128-667', 190724], ['T-20261128-667', 190729]]}
        self.assertTrue(m199.block_no_use(ok))                                  # a foreign event's PROSE mention of this lane's own block: excused
        for bad in ({'n_block_value_hits': 1}, {'ledger_seed_key_hits': [['T-x', 190725]]}, {'used_overlaps': [[190724, 190729]]}, {'in_lane_block': False},
                    {'ledger_text_hits': [['T-x', 190730]]}):
            self.assertFalse(m199.block_no_use({**ok, **bad}), bad)             # a PLAYED or CLAIMED seed, an overlap or a foreign block still gates


if __name__ == '__main__':
    unittest.main()
