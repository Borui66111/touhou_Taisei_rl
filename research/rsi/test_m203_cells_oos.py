#!/usr/bin/env python3
"""Pure tests for M203 (is M199's cell selection a 12-game artefact?).

No game, no native library, no model: every test here is over pure functions and committed JSON. Like test_m199_phase_release.py this module MUST run in its
own process (importing M203 imports M199, M200 and M195, and M195's import rebinds M192's names)."""
from __future__ import annotations

import json
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:                                                                          # the numpy-less validation job: this file reaches m199 -> m195 / m200 -> numpy
    import numpy  # noqa: F401
except ImportError:
    raise unittest.SkipTest('numpy missing')
import m203_cells_oos as m203  # noqa: E402

m199 = m203.m199


class Panel(unittest.TestCase):
    def test_the_panel_is_m195s_36_held_out_starts_and_nothing_else(self):
        self.assertEqual(len(m203.PANEL), 36)
        self.assertEqual(tuple(m203.PANEL), tuple(m199.heldout()))
        self.assertEqual(set(m203.PANEL) & set(m199.fitting()), set())        # DISJOINT from the 12 games the cells were fitted on: that is the whole point
        self.assertEqual(len(set(m203.PANEL) | set(m199.fitting())), 48)      # together they are M195's own committed panel, with nothing new

    def test_every_panel_start_is_in_the_shared_committed_lunatic_panel(self):
        for p, first in m203.PANEL:
            self.assertIn(p, (48500, 48600, 48700))
            self.assertTrue(173192 <= first <= 173282 and (first - 173192) % 6 == 0, (p, first))

    def test_a_shard_is_one_game_and_the_map_does_not_depend_on_what_was_delivered(self):
        self.assertEqual(m203.shard_games(0), [m203.PANEL[0]])
        self.assertEqual(m203.shard_games(35), [m203.PANEL[35]])
        for bad in (-1, 36, 100):
            with self.assertRaises(ValueError):
                m203.shard_games(bad)
        self.assertEqual([m203.shard_games(i)[0] for i in range(36)], list(m203.PANEL))

    def test_the_step_0_game_is_a_fitting_game_so_no_panel_game_is_charged_twice(self):
        _, p, first = m203.ID_GAME
        self.assertNotIn((p, first), set(m203.PANEL))
        self.assertIn((p, first), set(m199.fitting()))


class Reading(unittest.TestCase):
    """The brief's frozen reading, and nothing this file may move."""

    def test_the_bars_are_the_briefs(self):
        self.assertEqual((m203.SHARE_SUPPORTED, m203.SHARE_FALSIFIED), (Fraction(25, 100), Fraction(10, 100)))

    def test_the_share_is_an_exact_fraction_of_the_late_boss_side_hits(self):
        cells = {'s6:midboss:a4': {'stage': 6, 'role': 'midboss', 'attack_index': 4, 'fatal': 5, 'frames': 10_000},
                 's5:boss:a3': {'stage': 5, 'role': 'boss', 'attack_index': 3, 'fatal': 3, 'frames': 10_000},
                 's6:midboss:a11': {'stage': 6, 'role': 'midboss', 'attack_index': 11, 'fatal': 2, 'frames': 10_000},
                 's6:midboss:a9': {'stage': 6, 'role': 'midboss', 'attack_index': 9, 'fatal': 10, 'frames': 10_000},
                 's5:none:a-1': {'stage': 5, 'role': 'none', 'attack_index': -1, 'fatal': 40, 'frames': 10_000},   # NOT boss-side: excluded
                 's3:boss:a1': {'stage': 3, 'role': 'boss', 'attack_index': 1, 'fatal': 40, 'frames': 10_000}}     # NOT a late stage: excluded
        got, tot, share = m203.share_of(cells, ('s6:midboss:a4', 's6:midboss:a11', 's5:boss:a3'))
        self.assertEqual((got, tot), (10, 20))
        self.assertEqual(share, Fraction(1, 2))                               # exact, never a rounded float
        self.assertIsInstance(share, Fraction)

    def test_the_verdict_is_the_frozen_reading_and_a_failed_gate_outranks_the_counts(self):
        self.assertEqual(m203.read_verdict(Fraction(1, 4), 20, True, True), 'SUPPORTED')          # exactly 25 % is SUPPORTED
        self.assertEqual(m203.read_verdict(Fraction(1, 2), 20, True, True), 'SUPPORTED')
        self.assertEqual(m203.read_verdict(Fraction(9, 100), 100, True, True), 'FALSIFIED')
        self.assertEqual(m203.read_verdict(Fraction(1, 10), 100, True, True), 'INDETERMINATE')    # exactly 10 % is NOT falsified
        self.assertEqual(m203.read_verdict(Fraction(20, 100), 100, True, True), 'INDETERMINATE')
        self.assertEqual(m203.read_verdict(Fraction(1, 2), 20, False, True), 'INDETERMINATE')     # a game not digest-equal, whatever the counts say
        self.assertEqual(m203.read_verdict(Fraction(0), 0, True, True), 'INDETERMINATE')          # no late boss-side hit at all
        self.assertEqual(m203.read_verdict(Fraction(1, 2), 20, True, False), 'INCOMPLETE')        # a missing game is never a verdict

    def test_only_boss_side_late_cells_count_towards_the_denominator(self):
        cells = {'s5:none:a-1': {'stage': 5, 'role': 'none', 'attack_index': -1, 'fatal': 7, 'frames': 1},
                 's6:midboss:a-1': {'stage': 6, 'role': 'midboss', 'attack_index': -1, 'fatal': 3, 'frames': 1}}
        self.assertEqual(m203.share_of(cells, ())[1], 0)                      # role 'none' and attack_index -1 are both excluded


class Wiring(unittest.TestCase):
    def test_the_observer_is_m200s_committed_one_and_is_pinned(self):
        self.assertIn('m200_boss_phase.py', m203.PIN)
        import hashlib
        self.assertEqual(hashlib.sha256((HERE / 'm200_boss_phase.py').read_bytes()).hexdigest(), m203.PIN['m200_boss_phase.py'])

    def test_the_target_cells_are_read_fail_closed_from_m199s_own_committed_event(self):
        t, why = m203.target_cells()
        self.assertEqual(len(t or ()), 3, why)
        self.assertEqual(set(t), {'s6:midboss:a4', 's6:midboss:a11', 's5:boss:a3'})
        cp1 = json.loads((m199.OUT_DIR / 'cp1.json').read_text())
        self.assertEqual(sorted(t), sorted(cp1['targets']))                   # the ledger event and the committed cp1.json must agree or nothing is read

    def test_the_cp_charge_is_the_committed_games_own_counts_and_fits_the_cap(self):
        r = m203.cp_exact_committed()
        self.assertEqual(r['games'], 36)
        self.assertTrue(r['inside_phase_cap'], r)
        self.assertLessEqual(r['total'], m203.PHASE_CAP['cp'])
        self.assertEqual(r['total'], sum(r['each'].values()))
        for k, v in r['each'].items():                                        # an open-loop replay cannot charge anything but the committed count
            self.assertLess(v, m203.GAME_WORST, k)

    def test_a_phase_is_incomplete_rather_than_cut(self):
        self.assertTrue(m203.phase_fits(m203.PHASE_CAP['cp'])['ok'])
        self.assertFalse(m203.phase_fits(m203.PHASE_CAP['cp'] + 1)['ok'])

    def test_the_budget_constants_are_the_briefs(self):
        self.assertEqual((m203.BUDGET, m203.TOTAL_HARD_STOP), (4_000_000, 4_600_000))
        self.assertEqual(m203.PHASE_CAP, {'cp': 4_000_000})
        self.assertEqual(m203.CHECKS_LIMIT, m203.GAME_WORST)            # 150,090: the reserve m199.replay_one makes by standing rule 2, +90 on the
        self.assertEqual(m203.CHECKS_LIMIT, 150_090)                    # brief's rounded 0.15M, disclosed; the actual charge is the committed 105,974
        self.assertLessEqual(m203.CHECKS_LIMIT + m203.PHASE_CAP['cp'], m203.TOTAL_HARD_STOP)

    def test_the_runner_entry_and_mode_are_allowed_and_the_job_is_this_tasks(self):
        sys.path.insert(0, str(HERE / 'fanout'))
        import plan
        self.assertIn('research/rsi/m203_cells_oos.py', plan.ALLOWED_ENTRIES)
        self.assertIn('m203-cp', plan.ALLOWED_MODES)
        self.assertEqual(m203.JOB, 'm203-cp-20261225')

    def test_the_gating_and_reporting_lists_are_explicit(self):
        self.assertEqual(len(m203.GATING), 9)
        self.assertTrue(all(isinstance(x, str) for x in m203.REPORTING))

    def test_this_task_plays_nothing_and_claims_no_new_block(self):
        r = m203.seed_scan()
        self.assertTrue(r['no_use'], r)                                       # RULING 2's NO-USE conditions (T-20261128-668)
        self.assertTrue(r['no_use_all_blocks'], r)
        self.assertEqual(m203.SCAN_BLOCKS, m199.SCAN_BLOCKS)                  # lane A's own pipeline block, nothing new
        self.assertNotIn('blocks', r)                                         # the raw per-block integers are deliberately NOT returned: an evidence file that
        self.assertNotIn('no_use_by_block', r)                                # spells a pipeline block in digits becomes a value hit in its own next scan

    def test_no_evidence_file_of_this_task_spells_a_pipeline_block_in_digits(self):
        """Standing rule 6, applied to evidence files and not only to ledger events: this task's own committed records must not carry an integer of any
        pipeline block, or `fec.seed_scan` -- which skips only the SCANNING task's own directories -- reads them as a foreign USE of that block."""
        lo, hi = m203.SCAN_BLOCKS[0]
        for f in sorted(m203.OUT_DIR.rglob('*.json')):
            if 'crashed-attempt0' in f.parts:                                 # the zero-charged crash log is kept unchanged, as the precedent requires
                continue
            t = f.read_text()
            for v in range(int(lo), int(hi) + 1):
                self.assertNotIn(str(v), t, f'{f.name} spells {v}')


if __name__ == '__main__':
    unittest.main()
