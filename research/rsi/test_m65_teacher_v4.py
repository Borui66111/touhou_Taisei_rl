"""Pure tests for research/rsi/m65_teacher_v4.py (no simulator; numpy / torch not needed)."""
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m65_teacher_v4 as m  # noqa: E402


class Criteria(unittest.TestCase):
    def test_normal_verdict_brief_thresholds(self):
        self.assertEqual(m.verdict_normal(12, True, 0), 'SUPPORTED')
        self.assertEqual(m.verdict_normal(16, True, 0), 'SUPPORTED')
        self.assertEqual(m.verdict_normal(11, True, 0), 'INDETERMINATE')
        self.assertEqual(m.verdict_normal(7, True, 0), 'INDETERMINATE')
        self.assertEqual(m.verdict_normal(6, True, 0), 'FALSIFIED')
        self.assertEqual(m.verdict_normal(0, True, 0), 'FALSIFIED')

    def test_normal_incomplete_or_bomb_is_indeterminate(self):
        self.assertEqual(m.verdict_normal(16, False, 0), 'INDETERMINATE')
        self.assertEqual(m.verdict_normal(16, True, 1), 'INDETERMINATE')
        self.assertEqual(m.verdict_normal(0, False, 0), 'INDETERMINATE')

    def test_stage3_verdict_brief_thresholds(self):
        self.assertEqual(m.S3_SUPPORT, 8840.0)
        self.assertEqual(m.S3_FALSIFY, 7735.0)
        self.assertEqual(m.verdict_stage3(8840.0, 0, True, 0), 'SUPPORTED')
        self.assertEqual(m.verdict_stage3(8839.9, 0, True, 0), 'INDETERMINATE')
        self.assertEqual(m.verdict_stage3(7735.0, 1, True, 0), 'INDETERMINATE')
        self.assertEqual(m.verdict_stage3(7734.9, 1, True, 0), 'FALSIFIED')
        self.assertEqual(m.verdict_stage3(5000.0, 2, True, 0), 'SUPPORTED')   # >= 2 clears suffices
        self.assertEqual(m.verdict_stage3(9999.0, 2, False, 0), 'INDETERMINATE')
        self.assertEqual(m.verdict_stage3(9999.0, 2, True, 1), 'INDETERMINATE')

    def test_stage_s_truncation_counts_cap(self):
        self.assertEqual(m.stage_s({'truncated': True, 'alive_frames': 9800}, 10000), 10000.0)
        self.assertEqual(m.stage_s({'truncated': False, 'alive_frames': 7300}, 10000), 7300.0)


class Search(unittest.TestCase):
    def test_choose_best_score_lowest_index_on_tie(self):
        sc = [0.0] * 18
        sc[3] = sc[7] = 5.0
        sc[1] = 9.0
        self.assertEqual(m.choose(sc, [3, 7]), 3)
        self.assertEqual(m.choose(sc, [7, 3]), 3)
        self.assertEqual(m.choose(sc, [1, 3, 7]), 1)
        self.assertIsNone(m.choose(sc, []))

    def test_first_argmax_matches_oracle_lookahead(self):
        import oracle_lookahead as ol
        for sc in ([1, 3, 3, 2], [0.5] * 18, [-1, -2, -0.5, -0.5]):
            self.assertEqual(m.first_argmax(sc), ol.first_argmax(sc))

    def test_targets_order_and_skips(self):
        self.assertEqual(m.K_LIST, (15, 30, 60))
        self.assertEqual(m.targets(100, 0), [(15, 85, None), (30, 70, None), (60, 40, None)])
        self.assertEqual(m.targets(100, 75), [(15, 85, None), (30, None, 'before_floor'), (60, None, 'before_floor')])
        self.assertEqual(m.targets(20, 0), [(15, 5, None), (30, None, 'before_frame0'), (60, None, 'before_frame0')])

    def test_is_safe(self):
        self.assertTrue(m.is_safe({'alive': True, 'death_frame': None}))
        self.assertFalse(m.is_safe({'alive': False, 'death_frame': 40}))
        self.assertTrue(m.is_safe({'alive': False, 'death_frame': None, 'ended_before_horizon_without_hit': True}))
        self.assertFalse(m.is_safe({'alive': False, 'death_frame': None, 'ended_before_horizon_without_hit': False}))

    def test_search_budget_rule(self):
        cap, ceil = 20000, 100000
        self.assertTrue(m.search_allowed(0, 0, cap, ceil, 0))
        self.assertFalse(m.search_allowed(0, 0, cap, ceil, m.BT_CAP))
        self.assertEqual(m.BT_CAP, 60)
        # worst case = charged + 3 x rest + 60 + 3 x (60 + 18 x 128) + cap
        w = 3 * cap + 60 + 3 * m.eval_cost_bound() + cap
        self.assertEqual(m.eval_cost_bound(), 60 + 18 * 128)
        self.assertTrue(m.search_allowed(ceil - w, 0, cap, ceil, 0))
        self.assertFalse(m.search_allowed(ceil - w + 1, 0, cap, ceil, 0))
        self.assertTrue(m.rewind_allowed(0, 5000, 6000, cap, ceil))
        self.assertFalse(m.rewind_allowed(60000, 5000, 6000, cap, ceil))

    def test_stage3_ceiling_allows_search_at_start(self):
        for ph in m.PHASES.values():
            self.assertTrue(m.search_allowed(0, 0, ph['cap'], ph['ceil'], 0))


class Seeds(unittest.TestCase):
    def test_gate_seeds(self):
        self.assertEqual(m.S1N_GATE, list(range(42152, 42168)))
        self.assertEqual(m.S3E_GATE, list(range(42152, 42160)))
        self.assertEqual(m.S3E_REPORT, list(range(42160, 42168)))

    def test_check_seeds_are_outside_every_used_block(self):
        for s in m.CHECK_SEEDS.values():
            self.assertFalse(m.in_used(s), s)
        self.assertTrue(m.in_used(44007))          # M66's replication block is forbidden
        self.assertTrue(m.in_used(43050))

    def test_allowed_seed(self):
        for ph in ('s1n', 's3e'):
            self.assertTrue(m.allowed_seed(ph, m.CHECK_SEEDS[ph], False))
            self.assertFalse(m.allowed_seed(ph, 42153, False))      # gate seeds need the preregistration
            for s in (43000, 43099, 44000, 47000):
                self.assertFalse(m.allowed_seed(ph, s, True), s)
        self.assertTrue(m.allowed_seed('s1n', 42167, True))
        self.assertTrue(m.allowed_seed('s3e', 42167, True))
        self.assertFalse(m.allowed_seed('s1n', 95001, True))


class Replay(unittest.TestCase):
    def v(self, f, alive, deaths=0):
        return {'logical_frame': f, 'player_x': 1.0, 'player_y': 2.0, 'alive': alive, 'deaths': deaths}

    def test_compare_rows(self):
        views = [self.v(1, True), self.v(2, False, 1)]
        rows = [{'post': dict(x)} for x in views]
        self.assertIsNone(m.compare_rows(views, rows))
        rows[1]['post']['deaths'] = 0
        self.assertEqual(m.compare_rows(views, rows)['index'], 1)
        self.assertIn('length', m.compare_rows(views, rows[:1])['reason'])

    def test_hits_of(self):
        vs = [self.v(1, True), self.v(2, False), self.v(3, False), self.v(4, True), self.v(5, False)]
        self.assertEqual(m.hits_of(vs), [1, 4])

    def test_select_fidelity_prefers_early_states(self):
        rows = [{'s': 100}, {'s': 7000}, {'s': 3000}]
        sel = m.select_fidelity(rows, 10, 1)
        self.assertEqual(len(sel), 10)
        self.assertTrue(all(i in (0, 2) for i, _ in sel))
        self.assertEqual(sel, m.select_fidelity(rows, 10, 1))


class Committed(unittest.TestCase):
    """If the committed result exists, its verdicts follow the preregistered rule from its own numbers."""

    def test_committed_verdicts_consistent(self):
        rp = HERE / 'evidence' / 'm65_teacher_v4_20261204' / 'result.json'
        if not rp.exists():
            self.skipTest('no committed result yet')
        r = json.loads(rp.read_text())
        n, s3 = r['components']['normal'], r['components']['stage3']
        self.assertEqual(n['verdict'], m.verdict_normal(n['clears'], n['complete'], n['bombs']))
        self.assertEqual(s3['verdict'], m.verdict_stage3(s3['S8'] if s3['S8'] is not None else 0.0, s3['clears'],
                                                         s3['complete'], s3['bombs']))


if __name__ == '__main__':
    unittest.main()
