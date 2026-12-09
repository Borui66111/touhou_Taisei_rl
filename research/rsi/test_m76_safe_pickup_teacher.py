"""Tests for research/rsi/m76_safe_pickup_teacher.py (no simulator, no torch): the T76 label rule, fork-outcome rule,
CP1 / CP2 checkpoint rules incl. the G7 'unambiguous' margins, seeds (lane B block, lane A excluded), the fidelity
selection, the known-hit state chosen from M74's committed T_B episodes, pins and the continuation binding."""
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m76_safe_pickup_teacher as m  # noqa: E402
import m74_gate_teacher as m74  # noqa: E402
import oracle_lookahead as ol  # noqa: E402


class Pins(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(m.pins_ok(), {k: True for k in m.pins_ok()})

    def test_constants(self):
        self.assertEqual(m.TASK_ID, 'M76')
        self.assertEqual((m.VETO_H, m.HIT_RULE, m.TB), (60, 'alive_drop', 'tb'))
        self.assertEqual(m74.VARIANTS[m.TB], .048)
        self.assertEqual(m.TEACHER_SEEDS, list(range(110000, 110012)))
        self.assertEqual(m.CHECK_SEEDS, [110500])
        self.assertEqual((m.CP1_LINE, m.CP1_HARD_STOP, m.CP2_HARD_STOP, m.CP3_HARD_STOP, m.TOTAL_BUDGET),
                         (2_500_000, 2_750_000, 10_000_000, 2_000_000, 15_000_000))
        self.assertLessEqual(m.CP1_HARD_STOP + m.CP2_HARD_STOP + m.CP3_HARD_STOP + 250_000, m.TOTAL_BUDGET)
        self.assertEqual((m.CP2_MIN_PICKUPS, m.CP2_MIN_CLEARS, m.CP2_MAX_DEATHS), (14541, 11, 9))

    def test_bind_swaps_only_the_continuation(self):
        orig_fork = ol.fork_lookahead
        m.bind()
        self.assertIs(ol.continuation, m.t76_continuation)
        self.assertIs(ol.fork_lookahead, orig_fork)
        self.assertEqual(m74._BOUND['variant'], 'tb')


class Rules(unittest.TestCase):
    def test_label_rule(self):
        self.assertEqual(m.t76_rule(4, 4, None), 4)
        self.assertEqual(m.t76_rule(4, 4, True), 4)
        self.assertEqual(m.t76_rule(5, 3, False), 5)
        self.assertEqual(m.t76_rule(5, 3, True), 3)
        with self.assertRaises(ValueError):
            m.t76_rule(5, 3, None)

    def test_outcome_hit(self):
        self.assertTrue(m.outcome_hit({'death_frame': 1, 'frames': 1}))
        self.assertFalse(m.outcome_hit({'death_frame': None, 'frames': 60}))
        self.assertFalse(m.outcome_hit({'death_frame': None, 'frames': 12}))   # episode ended (clear) without a hit

    def _t(self, pickups, clears, deaths, above, alive=100000):
        return {'pickups': pickups, 'clears': clears, 'deaths': deaths, 'alive_above_poc': above, 'alive': alive}

    def test_cp1(self):
        v = self._t(10000, 12, 4, 0)
        self.assertTrue(m.cp1_pass(self._t(13000, 11, 8, 3000), v)['pass'])
        self.assertFalse(m.cp1_pass(self._t(12999, 12, 0, 9000), v)['pass'])           # 1.30x exactly needed
        self.assertFalse(m.cp1_pass(self._t(14000, 10, 0, 9000), v)['pass'])           # clears < 11
        self.assertFalse(m.cp1_pass(self._t(14000, 12, 9, 9000), v)['pass'])           # deaths > v3-m3 + 4
        self.assertFalse(m.cp1_pass(self._t(14000, 12, 0, 2999), v)['pass'])           # share < 3 %
        r = m.cp1_pass(self._t(13000, 11, 8, 3000), v)
        self.assertTrue(r['pass'])
        self.assertFalse(r['unambiguous_pass'])                                         # every condition at its edge
        r = m.cp1_pass(self._t(13260, 12, 7, 3060), v)                                 # exactly +2 % -> not > 2 %
        self.assertEqual(r['unambiguous_by_condition'],
                         {'pickups': False, 'clears': True, 'deaths': True, 'above_share': False})
        self.assertTrue(m.cp1_pass(self._t(13261, 12, 7, 3061), v)['unambiguous_pass'])
        self.assertFalse(m.cp1_pass(self._t(13261, 12, 8, 3061), v)['unambiguous_pass'])  # deaths at the limit

    def test_cp2(self):
        self.assertTrue(m.cp2_pass(14541, 11, 9)['pass'])
        self.assertFalse(m.cp2_pass(14540, 12, 0)['pass'])
        self.assertFalse(m.cp2_pass(20000, 10, 0)['pass'])
        self.assertFalse(m.cp2_pass(20000, 12, 10)['pass'])

    def test_projection(self):
        p = m.lookahead_projection({'frames': 11534, 'lookahead_frames': 155850})
        self.assertEqual(p['t76_12_episodes'], 12 * 167384)
        self.assertLessEqual(p['t76_12_episodes'] + p['v3m3_12_episodes_worst'], m.CP1_LINE)


class Seeds(unittest.TestCase):
    def test_lane_b_only(self):
        for s in m.TEACHER_SEEDS + m.CHECK_SEEDS:
            self.assertTrue(m.LANE_B[0] <= s <= m.LANE_B[1])
            self.assertTrue(m.TEACHER_BLOCK[0] <= s <= m.TEACHER_BLOCK[1])
        self.assertFalse(set(m.CHECK_SEEDS) & set(m.TEACHER_SEEDS))
        self.assertFalse(m74.overlaps(m.TEACHER_BLOCK, m.LANE_A))
        self.assertIn(m.LANE_A, m.used_ranges())
        self.assertIn(m74.TEACHER_BLOCK, m.used_ranges())
        for u in m.used_ranges():
            self.assertFalse(m74.overlaps(m.TEACHER_BLOCK, u), u)

    def test_allowed(self):
        self.assertTrue(m.allowed_seed('cp1', 110000))
        self.assertTrue(m.allowed_seed('cp1', 110011))
        self.assertFalse(m.allowed_seed('cp1', 110012))
        self.assertFalse(m.allowed_seed('cp1', 110500))
        self.assertTrue(m.allowed_seed('check', 110500))
        for s in (43000, 43099, 42152, 104000, 109999, 103000):
            self.assertFalse(m.allowed_seed('cp1', s))
            self.assertFalse(m.allowed_seed('check', s))


class Fidelity(unittest.TestCase):
    def test_select(self):
        forks = [[i, 1, 2, int(i % 7 == 0), None, 60, 'x', 'y', 1] for i in range(100)]
        a = m.select_fidelity(forks)
        self.assertEqual(a, m.select_fidelity(forks))
        self.assertEqual(len(a), 20)
        self.assertEqual(sum(1 for i in a if i % 7 == 0), 10)
        self.assertEqual(a, sorted(a))

    def test_known_hit_state(self):
        k = m.known_hit_state()
        self.assertEqual(k, {'source': 'evidence/m74_gate_teacher_20261206/cp1/tb/s1_103000.trace.jsonl.gz',
                             'seed': 103000, 'i': 4495, 'hit_decision': 4525, 'expected_child_hit_step': 31,
                             'a_tb': 0, 'a_v3m3': 16})


class Evidence(unittest.TestCase):
    def test_checks_committed(self):
        q = m.OUT_DIR / 'checks' / 'checks.json'
        if not q.exists():
            self.skipTest('checks not committed yet')
        c = json.loads(q.read_text())
        self.assertTrue(c['all_pass'])
        self.assertTrue(c['veto_test']['pass'])
        self.assertEqual(c['fidelity']['matches'], c['fidelity']['n'])
        self.assertGreaterEqual(c['fidelity']['n'], m.FIDELITY_MIN)
        self.assertTrue(c['seed_scan']['free'])


if __name__ == '__main__':
    unittest.main()
