"""Tests for research/rsi/m97_s3_clear_confirm.py (pure parts; no simulator, no torch)."""
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m97_s3_clear_confirm as m  # noqa: E402


def _ep(cleared=True, frames=17000, bombs=0, diff=(1,)):
    return {'report': {'cleared': cleared, 'frames': frames}, 'bombs': bombs, 'difficulty_values': list(diff)}


def _obs(status=2, stage_clear=1, game_over=0, practice=0, cont=0, bombs=0, stock=True):
    return {'final': {'episode_status': status, 'stage_clear': stage_clear, 'game_over': game_over,
                      'practice_mode': practice, 'continues_used': cont, 'bombs_used': bombs},
            'config_stock': stock}


class Constants(unittest.TestCase):
    def test_seeds_and_lanes(self):
        self.assertEqual(m.SEEDS, list(range(124000, 124032)))
        self.assertEqual(len(m.SEEDS) * len(m.PARENTS), 96)
        self.assertTrue(m.LANE_B[0] <= m.SCAN_BLOCK[0] and m.SCAN_BLOCK[1] <= m.LANE_B[1])
        self.assertTrue(m.SCAN_BLOCK[0] <= m.CHECK_SEED <= m.SCAN_BLOCK[1] and m.CHECK_SEED not in m.SEEDS)
        for s in m.SEEDS + [m.CHECK_SEED]:
            self.assertFalse(42152 <= s <= 42167 or 43000 <= s <= 43099 or 104000 <= s <= 109999
                             or 130000 <= s <= 139999 or 120000 <= s <= 123299)
        self.assertEqual((m.ARM, m.STAGE, m.EASY), ('s30', 3, 1))
        self.assertEqual(m.CANDS, ['m75_arm_of_48500', 'm75_arm_of_48600', 'm75_arm_of_48700'])

    def test_budget(self):
        self.assertGreaterEqual(m.JOB_HARD_STOP, 32 * m.EP_WORST)
        self.assertLessEqual(3 * m.JOB_HARD_STOP + m.CHECKS_LIMIT + m.REPLAY_LIMIT, m.TOTAL_HARD_STOP)
        self.assertEqual((m.BUDGET, m.TOTAL_HARD_STOP), (1_800_000, 2_300_000))


class Genuine(unittest.TestCase):
    def test_genuine(self):
        self.assertEqual(m.genuine_clear(_ep(), _obs()), (True, []))

    def test_each_failure(self):
        cases = {'status_won': ({}, {'status': 3}), 'stage_clear_flag': ({}, {'stage_clear': 0}),
                 'no_game_over': ({}, {'game_over': 1}), 'before_cap': ({'frames': 20000}, {}),
                 'not_practice': ({}, {'practice': 1}), 'no_continues': ({}, {'cont': 1}),
                 'no_bombs': ({'bombs': 1}, {}), 'difficulty_easy': ({'diff': (1, 2)}, {}),
                 'stock_config': ({}, {'stock': False}), 'report_cleared': ({'cleared': False}, {})}
        for key, (ek, ok) in cases.items():
            g, f = m.genuine_clear(_ep(**ek), _obs(**ok))
            self.assertFalse(g, key)
            self.assertIn(key, f)

    def test_missing_observer_is_not_genuine(self):
        self.assertFalse(m.genuine_clear(_ep(), {})[0])


class Verdict(unittest.TestCase):
    def _v(self, g=12, rep=None, lin=None, bombs=0, replay=True, n=96):
        lin = lin or {'48500': g - 1, '48600': 1, '48700': 0}
        return m.verdict(n, g if rep is None else rep, g, lin, bombs, replay)['verdict']

    def test_supported_boundary(self):
        self.assertEqual(self._v(12), 'SUPPORTED')
        self.assertEqual(self._v(11), 'INDETERMINATE')

    def test_lineages(self):
        self.assertEqual(self._v(12, lin={'48500': 12, '48600': 0, '48700': 0}), 'INDETERMINATE')

    def test_bombs_replay_genuine_episodes(self):
        self.assertEqual(self._v(12, bombs=1), 'INDETERMINATE')
        self.assertEqual(self._v(12, replay=False), 'INDETERMINATE')
        self.assertEqual(self._v(12, rep=13), 'INDETERMINATE')        # a reported clear failed the genuine check
        self.assertEqual(self._v(12, n=95), 'INDETERMINATE')

    def test_falsified(self):
        self.assertEqual(self._v(3, lin={'48500': 2, '48600': 1, '48700': 0}), 'FALSIFIED')
        self.assertEqual(self._v(4, lin={'48500': 3, '48600': 1, '48700': 0}), 'INDETERMINATE')
        self.assertEqual(self._v(0, lin={'48500': 0, '48600': 0, '48700': 0}), 'FALSIFIED')

    def test_lowest_clear(self):
        eps = [('m75_arm_of_48700', 124003, True), ('m75_arm_of_48500', 124003, True),
               ('m75_arm_of_48600', 124001, False), ('m75_arm_of_48600', 124010, True)]
        self.assertEqual(m.lowest_clear(eps), (124003, 48500))
        self.assertIsNone(m.lowest_clear([('m75_arm_of_48500', 124000, False)]))


class Gate(unittest.TestCase):
    def test_specs(self):
        s = m.run_specs(48600)
        self.assertEqual(len(s), 32)
        self.assertTrue(all(x[1] == 'm75_arm_of_48600' and x[2:4] == (3, 1) and x[5] == 's30' and not x[6] for x in s))

    def test_seed_gate_rejects(self):
        class A:
            seed, arm, cand, dev, identity, check, stage, difficulty = 124000, 's30', 'm75_arm_of_48500', False, \
                False, False, 3, 1
        a = A()
        for k, v in (('arm', 's30f'), ('cand', 'x'), ('dev', True), ('stage', 1), ('difficulty', 3)):
            b = A()
            setattr(b, k, v)
            self.assertFalse(m.seed_allowed(b), k)
        b = A()
        b.seed = 124040
        self.assertFalse(m.seed_allowed(b))
        b.seed, b.check = m.CHECK_SEED, True
        self.assertTrue(m.seed_allowed(b))
        self.assertEqual(m.seed_allowed(a), m.prereg_id() is not None)

    def test_job_specs_valid(self):
        sys.path.insert(0, str(HERE / 'fanout'))
        import plan
        self.assertIn('research/rsi/m97_s3_clear_confirm.py', plan.ALLOWED_ENTRIES)
        self.assertIn('m97-run', plan.ALLOWED_MODES)
        for f in sorted((HERE / 'fanout' / 'jobs').glob('m97-*.json')):
            spec = json.loads(f.read_text())
            self.assertEqual(plan.validate(spec), [], f.name)


if __name__ == '__main__':
    unittest.main()
