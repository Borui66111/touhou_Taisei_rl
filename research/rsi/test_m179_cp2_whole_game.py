"""Pure tests for M179's CP2 whole-game driver (m179_cp2_whole_game.py); no simulator, no game."""
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "my_test"))
try:
    import numpy as np  # noqa: F401
except ImportError:
    raise unittest.SkipTest("numpy missing")
import m179_cp2_whole_game as d  # noqa: E402

g77 = d.g77


def setUpModule():
    d.rebind()                                                                  # CI discovers all test_m179_* files in one process


PRE = {'kind': 'experiment_plan', 'intervention': 'M179 preregistration ...', 'event_id': 'T-1', 'status': 'running'}
CP1 = {'kind': 'measurement', 'intervention': 'M179 CP1 ...', 'status': 'succeeded', 'metrics': {'checkpoint': 'CP1', 'cp1_unambiguous': True, 'verdict': 'SUPPORTED'}}


class CP2(unittest.TestCase):
    def test_design(self):
        self.assertEqual((d.FIRST[0], d.FIRST[-1] + 5, len(d.FIRST), len(g77.run_specs())), (182680, 182775, 16, 48))
        self.assertEqual({x for _, x in g77.run_specs()}, set(d.FIRST))
        self.assertEqual((g77.MIN_GAMES, g77.TOTAL_HARD_STOP), (5, 18_000_000))
        self.assertEqual(g77.rule(5, True, True)['verdict'], 'SUPPORTED')         # printed as SHOWN
        self.assertEqual(g77.rule(4, True, True)['verdict'], 'NOT_SHOWN')

    def test_gate(self):
        a = d.late(48600)
        self.assertFalse(d.cp1_passed([PRE]))
        self.assertFalse(d.cp1_passed([PRE, dict(CP1, metrics=dict(CP1['metrics'], verdict='INDETERMINATE'))]))
        self.assertFalse(d.seed_allowed(a, 's1e', 182680, 'run', events=[PRE]))
        self.assertTrue(d.seed_allowed(a, 's1e', 182680, 'run', events=[PRE, CP1]))
        self.assertTrue(d.seed_allowed(a, 's6e', 182685, 'run', events=[PRE, CP1]))
        self.assertFalse(d.seed_allowed(a, 's6e', 182684, 'run', events=[PRE, CP1]))
        self.assertFalse(d.seed_allowed('m169_safe215_of_48600', 's1e', 182680, 'run', events=[PRE, CP1]))
        self.assertTrue(d.seed_allowed(a, 's2e', 187591, 'pipeline'))
        self.assertTrue(d.seed_allowed('m169_safe215_of_48600', 's2e', 175471, 'pipeline'))
        self.assertFalse(d.seed_allowed(a, 's2e', 175471, 'pipeline'))
        self.assertFalse(d.seed_allowed(a, 's1e', 43000, 'pipeline'))

    def test_models_and_names(self):
        self.assertEqual(d.committed_model_sha('m169_safe215_of_48600'), '2f979091805f8115c0b32dfa3b0696eae4b6cc2f3b41766abb54ba39c3e75b4e')
        if not d.training_passed():
            self.assertIsNone(d.committed_model_sha(d.late(48600)))
        self.assertEqual((d.ev.TASK_ID, d.ev63.ME, g77.cand(48500)), ('M179', d.ME, 'm179_late251_of_48500'))

    def test_same_game(self):
        t = d.M177_OUT / 'checks' / 'pipeline'
        r = d.same_game(t, t, 'm169_safe215_of_48600')
        self.assertTrue(len(r) > 100 and all(r.values()))

    def test_waves(self):
        self.assertTrue(g77.wave1_fits(9_000_000)['ok'])
        self.assertFalse(g77.wave1_fits(13_000_000)['ok'])


if __name__ == '__main__':
    unittest.main()
