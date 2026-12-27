"""Pure tests for M175's CP2 driver (m175_cp2_eval.py); no simulator, no game."""
import json
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy as np  # noqa: F401
except ImportError:
    raise unittest.SkipTest('numpy missing')
import m175_cp2_eval as d  # noqa: E402

c74 = d.c74


def prereg():
    for x in (HERE / 'trajectory' / 'events.jsonl').read_text().splitlines():
        e = json.loads(x)
        if e['event_id'] == 'T-20261128-584':
            return e
    raise AssertionError('prereg missing')


class Prereg(unittest.TestCase):
    def test_rows_seeds_caps_as_preregistered(self):
        cp2 = prereg()['metrics']['cp2']
        self.assertEqual(set(cp2['rows']), set(d.PRIMARY))
        for g, (lo, hi, cap) in cp2['rows'].items():
            self.assertEqual(d.SEEDS[g], list(range(lo, hi + 1)), g)
            self.assertEqual(d.CAPS[g], cap, g)
        self.assertEqual(tuple(cp2['pipelines']), (187570, 187579))
        self.assertEqual(d.PIPE[1], 187570)
        self.assertEqual(cp2['pairs'], 16 * 5 * 3)
        self.assertEqual(len(c74.run_specs()), 2 * cp2['pairs'])
        self.assertEqual({d.SD[g][0] for g in d.PRIMARY}, {4, 5, 6})
        self.assertEqual([d.SD[g] for g in d.PRIMARY], [(4, 3), (5, 1), (5, 2), (5, 3), (6, 1)])

    def test_criteria(self):
        cp2 = prereg()['metrics']['cp2']
        self.assertEqual((c74.MIN_D, c74.MIN_R, c74.FALS_D, c74.FALS_R), (cp2['D'], Fraction(104, 100), 2, Fraction(1)))
        self.assertEqual(c74.TOTAL_HARD_STOP, prereg()['metrics']['hard_stop'])

        def rule(dc, ratio):
            v = {g: {d.REF: [100] * 48, d.ARM: [100 * ratio] * 48} for g in d.PRIMARY}
            c = {g: {d.REF: 10, d.ARM: 10 + (dc if g == 's4h' else 0)} for g in d.PRIMARY}
            return c74.final_rule(v, c, True, True)['verdict']
        self.assertEqual(rule(16, Fraction(104, 100)), 'SUPPORTED')
        self.assertEqual(rule(15, Fraction(11, 10)), 'INDETERMINATE')
        self.assertEqual(rule(2, Fraction(11, 10)), 'FALSIFIED')
        self.assertEqual(rule(30, Fraction(99, 100)), 'FALSIFIED')

    def test_seeds_lane_b_and_disjoint(self):
        allseeds = [s for g in d.PRIMARY for s in d.SEEDS[g]]
        self.assertEqual((min(allseeds), max(allseeds), len(set(allseeds))), (182552, 182631, 80))
        for lo, hi in d.USED:
            self.assertTrue(all(s < lo or s > hi for s in allseeds + [d.PIPE[1]]))
        self.assertTrue(all(d.LANE[0] <= s <= d.LANE[1] for s in allseeds))


class Wiring(unittest.TestCase):
    def test_names_down_the_stack(self):
        self.assertEqual((c74.ev63.TASK_ID, c74.ev63.ARM, c74.ev63.REF), ('M175', 'safel251', 'safe251'))
        self.assertEqual(c74.ev63.ME, d.ME)
        self.assertEqual(c74.OUT_DIR, d.TRAIN_OUT / 'cp2')
        self.assertEqual(c74.JOBS, {'cp2': 'm175-cp2-20261219', 'rest': 'm175-rest-20261219'})

    def test_parse_and_arm_dispatch(self):
        self.assertEqual(c74.parse(d.cand(48700, d.ARM)), (d.ARM, 48700))
        self.assertEqual(c74.parse(d.cand(48500, d.REF)), (d.REF, 48500))
        self.assertEqual(c74.parse('m169_safe215_of_48600'), ('ident_safe', 48600))
        self.assertTrue(d.is_arm(['episode', '--cand', d.cand(48600, d.ARM), '--row', 's5e']))
        self.assertFalse(d.is_arm(['episode', '--cand', d.cand(48600, d.REF)]))
        self.assertFalse(d.is_arm(['episode', '--cand', 'm169_safe215_of_48600']))

    def test_models(self):
        for p in d.PARENTS:
            self.assertEqual(d.committed_model_sha(d.cand(p, d.REF)), d.SAFE251_SHA[p])
            self.assertIn('m174-train-20261218', str(d.model_path(d.cand(p, d.REF))))
            self.assertTrue(str(d.model_path(d.cand(p, d.ARM))).endswith(f'm175_safe_of_{p}/cp1_model_phase251.pt'))
        self.assertEqual(d.committed_model_sha('m169_safe215_of_48600'), d.SAFE215_SHA[48600])
        if not d.training_passed():
            self.assertIsNone(d.committed_model_sha(d.cand(48600, d.ARM)))        # no ARM game before a passing training report

    def test_seed_allowed(self):
        ev = [{'kind': 'experiment_plan', 'intervention': 'M175 preregistration ...', 'event_id': 'T-1', 'status': 'running'}]
        cp1 = {'kind': 'measurement', 'intervention': 'M175 CP1 ...', 'status': 'succeeded', 'metrics': {'checkpoint': 'CP1', 'cp1_unambiguous': True}}
        self.assertFalse(c74.cp1_passed(ev))
        self.assertTrue(c74.cp1_passed(ev + [cp1]))
        self.assertFalse(c74.cp1_passed(ev + [dict(cp1, status='failed')]))
        self.assertTrue(c74.seed_allowed(d.cand(48600, d.ARM), 's6e', 187570, 'pipeline'))
        self.assertFalse(c74.seed_allowed(d.cand(48600, d.REF), 's6e', 187570, 'pipeline'))
        self.assertTrue(c74.seed_allowed('m169_safe215_of_48600', 's3h', 175374, 'identity'))
        self.assertFalse(c74.seed_allowed(d.cand(48600, d.ARM), 's5e', 43010, 'run', events=ev + [cp1]))
        self.assertFalse(c74.seed_allowed(d.cand(48600, d.ARM), 's5e', 182568, 'run', events=ev))              # no CP1 yet

    def test_shard_stops(self):
        s = c74.shard_stops(4_400_000)
        self.assertTrue(s['ok'])
        self.assertLessEqual(s['total_if_all_stop'], 15_000_000)
        self.assertEqual(sorted(s['stops']), list(range(12)))


if __name__ == '__main__':
    unittest.main()
