"""Pure tests for SEALED-2 (sealed2_eval.py): seed / difficulty guards, budget rule, one-shot refusal, value20,
summaries, the gap, and the G2 ledger record. No native episode, no torch."""
import json
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sealed2_eval as s2  # noqa: E402


class Guards(unittest.TestCase):
    def test_block_2_only_and_hard(self):
        self.assertEqual(s2.BLOCK_2, tuple(range(43016, 43032)))
        for seed in (43016, 43031):
            self.assertEqual(s2.check_episode_seed(seed, 'agent', True), seed)
            self.assertEqual(s2.check_episode_seed(seed, 'teacher', True), seed)
        for seed in (43000, 43015, 43032, 43099, 42152, 133900):
            with self.assertRaises(SystemExit):
                s2.check_episode_seed(seed, 'agent', True)
        with self.assertRaises(SystemExit):
            s2.check_episode_seed(43020, 'agent', True, difficulty=1)

    def test_check_seeds(self):
        self.assertEqual(s2.check_episode_seed(42152, 'agent', False, 3), 42152)
        self.assertEqual(s2.check_episode_seed(42152, 'teacher', False, 1), 42152)
        self.assertEqual(s2.check_episode_seed(133900, 'teacher', False, 3), 133900)
        for who, seed, d in (('agent', 42153, 3), ('agent', 42152, 1), ('teacher', 42152, 3),
                             ('teacher', 133900, 1), ('agent', 43016, 3), ('teacher', 43016, 3)):
            with self.assertRaises(SystemExit):
                s2.check_episode_seed(seed, who, False, d)

    def test_budget(self):
        w = s2.CAP + s2.EP_SLACK
        self.assertTrue(s2.can_launch(0, 0))
        self.assertTrue(s2.can_launch(s2.SEALED_BUDGET - w, 0))
        self.assertFalse(s2.can_launch(s2.SEALED_BUDGET - w, 1))
        self.assertFalse(s2.can_launch(450_000, 2 * w))

    def test_refuse_if_done(self):
        with tempfile.TemporaryDirectory() as d:
            s2.refuse_if_done(d)
            p = pathlib.Path(d) / 'sealed_2_20261210'
            p.mkdir()
            (p / 'result.json').write_text('{}')
            with self.assertRaises(SystemExit):
                s2.refuse_if_done(d)

    def test_agent_pins(self):
        self.assertEqual(len(s2.AGENT_SHA256), 64)
        self.assertEqual(s2.AGENT_REL, 'm75_arm_of_48500/cp3_model_phase107.pt')
        self.assertEqual(s2.H_STAR, 30)
        self.assertEqual(s2.HARD, 3)
        self.assertEqual(set(s2.PINS), {'tti_shield.py', 'm81_tti_shield.py', 'm56_normal_gate.py'})


    def test_driver_not_imported_by_training_code(self):
        import re
        offenders = []
        files = list(HERE.glob('*.py')) + list((HERE.parents[1] / 'my_test' / 'native_rl').glob('*.py'))
        for f in files:
            if f.name in ('sealed2_eval.py', 'sealed_eval.py') or f.name.startswith('test_'):
                continue
            txt = f.read_text(errors='ignore')
            if f.name == 'vid2_milestone_video.py':      # G4 render driver: dev 42154 only, names no sealed seed
                self.assertIsNone(re.search(r'\b430\d\d\b', txt), f.name)
                continue
            if re.search(r'\bsealed2_eval\b', txt) or re.search(r'\b430(1[6-9]|2\d|3[01])\b', txt):
                offenders.append(f.name)
        self.assertEqual(offenders, [])


class Analysis(unittest.TestCase):
    def test_value20(self):
        self.assertEqual(s2.value20({'cleared': True, 'alive_frames': 13850}), 20000)
        self.assertEqual(s2.value20({'cleared': False, 'alive_frames': 9000}), 9000)

    def test_summary_and_gap(self):
        per = [{'seed': 1, 'cleared': True, 'won': True, 'deaths': 1, 'bombs': 0, 'alive': 13000, 'frames': 13100,
                'value20': 20000, 'fatal_outward': 0, 'first_hit': 10},
               {'seed': 2, 'cleared': False, 'won': False, 'deaths': 3, 'bombs': 0, 'alive': 8000, 'frames': 8100,
                'value20': 8000, 'fatal_outward': 0, 'first_hit': None},
               {'seed': 3, 'status': 'not_run'}]
        s = s2.summarize(per)
        self.assertEqual((s['episodes'], s['clears'], s['deaths'], s['bombs']), (2, 1, 4, 0))
        self.assertEqual(s['mean_value20'], 14000.0)
        self.assertEqual(s['not_run'], [3])
        self.assertEqual(s['fatal_outward'], 0)
        g = s2.gap({'clears': 7, 'deaths': 35, 'mean_value20': 15000.0, 'mean_alive_report_only': 12000.0}, s)
        self.assertEqual(g['clears'], 6)
        self.assertEqual(g['deaths'], 31)


class Ledger(unittest.TestCase):
    def test_g2_record_precedes_any_sealed_2_number(self):
        evs = [json.loads(l) for l in (HERE / 'trajectory' / 'events.jsonl').read_text().splitlines()]
        sealed2 = [i for i, e in enumerate(evs) if str(e.get('intervention', '')).startswith('SEALED-2')]
        if not sealed2:
            self.skipTest('no SEALED-2 event yet')
        first = evs[sealed2[0]]
        self.assertEqual(first['kind'], 'human_review')
        self.assertIn('2026-12-01 12:15 SGT', first['observation'])
        self.assertIn('G2', first['observation'])


if __name__ == '__main__':
    unittest.main()
