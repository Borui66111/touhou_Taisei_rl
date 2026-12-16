"""Pure tests for research/rsi/vid6_milestone_video.py (VID-6, governance G4; no simulator, no game)."""
import json
import pathlib
import re
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vid6_milestone_video as m  # noqa: E402


class Pure(unittest.TestCase):
    def test_choose_is_the_first_genuine_clear_in_order(self):
        self.assertIsNone(m.choose([(42152, False, 25_000)]))
        self.assertEqual(m.choose([(42152, False, 25_000), (42153, True, 20_000)]), 42153)
        none = [(s, False, 1000 + (s == 42160)) for s in m.DEV_SEEDS]
        self.assertEqual(m.choose(none), 42160)
        self.assertEqual(m.choose([(s, False, 5) for s in m.DEV_SEEDS]), 42152)
        self.assertRaises(ValueError, m.choose, [(42153, True, 1)])

    def test_highlight_includes_the_defeat(self):
        self.assertEqual(m.highlight_window({'D': 28_000}, [], 28_500), (22_660, 28_060))
        self.assertEqual(m.highlight_window({'D': 28_000}, [], 28_010), (22_610, 28_010))

    def test_agent(self):
        ref = json.loads(pathlib.Path(f'{m.IDENT_REF}.json').read_text())
        self.assertEqual((ref['stage'], ref['difficulty'], ref['cap'], ref['model_sha256'], ref['cand']), (6, 1, 30_000, m.AGENT_SHA256, m.CAND))
        self.assertEqual(m.sha256(HERE / 'm150_death_bomb.py'), m.M150_SHA256)

    def test_names_no_sealed_seed(self):
        self.assertIsNone(re.search(r'\b430\d\d\b', (HERE / 'vid6_milestone_video.py').read_text()))

    def test_result_if_present(self):
        p = m.EVID / 'result.json'
        if p.exists():
            r = json.loads(p.read_text())
            self.assertEqual(r['seed'], m.selected())
            self.assertEqual(r['agent']['sha256'], m.AGENT_SHA256)
            self.assertLessEqual(r['encode']['full']['bytes'], 30_000_000)
            self.assertTrue(r['acceptance']['pass'] and r['highlight_includes_defeat'])


if __name__ == '__main__':
    unittest.main()
