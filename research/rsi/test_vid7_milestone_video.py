"""Pure tests for research/rsi/vid7_milestone_video.py (VID-7, governance G4; no simulator, no game)."""
import json
import pathlib
import re
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vid7_milestone_video as m  # noqa: E402

v6 = m.v6


class Pure(unittest.TestCase):
    def test_at_most_five_dev_seeds_in_order(self):
        self.assertEqual(v6.DEV_SEEDS, [42152, 42153, 42154, 42155, 42156])
        self.assertIsNone(v6.choose([(42152, False, 25_000)]))
        self.assertEqual(v6.choose([(42152, False, 25_000), (42153, True, 20_000)]), 42153)
        self.assertEqual(v6.choose([(s, False, 1000 + (s == 42155)) for s in m.DEV_SEEDS]), 42155)
        self.assertRaises(ValueError, v6.choose, [(42153, True, 1)])

    def test_names_are_rebound(self):
        self.assertEqual((v6.TASK_ID, v6.ROW, v6.STAGE, v6.EASY, v6.CAND, v6.EVID), ('VID-7', 's5h', 5, 3, m.CAND, m.EVID))
        self.assertIs(v6.rebind, m.rebind)

    def test_budget(self):
        self.assertTrue(m.budget_ok(89_970))
        self.assertFalse(m.budget_ok(89_971))

    def test_agent(self):
        ref = json.loads(pathlib.Path(f'{m.IDENT_REF}.json').read_text())
        self.assertEqual((ref['stage'], ref['difficulty'], ref['cap'], ref['model_sha256'], ref['cand']), (5, 3, 30_000, v6.AGENT_SHA256, m.CAND))
        self.assertEqual(v6.sha256(HERE / 'm156_life5.py'), m.M156_SHA256)

    def test_names_no_sealed_seed(self):
        self.assertIsNone(re.search(r'\b430\d\d\b', (HERE / 'vid7_milestone_video.py').read_text()))

    def test_result_if_present(self):
        p = m.EVID / 'result.json'
        if p.exists():
            r = json.loads(p.read_text())
            self.assertEqual((r['seed'], r['agent']['cand']), (v6.selected(), m.CAND))
            self.assertLessEqual(r['encode']['full']['bytes'], 30_000_000)
            self.assertTrue(r['acceptance']['pass'] and r['highlight_includes_defeat'])


if __name__ == '__main__':
    unittest.main()
