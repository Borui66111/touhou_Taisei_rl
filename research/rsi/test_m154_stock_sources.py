"""Pure tests for M154 (m154_stock_sources.py); no simulator."""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m154_stock_sources as m  # noqa: E402


class M154(unittest.TestCase):
    def test_design(self):
        e = m.episodes()
        self.assertEqual((len(e), len(set(e))), (60, 60))
        self.assertTrue(all(pathlib.Path(f'{m.prefix_of(*x)}.trace.jsonl.gz').exists() for x in e))
        for g, (_, _, _, s0) in m.ROWS.items():
            have = sorted(int(f.name.split('.')[0]) for f in m.prefix_of(g, 48500, s0).parent.glob('*.db.json'))
            self.assertEqual(have[:m.N_SEEDS], [s0 + i for i in range(m.N_SEEDS)])

    def test_losses_and_plans(self):
        self.assertEqual(m.empty_losses({'life_losses': [{'step': 5, 'stock_before': 0}, {'step': 9, 'stock_before': 2}]}), [5])
        p = m.plans(100)
        self.assertEqual(sorted(p), sorted(m.TIMINGS))
        self.assertEqual([p[t][1] for t in m.TIMINGS], [[90], [95], [99], [101], [40, 95], [70, 95]])
        self.assertEqual([m.applicable(*x) for x in ((True, 1, 0), (True, 0, 600), (False, 0, 200), (False, 0, 199), (False, 1, 600))],
                         [True, False, True, False, False])

    def test_surge_gate(self):
        def x(**k):
            return {t: ({'rescued': k[t]} if t in k else None) for t in m.TIMINGS}
        ls = [x(D5=True, D1=False), x(D5=False), x(S30=True), x()]
        r = m.rescue_rates(ls)
        self.assertEqual(r['D5'], {'applicable': 2, 'rescued': 1, 'share_of_all': 0.25})
        self.assertEqual(m.surge_gate(ls), {'losses': 4, 'best_timing': 'D5', 'share': 0.25, 'pass': True})
        self.assertFalse(m.surge_gate(ls + [x()])['pass'])
        self.assertFalse(m.surge_gate([])['pass'])

    def test_item_gate(self):
        it = [{'type': 7, 'fate': 'lost'}, {'type': 7, 'fate': 'collected'}, {'type': 10, 'fate': 'lost'}, {'type': 6, 'fate': 'lost'}]
        self.assertAlmostEqual(m.lost_stock(it), 1.202)
        self.assertTrue(m.item_gate({'a': [0.5], 'b': [1, 0], 'c': [0], 'd': [0.4]})['pass'])
        self.assertFalse(m.item_gate({'a': [0.5], 'b': [0.9, 0], 'c': [0], 'd': [0.4]})['pass'])

    def test_source_of(self):
        self.assertEqual(m.source_of((10, 10), {1: (12, 10)}, {}, None, (300, 500)), 'enemy_killed')
        self.assertEqual(m.source_of((10, 10), {1: (12, 10)}, {1: (12, 10)}, (10, 11), (300, 500)), 'boss')
        self.assertEqual(m.source_of((10, 10), {}, {}, None, (300, 500)), 'other')


if __name__ == '__main__':
    unittest.main()
