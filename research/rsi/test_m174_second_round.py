"""Pure tests for M174's training driver (m174_second_round.py); no simulator."""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy  # noqa: F401
except ImportError:
    raise unittest.SkipTest('numpy missing')
import m174_second_round as d  # noqa: E402


class Rules(unittest.TestCase):
    def test_cp1_rule(self):
        ref = {'hits': 342, 'alive': 894_731}
        r = d.cp1_rule({'hits': 300, 'alive': 894_731}, ref, True)
        self.assertTrue(r['pass'])
        self.assertAlmostEqual(r['ratio'], 300 / 342)
        self.assertFalse(d.cp1_rule({'hits': 326, 'alive': 894_731}, ref, True)['pass'])       # 0.953
        self.assertTrue(d.cp1_rule({'hits': 324, 'alive': 894_731}, ref, True)['pass'])        # 0.947
        self.assertFalse(d.cp1_rule({'hits': 100, 'alive': 894_731}, ref, False)['pass'])      # integrity first
        self.assertAlmostEqual(1000 * 342 / 894_731 * 0.95, 0.363126, places=6)

    def test_block(self):
        self.assertTrue(d.block_ok(d.BLOCK174, d.BLOCK_WIDTH174, [(174000, 179999)]))
        self.assertFalse(d.block_ok({1: 172000, 2: 172100}, 300, []))                        # overlap
        self.assertFalse(d.block_ok({1: 179900}, 300, []))                                    # leaves lane A
        self.assertFalse(d.block_ok({1: 173900}, 300, [(174000, 174999)]))                   # forbidden
        for lo, hi in ((178906, 178985), (175460, 175499), (176000, 178399), (171000, 171599)):
            self.assertTrue(all(b + d.BLOCK_WIDTH174 - 1 < lo or hi < b for b in d.BLOCK174.values()))

    def test_segments(self):
        self.assertEqual((d.START, d.LO, d.HI, d.N_PHASES), (215, 216, 251, 252))
        self.assertEqual(d.HI - d.LO + 1, 36)
        self.assertEqual([j % 12 for j in range(*d.CP1_ARM)], [j % 12 for j in range(*d.CP1_REF)])   # same schedule slots
        self.assertTrue(all(d.LO <= j <= d.HI for j in d.AUDIT174.values()))
        self.assertEqual(d.CHECKS_STOP, 250_880)


class Wiring(unittest.TestCase):
    def test_rebind(self):
        d.rebind174()
        m143, m163, m149 = d.m143, d.m163, d.m149
        self.assertEqual((m143.START, m143.LO, m143.HI, m143.N_PHASES143), (215, 216, 251, 252))
        self.assertEqual(m143.PREREG_MARK, 'M174 preregistration')
        self.assertEqual(m163.chain_dir(48600), d.chain_dir(48600))
        self.assertEqual(m143.lateh_dir(48600), d.safe215_dir(48600))
        self.assertEqual(m143.BLOCK143, d.BLOCK174)
        self.assertEqual(m143.prepare143, d.prepare174)
        self.assertEqual(m143.labels_source(48600, 150).name, 'm153_dbt_of_48600')
        self.assertEqual(m143.labels_source(48600, 200), d.safe215_dir(48600))
        self.assertEqual((d.m157.START, d.m157.LO, d.m157.HI), (215, 216, 251))
        self.assertEqual((d.m168.LO, d.m168.HI, d.m165.LO, d.m169.LO), (216, 251, 216, 216))
        d.rebind174(old_block=True)
        self.assertEqual(m143.BLOCK143, {48500: 176000, 48600: 176800, 48700: 177600})
        d.rebind174()


if __name__ == '__main__':
    unittest.main()
