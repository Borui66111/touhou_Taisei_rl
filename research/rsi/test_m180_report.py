"""Tests for M180's checkpoint report (m180_report.py): committed files of finished tasks and M180's own step-0 phases only; no simulator, no M180 training number."""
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
import m180_moving_labels as t  # noqa: E402
import m180_report as r  # noqa: E402

M175 = r.RESULTS / 'm175-train-20261219' / 'train-safe-48600' / 'm175_safe_of_48600'
SMOKE = r.OUT_DIR / 'checks' / 'train' / 'smoke'


class T(unittest.TestCase):
    def setUp(self):
        t._CAPS['on'] = True
        self.d = t.rebind180()

    @unittest.skipUnless((M175 / 'steps' / 'phase223.steps.jsonl.gz').exists(), 'needs the committed M175 chain')
    def test_check_phase_on_a_committed_phase(self):
        """M175's phase 223 (S5 Normal, 10,000 cap, no m180 record) passes at its own cap and block and fails where it should."""
        kinds = tuple(k for k in r.KINDS if k != 'm180')
        old = {s: 10_000 for s in t.CAPS180}
        ok, eps, st = r.check_phase(self.d, M175, 48600, 223, old, (188756, 189055), kinds)
        self.assertTrue(all(ok.values()), ok)
        self.assertEqual((st['stage'], st['difficulty'], sum(n for _, n in eps)), (5, 2, r.PHASE))
        ok, _, _ = r.check_phase(self.d, M175, 48600, 223, t.CAPS180, (173488, 173687), kinds)
        self.assertEqual([k for k, v in ok.items() if not v], ['cap', 'seeds'])

    def test_step0_phases(self):
        """The step-0 phase with the new hit times passes the m180 / swept / safe conditions; the one with the old ones does not."""
        for name, want in (('new_s3h', True), ('old_s3h', False)):
            c = SMOKE / f'm180_{name}_of_48600'
            ok, _, _ = r.check_phase(self.d, c, 48600, 216, t.CAPS180, (47900, 47999))
            self.assertEqual(ok['m180'], want, name)
            self.assertTrue(all(v for k, v in ok.items() if k != 'm180'), ok)

    def test_pool_side(self):
        x = r.pool_side([{'rows': 10, 'alive': 1000, 'hits': 2, 'killers': {'laser': 1, 'body': 1}}, {'rows': 5, 'alive': 1000, 'hits': 1, 'killers': {'laser': 1}}])
        self.assertEqual((x['hits_per_1000'], x['laser_per_1000'], x['killers']), (1.5, 1.0, {'body': 1, 'laser': 2}))
        self.assertIsNone(r.pool_side([])['hits_per_1000'])

    def test_links_on_m175(self):
        a, b = (r.RESULTS / j / 'train-safe-48600' for j in ('m175-train-20261219', 'm175-train-cont-20261219'))
        if not (b / 'runner_job.json').exists():
            self.skipTest('needs the committed M175 jobs')
        self.assertEqual((r.link_ok(a, b, 48600, 'm175_safe_of_48600')['k'], r.link_ok(a, b, 48600, 'm175_safe_of_48600')['ok']), (232, True))
        self.assertFalse(r.link_ok(b, a, 48600, 'm175_safe_of_48600')['ok'])
        self.assertEqual(r.job_dirs(48600, 232, jobs=['m175-train-20261219', 'm175-train-cont-20261219']), [a])
        self.assertEqual(r.job_dirs(48600, 251, jobs=['m175-train-20261219', 'm175-train-cont-20261219']), [a, b])

    def test_goals(self):
        self.assertEqual((r.LO, r.GOAL), (216, {'s1': 233, 'cp0': 251}))


if __name__ == '__main__':
    unittest.main()
