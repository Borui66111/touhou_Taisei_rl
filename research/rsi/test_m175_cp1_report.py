"""Tests for M175's report-only CP1 rewiring (m175_cp1_report.py) and the card builder; committed files only, no simulator, no CP1 number read."""
import json
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m175_cp1_report as r  # noqa: E402
import m175_dataset_card as card  # noqa: E402

SAFE215_48500 = 'adf54ab459c93bd5e82e76353c49f04532208a17776a7130ef3e6a6fd1236931'   # m174_second_round.SAFE215_SHA[48500]
HAVE = (r.RESULTS / 'm175-train-cont-20261219' / 'train-safe-48500' / 'runner_job.json').exists()


@unittest.skipUnless(HAVE, 'needs the committed M175 jobs')
class Committed(unittest.TestCase):
    def test_48500_link_is_gated(self):
        lk = r.links(48500)
        self.assertEqual(len(lk), 1)
        self.assertEqual((lk[0]['from'], lk[0]['to'], lk[0]['k']), ('m175-train-20261219', 'm175-train-cont-20261219', 239))
        self.assertTrue(lk[0]['ok'])

    def test_fix_lineage_on_48500(self):
        base = {'chain': {'complete': True}, 'parent_ok': False, 'manifest_ok': True, 'window_ok': True, 'decisions': 501_760}
        base.update({k: True for k in r.LINE_KEYS if k not in base})
        x = r.fix_lineage(dict(base), 48500, SAFE215_48500, lambda d: [])
        self.assertTrue(x['parent_ok'])
        self.assertFalse(x['parent_ok_last_job_raw'])
        self.assertEqual(x['decisions_by_job'], {'m175-train-20261219': 802_816, 'm175-train-cont-20261219': 501_760})
        self.assertEqual(x['decisions'], 1_304_576)
        self.assertTrue(x['pass'])
        self.assertFalse(r.fix_lineage(dict(base), 48500, '0' * 64, lambda d: [])['pass'])            # wrong first parent
        self.assertFalse(r.fix_lineage(dict(base), 48500, SAFE215_48500, lambda d: ['bad'])['pass'])   # a manifest error in any job
        y = r.fix_lineage(dict(base, chain={'complete': False}), 48500, SAFE215_48500, lambda d: [])
        self.assertFalse(y['pass'])

    def test_virtual_results(self):
        with tempfile.TemporaryDirectory() as t:
            last = r.virtual_results(t)
            self.assertEqual(last[48500], 'm175-train-cont-20261219')
            v = pathlib.Path(t) / r.JOB_TRAIN / 'train-safe-48500'
            self.assertEqual(v.resolve(), (r.RESULTS / 'm175-train-cont-20261219' / 'train-safe-48500').resolve())
            self.assertTrue((v / 'm175_safe_of_48500' / 'phases.jsonl').exists())
            self.assertTrue((pathlib.Path(t) / 'm169-train-20261218').is_symlink())

    def test_card_segments_48500(self):
        s = card.segments(48500)
        self.assertEqual([x['played'] for x in s], [[216, 239], [240, 251]])
        self.assertEqual(s[1]['continuation']['k'], 239)
        self.assertEqual(s[1]['aux_fifo_start'], list(range(232, 240)))


class Pure(unittest.TestCase):
    def test_single_job_untouched(self):
        with tempfile.TemporaryDirectory() as t:
            x = r.fix_lineage({'parent_ok': True, 'pass': True}, 48500, 'x', lambda d: [], results=pathlib.Path(t))
            self.assertEqual(x, {'parent_ok': True, 'pass': True, 'jobs': []})


if __name__ == '__main__':
    unittest.main()
