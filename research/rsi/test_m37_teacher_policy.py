#!/usr/bin/env python3
"""Source tests for m37_teacher_policy.py (pure helpers; no simulator, no torch)."""
import json
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import m37_teacher_policy as m37  # noqa: E402

EVIDENCE = pathlib.Path(__file__).resolve().parent / 'evidence' / 'm37_teacher_policy_20261130'


def ep(alive, deaths, bombs=0):
    return {'alive_frames': alive, 'deaths': deaths, 'bombs_used': bombs}


def row(i, pre_alive, post_alive, pre_d, post_d):
    return {'action_index': i, 'pre': {'alive': pre_alive, 'deaths': pre_d},
            'post': {'alive': post_alive, 'deaths': post_d}}


class Plan(unittest.TestCase):
    def test_order_and_coverage(self):
        jobs = m37.plan_jobs()
        self.assertEqual(len(jobs), 16 * 2 + 8 * 2 + 16)
        self.assertEqual(len(set(jobs)), len(jobs))
        # primary Stage 1 e2/m3 first, then Stage 3, then M36 seeds, m0 last
        self.assertEqual({(p, v) for p, v, s, _ in jobs[:16]}, {('s1', 'e2'), ('s1', 'm3')})
        self.assertTrue(all(s in m37.PRIMARY_SEEDS for _, _, s, _ in jobs[:16]))
        self.assertTrue(all(p == 's3' for p, _, _, _ in jobs[16:32]))
        self.assertTrue(all(v == 'm0' for _, v, _, _ in jobs[48:]))
        self.assertTrue(all(c == (m37.CAP_S1 if p == 's1' else m37.CAP_S3) for p, _, _, c in jobs))
        for p, v, s, _ in jobs:
            m37.check_seed(p, v, s)
            self.assertNotIn(s, m37.SEALED)

    def test_worst_case_vs_hard_stop(self):
        # without m0 the worst case fits the hard stop with room for the pipeline checks
        no_m0 = sum(c for _, v, _, c in m37.plan_jobs() if v != 'm0')
        self.assertEqual(no_m0, 8 * 2 * 20_000 + 8 * 2 * 10_000 + 8 * 2 * 20_000)  # 800k
        self.assertLessEqual(no_m0 + 2 * 10_000, m37.HARD_STOP)

    def test_seed_guards(self):
        for bad in [('s1', 'e2', 43000), ('s3', 'e2', 42160), ('s3', 'm0', 42152), ('s1', 'm3', 47000)]:
            with self.assertRaises(SystemExit):
                m37.check_seed(*bad)
        self.assertEqual(m37.PRIMARY_SEEDS, tuple(range(42160, 42168)))
        self.assertFalse(set(m37.PRIMARY_SEEDS) & set(m37.M36_SEEDS))


class Verdicts(unittest.TestCase):
    def test_h37a(self):
        e2 = [ep(7000, 3)] * 8
        good = [ep(10000, 0)] * 8
        self.assertEqual(m37.verdict_h37a(e2, good, True)[0], 'SUPPORTED')
        self.assertEqual(m37.verdict_h37a(e2, [ep(7000, 0)] * 8, True)[0], 'FALSIFIED')
        self.assertEqual(m37.verdict_h37a(e2, [ep(6999, 0)] * 8, True)[0], 'FALSIFIED')
        self.assertEqual(m37.verdict_h37a(e2, [ep(8000, 0)] * 8, True)[0], 'INDETERMINATE')  # ratio < 1.2
        self.assertEqual(m37.verdict_h37a(e2, [ep(8400, 0)] * 8, True)[0], 'SUPPORTED')     # exactly 1.2
        # seed wins: 5/8 only
        m3 = [ep(12000, 4)] * 3 + [ep(12000, 0)] * 5
        self.assertEqual(m37.verdict_h37a(e2, m3, True)[0], 'INDETERMINATE')
        m3 = [ep(12000, 4)] * 2 + [ep(12000, 0)] * 6
        self.assertEqual(m37.verdict_h37a(e2, m3, True)[0], 'SUPPORTED')
        # total deaths not lower
        self.assertEqual(m37.verdict_h37a([ep(7000, 0)] * 8, [ep(9000, 0)] * 8, True)[0], 'INDETERMINATE')
        # bombs
        self.assertEqual(m37.verdict_h37a(e2, [ep(10000, 0, 1)] + [ep(10000, 0)] * 7, True)[0], 'INDETERMINATE')
        self.assertEqual(m37.verdict_h37a(None, None, False)[0], 'INDETERMINATE')

    def test_h37b(self):
        self.assertEqual(m37.verdict_h37b(3800, 4560, 0.0, 0.05, True)[0], 'SUPPORTED')
        self.assertEqual(m37.verdict_h37b(3800, 4560, 0.0, 0.06, True)[0], 'INDETERMINATE')
        self.assertEqual(m37.verdict_h37b(3800, 4500, 0.0, 0.0, True)[0], 'INDETERMINATE')
        self.assertEqual(m37.verdict_h37b(3800, 3800, 0.0, 0.0, True)[0], 'FALSIFIED')
        self.assertEqual(m37.verdict_h37b(3800, 9000, 0.0, 0.0, False)[0], 'INDETERMINATE')


class Events(unittest.TestCase):
    def test_first_events(self):
        rows = [row(0, True, True, 0, 0), row(1, True, False, 0, 0)] + \
               [row(i, False, False, 0, 0) for i in range(2, 13)] + [row(13, False, False, 0, 1)]
        self.assertEqual(m37.first_events(rows), (1, 13))
        self.assertEqual(m37.first_events([row(0, True, True, 0, 0)]), (None, None))


class Pipe(unittest.TestCase):
    def test_pipe_references_match_committed(self):
        m10 = json.loads((m37.ROOT / 'research/rsi/evidence/m10_ppo_v2_tooling_20261129/result.json').read_text())
        self.assertEqual(m10['pipeline_check']['teacher']['alive_frames'], m37.PIPE['s1']['expected_alive'])
        m7r = json.loads((m37.ROOT / 'research/rsi/evidence/m7_stage3_lasers_20261129/result.json').read_text())
        t = m7r['arms']['teacher']
        self.assertEqual(t['per_seed_alive_frames'][0], m37.PIPE['s3']['expected_alive'])
        self.assertEqual(t['per_seed_frames'][0], m37.PIPE['s3']['expected_frames'])
        for p in m37.PIPE.values():
            self.assertTrue((m37.ROOT / p['trace']).exists())


@unittest.skipUnless((EVIDENCE / 'result.json').exists(), 'no committed M37 result yet')
class Recompute(unittest.TestCase):
    def test_recompute_identical(self):
        committed = json.loads((EVIDENCE / 'result.json').read_text())
        import tempfile, shutil
        with tempfile.TemporaryDirectory() as d:
            dst = pathlib.Path(d) / 'ev'
            shutil.copytree(EVIDENCE, dst)
            m37.finalize(dst)
            again = json.loads((dst / 'result.json').read_text())
        self.assertEqual(committed, again)


if __name__ == '__main__':
    unittest.main()
