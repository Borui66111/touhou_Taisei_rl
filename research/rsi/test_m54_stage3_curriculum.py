"""Tests for M54 (research/rsi/m54_stage3_curriculum.py). The recompute test needs the committed evidence."""
import json
import pathlib
import subprocess
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m54_stage3_curriculum as m54  # noqa: E402

EVIDENCE = HERE / 'evidence' / 'm54_stage3_curriculum_20261201'
P = m54.PARENTS


def run(r, s3, s1, bombs=(0, 0, 0), fo=(0, 0, 0), complete=True):
    g = {p: {'bombs': b, 'fatal_outward': f} for p, b, f in zip(P, bombs, fo)}
    return m54.verdict_h54(dict(zip(P, r)), dict(zip(P, s3)), dict(zip(P, s1)), g, complete)[0]


M51 = [m54.M51_MEANS[p] for p in P]
OK1 = [x * 0.95 for x in M51]


class Verdict(unittest.TestCase):
    def test_supported(self):
        self.assertEqual(run([2000, 2000, 2000], [4000, 4000, 4000], OK1), 'SUPPORTED')

    def test_supported_needs_arm_above_e2_teacher(self):
        self.assertEqual(run([1000, 1000, 1000], [3700, 3700, 3700], OK1), 'INDETERMINATE')

    def test_supported_needs_two_of_three_improve(self):
        # mean +0.5 from one large gain but two regressions
        self.assertEqual(run([2000, 4000, 4000], [9000, 3900, 3900], OK1), 'INDETERMINATE')

    def test_supported_needs_retention_090(self):
        s1 = list(OK1)
        s1[1] = M51[1] * 0.89
        self.assertEqual(run([2000, 2000, 2000], [4000, 4000, 4000], s1), 'INDETERMINATE')

    def test_supported_needs_guardrails(self):
        self.assertEqual(run([2000] * 3, [4000] * 3, OK1, bombs=(0, 1, 0)), 'INDETERMINATE')
        self.assertEqual(run([2000] * 3, [4000] * 3, OK1, fo=(1, 0, 0)), 'INDETERMINATE')

    def test_falsified_on_stage3(self):
        self.assertEqual(run([2000] * 3, [2190] * 3, OK1), 'FALSIFIED')
        self.assertEqual(run([2000] * 3, [2210] * 3, OK1), 'INDETERMINATE')

    def test_falsified_on_retention(self):
        s1 = [M51[0] * 0.79, M51[1] * 0.79, M51[2]]
        self.assertEqual(run([2000] * 3, [4000] * 3, s1), 'FALSIFIED')
        s1 = [M51[0] * 0.79, M51[1] * 0.95, M51[2]]
        self.assertEqual(run([2000] * 3, [4000] * 3, s1), 'INDETERMINATE')

    def test_incomplete(self):
        self.assertEqual(run([2000] * 3, [4000] * 3, OK1, complete=False), 'INDETERMINATE')
        g = {p: {'bombs': 0, 'fatal_outward': 0} for p in P}
        self.assertEqual(m54.verdict_h54({48500: 1, 48600: 1}, {p: 2 for p in P}, {p: 1e5 for p in P}, g, True)[0],
                         'INDETERMINATE')


class Seeds(unittest.TestCase):
    def test_blocks_disjoint_from_forbidden(self):
        for p in P:
            for blk in (m54.S3_BLOCK, m54.S1_BLOCK):
                for s in range(blk[p], blk[p] + m54.BLOCK_WIDTH):
                    self.assertFalse(m54.forbidden(s))
        allb = sorted(b for blk in (m54.S3_BLOCK, m54.S1_BLOCK) for b in blk.values())
        self.assertTrue(all(b2 - b1 >= m54.BLOCK_WIDTH for b1, b2 in zip(allb, allb[1:])))

    def test_forbidden(self):
        for s in (42152, 42167, 43000, 43099, 50500, 58799, 47000, 47999):
            self.assertTrue(m54.forbidden(s))
        self.assertFalse(m54.forbidden(60500))

    def test_seed_ok(self):
        self.assertTrue(m54.seed_ok(48500, 3, 60500))
        self.assertFalse(m54.seed_ok(48500, 3, 61600))
        self.assertTrue(m54.seed_ok(48700, 1, 65700))
        self.assertFalse(m54.seed_ok(48700, 1, 63500))

    def test_schedule(self):
        self.assertEqual(m54.STAGE_OF_IT, [3, 1, 3, 1, 3, 1])
        self.assertEqual(m54.ITERATIONS * m54.STEPS, 150_000)

    def test_eval_sets(self):
        self.assertEqual(m54.S3_EVAL, list(range(42152, 42160)))
        self.assertEqual(m54.S1_EVAL, list(range(42152, 42168)))
        self.assertEqual((m54.S3_CAP, m54.S1_CAP), (10_000, 20_000))


class Helpers(unittest.TestCase):
    def test_card_sample_deterministic(self):
        alive = [i % 3 != 0 for i in range(1000)]
        a = m54.card_sample(None, alive)
        self.assertEqual(a, m54.card_sample(None, alive))
        self.assertEqual(len(a), 100)
        self.assertTrue(all(alive[i] for i in a))

    def test_first_hit(self):
        def row(i, alive, inv, pd, qd, qa):
            return {'action_index': i, 'pre': {'alive': alive, 'invulnerable': inv, 'deaths': pd},
                    'post': {'alive': qa, 'deaths': qd}}
        rows = [row(0, True, False, 0, 0, True), row(1, True, True, 0, 0, False), row(2, True, False, 0, 0, False)]
        self.assertEqual(m54.first_hit_index(rows), 2)
        self.assertIsNone(m54.first_hit_index(rows[:2]))

    def test_m51_reference_matches_committed(self):
        r = json.loads((HERE / 'evidence' / 'm51_stage1_clears_20261201' / 'result.json').read_text())
        for p in P:
            self.assertEqual(r['primary_maskon'][f'e22c_{p}']['mean_alive'], m54.M51_MEANS[p])

    def test_parent_sha_listed(self):
        for p in P:
            self.assertEqual(len(m54.parent_sha(p)), 64)


@unittest.skipUnless((EVIDENCE / 'result.json').exists(), 'M54 result not committed yet')
class Recompute(unittest.TestCase):
    def test_recompute(self):
        p = subprocess.run([sys.executable, str(HERE / 'm54_stage3_curriculum.py'), 'recompute', str(EVIDENCE)],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)


if __name__ == '__main__':
    unittest.main()
