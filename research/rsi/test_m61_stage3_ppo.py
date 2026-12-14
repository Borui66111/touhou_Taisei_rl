"""Pure tests for research/rsi/m61_stage3_ppo.py (no simulator; numpy / torch not needed)."""
import json
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m61_stage3_ppo as m  # noqa: E402

EVID = HERE / 'evidence' / 'm61_stage3_ppo_20261203'

try:
    import numpy  # noqa: F401
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


class Constants(unittest.TestCase):
    def test_budget_constants(self):
        self.assertEqual(m.PHASE, 25_088)
        self.assertEqual(m.PPO_DECISIONS, 301_056)
        self.assertEqual(m.TRAIN_DECISIONS, 326_144)
        self.assertEqual(m.EVAL_WORST, 480_480)
        self.assertEqual(m.STAGE_OF_PHASE, [3, 1] * 6)
        self.assertEqual(sum(m.phase_total(j) for j in range(m.N_PHASES)), m.TRAIN_DECISIONS)
        self.assertEqual(m.phase_total(0), 50_176)
        self.assertEqual(m.TRAIN_CAP, {3: 10_000, 1: 20_000})
        self.assertLessEqual(m.TRAIN_DECISIONS + m.EVAL_WORST, m.HARD_STOP_CAND)
        self.assertEqual((m.LR, m.GAMMA, m.ENTROPY, m.LAMBDA_AUX, m.AUX_BATCH, m.BUFFER_CAP),
                         (1e-4, 0.999, 0.01, 1.0, 64, 200_000))

    def test_parent_s8_matches_brief(self):
        res = json.loads((m.M54_DIR / 'result.json').read_text())
        s8 = {p: m.s_score(res['candidates'][f'e24_s3cur_of_{p}']['eval_stage3']['per_seed'], m.S8_SEEDS)
              for p in m.PARENTS}
        self.assertEqual([float(s8[p]) for p in m.PARENTS], [7564.75, 6910.625, 5438.875])
        self.assertAlmostEqual(float(sum(s8.values()) / 3), 6638.083, places=3)
        self.assertEqual({p: res['candidates'][f'e24_s3cur_of_{p}']['eval_stage1']['clears'] for p in m.PARENTS},
                         m.PARENT_S1_CLEARS)

    def test_threshold_rounding_irrelevant(self):
        # arm means are multiples of 1/24; none lies in [7301.9, 1.10 x 6638.1)
        lo, hi = Fraction('7301.9'), Fraction(11, 10) * Fraction('6638.1')
        self.assertEqual(hi, Fraction('7301.91'))
        k = int(lo * 24)
        self.assertFalse(any(lo <= Fraction(x, 24) < hi for x in range(k - 2, k + 3)))


class Seeds(unittest.TestCase):
    def test_blocks(self):
        a = m.seed_audit()
        self.assertEqual(a['training_blocks'], {'m61_48500': [76700, 77699], 'm61_48600': [77800, 78799],
                                                'm61_48700': [78900, 79899]})
        for p in m.PARENTS:
            lo, hi = m.block_of(p)
            self.assertFalse(any(m.forbidden(s) for s in range(lo, hi + 1)))
        self.assertTrue(m.forbidden(42152) and m.forbidden(43050) and m.forbidden(76599) and m.forbidden(47900))
        self.assertFalse(m.forbidden(76600))

    def test_episode_seed_in_order(self):
        b = m.block_of(48600)
        self.assertEqual([m.episode_seed(b, i) for i in (0, 1, 999, 1000)], [77800, 77801, 78799, 77800])
        self.assertEqual(m.episode_seed(m.SMOKE_BLOCK, 3), 47903)


class Buffer(unittest.TestCase):
    def test_plan_fifo(self):
        sizes = [25_000] * 6 + [50_176, 25_088]
        plan = m.buffer_plan(sizes)
        self.assertEqual(sum(b - a for _, a, b in plan), 200_000)
        self.assertEqual(plan[-1], (7, 0, 25_088))
        self.assertEqual(plan[-2], (6, 0, 50_176))
        self.assertEqual(plan[0][0], 1)
        self.assertEqual(plan[0][1], 25_000 - (200_000 - 50_176 - 25_088 - 4 * 25_000))
        self.assertEqual(m.buffer_plan([100, 50], cap=1000), [(0, 0, 100), (1, 0, 50)])
        self.assertEqual(m.buffer_plan([100, 50], cap=60), [(0, 90, 100), (1, 0, 50)])


class Verdict(unittest.TestCase):
    def setUp(self):
        res = json.loads((m.M54_DIR / 'result.json').read_text())
        self.PS8 = {p: m.s_score(res['candidates'][f'e24_s3cur_of_{p}']['eval_stage3']['per_seed'], m.S8_SEEDS)
                    for p in m.PARENTS}
        self.C = dict(m.PARENT_S1_CLEARS)
        self.G = {'bombs': 0, 'fatal_outward': 0}

    def test_supported(self):
        s8 = {48500: Fraction(7800), 48600: Fraction(7400), 48700: Fraction(6800)}
        v, ev = m.verdict_h61(s8, self.PS8, self.C, self.G, True)
        self.assertEqual(v, 'SUPPORTED')
        self.assertEqual(ev['candidates_child_gt_parent'], 3)

    def test_threshold_edges(self):
        s8 = {48500: Fraction('7301.9') * 3 - 14000, 48600: Fraction(7000), 48700: Fraction(7000)}
        self.assertEqual(m.verdict_h61(s8, self.PS8, self.C, self.G, True)[0], 'SUPPORTED')
        s8[48500] -= Fraction(1, 8)
        self.assertEqual(m.verdict_h61(s8, self.PS8, self.C, self.G, True)[0], 'INDETERMINATE')

    def test_guards(self):
        s8 = {48500: Fraction(7800), 48600: Fraction(7400), 48700: Fraction(6800)}
        self.assertEqual(m.verdict_h61(s8, self.PS8, self.C, {'bombs': 1, 'fatal_outward': 0}, True)[0], 'INDETERMINATE')
        self.assertEqual(m.verdict_h61(s8, self.PS8, self.C, {'bombs': 0, 'fatal_outward': 1}, True)[0], 'INDETERMINATE')
        c = {**self.C, 48600: 10}
        self.assertEqual(m.verdict_h61(s8, self.PS8, c, self.G, True)[0], 'INDETERMINATE')
        c = {**self.C, 48600: 11}
        self.assertEqual(m.verdict_h61(s8, self.PS8, c, self.G, True)[0], 'SUPPORTED')

    def test_two_of_three(self):
        # arm high but only one child above its parent
        s8 = {48500: Fraction(10000), 48600: Fraction(6900), 48700: Fraction(5400)}
        v, ev = m.verdict_h61(s8, self.PS8, self.C, self.G, True)
        self.assertEqual(ev['candidates_child_gt_parent'], 1)
        self.assertEqual(v, 'INDETERMINATE')

    def test_falsified_and_incomplete(self):
        s8 = {48500: Fraction(7000), 48600: Fraction(6900), 48700: Fraction('6014.3')}
        self.assertEqual(sum(s8.values()) / 3, Fraction('6638.1'))
        self.assertEqual(m.verdict_h61(s8, self.PS8, self.C, self.G, True)[0], 'FALSIFIED')
        self.assertEqual(m.verdict_h61(s8, self.PS8, self.C, self.G, False)[0], 'INDETERMINATE')
        self.assertEqual(m.verdict_h61({48500: Fraction(9000)}, self.PS8, self.C, self.G, True)[0], 'INDETERMINATE')


class Scores(unittest.TestCase):
    def test_s_score(self):
        per = [{'seed': s, 'alive': 5000 + i, 'truncated': False} for i, s in enumerate(m.S3_EVAL)]
        per[0] = {'seed': 42152, 'alive': 9990, 'truncated': True}
        self.assertEqual(m.s_score(per, [42152, 42153]), Fraction(10000 + 5001, 2))
        self.assertIsNone(m.s_score(per[1:], m.S8_SEEDS))

    def test_card_sample(self):
        stages = [3] * 500 + [1] * 500
        ok = [i % 3 != 0 for i in range(1000)]
        s3, s1 = m.card_sample(stages, ok)
        self.assertEqual((len(s3), len(s1)), (50, 50))
        self.assertTrue(all(stages[i] == 3 and ok[i] for i in s3) and all(stages[i] == 1 and ok[i] for i in s1))
        self.assertEqual((s3, s1), m.card_sample(stages, ok))

    def test_jitter(self):
        self.assertEqual(m.jitter_rate([1, 2, 1, 2]), 1.0)     # left/right alternation
        self.assertEqual(m.jitter_rate([0, 0, 0]), 0.0)
        self.assertIsNone(m.jitter_rate([1]))

    def test_projection(self):
        pj = m.wall_projection({'s3': 100.0, 's1': 200.0}, {'s3': 60.0, 's1': 40.0, 'maskoff': 35.0, 'mech': 200.0,
                                                            'card': 600.0})
        n3 = 50_176 + 5 * 25_088
        self.assertAlmostEqual(pj['per_candidate_cpu_s']['train'], n3 / 100 + 6 * 25_088 / 200 + 12 * 6.0)
        self.assertGreaterEqual(pj['projected_wall_s'], pj['projected_wall_s_without_report_only'])


class Guards(unittest.TestCase):
    def test_episode_refuses_non_dev(self):
        for seed in (43000, 47900, 42168):
            with self.assertRaises(SystemExit):
                m.main(['episode', '--library', 'x', '--model', 'x', '--model-sha256', 'x', '--out-prefix', 'x',
                        '--stage', '3', '--seed', str(seed), '--cap', '10000'])

    def test_maskoff_refuses_non_dev(self):
        with self.assertRaises(SystemExit):
            m.main(['maskoff', '--library', 'x', '--checkpoint', 'x', '--sha256', 'x', '--trace-out', 'x',
                    '--report-out', 'x', '--seed', '42160'])


@unittest.skipUnless(HAVE_TORCH and (EVID / 'result.json').exists(), 'needs numpy + torch and the committed result')
class Recompute(unittest.TestCase):
    def test_recompute_reproduces_result(self):
        self.assertEqual(m.main(['recompute', str(EVID)]), 0)


if __name__ == '__main__':
    unittest.main()
