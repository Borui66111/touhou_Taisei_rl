"""Pure tests for research/rsi/m64_e29_normal_ppo.py (no simulator; numpy / torch not needed)."""
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m64_e29_normal_ppo as m  # noqa: E402
import m61_stage3_ppo as m61  # noqa: E402

OK = {'bombs': 0, 'fatal_outward': 0}
P = m.PARENTS


def d(vals):
    return dict(zip(P, vals))


class Wrapper(unittest.TestCase):
    def test_m61_driver_is_pinned_and_unchanged(self):
        self.assertTrue(m.m61_file_ok())

    def test_apply_patches_only_difficulty_parents_seeds_names_budget(self):
        m.apply()
        self.assertEqual(m61.BLOCK, {48500: 86100, 48600: 87200, 48700: 93100})
        self.assertEqual(m61.STAGE_OF_PHASE, [1] * 12)
        self.assertIn((70500, 83199), m61.FORBIDDEN_RANGES)
        self.assertEqual(m61.cand(48600), 'e29_s1nppo_of_48600')
        self.assertEqual(m61.parent_model(48700).parent.name, 'e28r_s3ppo_of_48700')
        self.assertIn('m63_e28r_replicate_20261203', str(m61.parent_model(48500)))
        self.assertIs(m61._cfg, m._cfg)
        self.assertEqual(m61.ME[1], str(pathlib.Path(m.__file__).resolve()))
        self.assertEqual((m61.HARD_STOP_CAND, m61.HARD_STOP_TOTAL), (1_300_000, 4_000_000))
        # recipe constants untouched
        self.assertEqual((m61.LR, m61.GAMMA, m61.ENTROPY, m61.LAMBDA_AUX, m61.BUFFER_CAP, m61.TRAIN_DECISIONS,
                          m61.WARMUP, m61.PHASE, m61.N_PHASES, m61.TRAIN_CAP[1]),
                         (1e-4, 0.999, 0.01, 1.0, 200_000, 326_144, 25_088, 25_088, 12, 20_000))

    def test_phase_difficulty_alternates_normal_first(self):
        self.assertEqual([m.phase_difficulty(j) for j in range(12)], [2, 1] * 6)
        self.assertEqual(m.phase_difficulty(0), m.NORMAL)          # warm-up shares process 0: Normal

    def test_cfg_requires_explicit_difficulty_and_stage1(self):
        m.CURRENT['difficulty'] = None
        with self.assertRaises(RuntimeError):
            m._cfg(None, 1, 20000)
        m.CURRENT['difficulty'] = 2
        with self.assertRaises(RuntimeError):
            m._cfg(None, 3, 10000)
        m.CURRENT['difficulty'] = None

    def test_seed_blocks_disjoint(self):
        audit = m.seed_audit()
        blocks = list(audit['training_blocks'].values())
        self.assertEqual(blocks, [[86100, 87099], [87200, 88199], [93100, 94099]])
        for lo, hi in blocks:
            self.assertFalse(any(not (hi < a or b < lo) for a, b in m.FORBIDDEN_RANGES))
            self.assertTrue(hi < 42152 or lo > 43099)
            self.assertTrue(lo > 83199)                               # beyond every block used so far (M63: 82200+)

    def test_torch_seeds_differ_from_m61_and_m63(self):
        old = {100 * p + j + off for p in P for j in range(12) for off in (0, 1_000_000)}
        new = {m.actual_torch_seed(p, j) for p in P for j in range(12)}
        self.assertFalse(old & new)
        self.assertEqual(m.actual_torch_seed(48500, 0), 6_850_000)
        self.assertTrue(all(s < 2 ** 32 for s in new))

    def test_seed_value_scan(self):
        obj = {'game_seeds_used': [86100, 5], 'x': {'train_seed': 87250, 'other': 93100}, 'seeds': [[1, 2]],
               'per_seed': [{'seed': 42152, 'score': 86416}]}
        self.assertEqual(sorted(m._seed_values(obj)), [1, 2, 5, 42152, 86100, 87250])


class Verdict(unittest.TestCase):
    def v(self, sc, sp, cnc, cnp, ce, de, guard=OK, complete=True):
        return m.verdict_h64(d([Fraction(x) for x in sc]), d([Fraction(x) for x in sp]), d(cnc), d(cnp), d(ce), d(de),
                             guard, complete)[0]

    BASE = dict(sp=[8000, 8000, 8000], cnp=[1, 1, 1], ce=[16, 16, 16], de=[6, 6, 6])

    def test_supported(self):
        self.assertEqual(self.v([9300, 9300, 9000], **self.BASE, cnc=[1, 1, 1]), 'SUPPORTED')

    def test_ratio_boundaries(self):
        # arm 9200 / 8000 = 1.15 exactly -> SUPPORTED (>=)
        self.assertEqual(self.v([9200, 9200, 9200], **self.BASE, cnc=[1, 1, 1]), 'SUPPORTED')
        self.assertEqual(self.v([9199, 9200, 9200], **self.BASE, cnc=[1, 1, 1]), 'INDETERMINATE')
        # 1.03 exactly -> FALSIFIED (<=)
        self.assertEqual(self.v([8240, 8240, 8240], **self.BASE, cnc=[1, 1, 1]), 'FALSIFIED')
        self.assertEqual(self.v([8241, 8240, 8240], **self.BASE, cnc=[1, 1, 1]), 'INDETERMINATE')

    def test_two_of_three_and_clears(self):
        self.assertEqual(self.v([12000, 7000, 8000], **self.BASE, cnc=[1, 1, 1]), 'INDETERMINATE')   # 1/3 better
        self.assertEqual(self.v([9300, 9300, 9000], **self.BASE, cnc=[1, 1, 0]), 'INDETERMINATE')     # sum C_N lower

    def test_easy_guard(self):
        b = dict(self.BASE)
        self.assertEqual(self.v([9300] * 3, sp=b['sp'], cnp=b['cnp'], cnc=[1] * 3, ce=[16, 15, 14], de=[6] * 3),
                         'INDETERMINATE')                                  # 45 < 46
        self.assertEqual(self.v([9300] * 3, sp=b['sp'], cnp=b['cnp'], cnc=[1] * 3, ce=[16, 15, 12], de=[6] * 3),
                         'FALSIFIED')                                      # 43 < 44
        self.assertEqual(self.v([9300] * 3, sp=b['sp'], cnp=b['cnp'], cnc=[1] * 3, ce=[16] * 3, de=[11, 10, 10]),
                         'INDETERMINATE')                                  # 31 > 30
        self.assertEqual(self.v([9300] * 3, sp=b['sp'], cnp=b['cnp'], cnc=[1] * 3, ce=[16] * 3, de=[14, 14, 13]),
                         'FALSIFIED')                                      # 41 > 40

    def test_guard_and_incomplete(self):
        self.assertEqual(self.v([9300] * 3, **self.BASE, cnc=[1] * 3, guard={'bombs': 1, 'fatal_outward': 0}),
                         'INDETERMINATE')
        self.assertEqual(self.v([9300] * 3, **self.BASE, cnc=[1] * 3, complete=False), 'INDETERMINATE')
        v, ev = m.verdict_h64({48500: Fraction(1)}, {}, {}, {}, {}, {}, OK, True)
        self.assertEqual(v, 'INDETERMINATE')


class Helpers(unittest.TestCase):
    def test_clear_as_cap_and_s_n(self):
        per = [{'seed': s, 'won': s == 42152, 'alive': 5000} for s in m.EVAL_SEEDS]
        self.assertEqual(m.s_n(per), Fraction(20000 + 15 * 5000, 16))
        self.assertIsNone(m.s_n(per[:-1]))

    def test_card_sample_strata_and_determinism(self):
        diffs = [2, 1] * 500
        ok = [True] * 1000
        a = m.card_sample(diffs, ok)
        self.assertEqual(a, m.card_sample(diffs, ok))
        self.assertEqual((len(a[0]), len(a[1])), (50, 50))
        self.assertTrue(all(diffs[i] == 2 for i in a[0]) and all(diffs[i] == 1 for i in a[1]))

    def test_hit_decisions(self):
        rows = [{'action_index': 0, 'pre': {'alive': True, 'invulnerable': False}, 'post': {'alive': True, 'deaths': 0}},
                {'action_index': 1, 'pre': {'alive': True, 'invulnerable': False, 'deaths': 0},
                 'post': {'alive': False, 'deaths': 1}},
                {'action_index': 2, 'pre': {'alive': False, 'invulnerable': True, 'deaths': 1},
                 'post': {'alive': True, 'deaths': 1}}]
        rows[0]['pre']['deaths'] = 0
        self.assertEqual(m.hit_decisions(rows), [1])


if __name__ == '__main__':
    unittest.main()
