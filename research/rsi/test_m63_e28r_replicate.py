"""Pure tests for research/rsi/m63_e28r_replicate.py (no simulator; numpy / torch not needed)."""
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m63_e28r_replicate as m  # noqa: E402
import m61_stage3_ppo as m61  # noqa: E402

OK = {'bombs': 0, 'fatal_outward': 0}


class Wrapper(unittest.TestCase):
    def test_m61_driver_is_pinned_and_unchanged(self):
        self.assertTrue(m.m61_file_ok())

    def test_apply_patches_only_seeds_names_budget_and_orchestration(self):
        m.apply()
        self.assertEqual(m61.BLOCK, {48500: 80000, 48600: 81100, 48700: 82200})
        self.assertIn((76700, 79899), m61.FORBIDDEN_RANGES)
        self.assertEqual(m61.cand(48500), 'e28r_s3ppo_of_48500')
        self.assertEqual(m61.ME[1], str(pathlib.Path(m.__file__).resolve()))
        self.assertEqual((m61.HARD_STOP_CAND, m61.HARD_STOP_TOTAL), (1_300_000, 4_000_000))
        # recipe constants untouched
        self.assertEqual((m61.LR, m61.GAMMA, m61.ENTROPY, m61.LAMBDA_AUX, m61.BUFFER_CAP, m61.TRAIN_DECISIONS),
                         (1e-4, 0.999, 0.01, 1.0, 200_000, 326_144))
        self.assertEqual(m61.STAGE_OF_PHASE, [3, 1] * 6)
        self.assertLessEqual(m61.TRAIN_DECISIONS + m61.EVAL_WORST, m.HARD_STOP_CAND)

    def test_seed_blocks_disjoint_from_forbidden_and_m61(self):
        m.apply()
        audit = m.seed_audit()
        blocks = list(audit['training_blocks'].values())
        self.assertEqual(blocks, [[80000, 80999], [81100, 82099], [82200, 83199]])
        for lo, hi in blocks:
            self.assertFalse(any(not (hi < a or b < lo) for a, b in m.FORBIDDEN_RANGES))
            self.assertTrue(hi < 43000 or lo > 43099)
        for p, b in m.BLOCK.items():
            self.assertNotEqual(b, m61_orig_block()[p])

    def test_torch_seeds_differ_from_m61(self):
        m61_seeds = {100 * p + j for p in m.PARENTS for j in range(12)}
        m63_seeds = {m.actual_torch_seed(p, j) for p in m.PARENTS for j in range(12)}
        self.assertFalse(m61_seeds & m63_seeds)
        self.assertEqual(m.actual_torch_seed(48500, 0), 5_850_000)
        self.assertTrue(all(s < 2 ** 32 for s in m63_seeds))


def m61_orig_block():
    return {48500: 76700, 48600: 77800, 48700: 78900}


class Verdict(unittest.TestCase):
    def v(self, C, D, guard=OK, complete=True):
        return m.verdict_h63(dict(zip(m.PARENTS, C)), dict(zip(m.PARENTS, D)), guard, complete)[0]

    def test_parents_match_m54(self):
        res = json.loads((m61.M54_DIR / 'result.json').read_text())
        for p in m.PARENTS:
            e = res['candidates'][f'e24_s3cur_of_{p}']['eval_stage1']
            self.assertEqual((e['clears'], e['deaths']), (m.PARENT_C[p], m.PARENT_D[p]))
        self.assertEqual(sum(m.PARENT_D.values()), 40)
        self.assertEqual(sum(m.PARENT_C.values()), 43)

    def test_m61_result_would_support(self):
        self.assertEqual(self.v([16, 15, 16], [7, 10, 7]), 'SUPPORTED')

    def test_support_boundaries(self):
        self.assertEqual(self.v([16, 13, 14], [6, 12, 12]), 'SUPPORTED')        # sum 30, fewer 3/3
        self.assertEqual(self.v([16, 13, 14], [7, 12, 12]), 'INDETERMINATE')    # sum 31
        self.assertEqual(self.v([16, 13, 14], [8, 10, 12]), 'SUPPORTED')        # fewer 2/3
        self.assertEqual(self.v([16, 13, 14], [8, 10, 13]), 'INDETERMINATE')    # fewer 1/3
        self.assertEqual(self.v([14, 13, 14], [5, 10, 10]), 'INDETERMINATE')    # 48500 lost 2 clears
        self.assertEqual(self.v([16, 13, 14], [5, 10, 10], {'bombs': 1, 'fatal_outward': 0}), 'INDETERMINATE')
        self.assertEqual(self.v([16, 13, 14], [5, 10, 10], {'bombs': 0, 'fatal_outward': 1}), 'INDETERMINATE')

    def test_falsify_boundaries(self):
        self.assertEqual(self.v([16, 13, 14], [10, 14, 12]), 'FALSIFIED')       # sum D 36
        self.assertEqual(self.v([16, 13, 14], [10, 14, 11]), 'INDETERMINATE')   # 35
        self.assertEqual(self.v([16, 12, 12], [5, 5, 5]), 'FALSIFIED')          # sum C 40
        self.assertEqual(self.v([15, 12, 14], [5, 5, 5]), 'SUPPORTED')          # sum C 41

    def test_overlap_rule_falsified_wins(self):
        self.assertEqual(self.v([15, 12, 13], [5, 5, 5]), 'FALSIFIED')

    def test_incomplete(self):
        self.assertEqual(self.v([16, 15, 16], [7, 10, 7], complete=False), 'INDETERMINATE')
        self.assertEqual(m.verdict_h63({48500: 16}, {48500: 1}, OK, True)[0], 'INDETERMINATE')


class Projection(unittest.TestCase):
    def test_projection_scales_m61_and_drops_mechanism(self):
        meta = {'jobs': [{'job': 'x_phase0', 'candidate': 'x', 'wall_s': 100.0},
                         {'job': 'x_lc_phase5_s3_42152', 'candidate': 'x', 'wall_s': 10.0},
                         {'job': 'x_eval_s1_s1_42152', 'candidate': 'x', 'wall_s': 4.0},
                         {'job': 'x_eval_s3_s3_42152', 'candidate': 'x', 'wall_s': 6.0},
                         {'job': 'x_mech_42152', 'candidate': 'x', 'wall_s': 1000.0},
                         {'job': 'card_x_phase3_80010', 'candidate': 'x', 'wall_s': 2.0}]}
        rate = {'s3': {'decisions_per_s': 50.0}, 's1': {'decisions_per_s': 100.0}}
        m61r = {'s3': {'decisions_per_s': 100.0}, 's1': {'decisions_per_s': 100.0}}
        pj = m.project(rate, meta, m61r)
        self.assertEqual(pj['scale_vs_m61'], 2.0)
        self.assertAlmostEqual(pj['cpu_s'], 2.0 * (100 + 10 + 4 + 6 + 4 * 4 + 2))
        self.assertEqual(pj['m61_per_candidate_wall_s']['x']['card'], 2.0)
        self.assertAlmostEqual(pj['chain_s'], 2.0 * 100 * 2)


EVID = HERE / 'evidence' / 'm63_e28r_replicate_20261203'


@unittest.skipUnless((EVID / 'result.json').exists(), 'no committed result yet')
class Committed(unittest.TestCase):
    def test_committed_verdict_consistent(self):
        res = json.loads((EVID / 'result.json').read_text())
        ev = res['verdict_h63_evidence']
        if ev.get('evaluation_complete') and 'C' in ev:
            C = {int(k): v for k, v in ev['C'].items()}
            D = {int(k): v for k, v in ev['D'].items()}
            self.assertEqual(m.verdict_h63(C, D, ev['guard'], True)[0], res['verdict_h63'])


if __name__ == '__main__':
    unittest.main()
