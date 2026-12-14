"""Tests for research/rsi/m117_s3h_confirm.py (M117: Stage 3 Hard dev confirmation, B89-COMBO primary + LATE-107-COMBO
report; pins, rebinding, arms, seeds, dev gate, budget, verdict rule, queue)."""
import pathlib
import sys
import types
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m117_s3h_confirm as m  # noqa: E402
import m116_hn_combo as m116  # noqa: E402
import m112_b89_combo as m112  # noqa: E402
import m113_b89_frontier as m113  # noqa: E402


def _ns(**kw):
    d = dict(seed=42152, stage=3, difficulty=3, arm='bomb', cand='m106_bomb_of_48500', identity=False, dev=True,
             check=False)
    d.update(kw)
    return types.SimpleNamespace(**d)


PRE = {'kind': 'experiment_plan', 'intervention': 'M117 preregistration (lane B)', 'event_id': 'T-1'}
OTHER = {'kind': 'experiment_plan', 'intervention': 'M116 preregistration (lane B)', 'event_id': 'T-0'}


class Design(unittest.TestCase):
    def test_pins_and_rebound(self):
        self.assertEqual(m._sha256(HERE / 'm116_hn_combo.py'), m.M116_SHA)
        self.assertEqual(m._sha256(HERE / 'm115_late_combo.py'), m.M115_SHA)
        self.assertEqual(m._sha256(HERE / 'm113_b89_frontier.py'), m116.M113_SHA)
        self.assertEqual(m112.TASK_ID, 'M117')
        self.assertEqual(m116.TASK_ID, 'M117')
        self.assertEqual(m112.PREREG_MARK, 'M117 preregistration')
        self.assertEqual(m112.GROUPS, ('s3h',))
        self.assertEqual(m113.GROUPS, ('s3h',))
        self.assertEqual(m112.OUT_DIR, m.OUT_DIR)
        self.assertEqual(m112.ME, m.ME)
        self.assertEqual(m116.ME, m.ME)
        self.assertIs(m112.seed_scan, m.seed_scan)
        self.assertIs(m112.cp2_gate, m.cp2_gate)
        self.assertIs(m116.compute, m.compute)
        self.assertIs(m116.replay_targets, m.replay_targets)
        self.assertIs(m116.cand, m.cand)
        self.assertEqual(m116.JOBS, {'cp2': 'm117-cp2-20261212'})

    def test_arms(self):
        self.assertEqual(m.PRIMARY, 'b89')
        self.assertEqual(m.cand(48600, 'b89'), 'm106_bomb_of_48600')
        self.assertEqual(m.cand(48600, 'late'), 'm111_late_of_48600')
        self.assertEqual([m.who_of_arm(c) for c in m.ALL_CANDS], ['b89'] * 3 + ['late'] * 3)
        self.assertEqual(m112.ALL_CANDS, m.ALL_CANDS)
        self.assertTrue(all(m112.who_of(c) == m112.B89 for c in m.ALL_CANDS))       # learned layer for both arms
        self.assertEqual([m116.who_of_arm(c) for c in m.ALL_CANDS], ['b89'] * 3 + ['late'] * 3)
        with self.assertRaises(ValueError):
            m.who_of_arm('m110_hn_of_48600')

    def test_models_pinned_and_manifest(self):
        import ast                    # read M115's LATE_SHA without importing it (its import rebinds M112)
        tree = ast.parse((HERE / 'm115_late_combo.py').read_text())
        late = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(getattr(t, 'id', None) == 'LATE_SHA' for t in n.targets)]
        self.assertEqual(late, [m.LATE_SHA])
        for c in m.ALL_CANDS:
            self.assertTrue(m.model_path(c).exists(), c)
            self.assertIsNotNone(m.committed_model_sha(c), c)
        self.assertEqual(m.committed_model_sha('m106_bomb_of_48500'), m112.B89_SHA[48500])
        self.assertEqual(m.committed_model_sha('m111_late_of_48700'), m.LATE_SHA[48700])
        self.assertEqual(m112.model_path('m111_late_of_48600'), m.model_path('m111_late_of_48600'))
        self.assertTrue(str(m.model_path('m111_late_of_48600')).endswith(
            'm111-cp1-20261212/cp1-48600/m111_late_of_48600/cp2_model_phase107.pt'))

    def test_stage_seeds_budget(self):
        self.assertEqual(m.STAGES, {'s3h': (3, 3, 20000, [])})
        self.assertEqual(m.DEV_SEEDS, list(range(42152, 42168)))
        self.assertTrue(all(143990 <= s <= 143999 for s in m.PIPELINE_SEEDS + [m.PIPE] + m.PIPE_EXTRA))
        self.assertTrue(m.LANE_B[0] <= m.SCAN_BLOCK[0] and m.SCAN_BLOCK[1] <= m.LANE_B[1])
        self.assertFalse(set(m.PIPELINE_SEEDS + m.DEV_SEEDS) & m.SEALED)
        self.assertEqual(m.CP2_JOB_WORST, 640_480)
        self.assertEqual(m116.CP2_JOB_WORST, 640_480)
        worst = m.STEP0_LIMIT + 3 * m.CP2_JOB_WORST + m.REPLAY_RESERVE
        self.assertEqual(worst, 2_111_470)
        self.assertEqual((m.BUDGET, m.TOTAL_HARD_STOP), (1_600_000, 2_000_000))
        self.assertEqual(m.IDENTITIES['s3h'][:4], ('m106_bomb_of_48600', 3, 3, 142102))
        self.assertTrue(pathlib.Path(f"{m.IDENTITIES['s3h'][4]}.json").exists())


class Gate(unittest.TestCase):
    def test_gate_is_prereg(self):
        self.assertIsNone(m.cp2_gate([]))
        self.assertIsNone(m.cp2_gate([OTHER]))
        self.assertEqual(m.cp2_gate([OTHER, PRE]), 'T-1')
        self.assertIsNone(m.cp2_gate([dict(PRE, kind='measurement')]))

    def test_seed_allowed(self):
        ok = [OTHER, PRE]
        self.assertTrue(m112.seed_allowed(_ns(), ok))
        self.assertTrue(m112.seed_allowed(_ns(cand='m111_late_of_48700', seed=42167), ok))
        self.assertFalse(m112.seed_allowed(_ns(), [OTHER]))                     # no prereg -> no dev episode
        self.assertFalse(m112.seed_allowed(_ns(seed=42168), ok))
        self.assertFalse(m112.seed_allowed(_ns(seed=43000), ok))                # sealed
        self.assertFalse(m112.seed_allowed(_ns(difficulty=2), ok))              # S3 Hard only
        self.assertFalse(m112.seed_allowed(_ns(cand='m110_hn_of_48500'), ok))
        self.assertFalse(m112.seed_allowed(_ns(dev=False, seed=142100), ok))   # no val block in M117
        self.assertTrue(m112.seed_allowed(_ns(dev=False, check=True, seed=143990, cand='m111_late_of_48600'), []))
        self.assertFalse(m112.seed_allowed(_ns(dev=True, check=True, seed=143990), ok))
        self.assertTrue(m112.seed_allowed(_ns(dev=False, identity=True, seed=142102, cand='m106_bomb_of_48600'), []))
        self.assertFalse(m112.seed_allowed(_ns(dev=False, identity=True, seed=142102, cand='m106_bomb_of_48500'), []))


class Rule(unittest.TestCase):
    def test_final_rule(self):
        self.assertEqual(m.final_rule(3, True, True)['verdict'], 'SUPPORTED')
        self.assertEqual(m.final_rule(48, True, True)['verdict'], 'SUPPORTED')
        self.assertEqual(m.final_rule(3, False, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(5, True, False)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(2, True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(1, True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(0, True, False)['verdict'], 'FALSIFIED')

    def test_replay_targets(self):
        r0 = {'report': {'s3h': {'b89': {'lowest_clear': [42153, 48500]}, 'late': {'lowest_clear': None}}}}
        self.assertEqual(m.replay_targets(r0), [('b89', 's3h')])
        r0['report']['s3h']['late']['lowest_clear'] = [42152, 48700]
        self.assertEqual(m.replay_targets(r0), [('b89', 's3h'), ('late', 's3h')])


class Queue(unittest.TestCase):
    def test_specs(self):
        sp = m112.specs('cp2', 48600)
        self.assertEqual(len(sp), 32)
        self.assertEqual([s[1] for s in sp[:2]], ['m106_bomb_of_48600', 'm111_late_of_48600'])
        self.assertTrue(all(s[0] == 's3h' and s[2:4] == (3, 3) and s[5] is True and s[6] == 20_015 for s in sp))
        self.assertEqual(sorted({s[4] for s in sp}), m.DEV_SEEDS)
        self.assertEqual(sum(s[6] for s in sp), m.CP2_JOB_WORST)

    def test_apply_cp2(self):
        m93 = m112.apply('s3h', 'cp2')
        self.assertEqual(m112.m98.SEEDS, m.DEV_SEEDS)
        self.assertEqual((m112.m98.STAGE, m112.m98.DIFF, m112.m98.TASK_ID), (3, 3, 'M117'))
        self.assertEqual(m93.CAP, 20000)
        self.assertIs(m93.model_path, m.model_path)


if __name__ == '__main__':
    unittest.main()
