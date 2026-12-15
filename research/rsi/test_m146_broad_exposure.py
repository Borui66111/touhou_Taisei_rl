"""Pure tests for M146 (m146_broad_exposure.py training driver, m146_broad_eval.py evaluation driver); no simulator."""
import json
import pathlib
import sys
import unittest
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m146_broad_exposure as tr  # noqa: E402

m143 = tr.m143


class Training(unittest.TestCase):
    def test_schedule_is_the_brief(self):
        sd = [tr.broad_sd(j) for j in range(126, 144)]
        self.assertEqual(sd[:6], [(3, 4), (5, 2), (2, 4), (4, 4), (2, 3), (3, 3)])
        self.assertEqual(Counter(sd), {x: 3 for x in sd[:6]})
        for j in (125, 144):
            self.assertRaises(ValueError, tr.broad_sd, j)

    def test_wiring_constants(self):
        self.assertEqual((m143.TASK_ID, m143.PREREG_MARK), ('M146', 'M146 preregistration'))
        self.assertEqual(m143.ARMS, ('broad',))
        self.assertEqual(m143.CAPS['broad'], {s: 10_000 for s in (2, 3, 4, 5, 6)})
        self.assertEqual(tr.m139.CAP10_STAGES, (2, 4, 5, 6))
        self.assertEqual(tr.M139_CAP10_STAGES, (4, 5, 6))
        self.assertEqual(m143.JOBS['train'], 'm146-train-20261216')
        self.assertTrue(str(m143.OUT_DIR).endswith('m146_broad_exposure_20261216'))
        self.assertEqual(m143.model_file(48500, 'broad').name, 'cp1_model_phase143.pt')
        self.assertIn('train-broad-48500/m146_broad_of_48500', str(m143.model_file(48500, 'broad')))
        self.assertRaises(ValueError, tr.cand, 48500, 'short')

    def test_blocks(self):
        bl = [(lo, lo + m143.BLOCK_WIDTH143 - 1) for lo in tr.BLOCK146.values()]
        self.assertEqual(bl, [(183000, 183199), (183200, 183399), (183400, 183599)])
        self.assertTrue(all(hi < tr.RESERVED[0] for _, hi in bl))
        self.assertTrue(all(tr.LANE_B146[0] <= lo and hi <= tr.LANE_B146[1] for lo, hi in bl))

    def test_parent_is_lateh_125(self):
        for p in tr.PARENTS:
            self.assertEqual(m143.lateh_model(p)[1], m143.LATEH_SHA[p])

    def test_prereg_gate_ignores_other_tasks(self):
        e = [{'kind': 'experiment_plan', 'intervention': 'M143 preregistration: x', 'event_id': 'a'}]
        self.assertIsNone(m143.prereg_id(e))
        e.append({'kind': 'experiment_plan', 'intervention': 'M146 preregistration: x', 'event_id': 'b'})
        self.assertEqual(m143.prereg_id(e), 'b')

    def good(self):
        it = {str(j): {k: True for k in m143.IDENT_KEYS} for j in (108, 109)}
        return {'identity': {'window_at_107': {'ok': True}, 'identity_train': it},
                'smoke': {'window': {'ok': True}, 'n_phases': 144,
                          'smoke': {tr.smoke_key(*x): {'pass': True} for x in tr.SMOKES}}}

    def test_train_part_rule(self):
        self.assertTrue(tr.train_part_ok(self.good()))
        for f in (lambda r: r['identity']['identity_train']['109'].update(steps_identical=False),
                  lambda r: r['identity'].pop('window_at_107'), lambda r: r['smoke'].update(n_phases=126),
                  lambda r: r['smoke']['smoke'].pop('s2d4'), lambda r: r['smoke']['smoke']['s5d2'].update({'pass': False}),
                  lambda r: r['smoke'].update(window={'ok': False})):
            r = self.good()
            f(r)
            self.assertFalse(tr.train_part_ok(r))
        self.assertFalse(tr.checks_passed('/nonexistent'))

    def test_smokes_are_the_never_trained_pairs(self):
        self.assertEqual(set(tr.SMOKES), set(tr.SCHEDULE.values()) - {(3, 3)})
        src = {m143.m139.lateh_sd(j) for j in range(108, 126)} | {m143.m139.late_sd(j) for j in range(90, 108)}
        self.assertFalse(src & set(tr.SMOKES))

    def test_budgets(self):
        self.assertGreaterEqual(tr.CHECKS_STOP['identity'], 8 * 25_088 + 2 * 25_088)
        self.assertGreaterEqual(tr.CHECKS_STOP['smoke'], 8 * 25_088 + 5 * tr.SMOKE_STEPS)
        self.assertLess(sum(tr.CHECKS_STOP.values()), 800_000)

    def test_amended_label_rule_is_m143s(self):
        steps = [{'alive': True, 'post_alive': True, 'pre_deaths': 0, 'post_deaths': 0},
                 {'alive': False, 'post_alive': True, 'pre_deaths': 0, 'post_deaths': 0}]
        rec = {'bombs': [{'step': 1, 'bombs_used_delta': 1, 'bombs_before': 3, 'bombs_after': 1, 'alive': [False, True]}]}
        self.assertTrue(m143.amended_label_check([0, 1], rec, steps, True)['ok'])
        self.assertFalse(m143.amended_label_check([1, 0], rec, steps, True)['ok'])


if __name__ == '__main__':
    unittest.main()
