"""Pure tests for M191 (m191_move2_refit.py); no simulator, no game, no torch. Must run in its own process, not together with test_m191_cp1_eval.py:
both rebind the pinned M174 driver at import (CI runs them per file)."""
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "my_test"))
try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("numpy missing")
import m191_move2_refit as s  # noqa: E402

s.bind()
m82 = s.m82


class Names(unittest.TestCase):
    def test_cand_parse(self):
        for p in s.PARENTS:
            self.assertEqual(s.parse(s.cand(p)), ('base', p))
            self.assertEqual(s.parse(s.cand(p, s.ARM)), (s.ARM, p))
        self.assertEqual(s.parse('m182_move_of_48600'), ('ident', 48600))
        with self.assertRaises(ValueError):
            s.parse('m182_move_of_48500')
        self.assertEqual(s.base_who(), 'MOVE')

    def test_rebinding(self):
        self.assertEqual((m82.TASK_ID, m82.PREREG_MARK, m82.G0_MARK, m82.G1_MARK), ('M191', 'M191 preregistration', 'M191 G0', 'M191 G1'))
        self.assertIs(m82.game_ok, s.game_ok)
        self.assertIs(m82.seed_allowed, s.seed_allowed)
        self.assertEqual(m82.OUT_DIR.name, 'm191_move2_refit_20261223')
        self.assertEqual(s.M182_G1.parent.name, 'm182_late_refit_20261221')            # read before the rebinding
        self.assertEqual(m82.ME, s.ME)
        self.assertEqual(s.move_path(48600).parts[-4:], ('m182-fit-20261221', 'fit-48600', 'fit', 'm182_move_of_48600.pt'))
        self.assertEqual(tuple(s.c74.ev63.SWEPT), ('base', 'ident'))                  # the data games and the identity read the swept inputs

    def test_seeds_and_split(self):
        allseeds = []
        for p, first in s.BLOCK.items():
            x = m82.seeds_of(p)
            self.assertEqual(len(x), 30)
            self.assertEqual([q[1] for q in x], list(range(first, first + 30)))
            self.assertEqual([g for g, _, _ in x], ['s5e'] * 5 + ['s5n'] * 8 + ['s5h'] * 5 + ['s6e'] * 8 + ['s6n'] * 4)
            self.assertEqual([i for i, q in enumerate(x) if q[2]], [3, 8, 12, 16, 21, 25, 29])
            allseeds += [q[1] for q in x]
        self.assertEqual(sorted(allseeds), list(range(200620, 200710)))
        self.assertTrue(all(s.SCAN[0][0][0] <= q <= s.SCAN[0][0][1] for q in allseeds))
        self.assertFalse(set(allseeds) & set(range(s.CP1_BLOCK[0], s.CP1_BLOCK[1] + 1)))
        self.assertEqual(sum(q[-1] for q in m82.run_specs(48500)), 1_020_450)

    def test_seed_allowed(self):
        pre = [{'kind': 'experiment_plan', 'intervention': 'M191 preregistration (lane B)', 'metrics': {'base': 'MOVE'}}]
        c = s.cand(48600)
        self.assertTrue(s.seed_allowed(c, 's5n', 200655, 'run', pre))
        self.assertFalse(s.seed_allowed(c, 's5n', 200655, 'run', []))
        self.assertFalse(s.seed_allowed(c, 's5n', 200625, 'run', pre))                # 48500's block
        self.assertFalse(s.seed_allowed(c, 's5n', 200710, 'run', pre))                # CP1's block
        self.assertTrue(s.seed_allowed(c, 's5n', 187740, 'pipeline', pre))
        self.assertFalse(s.seed_allowed(s.cand(48500), 's5n', 187740, 'pipeline', pre))
        self.assertTrue(s.seed_allowed('m182_move_of_48600', 's5h', 182712, 'identity'))
        self.assertFalse(s.seed_allowed('m182_move_of_48600', 's5h', 182713, 'identity'))
        self.assertFalse(s.seed_allowed('m182_move_of_48600', 's5h', 182712, 'run', pre))
        self.assertFalse(s.seed_allowed(c, 's5h', 43005, 'identity'))
        self.assertFalse(s.seed_allowed(s.cand(48600, s.ARM), 's5n', 200655, 'run', pre))


class Pure(unittest.TestCase):
    def test_excuse(self):
        base = {'free': False, 'n_block_value_hits': 0, 'ledger_seed_key_hits': [], 'used_overlaps': [], 'in_lane_block': True,
                'ledger_text_hits': [['T-1', 200704]]}
        ev = [{'event_id': 'T-1', 'metrics': {'lc_steps': [100352, 200704]}}]
        r = s.excuse(base, ev, {('T-1', 200704): ('lc_steps', 1)})
        self.assertTrue(r['free'] and not r['free_strict'])
        self.assertEqual(r['ledger_text_excused'], [['T-1', 200704, 'metrics.lc_steps[1]']])
        bad = [{'event_id': 'T-1', 'metrics': {'lc_steps': [100352, 200705]}, 'note': '200704'}]
        self.assertFalse(s.excuse(base, bad, {('T-1', 200704): ('lc_steps', 1)})['free'])
        twice = [{'event_id': 'T-1', 'metrics': {'lc_steps': [100352, 200704]}, 'note': 'seed 200704'}]
        self.assertFalse(s.excuse(base, twice, {('T-1', 200704): ('lc_steps', 1)})['free'])
        self.assertFalse(s.excuse(dict(base, used_overlaps=[[1, 2]]), ev, {('T-1', 200704): ('lc_steps', 1)})['free'])
        self.assertTrue(s.excuse(dict(base, free=True, ledger_text_hits=[]), ev)['free'])

    def test_appended_record(self):
        f = np.array([[0] * 18, [10] * 9 + [0] * 9, [59] * 18])
        enc = s.m172.encoded(f)
        X = np.concatenate([np.random.default_rng(0).normal(size=(3, 612)).astype(np.float32), enc], 1)
        r = s.appended_record(X, enc)
        self.assertTrue(r['appended_equal_new'])
        self.assertEqual((r['inputs'], r['rows']), (630, 3))
        X[1, 620] += 1e-3
        self.assertFalse(s.appended_record(X, enc)['appended_equal_new'])

    def test_identity_compare(self):
        t = {'task': 'M182', 'decisions': 7, 'cleared': False, 'cand': 'x'}
        self.assertTrue(s.identity_compare(dict(t, task='M191'), t, True)['whole_record_equal'])
        r = s.identity_compare(dict(t, task='M191', decisions=8), t, True)
        self.assertEqual(r['differing_fields'], ['decisions'])
        self.assertFalse(r['whole_record_equal'])

    def test_step0_pass(self):
        ok = {'pass': True}
        sm = {'pass': True, 'features_replay': {'pass': True}, 'record_ok': True}
        self.assertTrue(s.step0_pass(ok, sm, {'a': 'h'}, {'free': True}))
        self.assertFalse(s.step0_pass(ok, sm, {'a': None}, {'free': True}))
        self.assertFalse(s.step0_pass(ok, dict(sm, record_ok=False), {'a': 'h'}, {'free': True}))
        self.assertFalse(s.step0_pass({'pass': False}, sm, {'a': 'h'}, {'free': True}))
        self.assertFalse(s.step0_pass(ok, sm, {'a': 'h'}, {'free': False}))

    def test_bomb_report(self):
        n = 10_100
        alive = np.ones(n, bool)
        skill = np.zeros(n, np.uint8)
        skill[10_050] = 1
        skill[5] = 1
        r = s.bomb_report({'alive': alive, 'skill': skill}, [[10_060, 'laser'], [10_099, 'bullet'], [400, 'x']])
        self.assertEqual((r['late_hits'], r['late_hits_with_press'], r['presses_in_hit_windows']), (2, 1, 1))
        self.assertEqual((r['presses_alive'], r['presses_alive_late'], r['alive_late']), (2, 1, 100))


class Models(unittest.TestCase):
    def test_move_sha(self):
        for p in s.PARENTS:
            if not s.move_path(p).exists():
                self.skipTest('MOVE files not in this checkout')
            self.assertEqual(s.move_sha(p), s.MOVE_SHA[p])
            self.assertEqual(s.committed_model_sha(s.cand(p)), s.MOVE_SHA[p])
        self.assertEqual(s.committed_model_sha('m182_move_of_48600'), s.MOVE_SHA[48600])
        g1 = s.OUT_DIR / 'g1.json'
        if not g1.exists():
            self.assertIsNone(s.committed_model_sha(s.cand(48600, s.ARM)))             # no G1 yet
        else:                                                                          # G1 read: MOVE-2 = the G1 record's fit
            self.assertEqual(s.committed_model_sha(s.cand(48600, s.ARM)), json.loads(g1.read_text())['fits']['48600']['model_sha256'])


if __name__ == '__main__':
    unittest.main()
