"""Tests for research/rsi/m129_laser_motion.py (M129: CP1 / CP2 rules from brief 2026-12-14-b, CP2 launch, arms /
candidates, seed gate wiring, the ARM1 / ARM prefix agreement, record checks, and the in-process laser-motion layer
(ARM = comb + moving-laser hazards; ALD = comb exactly)). Needs the pinned M121 / M115 / M112 drivers (imports only);
the layer test needs numpy + torch (skipped without)."""
import importlib.util
import json
import pathlib
import sys
import tempfile
import types
import unittest
from fractions import Fraction as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m129_laser_motion as m  # noqa: E402

HAVE_TORCH = importlib.util.find_spec('torch') is not None and importlib.util.find_spec('numpy') is not None


def vals(s5, s6, s3, ref=(100, 100, 100), n=4):
    return {'s5e': {m.A1: [ref[0]] * n, m.A2: [s5] * n}, 's6e': {m.A1: [ref[1]] * n, m.A2: [s6] * n},
            's3n': {m.A1: [ref[2]] * n, m.A2: [s3] * n}}


ALL_OK = {'s5e': True, 's6e': True, 's3n': True}


class Rules(unittest.TestCase):
    def test_cp1(self):
        self.assertEqual(m.cp1_rule(vals(108, 100, 98), True)['verdict'], 'PASS_UNAMBIGUOUS')
        self.assertTrue(m.cp1_rule(vals(108, 100, 98), True)['self_continue'])
        self.assertEqual(m.cp1_rule(vals(107, 100, 98), True)['verdict'], 'PASS_STOP')
        self.assertEqual(m.cp1_rule(vals(104, 97, 97), True)['verdict'], 'PASS_STOP')
        self.assertEqual(m.cp1_rule(vals(103, 100, 100), True)['verdict'], 'MISS_STOP')
        self.assertEqual(m.cp1_rule(vals(110, 96, 100), True)['verdict'], 'MISS_STOP')
        self.assertEqual(m.cp1_rule(vals(1100, 1000, 975, ref=(1000, 1000, 1000)), True)['verdict'], 'PASS_STOP')  # S3N<.98
        self.assertEqual(m.cp1_rule(vals(99, 120, 120), True)['verdict'], 'FALSIFIED')
        self.assertEqual(m.cp1_rule(vals(100, 120, 120), True)['verdict'], 'MISS_STOP')     # 1.00 is not < 1.00
        r = m.cp1_rule(vals(110, 100, 100), False)
        self.assertTrue(r['integrity_stop'])
        self.assertFalse(r['self_continue'])

    def test_final(self):
        self.assertEqual(m.final_rule(vals(104, 100, 97), 24, True, ALL_OK)['verdict'], 'SUPPORTED')
        self.assertEqual(m.final_rule(vals(104, 100, 97), 23, True, ALL_OK)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(vals(104, 99, 97), 24, True, ALL_OK)['verdict'], 'INDETERMINATE')  # pooled
        self.assertEqual(m.final_rule(vals(110, 100, 96), 30, True, ALL_OK)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(vals(110, 100, 100), 30, False, ALL_OK)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(vals(110, 100, 100), 30, True, dict(ALL_OK, s6e=False))['verdict'],
                         'INDETERMINATE')
        self.assertEqual(m.final_rule(vals(99, 130, 130), 30, True, ALL_OK)['verdict'], 'FALSIFIED')
        self.assertTrue(m.s6_capability(3, True))
        self.assertFalse(m.s6_capability(2, True))
        self.assertFalse(m.s6_capability(3, False))

    def test_launch(self):
        ok, stop, _ = m.cp2_launch(4_000_000, {48500: 400_000, 48600: 450_000, 48700: 420_000})
        self.assertTrue(ok)
        self.assertEqual(stop, min(1_280_720, (7_800_000 - 4_000_000 - 160_090) // 3))
        self.assertFalse(m.cp2_launch(4_000_000, {48500: 700_000, 48600: 1, 48700: 1})[0])
        self.assertFalse(m.cp2_launch(7_700_000, {48500: 1, 48600: 1, 48700: 1})[0])

    def test_prefix(self):
        t = [[1, 1, 1, 1, 1, 0], [2, 2, 2, 1, 1, 0], [3, 3, 3, 1, 1, 0]]
        u = [t[0], t[1], [4, 4, 4, 1, 1, 0]]
        self.assertTrue(m.prefix_agreement(t, t, t, t, [1], [1], None))
        self.assertFalse(m.prefix_agreement(t, u, t, u, [], [], None))
        self.assertTrue(m.prefix_agreement(t, u, t, u, [], [], 2))
        self.assertFalse(m.prefix_agreement(t, u, t, u, [], [], 3))
        self.assertFalse(m.prefix_agreement(t, u, t, u, [0], [1], 2))


class Wiring(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(m.STAGES['s5e'][3], list(range(164000, 164008)))
        self.assertEqual(m.STAGES['s6e'][3], list(range(164100, 164108)))
        self.assertEqual(m.STAGES['s3n'][3], list(range(164200, 164208)))
        self.assertEqual(m.PIPE, {'s5e': 164990, 's6e': 164991, 's3n': 164992})
        self.assertEqual((m.CP1_JOB_WORST, m.CP2_ARM_JOB_WORST, m.IDENTITY_WORST, m.REPLAY_RESERVE),
                         (1_280_720, 1_280_720, 80_045, 80_045))
        self.assertEqual((m.BUDGET, m.TOTAL_HARD_STOP, m.CHECKS_LIMIT), (6_500_000, 7_800_000, 300_000))
        self.assertEqual(m.CP2_S5_CLEARS, 24)
        self.assertEqual((m.CP1_S5, m.CP1_S6, m.CP1_S3N), (F(104, 100), F(97, 100), F(97, 100)))
        self.assertEqual((m.UN_S5, m.UN_S6, m.UN_S3N), (F(108, 100), F(1), F(98, 100)))
        self.assertEqual((m.CP2_S5, m.CP2_POOLED, m.CP2_S3N, m.FALSIFY_S5), (F(104, 100), F(102, 100), F(97, 100),
                                                                           F(1)))
        self.assertEqual(m.m112.TASK_ID, 'M129')
        self.assertEqual(m.JOBS, {'cp1': 'm129-cp1-20261214', 'cp2': 'm129-cp2-20261214'})
        for x in m.STAGES['s5e'][3] + m.STAGES['s6e'][3] + m.STAGES['s3n'][3] + m.PIPELINE_SEEDS:
            self.assertTrue(164000 <= x <= 164999)
        self.assertIn((162000, 162999), m.USED)

    def test_text_not_seed_exceptions_are_exact(self):
        self.assertEqual(sorted(m.TEXT_NOT_SEED), [('T-20261128-212', 164213), ('T-20261128-83', 164074),
                                                   ('T-20261128-83', 164361), ('T-20261128-83', 164363)])
        used = m.STAGES['s5e'][3] + m.STAGES['s6e'][3] + m.STAGES['s3n'][3] + m.PIPELINE_SEEDS
        for _, v in m.TEXT_NOT_SEED:
            self.assertNotIn(v, used)
        e = {'metrics': {'a': {'b': 164213}}, 'observation': 'x ("b": 164213, "c": 1) y'}
        w = ('metrics.a.b', 'observation:"b": 164213, "c": 1')
        self.assertTrue(m.text_not_seed(e, json.dumps(e), '164213', w))
        self.assertFalse(m.text_not_seed(e, json.dumps(e), '164213', w[:1]))                  # count must match
        e2 = dict(e, observation='seed 164213')
        self.assertFalse(m.text_not_seed(e2, json.dumps(e2), '164213', w))
        e3 = {'metrics': {'a': {'b': 164213}}}
        self.assertTrue(m.text_not_seed(e3, json.dumps(e3), '164213', 'metrics.a.b'))
        self.assertFalse(m.text_not_seed(e3, json.dumps(e3), '164213', 'metrics.a.c'))

    def test_arms_same_model(self):
        for p in m.PARENTS:
            self.assertEqual(m.model_path(m.cand(p, m.A1)), m.model_path(m.cand(p, m.A2)))
            self.assertEqual(m.who_of_arm(m.cand(p, m.A2)), m.A2)
            self.assertEqual(m.who_of_arm(m.cand(p, m.ALD)), m.ALD)
            self.assertEqual(m.who_of_arm(f'm121_comb_of_{p}'), m.A1)
        with self.assertRaises(ValueError):
            m.who_of_arm('m126_a2_of_48600')

    def test_queues(self):
        q1 = m.run_specs('cp1', 48500)
        self.assertEqual(len(q1), 48)
        self.assertEqual(sum(1 for x in q1 if m.who_of_arm(x[1]) == m.A2), 24)
        q2 = m.run_specs('cp2', 48500)
        self.assertEqual(len(q2), 48)
        self.assertTrue(all(m.who_of_arm(x[1]) == m.A2 and x[5] for x in q2))

    def test_identities_point_at_m121(self):
        for k, v in m.IDENTITIES.items():
            self.assertIn('m121-cp1-20261213/cp1-48600/cp1', str(v[4]))
            self.assertIn('m121_comb_of_48600', str(v[4]))
            self.assertEqual(m.who_of_arm(v[0]), m.ALD if k.startswith('ald') else m.A1)
        self.assertIn('m121-cp2-20261213', str(m.ref_dev_prefix('s5e', 48600, 42152)))

    @unittest.skipUnless(HAVE_TORCH, 'numpy needed (tti_fork_lasermo import)')
    def test_members_match_module(self):
        import tti_fork_lasermo as lm
        self.assertEqual(m.MEMBERS, lm.MEMBERS)

    def test_selected_member(self):
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d) / 's.json'
            f.write_text(json.dumps({'verdict': 'PASS', 'selected_member': ['fd2', 1.0]}))
            self.assertEqual(m.selected_member(f), ('fd2', 1.0))
            f.write_text(json.dumps({'verdict': 'FALSIFIED at step 0', 'selected_member': ['fd2', 1.0]}))
            with self.assertRaises(SystemExit):
                m.selected_member(f)
            f.write_text(json.dumps({'verdict': 'PASS', 'selected_member': ['fd3', 1.0]}))
            with self.assertRaises(SystemExit):
                m.selected_member(f)


class Gate(unittest.TestCase):
    PRE = {'kind': 'experiment_plan', 'intervention': 'M129 preregistration (lane B)', 'event_id': 'T-1'}
    CP1U = {'kind': 'measurement', 'intervention': 'M129 CP1 (lane B)', 'status': 'succeeded', 'event_id': 'T-2',
            'metrics': {'cp1_unambiguous': True, 'cp1_pass': True}}

    @staticmethod
    def _ns(**kw):
        d = dict(seed=42152, stage=5, difficulty=1, arm='bomb', cand='m129_lm_of_48600', identity=False, dev=True,
                 check=False)
        d.update(kw)
        return types.SimpleNamespace(**d)

    def test_marks(self):
        self.assertEqual((m.m112.AMEND_A_MARK, m.m112.CP1_MARK, m.m112.PREREG_MARK),
                         ('M129 Amendment A', 'M129 CP1', 'M129 preregistration'))

    def test_dev_only_after_unambiguous_cp1(self):
        P, C = self.PRE, self.CP1U
        self.assertEqual(m.m112.cp2_gate([P, C]), 'T-2')
        self.assertIsNone(m.m112.cp2_gate([P]))
        self.assertTrue(m.m112.seed_allowed(self._ns(), events=[P, C]))
        self.assertFalse(m.m112.seed_allowed(self._ns(), events=[P]))
        self.assertFalse(m.m112.seed_allowed(self._ns(seed=43032), events=[P, C]))

    def test_val_seeds_own_block_only(self):
        self.assertTrue(m.m112.seed_allowed(self._ns(seed=164000, dev=False), events=[self.PRE]))
        self.assertFalse(m.m112.seed_allowed(self._ns(seed=164000, dev=False), events=[]))
        self.assertFalse(m.m112.seed_allowed(self._ns(seed=162000, dev=False), events=[self.PRE]))
        self.assertFalse(m.m112.seed_allowed(self._ns(seed=154000, dev=False), events=[self.PRE]))
        self.assertTrue(m.m112.seed_allowed(self._ns(seed=146000, dev=False, identity=True,
                                                     cand='m129_a1_of_48600'), events=[]))
        self.assertTrue(m.m112.seed_allowed(self._ns(seed=164990, dev=False, check=True), events=[]))

    def test_records(self):
        with tempfile.TemporaryDirectory() as d:
            pre = pathlib.Path(d) / 'x'
            rec = {'mode': 'fd2', 'margin': 1.0, 'enabled': True, 'calls': 26, 'actions_changed': 7,
                   'first_change': 4}
            pathlib.Path(f'{pre}.lasermo.json').write_text(json.dumps(rec))
            x = {'prefix': pre, 'ep': {'decisions': 25}}
            self.assertTrue(m.lasermo_record_ok(x, member=('fd2', 1.0))[0])
            self.assertFalse(m.lasermo_record_ok(x, member=('fd1', 1.0))[0])
            self.assertFalse(m.lasermo_record_ok(x, enabled=False, member=('fd2', 1.0))[0])
            self.assertFalse(m.lasermo_record_ok(dict(x, ep={'decisions': 27}), member=('fd2', 1.0))[0])
            pathlib.Path(f'{pre}.lasermo.json').write_text(json.dumps(dict(rec, enabled=False, actions_changed=0)))
            self.assertTrue(m.lasermo_record_ok(x, enabled=False, member=('fd2', 1.0))[0])


@unittest.skipUnless(HAVE_TORCH, 'numpy + torch needed (native_rl.torch_ppo import)')
class Layer(unittest.TestCase):
    def test_arm_and_ald(self):
        import tti_fork2 as f2
        import tti_fork_comb as fc
        import tti_fork_lasermo as lm
        import test_tti_fork_lasermo as tl
        from native_rl import torch_ppo
        orig, env0 = fc.first_hit, torch_ppo.TaiseiEnv
        try:
            for enabled in (True, False):
                with tempfile.TemporaryDirectory() as d:
                    fc.first_hit, torch_ppo.TaiseiEnv = orig, env0
                    rec = m.install_lasermo(str(pathlib.Path(d) / 'x'), 'fd1', 0.0, enabled=enabled)
                    with self.assertRaises(RuntimeError):
                        m.install_lasermo(str(pathlib.Path(d) / 'y'), 'fd1', 0.0)
                    ph, lh = f2.ProjectileHistory(), lm.LaserHistory()
                    out = []
                    for f in range(3):
                        s = tl.vbeam(100.0 + 4.0 * f, 100 + f)
                        ph.push(s)
                        lh.push(s)
                        c, info = fc.first_hit(s, ph, tele=True)
                        out.append((c, info, s))
                    c, info, s = out[-1]
                    c0, info0 = orig(s, ph, tele=True)
                    want = fc.combine(c0, lm.lasermo_first_hit(s, lh, 'fd1', 0.0)[0]) if enabled else c0
                    self.assertEqual(list(c), list(want))
                    self.assertEqual(info['first_fork2'], info0['first_fork2'])
                    self.assertEqual(rec['calls'], 3)
                    self.assertEqual(rec['first_change'] is not None, enabled)
                    self.assertEqual(rec['actions_changed'] > 0, enabled)
                    self.assertGreater(rec['would_change_calls'], 0)
                    with self.assertRaises(RuntimeError):
                        fc.first_hit(s, ph, tele=False)
        finally:
            fc.first_hit, torch_ppo.TaiseiEnv = orig, env0


if __name__ == '__main__':
    unittest.main()
