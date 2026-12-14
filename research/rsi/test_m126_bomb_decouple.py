"""Tests for research/rsi/m126_bomb_decouple.py (M126: CP1 / CP2 rules from brief 2026-12-14, CP2 launch, arms /
candidates, seed gate wiring, the step-0 rule-field check, the ARM2 decoupled rule (fork2 fields drive the unchanged
pinned bomb_rule; fail-closed sync), the ARM1 / ARM2 prefix agreement, record checks). Needs the pinned M121 / M115 /
M112 drivers (imports only); the decoupling test needs numpy + torch (skipped without)."""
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
import m126_bomb_decouple as m  # noqa: E402

HAVE_TORCH = importlib.util.find_spec('torch') is not None and importlib.util.find_spec('numpy') is not None


def vals(s5, s6, s3, ref=(100, 100, 100), n=4):
    return {'s5e': {m.A1: [ref[0]] * n, m.A2: [s5] * n}, 's6e': {m.A1: [ref[1]] * n, m.A2: [s6] * n},
            's3n': {m.A1: [ref[2]] * n, m.A2: [s3] * n}}


FEWER = {m.A1: 10, m.A2: 9}
MORE = {m.A1: 9, m.A2: 9}
ALL_OK = {'s5e': True, 's6e': True, 's3n': True}


class Rules(unittest.TestCase):
    def test_cp1(self):
        r = m.cp1_rule(vals(100, 108, 98), FEWER, True)
        self.assertEqual(r['verdict'], 'PASS_UNAMBIGUOUS')
        self.assertTrue(r['self_continue'])
        self.assertEqual(m.cp1_rule(vals(100, 107, 100), FEWER, True)['verdict'], 'PASS_STOP')   # S6E < 1.08
        self.assertEqual(m.cp1_rule(vals(99, 120, 100), FEWER, True)['verdict'], 'PASS_STOP')    # S5E < 1.00
        self.assertEqual(m.cp1_rule(vals(100, 120, 97), FEWER, True)['verdict'], 'PASS_STOP')    # S3N < 0.98
        self.assertEqual(m.cp1_rule(vals(97, 104, 97), FEWER, True)['verdict'], 'PASS_STOP')
        self.assertEqual(m.cp1_rule(vals(100, 120, 100), MORE, True)['verdict'], 'MISS_STOP')    # rule Bombs not fewer
        self.assertEqual(m.cp1_rule(vals(96, 120, 100), FEWER, True)['verdict'], 'MISS_STOP')    # S5E < 0.97
        self.assertEqual(m.cp1_rule(vals(100, 103, 100), FEWER, True)['verdict'], 'MISS_STOP')   # S6E < 1.04
        self.assertEqual(m.cp1_rule(vals(100, 120, 96), FEWER, True)['verdict'], 'MISS_STOP')    # S3N < 0.97
        self.assertEqual(m.cp1_rule(vals(120, 99, 120), FEWER, True)['verdict'], 'FALSIFIED')    # S6E < 1.00
        self.assertEqual(m.cp1_rule(vals(120, 99, 120), MORE, True)['verdict'], 'FALSIFIED')
        bad = m.cp1_rule(vals(100, 110, 100), FEWER, False)                                       # non-genuine clear
        self.assertEqual(bad['verdict'], 'PASS_UNAMBIGUOUS')
        self.assertTrue(bad['integrity_stop'])
        self.assertFalse(bad['self_continue'])

    def test_final(self):
        ok = m.final_rule(vals(100, 104, 97), 20, True, ALL_OK)
        self.assertEqual(ok['verdict'], 'SUPPORTED')
        self.assertEqual(ok['pooled_s56_ratio'], F(204, 200))
        self.assertEqual(m.final_rule(vals(100, 104, 97), 19, True, ALL_OK)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(vals(100, 104, 96), 20, True, ALL_OK)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(vals(100, 104, 97), 20, False, ALL_OK)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(vals(100, 104, 97), 20, True, dict(ALL_OK, s6e=False))['verdict'],
                         'INDETERMINATE')
        self.assertEqual(m.final_rule(vals(100, 103, 100), 25, True, ALL_OK)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.final_rule(vals(99, 104, 100), 25, True, ALL_OK)['verdict'], 'INDETERMINATE')  # pooled
        self.assertEqual(m.final_rule(vals(120, 99, 120), 25, True, ALL_OK)['verdict'], 'FALSIFIED')
        r = m.final_rule(vals(200, 100, 100, ref=(200, 50, 100)), 20, True, ALL_OK)
        self.assertEqual(r['pooled_s56_ratio'], F(300, 250))

    def test_rule_bombs_and_capability(self):
        src = {'rule': {'confirmed': 5, 'steps': 6}, 'learned': {'confirmed': 7}, 'both': {'confirmed': 2}}
        self.assertEqual(m.rule_bombs_confirmed(src), 7)
        self.assertTrue(m.s6_capability(3, True))
        self.assertFalse(m.s6_capability(2, True) or m.s6_capability(5, False))

    def test_launch(self):
        ok, stop, _ = m.cp2_launch(3_000_000, {p: 450_000 for p in m.PARENTS})
        self.assertTrue(ok)
        self.assertEqual(stop, 1_280_720)
        ok, stop, _ = m.cp2_launch(3_500_000, {p: 400_000 for p in m.PARENTS})
        self.assertEqual(stop, (7_200_000 - 3_500_000 - 160_090) // 3)
        self.assertFalse(m.cp2_launch(3_000_000, {48500: 700_000, 48600: 1, 48700: 1})[0])

    def test_divergence_and_prefix(self):
        self.assertIsNone(m.first_divergence([0, 1, 0], [0, 1, 0]))
        self.assertEqual(m.first_divergence([0, 1, 0], [0, 0, 0]), 1)
        t = [[i % 18, i % 18, 0, 1, 1, 0] for i in range(10)]
        s = [[i % 18, i % 18, 0, None, None, 0] for i in range(10)]
        self.assertTrue(m.prefix_agreement(t, t, s, s, [3], [3], None))
        self.assertFalse(m.prefix_agreement(t, t, s, s, [3], [4], None))
        t2 = [list(r) for r in t[:5]] + [[5, 5, 0, 1, 0, 0]] + [[0, 0, 0, 0, 0, 1]] * 2      # diverges after d = 5
        s2 = [list(r) for r in s[:6]] + [[1, 1, 0, None, None, 0]]
        self.assertTrue(m.prefix_agreement(t, t2, s, s2, [2, 5], [2], 5))
        self.assertFalse(m.prefix_agreement(t, t2, s, s2, [1, 5], [2], 5))       # Bomb steps before d differ
        t3 = [list(r) for r in t2]
        t3[4][0] = 9
        self.assertFalse(m.prefix_agreement(t, t3, s, s2, [2, 5], [2], 5))
        self.assertFalse(m.prefix_agreement(t, t2[:5], s, s2, [], [], 5))

    def test_phase_entry_stock(self):
        e = [[0, 0, 0, 3], [100, 1, 3, 3], [400, 1, 11, 1], [600, 1, 12, 0]]
        self.assertEqual(m.phase_entry_stock(e), 1)
        self.assertIsNone(m.phase_entry_stock(e[:2]))
        self.assertEqual(m.phase_entry_stock([[5, 0, 11, 2], [9, 1, 11, 0]]), 0)   # boss must be active


class Wiring(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(m.STAGES['s5e'][3], list(range(162000, 162008)))
        self.assertEqual(m.STAGES['s6e'][3], list(range(162100, 162108)))
        self.assertEqual(m.STAGES['s3n'][3], list(range(162200, 162208)))
        self.assertEqual(m.PIPE, {'s5e': 162990, 's6e': 162991, 's3n': 162992})
        self.assertEqual((m.CP1_JOB_WORST, m.CP2_ARM_JOB_WORST, m.IDENTITY_WORST, m.REPLAY_RESERVE),
                         (1_280_720, 1_280_720, 80_045, 80_045))
        self.assertEqual((m.BUDGET, m.TOTAL_HARD_STOP, m.CHECKS_LIMIT), (6_000_000, 7_200_000, 300_000))
        self.assertEqual(m.CP2_S5_CLEARS, 20)
        self.assertEqual((m.CP1_S6, m.UN_S6, m.UN_S3N, m.CP2_S6), (F(104, 100), F(108, 100), F(98, 100), F(104, 100)))
        self.assertEqual(m.m112.TASK_ID, 'M126')
        self.assertEqual(m.m112.LANE_B, (160000, 169999))
        self.assertEqual(m.JOBS, {'cp1': 'm126-cp1-20261214', 'cp2': 'm126-cp2-20261214'})
        for x in m.STAGES['s5e'][3] + m.STAGES['s6e'][3] + m.STAGES['s3n'][3] + m.PIPELINE_SEEDS:
            self.assertTrue(162000 <= x <= 162999)
        self.assertNotIn(43032, m.STAGES['s5e'][3] + m.DEV_SEEDS + m.PIPELINE_SEEDS)

    def test_text_not_seed_exceptions_are_exact(self):
        self.assertEqual(sorted(m.TEXT_NOT_SEED), [('T-20261026-41', 162246), ('T-20261128-235', 162654),
                                                   ('T-20261128-247', 162722), ('T-20261128-77', 162396)])
        used = m.STAGES['s5e'][3] + m.STAGES['s6e'][3] + m.STAGES['s3n'][3] + m.PIPELINE_SEEDS
        for _, v in m.TEXT_NOT_SEED:
            self.assertNotIn(v, used)
        e = {'metrics': {'a': {'b': 162396}}}
        self.assertTrue(m.text_not_seed(e, json.dumps(e), '162396', 'metrics.a.b'))
        self.assertFalse(m.text_not_seed(e, json.dumps(e), '162396', 'metrics.a.c'))
        e2 = {'metrics': {'a': {'b': 162396}}, 'note': 'seed 162396'}
        self.assertFalse(m.text_not_seed(e2, json.dumps(e2), '162396', 'metrics.a.b'))      # occurs twice
        h = {'description': 'zip sha256 ' + 'ab' * 10 + '162246' + 'cd' * 26 + 'e'}
        self.assertTrue(m.text_not_seed(h, json.dumps(h), '162246', 'sha256_hex'))
        h2 = {'description': 'seed 162246'}
        self.assertFalse(m.text_not_seed(h2, json.dumps(h2), '162246', 'sha256_hex'))

    def test_arms_same_model(self):
        for p in m.PARENTS:
            self.assertEqual(m.model_path(m.cand(p, m.A1)), m.model_path(m.cand(p, m.A2)))
            self.assertEqual(m.who_of_arm(m.cand(p, m.A2)), m.A2)
            self.assertEqual(m.who_of_arm(m.cand(p, m.A2F2)), m.A2F2)
            self.assertEqual(m.who_of_arm(f'm121_comb_of_{p}'), m.A1)     # committed M121 ARM = CP2 REF
        with self.assertRaises(ValueError):
            m.who_of_arm('m121_f2_of_48600')

    def test_queues(self):
        q1 = m.run_specs('cp1', 48500)
        self.assertEqual(len(q1), 48)
        self.assertEqual(sum(1 for x in q1 if m.who_of_arm(x[1]) == m.A2), 24)
        q2 = m.run_specs('cp2', 48500)
        self.assertEqual(len(q2), 48)
        self.assertTrue(all(m.who_of_arm(x[1]) == m.A2 and x[5] for x in q2))
        self.assertEqual(sorted({x[4] for x in q2}), list(range(42152, 42168)))

    def test_identities_point_at_m121(self):
        for k, v in m.IDENTITIES.items():
            self.assertIn('m121-cp1-20261213', str(v[4]))
            self.assertEqual(m.who_of_arm(v[0]), m.A2F2 if k.startswith('a2f2') else m.A1)
            self.assertIn('m121_f2_of_48600' if k.startswith('a2f2') else 'm121_comb_of_48600', str(v[4]))
        self.assertIn('m121-cp2-20261213', str(m.ref_dev_prefix('s5e', 48600, 42152)))
        self.assertIn('m121_comb_of_48600', str(m.ref_dev_prefix('s5e', 48600, 42152)))

    def test_rule_reads_guard_row(self):
        ok, det = m.rule_reads_guard_row()
        self.assertTrue(ok, det)
        self.assertEqual((det['row_t_new_index'], det['row_fallback_index'], det['t_bomb']), (4, 5, 10))


class Gate(unittest.TestCase):
    PRE = {'kind': 'experiment_plan', 'intervention': 'M126 preregistration (lane B)', 'event_id': 'T-1'}
    CP1U = {'kind': 'measurement', 'intervention': 'M126 CP1 (lane B)', 'status': 'succeeded', 'event_id': 'T-2',
            'metrics': {'cp1_unambiguous': True, 'cp1_pass': True}}

    @staticmethod
    def _ns(**kw):
        d = dict(seed=42152, stage=5, difficulty=1, arm='bomb', cand='m126_a2_of_48600', identity=False, dev=True,
                 check=False)
        d.update(kw)
        return types.SimpleNamespace(**d)

    def test_marks(self):
        self.assertEqual((m.m112.AMEND_A_MARK, m.m112.CP1_MARK, m.m112.PREREG_MARK),
                         ('M126 Amendment A', 'M126 CP1', 'M126 preregistration'))

    def test_dev_only_after_unambiguous_cp1(self):
        P, C = self.PRE, self.CP1U
        self.assertEqual(m.m112.cp2_gate([P, C]), 'T-2')
        self.assertIsNone(m.m112.cp2_gate([P]))
        self.assertIsNone(m.m112.cp2_gate([P, dict(C, intervention='M121 CP1 (lane B)')]))     # other task's CP1
        self.assertTrue(m.m112.seed_allowed(self._ns(), events=[P, C]))
        self.assertFalse(m.m112.seed_allowed(self._ns(), events=[P]))
        self.assertFalse(m.m112.seed_allowed(self._ns(seed=43032), events=[P, C]))   # sealed never

    def test_val_seeds_own_block_only(self):
        self.assertTrue(m.m112.seed_allowed(self._ns(seed=162000, dev=False), events=[self.PRE]))
        self.assertFalse(m.m112.seed_allowed(self._ns(seed=162000, dev=False), events=[]))         # prereg first
        self.assertFalse(m.m112.seed_allowed(self._ns(seed=146000, dev=False), events=[self.PRE]))  # M121 block
        self.assertFalse(m.m112.seed_allowed(self._ns(seed=153000, dev=False), events=[self.PRE]))  # lane A block
        # M121's 146000 only as the declared ARM1 identity re-run of a committed M121 episode
        self.assertTrue(m.m112.seed_allowed(self._ns(seed=146000, dev=False, identity=True,
                                                     cand='m126_a1_of_48600'), events=[]))
        self.assertFalse(m.m112.seed_allowed(self._ns(seed=146001, dev=False, identity=True,
                                                      cand='m126_a1_of_48600'), events=[]))
        self.assertTrue(m.m112.seed_allowed(self._ns(seed=162990, dev=False, check=True), events=[]))

    def test_records(self):
        with tempfile.TemporaryDirectory() as d:
            pre = pathlib.Path(d) / 'x'
            rec = {'decisions': 25, 'rule_calls': 25, 'slot_left': False, 'fires_fork2': 2,
                   'requests': [[3, 2, 5, 5], [9, 1, 7, None]]}
            pathlib.Path(f'{pre}.decouple.json').write_text(json.dumps(rec))
            x = {'prefix': pre, 'ep': {'decisions': 25}, 'bomb': {'requests': [[3, 2, 5], [9, 1, 30]]}}
            self.assertTrue(m.decouple_record_ok(x)[0])
            self.assertFalse(m.decouple_record_ok(dict(x, bomb={'requests': [[3, 2, 5]]}))[0])
            self.assertFalse(m.decouple_record_ok(dict(x, ep={'decisions': 26}))[0])
            for bad in ({'slot_left': True}, {'rule_calls': 24}, {'fires_fork2': 3}):
                pathlib.Path(f'{pre}.decouple.json').write_text(json.dumps(dict(rec, **bad)))
                self.assertFalse(m.decouple_record_ok(x)[0], bad)
            pathlib.Path(f'{pre}.phase.json').write_text(json.dumps({'observations': 26, 'entries': []}))
            self.assertIsNotNone(m.phase_record(x))
            pathlib.Path(f'{pre}.phase.json').write_text(json.dumps({'observations': 20, 'entries': []}))
            self.assertIsNone(m.phase_record(x))


@unittest.skipUnless(HAVE_TORCH, 'numpy + torch needed (native_rl.torch_ppo import)')
class Decouple(unittest.TestCase):
    """install_decouple on a stand-in CombGuard that makes M121's three shield evaluations (comb, fork2, v1) in M121's
    order; the real pinned tti_shield_bomb.BombGuard and bomb_rule decide."""

    def setUp(self):
        import tti_fork2 as f2
        import tti_shield_bomb as tsb
        import tti_shield_ext
        from native_rl import torch_ppo
        self.f2, self.tsb, self.ext, self.tp = f2, tsb, tti_shield_ext, torch_ppo
        self.saved = (tsb.bomb_rule, tti_shield_ext.shield_action_ext, torch_ppo.TaiseiEnv,
                      sys.modules.get('m93_shield_sweep'))
        self.frames = {}
        ext, sub = tti_shield_ext, f2.substitute_tti
        frames = self.frames

        class CombGuard:
            def __init__(self):
                self.rows = []

            def __call__(self, obs, move):
                x = [0.0] * (f2.TTI_OFFSET + 18)
                lg = [0.0] * 18
                a, over, inf = ext.shield_action_ext(sub(x, frames['comb']), lg, int(move), 30, True)
                ext.shield_action_ext(sub(x, frames['f2']), lg, int(move), 30, True)
                ext.shield_action_ext(x, lg, int(move), 30, True)
                self.rows.append([int(move), int(a), int(over), inf.get('t_chosen'), inf.get('t_new'),
                                  int(inf.get('reason') == 'fallback')])
                return int(a)
        sys.modules['m93_shield_sweep'] = types.SimpleNamespace(ExtGuard=CombGuard)
        self.tmp = tempfile.TemporaryDirectory()
        self.rec = m.install_decouple(str(pathlib.Path(self.tmp.name) / 'ep'))
        self.guard = sys.modules['m93_shield_sweep'].ExtGuard()
        self.state = tsb.BombState(enabled=True)
        self.bg = tsb.BombGuard(self.guard, self.state)

    def tearDown(self):
        self.tsb.bomb_rule, self.ext.shield_action_ext, self.tp.TaiseiEnv, mod = self.saved
        if mod is None:
            sys.modules.pop('m93_shield_sweep', None)
        else:
            sys.modules['m93_shield_sweep'] = mod
        self.tmp.cleanup()

    def decide(self, comb, f2, stock=2):
        self.frames.update(comb=comb, f2=f2)
        obs = {'player': [0.0] * 6 + [float(stock)] + [0.0], 'skill_state': [0.0] * 8}
        a = self.bg(obs, 0)
        fired = self.state.pending
        self.state.pending = False
        self.state.steps += 1
        return a, fired

    def test_rule_uses_fork2_fields(self):
        hit5, free = [5] * 18, [0] * 18
        a, fired = self.decide(hit5, free)            # comb: fallback t_new 5 (would fire); fork2: safe
        self.assertFalse(fired)
        self.assertEqual(self.guard.rows[-1][4:], [5, 1])  # the guard row stays the comb row
        a, fired = self.decide(free, hit5)            # comb safe; fork2 fallback t_new 5 -> fires
        self.assertTrue(fired)
        a, fired = self.decide(hit5, hit5)            # both
        self.assertTrue(fired)
        a, fired = self.decide(hit5, hit5, stock=0)   # stock empty: pinned rule says no
        self.assertFalse(fired)
        r = self.rec
        self.assertEqual((r['decisions'], r['rule_calls'], r['fires_comb'], r['fires_fork2'], r['fires_both'],
                          r['comb_only'], r['fork2_only']), (4, 4, 2, 2, 1, 1, 1))
        self.assertEqual((r['first_outcome_divergence'], r['first_field_disagreement'], r['field_disagreements']),
                         (0, 0, 2))
        self.assertEqual([q[0] for q in self.state.requests], [1, 2])
        self.assertEqual([q[0] for q in r['requests']], [1, 2])
        self.assertEqual(r['fire_comb_decisions'], [0, 2])

    def test_fail_closed(self):
        with self.assertRaises(RuntimeError):
            self.tsb.bomb_rule(1, 5, 2, False)        # no guard decision pending
        self.frames.update(comb=[5] * 18, f2=[0] * 18)
        self.guard(None, 0)
        with self.assertRaises(RuntimeError):
            self.tsb.bomb_rule(0, None, 2, False)     # arguments != the comb row
        with self.assertRaises(RuntimeError):
            self.guard(None, 0)                       # previous slot not consumed


if __name__ == '__main__':
    unittest.main()
