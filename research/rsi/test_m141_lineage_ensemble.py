"""Tests for research/rsi/m141_lineage_ensemble.py (M141) and fresh_eval_common.py: pins and binding, arms and members,
the averaging rule (hand-computed; torch only), criteria from brief 2026-12-15-b lane B section 1, queue, shards, budget,
seed gate, paired report. Imports only; no native library."""
import argparse
import importlib.util
import math
import pathlib
import sys
import unittest
from fractions import Fraction as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import fresh_eval_common as fec  # noqa: E402
import m141_lineage_ensemble as m  # noqa: E402

TORCH = importlib.util.find_spec('torch') is not None
PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M141 preregistration (lane B)'}


def ns(cand, stage, seed, diff=3, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity,
                              check=check, arm=arm)


def cp1_event(status='succeeded', verdict='OPEN', arm='ens6', task='M141'):
    return {'event_id': 'T-2', 'kind': 'measurement', 'status': status, 'intervention': f'{task} CP1 (lane B)',
            'metrics': {'task': task, 'checkpoint': 'CP1', 'cp1_verdict': verdict, 'chosen_arm': arm}}


def st(c3, c4, mean, n):
    return {'s3h': {'clears': c3, 'n': n, 'mean': F(mean)}, 's4h': {'clears': c4, 'n': n, 'mean': F(mean)}}


class Binding(unittest.TestCase):
    def test_pins_and_names(self):
        m.check_m137()
        m.m137.check_pins()
        m.bind()
        self.assertEqual((m.m112.TASK_ID, m.m112.GROUPS, m.m112.ME), ('M141', ('s3h', 's4h'), m.ME))
        self.assertEqual([m.m112.STAGES[g][:3] for g in m.GROUPS], [(3, 3, 20_000), (4, 3, 20_000)])
        self.assertEqual(m.m112.EP_WORST[20_000], m.EP)

    def test_members(self):
        late = [f'm137_comb_of_{p}' for p in (48500, 48600, 48700)]
        self.assertEqual(m.members('m141_ens3_of_0'), late)
        self.assertEqual(m.members('m141_ens6_of_0'), late + [f'm106_bomb_of_{p}' for p in (48500, 48600, 48700)])
        self.assertEqual(m.members('m141_tri_of_48600'), ['m137_comb_of_48600'] * 3)
        self.assertEqual(m.members('m141_ref_of_48700'), ['m137_comb_of_48700'])
        self.assertEqual(m.model_path('m141_ref_of_48600'), m.m115.model_path('m111_late_of_48600'))
        for c in m.ALL_CANDS:
            for n in m.members(c):
                self.assertEqual(fec.sha256(m.m137.model_path(n)), m.m137.committed_model_sha(n))
        with self.assertRaises(ValueError):
            m.who_of_arm('m141_ens3_of_48500')


@unittest.skipUnless(TORCH, 'torch not installed')
class Averaging(unittest.TestCase):
    def test_hand_computed(self):
        import torch
        # softmax(log[1,2,1]) = [1/4, 1/2, 1/4]; softmax(log[6,1,1]) = [3/4, 1/8, 1/8] -> mean [1/2, 5/16, 3/16]
        a, b = torch.tensor([[0.0, math.log(2), 0.0]]), torch.tensor([[math.log(6), 0.0, 0.0]])
        g = m.log_mean_softmax([a, b])
        self.assertEqual(g.dtype, torch.float32)
        for x, y in zip(g.exp()[0].tolist(), [1 / 2, 5 / 16, 3 / 16]):
            self.assertAlmostEqual(x, y, places=6)
        self.assertTrue(m.ensemble_unit_check()['ok'])

    def test_probabilities_not_logits(self):
        import torch
        # logit averaging would pick action 1 ([1, 4, 0] / 3); probability averaging picks action 0
        ls = [torch.tensor([[3.0, 2.0, 0.0]]), torch.tensor([[3.0, 2.0, 0.0]]), torch.tensor([[-3.0, 0.0, 0.0]])]
        self.assertEqual(int(m.log_mean_softmax(ls).argmax()), 0)
        self.assertEqual(int(torch.stack(ls).mean(0).argmax()), 1)

    def test_no_underflow(self):
        import torch
        g = m.log_mean_softmax([torch.tensor([[0.0, -400.0]])] * 3)
        self.assertTrue(bool(torch.isfinite(g).all()))

    def test_module(self):
        import torch
        from torch import nn

        class Base(nn.Module):
            def __init__(self, *_):
                raise AssertionError('the base constructor must not run')

        class Stub(nn.Module):
            def __init__(self, mv, sk, v):
                super().__init__()
                self.o = tuple(torch.tensor([x]) for x in (mv, sk)) + (torch.tensor([v]),)

            def forward(self, x):
                return self.o
        e = m.make_ensemble([Stub([0.0, 1.0], [0.0, 0.0, 2.0], 1.0), Stub([3.0, 0.0], [1.0, 0.0, 0.0], 4.0)], Base)
        self.assertIsInstance(e, Base)
        mv, sk, v = e(torch.zeros(1, 2))
        self.assertEqual((tuple(mv.shape), tuple(sk.shape), v.tolist()), ((1, 2), (1, 3), [2.5]))
        self.assertAlmostEqual(float(mv.exp().sum()), 1.0, places=6)
        self.assertAlmostEqual(float(sk.exp().sum()), 1.0, places=6)
        self.assertEqual(len(e.last_moves), 2)

    def test_schema_gate(self):
        import torch
        meta = {'input_dim': 612, 'actions': 18, 'skills': 3, 'width': 128, 'policy_type': 'skill',
                'skill_action_mask_version': 'v', 'model': {'w': torch.zeros(2, 3)}}
        m.check_schemas([meta, dict(meta)], 'v')
        for bad in ({'input_dim': 546}, {'skill_action_mask_version': None}, {'architecture': 'x'},
                    {'model': {'w': torch.zeros(2, 4)}}):
            with self.assertRaises(RuntimeError):
                m.check_schemas([meta, dict(meta, **bad)], 'v')
        with self.assertRaises(RuntimeError):
            m.check_schemas([meta, meta], 'other')


class Rules(unittest.TestCase):
    REF = st(33, 12, 13_000, 96)                                         # rates 34.375 % and 12.5 %

    def test_measures(self):
        x = m.measures(st(16, 8, 13_650, 32), self.REF)
        self.assertEqual(x['delta'], (F(16, 32) - F(33, 96) + F(8, 32) - F(12, 96)) / 2)
        self.assertEqual(x['R'], F(105, 100))

    def cp1(self, e3, e6, gen=True):
        return m.cp1_rule({'ref': self.REF, 'ens3': e3, 'ens6': e6}, gen)

    def test_cp1(self):
        r = self.cp1(st(14, 7, 13_260, 32), st(11, 4, 14_000, 32))
        self.assertEqual((r['chosen_arm'], r['verdict'], r['self_continue']), ('ens3', 'OPEN', True))
        self.assertEqual(self.cp1(st(14, 7, 13_260, 32), st(11, 4, 1, 32), gen=False)['verdict'], 'INTEGRITY_STOP')
        self.assertEqual(self.cp1(st(14, 7, 13_259, 32), st(11, 4, 1, 32))['verdict'], 'MISS')       # R < 1.02
        self.assertEqual(self.cp1(st(12, 6, 14_000, 32), st(11, 4, 1, 32))['verdict'], 'MISS')       # delta < 5 pp
        self.assertEqual(self.cp1(st(11, 4, 14_000, 32), st(20, 9, 12_999, 32))['verdict'], 'FALSIFIED')
        self.assertEqual(self.cp1(st(10, 4, 14_000, 32), st(12, 4, 13_000, 32))['verdict'], 'MISS')
        t = self.cp1(st(14, 7, 13_500, 32), st(14, 7, 13_500, 32))
        self.assertEqual(t['chosen_arm'], 'ens3')                                                     # full tie
        self.assertEqual(self.cp1(st(14, 7, 13_500, 32), st(14, 7, 13_501, 32))['chosen_arm'], 'ens6')

    def test_cp2(self):
        ref = st(48, 24, 10_000, 144)                                    # mean rate 25 %
        ok = st(20, 14, 10_500, 48)                                      # (41.67 + 29.17) / 2 = 35.4 %
        self.assertEqual(m.cp2_rule(ok, ref, True, True)['verdict'], 'SUPPORTED')
        self.assertEqual(m.cp2_rule(ok, ref, False, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(ok, ref, True, False)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(st(20, 14, 10_499, 48), ref, True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(st(20, 13, 10_500, 48), ref, True, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(st(16, 8, 11_000, 48), ref, True, True)['verdict'], 'FALSIFIED')
        self.assertEqual(m.cp2_rule(st(30, 30, 9_999, 48), ref, True, True)['verdict'], 'FALSIFIED')


class Queue(unittest.TestCase):
    def test_cp1(self):
        s = m.run_specs('cp1')
        self.assertEqual((len(s), len(set((x[1], x[4]) for x in s))), (224, 224))
        self.assertFalse(any(x[0] == 's3h' and 'ref' in x[1] for x in s))
        sh = [fec.shard_of(s, i, 9) for i in range(9)]
        self.assertEqual(sorted(x for p in sh for x in p), sorted(s))
        self.assertEqual(max(map(len, sh)) * m.EP, m.CP1_SHARD_STOP)

    def test_cp2(self):
        s = m.run_specs('cp2', 'ens6')
        self.assertEqual((len(s), sum(x[5] for x in s)), (416, 32))
        self.assertEqual(sum('ref' in x[1] for x in s), 288)
        self.assertFalse(any(x[5] and 'ref' in x[1] for x in s))
        with self.assertRaises(SystemExit):
            m.run_specs('cp2', None)

    def test_launch(self):
        r = m.cp2_launch(3_000_000, 2_800_000, 224, 'ens3')
        self.assertEqual((r['ok'], r['largest_shard'], r['per_shard_stop']), (True, 47, (11_400_000 - 3_000_000 - 40_030) // 9))
        self.assertLessEqual(3_000_000 + 9 * r['per_shard_stop'] + m.REPLAY_RESERVE, 11_400_000)
        self.assertFalse(m.cp2_launch(4_800_000, 4_480_000, 224, 'ens3')['ok'])


class Seeds(unittest.TestCase):
    def test_gate(self):
        ok = m.seed_allowed
        self.assertTrue(ok(ns('m141_ens3_of_0', 3, 168100), [PRE]))
        self.assertTrue(ok(ns('m141_ref_of_48500', 4, 169031), [PRE]))
        self.assertFalse(ok(ns('m141_ref_of_48500', 3, 168100), [PRE]))                    # committed, not re-run
        self.assertFalse(ok(ns('m141_ens3_of_0', 3, 168100), []))
        self.assertFalse(ok(ns('m141_ens3_of_0', 4, 168100), [PRE]))
        self.assertFalse(ok(ns('m141_ens3_of_0', 4, 43048), [PRE]))
        self.assertFalse(ok(ns('m141_ens3_of_0', 3, 168100, diff=2), [PRE]))
        self.assertFalse(ok(ns('m141_tri_of_48600', 3, 168100), [PRE]))
        self.assertTrue(ok(ns('m141_tri_of_48600', 3, 168100, identity=True), []))
        self.assertTrue(ok(ns('m141_ref_of_48600', 4, 42152, identity=True), []))
        self.assertFalse(ok(ns('m141_ref_of_48600', 3, 42152, identity=True), []))
        self.assertTrue(ok(ns('m141_ens6_of_0', 4, 169993, check=True), []))
        self.assertFalse(ok(ns('m141_ens3_of_0', 4, 169993, check=True), []))

    def test_cp2_gate(self):
        ok, ev = m.seed_allowed, [PRE, cp1_event()]
        c2, dev = ns('m141_ens6_of_0', 3, 169200), ns('m141_ens6_of_0', 4, 42160, dev=True)
        self.assertFalse(ok(c2, [PRE]) or ok(dev, [PRE]))
        self.assertTrue(ok(c2, ev) and ok(dev, ev) and ok(ns('m141_ref_of_48700', 4, 169347), ev))
        self.assertFalse(ok(ns('m141_ens3_of_0', 3, 169200), ev))
        self.assertFalse(ok(ns('m141_ref_of_48700', 4, 42160, dev=True), ev))
        for bad in (cp1_event(status='failed'), cp1_event(verdict='MISS'), cp1_event(task='M140')):
            self.assertFalse(ok(c2, [PRE, bad]))
        amend = {'event_id': 'T-3', 'kind': 'experiment_plan', 'intervention': 'M141 Amendment A', 'parent_ids': ['T-2']}
        self.assertTrue(ok(c2, [PRE, cp1_event(verdict='MISS'), amend]))

    def test_blocks(self):
        new = [s for cp in ('cp1', 'cp2') for g in m.GROUPS for s in m.SEEDS[cp][g] if not (cp == 'cp1' and g == 's3h')]
        new += list(m.PIPE.values())
        self.assertEqual(len(new), len(set(new)))
        self.assertTrue(all(169000 <= s <= 169999 for s in new))


class Common(unittest.TestCase):
    def test_small(self):
        self.assertEqual(fec.first_difference([1, 2], [1, 2]), None)
        self.assertEqual(fec.first_difference([1, 2], [1, 3]), 1)
        self.assertEqual(fec.first_difference([1, 2], [1]), 1)
        self.assertEqual(fec.wilson(33, 96), [0.2564, 0.4431])
        with self.assertRaises(ValueError):
            fec.shard_of([1], 3, 3)

    def test_paired(self):
        ens = {(0, 1): (True, 20_000), (0, 2): (False, 5_000)}
        ref = {(p, s): (p == 48500 and s == 1, 20_000 if p == 48500 and s == 1 else 6_000)
               for p in m.PARENTS for s in (1, 2)}
        r = m.paired(ens, ref)
        self.assertEqual((r['48500']['both'], r['48600']['only_ens'], r['48700']['neither']), (1, 1, 1))
        self.assertEqual(r['vs_lineage_mean_value'], {'ens_higher': 1, 'ens_lower': 1})
        self.assertEqual(r['ens_clears_by_n_ref_lineages_clearing'], {'0': [0, 1], '1': [1, 1], '2': [0, 0], '3': [0, 0]})


if __name__ == '__main__':
    unittest.main()
