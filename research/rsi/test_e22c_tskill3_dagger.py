"""Tests for M44 / E22c (research/rsi/e22c_tskill3_dagger.py).
Pure tests need only the stdlib; the MappedAdam / switch tests run where numpy + torch are installed; the
recompute test runs once the result evidence is committed."""
import importlib.util
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import e22c_tskill3_dagger as m  # noqa: E402

HAS_NUMPY = importlib.util.find_spec('numpy') is not None
HAS_TORCH = importlib.util.find_spec('torch') is not None and HAS_NUMPY
EVIDENCE = HERE / 'evidence' / 'e22c_tskill3_dagger_20261201'
PRECHECK = HERE / 'evidence' / 'e22c_tskill3_dagger_precheck_20261130'
P = m.PARENTS
CTRL = (6508.1875, 7289.125, 6482.5625)
OK = {'bombs': 0, 'fatal_outward': 1}


def d(*v):
    return dict(zip(P, v))


def scaled(*f):
    return d(*(c * x for c, x in zip(CTRL, f)))


class Constants(unittest.TestCase):
    def test_control_is_committed_e22a(self):
        r = json.loads((m.E22A_DIR / 'result.json').read_text())
        for p, v in zip(P, CTRL):
            self.assertEqual(r['candidates'][m.e22a_cand(p)]['mean_alive'], v)
            self.assertEqual(m.E22A_MEANS[p], v)

    def test_spec(self):
        self.assertEqual((m.HARD_STOP_PER_CANDIDATE, m.HARD_STOP_TOTAL), (600_000, 1_800_000))
        self.assertEqual((m.SUPPORT_MEAN, m.SUPPORT_MIN, m.FATAL_OUTWARD_LIMIT), (0.05, -0.10, 1))
        self.assertEqual(m.PARENTS, [48500, 48600, 48700])
        self.assertEqual(m.EVAL_SEEDS, list(range(42152, 42168)))
        self.assertEqual(m.LAUNCH_NOT_BEFORE.isoformat(), '2026-12-01T00:00:00+08:00')
        self.assertEqual(m.N_NEW, 66)
        self.assertTrue(m.cand(48500).startswith('e22c_t3_of_'))


class Verdict(unittest.TestCase):
    def v(self, surv, guard=None, complete=True):
        return m.verdict_h44(surv, guard or {p: dict(OK) for p in P}, complete)[0]

    def test_supported(self):
        self.assertEqual(self.v(scaled(1.06, 1.06, 1.06)), 'SUPPORTED')
        self.assertEqual(self.v(scaled(1.20, 1.04, 0.91)), 'SUPPORTED')     # mean +5%, 2/3 up, min -9%

    def test_falsified(self):
        self.assertEqual(self.v(scaled(1.0, 1.0, 1.0)), 'FALSIFIED')
        self.assertEqual(self.v(scaled(0.95, 1.02, 1.02)), 'FALSIFIED')

    def test_indeterminate(self):
        self.assertEqual(self.v(scaled(1.04, 1.04, 1.04)), 'INDETERMINATE')   # below +5%
        self.assertEqual(self.v(scaled(1.30, 1.0, 0.89)), 'INDETERMINATE')    # one < -10%
        self.assertEqual(self.v(scaled(1.20, 0.99, 0.99)), 'INDETERMINATE')   # only 1/3 up
        self.assertEqual(self.v(scaled(1.1, 1.1, 1.1), complete=False), 'INDETERMINATE')
        self.assertEqual(self.v(dict(list(scaled(1.1, 1.1, 1.1).items())[:2])), 'INDETERMINATE')

    def test_guardrails(self):
        g = {p: dict(OK) for p in P}
        g[48600] = {'bombs': 0, 'fatal_outward': 2}
        self.assertEqual(self.v(scaled(1.1, 1.1, 1.1), g), 'INDETERMINATE')
        g[48600] = {'bombs': 1, 'fatal_outward': 0}
        self.assertEqual(self.v(scaled(1.1, 1.1, 1.1), g), 'INDETERMINATE')
        g[48600] = {'bombs': 0, 'fatal_outward': None}
        self.assertEqual(self.v(scaled(1.1, 1.1, 1.1), g), 'INDETERMINATE')
        g[48600] = {'bombs': 1, 'fatal_outward': 9}
        self.assertEqual(self.v(scaled(0.9, 1.0, 1.0), g), 'FALSIFIED')       # guardrails do not rescue


class AdamMapping(unittest.TestCase):
    def test_map_positions(self):
        sd = {'state': {0: 'a', 1: 'b', 2: 'c'}, 'param_groups': [{'lr': 1e-3, 'params': [0, 1, 2]}]}
        mapped, pos = m.map_adam_state(sd, 4, 0)
        self.assertEqual(pos, {0: 1, 1: 2, 2: 3})
        self.assertEqual(mapped['state'], {1: 'a', 2: 'b', 3: 'c'})
        self.assertEqual(mapped['param_groups'][0]['params'], [0, 1, 2, 3])
        self.assertEqual(mapped['param_groups'][0]['lr'], 1e-3)
        _, pos = m.map_adam_state(sd, 4, 2)
        self.assertEqual(pos, {0: 0, 1: 1, 2: 3})

    def test_map_refuses(self):
        sd = {'state': {}, 'param_groups': [{'params': [0, 1]}]}
        with self.assertRaises(ValueError):
            m.map_adam_state(sd, 4, 0)
        with self.assertRaises(ValueError):
            m.map_adam_state({'state': {}, 'param_groups': [{'params': [0]}, {'params': [1]}]}, 3, 0)

    def test_prefix_compare(self):
        rows = [{k: i for k in m.e22a.IT0_KEYS} for i in range(5)]
        self.assertTrue(m.prefix_compare(rows, rows, 5)['identical'])
        bad = [dict(r) for r in rows]
        bad[3]['move'] = -1
        r = m.prefix_compare(bad, rows, 5)
        self.assertEqual((r['identical'], r['first_difference']), (False, 3))
        self.assertFalse(m.prefix_compare(rows[:2], rows, 5)['identical'])


@unittest.skipUnless(HAS_TORCH, 'numpy + torch required')
class MappedAdamTorch(unittest.TestCase):
    def test_zero_new_features_bit_identical(self):
        """MappedAdam on the wrapped model with zero new features = plain Adam on the unwrapped model."""
        import copy
        import numpy as np
        import torch
        from native_rl.torch_ppo import SkillActorCritic
        from native_rl import obs_tskill3 as t3
        torch.manual_seed(0)
        plain = SkillActorCritic(546, 18, 3, 128)
        o = torch.optim.Adam(plain.parameters(), lr=1e-3)
        x = torch.randn(64, 546)
        for _ in range(3):                                    # build a non-trivial parent Adam state
            loss = plain(x)[0].logsumexp(-1).mean()
            o.zero_grad(); loss.backward(); o.step()
        sd = copy.deepcopy(o.state_dict())
        wrapped = t3.expand_input(copy.deepcopy(plain), 66)
        names = [n for n, _ in wrapped.named_parameters()]
        self.assertEqual(names[0], 'base.0.w_new')
        params = list(wrapped.parameters())
        mapped, _ = m.map_adam_state(copy.deepcopy(sd), len(params), 0)
        ow = torch.optim.Adam(params, lr=1e-3)
        ow.load_state_dict(mapped)
        op = torch.optim.Adam(plain.parameters(), lr=1e-3)
        op.load_state_dict(copy.deepcopy(sd))  # optimizers must not share state tensors
        xz = torch.cat([x, torch.zeros(64, 66)], 1)
        for _ in range(3):
            for net, opt, inp in ((plain, op, x), (wrapped, ow, xz)):
                loss = net(inp)[0].logsumexp(-1).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        sp, sw = plain.state_dict(), wrapped.state_dict()
        for k in sp:
            kw = k.replace('base.0.', 'base.0.old.', 1) if k.startswith('base.0.') else k
            self.assertTrue(torch.equal(sp[k], sw[kw]), k)
        self.assertEqual(float(sw['base.0.w_new'].abs().max()), 0.0)
        self.assertTrue(np.isfinite(float(loss)))


@unittest.skipUnless(PRECHECK.exists(), 'precheck evidence not committed')
class Precheck(unittest.TestCase):
    def test_precheck_passed(self):
        r = json.loads((PRECHECK / 'precheck.json').read_text())
        self.assertTrue(r['all_pass'])
        self.assertLessEqual(r['decisions']['total'], 50_000)
        for p in P:
            self.assertTrue(r['it0_prefix'][str(p)]['identical'])
            self.assertEqual(r['it0_prefix'][str(p)]['compared'], m.PRECHECK_IT0_STEPS)
            e = r['eval_identity'][str(p)]
            self.assertTrue(e['trace_identical'] and e['report_identical'] and e['steps_identical_after_e22a_compaction'])
            self.assertTrue(r['pure']['result'][str(p)]['pass'])


@unittest.skipUnless(EVIDENCE.exists() and (EVIDENCE / 'result.json').exists() and HAS_NUMPY,
                     'result evidence not committed')
class Recompute(unittest.TestCase):
    def test_recompute(self):
        import argparse
        self.assertEqual(m.cmd_recompute(argparse.Namespace(evidence_dir=str(EVIDENCE))), 0)


if __name__ == '__main__':
    unittest.main()
