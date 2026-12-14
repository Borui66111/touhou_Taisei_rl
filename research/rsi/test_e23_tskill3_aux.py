"""Tests for M41 / E23 (research/rsi/e23_tskill3_aux.py).
Pure tests need only the stdlib; the observation-switch / checkpoint / mechanism tests run where numpy + torch are
installed; the recompute test runs once the result evidence is committed."""
import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import e23_tskill3_aux as m  # noqa: E402

HAS_NUMPY = importlib.util.find_spec('numpy') is not None
HAS_TORCH = importlib.util.find_spec('torch') is not None and HAS_NUMPY
EVIDENCE = HERE / 'evidence' / 'e23_tskill3_aux_20261201'
PRECHECK = HERE / 'evidence' / 'e23_tskill3_aux_precheck_20261130'
P = m.PARENTS
CTRL = (6492.5, 6456.4375, 6405.8125)


def d(*v):
    return dict(zip(P, v))


def scaled(*f):
    return d(*(c * x for c, x in zip(CTRL, f)))


class Constants(unittest.TestCase):
    def test_control_is_committed_e22b(self):
        r = json.loads((m.E22B_DIR / 'result.json').read_text())
        for p, v in zip(P, CTRL):
            self.assertEqual(r['candidates'][m.e22b_cand(p)]['mean_alive'], v)
            self.assertEqual(m.E22B_MEANS[p], v)

    def test_spec(self):
        self.assertEqual((m.BUDGET, m.TOTAL_BUDGET), (800_000, 2_400_000))
        self.assertEqual((m.SUPPORT_MEAN, m.SUPPORT_MIN, m.MASKOFF_OUTWARD_MAX), (0.05, -0.10, 0.05))
        self.assertEqual(m.SCHEMA_OBS, 'tskill3_v1')
        self.assertEqual(m.TASK_ID, 'M41')
        self.assertEqual(m.BLOCKS['tti'], (552, 570))
        self.assertEqual(sum(hi - lo for lo, hi in m.BLOCKS.values()), 612)
        self.assertEqual(m.cand(48500), 'e23_t3_48500')


class Verdict(unittest.TestCase):
    MO = d(0.003, 0.002, 0.001)

    def test_supported(self):
        v, ev = m.verdict(scaled(1.06, 1.06, 1.04), self.MO, 0, True)
        self.assertEqual(v, 'SUPPORTED')
        self.assertAlmostEqual(ev['mean_rel'], 0.0533333, places=5)

    def test_mean_too_small(self):
        self.assertEqual(m.verdict(scaled(1.04, 1.04, 1.04), self.MO, 0, True)[0], 'INDETERMINATE')

    def test_one_parent_below_minus_10(self):
        self.assertEqual(m.verdict(scaled(1.20, 1.20, 0.89), self.MO, 0, True)[0], 'INDETERMINATE')

    def test_only_one_improves(self):
        self.assertEqual(m.verdict(scaled(1.30, 0.99, 0.99), self.MO, 0, True)[0], 'INDETERMINATE')

    def test_bombs_block(self):
        self.assertEqual(m.verdict(scaled(1.1, 1.1, 1.1), self.MO, 1, True)[0], 'INDETERMINATE')

    def test_maskoff_outward_blocks(self):
        self.assertEqual(m.verdict(scaled(1.1, 1.1, 1.1), d(0.0, 0.051, 0.0), 0, True)[0], 'INDETERMINATE')

    def test_falsified(self):
        self.assertEqual(m.verdict(scaled(1.0, 1.0, 1.0), self.MO, 0, True)[0], 'FALSIFIED')
        self.assertEqual(m.verdict(scaled(1.1, 0.9, 0.99), self.MO, 0, True)[0], 'FALSIFIED')

    def test_incomplete(self):
        self.assertEqual(m.verdict(scaled(1.2, 1.2, 1.2), self.MO, 0, False)[0], 'INDETERMINATE')
        self.assertEqual(m.verdict({48500: 7000.0}, self.MO, 0, True)[0], 'INDETERMINATE')


class Helpers(unittest.TestCase):
    def test_pre_hit_flags(self):
        rows = [{'ep': 1, 'alive': True, 'post_alive': True}] * 5 + [{'ep': 1, 'alive': True, 'post_alive': False}] + \
               [{'ep': 2, 'alive': True, 'post_alive': True}] * 3
        fl = m.pre_hit_flags(rows, window=2)
        self.assertEqual(fl, [False, False, False, True, True, True, False, False, False])
        rows2 = [{'ep': 1, 'alive': True, 'post_alive': True}, {'ep': 2, 'alive': True, 'post_alive': False}]
        self.assertEqual(m.pre_hit_flags(rows2, window=5), [False, True])   # never crosses an episode

    def test_trace_pre_hit_stay(self):
        def row(a, alive=True, post=True, inv=False):
            return {'movement_action': a, 'pre': {'alive': alive, 'invulnerable': inv}, 'post': {'alive': post}}
        tr = [row(1), row(0), row(9), row(3, post=False), row(0, alive=False, post=False), row(0, inv=True), row(2)]
        c = m.trace_pre_hit_stay(tr, window=2)
        self.assertEqual(c, {'pre_hit_vulnerable': 3, 'pre_hit_stays': 2, 'other_vulnerable': 2, 'other_stays': 0})
        mc = m.merge_counts([c, c])
        self.assertAlmostEqual(mc['pre_hit_stay_share'], 2 / 3)
        self.assertEqual(mc['other_stay_share'], 0.0)

    def test_compare_steps(self):
        a = [{'ep': 1, 'k': i, 'move': i % 3} for i in range(10)]
        b = [dict(r) for r in a]
        self.assertTrue(m.compare_steps(a, b, 10, keys=('ep', 'k', 'move'))['identical'])
        b[7]['move'] = 9
        r = m.compare_steps(a, b, 10, keys=('ep', 'k', 'move'))
        self.assertFalse(r['identical'])
        self.assertEqual(r['first_difference'], 7)
        self.assertTrue(m.compare_steps(a, b, 7, keys=('ep', 'k', 'move'))['identical'])
        self.assertFalse(m.compare_steps(a, b[:5], 7, keys=('ep', 'k', 'move'))['identical'])


@unittest.skipUnless(HAS_TORCH, 'needs numpy + torch')
class ObservationSwitch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m.install_tskill3()

    def test_skill_features_fail_closed_without_snapshot(self):
        from native_rl import torch_ppo
        with self.assertRaises(RuntimeError):
            torch_ppo.skill_features({'not': 'cached'})

    def test_expanded_checkpoint_round_trip_and_546_load(self):
        import torch
        from native_rl import torch_ppo
        from native_rl.env import EnvConfig
        torch.manual_seed(0)
        plain = torch_ppo.SkillActorCritic(546)          # patched class, 546 input = the plain network
        self.assertEqual(sorted(k for k in plain.state_dict() if k.startswith('base.0.')), ['base.0.bias', 'base.0.weight'])
        cfg = EnvConfig(library_path='unused.so')
        with tempfile.TemporaryDirectory() as td:
            p546 = pathlib.Path(td) / 'p546.pt'
            torch_ppo.checkpoint(plain, torch.optim.Adam(plain.parameters()), p546, cfg, 0, 0)
            wrapped, meta = torch_ppo.load_policy(str(p546), 'cpu')
            self.assertEqual(meta['input_dim'], 612)
            self.assertTrue(meta['tskill3_expanded_on_load'])
            self.assertIsInstance(wrapped, torch_ppo.SkillActorCritic)
            p612 = pathlib.Path(td) / 'p612.pt'
            torch_ppo.checkpoint(wrapped, torch.optim.Adam(wrapped.parameters()), p612, cfg, 0, 0)
            self.assertEqual(torch.load(p612, weights_only=False)['input_dim'], 612)
            back, meta2 = torch_ppo.load_policy(str(p612), 'cpu')
            self.assertNotIn('tskill3_expanded_on_load', meta2)
            x = torch.randn(64, 546)
            xn = torch.rand(64, 66)
            with torch.no_grad():
                ref = plain(x)
                for net in (wrapped, back):
                    out = net(torch.cat([x, xn], dim=1))
                    for u, v in zip(ref, out):
                        # Zero-init expansion preserves the function; bit-exact equality is not
                        # guaranteed because the 546-column slice of the 612-wide input can take a
                        # different BLAS accumulation order on some runner CPUs (CI 46787281567
                        # attempt 1). Supervisor Cycle 21 fix: tight tolerance instead of torch.equal.
                        torch.testing.assert_close(v, u, rtol=1e-5, atol=1e-6)
            self.assertEqual(sorted(k for k in back.state_dict() if k.startswith('base.0.')),
                             ['base.0.old.bias', 'base.0.old.weight', 'base.0.w_new'])

    def test_mechanism_block(self):
        import numpy as np
        import torch
        from native_rl import torch_ppo
        torch.manual_seed(1)
        net = torch_ppo.SkillActorCritic(612)
        with torch.no_grad():
            net.base[0].w_new.normal_(0, 0.1)
        rng = np.random.default_rng(0)
        X = rng.random((300, 612)).astype(np.float32)
        log = []
        for ep in range(3):
            for k in range(100):
                log.append({'ep': ep, 'alive': True, 'post_alive': not (k == 60)})
        G = list(range(300))
        out = m.mechanism(net, X, G, log, np, torch)
        self.assertEqual(out['pre_hit_buffer_states'], 3 * 61)
        self.assertGreater(out['w_new_fro_norm'], 0)
        self.assertTrue(0 < out['preact_variance_share_uniform']['var_new_over_total'] < 1)
        s = out['saliency_pre_hit']
        self.assertEqual(s['n'], 183)
        self.assertAlmostEqual(sum(s['sum_abs_grad_x_input_share_by_block'].values()), 1.0, places=5)
        self.assertEqual(len(s['tti_per_action_mean_abs']), 18)


@unittest.skipUnless(PRECHECK.joinpath('precheck.json').exists(), 'precheck evidence not committed')
class Precheck(unittest.TestCase):
    def test_precheck_all_pass_and_reproduces(self):
        r = json.loads(PRECHECK.joinpath('precheck.json').read_text())
        self.assertTrue(r['all_pass'])
        self.assertLessEqual(r['decisions'], 50_000)
        import io
        import contextlib
        import shutil
        with tempfile.TemporaryDirectory() as td:
            for f in PRECHECK.glob('*.json'):
                if f.name != 'precheck.json':
                    shutil.copy(f, td)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(m.finalize_precheck(td), 0)
            self.assertEqual(json.loads(pathlib.Path(td, 'precheck.json').read_text()), r)


@unittest.skipUnless(HAS_TORCH and EVIDENCE.joinpath('result.json').exists(), 'evidence not committed yet')
class Recompute(unittest.TestCase):
    def test_recompute(self):
        import argparse
        self.assertEqual(m.cmd_recompute(argparse.Namespace(evidence_dir=str(EVIDENCE))), 0)


if __name__ == '__main__':
    unittest.main()
