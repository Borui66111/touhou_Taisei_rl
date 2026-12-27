"""Pure tests for M169 (m169_safe_refit.py: offline gate, export, skip loader); no simulator."""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest('numpy missing')
try:
    import torch
except ImportError:
    torch = None
import m169_safe_refit as rf  # noqa: E402


class Gate(unittest.TestCase):
    def test_counts(self):
        S = np.zeros((6, 18), bool)
        S[:, [1, 2]] = True
        c = np.asarray([True, True, True, True, True, False])
        start, ce, skip = np.asarray([1, 1, 1, 5, 2, 1]), np.asarray([1, 5, 2, 5, 5, 5]), np.asarray([1, 1, 1, 5, 1, 5])
        self.assertEqual(rf.gate_counts(start, ce, skip, S, c), {'counting': 5, 'unsafe_start': 1, 'unsafe_ce': 3, 'unsafe_skip': 1, 'start_safe': 4, 'differ': 3})

    def test_rule_is_pooled_and_inclusive(self):
        def r(a, b):
            k = ('counting', 'unsafe_ce', 'unsafe_skip', 'start_safe', 'differ')
            return rf.gate_rule({48500: dict(zip(k, a)), 48700: dict(zip(k, b))})
        self.assertEqual(r((100, 10, 6, 90, 9), (100, 10, 6, 90, 9))['verdict'], 'PASS')            # exactly at both bars
        self.assertEqual(r((100, 10, 7, 90, 9), (100, 10, 6, 90, 9))['conditions'], {'unsafe_ratio': False, 'differ_from_ce': True})
        self.assertEqual(r((100, 10, 6, 90, 10), (100, 10, 6, 90, 9))['conditions'], {'unsafe_ratio': True, 'differ_from_ce': False})
        self.assertEqual(r((100, 10, 8, 90, 12), (100, 10, 4, 90, 6))['verdict'], 'PASS')           # one lineage over, the pool not
        self.assertEqual(r((100, 0, 0, 90, 0), (100, 0, 0, 90, 0))['verdict'], 'FALSIFIED')
        with self.assertRaises(ValueError):
            rf.gate_rule({48600: {}, 48500: {}})

    def test_lineage_rebinding(self):
        with self.assertRaises(ValueError):
            rf.at_lineage(43000)
        t = rf.at_lineage(48700)
        self.assertEqual((t.LINEAGE, t.OUT_DIR), (48700, rf.OUT_DIR / 'offline' / '48700'))
        self.assertEqual((t.FIT, t.HOLD, t.GATE_STEPS, t.WEIGHT, t.BATCH), (list(range(204, 210)), list(range(210, 216)), 18_816, 1.0, 64))
        for p in rf.PARENTS:
            self.assertIsNotNone(rf.at_lineage(p).m149._gated_sha(t.CTRL_DIR[p] / 'cp1_model_phase215.pt', 215))

    def test_known_fits_are_m168s(self):
        for arm in rf.ARMS:
            self.assertEqual(rf.sha256(rf.fit_file(48600, arm)), rf.KNOWN_SHA[arm])


@unittest.skipIf(torch is None, 'torch missing')
class Skip(unittest.TestCase):
    def test_attach_equals_m168s_wrapper(self):
        from native_rl import torch_ppo
        torch.manual_seed(1)
        a, x, w = torch_ppo.SkillActorCritic(612), torch.rand(64, 612), torch.randn(18, 18)
        b = torch_ppo.SkillActorCritic(612)
        b.load_state_dict(a.state_dict())
        m = rf.m168.skip_policy(a)
        with torch.no_grad():
            m.skip.weight.copy_(w)
            old = [z.clone() for z in b(x)]
            self.assertTrue(all(torch.equal(u, v) for u, v in zip(rf.attach_skip(b)(x), old)))      # zero layer = old network
            b2 = torch_ppo.SkillActorCritic(612)
            b2.load_state_dict(a.state_dict())
            s = rf.attach_skip(b2, w)
            self.assertTrue(all(torch.equal(u, v) for u, v in zip(m(x), s(x))))
        self.assertIsInstance(s, torch_ppo.SkillActorCritic)
        self.assertEqual(sorted(rf.flat_state(m.state_dict(), rf.SKIP)), sorted(s.state_dict()))
        with self.assertRaises(ValueError):
            rf.flat_state({'net.a': 1, 'b': 2}, rf.SKIP)

    def test_loader_reads_both_kinds(self):
        import subprocess
        code = '''
import sys, tempfile, pathlib
sys.path[:0] = [{0!r}, {1!r}]
import torch, m169_safe_refit as rf
from native_rl import torch_ppo
rf.install_skip_loader()
m = torch_ppo.SkillActorCritic(612)
obj = dict(model=m.state_dict(), input_dim=612, actions=18, skills=3, width=128, policy_type='skill')
d, x = pathlib.Path(tempfile.mkdtemp()), torch.rand(8, 612)
torch.save(obj, d / 'a.pt')
w = torch.randn(18, 18)
torch.save(dict(obj, model=dict(m.state_dict(), **{{'skip.weight': w}})), d / 'b.pt')
a, b = torch_ppo.load_policy(str(d / 'a.pt')), torch_ppo.load_policy(str(d / 'b.pt'))
assert not hasattr(a[0], 'skip') and torch.equal(b[0].skip.weight, w) and 'skip.weight' in b[1]['model']
assert torch.equal(a[0](x)[0], m(x)[0]) and torch.equal(b[0](x)[0], m(x)[0] + x[:, 552:570] @ w.T) or torch.allclose(b[0](x)[0], m(x)[0] + x[:, 552:570] @ w.T)
assert torch.equal(a[0](x)[2], b[0](x)[2]) and torch.equal(a[0](x)[1], b[0](x)[1])
'''.format(str(HERE), str(HERE.parents[1] / 'my_test'))
        r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])


if __name__ == '__main__':
    unittest.main()
