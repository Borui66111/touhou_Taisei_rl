"""Pure tests for M175's training driver (m175_shield_inputs_train.py); no simulator. Torch parts skip without torch."""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy as np  # noqa: F401
except ImportError:
    raise unittest.SkipTest('numpy missing')
import m175_shield_inputs_train as d  # noqa: E402

try:
    import torch
except ImportError:
    torch = None


class Rules(unittest.TestCase):
    def test_cp1_rule(self):
        ref = {'laser': 60, 'body': 40, 'alive': 1_000_000}
        self.assertTrue(d.cp1_rule({'laser': 50, 'body': 35, 'alive': 1_000_000}, ref, True)['pass'])        # 0.85 exactly
        self.assertFalse(d.cp1_rule({'laser': 50, 'body': 36, 'alive': 1_000_000}, ref, True)['pass'])
        self.assertFalse(d.cp1_rule({'laser': 0, 'body': 0, 'alive': 1_000_000}, ref, False)['pass'])        # integrity first
        r = d.cp1_rule({'laser': 30, 'body': 12, 'alive': 500_000}, ref, True)
        self.assertAlmostEqual(r['ratio'], (42 / 500_000) / (100 / 1_000_000))

    def test_block(self):
        self.assertTrue(d.block_ok175(d.BLOCK175, d.BLOCK_WIDTH175, [(42152, 42167), (43000, 43099)]))
        self.assertEqual(min(d.BLOCK175.values()), 188456)
        self.assertEqual(max(d.BLOCK175.values()) + d.BLOCK_WIDTH175 - 1, 189355)
        self.assertFalse(d.block_ok175({1: 172000}, 300, []))                                     # lane A
        self.assertFalse(d.block_ok175({1: 188456, 2: 188500}, 300, []))                          # overlap
        for lo, hi in ((182552, 182631), (187570, 187579), (182496, 182551), (187980, 188455)):
            self.assertTrue(all(b + d.BLOCK_WIDTH175 - 1 < lo or hi < b for b in d.BLOCK175.values()))

    def test_cost_and_records(self):
        self.assertAlmostEqual(d.cost_ratio(200.0, 100.0), 2.0)
        self.assertEqual(d.cost_ratio(1.0, 2.0), float('inf'))
        add = {'finite': True, 'changed': True, 'adam_state': True}
        r = {'calls_equal_swept': True, 'resets_ok': True, 'inputs_equal_frames': True, 'x_cols': 630, 'add_in': add, 'killers_total': 3,
             'hits_transitions': 3}
        self.assertTrue(d.inputs_record_ok(r))
        self.assertFalse(d.inputs_record_ok(dict(r, x_cols=612)))
        self.assertFalse(d.inputs_record_ok(dict(r, add_in=dict(add, changed=False))))
        self.assertEqual(d.strip_wall({'a': 1, 'final_s': 2, 'process_wall_s': 3, 'cost_ratio': 4, 'final_ms_per_call': 5}), {'a': 1})

    def test_inputs_integrity(self):
        ok = {'ok': True, 'killers_total': 2}
        self.assertTrue(d.inputs_integrity({216: ok, 217: dict(ok, killers_total=0)}, {216: 2, 217: 0})['ok'])
        self.assertEqual(d.inputs_integrity({216: ok}, {216: 3})['bad'], [216])                 # killers must equal the life losses
        self.assertFalse(d.inputs_integrity({216: ok}, {216: 2, 217: 0})['ok'])                # a phase without its record
        self.assertFalse(d.inputs_integrity({216: dict(ok, ok=False)}, {216: 2})['ok'])
        self.assertAlmostEqual(0.85 * d.lb_rate(d.REF_M174), 0.068354, places=6)

    def test_append(self):
        class F:
            resets = [0]

            def first(self, s):
                return [0, 1, 30, 59, 60] + [0] * 13
        rec = d.Rec175()
        blk = d.make_append(lambda s: [0.5] * d.t3.N_NEW, F(), rec)
        out = blk('snap')
        self.assertEqual(len(out), d.t3.N_NEW + 18)
        self.assertEqual(out[:d.t3.N_NEW], [0.5] * d.t3.N_NEW)
        v = np.asarray(out[d.t3.N_NEW:], dtype=np.float32)
        self.assertTrue(np.array_equal(v, d.m172.encoded([F().first(0)])[0]))
        self.assertEqual(list(d.m172.decoded_frames(v)[:5]), [0, 1, 30, 59, 0])                 # 60 encodes as 0, as v1
        self.assertEqual(rec.calls, 1)
        with self.assertRaises(RuntimeError):
            blk('snap', 1)


@unittest.skipIf(torch is None, 'torch missing')
class Policy(unittest.TestCase):
    def _net(self):
        from native_rl import torch_ppo
        from native_rl import obs_tskill3 as t3
        import m169_safe_refit as rf
        torch.manual_seed(5)
        m = t3.expand_input(torch_ppo.SkillActorCritic(546), 66)
        with torch.no_grad():
            m.base[0].w_new.normal_()
        return rf.attach_skip(m, torch.randn(18, 18))

    def test_zero_add_in_is_identity(self):
        m = self._net()
        x = torch.randn(7, 612)
        before = [t.clone() for t in m(x)]
        state = torch.get_rng_state()
        d.attach_add(m)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual([n for n, _ in m.named_parameters()][-2:], ['skip.weight', 'add_in.weight'])
        xn = torch.cat([x, torch.rand(7, 18)], 1)
        for u, v in zip(before, m(xn)):
            # x[..., :612] is a strided view, so the runner's BLAS may take another kernel path (Cycle 133, T-20261128-585):
            # equal up to rounding here; step 0 (a) holds the bitwise check under the math env.
            self.assertLessEqual(float((u - v).abs().max()), 1e-6)
        self.assertEqual(m.base[0].in_features, 630)
        self.assertNotIn('base.0._m175_w', m.state_dict())
        with torch.no_grad():
            m.add_in.weight.fill_(0.1)
        self.assertFalse(torch.equal(before[0], m(xn)[0]))

    def test_grad_reaches_add_in(self):
        m = d.attach_add(self._net())
        m(torch.rand(3, 630))[0].sum().backward()
        self.assertGreater(float(m.add_in.weight.grad.abs().sum()), 0.0)

    def test_widened(self):
        m = self._net()
        opt = torch.optim.Adam(m.parameters(), lr=1e-4)
        sum(t.sum() for t in m(torch.randn(4, 612))).backward()
        opt.step()
        obj = {'model': m.state_dict(), 'optimizer': opt.state_dict(), 'input_dim': 612}
        w = d.widened175(obj)
        self.assertEqual(w['input_dim'], 630)
        self.assertEqual(tuple(w['model']['add_in.weight'].shape), (128, 18))
        self.assertEqual(float(w['model']['add_in.weight'].abs().max()), 0.0)
        self.assertEqual(w['optimizer']['param_groups'][0]['params'], list(range(13)))
        self.assertEqual(float(w['optimizer']['state'][12]['step']), 0.0)
        self.assertIs(d.widened175(w), w)
        m2 = d.attach_add(self._net())
        opt2 = torch.optim.Adam(m2.parameters(), lr=1e-4)
        opt2.load_state_dict(w['optimizer'])
        for i, p in enumerate(m2.parameters()):
            if i < 12:
                self.assertTrue(torch.equal(opt2.state[p]['exp_avg'], obj['optimizer']['state'][i]['exp_avg']))
        n, wt = d.narrowed(w)
        self.assertNotIn('add_in.weight', n['model'])
        self.assertEqual(n['input_dim'], 612)
        with self.assertRaises(RuntimeError):
            d.widened175({'model': {}, 'input_dim': 612})


if __name__ == '__main__':
    unittest.main()
