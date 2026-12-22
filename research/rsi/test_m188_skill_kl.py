"""Pure tests for M188 (m188_skill_kl.py); no simulator, no game. The KL term is checked against the numpy reference when torch is present."""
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
import m188_skill_kl as s  # noqa: E402


class Pure(unittest.TestCase):
    def test_kl_rows(self):
        rng = np.random.default_rng(1)
        t = rng.normal(size=(50, 3))
        self.assertTrue(np.allclose(s.kl_rows(t, t), 0.0, atol=1e-12))
        u = rng.normal(size=(50, 3))
        k = s.kl_rows(t, u)
        self.assertTrue((k >= -1e-12).all() and (k > 0).any())
        p, q = s.softmax(t), s.softmax(u)
        self.assertTrue(np.allclose(k, (p * np.log(p / q)).sum(1)))
        self.assertTrue(np.allclose(s.kl_rows(t + 5.0, u - 2.0), k))          # shift invariant

    def test_skill_agreement(self):
        a = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 3.0, 0.0]])
        b = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0], [0.0, 3.0, 0.0]])
        r = s.skill_agreement(a, b, [True, True, True, False])
        self.assertEqual((r['rows'], r['agree_count']), (3, 2))
        self.assertAlmostEqual(r['agreement'], 2 / 3)
        pa, pb = s.softmax(a[:3])[:, 1], s.softmax(b[:3])[:, 1]
        self.assertAlmostEqual(r['mean_abs_dp_bomb'], float(np.abs(pa - pb).mean()))
        self.assertEqual(s.skill_agreement(a, b, [False] * 4)['rows'], 0)

    def test_keep_and_g0_rule(self):
        self.assertAlmostEqual(s.keep_share(0.40, 0.33), 0.60 / 0.67)
        ok = {'rows': 100, 'agree_count': 98, 'mean_abs_dp_bomb': 0.02}
        keep = {str(p): 0.90 for p in s.PARENTS}
        self.assertEqual(s.g0_rule(ok, keep)['verdict'], 'PASS')                # bars inclusive
        self.assertEqual(s.g0_rule({**ok, 'agree_count': 97}, keep)['verdict'], 'MISS')
        self.assertEqual(s.g0_rule({**ok, 'mean_abs_dp_bomb': 0.0201}, keep)['verdict'], 'MISS')
        self.assertEqual(s.g0_rule(ok, {**keep, '48600': 0.8999})['verdict'], 'MISS')
        self.assertEqual(s.g0_rule(ok, {**keep, '48700': None})['verdict'], 'MISS')
        self.assertEqual(s.g0_rule({**ok, 'rows': 0, 'agree_count': 0}, keep)['verdict'], 'MISS')
        self.assertEqual(s.g0_rule({**ok, 'agree_count': 97}, keep)['h188'], 'FALSIFIED (at G0)')

    def test_identity_ok(self):
        self.assertTrue(s.identity_ok({'equal': True, 'versus_m182_fit': {'equal': True}}))
        self.assertFalse(s.identity_ok({'equal': True, 'versus_m182_fit': {'equal': False}}))
        self.assertFalse(s.identity_ok({'equal': True}))
        self.assertFalse(s.identity_ok({'equal': False, 'versus_m182_fit': {'equal': True}}))
        self.assertEqual(s.SKILL_HEAD, ('skill_actor.',))

    def test_identity_rule(self):
        self.assertTrue(s.identity_rule(0.0, 0.0, True))
        self.assertTrue(s.identity_rule(1e-6, 1e-8, True))
        self.assertFalse(s.identity_rule(1.1e-6, 0.0, True))
        self.assertFalse(s.identity_rule(0.0, 2e-8, True))
        self.assertFalse(s.identity_rule(0.0, 0.0, False))
        self.assertFalse(s.identity_rule(None, 0.0, True))

    def test_prereg_and_constants(self):
        self.assertFalse(s.prereg_seen([{'kind': 'measurement', 'intervention': 'M188 preregistration'}]))
        self.assertTrue(s.prereg_seen([{'kind': 'experiment_plan', 'intervention': 'M188 preregistration (lane B) ...'}]))
        self.assertEqual((s.LAMBDA, s.KL_BATCH, s.m82.STEPS, s.m82.STREAM), (1.0, 64, 18_816, 182))
        self.assertNotEqual(s.KL_STREAM, s.m82.STREAM)
        self.assertEqual(s.m82.TASK_ID, 'M182')                               # the data games keep M182's names

    def test_committed_g1_move(self):
        r = s.committed_g1_move()
        self.assertEqual(sorted(r), sorted(str(p) for p in s.PARENTS))
        self.assertTrue(all(0 < v < 0.75 for v in r.values()))


class Torch(unittest.TestCase):
    def test_identity_check_skips_only_the_skill_head(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch missing')
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            base = {'trunk.weight': torch.zeros(3, 3), 'skill_actor.weight': torch.zeros(3, 3), 'skill_actor.bias': torch.zeros(3)}

            def save(name, upd, kl):
                f = pathlib.Path(tmp) / name
                torch.save({'model': {k: v + upd.get(k, 0.0) for k, v in base.items()}}, f)
                pathlib.Path(f'{f}.json').write_text(json.dumps({'log': [{'step': 1, 'kl': kl}]}))
                return f
            a = save('a.pt', {}, 0.0)
            b = save('b.pt', {'skill_actor.weight': 3e-5}, float('nan'))
            c = save('c.pt', {'trunk.weight': 2e-6}, 0.0)
            self.assertFalse(s.identity_check(a, b)['equal'])
            r = s.identity_check(a, b, skip=s.SKILL_HEAD)
            self.assertTrue(r['equal'])
            self.assertEqual(r['skipped'], ['skill_actor.bias', 'skill_actor.weight'])
            self.assertAlmostEqual(r['skipped_max_abs_difference']['skill_actor.weight'], 3e-5, places=9)
            self.assertFalse(s.identity_check(a, c, skip=s.SKILL_HEAD)['equal'])
            self.assertTrue(s.identity_check(a, a)['equal'])

    def test_kl_factory_matches_numpy(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch missing')

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.l = torch.nn.Linear(4, 3)

            def forward(self, x):
                return x[:, :2], self.l(x), x[:, 0]
        torch.manual_seed(0)
        m = M()
        rng = np.random.default_rng(3)
        X = rng.normal(size=(200, 4)).astype(np.float32)
        with torch.no_grad():
            T = m(torch.as_tensor(X))[1].numpy()
        loss, st = s.kl_factory(T, X, np.random.default_rng(5), 1.0, 64)(m)
        self.assertLess(abs(st['kl']), 1e-7)
        T2 = T + rng.normal(size=T.shape).astype(np.float32)
        r1, r2 = np.random.default_rng(7), np.random.default_rng(7)
        loss, st = s.kl_factory(T2, X, r1, 2.0, 64)(m)
        ix = np.sort(r2.choice(200, size=64, replace=False))
        with torch.no_grad():
            S = m(torch.as_tensor(X[ix]))[1].numpy()
        self.assertAlmostEqual(st['kl'], float(s.kl_rows(T2[ix], S).mean()), places=5)
        self.assertAlmostEqual(float(loss), 2.0 * st['kl'], places=5)
        loss.backward()
        self.assertTrue(float(m.l.weight.grad.abs().max()) > 0)


if __name__ == '__main__':
    unittest.main()
