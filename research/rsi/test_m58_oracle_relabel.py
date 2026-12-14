"""Pure tests for research/rsi/m58_oracle_relabel.py (no simulator; the fit test needs torch)."""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m58_oracle_relabel as m  # noqa: E402

EVID = HERE / 'evidence' / 'm58_oracle_relabel_20261201'

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def log_rows(ep, alive, inv=None, m3=None):
    """Step-log rows of one episode from a pre-alive sequence (post alive = next pre alive)."""
    inv = inv or [False] * len(alive)
    out = []
    for k in range(len(alive)):
        nxt = alive[k + 1] if k + 1 < len(alive) else alive[k]
        out.append({'ep': ep, 'k': k, 'alive': alive[k], 'post_alive': nxt, 'invulnerable': inv[k],
                    'm3': (m3[k] if m3 else 0), 'move': 0, 'digest_after': k})
    return out


class Seeds(unittest.TestCase):
    def test_blocks(self):
        for p, b in m.BLOCK.items():
            self.assertTrue(m.seed_ok(p, b))
            self.assertTrue(m.seed_ok(p, b + 799))
            self.assertFalse(m.seed_ok(p, b + 800))
            self.assertFalse(m.forbidden(b) or m.forbidden(b + 799))
        for s in (42152, 42167, 43000, 43099, 47000, 50500, 58799, 60500, 66500, 69499):
            self.assertTrue(m.forbidden(s))
        blocks = sorted((b, b + m.BLOCK_WIDTH - 1) for b in m.BLOCK.values())
        for (a0, a1), (b0, _) in zip(blocks, blocks[1:]):
            self.assertLess(a1, b0)
        self.assertFalse(m.seed_ok(48500, 71600))


class Windows(unittest.TestCase):
    def test_plan_and_skips(self):
        alive = [True] * 40 + [False] * 5 + [True] * 30 + [False] * 3 + [True] * 5
        inv = [False] * 45 + [True] * 10 + [False] * 28
        rows = log_rows(70500, alive, inv)
        self.assertEqual(m.hits(rows), [39, 74])
        self.assertEqual(m.respawn_end(rows, 39), 55)
        plan = m.window_plan(rows)
        self.assertEqual(len(plan), 30)
        got = {(p['hit'], p['k']): (p['s'], p['skip']) for p in plan}
        self.assertEqual(got[(39, 1)], (38, None))
        self.assertEqual(got[(39, 15)], (24, None))
        self.assertEqual(got[(74, 15)], (59, None))
        self.assertEqual(got[(74, 1)], (73, None))
        rows2 = log_rows(70501, [True] * 10 + [False] + [True] * 3)
        p2 = {(p['hit'], p['k']): p['skip'] for p in m.window_plan(rows2)}
        self.assertIsNone(p2[(9, 9)])
        self.assertEqual(p2[(9, 10)], 'before_frame0')
        rows3 = log_rows(70502, [True] * 30 + [False] * 2 + [True] * 6 + [False] + [True] * 3)
        p3 = {(p['hit'], p['k']): p['skip'] for p in m.window_plan(rows3)}
        self.assertIsNone(p3[(37, 5)])            # respawn end of hit 29 = 32
        self.assertEqual(p3[(37, 6)], 'before_previous_respawn_end')
        self.assertEqual(m.window_targets(rows + rows2)[70500][:2], [24, 25])

    def test_window_mask(self):
        lg = log_rows(70500, [True] * 20 + [False] + [True] * 4)
        mask = m.window_mask([lg])
        self.assertEqual(sum(mask), 15)
        self.assertTrue(mask[18] and mask[4] and not mask[3] and not mask[19])


class Relabel(unittest.TestCase):
    def test_decision(self):
        sc = [0.0] * 18
        sc[3], sc[5], sc[7] = 2.0, 5.0, 5.0
        self.assertEqual(m.relabel_decision(4, sc, []), (4, 'empty'))
        self.assertEqual(m.relabel_decision(4, sc, [3, 4]), (4, 'kept'))
        self.assertEqual(m.relabel_decision(4, sc, [3, 7, 5]), (5, 'changed'))   # first maximum among safe
        self.assertEqual(m.relabel_decision(4, sc, [3, 7]), (7, 'changed'))

    def test_best_of_safe(self):
        t = {str(a): {'alive': a in (2, 3)} for a in range(18)}
        s = {'4': {'alive': True}, '5': {'alive': False}}
        safe, wit = m.best_of_safe(t, s)
        self.assertEqual(safe, [2, 3, 4])
        self.assertEqual(wit[4], 'student')

    def test_merge(self):
        lg = log_rows(70500, [True] * 20 + [False] + [True] * 4, m3=[1] * 25)
        rows = {}
        for k in range(4, 19):
            sc = [0.0] * 18
            sc[1], sc[2] = 3.0, 2.0
            safe = [] if k == 4 else ([1, 2] if k < 18 else [2, 6])
            rows[(70500, k)] = {'m3': 1, 'scores': sc, 'safe': safe}
        fin, w, recs, st = m.merge_relabel(lg, [1] * 25, rows)
        self.assertEqual(st['window_states'], 15)
        self.assertEqual((st['empty'], st['kept'], st['changed']), (1, 13, 1))
        self.assertEqual(st['relabelled_states'], 14)
        self.assertEqual(fin[18], 2)
        self.assertEqual(fin[4], 1)
        self.assertEqual(w[4], 1.0)
        self.assertEqual(w[5], m.WEIGHT)
        self.assertEqual(w[19], 1.0)
        self.assertEqual(sum(x == m.WEIGHT for x in w), 14)
        del rows[(70500, 7)]
        with self.assertRaises(KeyError):
            m.merge_relabel(lg, [1] * 25, rows)

    def test_projection(self):
        self.assertEqual(m.oracle_projection(100_000, 200_000), 100_000 + 3 * 225_000 + 320_240 + 80_120)


class Verdict(unittest.TestCase):
    def mk(self, do, dc, co, cc, guard=None):
        D = {'oracle': dict(zip(m.PARENTS, do)), 'control': dict(zip(m.PARENTS, dc))}
        C = {'oracle': dict(zip(m.PARENTS, co)), 'control': dict(zip(m.PARENTS, cc))}
        return m.verdict_h58(D, C, guard or {'bombs': 0, 'fatal_outward': 0}, True)[0]

    def test_rules(self):
        self.assertEqual(self.mk([5, 6, 7], [10, 8, 8], [15, 14, 14], [14, 14, 15]), 'SUPPORTED')   # 18 <= 19.5
        self.assertEqual(self.mk([5, 6, 7], [10, 8, 8], [15, 14, 13], [14, 14, 15]), 'INDETERMINATE')  # clears -2
        self.assertEqual(self.mk([5, 6, 7], [10, 8, 8], [15, 14, 14], [14, 14, 15], {'bombs': 1, 'fatal_outward': 0}),
                         'INDETERMINATE')
        self.assertEqual(self.mk([9, 9, 9], [10, 10, 10], [14] * 3, [14] * 3), 'INDETERMINATE')
        self.assertEqual(self.mk([10, 10, 10], [10, 10, 10], [14] * 3, [14] * 3), 'FALSIFIED')
        self.assertEqual(self.mk([2, 9, 9], [10, 8, 8], [14] * 3, [14] * 3), 'INDETERMINATE')   # 20 > 19.5
        D = {'oracle': {48500: 1}, 'control': {48500: 2}}
        self.assertEqual(m.verdict_h58(D, D, {'bombs': 0, 'fatal_outward': 0}, True)[0], 'INDETERMINATE')
        self.assertEqual(m.verdict_h58({}, {}, {}, False)[0], 'INDETERMINATE')


class Sampling(unittest.TestCase):
    def test_anatomy_select(self):
        hl = {'oracle': [('oracle_48500', 42152, h) for h in range(40)],
              'control': [('control_48500', 42153, h) for h in range(50)]}
        full, s = m.anatomy_select(hl, m.ANATOMY_CAP)
        self.assertFalse(s)
        self.assertEqual(len(full['control']), 50)
        sm, s = m.anatomy_select(hl, m.ANATOMY_CAP + 1)
        self.assertTrue(s)
        self.assertEqual(len(sm['oracle']), 30)
        self.assertEqual(sm, m.anatomy_select(hl, m.ANATOMY_CAP + 1)[0])

    def test_card_sample(self):
        wm = [i % 10 == 0 for i in range(2000)]
        ok = [True] * 2000
        a, b = m.card_sample(wm, ok)
        self.assertEqual((len(a), len(b)), (50, 50))
        self.assertTrue(all(wm[i] for i in a) and not any(wm[i] for i in b))
        self.assertEqual((a, b), m.card_sample(wm, ok))

    def test_clear_as_cap(self):
        self.assertEqual(m.clear_as_cap([{'won': True, 'alive': 12000}, {'won': False, 'alive': 9000}]), [20000, 9000])


@unittest.skipUnless(HAVE_TORCH, 'torch not installed')
class Fit(unittest.TestCase):
    def test_weighted_ones_equals_e7_fit_and_weights_matter(self):
        import numpy as np
        import torch
        import e7_dagger
        from native_rl.torch_ppo import SkillActorCritic
        rng = np.random.default_rng(0)
        X = rng.normal(size=(1100, 612)).astype(np.float32)
        Y = rng.integers(0, 18, size=1100)
        out = []
        for mode in ('e7', 'ones', 'w'):
            torch.manual_seed(1)
            model = SkillActorCritic(612)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            gen = torch.Generator().manual_seed(7)
            if mode == 'e7':
                e7_dagger.fit(model, opt, X, Y, 2, 512, gen)
            else:
                W = np.ones(1100, np.float32)
                if mode == 'w':
                    W[:100] = m.WEIGHT
                m.fit_weighted(model, opt, X, Y, W, 2, 512, gen)
            out.append(torch.cat([p.detach().flatten() for p in model.parameters()]))
        self.assertTrue(torch.allclose(out[0], out[1], atol=1e-6))
        self.assertFalse(torch.allclose(out[0], out[2], atol=1e-4))


@unittest.skipUnless((EVID / 'result.json').exists() and HAVE_TORCH, 'no committed result yet')
class Recompute(unittest.TestCase):
    def test_recompute(self):
        import argparse
        self.assertEqual(m.cmd_recompute(argparse.Namespace(evidence_dir=str(EVID))), 0)


if __name__ == '__main__':
    unittest.main()
