"""Tests for M31 / E20 (research/rsi/e20_regret_aux.py).
Pure tests need only the stdlib (+ numpy where marked); model tests run where numpy + torch are installed."""
import importlib.util
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import e20_regret_aux as e20  # noqa: E402

HAS_NUMPY = importlib.util.find_spec('numpy') is not None
HAS_TORCH = importlib.util.find_spec('torch') is not None and HAS_NUMPY
EVIDENCE = HERE / 'evidence' / 'e20_regret_aux_20261130'
P = e20.PARENTS


def d(*v):
    return dict(zip(P, v))


class Constants(unittest.TestCase):
    def test_spec(self):
        self.assertEqual((e20.R_CAP, e20.R_SCALE, e20.SURVIVAL_REF, e20.FALSIFY_SURVIVAL, e20.BUDGET),
                         (20.0, 5.0, 5912.65, 0.9, 800_000))
        self.assertEqual(e20.CONTROL_MEANS, d(6509.6875, 5125.6875, 6102.5625))
        self.assertAlmostEqual(sum(e20.CONTROL_MEANS.values()) / 3, 5912.65, places=2)
        self.assertEqual(e20.EVAL_SEEDS, list(range(42152, 42168)))
        self.assertEqual(e20.MASKOFF_SEEDS, list(range(42152, 42160)))
        self.assertFalse(set(e20.EVAL_SEEDS) & e20.SEALED)

    def test_c0_identical(self):
        c0 = json.loads((e20.C0_DIR / 'detcheck.json').read_text())
        self.assertTrue(c0['identical'])


class Verdict(unittest.TestCase):
    U_CTRL = d(0.056, 0.047, 0.043)
    T = d(True, True, True)

    def test_supported(self):
        v, ev = e20.verdict(d(6000, 5900, 5900), d(0.015, 0.019, 0.03), self.U_CTRL, d(True, True, False),
                            d(True, False, True), 0, True)
        self.assertEqual(v, 'SUPPORTED')
        self.assertEqual(ev['unjustified_rule_pass_count'], 2)

    def test_survival_below_reference_blocks(self):
        v, _ = e20.verdict(d(5800, 5800, 5800), d(0.01, 0.01, 0.01), self.U_CTRL, self.T, self.T, 0, True)
        self.assertEqual(v, 'INDETERMINATE')

    def test_bombs_block(self):
        v, _ = e20.verdict(d(6000, 6000, 6000), d(0.01, 0.01, 0.01), self.U_CTRL, self.T, self.T, 1, True)
        self.assertEqual(v, 'INDETERMINATE')

    def test_falsified_not_lower(self):
        v, _ = e20.verdict(d(6000, 6000, 6000), d(0.06, 0.047, 0.01), self.U_CTRL, d(False, False, True), self.T,
                           0, True)
        self.assertEqual(v, 'FALSIFIED')

    def test_falsified_survival(self):
        v, _ = e20.verdict(d(5300, 5300, 5300), d(0.01, 0.01, 0.01), self.U_CTRL, self.T, self.T, 0, True)
        self.assertEqual(v, 'FALSIFIED')
        v, _ = e20.verdict(d(5330, 5330, 5330), d(0.03, 0.03, 0.03), self.U_CTRL, d(False, False, False), self.T,
                           0, True)
        self.assertEqual(v, 'INDETERMINATE')

    def test_jitter_needed(self):
        v, _ = e20.verdict(d(6000, 6000, 6000), d(0.01, 0.01, 0.01), self.U_CTRL, self.T, d(True, False, False),
                           0, True)
        self.assertEqual(v, 'INDETERMINATE')

    def test_incomplete(self):
        v, _ = e20.verdict(d(6000, 6000, 6000), d(0.01, 0.01, 0.01), self.U_CTRL, self.T, self.T, 0, False)
        self.assertEqual(v, 'INDETERMINATE')


class Rules(unittest.TestCase):
    def test_unjustified_rule(self):
        self.assertTrue(e20.unjustified_rule_pass({'unjustified_stay_rate': 0.02, 'freeze': {'unjustified_limit': 0.02}}))
        self.assertFalse(e20.unjustified_rule_pass({'unjustified_stay_rate': 0.0201,
                                                    'freeze': {'unjustified_limit': 0.02}}))

    def _row(self, ep, i, alive, post_alive, a, sc, inv=False):
        return {'seed': ep, 'episode_index': 0, 'action_index': i, 'movement_action': a,
                'pre': {'alive': alive, 'invulnerable': inv, 'risk_scores': sc}, 'post': {'alive': post_alive}}

    def test_unjustified_split(self):
        bad = [0.0] * 18
        bad[3] = 10.0        # stay regret 10 > 5
        ok = [0.0] * 18
        rows = [self._row(1, i, True, True, 0, bad if i in (0, 150) else ok) for i in range(200)]
        rows[160] = self._row(1, 160, True, False, 4, ok)      # hit at decision 160 -> window 41..160
        rows += [self._row(1, 200, False, False, 0, bad)]       # not alive -> ignored
        s = e20.unjustified_split(rows, window=120)
        self.assertEqual(s['pre_hit'], {'vulnerable': 120, 'unjustified': 1, 'rate': 1 / 120})
        self.assertEqual(s['elsewhere'], {'vulnerable': 80, 'unjustified': 1, 'rate': 1 / 80})
        self.assertEqual(s['pre_hit_share_of_unjustified'], 0.5)

    def test_score_recorder(self):
        class OL:
            HORIZON = 60

            @staticmethod
            def first_argmax(sc):
                return max(range(len(sc)), key=lambda i: (sc[i], -i))
        rec = e20.ScoreRecorder(OL)
        self.assertEqual(rec.HORIZON, 60)
        self.assertEqual(rec.first_argmax([1, 3, 3]), 1)
        self.assertEqual(rec.scores, [[1.0, 3.0, 3.0]])

    def test_patched_train(self):
        calls = []

        def orig(*a, **kw):
            calls.append(kw)
        f = e20.patched_train(orig)
        f(entropy_coef=0.01, total_steps=10, seed=1, aux_loss_fn=lambda m: None)
        self.assertTrue(calls[0]['grad_telemetry'])
        with self.assertRaises(RuntimeError):
            f(entropy_coef=0.0, total_steps=10, seed=1, aux_loss_fn=lambda m: None)
        with self.assertRaises(RuntimeError):
            f(entropy_coef=0.01, total_steps=10, seed=1, aux_loss_fn=None)


@unittest.skipUnless(HAS_NUMPY, 'numpy')
class Weights(unittest.TestCase):
    def test_formula(self):
        import numpy as np
        raw, wn = e20.regret_weights(np.array([0.0, 5.0, 20.0, 100.0]))
        self.assertEqual(raw.tolist(), [1.0, 2.0, 5.0, 5.0])
        self.assertAlmostEqual(float(wn.mean()), 1.0)
        self.assertAlmostEqual(float(wn[1] / wn[0]), 2.0)

    def test_negative_rejected(self):
        import numpy as np
        with self.assertRaises(ValueError):
            e20.regret_weights(np.array([0.0, -1e-9]))


@unittest.skipUnless(HAS_TORCH, 'torch')
class AuxLoss(unittest.TestCase):
    def _setup(self, flat_scores):
        import numpy as np
        import torch
        import e17_ppo_aux_oracle as e17
        from native_rl.torch_ppo import SkillActorCritic
        torch.manual_seed(0)
        model = SkillActorCritic(546)
        rs = np.random.default_rng(1)
        n = 300
        X = rs.normal(size=(n, 546)).astype(np.float32)
        M = np.ones((n, 18), bool)
        M[::7, 5] = False
        S = np.zeros((n, 18)) if flat_scores else rs.normal(scale=6.0, size=(n, 18))
        Y = np.array([e17.ol.first_argmax(list(s)) for s in S])
        M[np.arange(n), Y] = True
        M[3, Y[3]] = False                                   # one mask-invalid label (excluded)
        buf = e17.AuxBuffer()
        buf.add(range(n), X, M, Y)
        return e17, model, buf, [list(map(float, s)) for s in S]

    def test_equal_weights_equal_e17_loss(self):
        import numpy as np
        e17, model, buf, scores = self._setup(True)
        st = e20.WeightStats()
        f_new = e20.weighted_aux_loss_factory(buf, np.random.default_rng(48500), scores, st)
        f_old = e17.aux_loss_factory(buf, np.random.default_rng(48500))
        for _ in range(5):
            ln, sn = f_new(model)
            lo, so = f_old(model)
            self.assertAlmostEqual(float(ln), float(lo), places=6)
            self.assertEqual((sn['n'], sn['excluded_masked_label']), (so['n'], so['excluded_masked_label']))
            self.assertEqual(sn['share_r_positive'], 0.0)
        self.assertEqual(st.n_rpos, 0)
        self.assertEqual(len(st.gn), 5)
        self.assertAlmostEqual(st.gn[0][0], st.gn[0][1], places=6)

    def test_weighted_no_grad_side_effect_and_regret_nonnegative(self):
        import numpy as np
        import torch
        e17, model, buf, scores = self._setup(False)
        st = e20.WeightStats()
        f = e20.weighted_aux_loss_factory(buf, np.random.default_rng(7), scores, st)
        loss, s = f(model)
        self.assertTrue(all(q.grad is None for q in model.parameters()))
        loss.backward()
        self.assertTrue(any(q.grad is not None for q in model.parameters()))
        self.assertGreater(st.n_rpos, 0)
        self.assertGreater(s['mean_raw_w'], 1.0)
        # weighted loss == manual computation
        rng = np.random.default_rng(7)
        ix = rng.choice(len(buf), size=64, replace=False)
        y, m = buf.Y[ix], buf.M[ix]
        valid = m[np.arange(64), y]
        from native_rl.ppo_v2 import apply_movement_mask
        with torch.no_grad():
            lg = apply_movement_mask(model(torch.as_tensor(buf.X[ix][valid]))[0], m[valid].tolist())
        S = np.asarray([scores[int(g)] for g in buf.G[ix][valid]])
        am = lg.argmax(1).numpy()
        r = S[np.arange(len(am)), y[valid]] - S[np.arange(len(am)), am]
        self.assertTrue((r >= 0).all())
        _, wn = e20.regret_weights(r)
        ce = torch.nn.functional.cross_entropy(lg, torch.as_tensor(y[valid]), reduction='none').numpy()
        self.assertAlmostEqual(float(loss), float((wn * ce).mean()), places=5)
        summ = st.summary()
        self.assertEqual(summ['aux_samples'], int(valid.sum()))
        self.assertEqual(sum(summ['r_histogram'].values()), int(valid.sum()))

    def test_label_mismatch_fails_closed(self):
        import numpy as np
        e17, model, buf, scores = self._setup(False)
        bad = [list(reversed(s)) for s in scores]
        f = e20.weighted_aux_loss_factory(buf, np.random.default_rng(7), bad, e20.WeightStats())
        with self.assertRaises(RuntimeError):
            f(model)


@unittest.skipUnless(HAS_TORCH and (EVIDENCE / 'result.json').exists(), 'evidence not committed yet')
class Recompute(unittest.TestCase):
    def test_recompute(self):
        stored = json.loads((EVIDENCE / 'result.json').read_text())
        again = e20.aggregate(EVIDENCE)
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(stored, sort_keys=True))


if __name__ == '__main__':
    unittest.main()
