"""Pure tests for research/rsi/m67_v4_demo_ppo.py (no simulator). The mixed-aux test needs numpy + torch."""
import importlib.util
import json
import pathlib
import random
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m67_v4_demo_ppo as m  # noqa: E402

HAVE_NP_TORCH = importlib.util.find_spec('numpy') is not None and importlib.util.find_spec('torch') is not None


class Pins(unittest.TestCase):
    def test_drivers_pinned(self):
        self.assertTrue(m.m61_file_ok())
        self.assertTrue(m.m65_file_ok())

    def test_s1n_demo_phase_is_m65s_entry(self):
        import m65_teacher_v4 as m65
        self.assertEqual(m.DEMO_PHASES['s1n'], m65.PHASES['s1n'])
        self.assertEqual(m.DEMO_PHASES['s3e20']['cap'], 20000)
        self.assertEqual(m.DEMO_PHASES['s3e20']['planner'], 'v31')
        self.assertEqual(m.DEMO_PHASES['s3e20']['difficulty'], 1)
        # m65's worst-case search rule must allow a search at decision 0 at a 20k cap
        self.assertTrue(m65.search_allowed(0, 0, 20000, m.DEMO_PHASES['s3e20']['ceil'], 0))

    def test_parents_s16_from_m63(self):
        r = json.loads((m.M63_DIR / 'result.json').read_text())
        for p in m.PARENTS:
            self.assertEqual(Fraction(str(r['candidates'][f'e28r_s3ppo_of_{p}']['S16'])), m.PARENT_S16[p])
        self.assertAlmostEqual(float(m.PARENT_S16_ARM), 6754.979166666667)
        self.assertAlmostEqual(float(m.S3_SUPPORT_RATIO * m.PARENT_S16_ARM), 7430.477083333334)


class Seeds(unittest.TestCase):
    def test_seed_audit(self):
        self.assertTrue(m.seed_audit()['pass'])
        for p in m.PARENTS:
            self.assertFalse(any(m.overlaps(m.block_of(p), r) for r in m.REJECTED_BLOCKS))
        self.assertEqual(m.block_of(48500), (97000, 97999))

    def test_demo_and_val_seeds_outside_used_and_dev_sealed(self):
        allseeds = m.DEMO_SEEDS['s3e20'] + m.DEMO_SEEDS['s1n'] + m.VAL_SEEDS[3] + m.VAL_SEEDS[1]
        self.assertEqual(len(set(allseeds)), 48)
        for s in allseeds:
            self.assertFalse(any(lo <= s <= hi for lo, hi in m.USED_BLOCKS))
        for p in m.PARENTS:
            lo, hi = m.block_of(p)
            self.assertFalse(any(lo <= s <= hi for s in allseeds))

    def test_torch_seed(self):
        self.assertEqual(m.actual_torch_seed(48500, 0), 7850000)
        self.assertEqual(m.actual_torch_seed(48700, 11), 7870011)

    def test_stage_difficulty(self):
        self.assertEqual(m.stage_difficulty(3), 1)
        self.assertEqual(m.stage_difficulty(1), 2)


class DemoStart(unittest.TestCase):
    def test_start_range_uses_training_cap(self):
        self.assertEqual(m.start_range(20000, 3), (0, 9700))
        self.assertEqual(m.start_range(8000, 3), (0, 7700))
        self.assertEqual(m.start_range(12009, 1), (0, 11709))
        with self.assertRaises(ValueError):
            m.start_range(200, 1)

    def test_prefix_cuts_deterministic_and_in_range(self):
        passed = {'s3e20': [(96000, 20000), (96001, 15000)], 's1n': [(96100, 12000), (96101, 11800)]}
        a, b = m.prefix_cuts(passed), m.prefix_cuts(passed)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 20)
        self.assertEqual([x[0] for x in a], ['s3e20'] * 10 + ['s1n'] * 10)
        n = {s: k for ph in passed for s, k in passed[ph]}
        for ph, s, st in a:
            lo, hi = m.start_range(n[s], m.STAGE_OF_DEMO_PHASE[ph])
            self.assertTrue(lo <= st <= hi)

    @unittest.skipUnless(HAVE_NP_TORCH, 'numpy / torch')
    def test_draw_start(self):
        import numpy as np
        demos = [{'actions': [0] * 12000}, {'actions': [0] * 20000}]
        r1, r2 = np.random.default_rng([1, 2, 670]), np.random.default_rng([1, 2, 670])
        seq1 = [m.draw_start(r1, demos, 3) for _ in range(200)]
        seq2 = [m.draw_start(r2, demos, 3) for _ in range(200)]
        self.assertEqual(seq1, seq2)
        starts = [x for x in seq1 if x[1] is not None]
        self.assertTrue(60 <= len(starts) <= 140)
        for u, (i, s) in starts:
            self.assertTrue(u < 0.5 and 0 <= s <= 9700 and i in (0, 1))
        for u, pick in seq1:
            self.assertEqual(pick is None, u >= 0.5)
        u, pick = m.draw_start(np.random.default_rng(5), demos, 1, force=True)
        self.assertIsNotNone(pick)


class CP(unittest.TestCase):
    def _demos(self, n_pass=40, deaths=0, s3_alive=20000):
        recs = {}
        for ph in ('s3e20', 's1n'):
            recs[ph] = []
            for i in range(20):
                ok = (i + (20 if ph == 's1n' else 0)) < n_pass
                recs[ph].append({'seed': i, 'replay_pass': ok, 'deaths': deaths if i == 0 else 0,
                                 'alive_frames': s3_alive if ph == 's3e20' else 12000})
        return recs

    def _smoke(self, ok=True):
        return {'ctrl': {'pass': ok}, 'v4': {'pass': True}}

    def _prefix(self, n_eq=20):
        return [{'equal': i < n_eq} for i in range(20)]

    def test_cp1_pass_and_each_threshold(self):
        self.assertTrue(m.cp1_pass(self._demos(), self._prefix(), self._smoke())['pass'])
        self.assertTrue(m.cp1_pass(self._demos(n_pass=38), self._prefix(), self._smoke())['pass'])
        self.assertFalse(m.cp1_pass(self._demos(n_pass=37), self._prefix(), self._smoke())['pass'])
        self.assertTrue(m.cp1_pass(self._demos(deaths=5), self._prefix(), self._smoke())['pass'])      # 5/20 = 0.25
        self.assertFalse(m.cp1_pass(self._demos(deaths=6), self._prefix(), self._smoke())['pass'])
        self.assertFalse(m.cp1_pass(self._demos(s3_alive=9999), self._prefix(), self._smoke())['pass'])
        self.assertTrue(m.cp1_pass(self._demos(s3_alive=10000), self._prefix(), self._smoke())['pass'])
        self.assertFalse(m.cp1_pass(self._demos(), self._prefix(19), self._smoke())['pass'])
        self.assertFalse(m.cp1_pass(self._demos(), self._prefix()[:19], self._smoke())['pass'])
        self.assertFalse(m.cp1_pass(self._demos(), self._prefix(), self._smoke(False))['pass'])

    def test_val_score_and_selection(self):
        self.assertEqual(m.val_score(7000, 3), 10000)
        self.assertEqual(m.select_phase(10000, 10000), 11)
        self.assertEqual(m.select_phase(10001, 10000), 5)
        self.assertEqual(m.select_phase(9999, 10000), 11)

    def test_cp2(self):
        par = {48500: 6000, 48600: 6000, 48700: 6000}
        ok_s3 = {(a, p): 5000 for a in m.ARMS for p in m.PARENTS}
        c = {p: 10000 for p in m.PARENTS}
        a = {p: 10300 for p in m.PARENTS}
        cl0 = {p: 1 for p in m.PARENTS}
        self.assertTrue(m.cp2_pass(a, c, cl0, cl0, ok_s3, par)['pass'])                 # ratio exactly 1.03
        self.assertFalse(m.cp2_pass({p: 10299 for p in m.PARENTS}, c, cl0, cl0, ok_s3, par)['pass'])
        cl2 = {48500: 2, 48600: 2, 48700: 1}
        self.assertTrue(m.cp2_pass({p: 9000 for p in m.PARENTS}, c, cl2, cl0, ok_s3, par)['pass'])  # +2 clears
        bad = dict(ok_s3)
        bad[('ctrl', 48600)] = 4799                                                     # < 0.8 x 6000
        self.assertEqual(m.cp2_pass(a, c, cl0, cl0, bad, par)['collapsed'], ['ctrl_48600'])
        self.assertFalse(m.cp2_pass(a, c, cl0, cl0, bad, par)['pass'])
        edge = dict(ok_s3)
        edge[('v4', 48500)] = 4800
        self.assertTrue(m.cp2_pass(a, c, cl0, cl0, edge, par)['pass'])


class Final(unittest.TestCase):
    P = m.PARENT_S16_ARM

    def test_stage3(self):
        c = {p: Fraction(7000) for p in m.PARENTS}
        a = {p: Fraction(7700) for p in m.PARENTS}                           # 1.10 x 7000; >= 7430.48
        self.assertEqual(m.verdict_stage3(a, c)[0], 'SUPPORTED')
        self.assertEqual(m.verdict_stage3(a, c, guard_ok=False)[0], 'INDETERMINATE')
        self.assertEqual(m.verdict_stage3(a, c, complete=False)[0], 'INDETERMINATE')
        self.assertEqual(m.verdict_stage3({p: Fraction(7699) for p in m.PARENTS}, c)[0], 'INDETERMINATE')
        self.assertEqual(m.verdict_stage3({p: Fraction(7140) for p in m.PARENTS}, c)[0], 'FALSIFIED')   # 1.02 x
        self.assertEqual(m.verdict_stage3({p: Fraction(7141) for p in m.PARENTS}, c)[0], 'INDETERMINATE')
        lo = {p: Fraction(6000) for p in m.PARENTS}
        self.assertEqual(m.verdict_stage3({p: Fraction(6754) for p in m.PARENTS}, lo)[0], 'FALSIFIED')  # < parents
        two = {48500: Fraction(9000), 48600: Fraction(9000), 48700: Fraction(6000)}
        c2 = {48500: Fraction(7000), 48600: Fraction(7000), 48700: Fraction(7000)}
        self.assertEqual(m.verdict_stage3(two, c2)[0], 'SUPPORTED')        # mean 8000 = 1.143 x, 2/3 better
        one = {48500: Fraction(11000), 48600: Fraction(7000), 48700: Fraction(6000)}
        self.assertEqual(m.verdict_stage3(one, c2)[0], 'INDETERMINATE')    # same mean, only 1/3 better
        self.assertEqual(m.verdict_stage3(one, c2)[1]['arm_gt_ctrl_lineages'], 1)
        # >= 1.10 x CONTROL but below 1.10 x parents -> not SUPPORTED
        c3 = {p: Fraction(6500) for p in m.PARENTS}
        a3 = {p: Fraction(7150) for p in m.PARENTS}
        self.assertEqual(m.verdict_stage3(a3, c3)[0], 'INDETERMINATE')

    def test_normal(self):
        self.assertEqual(m.verdict_normal(34, 29, 79)[0], 'SUPPORTED')
        self.assertEqual(m.verdict_normal(34, 29, 80)[0], 'INDETERMINATE')       # 80 > 79.9
        self.assertEqual(m.verdict_normal(34, 29, 79, guard_ok=False)[0], 'INDETERMINATE')
        self.assertEqual(m.verdict_normal(33, 28, 50)[0], 'INDETERMINATE')       # < 34
        self.assertEqual(m.verdict_normal(40, 36, 50)[0], 'INDETERMINATE')       # < CONTROL + 5
        self.assertEqual(m.verdict_normal(30, 30, 50)[0], 'FALSIFIED')           # <= CONTROL
        self.assertEqual(m.verdict_normal(29, 20, 50)[0], 'FALSIFIED')           # <= 29
        self.assertEqual(m.verdict_normal(40, 20, 50, complete=False)[0], 'INDETERMINATE')

    def test_guard(self):
        self.assertTrue(m.guard_ok(45, 30, 0, 0, True))
        self.assertFalse(m.guard_ok(44, 30, 0, 0, True))
        self.assertFalse(m.guard_ok(45, 31, 0, 0, True))
        self.assertFalse(m.guard_ok(48, 0, 1, 0, True))
        self.assertFalse(m.guard_ok(48, 0, 0, 1, True))
        self.assertFalse(m.guard_ok(48, 0, 0, 0, False))


class Card(unittest.TestCase):
    def test_card_pick(self):
        passed = {'s3e20': list(range(96000, 96020)), 's1n': list(range(96100, 96120))}
        av = {(ph, s): [(k % 3) != 0 for k in range(500)] for ph in passed for s in passed[ph]}
        a, b = m.card_pick(passed, av), m.card_pick(passed, av)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 10)
        self.assertEqual(sum(len(v) for v in a.values()), 100)
        for (ph, s), ks in a.items():
            self.assertTrue(all(av[(ph, s)][k] for k in ks))


@unittest.skipUnless((m.OUT_DIR / 'cp1' / 'cp1.json').exists(), 'CP1 not committed yet')
class CommittedCP1(unittest.TestCase):
    def test_cp1_verdict_reproduces_from_committed_files(self):
        out = m.OUT_DIR
        com = json.loads((out / 'cp1' / 'cp1.json').read_text())
        recs = {ph: [m._demo_record(out, ph, s) for s in m.DEMO_SEEDS[ph]] for ph in m.DEMO_SEEDS}
        again = m.cp1_pass(recs, json.loads((out / 'cp1' / 'prefix_check.json').read_text())['rows'],
                           json.loads((out / 'cp1' / 'smoke.json').read_text()))
        self.assertEqual(json.loads(json.dumps(again)), com['cp1'])
        buf = json.loads((out / 'demo_buffer.json').read_text())
        self.assertEqual([(d['phase'], d['seed']) for d in buf['demos']],
                         [('s3e20', s) for s in m.DEMO_SEEDS['s3e20']] + [('s1n', s) for s in m.DEMO_SEEDS['s1n']])
        self.assertEqual(buf['states'], sum(d['n'] for d in buf['demos']))


@unittest.skipUnless(HAVE_NP_TORCH, 'numpy / torch')
class MixedAux(unittest.TestCase):
    def test_half_and_half_and_deterministic(self):
        import numpy as np
        import torch
        import e17_ppo_aux_oracle as e17

        class Demo:
            def __init__(self, n):
                rng = np.random.default_rng(0)
                self.X = rng.normal(size=(n, 612)).astype(np.float32)
                self.M = np.ones((n, 18), bool)
                self.Y = rng.integers(0, 18, n).astype(np.int64)

            def __len__(self):
                return len(self.Y)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                torch.manual_seed(0)
                self.l = torch.nn.Linear(612, 18)

            def forward(self, x):
                return self.l(x), None, None
        buf = e17.AuxBuffer(cap=1000)
        rng0 = np.random.default_rng(1)
        buf.add(np.arange(300), rng0.normal(size=(300, 612)).astype(np.float32), np.ones((300, 18), bool),
                rng0.integers(0, 18, 300))
        out = []
        for _ in range(2):
            telem = {'calls': 0, 'demo_drawn': 0, 'ctrl_drawn': 0}
            f = m.mixed_aux_factory_builder(Demo(5000), np.random.default_rng([1, 2, 67]), telem)(
                buf, np.random.default_rng([1, 2]), lam=1.0, batch=64)
            loss, info = f(Model())
            out.append((float(loss), info, telem))
        self.assertEqual(out[0], out[1])
        self.assertEqual(out[0][1]['n'], 64)
        self.assertEqual(out[0][1]['n_demo'], 32)
        self.assertEqual(out[0][2], {'calls': 1, 'demo_drawn': 32, 'ctrl_drawn': 32})


if __name__ == '__main__':
    unittest.main()
