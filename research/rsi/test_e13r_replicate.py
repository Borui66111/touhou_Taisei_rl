"""Tests for M24 / E13r (research/rsi/e13r_replicate.py). Pure tests need only the stdlib; the recompute test
needs numpy (CI torch step) and the committed evidence."""
import importlib.util
import json
import pathlib
import shutil
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import e13r_replicate as r  # noqa: E402
import e13_oracle_relabel as e13  # noqa: E402
import e9_dagger_continue as e9  # noqa: E402

HAS_NUMPY = importlib.util.find_spec('numpy') is not None
EVIDENCE = HERE / 'evidence' / 'e13r_replicate_20261130'
PATCHED = ('PREREGISTRATION', 'TASK_ID', 'LABEL_CAP', 'cand', 'e9', 'FORBIDDEN', '__file__', 'aggregate')


class Patched:
    def __enter__(self):
        self.saved = {k: getattr(e13, k) for k in PATCHED}
        r.install()
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            setattr(e13, k, v)


class Seeds(unittest.TestCase):
    def test_blocks(self):
        self.assertEqual([r.train_seed_r(p) for p in r.PARENTS], [56500, 57600, 58700])

    def test_blocks_disjoint_from_everything_used(self):
        old = {e9.train_seed(arm, p) for arm in ('ON', 'OFF') for p in r.PARENTS}
        self.assertTrue(all(s in r.OLD_BLOCKS for s in old))
        for p in r.PARENTS:
            block = range(r.train_seed_r(p), r.train_seed_r(p) + 1000)
            for bad in (r.OLD_BLOCKS, range(42152, 42168), range(43000, 43100), range(47000, 48000)):
                self.assertFalse(set(block) & set(bad))
        starts = sorted(r.train_seed_r(p) for p in r.PARENTS)
        self.assertTrue(all(b - a >= 1000 for a, b in zip(starts, starts[1:])))

    def test_e13_defaults_untouched_without_install(self):
        self.assertEqual(e9.train_seed('ON', 48500), 53500)
        self.assertEqual(e13.LABEL_CAP, 4_200_000)
        self.assertEqual(e13.cand('ORACLE', 48500), 'e13_oracle_of_48500')


class Install(unittest.TestCase):
    def test_install_patches_e13_only_inside(self):
        with Patched():
            self.assertEqual(e13.e9.train_seed('ON', 48600), 57600)
            self.assertEqual(e13.e9.E8_CHILDREN, e9.E8_CHILDREN)          # passthrough
            self.assertEqual(e13.cand('CONTROL', 48700), 'e13r_control_of_48700')
            self.assertEqual(e13.LABEL_CAP, 3_200_000)
            self.assertEqual(e13.TASK_ID, 'M24')
            self.assertTrue(e13.__file__.endswith('e13r_replicate.py'))
            self.assertIn(53500, e13.FORBIDDEN)
            self.assertIn(42152, e13.FORBIDDEN)
            self.assertNotIn(47000, e13.FORBIDDEN)       # fidelity check labels M16 rollouts on 47000-47003
            self.assertNotIn(56500, e13.FORBIDDEN)
            with self.assertRaises(ValueError):
                e13.e9.train_seed('OFF', 48500)
        self.assertEqual(e13.LABEL_CAP, 4_200_000)

    def test_worst_case_budget(self):
        mech = 4 * e13.MAX_EPISODE_DECISIONS * 2 + 200 * 18 * 60
        card = 4 * 20_000 + 100 * 18 * 60
        evals = 16 * e13.MAX_EPISODE_DECISIONS
        oracle = 80_000 + r.LABEL_CAP_R + evals + card
        control = 80_000 + evals + card
        worst = 3 * oracle + 3 * control + 2 * mech + 66_220 + 5_744
        self.assertLessEqual(oracle + mech, e13.BUDGET)
        self.assertLessEqual(worst, 13_100_000)
        self.assertLessEqual(20_900_000 + 4_320_000 + worst, 40_000_000)


class Verdicts(unittest.TestCase):
    M17 = {48500: 0.0729, 48600: 0.1787, 48700: -0.1087}

    def test_pooled_supported(self):
        v, ev = r.verdict_pooled(self.M17, {48500: 0.10, 48600: 0.08, 48700: 0.05}, True)
        self.assertEqual(v, 'SUPPORTED')
        self.assertEqual(ev['improved'], 5)

    def test_pooled_falsified(self):
        v, _ = r.verdict_pooled(self.M17, {48500: -0.10, 48600: -0.10, 48700: -0.10}, True)
        self.assertEqual(v, 'FALSIFIED')

    def test_pooled_floor_blocks(self):
        v, _ = r.verdict_pooled(self.M17, {48500: 0.30, 48600: 0.10, 48700: -0.16}, True)
        self.assertEqual(v, 'INDETERMINATE')

    def test_pooled_needs_four_improved(self):
        v, _ = r.verdict_pooled(self.M17, {48500: 0.30, 48600: -0.01, 48700: -0.01}, True)
        self.assertEqual(v, 'INDETERMINATE')

    def test_pooled_incomplete(self):
        v, ev = r.verdict_pooled(self.M17, {48500: 0.3, 48600: 0.3, 48700: 0.3}, False)
        self.assertEqual(v, 'INDETERMINATE')
        self.assertEqual(ev['pairs'], [])

    def test_m17_committed_changes(self):
        rel = r.m17_relative_changes()
        self.assertEqual(sorted(rel), r.PARENTS)
        self.assertAlmostEqual(rel[48600], (5720.9375 - 4853.5) / 4853.5)

    def test_cap_limited(self):
        res = {'candidates': {'a': {'relabel_totals': {'dropped_at_cap': 11, 'candidate_targets': 100}},
                              'b': {'relabel_totals': {'dropped_at_cap': 10, 'candidate_targets': 100}},
                              'c': {}}}
        self.assertEqual(r.cap_limited(res), {'a': 0.11})

    def test_seed_audit(self):
        res = {'candidates': {'x': {'training_episode_seeds': [56500, 56501, 57600, 58700]}}}
        self.assertTrue(r.seed_audit(res)['pass'])
        res['candidates']['y'] = {'training_episode_seeds': [53500]}
        self.assertFalse(r.seed_audit(res)['pass'])


@unittest.skipUnless(HAS_NUMPY and (EVIDENCE / 'result.json').exists(), 'needs numpy + committed E13r evidence')
class Recompute(unittest.TestCase):
    def test_recompute_reproduces(self):
        with Patched(), tempfile.TemporaryDirectory() as td:
            dst = pathlib.Path(td) / 'ev'
            shutil.copytree(EVIDENCE, dst)
            again = e13.aggregate(dst)
            stored = json.loads((EVIDENCE / 'result.json').read_text())
            self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(stored, sort_keys=True))
            for c in stored['candidates']:
                card = EVIDENCE / c / 'DATASET_CARD.json'
                if card.exists():
                    self.assertEqual((dst / c / 'DATASET_CARD.json').read_text(), card.read_text())


if __name__ == '__main__':
    unittest.main()
