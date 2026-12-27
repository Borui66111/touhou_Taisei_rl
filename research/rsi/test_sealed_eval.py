"""Pure tests for research/rsi/sealed_eval.py (SEALED-1 guards and summaries; no simulator, no torch)."""
import json
import pathlib
import re
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import sealed_eval as m  # noqa: E402


class Guards(unittest.TestCase):
    def test_sealed_seed_only_block_1(self):
        for s in range(43000, 43016):
            self.assertEqual(m.check_episode_seed(s, True), s)
        for s in (42999, 43016, 43099, 43050, 42152, 42167, 47000, 0):
            with self.assertRaises(SystemExit):
                m.check_episode_seed(s, True)

    def test_check_episode_only_dev_42152(self):
        self.assertEqual(m.check_episode_seed(42152, False), 42152)
        for s in (42153, 43000, 43015, 47000):
            with self.assertRaises(SystemExit):
                m.check_episode_seed(s, False)

    def test_block_is_block_1(self):
        self.assertEqual(m.BLOCK_1, tuple(range(43000, 43016)))
        self.assertEqual(len(m.BLOCK_1), 16)

    def test_refuse_if_result_exists(self):
        with tempfile.TemporaryDirectory() as t:
            m.refuse_if_done(t)                       # nothing yet -> ok
            d = pathlib.Path(t) / 'sealed_1_20990101'
            d.mkdir()
            m.refuse_if_done(t)                       # dir without result -> ok
            (d / 'result.json').write_text('{}')
            with self.assertRaises(SystemExit):
                m.refuse_if_done(t)

    def test_child_refuses_existing_report(self):
        with tempfile.TemporaryDirectory() as t:
            pre = pathlib.Path(t) / 's1_43000'
            pathlib.Path(str(pre) + '.report.jsonl.gz').write_text('x')
            a = type('A', (), dict(seed=43000, sealed=True, out_prefix=str(pre), who='agent'))()
            with self.assertRaises(SystemExit):
                m.cmd_episode(a)

    def test_model_sha_guard(self):
        with tempfile.TemporaryDirectory() as t:
            p = pathlib.Path(t) / 'model.pt'
            p.write_bytes(b'not the milestone agent')
            with self.assertRaises(SystemExit):
                m.check_model(p)
        if m.AGENT_MODEL.exists():
            self.assertEqual(m.check_model(m.AGENT_MODEL), m.AGENT_SHA256)

    def test_budget_rule(self):
        self.assertTrue(m.can_launch(0, 0))
        self.assertTrue(m.can_launch(480_000, 0))
        self.assertFalse(m.can_launch(480_001, 0))
        self.assertFalse(m.can_launch(470_000, 20_000))
        self.assertEqual(m.SEALED_BUDGET, 500_000)

    def test_sealed_list_not_in_training_code(self):
        """No non-test module (training, evaluation, labelling code) imports this driver or names a block-1 seed."""
        offenders = []
        files = list(HERE.glob('*.py')) + list((ROOT / 'my_test' / 'native_rl').glob('*.py'))
        for f in files:
            if f.name == 'sealed_eval.py' or f.name.startswith('test_'):
                continue     # tests may name sealed seeds to assert that they are rejected
            if f.name in ('sealed2_eval.py', 'sealed3_eval.py', 'sealed4_eval.py'):   # SEALED-3 / -4 (G2, own block only): same rule
                # SEALED-2 driver (G2, block 2 only): reuses this module's pure helpers (wilson, _per_seed with
                # sealed_task='SEALED-2'); it must not name a block-1 seed
                self.assertIsNone(re.search(r'\b430(0[1-9]|1[0-5])\b', f.read_text()), f.name)
                continue
            if f.name == 'vid1_milestone_video.py':
                # G4 render driver: reuses the agent eval path on dev 42152 via the check guard; it must not
                # name a sealed seed
                self.assertIsNone(re.search(r'\b430\d\d\b', f.read_text()), f.name)
                continue
            txt = f.read_text(errors='ignore')
            if re.search(r'\bsealed_eval\b', txt) or re.search(r'\b430(0\d|1[0-5])\b', txt.replace('43000', '')):
                offenders.append(f.name)
        self.assertEqual(offenders, [])


class Pure(unittest.TestCase):
    def test_wilson(self):
        self.assertIsNone(m.wilson(0, 0))
        lo, hi = m.wilson(16, 16)
        self.assertAlmostEqual(lo, 0.8064, places=3)
        self.assertEqual(hi, 1.0)
        lo, hi = m.wilson(8, 16)
        self.assertAlmostEqual(lo, 0.2800, places=3)
        self.assertAlmostEqual(hi, 0.7200, places=3)

    def test_first_hit(self):
        def row(i, alive, inv, d0, d1, alive1):
            return {'action_index': i, 'pre': {'alive': alive, 'invulnerable': inv, 'deaths': d0},
                    'post': {'alive': alive1, 'deaths': d1}}
        rows = [row(0, True, False, 0, 0, True), row(1, True, True, 0, 0, False), row(2, True, False, 0, 0, False)]
        self.assertEqual(m.first_hit_index(rows), 2)
        self.assertIsNone(m.first_hit_index(rows[:2]))

    def test_summarize_and_gap(self):
        per = [{'seed': 1, 'won': True, 'cleared': True, 'deaths': 1, 'bombs': 0, 'alive': 12000, 'frames': 12100,
                'first_hit': 500, 'fatal_outward': 0},
               {'seed': 2, 'won': False, 'cleared': False, 'deaths': 4, 'bombs': 0, 'alive': 8000, 'frames': 8300,
                'first_hit': 500, 'fatal_outward': 0},
               {'seed': 3, 'status': 'not_run'}]
        s = m.summarize(per)
        self.assertEqual((s['episodes'], s['clears'], s['deaths'], s['not_run']), (2, 1, 5, [3]))
        self.assertEqual(s['clear_as_cap_mean'], (20000 + 8000) / 2)
        self.assertEqual(s['mean_alive_report_only'], 10000)
        self.assertEqual(s['distinct_first_hit_decisions'], 1)
        self.assertEqual(s['decisions'], 20400)
        g = m.gap({'clears': 16, 'deaths': 7, 'clear_as_cap_mean': 20000, 'mean_alive_report_only': 12500}, s)
        self.assertEqual(g['clears'], 15)
        self.assertEqual(g['deaths'], 2)
        self.assertEqual(g['clear_as_cap_mean'], 6000)

    def test_recompute_if_result(self):
        for d in sorted(HERE.glob('evidence/sealed_1_*')):
            if (d / 'result.json').exists() and (d / 'SHA256SUMS').exists():
                r = json.loads((d / 'result.json').read_text())
                self.assertTrue(r['report_only'])
                self.assertEqual(r['sealed_block'], [43000, 43015])
                self.assertEqual(r['agent']['sha256'], m.AGENT_SHA256)


class QA18FailClosed(unittest.TestCase):
    """QA-18: _per_seed must not swallow errors from the fatal-outward check (fail closed, re-raise with context)."""

    def _one_episode(self, d, seed):
        import gzip
        rep = {'won': True, 'cleared': True, 'deaths': 0, 'bombs_used': 0, 'alive_frames': 2, 'frames': 2}
        row = {'action_index': 0, 'pre': {'alive': True, 'invulnerable': False, 'deaths': 0},
               'post': {'alive': True, 'deaths': 0}}
        for suffix, rows in (('report', [rep]), ('trace', [row, row])):
            with gzip.open(d / f'e_{seed}.{suffix}.jsonl.gz', 'wt', encoding='utf-8') as f:
                f.write(''.join(json.dumps(r) + '\n' for r in rows))

    def _with_analyze(self, fn, *args, **kw):
        import survival_dodge_audit as sda
        old = sda.analyze
        sda.analyze = fn
        try:
            return m._per_seed(*args, **kw)
        finally:
            sda.analyze = old

    def test_error_propagates_with_sealed_task(self):
        import survival_dodge_audit as sda

        def boom(rows, sealed_task=None):
            raise sda.InvalidTrace('sealed final seed data are not allowed for RSI diagnostics')
        with tempfile.TemporaryDirectory() as t:
            d = pathlib.Path(t)
            self._one_episode(d, 42152)
            with self.assertRaisesRegex(RuntimeError, r'fatal outward check failed for seed 42152.*SEALED-2'):
                self._with_analyze(boom, d, 'agent', [42152], lambda s: f'e_{s}', sealed_task='SEALED-2')

    def test_other_error_propagates_without_sealed_task(self):
        def boom(rows, sealed_task=None):
            raise KeyError('pre')
        with tempfile.TemporaryDirectory() as t:
            d = pathlib.Path(t)
            self._one_episode(d, 42152)
            with self.assertRaisesRegex(RuntimeError, r'KeyError'):
                self._with_analyze(boom, d, 'agent', [42152], lambda s: f'e_{s}')

    def test_sealed1_refusal_path_kept_only_without_sealed_task(self):
        import survival_dodge_audit as sda

        def refuse(rows, sealed_task=None):
            raise sda.InvalidTrace('sealed final seed data are not allowed for RSI diagnostics')
        with tempfile.TemporaryDirectory() as t:
            d = pathlib.Path(t)
            self._one_episode(d, 42152)
            per = self._with_analyze(refuse, d, 'agent', [42152], lambda s: f'e_{s}')
            self.assertIsNone(per[0]['fatal_outward'])
            self.assertIn('InvalidTrace', per[0]['fatal_outward_unavailable'])

    def test_success_path_unchanged(self):
        def ok(rows, sealed_task=None):
            return {'metrics': {'fatal_outward_command_decisions': 0}}
        with tempfile.TemporaryDirectory() as t:
            d = pathlib.Path(t)
            self._one_episode(d, 42152)
            per = self._with_analyze(ok, d, 'agent', [42152], lambda s: f'e_{s}', sealed_task='SEALED-2')
            self.assertEqual((per[0]['fatal_outward'], per[0]['fatal_outward_unavailable']), (0, None))


if __name__ == '__main__':
    unittest.main()
