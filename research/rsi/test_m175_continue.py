"""Pure tests for M175's continuation path (m175_continue.py); no simulator."""
import hashlib
import json
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m175_continue as c  # noqa: E402


class Rules(unittest.TestCase):
    def test_window_sources(self):
        self.assertEqual(c.window_sources(216), [(i, 'safe215') for i in range(209, 216)] + [(216, 'chain')])
        self.assertEqual(c.window_sources(240), [(i, 'chain') for i in range(233, 241)])
        self.assertEqual([s for _, s in c.window_sources(223)], ['chain'] * 8)
        self.assertEqual([s for _, s in c.window_sources(222)], ['safe215'] + ['chain'] * 7)
        for k in (215, 251, 300):
            with self.assertRaises(ValueError):
                c.window_sources(k)

    def test_needed_and_stops(self):
        self.assertEqual(c.needed(250), c.WINDOW + c.PHASE)
        self.assertEqual(c.needed(216), 200_704 + 35 * 25_088)
        # a job stopped after 240: charged = first window + 25 phases
        charged = 200_704 + 25 * 25_088
        s = c.stops(240, charged)
        self.assertEqual(s['authorised_stop'], 1_104_000 - charged)
        self.assertEqual(s['authorised_stop'], 11 * 25_088 + 128)               # the firing text's stop leaves no room for the window replay
        self.assertFalse(s['fits'])
        self.assertEqual(s['short_by'], c.needed(240) - s['authorised_stop'])
        self.assertEqual(s['phases_left'], 11)
        self.assertTrue(c.stops(240, charged, line=charged + c.needed(240))['fits'])

    def test_copy_rel(self):
        k = 230
        for rel, want in (('steps/phase216.steps.jsonl.gz', True), ('steps/phase230.steps.jsonl.gz', True), ('steps/phase231.steps.jsonl.gz', False),
                          ('skill/phase229.labels.npz', True), ('skill/phase229.rows.jsonl.gz', True), ('inputs175/phase230.json', True),
                          ('telemetry/phase231.aux_norms.jsonl.gz', False), ('phases.jsonl', True), ('torch_seeds.jsonl', True), ('train.jsonl', True),
                          ('resume_model_phase230.pt', False), ('resume_state_phase230.json', False), ('cp1_model_phase251.pt', False),
                          ('cp1_state_phase251.json', False), ('model.pt', False), ('failed_phase231.log', False)):
            self.assertEqual(c.copy_rel(rel, k), want, rel)

    def test_resume_gate_and_manifest(self):
        with tempfile.TemporaryDirectory() as t:
            job = pathlib.Path(t) / 'train-safe-48600'
            cd = job / 'm175_safe_of_48600'
            cd.mkdir(parents=True)
            (cd / 'resume_model_phase240.pt').write_bytes(b'model bytes')
            h = hashlib.sha256(b'model bytes').hexdigest()
            (cd / 'resume_state_phase240.json').write_text(json.dumps({'phase': 240, 'model_sha256': h, 'next_episode_index': 77}))
            (cd / 'steps').mkdir()
            (cd / 'steps' / 'phase240.steps.jsonl.gz').write_bytes(b'x')
            self.assertEqual(c.write_manifest(job), 3)
            man = c.manifest(job / 'SHA256SUMS')
            self.assertEqual(man['m175_safe_of_48600/resume_model_phase240.pt'], h)
            self.assertEqual(c.resume_gate(job, 48600, 240, 'm175_safe_of_48600'), h)
            self.assertIsNone(c.resume_gate(job, 48600, 239, 'm175_safe_of_48600'))
            (cd / 'resume_model_phase240.pt').write_bytes(b'changed')                 # file != manifest
            self.assertIsNone(c.resume_gate(job, 48600, 240, 'm175_safe_of_48600'))
            (cd / 'resume_model_phase240.pt').write_bytes(b'model bytes')
            (cd / 'resume_state_phase240.json').write_text(json.dumps({'phase': 240, 'model_sha256': 'f' * 64}))   # state != file
            self.assertIsNone(c.resume_gate(job, 48600, 240, 'm175_safe_of_48600'))

    def test_amendment(self):
        good = {'kind': 'experiment_plan', 'intervention': 'M175 Amendment A (continuation) ...', 'parent_ids': ['T-20261128-590', 'T-20261128-584'],
                'metrics': {'continue': {'48700': {'k': 241, 'hard_stop': 452_000}}}, 'event_id': 'T-20261128-591'}
        self.assertEqual(c.amendment([good], 48700), {'k': 241, 'hard_stop': 452_000, 'event_id': 'T-20261128-591'})
        self.assertIsNone(c.amendment([good], 48500))
        self.assertIsNone(c.amendment([dict(good, parent_ids=['T-20261128-590'])], 48700))
        self.assertIsNone(c.amendment([dict(good, kind='measurement')], 48700))
        self.assertIsNone(c.amendment([dict(good, intervention='M175 CP1 ...')], 48700))

    def test_strip_wall_and_tree(self):
        self.assertEqual(c.strip_wall({'a': 1, 'wall_s': 3, 'x': [{'final_ms_per_call': 2, 'b': 2}], 'finished_utc': 'z'}), {'a': 1, 'x': [{'b': 2}]})
        self.assertEqual(c.strip_wall({'cost_ratio': 2.2, 'decisions_per_s': 72.1, 'decisions': 25088, 'ok': True}), {'decisions': 25088, 'ok': True})
        with tempfile.TemporaryDirectory() as t:
            a, b = pathlib.Path(t) / 'a', pathlib.Path(t) / 'b'
            for d, w in ((a, 1.0), (b, 2.0)):
                (d / 'own').mkdir(parents=True)
                (d / 'own' / 'phase217.json').write_text(json.dumps({'ok': True, 'wall_s': w}))
                (d / 'train.jsonl').write_text(json.dumps({'j': 217, 'wall_s': w}) + '\n')
                (d / 'steps').mkdir()
                (d / 'steps' / 'phase217.steps.jsonl.gz').write_bytes(b'same')
            r = c.tree_diff(a, b)
            self.assertTrue(r['equal'])
            self.assertEqual(r['equal_wo_wall'], ['own/phase217.json', 'train.jsonl'])
            (b / 'steps' / 'phase217.steps.jsonl.gz').write_bytes(b'other')
            (b / 'extra.json').write_text('{}')
            r = c.tree_diff(a, b)
            self.assertFalse(r['equal'])
            self.assertEqual((r['differ'], r['only_b']), (['steps/phase217.steps.jsonl.gz'], ['extra.json']))

    def test_check_pass(self):
        r = {'rc_ok': True, 'workdir_216': {'window_arrays_equal': True, 'model_equal': True, 'state_equal': True, 'labels_equal': True},
             'phase217': {'phase_equal': {'x': True, 'model': True}, 'inputs175_equal': True}, 'chain_tree': {'equal': True}}
        self.assertTrue(c.check_pass(r))
        for path in (('workdir_216', 'window_arrays_equal'), ('phase217', 'inputs175_equal'), ('chain_tree', 'equal')):
            bad = json.loads(json.dumps(r))
            bad[path[0]][path[1]] = False
            self.assertFalse(c.check_pass(bad), path)
        bad = json.loads(json.dumps(r))
        bad['phase217']['phase_equal']['model'] = False
        self.assertFalse(c.check_pass(bad))
        self.assertFalse(c.check_pass(dict(r, rc_ok=False)))

    def test_pins_and_names(self):
        self.assertEqual(hashlib.sha256((HERE / 'm175_shield_inputs_train.py').read_bytes()).hexdigest(), c.M175_SHA256)
        self.assertEqual((c.JOB_TRAIN, c.JOB_CONT), ('m175-train-20261219', 'm175-train-cont-20261219'))
        self.assertEqual(c.CHECK_STOP, 2 * 200_704 + 3 * 25_088)


if __name__ == '__main__':
    unittest.main()
