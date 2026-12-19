"""Pure tests for M175 Amendment A2 (m175_continue_a2.py); no simulator."""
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
import m175_continue_a2 as a2  # noqa: E402


class _Fake:
    @staticmethod
    def cand(p):
        return f'm175_safe_of_{p}'


class A2(unittest.TestCase):
    def setUp(self):
        self.saved = (c.JOB_TRAIN, c.AMEND_MARK, c._D['m175'])

    def tearDown(self):
        c.JOB_TRAIN, c.AMEND_MARK, c._D['m175'] = self.saved

    def test_pin(self):
        self.assertEqual(hashlib.sha256((HERE / 'm175_continue.py').read_bytes()).hexdigest(), a2.CONT_SHA256)

    def test_a2_stop(self):
        # the supervisor's formula: 128 + phases left x 25,088 + 200,704
        self.assertEqual(a2.a2_stop(245), 128 + 6 * 25_088 + 200_704)
        self.assertEqual(a2.a2_stop(250), 128 + 25_088 + 200_704)
        for k2 in range(216, 251):
            self.assertEqual(a2.a2_stop(k2), c.needed(k2) + 128)              # as Amendment A: what the continuation needs + 128
        for k2 in (215, 251):
            with self.assertRaises(ValueError):
                a2.a2_stop(k2)

    def test_total_ok(self):
        r = a2.total_ok(5_000_000, [351_360, 376_448])
        self.assertEqual(r['worst_case_total'], 5_727_808)
        self.assertTrue(r['ok'])
        self.assertFalse(a2.total_ok(14_900_000, [200_000])['ok'])
        self.assertTrue(a2.total_ok(14_800_000, [200_000])['ok'])

    def test_wire_names(self):
        a2.wire()
        self.assertEqual(c.JOB_TRAIN, 'm175-train-cont-20261219')
        self.assertEqual(c.AMEND_MARK, 'M175 Amendment A2')
        self.assertEqual(a2.JOB_SRC, c.JOB_CONT)

    def test_amendment_a_never_taken_for_a2(self):
        ev_a = {'kind': 'experiment_plan', 'intervention': 'M175 Amendment A (lane B) ...', 'parent_ids': ['T-20261128-588', 'T-20261128-584'],
                'metrics': {'continue': {'48600': {'k': 232, 'hard_stop': 677_504}}}, 'event_id': 'T-20261128-589'}
        ev_a2 = {'kind': 'experiment_plan', 'intervention': 'M175 Amendment A2 (lane B) ...', 'parent_ids': ['T-20261128-592', 'T-20261128-584'],
                 'metrics': {'continue': {'48600': {'k': 247, 'hard_stop': 301_184}}}, 'event_id': 'T-20261128-593'}
        self.assertEqual(c.amendment([ev_a, ev_a2], 48600)['k'], 232)         # unwired: Amendment A, as before
        a2.wire()
        self.assertIsNone(c.amendment([ev_a], 48600))                         # wired: A's event does not start with the A2 mark
        self.assertEqual(c.amendment([ev_a, ev_a2], 48600), {'k': 247, 'hard_stop': 301_184, 'event_id': 'T-20261128-593'})
        self.assertIsNone(c.amendment([ev_a, ev_a2], 48500))

    def test_stopped_reads_the_continuation_job(self):
        with tempfile.TemporaryDirectory() as t:
            res = pathlib.Path(t)
            for job, rc, k, done in (('m175-train-20261219', 1, 232, False), ('m175-train-cont-20261219', 1, 247, False)):
                jd = res / job / 'train-safe-48600'
                cd = jd / 'm175_safe_of_48600'
                (jd / 'train').mkdir(parents=True)
                cd.mkdir(parents=True)
                body = f'model {job}'.encode()
                (cd / f'resume_model_phase{k}.pt').write_bytes(body)
                (cd / f'resume_state_phase{k}.json').write_text(json.dumps({'phase': k, 'model_sha256': hashlib.sha256(body).hexdigest(),
                                                                            'next_episode_index': k - 150}))
                (jd / 'runner_job.json').write_text(json.dumps({'rc': rc}))
                (jd / 'train' / 'runner_safe_48600.json').write_text(json.dumps({'chain': {'complete': done, 'last_completed_index': k}}))
                (jd / 'train' / 'budget_safe_48600.json').write_text(json.dumps({'charged': {'a': 200_704, 'b': 25_088}}))
                c.write_manifest(jd)
            c._D['m175'] = _Fake
            real_root = c.ROOT
            c.ROOT = res
            try:
                self.assertEqual(c.stopped(48600, results=res)['k'], 232)       # unwired: the first training job
                a2.wire()
                st = c.stopped(48600, results=res)
                self.assertEqual((st['k'], st['charged'], st['next_episode_index']), (247, 225_792, 97))
                self.assertEqual(st['job'], 'm175-train-cont-20261219/train-safe-48600')
            finally:
                c.ROOT = real_root

    def test_cp2_arm_chain_takes_the_last_job_with_251(self):
        try:
            import m175_cp2_eval as e
        except ImportError as x:                                                 # the CI step without numpy / torch
            self.skipTest(f'needs the CP2 driver stack: {x}')
        self.assertEqual(e.TRAIN_JOBS[-1], a2.JOB_CONT2)
        with tempfile.TemporaryDirectory() as t:
            res = pathlib.Path(t)
            for job in e.TRAIN_JOBS:
                (res / job / 'train-safe-48600' / 'm175_safe_of_48600').mkdir(parents=True)
            self.assertEqual(e.arm_chain(48600, res).parent.name, 'm175-train-20261219')
            (res / c.JOB_CONT / 'train-safe-48600' / 'm175_safe_of_48600' / 'cp1_model_phase251.pt').write_bytes(b'x')
            self.assertEqual(e.arm_chain(48600, res).parent.name, c.JOB_CONT)
            (res / a2.JOB_CONT2 / 'train-safe-48600' / 'm175_safe_of_48600' / 'cp1_model_phase251.pt').write_bytes(b'y')
            self.assertEqual(e.arm_chain(48600, res).parent.name, a2.JOB_CONT2)

    def test_main_refuses_other_modes(self):
        with self.assertRaises(SystemExit):
            a2.main(['m175-contcheck'])
        with self.assertRaises(SystemExit):
            a2.main(['restore', '--phase', '240'])


if __name__ == '__main__':
    unittest.main()
