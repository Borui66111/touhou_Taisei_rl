"""Pure tests for M190 (m190_move_whole_game.py); no simulator, no game."""
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace as N

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "my_test"))
try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("numpy missing")
import m190_move_whole_game as s  # noqa: E402

PRE = [{'kind': 'experiment_plan', 'intervention': 'M190 preregistration ...', 'event_id': 'T-1'}]


def A(**k):
    d = dict(arm=s.BOMB, dev=False, identity=False, check=False, stage=1, difficulty=4)
    d.update(k)
    return N(**d)


class Seeds(unittest.TestCase):
    def test_counted_move_only_after_prereg(self):
        a = A(cand=s.cand(48500, s.MOVE), stage=3, seed=173194)
        self.assertFalse(s.seed_allowed(a, []))
        self.assertTrue(s.seed_allowed(a, PRE))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.SAFE), stage=3, seed=173194), PRE))

    def test_lunatic_only_and_first_seeds(self):
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MOVE), stage=3, difficulty=3, seed=173194), PRE))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MOVE), stage=3, seed=173195), PRE))   # first seed 173193 is not a game start
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MOVE), stage=1, seed=173288), PRE))

    def test_identity_and_pipeline(self):
        self.assertTrue(s.seed_allowed(A(cand=s.cand(48600, s.SAFE), stage=6, seed=173233, identity=True), []))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.SAFE), stage=6, seed=173233, identity=True), []))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48600, s.MOVE), stage=6, seed=173233, identity=True), []))
        self.assertTrue(s.seed_allowed(A(cand=s.cand(48600, s.MOVE), stage=2, seed=190695, check=True), []))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48700, s.MOVE), stage=2, seed=190695, check=True), []))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48600, s.MOVE), stage=1, seed=190700, check=True), []))

    def test_never_sealed_dev_or_other_arm(self):
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MOVE), stage=1, seed=173192, dev=True), PRE))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MOVE), stage=1, seed=173192, arm='learned'), PRE))
        self.assertFalse(s.seed_allowed(A(cand='m178_safe215_of_48500', stage=1, seed=173192), PRE))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MOVE), stage=1, seed=43000), PRE))


class Queue(unittest.TestCase):
    def test_queue_is_m178s_lunatic_games(self):
        q = s.queue()
        self.assertEqual(len(q), 48)
        self.assertEqual(len(set(q)), 48)
        self.assertEqual(sorted(q), sorted((p, x) for p in s.PARENTS for x in range(173192, 173288, 6)))
        m178 = [(p, x) for d, p, x, _ in s.m178.pair_specs() if d == 'l']
        self.assertEqual(q, m178)

    def test_main_and_rest(self):
        main = [s.shard_games('main', i)[0] for i in range(s.N_MAIN)]
        self.assertEqual(main, s.queue()[:46])
        self.assertEqual(s.shard_games('rest', 0, set(main)), s.queue()[46:])
        with self.assertRaises(ValueError):
            s.shard_games('main', 46)
        with self.assertRaises(ValueError):
            s.shard_games('rest', 1, set())

    def test_stops(self):
        self.assertTrue(s.main_fits(445_770)['ok'])
        self.assertFalse(s.main_fits(445_771)['ok'])
        r = s.rest_stop(5_400_000, s.queue()[46:])
        self.assertTrue(r['ok'])
        self.assertEqual(r['stop'], 2 * s.GAME_WORST)
        r = s.rest_stop(7_100_000, s.queue()[46:])
        self.assertFalse(r['ok'])
        self.assertFalse(s.rest_stop(1_000, [])['ok'])


class Folders(unittest.TestCase):
    def test_runner_and_evidence_folders(self):
        """A runner writes <out>/<phase>/move/games; fec.collect_outputs copies <shard>/<phase>/* into OUT_DIR/cp1 (main) or OUT_DIR/rest (rest)."""
        self.assertEqual(s.CP, {'main': 'main/move', 'rest': 'rest/move'})
        self.assertEqual(s.EV, {'main': 'cp1/move', 'rest': 'rest/move'})
        with tempfile.TemporaryDirectory() as d:
            res = pathlib.Path(d) / 'results'
            g = res / s.JOBS['main'] / 'main-s0' / 'main' / 'move' / 'games'
            g.mkdir(parents=True)
            (g / '48500_173192.json').write_text('{}')
            (res / s.JOBS['main'] / 'main-s0' / 'main' / 'budget_main_0.json').write_text('{"charged": {"k": 7}}')
            self.assertEqual(s.delivered('main', res), set())                       # no manifest yet
            (res / s.JOBS['main'] / 'main-s0' / 'SHA256SUMS').write_text('')
            self.assertEqual(s.delivered('main', res), {(48500, 173192)})
            self.assertEqual(s.charged('main', res), 7)
            ev = pathlib.Path(d) / 'ev'
            (ev / 'cp1' / 'move' / 'games').mkdir(parents=True)
            (ev / 'cp1' / 'move' / 'games' / '48500_173192.json').write_text('{}')
            self.assertEqual(s.where(ev, 48500, 173192), 'main')
            self.assertIsNone(s.where(ev, 48600, 173192))
            (ev / 'rest' / 'move' / 'games').mkdir(parents=True)
            (ev / 'rest' / 'move' / 'games' / '48500_173192.json').write_text('{}')
            self.assertEqual(s.where(ev, 48500, 173192), 'twice')


class Records(unittest.TestCase):
    def x(self, **k):
        x = {'ep': {'decisions': 10, 'model_sha256': 'h'}, 'swept': {'calls': 11, 'independent_mismatches': 0}, 'skip': {'skip': True, 'model_sha256': 'h'},
             'm186': {'input_dim': 630, 'add_in': True, 'model_sha256': 'h'}}
        x.update(k)
        return x

    def test_side_records(self):
        self.assertEqual(s.check_side_records(self.x()), [])
        self.assertEqual(len(s.check_side_records(self.x(swept={'calls': 10, 'independent_mismatches': 0}))), 1)
        self.assertEqual(len(s.check_side_records(self.x(skip={'skip': False, 'model_sha256': 'h'}))), 1)
        self.assertEqual(len(s.check_side_records(self.x(m186=None))), 1)
        self.assertEqual(len(s.check_side_records(self.x(m186={'input_dim': 612, 'add_in': True, 'model_sha256': 'h'}))), 1)

    def test_probe_equal(self):
        rng = np.random.default_rng(0)
        x, lg, sk = rng.random((200, 630), dtype=np.float32), rng.random((200, 18), dtype=np.float32), rng.random((200, 3), dtype=np.float32)
        with tempfile.TemporaryDirectory() as d:
            a, b, c = (pathlib.Path(d) / f'{n}.npz' for n in 'abc')
            np.savez(a, x=x, lg=lg, sk=sk)
            np.savez(b, x=x.copy(), lg=lg.copy(), sk=sk.copy())
            sk2 = sk.copy()
            sk2[199, 2] += 1e-7
            np.savez(c, x=x, lg=lg, sk=sk2)
            self.assertTrue(s.probe_equal(a, b)['pass'])
            r = s.probe_equal(a, c)
            self.assertFalse(r['pass'])
            self.assertFalse(r['sk'])
            self.assertTrue(r['x'] and r['lg'])


class Names(unittest.TestCase):
    def test_rebound(self):
        s.rebind(s.MOVE)
        self.assertEqual(s.g61.TASK_ID, 'M190')
        self.assertIs(s.g61.play_stage, s.play_stage)
        self.assertIs(s.g61.seed_allowed, s.seed_allowed)
        self.assertEqual(s.g61.ALL_CANDS, [s.cand(p, s.MOVE) for p in s.PARENTS])
        self.assertEqual(sorted(s.g61.STAGES), [f's{k}l' for k in range(1, 7)])
        self.assertEqual(s.who_of('m190_move_of_48700'), s.MOVE)
        with self.assertRaises(ValueError):
            s.who_of('m186_move_move_of_48700')

    def test_as_m178_restores(self):
        with s.as_m178():
            self.assertEqual(s.m176.TASK_ID, 'M178')
        self.assertEqual(s.g61.TASK_ID, 'M190')
        self.assertIs(s.m176.play_stage, s.play_stage)


if __name__ == '__main__':
    unittest.main()
