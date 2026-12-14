"""Tests for tti_shield_bomb.py (M98 Bomb wrapper) and m98_shield_bomb.py (M98 driver) -- pure, no native Taisei."""
import ast
import pathlib
import sys
import types
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tti_shield_bomb as tsb  # noqa: E402
import m98_shield_bomb as m98  # noqa: E402


def obs(stock=2, active=0):
    return {'player': [0, 0, 0, 0, 0, 3, float(stock), 0.0], 'skill_state': [1.0] + [0.0] * 6 + [float(active)] + [0.0] * 3}


class FakeInner:
    """M93 ExtGuard-like: returns a scripted action, appends rows [move, a, over, t_chosen, t_new, fallback]."""
    def __init__(self, script):
        self.script, self.rows = list(script), []

    def __call__(self, o, move):
        a, t_new, fb = self.script.pop(0)
        self.rows.append([move, a, int(a != move), 5, t_new, fb])
        return a


class FakeEnv:
    def __init__(self, cfg=None):
        self.stock, self.used, self.alive, self.t, self.cfg = 2, 0, True, 0, cfg
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def reset(self, seed=0):
        return self._obs(), {}

    def _obs(self):
        return {'player': [0] * 6 + [float(self.stock), 1.0 if self.t else 0.0],
                'skill_state': [float(self.alive)] + [0.0] * 6 + [0.0] * 4, 'deaths': 0, 'bombs_used': self.used}

    def step(self, action):
        move, skill = action
        self.calls.append((move, skill))
        before = self.stock
        if skill == 1 and self.stock > 0:
            self.stock -= 1
            self.used += 1
        self.t += 1
        info = {'requested_skill': skill, 'bombs_before': before, 'bombs_after': self.stock,
                'bombs_used_delta': int(self.stock < before), 'bomb_active_before': 0,
                'bomb_active_after': int(skill == 1), 'player_alive_before': True,
                'player_alive_after': self.t != 3, 'digest': 1000 + self.t, 'frames': self.t, 'won': False}
        return self._obs(), 0.0, False, self.t >= 5, info


class TestBombRule(unittest.TestCase):
    def test_truth_table(self):
        self.assertTrue(tsb.bomb_rule(1, 10, 1, 0))
        self.assertTrue(tsb.bomb_rule(True, 1, 3, False))
        self.assertFalse(tsb.bomb_rule(1, 11, 1, 0))       # hit not imminent
        self.assertFalse(tsb.bomb_rule(0, 5, 1, 0))        # not a fallback (escape exists / safe)
        self.assertFalse(tsb.bomb_rule(1, None, 1, 0))     # no predicted hit
        self.assertFalse(tsb.bomb_rule(1, 5, 0, 0))        # no stock
        self.assertFalse(tsb.bomb_rule(1, 5, 1, 1))        # Bomb already active

    def test_constants_fixed(self):
        self.assertEqual((tsb.H, tsb.FALLBACK, tsb.T_BOMB), (30, True, 10))

    def test_module_imports_only_stdlib(self):
        tree = ast.parse((HERE / 'tti_shield_bomb.py').read_text())
        mods = {n.names[0].name.split('.')[0] for n in ast.walk(tree) if isinstance(n, ast.Import)}
        mods |= {n.module.split('.')[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        self.assertLessEqual(mods, {'__future__', 'json', 'pathlib'})


class TestGuardEnv(unittest.TestCase):
    def test_guard_sets_pending_only_on_rule(self):
        st = tsb.BombState(enabled=True)
        g = tsb.BombGuard(FakeInner([(3, 4, 1), (5, 4, 0)]), st)
        self.assertEqual(g(obs(), 2), 3)
        self.assertTrue(st.pending)
        self.assertEqual(st.requests, [[0, 2, 4]])
        st.pending, st.steps = False, 1
        self.assertEqual(g(obs(), 5), 5)
        self.assertFalse(st.pending)
        self.assertEqual(len(g.rows), 2)

    def test_disabled_guard_never_bombs(self):
        st = tsb.BombState(enabled=False)
        g = tsb.BombGuard(FakeInner([(3, 1, 1)]), st)
        g(obs(), 3)
        self.assertFalse(st.pending)
        self.assertEqual(st.requests, [])

    def test_guard_fails_closed_out_of_sync(self):
        st = tsb.BombState()
        st.decisions = 1
        with self.assertRaises(RuntimeError):
            tsb.BombGuard(FakeInner([(0, None, 0)]), st)(obs(), 0)

    def test_env_injects_and_records(self):
        import json
        import tempfile
        st = tsb.BombState()
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / 'b.json'
            cls = tsb.make_bomb_env(FakeEnv, st, p)
            with cls() as env:
                env.reset()
                st.pending = True
                env.step((4, 0))
                env.step((4, 0))
                env.step((4, 0))
                self.assertEqual(env.calls, [(4, 1), (4, 0), (4, 0)])
                with self.assertRaises(RuntimeError):
                    env.step((4, 1))                       # the harness must never request a skill itself
            rec = json.loads(p.read_text())
        self.assertEqual(rec['bomb_steps'], [0])
        self.assertEqual(rec['confirmed'], 1)
        self.assertEqual(rec['bombs'][0]['bombs_before'], 2)
        self.assertEqual(rec['bombs'][0]['bombs_after'], 1)
        self.assertEqual(rec['life_losses'], [{'step': 2, 'stock_before': 1, 'bomb_active_before': 0}])
        self.assertEqual(rec['bomb_active_alive_frames'], 1)

    def test_forced_step(self):
        import json
        import tempfile
        st = tsb.BombState(enabled=False)
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / 'b.json'
            with tsb.make_bomb_env(FakeEnv, st, p, force_step=1)() as env:
                env.reset()
                env.step((0, 0))
                env.step((0, 0))
                self.assertEqual(env.calls, [(0, 0), (0, 1)])
            self.assertTrue(json.loads(p.read_text())['bombs'][0]['forced'])

    def test_replay(self):
        r = tsb.replay(FakeEnv, None, 7, [1, 2, 3, 4, 5, 6], [1])
        self.assertEqual(r['steps'], 5)
        self.assertEqual(r['bombs_used'], 1)
        self.assertEqual(r['final_digest'], '1005')


class TestM98Rules(unittest.TestCase):
    def test_life_loss_and_window(self):
        trace = [[0, 0, 0, 1, 1, 0]] * 40 + [[0, 0, 0, 1, 0, 0]] + [[0, 0, 0, 0, 0, 1]] * 5
        self.assertEqual(m98.life_loss_indices(trace), [40])
        rows = [[0, 0, 0, None, None, 0] for _ in trace]
        self.assertFalse(m98.fallback_before(rows, 40))
        rows[11] = [0, 1, 1, 5, 3, 1]                       # 40 - 29 = 11 is the first decision in the window
        self.assertTrue(m98.fallback_before(rows, 40))
        rows[11], rows[10] = [0, 0, 0, None, None, 0], [0, 1, 1, 5, 3, 1]
        self.assertFalse(m98.fallback_before(rows, 40))
        rows[40] = [0, 1, 1, 5, 12, 1]
        self.assertTrue(m98.fallback_before(rows, 40))
        self.assertFalse(m98.fallback_before(rows, 40, t_max=10))

    def test_step0_gate(self):
        tr = [[0, 0, 0, 1, 1, 0]] * 5 + [[0, 0, 0, 1, 0, 0]]
        fb = [[0, 0, 0, None, None, 0]] * 5 + [[0, 1, 1, 3, 3, 1]]
        nofb = [[0, 0, 0, None, None, 0]] * 6
        r = m98.step0_stats([(tr, fb, 1), (tr, nofb, 1), (tr, nofb, 1), (tr, nofb, 1)])
        self.assertEqual(r['share'], Fraction(1, 4))
        self.assertTrue(r['pass'])
        r = m98.step0_stats([(tr, fb, 1)] + [(tr, nofb, 1)] * 4)
        self.assertFalse(r['pass'])
        r = m98.step0_stats([(tr, fb, 2)])                 # report deaths must match the transitions
        self.assertFalse(r['pass'])

    def test_verdict(self):
        f = Fraction
        v = m98.verdict(96, 30, 20, f(15000), f(13600), 30, True, 0)
        self.assertEqual(v['verdict'], 'SUPPORTED')
        self.assertEqual(m98.verdict(96, 30, 20, f(15000), f(13700), 30, True, 0)['verdict'], 'INDETERMINATE')
        self.assertEqual(m98.verdict(96, 30, 20, f(15000), f(13600), 30, False, 0)['verdict'], 'INDETERMINATE')
        self.assertEqual(m98.verdict(96, 30, 20, f(15000), f(13600), 31, True, 0)['verdict'], 'INDETERMINATE')
        self.assertEqual(m98.verdict(96, 22, 20, f(16000), f(13600), 22, True, 0)['verdict'], 'FALSIFIED')
        self.assertEqual(m98.verdict(96, 25, 20, f(14000), f(13600), 25, True, 0)['verdict'], 'FALSIFIED')
        self.assertEqual(m98.verdict(96, 23, 20, f(14100), f(13600), 23, True, 0)['verdict'], 'INDETERMINATE')
        with self.assertRaises(RuntimeError):
            m98.verdict(96, 30, 20, f(15000), f(13600), 30, True, 1)

    def test_genuine_readings(self):
        ep = {'report': {'cleared': True, 'frames': 13000}, 'difficulty_values': [3], 'bombs': 2}
        o = {'final': {'episode_status': 2, 'stage_clear': 1, 'game_over': 0, 'practice_mode': 0,
                       'continues_used': 0, 'bombs_used': 2}, 'config_stock': True}
        self.assertEqual(m98.genuine(ep, o, 'bomb', 3), (True, []))
        self.assertEqual(m98.genuine(ep, o, 's30f', 3)[0], False)
        o2 = dict(o, final=dict(o['final'], stage_clear=0))
        self.assertEqual(m98.genuine(ep, o2, 'bomb', 3), (False, ['stage_clear_flag']))
        self.assertFalse(m98.genuine(dict(ep, report={'cleared': True, 'frames': 20000}), o, 'bomb', 3)[0])
        self.assertFalse(m98.genuine(dict(ep, difficulty_values=[2, 3]), o, 'bomb', 3)[0])

    def test_lowest_and_wasted(self):
        self.assertEqual(m98.lowest_clear([('m75_arm_of_48700', 135001, True), ('m75_arm_of_48500', 135001, True),
                                           ('m75_arm_of_48500', 135000, False)]), [135001, 48500])
        self.assertIsNone(m98.lowest_clear([('m75_arm_of_48500', 135000, False)]))
        self.assertEqual(m98.wasted_bombs([100, 500], [130, 900]), 1)
        self.assertEqual(m98.wasted_bombs([100], [161]), 0)

    def test_seed_gate(self):
        a = types.SimpleNamespace(seed=43005, arm='bomb', cand='m75_arm_of_48500', dev=False, identity=False,
                                  stage=1, difficulty=3, check=True)
        self.assertFalse(m98.seed_allowed(a))
        a.seed = m98.CHECK_SEED
        self.assertTrue(m98.seed_allowed(a))
        a.difficulty = 2
        self.assertFalse(m98.seed_allowed(a))
        a.difficulty, a.dev = 3, True
        self.assertFalse(m98.seed_allowed(a))
        a.dev, a.arm, a.identity, a.seed = False, 's30f', True, 134000
        self.assertTrue(m98.seed_allowed(a))
        a.arm = 'bomb'
        self.assertFalse(m98.seed_allowed(a))

    def test_specs_paired(self):
        s = m98.run_specs(48600)
        self.assertEqual(len(s), 64)
        self.assertEqual([x[5] for x in s[:2]], ['bomb', 's30f'])
        self.assertEqual({x[4] for x in s}, set(range(135000, 135032)))
        self.assertTrue(all(x[2:4] == (1, 3) for x in s))

    def test_budget_lines(self):
        self.assertLessEqual(m98.CHECKS_LIMIT + 3 * m98.JOB_HARD_STOP + m98.REPLAY_LIMIT, m98.TOTAL_HARD_STOP)
        self.assertTrue(all(43000 > s or s > 43099 for s in m98.SEEDS + [m98.CHECK_SEED]))


if __name__ == '__main__':
    unittest.main()
