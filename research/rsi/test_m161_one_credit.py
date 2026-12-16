"""Tests for M161 (whole_game.py, full_stack.py, m161_one_credit.py): stage chaining rules, the module snapshot, the child's end, the switches, the record check
with LIFE5 on top, seed gates, queue / stops, the one-credit rule and the map. No native library."""
import argparse
import ast
import copy
import hashlib
import os
import pathlib
import sys
import types
import unittest
from types import SimpleNamespace as NS

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m161_one_credit as m  # noqa: E402
import whole_game as wg  # noqa: E402

PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M161 preregistration (lane A)'}
C6 = m.cand(48600)


def ns(stage, diff, seed, cand=C6, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


def state(stage, status=1, frame=1, **kw):
    p = dict(lives=2, bombs=3, life_fragments=0, bomb_fragments=0, stored_power=100, point_item_value=10000, score=0, graze=0, voltage=0)
    p.update({k: v for k, v in kw.items() if k in p})
    return NS(player=NS(position=NS(x=240.0, y=500.0), **p), deaths=kw.get('deaths', 0), bombs_used=kw.get('bombs_used', 0), continues_used=0, stage_id=stage, difficulty=1,
              practice_mode=0, game_over=int(status == 3), episode_status=status, logical_frame=frame, gameplay_digest=frame)


class FakeNative:
    """reset / step / next_stage of a game whose stages are won by the second step."""
    def __init__(self):
        self.calls, self.stage, self.status, self.n = [], 0, 1, 0
        self.handle = None
        self.lib = NS(taisei_sim_next_stage=lambda h, seed: self.next(seed))

    def next(self, seed):
        self.calls.append(('next', seed))
        self.stage, self.status, self.n = self.stage + 1, 1, 0
        return 0

    def _check(self, rc):
        assert rc == 0

    def reset(self, *, seed, stage_id, **kw):
        self.calls.append(('reset', seed, stage_id))
        self.stage, self.status, self.n = stage_id, 1, 0
        return self.get_state()

    def step(self, buttons, frames=1):
        self.n += 1
        self.status = 2 if self.n == 2 else 1
        return self.get_state()

    def get_state(self):
        return state(self.stage, self.status, self.n + 1), {}


def game(mode='game'):
    g = wg.GameNative.__new__(wg.GameNative)
    g.real, g.mode, g.cfg, g.starts, g.ends, g.accounts = FakeNative(), mode, None, [], [], []
    return g


class Chaining(unittest.TestCase):
    def test_second_reset_enters_the_next_stage(self):
        g = game()
        g.reset(seed=10, stage_id=1, difficulty=1)
        g.step(0)
        g.step(0)
        g.close()
        g.reset(seed=11, stage_id=2, difficulty=1)
        self.assertEqual(g.real.calls, [('reset', 10, 1), ('next', 11)])
        self.assertEqual([s['stage_id'] for s in g.starts], [1, 2])

    def test_refusals(self):
        for steps, kw in ((1, dict(stage_id=2, difficulty=1)), (2, dict(stage_id=3, difficulty=1)), (2, dict(stage_id=1, difficulty=1)), (2, dict(stage_id=2, difficulty=2)),
                          (2, dict(stage_id=2, difficulty=1, practice=True))):
            g = game()
            g.reset(seed=10, stage_id=1, difficulty=1)
            for _ in range(steps):
                g.step(0)
            with self.assertRaises(RuntimeError):
                g.reset(seed=11, **kw)

    def test_fresh_mode_resets(self):
        g = game('fresh')
        g.reset(seed=10, stage_id=3, difficulty=4)
        g.reset(seed=12, stage_id=5, difficulty=2)
        self.assertEqual(g.real.calls, [('reset', 10, 3), ('reset', 12, 5)])


class Restart(unittest.TestCase):
    def test_modules_go_back(self):
        a = types.ModuleType('m161_fake_a')
        a.__file__ = str(HERE / 'm161_fake_a.py')
        a.f, a.box, a.seen = 1, [1, 2], {'x': 1}
        box = a.box
        sys.modules['m161_fake_a'] = a
        try:
            s = wg.RepoState()
            a.f, a.new = 2, 3
            a.box.append(9)
            a.seen.clear()
            b = types.ModuleType('m161_fake_b')
            b.__file__ = a.__file__
            sys.modules['m161_fake_b'] = b
            s.restore()
            self.assertEqual((a.f, a.box, a.seen, hasattr(a, 'new')), (1, [1, 2], {'x': 1}, False))
            self.assertIs(a.box, box)
            self.assertNotIn('m161_fake_b', sys.modules)
            self.assertIn('whole_game', sys.modules)
        finally:
            sys.modules.pop('m161_fake_a', None)
            sys.modules.pop('m161_fake_b', None)

    def test_child_end(self):
        real = os._exit
        wg.run_child(lambda argv: os._exit(0), [])
        for f in (lambda argv: os._exit(1), lambda argv: None, lambda argv: sys.exit('refused')):
            with self.assertRaises((RuntimeError, SystemExit)):
                wg.run_child(f, [])
        self.assertIs(os._exit, real)


class Stack(unittest.TestCase):
    def test_same_calls_as_std_stack_plus_contact(self):
        """The installers and their order: std_stack's, with the contact layer between the combined fork and LIFE5."""
        def calls(path):
            f = next(n for n in ast.walk(ast.parse((HERE / path).read_text())) if isinstance(n, ast.FunctionDef) and n.name == 'install')
            return [n.func.attr for n in sorted((n for n in ast.walk(f) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)), key=lambda n: n.lineno)]
        std, full = calls('std_stack.py'), calls('full_stack.py')
        self.assertEqual([c for c in full if c not in ('install_contact', 'install_moving')], std)
        self.assertEqual(full[full.index('install_comb') + 1:], ['install_contact', 'install_moving', 'install_life5'])

    def test_contact_record_under_life5(self):
        r = {'arm': 'body', 'decisions': 3, 'observations': 4, 'changed': [[1, 5, 2, 0, 0]], 'row_differs': 1, 'earlier_frames': 1, 'decisions_with_body': 0, 'killers': []}
        rows = [[0, 0, 0, None, None, 0], [2, 7, 1, None, None, 0], [0, 0, 0, None, None, 0]]           # LIFE5 turned the shield's 2 into 7
        self.assertEqual(m.full.check_contact(r, rows, [], [[1, 2, 7]]), [])
        self.assertTrue(m.full.check_contact(r, rows, [], []))

    def test_switches(self):
        self.assertEqual(set(m.switches(1)), {'db', 'hold1', 'life5', 'contact'})
        self.assertTrue(all(m.switches(k)['hold1'] for k in (1, 2, 3, 4, 6)))
        self.assertIn(m.CONTACT, m.full.CONTACTS)
        with self.assertRaises(ValueError):
            m.full.install(1, 'x', contact='nope')


class Binding(unittest.TestCase):
    def test_bind(self):
        m.bind()
        self.assertEqual((m.m112.TASK_ID, m.m112.OUT_DIR), ('M161', m.OUT_DIR))
        self.assertIs(m.m112.seed_allowed, m.seed_allowed)
        self.assertEqual([m.STAGES[f's{k}e'][2] for k in range(1, 7)], [20_000] * 4 + [30_000, 40_000])
        self.assertEqual(m.STAGES['s6n'][3], [f + 5 for f in m.FIRST['n']])
        for p in m.PARENTS:
            self.assertEqual(m.e9.committed_model_sha(m.cand(p)), m.m150.m145.SHORT_SHA[p])

    def test_seeds(self):
        used = sorted(x for d in m.DIFFS for f in m.FIRST[d] for _, _, x, _ in m.game_stages(d, f))
        self.assertEqual(used, [*range(178700, 178796), *range(178800, 178896)])

    def test_patch_pin(self):
        sh = (m.SIM / 'build_whole_game_sim.sh').read_text()
        self.assertIn('PATCH_SHA256=' + hashlib.sha256((m.SIM / '0003-sim-next-stage.patch').read_bytes()).hexdigest(), sh)
        patch = (m.SIM / '0003-sim-next-stage.patch').read_text()
        self.assertFalse([x for x in patch.splitlines() if x.startswith('-') and not x.startswith('---')])          # adds one call, changes none


class Gates(unittest.TestCase):
    def test_seed_allowed(self):
        f = m.seed_allowed
        self.assertTrue(f(ns(1, 1, 175970, check=True), []) and f(ns(6, 1, 175975, check=True), []) and f(ns(2, 2, 175977, check=True), []))
        self.assertFalse(f(ns(2, 1, 175970, check=True), []) or f(ns(1, 1, 175970, cand=m.cand(48500), check=True), []) or f(ns(1, 1, 178700), []))
        self.assertTrue(f(ns(1, 1, 178700), [PRE]) and f(ns(6, 2, 178805), [PRE]))
        self.assertFalse(f(ns(1, 1, 178701), [PRE]) or f(ns(1, 2, 178700), [PRE]) or f(ns(1, 1, 43000), [PRE]) or f(ns(1, 3, 178700), [PRE]))
        self.assertTrue(f(ns(3, 4, 180201, identity=True), []))
        self.assertFalse(f(ns(3, 4, 180202, identity=True), []))


def rec(stages_cleared, diff='e', first=178700, lineage=48600):
    out, score = [], 0
    for k in range(1, 7):
        won = k <= stages_cleared
        base = dict(practice_mode=0, continues_used=0, difficulty=m.DIFFS[diff], stage_id=k, lives=2, bombs=3, stored_power=200, point_item_value=10000, graze=k, deaths=k - 1,
                    bombs_used=k, life_fragments=0, bomb_fragments=0, voltage=0)
        out.append({'row': f's{k}{diff}', 'stage': k, 'seed': first + k - 1, 'cap': m.CAPS[k], 'decisions': 100, 'cleared': won,
                    'account': {'steps': 100, 'unexplained': [], 'deaths': 1, 'items_at_end': {}},
                    'start': {**base, 'score': score, 'logical_frame': 1, 'episode_status': 1, 'game_over': 0},
                    'end': {**base, 'score': score + 5, 'deaths': k, 'bombs_used': k + 1, 'graze': k + 1, 'logical_frame': 101, 'episode_status': 2 if won else 3,
                            'game_over': int(not won)}})
        score += 9
        if not won:
            break
    return {'diff': diff, 'first_seed': first, 'lineage': lineage, 'stages': out, 'stages_cleared': stages_cleared, 'one_credit_clear': stages_cleared == 6,
            'eps': [{'stage_record': r, 'genuine': (True, []), 'obs': {'invulnerable_unexplained_alive_frames': 0}, 'contact': {'killers': [[5, 'laser']]},
                     'bomb': {'bombs': [], 'life_losses': [{'step': 5, 'stock_before': 1, 'bomb_active_before': 0}]}} for r in out]}


class Rules(unittest.TestCase):
    def test_chain(self):
        self.assertEqual(m.chain_ok(rec(6)), [])
        self.assertEqual(m.chain_ok(rec(2)), [])
        for k, path, v in ((1, ('start', 'deaths'), 0), (2, ('start', 'continues_used'), 1), (0, ('end', 'episode_status'), 3), (3, ('start', 'lives'), 1), (2, ('start', 'logical_frame'), 9)):
            g = copy.deepcopy(rec(6))
            g['stages'][k][path[0]][path[1]] = v
            self.assertTrue(m.chain_ok(g), path)

    def test_genuine(self):
        self.assertEqual(m.genuine_game(rec(6)), (True, []))
        self.assertFalse(m.genuine_game(rec(5))[0])
        g = rec(6)
        g['eps'][3]['obs']['invulnerable_unexplained_alive_frames'] = 2
        self.assertFalse(m.genuine_game(g)[0])

    def test_no_gift_at_a_stage_change(self):
        """QA-19: the auditor's repro, one field at a time, and what the game may give."""
        self.assertEqual(m.balance(rec(6)['stages'])['failures'], [])
        for k, v in (('lives', 8), ('bombs', 8), ('life_fragments', 4), ('bomb_fragments', 1)):
            g = rec(6)
            g['stages'][3]['start'][k] = v
            self.assertFalse(m.genuine_game(g)[0], k)
        g = rec(6)
        g['stages'][3]['start'].update(lives=3, bomb_fragments=100)
        g['stages'][3]['start']['score'] = 5_000_000
        g['stages'][3]['end']['score'] = 5_000_001
        for q in g['stages'][4:]:
            for e in ('start', 'end'):
                q[e].update(score=q[e]['score'] + 5_000_000)
        self.assertEqual(len(m.balance(g['stages'])['failures']), 1)          # the life is covered by 5M, the Bomb fragment by nothing
        g['stages'][2]['account']['items_at_end'] = {'7': 1, '3': 4}
        self.assertEqual(m.balance(g['stages'])['failures'], [])
        self.assertEqual(m.balance(g['stages'])['stage_changes'][2]['score_lives'], 1)

    def test_listed_at_a_stage_change(self):
        g = rec(6)
        g['stages'][3]['start'].update(stored_power=600)
        self.assertEqual(m.balance(g['stages'])['stage_changes'][2]['power'], 400)
        self.assertEqual([x['score_beyond_bonus_and_items'] for x in m.balance(g['stages'])['stage_changes']], [0] * 5)
        g['stages'][3]['start']['score'] = 10**9
        self.assertGreater(m.balance(g['stages'])['stage_changes'][2]['score_beyond_bonus_and_items'], 9 * 10**8)

    def test_account_is_needed_and_must_balance(self):
        for k, v in (('steps', 99), ('deaths', 0), ('unexplained', [[5, 5, 0]])):
            g = rec(6)
            g['stages'][1]['account'][k] = v
            self.assertFalse(m.genuine_game(g)[0], k)
        g = rec(6)
        del g['stages'][1]['account']
        self.assertFalse(m.genuine_game(g)[0])

    def test_gain(self):
        a = dict(lives=2, life_fragments=0, bombs=1, bomb_fragments=499, score=4_999_999, deaths=0, bombs_used=0)
        f = lambda types=(), **kw: wg.gain(a, {**a, **kw}, list(types))[:2]  # noqa: E731
        self.assertEqual(f(lives=3, score=5_000_000), (0, 0))
        self.assertEqual(f(lives=3), (5, 0))
        self.assertEqual(f([10], lives=3), (0, 0))
        self.assertEqual(f([8], life_fragments=1), (0, 0))
        self.assertEqual(f([6], bombs=2, bomb_fragments=0), (0, 0))
        self.assertEqual(f(bombs=2, bomb_fragments=0), (0, 1))
        self.assertEqual(f(lives=1, deaths=1, bombs=3, bomb_fragments=0), (0, 0))
        self.assertEqual(f(lives=1, deaths=1, bombs=4, bomb_fragments=0), (0, 500))
        self.assertEqual(f(lives=2, deaths=1, bombs=3, bomb_fragments=0), (5, 0))                 # a death that costs nothing
        self.assertEqual(f(bombs=1, bombs_used=1), (0, 500))                                     # a Bomb that costs nothing
        self.assertLessEqual(f(bombs=0, bombs_used=1)[1], 0)
        self.assertEqual([wg.thresholds(0, x) for x in (4_999_999, 5_000_000, 10_000_000, 20_000_000, 35_000_000, 55_000_000)], [0, 1, 2, 3, 4, 5])

    def test_rule(self):
        f = lambda *a: m.rule(*a)['verdict']  # noqa: E731
        self.assertEqual([f(5, True, True), f(4, True, True), f(0, True, True), f(9, False, True), f(9, True, False)],
                         ['SUPPORTED', 'INDETERMINATE', 'NOT_SHOWN', 'INDETERMINATE', 'INDETERMINATE'])

    def test_map(self):
        g = m.game_map([rec(6), rec(2), rec(0)])
        self.assertEqual([g['stages'][str(k)]['entered'] for k in range(1, 7)], [3, 2, 2, 1, 1, 1])
        self.assertEqual([g['stages'][str(k)]['cleared'] for k in range(1, 7)], [2, 2, 1, 1, 1, 1])
        self.assertEqual((g['stages']['3']['ended_lost'], g['stages']['1']['real_losses_by_killer'], g['stages_cleared_histogram']['2']), (1, {'laser': 3}, 1))
        self.assertAlmostEqual(g['mean_stages_cleared'], 8 / 3, 3)

    def test_queue(self):
        parts = [m.shard_specs(i) for i in range(24)]
        s = [x for p in parts for x in p]
        self.assertEqual((len(s), set(s)), (96, {(d, p, x) for d in m.DIFFS for p in m.PARENTS for x in m.FIRST[d]}))
        self.assertTrue(all(len(p) == m.GAMES_PER_SHARD and {x[0] for x in p} == {'e' if i < 12 else 'n'} and len({x[1] for x in p}) == 3 for i, p in enumerate(parts)))
        self.assertRaises(ValueError, m.shard_specs, 24)
        r = m.shard_stops(1_000_000)
        self.assertTrue(r['ok'] and r['total_if_all_stop'] <= m.TOTAL_HARD_STOP and all(r['stops'][i] == m.shard_worst(i) for i in range(24)))


if __name__ == '__main__':
    unittest.main()
