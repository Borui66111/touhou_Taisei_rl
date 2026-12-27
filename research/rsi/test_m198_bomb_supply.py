#!/usr/bin/env python3
"""Pure tests for M198's Bomb-supply observer and rules (no simulator, no model, no network).

Everything the verdict rests on is tested here: the unit constants taken from the pinned whole_game.ITEMS, the panel and shard map, the full-Bomb-equivalent
arithmetic under both conventions, the reconciliation identity, the verdict rule (including that a dirty read-only gate forces INDETERMINATE whatever the counts
say), the meter itself driven against stand-in FFI snapshots, and the read-only property of the observer subclass."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import types
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:                                                                          # the numpy-less validation job: this file reaches m192 -> ... -> numpy
    import numpy  # noqa: F401
except ImportError:
    raise unittest.SkipTest('numpy missing')
import m198_bomb_supply as m  # noqa: E402
import pickup_meter as pm  # noqa: E402
import whole_game as wg  # noqa: E402


# ------------------------------------------------------------------ stand-in FFI snapshots
class _Vec:
    def __init__(self, x, y):
        self.x, self.y = float(x), float(y)


class _Item:
    def __init__(self, sid, t, x, y, att=0, cf=0, pv=1.0):
        self.spawn_id, self.item_type, self.position = sid, t, _Vec(x, y)
        self.attracted, self.collect_frame, self.pickup_value = att, cf, pv


class _Player:
    def __init__(self, x, y, alive=1, power=100):
        self.position, self.alive, self.stored_power = _Vec(x, y), alive, power
        self.point_item_value = 10000


class _State:
    def __init__(self, px, py, alive=1, deaths=0, score=0, power=100, stage=1):
        self.player, self.deaths, self.score, self.stage_id = _Player(px, py, alive, power), deaths, score, stage


def snap(items, px=200.0, py=400.0, alive=1, deaths=0, score=0, power=100):
    return (_State(px, py, alive, deaths, score, power), {'items': list(items)})


class Units(unittest.TestCase):
    def test_units_come_from_the_pinned_whole_game_constants(self):
        self.assertEqual(wg.BOMB, 500)
        self.assertEqual(m.BOMB_UNITS, 500)
        self.assertEqual(m.UNITS, {6: 1, 7: 100, 9: 500})

    def test_account_names_are_whole_games_own_names(self):
        self.assertEqual({t: k for k, (t, _v) in wg.ITEMS.items() if k.startswith('bomb')},
                         {t: n for t, n in m.ACCOUNT_KEY.items()})

    def test_gate_and_report_types(self):
        self.assertEqual(m.GATE_TYPES, (7, 9))
        self.assertEqual(m.REPORT_TYPES, (6,))
        self.assertEqual(m.TYPES, (6, 7, 9))
        self.assertFalse(set(m.GATE_TYPES) & set(m.REPORT_TYPES))

    def test_units_of_and_equivalents(self):
        self.assertEqual(m.units_of({'7': 5, '9': 1}), 1000)
        self.assertEqual(m.equivalents({'7': 5, '9': 1}), Fraction(2))
        self.assertEqual(m.equivalents({'7': 1}), Fraction(1, 5))
        self.assertEqual(m.equivalents({'9': 3}), Fraction(3))

    def test_equivalents_ignore_the_report_only_type(self):
        self.assertEqual(m.equivalents({'6': 100000, '7': 5}), Fraction(1))

    def test_the_briefs_convention_is_reported_beside_the_pinned_one(self):
        self.assertEqual(m.BRIEF_UNITS_PER_BOMB, 400)
        self.assertEqual(m.equivalents({'9': 1}, 400), Fraction(5, 4))
        self.assertEqual(m.equivalents({'7': 4}, 400), Fraction(1))


class PanelAndStops(unittest.TestCase):
    def test_panel_is_the_lowest_four_starts_of_each_lineage(self):
        p = m.panel()
        self.assertEqual(len(p), 12)
        self.assertEqual(sorted({x for _l, x in p}), [173192, 173198, 173204, 173210])
        for lin in m.PARENTS:
            self.assertEqual(sum(1 for q, _x in p if q == lin), 4)

    def test_panel_starts_are_m192s_own_first_four(self):
        self.assertEqual(m.FIRSTS, m.m192.FIRST[m.DIFF][:4])

    def test_shard_map_is_one_game_each_and_covers_the_panel(self):
        self.assertEqual([m.shard_games(i)[0] for i in range(m.N_GAMES)], m.panel())
        for i in range(m.N_GAMES):
            self.assertEqual(len(m.shard_games(i)), 1)

    def test_shard_out_of_range(self):
        for i in (-1, m.N_GAMES, 99):
            with self.assertRaises(ValueError):
                m.shard_games(i)

    def test_fits_uses_own_worst_case_stops(self):
        r = m.fits(400_000)
        self.assertEqual(r['stop_each'], m.GAME_WORST)
        self.assertEqual(r['total_if_all_stop'], 400_000 + 12 * m.GAME_WORST)
        self.assertTrue(r['ok'])
        self.assertFalse(m.fits(m.TOTAL_HARD_STOP)['ok'])

    def test_budget_envelope(self):
        self.assertEqual((m.BUDGET, m.TOTAL_HARD_STOP, m.CHECKS_LIMIT, m.CP1_LIMIT), (2_000_000, 2_400_000, 400_000, 1_810_000))
        self.assertLessEqual(m.CHECKS_LIMIT + m.CP1_LIMIT, m.TOTAL_HARD_STOP)   # the soft 2.0M is the expected spend (~1.37M), not the sum of the two limits

    def test_the_pipeline_block_is_not_inside_the_used_ranges(self):
        for lo, hi in m.SCAN_BLOCKS:
            for a, b in m.USED:
                self.assertFalse(a <= lo <= b or a <= hi <= b, f'{lo}-{hi} overlaps {a}-{b}')


class Reconciliation(unittest.TestCase):
    def stage(self, **kw):
        base = {k: {str(t): 0 for t in m.TYPES} for k in ('initial', 'spawned', 'collected', 'lost', 'stranded')}
        for k, v in kw.items():
            base[k] = {**base[k], **{str(a): b for a, b in v.items()}}
        return base

    def test_identity_holds(self):
        s = self.stage(initial={7: 1}, spawned={7: 3}, collected={7: 2}, lost={7: 1}, stranded={7: 1})
        self.assertTrue(m.reconcile(s)['pass'])

    def test_identity_broken(self):
        s = self.stage(spawned={9: 2}, collected={9: 1})
        r = m.reconcile(s)
        self.assertFalse(r['pass'])
        self.assertFalse(r['per_type']['9'])
        self.assertTrue(r['per_type']['7'])

    def test_quartiles(self):
        self.assertEqual([m.quartile(f, 100) for f in (0, 24, 25, 49, 50, 74, 75, 99)], [1, 1, 2, 2, 3, 3, 4, 4])
        self.assertEqual(m.quartile(100, 100), 4)
        self.assertEqual(m.quartile(5, 0), 1)


class Verdict(unittest.TestCase):
    def games(self, means):
        return [{'missed_equivalents': Fraction(x) if not isinstance(x, Fraction) else x} for x in means]

    clean = {'read_only_digest_equal': True, 'decisions_equal': True, 'balance_clean': True, 'reconciliation': True}

    def test_supported_at_the_threshold(self):
        r = m.final_rule(self.games([Fraction(1)] * 12), dict(self.clean))
        self.assertEqual(r['verdict'], 'SUPPORTED')
        self.assertEqual(r['mean_missed_equivalents'], Fraction(1))

    def test_falsified_below_half(self):
        r = m.final_rule(self.games([Fraction(2, 5)] * 12), dict(self.clean))
        self.assertEqual(r['verdict'], 'FALSIFIED')

    def test_indeterminate_between(self):
        for v in (Fraction(1, 2), Fraction(3, 4), Fraction(99, 100)):
            self.assertEqual(m.final_rule(self.games([v] * 12), dict(self.clean))['verdict'], 'INDETERMINATE')

    def test_a_dirty_read_only_gate_forces_indeterminate_whatever_the_counts(self):
        for bad in self.clean:
            g = dict(self.clean)
            g[bad] = False
            r = m.final_rule(self.games([Fraction(9)] * 12), g)
            self.assertEqual(r['verdict'], 'INDETERMINATE')
            self.assertFalse(r['gate_clean'])

    def test_an_incomplete_panel_is_never_supported(self):
        r = m.final_rule(self.games([Fraction(3)] * 11), dict(self.clean))
        self.assertEqual(r['verdict'], 'INDETERMINATE')
        self.assertFalse(r['conditions']['games_complete'])

    def test_thresholds_and_the_check_lists_are_published(self):
        r = m.final_rule(self.games([Fraction(1)] * 12), dict(self.clean))
        self.assertEqual(r['thresholds'], {'supported_mean_at_least': Fraction(1), 'falsified_mean_below': Fraction(1, 2), 'units_per_bomb': 500})
        self.assertEqual(r['gating_checks'], list(m.GATING))
        self.assertEqual(r['reporting_checks'], list(m.REPORTING))
        self.assertIn('mean_missed_equivalents', r['gating_checks'])
        for k in ('stranded', 'type_6_bomb_voltage', 'equivalents_brief'):
            self.assertIn(k, r['reporting_checks'])

    def test_the_mean_is_exact(self):
        r = m.final_rule(self.games([Fraction(1, 3)] * 3 + [Fraction(2)] * 9), dict(self.clean))
        self.assertEqual(r['mean_missed_equivalents'], Fraction(1 + 18, 12) * 1)


class Meter(unittest.TestCase):
    def test_spawn_collect_and_loss_are_counted_by_type(self):
        mt = m.BombSupplyMeter()
        mt.start(3, 173194, snap([]))
        a = snap([_Item(1, 7, 200.0, 300.0)], px=200.0, py=400.0)
        mt.step(snap([]), a)                                                  # spawn of a fragment
        b = snap([], px=200.0, py=302.0)                                      # vanished next to the player -> collected
        mt.step(a, b)
        c = snap([_Item(2, 9, 10.0, 10.0)], px=200.0, py=400.0)
        mt.step(b, c)                                                         # spawn of a bomb item
        d = snap([], px=400.0, py=500.0)                                      # vanished far away, not attracted -> lost
        mt.step(c, d)
        mt.finish()
        s = mt.stages[0]
        self.assertEqual(s['spawned'], {'6': 0, '7': 1, '9': 1})
        self.assertEqual(s['collected']['7'], 1)
        self.assertEqual(s['lost']['9'], 1)
        self.assertTrue(s['reconciliation']['pass'])
        self.assertEqual(s['decisions'], 4)

    def test_attracted_items_count_as_collected_however_far(self):
        mt = m.BombSupplyMeter()
        mt.start(1, 1, snap([]))
        a = snap([_Item(5, 7, 10.0, 10.0, att=1)], px=400.0, py=500.0)
        mt.step(snap([]), a)
        mt.step(a, snap([], px=400.0, py=500.0))
        mt.finish()
        self.assertEqual(mt.stages[0]['collected']['7'], 1)
        self.assertEqual(mt.stages[0]['lost']['7'], 0)

    def test_items_on_screen_at_the_stage_end_are_stranded_not_lost(self):
        mt = m.BombSupplyMeter()
        mt.start(6, 7, snap([]))
        a = snap([_Item(9, 7, 100.0, 100.0), _Item(10, 6, 50.0, 50.0)])
        mt.step(snap([]), a)
        mt.finish()
        s = mt.stages[0]
        self.assertEqual(s['stranded'], {'6': 1, '7': 1, '9': 0})
        self.assertEqual(s['lost'], {'6': 0, '7': 0, '9': 0})
        self.assertTrue(s['reconciliation']['pass'])

    def test_items_already_on_screen_at_reset_are_initial_not_spawned(self):
        mt = m.BombSupplyMeter()
        start = snap([_Item(1, 9, 20.0, 20.0)])
        mt.start(2, 3, start)
        mt.step(start, snap([_Item(1, 9, 20.0, 25.0)]))
        mt.finish()
        s = mt.stages[0]
        self.assertEqual(s['initial']['9'], 1)
        self.assertEqual(s['spawned']['9'], 0)
        self.assertTrue(s['reconciliation']['pass'])

    def test_other_item_types_are_ignored(self):
        mt = m.BombSupplyMeter()
        mt.start(1, 1, snap([]))
        a = snap([_Item(1, 2, 10.0, 10.0), _Item(2, 10, 20.0, 20.0), _Item(3, 4, 30.0, 30.0)])
        mt.step(snap([]), a)
        mt.step(a, snap([], px=1000.0, py=1000.0))
        mt.finish()
        s = mt.stages[0]
        self.assertEqual(sum(s['spawned'].values()), 0)
        self.assertEqual(sum(s['lost'].values()), 0)
        self.assertEqual(s['events'], [])

    def test_the_meter_fails_closed_if_it_steps_before_reset(self):
        with self.assertRaises(RuntimeError):
            m.BombSupplyMeter().step(snap([]), snap([]))

    def test_only_the_gate_types_get_per_event_detail_and_it_truncates(self):
        mt = m.BombSupplyMeter()
        mt.start(1, 1, snap([]))
        prev, n = snap([]), m.BombSupplyMeter.MAX_DETAIL + 20
        for i in range(n):
            cur = snap([_Item(1000 + i, 7, 5.0, 5.0)])
            mt.step(prev, cur)                                                # one spawn, and (from the second step on) one collection of the previous item
            prev = cur
        mt.finish()
        s = mt.stages[0]
        self.assertEqual(len(s['events']), m.BombSupplyMeter.MAX_DETAIL)
        self.assertEqual(len(s['events']) + s['detail_truncated'], n + (n - 1))
        self.assertTrue(all(int(r[1]) in m.GATE_TYPES for r in s['events']))

    def test_voltage_items_are_counted_but_never_listed(self):
        mt = m.BombSupplyMeter()
        mt.start(2, 2, snap([]))
        a = snap([_Item(1, 6, 10.0, 10.0)])
        mt.step(snap([]), a)
        mt.step(a, snap([], px=1000.0, py=1000.0))
        mt.finish()
        s = mt.stages[0]
        self.assertEqual(s['spawned']['6'], 1)
        self.assertEqual(s['lost']['6'], 1)
        self.assertEqual(s['events'], [])

    def test_each_stage_is_its_own_record(self):
        mt = m.BombSupplyMeter()
        for k in (1, 2):
            mt.start(k, 100 + k, snap([]))
            mt.step(snap([]), snap([_Item(k, 7, 1.0, 1.0)]))
            mt.finish()
        self.assertEqual([s['stage'] for s in mt.stages], [1, 2])
        self.assertEqual([s['seed'] for s in mt.stages], [101, 102])


class Observer(unittest.TestCase):
    """The observer subclass must be read-only: it calls super().step and returns its value unchanged."""

    def fake_env_module(self):
        mod = types.ModuleType('native_rl.env')
        calls = []

        class Base:
            def __init__(self):
                self.cfg, self.prev = types.SimpleNamespace(stage_id=4), snap([])

            def reset(self, seed=None):
                calls.append(('reset', seed))
                self.prev = snap([])
                return 'obs', {'seed': seed}

            def step(self, action):
                calls.append(('step', action))
                self.prev = snap([_Item(1, 7, 2.0, 2.0)])
                return ('obs', 1.0, False, False, {'digest': 7})

            def __exit__(self, *exc):
                calls.append(('exit', exc))
                return False
        mod.TaiseiEnv = Base
        return mod, calls

    def test_the_subclass_returns_the_base_tuple_unchanged_and_writes_the_record(self):
        mod, calls = self.fake_env_module()
        sys.modules['native_rl.env'] = mod
        try:
            with tempfile.TemporaryDirectory() as d:
                pre = pathlib.Path(d) / 'g'
                rec, meter = m.install_observer(str(pre))
                env = mod.TaiseiEnv()
                env.reset(seed=173192)
                out = env.step((3, 0))
                self.assertEqual(out, ('obs', 1.0, False, False, {'digest': 7}))
                env.__exit__(None, None, None)
                j = json.loads(pathlib.Path(f'{pre}.supply.json').read_text())
                self.assertEqual(j['units_per_bomb'], 500)
                self.assertEqual(len(j['stages']), 1)
                self.assertEqual(j['stages'][0]['stage'], 4)
                self.assertEqual(j['stages'][0]['seed'], 173192)
                self.assertEqual(j['stages'][0]['spawned']['7'], 1)
                self.assertEqual([c[0] for c in calls], ['reset', 'step', 'exit'])
                self.assertEqual(rec['types']['7']['gating'], True)
                self.assertEqual(rec['types']['6']['gating'], False)
        finally:
            sys.modules.pop('native_rl.env', None)

    def test_it_is_built_on_the_pinned_factory(self):
        self.assertTrue(callable(pm.make_meter_env))
        self.assertEqual(m.PIN['pickup_meter.py'], 'dfb37ae84a161aa71659dd1542ab6da8b10be9a9c8bbaf81b76cd8899d635b07')
        self.assertIn('m192_mix_stage_policy.py', m.PIN)
        self.assertIn('m161_one_credit.py', m.PIN)


class Measure(unittest.TestCase):
    def supply(self, stages):
        return {'task': 'M198', 'units_per_bomb': 500, 'stages': stages}

    def stage(self, k, seed, dec=10, **kw):
        s = {'stage': k, 'seed': seed, 'decisions': dec, 'events': [], 'detail_truncated': 0,
             **{key: {str(t): 0 for t in m.TYPES} for key in ('initial', 'spawned', 'collected', 'lost', 'stranded')}}
        for key, v in kw.items():
            s[key] = {**s[key], **{str(a): b for a, b in v.items()}}
        s['reconciliation'] = m.reconcile(s)
        s['by_quartile'] = {str(q): {'spawn': 0, 'collect': 0, 'lost': 0} for q in (1, 2, 3, 4)}
        return s

    def game(self, acc):
        return {'lineage': 48500, 'first_seed': 173192, 'decisions': 20,
                'stages': [{'stage': k, 'seed': 173191 + k, 'row': f's{k}l', 'account': {'items_gone_at_a_gain': a}} for k, a in acc.items()]}

    def test_totals_equivalents_and_the_account_comparison(self):
        sup = self.supply([self.stage(1, 173192, spawned={7: 3}, collected={7: 1}, lost={7: 2}),
                           self.stage(2, 173193, spawned={9: 1, 6: 10}, collected={6: 8}, lost={9: 1, 6: 2})])
        g = m.game_measure(sup, self.game({1: {'bomb_fragment': 1}, 2: {'bomb_voltage': 8}}))
        self.assertEqual(g['totals']['lost'], {'6': 2, '7': 2, '9': 1})
        self.assertEqual(g['missed_equivalents'], Fraction(700, 500))
        self.assertEqual(g['missed_equivalents_brief'], Fraction(700, 400))
        self.assertTrue(g['collected_equals_account_pass'])
        self.assertTrue(g['reconciliation_pass'])
        self.assertTrue(g['spawned_nonzero_gate_types'])
        self.assertEqual(g['type6'], {'spawned': 10, 'collected': 8, 'lost': 2, 'stranded': 0, 'lost_units': 2, 'lost_bombs': Fraction(2, 500)})

    def test_a_mismatch_with_the_committed_account_is_caught(self):
        sup = self.supply([self.stage(1, 173192, spawned={7: 3}, collected={7: 2}, lost={7: 1})])
        g = m.game_measure(sup, self.game({1: {'bomb_fragment': 1}}))
        self.assertFalse(g['collected_equals_account_pass'])
        self.assertFalse(g['stages'][0]['collected_equals_account']['7'])

    def test_the_account_comparison_only_looks_at_the_gate_types(self):
        sup = self.supply([self.stage(1, 173192, spawned={6: 5}, collected={6: 5})])
        g = m.game_measure(sup, self.game({1: {'bomb_voltage': 99}}))
        self.assertTrue(g['collected_equals_account_pass'])
        self.assertFalse(g['spawned_nonzero_gate_types'])

    def test_stranded_is_reported_apart_from_lost(self):
        sup = self.supply([self.stage(1, 173192, spawned={7: 4}, collected={7: 1}, lost={7: 1}, stranded={7: 2})])
        g = m.game_measure(sup, self.game({1: {'bomb_fragment': 1}}))
        self.assertEqual(g['missed_equivalents'], Fraction(100, 500))
        self.assertEqual(g['stranded_equivalents'], Fraction(200, 500))
        self.assertEqual(g['lost_plus_stranded_equivalents'], Fraction(300, 500))


class Gates(unittest.TestCase):
    def test_replay_gates(self):
        game = {'stages': [1, 2], 'decisions': 30}
        sup = {'stages': [{'decisions': 10}, {'decisions': 20}]}
        ok = {'pass': True, 'equal': [[True, True, True], [True, True, True]], 'decisions': 30, 'balance': {'failures': []}}
        r = m.replay_gates(ok, game, sup)
        self.assertTrue(r['digest_equal'] and r['decisions_equal'] and r['balance_clean'])
        bad = {**ok, 'equal': [[True, False, True], [True, True, True]]}
        self.assertFalse(m.replay_gates(bad, game, sup)['digest_equal'])
        self.assertFalse(m.replay_gates({**ok, 'decisions': 29}, game, sup)['decisions_equal'])
        self.assertFalse(m.replay_gates({**ok, 'balance': {'failures': ['x']}}, game, sup)['balance_clean'])

    def test_a_short_replay_is_not_digest_equal(self):
        game = {'stages': [1, 2, 3], 'decisions': 3}
        sup = {'stages': [{'decisions': 3}]}
        self.assertFalse(m.replay_gates({'pass': True, 'equal': [[True, True, True]], 'decisions': 3, 'balance': {}}, game, sup)['digest_equal'])

    def test_compute_is_incomplete_without_the_games(self):
        with tempfile.TemporaryDirectory() as d:
            r = m.compute(d)
            self.assertEqual(r['verdict'], 'INCOMPLETE')
            self.assertEqual(len(r['missing']), m.N_GAMES)
            self.assertEqual(r['gating_checks'], list(m.GATING))


class RunnerEntry(unittest.TestCase):
    """The regression that cost CP1 run 1: the runner child must get the WHOLE-GAME library, not the workflow's normal one."""

    def test_the_runner_hands_the_child_the_whole_game_library(self):
        calls, done = [], []

        class Bud:
            def reserve(self, *a_):
                return True

            def settle(self, *a_, **k):
                done.append(a_)

        class M93:
            Budget = staticmethod(lambda path, limit: Bud())

            @staticmethod
            def pool_run(jobs, n):
                for j in jobs:
                    j()
                return []

            @staticmethod
            def _run(cmd, log, timeout=None):
                calls.append(cmd)
                return 0, 1.0

            @staticmethod
            def m85_cpu():
                return 'cpu'
        with tempfile.TemporaryDirectory() as d:
            saved = (m.m112.apply, m.m112.prereg_id, m.g61.game_library, m.checks_passed, m.manifest_ok, m.replay_one)
            try:
                m.m112.apply = lambda *a_, **k: M93
                m.m112.prereg_id = lambda *a_: 'T-20261128-657'
                m.g61.game_library = lambda a: ('WHOLE_GAME_LIB', 'WHOLE_GAME_RES')
                m.checks_passed = lambda *a_, **k: True
                m.manifest_ok = lambda *a_, **k: {'pass': True}

                def fake_replay_one(bud, m93, key, p, first, out, library, resource_path, timeout):
                    calls.append(['replay_one', key, library, resource_path])
                m.replay_one = fake_replay_one
                args = types.SimpleNamespace(shard=0, hard_stop=m.GAME_WORST, out_dir=d, nproc=1,
                                            library='NORMAL_LIB', resource_path='NORMAL_RES', work_dir=d)
                self.assertEqual(m.cmd_runner(args), 0)
            finally:
                (m.m112.apply, m.m112.prereg_id, m.g61.game_library, m.checks_passed, m.manifest_ok, m.replay_one) = saved
        row = [c for c in calls if c and c[0] == 'replay_one']
        self.assertEqual(len(row), 1)
        self.assertEqual(row[0][2:], ['WHOLE_GAME_LIB', 'WHOLE_GAME_RES'])
        self.assertNotIn('NORMAL_LIB', row[0])

    def test_the_job_id_of_the_relaunch(self):
        self.assertEqual(m.JOB, 'm198-cp1b-20261224')
        self.assertTrue(m.CPDIR.startswith('cp1/'))


if __name__ == '__main__':
    unittest.main()
