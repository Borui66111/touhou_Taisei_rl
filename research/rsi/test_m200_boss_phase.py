#!/usr/bin/env python3
"""Pure tests for M200's boss-phase observer and rules (no simulator, no model, no network).

Everything the verdict rests on is tested here: the cell definition and the Boss-object role mapping, the run-length timeline and its coverage property, the
attack spans, M196's hit model (saved / free-tail / fatal), the top-3 share arithmetic and its tie-breaking, the verdict rule (including that a dirty read-only
gate forces INDETERMINATE whatever the counts say), the per-game attribution over stand-in committed records, the meter itself driven against stand-in FFI
snapshots, and the read-only property of the observer subclass."""
from __future__ import annotations

import collections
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
import m200_boss_phase as m  # noqa: E402
import pickup_meter as pm  # noqa: E402


# ------------------------------------------------------------------ stand-in FFI snapshots
class _Vec:
    def __init__(self, x, y):
        self.x, self.y = float(x), float(y)


class _Boss:
    def __init__(self, active=0, phase_index=-1, phase_type=0, spell_id=m.NO_SPELL_ID, spell_active=0):
        self.active, self.phase_index, self.phase_type = active, phase_index, phase_type
        self.spell_id, self.spell_active = spell_id, spell_active
        self.hp, self.max_hp, self.invulnerable = 1000.0, 2000.0, 0
        self.phase_start_frame, self.phase_end_frame, self.phase_timeout_frames = 0, 0, 0
        self.remaining_timeout_frames, self.spell_failed, self.spell_captured = 0, 0, 0
        self.position, self.velocity, self.recent_damage = _Vec(0, 0), _Vec(0, 0), 0.0


class _Player:
    def __init__(self, alive=1):
        self.position, self.alive, self.stored_power = _Vec(200.0, 400.0), alive, 100
        self.point_item_value = 10000


class _State:
    def __init__(self, frame, boss, alive=1, stage=6):
        self.logical_frame, self.boss, self.player = frame, boss, _Player(alive)
        self.stage_id, self.deaths, self.score = stage, 0, 0


def snap(frame, boss=None, alive=1, stage=6):
    return (_State(frame, boss or _Boss(), alive, stage), {'items': []})


class Cells(unittest.TestCase):
    def test_role_comes_from_the_boss_object_run_index(self):
        self.assertEqual(m.role_of(0), 'midboss')
        self.assertEqual(m.role_of(1), 'boss')
        self.assertEqual(m.role_of(2), 'boss2')

    def test_spell_phase_types_are_the_games_own_attack_types(self):
        self.assertEqual(m.SPELL_PHASE_TYPES, (3, 4, 5))                      # AT_Spellcard / AT_SurvivalSpell / AT_ExtraSpell, + 1 (src/boss.h:42-50)
        for t in (0, 1, 2):
            self.assertFalse(m.is_spell(t))
        for t in (3, 4, 5):
            self.assertTrue(m.is_spell(t))

    def test_cell_key_is_stable(self):
        self.assertEqual(m.cell_key(6, 'boss', 3), 's6:boss:a3')
        self.assertEqual(m.cell_key(5, 'none', -1), 's5:none:a-1')

    def test_cover_ok_requires_a_contiguous_partition_of_the_whole_stage(self):
        runs = [[0, 9, 0, -1, 0, -1, 0], [10, 20, 1, 0, 1, m.NO_SPELL_ID, 0]]
        self.assertTrue(m.cover_ok(runs, 20))
        self.assertFalse(m.cover_ok(runs, 21))                                # the last snapshot is missing
        self.assertFalse(m.cover_ok([[1, 20, 0, -1, 0, -1, 0]], 20))          # does not start at 0
        self.assertFalse(m.cover_ok([[0, 5, 0, -1, 0, -1, 0], [7, 20, 0, -1, 0, -1, 0]], 20))   # a gap
        self.assertFalse(m.cover_ok([], 20))

    def test_segments_and_attack_spans(self):
        runs = [[0, 4, 0, -1, 0, -1, 0],
                [5, 9, 1, 0, 1, m.NO_SPELL_ID, 0],                            # midboss attack 0, normal
                [10, 14, 1, 1, 3, 77, 0], [15, 19, 1, 1, 3, 77, 1],           # midboss attack 1, a spellcard: start delay then active
                [20, 29, 0, -1, 0, -1, 0],
                [30, 40, 1, 0, 1, m.NO_SPELL_ID, 0]]                          # the stage boss
        segs = m.runs_to_segments(runs)
        self.assertEqual([s['role'] for s in segs], ['midboss', 'boss'])
        self.assertEqual(segs[0]['start'], 5)
        self.assertEqual(segs[0]['end'], 19)
        self.assertEqual([a['attack_index'] for a in segs[0]['attacks']], [0, 1])
        a = segs[0]['attacks'][1]
        self.assertTrue(a['spell'])
        self.assertEqual(a['spell_id'], 77)
        self.assertEqual(a['frames'], 10)
        self.assertEqual(a['spell_active_frames'], 5)
        self.assertEqual(segs[1]['attacks'][0]['frames'], 11)

    def test_cell_of_step_names_every_step_once(self):
        runs = [[0, 4, 0, -1, 0, -1, 0], [5, 9, 1, 0, 1, m.NO_SPELL_ID, 0], [10, 14, 0, -1, 0, -1, 0],
                [15, 20, 1, 2, 3, 12, 1]]
        spans = m.cells_of_stage(runs, 6)
        self.assertEqual(m.cell_of_step(spans, 0)['role'], 'none')
        self.assertFalse(m.cell_of_step(spans, 0)['boss_side'])
        self.assertEqual(m.cell_of_step(spans, 7)['key'], 's6:midboss:a0')
        self.assertEqual(m.cell_of_step(spans, 12)['key'], 's6:none:a-1')
        c = m.cell_of_step(spans, 20)
        self.assertEqual(c['key'], 's6:boss:a2')
        self.assertTrue(c['spell'] and c['boss_side'])
        self.assertEqual(c['phase_type_name'], 'spellcard')
        with self.assertRaises(KeyError):
            m.cell_of_step(spans, 21)


class HitModel(unittest.TestCase):
    def test_hit_anatomy_marks_a_death_bomb_inside_the_window_as_saved(self):
        losses = [{'step': 100, 'stock_before': 1, 'bomb_active_before': 0},
                  {'step': 200, 'stock_before': 0, 'bomb_active_before': 0}]
        bombs = [{'step': 105, 'alive': [False, True], 'bombs_used_delta': 1},
                 {'step': 220, 'alive': [False, True], 'bombs_used_delta': 1}]     # outside the 12-frame window
        got = m.hit_anatomy(losses, bombs)
        self.assertEqual([x['saved'] for x in got], [True, False])
        self.assertEqual(got[0]['bomb_step'], 105)

    def test_hit_anatomy_ignores_a_bomb_cast_while_alive(self):
        losses = [{'step': 10, 'stock_before': 2, 'bomb_active_before': 0}]
        bombs = [{'step': 12, 'alive': [True, True], 'bombs_used_delta': 1}]
        self.assertFalse(m.hit_anatomy(losses, bombs)[0]['saved'])

    def test_free_tail_drops_exactly_the_excess_from_the_end(self):
        unsaved = [{'step': 1}, {'step': 2}, {'step': 3}]
        real, free = m.split_free_tail(unsaved, 2)
        self.assertEqual([x['step'] for x in real], [1, 2])
        self.assertEqual([x['step'] for x in free], [3])
        self.assertEqual(m.split_free_tail(unsaved, 3), (unsaved, []))
        self.assertEqual(m.split_free_tail(unsaved, 5)[1], [])

    def test_stage_hits_over_stand_in_records(self):
        row = {'stage': 6, 'decisions': 1000, 'seed': 1, 'start': {'deaths': 0}, 'end': {'deaths': 2}}
        bomb = {'decisions': 1000, 'steps': 1000,
                'life_losses': [{'step': 100, 'stock_before': 1, 'bomb_active_before': 0},
                                {'step': 400, 'stock_before': 0, 'bomb_active_before': 0},
                                {'step': 700, 'stock_before': 0, 'bomb_active_before': 0},
                                {'step': 985, 'stock_before': 0, 'bomb_active_before': 0}],
                'bombs': [{'step': 104, 'alive': [False, True], 'bombs_used_delta': 1}]}
        h = m.stage_hits(row, bomb)
        self.assertEqual(len(h['saved']), 1)
        self.assertEqual([x['step'] for x in h['fatal']], [400, 700])
        self.assertEqual([x['step'] for x in h['free']], [985])
        self.assertEqual(h['problems'], [])

    def test_stage_hits_reports_an_uncharged_hit_outside_the_tail(self):
        row = {'stage': 6, 'decisions': 1000, 'seed': 1, 'start': {'deaths': 0}, 'end': {'deaths': 0}}
        bomb = {'decisions': 1000, 'steps': 1000, 'life_losses': [{'step': 100, 'stock_before': 0, 'bomb_active_before': 0}], 'bombs': []}
        self.assertTrue(any('fraction' in p for p in m.stage_hits(row, bomb)['problems']))


class Rule(unittest.TestCase):
    def test_top_share_is_deterministic_under_ties(self):
        share, rows, total = m.top_share(collections.Counter({'b': 2, 'a': 2, 'c': 1, 'd': 1}))
        self.assertEqual([k for k, _ in rows], ['a', 'b', 'c'])
        self.assertEqual(total, 6)
        self.assertEqual(share, Fraction(5, 6))

    def test_top_share_of_nothing_is_zero(self):
        self.assertEqual(m.top_share(collections.Counter())[0], Fraction(0))

    def _per(self, cells, n=None):
        n = m.N_GAMES if n is None else n
        out = [{'late_boss_side_cells': dict(cells) if i == 0 else {}, 'unattributed': 0} for i in range(n)]
        return out

    def test_supported_at_or_above_a_quarter(self):
        cells = {'s6:boss:a1': 25, 's5:boss:a2': 1, 's5:boss:a3': 1, 's6:boss:a9': 73}
        gate = {'read_only_digest_equal': True, 'decisions_equal': True, 'balance_clean': True, 'every_fatal_hit_attributed': True}
        r = m.final_rule(self._per(cells), gate)
        self.assertEqual(r['verdict'], 'SUPPORTED')
        self.assertEqual(r['late_boss_side_fatal_hits'], 100)
        self.assertEqual(r['top3_share'], Fraction(99, 100))

    def test_falsified_below_a_tenth(self):
        cells = {f'c{i}': 1 for i in range(100)}
        gate = {'read_only_digest_equal': True, 'decisions_equal': True, 'balance_clean': True, 'every_fatal_hit_attributed': True}
        r = m.final_rule(self._per(cells), gate)
        self.assertEqual(r['top3_share'], Fraction(3, 100))
        self.assertEqual(r['verdict'], 'FALSIFIED')

    def test_between_the_bars_is_indeterminate(self):
        cells = {'a': 15, **{f'c{i}': 1 for i in range(85)}}
        gate = {'read_only_digest_equal': True, 'decisions_equal': True, 'balance_clean': True, 'every_fatal_hit_attributed': True}
        r = m.final_rule(self._per(cells), gate)
        self.assertEqual(r['top3_share'], Fraction(17, 100))
        self.assertEqual(r['verdict'], 'INDETERMINATE')

    def test_a_dirty_read_only_gate_forces_indeterminate_whatever_the_counts_say(self):
        cells = {'s6:boss:a1': 100}
        for bad in ('read_only_digest_equal', 'decisions_equal', 'balance_clean', 'every_fatal_hit_attributed'):
            gate = {'read_only_digest_equal': True, 'decisions_equal': True, 'balance_clean': True, 'every_fatal_hit_attributed': True}
            gate[bad] = False
            r = m.final_rule(self._per(cells), gate)
            self.assertEqual(r['verdict'], 'INDETERMINATE', bad)
            self.assertFalse(r['gate_clean'])

    def test_a_missing_game_forces_indeterminate(self):
        gate = {'read_only_digest_equal': True, 'decisions_equal': True, 'balance_clean': True, 'every_fatal_hit_attributed': True}
        r = m.final_rule(self._per({'s6:boss:a1': 100}, n=m.N_GAMES - 1), gate)
        self.assertEqual(r['verdict'], 'INDETERMINATE')
        self.assertFalse(r['conditions']['games_complete'])

    def test_the_gating_and_reporting_lists_are_explicit_and_disjoint(self):
        self.assertEqual(set(m.GATING) & set(m.REPORTING), set())
        self.assertIn('top3_share_late_boss_side', m.GATING)
        self.assertIn('saved_hits', m.REPORTING)
        gate = {'read_only_digest_equal': True, 'decisions_equal': True, 'balance_clean': True, 'every_fatal_hit_attributed': True}
        r = m.final_rule(self._per({'s6:boss:a1': 100}), gate)
        self.assertEqual(sorted(r['conditions']), sorted(m.GATING))


class PanelAndBudget(unittest.TestCase):
    def test_the_panel_is_m198s_twelve_games(self):
        p = m.panel()
        self.assertEqual(len(p), 12)
        self.assertEqual(p[0], (48500, 173192))
        self.assertEqual(sorted({x for _l, x in p}), [173192, 173198, 173204, 173210])
        self.assertEqual(sorted({l for l, _x in p}), [48500, 48600, 48700])
        self.assertEqual([m.shard_games(i)[0] for i in range(12)], p)
        with self.assertRaises(ValueError):
            m.shard_games(12)

    def test_the_budget_is_read_against_the_exact_committed_charge(self):
        f = m.fits(450_000)
        self.assertTrue(f['ok'])
        self.assertEqual(f['cp1_exact'], m.CP1_EXACT)
        self.assertEqual(f['total_if_all_succeed'], 450_000 + m.CP1_EXACT)
        self.assertLessEqual(f['total_if_all_succeed'], m.BUDGET)
        self.assertLessEqual(m.CP1_EXACT, m.CP1_LIMIT)
        self.assertEqual(f['stop_each'], m.GAME_WORST)
        self.assertEqual(f['failed_replays_inside_hard_stop'], 9)
        self.assertFalse(m.fits(m.TOTAL_HARD_STOP)['ok'])

    def test_the_worst_case_of_all_twelve_stopping_is_disclosed_not_hidden(self):
        f = m.fits(450_000)
        self.assertEqual(f['total_if_all_stop'], 450_000 + 12 * m.GAME_WORST)
        self.assertGreater(f['total_if_all_stop'], m.TOTAL_HARD_STOP)         # the reason the budget is read against the exact charge (see fits' docstring)

    def test_a_cp1_charge_over_the_briefs_limit_does_not_fit(self):
        self.assertFalse(m.fits(0, cp1_exact=m.CP1_LIMIT + 1)['ok'])

    def test_the_seed_block_is_this_tasks_own(self):
        self.assertEqual(m.SCAN_BLOCKS, ((190718, 190723),))
        self.assertNotIn((190718, 190723), m.USED)
        for lo, hi in m.SCAN_BLOCKS:
            for a, b in m.USED:
                self.assertFalse(a <= lo <= b or a <= hi <= b, (lo, hi, a, b))


class Attribution(unittest.TestCase):
    """game_measure over stand-in committed records: the observer record and M192's game shape, nothing else."""

    @staticmethod
    def _phase(stage, runs, decisions, first_frame=None):
        return {'stage': stage, 'seed': 1, 'decisions': decisions, 'runs': runs, 'boss_active_frames': sum(
            (int(r[1]) - int(r[0]) + 1) for r in runs if int(r[2])), 'first_boss_active_logical_frame': first_frame,
            'frame_offset_ok': True, 'segments': m.runs_to_segments(runs), 'segments_count': len(m.runs_to_segments(runs)),
            'distinct_attack_indices': sorted({a['attack_index'] for s in m.runs_to_segments(runs) for a in s['attacks']}),
            'cover_ok': m.cover_ok(runs, decisions)}

    def _case(self):
        runs = [[0, 99, 0, -1, 0, -1, 0], [100, 299, 1, 0, 1, m.NO_SPELL_ID, 0], [300, 500, 1, 1, 3, 42, 1]]
        phase = {'task': 'M200', 'stages': [self._phase(6, runs, 500, 101)]}
        game = {'lineage': 48500, 'first_seed': 173192, 'one_credit_clear': True, 'decisions': 500, 'cand': 'c',
                'stages': [{'stage': 6, 'row': 's6l', 'seed': 1, 'decisions': 500, 'cleared': True,
                            'start': {'deaths': 0}, 'end': {'deaths': 3}, 'account': {'unexplained': []}}]}
        bomb = {'decisions': 500, 'steps': 500,
                'life_losses': [{'step': 50, 'stock_before': 0, 'bomb_active_before': 0},      # before any boss -> the `none` cell
                                {'step': 150, 'stock_before': 0, 'bomb_active_before': 0},     # attack 0 of the first boss object
                                {'step': 350, 'stock_before': 1, 'bomb_active_before': 0},     # attack 1 of the SAME boss object, a spellcard
                                {'step': 400, 'stock_before': 1, 'bomb_active_before': 0}],    # saved
                'bombs': [{'step': 405, 'alive': [False, True], 'bombs_used_delta': 1}]}
        return phase, game, {6: bomb}, {6: {'boss_first_active_frame': 101}}

    def test_every_fatal_hit_lands_in_exactly_one_cell(self):
        phase, game, bombs, obs = self._case()
        g = m.game_measure(phase, game, bombs, obs)
        self.assertEqual(g['fatal_hits'], 3)
        self.assertEqual(g['saved_hits'], 1)
        self.assertEqual(g['free_tail_hits'], 0)
        self.assertTrue(g['every_fatal_hit_attributed'])
        self.assertEqual(g['attributed'], 3)
        # the two active runs are contiguous, so they are ONE boss object with two attacks -- the run index, not the attack index, names the role
        self.assertEqual(g['all_cells'], {'s6:none:a-1': 1, 's6:midboss:a0': 1, 's6:midboss:a1': 1})
        self.assertEqual(g['fatal_boss_side'], 2)
        self.assertEqual(g['late_boss_side_cells'], {'s6:midboss:a0': 1, 's6:midboss:a1': 1})
        self.assertEqual(g['saved_cells'], {'s6:midboss:a1': 1})
        self.assertEqual(g['problems'], [])
        self.assertTrue(g['cover_ok'] and g['m97obs_first_frame_equal'] and g['cell_spell_consistent'])
        self.assertEqual(g['by_stage']['6']['fatal_spell'], 1)

    def test_a_disagreeing_m97obs_first_frame_is_caught(self):
        phase, game, bombs, _obs = self._case()
        g = m.game_measure(phase, game, bombs, {6: {'boss_first_active_frame': 999}})
        self.assertFalse(g['m97obs_first_frame_equal'])

    def test_an_inconsistent_spell_flag_for_one_cell_is_caught(self):
        runs = [[0, 9, 1, 0, 1, m.NO_SPELL_ID, 0], [10, 19, 1, 1, 1, m.NO_SPELL_ID, 0], [20, 30, 1, 0, 3, 7, 1]]
        phase = {'stages': [self._phase(5, runs, 30, 1)]}
        game = {'lineage': 48500, 'first_seed': 173192, 'one_credit_clear': True, 'decisions': 30, 'cand': 'c',
                'stages': [{'stage': 5, 'row': 's5l', 'seed': 1, 'decisions': 30, 'cleared': True,
                            'start': {'deaths': 0}, 'end': {'deaths': 0}, 'account': {'unexplained': []}}]}
        g = m.game_measure(phase, game, {5: {'decisions': 30, 'steps': 30, 'life_losses': [], 'bombs': []}}, None)
        self.assertFalse(g['cell_spell_consistent'])

    def test_only_stages_5_and_6_feed_the_reading(self):
        runs = [[0, 100, 1, 3, 1, m.NO_SPELL_ID, 0]]
        phase = {'stages': [self._phase(3, runs, 100, 1)]}
        game = {'lineage': 48500, 'first_seed': 173192, 'one_credit_clear': True, 'decisions': 100, 'cand': 'c',
                'stages': [{'stage': 3, 'row': 's3l', 'seed': 1, 'decisions': 100, 'cleared': True,
                            'start': {'deaths': 0}, 'end': {'deaths': 1}, 'account': {'unexplained': []}}]}
        bomb = {'decisions': 100, 'steps': 100, 'life_losses': [{'step': 50, 'stock_before': 0, 'bomb_active_before': 0}], 'bombs': []}
        g = m.game_measure(phase, game, {3: bomb}, None)
        self.assertEqual(g['fatal_boss_side'], 1)
        self.assertEqual(g['late_boss_side_cells'], {})
        self.assertEqual(g['all_cells'], {'s3:midboss:a3': 1})

    def test_unexplained_of_collects_every_stages_account(self):
        self.assertEqual(m.unexplained_of({'stages': [{'account': {'unexplained': ['x']}}, {'account': {'unexplained': []}}]}), ['x'])


class Observer(unittest.TestCase):
    def test_the_meter_run_length_encodes_the_boss_timeline(self):
        meter = m.BossPhaseMeter()
        boss_off, boss_on = _Boss(), _Boss(1, 0, 1, m.NO_SPELL_ID, 0)
        spell = _Boss(1, 1, 3, 42, 1)
        frames = [boss_off, boss_off, boss_on, boss_on, spell]
        meter.start(6, 173197, snap(1, frames[0]))
        for k in range(len(frames) - 1):                                      # step k: pre = frames[k] (logical_frame k + 1), post = frames[k + 1]
            meter.step(snap(k + 1, frames[k]), snap(k + 2, frames[k + 1]))
        meter.finish()
        s = meter.stages[0]
        self.assertEqual(s['decisions'], len(frames) - 1)
        self.assertEqual([r[:3] for r in s['runs']], [[0, 1, 0], [2, 3, 1], [4, 4, 1]])
        self.assertTrue(s['cover_ok'])
        self.assertTrue(s['frame_offset_ok'])
        self.assertEqual(s['first_boss_active_logical_frame'], 3)
        self.assertEqual(s['boss_active_frames'], 3)
        self.assertEqual([x['role'] for x in s['segments']], ['midboss'])
        self.assertEqual(s['distinct_attack_indices'], [0, 1])

    def test_the_meter_notices_a_broken_frame_offset(self):
        meter = m.BossPhaseMeter()
        meter.start(6, 1, snap(1))
        meter.step(snap(99), snap(100))
        meter.finish()
        self.assertFalse(meter.stages[0]['frame_offset_ok'])

    def test_the_meter_fails_closed_if_it_is_stepped_before_reset(self):
        with self.assertRaises(RuntimeError):
            m.BossPhaseMeter().step(snap(1), snap(2))

    def test_the_observer_subclass_is_read_only(self):
        """pickup_meter.make_meter_env (pinned) returns super().step's own tuple unchanged; the meter only reads self.prev."""
        seen = []

        class Base:
            def __init__(self):
                self.prev = snap(1)
                self.cfg = types.SimpleNamespace(stage_id=6)
                self.n = 0

            def step(self, action):
                self.n += 1
                self.prev = snap(self.n + 1, _Boss(1, 2, 3, 9, 1))
                return ('obs', 1.0, False, {'action': action})

        meter = m.BossPhaseMeter()
        meter.start(6, 1, snap(1))
        cls = pm.make_meter_env(Base, meter)
        env = cls()
        out = env.step(7)
        self.assertEqual(out, ('obs', 1.0, False, {'action': 7}))
        self.assertEqual(meter.cur['decisions'], 1)
        self.assertEqual(seen, [])

    def test_install_observer_rebinds_only_the_module_attribute(self):
        """The pinned native_rl.env module keeps its class; only the module attribute is rebound, which is what m161.cmd_replay reads at call time."""
        import importlib
        nenv = importlib.import_module('native_rl.env')
        before = nenv.TaiseiEnv
        try:
            rec, meter = m.install_observer(str(pathlib.Path(tempfile.gettempdir()) / 'm200_test_prefix'))
            self.assertIsNot(nenv.TaiseiEnv, before)
            self.assertTrue(issubclass(nenv.TaiseiEnv, before))
            self.assertEqual(rec['task'], 'M200')
            self.assertEqual(rec['spell_phase_types'], [3, 4, 5])
        finally:
            nenv.TaiseiEnv = before

    def test_the_record_round_trips_through_json(self):
        meter = m.BossPhaseMeter()
        meter.start(5, 1, snap(1, _Boss(1, 0, 3, 5, 1)))
        meter.step(snap(2, _Boss(1, 0, 3, 5, 1)), snap(3, _Boss(1, 0, 3, 5, 1)))
        meter.finish()
        back = json.loads(json.dumps({'stages': meter.stages}, sort_keys=True))
        s = back['stages'][0]
        spans = m.cells_of_stage(s['runs'], 5)
        self.assertEqual(m.cell_of_step(spans, 0)['key'], 's5:midboss:a0')
        self.assertTrue(m.cover_ok(s['runs'], s['decisions']))


class Wiring(unittest.TestCase):
    def test_the_job_and_the_evidence_directory_are_this_tasks_own(self):
        self.assertEqual(m.JOB, 'm200-cp1-20261225')
        self.assertEqual(m.OUT_DIR.name, 'm200_boss_phase_20261225')
        self.assertEqual(m.CPDIR, 'cp1/phase')

    def test_the_thresholds_are_the_briefs(self):
        self.assertEqual((m.MIN_SHARE, m.FALS_SHARE), (Fraction(1, 4), Fraction(1, 10)))
        self.assertEqual(m.TOP_N, 3)
        self.assertEqual(m.LATE_STAGES, (5, 6))
        self.assertEqual((m.CHECKS_LIMIT, m.CP1_LIMIT), (450_000, 1_450_000))
        self.assertEqual((m.BUDGET, m.TOTAL_HARD_STOP), (1_750_000, 2_100_000))

    def test_the_death_bomb_window_is_the_native_one(self):
        self.assertEqual(m.WINDOW, 12)

    def test_every_mode_is_reachable(self):
        with self.assertRaises(SystemExit):
            m.main(['--help'])


if __name__ == '__main__':
    unittest.main()
