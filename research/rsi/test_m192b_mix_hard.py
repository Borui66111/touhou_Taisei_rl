"""Pure tests for M192b (m192b_mix_hard.py); no simulator, no game.

Importing m192b_mix_hard rebinds m192_mix_stage_policy's own names to Hard, so this file must run in its own process (CI runs one test file per process, and
the pattern test_m192_*.py does not match this file's name).
"""
import json
import pathlib
import sys
import unittest
from types import SimpleNamespace as N

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "my_test"))
try:
    import numpy  # noqa: F401
except ImportError:
    raise unittest.SkipTest("numpy missing")
import m192b_mix_hard as s  # noqa: E402

PRE = [{'kind': 'experiment_plan', 'intervention': 'M192b preregistration ...', 'event_id': 'T-1'}]
M192_PRE = [{'kind': 'experiment_plan', 'intervention': 'M192 preregistration ...', 'event_id': 'T-0'}]


def A(**k):
    d = dict(arm=s.BOMB, dev=False, identity=False, check=False, stage=1, difficulty=3)
    d.update(k)
    return N(**d)


def H(fell=None, not_exact=None, balance=None, bombs=(1, 1), at=5):
    """A hand-over record shaped like M192's, for the gate."""
    return {'reached': True, 'at': at, 'fell': dict(fell or {}), 'not_exact': dict(not_exact or {}), 'balance_failures': list(balance or []),
            f'left_by_stage_{at}': {'bombs': bombs[0]}, f'carried_into_stage_{at + 1}': {'bombs': bombs[1]}, 'pass': not (fell or not_exact or balance)}


class Names(unittest.TestCase):
    def test_task_and_difficulty(self):
        self.assertEqual((s.TASK_ID, s.PREREG_MARK), ('M192b', 'M192b preregistration'))
        self.assertEqual((s.DIFF, s.DIFFS), ('h', {'h': 3}))
        self.assertEqual(s.OUT_DIR.name, 'm192b_mix_hard_20261224')
        self.assertEqual(s.JOBS, {'main': 'm192b-main-20261224', 'rest': 'm192b-rest-20261224'})

    def test_names_are_pushed_into_m192_and_down(self):
        m192, g61 = s.m192, s.g61
        self.assertEqual((m192.DIFF, m192.TASK_ID, m192.OUT_DIR), ('h', 'M192b', s.OUT_DIR))
        self.assertEqual(m192.FIRST, s.FIRST)
        self.assertEqual((g61.TASK_ID, g61.PREREG_MARK), ('M192b', 'M192b preregistration'))
        self.assertEqual(g61.DIFFS, {'h': 3})
        self.assertIn('s6h', g61.STAGES)
        self.assertNotIn('s6l', g61.STAGES)

    def test_candidate_prefixes_are_this_tasks(self):
        self.assertEqual(s.cand(48500, s.MIX), 'm192b_mix6_of_48500')
        self.assertEqual(s.who_of('m192b_mix6_of_48500'), s.MIX)
        with self.assertRaises(ValueError):
            s.who_of('m192_mix6_of_48500')

    def test_the_games_are_m178s_hard_starts(self):
        self.assertEqual((s.FIRST['h'][0], s.FIRST['h'][-1], len(s.FIRST['h'])), (173096, 173186, 16))
        ref = sorted({json.loads(f.read_text())['first_seed'] for f in (s.M178_OUT / 'cp1' / 'safe' / 'games').glob('*.json')
                      if not f.name.endswith('.replay.json') and json.loads(f.read_text())['diff'] == 'h'})
        self.assertEqual(ref, s.FIRST['h'])

    def test_pipeline_block_and_used_ranges_exclude_it(self):
        self.assertEqual(s.SCAN_BLOCKS, ((190706, 190711),))
        self.assertFalse([u for u in s.USED if u[0] <= 190711 and 190706 <= u[1]])
        self.assertTrue([u for u in s.USED if u[0] <= 190705 and 190700 <= u[1]])      # M192's pipeline block stays marked used


class Switch(unittest.TestCase):
    def test_child_by_stage(self):
        self.assertEqual([s.child_of(s.MIX, k) for k in (1, 2, 3, 4, 5, 6)], [s.MOVE] * 5 + [s.SAFE])
        self.assertEqual(s.child_of(s.SAFE, 1), s.SAFE)

    def test_stage_argv_takes_the_stages_own_model(self):
        a = N(library='L', resource_path='R')
        mv = s.stage_argv(a, 48500, 3, 3, 173098, 'x', None)
        sf = s.stage_argv(a, 48500, 6, 3, 173101, 'x', None)
        self.assertEqual(mv[8], str(s.model_path_of(48500, s.MOVE)))
        self.assertEqual(sf[8], str(s.model_path_of(48500, s.SAFE)))
        self.assertEqual(mv[2], 'L')
        self.assertIn('--difficulty', mv)
        self.assertEqual(mv[mv.index('--difficulty') + 1], '3')

    def test_model_gates_are_the_childrens_own(self):
        for p in s.PARENTS:
            for w in (s.MOVE, s.SAFE):
                self.assertEqual(s.committed_sha_of(p, w), s.fec.sha256(s.model_path_of(p, w)))


class Seeds(unittest.TestCase):
    def test_counted_mix_only_after_this_tasks_prereg(self):
        a = A(cand=s.cand(48500, s.MIX), stage=3, seed=173098)
        self.assertFalse(s.seed_allowed(a, []))
        self.assertFalse(s.seed_allowed(a, M192_PRE))                                  # M192's preregistration does not open M192b
        self.assertTrue(s.seed_allowed(a, PRE))

    def test_hard_only_and_game_starts(self):
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MIX), stage=3, difficulty=4, seed=173098), PRE))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MIX), stage=3, seed=173099), PRE))   # first seed 173097 is not a game start
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MIX), stage=1, seed=173192), PRE))   # the Lunatic panel is not this task's
        self.assertTrue(s.seed_allowed(A(cand=s.cand(48700, s.MIX), stage=6, seed=173191), PRE))

    def test_no_probe_game_and_no_other_arm(self):
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48600, s.MOVE), stage=1, seed=190694, check=True), PRE))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48600, s.MOVE), stage=1, seed=190706, check=True), PRE))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48600, s.SAFE), stage=3, seed=173098), PRE))

    def test_identity_and_pipeline_paths(self):
        d, p, first = s.ID_GAME
        self.assertTrue(s.seed_allowed(A(cand=s.cand(p, s.SAFE), stage=1, seed=first, identity=True), PRE))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(p, s.SAFE), stage=1, seed=first + 6, identity=True), PRE))
        self.assertTrue(s.seed_allowed(A(cand=s.cand(48600, s.MIX), stage=2, seed=190707, check=True), []))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48600, s.MIX), stage=2, seed=190713, check=True), []))

    def test_no_dev_or_sealed_seed(self):
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MIX), stage=3, seed=173098, dev=True), PRE))
        for x in (42152, 43000, 43095):
            self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MIX), stage=1, seed=x), PRE))

    def test_identity_game_is_a_committed_cleared_m178_hard_game(self):
        d, p, first = s.ID_GAME
        j = json.loads((s.M178_OUT / 'cp1' / 'safe' / 'games' / f'{p}_{first}.json').read_text())
        self.assertEqual((j['diff'], j['lineage'], j['first_seed']), (d, p, first))
        self.assertTrue(j['one_credit_clear'])


class Queue(unittest.TestCase):
    def test_queue_is_48_distinct_games_of_the_hard_panel(self):
        q = s.queue()
        self.assertEqual(len(q), 48)
        self.assertEqual(len(set(q)), 48)
        self.assertEqual(sorted({x for _, x in q}), s.FIRST['h'])
        self.assertEqual(sorted(q.count((p, x)) for p in s.PARENTS for x in s.FIRST['h']), [1] * 48)

    def test_one_game_per_shard_and_the_rest_wave(self):
        q = s.queue()
        self.assertEqual(s.shard_games('main', 0), [q[0]])
        self.assertEqual(s.shard_games('main', s.N_MAIN - 1), [q[s.N_MAIN - 1]])
        with self.assertRaises(ValueError):
            s.shard_games('main', s.N_MAIN)
        have = q[:s.N_MAIN]
        self.assertEqual(s.shard_games('rest', 0, have), [q[s.N_MAIN]])
        self.assertEqual(s.shard_games('rest', 8, have), [q[47]])

    def test_the_main_wave_fits_the_hard_stop(self):
        self.assertTrue(s.main_fits(s.CHECKS_LIMIT)['ok'])
        self.assertEqual(s.CHECKS_LIMIT + s.N_MAIN * s.GAME_WORST + s.GAME_WORST, 6_403_600)
        self.assertLessEqual(s.CHECKS_LIMIT + s.N_MAIN * s.GAME_WORST + s.GAME_WORST, s.TOTAL_HARD_STOP)
        self.assertGreater(s.CHECKS_LIMIT + (s.N_MAIN + 1) * s.GAME_WORST + s.GAME_WORST, s.TOTAL_HARD_STOP)   # 40 main games would not fit
        self.assertFalse(s.main_fits(s.CHECKS_LIMIT + s.GAME_WORST)['ok'])              # nor would a step 0 one game bigger

    def test_rest_gate_closed_until_the_main_wave_has_settled(self):
        q = s.queue()
        self.assertFalse(s.rest_gate(s.CHECKS_LIMIT, s.N_MAIN * s.GAME_WORST, 0, q[s.N_MAIN:])['ok'])
        self.assertTrue(s.rest_gate(s.CHECKS_LIMIT, 39 * 104_000, s.N_MAIN, q[s.N_MAIN:])['ok'])


class HandoverGate(unittest.TestCase):
    def test_a_clean_handover_passes_the_gate(self):
        g = s._gate_of(H())
        self.assertTrue(g['gate']['pass'])
        self.assertEqual(g['reported_falls'], {})

    def test_gate_ignores_stored_power_and_score_like_falls(self):
        g = s._gate_of(H(fell={'stored_power': [545, 405], 'point_item_value': [10, 9]}))
        self.assertTrue(g['gate']['pass'])
        self.assertEqual(sorted(g['reported_falls']), ['point_item_value', 'stored_power'])

    def test_gate_fails_on_lives_bombs_or_life_fragments(self):
        for k in ('lives', 'bombs', 'life_fragments'):
            self.assertFalse(s._gate_of(H(fell={k: [2, 1]}))['gate']['pass'])

    def test_gate_fails_on_inexact_carries_or_balance_failures(self):
        self.assertFalse(s._gate_of(H(not_exact={'deaths': [3, 2]}))['gate']['pass'])
        self.assertFalse(s._gate_of(H(balance=['gift of lives at the stage change']))['gate']['pass'])

    def test_bomb_fragment_fall_passes_only_as_one_bomb_gained(self):
        self.assertTrue(s._gate_of(H(fell={'bomb_fragments': [447, 47]}, bombs=(1, 2)))['gate']['pass'])
        self.assertFalse(s._gate_of(H(fell={'bomb_fragments': [447, 47]}, bombs=(1, 1)))['gate']['pass'])
        self.assertFalse(s._gate_of(H(fell={'bomb_fragments': [447, 147]}, bombs=(1, 2)))['gate']['pass'])

    def test_handover_gate_over_a_result(self):
        res = {'handover': {'games_reaching_stage_6': 48,
                            'failures': [s._gate_of(H(fell={'stored_power': [545, 405]}, bombs=(1, 1))),
                                         s._gate_of(H(fell={'bomb_fragments': [447, 47]}, bombs=(1, 2)))]}}
        g = s.handover_gate(res)
        self.assertTrue(g['pass'])
        self.assertEqual(g['flagged_by_the_strict_rule_report_only'], 2)
        self.assertEqual(g['reported_falls_by_quantity'], {'stored_power': 1})
        res['handover']['failures'].append(s._gate_of(H(fell={'lives': [4, 3]})))
        self.assertFalse(s.handover_gate(res)['pass'])


class Rule(unittest.TestCase):
    def test_bars_are_m192s(self):
        self.assertEqual((s.m192.MAX_RATIO, s.m192.MIN_D, s.m192.FALS_D, s.m192.GUARD_LOSS),
                         (s.m192.Fraction(95, 100), 0, -3, 2))

    def test_supported_needs_every_gate_and_the_handover(self):
        pairs = [(6, 8)] * 48
        clears = {s.MIX: 47, s.SAFE: 47}
        per = {str(p): {s.MIX: 16, s.SAFE: 16} for p in s.PARENTS}
        r = s.final_rule(pairs, clears, True, True, per)
        self.assertEqual(r['verdict'], 'SUPPORTED')
        self.assertEqual(s.final_rule(pairs, clears, False, True, per)['verdict'], 'INDETERMINATE')
        self.assertEqual(s.final_rule([(8, 8)] * 48, clears, True, True, per)['verdict'], 'FALSIFIED')
        self.assertEqual(s.final_rule(pairs, {s.MIX: 44, s.SAFE: 47}, True, True, per)['verdict'], 'FALSIFIED')

    def test_compute_downgrades_supported_when_the_handover_gate_fails(self):
        res = {'verdict': 'SUPPORTED', 'rule': {'verdict': 'SUPPORTED', 'conditions': {}, 'thresholds': {}},
               'handover': {'games_reaching_stage_6': 48, 'failures': [s._gate_of(H(fell={'lives': [4, 3]}))]},
               'report_only': {}}
        out = s._finish(res)
        self.assertEqual((out['verdict'], out['rule']['verdict']), ('INDETERMINATE', 'INDETERMINATE'))
        self.assertFalse(out['rule']['conditions']['handover_gate'])
        self.assertEqual(out['gating_checks'], list(s.GATING))
        self.assertIn('handover_rule_on_the_switch_free_comparator', out['report_only'])

    def test_compute_keeps_falsified_and_passes_a_clean_gate(self):
        res = {'verdict': 'FALSIFIED', 'rule': {'verdict': 'FALSIFIED', 'conditions': {}, 'thresholds': {}},
               'handover': {'games_reaching_stage_6': 48, 'failures': [s._gate_of(H(fell={'lives': [4, 3]}))]}, 'report_only': {}}
        self.assertEqual(s._finish(res)['verdict'], 'FALSIFIED')
        ok = {'verdict': 'SUPPORTED', 'rule': {'verdict': 'SUPPORTED', 'conditions': {}, 'thresholds': {}},
              'handover': {'games_reaching_stage_6': 48, 'failures': []}, 'report_only': {}}
        self.assertEqual(s._finish(ok)['verdict'], 'SUPPORTED')


class Comparator(unittest.TestCase):
    def test_the_strict_rule_on_the_switch_free_comparator(self):
        h = s.comparator_handover_rate('h')
        self.assertEqual(h['games_reaching_stage_6'], 48)
        self.assertEqual(h['flagged_by_the_strict_rule'], 18)
        self.assertEqual(h['kinds'], {'stored_power': 17, 'bomb_fragments': 1})
        self.assertTrue(all(r['bombs'][1] == r['bombs'][0] + 1 and r['fragments'][1] - r['fragments'][0] == -400 for r in h['bomb_fragment_rows']))

    def test_the_lunatic_rate_is_m192s_reported_19(self):
        self.assertEqual(s.comparator_handover_rate('l')['flagged_by_the_strict_rule'], 19)


class Gating(unittest.TestCase):
    def test_the_split_is_explicit_and_disjoint(self):
        self.assertTrue(any('handover_gate' in x for x in s.GATING))
        self.assertTrue(any('stored_power' in x for x in s.REPORTING))
        self.assertFalse(any('stored_power' in x for x in s.GATING))
        self.assertEqual(set(s.GATE_FALLS) & set(s.REPORT_FALLS), set())


if __name__ == '__main__':
    unittest.main()
