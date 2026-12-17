"""Tests for M167 (m167_hard_one_credit.py): the names put over M161's module, the two stacks, the stack rule, seed gates, queue and stops, the comparison of two
games, the lives report. No native library."""
import argparse
import copy
import pathlib
import sys
import unittest
from types import SimpleNamespace as NS

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m167_hard_one_credit as m  # noqa: E402

C6 = m.g61.cand(48600)
PRE = {'event_id': 'T-2', 'kind': 'experiment_plan', 'intervention': 'M167 preregistration (lane A)'}


def result(verdict, task='M166'):
    return {'event_id': 'T-1', 'kind': 'measurement', 'intervention': f'{task} result', 'metrics': {'task': task, 'verdict': verdict}}


def setUpModule():
    m.rebind()                                                                # another driver may have put its names over M161's module in this process


def ns(stage, diff, seed, cand=C6, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


class Names(unittest.TestCase):
    def test_m161_reads_m167_names(self):
        g = m.g61
        self.assertEqual((g.TASK_ID, g.PREREG_MARK, g.DIFFS, g.OUT_DIR), ('M167', 'M167 preregistration', {'h': 3, 'l': 4}, m.OUT_DIR))
        self.assertEqual(g.STAGES['s6l'], (6, 4, 40000, [x + 5 for x in range(175600, 175696, 6)]))
        self.assertEqual(g.STAGES['s5h'][2], 30000)
        self.assertEqual((m.e9.TASK_ID, m.m112.PREREG_MARK), ('M167', 'M167 preregistration'))
        self.assertEqual(g.ME[1:3], ['-X', 'utf8'])
        self.assertTrue(g.ME[-1].endswith('m167_hard_one_credit.py'))
        self.assertEqual(g.MIN_GAMES, 5)

    def test_rebind_for_the_reproduced_game_and_back(self):
        try:
            m.rebind(m.M161, {'n': 2})
            self.assertEqual(m.g61.STAGES['s3n'], (3, 2, 20000, [178802]))
            self.assertEqual(m.g61.switches(5), dict(db=True, hold1=True, life5=True, contact='body', aim=False))
        finally:
            m.rebind()
        self.assertEqual(sorted(m.g61.DIFFS), ['h', 'l'])

    def test_pins_are_checked(self):
        old = m.PIN['whole_game.py']
        try:
            m.PIN['whole_game.py'] = '0' * 64
            with self.assertRaises(SystemExit):
                m.check_pins()
        finally:
            m.PIN['whole_game.py'] = old
        m.check_pins()


class Stack(unittest.TestCase):
    def test_switches_are_m166s(self):
        self.assertEqual(m.SWITCHES[m.LASER], m.m166.SWITCHES['laser'])
        self.assertEqual(m.SWITCHES[m.FULL], m.m166.SWITCHES['full'])
        self.assertEqual({k for k in m.SWITCHES[m.LASER] if m.SWITCHES[m.LASER][k] != m.SWITCHES[m.FULL][k]}, {'contact'})

    def test_stage_child_calls_m166s_installer(self):
        seen, old = [], m.m166.install
        m.m166.install = lambda stage, prefix, sw: seen.append((stage, prefix, sw))
        try:
            m.g61.full.install(4, 'x', **m.SWITCHES[m.LASER])
        finally:
            m.m166.install = old
        self.assertEqual(seen, [(4, 'x', m.SWITCHES[m.LASER])])

    def test_rule_of_the_brief(self):
        self.assertEqual(m.stack_of([]), (None, None))
        self.assertEqual(m.stack_of([result('SUPPORTED', 'M162')]), (None, None))
        self.assertEqual(m.stack_of([result('SUPPORTED')]), (m.LASER, 'T-1'))
        self.assertEqual(m.stack_of([result('INCOMPLETE')]), (None, None))
        self.assertEqual(m.stack_of([{**result('SUPPORTED'), 'kind': 'experiment_plan'}]), (None, None))
        for v in ('INDETERMINATE', 'FALSIFIED'):
            self.assertEqual(m.stack_of([result(v)])[0], m.FULL)

    def test_stack_ok_needs_the_matching_constant(self):
        old = m.COUNTED
        try:
            for c, v, want in ((None, 'SUPPORTED', False), (m.LASER, 'SUPPORTED', True), (m.FULL, 'SUPPORTED', False), (m.FULL, 'FALSIFIED', True), (m.LASER, 'FALSIFIED', False)):
                m.COUNTED = c
                self.assertEqual(m.stack_ok([result(v)]), want)
            m.COUNTED = m.LASER
            self.assertFalse(m.stack_ok([]))
        finally:
            m.COUNTED = old

    def test_the_constant_agrees_with_the_ledger(self):
        if m.COUNTED is not None:
            self.assertTrue(m.stack_ok())


class Gate(unittest.TestCase):
    def setUp(self):
        self.old, m.COUNTED = m.COUNTED, m.LASER
        self.evs = [result('SUPPORTED'), PRE]

    def tearDown(self):
        m.COUNTED = self.old

    def test_counted_games_need_preregistration_and_stack(self):
        a = ns(3, 3, 175502)
        self.assertTrue(m.seed_allowed(a, self.evs))
        self.assertTrue(m.seed_allowed(ns(6, 4, 175695), self.evs))
        self.assertFalse(m.seed_allowed(a, [PRE]))
        self.assertFalse(m.seed_allowed(a, [result('SUPPORTED')]))
        self.assertFalse(m.seed_allowed(a, [result('FALSIFIED'), PRE]))
        self.assertFalse(m.seed_allowed(ns(3, 3, 175503), self.evs))
        self.assertFalse(m.seed_allowed(ns(3, 4, 175502), self.evs))
        self.assertFalse(m.seed_allowed(ns(3, 2, 175502), self.evs))

    def test_check_identity_dev_and_sealed(self):
        self.assertTrue(m.seed_allowed(ns(6, 3, 175445, check=True), []))
        self.assertFalse(m.seed_allowed(ns(6, 3, 175445, cand=m.g61.cand(48700), check=True), []))
        self.assertFalse(m.seed_allowed(ns(1, 3, 175500, check=True), self.evs))
        self.assertTrue(m.seed_allowed(ns(2, 2, 178801, identity=True), []))
        self.assertFalse(m.seed_allowed(ns(2, 2, 178801), self.evs))
        self.assertTrue(m.seed_allowed(ns(6, 3, 182103, cand=m.g61.cand(48500), identity=True), []))
        self.assertFalse(m.seed_allowed(ns(6, 3, 182103, identity=True), []))
        self.assertFalse(m.seed_allowed(ns(1, 3, 42152, dev=True), self.evs))
        for x in (43000, 43099):
            self.assertFalse(m.seed_allowed(ns(1, 3, x), self.evs))


class Queue(unittest.TestCase):
    def test_shards_partition_hard_first(self):
        s = [m.g61.shard_specs(i) for i in range(24)]
        self.assertTrue(all(len(x) == 4 for x in s))
        self.assertEqual({d for x in s[:12] for d, _, _ in x}, {'h'})
        self.assertEqual({d for x in s[12:] for d, _, _ in x}, {'l'})
        self.assertEqual(len({y for x in s for y in x}), 96)
        self.assertTrue(all(len({p for _, p, _ in x}) == 3 for x in s))

    def test_stops_stay_inside_the_hard_stop_and_admit_four_games_at_once(self):
        r = m.shard_stops(572_011)
        self.assertTrue(r['ok'])
        self.assertEqual(set(r['stops'].values()), {4 * m.GAME_WORST})
        self.assertEqual((r['total_if_all_stop'], m.TOTAL_HARD_STOP), (14_980_651, 15_000_000))
        self.assertFalse(m.shard_stops(m.CHECKS_LIMIT)['ok'])
        self.assertTrue(m.replays_fit(572_011, 10_600_000, [m.GAME_WORST] * 2))
        self.assertFalse(m.replays_fit(572_011, 24 * 4 * m.GAME_WORST, [m.GAME_WORST] * 2))

    def test_seed_blocks_do_not_overlap_used(self):
        for lo, hi in m.SCAN_BLOCKS:
            self.assertFalse([u for u in m.USED if u[0] <= hi and lo <= u[1]])


class Compare(unittest.TestCase):
    J = {'lineage': 48600, 'diff': 'n', 'first_seed': 1, 'stages_cleared': 1, 'one_credit_clear': False, 'decisions': 5, 'tsr_sha256': 'a', 'wall_s': 1,
         'stages': [{'stage': 1, 'switches': {'db': True}, 'end': {'digest': '7'}, 'account': {'steps': 5}}]}

    def test_names_and_times_may_differ_states_may_not(self):
        b = copy.deepcopy(self.J)
        b['wall_s'], b['stages'][0]['switches'] = 9, {'db': True, 'aim': False}
        self.assertTrue(all(m.game_equal(self.J, b).values()))
        for k, v in (('end', {'digest': '8'}), ('account', {'steps': 4})):
            c = copy.deepcopy(b)
            c['stages'][0][k] = v
            self.assertFalse(m.game_equal(self.J, c)['stage_records_incl_account'])
        b['tsr_sha256'] = 'b'                                                 # holds the wall clock
        self.assertTrue(all(m.game_equal(self.J, b).values()))
        b['decisions'] = 6
        self.assertFalse(m.game_equal(self.J, b)['decisions'])


class Lives(unittest.TestCase):
    def game(self, cleared, ends, over):
        st = [{'stage': i + 1, 'start': {'deaths': a}, 'end': {'deaths': b, 'lives': 1, 'game_over': int(over and i == len(ends) - 1)}} for i, (a, b) in enumerate(ends)]
        return {'stages': st, 'stages_cleared': cleared, 'one_credit_clear': cleared == 6, 'eps': [NS() for _ in ends]}

    def test_counts_by_the_games_own_counter(self):
        old = m.m150.hit_anatomy
        m.m150.hit_anatomy = lambda hits, bombs: [{'saved': s} for s in hits]
        try:
            a, b = self.game(6, [(0, 0), (0, 0), (0, 1), (1, 1), (1, 2), (2, 2)], False), self.game(2, [(0, 0), (0, 0), (0, 3)], True)
            for g, hits in ((a, [[], [], [False, False, True], [], [False], []]), (b, [[], [], [False] * 3])):
                g['eps'] = [{'bomb': {'life_losses': h, 'bombs': []}} for h in hits]
            r = m.lives_report([a, b])
        finally:
            m.m150.hit_anatomy = old
        self.assertEqual(r['per_stage']['3'], {'lives_lost': 4, 'unsaved_hits_that_cost_no_life': 1})
        self.assertEqual(r['alive_after_stage'], {'1': 2, '2': 2, '3': 1, '4': 1, '5': 1, '6': 1})
        self.assertEqual((r['games_ended_at'], r['lives_in_reserve_at_the_end_of_cleared_games']), ({'stage 3 lost': 1}, {'1': 1}))


if __name__ == '__main__':
    unittest.main()
