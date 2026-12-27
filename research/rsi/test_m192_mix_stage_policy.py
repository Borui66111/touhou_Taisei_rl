"""Pure tests for M192 (m192_mix_stage_policy.py); no simulator, no game."""
import json
import pathlib
import sys
import tempfile
import unittest
from fractions import Fraction
from types import SimpleNamespace as N

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "my_test"))
try:
    import numpy  # noqa: F401
except ImportError:
    raise unittest.SkipTest("numpy missing")
import m192_mix_stage_policy as s  # noqa: E402

PRE = [{'kind': 'experiment_plan', 'intervention': 'M192 preregistration ...', 'event_id': 'T-1'}]


def A(**k):
    d = dict(arm=s.BOMB, dev=False, identity=False, check=False, stage=1, difficulty=4)
    d.update(k)
    return N(**d)


class Seeds(unittest.TestCase):
    def test_counted_mix_only_after_prereg(self):
        a = A(cand=s.cand(48500, s.MIX), stage=3, seed=173194)
        self.assertFalse(s.seed_allowed(a, []))
        self.assertTrue(s.seed_allowed(a, PRE))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.SAFE), stage=3, seed=173194), PRE))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MOVE), stage=3, seed=173194), PRE))

    def test_lunatic_only_and_game_starts(self):
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MIX), stage=3, difficulty=3, seed=173194), PRE))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MIX), stage=3, seed=173195), PRE))     # first seed 173193 is not a game start
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MIX), stage=1, seed=173288), PRE))
        self.assertTrue(s.seed_allowed(A(cand=s.cand(48700, s.MIX), stage=6, seed=173287), PRE))      # the last game's Stage 6

    def test_identity_probe_and_pipeline(self):
        self.assertTrue(s.seed_allowed(A(cand=s.cand(48600, s.SAFE), stage=6, seed=173233, identity=True), []))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.SAFE), stage=6, seed=173233, identity=True), []))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48600, s.MIX), stage=6, seed=173233, identity=True), []))
        self.assertTrue(s.seed_allowed(A(cand=s.cand(48600, s.MOVE), stage=1, seed=190694, check=True), []))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48600, s.MOVE), stage=1, seed=190694), []))     # the probe needs --check
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MOVE), stage=1, seed=190694, check=True), []))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48600, s.MOVE), stage=2, seed=190695, check=True), []))
        self.assertTrue(s.seed_allowed(A(cand=s.cand(48600, s.MIX), stage=2, seed=190701, check=True), []))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48700, s.MIX), stage=2, seed=190701, check=True), []))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48600, s.MIX), stage=1, seed=190694, check=True), []))

    def test_never_sealed_dev_or_other_arm(self):
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MIX), stage=1, seed=173192, dev=True), PRE))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MIX), stage=1, seed=173192, arm='learned'), PRE))
        self.assertFalse(s.seed_allowed(A(cand='m190_move_of_48500', stage=1, seed=173192), PRE))
        self.assertFalse(s.seed_allowed(A(cand='m178_safe215_of_48500', stage=1, seed=173192), PRE))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MIX), stage=1, seed=43000), PRE))


class Switch(unittest.TestCase):
    def test_child_of(self):
        self.assertEqual([s.child_of(s.MIX, k) for k in range(1, 7)], [s.MOVE] * 5 + [s.SAFE])
        self.assertEqual([s.child_of(s.MOVE, k) for k in (1, 6)], [s.MOVE, s.MOVE])
        self.assertEqual([s.child_of(s.SAFE, k) for k in (1, 6)], [s.SAFE, s.SAFE])
        self.assertEqual(s.child_of(s.MIX, '6'), s.SAFE)

    def test_stage_argv_takes_the_stage_model(self):
        a = N(library='L', resource_path='R')
        for k in range(1, 7):
            v = s.stage_argv(a, 48600, k, 4, 173191 + k, 'pre', None)
            self.assertEqual(v[5:7], ['--cand', s.cand(48600, s.MIX)])
            self.assertEqual(v[8], str(s.model_path_of(48600, s.MOVE if k <= 5 else s.SAFE)))
            self.assertEqual(v[9:14], ['--stage', str(k), '--difficulty', '4', '--seed'])
        self.assertEqual(s.stage_argv(a, 48600, 1, 4, 173192, 'pre', '--check')[-1], '--check')
        self.assertNotEqual(s.model_path_of(48600, s.MOVE), s.model_path_of(48600, s.SAFE))

    def test_model_path_is_stage_aware_in_a_child(self):
        """The pinned episode gate compares the child's model BOTH by sha and by path (m93_shield_sweep.cmd_episode), so both must name the stage's child."""
        c = s.cand(48600, s.MIX)
        try:
            for k in range(1, 7):
                s._STAGE['k'] = k
                w = s.MOVE if k <= 5 else s.SAFE
                self.assertEqual(s.model_path(c), s.model_path_of(48600, w))
                self.assertEqual(s.committed_model_sha(c), s.committed_sha_of(48600, w))
                self.assertNotEqual(s.committed_model_sha(c), s.committed_sha_of(48600, s.SAFE if w == s.MOVE else s.MOVE))
                a = N(library='L', resource_path='R')
                self.assertEqual(s.stage_argv(a, 48600, k, 4, 173191 + k, 'pre', None)[8], str(s.model_path(c)))
        finally:
            s._STAGE['k'] = None
        self.assertEqual(s.model_path(c), s.model_path_of(48600, s.MOVE))                  # no stage context: the first stage's child
        self.assertEqual(s.committed_model_sha(c), s.committed_sha_of(48600, s.SAFE))      # and either committed sha (AnySha), for the loaders

    def test_models_are_the_verified_components(self):
        for p in s.PARENTS:
            self.assertEqual(s.model_path_of(p, s.MOVE), s.m82.model_path(s.m82.cand(p, s.m82.ARM)))
            self.assertEqual(s.model_path_of(p, s.SAFE), s.m173.safe_path(p))
            self.assertEqual(s.committed_sha_of(p, s.MOVE), s.m82.committed_model_sha(s.m82.cand(p, s.m82.ARM)))

    def test_any_sha_accepts_both_models_only(self):
        p = s.PARENTS[0]
        h = s.committed_model_sha(s.cand(p, s.MIX))
        self.assertEqual(s.committed_sha_of(p, s.MOVE), h)
        self.assertEqual(s.committed_sha_of(p, s.SAFE), h)
        self.assertTrue(s.committed_sha_of(p, s.MOVE) == h and not (s.committed_sha_of(p, s.MOVE) != h))
        self.assertNotEqual('0' * 64, h)
        self.assertTrue('0' * 64 != h)
        self.assertEqual(s.committed_model_sha(s.cand(p, s.MOVE)), s.committed_sha_of(p, s.MOVE))


class Queue(unittest.TestCase):
    def test_queue_is_m178s_lunatic_games(self):
        q = s.queue()
        self.assertEqual((len(q), len(set(q))), (48, 48))
        self.assertEqual(sorted(q), sorted((p, x) for p in s.PARENTS for x in range(173192, 173288, 6)))
        self.assertEqual(q, [(p, x) for d, p, x, _ in s.m178.pair_specs() if d == 'l'])
        self.assertEqual(q, s.m190.queue())

    def test_shards_are_one_game_each(self):
        q = s.queue()
        self.assertEqual([s.shard_games('main', i)[0] for i in range(s.N_MAIN)], q[:s.N_MAIN])
        self.assertRaises(ValueError, s.shard_games, 'main', s.N_MAIN)
        have = set(q[:s.N_MAIN])
        self.assertEqual([s.shard_games('rest', i, have)[0] for i in range(s.N_GAMES - s.N_MAIN)], q[s.N_MAIN:])
        self.assertRaises(ValueError, s.shard_games, 'rest', s.N_GAMES - s.N_MAIN, have)
        self.assertEqual(s.shard_games('rest', 0, set(q[:5]))[0], q[5])      # a main shard that failed comes first

    def test_budget_arithmetic(self):
        used = 480_000                                                                     # step 0 incl. the charged failed pipeline attempt
        self.assertTrue(s.main_fits(used)['ok'])
        self.assertEqual(s.main_fits(used)['total_if_all_stop'], used + s.N_MAIN * s.GAME_WORST + s.GAME_WORST)
        self.assertLessEqual(s.main_fits(used)['total_if_all_stop'], s.TOTAL_HARD_STOP)
        self.assertFalse(s.main_fits(600_000)['ok'])
        miss = s.queue()[s.N_MAIN:]
        self.assertEqual(len(miss), 9)
        n = s.N_MAIN
        self.assertTrue(s.rest_gate(used, n * 104_000, n, miss)['ok'])
        self.assertTrue(s.rest_gate(used, 29 * 104_000, 29, miss)['ok'])
        self.assertFalse(s.rest_gate(used, 28 * 104_000, 28, miss)['ok'])
        self.assertFalse(s.rest_gate(used, n * 104_000, n, [])['ok'])
        self.assertLessEqual(s.rest_gate(used, n * 104_000, n, miss)['total_if_all_stop'], s.TOTAL_HARD_STOP)


class Rule(unittest.TestCase):
    def pairs(self, mix, safe, n=48):
        return [(mix // n + (1 if i < mix % n else 0), safe // n + (1 if i < safe % n else 0)) for i in range(n)]

    def rule(self, mix, safe, clears=(46, 46), per=None, genuine=True, replay=True):
        per = per or {str(p): {s.MIX: 15, s.SAFE: 15} for p in s.PARENTS}
        return s.final_rule(self.pairs(mix, safe), {s.MIX: clears[0], s.SAFE: clears[1]}, genuine, replay, per)

    def test_bars(self):
        r = self.rule(344, 375)
        self.assertEqual(r['verdict'], 'SUPPORTED')
        self.assertLess(r['bootstrap95'][1], 1.0)
        self.assertEqual(Fraction(r['thresholds']['ratio']), Fraction(95, 100))
        self.assertFalse(self.rule(353, 375)['also_meets_m190_bar_0.93'])                  # 0.9413: inside M192's bar, outside M190's
        self.assertTrue(self.rule(344, 375)['also_meets_m190_bar_0.93'])                   # 0.9173: the additive prediction

    def test_exact_bar_is_supported_and_just_over_is_not(self):
        self.assertTrue(Fraction(95, 100) == Fraction(s.MAX_RATIO))
        self.assertEqual(self.rule(95, 100, clears=(46, 46))['conditions']['ratio'], True)
        self.assertEqual(self.rule(96, 100)['conditions']['ratio'], False)

    def test_falsified(self):
        self.assertEqual(self.rule(375, 375)['verdict'], 'FALSIFIED')
        self.assertEqual(self.rule(400, 375)['verdict'], 'FALSIFIED')
        self.assertEqual(self.rule(300, 375, clears=(43, 46))['verdict'], 'FALSIFIED')
        self.assertEqual(self.rule(300, 375, clears=(44, 46))['verdict'], 'INDETERMINATE')   # D = -2: not falsified, D >= 0 missed

    def test_indeterminate_paths(self):
        self.assertEqual(self.rule(366, 375)['verdict'], 'INDETERMINATE')                    # ratio 0.976 > 0.95
        self.assertEqual(self.rule(344, 375, genuine=False)['verdict'], 'INDETERMINATE')
        self.assertEqual(self.rule(344, 375, replay=False)['verdict'], 'INDETERMINATE')
        per = {'48500': {s.MIX: 12, s.SAFE: 16}, '48600': {s.MIX: 16, s.SAFE: 16}, '48700': {s.MIX: 16, s.SAFE: 14}}
        r = self.rule(344, 375, per=per)
        self.assertFalse(r['guard_ok'])
        self.assertEqual(r['verdict'], 'INDETERMINATE')

    def test_bootstrap_is_m176s(self):
        p = self.pairs(344, 375)
        self.assertEqual(s.final_rule(p, {s.MIX: 46, s.SAFE: 46}, True, True, {str(q): {s.MIX: 15, s.SAFE: 15} for q in s.PARENTS})['bootstrap95'],
                         [float(x) for x in reversed(s.m176.bootstrap_upper(p))])


def ep(stage, sha, prefix='x', decisions=10):
    return {'ep': {'model_sha256': sha, 'decisions': decisions}, 'stage_record': {'stage': stage, 'cleared': True}, 'prefix': prefix}


class StageChecks(unittest.TestCase):
    def game(self, shas):
        return {'cand': s.cand(48600, s.MIX), 'lineage': 48600, 'eps': [ep(k, h) for k, h in enumerate(shas, 1)]}

    def test_wrong_stage_model_is_caught(self):
        mv, sf = s.committed_sha_of(48600, s.MOVE), s.committed_sha_of(48600, s.SAFE)
        side = s.side_of
        s.side_of = lambda x, w: []
        try:
            bad, per = s.check_mix_stages(self.game([mv] * 5 + [sf]))
            self.assertEqual(bad, [])
            self.assertEqual([r['child'] for r in per], [s.MOVE] * 5 + [s.SAFE])
            self.assertTrue(all(r['model_is_committed'] for r in per))
            bad, _ = s.check_mix_stages(self.game([mv] * 6))                              # MOVE also on Stage 6
            self.assertTrue(any('stage 6' in b for b in bad))
            bad, _ = s.check_mix_stages(self.game([sf] + [mv] * 4 + [sf]))                # SAFE on Stage 1
            self.assertTrue(any('stage 1' in b for b in bad))
            bad, _ = s.check_mix_stages(self.game(['0' * 64] * 5 + [sf]))
            self.assertEqual(len(bad), 5)
        finally:
            s.side_of = side

    def test_handover(self):
        def row(stage, **k):
            v = {c: 10 for c in s.CARRY}
            v.update(k)
            return {'stage': stage, 'decisions': 1, 'start': dict(v), 'end': dict(v), 'account': None}
        rows = [row(k) for k in range(1, 7)]
        bal = s.g61.balance
        s.g61.balance = lambda stages: {'failures': [], 'stage_changes': [{'from': 5, 'lives': 0}]}
        try:
            h = s.handover({'stages': rows})
            self.assertTrue(h['pass'])
            self.assertEqual(h['carried_into_stage_6']['lives'], 10)
            rows2 = [row(k) for k in range(1, 7)]
            rows2[5]['start']['lives'] = 3                                                 # a reset at the switch
            self.assertFalse(s.handover({'stages': rows2})['pass'])
            rows3 = [row(k) for k in range(1, 7)]
            rows3[5]['start']['deaths'] = 11                                               # a death that did not happen
            self.assertFalse(s.handover({'stages': rows3})['pass'])
            self.assertIsNone(s.handover({'stages': rows[:5]})['pass'])
            s.g61.balance = lambda stages: {'failures': ['stage change 5-6: gain not covered'], 'stage_changes': []}
            self.assertFalse(s.handover({'stages': rows})['pass'])
        finally:
            s.g61.balance = bal


class Wiring(unittest.TestCase):
    def test_names_are_bound_to_this_task(self):
        s.rebind(s.MIX)
        self.assertEqual((s.g61.TASK_ID, s.m176.TASK_ID), (s.TASK_ID, s.TASK_ID))
        self.assertEqual(s.g61.ALL_CANDS, [s.cand(p) for p in s.PARENTS])
        self.assertEqual(s.g61.stage_argv, s.stage_argv)
        self.assertEqual(s.g61.play_stage, s.play_stage)
        self.assertEqual(s.g61.ROWS, tuple(f's{k}l' for k in sorted(s.CAPS)))

    def test_as_m178_restores_m176(self):
        with s.as_m178():
            self.assertEqual(s.m176.TASK_ID, 'M178')                                       # M176's state as M178 left it (M190's _M176)
            self.assertEqual(s.m176.play_stage, s._M176['play_stage'])
        self.assertEqual(s.m176.TASK_ID, s.TASK_ID)
        self.assertEqual(s.m176.play_stage, s.play_stage)

    def test_as_move_answers_move_to_m190(self):
        keep = s.m190.who_of
        with s.as_move():
            self.assertEqual(s.m190.who_of(s.cand(48600, s.MIX)), s.MOVE)
            self.assertEqual(s.m190.who_of(s.cand(48600, s.MOVE)), s.MOVE)
        self.assertEqual(s.m190.who_of, keep)

    def test_evidence_and_jobs_are_this_task(self):
        self.assertEqual(s.OUT_DIR.name, 'm192_mix_stage_policy_20261223')
        self.assertEqual(sorted(s.JOBS.values()), ['m192-main-20261223', 'm192-rest-20261223'])
        self.assertEqual(s.m190.OUT_DIR.name, 'm190_move_whole_game_20261223')             # the pinned driver's own evidence is untouched

    def test_seed_blocks(self):
        self.assertEqual(s.SCAN_BLOCKS, ((190700, 190705),))
        self.assertTrue(all(43000 > hi or lo > 43099 for lo, hi in s.SCAN_BLOCKS))
        self.assertTrue(all(42152 > hi or lo > 42167 for lo, hi in s.SCAN_BLOCKS))

    def test_delivered_reads_committed_shards_only(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d) / s.JOBS['main'] / 'main-s0' / 'main' / 'mix' / 'games'
            root.mkdir(parents=True)
            (root / '48500_173192.json').write_text('{}')
            self.assertEqual(s.delivered('main', d), set())                                # no SHA256SUMS yet
            (root.parents[2] / 'SHA256SUMS').write_text('x  main/mix/games/48500_173192.json\n')
            self.assertEqual(s.delivered('main', d), {(48500, 173192)})


class Report(unittest.TestCase):
    def test_m190_report_is_manifest_checked(self):
        r = s.m190_report()
        self.assertEqual(r['verdict'], 'INDETERMINATE')
        self.assertEqual((r['lives_lost']['safe'], r['clears']['safe']), (362, 46))
        self.assertEqual(len(r['pairs']), 48)
        self.assertEqual(sum(int(v['lives_lost']) for k, v in r['by_stage'].items() if int(k) in s.MOVE_STAGES), 185)
        self.assertEqual(int(r['by_stage']['6']['lives_lost']), 177)

    def test_committed_m178_result_is_the_comparator(self):
        j = json.loads((s.M178_OUT / 'result.json').read_text())['per_difficulty']['l']
        self.assertEqual((j['lives_lost']['safe'], j['clears']['safe']), (375, 46))


if __name__ == '__main__':
    unittest.main()
