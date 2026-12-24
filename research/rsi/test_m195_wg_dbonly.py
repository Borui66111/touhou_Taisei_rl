"""Pure tests for M195 (m195_wg_dbonly.py); no simulator, no game.

Runs in its own process: importing the driver imports M194 (which rebinds M186's and M173's names) and restores M192's wiring afterwards, so this file must not
share a process with test_m192_mix_stage_policy.py or test_m194_hold_threshold.py (CI runs one test file per process)."""
import json
import pathlib
import sys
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
import m195_wg_dbonly as s  # noqa: E402

PRE = [{'kind': 'experiment_plan', 'intervention': 'M195 preregistration ...', 'event_id': 'T-1'}]
CP0_PASS = [{'kind': 'measurement', 'intervention': 'M195 CP0', 'status': 'succeeded', 'metrics': {'verdict': 'PASS'}, 'event_id': 'T-2'}]
CP0_MISS = [{'kind': 'measurement', 'intervention': 'M195 CP0', 'status': 'succeeded', 'metrics': {'verdict': 'MISS'}, 'event_id': 'T-2'}]


def A(**k):
    d = dict(arm=s.BOMB, dev=False, identity=False, check=False, stage=1, difficulty=4)
    d.update(k)
    return N(**d)


class Wiring(unittest.TestCase):
    def test_m192_wiring_survives_the_m194_import(self):
        self.assertEqual(s.m173.check_side_records.__module__, 'm173_stack_base')   # M173's own check, not M194's
        self.assertEqual(s.m173.TASK_ID, 'M173')                               # M194's import set 'M194' here; the restore put M173's own names back
        self.assertEqual(s.m173.cand.__module__, 'm173_stack_base')
        self.assertEqual(s.g61.TASK_ID, 'M195')
        self.assertEqual(s.g61.PREFIX, s.PREFIX[s.MIX])
        self.assertIs(s.g61.play_stage, s.play_stage)

    def test_switch_dict_is_hold1_off_everywhere(self):
        for k in sorted(s.CAPS):
            self.assertEqual(s.switches(k), dict(s.m176.STACK, hold1=False))
            self.assertIs(s.switches(k)['hold1'], False)
        self.assertEqual(s.g61.switches(1), s.switches())
        self.assertEqual({k: v for k, v in s.switches().items() if k != 'hold1'}, {k: v for k, v in s.m176.STACK.items() if k != 'hold1'})

    def test_rebind_keeps_the_switch_dict(self):
        s.rebind(s.MIX)
        self.assertIs(s.g61.switches(3)['hold1'], False)
        with s.as_m192():                                                      # M192's own names (hold1 on) while its committed games are loaded
            self.assertIs(s.g61.switches(3)['hold1'], True)
            self.assertEqual(s.g61.PREFIX, 'm192_mix6_of_')
        self.assertIs(s.g61.switches(3)['hold1'], False)
        self.assertEqual(s.g61.PREFIX, s.PREFIX[s.MIX])

    def test_thresholds_are_m194s(self):
        self.assertEqual(s.ARM_OF, {s.MIX: 'dbonly', s.IDWG: 'id'})
        self.assertIsNone(s.threshold_of(s.MIX))
        self.assertEqual(s.threshold_of(s.IDWG), 1)
        self.assertTrue(s.m194.hold_n(s.threshold_of(s.MIX), True, 5))         # cancel every alive request
        self.assertFalse(s.m194.hold_n(s.threshold_of(s.MIX), False, 5))       # never while not alive
        self.assertTrue(s.m194.hold_n(s.threshold_of(s.IDWG), True, 1))        # = M152's HOLD1
        self.assertFalse(s.m194.hold_n(s.threshold_of(s.IDWG), True, 2))


class Switch(unittest.TestCase):
    def test_children_are_m192s_for_both_arms(self):
        for w in (s.MIX, s.IDWG):
            self.assertEqual([s.child_of(w, k) for k in sorted(s.CAPS)], [s.MOVE] * 5 + [s.SAFE])
        self.assertEqual(s.child_of(s.SAFE, 1), s.SAFE)

    def test_committed_sha_answers_for_the_stage_being_played_for_both_arms(self):
        """M192's own version returns committed_sha_of(p, who) for any arm that is not MIX, which made the pinned episode gate refuse the identity game at the
        Stage 6 switch (it compares the model's path AND its committed sha, both for the stage being played)."""
        keep = s.m192._STAGE['k']
        try:
            for w in (s.MIX, s.IDWG):
                c = s.cand(48500, w)
                for k in sorted(s.CAPS):
                    s.m192._STAGE['k'] = k
                    want = s.committed_sha_of(48500, s.MOVE if k <= 5 else s.SAFE)
                    self.assertEqual(s.committed_model_sha(c), want)
                    self.assertEqual(pathlib.Path(s.m192.model_path(c)), s.model_path_of(48500, s.MOVE if k <= 5 else s.SAFE))
                s.m192._STAGE['k'] = None                                      # the parent's loaders: either committed sha of the lineage
                self.assertEqual(s.committed_model_sha(c), s.committed_sha_of(48500, s.SAFE))
                self.assertEqual(s.committed_model_sha(c), s.committed_sha_of(48500, s.MOVE))
        finally:
            s.m192._STAGE['k'] = keep

    def test_the_rebound_name_is_the_one_the_pinned_gate_reads(self):
        import m112_b89_combo as m112
        self.assertIs(m112.committed_model_sha, s.committed_model_sha)
        self.assertIs(s.m176.committed_model_sha, s.committed_model_sha)

    def test_models_per_stage(self):
        for k in sorted(s.CAPS):
            want = s.model_path_of(48500, s.MOVE if k <= 5 else s.SAFE)
            self.assertEqual(pathlib.Path(s.stage_argv(N(library='l', resource_path='r'), 48500, k, 4, 0, 'x', None)[8]), want)


class Seeds(unittest.TestCase):
    def test_counted_games_need_the_preregistration(self):
        a = A(cand=s.cand(48500, s.MIX), stage=3, seed=173194)
        self.assertFalse(s.seed_allowed(a, []))
        self.assertTrue(s.seed_allowed(a, PRE))

    def test_only_this_tasks_arms_and_lunatic_game_starts(self):
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.SAFE), stage=3, seed=173194), PRE))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MOVE), stage=3, seed=173194), PRE))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MIX), stage=3, difficulty=3, seed=173194), PRE))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MIX), stage=3, seed=173195), PRE))
        self.assertTrue(s.seed_allowed(A(cand=s.cand(48700, s.MIX), stage=6, seed=173287), PRE))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48700, s.MIX), stage=1, seed=173288), PRE))

    def test_identity_is_the_committed_m192_game_only(self):
        d, p, first = s.ID_GAME
        self.assertTrue(s.seed_allowed(A(cand=s.cand(p, s.IDWG), identity=True, stage=1, seed=first), []))
        self.assertTrue(s.seed_allowed(A(cand=s.cand(p, s.IDWG), identity=True, stage=6, seed=first + 5), []))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(p, s.IDWG), identity=True, check=True, stage=1, seed=first), []))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48600, s.IDWG), identity=True, stage=1, seed=first), []))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(p, s.IDWG), stage=1, seed=first), PRE))          # the identity arm never plays a counted game
        self.assertFalse(s.seed_allowed(A(cand=s.cand(p, s.MIX), identity=True, stage=1, seed=first), PRE))

    def test_pipeline_only_with_check(self):
        self.assertTrue(s.seed_allowed(A(cand=s.cand(s.P0, s.MIX), check=True, stage=1, seed=s.PIPE_FIRST['l']), []))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MIX), check=True, stage=1, seed=s.PIPE_FIRST['l']), []))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(s.P0, s.MIX), check=True, stage=1, seed=s.PIPE_FIRST['l'] + 1), []))

    def test_no_dev_and_no_sealed_seed(self):
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MIX), stage=1, seed=43000), PRE))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MIX), stage=1, seed=42152), PRE))
        self.assertFalse(s.seed_allowed(A(cand=s.cand(48500, s.MIX), dev=True, stage=1, seed=173194), PRE))
        for lo, hi in s.SCAN_BLOCKS:
            self.assertTrue(all(x not in range(42152, 42168) and x not in range(43000, 43100) for x in range(lo, hi + 1)))


class Phases(unittest.TestCase):
    def test_cp0_is_the_first_eight_starts_of_each_lineage(self):
        cp0, cp1 = s.phase_games('cp0'), s.phase_games('cp1')
        self.assertEqual((len(cp0), len(cp1)), (24, 24))
        self.assertEqual(sorted(cp0 + cp1), sorted(s.queue()))
        for p in s.PARENTS:
            self.assertEqual(sorted(x for q, x in cp0 if q == p), s.FIRST['l'][:8])
            self.assertEqual(sorted(x for q, x in cp1 if q == p), s.FIRST['l'][8:])
        self.assertEqual(len(set(cp0) & set(cp1)), 0)

    def test_one_game_per_shard(self):
        self.assertEqual(s.shard_games('cp0', 0), [s.phase_games('cp0')[0]])
        self.assertEqual(s.shard_games('cp1', 23), [s.phase_games('cp1')[23]])
        for ph in ('cp0', 'cp1'):
            self.assertEqual([s.shard_games(ph, i)[0] for i in range(24)], s.phase_games(ph))
            with self.assertRaises(ValueError):
                s.shard_games(ph, 24)

    def test_rest_shards_are_the_missing_games(self):
        have = set(s.phase_games('cp0')[:23])
        self.assertEqual(s.shard_games('rest0', 0, have), [s.phase_games('cp0')[23]])
        with self.assertRaises(ValueError):
            s.shard_games('rest0', 1, have)

    def test_budget_arithmetic(self):
        r = s.fits(450_000)
        self.assertEqual(r['total_if_all_stop'], 450_000 + 48 * s.GAME_WORST + s.GAME_WORST)
        self.assertTrue(r['ok'] and r['total_if_all_stop'] <= 8_000_000)
        self.assertFalse(s.fits(700_000)['ok'])
        self.assertEqual(s.GAME_WORST, 150_090)
        self.assertTrue(s.phase_fits('cp0', 2_520_000)['ok'])
        self.assertFalse(s.phase_fits('cp0', 2_700_001)['ok'])

    def test_cp1_gate_reads_the_first_cp0_event_only(self):
        self.assertFalse(s.cp0_passed([]))
        self.assertTrue(s.cp0_passed(CP0_PASS))
        self.assertFalse(s.cp0_passed(CP0_MISS))
        self.assertFalse(s.cp0_passed(CP0_MISS + CP0_PASS))
        self.assertFalse(s.cp0_passed([{**CP0_PASS[0], 'status': 'failed'}]))


class Rules(unittest.TestCase):
    def test_cp0_rule(self):
        good = [(3, 4)] * 24
        r = s.cp0_rule(good, {s.MIX: 24, 'comparator': 24}, True)
        self.assertEqual((r['verdict'], r['ratio']), ('PASS', Fraction(3, 4)))
        self.assertEqual(s.cp0_rule([(97, 100)] * 24, {s.MIX: 24, 'comparator': 24}, True)['verdict'], 'PASS')     # exactly the bar
        self.assertEqual(s.cp0_rule([(971, 1000)] * 24, {s.MIX: 24, 'comparator': 24}, True)['verdict'], 'MISS')
        self.assertEqual(s.cp0_rule(good, {s.MIX: 23, 'comparator': 24}, True)['verdict'], 'MISS')                 # a clear lost
        self.assertEqual(s.cp0_rule(good, {s.MIX: 24, 'comparator': 24}, False)['verdict'], 'MISS')                # integrity
        self.assertEqual(s.cp0_rule(good[:23], {s.MIX: 24, 'comparator': 24}, True)['verdict'], 'MISS')            # not 24 pairs

    def test_final_rule_supported(self):
        pairs = [(6, 7)] * 48
        per = {str(p): {s.MIX: 16, 'comparator': 16} for p in s.PARENTS}
        r = s.final_rule(pairs, {s.MIX: 48, 'comparator': 48}, True, True, per, True, True)
        self.assertEqual(r['verdict'], 'SUPPORTED')
        self.assertLess(r['bootstrap95'][1], 1.0)
        self.assertTrue(r['conditions']['guard_gate'] and r['conditions']['handover_gate'])

    def test_final_rule_each_gate_can_fail(self):
        pairs = [(6, 7)] * 48
        per = {str(p): {s.MIX: 16, 'comparator': 16} for p in s.PARENTS}
        ok = dict(pairs=pairs, clears={s.MIX: 48, 'comparator': 48}, all_genuine=True, replays_ok=True, per_lineage=per, handover_ok=True, guard_ok=True)
        self.assertEqual(s.final_rule(**{**ok, 'all_genuine': False})['verdict'], 'INDETERMINATE')
        self.assertEqual(s.final_rule(**{**ok, 'replays_ok': False})['verdict'], 'INDETERMINATE')
        self.assertEqual(s.final_rule(**{**ok, 'handover_ok': False})['verdict'], 'INDETERMINATE')
        self.assertEqual(s.final_rule(**{**ok, 'guard_ok': False})['verdict'], 'INDETERMINATE')
        self.assertEqual(s.final_rule(**{**ok, 'pairs': [(94, 100)] * 48})['verdict'], 'INDETERMINATE')            # ratio above 0.93
        self.assertEqual(s.final_rule(**{**ok, 'pairs': [(93, 100)] * 48})['verdict'], 'SUPPORTED')                # exactly the bar
        lin = {str(p): {s.MIX: 16 - (p == 48700) * 2, 'comparator': 16} for p in s.PARENTS}
        self.assertEqual(s.final_rule(**{**ok, 'per_lineage': lin, 'clears': {s.MIX: 46, 'comparator': 48}})['verdict'], 'FALSIFIED')   # D = -2
        lin1 = {str(p): {s.MIX: 16 - (p == 48700), 'comparator': 16} for p in s.PARENTS}
        r = s.final_rule(**{**ok, 'per_lineage': lin1, 'clears': {s.MIX: 47, 'comparator': 48}})
        self.assertEqual(r['verdict'], 'INDETERMINATE')                                                           # D = -1 -> the supervisor rules
        self.assertEqual(r['guard_lineage_D'][str(48700)], -1)

    def test_final_rule_falsified(self):
        per = {str(p): {s.MIX: 16, 'comparator': 16} for p in s.PARENTS}
        self.assertEqual(s.final_rule([(7, 7)] * 48, {s.MIX: 48, 'comparator': 48}, True, True, per, True, True)['verdict'], 'FALSIFIED')
        self.assertEqual(s.final_rule([(8, 7)] * 48, {s.MIX: 48, 'comparator': 48}, True, True, per, True, True)['verdict'], 'FALSIFIED')

    def test_bootstrap_is_m176s(self):
        pairs = [(6, 7)] * 48
        self.assertEqual(s.final_rule(pairs, {s.MIX: 48, 'comparator': 48}, True, True,
                                      {str(p): {s.MIX: 16, 'comparator': 16} for p in s.PARENTS}, True, True)['bootstrap95'],
                         [float(x) for x in reversed(s.m176.bootstrap_upper(pairs))])

    def test_the_gating_and_reporting_lists_are_explicit(self):
        self.assertTrue(all(isinstance(x, str) for x in s.GATING + s.REPORTING + s.CP0_GATING))
        r = s.final_rule([(6, 7)] * 48, {s.MIX: 48, 'comparator': 48}, True, True,
                         {str(p): {s.MIX: 16, 'comparator': 16} for p in s.PARENTS}, True, True)
        self.assertEqual(r['gating_checks'], list(s.GATING))
        self.assertEqual(r['reporting_checks'], list(s.REPORTING))
        self.assertEqual(len(r['conditions']), 9)


def _hand(fell=None, exact=None, bal=None, bombs=(1, 1)):
    g = {'lineage': 48500, 'first_seed': 173192,
         'stages': [{'stage': k, 'row': f's{k}l', 'seed': 173191 + k, 'cleared': True,
                     'start': {q: 0 for q in s.m192.CARRY}, 'end': {q: 0 for q in s.m192.CARRY}} for k in range(1, 7)]}
    a, b = g['stages'][4]['end'], g['stages'][5]['start']
    a['bombs'], b['bombs'] = bombs
    for q, (x, y) in (fell or {}).items():
        a[q], b[q] = x, y
    for q, (x, y) in (exact or {}).items():
        a[q], b[q] = x, y
    return g, bal or []


class Handover(unittest.TestCase):
    def _gate(self, **k):
        g, bal = _hand(**k)
        old = s.g61.balance
        s.g61.balance = lambda rows: {'failures': bal, 'stage_changes': [{'from': 5}]}
        try:
            return s.handover(g)
        finally:
            s.g61.balance = old

    def test_clean(self):
        self.assertTrue(self._gate()['gate']['pass'])

    def test_lives_bombs_fragments_may_never_fall(self):
        for q in ('lives', 'bombs', 'life_fragments'):
            r = self._gate(fell={q: (3, 2)})
            self.assertFalse(r['gate']['pass'])
            self.assertIn(q, r['gate']['violations'][0])

    def test_fragment_to_bomb_conversion_is_a_gain(self):
        self.assertTrue(self._gate(fell={'bomb_fragments': (400, 0)}, bombs=(1, 2))['gate']['pass'])
        self.assertFalse(self._gate(fell={'bomb_fragments': (400, 0)}, bombs=(1, 1))['gate']['pass'])
        self.assertFalse(self._gate(fell={'bomb_fragments': (300, 100)}, bombs=(1, 2))['gate']['pass'])

    def test_deaths_and_bombs_used_must_carry_exactly_and_balance_must_be_clean(self):
        self.assertFalse(self._gate(exact={'deaths': (3, 2)})['gate']['pass'])
        self.assertFalse(self._gate(exact={'bombs_used': (13, 14)})['gate']['pass'])
        self.assertFalse(self._gate(bal=['x'])['gate']['pass'])

    def test_stored_power_is_report_only(self):
        r = self._gate(fell={'stored_power': (300, 200)})
        self.assertTrue(r['gate']['pass'])
        self.assertIn('stored_power', r['reported_falls'])


def _ep(stage, decisions=100, requests=(), learned=(), bombs=(), prefix='x'):
    return {'prefix': prefix, 'stage_record': {'stage': stage, 'cleared': True},
            'ep': {'decisions': decisions}, 'bomb': {'requests': [[i] for i in requests], 'bombs': list(bombs)},
            'learned': {'learned_bomb_decisions': list(learned)}}


class Guard(unittest.TestCase):
    """check_hold_stages over records written by hand (the driver's gate; M194's own check_hold2 is pinned and tested there)."""

    def _write(self, tmp, stage, rec, pinned):
        pre = pathlib.Path(tmp) / f's{stage}'
        pathlib.Path(f'{pre}.hold2.json').write_text(json.dumps(rec))
        pathlib.Path(f'{pre}.hold.json').write_text(json.dumps(pinned))
        return str(pre)

    def _game(self, tmp, cancel_all=True, threshold=None, not_alive_cancelled=False):
        eps = []
        for k in range(1, 7):
            reqs = [10 * k, 10 * k + 1]
            can = list(reqs) if cancel_all else reqs[:1]
            rec = {'arm': 'dbonly', 'threshold': threshold, 'decisions': 100,
                   'alive_requests': [[i, 'rule', 3, 0, 0, 0] for i in reqs], 'cancelled': list(can),
                   'not_alive_requests': [[can[0], None]] if not_alive_cancelled else [[999, None]]}
            pinned = {'arm': s.m152.REF, 'decisions': 100, 'cancelled': [],
                      'alive_requests': [[i, 'rule', 3] for i in reqs if i not in can]}
            pre = self._write(tmp, k, rec, pinned)
            eps.append(_ep(k, requests=reqs, bombs=[{'step': i, 'alive': [1]} for i in reqs if i not in can], prefix=pre))
        return {'lineage': 48500, 'first_seed': 173192, 'eps': eps}

    def test_dbonly_game_passes_and_names_both_children(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            bad, per = s.check_hold_stages(self._game(tmp), s.MIX)
            self.assertEqual(bad, [])
            self.assertEqual([r['stage'] for r in per], list(range(1, 7)))
            self.assertEqual([r['child'] for r in per], [s.MOVE] * 5 + [s.SAFE])
            self.assertTrue(all(r['threshold'] is None and r['alive_requests'] == r['cancelled'] == 2 for r in per))
            self.assertTrue(all(r['pinned_arm'] == s.m152.REF and r['pinned_cancelled'] == 0 for r in per))
            self.assertEqual(sum(r['bombs_executed_while_alive'] for r in per), 0)

    def test_a_surviving_alive_request_fails_the_gate(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            bad, _ = s.check_hold_stages(self._game(tmp, cancel_all=False), s.MIX)
            self.assertTrue(any('not every alive request was cancelled' in x for x in bad))

    def test_a_wrong_threshold_fails_the_gate(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            bad, _ = s.check_hold_stages(self._game(tmp, threshold=1), s.MIX)
            self.assertTrue(any('threshold' in x for x in bad))

    def test_a_cancellation_while_not_alive_fails_the_gate(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            bad, _ = s.check_hold_stages(self._game(tmp, not_alive_cancelled=True), s.MIX)
            self.assertTrue(bad)

    def test_a_missing_record_fails_the_gate(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            g = self._game(tmp)
            pathlib.Path(f"{g['eps'][2]['prefix']}.hold2.json").unlink()
            bad, _ = s.check_hold_stages(g, s.MIX)
            self.assertTrue(any('no threshold-guard record' in x for x in bad))


class Reports(unittest.TestCase):
    def test_hold_report_counts_cancellations_and_bombs_held(self):
        g = {'per_stage_hold': [{'stage': k, 'child': s.child_of(s.MIX, k), 'alive_requests': 2, 'cancelled': 2, 'not_alive_requests': 1,
                                 'bombs_executed_while_alive': 0, 'cancelled_by_stock': {'3': 2}} for k in range(1, 7)],
             'stages': [{'stage': k, 'end': {'bombs': k}} for k in range(1, 7)]}
        r = s.hold_report([g, g])
        self.assertEqual(r['total_cancelled'], 24)
        self.assertEqual(r['cancelled_by_stock'], {'3': 24})
        self.assertEqual(r['bombs_held']['at_the_end'], [6, 6])
        self.assertEqual(r['bombs_held']['at_stage_change']['5->6'], {'games': 2, 'bombs': 10})

    def test_per_1000_alive_uses_m161s_own_game_map(self):
        games = [{'eps': [_ep(k) | {'ep': {'report': {'alive_frames': 1000}}} for k in range(1, 7)]}]
        rep = {'map': {'stages': {str(k): {'hits': 2, 'real_losses': 1, 'saved_by_death_bomb': 1, 'proactive_bombs': 3,
                                           'hits_by_killer': {'laser': 1, 'bullet': 1}, 'mean_start_bombs': 2.0} for k in range(1, 7)}}}
        r = s.per_1000_alive(games, rep)
        self.assertEqual(r['total']['alive_frames'], 6000)
        self.assertEqual(r['total']['hits'], 12)
        self.assertEqual(r['total']['laser_hits'], 6)
        self.assertEqual(r['per_stage']['1']['hits_per_1000_alive'], 2.0)
        self.assertEqual(r['per_stage']['1']['death_bombs_per_hit'], 0.5)
        self.assertEqual(r['total']['lives_lost_per_1000_alive'], 1.0)


class Comparator(unittest.TestCase):
    def test_the_comparator_is_m192s_committed_result(self):
        r = s.m192_result()
        self.assertEqual(r['verdict'], 'SUPPORTED')
        self.assertEqual(r['lives_lost'][s.MIX], 339)
        self.assertEqual(r['clears'][s.MIX], 48)
        self.assertEqual(sorted(int(k) for k in r['by_stage']), list(range(1, 7)))

    def test_the_default_comparator_order_is_the_queue_not_the_plain_order(self):
        """compute() zips `mine` (queue order) against the comparator, so the default order must BE queue().

        M192's queue rotates the lineage order every four seed groups; the plain seed-major x parent list is the
        same 48 starts in a different order from index 12 on, which raised 'unpaired games' at the final phase on
        2026-12-25 (CP0 passed because it names its own subset)."""
        plain = [(p, x) for x in s.FIRST[s.DIFF] for p in s.PARENTS]
        self.assertEqual(sorted(plain), sorted(s.queue()))
        self.assertNotEqual(plain, s.queue())
        self.assertEqual(plain[:12], s.queue()[:12])
        self.assertEqual(s.reference_order(), s.queue())
        self.assertEqual(len(s.reference_order()), 48)

    def test_the_comparator_games_are_m192s_own_48_starts(self):
        res = json.loads((s.M192_OUT / 'result.json').read_text())
        self.assertEqual(sorted(res['where']), sorted(f'{p}_{x}' for x in s.FIRST['l'] for p in s.PARENTS))
        self.assertEqual(len(res['where']), 48)


if __name__ == '__main__':
    unittest.main()
