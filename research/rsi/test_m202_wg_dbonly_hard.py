"""Pure tests for M202 (m202_wg_dbonly_hard.py); no simulator, no game, no counted decision.

What they are for: M202 is a THIN driver that puts its own constants and five names over two pinned task modules (m195_wg_dbonly.py for the arm,
m192b_mix_hard.py for the HARD composition and the comparator's identity), so almost everything that could go wrong is a WIRING error -- the Lunatic panel
left in place, the comparator loaded with the wrong candidate prefix, M192b's own names left on M192's module after the comparator is read, or the bars of one
task read with the other's constants. Every test below is one of those.

Runs in its own process: importing the driver imports M195 (which imports M194, which rebinds M186's and M173's names) and M192b (which rebinds M192's names to
Hard), so this file must not share a process with test_m195_wg_dbonly.py, test_m192b_mix_hard.py, test_m192_mix_stage_policy.py or
test_m194_hold_threshold.py (CI runs one test file per process)."""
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
import m202_wg_dbonly_hard as s  # noqa: E402

PRE = [{'kind': 'experiment_plan', 'intervention': 'M202 preregistration ...', 'event_id': 'T-1'}]
CP0_PASS = [{'kind': 'measurement', 'intervention': 'M202 CP0', 'status': 'succeeded', 'metrics': {'verdict': 'PASS'}, 'event_id': 'T-2'}]
CP0_MISS = [{'kind': 'measurement', 'intervention': 'M202 CP0', 'status': 'succeeded', 'metrics': {'verdict': 'MISS'}, 'event_id': 'T-2'}]
HARD = 3


def A(**k):
    d = dict(arm=s.BOMB, dev=False, identity=False, check=False, stage=1, difficulty=HARD)
    d.update(k)
    return N(**d)


class Wiring(unittest.TestCase):
    def test_this_tasks_names_are_the_ones_the_pinned_chain_reads(self):
        self.assertEqual(s.m192.TASK_ID, 'M202')
        self.assertEqual(s.g61.TASK_ID, 'M202')
        self.assertEqual(s.g61.PREFIX, s.PREFIX[s.MIX])
        self.assertEqual(s.PREFIX[s.MIX], 'm202_wgdbh_of_')
        self.assertIs(s.g61.play_stage, s.m195.play_stage)                     # the guard is installed per stage by M195's own play_stage
        self.assertEqual(s.m195.OUT_DIR, s.OUT_DIR)
        self.assertEqual(s.m195.TASK_ID, 'M202')

    def test_m173_and_m192_wiring_survive_the_m194_and_m192b_imports(self):
        self.assertEqual(s.m173.TASK_ID, 'M173')                               # M194's import set 'M194' here; M195's restore put M173's own names back
        self.assertEqual(s.m173.check_side_records.__module__, 'm173_stack_base')
        self.assertEqual(s.m173.cand.__module__, 'm173_stack_base')
        self.assertEqual(s.m192.handover, s.m192b._M192_HANDOVER)              # M192's RAW record (M192b put its gated version here; the gate is M202's)

    def test_the_whole_game_runs_on_hard(self):
        self.assertEqual((s.DIFF, s.DIFFS), ('h', {'h': HARD}))
        self.assertEqual(s.m192.DIFF, 'h')
        self.assertEqual(s.m195.DIFF, 'h')
        self.assertEqual(len(s.FIRST['h']), 16)
        self.assertEqual((s.FIRST['h'][0], s.FIRST['h'][-1]), (173096, 173186))
        self.assertEqual(s.FIRST['h'], list(range(173096, 173192, 6)))         # M178's / M192b's Hard starts, six consecutive seeds per game
        self.assertNotIn('l', s.DIFFS)                                         # the Lunatic panel is gone, not merely unused

    def test_the_pinned_hold_layer_is_ref_and_the_guard_does_the_cancelling(self):
        for k in sorted(s.CAPS):
            self.assertEqual(s.switches(k), dict(s.m176.STACK, hold1=False))
            self.assertIs(s.switches(k)['hold1'], False)
        self.assertIs(s.g61.switches(1)['hold1'], False)

    def test_thresholds_are_m194s(self):
        self.assertEqual(s.ARM_OF, {s.MIX: 'dbonly', s.IDWG: 'id'})
        self.assertIsNone(s.threshold_of(s.MIX))
        self.assertEqual(s.threshold_of(s.IDWG), 1)
        self.assertTrue(s.m194.hold_n(s.threshold_of(s.MIX), True, 5))         # cancel every alive request
        self.assertFalse(s.m194.hold_n(s.threshold_of(s.MIX), False, 5))       # never while not alive
        self.assertTrue(s.m194.hold_n(s.threshold_of(s.IDWG), True, 1))        # = M152's HOLD1, which is what M192b itself played
        self.assertFalse(s.m194.hold_n(s.threshold_of(s.IDWG), True, 2))

    def test_jobs_and_folders_are_this_tasks_own(self):
        self.assertEqual(sorted(s.JOBS), ['cp0', 'cp1', 'rest0', 'rest1'])
        self.assertTrue(all(v.startswith('m202-') and v.endswith('-20261225') for v in s.JOBS.values()))
        self.assertEqual(s.OUT_DIR.name, 'm202_wg_dbonly_hard_20261225')
        self.assertTrue(all(v.endswith('/wgdbh') for v in s.CP.values()))


class Comparator(unittest.TestCase):
    """The comparator is M192b's OWN committed MIX Hard games. These tests check the identity and the name restoration, not the game files."""

    def test_as_m192b_restores_m192bs_own_names_and_puts_this_tasks_back(self):
        before = (s.g61.TASK_ID, s.g61.PREFIX, s.m192.EV, s.m192.OUT_DIR, s.switches(1)['hold1'])
        with s.as_m192b():
            self.assertEqual(s.g61.TASK_ID, 'M192b')
            self.assertEqual(s.g61.PREFIX, 'm192b_mix6_of_')
            self.assertEqual(sorted(s.m192.EV), ['main', 'rest'])              # M192b's own phases, not this task's cp0 / cp1
            self.assertEqual(s.m192.EV['main'], 'cp1/mix')
            self.assertEqual(s.m192.OUT_DIR.name, 'm192b_mix_hard_20261224')
            self.assertIs(s.g61.switches(1)['hold1'], True)                    # its games were played with the pinned HOLD1 layer on
        self.assertEqual((s.g61.TASK_ID, s.g61.PREFIX, s.m192.EV, s.m192.OUT_DIR, s.switches(1)['hold1']), before)
        self.assertEqual(s.g61.PREFIX, 'm202_wgdbh_of_')

    def test_the_comparator_is_m192bs_committed_mix_hard_arm(self):
        self.assertEqual(s.M192B_OUT.name, 'm192b_mix_hard_20261224')
        self.assertEqual(s.M192B_PREFIX, 'm192b_mix6_of_')
        self.assertEqual(s.m195.M192_OUT, s.M192B_OUT)                         # M195's own loader reads M192b's folder, not M192's
        r = s.m192b_result()
        self.assertEqual((r['lives_lost'][s.MIX], r['clears'][s.MIX]), (248, 48))
        self.assertEqual(r['verdict'], 'INDETERMINATE')                        # its own verdict against SAFE Hard; not re-derived here
        self.assertAlmostEqual(r['ratio_v_safe'], 248 / 269, places=9)

    def test_the_reference_order_is_the_queue_so_pairs_are_the_same_starts(self):
        self.assertEqual(list(s.reference_order()), list(s.queue()))
        self.assertEqual(len(s.queue()), 48)
        self.assertEqual(sorted(s.queue()), sorted((p, x) for x in s.FIRST['h'] for p in s.PARENTS))

    def test_the_comparator_is_never_replayed(self):
        src = pathlib.Path(s.__file__).read_text()
        self.assertIn('NEVER replayed', src)
        self.assertNotIn("'replay', '--library', a.game_library, '--resource-path', a.game_resource_path, '--game', str(ref", src)


class Switch(unittest.TestCase):
    def test_children_are_m192s_for_both_arms(self):
        for w in (s.MIX, s.IDWG):
            self.assertEqual([s.m195.child_of(w, k) for k in sorted(s.CAPS)], [s.MOVE] * 5 + [s.SAFE])
        self.assertEqual(s.MOVE_STAGES, (1, 2, 3, 4, 5))
        self.assertEqual(s.SAFE_STAGES, (6,))

    def test_committed_sha_answers_for_the_stage_being_played_for_both_arms(self):
        keep = s.m192._STAGE['k']
        try:
            for w in (s.MIX, s.IDWG):
                c = s.cand(48500, w)
                for k in sorted(s.CAPS):
                    s.m192._STAGE['k'] = k
                    want = s.committed_sha_of(48500, s.MOVE if k <= 5 else s.SAFE)
                    self.assertEqual(s.m195.committed_model_sha(c), want)
                    self.assertEqual(pathlib.Path(s.m192.model_path(c)), s.model_path_of(48500, s.MOVE if k <= 5 else s.SAFE))
        finally:
            s.m192._STAGE['k'] = keep

    def test_models_per_stage_on_hard(self):
        for k in sorted(s.CAPS):
            want = s.model_path_of(48500, s.MOVE if k <= 5 else s.SAFE)
            self.assertEqual(pathlib.Path(s.m192.stage_argv(N(library='l', resource_path='r'), 48500, k, HARD, 0, 'x', None)[8]), want)


class Seeds(unittest.TestCase):
    def test_counted_games_need_the_preregistration(self):
        a = A(cand=s.cand(48500, s.MIX), stage=3, seed=173098)
        self.assertFalse(s.m195.seed_allowed(a, []))
        self.assertTrue(s.m195.seed_allowed(a, PRE))

    def test_only_this_tasks_arm_and_hard_game_starts(self):
        self.assertFalse(s.m195.seed_allowed(A(cand=s.cand(48500, s.SAFE), stage=3, seed=173098), PRE))
        self.assertFalse(s.m195.seed_allowed(A(cand=s.cand(48500, s.MOVE), stage=3, seed=173098), PRE))
        self.assertFalse(s.m195.seed_allowed(A(cand=s.cand(48500, s.MIX), stage=3, difficulty=4, seed=173098), PRE))   # Lunatic is refused
        self.assertFalse(s.m195.seed_allowed(A(cand=s.cand(48500, s.MIX), stage=3, seed=173194), PRE))                 # M192's Lunatic panel is refused
        self.assertTrue(s.m195.seed_allowed(A(cand=s.cand(48700, s.MIX), stage=6, seed=173191), PRE))
        self.assertFalse(s.m195.seed_allowed(A(cand=s.cand(48700, s.MIX), stage=1, seed=173192), PRE))

    def test_identity_is_the_committed_m192b_game_only(self):
        d, p, first = s.ID_GAME
        self.assertEqual((d, p, first), ('h', 48500, 173096))
        self.assertTrue(s.m195.seed_allowed(A(cand=s.cand(p, s.IDWG), identity=True, stage=1, seed=first), []))
        self.assertTrue(s.m195.seed_allowed(A(cand=s.cand(p, s.IDWG), identity=True, stage=6, seed=first + 5), []))
        self.assertFalse(s.m195.seed_allowed(A(cand=s.cand(48600, s.IDWG), identity=True, stage=1, seed=first), []))
        self.assertFalse(s.m195.seed_allowed(A(cand=s.cand(p, s.IDWG), stage=1, seed=first), PRE))                     # never a counted game
        self.assertFalse(s.m195.seed_allowed(A(cand=s.cand(p, s.MIX), identity=True, stage=1, seed=first), PRE))

    def test_pipeline_only_with_check_and_on_this_lanes_block(self):
        self.assertEqual(s.PIPE_FIRST['h'], 187768)
        self.assertTrue(s.m195.seed_allowed(A(cand=s.cand(s.P0, s.MIX), check=True, stage=1, seed=187768), []))
        self.assertFalse(s.m195.seed_allowed(A(cand=s.cand(48500, s.MIX), check=True, stage=1, seed=187768), []))
        self.assertFalse(s.m195.seed_allowed(A(cand=s.cand(s.P0, s.MIX), check=True, stage=1, seed=187769), []))

    def test_no_dev_and_no_sealed_seed(self):
        self.assertFalse(s.m195.seed_allowed(A(cand=s.cand(48500, s.MIX), stage=1, seed=43000), PRE))
        self.assertFalse(s.m195.seed_allowed(A(cand=s.cand(48500, s.MIX), stage=1, seed=42152), PRE))
        self.assertFalse(s.m195.seed_allowed(A(cand=s.cand(48500, s.MIX), dev=True, stage=1, seed=173098), PRE))
        for lo, hi in s.SCAN_BLOCKS:
            self.assertTrue(all(x not in range(42152, 42168) and x not in range(43000, 43100) for x in range(lo, hi + 1)))

    def test_the_pipeline_block_is_lane_bs_and_does_not_touch_lane_as(self):
        self.assertEqual(s.SCAN_BLOCKS, ((187768, 187773),))
        lo, hi = s.LANE
        self.assertTrue(lo <= 187768 and 187773 <= hi)                         # inside lane B's own range
        for a, b in s.USED:                                                    # the claimed ranges must not overlap this task's block
            self.assertFalse(a <= 187773 and 187768 <= b)
        self.assertTrue(any(a <= 190724 <= b for a, b in s.USED) or not (s.LANE[0] <= 190724 <= s.LANE[1]))   # lane A's M199 block is not ours


class Phases(unittest.TestCase):
    def test_cp0_is_the_first_eight_starts_of_each_lineage(self):
        cp0, cp1 = s.phase_games('cp0'), s.phase_games('cp1')
        self.assertEqual((len(cp0), len(cp1)), (24, 24))
        self.assertEqual(sorted(cp0 + cp1), sorted(s.queue()))
        for p in s.PARENTS:
            self.assertEqual(sorted(x for q, x in cp0 if q == p), s.FIRST['h'][:8])
            self.assertEqual(sorted(x for q, x in cp1 if q == p), s.FIRST['h'][8:])
        self.assertEqual(len(set(cp0) & set(cp1)), 0)

    def test_one_game_per_shard(self):
        for ph in ('cp0', 'cp1'):
            self.assertEqual([s.shard_games(ph, i)[0] for i in range(24)], s.phase_games(ph))
            with self.assertRaises(ValueError):
                s.shard_games(ph, 24)

    def test_rest_shards_are_the_missing_games(self):
        have = set(s.phase_games('cp0')[:23])
        self.assertEqual(s.shard_games('rest0', 0, have), [s.phase_games('cp0')[23]])
        with self.assertRaises(ValueError):
            s.shard_games('rest0', 1, have)

    def test_budget_is_this_tasks_and_the_phase_caps_are_what_bound_the_spend(self):
        self.assertEqual((s.BUDGET, s.TOTAL_HARD_STOP, s.CHECKS_LIMIT), (6_000_000, 7_000_000, 450_000))
        self.assertEqual(s.PHASE_CAP, {'cp0': 2_700_000, 'cp1': 2_700_000})
        self.assertEqual(s.GAME_WORST, 150_090)
        self.assertTrue(s.phase_fits('cp0', 2_530_000)['ok'])                  # 24 Hard games at M192b's observed mean (105,229)
        self.assertFalse(s.phase_fits('cp0', 2_700_001)['ok'])
        self.assertTrue(s.phase_fits('cp1', 2_700_000)['ok'])
        # the disclosed fact: the all-48-stopped hypothetical does NOT fit the hard stop, which is why `fits` is reported and not gating
        self.assertEqual(s.fits(450_000)['total_if_all_stop'], 450_000 + 48 * s.GAME_WORST + s.GAME_WORST)
        self.assertFalse(s.fits(450_000)['ok'])
        self.assertEqual(450_000 + s.PHASE_CAP['cp0'] + s.PHASE_CAP['cp1'] + s.GAME_WORST, 6_000_090)   # the planned spend, inside soft 6.0M + the replay

    def test_cp1_gate_reads_the_first_m202_cp0_event_only(self):
        self.assertEqual(s.m195.CP0_MARK, 'M202 CP0')
        self.assertFalse(s.cp0_passed([]))
        self.assertTrue(s.cp0_passed(CP0_PASS))
        self.assertFalse(s.cp0_passed(CP0_MISS))
        self.assertFalse(s.cp0_passed(CP0_MISS + CP0_PASS))                    # only the first CP0 event counts
        self.assertFalse(s.cp0_passed([{**CP0_PASS[0], 'status': 'failed'}]))
        self.assertFalse(s.cp0_passed([{**CP0_PASS[0], 'intervention': 'M195 CP0'}]))   # another task's CP0 does not open this gate


class Rules(unittest.TestCase):
    """The bars are M195's, unchanged, which are the brief's: CP0 0.97 / 24 clears; final 0.93, bootstrap upper < 1, D >= 0, lineage guard 1."""

    def test_the_bars_are_the_briefs(self):
        self.assertEqual((s.CP0_RATIO, s.MAX_RATIO, s.MAX_UPPER, s.MIN_D), (Fraction(97, 100), Fraction(93, 100), Fraction(1), 0))
        self.assertEqual((s.FALS_RATIO, s.FALS_D, s.GUARD_LOSS), (Fraction(1), -2, 1))

    def test_cp0_rule(self):
        good = [(3, 4)] * 24
        self.assertEqual(s.cp0_rule(good, {s.MIX: 24, 'comparator': 24}, True)['verdict'], 'PASS')
        self.assertEqual(s.cp0_rule([(97, 100)] * 24, {s.MIX: 24, 'comparator': 24}, True)['verdict'], 'PASS')      # exactly the bar
        self.assertEqual(s.cp0_rule([(971, 1000)] * 24, {s.MIX: 24, 'comparator': 24}, True)['verdict'], 'MISS')
        self.assertEqual(s.cp0_rule(good, {s.MIX: 23, 'comparator': 24}, True)['verdict'], 'MISS')                  # a clear lost
        self.assertEqual(s.cp0_rule(good, {s.MIX: 24, 'comparator': 24}, False)['verdict'], 'MISS')                 # integrity
        self.assertEqual(s.cp0_rule(good[:23], {s.MIX: 24, 'comparator': 24}, True)['verdict'], 'MISS')             # not 24 pairs

    def _ok(self):
        return dict(pairs=[(6, 7)] * 48, clears={s.MIX: 48, 'comparator': 48}, all_genuine=True, replays_ok=True,
                    per_lineage={str(p): {s.MIX: 16, 'comparator': 16} for p in s.PARENTS}, handover_ok=True, guard_ok=True)

    def test_final_rule_supported_and_every_gate_can_fail(self):
        ok = self._ok()
        self.assertEqual(s.final_rule(**ok)['verdict'], 'SUPPORTED')
        for k in ('all_genuine', 'replays_ok', 'handover_ok', 'guard_ok'):
            self.assertEqual(s.final_rule(**{**ok, k: False})['verdict'], 'INDETERMINATE')
        self.assertEqual(s.final_rule(**{**ok, 'pairs': [(94, 100)] * 48})['verdict'], 'INDETERMINATE')             # ratio above 0.93
        self.assertEqual(s.final_rule(**{**ok, 'pairs': [(93, 100)] * 48})['verdict'], 'SUPPORTED')                 # exactly the bar

    def test_m192bs_own_point_estimate_would_not_pass_this_bar(self):
        """The brief's warning, as a test: 248 / 269 = 0.9219 is inside M192b's own 0.95 bar but OUTSIDE this task's 0.93, and M192b's bootstrap upper was
        1.0078. A Hard result near M192b's own ratio is INDETERMINATE here, and the bootstrap is the condition most likely to decide it."""
        self.assertLessEqual(Fraction(248, 269), s.MAX_RATIO)                  # M192b's own Hard point estimate would pass THIS task's ratio bar ...
        self.assertGreater(Fraction(10078, 10000), s.MAX_UPPER)                # ... and its bootstrap upper bound would not
        hard_like = [(5, 6)] * 40 + [(2, 9)] * 4 + [(9, 2)] * 4                # a 48-pair set shaped like M192b's: most games near parity, a few extreme
        r = s.final_rule(**{**self._ok(), 'pairs': hard_like})
        self.assertTrue(r['conditions']['ratio'])                              # the point estimate (0.859) is inside 0.93
        self.assertFalse(r['conditions']['bootstrap_upper'])                   # the bound (1.000) is not below 1.00 -- the condition that closed M192b
        self.assertEqual(r['verdict'], 'INDETERMINATE')

    def test_clears_falsify_at_minus_two(self):
        ok = self._ok()
        lin = {str(p): {s.MIX: 16 - (p == 48700) * 2, 'comparator': 16} for p in s.PARENTS}
        self.assertEqual(s.final_rule(**{**ok, 'per_lineage': lin, 'clears': {s.MIX: 46, 'comparator': 48}})['verdict'], 'FALSIFIED')
        lin1 = {str(p): {s.MIX: 16 - (p == 48700), 'comparator': 16} for p in s.PARENTS}
        r = s.final_rule(**{**ok, 'per_lineage': lin1, 'clears': {s.MIX: 47, 'comparator': 48}})
        self.assertEqual(r['verdict'], 'INDETERMINATE')                                                            # D = -1 -> the supervisor rules
        self.assertEqual(r['guard_lineage_D'][str(48700)], -1)

    def test_final_rule_falsified_on_the_ratio(self):
        ok = self._ok()
        self.assertEqual(s.final_rule(**{**ok, 'pairs': [(7, 7)] * 48})['verdict'], 'FALSIFIED')
        self.assertEqual(s.final_rule(**{**ok, 'pairs': [(8, 7)] * 48})['verdict'], 'FALSIFIED')

    def test_bootstrap_is_m176s_pinned_one(self):
        pairs = [(6, 7)] * 48
        self.assertEqual(s.final_rule(**{**self._ok(), 'pairs': pairs})['bootstrap95'], [float(x) for x in reversed(s.m176.bootstrap_upper(pairs))])

    def test_the_gating_and_reporting_lists_are_explicit_and_this_tasks(self):
        self.assertTrue(all(isinstance(x, str) for x in s.m195.GATING + s.m195.REPORTING + s.m195.CP0_GATING))
        r = s.final_rule(**self._ok())
        self.assertEqual(r['gating_checks'], list(s.GATING))
        self.assertEqual(r['reporting_checks'], list(s.REPORTING))
        self.assertEqual(len(r['conditions']), 9)
        self.assertTrue(any('M192b MIX Hard = 48 of 48' in x for x in s.GATING))
        self.assertTrue(any('0.921933' in x for x in s.REPORTING))             # M192b's own ratio is reported, never a bar
        self.assertTrue(any('0.828909' in x for x in s.REPORTING))             # M195's Lunatic result is a prediction, never a bar


def _hand(fell=None, exact=None, bal=None, bombs=(1, 1)):
    g = {'lineage': 48500, 'first_seed': 173096,
         'stages': [{'stage': k, 'row': f's{k}h', 'seed': 173095 + k, 'cleared': True,
                     'start': {q: 0 for q in s.m192.CARRY}, 'end': {q: 0 for q in s.m192.CARRY}} for k in range(1, 7)]}
    a, b = g['stages'][4]['end'], g['stages'][5]['start']
    a['bombs'], b['bombs'] = bombs
    for q, (x, y) in {**(fell or {}), **(exact or {})}.items():
        a[q], b[q] = x, y
    return g, bal or []


class Handover(unittest.TestCase):
    """M192b's / M195's integrity gate, not the strict rule the supervisor ruled defective in Cycle 163 (QA-22)."""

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

    def test_fragment_to_bomb_conversion_is_a_gain_not_a_loss(self):
        self.assertTrue(self._gate(fell={'bomb_fragments': (400, 0)}, bombs=(1, 2))['gate']['pass'])
        self.assertFalse(self._gate(fell={'bomb_fragments': (400, 0)}, bombs=(1, 1))['gate']['pass'])
        self.assertFalse(self._gate(fell={'bomb_fragments': (300, 100)}, bombs=(1, 2))['gate']['pass'])

    def test_deaths_and_bombs_used_carry_exactly_and_balance_is_clean(self):
        self.assertFalse(self._gate(exact={'deaths': (3, 2)})['gate']['pass'])
        self.assertFalse(self._gate(exact={'bombs_used': (13, 14)})['gate']['pass'])
        self.assertFalse(self._gate(bal=['x'])['gate']['pass'])

    def test_stored_power_is_report_only(self):
        r = self._gate(fell={'stored_power': (300, 200)})
        self.assertTrue(r['gate']['pass'])
        self.assertIn('stored_power', r['reported_falls'])

    def test_the_gate_is_computed_once_from_m192s_raw_record(self):
        """M192b put its own gated hand-over on m192.handover; M202's wrapper calls M192's RAW record so the gate is applied exactly once, by M195's rule."""
        self.assertIs(s.m192.handover, s.m192b._M192_HANDOVER)
        r = self._gate()
        self.assertEqual(sorted(r['gate']), ['pass', 'violations'])


def _ep(stage, decisions=100, requests=(), learned=(), bombs=(), prefix='x'):
    return {'prefix': prefix, 'stage_record': {'stage': stage, 'cleared': True},
            'ep': {'decisions': decisions}, 'bomb': {'requests': [[i] for i in requests], 'bombs': list(bombs)},
            'learned': {'learned_bomb_decisions': list(learned)}}


class Guard(unittest.TestCase):
    """check_hold_stages (M195's, pinned) over records written by hand: the guard gate this task reads on every counted stage."""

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
            pre = pathlib.Path(tmp) / f's{k}'
            pathlib.Path(f'{pre}.hold2.json').write_text(json.dumps(rec))
            pathlib.Path(f'{pre}.hold.json').write_text(json.dumps(pinned))
            eps.append(_ep(k, requests=reqs, bombs=[{'step': i, 'alive': [1]} for i in reqs if i not in can], prefix=str(pre)))
        return {'lineage': 48500, 'first_seed': 173096, 'eps': eps}

    def test_a_dbonly_game_passes_and_names_both_children(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad, per = s.check_hold_stages(self._game(tmp), s.MIX)
            self.assertEqual(bad, [])
            self.assertEqual([r['stage'] for r in per], list(range(1, 7)))
            self.assertEqual([r['child'] for r in per], [s.MOVE] * 5 + [s.SAFE])
            self.assertTrue(all(r['threshold'] is None and r['alive_requests'] == r['cancelled'] == 2 for r in per))
            self.assertTrue(all(r['pinned_arm'] == s.m152.REF and r['pinned_cancelled'] == 0 for r in per))
            self.assertEqual(sum(r['bombs_executed_while_alive'] for r in per), 0)

    def test_a_surviving_alive_request_fails_the_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad, _ = s.check_hold_stages(self._game(tmp, cancel_all=False), s.MIX)
            self.assertTrue(any('not every alive request was cancelled' in x for x in bad))

    def test_a_wrong_threshold_fails_the_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad, _ = s.check_hold_stages(self._game(tmp, threshold=1), s.MIX)
            self.assertTrue(any('threshold' in x for x in bad))

    def test_cancelling_while_not_alive_fails_the_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad, _ = s.check_hold_stages(self._game(tmp, not_alive_cancelled=True), s.MIX)
            self.assertTrue(any('not alive' in x for x in bad))


class Pins(unittest.TestCase):
    def test_both_task_files_are_pinned_by_sha256_and_unedited(self):
        import hashlib
        for f, h in s.PIN.items():
            self.assertEqual(hashlib.sha256((HERE / f).read_bytes()).hexdigest(), h, f)
        self.assertEqual(sorted(s.PIN), ['m192b_mix_hard.py', 'm195_wg_dbonly.py'])

    def test_the_pinned_chain_is_carried(self):
        for mod in (s.m195, s.m192, s.m194, s.m190, s.m178, s.m176, s.m167, s.m173):
            self.assertTrue(getattr(mod, 'PIN', None) is None or isinstance(mod.PIN, dict))

    def test_no_pinned_file_is_edited_by_this_task(self):
        src = pathlib.Path(s.__file__).read_text()
        for bad in ('write_text', 'unlink', 'rmtree'):
            self.assertNotIn(f'HERE / \'m195_wg_dbonly.py\').{bad}', src)
        self.assertIn('NEITHER EDITED', src)


class Cli(unittest.TestCase):
    def test_runner_modes_are_this_tasks_and_are_allowlisted(self):
        import importlib
        plan = importlib.import_module('fanout.plan')
        self.assertIn('research/rsi/m202_wg_dbonly_hard.py', plan.ALLOWED_ENTRIES)
        for m in ('m202-cp0', 'm202-cp1', 'm202-rest0', 'm202-rest1'):
            self.assertIn(m, plan.ALLOWED_MODES)

    def test_seed_scan_shape(self):
        r = s.seed_scan()
        self.assertEqual(sorted(r), ['blocks', 'counted_seeds_are_m192bs_hard_panel', 'free', 'reused_for_identity_only', 'shared_evaluation_panel'])
        self.assertEqual(r['counted_seeds_are_m192bs_hard_panel'], [173096, 173191])
        self.assertEqual(r['reused_for_identity_only']['m192b_game'], ['h', 48500, 173096])


if __name__ == '__main__':
    unittest.main()
