"""Pure tests for M193 (m193_layer_switch.py and its raw recount); no simulator, no game, no torch. Run in its own process (it rebinds M189's / M186's / M185's
modules)."""
import argparse
import contextlib
import io
import json
import pathlib
import runpy
import sys
import tempfile
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "my_test"))
try:
    import numpy  # noqa: F401
except ImportError:
    raise unittest.SkipTest("numpy missing")
import m193_layer_switch as s  # noqa: E402

RECOUNT = s.OUT_DIR / 'recount' / 'raw_recount.py'
PRE = {'kind': 'experiment_plan', 'intervention': 'M193 preregistration ...', 'event_id': 'T-1'}


def cp0_ev(verdict='PASS', arm='nodb', status='succeeded'):
    return {'kind': 'measurement', 'intervention': 'M193 CP0 (lane B)', 'event_id': 'T-2', 'status': status, 'metrics': {'verdict': verdict, 'chosen_arm': arm}}


def recount(*argv):
    keep, buf = sys.argv, io.StringIO()
    sys.argv = [str(RECOUNT), *map(str, argv)]
    try:
        with contextlib.redirect_stdout(buf):
            runpy.run_path(str(RECOUNT), run_name='__main__')
    finally:
        sys.argv = keep
    return json.loads(buf.getvalue())


def ns(c, g, seed, **kw):
    st, df = s.SD[g][:2]
    return argparse.Namespace(**{'cand': c, 'stage': st, 'difficulty': df, 'seed': seed, 'arm': s.BOMB, 'dev': False, 'identity': False, 'check': False, **kw})


class Design(unittest.TestCase):
    def test_names_and_wiring(self):
        self.assertEqual((s.m189.TASK_ID, s.m186.TASK_ID, s.m173.TASK_ID, s.m85.TASK_ID), ('M193',) * 4)
        self.assertIs(s.m173.seed_allowed, s.seed_allowed)
        self.assertIs(s.m173.check_side_records, s.check_side_records)
        self.assertIs(s.m85.model_path, s.model_path)
        self.assertIs(s.m85.roles, s.roles)
        self.assertIs(s.m189.cand, s.cand)
        self.assertEqual(s.m173.SWEPT, ('id', 'nodb', 'noh1', 'nob'))
        self.assertEqual(s.ROLES, {w: ('move', 'base') for w in ('id', 'nodb', 'noh1', 'nob')})
        self.assertEqual((s.MOVE, s.SAFE, s.HYB), ('move', 'safe', 'hyb'))
        self.assertEqual((s.M186_OUT.name, s.M189_OUT.name), ('m186_move_stack_20261222', 'm189_hyb_stack_20261222'))
        self.assertEqual(s.M189_HYB_PREFIX, 'm189_hyb_hybm_of_')
        for w in s.WHO:
            for p in s.PARENTS:
                self.assertEqual(s.who_of_arm(s.cand(p, w)), w)
                self.assertEqual(s.roles(s.cand(p, w)), {'movement': 'move', 'skill': 'base', 'lineage': p})
        with self.assertRaises(ValueError):
            s.who_of_arm('m189_hyb_hybm_of_48500')

    def test_switches_are_m186s_with_one_or_two_layers_off(self):
        """The only difference from M189's stack is db / hold1; every other switch is M186's, and the layers are M166's own switch keys."""
        full = s.m166.SWITCHES[s.m166.ARM]
        self.assertEqual(s.SWITCHES['id'], dict(full))
        for w, off in (('nodb', {'db'}), ('noh1', {'hold1'}), ('nob', {'db', 'hold1'})):
            sw = s.SWITCHES[w]
            self.assertEqual(set(sw), set(full))
            self.assertEqual({k for k in ('db', 'hold1', 'life5') if not sw[k]}, off)
            self.assertEqual(set(s.OFF[w]), off)
            for k in ('life5', 'contact', 'aim'):
                self.assertEqual(sw[k], full[k])
        self.assertIsNot(s.switches_of('nodb'), s.SWITCHES['nodb'])                                   # a copy: callers cannot mutate the table
        self.assertEqual(s.switches_of(s.cand(48600, 'nob')), s.SWITCHES['nob'])

    def test_seed_gate(self):
        evs = [PRE]
        for w in s.ARMS:
            for p in s.PARENTS:
                self.assertTrue(s.seed_allowed(ns(s.cand(p, w), 's6h', 182856), evs))                 # CP0: the screen row, all three arms
                self.assertFalse(s.seed_allowed(ns(s.cand(p, w), 's6l', 182880), evs))                # CP1 needs a CP0 PASS event
                self.assertFalse(s.seed_allowed(ns(s.cand(p, w), 's6h', 182856), [evs[0] | {'kind': 'measurement'}]))
        self.assertFalse(s.seed_allowed(ns(s.cand(48600, 'id'), 's6h', 182856), evs))                 # the identity arm never plays a counted game
        self.assertFalse(s.seed_allowed(ns(s.cand(48600, 'nodb'), 's6h', 182856), []))                # no preregistration
        self.assertFalse(s.seed_allowed(ns(s.cand(48600, 'nodb'), 's6h', 43000), [PRE]))              # sealed
        self.assertFalse(s.seed_allowed(ns(s.cand(48600, 'nodb'), 's6h', 182856, dev=True), evs))
        self.assertFalse(s.seed_allowed(ns(s.cand(48600, 'nodb'), 's6h', 187750), evs))               # a pipeline seed is not a counted seed
        self.assertTrue(s.seed_allowed(ns(s.cand(48600, 'nodb'), 's6h', 187750, check=True), evs))
        self.assertFalse(s.seed_allowed(ns(s.cand(48600, 'noh1'), 's6h', 187750, check=True), evs))   # each arm has its own pipeline seed
        self.assertTrue(s.seed_allowed(ns(s.cand(48600, 'noh1'), 's6h', 187751, check=True), evs))
        g0, p0, s0, _ = s.identity_ref()
        self.assertTrue(s.seed_allowed(ns(s.cand(p0, 'id'), g0, s0, identity=True), evs))
        self.assertFalse(s.seed_allowed(ns(s.cand(p0, 'nodb'), g0, s0, identity=True), evs))
        after = [PRE, cp0_ev(arm='noh1')]
        self.assertTrue(s.seed_allowed(ns(s.cand(48600, 'noh1'), 's6l', 182880), after))              # only the chosen arm plays CP1
        self.assertTrue(s.seed_allowed(ns(s.cand(48600, 'noh1'), 's5l', 182904), after))
        self.assertFalse(s.seed_allowed(ns(s.cand(48600, 'nodb'), 's6l', 182880), after))
        self.assertTrue(s.seed_allowed(ns(s.cand(48600, 'nodb'), 's6h', 182856), after))              # the screen row stays open (rest0)

    def test_cp0_arm_gate(self):
        self.assertIsNone(s.cp0_arm([PRE]))
        self.assertIsNone(s.cp0_arm([cp0_ev(verdict='MISS')]))
        self.assertIsNone(s.cp0_arm([cp0_ev(status='failed')]))
        self.assertIsNone(s.cp0_arm([cp0_ev(arm='id')]))
        self.assertEqual(s.cp0_arm([cp0_ev(arm='nob')]), 'nob')
        self.assertIsNone(s.cp0_arm([cp0_ev(verdict='MISS'), cp0_ev(arm='nob')]))                     # only the FIRST CP0 event counts

    def test_specs_and_shards(self):
        self.assertEqual(len(s.all_specs('cp0')), 216)                                               # 24 seeds x 3 lineages x 3 arms, S6H only
        self.assertEqual({sp[0] for sp in s.all_specs('cp0')}, {'s6h'})
        self.assertEqual({s.who_of_arm(sp[1]) for sp in s.all_specs('cp0')}, set(s.ARMS))
        self.assertEqual(len(s.all_specs('cp1', 'nodb')), 120)                                       # (24 + 8 + 8) seeds x 3 lineages, one arm
        self.assertEqual({sp[0] for sp in s.all_specs('cp1', 'nodb')}, {'s6l', 's5l', 's5h'})
        self.assertEqual({s.who_of_arm(sp[1]) for sp in s.all_specs('cp1', 'nodb')}, {'nodb'})
        for phase, n, arm in (('cp0', s.CP0_SHARDS, None), ('cp1', s.CP1_SHARDS, 'nob')):
            parts = [s.shard_specs(phase, i, arm) for i in range(n)]
            self.assertEqual(sorted(x for p in parts for x in p), sorted(s.all_specs(phase, arm)))
            self.assertEqual(len({tuple(x) for p in parts for x in p}), len(s.all_specs(phase, arm)))
            self.assertEqual({len(p) for p in parts}, {len(s.all_specs(phase, arm)) // n})
        self.assertEqual(s.shard_worst('cp0', 0), 9 * (s.CAP40 + 15))
        self.assertEqual(s.shard_worst('cp1', 0, 'nob'), 6 * (s.CAP40 + 15) + 4 * (s.CAP30 + 15))

    def test_stops(self):
        r = s.stops('cp0', 200_000)
        self.assertTrue(r['ok'])
        self.assertLessEqual(r['total_if_all_stop'], s.CP0_HARD_STOP)
        self.assertEqual(set(r['stops']), set(range(s.CP0_SHARDS)))
        self.assertTrue(all(v <= s.shard_worst('cp0', i) for i, v in r['stops'].items()))
        r1 = s.stops('cp1', 7_000_000, 'nodb')
        self.assertTrue(r1['ok'])
        self.assertLessEqual(r1['total_if_all_stop'], s.TOTAL_HARD_STOP)
        self.assertFalse(s.stops('cp1', s.TOTAL_HARD_STOP, 'nodb')['ok'])
        self.assertEqual(s.REPLAYS, 2 * (s.CAP40 + 15))

    def test_cp0_rule(self):
        def world(clears, ratio=Fraction(1)):
            v = {'s6h': {'move': [1000] * 72, **{w: [int(1000 * ratio)] * 72 for w in s.ARMS}}}
            c = {'s6h': {'move': 62, **clears}}
            return v, c
        r = s.cp0_rule(*world({'nodb': 62, 'noh1': 61, 'nob': 70}))
        self.assertEqual((r['verdict'], r['chosen_arm']), ('PASS', 'nob'))
        self.assertEqual([w for w in s.ARMS if r['per_arm'][w]['pass']], ['nodb', 'nob'])             # 62 >= 62 passes, 61 does not
        r = s.cp0_rule(*world({'nodb': 61, 'noh1': 60, 'nob': 59}))
        self.assertEqual((r['verdict'], r['chosen_arm'], r['h193'], r['self_continue']), ('MISS', None, 'FALSIFIED (at CP0)', False))
        r = s.cp0_rule(*world({'nodb': 62, 'noh1': 62, 'nob': 62}))
        self.assertEqual(r['chosen_arm'], 'nodb')                                                     # exact tie -> ARM_ORDER
        r = s.cp0_rule(*world({'nodb': 62, 'noh1': 62, 'nob': 62}, ratio=Fraction(98, 100)))
        self.assertEqual(r['verdict'], 'PASS')                                                        # R = 0.98 is inclusive
        r = s.cp0_rule(*world({'nodb': 62, 'noh1': 62, 'nob': 62}, ratio=Fraction(97, 100)))
        self.assertEqual((r['verdict'], r['chosen_arm']), ('MISS', None))
        v, c = world({'nodb': 62, 'noh1': 63, 'nob': 62})
        v['s6h']['noh1'] = [900] * 72
        r = s.cp0_rule(v, c)
        self.assertEqual(r['chosen_arm'], 'nodb')                                                     # noh1 has more clears but misses the R bar

    def world(self, dp=(10, 0), dg=(0, 0), r=Fraction(102, 100), lin=(4, 3, 3), arm='nodb'):
        """A CP1 world: MOVE = M186's clears, the arm = MOVE + dp on the primary rows and + dg on the guards, values in the ratio r."""
        base = {'s6h': 62, 's6l': 46, 's5l': 24, 's5h': 24}
        d = dict(zip(s.ROWS, (*dp, *dg)))
        v = {g: {w: [1000] * (len(s.FINAL_SEEDS[g]) * 3) for w in (s.MOVE, s.SAFE, s.HYB)} for g in s.ROWS}
        c, per = {}, {}
        for g in s.ROWS:
            v[g][arm] = [int(1000 * r)] * (len(s.FINAL_SEEDS[g]) * 3)
            c[g] = {arm: base[g] + d[g], s.MOVE: base[g], s.SAFE: 0, s.HYB: 0}
            share = lin if g == 's6h' else (0, 0, 0)
            per[g] = {arm: {str(p): base[g] // 3 + (share[i] if g in s.PRIMARY else 0) for i, p in enumerate(s.PARENTS)},
                      s.MOVE: {str(p): base[g] // 3 for p in s.PARENTS}, s.SAFE: {str(p): 0 for p in s.PARENTS}, s.HYB: {str(p): 0 for p in s.PARENTS}}
            if g == 's6l':
                per[g][arm] = {str(p): base[g] // 3 + (dp[1] if i == 0 else 0) for i, p in enumerate(s.PARENTS)}
        return v, c, per

    def test_final_rule(self):
        v, c, per = self.world()
        self.assertEqual(s.final_rule(v, c, per, True, True, 'nodb')['verdict'], 'SUPPORTED')          # D +10, R 1.02: bars inclusive
        v, c, per = self.world(dp=(5, 4))
        self.assertEqual(s.final_rule(v, c, per, True, True, 'nodb')['verdict'], 'INDETERMINATE')      # D +9
        v, c, per = self.world(r=Fraction(101, 100))
        self.assertEqual(s.final_rule(v, c, per, True, True, 'nodb')['verdict'], 'INDETERMINATE')
        v, c, per = self.world(dg=(-2, -1), r=Fraction(11, 10))
        self.assertEqual(s.final_rule(v, c, per, True, True, 'nodb')['verdict'], 'INDETERMINATE')      # guard -3: more than 2 clears lost
        v, c, per = self.world(dg=(-1, -1), r=Fraction(11, 10))
        self.assertEqual(s.final_rule(v, c, per, True, True, 'nodb')['verdict'], 'SUPPORTED')          # guard -2 is the bar
        v, c, per = self.world(r=Fraction(11, 10), lin=(14, 0, -4))
        self.assertEqual(s.final_rule(v, c, per, True, True, 'nodb')['verdict'], 'INDETERMINATE')      # a lineage 4 clears below MOVE
        v, c, per = self.world(r=Fraction(11, 10))
        self.assertEqual(s.final_rule(v, c, per, False, True, 'nodb')['verdict'], 'INDETERMINATE')
        self.assertEqual(s.final_rule(v, c, per, True, False, 'nodb')['verdict'], 'INDETERMINATE')
        v, c, per = self.world(dp=(0, 0), r=Fraction(11, 10))
        self.assertEqual(s.final_rule(v, c, per, True, True, 'nodb')['verdict'], 'FALSIFIED')
        v, c, per = self.world(r=Fraction(99, 100))
        self.assertEqual(s.final_rule(v, c, per, True, True, 'nodb')['verdict'], 'FALSIFIED')
        self.assertEqual(s.final_rule(*self.world(arm='nob')[:3], True, True, 'nob')['arm'], 'nob')

    def test_switch_effect_and_records(self):
        c = s.cand(48600, 'nodb')
        h, k = s.committed_model_sha(c), s.skill_model_sha(c)
        good = {'prefix': '/nonexistent', 'ep': {'decisions': 9, 'model_sha256': h, 'cand': c},
                'swept': {'calls': 10, 'independent_mismatches': 0}, 'skip': {'skip': True, 'model_sha256': h},
                'm186': {'input_dim': s.m175.N_WIDE, 'add_in': True, 'model_sha256': h},
                'm185': {'cand': c, 'movement': 'move', 'skill': 'base', 'movement_model_sha256': h, 'skill_model_sha256': k, 'hybrid_loads': 1, 'other_loads': []},
                'switches': {'db': False, 'hold1': True, 'life5': True},
                'db': {'enabled': False, 'requests': [3, 7]}, 'hold': {'arm': 'hold1', 'alive_requests': [[1, 'rule', 1, 0, 0, 0], [2, 'rule', 3, 0, 0, 0]], 'cancelled': [1]}}
        self.assertEqual(s.check_side_records(json.loads(json.dumps(good)), 'nodb'), [])
        eff = s.switch_effect(good, 'nodb')
        self.assertEqual((eff['db_requests'], eff['hold1_cancellable'], eff['suppressed']), (2, 1, 2))  # DB off: its 2 requests never fired
        self.assertEqual(s.switch_effect(good, 'noh1')['suppressed'], 1)                                # HOLD1's view of the same record
        self.assertEqual(s.switch_effect(good, 'nob')['suppressed'], 3)
        self.assertEqual(s.switch_effect(good, 'id')['suppressed'], 0)
        for path, val in ((('m185', 'skill'), 'move'), (('m185', 'hybrid_loads'), 0), (('m186', 'input_dim'), 612), (('skip', 'skip'), False),
                          (('swept', 'calls'), 9), (('switches', 'db'), True), (('db', 'enabled'), True), (('hold', 'arm'), 'ref')):
            x = json.loads(json.dumps(good))
            x[path[0]][path[1]] = val
            self.assertTrue(s.check_side_records(x, 'nodb'), path)
        self.assertEqual(s.check_side_records(json.loads(json.dumps(good)), 'noh1'),
                         ['switch record', 'layer record arm', 'HOLD1 cancelled a Bomb although it is off'])
        x = json.loads(json.dumps(good))
        x['m185'] = None
        self.assertEqual(s.check_side_records(x, 'nodb'), ['hybrid record'])

    def test_reference_is_the_committed_comparators(self):
        r = s.reference()
        self.assertEqual({g: (r[g]['move']['clears'], r[g]['safe']['clears'], r[g]['hyb']['clears']) for g in s.ROWS},
                         {'s6h': (62, 47, 41), 's6l': (46, 33, 24), 's5l': (24, 24, 24), 's5h': (24, 23, 24)})
        self.assertEqual(sum(r['s6h']['move']['per_lineage'].values()), 62)
        self.assertEqual(len(r['s6l']['hyb']['values']), 72)


class Recount(unittest.TestCase):
    def _copy(self, tmp, src_root, src_pre, src_task, arm, rows, phase_of):
        for g in rows:
            for p in s.PARENTS:
                d = pathlib.Path(tmp) / phase_of(g) / g / f'm193_{arm}_hybm_of_{p}' / 'bomb'
                d.mkdir(parents=True, exist_ok=True)
                for x in s.FINAL_SEEDS[g]:
                    e = json.loads((src_root / 'final' / g / f'{src_pre}{p}' / 'bomb' / f'{x}.json').read_text())
                    e.update(task='M193', cand=f'm193_{arm}_hybm_of_{p}')
                    (d / f'{x}.json').write_text(json.dumps(e))

    def test_cp0_recount_on_m189s_own_games(self):
        """Every arm := copies of M189's HYB-stack games: 41 clears v MOVE's 62 on S6H -> no arm passes, H193 FALSIFIED at CP0."""
        with tempfile.TemporaryDirectory() as tmp:
            for w in s.ARMS:
                self._copy(tmp, s.M189_OUT, 'm189_hyb_hybm_of_', 'M189', w, ['s6h'], lambda g: 'cp0')
            r = recount('cp0', '--evidence', tmp)
            self.assertEqual((r['verdict'], r['chosen_arm']), ('MISS (H193 FALSIFIED at CP0)', None))
            self.assertEqual({w: (r['per_arm'][w]['clears'], r['per_arm'][w]['pass'], r['per_arm'][w]['v_hyb']) for w in s.ARMS},
                             {w: (41, False, 0) for w in s.ARMS})

    def test_cp0_recount_on_m186s_move_games(self):
        """Every arm := copies of M186's MOVE-stack games: clears equal and ratio 1.0 -> every arm passes, the tie goes to nodb."""
        with tempfile.TemporaryDirectory() as tmp:
            for w in s.ARMS:
                self._copy(tmp, s.M186_OUT, 'm186_move_move_of_', 'M186', w, ['s6h'], lambda g: 'cp0')
            r = recount('cp0', '--evidence', tmp)
            self.assertEqual((r['verdict'], r['chosen_arm'], r['passed']), ('PASS', 'nodb', list(s.ARMS)))
            self.assertEqual(r['per_arm']['nodb']['R'], 1.0)
            self.assertEqual(r['per_arm']['nob']['v_hyb'], 21)                                        # 62 - 41 on S6H

    def test_cp1_recount_on_m186s_move_games(self):
        """The chosen arm := copies of M186's MOVE-stack games over the whole panel: D 0 -> FALSIFIED; v HYB M189's own -21 / -22 turned around."""
        with tempfile.TemporaryDirectory() as tmp:
            self._copy(tmp, s.M186_OUT, 'm186_move_move_of_', 'M186', 'noh1', list(s.ROWS), lambda g: 'cp0' if g == 's6h' else 'cp1')
            r = recount('cp1', '--arm', 'noh1', '--evidence', tmp)
            self.assertEqual((r['D'], r['R'], r['verdict'], r['arm']), (0, 1.0, 'FALSIFIED', 'noh1'))
            self.assertEqual(r['guard']['D'], 0)
            self.assertEqual(r['report_v_hyb']['D'], 43)                                              # M189's own primary D was -43
            self.assertEqual(r['report_s6l_only']['D'], 0)
            self.assertEqual(r['clears']['move'], 156)


if __name__ == '__main__':
    unittest.main()
