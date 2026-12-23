"""Pure tests for M194 (m194_hold_threshold.py and its raw recount); no simulator, no game, no torch. Run in its own process (it rebinds M186's / M173's
modules and, in GuardBehaviour, the pinned Bomb-guard module's class for the length of one test)."""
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
import m194_hold_threshold as s  # noqa: E402

RECOUNT = s.OUT_DIR / 'recount' / 'raw_recount.py'
PRE = {'kind': 'experiment_plan', 'intervention': 'M194 preregistration ...', 'event_id': 'T-1'}


def cp0_ev(verdict='PASS', arm='hold2', status='succeeded'):
    return {'kind': 'measurement', 'intervention': 'M194 CP0 (lane B)', 'event_id': 'T-2', 'status': status, 'metrics': {'verdict': verdict, 'chosen_arm': arm}}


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


def row(v, c, arms=('hold2', 'dbonly'), rows=('s6h',), n=72):
    """{row: {who: values / clears}} with flat values, for the pure rules."""
    return ({g: {w: [v.get(w, 1)] * n for w in (*arms, s.MOVE, s.SAFE)} for g in rows},
            {g: {w: c.get(w, 0) for w in (*arms, s.MOVE, s.SAFE)} for g in rows})


class Design(unittest.TestCase):
    def test_names_and_wiring(self):
        self.assertEqual((s.m186.TASK_ID, s.m173.TASK_ID), ('M194',) * 2)
        self.assertIs(s.m173.seed_allowed, s.seed_allowed)
        self.assertIs(s.m173.check_side_records, s.check_side_records)
        self.assertIs(s.m186.cand, s.cand)
        self.assertEqual(s.m173.SWEPT, ('id', 'hold2', 'dbonly'))
        self.assertEqual((s.MOVE, s.SAFE), ('move', 'safe'))
        self.assertEqual(s.M186_OUT.name, 'm186_move_stack_20261222')
        self.assertEqual(s.M186_MOVE_PREFIX, 'm186_move_move_of_')
        self.assertEqual(s.THRESH, {'id': 1, 'hold2': 2, 'dbonly': None})
        for w in s.WHO:
            self.assertEqual(s.PREFIX[w], f'm194_{w}_move_of_')
            self.assertEqual(s.who_of_arm(s.cand(48600, w)), w)
        with self.assertRaises(ValueError):
            s.who_of_arm('m186_move_move_of_48600')
        with self.assertRaises(ValueError):
            s.who_of_arm('m194_hold2_move_of_48000')                    # not one of the three lineages

    def test_the_only_difference_is_the_hold(self):
        """Every arm is M186's stack with the pinned hold layer installed as REF; every other switch is M186's own."""
        self.assertEqual(s.switches(), dict(s.m173.SWITCHES, hold1=False))
        self.assertIs(s.m173.SWITCHES['hold1'], True)                    # the pinned module is untouched
        self.assertEqual({k: v for k, v in s.switches().items() if k != 'hold1'}, {k: v for k, v in s.m173.SWITCHES.items() if k != 'hold1'})
        self.assertEqual(s.ROWS, ('s6h', 's6l', 's5l', 's5h'))
        self.assertEqual((s.SCREEN, s.CP1_ROWS), (('s6h',), ('s6l', 's5l', 's5h')))
        self.assertEqual(s.FINAL_SEEDS['s6h'][0], 182856)
        self.assertEqual(s.FINAL_SEEDS['s5h'][-1], 182919)

    def test_models_are_m186s_move(self):
        for w in s.WHO:
            c = s.cand(48600, w)
            self.assertEqual(s.model_path(c), s.m82.model_path(s.m82.cand(48600, s.m82.ARM)))
            self.assertEqual(s.committed_model_sha(c), s.m82.committed_model_sha(s.m82.cand(48600, s.m82.ARM)))


class Rule(unittest.TestCase):
    def test_threshold_1_is_the_pinned_hold1_and_none_is_dbonly(self):
        m152 = s.m152
        for alive in (0, 1, True, False):
            for stock in range(0, 9):
                self.assertEqual(s.hold_n(1, alive, stock), m152.hold_rule(m152.HOLD1, alive, stock), (alive, stock))
                self.assertEqual(s.hold_n(None, alive, stock), m152.hold_rule(m152.DBONLY, alive, stock), (alive, stock))

    def test_threshold_2_is_hold1_plus_stock_2(self):
        for stock in range(0, 9):
            self.assertEqual(s.hold_n(2, True, stock), stock in (1, 2))
            self.assertFalse(s.hold_n(2, False, stock))                 # never while not alive, in any arm
        self.assertEqual([stock for stock in range(0, 9) if s.hold_n(2, True, stock) and not s.hold_n(1, True, stock)], [2])

    def test_bad_threshold_refused(self):
        for th in (0, -1):
            with self.assertRaises(ValueError):
                s.hold_n(th, True, 1)


class GuardBehaviour(unittest.TestCase):
    """The installed guard itself, against stand-ins for the pinned Bomb guard (restored in tearDown)."""

    def setUp(self):
        self.tsb = s.tsb
        self.keep = (self.tsb.BombGuard, self.tsb.make_bomb_env, self.tsb.obs_stock)

        class FakeState:
            def __init__(self):
                self.pending, self.decisions, self.requests = False, 0, []

        class FakeInner:
            def __init__(self):
                self.rows = []

        class Base:
            def __init__(self):
                self.state, self.inner = FakeState(), FakeInner()

            def __call__(self, obs, move):
                st = self.state
                st.decisions += 1
                self.inner.rows.append([0, int(move), 0, 7, 8, 0])
                if obs.get('_rule'):
                    st.requests.append([st.decisions - 1, 'x'])
                    st.pending = True
                if obs.get('_head'):
                    st.pending = True
                if obs.get('_force'):
                    st.pending = True                               # a pending Bomb with no source: the guard must fail closed
                return move
        self.tsb.BombGuard = self.base = Base
        self.tsb.make_bomb_env = lambda base, state, out_path, force_step=None: object
        self.tsb.obs_stock = lambda obs: obs['_stock']

    def tearDown(self):
        self.tsb.BombGuard, self.tsb.make_bomb_env, self.tsb.obs_stock = self.keep

    def play(self, who, steps, force=False):
        """steps = [(alive, stock, rule, head)] -> the guard's record. One guard only: the Base class is put back first, so repeated calls in one test do not
        stack two threshold guards on each other."""
        self.tsb.BombGuard = self.base
        learned = {'learned': []}
        with tempfile.TemporaryDirectory() as d:
            rec = s.install_threshold(str(pathlib.Path(d) / 'p'), who, learned)
            g = self.tsb.BombGuard()
            for alive, stock, rule, head in steps:
                learned['learned'].append(self.tsb.SKILL_BOMB if head else 0)
                g(({'skill_state': [int(alive)], '_stock': stock, '_rule': rule, '_head': head, '_force': force}), 0)
                self.pending_after = g.state.pending
                g.state.pending = False                                 # the pinned chain clears it once the Bomb is played
        return rec

    def test_hold2_cancels_stock_1_and_2_only_while_alive(self):
        r = self.play('hold2', [(1, 3, True, False), (1, 2, True, False), (1, 1, False, True), (0, 1, True, False), (1, 0, True, False)])
        self.assertEqual(r['arm'], 'hold2')
        self.assertEqual(r['threshold'], 2)
        self.assertEqual(r['decisions'], 5)
        self.assertEqual([q[0] for q in r['alive_requests']], [0, 1, 2, 4])
        self.assertEqual([q[2] for q in r['alive_requests']], [3, 2, 1, 0])
        self.assertEqual([q[1] for q in r['alive_requests']], ['rule', 'rule', 'learned', 'rule'])
        self.assertEqual(r['cancelled'], [1, 2])                        # stock 2 and stock 1; stock 3 and stock 0 left alone
        self.assertEqual([q[0] for q in r['not_alive_requests']], [3])  # never cancelled: the death-bomb layer's business
        self.assertNotIn(3, r['cancelled'])

    def test_threshold_1_cancels_exactly_what_hold1_would(self):
        steps = [(1, k, True, False) for k in (3, 2, 1, 0)]
        self.assertEqual(self.play('id', steps)['cancelled'], [2])
        self.assertEqual(self.play('hold2', steps)['cancelled'], [1, 2])
        self.assertEqual(self.play('dbonly', steps)['cancelled'], [0, 1, 2, 3])

    def test_both_sources_and_fail_closed(self):
        r = self.play('hold2', [(1, 1, True, True)])
        self.assertEqual(r['alive_requests'][0][1], 'both')
        with self.assertRaises(RuntimeError):                           # pending WHILE ALIVE with neither source
            self.play('hold2', [(1, 1, False, False)], force=True)

    def test_a_death_bomb_is_left_alone_and_not_classified(self):
        """The death-bomb layer sits below this guard and sets `pending` itself with no rule / head source, while the player is not alive: the guard records it,
        never cancels it and does not fail closed on it -- exactly the pinned layer's scope."""
        r = self.play('dbonly', [(0, 2, False, False)], force=True)
        self.assertEqual(r['not_alive_requests'], [[0, None]])
        self.assertEqual((r['cancelled'], r['alive_requests']), ([], []))
        self.assertTrue(self.pending_after)                             # left pending for the env to play as a death-bomb

    def test_the_guard_clears_pending(self):
        self.play('hold2', [(1, 1, True, False)])
        self.assertFalse(self.pending_after)
        self.play('hold2', [(1, 5, True, False)])
        self.assertTrue(self.pending_after)


class Records(unittest.TestCase):
    def rec(self, who, alive=((0, 'rule', 2), (5, 'rule', 4)), cancelled=(0,), decisions=10, pinned_arm='ref', pinned_cancelled=()):
        r = {'arm': who, 'threshold': s.THRESH[who], 'decisions': decisions, 'alive_requests': [[i, src, st, 7, 8, 0] for i, src, st in alive],
             'cancelled': list(cancelled), 'not_alive_requests': []}
        pinned = {'arm': pinned_arm, 'decisions': decisions, 'cancelled': list(pinned_cancelled),
                  'alive_requests': [[i, src, st, 7, 8, 0] for i, src, st in alive if i not in set(cancelled)]}
        bombs = [{'step': i, 'alive': [True]} for i, _, _ in alive if i not in set(cancelled)]
        return r, pinned, bombs

    def check(self, who='hold2', **kw):
        r, pinned, bombs = self.rec(who, **kw)
        rule = {int(q[0]) for q in r['alive_requests'] if q[1] in ('rule', 'both')}
        head = {int(q[0]) for q in r['alive_requests'] if q[1] in ('learned', 'both')}
        return s.check_hold2(r, who, r['decisions'], rule, head, bombs, pinned)

    def test_clean(self):
        self.assertEqual(self.check(), [])

    def test_cancelled_steps_must_be_the_rule(self):
        self.assertIn('cancelled steps are not the rule', self.check(cancelled=()))
        self.assertIn('cancelled steps are not the rule', self.check(alive=((0, 'rule', 4),), cancelled=(0,)))

    def test_executed_bombs_must_match(self):
        r, pinned, bombs = self.rec('hold2')
        bad = s.check_hold2(r, 'hold2', r['decisions'], {0, 5}, set(), bombs + [{'step': 0, 'alive': [True]}], pinned)
        self.assertIn('executed while alive != requested and not cancelled', bad)

    def test_pinned_record_must_be_ref_with_nothing_cancelled(self):
        self.assertIn('pinned hold record is not REF with nothing cancelled', self.check(pinned_arm='hold1'))
        self.assertIn('pinned hold record is not REF with nothing cancelled', self.check(pinned_cancelled=(0,)))
        r, pinned, bombs = self.rec('hold2')
        self.assertIn('pinned hold record is not REF with nothing cancelled', s.check_hold2(r, 'hold2', r['decisions'], {0, 5}, set(), bombs, None))

    def test_pinned_record_must_hold_the_survivors(self):
        r, pinned, bombs = self.rec('hold2')
        pinned['alive_requests'] = [[0, 'rule', 2, 7, 8, 0], *pinned['alive_requests']]        # it must NOT see the cancelled one
        self.assertIn('pinned hold record does not match the requests the threshold guard let through',
                      s.check_hold2(r, 'hold2', r['decisions'], {0, 5}, set(), bombs, pinned))

    def test_header_and_source(self):
        r, pinned, bombs = self.rec('hold2')
        self.assertIn('header', s.check_hold2(r, 'hold2', 11, {0, 5}, set(), bombs, pinned))          # decision count of the episode differs
        self.assertIn('header', s.check_hold2({**r, 'threshold': 3}, 'hold2', r['decisions'], {0, 5}, set(), bombs, pinned))
        r, pinned, bombs = self.rec('hold2', alive=((0, 'learned', 2), (5, 'rule', 4)))
        self.assertIn('source', s.check_hold2(r, 'hold2', r['decisions'], {0, 5}, set(), bombs, pinned))

    def test_side_records_read_the_guard_record_from_disk_when_the_loader_has_not_attached_it(self):
        """m173's loader runs check_side_records before with_hold2 attaches the record, so the check reads the file itself (as it does M186's)."""
        with tempfile.TemporaryDirectory() as d:
            pre = pathlib.Path(d) / 'g'
            (pre.with_suffix('.m186.json')).write_text(json.dumps({'input_dim': s.m175.N_WIDE, 'add_in': True, 'model_sha256': 'aa'}))
            (pre.with_suffix('.hold2.json')).write_text(json.dumps({'arm': 'hold2', 'threshold': 2, 'decisions': 5}))
            x = {'prefix': str(pre), 'ep': {'decisions': 100, 'model_sha256': 'aa'}, 'swept': {'calls': 101, 'independent_mismatches': []},
                 'skip': {'skip': True, 'model_sha256': 'aa'}, 'switches': s.switches()}
            self.assertEqual(s.check_side_records(x, 'hold2'), [])
            self.assertEqual(x['hold2']['threshold'], 2)
            (pre.with_suffix('.hold2.json')).unlink()
            self.assertIn('threshold record', s.check_side_records({k: v for k, v in x.items() if k not in ('hold2', 'm186')}, 'hold2'))

    def test_side_records(self):
        base = {'prefix': 'x', 'ep': {'decisions': 100, 'model_sha256': 'aa'}, 'swept': {'calls': 101, 'independent_mismatches': []},
                'skip': {'skip': True, 'model_sha256': 'aa'}, 'm186': {'input_dim': s.m175.N_WIDE, 'add_in': True, 'model_sha256': 'aa'},
                'switches': s.switches(), 'hold2': {'arm': 'hold2', 'threshold': 2}}
        self.assertEqual(s.check_side_records(dict(base), 'hold2'), [])
        self.assertIn('switch record', s.check_side_records(dict(base, switches=dict(s.switches(), hold1=True)), 'hold2'))
        self.assertIn('threshold record', s.check_side_records(dict(base, hold2={'arm': 'dbonly', 'threshold': None}), 'hold2'))
        self.assertIn('MOVE input record', s.check_side_records(dict(base, m186=None), 'hold2'))
        self.assertIn('skip record', s.check_side_records(dict(base, skip={'skip': False, 'model_sha256': 'aa'}), 'hold2'))
        self.assertIn('swept inputs did not answer every decision', s.check_side_records(dict(base, swept={'calls': 3, 'independent_mismatches': []}), 'hold2'))

    def test_identity_hold_equivalence(self):
        with tempfile.TemporaryDirectory() as d:
            p, q = pathlib.Path(d) / 'mine', pathlib.Path(d) / 'ref'
            alive = [[0, 'rule', 1, 7, 8, 0], [4, 'rule', 3, 7, 8, 0], [9, 'learned', 1, 7, 8, 0]]
            (p.with_suffix('.hold2.json')).write_text(json.dumps({'arm': 'id', 'threshold': 1, 'decisions': 12, 'alive_requests': alive,
                                                                  'cancelled': [0, 9], 'not_alive_requests': []}))
            (p.with_suffix('.hold.json')).write_text(json.dumps({'arm': 'ref', 'decisions': 12, 'alive_requests': [alive[1]], 'cancelled': []}))
            (q.with_suffix('.hold.json')).write_text(json.dumps({'arm': 'hold1', 'decisions': 12, 'alive_requests': alive, 'cancelled': [0, 9]}))
            eq = s.identity_hold_equal(str(p), str(q))
            self.assertTrue(all(v for k, v in eq.items() if k != 'cancelled_count'), eq)
            self.assertEqual(eq['cancelled_count'], 2)
            (p.with_suffix('.hold.json')).write_text(json.dumps({'arm': 'ref', 'decisions': 12, 'alive_requests': alive, 'cancelled': []}))
            self.assertFalse(s.identity_hold_equal(str(p), str(q))['pinned_record_holds_the_survivors'])


class Checkpoints(unittest.TestCase):
    def test_cp0_bars(self):
        v, c = row({'hold2': 102, 'dbonly': 100, s.MOVE: 100}, {'hold2': 66, 'dbonly': 66, s.MOVE: 62})
        r = s.cp0_rule(v, c)
        self.assertEqual((r['verdict'], r['chosen_arm']), ('PASS', 'hold2'))    # equal clears -> larger R
        self.assertTrue(all(r['per_arm']['hold2']['conditions'].values()))
        self.assertFalse(r['per_arm']['dbonly']['conditions']['R'])             # ratio 1.00 < 1.01
        self.assertEqual(r['thresholds']['clears_at_least'], 66)

    def test_cp0_needs_both_conditions(self):
        v, c = row({'hold2': 110, s.MOVE: 100}, {'hold2': 65, 'dbonly': 65, s.MOVE: 62})
        self.assertEqual(s.cp0_rule(v, c)['verdict'], 'MISS')                   # R fine, clears 65 < 66
        v, c = row({'hold2': 100, s.MOVE: 100}, {'hold2': 70, 'dbonly': 60, s.MOVE: 62})
        self.assertEqual(s.cp0_rule(v, c)['verdict'], 'MISS')                   # clears fine, R 1.00 < 1.01
        self.assertEqual(s.cp0_rule(v, c)['h194'], 'FALSIFIED (at CP0)')

    def test_cp0_exact_tie_goes_to_hold2(self):
        v, c = row({'hold2': 103, 'dbonly': 103, s.MOVE: 100}, {'hold2': 68, 'dbonly': 68, s.MOVE: 62})
        self.assertEqual(s.cp0_rule(v, c)['chosen_arm'], 'hold2')

    def _cp1(self, arm='hold2', clears=(120, 48), vals=103, s6l_d=6):
        """Pooled primary clears `clears[0]` of 144 and guard `clears[1]` of 48 against MOVE's 108 / 48."""
        rows = s.ROWS
        v = {g: {w: [vals if w == arm else 100] * (3 * len(s.FINAL_SEEDS[g])) for w in (arm, s.MOVE, s.SAFE)} for g in rows}
        c = {'s6h': {arm: clears[0] - (46 + s6l_d), s.MOVE: 62, s.SAFE: 47}, 's6l': {arm: 46 + s6l_d, s.MOVE: 46, s.SAFE: 33},
             's5l': {arm: clears[1] // 2, s.MOVE: 24, s.SAFE: 24}, 's5h': {arm: clears[1] - clears[1] // 2, s.MOVE: 24, s.SAFE: 23}}
        per = {g: {w: {str(p): c[g][w] // 3 for p in s.PARENTS} for w in (arm, s.MOVE, s.SAFE)} for g in rows}
        by_row = {g: {'D': int(c[g][arm]) - int(c[g][s.MOVE]), **s.measures(v, c, (g,), arm, s.MOVE)} for g in rows}
        return v, c, per, by_row

    def test_cp1_supported(self):
        v, c, per, br = self._cp1()
        r = s.final_rule(v, c, per, True, True, 'hold2', br)
        self.assertEqual(r['verdict'], 'SUPPORTED')
        self.assertEqual(r['D'], 12)
        self.assertTrue(all(r['conditions'].values()))

    def test_cp1_falsified_and_indeterminate(self):
        v, c, per, br = self._cp1(clears=(108, 48), s6l_d=0)
        self.assertEqual(s.final_rule(v, c, per, True, True, 'hold2', br)['verdict'], 'FALSIFIED')          # D 0
        v, c, per, br = self._cp1(clears=(114, 48), s6l_d=3)
        self.assertEqual(s.final_rule(v, c, per, True, True, 'hold2', br)['verdict'], 'INDETERMINATE')      # D 6 < 8
        v, c, per, br = self._cp1(clears=(120, 44), s6l_d=6)
        self.assertEqual(s.final_rule(v, c, per, True, True, 'hold2', br)['verdict'], 'INDETERMINATE')      # guard -4
        v, c, per, br = self._cp1()
        self.assertEqual(s.final_rule(v, c, per, False, True, 'hold2', br)['verdict'], 'INDETERMINATE')     # a clear not genuine
        self.assertEqual(s.final_rule(v, c, per, True, False, 'hold2', br)['verdict'], 'INDETERMINATE')     # a replay missing

    def test_s6l_alone_going_the_other_way_forces_indeterminate(self):
        v, c, per, br = self._cp1(clears=(120, 48), s6l_d=-2)
        r = s.final_rule(v, c, per, True, True, 'hold2', br)
        self.assertTrue(r['s6l_contradicts'])
        self.assertEqual(r['verdict'], 'INDETERMINATE')
        self.assertGreaterEqual(r['D'], s.MIN_D)                                                            # the pooled number alone would have passed
        self.assertTrue(s.s6l_contradicts({'s6l': {'D': 3, 'R': Fraction(99, 100)}}))
        self.assertFalse(s.s6l_contradicts({'s6l': {'D': 1, 'R': Fraction(1)}}))


class Gates(unittest.TestCase):
    def test_identity_and_pipeline_seeds(self):
        g0, p0, s0, ref = s.identity_ref()
        self.assertTrue(str(ref).endswith(f'{s.M186_MOVE_PREFIX}{p0}/bomb/{s0}'))
        self.assertTrue(s.seed_allowed(ns(s.cand(p0, 'id'), g0, s0, identity=True)))
        self.assertFalse(s.seed_allowed(ns(s.cand(p0, 'id'), g0, s0 + 1, identity=True)))
        self.assertFalse(s.seed_allowed(ns(s.cand(p0, 'hold2'), g0, s0, identity=True)))
        for w in s.ARMS:
            self.assertTrue(s.seed_allowed(ns(s.cand(48600, w), 's6h', s.PIPE_SEED[w], check=True)))
            self.assertFalse(s.seed_allowed(ns(s.cand(48500, w), 's6h', s.PIPE_SEED[w], check=True)))
        self.assertEqual(sorted(s.PIPE_SEED.values()), [187756, 187757])

    def test_counted_games_need_the_preregistration_and_the_cp0_event(self):
        c = s.cand(48600, 'hold2')
        self.assertFalse(s.seed_allowed(ns(c, 's6h', 182856), events=[]))
        self.assertTrue(s.seed_allowed(ns(c, 's6h', 182856), events=[PRE]))
        self.assertFalse(s.seed_allowed(ns(c, 's6l', 182880), events=[PRE]))
        self.assertTrue(s.seed_allowed(ns(c, 's6l', 182880), events=[PRE, cp0_ev()]))
        self.assertFalse(s.seed_allowed(ns(s.cand(48600, 'dbonly'), 's6l', 182880), events=[PRE, cp0_ev(arm='hold2')]))
        self.assertFalse(s.seed_allowed(ns(s.cand(48600, 'id'), 's6h', 182856), events=[PRE, cp0_ev()]))
        self.assertFalse(s.seed_allowed(ns(c, 's6h', 43000), events=[PRE]))                      # sealed
        self.assertFalse(s.seed_allowed(ns(c, 's6h', 42152), events=[PRE]))                      # dev
        self.assertFalse(s.seed_allowed(ns(c, 's6h', 182856, dev=True), events=[PRE]))

    def test_cp0_arm_only_on_an_unambiguous_pass(self):
        self.assertEqual(s.cp0_arm([PRE, cp0_ev()]), 'hold2')
        self.assertEqual(s.cp0_arm([PRE, cp0_ev(arm='dbonly')]), 'dbonly')
        self.assertIsNone(s.cp0_arm([PRE, cp0_ev(verdict='MISS')]))
        self.assertIsNone(s.cp0_arm([PRE, cp0_ev(status='failed')]))
        self.assertIsNone(s.cp0_arm([PRE, cp0_ev(arm='id')]))
        self.assertIsNone(s.cp0_arm([PRE, cp0_ev(verdict='MISS'), cp0_ev()]))                    # only the FIRST CP0 event counts
        self.assertIsNone(s.cp0_arm([PRE]))

    def test_phase_of(self):
        evs = [PRE, cp0_ev()]
        self.assertEqual(s.phase_of('s6h', 182856, 'hold2', evs), 'cp0')
        self.assertEqual(s.phase_of('s6l', 182880, 'hold2', evs), 'cp1')
        self.assertIsNone(s.phase_of('s6l', 182880, 'dbonly', evs))
        self.assertIsNone(s.phase_of('s6h', 182856, 'id', evs))
        self.assertIsNone(s.phase_of('s6h', 187756, 'hold2', evs))


class Queue(unittest.TestCase):
    def test_shards_partition_the_games(self):
        for phase, n, arm in (('cp0', s.CP0_SHARDS, None), ('cp1', s.CP1_SHARDS, 'hold2')):
            allsp = s.all_specs(phase, arm)
            got = [x for i in range(n) for x in s.shard_specs(phase, i, arm)]
            self.assertEqual(sorted(map(str, got)), sorted(map(str, allsp)))
            self.assertEqual(len(got), len(set(map(str, got))))
            self.assertEqual(len({len(s.shard_specs(phase, i, arm)) for i in range(n)}), 1)
        self.assertEqual(len(s.all_specs('cp0')), 144)                                            # 2 arms x 3 lineages x 24 seeds
        self.assertEqual(len(s.all_specs('cp1', 'hold2')), 120)                                   # s6l 72 + s5l 24 + s5h 24
        self.assertEqual({c.split('_')[1] for _, c, *_ in s.all_specs('cp0')}, {'hold2', 'dbonly'})
        self.assertEqual({c.split('_')[1] for _, c, *_ in s.all_specs('cp1', 'hold2')}, {'hold2'})
        self.assertEqual({g for g, *_ in s.all_specs('cp0')}, {'s6h'})

    def test_stops_are_the_shards_own_worst_case_and_fit_the_caps(self):
        r0 = s.stops('cp0', 250_000)
        self.assertTrue(r0['ok'])
        self.assertEqual(set(r0['stops'].values()), {8 * 40_015})
        self.assertEqual(r0['total_if_all_stop'], 144 * 40_015)
        self.assertLessEqual(r0['total_if_all_stop'], s.CP0_CAP)
        r1 = s.stops('cp1', 250_000 + 144 * 40_015, 'hold2')
        self.assertTrue(r1['ok'])
        self.assertEqual(set(r1['stops'].values()), {6 * 40_015 + 4 * 30_015})
        self.assertLessEqual(r1['total_if_all_stop'], s.CP1_CAP)
        self.assertTrue(r1['under_total_hard_stop'])
        self.assertLessEqual(250_000 + r0['total_if_all_stop'] + r1['total_if_all_stop'], s.TOTAL_HARD_STOP)
        self.assertEqual(s.REPLAYS, 2 * 40_015 + 2 * 30_015)

    def test_a_stop_never_exceeds_its_shards_worst_case(self):
        """The runner refuses a hard stop above the shard's own worst case; equal to it is what the specs use (M193's lesson)."""
        for phase, n, arm in (('cp0', s.CP0_SHARDS, None), ('cp1', s.CP1_SHARDS, 'hold2')):
            for i in range(n):
                self.assertEqual(s.stops(phase, 0, arm)['stops'][i], s.shard_worst(phase, i, arm))

    def test_rest_stops(self):
        r = s.rest_stops('cp0', 5_000_000, results=HERE / 'does-not-exist')
        self.assertEqual(r['missing'], 144)
        self.assertEqual(sum(r['stops'].values()), 144 * 40_015)


class Recount(unittest.TestCase):
    def test_recount_is_stdlib_only_and_committed(self):
        self.assertTrue(RECOUNT.exists())
        src = RECOUNT.read_text()
        for bad in ('import m1', 'import m8', 'import m9', 'numpy', 'torch', 'fresh_eval_common'):
            self.assertNotIn(bad, src)
        self.assertIn('hold2', src)

    def test_recount_reproduces_a_synthetic_row(self):
        with tempfile.TemporaryDirectory() as d:
            ev, r86 = pathlib.Path(d) / 'ev', pathlib.Path(d) / 'm186'
            def put(root, pre, task, phase, g, p, seed, cleared, value, cap):
                f = root / phase / g / f'{pre}{p}' / 'bomb' / f'{seed}.json'
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps({'seed': seed, 'cand': f'{pre}{p}', 'task': task, 'cap': cap, 'value20': value, 'report': {'cleared': cleared}}))
            for p in (48500, 48600, 48700):
                for i, seed in enumerate(range(182856, 182880)):
                    put(r86, 'm186_move_move_of_', 'M186', 'final', 's6h', p, seed, i < 20, 40000 if i < 20 else 20000, 40000)
                    put(r86, 'm186_safe_safe215_of_', 'M186', 'final', 's6h', p, seed, i < 15, 40000 if i < 15 else 20000, 40000)
                    put(ev, 'm194_hold2_move_of_', 'M194', 'cp0', 's6h', p, seed, i < 23, 40000 if i < 23 else 20000, 40000)
                    put(ev, 'm194_dbonly_move_of_', 'M194', 'cp0', 's6h', p, seed, i < 10, 40000 if i < 10 else 20000, 40000)
            r = recount('cp0', '--evidence', str(ev), '--m186', str(r86))
            self.assertEqual(r['clears']['hold2'], 69)
            self.assertEqual(r['clears']['dbonly'], 30)
            self.assertEqual(r['clears']['move'], 60)
            self.assertEqual(r['verdict'], 'PASS')
            self.assertEqual(r['chosen_arm'], 'hold2')
            self.assertFalse(r['per_arm']['dbonly']['pass'])


if __name__ == '__main__':
    unittest.main()
