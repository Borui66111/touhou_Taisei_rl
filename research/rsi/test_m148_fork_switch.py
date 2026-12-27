"""Pure tests for M148 (m148_fork_switch.py); no simulator."""
import argparse
import pathlib
import sys
import unittest
from collections import Counter
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m148_fork_switch as m  # noqa: E402

PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M148 preregistration (lane A)'}
NOF5, COMB5, NOF6, COMB6 = ('m148_short143nofork_of_48500', 'm148_short143comb_of_48500', 'm148_short143nofork_of_48600',
                            'm148_short143comb_of_48600')
OK = {'all_clears_genuine': True, 'lowest_clear_replays': True}


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


def rule(d, r, d3=0, r3=1, ok=OK, ok3=OK):
    v = {g: {m.REF: [10_000] * 96, m.ARM: [int(10_000 * Fraction(r if g in m.PRIMARY else r3))] * 96} for g in m.ROWS}
    c = {g: {m.REF: 20, m.ARM: 20} for g in m.ROWS}
    c['s2l'][m.ARM] += d
    c['s3h'][m.ARM] += d3
    return m.final_rule(v, c, dict(ok), dict(ok3))


class Rules(unittest.TestCase):
    def test_verdicts(self):
        f = lambda *a, **k: rule(*a, **k)['verdict']   # noqa: E731
        self.assertEqual([f(18, '1.02'), f(17, '1.2'), f(40, '1.0199'), f(1, 1), f(0, '1.2'), f(40, '0.9999')],
                         ['SUPPORTED', 'INDETERMINATE', 'INDETERMINATE', 'INDETERMINATE', 'FALSIFIED', 'FALSIFIED'])
        for k in OK:
            self.assertEqual(f(18, '1.02', ok=dict(OK, **{k: False})), 'INDETERMINATE')

    def test_stage3_claim_is_separate(self):
        r = rule(18, '1.02', 12, '1.03')
        self.assertEqual((r['D'], r['stage3_claim']['D'], r['stage3_claim']['claim'], r['standard_stack_fork_off_on_stages']),
                         (18, 12, 'FORK_OFF', [2, 3, 4]))
        for a in ((11, '1.2'), (40, '1.0299')):
            r = rule(18, '1.02', *a)
            self.assertEqual((r['verdict'], r['stage3_claim']['claim'], r['standard_stack_fork_off_on_stages']),
                             ('SUPPORTED', 'FORK_STAYS_ON', [2, 4]))
        self.assertEqual(rule(17, '1.2', 30, '1.2')['standard_stack_fork_off_on_stages'], [])      # no consequence without SUPPORTED

    def test_fork_halves(self):
        a = {'decisions': 100, 'overrides': 9, 'fork2_overrides': 7, 'v1_overrides': 4, 'guard_differs_from_fork2': 3,
             'guard_differs_from_v1': 6, 'decisions_with_telegraph': 0}
        h = m.fork_halves([a, dict(a, decisions_with_telegraph=5, overrides=12)])
        self.assertEqual((h['all']['extra_overrides_accelerating_half'], h['all']['extra_overrides_telegraph_half']), (6, 7))
        self.assertEqual((h['episodes_with_a_telegraph'], h['with_telegraph']['extra_overrides_telegraph_half'],
                          h['without_telegraph']['extra_overrides_telegraph_half']), (1, 5, 2))
        self.assertIsNone(m.fork_halves([])['all']['rates'])


class Design(unittest.TestCase):
    def test_rows_are_the_brief(self):
        self.assertEqual({g: (x[0], x[1], x[2], x[3][0], x[3][-1], len(x[3])) for g, x in m.STAGES.items()},
                         {'s4h': (4, 3, 20_000, 169300, 169331, 32), 's4n': (4, 2, 20_000, 168000, 168031, 32),
                          's2l': (2, 4, 20_000, 175000, 175023, 24), 's2h': (2, 3, 20_000, 175100, 175123, 24),
                          's4l': (4, 4, 20_000, 175200, 175223, 24), 's3h': (3, 3, 20_000, 169200, 169231, 32),
                          's3l': (3, 4, 20_000, 180200, 180231, 32)})
        self.assertEqual((3 * sum(len(m.STAGES[g][3]) for g in m.PRIMARY), 3 * sum(len(m.STAGES[g][3]) for g in m.STAGE3)), (408, 192))

    def test_queue(self):
        q = m.run_specs()
        self.assertEqual((len(q), len({(x[0], x[1], x[4]) for x in q})), (816, 816))
        self.assertEqual(Counter(m.who_of_arm(x[1]) for x in q), {m.ARM: 600, m.REF: 216})
        self.assertEqual({x[0] for x in q if m.who_of_arm(x[1]) == m.REF}, set(m.NEW_PRIMARY))
        self.assertEqual(sum(len(m.fec.shard_of(q, i, m.SHARDS)) for i in range(m.SHARDS)), 816)

    def test_stops(self):
        r = m.shard_stops(200_000)
        self.assertTrue(r['ok'] and r['total_if_all_stop'] <= 14_000_000 and all(r['stops'][i] <= m.shard_worst(i) for i in r['stops']))

    def test_seeds(self):
        ok = m.seed_allowed
        self.assertTrue(ok(ns(NOF5, 4, 3, 169300), [PRE]))
        self.assertFalse(ok(ns(NOF5, 4, 3, 169300), []))
        self.assertFalse(ok(ns(COMB5, 4, 3, 169300), [PRE]))                 # committed (M145)
        self.assertFalse(ok(ns(COMB5, 3, 3, 169200), [PRE]))
        for c in (NOF5, COMB5):
            self.assertTrue(ok(ns(c, 2, 4, 175000), [PRE]))
        self.assertFalse(ok(ns(NOF5, 2, 4, 180000), [PRE]))                  # M147's seeds are identity only
        for x in (42152, 43000, 43048, 43099, 175024):
            self.assertFalse(ok(ns(NOF5, 2, 4, x), [PRE]))
        self.assertTrue(ok(ns(m.OLD_CAND, 2, 4, 180000, identity=True), []))
        self.assertTrue(ok(ns(COMB6, 4, 2, 168000, identity=True), []))
        self.assertFalse(ok(ns(m.OLD_CAND, 2, 4, 175000), [PRE]))
        self.assertTrue(ok(ns(NOF6, 2, 4, 175900, check=True), []))
        self.assertFalse(ok(ns(COMB6, 2, 4, 175900, check=True), []))

    def test_models(self):
        self.assertEqual({m.committed_model_sha(m.cand(p, w)) for p in m.PARENTS for w in m.WHO}, set(m.SHORT_SHA.values()))
        self.assertEqual(m.committed_model_sha(m.OLD_CAND), m.m144.LATEH_SHA[48600])

    def test_binding(self):
        m.e9.bind()
        self.assertEqual((m.m112.TASK_ID, m.m112.ME, m.m112.OUT_DIR), ('M148', m.ME, m.OUT_DIR))
        self.assertIs(m.m112.seed_allowed, m.seed_allowed)


if __name__ == '__main__':
    unittest.main()
