"""Pure tests for M147 (m147_nofork.py): binding and pins, criteria and cause claim from brief 2026-12-16-b lane B 2, queue, seed gates."""
import argparse
import hashlib
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m147_nofork as m  # noqa: E402

PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M147 preregistration (lane B)'}
PRE146 = {'event_id': 'T-0', 'kind': 'experiment_plan', 'intervention': 'M146 preregistration (lane B)'}
A5, A6, R6 = 'm147_lateh125nofork_of_48500', 'm147_lateh125nofork_of_48600', 'm106_bomb_of_48600'


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


def data(d, ratio):
    v = {g: {m.REF: [10_000] * 96, m.ARM: [int(10_000 * Fraction(ratio))] * 96} for g in m.ROWS}
    c = {g: {m.REF: 20, m.ARM: 20} for g in m.ROWS}
    c['s4l'][m.ARM] += d
    return v, c


class Rules(unittest.TestCase):
    def test_final(self):
        def f(d, r, gen=True, rep=True):
            return m.final_rule(*data(d, r), gen, rep)['verdict']
        self.assertEqual([f(16, '1.04'), f(15, '1.2'), f(40, '1.0399'), f(1, 1), f(0, '1.5'), f(40, '0.9999')],
                         ['SUPPORTED', 'INDETERMINATE', 'INDETERMINATE', 'INDETERMINATE', 'FALSIFIED', 'FALSIFIED'])
        self.assertEqual((f(16, '1.04', False), f(16, '1.04', True, False)), ('INDETERMINATE', 'INDETERMINATE'))

    def test_cause(self):
        def f(nofork, comb, b89):
            return m.cause_claim([nofork] * 3, [comb] * 3, [b89] * 3)['claim']
        self.assertEqual([f(9200, 8000, 10_000), f(9199, 7000, 10_000), f(8640, 8000, 9600), f(8641, 8000, 9700), f(8640, 8000, 9599),
                          f(9100, 8000, 9000)], ['fork', 'unresolved', 'model', 'unresolved', 'unresolved', 'unresolved'])


class Binding(unittest.TestCase):
    def test_bind(self):
        m.check_pins()
        m.e9.bind()
        self.assertEqual((m.m112.TASK_ID, m.m112.ME, m.m112.OUT_DIR), ('M147', m.ME, m.OUT_DIR))
        self.assertIs(m.m112.seed_allowed, m.seed_allowed)
        self.assertEqual({g: m.STAGES[g][:3] for g in m.ROWS}, {'s2l': (2, 4, 20_000), 's4l': (4, 4, 20_000), 's2h': (2, 3, 20_000)})

    def test_models(self):
        for c in m.ALL_CANDS:
            self.assertEqual(hashlib.sha256(pathlib.Path(m.model_path(c)).read_bytes()).hexdigest(), m.committed_model_sha(c))
        self.assertEqual({m.committed_model_sha(m.cand(p, m.ARM)) for p in m.PARENTS}, set(m.m144.LATEH_SHA.values()))
        self.assertRaises(ValueError, m.who_of_arm, 'm139_lateh125stack_of_48600')

    def test_child_has_no_comb_fork(self):
        src = pathlib.Path(m.__file__).read_text()
        body = src[src.index('def cmd_episode(argv):'):src.index('# ------------------------------------------------------------------ runner')]
        self.assertNotIn('install_comb(', body)
        self.assertNotIn('e9.cmd_episode', body)


class QueueAndGates(unittest.TestCase):
    def test_queue(self):
        q = m.run_specs()
        self.assertEqual((len(q), len({(x[0], x[1], x[4]) for x in q}), {m.who_of_arm(x[1]) for x in q}), (288, 288, {m.ARM}))
        self.assertEqual({m.shard_worst(i) for i in range(m.SHARDS)}, {48 * 20_015})
        r = m.shard_stops(m.CHECKS_LIMIT)
        self.assertTrue(r['ok'] and r['total_if_all_stop'] <= 4_500_000 and min(r['stops'].values()) > 650_000)

    def test_seeds(self):
        ok = m.seed_allowed
        self.assertTrue(ok(ns(A5, 2, 4, 180000), [PRE]))
        self.assertFalse(ok(ns(A5, 2, 4, 180000), [PRE146]))
        self.assertFalse(ok(ns(R6, 2, 4, 180000), [PRE]))                   # B89 is committed
        self.assertFalse(ok(ns(A5, 2, 4, 181000), [PRE]))                   # another row's seed
        self.assertFalse(ok(ns(A5, 3, 4, 180200), [PRE]))                   # not an M147 row
        for x in (42152, 43000, 184000):
            self.assertFalse(ok(ns(A5, 2, 4, x), [PRE]))
        self.assertTrue(ok(ns(R6, 2, 3, 42152, identity=True), []))
        self.assertFalse(ok(ns(A6, 2, 3, 42152, identity=True), []))
        self.assertTrue(ok(ns(A6, 4, 4, 183981, check=True), []))
        self.assertFalse(ok(ns(A5, 4, 4, 183981, check=True), []))

    def test_blocks(self):
        self.assertTrue(all(183980 <= x <= 183985 for x in m.PIPE.values()))
        self.assertFalse(any(lo <= x <= hi for x in m.PIPE.values() for lo, hi in m.USED))


if __name__ == '__main__':
    unittest.main()
