"""Tests for research/rsi/m145_short_fresh.py (M145: SHORT-143 vs LATEH-125 on the M144 CP1 seeds): binding and pins, criteria from
brief 2026-12-16 lane A 2, queue / shards / stops, seed gates. Imports only; no native library."""
import argparse
import hashlib
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m145_short_fresh as m  # noqa: E402

PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M145 preregistration (lane A)'}
PRE144 = {'event_id': 'T-0', 'kind': 'experiment_plan', 'intervention': 'M144 preregistration (lane B)'}
ARM5, ARM6 = 'm145_short143stack_of_48500', 'm145_short143stack_of_48600'
REF6 = 'm139_lateh125stack_of_48600'


def ns(cand, stage, diff, seed, dev=False, identity=False, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check,
                              arm=arm)


def data(d, ratio, row='s3h'):
    v = {g: {m.REF: [1000] * 96, m.ARM: [int(1000 * ratio)] * 96} for g in m.ROWS}
    c = {g: {m.REF: 30, m.ARM: 30} for g in m.ROWS}
    c[row][m.ARM] += d
    return v, c


class Binding(unittest.TestCase):
    def test_bind(self):
        m.check_pins()
        m.e9.bind()                                         # what the child does again: stays on M145
        self.assertEqual((m.m112.TASK_ID, m.m112.ME, m.m112.OUT_DIR), ('M145', m.ME, m.OUT_DIR))
        self.assertIs(m.m112.seed_allowed, m.seed_allowed)
        self.assertIs(m.m112.model_path, m.model_path)
        self.assertEqual({g: m.m112.STAGES[g][:3] for g in m.ROWS},
                         {'s3h': (3, 3, 20_000), 's4h': (4, 3, 20_000), 's4n': (4, 2, 20_000), 's3l': (3, 4, 20_000)})

    def test_models(self):
        for c in m.ALL_CANDS:
            want = m.committed_model_sha(c)
            self.assertIsNotNone(want)
            self.assertEqual(hashlib.sha256(pathlib.Path(m.model_path(c)).read_bytes()).hexdigest(), want)
        self.assertEqual({m.committed_model_sha(m.cand(p, m.ARM)) for p in m.PARENTS}, set(m.SHORT_SHA.values()))
        self.assertEqual({m.committed_model_sha(m.cand(p, m.REF)) for p in m.PARENTS}, set(m.m144.LATEH_SHA.values()))
        self.assertIn('train-short-48600', str(m.model_path(ARM6)))
        with self.assertRaises(ValueError):
            m.who_of_arm('m143_longstack_of_48600')

    def test_identity_sources(self):
        self.assertEqual(sorted(m.IDENTITIES), ['arm_s3h', 'ref_s4h'])
        for v in m.IDENTITIES.values():
            self.assertTrue(pathlib.Path(f'{v[4]}.json').exists())

    def test_committed_ref(self):
        eps = m.load_ref('s3l')
        self.assertEqual((len(eps), m.m144.report(eps, 's3l')['genuine_clears']), (96, m.REF_CLEARS['s3l']))
        self.assertEqual({x['ep']['task'] for x in eps}, {'M144'})


class Rules(unittest.TestCase):
    def test_final(self):
        f = lambda d, r, gen=True, rep=True: m.final_rule(*data(d, r), gen, rep)['verdict']   # noqa: E731
        self.assertEqual([f(20, 1.04), f(19, 1.2), f(40, 1.039), f(1, 1.0), f(0, 1.5), f(40, 0.999), f(-5, 1.1)],
                         ['SUPPORTED', 'INDETERMINATE', 'INDETERMINATE', 'INDETERMINATE', 'FALSIFIED', 'FALSIFIED',
                          'FALSIFIED'])
        self.assertEqual((f(20, 1.04, False), f(20, 1.04, True, False)), ('INDETERMINATE', 'INDETERMINATE'))

    def test_base_rule(self):
        b = [m.final_rule(*data(d, 1.05), True, True)['base_of_next_training_task'] for d in (20, 19, 0)]
        self.assertEqual(b, ['SHORT-143', 'LATEH-125', 'LATEH-125'])

    def test_r_and_rows(self):
        v, c = data(10, 1, 's4n')
        v['s4n'] = {m.REF: [10_000] * 96, m.ARM: [10_300] * 96}
        c['s3h'][m.ARM] -= 10
        r = m.final_rule(v, c, True, True)
        self.assertEqual((r['R'], r['D'], r['pairs']), (Fraction(403, 400), 0, 384))
        self.assertEqual(r['row_claims'], {'s3h': 'REF_HOLDS', 's4h': 'TIED', 's4n': 'ARM_HOLDS', 's3l': 'TIED'})


class Queue(unittest.TestCase):
    def test_same_queue_as_the_ref(self):
        s, r = m.run_specs(), m.m144.run_specs('cp1')
        self.assertEqual([(x[0], *x[2:]) for x in s], [(x[0], *x[2:]) for x in r])
        self.assertEqual([m.lineage_of(x[1]) for x in s], [m.lineage_of(x[1]) for x in r])
        self.assertEqual((len(s), len({(x[0], x[1], x[4]) for x in s}), {m.who_of_arm(x[1]) for x in s}), (384, 384, {m.ARM}))

    def test_stops(self):
        self.assertEqual({m.shard_worst(i) for i in range(m.SHARDS)}, {32 * 20_015})
        r = m.shard_stops(m.CHECKS_LIMIT)
        self.assertTrue(r['ok'] and r['total_if_all_stop'] <= 8_000_000)
        self.assertFalse(m.shard_stops(300_000)['ok'])


class Gates(unittest.TestCase):
    def test_seeds(self):
        ok = m.seed_allowed
        self.assertTrue(ok(ns(ARM5, 3, 3, 169200), [PRE]))
        self.assertFalse(ok(ns(ARM5, 3, 3, 169200), [PRE144]))
        self.assertFalse(ok(ns(ARM5, 3, 3, 169232), [PRE]))
        self.assertFalse(ok(ns(REF6, 3, 3, 169200), [PRE]))                 # REF is committed
        self.assertFalse(ok(ns(ARM5, 4, 3, 169200), [PRE]))                 # another row's seed
        self.assertFalse(ok(ns(ARM5, 3, 3, 42152), [PRE]))
        self.assertFalse(ok(ns(ARM5, 3, 3, 42152, dev=True), [PRE]))
        self.assertFalse(ok(ns(ARM5, 3, 3, 43048), [PRE]))
        self.assertFalse(ok(ns(ARM5, 2, 4, 180000), [PRE]))                 # not an M145 row
        self.assertTrue(ok(ns(ARM6, 3, 3, 174300, identity=True), []))
        self.assertTrue(ok(ns(REF6, 4, 3, 169300, identity=True), []))
        self.assertFalse(ok(ns(ARM6, 4, 3, 169300, identity=True), []))
        self.assertTrue(ok(ns(ARM6, 4, 2, 175990, check=True), []))
        self.assertTrue(ok(ns(ARM6, 3, 4, 175991, check=True), []))
        self.assertFalse(ok(ns(ARM5, 3, 4, 175991, check=True), []))
        self.assertFalse(ok(ns(ARM6, 3, 4, 175990, check=True), []))

    def test_blocks(self):
        self.assertTrue(all(175990 <= x <= 175999 for x in m.PIPE.values()))
        self.assertFalse(any(lo <= x <= hi for x in m.PIPE.values() for lo, hi in m.USED))
        self.assertFalse(any(x in m.m144.SEALED for g in m.ROWS for x in m.STAGES[g][3]))
        self.assertEqual(m.SEED_OWNERS, {'s3h': {'M141', 'M144'}, 's4h': {'M141', 'M144'}, 's4n': {'M140', 'M144'},
                                         's3l': {'M142', 'M144'}})


if __name__ == '__main__':
    unittest.main()
