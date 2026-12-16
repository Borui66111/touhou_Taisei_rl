"""Tests for research/rsi/std_stack.py (the DB + HOLD1 + LIFE5 composition): pins, call order and switches of install(), attach() on committed episodes,
the identity gate, the committed evidence. Imports only; no native library."""
import argparse
import json
import pathlib
import sys
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import std_stack as s  # noqa: E402


def ns(cand, stage, diff, seed, dev=False, identity=True, check=False, arm='bomb'):
    return argparse.Namespace(cand=cand, stage=stage, difficulty=diff, seed=seed, dev=dev, identity=identity, check=check, arm=arm)


class Compose(unittest.TestCase):
    def test_import_does_not_bind(self):
        s.check_pins()
        self.assertIn(s.e9.TASK_ID, ('M156', 'STDSTACK'))                          # STDSTACK only after bind() in another test
        self.assertEqual(s.STANDARD, dict.fromkeys(s.SWITCHES, True))

    def test_order_and_switches(self):
        """Same calls, same order as the pinned children: stage observer, learned layer, DB, HOLD, comb fork, LIFE5."""
        calls = []

        def f(name, ret=None):
            return lambda *a: calls.append((name, *a)) or ret
        for db in (True, False):
            for hold in (True, False):
                for life in (True, False):
                    calls.clear()
                    with mock.patch.object(s.m104, 'install_stage_obs', f('stage')), mock.patch.object(s.m112, 'install_learned', f('learned', 'L')), \
                            mock.patch.object(s.m150, 'install_db', f('db')), mock.patch.object(s.m152, 'install_hold', f('hold')), \
                            mock.patch.object(s.m121, 'install_comb', f('comb')), mock.patch.object(s.m156, 'install_life5', f('life5')):
                        s.install(5, 'x', db=db, hold1=hold, life5=life)
                    self.assertEqual(calls, [('stage', 5), ('learned', 'x'), ('db', 'x', db), ('hold', 'x', 'hold1' if hold else 'ref', 'L'), ('comb', 'x', True),
                                             ('life5', 'x', life)])


class Gate(unittest.TestCase):
    def test_only_the_identity_episodes(self):
        ok = s.seed_allowed
        for w, (g, p, x, _) in s.IDENTITY.items():
            st, d = s.STAGES[g][:2]
            self.assertTrue(ok(ns(s.cand(p, w), st, d, x)))
            self.assertFalse(ok(ns(s.cand(p, w), st, d, x, identity=False)))
            self.assertFalse(ok(ns(s.cand(p, w), st, d, x, check=True)))
            self.assertFalse(ok(ns(s.cand(p, w), st, d, x, dev=True)))
            self.assertFalse(ok(ns(s.cand(p, w), st, d, x + 1)))
            self.assertFalse(ok(ns(s.cand(48600, w), st, d, x)))
            for v in s.PLAYED:
                self.assertEqual(ok(ns(s.cand(p, v), st, d, x)), v == w)
        self.assertFalse(ok(ns('m156_life5_short143_of_48700', 5, 4, 186207)))
        with self.assertRaises(ValueError):
            s.cand(48600, 'std')

    def test_binding(self):
        s.bind()
        self.assertEqual((s.m112.TASK_ID, s.m112.OUT_DIR), ('STDSTACK', s.OUT_DIR))
        for c in s.ALL_CANDS:
            self.assertEqual(s.m112.committed_model_sha(c), s.m145.SHORT_SHA[s.e9.lineage_of(c)])
        self.assertEqual(s.LIMIT, sum(v[2] + 15 for v in s.STAGES.values()))


class Evidence(unittest.TestCase):
    def test_rule_acted(self):
        for w, (_, _, _, ref) in s.IDENTITY.items():
            self.assertTrue(s.rule_acted(w, s.RESULTS / ref))

    def test_committed_check(self):
        f = s.OUT_DIR / 'check.json'
        if not f.exists():
            self.skipTest('identity evidence not committed yet')
        r = json.loads(f.read_text())
        self.assertTrue(r['pass'] and r['identities_are_the_shortest'])
        self.assertEqual(r['driver']['std_stack.py'], s.fec.sha256(HERE / 'std_stack.py'))
        self.assertEqual({w: x['switches'] for w, x in r['identity'].items()}, s.PLAYED)
        s.bind()
        for w, (g, p, x, ref) in s.IDENTITY.items():
            pre = s.OUT_DIR / 'identity' / g / s.cand(p, w) / s.BOMB / str(x)
            self.assertTrue(all(s.compare(pre, s.RESULTS / ref).values()))
            ep = s.attach(s.m150._load(s.OUT_DIR, 'identity', g, s.TASK_ID, [s.cand(p, w)], [x]), **s.PLAYED[w])[0]
            self.assertEqual(ep['switches'], s.PLAYED[w])
            with self.assertRaises(RuntimeError):                                  # the wrong switches are refused
                s.attach([dict(ep)], **{**s.PLAYED[w], 'life5': not s.PLAYED[w]['life5']})


if __name__ == '__main__':
    unittest.main()
