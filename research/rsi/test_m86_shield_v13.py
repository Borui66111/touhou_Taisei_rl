"""Tests for research/rsi/m86_shield_v13.py (pure parts; no simulator, no torch).

Step 0 of M86 (brief 2026-12-09-g, fail closed): tti_shield.py sha256 pinned; the v1.3 TTI is computed from the current
snapshot only (AST: one obs_tskill3.tskill3_block call, schema SCHEMA_V13, velocity_mode 'exported', no prev_snapshot,
no fork / oracle / future-frame names); SHIELD-v13 = SHIELD-v1 on the committed no-laser fixture states."""
import ast
import hashlib
import pathlib
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m86_shield_v13 as m  # noqa: E402

SRC = (HERE / 'm86_shield_v13.py').read_text()
FIXTURE = m.OUT_DIR / 'checks' / 'fixture_no_laser_and_laser.jsonl.gz'


def _func(name):
    for n in ast.walk(ast.parse(SRC)):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name:
            return n
    raise KeyError(name)


class Step0(unittest.TestCase):
    def test_tti_shield_pinned(self):
        h = hashlib.sha256((HERE / 'tti_shield.py').read_bytes()).hexdigest()
        self.assertEqual(h, m.TTI_SHIELD_SHA256)

    def test_v13_current_snapshot_only(self):
        f = _func('tti_v13_of')
        calls = [n for n in ast.walk(f) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr == 'tskill3_block']
        self.assertEqual(len(calls), 1)
        kw = {k.arg: k.value for k in calls[0].keywords}
        self.assertNotIn('prev_snapshot', kw)
        self.assertEqual(set(kw), {'schema', 'velocity_mode'})
        self.assertEqual(kw['schema'].attr, 'SCHEMA_V13')
        self.assertEqual(kw['velocity_mode'].value, 'exported')
        self.assertEqual([a.id for a in calls[0].args], ['snapshot'])

    def test_no_fork_or_oracle_names(self):
        banned = {'get_state', 'fork', 'fork_lookahead', 'oracle', 'continuation', 'replay_to', 'oracle_lookahead',
                  'prev_snapshot', 'future'}
        for name in ('tti_v13_of', 'ShieldGuardV13', 'install_v13'):
            f = _func(name)
            names = {n.attr for n in ast.walk(f) if isinstance(n, ast.Attribute)}
            names |= {n.id for n in ast.walk(f) if isinstance(n, ast.Name)}
            self.assertFalse(names & banned, (name, names & banned))

    def test_guard_replaces_only_tti_block(self):
        f = _func('ShieldGuardV13')
        src = ast.get_source_segment(SRC, f)
        self.assertIn('x13 = x[:TTI_LO] + list(t13) + x[TTI_HI:]', src)
        self.assertIn('fail closed', src)
        self.assertEqual((m.TTI_LO, m.TTI_HI), (552, 570))

    @unittest.skipUnless(FIXTURE.exists(), 'fixture committed with the checks')
    def test_fixture_no_laser_identity(self):
        rows = m.read_gz(FIXTURE)
        nl = [r for r in rows if not r['has_laser']]
        self.assertGreater(len(nl), 50)
        for r in nl:
            self.assertEqual(r['x_tti1'], r['x_tti13'])
            a1, a13 = m.shield_pair(r)
            self.assertEqual(a1, a13)
        for r in rows:
            self.assertEqual(m.shield_pair(r), (r['a1'], r['a13']))


class Seeds(unittest.TestCase):
    def test_blocks(self):
        for s in m.CP1_S3 + m.CP1_N + [m.CHECK_SEED]:
            self.assertTrue(m.BLOCK[0] <= s <= m.BLOCK[1])
        self.assertTrue(110000 <= m.BLOCK[0] and m.BLOCK[1] <= 119999)
        self.assertEqual(len(m.CP1_S3), 16)
        self.assertEqual(len(m.CP1_N), 8)
        self.assertFalse(set(m.CP1_S3 + m.CP1_N) & (m.SEALED | set(m.CP2_DEV)))
        self.assertEqual(m.CP2_DEV, list(range(42152, 42168)))


class Rules(unittest.TestCase):
    @staticmethod
    def vals(v1, v13):
        return {c: {'v1': [a] * 16, 'v13': [b] * 16} for c, a, b in zip(m.E28R, v1, v13)}

    MECH = {'v1': {'alive_decisions': 1000, 'stay': 300, 'overrides': 30},
            'v13': {'alive_decisions': 1000, 'stay': 350, 'overrides': 40}}

    def test_value20_and_10(self):
        self.assertEqual(m.value20({'cleared': True, 'alive_frames': 15000}), 20000)
        self.assertEqual(m.value20({'cleared': False, 'alive_frames': 17000}), 17000)
        self.assertEqual(m.value10({'decisions': 12000, 'report': {'alive_frames': 11000}}), 10000)
        self.assertEqual(m.value10({'decisions': 8000, 'report': {'alive_frames': 7900}}), 7900)

    def test_cp1_pass_unambiguous(self):
        r = m.cp1_rule(self.vals([10000, 10000, 10000], [11500, 11000, 11200]), 0, self.MECH)
        self.assertTrue(r['pass'])
        self.assertTrue(r['unambiguous_pass'])

    def test_cp1_ratio_fail(self):
        r = m.cp1_rule(self.vals([10000, 10000, 10000], [10400, 10400, 10400]), 0, self.MECH)
        self.assertFalse(r['conditions']['arm_ratio'])
        self.assertFalse(r['pass'])

    def test_cp1_floor_and_improved(self):
        r = m.cp1_rule(self.vals([10000, 10000, 10000], [13000, 12000, 9600]), 0, self.MECH)
        self.assertFalse(r['conditions']['floor'])
        self.assertEqual(r['improved'], 2)
        self.assertTrue(r['conditions']['improved'])
        self.assertFalse(r['unambiguous_by_condition']['improved'])

    def test_cp1_guards(self):
        v = self.vals([10000] * 3, [12000] * 3)
        self.assertFalse(m.cp1_rule(v, 1, self.MECH)['pass'])
        mech = {'v1': self.MECH['v1'], 'v13': {'alive_decisions': 1000, 'stay': 300, 'overrides': 81}}
        self.assertFalse(m.cp1_rule(v, 0, mech)['conditions']['override_rate'])
        mech = {'v1': self.MECH['v1'], 'v13': {'alive_decisions': 1000, 'stay': 401, 'overrides': 40}}
        self.assertFalse(m.cp1_rule(v, 0, mech)['conditions']['stay_share'])
        mech = {'v1': self.MECH['v1'], 'v13': {'alive_decisions': 1000, 'stay': 400, 'overrides': 80}}
        r = m.cp1_rule(v, 0, mech)
        self.assertTrue(r['pass'])
        self.assertFalse(r['unambiguous_pass'])

    def test_cp2_verdicts(self):
        easy_ok = {'clears': 48, 'deaths': 4, 'episodes': 48}
        self.assertEqual(m.cp2_rule(self.vals([10000] * 3, [10600] * 3), easy_ok, True)['verdict'], 'SUPPORTED')
        self.assertEqual(m.cp2_rule(self.vals([10000] * 3, [10300] * 3), easy_ok, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.cp2_rule(self.vals([10000] * 3, [9900] * 3), easy_ok, True)['verdict'], 'FALSIFIED')
        self.assertEqual(m.cp2_rule(self.vals([10000] * 3, [12000] * 3), easy_ok, False)['verdict'], 'FALSIFIED')
        bad = {'clears': 46, 'deaths': 4, 'episodes': 48}
        self.assertEqual(m.cp2_rule(self.vals([10000] * 3, [12000] * 3), bad, True)['verdict'], 'INDETERMINATE')
        self.assertEqual(m.CP2_RATIO, Fraction(105, 100))

    def test_no_laser_identity(self):
        rows = [[1, 1, 0, None, None, 0, 1, 0], [2, 3, 1, 5, None, 1, 2, 1]]
        r = m.no_laser_identity(rows)
        self.assertTrue(r['pass'])
        self.assertEqual((r['no_laser'], r['laser'], r['laser_action_differs']), (1, 1, 1))
        self.assertFalse(m.no_laser_identity([[1, 2, 1, 5, None, 0, 1, 1]])['pass'])

    def test_shield_pair(self):
        f = {'x_tti1': [0.0] * 18, 'x_tti13': [0.0] * 18, 'masked_logits': [0.0] * 18, 'chosen': 0}
        f['x_tti13'] = [1.0 - 5 / 60] + [0.0] * 17
        self.assertEqual(m.shield_pair(f), (0, 1))


if __name__ == '__main__':
    unittest.main()
