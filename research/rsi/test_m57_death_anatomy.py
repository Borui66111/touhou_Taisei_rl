"""Pure tests for research/rsi/m57_death_anatomy.py (no simulator, no torch)."""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m57_death_anatomy as m  # noqa: E402

EVID = HERE / 'evidence' / 'm57_death_anatomy_20261201'


def tr(alive, inv=None):
    """Trace rows from a pre-alive sequence; post alive = next pre alive."""
    inv = inv or [False] * len(alive)
    rows = []
    for i in range(len(alive)):
        nxt = alive[i + 1] if i + 1 < len(alive) else alive[i]
        rows.append({'pre': {'alive': alive[i], 'invulnerable': inv[i]}, 'post': {'alive': nxt}})
    return rows


class Pure(unittest.TestCase):
    def test_hits_and_plan(self):
        alive = [True] * 70 + [False] * 5 + [True] * 100 + [False] * 3 + [True] * 5
        inv = [False] * 70 + [False] * 5 + [True] * 20 + [False] * 80 + [False] * 8
        rows = tr(alive, inv)
        self.assertEqual(m.hits(rows), [69, 174])
        self.assertEqual(m.respawn_end(rows, 69), 95)
        plan = m.state_plan(rows)
        got = {(p['hit'], p['k']): (p['s'], p['skip']) for p in plan}
        self.assertEqual(got[(69, 1)], (68, None))
        self.assertEqual(got[(69, 60)], (9, None))
        self.assertEqual(got[(174, 60)], (114, None))
        rows2 = tr([True] * 10 + [False] + [True] * 30)
        p2 = {(p['hit'], p['k']): p['skip'] for p in m.state_plan(rows2)}
        self.assertEqual(p2[(9, 15)], 'before_frame0')
        self.assertIsNone(p2[(9, 1)])
        rows3 = tr([True] * 70 + [False] * 2 + [True] * 20 + [False] * 2 + [True] * 3)
        p3 = {(p['hit'], p['k']): p['skip'] for p in m.state_plan(rows3)}
        self.assertEqual(p3[(91, 60)], 'before_previous_respawn_end')
        self.assertIsNone(p3[(91, 15)])

    def test_verdict_thresholds(self):
        self.assertEqual(m.verdict(0.10), 'DODGE-LIMITED (H57 SUPPORTED)')
        self.assertEqual(m.verdict(0.30), 'SKILL-NEEDED (H57 FALSIFIED)')
        self.assertEqual(m.verdict(0.2), 'MIXED')
        self.assertEqual(m.verdict(None), 'INDETERMINATE')

    def test_best_of_and_wilson(self):
        t = {str(a): {'alive': a in (1, 2)} for a in range(18)}
        s = {str(a): {'alive': a == 5} for a in range(18) if a not in (1, 2)}
        safe, wit = m.best_of_safe(t, s)
        self.assertEqual(safe, [1, 2, 5])
        self.assertEqual(wit[5], 'student')
        self.assertEqual(m.wilson(0, 10)[0], 0.0)
        lo, hi = m.wilson(5, 10)
        self.assertTrue(lo < 0.5 < hi)

    def test_aggregate(self):
        def h(fam, seg, n1, n15, n60, av15=False):
            return {'family': fam, 'segment': seg, 'safe_n': {'1': n1, '15': n15, '60': n60},
                    'avoidable': {'1': False, '15': av15, '60': False}}
        per = [h('E23', 'boss_a0', 0, 0, 3), h('E23', 'opening', 0, 4, 9, True), h('E22c', 'boss_a2', 2, 5, None)]
        a = m.aggregate(per)
        self.assertAlmostEqual(a['p_trap'], 0.3333)
        self.assertEqual(a['verdict'], 'SKILL-NEEDED (H57 FALSIFIED)')
        self.assertEqual(a['offsets']['60']['skipped'], 1)
        self.assertEqual(a['boss_fight']['n'], 2)
        self.assertEqual(a['late_recoverability']['x'], 1)
        self.assertEqual(a['offsets']['15']['avoidable_error']['x'], 1)

    def test_committed_m51_hits(self):
        t = m.m51_hit_table()
        self.assertEqual(sum(len(v) for c in t.values() for v in c.values()), 152)
        eps = m.planned_episodes()
        self.assertLessEqual(m.worst_case(eps), m.HARD_STOP)

    def test_seed_guards(self):
        self.assertFalse(set(m.SEEDS) & m.SEALED)
        self.assertEqual(m.SEEDS, list(range(42152, 42168)))


@unittest.skipUnless((EVID / 'result.json').exists(), 'M57 evidence not present')
class Evidence(unittest.TestCase):
    def test_recompute(self):
        r = m.finalize(EVID, write=False)
        import json
        self.assertEqual(r, json.loads((EVID / 'result.json').read_text()))


if __name__ == '__main__':
    unittest.main()
