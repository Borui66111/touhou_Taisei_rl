"""Pure tests for research/rsi/m33_stay_oracle_audit.py (M33). No native library, no torch."""
import json
import pathlib
import random
import subprocess
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m33_stay_oracle_audit as m33  # noqa: E402
import m25_best_of_continuation as m25  # noqa: E402
import idle_audit  # noqa: E402
from test_oracle_lookahead import FakeEnv  # noqa: E402

EVID = HERE / 'evidence' / 'm33_stay_oracle_audit_20261130'


def step(i, move, flag, best, alive=True, inv=False, pre_deaths=0, post_deaths=0):
    return {'i': i, 'move': move, 'skill': 0, 'alive': alive, 'invulnerable': inv, 'flag': flag, 'best': best,
            'pre_deaths': pre_deaths, 'post_deaths': post_deaths}


def synthetic(seed, n=600):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        mv = rng.choice([0, 0, 0, 9, 1, 2, 5, 14])
        best = round(rng.uniform(-30, 5), 3)
        flag = m33.is_stay(mv) and rng.random() < 0.3
        out.append(step(i, mv, flag, best, alive=(i % 97 != 50)))
    return out


class Rules(unittest.TestCase):
    def test_flag_equals_idle_audit_rule(self):
        rng = random.Random(1)
        for _ in range(500):
            sc = [rng.uniform(-20, 2) for _ in range(18)]
            a = rng.randrange(18)
            row = {'seed': 1, 'episode_index': 0, 'action_index': 0, 'movement_action': a,
                   'pre': {'alive': True, 'invulnerable': False, 'risk_scores': sc, 'player_x': 0.5, 'player_y': 0.5,
                           'bullets': []}}
            try:
                m = idle_audit.analyze([row])
            except Exception:  # noqa: BLE001  (threat proxy needs fields; fall back to the rule itself)
                m = None
            ref = (a % 9 == 0) and max(sc) - sc[a] > idle_audit.REGRET_THRESHOLD
            self.assertEqual(m33.is_flagged(sc, a), ref)
            if m is not None:
                self.assertEqual(m['counts']['unjustified_stay'], int(ref))

    def test_constants(self):
        self.assertEqual(m33.REGRET_THRESHOLD, idle_audit.REGRET_THRESHOLD)
        self.assertEqual((m33.H, m33.K_HOLD, m33.HIT_RULE), (120, 8, 'alive_drop'))
        self.assertEqual(m33.CONFIG_NAME, 'M25_BESTOF_H120')
        self.assertEqual((m33.N_U, m33.N_J, m33.N_M), (100, 100, 50))
        self.assertEqual(m33.HARD_STOP, 2_500_000)
        self.assertEqual(m33.SEEDS, (47600, 47601, 47602, 47603))

    def test_seeds_disjoint(self):
        self.assertTrue(m33.check_seed_lists())
        for s in m33.SEEDS + m33.FALLBACK_SEEDS:
            self.assertNotIn(s, m33.FORBIDDEN)
        for s in (42152, 42167, 43000, 43099, 47000, 47017):
            self.assertIn(s, m33.FORBIDDEN)

    def test_verdict(self):
        V = m33.h33_verdict
        self.assertEqual(V(0.10, 0.0, True), 'TEACHER-DISAGREEMENT')
        self.assertEqual(V(0.1001, 0.0, True), 'MIXED')
        self.assertEqual(V(0.25, 0.125, True), 'REAL-DANGER')
        self.assertEqual(V(0.25, 0.126, True), 'MIXED')
        self.assertEqual(V(0.40, 0.0, True), 'REAL-DANGER')
        self.assertEqual(V(0.24, 0.0, True), 'MIXED')
        self.assertEqual(V(0.05, 0.0, False), 'INDETERMINATE')
        self.assertEqual(V(None, 0.0, True), 'INDETERMINATE')


class Selection(unittest.TestCase):
    def test_quantiles_and_bins(self):
        v = list(range(1, 101))
        e = m33.quantile_edges(v)
        self.assertEqual(e, [10, 20, 30, 40, 50, 60, 70, 80, 90])
        self.assertEqual(m33.bin_of(e, 10), 0)
        self.assertEqual(m33.bin_of(e, 11), 1)
        self.assertEqual(m33.bin_of(e, 100), 9)
        counts = [0] * 10
        for x in v:
            counts[m33.bin_of(e, x)] += 1
        self.assertEqual(counts, [10] * 10)

    def test_matched_sample_counts_and_fill(self):
        rng = random.Random(0)
        u = [float(x) for x in range(100)]
        pool = [((1, i), float(i % 50)) for i in range(400)]   # nothing above 49 -> top bins short, filled
        keys, info = m33.matched_sample(u, pool, rng, 100)
        self.assertEqual(len(keys), 100)
        self.assertEqual(len(set(keys)), 100)
        self.assertEqual(info['unfilled'], 0)
        self.assertGreater(info['filled_from_other_bins'], 0)
        keys2, _ = m33.matched_sample(u, pool, random.Random(0), 100)
        self.assertEqual(keys, keys2)

    def test_matched_sample_small_u_targets_n(self):
        keys, info = m33.matched_sample([1.0, 2.0, 3.0], [((1, i), float(i % 4)) for i in range(200)], random.Random(0), 100)
        self.assertEqual(len(keys), 100)
        self.assertEqual(sum(info['want_per_bin']), 100)

    def test_select_student(self):
        ro = {s: synthetic(s) for s in m33.SEEDS}
        sel, info = m33.select_student(ro)
        sel2, info2 = m33.select_student(ro)
        self.assertEqual((sel, info), (sel2, info2))
        by = {st: [d for d in sel if d['stratum'] == st] for st in m33.STRATA}
        self.assertEqual(len(by['U']), 100)
        self.assertEqual(len(by['J']), 100)
        self.assertEqual(len(by['M']), 50)
        idx = {(s, r['i']): r for s in ro for r in ro[s]}
        for d in sel:
            r = idx[(d['seed'], d['i'])]
            self.assertTrue(m33.vulnerable(r))
            if d['stratum'] == 'U':
                self.assertTrue(r['flag'] and m33.is_stay(r['move']))
            elif d['stratum'] == 'J':
                self.assertTrue(m33.is_stay(r['move']) and not r['flag'])
            else:
                self.assertFalse(m33.is_stay(r['move']))
        self.assertEqual(len({(d['seed'], d['i']) for d in sel}), 250)

    def test_pre_hit_flag_uses_hit_anchor(self):
        steps = [step(i, 2 if i % 3 == 0 else 0, i % 3 == 1, -10.0 - (i % 7), alive=(i < 300 or i >= 400))
                 for i in range(900)]
        sel, _ = m33.select_student({47600: steps})
        for d in sel:
            self.assertEqual(d['pre_hit'], 180 <= d['i'] <= 299)


class Outcomes(unittest.TestCase):
    def test_bestof_lazy(self):
        t_ok = {'alive': True, 'death_frame': None}
        t_bad = {'alive': False, 'death_frame': 30}
        s_ok = {'alive': True, 'death_frame': None}
        s_bad = {'alive': False, 'death_frame': 50}
        self.assertEqual(m33.bestof(t_ok, None)['witness'], 'teacher')
        self.assertEqual(m33.bestof(t_bad, s_ok)['witness'], 'student')
        b = m33.bestof(t_bad, s_bad)
        self.assertEqual((b['alive'], b['death_frame']), (False, 50))
        with self.assertRaises(ValueError):
            m33.bestof(t_bad, None)

    def test_early_stop_matches_full_continuation(self):
        for hit in (None, 3, 8, 9, 55, 119, 120):
            for action in (0, 4, 17):
                for k in (0, 8):
                    a, b = FakeEnv(hit), FakeEnv(hit)
                    full = m25.continuation_policy(a, a.obs(), action, 0, lambda o: 2, k_hold=k)
                    early = m33.continuation_early(b, b.obs(), action, 0, lambda o: 2, k_hold=k)
                    self.assertEqual((early['alive'], early['death_frame']), (full['alive'], full['death_frame']))
                    self.assertEqual(early['frames'], 120 if hit is None else hit)

    def _row(self, alive, move, scores=None):
        sc = scores or [float(-a) for a in range(18)]
        oc = {str(a): {'alive': alive[a], 'death_frame': None if alive[a] else 20, 'witness': None,
                       'teacher': {}, 'student': None} for a in range(18)}
        return {'outcomes': oc, 'scores': sc, 'move': move, 'k0': {'alive': False}}

    def test_state_metrics(self):
        alive = [False] * 18
        alive[3] = True
        m = m33.state_metrics(self._row(alive, 0))
        self.assertEqual(m['safe'], [3])
        self.assertTrue(m['chosen_fatal'] and m['f'] and m['teacher_fatal'])  # teacher argmax = 0 here
        self.assertEqual(m['oracle_label'], 3)
        self.assertTrue(m['k0_hit'])
        m = m33.state_metrics(self._row([False] * 18, 0))
        self.assertTrue(m['empty'] and m['chosen_fatal'] and not m['f'] and not m['teacher_fatal'])
        m = m33.state_metrics(self._row([True] * 18, 9))
        self.assertFalse(m['chosen_fatal'] or m['f'])

    def test_summarize(self):
        alive = [False] * 18
        alive[3] = True
        st = [m33.state_metrics(self._row(alive, 0)), m33.state_metrics(self._row([True] * 18, 0)),
              m33.state_metrics(self._row([False] * 18, 0))]
        s = m33.summarize_states(st)
        self.assertEqual((s['states'], s['f'], s['empty_safe_set'], s['chosen_fatal']), (3, 1, 1, 2))
        self.assertAlmostEqual(s['f_rate'], 1 / 3)
        self.assertAlmostEqual(s['f_rate_nonempty'], 1 / 2)

    def test_select_fidelity(self):
        labels = []
        for k in range(10):
            oc = {str(a): {'student': ({'alive': True} if a % 3 == 0 else None)} for a in range(18)}
            labels.append({'student_id': 48500 + 100 * (k % 3), 'seed': 47600, 'i': k, 'outcomes': oc, 'k0': {}})
        f = m33.select_fidelity(labels)
        self.assertEqual(f, m33.select_fidelity(labels))
        self.assertEqual([x['continuation'] for x in f], ['teacher'] * 4 + ['student'] * 4 + ['k0'] * 4)
        for x in f[4:8]:
            self.assertEqual(x['action'] % 3, 0)


class Evidence(unittest.TestCase):
    def test_precheck_evidence(self):
        p = EVID / 'checks' / 'precheck.json'
        if not p.exists():
            self.skipTest('precheck evidence not committed')
        r = json.loads(p.read_text())
        self.assertTrue(r['pass'] and r['identity']['pass'] and r['fidelity']['pass'] and r['pipecheck']['pass'])
        self.assertGreaterEqual(r['fidelity']['pairs'], 12)

    def test_recompute(self):
        if not (EVID / 'result.json').exists():
            self.skipTest('M33 result not committed yet')
        p = subprocess.run([sys.executable, str(HERE / 'm33_stay_oracle_audit.py'), 'recompute', '--out-dir', str(EVID)],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn('"recompute_identical": true', p.stdout)


if __name__ == '__main__':
    unittest.main()
