"""Pure tests for M157 (m157_swept_inputs.py wrapper + training driver, m157_swept_eval.py evaluation driver); no simulator."""
import json
import math
import pathlib
import subprocess
import sys
import tempfile
import types
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest('numpy missing')
import m157_swept_eval as ev  # noqa: E402
import m157_swept_inputs as tr  # noqa: E402
from native_rl import obs_tskill3 as t3  # noqa: E402

NS = types.SimpleNamespace
PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M157 preregistration (lane B)', 'status': 'planned'}
CP1 = {'event_id': 'T-2', 'kind': 'measurement', 'intervention': 'M157 CP1 x', 'status': 'succeeded', 'metrics': {'checkpoint': 'CP1', 'cp1_unambiguous': True}}


def xy(x, y):
    return NS(x=float(x), y=float(y))


def snapshot(rng=None, n=40, player=(240.0, 400.0), vel=None, lasers=0, rows=None):
    """A synthetic raw snapshot with the attributes the v1 block and the swept test read."""
    pr = []
    for r in rows or []:
        pr.append(NS(position=xy(*r[0]), velocity=xy(*r[1]), previous_position=xy(*r[0]), collision_size=xy(*r[2]), angle=float(r[3]), category=1,
                     flags=0))
    for _ in range(n if rows is None else 0):
        sp, a = rng.uniform(0, 30), rng.uniform(0, 2 * math.pi)
        v = vel if vel is not None else (sp * math.cos(a), sp * math.sin(a))
        pr.append(NS(position=xy(*rng.uniform((0, 0), (480, 560))), velocity=xy(*v), previous_position=xy(0, 0),
                     collision_size=xy(*rng.uniform(2, 20, 2)), angle=float(rng.uniform(-4, 4)), category=int(rng.random() < 0.9), flags=0))
    pts, ls = [], []
    for _ in range(lasers):
        k = len(pts)
        for _ in range(4):
            pts.append(NS(position=xy(*rng.uniform((0, 0), (480, 560))), half_width=float(rng.uniform(1, 12)), time=0.0, flags=0))
        ls.append(NS(first_point=k, point_count=4, collision_active=bool(rng.random() < 0.8)))
    items = [NS(position=xy(*rng.uniform((0, 0), (480, 560))), item_type=3) for _ in range(3)] if rng is not None else []
    st = NS(player=NS(position=xy(*player), velocity=xy(1.0, -2.0)))
    return st, {'projectiles': pr, 'lasers': ls, 'laser_points': pts, 'items': items}


def swept_block(**kw):
    rec = tr.Record(**kw)
    return tr.make_block(t3.tskill3_block, t3.first_hit_frames, rec), rec


def key(f):
    return np.where(np.asarray(f) > 0, f, 99).astype(int)


class Wrapper(unittest.TestCase):
    def test_never_later_other_entries_and_independent(self):
        rng = np.random.default_rng(1)
        block, rec = swept_block(compare=-1, independent=True)
        changed = 0
        for i in range(60):
            s = snapshot(rng, n=int(rng.integers(0, 120)), player=rng.uniform((16, 16), (464, 544)), lasers=int(rng.integers(0, 3)))
            old, new = t3.tskill3_block(s), block(s)
            self.assertEqual(old[:6] + old[24:], new[:6] + new[24:])
            changed += old != new
            self.assertTrue((key(rec.frames[-1]) <= key(tr.frames_of(old[6:24]))).all())
            self.assertEqual(new[6:24], t3.encode_tti(rec.frames[-1]))
        self.assertGreater(changed, 10)
        self.assertEqual((rec.calls, rec.brute_bad), (60, 0))

    def test_equal_when_nothing_moves_relative_to_the_player(self):
        rng = np.random.default_rng(2)
        block, rec = swept_block()
        for _ in range(20):
            s = snapshot(rng, n=80, vel=(0.0, 0.0))
            old = t3.tskill3_block(s)
            new = block(s)
            self.assertEqual((old[6], old[15]), (new[6], new[15]))                       # actions 0 and 9: stay, static bullets
        for a in (1, 5, 13):                                                             # bullets that move exactly like the held action
            s = snapshot(rng, n=80, player=(240.0, 300.0), vel=t3.action_velocity(a))
            inside = [k for k in range(60) if 16 < 240 + t3.action_velocity(a)[0] * k < 464 and 16 < 300 + t3.action_velocity(a)[1] * k < 544]
            old, new = tr.frames_of(t3.tskill3_block(s)[6:24])[a], tr.frames_of(block(s)[6:24])[a]
            self.assertTrue(old == new or max(old, new) > len(inside))

    def test_laser_part_is_v1(self):
        rng = np.random.default_rng(3)
        block, _ = swept_block()
        for _ in range(20):
            s = snapshot(rng, n=0, lasers=3)
            self.assertEqual(t3.tskill3_block(s), block(s))

    def test_fast_bullet_jumps_over_the_player(self):
        s = snapshot(rows=[((240, 385), (0, 30), (8, 8), 0.0)])                          # y 385 -> 415 in one frame, player at 400
        block, rec = swept_block()
        self.assertEqual(t3.tskill3_block(s)[6], 0.0)
        self.assertEqual(tr.frames_of(block(s)[6:24])[0], 1)

    def test_fails_closed(self):
        block, _ = swept_block()
        s = snapshot(np.random.default_rng(0), n=3)
        self.assertRaises(RuntimeError, block, s, schema=t3.SCHEMA_V11)
        before = t3.first_hit_frames
        self.assertRaises(Exception, block, (s[0], {}))
        self.assertIs(t3.first_hit_frames, before)

    def test_install_rebinds_the_one_call(self):
        src = (HERE / 'e23_tskill3_aux.py').read_text()
        self.assertEqual(src.count('t3.tskill3_block(snapshot)'), 1)
        out = subprocess.run([sys.executable, '-c', f'import sys; sys.path[:0] = [{str(HERE)!r}, {str(HERE.parents[1] / "my_test")!r}]; import m157_swept_inputs as m; '
                              'from native_rl import obs_tskill3 as t3; a = t3.tskill3_block; r = m.install_swept(); print(t3.tskill3_block is not a, r.calls)\n'
                              'try: m.install_swept()\nexcept RuntimeError: print("once")'], capture_output=True, text=True)
        self.assertEqual(out.stdout.split(), ['True', '0', 'once'], out.stderr)


class Records(unittest.TestCase):
    def phase(self):
        steps = [{'ep': 1, 'k': k, 'alive': True, 'move': 2} for k in range(3)] + [{'ep': 2, 'k': k, 'alive': k < 2, 'move': 0} for k in range(3)]
        rec = tr.Record(compare=-1)
        for i in range(8):                                                               # 2 resets + 6 steps
            f = np.zeros(18, np.uint8)
            f[2], f[0] = 10 + i, 5
            rec.frames.append(f)
            g = f.copy()
            g[2] = f[2] + (i >= 5)
            rec.old.append(g)
            rec.calls += 1
        ix = tr.call_index(steps)
        X = np.zeros((6, 612), np.float32)
        X[:, tr.TTI] = tr.encoded(np.stack(rec.frames)[ix])
        rows = [[s['move'], 0 if s['move'] else 2, int(g == 1), int(rec.frames[ix[g]][s['move']]), 5 if g == 1 else None, 0] for g, s in enumerate(steps)]
        return steps, rec, X, rows

    def test_phase_record(self):
        steps, rec, X, rows = self.phase()
        self.assertEqual(tr.call_index(steps), [0, 1, 2, 4, 5, 6])
        r, F = tr.phase_record(X, steps, rows, rec)
        self.assertTrue(r['ok'])
        self.assertEqual((r['first_difference'], r['shield_mismatches'], r['calls_ok']), (4, 0, True))
        rows[3][3] = 7
        self.assertFalse(tr.phase_record(X, steps, rows, rec)[0]['ok'])
        rows[3][3] = int(F[3][0])
        X[2, 560] = 0.5
        self.assertFalse(tr.phase_record(X, steps, rows, rec)[0]['ok'])

    def test_prefix_limit(self):
        self.assertEqual([tr.prefix_limit(x) for x in (None, 0, 37, 600)], [512, 0, 37, 512])

    def test_gate(self):
        steps = [{'ep': 1, 'alive': True, 'move': 3}] * 20
        F, O = np.zeros((20, 18), int), np.zeros((20, 18), int)
        F[19][3], F[15][3], O[15][3] = 1, 7, 8
        h = tr.gate_rows([{'step': 19, 'killer': 'projectile_swept_only'}, {'step': 2, 'killer': 'laser'}], F, O, steps)
        self.assertEqual(h[0]['d'], {'1': {'old': False, 'swept': True}, '5': {'old': False, 'swept': True}, '15': {'old': False, 'swept': False}})
        self.assertEqual(sorted(h[1]['d']), ['1'])
        t = tr.gate_table(h)
        self.assertEqual((t['projectile_hits'], t['gate_pass'], t['by_d']['1']['share_swept']), (1, True, 1.0))

        def g(old, new, n=100):
            return tr.gate_table([{'killer': 'projectile_end', 'd': {'1': {'old': i < old, 'swept': i < new}}} for i in range(n)])['gate_pass']
        self.assertEqual([g(20, 40), g(20, 39), g(21, 41), g(0, 40), g(10, 39)], [True, False, False, True, False])
        self.assertFalse(tr.gate_table([])['gate_pass'])

    def test_change_stats(self):
        F, O = np.full((3, 18), 10), np.full((3, 18), 10)
        F[0, 0], F[2, 1], O[1, 4] = 9, 5, 0
        s = tr.change_stats(F, O, [{'alive': True}, {'alive': True}, {'alive': False}])
        self.assertEqual(s, {'alive': 2, 'inputs_changed': 2, 'decisions_changed': 2, 'moved_later': 0})


class Wiring(unittest.TestCase):
    def wired(self, code, seg=1):
        r = subprocess.run([sys.executable, '-c', f'import sys, json; sys.path.insert(0, {str(HERE)!r}); import m157_swept_inputs as tr; m143 = tr.wire({seg}); ' + code],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_recipe_is_m149s(self):
        x = self.wired('m = tr.m149; print(json.dumps([m143.START, m143.LO, m143.HI, m143.ARMS, m143.JOBS, {str(k): v for k, v in m143.BLOCK143.items()}, '
                       '[list(m143.m143_sd(j)) for j in range(144, 180)], m143.cand(48500, "swt"), {str(k): v for k, v in m143.CAPS["swt"].items()}, m143.TRAIN_JOB_STOP]))')
        self.assertEqual(x[:4], [143, 144, 179, ['swt']])
        self.assertEqual(x[4]['train'], 'm157-train-20261216')
        self.assertEqual(x[5], {'48500': 176000, '48600': 176800, '48700': 177600})
        self.assertEqual(x[6], [list(tr.m149.SCHEDULE[j % 12]) for j in range(144, 180)])
        self.assertEqual(x[7:], ['m157_swt_of_48500', {str(s): 10000 for s in (2, 3, 4, 5, 6)}, 1_104_000])

    def test_audit_sources_are_this_tasks_chain(self):
        x = self.wired('print(json.dumps([str(m143.wire114().hn_src(48600)), str(tr.chain_dir(48600)), list(m143.wire114().hn_sd(151)), '
                       'm143.wire114().m110mod().BLOCK110[48600], m143.wire114().START]))', 2)
        self.assertEqual(x[0], x[1])
        self.assertIn('m157-train-20261216/train-swt-48600/m157_swt_of_48600', x[1])
        self.assertEqual(x[2:], [[5, 2], 176800, 179])

    def test_constants(self):
        self.assertEqual({p: tr.m149.SCHEDULE[j % 12] for p, j in tr.AUDIT.items()}, {48500: (3, 4), 48600: (5, 2), 48700: (4, 4)})
        self.assertTrue(all('m149-seg1-20261216' in str(d) for d in tr.CTRL_DIR.values()))
        self.assertLessEqual(tr.CHECKS_STOP + ev.CHECKS_LIMIT, 700_000)


class Evaluation(unittest.TestCase):
    def test_gates(self):
        a, z, c, sh = (ev.cand(48500, w) for w in (ev.ARM, ev.ZERO, ev.CTRL, 'short143'))
        f = ev.seed_allowed
        self.assertFalse(f(z, 's1h', 187000, 'run', []))
        self.assertTrue(all(f(x, 's1h', 187000, 'run', [PRE]) for x in (a, z, c)))
        self.assertFalse(f(a, 's1h', 187020, 'run', [PRE]))
        self.assertTrue(f(a, 's1h', 187020, 'run', [PRE, CP1]) and f(c, 's1h', 187020, 'run', [PRE, CP1]))
        self.assertFalse(f(z, 's1h', 187020, 'run', [PRE, CP1]))                         # ZERO has no CP2
        self.assertFalse(f(sh, 's1h', 187000, 'run', [PRE]))
        self.assertFalse(f(a, 's1h', 43000, 'run', [PRE, CP1]) or f(a, 's1h', 42152, 'run', [PRE, CP1]))
        self.assertTrue(f(ev.cand(48600, 'short143'), 's3h', 187504, 'pipeline', []))
        self.assertFalse(f(sh, 's3h', 187504, 'pipeline', []) or f(z, 's3h', 187504, 'pipeline', []))
        m153 = dict(PRE, intervention='M153 preregistration')
        self.assertFalse(f(z, 's1h', 187000, 'run', [m153]))
        self.assertRaises(ValueError, ev.parse, 'm153_scale179_of_48500')

    def test_cp2_gate_reads_m157(self):
        self.assertTrue(ev.ev.cp2_open([PRE, CP1]))
        self.assertFalse(ev.ev.cp2_open([PRE, dict(CP1, intervention='M153 CP1 x')]))
        self.assertFalse(ev.ev.cp2_open([PRE, dict(CP1, metrics={'checkpoint': 'CP1', 'cp1_unambiguous': False})]))

    def rule(self, d, r, gen=True, cp2=False, rep=True, integrity=True):
        n = 48 if cp2 else 24
        v = {g: {ev.ARM: [int(10_000 * Fraction(r))] * n, ev.CTRL: [10_000] * n} for g in ev.ROWS}
        c = {g: {ev.ARM: 5 + (d if g == 's3e' else 0), ev.CTRL: 5} for g in ev.ROWS}
        return ev.ev.cp2_rule(v, c, gen, rep, integrity) if cp2 else ev.ev.cp1_rule(v, c, gen, integrity)

    def test_cp1_rule(self):
        f = lambda *a, **k: self.rule(*a, **k)['verdict']   # noqa: E731
        self.assertEqual([f(12, '1.08'), f(11, '1.08'), f(12, '1.0799'), f(2, '1.2'), f(3, '1.2'), f(20, '1.0199'), f(20, '1.2', gen=False)],
                         ['PASS', 'BORDERLINE', 'BORDERLINE', 'FALSIFIED', 'BORDERLINE', 'FALSIFIED', 'INTEGRITY_STOP'])

    def test_cp2_rule(self):
        f = lambda *a, **k: self.rule(*a, cp2=True, **k)['verdict']   # noqa: E731
        self.assertEqual([f(24, '1.08'), f(23, '1.08'), f(24, '1.0799'), f(5, '1.2'), f(40, '1.0199'), f(24, '1.08', rep=False), f(24, '1.08', gen=False)],
                         ['SUPPORTED', 'INDETERMINATE', 'INDETERMINATE', 'FALSIFIED', 'FALSIFIED', 'INDETERMINATE', 'INDETERMINATE'])

    def test_queue_and_budget(self):
        for cp, n in (('cp1', 120), ('cp2', 240)):
            for w in ev.WHO_CP[cp]:
                specs = ev.run_specs(cp, w)
                self.assertEqual(len({(s[0], s[1], s[4]) for s in specs}), n)
                parts = [ev.fec.shard_of(specs, i, ev.SHARDS[cp]) for i in range(ev.SHARDS[cp])]
                self.assertEqual([len(x) for x in parts], [40] * ev.SHARDS[cp])
                self.assertEqual({(s[2], s[3]) for s in parts[0]}, set(ev.SD.values()))
        self.assertEqual(ev.shard_worst('cp1', ev.ZERO, 0), 800_600)
        s = ev.shard_stops(7_000_000)
        self.assertTrue(s['ok'] and s['total_if_all_stop'] <= ev.TOTAL_HARD_STOP and len(s['stops']) == 12)

    def episodes(self, d, whos=ev.ARMS, m153_ctrl=True):
        """CP1 records: CTRL clears nothing, ZERO one S1H episode per lineage, ARM every S3E episode."""
        d = pathlib.Path(d)
        for w in whos:
            for g in ev.ROWS:
                for p in ev.PARENTS:
                    for s in ev.SEEDS['cp1'][g]:
                        own = not (w == ev.CTRL and m153_ctrl)
                        f = ev.episode_file('cp1', w, g, p, s, d / 'm157', d / 'm153') if own else \
                            d / 'm153' / 'cp1' / g / f'm153_scale179_of_{p}' / 'learned' / f'{s}.json'
                        won = (w == ev.ARM and g == 's3e') or (w == ev.ZERO and g == 's1h' and s % 8 == 0)
                        e = {'task': 'M157' if own else 'M153', 'cand': ev.cand(p, w) if own else f'm153_scale179_of_{p}', 'row': g, 'seed': s, 'cap': ev.CAP,
                             'model_sha256': tr.CTRL_SHA[p] if w != ev.ARM else 'arm', 'value': 20_000 if won else 10_000, 'cleared': won, 'genuine': won,
                             'decisions': 10_000, 'window_anatomy': [], 'p_bomb_window': [], 'bombs_accepted_alive': 0, 'bombs_accepted_window': 0, 'bombs_refused': 0,
                             'report': {'alive_frames': 10_000, 'deaths': 1}, **({'killers': [[5, 'laser']], 'swept_inputs': {'calls': 10_001} if w != ev.CTRL else None} if own
                                                                                 else {})}
                        f.parent.mkdir(parents=True, exist_ok=True)
                        f.write_text(json.dumps(e))

    def test_compute(self):
        real = ev.committed_model_sha
        ev.committed_model_sha = lambda c: 'arm' if ev.parse(c)[0] == ev.ARM else tr.CTRL_SHA[ev.parse(c)[1]]
        try:
            with tempfile.TemporaryDirectory() as d:
                self.episodes(d)
                r, _ = ev.compute('cp1', out_dir=pathlib.Path(d) / 'm157', m153=pathlib.Path(d) / 'm153')
                self.assertEqual((r['verdict'], r['D'], r['R']), ('PASS', 24, Fraction(6, 5)))
                self.assertEqual(r['sources'], {'scale179': ['M153'], 'zero179': ['M157'], 'swt179': ['M157']})
                self.assertEqual((r['zero_vs_ctrl']['D'], r['arm_vs_zero']['D'], r['zero_vs_ctrl']['meets_the_arm_bars']), (3, 21, False))
                self.assertEqual(r['decisions_played_here'], 240 * 10_000)
                self.assertEqual(r['killers'][ev.ARM]['s1h']['per_episode'], {'laser': 1.0})
                next(pathlib.Path(d).glob('m157/cp1/swt179/s3n/*/learned/187307.json')).unlink()
                self.assertRaises(SystemExit, ev.compute, 'cp1', None, pathlib.Path(d) / 'm157', pathlib.Path(d) / 'm153')
            with tempfile.TemporaryDirectory() as d:                                     # CTRL played here, ZERO alone
                self.episodes(d, (ev.CTRL, ev.ZERO), m153_ctrl=False)
                r, _ = ev.compute('cp1', out_dir=pathlib.Path(d) / 'm157', m153=pathlib.Path(d) / 'm153', whos=(ev.CTRL, ev.ZERO))
                self.assertNotIn('verdict', r)
                self.assertEqual((r['zero_vs_ctrl']['D'], r['sources']['scale179']), (3, ['M157']))
        finally:
            ev.committed_model_sha = real


if __name__ == '__main__':
    unittest.main()
