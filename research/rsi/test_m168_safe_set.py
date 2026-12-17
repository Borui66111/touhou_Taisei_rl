"""Pure tests for M168 (m168_safe_set.py training driver and gate, m168_safe_eval.py evaluation driver); no simulator."""
import json
import math
import pathlib
import subprocess
import sys
import unittest
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest('numpy missing')
try:
    import torch
except ImportError:
    torch = None
import m168_safe_set as tr  # noqa: E402
import m168_safe_eval as ev  # noqa: E402


def child(code):
    """Wiring rebinds module state: run it in its own process."""
    r = subprocess.run([sys.executable, '-c', f'import sys; sys.path.insert(0, {str(HERE)!r}); sys.path.insert(0, {str(HERE.parents[1] / "my_test")!r})\n' + code],
                       capture_output=True, text=True)
    if r.returncode:
        raise AssertionError(r.stderr[-2000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def enc(t):
    return 0.0 if t is None else 1 - t / 60


def tti(*pairs, rest=None):
    """18 encoded inputs: every move `rest`, except the given (move, frame)."""
    v = [enc(rest)] * 18
    for a, t in pairs:
        v[a] = enc(t)
    return v


class SafeSet(unittest.TestCase):
    def test_boundary_mask_and_counting(self):
        m = [True] * 18
        x = [tti((2, 30), (3, 31)), tti(), tti(rest=5), tti((2, 10)), tti((2, 10))]
        masks = [m, m, m, [a != 2 for a in range(18)], m]
        S, c = tr.safe_set(np.asarray(x, np.float32), masks, [True, True, True, True, False])
        self.assertFalse(S[0][2])                                   # t = 30 is not free, t = 31 is
        self.assertTrue(S[0][3])
        self.assertEqual(c.tolist(), [True, False, False, False, False])     # all safe / none safe / the danger is masked / not alive
        self.assertEqual(int(S[2].sum()), 0)
        self.assertFalse(S[3][2])
        with self.assertRaises(ValueError):
            tr.safe_set([[1.5] * 18], [m], [True])
        with self.assertRaises(ValueError):
            tr.safe_set([tti()[:17]], [m[:17]], [True])

    def test_equals_the_shields_own_decoder(self):
        rng = np.random.default_rng(0)
        t = rng.integers(0, 61, size=(3000, 18))
        x = np.zeros((3000, 612), np.float32)
        x[:, 552:570] = np.where(t > 0, 1 - t / 60, 0)
        m = rng.random((3000, 18)) < 0.8
        m[:, 0] = True
        al = rng.random(3000) < 0.9
        S, c = tr.safe_set(x[:, 552:570], m, al)
        for i in range(3000):
            s, k = tr.slow_safe_set(x[i], m[i], al[i])
            self.assertEqual((s, k), (np.flatnonzero(S[i]).tolist(), bool(c[i])))

    def test_rows_agree_with_the_shield(self):
        import tti_shield_ext as ext
        rng = np.random.default_rng(1)
        rows, steps, X, M = [], [], [], []
        for _ in range(500):
            t = [None if rng.random() < 0.2 else int(rng.integers(1, 60)) for _ in range(18)]
            if rng.random() < 0.2:
                t = [int(rng.integers(1, 31)) for _ in range(18)]
            m = [a == 0 or rng.random() < 0.8 for a in range(18)]
            x = [0.0] * 612
            x[552:570] = [enc(v) for v in t]
            lg = [float(rng.normal()) if k else -math.inf for k in m]
            mv = int(rng.choice([a for a in range(18) if m[a]]))
            a, over, info = ext.shield_action_ext(x, lg, mv, 30, True)
            rows.append([mv, a, int(over), info.get('t_chosen'), info.get('t_new'), int(info['reason'] == 'fallback')])
            steps.append({'alive': True})
            X.append(x[552:570])
            M.append(m)
        S, c = tr.safe_set(X, M, [True] * 500)
        self.assertEqual(tr.rows_agree(S, c, rows, steps), {'rows': 500, 'mismatches': 0, 'ok': True})
        S[0] = ~S[0]
        self.assertFalse(tr.rows_agree(S, c, rows, steps)['ok'])

    def test_share_and_drift(self):
        S = np.zeros((4, 18), bool)
        S[:, 1] = True
        c = np.asarray([True, True, True, False])
        self.assertEqual(tr.share(np.asarray([1, 2, 1, 5]), S, c), 1 / 3)
        self.assertEqual(tr.drift(np.asarray([1, 2, 1, 1]), np.asarray([1, 1, 3, 3]), S, c), 0.5)
        self.assertIsNone(tr.share(np.asarray([1] * 4), S, np.zeros(4, bool)))

    def test_gate_rule(self):
        def r(safe, d1, skip, d2, start=.4, ce=.3):
            return tr.gate_rule({'start': {'unsafe': start}, 'ce': {'unsafe': ce}, 'safe': {'unsafe': safe, 'drift': d1}, 'safe_skip': {'unsafe': skip, 'drift': d2}})
        self.assertEqual((r(.15, .15, .01, .01)['verdict'], r(.15, .15, .01, .01)['arm']), ('PASS', 'safe'))
        self.assertEqual(r(.151, .1, .15, .15)['arm'], 'safe_skip')                 # half of CE is the binding bar
        self.assertEqual(r(.1, .151, .16, .01)['verdict'], 'FALSIFIED')
        self.assertEqual(r(.21, .1, .21, .1, ce=.9)['verdict'], 'FALSIFIED')        # half of the start


@unittest.skipIf(torch is None, 'torch missing')
class Loss(unittest.TestCase):
    def test_value_and_gradient(self):
        lg = torch.tensor([[0., 1., 2., -math.inf], [3., 0., 0., 0.]], requires_grad=True)
        S = torch.tensor([[True, False, False, False], [False, True, True, False]])
        p = torch.softmax(lg.detach(), 1)
        want = -(math.log(float(p[0, 0])) + math.log(float(p[1, 1] + p[1, 2]))) / 2
        loss = tr.safe_loss(lg, S)
        self.assertAlmostEqual(float(loss.detach()), want, places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(lg.grad).all())
        self.assertLess(float(lg.grad[0, 0]), 0)                    # pushes the safe move up
        self.assertAlmostEqual(float(lg.grad[1].sum()), 0, places=6)

    def test_weight_zero_leaves_the_gradient_bit_equal_and_the_stream_is_its_own(self):
        from native_rl import torch_ppo
        torch.manual_seed(0)
        model = torch_ppo.SkillActorCritic(612)
        rng = np.random.default_rng(3)
        X = rng.random((300, 612)).astype(np.float32)
        X[:, 552:570] = np.where(rng.random((300, 18)) < .5, .9, 0)
        M = np.ones((300, 18), bool)
        S, c = tr.safe_set(X[:, 552:570], M, np.ones(300, bool))

        def base(m):
            return m(torch.as_tensor(X[:64]))[0].pow(2).mean(), {'n': 64}

        def grads(fn):
            model.zero_grad(set_to_none=True)
            fn(model)[0].backward()
            return [None if q.grad is None else q.grad.clone() for q in model.parameters()]
        np.random.seed(5), torch.manual_seed(5)
        a, (r0, t0) = grads(base), (np.random.get_state()[1].tolist(), torch.get_rng_state())
        b = grads(tr.add_losses(base, tr.safe_factory(X, M, S, c, np.random.default_rng([1, 2, 168]), 0.0)))
        self.assertTrue(all((x is None and y is None) or torch.equal(x, y) for x, y in zip(a, b)))
        self.assertEqual(np.random.get_state()[1].tolist(), r0)
        self.assertTrue(torch.equal(torch.get_rng_state(), t0))
        w = grads(tr.add_losses(base, tr.safe_factory(X, M, S, c, np.random.default_rng([1, 2, 168]), 1.0)))
        self.assertFalse(all((x is None and y is None) or torch.equal(x, y) for x, y in zip(a, w)))
        with self.assertRaises(RuntimeError):
            tr.safe_factory(X, M, S, np.zeros(300, bool), np.random.default_rng(0), 1.0)(model)

    def test_skip_layer_is_the_old_network_at_zero(self):
        from native_rl import torch_ppo
        m = torch_ppo.SkillActorCritic(612)
        x = torch.rand(5, 612)
        a = [z.detach().clone() for z in m(x)]
        self.assertTrue(all(torch.equal(u, v) for u, v in zip(a, tr.skip_policy(m)(x))))


class Wiring(unittest.TestCase):
    def test_recipe_is_m165s_with_own_names(self):
        code = '''
import json, {0} as t
m = t.{1}(2)
c = t.m163
print(json.dumps({{'lo': [m.START, m.LO, m.HI], 'sd': [list(m.m143_sd(j)) for j in range(180, 216)], 'blk': [m.BLOCK143, m.BLOCK_WIDTH143], 'caps': sorted(m.CAPS[m.ARMS[0]].items()),
  'window': [str(m.labels_source(p, j)) for p in (48500, 48600, 48700) for j in range(172, 180)], 'parent': [list(map(str, c.parent_model(p, 2))) for p in (48500, 48600, 48700)],
  'audit': dict(c.m157.AUDIT), 'stop': [m.TRAIN_DECISIONS, m.TRAIN_JOB_STOP], 'task': m.TASK_ID, 'arm': list(m.ARMS), 'job': m.JOBS['train'], 'chain': str(c.chain_dir(48500)),
  'me': m.ME[-1], 'mark': m.PREREG_MARK}}))'''
        a, b = child(code.format('m165_own_moves', 'wire165')), child(code.format('m168_safe_set', 'wire168'))
        own = ('task', 'arm', 'job', 'chain', 'me', 'mark')
        self.assertEqual({k: v for k, v in a.items() if k not in own}, {k: v for k, v in b.items() if k not in own})
        self.assertEqual([b[k] for k in ('task', 'arm', 'job', 'mark')], ['M168', ['safe'], tr.JOBS['train'], tr.PREREG_MARK])
        self.assertEqual((b['chain'], a['chain']), (str(tr.chain_dir(48500)), str(tr.CTRL_DIR[48500])))
        self.assertTrue(b['me'].endswith('m168_safe_set.py'))

    def test_phase_child_gates(self):
        for extra, why in ((['--phase', '179'], 'M168 trains'), (['--phase', '216'], 'M168 trains'), (['--phase', '180', '--moves', 'shield'], 'M168 trains'),
                           (['--phase', '180', '--weight', '0'], 'plumbing phases only'), (['--phase', '180', '--weight', '2', '--smoke-stage', '3'], 'plumbing phases only')):
            r = subprocess.run(tr.ME + ['phase', '--arm', 'safe', '--parent', '48600', '--work-dir', '/x', '--cdir', '/x/y'] + extra, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn(why, r.stderr)

    def test_first_rollout_and_stats_filter(self):
        s = [{'k': i} for i in range(1024)]
        r = [[i] for i in range(1024)]
        t = [dict(x) for x in s]
        t[700]['k'] = -1
        self.assertEqual(tr.first_rollout((t, r), (s, r)), {'first_rollout_equal': True, 'first_difference': 700, 'ok': True})
        self.assertFalse(tr.first_rollout((s, r), (s, r))['ok'])    # no difference at all: the loss did nothing
        t[100]['k'] = -1
        self.assertFalse(tr.first_rollout((t, r), (s, r))['ok'])
        self.assertEqual(tr.without_safe([{'updates': 1, 'aux': {'n': 64, 'safe_n': 64}, 'x': None}]), [{'updates': 1, 'aux': {'n': 64}, 'x': None}])

    def test_blocks_and_steps(self):
        b = tr.blocks12({str(j): j for j in range(180, 216)})
        self.assertEqual([(k, len(v)) for k, v in b.items()], [('180-191', 12), ('192-203', 12), ('204-215', 12)])
        self.assertEqual((tr.GATE_STEPS, tr.GATE_STOP, tr.CHECKS_STOP), (18_816, 301_056, 250_880))



class Evaluation(unittest.TestCase):
    PRE = {'event_id': 'T-1', 'kind': 'experiment_plan', 'intervention': 'M168 preregistration (lane B)', 'status': 'running'}

    def vc(self, dclears, scale=Fraction(110, 100)):
        v = {g: {ev.REF: [10_000] * 48, ev.ARM: [int(10_000 * scale)] * 48} for g in ev.ROWS}
        c = {g: {ev.REF: 10, ev.ARM: 10} for g in ev.ROWS}
        c['s3n'][ev.ARM] += dclears
        return v, c

    def test_cp1_rule(self):
        for d, r, want in ((18, '1.05', 'PASS'), (17, '1.05', 'BORDERLINE'), (18, '1.0499', 'BORDERLINE'), (2, '1.2', 'FALSIFIED'), (3, '1.00', 'BORDERLINE'), (40, '0.9999', 'FALSIFIED')):
            self.assertEqual(ev.cp1_rule(*self.vc(d, Fraction(r)), True)['verdict'], want, (d, r))
        self.assertEqual(ev.cp1_rule(*self.vc(30), False)['verdict'], 'INTEGRITY_STOP')

    def test_queue_is_m163s_cp2_block(self):
        s = ev.run_specs()
        self.assertEqual(len(s), 240)
        self.assertEqual(len({(x[0], x[1], x[4]) for x in s}), 240)
        self.assertEqual({x[4] for x in s}, {x for b in (175340, 175360, 175380, 175400, 175420) for x in range(b, b + 16)})
        self.assertEqual({x[-1] for x in s if x[0] == 's5e'}, {30_015})
        self.assertEqual({x[1].split('_of_')[0] for x in s}, {'m168_safe215'})
        self.assertEqual(sum(ev.shard_worst(i) for i in range(ev.SHARDS)), 192 * 20_015 + 48 * 30_015)
        st = ev.shard_stops(9_000_000)
        self.assertLessEqual(st['total_if_all_stop'], ev.TOTAL_HARD_STOP)

    def test_seed_gate(self):
        a, ok = ev.cand(48600, ev.ARM), [self.PRE]
        self.assertTrue(ev.seed_allowed(a, 's3n', 175340, 'run', ok))
        self.assertFalse(ev.seed_allowed(a, 's3n', 175340, 'run', []))
        self.assertFalse(ev.seed_allowed(a, 's3h', 175340, 'run', ok))
        for s in (182416, 182495, 42152, 43000, 187550):
            for g in ev.ROWS:
                self.assertFalse(ev.seed_allowed(a, g, s, 'run', ok))
        self.assertTrue(ev.seed_allowed(ev.cand(48600, ev.PIPE_WHO), 's5e', 187550, 'pipeline'))
        self.assertFalse(ev.seed_allowed(ev.cand(48500, ev.PIPE_WHO), 's5e', 187550, 'pipeline'))
        self.assertFalse(ev.seed_allowed(ev.cand(48600, ev.PIPE_WHO), 's3n', 175340, 'run', ok))
        self.assertTrue(ev.seed_allowed(ev.IDENT_CAND, *ev.IDENT, 'identity'))
        with self.assertRaises(ValueError):
            ev.parse('m168_own215_of_48600')

    def test_models(self):
        self.assertEqual(ev.committed_model_sha(ev.cand(48600, ev.PIPE_WHO)), ev.own_sha(48600))
        self.assertIsNotNone(ev.own_sha(48600))
        if not ev.training_passed():
            self.assertIsNone(ev.committed_model_sha(ev.cand(48600, ev.ARM)))


if __name__ == '__main__':
    unittest.main()
