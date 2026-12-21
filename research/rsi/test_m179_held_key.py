"""Tests for M179 Amendment A (m179_held_key.py): the narrow held-key label rule; no simulator, no torch."""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m179_held_key as h  # noqa: E402

STRICT = {'rows_ok': True, 'not_alive_not_accepted': [], 'ok': False}


def phase(run=(10, 26), first_valid=21, bombs_at=(), n=60, ep=None, strict=STRICT, change=None, extra=()):
    """One phase: requests on `run` (inclusive), Bomb mask-valid from first_valid on, player alive from first_valid on; label = request and valid."""
    steps = [{'ep': 1 if ep is None else ep(i), 'alive': not run[0] <= i < first_valid, 'post_alive': not run[0] <= i < first_valid - 1} for i in range(n)]
    valid = [not run[0] <= i < first_valid for i in range(n)]
    req = sorted({*range(run[0], run[1] + 1), *extra})
    recs = [{'step': i, 'alive': [steps[i]['alive'], steps[i]['post_alive']], 'requested_skill': 1, 'bombs_before': 3, 'bombs_after': 2 if i in bombs_at else 3,
             'bombs_used_delta': int(i in bombs_at)} for i in req]
    labels = [int(i in req and valid[i]) for i in range(n)]
    x = {'labels': labels, 'valid': valid, 'requests': req, 'bomb_rec': {'bombs': recs, 'bomb_steps': req}, 'steps': steps, 'strict': strict}
    if change:
        change(x)
    return h.held_phase(**x)


class HeldKey(unittest.TestCase):
    def test_masked_start_passes(self):
        r = phase()
        self.assertTrue(r['ok'])
        self.assertEqual((r['labels'], r['confirmed'], r['held_key_labels'], r['held'][0]['run']), (6, 0, list(range(21, 27)), [10, 26]))
        self.assertFalse(r['strict_ok'])

    def test_valid_start_fails(self):
        self.assertFalse(phase(first_valid=10)['ok'])

    def test_unmasked_refusal_fails(self):
        self.assertFalse(phase(run=(30, 30), first_valid=30)['ok'])                 # one alive, valid request refused
        self.assertFalse(phase(extra=(40,))['ok'])                                   # next to a passing run

    def test_bomb_in_the_run_fails(self):
        self.assertFalse(phase(bombs_at=(23,))['ok'])
        self.assertFalse(phase(bombs_at=(26,))['ok'])                                # also after the label
        self.assertFalse(phase(bombs_at=(21,))['ok'])

    def test_broken_run_fails(self):
        def cut(x):                                                                  # decision 20 (masked) is no request any more: the run starts valid
            x['requests'].remove(20)
            x['bomb_rec']['bombs'] = [b for b in x['bomb_rec']['bombs'] if b['step'] != 20]
        self.assertFalse(phase(change=cut)['ok'])
        self.assertFalse(phase(ep=lambda i: 1 if i < 21 else 2)['ok'])               # another episode

    def test_single_conditions(self):
        def rec(k, v):
            def f(x):
                next(b for b in x['bomb_rec']['bombs'] if b['step'] == 22)[k] = v
            return f
        self.assertFalse(phase(change=rec('bombs_after', 2))['ok'])
        self.assertFalse(phase(change=rec('alive', [True, False]))['ok'])
        self.assertFalse(phase(change=rec('requested_skill', 0))['ok'])
        self.assertFalse(phase(change=lambda x: x['steps'][22].update(post_alive=False))['ok'])
        self.assertFalse(phase(change=lambda x: x['valid'].__setitem__(22, False))['ok'])
        self.assertFalse(phase(change=lambda x: x['labels'].__setitem__(40, 1))['ok'])      # a label without a request
        self.assertFalse(phase(change=lambda x: x['bomb_rec']['bombs'].pop(12))['ok'])      # a label without a record

    def test_other_parts_of_the_strict_check(self):
        self.assertFalse(phase(strict=dict(STRICT, rows_ok=False))['ok'])
        self.assertFalse(phase(strict=dict(STRICT, not_alive_not_accepted=[5]))['ok'])
        self.assertFalse(phase(change=lambda x: x['labels'].append(0))['ok'])
        self.assertFalse(phase(run=(30, 30), first_valid=30, bombs_at=(30,), change=lambda x: x['labels'].__setitem__(30, 0))['ok'])   # a Bomb without its label
        self.assertTrue(phase(run=(30, 30), first_valid=30, bombs_at=(30,), strict=dict(STRICT, ok=True))['ok'])

    def test_limits_per_lineage(self):
        ten, eleven, one = phase(run=(10, 30)), phase(run=(10, 31)), phase(run=(10, 21))
        clean = phase(run=(30, 30), first_valid=30, bombs_at=(30,), strict=dict(STRICT, ok=True))
        self.assertEqual((len(ten['held_key_labels']), len(eleven['held_key_labels']), len(one['held_key_labels'])), (10, 11, 1))
        self.assertTrue(ten['ok'] and eleven['ok'] and one['ok'])
        self.assertTrue(h.held_lineage({1: ten, 2: clean})['ok'])
        self.assertFalse(h.held_lineage({1: eleven, 2: clean})['ok'])                # an 11th label
        self.assertFalse(h.held_lineage({1: ten, 2: one})['ok'])
        self.assertTrue(h.held_lineage({1: one, 2: one})['ok'])
        self.assertFalse(h.held_lineage({1: one, 2: one, 3: one})['ok'])             # a third phase
        self.assertFalse(h.held_lineage({})['ok'])
        self.assertEqual(h.held_lineage({1: ten, 2: clean})['held_key_by_phase'], {'1': 10})

    def test_amendment_must_follow_and_name_the_checkpoint(self):
        cp = {'kind': 'measurement', 'intervention': 'X CP0', 'event_id': 'T-2', 'status': 'review_required', 'metrics': {'checkpoint': 'CP0', 'u': False}}
        am = {'kind': 'experiment_plan', 'intervention': 'X Amendment A: ...', 'event_id': 'T-3', 'parent_ids': ['T-2']}

        def op(ev):
            return h.amended_open(ev, 'X CP0', 'CP0', 'u', 'X Amendment A')
        self.assertFalse(op([]) or op([cp]) or op([am, cp]) or op([cp, dict(am, parent_ids=['T-1'])]))
        self.assertTrue(op([cp, am]))
        self.assertTrue(op([dict(cp, status='succeeded', metrics={'checkpoint': 'CP0', 'u': True})]))


@unittest.skipUnless((HERE / 'fanout/results/m179-train-20261221/train-safe-48500').exists(), 'committed phases missing')
class Committed(unittest.TestCase):
    def test_the_case(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest('numpy missing')
        c = HERE / 'fanout/results/m179-train-20261221/train-safe-48500/m179_safe_of_48500'
        r = h.load_phase(c, 244, STRICT)
        self.assertTrue(r['ok'])
        self.assertEqual((r['labels'], r['confirmed'], r['held_key_labels']), (11, 5, list(range(24523, 24529))))
        self.assertEqual({tuple(x['run']) for x in r['held']}, {(24512, 24528)})
        self.assertEqual(h.load_phase(c, 243, STRICT)['held_key_labels'], [])


if __name__ == '__main__':
    unittest.main()
