"""Pure tests for research/rsi/m60_stage3_relabel.py (no simulator; torch is not needed)."""
import json
import pathlib
import random
import sys
import threading
import time
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m60_stage3_relabel as m  # noqa: E402
import m58_oracle_relabel as m58  # noqa: E402

EVID = HERE / 'evidence' / 'm60_stage3_relabel_20261203'

try:
    import numpy  # noqa: F401
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def log_rows(ep, alive, inv=None, lab=None):
    """Step-log rows of one episode from a pre-alive sequence (post alive = next pre alive)."""
    inv = inv or [False] * len(alive)
    out = []
    for k in range(len(alive)):
        nxt = alive[k + 1] if k + 1 < len(alive) else alive[k]
        out.append({'ep': ep, 'k': k, 'alive': alive[k], 'post_alive': nxt, 'invulnerable': inv[k],
                    'lab': (lab[k] if lab else 0), 'move': 0, 'digest_after': k})
    return out


def many_hits_log(ep, n_hits, gap=40):
    """One episode with n_hits hits, gap decisions apart, each followed by 5 dead decisions."""
    alive = []
    for _ in range(n_hits):
        alive += [True] * gap + [False] * 5
    alive += [True] * 3
    return log_rows(ep, alive)


class Seeds(unittest.TestCase):
    def test_blocks(self):
        for p, b in m.BLOCK.items():
            self.assertTrue(m.seed_ok(p, b))
            self.assertTrue(m.seed_ok(p, b + 799))
            self.assertFalse(m.seed_ok(p, b + 800))
            self.assertFalse(m.seed_ok(p, b - 1))
        blocks = sorted((b, b + m.BLOCK_WIDTH - 1) for b in m.BLOCK.values())
        for (a0, a1), (b0, _) in zip(blocks, blocks[1:]):
            self.assertLess(a1, b0)
        for s in (42152, 42167, 43000, 43099, 47000, 50500, 58799, 60500, 69699, 70500, 73499):
            self.assertTrue(m.forbidden(s))
        # disjoint from M58's training blocks and from every M54 / E25 block
        for b in m58.BLOCK.values():
            for s in range(b, b + m58.BLOCK_WIDTH):
                self.assertFalse(m.seed_ok_any(s))
        self.assertEqual(m.BLOCK, {48500: 73600, 48600: 74700, 48700: 75800})

    def test_eval_seeds(self):
        self.assertEqual(m.S3_EVAL, list(range(42152, 42168)))
        self.assertEqual(m.S1_EVAL, list(range(42152, 42168)))
        self.assertEqual(m.H60B_SEEDS, list(range(42152, 42160)))
        self.assertFalse(set(m.S3_EVAL) & m.SEALED)


class Constants(unittest.TestCase):
    def test_design(self):
        self.assertEqual(m.STAGE_OF_IT, [3, 1, 3, 1])
        self.assertEqual((m.ITERATIONS, m.STEPS, m.BETA), (4, 25_000, 0.0))
        self.assertEqual((m.WINDOW, m.WEIGHT, m.HIT_CAP, m.HIT_CAP_SEED), (15, 5.0, 10, 60))
        self.assertEqual(m.TRAIN_CAP, {3: 10_000, 1: 20_000})
        self.assertEqual(m.HARD_STOP, {'control': 600_000, 'oracle': 2_000_000})
        self.assertEqual(m.HARD_STOP_TOTAL, 8_000_000)
        self.assertEqual(m.EVAL_WORST, 480_480)
        self.assertEqual(m.PER_STATE_WORST, 4_608)
        self.assertAlmostEqual(m.H60B_RATIO * m.H60B_REF, 7301.91, places=6)
        self.assertEqual(m.PARENT_S1_CLEARS, {48500: 16, 48600: 13, 48700: 14})

    def test_h60b_reference_is_m54_arm_mean(self):
        r = json.loads((m.M54_DIR / 'result.json').read_text())
        ms = [r['candidates'][f'e24_s3cur_of_{p}']['eval_stage3']['mean_alive'] for p in m.PARENTS]
        self.assertEqual(round(sum(ms) / 3, 1), m.H60B_REF)
        self.assertEqual({p: r['candidates'][f'e24_s3cur_of_{p}']['eval_stage1']['clears'] for p in m.PARENTS},
                         m.PARENT_S1_CLEARS)

    def test_projection(self):
        self.assertEqual(m.oracle_projection(25_000 + 600_000, 600_000), 25_000 + 600_000 + 75_000 + 600_000 + 480_480)


class HitCap(unittest.TestCase):
    def test_all_hits_and_no_cap(self):
        log = many_hits_log(73600, 4) + many_hits_log(73601, 3)
        hs = m.all_hits(log)
        self.assertEqual(len(hs), 7)
        sel, capd = m.select_hits(log, 0)
        self.assertEqual((sel, capd), (hs, []))

    def test_cap_fixed_random_subset(self):
        log = many_hits_log(73600, 8) + many_hits_log(73601, 6)
        hs = m.all_hits(log)
        sel, capd = m.select_hits(log, 2)
        self.assertEqual(len(sel), 10)
        self.assertEqual(len(capd), 4)
        self.assertEqual(sorted(sel + capd), hs)
        self.assertEqual(sel, sorted(random.Random(62).sample(hs, 10)))
        self.assertEqual(m.select_hits(log, 2), (sel, capd))          # deterministic
        self.assertNotEqual(m.select_hits(log, 0)[0], sel)            # seed 60 + iteration index

    def test_window_targets_selected_only(self):
        log = many_hits_log(73600, 3)
        hs = m.all_hits(log)
        tg = m.window_targets(log, hs[:1])
        self.assertEqual(tg, {73600: list(range(hs[0][1] - 15, hs[0][1]))})
        jobs = m.hit_targets(log, hs[1:])
        self.assertEqual([(e, h) for e, h, _ in jobs], hs[1:])
        for e, h, ss in jobs:
            self.assertTrue(all(h - 15 <= s < h for s in ss))


class Merge(unittest.TestCase):
    def setUp(self):
        self.log = many_hits_log(73600, 3)
        self.lab = [3] * len(self.log)
        self.hs = m.all_hits(self.log)

    def rows_for(self, selected, safe_fn):
        rows = {}
        for ep, ss in m.window_targets(self.log, selected).items():
            for s in ss:
                sc = [0.0] * 18
                sc[3], sc[5], sc[7] = 2.0, 1.0, 1.5
                rows[(ep, s)] = {'lab': 3, 'scores': sc, 'safe': safe_fn(s)}
        return rows

    def test_kept_changed_empty_and_weights(self):
        sel, capd = self.hs[:2], self.hs[2:]
        h0 = self.hs[0][1]

        def safe(s):
            if s == h0 - 1:
                return []                 # empty -> keep, weight 1
            if s == h0 - 2:
                return [5, 7]             # changed -> best-scoring safe (7)
            return [3, 5]                 # kept
        final, w, recs, st = m.merge_relabel(self.log, self.lab, self.rows_for(sel, safe), sel, capd)
        self.assertEqual(final[h0 - 2], 7)
        self.assertEqual(w[h0 - 2], 5.0)
        self.assertEqual(final[h0 - 1], 3)
        self.assertEqual(w[h0 - 1], 1.0)
        self.assertEqual(st['hits'], 3)
        self.assertEqual(st['hits_relabelled'], 2)
        self.assertEqual(st['hits_capped'], 1)
        self.assertEqual(st['window_states'], 30)
        self.assertEqual((st['kept'], st['changed'], st['empty']), (28, 1, 1))
        self.assertEqual(st['relabelled_states'], 29)
        h2 = self.hs[2][1]
        self.assertTrue(all(w[s] == 1.0 and final[s] == 3 for s in range(h2 - 15, h2)))   # capped hit untouched

    def test_fail_closed(self):
        sel = self.hs[:1]
        rows = self.rows_for(sel, lambda s: [3])
        rows.pop(next(iter(rows)))
        with self.assertRaises(KeyError):
            m.merge_relabel(self.log, self.lab, rows, sel, self.hs[1:])
        rows = self.rows_for(sel, lambda s: [3])
        with self.assertRaises(RuntimeError):
            m.merge_relabel(self.log, [4] * len(self.log), rows, sel, self.hs[1:])
        with self.assertRaises(RuntimeError):
            m.merge_relabel(self.log, self.lab, rows, sel, [])       # hits missing from selected + capped

    def test_skip_rule(self):
        alive = [True] * 20 + [False] * 3 + [True] * 6 + [False] * 2 + [True] * 2
        inv = [False] * 23 + [True] * 2 + [False] * 8
        log = log_rows(73600, alive, inv)
        hs = m.all_hits(log)
        rows = {}
        for ep, ss in m.window_targets(log, hs).items():
            for s in ss:
                rows[(ep, s)] = {'lab': 0, 'scores': [0.0] * 18, 'safe': [0]}
        _, _, _, st = m.merge_relabel(log, [0] * len(log), rows, hs, [])
        self.assertEqual(hs, [(73600, 19), (73600, 28)])
        self.assertEqual(st['window_offsets'], 30)
        self.assertEqual(st['skipped_by_reason'], {'before_previous_respawn_end': 12})
        self.assertEqual(st['window_states'], 18)
        # respawn end of the hit at 19 is 25 (first alive, not invulnerable decision after it)
        self.assertEqual(sorted(s for (_, s) in rows if s > 19), [25, 26, 27])


class Scores(unittest.TestCase):
    def test_episode_value(self):
        self.assertEqual(m.episode_value({'alive': 5000, 'truncated': False}), 5000)
        self.assertEqual(m.episode_value({'alive': 9800, 'truncated': True}), 10_000)
        per = [{'seed': s, 'alive': 1000 * (i + 1), 'truncated': False} for i, s in enumerate(m.S3_EVAL)]
        self.assertEqual(m.s_score(per, m.H60B_SEEDS), 4500)
        self.assertIsNone(m.s_score(per[:-1], m.S3_EVAL))

    def test_first_divergence(self):
        self.assertIsNone(m.first_divergence([1, 2, 3], [1, 2, 3]))
        self.assertEqual(m.first_divergence([1, 2, 3], [1, 5, 3]), 1)
        self.assertEqual(m.first_divergence([1, 2], [1, 2, 3]), 2)


def SC(o, c):
    return {'oracle': dict(zip(m.PARENTS, o)), 'control': dict(zip(m.PARENTS, c))}


G0 = {'bombs': 0, 'fatal_outward': 0}


class VerdictH60(unittest.TestCase):
    def test_supported_ok(self):
        v, ev = m.verdict_h60(SC([7500, 7000, 6200], [6000, 6500, 6000]), SC([16, 13, 14], [16, 14, 14]), G0, True)
        self.assertEqual(v, 'SUPPORTED')
        self.assertEqual(ev['candidates_oracle_longer'], 3)

    def test_ratio_boundary(self):
        v, _ = m.verdict_h60(SC([6600, 6600, 6600], [6000, 6000, 6000]), SC([16] * 3, [16] * 3), G0, True)
        self.assertEqual(v, 'SUPPORTED')          # exactly 1.10
        v, _ = m.verdict_h60(SC([6599, 6600, 6600], [6000, 6000, 6000]), SC([16] * 3, [16] * 3), G0, True)
        self.assertEqual(v, 'INDETERMINATE')

    def test_falsified(self):
        v, _ = m.verdict_h60(SC([6000, 6000, 6000], [6000, 6000, 6000]), SC([16] * 3, [16] * 3), G0, True)
        self.assertEqual(v, 'FALSIFIED')
        v, _ = m.verdict_h60(SC([5000, 6000, 6000], [6000, 6000, 6000]), SC([16] * 3, [16] * 3), G0, True)
        self.assertEqual(v, 'FALSIFIED')

    def test_guards(self):
        o, c = SC([7500, 7000, 6200], [6000, 6500, 6000]), SC([16, 13, 14], [16, 14, 14])
        self.assertEqual(m.verdict_h60(o, SC([16, 12, 14], [16, 14, 14]), G0, True)[0], 'INDETERMINATE')
        self.assertEqual(m.verdict_h60(o, c, {'bombs': 1, 'fatal_outward': 0}, True)[0], 'INDETERMINATE')
        self.assertEqual(m.verdict_h60(o, c, {'bombs': 0, 'fatal_outward': 1}, True)[0], 'INDETERMINATE')
        self.assertEqual(m.verdict_h60(SC([9000, 6000, 6000], [6000, 6100, 6100]), SC([16] * 3, [16] * 3), G0,
                                       True)[0], 'INDETERMINATE')   # ratio ok, only 1/3 longer
        self.assertEqual(m.verdict_h60(o, c, G0, False)[0], 'INDETERMINATE')
        d = SC([7500, 7000, 6200], [6000, 6500, 6000])
        del d['oracle'][48700]
        self.assertEqual(m.verdict_h60(d, c, G0, True)[0], 'INDETERMINATE')


class VerdictH60b(unittest.TestCase):
    def S8(self, xs):
        return dict(zip(m.PARENTS, xs))

    def test_cases(self):
        C = self.S8([16, 13, 14])
        self.assertEqual(m.verdict_h60b(self.S8([7400, 7300, 7300]), C, True)[0], 'SUPPORTED')     # mean 7333.3
        self.assertEqual(m.verdict_h60b(self.S8([7302.0, 7301.875, 7301.875]), C, True)[0], 'SUPPORTED')  # 21905.75
        self.assertEqual(m.verdict_h60b(self.S8([7301.875] * 3), C, True)[0], 'INDETERMINATE')           # 21905.625
        self.assertEqual(m.verdict_h60b(self.S8([7400, 7300, 7300]), self.S8([14, 11, 12]), True)[0], 'SUPPORTED')
        self.assertEqual(m.verdict_h60b(self.S8([7400, 7300, 7300]), self.S8([14, 10, 12]), True)[0], 'INDETERMINATE')
        self.assertEqual(m.verdict_h60b(self.S8([6638.0, 6638.125, 6638.125]), C, True)[0], 'FALSIFIED')  # 19914.25
        self.assertEqual(m.verdict_h60b(self.S8([6638.125] * 3), C, True)[0], 'INDETERMINATE')           # 19914.375
        self.assertEqual(m.verdict_h60b(self.S8([7000] * 3), C, True)[0], 'INDETERMINATE')
        self.assertEqual(m.verdict_h60b(self.S8([8000] * 3), C, False)[0], 'INDETERMINATE')
        self.assertEqual(m.verdict_h60b({48500: 8000}, C, True)[0], 'INDETERMINATE')


class Selection(unittest.TestCase):
    def test_anatomy_select(self):
        hl = {'control': [('control_48500', 42152 + i % 16, 100 * i) for i in range(50)],
              'oracle': [('oracle_48500', 42152, 7 * i) for i in range(12)]}
        sel = m.anatomy_select(hl)
        self.assertEqual(len(sel['control']), 30)
        self.assertEqual(len(sel['oracle']), 12)
        self.assertEqual(sel['control'], sorted(random.Random(60).sample(sorted(hl['control']), 30)))

    def test_interleave(self):
        self.assertEqual(m.interleave({'control': [1, 2, 3], 'oracle': ['a']}), [1, 'a', 2, 3])

    def test_card_sample(self):
        wm = [i % 7 == 0 for i in range(1000)]
        ok = [i % 3 != 0 for i in range(1000)]
        a, b = m.card_sample(wm, ok)
        self.assertEqual((len(a), len(b)), (50, 50))
        self.assertTrue(all(wm[i] and ok[i] for i in a))
        self.assertTrue(all(not wm[i] and ok[i] for i in b))
        self.assertEqual(m.card_sample(wm, ok), (a, b))

    def test_window_mask_stage3_only(self):
        logs = [many_hits_log(73600, 2), many_hits_log(73601, 2), many_hits_log(73602, 1), many_hits_log(73603, 1)]
        wm = m.window_mask(logs)
        n0, n1, n2 = len(logs[0]), len(logs[1]), len(logs[2])
        self.assertEqual(sum(wm[:n0]), 30)
        self.assertEqual(sum(wm[n0:n0 + n1]), 0)          # Stage 1 iteration: no windows
        self.assertEqual(sum(wm[n0 + n1:n0 + n1 + n2]), 15)
        self.assertEqual(sum(wm[n0 + n1 + n2:]), 0)


class Slots(unittest.TestCase):
    def test_cap_and_priority(self):
        sl = m.Slots(1)
        order, lock = [], threading.Lock()
        sl.acquire(1)

        def worker(tag, prio):
            sl.acquire(prio)
            with lock:
                order.append(tag)
            sl.release()
        ts = [threading.Thread(target=worker, args=('low', 1))]
        ts[0].start()
        time.sleep(0.05)
        ts.append(threading.Thread(target=worker, args=('high', 0)))
        ts[1].start()
        time.sleep(0.05)
        sl.release()
        for t in ts:
            t.join(2)
        self.assertEqual(order, ['high', 'low'])


@unittest.skipUnless((EVID / 'result.json').exists() and HAVE_TORCH, 'no committed result yet / numpy + torch step only')
class Recompute(unittest.TestCase):
    def test_recompute(self):
        import argparse
        self.assertEqual(m.cmd_recompute(argparse.Namespace(evidence_dir=str(EVID))), 0)


@unittest.skipUnless((EVID / 'checks' / 'checks.json').exists(), 'no committed checks yet')
class Checks(unittest.TestCase):
    def test_checks_pass(self):
        c = json.loads((EVID / 'checks' / 'checks.json').read_text())
        self.assertTrue(c['all_pass'])


if __name__ == '__main__':
    unittest.main()
