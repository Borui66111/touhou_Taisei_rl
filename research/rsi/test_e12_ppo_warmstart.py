#!/usr/bin/env python3
"""Source tests for e12_ppo_warmstart.py and FREEZE gate v2 (idle_audit.analyze_v2). No simulator, no torch."""
import gzip
import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e12_ppo_warmstart as e12  # noqa: E402
import idle_audit  # noqa: E402

P = e12.PARENT_MEANS_T73
PASS = {p: 'PASS' for p in e12.PARENTS}
E11 = HERE / 'evidence/e11_ppo_v1_vs_v2_20261129'


def pairs(children):
    return {p: (P[p], c) for p, c in zip(e12.PARENTS, children)}


class Verdict(unittest.TestCase):
    def test_constants_match_brief(self):
        self.assertEqual((e12.W, e12.STAY_PENALTY, e12.GAMMA, e12.LR, e12.KL_ANCHOR, e12.WARMUP, e12.TRAIN_DECISIONS),
                         (250.0, -3.0, 0.999, 1e-4, (0.1, 0.01), 20_000, 80_000))
        self.assertEqual(e12.S, 29.4489)
        self.assertEqual(e12.EVAL_SEEDS, list(range(42152, 42168)))
        self.assertFalse(set(e12.EVAL_SEEDS) & e12.SEALED)
        res = json.loads((e12.ROOT / e12.E8_DIR / 'result.json').read_text())
        for p in e12.PARENTS:
            self.assertAlmostEqual(res['children'][f'e8_child_of_{p}']['child_mean_alive'], P[p])

    def test_supported(self):
        v, ev = e12.verdict(pairs([5900, 6000, 6000]), PASS, 0, True)
        self.assertEqual(v, 'SUPPORTED', ev)

    def test_supported_needs_all_conditions(self):
        good = pairs([6000, 6000, 6000])
        self.assertEqual(e12.verdict(good, {**PASS, 48600: 'FAIL'}, 0, True)[0], 'INDETERMINATE')
        self.assertEqual(e12.verdict(good, PASS, 1, True)[0], 'INDETERMINATE')
        self.assertEqual(e12.verdict(pairs([5100, 6500, 6500]), PASS, 0, True)[0], 'INDETERMINATE')  # 48500 below
        self.assertEqual(e12.verdict(pairs([5800, 5800, 5800]), PASS, 0, True)[0], 'INDETERMINATE')  # mean < 5900

    def test_falsified(self):
        self.assertEqual(e12.verdict(pairs([P[48500], P[48600], P[48700]]), PASS, 0, True)[0], 'FALSIFIED')
        self.assertEqual(e12.verdict(pairs([0.899 * P[48500], 9000, 9000]), PASS, 0, True)[0], 'FALSIFIED')
        just = [1.0301 * P[p] for p in e12.PARENTS]
        self.assertEqual(e12.verdict(pairs(just), PASS, 0, True)[0], 'INDETERMINATE')

    def test_incomplete(self):
        self.assertEqual(e12.verdict(pairs([9000] * 3), PASS, 0, False)[0], 'INDETERMINATE')
        self.assertEqual(e12.verdict({48500: (P[48500], 9000)}, PASS, 0, True)[0], 'INDETERMINATE')


class Compaction(unittest.TestCase):
    def test_compaction_is_exact_for_freeze_metrics(self):
        rows = e12.read_gz(E11 / 'v2_48900' / 'eval_42152.trace.jsonl.gz')
        back = [e12.expand_row(e12.compact_row(r)) for r in rows]
        for masked in (True, False):
            self.assertEqual(idle_audit.analyze_v2(rows, movement_mask=masked),
                             idle_audit.analyze_v2(back, movement_mask=masked))
        a = e12.agreement_summary(e12.steps_from_trace(rows))
        b = e12.agreement_summary(e12.steps_from_trace(back))
        self.assertEqual(a, b)

    def test_compact_removes_scores(self):
        r = e12.read_gz(E11 / 'v2_48900' / 'eval_42152.trace.jsonl.gz')[0]
        c = e12.compact_row(r)
        self.assertNotIn('risk_scores', c['pre'])
        self.assertIn('risk_compact', c['pre'])
        self.assertEqual(e12.compact_row(c), c)  # idempotent

    def test_shaping_share(self):
        self.assertAlmostEqual(e12.shaping_share({'survival': 90.0, 'shaping': -10.0}), 0.1)
        self.assertEqual(e12.shaping_share({}), 0.0)


def row(i, a, scores, x=0.5, y=0.5, alive=True, seed=1):
    return {'seed': seed, 'episode_index': 0, 'action_index': i, 'movement_action': a,
            'pre': {'alive': alive, 'invulnerable': False, 'player_x': x, 'player_y': y, 'risk_scores': scores},
            'post': {'alive': alive}}


def sc(best):
    v = [0.0] * 18
    v[best] = 1.0
    return v


class GateV2(unittest.TestCase):
    def test_jitter_rule(self):
        # policy alternates left/right (3, 4) while the teacher prefers stay: jitter 1.0 vs shadow 0
        rows = [row(i, 3 if i % 2 else 4, sc(0)) for i in range(40)]
        m = idle_audit.analyze_v2(rows, movement_mask=True)
        self.assertEqual(m['jitter_rate'], 1.0)
        self.assertEqual(m['teacher_shadow_jitter_rate'], 0.0)
        self.assertEqual(m['freeze']['gate'], 'PASS')  # v1 cannot see it
        self.assertEqual(m['freeze_v2']['gate'], 'FAIL')

    def test_teacher_shadow_jitter_offsets(self):
        # the teacher itself alternates: same jitter as the policy -> PASS
        rows = [row(i, 3 if i % 2 else 4, sc(3 if i % 2 else 4)) for i in range(40)]
        m = idle_audit.analyze_v2(rows, movement_mask=True)
        self.assertEqual(m['teacher_shadow_jitter_rate'], 1.0)
        self.assertEqual(m['freeze_v2']['gate'], 'PASS')

    def test_outward_rule_only_without_mask(self):
        # pinned against the left wall pushing left, matching the teacher's left preference
        rows = [row(i, 3, sc(3), x=16.0 / 480.0) for i in range(20)]
        off = idle_audit.analyze_v2(rows, movement_mask=False)
        self.assertEqual(off['outward_command_rate'], 1.0)
        self.assertEqual(off['freeze']['gate'], 'PASS')
        self.assertEqual(off['freeze_v2']['gate'], 'FAIL')
        on = idle_audit.analyze_v2(rows, movement_mask=True)
        self.assertEqual(on['freeze_v2']['outward_rule'], 'not_applicable_mask_on')
        self.assertTrue(on['freeze_v2']['mask_violation'])
        self.assertEqual(on['freeze_v2']['gate'], 'PASS')

    def test_mask_flag_required(self):
        with self.assertRaises(ValueError):
            idle_audit.analyze_v2([row(0, 0, sc(0))], movement_mask=None)

    def test_v1_output_unchanged(self):
        rows = e12.read_gz(E11 / 'v2_48800' / 'eval_42152.trace.jsonl.gz')
        v1 = idle_audit.analyze(rows)
        v2 = idle_audit.analyze_v2(rows, movement_mask=True)
        for k, v in v1.items():
            if k not in ('schema', 'counts'):
                self.assertEqual(v2[k], v, k)

    def test_backfill_matches_committed_e11_gate_v1(self):
        res = json.loads((E11 / 'result.json').read_text())
        bf = e12.backfill()['arms']
        for arm in ('v1', 'v2'):
            for s in (48800, 48900, 49000):
                self.assertEqual(bf[f'e11/{arm}_{s}']['gate_v1'],
                                 res['candidates'][f'{arm}_{s}']['freeze']['freeze']['gate'])
                self.assertEqual(bf[f'e11/{arm}_{s}']['gate_v2'], 'FAIL')


class Evidence(unittest.TestCase):
    OUT = HERE / 'evidence/e12_ppo_warmstart_20261129'

    def test_recompute_committed_result(self):
        if not (self.OUT / 'result.json').exists():
            self.skipTest('E12 evidence not committed yet')
        committed = json.loads((self.OUT / 'result.json').read_text())
        again = json.loads(json.dumps(e12.finalize(self.OUT), sort_keys=True))
        self.assertEqual(again, committed)


if __name__ == '__main__':
    unittest.main()
