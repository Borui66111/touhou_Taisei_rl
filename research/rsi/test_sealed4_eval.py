"""Pure tests for SEALED-4 (sealed4_eval.py): block-4 / Stage 2 Hard guards, check seeds, the 15:16 SGT gate (run and child),
ledger order, budget rule, one-shot refusal, agent / dev reference, genuine clears, gap. No native episode, no torch."""
import argparse
import datetime
import json
import pathlib
import re
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sealed4_eval as s4  # noqa: E402

SGT = datetime.timezone(datetime.timedelta(hours=8))
HR = {'kind': 'human_review', 'event_id': 'T-1', 'intervention': s4.HUMAN_REVIEW_MARK + ' the approval',
      'observation': 'quoted: "' + s4.APPROVAL_QUOTE + '"'}
PLAN = {'kind': 'experiment_plan', 'event_id': 'T-2', 'intervention': s4.PLAN_MARK + ' (lane A)'}


class Guards(unittest.TestCase):
    def refuses(self, *a, **k):
        with self.assertRaises(SystemExit):
            s4.check_episode_seed(*a, **k)

    def test_block_4_only_stage2_hard(self):
        self.assertEqual((len(s4.BLOCK_4), s4.BLOCK_4[0], s4.BLOCK_4[-1]), (16, 43048, 43063))
        for who in s4.WHO:
            for seed in (43048, 43063):
                self.assertEqual(s4.check_episode_seed(seed, who, True), seed)
            for seed in (43000, 43047, 43064, 43099, 42152, 169200):
                self.refuses(seed, who, True)
            for st, d, cap in ((2, 1, 20000), (3, 3, 20000), (2, 4, 20000), (2, 3, 10000)):
                self.refuses(43050, who, True, st, d, cap)

    def test_check_seeds(self):
        for s in (42152, 42153):
            self.assertEqual(s4.check_episode_seed(s, 'agent', False), s)
        self.assertEqual(s4.check_episode_seed(42152, 'teacher', False, 3, 1, 10000), 42152)
        self.refuses(42154, 'agent', False)
        self.refuses(42152, 'teacher', False)
        self.refuses(43050, 'agent', False)
        self.refuses(43050, 'teacher', False, 3, 1, 10000)
        self.refuses(42152, 'agent', False, 2, 3, 10000)
        self.refuses(42152, 'other', False)

    def test_time_gate(self):
        self.assertFalse(s4.time_ok(datetime.datetime(2026, 12, 16, 15, 15, 59, tzinfo=SGT)))
        self.assertTrue(s4.time_ok(datetime.datetime(2026, 12, 16, 15, 16, 0, tzinfo=SGT)))

    def test_sealed_child_is_gated(self):
        """A sealed child refuses before the gate, and after it without the ledger records; nothing native is imported."""
        with tempfile.TemporaryDirectory() as d:
            a = argparse.Namespace(seed=43048, who='agent', sealed=True, stage=2, difficulty=3, cap=20000,
                                   out_prefix=str(pathlib.Path(d) / 'x' / 's2h_43048'))
            orig, ev = s4.time_ok, s4._events
            try:
                s4.time_ok = lambda now=None: False
                with self.assertRaises(SystemExit):
                    s4.cmd_episode(a)
                s4.time_ok, s4._events = (lambda now=None: True), (lambda: [PLAN])
                with self.assertRaises(SystemExit):
                    s4.cmd_episode(a)
            finally:
                s4.time_ok, s4._events = orig, ev
            self.assertEqual(list(pathlib.Path(d).iterdir()), [])

    def test_budget(self):
        w = s4.CAP + s4.EP_SLACK
        self.assertTrue(s4.can_launch(s4.SEALED_BUDGET - w, 0))
        self.assertFalse(s4.can_launch(s4.SEALED_BUDGET - w, 1))
        self.assertLessEqual(16 * w, s4.SEALED_BUDGET)                       # the agent half always fits

    def test_ledger_order(self):
        self.assertEqual(s4.ledger_records([HR, PLAN]), ('T-1', 'T-2'))
        self.assertEqual(s4.ledger_records([PLAN, HR]), ('T-1', None))
        self.assertEqual(s4.ledger_records([dict(HR, observation='no quote'), PLAN]), (None, None))
        self.assertEqual(s4.ledger_records([dict(HR, kind='measurement'), PLAN]), (None, None))

    def test_run_preconditions(self):
        late = datetime.datetime(2026, 12, 16, 16, 0, tzinfo=SGT)
        with tempfile.TemporaryDirectory() as d:
            root, orig = pathlib.Path(d), s4.refuse_if_done
            out = root / 'sealed_4_20261216'
            (out / 'checks').mkdir(parents=True)
            chk = out / 'checks' / 'checks.json'
            chk.write_text(json.dumps({'all_pass': True}))
            try:
                s4.refuse_if_done = lambda evid=root: orig(evid)
                self.assertEqual(s4.run_preconditions(out, [HR, PLAN], now=late), ('T-1', 'T-2'))
                for args in ((out, [HR, PLAN], late - datetime.timedelta(hours=1)), (out, [HR], late),
                             (root / 'other', [HR, PLAN], late)):
                    with self.assertRaises(SystemExit):
                        s4.run_preconditions(args[0], args[1], now=args[2])
                chk.write_text(json.dumps({'all_pass': False}))
                with self.assertRaises(SystemExit):
                    s4.run_preconditions(out, [HR, PLAN], now=late)
                chk.write_text(json.dumps({'all_pass': True}))
                (out / 'result.json').write_text('{}')                        # one-shot
                with self.assertRaises(SystemExit):
                    s4.run_preconditions(out, [HR, PLAN], now=late)
            finally:
                s4.refuse_if_done = orig


class Agent(unittest.TestCase):
    def test_agent_and_dev_reference(self):
        self.assertEqual(s4.sha256(s4.agent_model()), s4.AGENT_SHA256)
        self.assertTrue(str(s4.agent_model()).endswith('.pt'))
        dev = s4._per_seed_dev_agent()
        s = s4.summarize(dev)
        self.assertEqual((s['episodes'], s['clears'], s['genuine_clears']), (16, 12, 12))      # brief: dev 12/16
        self.assertEqual(min(r['seed'] for r in dev if r['cleared']), 42153)
        self.assertIn(42153, s4.AGENT_CHECK_SEEDS)

    def test_gate_replaces_only_the_seed_gate(self):
        m136 = s4.m136mod()
        self.assertEqual(m136.group_of_sd(s4.STAGE, s4.HARD), s4.ROW)
        self.assertEqual(m136.who_of_arm(s4.AGENT_CAND), m136.K1)
        ns = argparse.Namespace(seed=43048, stage=2, difficulty=3, arm='bomb', cand=s4.AGENT_CAND, identity=False, check=False, dev=False)
        self.assertFalse(m136.seed_allowed(ns, [PLAN]))                       # the pinned driver itself still refuses sealed seeds

    def test_sealed_seeds_named_only_here(self):
        bad = []
        for f in list(HERE.glob('*.py')) + list((HERE.parents[1] / 'my_test' / 'native_rl').glob('*.py')):
            if f.name == 'sealed4_eval.py' or f.name.startswith('test_'):
                continue
            t = f.read_text(errors='ignore')
            if re.search(r'\bsealed4_eval\b', t) or re.search(r'\b430(?:4[89]|5\d|6[0-3])\b', t):
                bad.append(f.name)
        allowed = {'sealed3_eval.py',                                         # BLOCK_3's exclusive range end
                   'sealed5_eval.py'}                                         # SEALED-5 reuses SEALED-4's pinned teacher child (import only, no block-4 seed)
        self.assertEqual(sorted(set(bad) - allowed), [])


class Analysis(unittest.TestCase):
    def test_value_summary_gap(self):
        self.assertEqual((s4.value20({'cleared': True, 'alive_frames': 9}), s4.value20({'cleared': False, 'alive_frames': 9})), (20000, 9))
        per = [{'seed': 1, 'cleared': True, 'deaths': 2, 'bombs': 3, 'alive': 15000, 'frames': 15100, 'value20': 20000,
                'fatal_outward': 0, 'first_hit': 10, 'genuine_clear': True},
               {'seed': 2, 'cleared': False, 'deaths': 3, 'bombs': 1, 'alive': 8000, 'frames': 8200, 'value20': 8000,
                'fatal_outward': 1, 'first_hit': None, 'genuine_clear': None}, {'seed': 3, 'status': 'not_run'}]
        s = s4.summarize(per)
        self.assertEqual((s['episodes'], s['clears'], s['genuine_clears'], s['deaths'], s['bombs'], s['fatal_outward'], s['not_run']),
                         (2, 1, 1, 5, 4, 1, [3]))
        self.assertEqual(s4.gap({'clears': 12, 'deaths': 33, 'mean_value20': 18000.0}, s)['clears'], 11)

    def test_extra_genuine(self):
        ok = {'final': {'stage_id': 2}, 'invulnerable_unexplained_alive_frames': 0}
        self.assertTrue(all(s4.extra_genuine(ok).values()))
        self.assertFalse(all(s4.extra_genuine({'final': {'stage_id': 2}}).values()))          # a missing field fails closed
        self.assertFalse(all(s4.extra_genuine(dict(ok, final={'stage_id': 3})).values()))


class Ledger(unittest.TestCase):
    def test_g2_record_precedes_any_sealed_4_number(self):
        evs = [json.loads(l) for l in (HERE / 'trajectory' / 'events.jsonl').read_text().splitlines()]
        mine = [e for e in evs if str(e.get('intervention', '')).startswith('SEALED-4')]
        if not mine:
            self.skipTest('no SEALED-4 event yet')
        self.assertEqual(mine[0]['kind'], 'human_review')
        self.assertIn(s4.APPROVAL_QUOTE, mine[0]['observation'])


if __name__ == '__main__':
    unittest.main()
