"""Pure tests for the SEALED-5 driver: every refusal. No simulator, no sealed episode."""
import contextlib
import datetime
import json
import io
import pathlib
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy  # noqa: F401
except ImportError:
    raise unittest.SkipTest('numpy missing')
import sealed5_eval as s5  # noqa: E402

UTC = datetime.timezone.utc
HR = {'event_id': 'T-1', 'kind': 'human_review', 'intervention': 'SEALED-5 (worker lane A): record of the approval', 'observation': 'quote: ' + s5.APPROVAL_QUOTE}
AUD = {'event_id': 'T-2', 'kind': 'decision', 'intervention': 'supervisor Cycle 130', 'decision': 'Audit 34 PASS: M166, M167 counted'}
PLAN = {'event_id': 'T-3', 'kind': 'experiment_plan', 'intervention': 'SEALED-5 preregistration (lane A)'}


def ledger_without_task():
    """The real ledger without SEALED-5's own events (T-20261128-596 on) and without records of audit 34 (T-20261128-600), so that HR / AUD / PLAN below are the only
    records of the task."""
    return [e for e in s5._events() if not str(e.get('intervention', '')).startswith('SEALED-5') and not s5._names_audit34(e)]


class Refusals(unittest.TestCase):
    def test_time(self):
        self.assertFalse(s5.time_ok(datetime.datetime(2026, 12, 19, 7, 29, 59, tzinfo=UTC)))
        self.assertTrue(s5.time_ok(datetime.datetime(2026, 12, 19, 7, 30, 0, tzinfo=UTC)))
        with self.assertRaises(SystemExit):
            s5.require_time(datetime.datetime(2026, 12, 18, 23, 0, tzinfo=UTC))
        self.assertEqual(s5.EARLIEST_UTC.astimezone(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M'), '2026-12-19 15:30')

    def test_ledger(self):
        self.assertEqual(s5.ledger_records([HR, AUD, PLAN]), ('T-1', 'T-2', 'T-3'))
        self.assertEqual(s5.ledger_records([AUD, HR, PLAN]), ('T-1', 'T-2', 'T-3'))
        for evs, why in (([AUD, PLAN], 'human_review'), ([HR, PLAN], 'audit 34'), ([HR, AUD], 'experiment_plan'), ([PLAN, HR, AUD], 'experiment_plan'),
                         ([HR, PLAN, AUD], 'experiment_plan'), ([dict(HR, observation='no quote'), AUD, PLAN], 'human_review'),
                         ([dict(HR, kind='decision'), AUD, PLAN], 'human_review'), ([HR, dict(AUD, decision='audit 34 started'), PLAN], 'audit 34'),
                         ([HR, dict(AUD, decision='Audit 33 PASS'), PLAN], 'audit 34')):
            with self.assertRaises(SystemExit) as c:
                s5.require_ledger(evs)
            self.assertIn(why, str(c.exception))

    def test_seeds(self):
        self.assertEqual(s5.check_episode_seed(43064, 'agent', True), 43064)
        self.assertEqual(s5.check_episode_seed(43079, 'teacher', True), 43079)
        for args in ((43063, 'agent', True), (43080, 'agent', True), (43064, 'agent', True, 5, 3), (43064, 'agent', True, 6, 4), (43064, 'teacher', True, 5, 4, 20_000),
                     (43064, 'agent', False), (43000, 'teacher', False, 3, 1, 10_000), (42152, 'agent', False), (182201, 'agent', False), (42153, 'teacher', False, 3, 1, 10_000),
                     (43064, 'nobody', True)):
            with self.assertRaises(SystemExit):
                s5.check_episode_seed(*args)
        self.assertEqual(s5.check_episode_seed(182200, 'agent', False), 182200)
        self.assertEqual(s5.check_episode_seed(42152, 'teacher', False, 3, 1, 10_000), 42152)
        self.assertEqual(s5.BLOCK_5, tuple(range(43064, 43080)))

    def test_done_and_preconditions(self):
        late = datetime.datetime(2026, 12, 20, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as t:
            ev = pathlib.Path(t)
            out = ev / 'sealed_5_20261219'
            (out / 'checks').mkdir(parents=True)
            full = ledger_without_task() + [HR, AUD, PLAN]
            for evs, now, why in (([HR, AUD, PLAN], datetime.datetime(2026, 12, 19, 7, tzinfo=UTC), '15:30'), ([HR, PLAN], late, 'audit 34'),
                                  (full, late, 'checks')):
                with self.assertRaises(SystemExit) as c:
                    s5.run_preconditions(out, evs, now, ev)
                self.assertIn(why, str(c.exception))
            with self.assertRaises(SystemExit) as c:
                s5.run_preconditions(ev / 'sealed_4_x', [HR, AUD, PLAN], late, ev)
            self.assertIn('sealed_5_', str(c.exception))
            (out / 'checks' / 'checks.json').write_text('{"all_pass": false}')
            with self.assertRaises(SystemExit):
                s5.run_preconditions(out, [HR, AUD, PLAN], late, ev)
            (out / 'checks' / 'checks.json').write_text('{"all_pass": true}')
            if s5.m167.stack_ok([HR, AUD, PLAN]):
                self.fail('the stack rule needs M166\'s result event')
            with self.assertRaises(SystemExit) as c:
                s5.run_preconditions(out, [HR, AUD, PLAN], late, ev)
            self.assertIn('stack', str(c.exception))
            evs = ledger_without_task() + [HR, AUD, PLAN]
            self.assertEqual(s5.run_preconditions(out, evs, late, ev), ('T-1', 'T-2', 'T-3'))
            (out / 'result.json').write_text('{}')
            with self.assertRaises(SystemExit) as c:
                s5.run_preconditions(out, evs, late, ev)
            self.assertIn('already', str(c.exception))

    def test_budget(self):
        self.assertTrue(s5.can_launch(0, 13 * 30_015))
        self.assertFalse(s5.can_launch(0, 16 * 30_015))
        self.assertTrue(s5.can_launch(469_985, 0))
        self.assertFalse(s5.can_launch(469_986, 0))

    def test_child_gate(self):
        a = types.SimpleNamespace(arm=s5.m166.BOMB, cand=s5.agent_cand(), dev=False, identity=False, check=False, stage=5, difficulty=4, seed=43064)
        evs = ledger_without_task() + [HR, AUD, PLAN]
        s5.OUT['sealed'] = True
        try:
            if s5.time_ok():
                self.assertTrue(s5.seed_allowed(a, evs))
            else:
                self.assertFalse(s5.seed_allowed(a, evs))                 # before 2026-12-19 15:30 SGT nothing sealed may start
            self.assertFalse(s5.seed_allowed(a, ledger_without_task()))         # no record of the task: closed (the real ledger holds the plan since T-20261128-601)
            for k, v in (('seed', 43080), ('stage', 6), ('difficulty', 3), ('check', True), ('identity', True), ('cand', 'm166_laser_short143_of_48500')):
                self.assertFalse(s5.seed_allowed(types.SimpleNamespace(**{**vars(a), k: v}), evs), k)
            s5.OUT['sealed'] = False
            self.assertFalse(s5.seed_allowed(a, evs))
            self.assertTrue(s5.seed_allowed(types.SimpleNamespace(**{**vars(a), 'seed': 182200}), evs))
        finally:
            s5.OUT['sealed'] = False

    def test_agent_is_fixed(self):
        self.assertEqual(s5.agent_sha(), s5.AGENT_SHA256)
        self.assertEqual((s5.LINEAGE, s5.dv.who()), (48600, s5.m166.ARM))

    def _stub_run(self, calls, teacher_rc=0):
        """Stands in for the child process: writes the committed files of the blocked dev checks (real records of this agent and teacher) under the prefix the parent names."""
        src = HERE / 'evidence' / 'sealed_5_20261221' / 'checks'
        agent = src / 'agent' / 's5l' / 'sealed5dev_laser_short143_of_48600' / 'bomb'

        def run(cmd, log):
            who, pre = cmd[cmd.index('--who') + 1], pathlib.Path(cmd[cmd.index('--out-prefix') + 1])
            calls.append((who, pre, '--sealed' in cmd))
            if who == 'teacher' and teacher_rc:
                return teacher_rc, 0.0
            pre.parent.mkdir(parents=True, exist_ok=True)
            for f in (agent.glob('182200.*') if who == 'agent' else src.glob('teacher_42152_s3e_10k.*')):
                shutil.copy(f, pre.parent / (pre.name + f.name[len('182200' if who == 'agent' else 'teacher_42152_s3e_10k'):]))
            return 0, 0.0
        return run

    def test_checks_end_to_end(self):
        """T-20261128-597, defects 1 and 2 in `checks`: counts read, folder = the child's and the loader's name, all_pass written."""
        with tempfile.TemporaryDirectory() as t:
            t, calls = pathlib.Path(t), []
            (t / 'lib').write_bytes(b'x')
            a = types.SimpleNamespace(library=str(t / 'lib'), resource_path='r', out_dir=str(t / 'sealed_5_test'), nproc=1)
            with mock.patch.object(s5.s4, '_run', self._stub_run(calls)), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(s5.cmd_checks(a), 0)
            res = s5.s4.read_json(t / 'sealed_5_test' / 'checks' / 'checks.json')
            self.assertEqual((res['all_pass'], res['agent']['decisions'], res['teacher']['decisions'], res['decisions']), (True, 16255, 2336, 18591))
            self.assertEqual({c[1].parts[-3] for c in calls if c[0] == 'agent'}, {'sealed5_laser_short143_of_48600'})
            self.assertFalse(any(c[2] for c in calls))

    def test_run_end_to_end(self):
        """The same two defects in `run` -> `finalize`, with the non-sealed check episode standing in for the block (no sealed seed): the played episode is charged its
        real count and appears in the report; a played episode whose file is missing stops the report."""
        with tempfile.TemporaryDirectory() as t:
            t, calls = pathlib.Path(t), []
            (t / 'lib').write_bytes(b'x')
            out = t / 'sealed_5_test'
            out.mkdir()
            a = types.SimpleNamespace(library=str(t / 'lib'), resource_path='r', out_dir=str(out), nproc=1)
            with mock.patch.object(s5.s4, '_run', self._stub_run(calls, teacher_rc=1)), mock.patch.object(s5, 'BLOCK_5', (182200,)), \
                    mock.patch.object(s5, 'run_preconditions', lambda o, e: ('T-1', 'T-2', 'T-3')):
                self.assertEqual(s5.cmd_run(a), 0)
                meta, res = s5.s4.read_json(out / 'run_meta.json'), s5.s4.read_json(out / 'result.json')
                self.assertEqual([(j['who'], j['rc'], j['decisions']) for j in meta['jobs']], [('agent', 0, 16255), ('teacher', 1, 30_015)])
                g = res['summary']['sealed']['agent']
                self.assertEqual((g['episodes'], g['not_run']), (1, []))
                self.assertEqual(res['per_seed_sealed']['agent'][0]['seed'], 182200)
                shutil.move(str(out / 'agent'), str(out / 'elsewhere'))
                with self.assertRaises(RuntimeError):
                    s5.finalize(out)

    def test_played_once(self):
        """Block 5 was played once, in evidence/sealed_5_20261221b (T-20261128-601): 32 jobs, each player and seed once, none failed, and no other folder holds a sealed file."""
        done = [d for d in (HERE / 'evidence').glob('sealed_5_*') if (d / 'result.json').exists() or (d / 'run_meta.json').exists() or (d / 'agent').exists() or (d / 'teacher').exists()
                or any(str(x) in f.name for f in d.rglob('*') for x in s5.BLOCK_5)]
        self.assertEqual([d.name for d in done], ['sealed_5_20261221b'])
        jobs = json.loads((done[0] / 'run_meta.json').read_text())['jobs']
        self.assertEqual(sorted((j['who'], j['seed']) for j in jobs), sorted((w, s) for w in s5.WHO for s in s5.BLOCK_5))
        self.assertTrue(all(j['rc'] == 0 for j in jobs))
        with self.assertRaises(SystemExit):
            s5.refuse_if_done()


if __name__ == '__main__':
    unittest.main()
