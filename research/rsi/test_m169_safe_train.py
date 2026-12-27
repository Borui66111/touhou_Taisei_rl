"""Pure tests for M169's training driver (m169_safe_train.py); no simulator."""
import json
import pathlib
import subprocess
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy  # noqa: F401
except ImportError:
    raise unittest.SkipTest('numpy missing')
try:
    import torch
except ImportError:
    torch = None
HEAD = f'import sys, json; sys.path[:0] = [{str(HERE)!r}, {str(HERE.parents[1] / "my_test")!r}]\n'


def child(code):
    """The driver rebinds M168's names at import: every test runs in its own process."""
    r = subprocess.run([sys.executable, '-c', HEAD + code], capture_output=True, text=True)
    if r.returncode:
        raise AssertionError(r.stderr[-2500:])
    return json.loads(r.stdout.strip().splitlines()[-1])


class Wiring(unittest.TestCase):
    def test_recipe_is_m165s_with_own_names(self):
        code = '''
import {0} as t
w = {1}
m = w(2)
c = {2}
print(json.dumps({{'lo': [m.START, m.LO, m.HI], 'sd': [list(m.m143_sd(j)) for j in range(180, 216)], 'blk': [m.BLOCK143, m.BLOCK_WIDTH143], 'caps': sorted(m.CAPS[m.ARMS[0]].items()),
  'window': [str(m.labels_source(p, j)) for p in (48500, 48600, 48700) for j in range(172, 180)], 'parent': [list(map(str, c.parent_model(p, 2))) for p in (48500, 48600, 48700)],
  'audit': dict(c.m157.AUDIT), 'stop': [m.TRAIN_DECISIONS, m.TRAIN_JOB_STOP], 'task': m.TASK_ID, 'arm': list(m.ARMS), 'job': m.JOBS['train'], 'chain': str(c.chain_dir(48500)),
  'me': m.ME[-1], 'mark': m.PREREG_MARK}}))'''
        a = child(code.format('m165_own_moves', 't.wire165', 't.m163'))
        b = child(code.format('m169_safe_train', 't.m168.wire168', 't.m163'))
        own = ('task', 'arm', 'job', 'chain', 'me', 'mark')
        self.assertEqual({k: v for k, v in a.items() if k not in own}, {k: v for k, v in b.items() if k not in own})
        self.assertEqual([b[k] for k in ('task', 'arm', 'job', 'mark')], ['M169', ['safe'], 'm169-train-20261218', 'M169 preregistration'])
        self.assertTrue(b['me'].endswith('m169_safe_train.py') and b['chain'].endswith('m169-train-20261218/train-safe-48500/m169_safe_of_48500'))

    def test_evaluation_reads_the_same_folder(self):
        r = child('''
import m169_safe_train as t
p = str(t.m168.chain_dir(48600))
import m169_safe_eval as e
print(json.dumps([p, str(e.safe_dir(48600)), e.TRAIN_JOB == t.JOBS['train']]))''')
        self.assertEqual(r[0], r[1])
        self.assertTrue(r[2])

    def test_training_is_closed_without_cp1(self):
        r = child('''
import m169_safe_train as t
cp = dict(event_id='T-2', kind='measurement', intervention='M169 CP1 (lane B)', status='succeeded', metrics=dict(checkpoint='CP1', cp1_unambiguous=True), parent_ids=[])
am = dict(event_id='T-3', kind='experiment_plan', intervention='M169 Amendment A', parent_ids=['T-2'])
bad = dict(cp, status='failed')
print(json.dumps([t.training_open(x) for x in ([], [cp], [bad], [dict(cp, metrics=dict(checkpoint='CP1', cp1_unambiguous=False))], [bad, am], [bad, dict(am, parent_ids=[])])]))''')
        self.assertEqual(r, [False, True, False, False, True, False])

    def test_skip_record_rule(self):
        r = child('''
import m169_safe_train as t
z = dict(frozen=True, max_before=0.0, max_after=0.0, finite=True, changed=False, adam_state=False)
w = dict(z, frozen=False, max_after=.1, changed=True, adam_state=True)
print(json.dumps([t.skip_record_ok(z, True), t.skip_record_ok(z, False), t.skip_record_ok(w, False), t.skip_record_ok(dict(w, changed=False), False), t.skip_record_ok(dict(z, max_after=.1), True)]))''')
        self.assertEqual(r, [True, False, True, False, False])


@unittest.skipIf(torch is None, 'torch missing')
class Layer(unittest.TestCase):
    def test_frozen_layer_is_bit_equal_and_trained_layer_moves(self):
        """The same init, the same batches, Adam restored from the committed DBT-179 checkpoint: old network v frozen layer v trained layer."""
        code = '''
import torch, pathlib, tempfile
import m169_safe_train as t
import m61_stage3_ppo as m61
from native_rl import torch_ppo
m61._install()
src = str(t.m163.parent_model(48600, 2)[0])
mode = MODE
if mode != 'old':
    t.install_skip(mode == 'frozen')
torch.manual_seed(7)
model = torch_ppo.SkillActorCritic(612)
ex, meta = torch_ppo.load_policy(src)
model.load_state_dict(ex.state_dict())
opt = torch.optim.Adam(model.parameters(), lr=1e-4)
torch_ppo._restore_init_optimizer(opt, src, 1e-4)
draw = torch.rand(3).tolist()
g = torch.Generator().manual_seed(1)
norms = []
for _ in range(5):
    x = torch.rand(64, 612, generator=g)
    lg, sk, v = model(x)
    loss = -torch.log_softmax(lg, 1)[:, 3].mean() + sk.pow(2).mean() + v.pow(2).mean()
    opt.zero_grad(set_to_none=True); loss.backward()
    norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5))); opt.step()
sd = model.state_dict()
import hashlib
h = hashlib.sha256(b''.join(sd[k].numpy().tobytes() for k in sorted(sd) if k != 'skip.weight')).hexdigest()
d = pathlib.Path(tempfile.mkdtemp())
again = None
if mode != 'old':
    cfg = __import__('native_rl.env', fromlist=['EnvConfig']).EnvConfig(library_path='x', resource_path='y')
    torch_ppo.checkpoint(model, opt, d / 'model_phase180.pt', cfg, 1, 64, skill_action_mask_version=meta['skill_action_mask_version'])
    import shutil
    shutil.copyfile(src, d / 'model_phase179.pt')
    rec = t.skip_record(d, 180, mode == 'frozen')
    m2 = torch_ppo.load_policy(str(d / 'model_phase180.pt'))[0]
    x = torch.rand(4, 612)
    o2 = torch.optim.Adam(m2.parameters(), lr=1e-4)
    if mode == 'trained':
        torch_ppo._restore_init_optimizer(o2, str(d / 'model_phase180.pt'), 1e-4)
    again = [torch.equal(model(x)[0], m2(x)[0]), t.skip_record_ok(rec, mode == 'frozen')]
print(json.dumps([h, draw, norms, meta['input_dim'], again]))'''
        old, frozen, trained = (child(code.replace('MODE', repr(m))) for m in ('old', 'frozen', 'trained'))
        self.assertEqual(old[:4], frozen[:4])                       # weights, global random stream, gradient norms
        self.assertEqual(old[1], trained[1])
        self.assertNotEqual(old[0], trained[0])
        self.assertEqual((frozen[4], trained[4]), ([True, True], [True, True]))


if __name__ == '__main__':
    unittest.main()
