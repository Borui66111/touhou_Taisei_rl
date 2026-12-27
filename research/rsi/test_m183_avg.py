"""Tests for M183's averaged weights (m183_avg.py); torch, no simulator."""
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
try:
    import numpy  # noqa: F401
    import torch
except ImportError:
    raise unittest.SkipTest('torch / numpy missing')
import m183_avg as a  # noqa: E402

REAL = {612: HERE / 'fanout/results/m179-train-20261221/train-safe-48600/m179_safe_of_48600/cp1_model_phase251.pt',
        630: HERE / 'fanout/results/m180-train-seg2-20261221/train-safe-48500/m180_safe_of_48500/cp1_model_phase251.pt'}


def fake(j, x=None, **meta):
    g = torch.Generator().manual_seed(j if x is None else x)
    m = {'input_dim': 612, 'actions': 18, 'skills': 3, 'width': 128, 'policy_type': 'skill', 'skill_action_mask_version': 'v'}
    return dict(m, model={'a.weight': torch.randn(5, 4, generator=g), 'skip.weight': torch.randn(3, 3, generator=g)}, optimizer={'state': {0: torch.ones(3)}}, **meta)


class T(unittest.TestCase):
    def chain(self, d, x=None, drop=None):
        for j in range(270, 288):
            torch.save(fake(j, x), pathlib.Path(d) / f'model_phase{j}.pt')
            if j in a.PHASES and j != drop:
                a.save_weights(d, d, j)
        return pathlib.Path(d) / 'model_phase287.pt'

    def test_phases(self):
        self.assertEqual((a.PHASES[0], a.PHASES[-1], len(a.PHASES), sorted(j % 12 for j in a.PHASES)), (276, 287, 12, list(range(12))))

    def test_mean_of_equal_models_is_the_model(self):
        with tempfile.TemporaryDirectory() as d:
            last = self.chain(d, x=5)
            o = a.average(a.load_set(d))
            self.assertTrue(a.same_model(o, torch.load(last, weights_only=False)))
            r = a.export(d, last, pathlib.Path(d) / 'avg.pt')
            self.assertEqual(set(r['distance_to_last'].values()), {0.0})

    def test_mean_uses_exactly_the_twelve(self):
        with tempfile.TemporaryDirectory() as d:
            last = self.chain(d)
            f = pathlib.Path(d) / 'avg.pt'
            r = a.export(d, last, f)
            o = torch.load(f, weights_only=False)
            want = torch.stack([fake(j)['model']['a.weight'].double() for j in range(276, 288)]).mean(0).float()
            self.assertTrue(torch.allclose(o['model']['a.weight'], want, atol=1e-7, rtol=0))
            self.assertEqual((o['averaged_phases'], list(o['model']), 'optimizer' in o, o['skill_action_mask_version']), (list(range(276, 288)), ['a.weight', 'skip.weight'], False, 'v'))
            self.assertTrue(a.gate(d, last, f, r['sha256']))
            self.assertFalse(a.gate(d, last, f, 'x' * 64))
            self.assertFalse(a.gate(d, pathlib.Path(d) / 'model_phase286.pt', f, r['sha256']))
            torch.save(dict(o, model=dict(o['model'], **{'skip.weight': o['model']['skip.weight'] + 1})), f)     # another average under its own sha
            self.assertFalse(a.gate(d, last, f, a.sha256(f)))
            with self.assertRaises(RuntimeError):
                a.export(d, pathlib.Path(d) / 'model_phase286.pt', f)

    def test_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            self.chain(d, drop=280)
            with self.assertRaises(FileNotFoundError):
                a.load_set(d)
        ok = [{'phase': j, 'source_sha256': '', 'model': fake(j)['model'], 'meta': {'input_dim': 612, 'skill_action_mask_version': 'v'}} for j in a.PHASES]
        a.check_set(ok)
        for bad in (ok[1:] + ok[:1], ok[:-1], ok[:-1] + [dict(ok[-1], meta={'input_dim': 630})], ok[:-1] + [dict(ok[-1], model={'a.weight': ok[0]['model']['a.weight']})],
                    ok[:-1] + [dict(ok[-1], model={k: v * float('nan') for k, v in ok[-1]['model'].items()})]):
            with self.assertRaises(RuntimeError):
                a.check_set(bad)

    def test_file_name_survives_a_continuation(self):
        import m175_continue as mc
        self.assertEqual([mc.copy_rel(f'avg/weights_phase{j}.pt', 280) for j in (276, 280, 281)], [True, True, False])

    def test_real_checkpoints(self):
        """On a committed model of either base: all tensors kept, the average of twelve copies loads through the pinned loader and is the same function."""
        for n, f in REAL.items():
            if not f.exists():
                continue
            with tempfile.TemporaryDirectory() as d:
                for j in a.PHASES:
                    (pathlib.Path(d) / f'model_phase{j}.pt').symlink_to(f)
                    a.save_weights(d, d, j)
                a.export(d, pathlib.Path(d) / 'model_phase287.pt', pathlib.Path(d) / 'avg.pt')
                o, ref = (torch.load(x, map_location='cpu', weights_only=False) for x in (pathlib.Path(d) / 'avg.pt', f))
                self.assertEqual((o['input_dim'], len(o['model'])), (n, 12 if n == 612 else 13))
                self.assertTrue(a.same_model(o, ref))
                self.assertTrue(o['skill_action_mask_version'])


if __name__ == '__main__':
    unittest.main()
