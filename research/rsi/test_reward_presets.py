"""QA-3: the named reward preset v2.1 in env.py equals the values the E12/E14 drivers actually trained with.

Pure test (no torch, no simulator): env.py is imported for its constants only; the drivers' module-level
constants are read with ast so their torch imports are not needed.
"""
from __future__ import annotations

import ast
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'my_test'))


def _module_constants(path):
    tree = ast.parse(path.read_text())
    consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
            if len(targets) == 1 and isinstance(targets[0], ast.Tuple) and isinstance(node.value, ast.Tuple):
                for t, v in zip(targets[0].elts, node.value.elts):
                    if isinstance(t, ast.Name):
                        try:
                            consts[t.id] = ast.literal_eval(v)
                        except ValueError:
                            pass
            elif len(targets) == 1 and isinstance(targets[0], ast.Name):
                try:
                    consts[targets[0].id] = ast.literal_eval(node.value)
                except ValueError:
                    pass
    return consts, tree


def _dict_call(tree, name, consts):
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name):
            call = node.value
            assert isinstance(call, ast.Call) and call.func.id == 'dict'
            out = {}
            for kw in call.keywords:
                v = kw.value
                out[kw.arg] = consts[v.id] if isinstance(v, ast.Name) else ast.literal_eval(v)
            return out
    raise KeyError(name)


class RewardPresetTests(unittest.TestCase):
    def setUp(self):
        from native_rl.env import EnvConfig, REWARD_PRESETS
        self.EnvConfig, self.presets = EnvConfig, REWARD_PRESETS

    def test_v21_matches_e12_driver(self):
        consts, tree = _module_constants(ROOT / 'research/rsi/e12_ppo_warmstart.py')
        self.assertEqual(_dict_call(tree, 'ENV_V21', consts), self.presets['v2.1'])

    def test_v21_matches_e14_driver(self):
        consts, tree = _module_constants(ROOT / 'research/rsi/e14_ppo_core.py')
        self.assertEqual(_dict_call(tree, 'V21_ENV', consts), self.presets['v2.1'])

    def test_preset_builds_envconfig_with_standing_values(self):
        cfg = self.EnvConfig(library_path='unused', **self.presets['v2.1'])
        self.assertEqual((cfg.reward_version, cfg.shaping_weight, cfg.stay_penalty, cfg.shaping_gamma,
                          cfg.shaping_scale), ('v2', 250.0, -3.0, 0.999, 29.4489))

    def test_dataclass_defaults_unchanged(self):
        # v1 and recompute of v2.0 evidence (M10/E11) depend on the old defaults staying as they were.
        cfg = self.EnvConfig(library_path='unused')
        self.assertEqual((cfg.reward_version, cfg.shaping_weight, cfg.stay_penalty), ('v1', 1.0, -0.5))


if __name__ == '__main__':
    unittest.main()
