"""risk_aware_scores refactor (brief M2 step 1): the teacher's action must be unchanged.

Compares risk_aware_action against a frozen copy of the pre-refactor loop (commit 2f3e556)
on 3000 seeded synthetic observations, including exact ties. Source-only; not gameplay evidence.
"""
import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import risk_aware_teacher as rat  # noqa: E402


def legacy_risk_aware_action(obs, horizon=18):
    """Verbatim pre-refactor selection loop (risk_aware_teacher.py @ 2f3e556)."""
    W, H = rat.WIDTH, rat.HEIGHT
    p = obs["player"]
    px, py = float(p[0]) * W, float(p[1]) * H
    boss = obs["boss"]
    target_x = max(rat.LEFT, min(rat.RIGHT, px + float(boss[1]) * W)) if boss[0] else W / 2.0
    target_y = 480.0
    best_action, best_score = 0, float("-inf")
    for action in range(18):
        dx, dy = rat.DIRECTIONS[action % 9]
        norm = math.hypot(dx, dy) or 1.0
        speed = 2.5 if action >= 9 else 5.5
        vx, vy = speed * dx / norm, speed * dy / norm
        nx, ny = px + vx * horizon, py + vy * horizon
        wall_cost = rat._wall_penalty(px, py, nx, ny, vx, vy)
        position_cost = .022 * abs(max(rat.LEFT, min(rat.RIGHT, nx)) - target_x) + .016 * abs(
            max(rat.TOP, min(rat.BOTTOM, ny)) - target_y)
        risk = sum(rat._risk_for_bullet(b, vx, vy, horizon) for b in obs["bullets"])
        for z in obs["lasers"]:
            if len(z) < 4 or not z[3]:
                continue
            lx, ly = float(z[0]) * W, float(z[1]) * H
            t = min(horizon, 8)
            sep = math.hypot(lx - vx * t, ly - vy * t)
            clearance = max(0.0, sep - 30.0 * abs(float(z[2])) - 6.0)
            risk += 60.0 * math.exp(-clearance / 16.0)
        motion_cost = .04 * (abs(dx) + abs(dy))
        score = -risk - wall_cost - position_cost - motion_cost
        if score > best_score:
            best_score = score
            best_action = action
    return best_action


def synthetic_obs(rng):
    kind = rng.random()
    # Player anywhere, often near walls; relative bullet/laser coordinates as in env obs.
    x = rng.choice([rng.uniform(0, 1), rng.uniform(0, .06), rng.uniform(.94, 1)])
    y = rng.choice([rng.uniform(0, 1), rng.uniform(0, .05), rng.uniform(.95, 1), 480 / 560])
    bullets = []
    for _ in range(0 if kind < .1 else rng.randint(1, 24)):
        bullets.append([rng.uniform(-.3, .3), rng.uniform(-.3, .3), rng.uniform(-.4, .4),
                        rng.uniform(-.4, .4), rng.uniform(0, .5), rng.uniform(0, .5),
                        int(rng.random() > .1)])
    lasers = [[rng.uniform(-.3, .3), rng.uniform(-.3, .3), rng.uniform(0, .5), int(rng.random() > .2)]
              for _ in range(rng.randint(0, 3) if kind > .7 else 0)]
    boss = [int(rng.random() > .5), rng.uniform(-.5, .5), 0, 0, 0, 0]
    return {"player": [x, y, 0, 0, 0, 3, 3, 0], "boss": boss, "bullets": bullets, "lasers": lasers}


class RiskAwareScoresTests(unittest.TestCase):
    def test_action_unchanged_on_3000_observations(self):
        rng = random.Random(20261128)
        ties = 0
        for i in range(3000):
            obs = synthetic_obs(rng)
            horizon = 18 if i % 5 else rng.randint(1, 60)
            scores = rat.risk_aware_scores(obs, horizon)
            self.assertEqual(len(scores), 18)
            best = max(scores)
            ties += sum(s == best for s in scores) > 1
            self.assertEqual(rat.risk_aware_action(obs, horizon), legacy_risk_aware_action(obs, horizon), i)
            self.assertEqual(rat.risk_aware_action(obs, horizon), scores.index(best), i)
        # Empty-bullet states produce exact ties (e.g. focus vs unfocus "stay"); they must be covered.
        self.assertGreater(ties, 0)

    def test_first_maximum_tie_break(self):
        obs = {"player": [.5, 480 / 560, 0, 0, 0, 3, 3, 0], "boss": [0, 0, 0, 0, 0, 0],
               "bullets": [], "lasers": []}
        scores = rat.risk_aware_scores(obs)
        self.assertEqual(scores[0], scores[9])  # still vs focused-still
        self.assertEqual(rat.risk_aware_action(obs), 0)

    def test_horizon_guard_applies_to_scores(self):
        obs = {"player": [.5, .5, 0, 0, 0, 3, 3, 0], "boss": [0, 0, 0, 0, 0, 0], "bullets": [], "lasers": []}
        for bad in (0, 61, True, 1.5):
            with self.assertRaises(ValueError):
                rat.risk_aware_scores(obs, bad)


if __name__ == '__main__':
    unittest.main()
