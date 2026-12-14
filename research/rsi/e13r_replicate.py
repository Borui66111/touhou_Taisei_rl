#!/usr/bin/env python3
"""M24 / E13r (claude/taisei-rsi-worker-brief-20261130.md §M24 = brief 2026-11-29-i §M24): replicate E13 (M17)
for power on NEW training-seed blocks.

Recipe = research/rsi/e13_oracle_relabel.py (M17, T-20261128-97) UNCHANGED: ORACLE (M16 pruned oracle, H = 60,
K_HOLD = 8, PRUNE_TOP = 8 + stay, danger = teacher max < -1, 'alive_drop', 120-decision pre-hit windows, single-
threaded replay labelling, fail-closed digests) and a fresh CONTROL (teacher labels, = E9-ON's procedure), both
from the same three E8 children (e8_child_of_48500/48600/48700, weights + Adam state), 4 x 20k student-driven
decisions, beta = 0, Stage 1 Easy, skills NONE, no movement mask; evaluation as M17 (16 dev seeds 42152-42167,
deterministic argmax, gate v2, audit v2, beyond-teacher vs T-66); mechanism as M17 on the replicate's 48600 pair.

This driver does not modify e13; it patches, inside its own processes only:
  * training seeds: train_seed_r(parent) = parent + 8000 + 1000 * k = 56500 / 57600 / 58700 onwards
    (E8/E9/E13/E13b used 50500-55799; dev 42152-42167, sealed 43000-43099 and the PPO block 47000-47999 are
    disjoint; e13's FORBIDDEN set is extended by 50000-55999 so a walk into an old block fails closed);
  * LABEL_CAP 4.2M -> 3.2M per ORACLE candidate (replay + worst-case lookahead), so the worst case of the whole
    replicate fits the brief's 40M SGT-day launch rule; M17's actual relabel spend was 2.24-2.38M with 0 dropped;
  * candidate names e13r_<arm>_of_<parent>, TASK_ID 'M24', PREREGISTRATION;
  * e13.__file__ -> this file, so every child process (train / label / eval / mech / card) runs patched.

Verdicts (preregistered; brief -i §M24):
  H24 (replicate alone, M17 rules verbatim): rel = (ORACLE - CONTROL) / CONTROL per parent (16-seed means).
    FALSIFIED if mean rel <= 0; SUPPORTED if mean rel >= +10% AND >= 2/3 rel > 0 AND no rel < -10% AND Bombs = 0
    (all ORACLE episodes) AND mechanism (ORACLE-48600 student pre-hit oracle-fatal <= 0.75 x CONTROL-48600's);
    otherwise INDETERMINATE; incomplete -> INDETERMINATE. Added (stricter only): an ORACLE candidate that drops
    > 10% of its relabel targets at the cap counts as incomplete.
  Pooled secondary (labelled post-hoc-pooled, fixed before the replicate runs): 6 pairs = M17's 3 committed rel
    (T-20261128-100) + the replicate's 3. SUPPORTED if mean >= +5% AND >= 4/6 > 0 AND no pair < -15%;
    FALSIFIED if mean <= 0; otherwise INDETERMINATE; replicate incomplete -> INDETERMINATE.

Modes: g0 / fidelity-check (checks before the preregistration), run, train / label / eval-episode / mech-rollout
(child processes, delegated to e13), finalize / recompute (pure).
"""
from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import e9_dagger_continue as e9  # noqa: E402
import e13_oracle_relabel as e13  # noqa: E402

PREREGISTRATION = 'T-20261128-119'
TASK_ID = 'M24'
PARENTS = list(e13.PARENTS)
SEED_OFFSET = 8000
OLD_BLOCKS = range(50000, 56000)               # E8 / E9 / E13 / E13b training blocks (50500-55799 used)
LABEL_CAP_R = 3_200_000
CAP_DROP_LIMIT = 0.10
M17_DIR = 'research/rsi/evidence/e13_oracle_relabel_20261129'
G0 = {'parent': 48700, 'seed': 42152, 'alive': 5544}
POOL_MEAN_MIN, POOL_IMPROVED_MIN, POOL_FLOOR = 0.05, 4, -0.15
_ORIG = {'aggregate': e13.aggregate}


def train_seed_r(parent):
    return parent + SEED_OFFSET + 1000 * ((parent - 48500) // 100)


class _E9Seeds:
    """e9 with the replicate's training-seed blocks; everything else passes through."""

    def __getattr__(self, name):
        return getattr(e9, name)

    @staticmethod
    def train_seed(arm, parent):
        if arm != 'ON':
            raise ValueError('E13r only uses the ON recipe')
        return train_seed_r(parent)


def cand(arm, parent):
    return f'e13r_{arm.lower()}_of_{parent}'


def install():
    """Patch e13 in this process (idempotent). Child processes re-enter through this file."""
    e13.PREREGISTRATION = PREREGISTRATION
    e13.TASK_ID = TASK_ID
    e13.LABEL_CAP = LABEL_CAP_R
    e13.cand = cand
    e13.e9 = _E9Seeds()
    e13.FORBIDDEN = set(e13.FORBIDDEN) | set(OLD_BLOCKS)
    e13.__file__ = str(pathlib.Path(__file__).resolve())
    e13.aggregate = aggregate


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs) if xs else None


def m17_relative_changes():
    r = json.loads((ROOT / M17_DIR / 'result.json').read_text())
    return {int(k): float(v) for k, v in r['verdict_evidence']['relative_change'].items()}


def cap_limited(res):
    """{candidate: dropped share} for ORACLE candidates whose dropped share exceeds CAP_DROP_LIMIT."""
    out = {}
    for c, ent in res['candidates'].items():
        t = ent.get('relabel_totals')
        if not t:
            continue
        share = t['dropped_at_cap'] / t['candidate_targets'] if t['candidate_targets'] else 0.0
        if share > CAP_DROP_LIMIT:
            out[c] = share
    return out


def verdict_pooled(m17_rel, rep_rel, replicate_complete):
    pairs = [m17_rel[p] for p in PARENTS] + [rep_rel[p] for p in PARENTS] if replicate_complete else []
    ev = {'pairs': pairs, 'mean': mean(pairs) if pairs else None,
          'improved': sum(v > 0 for v in pairs), 'min': min(pairs) if pairs else None,
          'rule': 'SUPPORTED if mean >= +5% AND >= 4/6 > 0 AND no pair < -15%; FALSIFIED if mean <= 0',
          'label': 'post-hoc-pooled (rule fixed in brief 2026-11-29-i and T-20261128-119 before the replicate ran)'}
    if not replicate_complete or len(pairs) != 6:
        return 'INDETERMINATE', ev
    if ev['mean'] <= 0:
        return 'FALSIFIED', ev
    if ev['mean'] >= POOL_MEAN_MIN and ev['improved'] >= POOL_IMPROVED_MIN and ev['min'] >= POOL_FLOOR:
        return 'SUPPORTED', ev
    return 'INDETERMINATE', ev


def seed_audit(res):
    used = sorted({s for ent in res['candidates'].values() for s in ent.get('training_episode_seeds', [])})
    bad = [s for s in used if s in OLD_BLOCKS or 42152 <= s <= 42167 or 43000 <= s <= 43099 or 47000 <= s <= 47999]
    blocks = {str(p): [s for s in used if train_seed_r(p) <= s < train_seed_r(p) + 1000] for p in PARENTS}
    return {'blocks_start': {str(p): train_seed_r(p) for p in PARENTS},
            'used_range_per_parent': {p: [min(v), max(v)] if v else None for p, v in blocks.items()},
            'n_used': len(used), 'overlap_with_old_dev_sealed_ppo': bad, 'pass': not bad}


def aggregate(out):
    res = _ORIG['aggregate'](out)
    res['schema'] = 'e13r_replicate_v1'
    res['spec']['training_seed_blocks'] = {str(p): train_seed_r(p) for p in PARENTS}
    res['spec']['label_cap_note'] = 'M17 used 4.2M; tightened for the 40M SGT-day launch rule (T-20261128-119)'
    h17, ev = res.pop('verdict')['H17'], res['verdict_evidence']
    capped = cap_limited(res)
    complete = bool(ev['evaluation_complete']) and not capped
    h24 = h17 if complete else 'INDETERMINATE'
    ev['cap_limited_candidates'] = capped
    ev['replicate_complete'] = complete
    rep_rel = {int(k): v for k, v in ev['relative_change'].items()}
    pooled, pev = verdict_pooled(m17_relative_changes(), rep_rel, complete and len(rep_rel) == 3)
    res['verdict'] = {'H24_replicate_M17_rules': h24, 'H24_pooled_6_pairs_post_hoc': pooled}
    res['pooled_evidence'] = pev
    res['seed_audit'] = seed_audit(res)
    # e13 compares its CONTROL with committed E9-ON; with new seed blocks that is not a reproduction check.
    cmp = res.pop('control_vs_committed_e9_on')
    res.pop('control_vs_committed_e9_on_flag_gt_15pct')
    res['control_vs_e9_on_report_only_different_seed_blocks'] = cmp
    return res


def cmd_g0(argv):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--library', required=True)
    p.add_argument('--resource-path')
    p.add_argument('--out-dir', required=True)
    a = p.parse_args(argv)
    root = pathlib.Path(a.out_dir) / 'g0'
    root.mkdir(parents=True, exist_ok=False)
    pre = root / f'e8_child_{G0["parent"]}_{G0["seed"]}'
    lib = ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])
    r = subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve()), 'eval-episode', '--parent',
                        str(G0['parent']), '--checkpoint', str(e9.reference_checkpoint(G0['parent'])), '--seed',
                        str(G0['seed']), '--trace-out', f'{pre}.trace.jsonl.gz', '--report-out',
                        f'{pre}.report.jsonl.gz', '--steps-out', f'{pre}.steps.jsonl.gz'] + lib,
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f'g0 failed: {r.stderr[-1500:]}')
    rep = e13.read_gz(f'{pre}.report.jsonl.gz')[0]
    res = {**G0, 'observed_alive': rep['alive_frames'], 'frames': rep['frames'],
           'pass': rep['alive_frames'] == G0['alive']}
    (root / 'g0.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps(res))
    return 0 if res['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    install()
    if argv and argv[0] == 'g0':
        return cmd_g0(argv[1:])
    if argv and argv[0] == 'run':
        out = pathlib.Path(argv[argv.index('--out-dir') + 1])
        if not json.loads((out / 'g0' / 'g0.json').read_text()).get('pass'):
            sys.exit('g0 did not pass; refusing to run')
    return e13.main(argv)


if __name__ == '__main__':
    sys.exit(main())
