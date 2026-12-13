#!/usr/bin/env python3
"""M124 (lane B): Stage 6 death anatomy under the COMBINED fork -- diagnosis on SPENT VAL logs (no training, no new
seed, no dev, no sealed seed; no counted episode). No SUPPORTED / FALSIFIED claim.

Brief claude/taisei-rsi-worker-brief-20261213-d.md, lane B follow-up M124 (supervisor Cycle 85; dispatched Cycle 86).
This file, its test and its declaration (`declare` -> evidence/m124_comb_anatomy_20261213/declaration.json) are
committed BEFORE any sample life loss is classified; the plumbing smoke (`smoke`) runs on 2 episodes outside the sample.

THIN WRAPPER over the pinned M122 analysis `m122_s6_anatomy.py` (sha256 bf6ebd05..., UNCHANGED; its rules, classes,
T search, killer / exact-fork code, compute and orchestration are used as they are). `bind()` rebinds only:
  SAMPLES  primary = M121 CP1 ARM (comb) S6E: fanout/results/m121-cp1-20261213/cp1-<p>/cp1/s6e/m121_comb_of_<p>/bomb/
           146100..146107, lineages 48500 / 48600 / 48700 (24 episodes; every life loss, 70 by the committed traces);
           report = EMPTY (the brief: no M121 CP2 dev episode is used; dev stays untouched).
  SMOKE    M121 CP1 ARM S5E 48500 / 146005 and 48700 / 146005 (outside the sample; first life loss only).
  Native   -> CombNative: M122's child process object with the recomputed STUDENT / active fork = the M121 ARM:
           LATE-107-COMBO masked deterministic argmax (the same model file M122 loads; its sha256 must also equal
           m121_combined_fork.committed_model_sha(<cand>), fail closed) -> tti_shield_ext.shield_action_ext(x2, masked
           logits, move, tsb.H, tsb.FALLBACK) with x2 = tti_fork_comb.substitute_tti(x, tti_fork_comb.first_hit(snapshot,
           history, tele=True)) -- exactly M121's CombGuard computation (pinned tti_fork_comb 6711c4e3...; fork2 fd2_m0
           + tele_r6, per-action min). The fork history is M122's HistEnv ProjectileHistory (pushed on every observed
           snapshot, as M121's CombEnv). Bomb channel forced 0 (as M122). The "active fork" for class U is this
           combined fork; t_played_j0 is decoded from its first-hit frames (tti_fork_comb.decode = tti_fork2.decode).
  READING  M122's three rules in M122's order, plus the brief's added rule appended last:
           T >= 40 % -> "S6 needs earlier positioning"; E-sel >= 40 % -> "shield escape selection";
           U >= 30 % -> "perception still blind"; B >= 30 % -> "Bomb timing". Every rule that holds is reported; the
           reading is the first that holds in this order; otherwise "mixed".
  TASK_ID / OUT / PINS, and m122.__file__ -> this file, so that M122's orchestration spawns THIS file's children
           ('diag' / 'fresh') and its declaration / run sha check refer to this file (disclosed rebinding).
  compute  M122's compute, plus an 'm124_extra' block (report only): Bomb stock and Bomb active at k - 15 for every
           life loss and by class, committed Bomb steps in k-15..k, B split (Bomb active at k vs enemy / unidentified
           killer), killer entity type and NOCLEAR by class, boss phase 9 (final spell) share.
Disclosed: the M122 child writes its fixed label 'fork': 'fork2' in each per-episode output (the field is not used by
any rule); the active fork in this task is the combined fork (declaration 'active_fork').
Classes, precedence, T (M57 best_of_safe over m25 continuation_policy / fork_jobs at k - 15, K_HOLD 8, H 120,
H_PREFIX 60, alive_drop; continuations {v3-m3, the M121 ARM stack with Bomb 0}), U (j0 = k - 5, TOL 2), fidelity
(stack identity with the committed shield row + executed action at EVERY decision; pre-alive every step) and the
fresh-vs-fork check (4 pairs) are M122's, unchanged (see m122_s6_anatomy.py docstring, declared @ 4957a0d3).
BUDGET: <= 1.5M decisions (replay steps + continuation frames + smoke + fidelity), hard stop 2.0M; declared worst case
checked before launching.
Modes: declare | smoke | run | diag / fresh (children) | compute | recompute (M122's, rebound).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))

M122_SHA = 'bf6ebd0512e6ac5768ff9b9046db4688882a714cd13c633b297cc47ab0c5f96f'
COMB_SHA = '6711c4e340bf6a3aa1b9b9cd05df2ff610b42ea9df8c155282c3cf8c6f737896'
M121_SHA = '4c46d14c87d8407984aa821f900fffe9858f284f86affa6a48c60a9801f3b695'


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


for _f, _h in (('m122_s6_anatomy.py', M122_SHA), ('tti_fork_comb.py', COMB_SHA), ('m121_combined_fork.py', M121_SHA)):
    if _sha(HERE / _f) != _h:
        raise SystemExit(f'M124 pin mismatch: {_f}')

import m122_s6_anatomy as m122  # noqa: E402  (pinned, unchanged)

TASK_ID = 'M124'
BRIEF = 'claude/taisei-rsi-worker-brief-20261213-d.md (lane B follow-up M124; dispatch Cycle 86)'
OUT = HERE / 'evidence' / 'm124_comb_anatomy_20261213'
CP1_JOB = 'm121-cp1-20261213'
SAMPLES = {'primary': (CP1_JOB, 's6e', 'm121_comb_of', list(range(146100, 146108)), 'comb'),
           'report': (CP1_JOB, 's6e', 'm121_comb_of', [], 'comb')}
SMOKE = [(CP1_JOB, 's5e', 'm121_comb_of', 48500, 146005), (CP1_JOB, 's5e', 'm121_comb_of', 48700, 146005)]
READING = tuple(m122.READING) + (('B', 0.30, 'Bomb timing'),)
PINS = {**m122.PINS, 'm122_s6_anatomy.py': M122_SHA[:8], 'tti_fork_comb.py': COMB_SHA[:8],
        'm121_combined_fork.py': M121_SHA[:8]}
ACTIVE_FORK = 'tti_fork_comb.first_hit(snapshot, history, tele=True) = min(fork2 fd2_m0, tele_r6) per action'


class CombNative(m122.Native):
    """M122's child object; the student / active fork is M121's ARM (combined fork)."""

    def __init__(self, a, e):
        if not str(e['cand']).startswith('m121_comb_of_'):
            raise RuntimeError(f'not an M121 ARM episode: {e["cand"]} (fail closed)')
        super().__init__(a, e)
        import m121_combined_fork as m121
        import tti_fork_comb as fc
        if self.model_sha != m121.committed_model_sha(e['cand']):
            raise RuntimeError('student model sha256 != M121 ARM model (fail closed)')
        self.fc = fc

    def stack(self, obs):
        """M121 ARM movement (Bomb channel forced 0): (move, a, over, t_chosen, t_new, fallback, first_comb)."""
        if self.holder['obs'] is not obs:
            raise RuntimeError('student: observation is not the env\'s latest (fail closed)')
        torch = self.torch
        with torch.no_grad():
            x = torch.as_tensor(self.tp.skill_features(obs), dtype=torch.float32).unsqueeze(0)
            logits = self.model(x)[0]
        lg = self.apply_mask(logits, [self.mask(obs)])
        move = int(lg.argmax(dim=1).item())
        first, _info = self.fc.first_hit(self.env.prev, self.hist, tele=True)
        x2 = self.fc.substitute_tti(x[0].tolist(), first)
        a, over, inf = self.ext.shield_action_ext(x2, lg[0].tolist(), move, self.h, self.fb)
        return [move, int(a), int(over), inf.get('t_chosen'), inf.get('t_new'), int(inf.get('reason') == 'fallback')], \
            first


_BASE_COMPUTE = m122.compute


def extra(out_dir=None):
    """Report-only additions over the per-episode outputs (primary sample)."""
    d = pathlib.Path(out_dir or OUT)
    pl = json.loads((d / 'declaration.json').read_text())['plan']
    deaths = []
    for e in pl['primary']:
        if not e['life_losses']:
            continue
        r = m122.read_gz(d / 'primary' / f"{m122._name(e['episode'])}.json.gz")[0]
        if r['pass']:
            deaths += r['deaths']
    return summarize_extra(deaths)


def summarize_extra(deaths):
    def hist(xs):
        out = {}
        for x in xs:
            out[str(x)] = out.get(str(x), 0) + 1
        return dict(sorted(out.items()))
    cls = sorted({str(x['class']) for x in deaths})
    return {'n': len(deaths),
            'stock_at_k15': hist(x.get('stock_j') for x in deaths),
            'stock_at_k15_by_class': {c: hist(x.get('stock_j') for x in deaths if str(x['class']) == c) for c in cls},
            'bomb_active_at_k15': sum(int(x.get('bomb_active_j', 0) or 0) for x in deaths),
            'with_committed_bomb_step_k15_k': sum(1 for x in deaths if x['bomb_steps_j_k']),
            'b_split': {'bomb_active_k': sum(1 for x in deaths if x['bomb_active_k']),
                        'enemy_or_unidentified_killer_not_bomb_active': sum(
                            1 for x in deaths if not x['bomb_active_k']
                            and x['killer']['kind'] in ('enemy', 'unidentified'))},
            'entity_type_by_class': {c: hist(x['entity_type'] for x in deaths if str(x['class']) == c) for c in cls},
            'noclear_by_class': {c: sum(1 for x in deaths if str(x['class']) == c and x['noclear']) for c in cls},
            'final_spell_phase9': sum(1 for x in deaths if x['boss_active'] and x['boss_phase'] == 9)}


def compute(out_dir=None, write=True):
    res = _BASE_COMPUTE(out_dir, write=write)
    res['m124_extra'] = extra(out_dir)
    res['active_fork'] = ACTIVE_FORK
    if write:
        d = pathlib.Path(out_dir or OUT)
        (d / 'result.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    return res


def cmd_declare(a):
    import m57_death_anatomy as m57
    import m25_best_of_continuation as m25
    if (m57.VERDICT_K, m57.K_HOLD, m57.H, m57.H_PREFIX) != (m122.VERDICT_K, m122.K_HOLD, m122.H, m122.H_PREFIX) or \
            (m25.K_HOLD, m25.H, m25.H_PREFIX, m25.HIT_RULE) != (m122.K_HOLD, m122.H, m122.H_PREFIX, 'alive_drop'):
        raise SystemExit('M57 / M25 constants differ')
    pl = m122.plan()
    if pl['report'] or pl['report_t_selected']:
        raise SystemExit('M124 has no report sample')
    w = m122.worst_case(pl)
    if w['total'] > m122.BUDGET:
        raise SystemExit(f'declared worst case {w["total"]} > budget {m122.BUDGET}')
    OUT.mkdir(parents=True, exist_ok=True)
    dec = {'task': TASK_ID, 'brief': BRIEF, 'script': 'research/rsi/m124_comb_anatomy.py',
           'script_sha256': _sha(__file__), 'base_script': 'research/rsi/m122_s6_anatomy.py',
           'base_script_sha256': M122_SHA, 'base_declaration': 'M122 declaration @ 4957a0d3', 'pins': m122.pins(),
           'active_fork': ACTIVE_FORK,
           'functions_cited': {'m57_death_anatomy.best_of_safe': 'research/rsi/m57_death_anatomy.py',
                               'm25_best_of_continuation.continuation_policy':
                                   'research/rsi/m25_best_of_continuation.py',
                               'm25_best_of_continuation.fork_jobs': 'research/rsi/m25_best_of_continuation.py',
                               'tti_fork_comb.first_hit': 'research/rsi/tti_fork_comb.py'},
           'constants': {'VERDICT_K': m122.VERDICT_K, 'K_HOLD': m122.K_HOLD, 'H': m122.H, 'H_PREFIX': m122.H_PREFIX,
                         'hit_rule': 'alive_drop', 'J0_OFFSET': m122.J0_OFFSET, 'TOL': m122.TOL,
                         'NOCLEAR': m122.NOCLEAR, 'N_FIDELITY': m122.N_FIDELITY, 'HALF_SEED': m122.HALF_SEED},
           'classes': list(m122.CLASSES), 'reading': [list(r) for r in READING],
           'sample': {k: SAMPLES[k][:4] for k in SAMPLES}, 'smoke': [list(s) for s in SMOKE], 'plan': pl,
           'worst_case': w, 'budget': m122.BUDGET, 'hard_stop': m122.HARD_STOP,
           'life_losses': {n: sum(len(e['life_losses']) for e in pl[n]) for n in ('primary', 'report')},
           'rules': __doc__, 'base_rules': m122.__doc__}
    (OUT / 'declaration.json').write_text(json.dumps(dec, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'worst_case': w['total'], 'life_losses': dec['life_losses']}))


def bind():
    """Rebind the pinned M122 module for M124 (its source is unchanged)."""
    for k, v in dict(TASK_ID=TASK_ID, OUT=OUT, SAMPLES=SAMPLES, SMOKE=SMOKE, READING=READING, PINS=PINS,
                     Native=CombNative, compute=compute, cmd_declare=cmd_declare,
                     __file__=str(pathlib.Path(__file__).resolve())).items():
        setattr(m122, k, v)
    return m122


bind()


def main(argv=None):
    m122.main(argv)


if __name__ == '__main__':
    main()
