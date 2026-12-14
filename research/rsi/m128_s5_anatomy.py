#!/usr/bin/env python3
"""M128 (lane B): Stage 5 death anatomy under the COMBINED fork -- diagnosis on SPENT VAL logs (no training, no new
seed, no dev, no sealed seed; no counted episode). No SUPPORTED / FALSIFIED claim.

Brief claude/taisei-rsi-worker-brief-20261214-b.md, lane B section 1 (supervisor Cycle 91). This file, its test and its
declaration (`declare` -> evidence/m128_s5_anatomy_20261214/declaration.json) are committed BEFORE any sample life
loss is classified; the plumbing smoke (`smoke`) runs on 2 episodes outside the sample.

THIN WRAPPER over the pinned M124 wrapper `m124_comb_anatomy.py` (sha256 0950addf..., UNCHANGED), which is itself a
thin wrapper over the pinned M122 analysis `m122_s6_anatomy.py` (bf6ebd05..., UNCHANGED). M124's CombNative (the M121
ARM stack: LATE-107-COMBO masked argmax -> shield_action_ext on tti_fork_comb.first_hit(..., tele=True); Bomb channel
forced 0; stack identity with the committed shield row + executed action at EVERY replayed decision, fail closed),
M122's classes, precedence B -> N -> T -> U -> E-sel -> E-pass, T (m57 best_of_safe over m25 continuation_policy /
fork_jobs at k - 15, K_HOLD 8, H 120, H_PREFIX 60, alive_drop; continuations {v3-m3, the M121 ARM stack with Bomb 0};
no Bombs), U (j0 = k - 5, TOL 2), the fresh-vs-fork fidelity check and the orchestration are used as they are.
`bind()` rebinds on the M122 module (after M124's own binding):
  SAMPLES  primary = M121 CP1 ARM (comb) S5E: fanout/results/m121-cp1-20261213/cp1-<p>/cp1/s5e/m121_comb_of_<p>/bomb/
           146000..146007, lineages 48500 / 48600 / 48700 (24 episodes; every life loss, 67 by the committed traces;
           T on every one); report = EMPTY (no dev episode is used).
  SMOKE    M121 CP1 ARM S6E 48500 / 146100 and 48700 / 146100 (spent M124 sample, OUTSIDE this sample; first life loss
           only). Not M126 ARM1 S5E 162000 (the brief's "e.g."): M124's CombNative fails closed on any candidate other
           than m121_comb_of_<p>, and no other M121 ARM S5E val episode exists (disclosed).
  TASK_ID / OUT / PINS / compute / cmd_declare, and m122.__file__ -> this file (so M122's orchestration spawns THIS
           file's 'diag' / 'fresh' children and checks this file's sha against the declaration; disclosed rebinding).
  m118     in every process importing this file, `m118_fork_fidelity.extract` and `.find_killer` (pinned module,
           UNCHANGED on disk) are wrapped:
           * extract(prev): returns M118's snapshot dict UNCHANGED; as a side record it stores, keyed by the native
             logical frame, every laser's exported spawn_id with (collision-active) its exported point positions
             (laser_points[first_point : first_point + point_count]) or (not collision-active) its spawn_id only.
           * find_killer(sk, sk1, a): M118's killer dict UNCHANGED; if the killer is a laser, the key 'laser_sub' is
             added (laser_sub() below, from the side record). Nothing else reads the side record.
ADDED REPORT FIELD (declared before classification; brief): killer sub-class for lasers, matched by the EXPORTED
  LASER IDENTITY spawn_id (M118's killer id; no nearest-segment matching), frames F_k = the killer snapshot's logical
  frame (decision k), F_k - 5, F_k - 10 (one logical frame per decision; a missing frame -> 'laser_unresolved'):
    laser_telegraph   the laser exists and is NOT collision-active at F_k - 5 (checked first);
    laser_other       not collision-active at F_k (M118 found it as collision-active only in S_{k+1});
    laser_moving      collision-active at F_k and, over the frames of [F_k - 10, F_k] at which it is collision-active,
                      some exported point moved >= 2.0 px: max over those frames f and point indices i (common prefix
                      when point_count differs) of |p_i(f) - p_i(f0)|, f0 = the earliest such frame;
    laser_static      collision-active at F_k, not moving.
  Reported with it: max displacement, active-frame count, point-count change, and whether it existed at F_k - 5.
PREREGISTERED READINGS (brief; on the PRIMARY sample; n = all classified life losses; the first that holds wins):
  R1 "moving lasers":  life losses of class U or E-sel whose killer is laser_moving >= 25 % of n  -> M129;
  R2 "linear grazes":  class U with a linear-projectile killer (entity_type 'projectile/linear') >= 30 % of n
                       -> no new lane-B task (lane A M127 covers it);
  R3 "trapped":        class T >= 20 % of n -> stop (Bomb-stock levers retired; report only);
  R4 "mixed":          none of the above -> stop.
  Report only: M124's class reading (M122 rules + 'Bomb timing'), M124's m124_extra block, laser sub-class by class,
  every rule that holds.
BUDGET: <= 1.5M decisions (replay steps + continuation frames + smoke + fidelity), hard stop 2.0M; declared worst case
  checked before launching. Modes: declare | smoke | run | diag / fresh (children) | compute | recompute.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))

M124_SHA = '0950addf3eeaf24f1057d0f7ba729cb600280b1038ad3b3c0692379792b1e33d'


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


if _sha(HERE / 'm124_comb_anatomy.py') != M124_SHA:
    raise SystemExit('M128 pin mismatch: m124_comb_anatomy.py')

import m124_comb_anatomy as m124  # noqa: E402  (pinned, unchanged; binds m122 for M124 at import)
import m118_fork_fidelity as m118  # noqa: E402  (pinned module; two functions wrapped in-process, see docstring)

m122 = m124.m122

TASK_ID = 'M128'
BRIEF = 'claude/taisei-rsi-worker-brief-20261214-b.md (lane B section 1; dispatch Cycle 91)'
OUT = HERE / 'evidence' / 'm128_s5_anatomy_20261214'
CP1_JOB = 'm121-cp1-20261213'
SAMPLES = {'primary': (CP1_JOB, 's5e', 'm121_comb_of', list(range(146000, 146008)), 'comb'),
           'report': (CP1_JOB, 's5e', 'm121_comb_of', [], 'comb')}
SMOKE = [(CP1_JOB, 's6e', 'm121_comb_of', 48500, 146100), (CP1_JOB, 's6e', 'm121_comb_of', 48700, 146100)]
PINS = {**m124.PINS, 'm124_comb_anatomy.py': M124_SHA[:8]}
MOVE_PX = 2.0
WIN, TELE_OFF = 10, 5
LASER_SUBS = ('laser_telegraph', 'laser_other', 'laser_moving', 'laser_static', 'laser_unresolved')
READINGS = (('R1', 'moving lasers', 0.25), ('R2', 'linear grazes', 0.30), ('R3', 'trapped', 0.20))
ACTIONS = {'R1': 'M129 (laser-motion hazards in the comb fork)', 'R2': 'no new lane-B task (lane A M127 covers it)',
           'R3': 'stop (Bomb-stock levers retired; report only)', 'R4': 'stop'}

# ------------------------------------------------------------------ in-process wrap of m118 (side record only)
_EXTRACT = m118.extract
_FIND_KILLER = m118.find_killer
LASER_REC = {}


def laser_record(arr):
    """{'active': {spawn_id: [(x, y), ...]}, 'inactive': [spawn_id, ...]} from the exported laser arrays."""
    pts = arr['laser_points']
    act, inact = {}, []
    for las in arr['lasers']:
        sid = int(las.spawn_id)
        if las.collision_active:
            seg = pts[las.first_point:las.first_point + las.point_count]
            act[sid] = [(float(q.position.x), float(q.position.y)) for q in seg]
        else:
            inact.append(sid)
    return {'active': act, 'inactive': sorted(inact)}


def extract_rec(prev):
    snap = _EXTRACT(prev)
    LASER_REC[int(snap['frame'])] = laser_record(prev[1])
    return snap


def laser_sub(sid, fk, rec):
    """Pure: the declared laser killer sub-class from the side record (frame -> laser_record)."""
    need = [fk - WIN + i for i in range(WIN + 1)]
    if any(f not in rec for f in need):
        return {'sub': 'laser_unresolved', 'reason': 'missing_frame'}
    r5 = rec[fk - TELE_OFF]
    existed5 = sid in r5['active'] or sid in r5['inactive']
    out = {'match': 'spawn_id', 'existed_k5': existed5}
    if sid in r5['inactive']:
        return dict(out, sub='laser_telegraph')
    if sid not in rec[fk]['active']:
        return dict(out, sub='laser_other')
    frames = [f for f in need if sid in rec[f]['active']]
    p0 = rec[frames[0]]['active'][sid]
    disp, changed = 0.0, False
    for f in frames:
        pf = rec[f]['active'][sid]
        changed = changed or len(pf) != len(p0)
        for a, b in zip(p0, pf):
            disp = max(disp, math.hypot(b[0] - a[0], b[1] - a[1]))
    return dict(out, sub='laser_moving' if disp >= MOVE_PX else 'laser_static', max_disp_px=round(disp, 3),
                active_frames=len(frames), count_changed=changed)


def find_killer_rec(sk, sk1, a_k):
    kl = _FIND_KILLER(sk, sk1, a_k)
    if kl['kind'] == 'laser':
        kl = dict(kl)
        kl['laser_sub'] = laser_sub(int(kl['id']), int(sk['frame']), LASER_REC)
    return kl


# ------------------------------------------------------------------ readings (pure)
def sub_of(d):
    k = d['killer']
    return (k.get('laser_sub') or {}).get('sub') if k['kind'] == 'laser' else None


def m128_reading(deaths):
    cls = [d for d in deaths if d['class'] is not None]
    n = len(cls)
    cnt = {'R1': sum(1 for d in cls if d['class'] in ('U', 'E-sel') and sub_of(d) == 'laser_moving'),
           'R2': sum(1 for d in cls if d['class'] == 'U' and d['entity_type'] == 'projectile/linear'),
           'R3': sum(1 for d in cls if d['class'] == 'T')}
    sh = {r: (cnt[r] / n if n else 0.0) for r in cnt}
    trig = [r for r, _name, thr in READINGS if n and sh[r] >= thr]
    first = trig[0] if trig else 'R4'
    names = {r: nm for r, nm, _ in READINGS}
    names['R4'] = 'mixed'
    return {'reading': first, 'name': names[first], 'action': ACTIONS[first], 'triggered': trig, 'n': n,
            'counts': cnt, 'shares': {r: round(v, 4) for r, v in sh.items()},
            'wilson95': {r: m122.wilson(cnt[r], n) for r in cnt}}


def laser_table(deaths):
    out = {'by_sub': {}, 'by_class': {}}
    for d in deaths:
        s = sub_of(d)
        if s is None:
            continue
        out['by_sub'][s] = out['by_sub'].get(s, 0) + 1
        c = str(d['class'])
        out['by_class'].setdefault(c, {})
        out['by_class'][c][s] = out['by_class'][c].get(s, 0) + 1
    disp = sorted(d['killer']['laser_sub'].get('max_disp_px') for d in deaths
                  if sub_of(d) in ('laser_moving', 'laser_static'))
    out['max_disp_px_sorted'] = disp
    return out


def _deaths(d):
    pl = json.loads((d / 'declaration.json').read_text())['plan']
    out = []
    for e in pl['primary']:
        if not e['life_losses']:
            continue
        r = m122.read_gz(d / 'primary' / f"{m122._name(e['episode'])}.json.gz")[0]
        if r['pass']:
            out += r['deaths']
    return out


def compute(out_dir=None, write=True):
    d = pathlib.Path(out_dir) if out_dir else OUT
    res = m124._BASE_COMPUTE(d, write=write)
    deaths = _deaths(d)
    res['class_reading_report'] = res.pop('reading')
    res['m124_extra'] = m124.summarize_extra(deaths)
    res['active_fork'] = m124.ACTIVE_FORK
    res['laser_sub'] = laser_table(deaths)
    res['reading'] = m128_reading(deaths)
    if write:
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
        raise SystemExit('M128 has no report sample')
    if set(m122.smoke_episodes()) & set(m122.sample_episodes('primary')):
        raise SystemExit('smoke overlaps the sample')
    w = m122.worst_case(pl)
    if w['total'] > m122.BUDGET:
        raise SystemExit(f'declared worst case {w["total"]} > budget {m122.BUDGET}')
    if (OUT / 'primary').exists():
        raise SystemExit('primary outputs already exist (declaration must precede classification)')
    OUT.mkdir(parents=True, exist_ok=True)
    dec = {'task': TASK_ID, 'brief': BRIEF, 'script': 'research/rsi/m128_s5_anatomy.py',
           'script_sha256': _sha(__file__), 'base_script': 'research/rsi/m124_comb_anatomy.py',
           'base_script_sha256': M124_SHA, 'base_base_script_sha256': m124.M122_SHA,
           'base_declarations': 'M122 @ 4957a0d3; M124 @ 0d4c481c', 'pins': m122.pins(),
           'active_fork': m124.ACTIVE_FORK,
           'functions_cited': {'m57_death_anatomy.best_of_safe': 'research/rsi/m57_death_anatomy.py',
                               'm25_best_of_continuation.continuation_policy':
                                   'research/rsi/m25_best_of_continuation.py',
                               'm25_best_of_continuation.fork_jobs': 'research/rsi/m25_best_of_continuation.py',
                               'tti_fork_comb.first_hit': 'research/rsi/tti_fork_comb.py',
                               'm118_fork_fidelity.extract / find_killer (wrapped, side record only)':
                                   'research/rsi/m118_fork_fidelity.py'},
           'constants': {'VERDICT_K': m122.VERDICT_K, 'K_HOLD': m122.K_HOLD, 'H': m122.H, 'H_PREFIX': m122.H_PREFIX,
                         'hit_rule': 'alive_drop', 'J0_OFFSET': m122.J0_OFFSET, 'TOL': m122.TOL,
                         'NOCLEAR': m122.NOCLEAR, 'N_FIDELITY': m122.N_FIDELITY, 'HALF_SEED': m122.HALF_SEED,
                         'MOVE_PX': MOVE_PX, 'WIN': WIN, 'TELE_OFF': TELE_OFF},
           'classes': list(m122.CLASSES), 'laser_subs': list(LASER_SUBS), 'laser_match': 'spawn_id',
           'readings': [list(r) for r in READINGS] + [['R4', 'mixed', None]], 'reading_actions': ACTIONS,
           'class_reading_report': [list(r) for r in m122.READING],
           'sample': {k: SAMPLES[k][:4] for k in SAMPLES}, 'smoke': [list(s) for s in SMOKE], 'plan': pl,
           'worst_case': w, 'budget': m122.BUDGET, 'hard_stop': m122.HARD_STOP,
           'life_losses': {n: sum(len(e['life_losses']) for e in pl[n]) for n in ('primary', 'report')},
           'rules': __doc__, 'base_rules': m124.__doc__, 'base_base_rules': m122.__doc__}
    (OUT / 'declaration.json').write_text(json.dumps(dec, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'worst_case': w['total'], 'life_losses': dec['life_losses']}))


def bind():
    """Rebind the pinned M122 module (already bound by M124) and wrap m118 for M128; sources unchanged."""
    for k, v in dict(TASK_ID=TASK_ID, OUT=OUT, SAMPLES=SAMPLES, SMOKE=SMOKE, PINS=PINS, compute=compute,
                     cmd_declare=cmd_declare, __file__=str(pathlib.Path(__file__).resolve())).items():
        setattr(m122, k, v)
    m118.extract = extract_rec
    m118.find_killer = find_killer_rec
    return m122


bind()


def main(argv=None):
    m122.main(argv)


if __name__ == '__main__':
    main()
