#!/usr/bin/env python3
"""M187 (lane A): HYB-M on fresh seeds -- is the two-network policy (MOVE's moves, LATE-251's Bombs) the new best policy alone?

Brief claude/taisei-rsi-worker-brief-20261222-c.md, lane A 1 (supervisor Cycle 149).
H187: HYB-M (movement decision from MOVE, Bomb / skill decision from LATE-251, both networks on every decision on their own inputs, exactly M185's child) clears more
  than MOVE alone on fresh seeds.
THIN WRAPPER over M185's driver (m185_move_bomb_swap.py dd385c2b..., never edited), which is itself a thin wrapper over M182's pinned CP1 driver and, through it, the
  pinned M174 / M169 evaluation child (policy argmax, native wall mask, skill head unforced under the native skill mask, no shield, no rule, swept contact test in the
  18 time-to-impact inputs, read-only killer record, the skip loader, M175's 18 appended moving-laser inputs + add_in). Every arm is played by M185's hybrid child,
  unchanged; an arm is a pair (movement network, Bomb / skill network) of M182's two networks per lineage:
    HYB-M = (MOVE, LATE-251)   [primary arm]      MOVE = (MOVE, MOVE)   [comparison arm]      LATE = (LATE-251, LATE-251)   [report arm, replicates M182 on fresh seeds]
  (M185's step 0 showed that the child with both roles given to one network reproduces M182's committed game of that network on every committed record.)
ROWS / CAPS (= M182 CP1; value = cap if cleared else alive frames): S4L 190620-190635 (20,000), S5N 190636-190651 (30,000), S5H 190652-190667 (30,000),
  S6E 190668-190683 (40,000); 16 seeds x 3 lineages -> 192 games per arm, 576 in all, interleaved (the three arms of one (row, lineage, seed) form one unit, never split).
  Pipelines 190684-190693.
PRIMARY (HYB-M v MOVE; D = genuine clears HYB-M - MOVE of 192; R = mean over the four rows of the ratio of the mean values):
  SUPPORTED iff D >= +18 AND R >= 1.04 AND no lineage with HYB-M < MOVE - 3 clears AND every clear genuine AND the lowest-seed HYB-M clear of each row with an
  HYB-M clear replays digest-equal.   FALSIFIED iff D <= +2 or R < 1.00.   Else INDETERMINATE.
REPORT: MOVE v LATE-251 (D, R, by row and lineage); HYB-M v LATE-251; S6E clears per arm (HYB-M report bar 10 of 48); hits, lives lost, Bombs before a hit, death-bombs,
  hits with no Bomb left, per 1,000 alive, by killer and arm (M185's tally).
STEP 0 (<= 100,000; Intel, because every reference game was made on an Intel runner): the model gates (M182's); one identity game per arm reproduces a committed game on
  every committed record (M185's `same_files`): HYB-M = M185's HYB-M S4L 48700 / 182685 (cleared, 1 death-bomb), MOVE = M182's MOVE S5H 48600 / 182712 (1 death-bomb),
  LATE = M182's LATE-251 S5H 48600 / 182712 (3 death-bombs); one HYB-M pipeline game (S4L 48600 / 190684) with the independent recomputation of the swept inputs on
  every call and a digest-equal open-loop replay; seed scan of 190620-190693.
BUDGET: soft 10.5M, hard 11.5M in all (step 0 + shards + replays); 24 shards (folders cp2-s*), each stop = min(own worst case, equal share of what the hard stop leaves
  after step 0 and the replay reserve); cut games -> `m187-rest` within the hard stop, else INCOMPLETE.
Modes: episode / replay (children), step0, m187-cp1 / m187-rest (runner entries), shard-stops, seed-scan, collect, recompute."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN = {'m185_move_bomb_swap.py': 'dd385c2b631433bb9c3eb456116faf745edeae72a0a88bcd58a8d75cd18d912e',
       'm182_cp1_eval.py': '79a4b7a08bc24409601e840eb2251cbfb7e523847b63167d89b77b876be6acd4',
       'm182_late_refit.py': '3420495a994b1da6a3c3b3203029eeae5d90280490d5ab340e3d14f0fa19cd87',
       'm174_cp2_eval.py': 'effcfe76f8d67369b03a3cebc217197ce5c84592018b36ec58b3dceb60988f58',
       'm175_shield_inputs_train.py': 'dcd3888fb72a2d202634cec1ba84b266dfd1d76564f68ee3e36877b7e090630f'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M187: the pinned {_f} differs')
import m185_move_bomb_swap as m85  # noqa: E402  (pinned; its functions read its module globals, which M187 rebinds below)

m82, d, c74, m181 = m85.m82, m85.d, m85.c74, m85.m181
e69, ev63, ev, fec, _wj = m85.e69, m85.ev63, m85.ev, m85.fec, m85._wj
TASK_ID, PREREG_MARK, RESULT_MARK = 'M187', 'M187 preregistration', 'M187 result'
OUT_DIR, RESULTS, PARENTS = HERE / 'evidence' / 'm187_fresh_hybrid_20261222', c74.RESULTS, list(m82.PARENTS)
NMOVE, NLATE = m85.MOVE, m85.LATE                                               # M182's names of the two networks: 'move', 'base' (= LATE-251)
HYBM, MOVE, LATE = 'hybm', 'move', 'late'                                       # M187's arm names
ROLES = {HYBM: (NMOVE, NLATE), MOVE: (NMOVE, NMOVE), LATE: (NLATE, NLATE)}      # (movement network, Bomb / skill network)
WHO = (HYBM, MOVE, LATE)
ROWS = ('s4l', 's5n', 's5h', 's6e')
SD = dict(m82.SD)
CAPS = dict(m82.CAPS)
SEEDS = {g: list(range(190620 + 16 * i, 190636 + 16 * i)) for i, g in enumerate(ROWS)}
PLAYED = {g: WHO for g in ROWS}
SHARDS = {'cp2': 24}
JOBS = {'cp2': 'm187-cp1-20261222', 'rest': 'm187-rest-20261222'}
M185_RES, M182_RES = RESULTS / 'm185-swap-20261222', RESULTS / 'm182-cp1-20261221'
IDENT = {HYBM: ('m187_hybm_of_48700', 's4l', 182685, M185_RES / 'cp2-s5' / 'cp2', 'm185_hybm_of_48700'),
         MOVE: ('m187_move_of_48600', 's5h', 182712, M182_RES / 'cp2-s6' / 'cp2', 'm182_move_of_48600'),
         LATE: ('m187_late_of_48600', 's5h', 182712, M182_RES / 'cp2-s6' / 'cp2', 'm182_base_of_48600')}
PIPE = (HYBM, 48600, 's4l', 190684)
SCAN_BLOCKS, LANE = ((190620, 190683), (190684, 190693)), (170000, 199999)
USED = [(170000, 173887), (173984, 179999), (190000, 190619), (190694, 199999)]
CHECKS_LIMIT, SOFT_STOP, TOTAL_HARD_STOP = 100_000, 10_500_000, 11_500_000
REPLAYS = sum(CAPS[g] + 15 for g in ROWS)                                       # one HYB-M clear per row
MIN_D, MIN_R, FALS_D, FALS_R, GUARD, S6_BAR = 18, Fraction(104, 100), 2, Fraction(1), 3, 10
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


# ------------------------------------------------------------------ candidates and gates (tested)
def cand(p, who):
    return f'm187_{who}_of_{p}'


def seed_scan():
    evs = ev._events()
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE, USED, TASK_ID, evs) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


# ------------------------------------------------------------------ queue and budget (tested)
def units():
    """[[spec, spec, spec]]: the three arms of one (row, lineage, seed); rows and lineages rotate with the seed index (M182's order), the arm order with the position."""
    per, out = [(g, p) for p in PARENTS for g in ROWS], []
    for i in range(16):
        for k in range(len(per)):
            g, p = per[(7 * i + k) % len(per)]
            n = len(out)
            out.append([(g, cand(p, WHO[(n + j) % 3]), *SD[g], SEEDS[g][i], False, CAPS[g] + 15) for j in range(3)])
    return out


def run_specs(phase='cp2'):
    return [s for u in units() for s in u]


def shard_specs(phase, i):
    """Units stably sorted by row before the every-n-th split, so each of the 24 shards holds 2 units (6 games) of each row: equal worst cases."""
    by_row = sorted(units(), key=lambda u: ROWS.index(u[0][0]))
    return [s for u in fec.shard_of(by_row, i, SHARDS[phase]) for s in u]


def shard_stops(used):
    """Per shard min(its own worst case, an equal share of what the hard stop leaves after `used` and the replay reserve)."""
    share = (TOTAL_HARD_STOP - int(used) - REPLAYS) // SHARDS['cp2']
    st = {i: min(share, sum(s[-1] for s in shard_specs('cp2', i))) for i in range(SHARDS['cp2'])}
    total = int(used) + REPLAYS + sum(st.values())
    return {'ok': share > 0 and total <= TOTAL_HARD_STOP, 'stops': st, 'used': int(used), 'replay_reserve': REPLAYS, 'total_if_all_stop': total}


# ------------------------------------------------------------------ pure rules (tested)
def contrast(eps, a, b, parents=None, rows=ROWS):
    keep = m181.SEEDS
    m181.SEEDS = SEEDS
    try:
        return m181.contrast(eps, a, b, parents, rows)
    finally:
        m181.SEEDS = keep


def rule(m, all_genuine, replays_ok):
    """Pure. m = contrast(HYB-M, MOVE)."""
    cond = {'D': m['D'] >= MIN_D, 'R': m['R'] >= MIN_R, 'lineage_guard': all(x >= -GUARD for x in m['D_by_lineage'].values()),
            'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= FALS_D or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {'verdict': o, 'conditions': cond,
            'thresholds': {'D': MIN_D, 'R': MIN_R, 'falsified': 'D <= +2 or R < 1.00', 'lineage_guard': 'HYB-M >= MOVE - 3 clears in every lineage'}}


def lowest_clears(eps):
    out = {}
    for g in ROWS:
        k = sorted((s, p) for (gg, w, p, s), e in eps.items() if gg == g and w == HYBM and e['cleared'] and e['genuine'])
        if k:
            out[g] = (g, HYBM, k[0][1], k[0][0])
    return out


# ------------------------------------------------------------------ worker side
def load(out_dir=None):
    """M185's loader (names, seed, cap, movement sha in the record; both roles and shas in the child's m185.json) over M187's arms."""
    return m85.load_hybrids(out_dir or OUT_DIR)


def compute(replays=None, out_dir=None):
    eps = load(out_dir)

    def sub(w, g=None, p=None):
        return [e for k, e in eps.items() if k[1] == w and g in (None, k[0]) and p in (None, k[2])]
    m, need = contrast(eps, HYBM, MOVE), set(lowest_clears(eps))
    ok = replays is not None and set(replays) == need and all(x['pass'] for x in replays.values())
    gen = all(e['genuine'] for e in eps.values() if e['cleared'])
    t = {w: m85.tally(sub(w)) for w in WHO}
    r = {'task': TASK_ID, 'episodes': {w: len(sub(w)) for w in WHO}, 'decisions_played_here': sum(e['decisions'] for e in eps.values()), 'replays': replays,
         'primary': {**m, **rule(m, gen, ok)}, 'clears': {w: t[w]['clears'] for w in WHO}, 'rate': {w: t[w]['rate'] for w in WHO},
         'not_genuine': [list(k) for k, e in eps.items() if e['cleared'] and not e['genuine']]}
    r['verdict'] = r['primary']['verdict']
    r['report_move_v_late'] = contrast(eps, MOVE, LATE)
    r['report_hybm_v_late'] = contrast(eps, HYBM, LATE)
    s6 = {w: t6['clears'] for w, t6 in ((w, m85.tally(sub(w, 's6e'))) for w in WHO)}
    r['s6e_clears'] = {**s6, 'hybm_report_bar': S6_BAR, 'hybm_at_or_above_bar': s6[HYBM] >= S6_BAR}
    r['paired'] = {'hybm_v_move': m85.paired(eps, HYBM, MOVE), 'hybm_v_late': m85.paired(eps, HYBM, LATE), 'move_v_late': m85.paired(eps, MOVE, LATE)}
    drop = ('rate',)
    r['table'] = {w: {k: v for k, v in t[w].items() if k not in drop} for w in WHO}
    r['table_by_row'] = {g: {w: {k: v for k, v in m85.tally(sub(w, g)).items() if k not in drop} for w in WHO} for g in ROWS}
    r['table_by_lineage'] = {str(p): {w: {k: v for k, v in m85.tally(sub(w, p=p)).items() if k not in drop} for w in WHO} for p in PARENTS}
    return r, eps


def cmd_collect(a):
    root, names = RESULTS / JOBS['cp2'], [f'cp2-s{i}' for i in range(SHARDS['cp2'])]
    if sorted(x.name for x in root.iterdir() if x.is_dir()) != sorted(names):
        raise SystemExit(f'M187: shard folders missing or unexpected in {root}')
    for ph in ('cp2', 'rest'):
        if (RESULTS / JOBS[ph]).exists():
            fec.collect_outputs(RESULTS / JOBS[ph], ph, OUT_DIR / ph)
    _, eps = compute()
    reps = {}
    for g, k in lowest_clears(eps).items():
        ev.EPW = CAPS[g] + 15
        reps[g] = ev.replay(a.library, a.resource_path, eps[k]['prefix'], OUT_DIR / 'replays' / g)
    _wj(OUT_DIR / 'replays.json', reps)
    r = ev.jsonable(compute(reps)[0])
    _wj(OUT_DIR / 'result.json', r)
    p = r['primary']
    print(json.dumps({'verdict': r['verdict'], 'D': p['D'], 'R': p['R'], 'D_by_lineage': p['D_by_lineage'], 'conditions': p['conditions'], 'clears': r['clears'],
                      's6e_clears': r['s6e_clears']}, indent=1, default=str))
    return 0


def cmd_recompute(a):
    same = ev.jsonable(compute(json.loads((OUT_DIR / 'replays.json').read_text()))[0]) == json.loads((OUT_DIR / 'result.json').read_text())
    print(json.dumps({'recompute_equal': same}))
    return 0 if same else 1


# ------------------------------------------------------------------ wiring
M85_NAMES = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, RESULT_MARK=RESULT_MARK, OUT_DIR=OUT_DIR, HYBM=HYBM, HYBL=LATE, ROLES=ROLES, WHO=WHO, CELLS=WHO, ROWS=ROWS,
                 SD=SD, CAPS=CAPS, SEEDS=SEEDS, PLAYED=PLAYED, SHARDS=SHARDS, JOBS=JOBS, IDENT=IDENT, PIPE=PIPE, SCAN_BLOCKS=SCAN_BLOCKS, LANE=LANE, USED=USED,
                 CHECKS_LIMIT=CHECKS_LIMIT, SOFT_STOP=SOFT_STOP, TOTAL_HARD_STOP=TOTAL_HARD_STOP, REPLAYS=REPLAYS, ME=ME, cand=cand, seed_scan=seed_scan,
                 _SPECS=run_specs, _SHARD=shard_specs, compute=compute, cmd_collect=cmd_collect, cmd_recompute=cmd_recompute, lowest_clears=lowest_clears)


def rebind():
    """M187's names on M185's module (whose child, gates, loader and step 0 read them), then on the pinned M174 module exactly as M185's rebind() does, then its bind()."""
    for k, v in M85_NAMES.items():
        if not hasattr(m85, k):
            raise SystemExit(f'm185_move_bomb_swap has no {k}')
        setattr(m85, k, v)
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK='M187 has no checkpoint gate', TRAIN_OUT=d.OUT_DIR, OUT_DIR=OUT_DIR, ARM=HYBM, REF=MOVE, WHO=WHO,
                     PRIMARY=ROWS, ROWS=ROWS, SD=SD, CAPS=CAPS, SEEDS=SEEDS, PLAYED=PLAYED, SHARDS=SHARDS, JOBS=JOBS, IDENT={w: x[:4] for w, x in IDENT.items()},
                     PIPE=PIPE[2:], CHECKS_LIMIT=CHECKS_LIMIT, TOTAL_HARD_STOP=TOTAL_HARD_STOP, REPLAYS=REPLAYS, ME=ME, cand=cand, parse=m85.parse,
                     model_path=m85.model_path, committed_model_sha=m85.committed_model_sha, seed_allowed=m85.seed_allowed, seed_scan=seed_scan,
                     cp1_passed=lambda events: m85.prereg_id(events) is not None, training_passed=lambda: True, checks_passed=m85.checks_passed,
                     run_specs=run_specs, shard_specs=shard_specs, shard_stops=shard_stops, compute=compute, cmd_collect=cmd_collect, cmd_recompute=cmd_recompute,
                     cmd_step0=m85.cmd_step0).items():
        if not hasattr(c74, k):
            raise SystemExit(f'm174_cp2_eval has no {k}')
        setattr(c74, k, v)
    ev63.AMEND_A_MARK = 'M187 has no amendment of the pinned kind'
    c74.bind()
    if (ev63.TASK_ID, ev63.ARM, ev63.REF, ev63.ME) != (TASK_ID, HYBM, MOVE, ME) or ev.install_window_recorder is not e69.install_recorders:
        raise SystemExit('M187: unexpected wiring')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rebind()
    if argv and argv[0] == 'episode':
        return m85.cmd_episode(argv)
    if argv and argv[0] in ('m187-cp1', 'm187-rest'):
        argv = [{'m187-cp1': 'm174-cp2', 'm187-rest': 'm174-rest'}[argv[0]]] + argv[1:]                              # the pinned parser's names
    return c74.main(argv)


if __name__ == '__main__':
    sys.exit(main())
