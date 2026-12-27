#!/usr/bin/env python3
"""M182 CP1 (final test of H182): the refit MOVE v its base, policy alone, fresh seeds -- EVALUATION driver (data, gates and fits: m182_late_refit.py).

Brief claude/taisei-rsi-worker-brief-20261221-b.md, lane B 3 (supervisor Cycle 142). Opens only after unambiguous 'M182 G0' and 'M182 G1' PASS events.
THIN WRAPPER over the pinned M174 evaluation driver (m174_cp2_eval.py effcfe76..., never edited), in the pattern of M175's CP2 driver: child = M169's evaluation child
(policy argmax, native wall mask, skill head unforced under the native skill mask, no shield, no rule, swept inputs, read-only killer record, the skip loader). MOVE episodes
add M175's two training-time patches (the 18 appended moving-laser hit times, add_in), base episodes none.
ROWS (value = cap if cleared else alive frames; D = MOVE - base genuine clears; R = mean over the rows of the mean-value ratio; 16 seeds x 3 lineages, both arms here)
  S4L 182680-695 (20,000), S5N 182696-711, S5H 182712-727 (30,000), S6E 182728-743 (40,000): 192 pairs.
CRITERIA: SUPPORTED iff D >= +15 of 192 AND R >= 1.05 AND no lineage < base - 3 clears AND every clear genuine AND the lowest-seed MOVE clear of each row with a clear
  replays digest-equal. FALSIFIED iff D <= 0 or R <= 1.00. Else INDETERMINATE.
CAPABILITY (separate line): first Stage 6 clears by a policy alone SHOWN iff MOVE has >= 5 of 48 genuine S6E clears (and its lowest-seed clear replays equal).
STEP 0 (<= 150,000; Intel): model gates; M174's identity episode (S3H 175374 of SAFE-215) on every field and row; one S5H pipeline game of MOVE (187701) with the
  independent recomputation of the swept inputs + digest-equal replay; seed scan of 182680-182743 (M179's CP2 block, never played, released by the supervisor: M179's own
  events are left out by ID, `RELEASED`; every other event and every file still blocks).
BUDGET: M182 hard 11M in all; 12 shards (folders cp2-s*), each stop = min(own worst case, equal share of what the hard stop leaves after the replays); cut games: `m182-rest`.
Modes: episode / replay (children), step0, m182-cp1 / m182-rest (runner entries), shard-stops, seed-scan, collect, recompute."""
from __future__ import annotations

import json
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
import m182_late_refit as d  # noqa: E402  (imports m175 first, then the pinned modules)

c74, m181, m175 = d.c74, d.m181, d.m175
e69, ev63, ev, fec, _wj = c74.e69, c74.ev63, c74.ev, c74.fec, c74._wj
TASK_ID, PREREG_MARK, CP1_MARK = 'M182', d.PREREG_MARK, 'M182 CP1'
OUT_DIR, RESULTS, PARENTS = d.OUT_DIR / 'cp1', c74.RESULTS, list(d.PARENTS)
REF, ARM = 'base', 'move'
WHO = (REF, ARM)
ROWS = ('s4l', 's5n', 's5h', 's6e')
SD = {'s4l': (4, 4), 's5n': (5, 2), 's5h': (5, 3), 's6e': (6, 1), 's3h': (3, 3)}                                     # s3h: identity only
CAPS = {g: {5: 30_000, 6: 40_000}.get(SD[g][0], 20_000) for g in SD}
SEEDS = {g: list(range(182680 + 16 * i, 182696 + 16 * i)) for i, g in enumerate(ROWS)}
PLAYED = {g: WHO for g in ROWS}
SHARDS = {'cp2': 12}
JOBS = {'cp2': 'm182-cp1-20261221', 'rest': 'm182-rest-20261221'}
IDENT = {'ident_safe': ('m169_safe215_of_48600', 's3h', 175374, RESULTS / 'm169-cp2-20261218' / 'cp2-s1' / 'cp2')}
PIPE = ('s5h', 187701)
SCAN_BLOCKS = ((182680, 182743), (187700, 187709))
RELEASED = 'M179 '                                                              # events of the closed task M179 name its never-played CP2 block (listed in the scan)
USED = [(182000, 182679), (182776, 182855), (187500, 187699), (188456, 189955)]
CHECKS_LIMIT, TOTAL_HARD_STOP = 150_000, d.TOTAL_HARD_STOP
REPLAYS = sum(CAPS[g] + 15 for g in ROWS)
MIN_D, MIN_R, FALS_D, FALS_R, GUARD, MIN_S6 = 15, Fraction(105, 100), 0, Fraction(1), 3, 5
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def cand(p, who):
    return f'm182_{who}_of_{p}'


def parse(c):
    if c == IDENT['ident_safe'][0]:
        return 'ident_safe', 48600
    for w in WHO:
        if c in [cand(p, w) for p in PARENTS]:
            return w, int(c.split('_')[-1])
    raise ValueError(f'not an M182 candidate: {c}')


def model_path(c):
    w, p = parse(c)
    if w == 'ident_safe':
        return e69.safe_dir(p) / 'cp1_model_phase215.pt'
    return d.model_path(d.cand(p)) if w == REF else d.fit_dir(p) / f'm182_move_of_{p}.pt'


def committed_model_sha(c):
    """Base: M181's gate. MOVE: file == the fit's own record == the runner manifest == the sha G1 was read with, and G1 = PASS."""
    w, p = parse(c)
    f = model_path(c)
    if w == 'ident_safe':
        h = e69.m149._gated_sha(f, 215)
        return h if h == c74.SAFE215_SHA[p] == fec.sha256(f) else None
    if w == REF:
        return d.committed_model_sha(d.cand(p))
    g = d.OUT_DIR / 'g1.json'
    if not f.exists() or not g.exists():
        return None
    r, h = json.loads(g.read_text()), fec.sha256(f)
    ok = r['verdict'] == 'PASS' and r['fits'][f'{p}_move']['model_sha256'] == h and f'{h}  {f.relative_to(d.fit_dir(p).parent)}' in (d.fit_dir(p).parent / 'SHA256SUMS').read_text().splitlines()
    return h if ok else None


def gates_open(events):
    return d.gate_open(events, d.G0_MARK) and d.gate_open(events, d.G1_MARK)


def seed_allowed(c, g, seed, mode, events=None):
    w, p = parse(c)
    s = int(seed)
    if s in ev.SEALED or g not in SD:
        return False
    if mode == 'identity':
        return w in IDENT and (g, s) == IDENT[w][1:3]
    if mode == 'pipeline':
        return w == ARM and p == ev.P0 and (g, s) == PIPE
    if mode != 'run' or w not in WHO or g not in ROWS:
        return False
    evs = ev._events() if events is None else events
    return s in SEEDS[g] and d.prereg_base(evs) is not None and gates_open(evs)


def released(e):
    """Pure. An event of the closed task M179 (its CP2 was never played)."""
    return str(e.get('intervention', '')).startswith(RELEASED)


def seed_scan():
    evs = ev._events()
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), d.LANE, USED, TASK_ID, [e for e in evs if not released(e)]) for lo, hi in SCAN_BLOCKS}
    full = fec.NUM.findall(json.dumps([e for e in evs if released(e)]))
    return {'blocks': r, 'free': all(x['free'] for x in r.values()), 'events_left_out': [e['event_id'] for e in evs if released(e)],
            'cp1_seeds_named_there': sorted({int(x) for x in full if 182680 <= int(x) <= 182743})}


# ------------------------------------------------------------------ pure rules (tested)
def rule(m, s6_clears, s6_replay_ok, all_genuine, replays_ok):
    """Pure. m = m181.contrast(MOVE, base) on ROWS."""
    cond = {'D': m['D'] >= MIN_D, 'R': m['R'] >= MIN_R, 'lineage_guard': all(x >= -GUARD for x in m['D_by_lineage'].values()), 'all_clears_genuine': bool(all_genuine),
            'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= FALS_D or m['R'] <= FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {'verdict': o, 'conditions': cond, 'thresholds': {'D': MIN_D, 'R': MIN_R, 'falsified': 'D <= 0 or R <= 1.00', 'lineage_guard': 'MOVE >= base - 3 clears'},
            'capability_s6e_alone': {'clears': s6_clears, 'bar': MIN_S6, 'shown': bool(s6_clears >= MIN_S6 and s6_replay_ok)}}


def contrast(eps, parents=None):
    keep = m181.SEEDS
    m181.SEEDS = SEEDS
    try:
        return m181.contrast(eps, ARM, REF, parents, ROWS)
    finally:
        m181.SEEDS = keep


def lowest_clears(eps):
    out = {}
    for g in ROWS:
        k = sorted((s, p) for (gg, w, p, s), e in eps.items() if gg == g and w == ARM and e['cleared'] and e['genuine'])
        if k:
            out[g] = (g, ARM, k[0][1], k[0][0])
    return out


def compute(replays=None, out_dir=None):
    eps = c74.load(out_dir or OUT_DIR, ROWS)

    def sub(w, rows=ROWS, ps=PARENTS):
        return [e for k, e in eps.items() if k[1] == w and k[0] in rows and k[2] in ps]
    m, need = contrast(eps), set(lowest_clears(eps))
    ok = replays is not None and set(replays) == need and all(x['pass'] for x in replays.values())
    s6 = m['by_row']['s6e']['clears'][ARM]
    r = {'task': TASK_ID, 'base': d.base_who(), 'episodes': len(eps), 'decisions_played_here': sum(e['decisions'] for e in eps.values()), 'replays': replays, **m,
         **rule(m, s6, bool((replays or {}).get('s6e', {}).get('pass')), all(e['genuine'] for e in eps.values() if e['cleared']), ok),
         'not_genuine': [list(k) for k, e in eps.items() if e['cleared'] and not e['genuine']]}
    cells = {(g, i): tuple(e69.rate([eps[(g, w, p, SEEDS[g][i])] for p in PARENTS]) for w in (ARM, REF)) for g in ROWS for i in range(16)}
    r['hit_ratio'], r['hit_ratio_seeds_resampled'] = e69.hit_ratio(e69.rate(sub(ARM)), e69.rate(sub(REF))), e69.resampled_ratio(cells)
    r['table'] = {w: {**c74.side_table(sub(w)), 'stock_at_hits': m181.stock_at_hits(sub(w))} for w in WHO}
    r['table_by_row'] = {g: {w: c74.side_table(sub(w, (g,))) for w in WHO} for g in ROWS}
    r['before_after_10k'] = {**{g: {w: m181.before_after(sub(w, (g,))) for w in WHO} for g in ROWS}, 'all': {w: m181.before_after(sub(w)) for w in WHO}}
    return r, eps


def cmd_collect(a):
    root, names = RESULTS / JOBS['cp2'], [f'cp2-s{i}' for i in range(SHARDS['cp2'])]
    if sorted(x.name for x in root.iterdir() if x.is_dir()) != sorted(names):
        raise SystemExit(f'M182 CP1: shard folders missing or unexpected in {root}')
    for ph in ('cp2', 'rest'):
        if (RESULTS / JOBS[ph]).exists():
            fec.collect_outputs(RESULTS / JOBS[ph], ph, OUT_DIR / ph)
    eps, reps = c74.load(OUT_DIR, ROWS), {}
    for g, k in lowest_clears(eps).items():
        ev.EPW = CAPS[g] + 15
        reps[g] = ev.replay(a.library, a.resource_path, eps[k]['prefix'], OUT_DIR / 'replays' / g)
    _wj(OUT_DIR / 'replays.json', reps)
    r = ev.jsonable(compute(reps)[0])
    _wj(OUT_DIR / 'result.json', r)
    print(json.dumps(r, indent=1))
    return 0


def cmd_recompute(a):
    same = ev.jsonable(compute(json.loads((OUT_DIR / 'replays.json').read_text()))[0]) == json.loads((OUT_DIR / 'result.json').read_text())
    print(json.dumps({'recompute_equal': same}))
    return 0 if same else 1


def rebind():
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, TRAIN_OUT=d.OUT_DIR, OUT_DIR=OUT_DIR, ARM=ARM, REF=REF, WHO=WHO, PRIMARY=ROWS, ROWS=ROWS, SD=SD,
                     CAPS=CAPS, SEEDS=SEEDS, PLAYED=PLAYED, SHARDS=SHARDS, JOBS=JOBS, IDENT=IDENT, PIPE=PIPE, CHECKS_LIMIT=CHECKS_LIMIT, TOTAL_HARD_STOP=TOTAL_HARD_STOP,
                     REPLAYS=REPLAYS, ME=ME, cand=cand, parse=parse, model_path=model_path, committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan,
                     cp1_passed=gates_open, training_passed=lambda: True, run_specs=_SPECS, shard_specs=_SHARD, compute=compute, cmd_collect=cmd_collect,
                     cmd_recompute=cmd_recompute).items():
        if not hasattr(c74, k):
            raise SystemExit(f'm174_cp2_eval has no {k}')
        setattr(c74, k, v)
    ev63.AMEND_A_MARK = 'M182 CP1 has no amendment of the pinned kind'
    c74.bind()
    if (ev63.TASK_ID, ev63.ARM, ev63.REF, ev63.ME) != (TASK_ID, ARM, REF, ME) or ev.install_window_recorder is not e69.install_recorders:
        raise SystemExit('M182 CP1: unexpected wiring')


def _SPECS(phase='cp2'):
    """Seed-major; both arms of a pair next to each other, the first arm alternating; rows and lineages rotate with the seed index."""
    per, out = [(g, p) for p in PARENTS for g in ROWS], []
    for i in range(16):
        for k in range(len(per)):
            g, p = per[(7 * i + k) % len(per)]
            out += [(g, cand(p, WHO[(i + k + j) % 2]), *SD[g], SEEDS[g][i], False, CAPS[g] + 15) for j in range(2)]
    return out


def _SHARD(phase, i):
    s = _SPECS()
    return [x for u in fec.shard_of([s[n:n + 2] for n in range(0, len(s), 2)], i, SHARDS[phase]) for x in u]


def cmd_episode(argv):
    """MOVE: M175's training-time input + model patches in the evaluation child, in the order of M175's step-0 identity child. Base: no patch."""
    if parse(argv[argv.index('--cand') + 1])[0] == ARM:
        import m157_swept_inputs as m157
        m175.hook_swept(m157)
        real = ev.install_window_recorder

        def install_recorders(pre):
            real(pre)
            m175.install_model()
        ev.install_window_recorder = install_recorders
    return e69.cmd_episode(argv)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rebind()
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    if argv and argv[0] in ('m182-cp1', 'm182-rest'):
        argv = [{'m182-cp1': 'm174-cp2', 'm182-rest': 'm174-rest'}[argv[0]]] + argv[1:]                              # the pinned parser's names
    return c74.main(argv)


if __name__ == '__main__':
    sys.exit(main())
