#!/usr/bin/env python3
"""M191 CP1 (final test of H191): MOVE-2 v MOVE, policy alone, both played, fresh seeds -- EVALUATION driver (data, gates and fit: m191_move2_refit.py).

Brief claude/taisei-rsi-worker-brief-20261223.md, lane B 4 (supervisor Cycle 153). Opens only after unambiguous 'M191 G0' and 'M191 G1' PASS events.
THIN WRAPPER over the pinned M174 evaluation driver (m174_cp2_eval.py effcfe76..., never edited), in the pattern of m182_cp1_eval.py (M182's CP1): child = M169's
evaluation child (policy argmax, native wall mask, skill head unforced under the native skill mask, no shield, no rule, swept inputs, read-only killer record, the skip
loader). M191: BOTH arms are 630-input policies, so every episode adds M175's two training-time patches (the 18 appended moving-laser hit times, add_in) exactly as
m182_cp1_eval.cmd_episode's MOVE path.
ARMS: REF = MOVE (M182's committed fit, sha = M182's G1 record = MOVE_SHA), ARM = MOVE-2 (M191's fit; sha = M191's G1 record = the runner manifest, G1 = PASS).
ROWS (value = cap if cleared else alive frames; D = MOVE-2 - MOVE genuine clears; R = mean over the rows of the mean-value ratio; 16 seeds x 3 lineages, both arms)
  S4L 200710-725 (20,000), S5N 200726-741, S5H 200742-757 (30,000), S6E 200758-773 (40,000): 192 pairs.
CRITERIA: SUPPORTED iff D >= +15 of 192 AND R >= 1.04 AND no lineage < MOVE - 3 clears AND every clear genuine AND the lowest-seed MOVE-2 clear of each row with a
  clear replays digest-equal. FALSIFIED iff D <= +2 or R < 1.00. Else INDETERMINATE.
MECHANISM (report, decides nothing): per arm, per 1,000 alive frames: hits (lasers separately), Bombs cast before any hit (= every confirmed Bomb not in a death-bomb window),
  death-bombs, lives lost, hits + pre-hit Bombs (M182's dodging test). Better dodging SHOWN only if MOVE-2's hits + pre-hit Bombs per 1,000 alive <= 0.90 x MOVE's (pooled).
STEP 0 (<= 150,000; Intel): model gates; identity = M182 CP1's committed MOVE game S5H 48600 / 182712 on every field and row; one S5H pipeline game of MOVE-2 (187741)
  with the independent recomputation of the swept inputs + digest-equal replay; seed scan of 200710-200773 + 187741.
BUDGET: M191 hard 12M in all; 12 shards (folders cp2-s*), each stop = min(own worst case, equal share of what the hard stop leaves after the replays); cut games: `m191-rest`.
Modes: episode / replay (children), step0, m191-cp1 / m191-rest (runner entries), shard-stops, seed-scan, collect, recompute."""
from __future__ import annotations

import json
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
import m191_move2_refit as r  # noqa: E402  (pins m182_late_refit.py; does not rebind it here)

d = r.m82
c74, m181, m175 = d.c74, d.m181, d.m175
e69, ev63, ev, fec, _wj = c74.e69, c74.ev63, c74.ev, c74.fec, c74._wj
TASK_ID, PREREG_MARK, CP1_MARK = 'M191', r.PREREG_MARK, 'M191 CP1'
OUT_DIR, RESULTS, PARENTS = r.OUT_DIR / 'cp1', c74.RESULTS, list(r.PARENTS)
REF, ARM = 'move', 'move2'
WHO = (REF, ARM)
ROWS = ('s4l', 's5n', 's5h', 's6e')
SD = {'s4l': (4, 4), 's5n': (5, 2), 's5h': (5, 3), 's6e': (6, 1)}
CAPS = {g: {5: 30_000, 6: 40_000}.get(SD[g][0], 20_000) for g in SD}
SEEDS = {g: list(range(200710 + 16 * i, 200726 + 16 * i)) for i, g in enumerate(ROWS)}
PLAYED = {g: WHO for g in ROWS}
SHARDS = {'cp2': 12}
JOBS = {'cp2': 'm191-cp1-20261223', 'rest': 'm191-rest-20261223'}
IDENT = {'ident_move': (r.IDENT[0], r.IDENT[1], r.IDENT[2], r.IDENT[3])}
PIPE = ('s5h', 187741)
SCAN = (((200710, 200773), (200000, 209999)), ((187741, 187741), (180000, 189999)))
USED = list(r.USED)
CHECKS_LIMIT, TOTAL_HARD_STOP = 150_000, r.TOTAL_HARD_STOP
REPLAYS = sum(CAPS[g] + 15 for g in ROWS)
MIN_D, MIN_R, FALS_D, FALS_R, GUARD = 15, Fraction(104, 100), 2, Fraction(1), 3
DODGE = Fraction(9, 10)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def cand(p, who):
    return f'm191_{who}_of_{p}'


def parse(c):
    if c == IDENT['ident_move'][0]:
        return 'ident_move', 48600
    for w in WHO:
        if c in [cand(p, w) for p in PARENTS]:
            return w, int(c.split('_')[-1])
    raise ValueError(f'not an M191 CP1 candidate: {c}')


def model_path(c):
    w, p = parse(c)
    return r.fit_dir(p) / f'm191_{ARM}_of_{p}.pt' if w == ARM else r.move_path(p)


def committed_model_sha(c):
    """MOVE (and the identity): M182's committed fit (r.move_sha). MOVE-2: file == M191's G1 record (verdict PASS) == the runner manifest (r.committed_model_sha)."""
    w, p = parse(c)
    return r.committed_model_sha(r.cand(p, r.ARM)) if w == ARM else r.move_sha(p)


def prereg_seen(events):
    return any(e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK) and (e.get('metrics') or {}).get('base') == r.BASE for e in events)


def gates_open(events):
    return prereg_seen(events) and d.gate_open(events, r.G0_MARK) and d.gate_open(events, r.G1_MARK)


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
    return s in SEEDS[g] and gates_open(evs)


def seed_scan():
    evs = ev._events()
    x = {f'{lo}-{hi}': r.excuse(fec.seed_scan((lo, hi), lane, USED, TASK_ID, evs), evs) for (lo, hi), lane in SCAN}
    return {'blocks': x, 'free': all(v['free'] for v in x.values()), 'free_strict': all(v['free_strict'] for v in x.values())}


# ------------------------------------------------------------------ pure rules (tested)
def rule(m, all_genuine, replays_ok):
    """Pure. m = m181.contrast(MOVE-2, MOVE) on ROWS."""
    cond = {'D': m['D'] >= MIN_D, 'R': m['R'] >= MIN_R, 'lineage_guard': all(x >= -GUARD for x in m['D_by_lineage'].values()), 'all_clears_genuine': bool(all_genuine),
            'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= FALS_D or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {'verdict': o, 'conditions': cond, 'thresholds': {'D': MIN_D, 'R': MIN_R, 'falsified': 'D <= 2 or R < 1.00', 'lineage_guard': 'MOVE-2 >= MOVE - 3 clears'}}


def mechanism_counts(e, win):
    """Pure. One game: e = episode record, win = its .win.json. Pre-hit Bombs = confirmed Bombs not in a death-bomb window (M182's bomb_split definitions)."""
    saved = sum(1 for a in e['window_anatomy'] if a['saved'])
    if len(win['bombs']) != e['report']['bombs_used'] or saved != e['bombs_accepted_window']:
        raise RuntimeError(f"Bomb records disagree: {e['cand']} {e['seed']} (fail closed)")
    lasers = sum(1 for k in e['killers'] if 'laser' in str(k[1]).lower())
    return {'games': 1, 'clears': int(bool(e['cleared'] and e['genuine'])), 'alive': int(e['report']['alive_frames']), 'hits': len(e['killers']), 'laser_hits': lasers,
            'lives_lost': int(e['report']['deaths']), 'bombs': len(win['bombs']), 'death_bombs': saved, 'pre_hit_bombs': len(win['bombs']) - saved}


def mechanism(per):
    """Pure. per = {(row, arm, p, seed): mechanism_counts}. Totals and per 1,000 alive by arm (all, row, lineage); the dodging test."""
    out = {}
    for (g, w, p, _), c in per.items():
        for k in ('all', g, str(p)):
            t = out.setdefault(k, {}).setdefault(w, {})
            for q, v in c.items():
                t[q] = t.get(q, 0) + v
    for k in out:
        for w, t in out[k].items():
            a = Fraction(t['alive'], 1000) if t['alive'] else None
            t['per_1000_alive'] = {q: float(Fraction(t[q]) / a) if a else None for q in ('hits', 'laser_hits', 'pre_hit_bombs', 'death_bombs', 'lives_lost', 'bombs')}
            t['per_1000_alive']['hits_plus_pre_hit_bombs'] = float(Fraction(t['hits'] + t['pre_hit_bombs']) / a) if a else None
    al = out.get('all', {})
    ratio = None
    if ARM in al and REF in al and al[REF]['alive'] and al[ARM]['alive'] and al[REF]['hits'] + al[REF]['pre_hit_bombs']:
        ratio = Fraction((al[ARM]['hits'] + al[ARM]['pre_hit_bombs']) * al[REF]['alive'], (al[REF]['hits'] + al[REF]['pre_hit_bombs']) * al[ARM]['alive'])
    return {'by': out, 'dodging': {'ratio_hits_plus_pre_hit_bombs': float(ratio) if ratio is not None else None, 'bar': float(DODGE),
                                   'better_dodging_shown': bool(ratio is not None and ratio <= DODGE)}}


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
    res = {'task': TASK_ID, 'base': r.BASE, 'arm': 'MOVE-2', 'episodes': len(eps), 'decisions_played_here': sum(e['decisions'] for e in eps.values()), 'replays': replays, **m,
           **rule(m, all(e['genuine'] for e in eps.values() if e['cleared']), ok), 'not_genuine': [list(k) for k, e in eps.items() if e['cleared'] and not e['genuine']]}
    cells = {(g, i): tuple(e69.rate([eps[(g, w, p, SEEDS[g][i])] for p in PARENTS]) for w in (ARM, REF)) for g in ROWS for i in range(16)}
    res['hit_ratio'], res['hit_ratio_seeds_resampled'] = e69.hit_ratio(e69.rate(sub(ARM)), e69.rate(sub(REF))), e69.resampled_ratio(cells)
    res['table'] = {w: {**c74.side_table(sub(w)), 'stock_at_hits': m181.stock_at_hits(sub(w))} for w in WHO}
    res['table_by_row'] = {g: {w: c74.side_table(sub(w, (g,))) for w in WHO} for g in ROWS}
    res['before_after_10k'] = {**{g: {w: m181.before_after(sub(w, (g,))) for w in WHO} for g in ROWS}, 'all': {w: m181.before_after(sub(w)) for w in WHO}}
    res['mechanism_report'] = mechanism({k: mechanism_counts(e, json.loads(pathlib.Path(f"{e['prefix']}.win.json").read_text())) for k, e in eps.items()})
    return res, eps


def cmd_collect(a):
    root, names = RESULTS / JOBS['cp2'], [f'cp2-s{i}' for i in range(SHARDS['cp2'])]
    if sorted(x.name for x in root.iterdir() if x.is_dir()) != sorted(names):
        raise SystemExit(f'M191 CP1: shard folders missing or unexpected in {root}')
    for ph in ('cp2', 'rest'):
        if (RESULTS / JOBS[ph]).exists():
            fec.collect_outputs(RESULTS / JOBS[ph], ph, OUT_DIR / ph)
    eps, reps = c74.load(OUT_DIR, ROWS), {}
    for g, k in lowest_clears(eps).items():
        ev.EPW = CAPS[g] + 15
        reps[g] = ev.replay(a.library, a.resource_path, eps[k]['prefix'], OUT_DIR / 'replays' / g)
    _wj(OUT_DIR / 'replays.json', reps)
    res = ev.jsonable(compute(reps)[0])
    _wj(OUT_DIR / 'result.json', res)
    print(json.dumps(res, indent=1))
    return 0


def cmd_recompute(a):
    same = ev.jsonable(compute(json.loads((OUT_DIR / 'replays.json').read_text()))[0]) == json.loads((OUT_DIR / 'result.json').read_text())
    print(json.dumps({'recompute_equal': same}))
    return 0 if same else 1


def rebind():
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, TRAIN_OUT=r.OUT_DIR, OUT_DIR=OUT_DIR, ARM=ARM, REF=REF, WHO=WHO, PRIMARY=ROWS, ROWS=ROWS, SD=SD,
                     CAPS=CAPS, SEEDS=SEEDS, PLAYED=PLAYED, SHARDS=SHARDS, JOBS=JOBS, IDENT=IDENT, PIPE=PIPE, CHECKS_LIMIT=CHECKS_LIMIT, TOTAL_HARD_STOP=TOTAL_HARD_STOP,
                     REPLAYS=REPLAYS, ME=ME, cand=cand, parse=parse, model_path=model_path, committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan,
                     cp1_passed=gates_open, training_passed=lambda: True, run_specs=_SPECS, shard_specs=_SHARD, compute=compute, cmd_collect=cmd_collect,
                     cmd_recompute=cmd_recompute).items():
        if not hasattr(c74, k):
            raise SystemExit(f'm174_cp2_eval has no {k}')
        setattr(c74, k, v)
    ev63.AMEND_A_MARK = 'M191 CP1 has no amendment of the pinned kind'
    c74.bind()
    if (ev63.TASK_ID, ev63.ARM, ev63.REF, ev63.ME) != (TASK_ID, ARM, REF, ME) or ev.install_window_recorder is not e69.install_recorders:
        raise SystemExit('M191 CP1: unexpected wiring')


def _SPECS(phase='cp2'):
    """Seed-major; both arms of a pair next to each other, the first arm alternating; rows and lineages rotate with the seed index (= m182_cp1_eval)."""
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
    """M191: every candidate (MOVE, MOVE-2, the identity) is a 630-input policy: M175's training-time input + model patches, as m182_cp1_eval.cmd_episode's MOVE path."""
    parse(argv[argv.index('--cand') + 1])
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
    if argv and argv[0] in ('m191-cp1', 'm191-rest'):
        argv = [{'m191-cp1': 'm174-cp2', 'm191-rest': 'm174-rest'}[argv[0]]] + argv[1:]                              # the pinned parser's names
    return c74.main(argv)


if __name__ == '__main__':
    sys.exit(main())
