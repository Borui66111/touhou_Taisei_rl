#!/usr/bin/env python3
"""M181 (lane B, evaluation only): which policy alone is best where there is room? LATE-251 / SAFE-251 v SAFE-215 on a fresh five-row panel.

Brief claude/taisei-rsi-worker-brief-20261221-b.md, lane B 2 (supervisor Cycle 142). Follows M179's INDETERMINATE CP1 (T-20261128-605); M179's games are not pooled;
it is the only retest of LATE-251 (not SUPPORTED -> LATE-251 is retired).
THIN WRAPPER over the pinned M174 evaluation driver (m174_cp2_eval.py effcfe76..., never edited), in the pattern of M179's CP1; through it M169's evaluation child:
policy argmax, native wall mask, skill head unforced under the native skill mask, no shield, no rule, swept contact test in the 18 time-to-impact inputs, read-only
killer record, the skip loader. Rebound: names, rows, seeds, caps, models, gates, queue, budget. Rules, numbers and collection are this file's own.
ARMS (all played here; models committed): SAFE-215 = REF (M169, phase 215); LATE-251 = primary arm (M179: 36 more phases, caps 20k / 30k / 40k on Stages 4 / 5 / 6);
  SAFE-251 (M174: the same 36 phases more, old caps 10k = the paid control).
ROWS (value = cap if cleared else alive frames; D = arm - REF genuine clears; R = mean over the rows of the mean-value ratio; 16 seeds x 3 lineages each, 240 pairs)
  S3L 182776-791, S4L 182792-807 (20,000), S5E 182808-823, S5N 182824-839, S5H 182840-855 (30,000).
  Report row, no criterion: SAFE-251 on S6E 182664-679 (40,000) against M179's committed SAFE-215 and LATE-251 games on the same seeds.
PRIMARY (LATE-251 v SAFE-215) SUPPORTED iff D >= +18 of 240 AND R >= 1.04 AND no lineage < REF - 3 clears AND D > 0 over 48600 + 48700 (48500 carries held-key labels,
  M179 Amendment A) AND every clear genuine AND the lowest-seed LATE clear of each row with a clear replays digest-equal. FALSIFIED iff D <= +2 or R < 1.00. Else
  INDETERMINATE.
SECONDARY (SAFE-251 v SAFE-215; the second look at the same REF, stricter) the same with D >= +22 and without the held-key condition.
REPORT LATE-251 v SAFE-251 (what the caps bring at equal phases); hits per 1,000 decisions before / from frame 10,000 by killer; hits with a Bomb allowed and saved;
  Bombs in stock at each hit; lives lost per 1,000 alive.
STEP 0 (<= 150,000; Intel): nine model gates; one committed M169 CP2 episode of SAFE-215 made on an Intel runner (S3H 175374) equal on every field and row; one S5N
  pipeline game of SAFE-251 (187600) with the independent recomputation of the 18 inputs on every call + digest-equal replay; seed scan.
BUDGET soft 14M, hard 17M. 18 shards; a unit = the three arms on one (row, lineage, seed), never split over shards, arm order rotating; each stop = min(own worst case, an
  equal share of what the hard stop leaves after the replay reserve); a cut episode is played later, unchanged (`m181-rest`), inside the hard stop, else INCOMPLETE.
Modes: episode / replay (children), step0, m181-panel / m181-rest (runner entries), shard-stops, seed-scan, collect, recompute.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN = {'m174_cp2_eval.py': 'effcfe76f8d67369b03a3cebc217197ce5c84592018b36ec58b3dceb60988f58'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M181: the pinned {_f} differs')
import m174_cp2_eval as c74  # noqa: E402  (pinned; binds M174's names at import, rebound below)

e69, ev63, ev, ev65, fec, _wj = c74.e69, c74.ev63, c74.ev, c74.ev65, c74.fec, c74._wj
TASK_ID, PREREG_MARK = 'M181', 'M181 preregistration'
BASE_DIR = HERE / 'evidence' / 'm181_fresh_panel_20261221'
OUT_DIR, RESULTS, PARENTS = BASE_DIR / 'games', c74.RESULTS, list(c74.PARENTS)
REF, LATE, S251 = 'safe215', 'late251', 'safe251'
WHO = (REF, LATE, S251)
PANEL = ('s3l', 's4l', 's5e', 's5n', 's5h')
REPORT_ROW = 's6e'
ROWS = (*PANEL, REPORT_ROW)
SD = {'s3l': (3, 4), 's4l': (4, 4), 's5e': (5, 1), 's5n': (5, 2), 's5h': (5, 3), 's6e': (6, 1), 's3h': (3, 3)}      # s3h: identity only
CAPS = {g: {5: 30_000, 6: 40_000}.get(SD[g][0], 20_000) for g in SD}
SEEDS = {**{g: list(range(182776 + 16 * i, 182792 + 16 * i)) for i, g in enumerate(PANEL)}, REPORT_ROW: list(range(182664, 182680))}
PLAYED = {**{g: WHO for g in PANEL}, REPORT_ROW: (S251,)}
SHARDS = {'cp2': 18}                                                            # 'cp2' = the pinned module's name of its main phase (folder games/cp2/)
JOBS = {'cp2': 'm181-panel-20261221', 'rest': 'm181-rest-20261221'}
IDENT = dict(c74.IDENT)
PIPE = ('s5n', 187600)
SCAN_BLOCKS, LANE = ((182776, 182855), (187600, 187609)), (180000, 189999)
USED = [(182000, 182679), (187500, 187599), (188456, 189955)]
CHECKS_LIMIT, BUDGET, TOTAL_HARD_STOP = 150_000, 14_000_000, 17_000_000
REPLAYS = 2 * sum(CAPS[g] + 15 for g in PANEL)                                  # one LATE and one SAFE-251 clear per row
MIN_D, MIN_R, FALS_D, FALS_R, GUARD = {LATE: 18, S251: 22}, Fraction(104, 100), 2, Fraction(1), 3
CLEAN = (48600, 48700)
CAP10 = 10_000
MODELS = {REF: (dict(c74.SAFE215_SHA), 215, None),
          LATE: ({48500: '90c42d53da18b2c448f15aac9b8fd1ccdc5885c8eb96afd59c40760f747f30cd', 48600: 'badab42d1d48579aab3daf7f375078bb38a96cc41494eae84e1ef9612b8fb82b',
                  48700: '00c0880d50e118e4ceb597a8174687129544a79fbc886ee85cdf2015bcf7cdfc'}, 251, HERE / 'evidence' / 'm179_late_caps_20261221' / 'train' / 'train.json'),
          S251: ({48500: '5e6fa31bd8d8bb41e0ec39ba71f328a81856609b92c06abf59f46d0d782de632', 48600: '07d48dbd4264c988d3b31333859d44069a76d418974589055a6a777fe8e975f0',
                  48700: 'c828dc6b621ed4cdde0faf911ccdfd719567a5484f291672ec75a7ea00cd217b'}, 251, HERE / 'evidence' / 'm174_second_round_20261218' / 'train' / 'train.json')}
M179_GAMES = HERE / 'evidence' / 'm179_late_caps_20261221' / 'cp1' / 'cp2' / 's6e'
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


# ------------------------------------------------------------------ candidates and gates (tested)
def cand(p, who):
    return f'm181_{who}_of_{p}'


def model_path(c):
    w, p = c74.parse(c)
    if w in (REF, 'ident_safe'):
        return e69.safe_dir(p) / 'cp1_model_phase215.pt'
    job, name = {LATE: ('m179-train-20261221', 'm179'), S251: ('m174-train-20261218', 'm174')}[w]
    return RESULTS / job / f'train-safe-{p}' / f'{name}_safe_of_{p}' / 'cp1_model_phase251.pt'


def committed_model_sha(c):
    """file == state == runner manifest == the sha written above; the trained arms also need their own task's passing integrity report."""
    w, p = c74.parse(c)
    shas, phase, report = MODELS[REF if w == 'ident_safe' else w]
    f = model_path(c)
    if not f.exists():
        return None
    h = e69.m149._gated_sha(f, phase)
    if h is None or fec.sha256(f) != h or h != shas[p]:
        return None
    return h if report is None or (report.exists() and json.loads(report.read_text()).get('pass') is True) else None


def seed_allowed(c, g, seed, mode, events=None):
    w, p = c74.parse(c)
    s = int(seed)
    if s in ev.SEALED or g not in SD:
        return False
    if mode == 'identity':
        return w in IDENT and (g, s) == IDENT[w][1:3]
    if mode == 'pipeline':
        return w == S251 and p == ev.P0 and (g, s) == PIPE
    if mode != 'run' or w not in WHO or g not in ROWS:
        return False
    evs = ev._events() if events is None else events
    return w in PLAYED[g] and s in SEEDS[g] and ev.prereg_id(evs) is not None


def seed_scan():
    evs = ev._events()
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE, USED, TASK_ID, evs) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values()),
            'known_on_purpose': 'S6E 182664-182679 (report row): the seeds of M179 CP1, whose committed SAFE-215 and LATE-251 games are its comparison'}


# ------------------------------------------------------------------ queue and budget (tested)
def units():
    """[[spec, ...]]: the arms of one (row, lineage, seed); rows and lineages rotate with the seed index, the arm order with the position."""
    per, out = [(g, p) for p in PARENTS for g in ROWS], []
    for i in range(16):
        for k in range(len(per)):
            g, p = per[(7 * i + k) % len(per)]
            a, n = PLAYED[g], len(out)
            out.append([(g, cand(p, a[(n + j) % len(a)]), *SD[g], SEEDS[g][i], False, CAPS[g] + 15) for j in range(len(a))])
    return out


def run_specs(phase='cp2'):
    return [s for u in units() for s in u]


def shard_specs(phase, i):
    return [s for u in fec.shard_of(units(), i, SHARDS[phase]) for s in u]


# ------------------------------------------------------------------ pure rules (tested)
def contrast(eps, a, b, parents=None, rows=PANEL):
    """Pure. Arm a v arm b on the same rows, seeds and lineages. D = genuine clears a - b; R = mean over the rows of the ratio of the mean values."""
    ps = list(parents or PARENTS)
    won = {k: bool(e['cleared'] and e['genuine']) for k, e in eps.items()}
    row = {}
    for g in rows:
        ks = [(p, s) for p in ps for s in SEEDS[g]]
        va, vb = (sum(Fraction(int(eps[(g, w, p, s)]['value'])) for p, s in ks) for w in (a, b))
        ca, cb = ([won[(g, w, p, s)] for p, s in ks] for w in (a, b))
        row[g] = {'clears': {a: sum(ca), b: sum(cb)}, 'pairs': len(ks), 'D': sum(ca) - sum(cb), 'mean_value': {a: float(va / len(ks)), b: float(vb / len(ks))}, 'ratio': va / vb,
                  'only_first': sum(x and not y for x, y in zip(ca, cb)), 'only_second': sum(y and not x for x, y in zip(ca, cb))}
    lin = {str(p): {w: sum(won[(g, w, p, s)] for g in rows for s in SEEDS[g]) for w in (a, b)} for p in ps}
    return {'arms': [a, b], 'lineages': ps, 'pairs': sum(x['pairs'] for x in row.values()), 'D': sum(x['D'] for x in row.values()),
            'R': sum(x['ratio'] for x in row.values()) / len(row), 'only_first': sum(x['only_first'] for x in row.values()),
            'only_second': sum(x['only_second'] for x in row.values()), 'by_row': row, 'clears_by_lineage': lin, 'D_by_lineage': {p: x[a] - x[b] for p, x in lin.items()}}


def rule(m, arm, clean_d, all_genuine, replays_ok):
    """Pure. m = contrast(arm, SAFE-215). clean_d (D over 48600 + 48700) is a condition of the primary arm only."""
    cond = {'D': m['D'] >= MIN_D[arm], 'R': m['R'] >= MIN_R, 'lineage_guard': all(d >= -GUARD for d in m['D_by_lineage'].values()),
            'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok)}
    if arm == LATE:
        cond['clean_lineages_D'] = clean_d > 0
    o = 'FALSIFIED' if m['D'] <= FALS_D or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {'verdict': o, 'conditions': cond, 'clean_lineages_D': clean_d,
            'thresholds': {'D': MIN_D[arm], 'R': MIN_R, 'falsified': 'D <= 2 or R < 1.00', 'lineage_guard': 'arm >= REF - 3 clears'}}


def base_for_m182(primary, secondary):
    """Pure. The brief's rule for the next task's base policy."""
    return LATE if primary == 'SUPPORTED' else S251 if secondary == 'SUPPORTED' else REF


def before_after(eps):
    """Pure. Decisions and hits before / from decision 10,000 of the game, by killer."""
    out = {}
    for k in ('before', 'from'):
        n = sum(min(int(e['decisions']), CAP10) if k == 'before' else max(0, int(e['decisions']) - CAP10) for e in eps)
        by = {}
        for e in eps:
            for i, who in e['killers']:
                if (int(i) < CAP10) == (k == 'before'):
                    by[who] = by.get(who, 0) + 1
        h = sum(by.values())
        out[k] = {'decisions': n, 'hits': h, 'hits_per_1000': 1000 * h / n if n else None, 'by_killer': dict(sorted(by.items())),
                  'laser_per_1000': 1000 * by.get('laser', 0) / n if n else None}
    return out


def stock_at_hits(eps):
    """Pure. {Bombs in stock at the hit: [hits, saved by a Bomb of the policy]}."""
    out = {}
    for e in eps:
        for h in e['window_anatomy']:
            x = out.setdefault(str(h['stock']), [0, 0])
            x[0] += 1
            x[1] += bool(h['saved'])
    return dict(sorted(out.items()))


# ------------------------------------------------------------------ worker side
def report_row_refs():
    """M179's committed S6E games of SAFE-215 and LATE-251 (same child, models, seeds, cap)."""
    out = {}
    for w in (REF, LATE):
        for p in PARENTS:
            for s in SEEDS[REPORT_ROW]:
                e = json.loads((M179_GAMES / f'm179_{w}_of_{p}' / 'learned' / f'{s}.json').read_text())
                if (e['task'], e['cand'], e['row'], e['seed'], e['cap'], e['model_sha256']) != ('M179', f'm179_{w}_of_{p}', REPORT_ROW, s, CAPS[REPORT_ROW], MODELS[w][0][p]):
                    raise SystemExit(f'M179 record mismatch {w} {p} {s}')
                out[(REPORT_ROW, w, p, s)] = e
    return out


def load(out_dir=None):
    return c74.load(out_dir or OUT_DIR, ROWS)


def lowest_clears(eps, arm):
    out = {}
    for g in PANEL:
        k = sorted((s, p) for (gg, w, p, s), e in eps.items() if gg == g and w == arm and e['cleared'] and e['genuine'])
        if k:
            out[g] = (g, arm, k[0][1], k[0][0])
    return out


def compute(replays=None, out_dir=None):
    eps = load(out_dir)
    reps = replays or {}

    def sub(w, rows=PANEL, ps=PARENTS, src=eps):
        return [e for k, e in src.items() if k[1] == w and k[0] in rows and k[2] in ps]
    r = {'task': TASK_ID, 'episodes': len(eps), 'decisions_played_here': sum(e['decisions'] for e in eps.values()), 'replays': replays,
         'not_genuine': [list(k) for k, e in eps.items() if e['cleared'] and not e['genuine']]}
    for name, arm in (('primary', LATE), ('secondary', S251)):
        m, clean = contrast(eps, arm, REF), contrast(eps, arm, REF, CLEAN)
        need, got = set(lowest_clears(eps, arm)), reps.get(arm) or {}
        ok = replays is not None and set(got) == need and all(x['pass'] for x in got.values())
        gen = all(e['genuine'] for e in sub(arm) + sub(REF) if e['cleared'])
        cells = {(g, i): tuple(e69.rate([eps[(g, w, p, SEEDS[g][i])] for p in PARENTS]) for w in (arm, REF)) for g in PANEL for i in range(16)}
        r[name] = {**m, **rule(m, arm, clean['D'], gen, ok), 'without_held_key_lineage': clean, 'hit_ratio': e69.hit_ratio(e69.rate(sub(arm)), e69.rate(sub(REF))),
                   'hit_ratio_seeds_resampled': e69.resampled_ratio(cells)}
    r['base_for_m182'] = base_for_m182(r['primary']['verdict'], r['secondary']['verdict'])
    r['attribution_caps_at_equal_phases'] = {'all_lineages': contrast(eps, LATE, S251), 'without_held_key_lineage': contrast(eps, LATE, S251, CLEAN)}
    r['table'] = {w: {**c74.side_table(sub(w)), 'stock_at_hits': stock_at_hits(sub(w))} for w in WHO}
    r['table_by_row'] = {g: {w: {**c74.side_table(sub(w, (g,))), 'stock_at_hits': stock_at_hits(sub(w, (g,)))} for w in WHO} for g in PANEL}
    r['before_after_10k'] = {**{g: {w: before_after(sub(w, (g,))) for w in WHO} for g in PANEL}, 'panel': {w: before_after(sub(w)) for w in WHO}}
    s6 = {**report_row_refs(), **{k: e for k, e in eps.items() if k[0] == REPORT_ROW}}
    r['report_row_s6e'] = {w: {'games': len(sub(w, (REPORT_ROW,), src=s6)), 'clears': sum(e['cleared'] and e['genuine'] for e in sub(w, (REPORT_ROW,), src=s6)),
                               'mean_value': sum(e['value'] for e in sub(w, (REPORT_ROW,), src=s6)) / 48, 'before_after_10k': before_after(sub(w, (REPORT_ROW,), src=s6)),
                               'before_after_10k_by_lineage': {str(p): before_after(sub(w, (REPORT_ROW,), (p,), s6)) for p in PARENTS}} for w in WHO}
    return r, eps


def cmd_collect(a):
    root = RESULTS / JOBS['cp2']
    names = [f'cp2-s{i}' for i in range(SHARDS['cp2'])]
    if sorted(x.name for x in root.iterdir() if x.is_dir()) != sorted(names):
        raise SystemExit(f'M181: shard folders missing or unexpected in {root}')
    for ph in ('cp2', 'rest'):
        if (RESULTS / JOBS[ph]).exists():
            fec.collect_outputs(RESULTS / JOBS[ph], ph, OUT_DIR / ph)
    eps, reps = load(), {}
    for arm in (LATE, S251):
        reps[arm] = {}
        for g, k in lowest_clears(eps, arm).items():
            ev.EPW = CAPS[g] + 15
            reps[arm][g] = ev.replay(a.library, a.resource_path, eps[k]['prefix'], OUT_DIR / 'replays' / arm / g)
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
    """M181's names on the pinned M174 evaluation module, then its bind() (M163 -> M153 names, M169's recorder hook)."""
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK='M181 has no earlier checkpoint', TRAIN_OUT=BASE_DIR, OUT_DIR=OUT_DIR, ARM=LATE, REF=REF, WHO=WHO,
                     PRIMARY=PANEL, ROWS=ROWS, SD=SD, CAPS=CAPS, SEEDS=SEEDS, PLAYED=PLAYED, SHARDS=SHARDS, JOBS=JOBS, IDENT=IDENT, PIPE=PIPE, SCAN_BLOCKS=SCAN_BLOCKS,
                     LANE_A=LANE, USED=USED, CHECKS_LIMIT=CHECKS_LIMIT, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, REPLAYS=REPLAYS, ME=ME, cand=cand, model_path=model_path,
                     committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan, run_specs=run_specs, shard_specs=shard_specs,
                     cp1_passed=lambda events: True, training_passed=lambda: True, compute=compute, cmd_collect=cmd_collect, cmd_recompute=cmd_recompute).items():
        if not hasattr(c74, k):
            raise SystemExit(f'm174_cp2_eval has no {k}')
        setattr(c74, k, v)
    ev63.AMEND_A_MARK = 'M181 has no amendment of the pinned kind'
    c74.bind()
    if (ev63.TASK_ID, ev63.REF, ev63.ME) != (TASK_ID, REF, ME) or ev.install_window_recorder is not e69.install_recorders:
        raise SystemExit('M181: unexpected wiring')


rebind()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ('m181-panel', 'm181-rest'):
        argv = [{'m181-panel': 'm174-cp2', 'm181-rest': 'm174-rest'}[argv[0]]] + argv[1:]      # the pinned parser's names
    if argv and argv[0] == 'step0':
        c74.ARM = S251                                                          # this process only: the pinned step 0 plays its pipeline game with "the arm"
    return c74.main(argv)


if __name__ == '__main__':
    sys.exit(main())
