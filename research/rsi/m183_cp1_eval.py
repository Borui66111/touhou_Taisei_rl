#!/usr/bin/env python3
"""M183 CP1 (final test of H183): LAST-287 and AVG-287 v the base X, policy alone -- EVALUATION driver (training: m183_long_round.py; averaging: m183_avg.py).

Brief claude/taisei-rsi-worker-brief-20261222.md, lane A 2 (supervisor Cycle 144). Opens only after checkpoint 0 (the first event 'M183 CP0 ...', kind measurement, status
succeeded, metrics.cp0_unambiguous true) and the passing training report (train.json `pass_all`).
THIN WRAPPER over the pinned M174 evaluation driver (m174_cp2_eval.py effcfe76..., never edited), in the pattern of M181's panel; through it M169's evaluation child: policy
argmax, native wall mask, skill head unforced under the native skill mask, no shield, no rule, swept contact test in the 18 time-to-impact inputs, read-only killer record,
the skip loader. If X = SAFE-M-251, all three arms get M175's two patches (the 18 appended inputs, add_in), as in M180's CP1.
ARMS (all played here, interleaved by seed): X = REF (the base's committed index-251 models); LAST-287 = primary arm; AVG-287 = secondary arm (mean of the phase-end weights
  of 276..287, computed again from the twelve committed files by the model gate).
ROWS (value = cap if cleared else alive frames; D = arm - X genuine clears; R = mean over the rows of the mean-value ratio; 20 fresh seeds x 3 lineages each, 240 pairs)
  S3L 173888-907, S4L 173908-927 (20,000), S5N 173928-947, S5H 173948-967 (30,000). Report row, no criterion, all arms: S6E 173968-983 (40,000).
PRIMARY (LAST v X) SUPPORTED iff D >= +18 of 240 AND R >= 1.04 AND no lineage < X - 3 clears AND D > 0 over the lineages without a held-key label (base or new) AND every
  clear genuine AND the lowest-seed LAST clear of each row with a clear replays digest-equal. FALSIFIED iff D <= +2 or R < 1.00. Else INDETERMINATE.
SECONDARY (AVG v X): the same conditions with D >= +22. REPORT: AVG v LAST.
MECHANISM (report): hits per 1,000 decisions before / from frame 10,000 by killer; hits per 1,000 alive; lives lost per 1,000 alive; hits with a Bomb allowed and saved.
STEP 0 (<= 100,000; Intel): nine model gates; one committed game of X made on an Intel runner equal on every field and row; one S5N pipeline game of AVG-287 (190600) with
  the independent recomputation of the 18 inputs on every call + digest-equal replay; seed scan.
BUDGET M183 soft 18M, hard 20M in all. 18 shards; a unit = the three arms on one (row, lineage, seed), never split, arm order rotating; each stop = min(own worst case, an
  equal share of what the hard stop leaves after the replay reserve); a cut episode is played later, unchanged (`m183-rest`), inside the hard stop, else INCOMPLETE.
Modes: episode / replay (children), step0, m183-cp1 / m183-rest (runner entries), shard-stops, seed-scan, collect, recompute.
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
PIN = {'m174_cp2_eval.py': 'effcfe76f8d67369b03a3cebc217197ce5c84592018b36ec58b3dceb60988f58',
       'm175_shield_inputs_train.py': 'dcd3888fb72a2d202634cec1ba84b266dfd1d76564f68ee3e36877b7e090630f'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M183 CP1: the pinned {_f} differs')
import m175_shield_inputs_train as m175  # noqa: E402  (first: m172's Final captures its first-hit functions at import, before any installer)
import m174_cp2_eval as c74  # noqa: E402  (pinned; binds M174's names at import, rebound below)
import m179_held_key as hk  # noqa: E402  (pure: which event opens a checkpoint)
import m183_avg as avg  # noqa: E402

e69, ev63, ev, ev65, fec, _wj = c74.e69, c74.ev63, c74.ev, c74.ev65, c74.fec, c74._wj
TASK_ID, PREREG_MARK, CP0_MARK, AMEND_A_MARK = 'M183', 'M183 preregistration', 'M183 CP0', 'M183 Amendment A'
TRAIN_OUT = HERE / 'evidence' / 'm183_long_round_20261222'
BASE_FILE = HERE / 'm183_base.json'
OUT_DIR, RESULTS, PARENTS = TRAIN_OUT / 'cp1', c74.RESULTS, list(c74.PARENTS)
REF, LAST, AVG = 'base251', 'last287', 'avg287'
WHO = (REF, LAST, AVG)
PANEL = ('s3l', 's4l', 's5n', 's5h')
REPORT_ROW = 's6e'
ROWS = (*PANEL, REPORT_ROW)
SD = {'s3l': (3, 4), 's4l': (4, 4), 's5n': (5, 2), 's5h': (5, 3), 's6e': (6, 1), 's5e': (5, 1)}
CAPS = {g: {5: 30_000, 6: 40_000}.get(SD[g][0], 20_000) for g in SD}
SEEDS = {**{g: list(range(173888 + 20 * i, 173908 + 20 * i)) for i, g in enumerate(PANEL)}, REPORT_ROW: list(range(173968, 173984))}
PLAYED = {g: WHO for g in ROWS}
SHARDS = {'cp2': 18}                                                            # 'cp2' = the pinned module's name of its main phase (folder cp1/cp2/)
JOBS = {'cp2': 'm183-cp1-20261222', 'rest': 'm183-rest-20261222'}
TRAIN_JOBS = ('m183-train-20261222', 'm183-train-seg2-20261222')                # the last job that holds a chain's index 287 counts; a wall-stop continuation is added here
BASES = {'late251': ('m179-train-20261221', 'm179_safe_of_{p}'), 'safem251': ('m180-train-seg2-20261221', 'm180_safe_of_{p}')}
IDENTS = {'late251': ('m181_late251_of_48600', 's3l', 182777, RESULTS / 'm181-panel-20261221' / 'cp2-s17' / 'cp2')}      # lowest seed of the row made on an Intel runner
PIPE = ('s5n', 190600)
SCAN_BLOCKS = ((173888, 173983), (190600, 190619))
USED = [(170000, 173887), (173984, 179999), (190000, 190599), (190620, 199999)]
CHECKS_LIMIT, BUDGET, TOTAL_HARD_STOP = 100_000, 18_000_000, 20_000_000
REPLAYS = 2 * sum(CAPS[g] + 15 for g in PANEL)                                  # one LAST and one AVG clear per row
MIN_D, MIN_R, FALS_D, FALS_R, GUARD = {LAST: 18, AVG: 22}, Fraction(104, 100), 2, Fraction(1), 3
CAP10 = 10_000
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_B = json.loads(BASE_FILE.read_text()) if BASE_FILE.exists() else {'base': None, 'model_sha256': {}}
IDENT = {'ident_safe': IDENTS[_B['base']]} if _B['base'] in IDENTS else {}


# ------------------------------------------------------------------ candidates and gates (tested)
def cand(p, who):
    return f'm183_{who}_of_{p}'


def last_dir(p, results=RESULTS):
    ds = [pathlib.Path(results) / j / f'train-safe-{p}' / f'm183_safe_of_{p}' for j in TRAIN_JOBS]
    return next((d for d in reversed(ds) if (d / 'cp1_model_phase287.pt').exists()), ds[0])


def avg_file(p):
    return TRAIN_OUT / 'train' / 'avg' / f'avg287_of_{p}.pt'


def model_path(c):
    w, p = c74.parse(c)
    if w in (REF, 'ident_safe'):
        job, name = BASES[_B['base']]
        return RESULTS / job / f'train-safe-{p}' / name.format(p=p) / 'cp1_model_phase251.pt'
    return avg_file(p) if w == AVG else last_dir(p) / 'cp1_model_phase287.pt'


def train_report():
    f = TRAIN_OUT / 'train' / 'train.json'
    return json.loads(f.read_text()) if f.exists() else {}


def training_passed():
    return train_report().get('pass_all') is True


def committed_model_sha(c):
    """X: file == state == runner manifest == the sha in m183_base.json. LAST: the same gate + the passing training report. AVG: the report's sha == file == the mean computed
    again from the twelve committed weight files, whose last one is LAST."""
    w, p = c74.parse(c)
    f = model_path(c)
    if not f.exists():
        return None
    if w == AVG:
        want = ((train_report().get('avg') or {}).get(str(p)) or {}).get('sha256')
        return want if training_passed() and want and avg.gate(last_dir(p), last_dir(p) / 'cp1_model_phase287.pt', f, want) else None
    h = e69.m149._gated_sha(f, 287 if w == LAST else 251)
    if h is None or fec.sha256(f) != h:
        return None
    if w == LAST:
        return h if training_passed() else None
    return h if h == _B['model_sha256'][str(p)] else None


def cp0_passed(events):
    return hk.amended_open(events, CP0_MARK, 'CP0', 'cp0_unambiguous', AMEND_A_MARK)


def seed_allowed(c, g, seed, mode, events=None):
    w, p = c74.parse(c)
    s = int(seed)
    if s in ev.SEALED or g not in SD:
        return False
    if mode == 'identity':
        return w in IDENT and (g, s) == IDENT[w][1:3]
    if mode == 'pipeline':
        return w == AVG and p == ev.P0 and (g, s) == PIPE
    if mode != 'run' or w not in WHO or g not in ROWS:
        return False
    evs = ev._events() if events is None else events
    return s in SEEDS[g] and ev.prereg_id(evs) is not None and cp0_passed(evs)


def seed_scan():
    evs = ev._events()
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), (170000, 199999), USED, TASK_ID, evs) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


def clean_lineages(report=None):
    """The lineages without a held-key label, in the base's training and in this one; at least one, else CP1 has no primary condition to test: wake the supervisor."""
    c = (train_report() if report is None else report)['lineages_without_held_key_label']
    if not c or not set(c) <= set(PARENTS):
        raise SystemExit(f'M183 CP1: no lineage without a held-key label ({c}): wake the supervisor')
    return [int(p) for p in c]


# ------------------------------------------------------------------ queue and budget (tested)
def units():
    """[[spec, ...]]: the three arms of one (row, lineage, seed); rows and lineages rotate with the seed index, the arm order with the position."""
    per, out = [(g, p) for p in PARENTS for g in ROWS], []
    for i in range(max(map(len, SEEDS.values()))):
        for k in range(len(per)):
            g, p = per[(7 * i + k) % len(per)]
            if i < len(SEEDS[g]):
                n = len(out)
                out.append([(g, cand(p, WHO[(n + j) % 3]), *SD[g], SEEDS[g][i], False, CAPS[g] + 15) for j in range(3)])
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
    """Pure. m = contrast(arm, X); clean_d = D over the lineages without a held-key label."""
    cond = {'D': m['D'] >= MIN_D[arm], 'R': m['R'] >= MIN_R, 'lineage_guard': all(d >= -GUARD for d in m['D_by_lineage'].values()), 'clean_lineages_D': clean_d > 0,
            'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= FALS_D or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {'verdict': o, 'conditions': cond, 'clean_lineages_D': clean_d,
            'thresholds': {'D': MIN_D[arm], 'R': MIN_R, 'falsified': 'D <= 2 or R < 1.00', 'lineage_guard': 'arm >= X - 3 clears', 'clean_lineages': 'D > 0'}}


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


def lowest_clears(eps, arm):
    out = {}
    for g in PANEL:
        k = sorted((s, p) for (gg, w, p, s), e in eps.items() if gg == g and w == arm and e['cleared'] and e['genuine'])
        if k:
            out[g] = (g, arm, k[0][1], k[0][0])
    return out


# ------------------------------------------------------------------ worker side
def load(out_dir=None):
    return c74.load(out_dir or OUT_DIR, ROWS)


def compute(replays=None, out_dir=None, clean=None):
    eps, reps = load(out_dir), replays or {}
    clean = clean_lineages() if clean is None else clean

    def sub(w, rows=PANEL, ps=PARENTS):
        return [e for k, e in eps.items() if k[1] == w and k[0] in rows and k[2] in ps]
    r = {'task': TASK_ID, 'base': _B['base'], 'episodes': len(eps), 'decisions_played_here': sum(e['decisions'] for e in eps.values()), 'replays': replays, 'clean_lineages': clean,
         'not_genuine': [list(k) for k, e in eps.items() if e['cleared'] and not e['genuine']]}
    for name, arm in (('primary', LAST), ('secondary', AVG)):
        m, c = contrast(eps, arm, REF), contrast(eps, arm, REF, clean)
        need, got = set(lowest_clears(eps, arm)), reps.get(arm) or {}
        ok = replays is not None and set(got) == need and all(x['pass'] for x in got.values())
        gen = all(e['genuine'] for e in sub(arm) + sub(REF) if e['cleared'])
        cells = {(g, i): tuple(e69.rate([eps[(g, w, p, SEEDS[g][i])] for p in PARENTS]) for w in (arm, REF)) for g in PANEL for i in range(len(SEEDS[g]))}
        r[name] = {**m, **rule(m, arm, c['D'], gen, ok), 'over_clean_lineages': c, 'hit_ratio': e69.hit_ratio(e69.rate(sub(arm)), e69.rate(sub(REF))),
                   'hit_ratio_seeds_resampled': e69.resampled_ratio(cells)}
    r['avg_v_last'] = contrast(eps, AVG, LAST)
    r['table'] = {w: c74.side_table(sub(w)) for w in WHO}
    r['table_by_row'] = {g: {w: c74.side_table(sub(w, (g,))) for w in WHO} for g in ROWS}
    r['before_after_10k'] = {**{g: {w: before_after(sub(w, (g,))) for w in WHO} for g in ROWS}, 'panel': {w: before_after(sub(w)) for w in WHO}}
    r['report_row_s6e'] = {'last_v_base': contrast(eps, LAST, REF, rows=(REPORT_ROW,)), 'avg_v_base': contrast(eps, AVG, REF, rows=(REPORT_ROW,))}
    return r, eps


def cmd_collect(a):
    root, names = RESULTS / JOBS['cp2'], [f'cp2-s{i}' for i in range(SHARDS['cp2'])]
    if sorted(x.name for x in root.iterdir() if x.is_dir()) != sorted(names):
        raise SystemExit(f'M183: shard folders missing or unexpected in {root}')
    for ph in ('cp2', 'rest'):
        if (RESULTS / JOBS[ph]).exists():
            fec.collect_outputs(RESULTS / JOBS[ph], ph, OUT_DIR / ph)
    eps, reps = load(), {}
    for arm in (LAST, AVG):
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
    """M183's names on the pinned M174 evaluation module, then its bind() (M163 -> M153 names, M169's recorder hook)."""
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP0_MARK, TRAIN_OUT=TRAIN_OUT, OUT_DIR=OUT_DIR, ARM=LAST, REF=REF, WHO=WHO, TRAIN_JOB=TRAIN_JOBS[0],
                     PRIMARY=PANEL, ROWS=ROWS, SD=SD, CAPS=CAPS, SEEDS=SEEDS, PLAYED=PLAYED, SHARDS=SHARDS, JOBS=JOBS, IDENT=IDENT, PIPE=PIPE, SCAN_BLOCKS=SCAN_BLOCKS,
                     LANE_A=(170000, 199999), USED=USED, CHECKS_LIMIT=CHECKS_LIMIT, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, REPLAYS=REPLAYS, ME=ME, cand=cand,
                     model_path=model_path, committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan, run_specs=run_specs, shard_specs=shard_specs,
                     cp1_passed=cp0_passed, training_passed=training_passed, compute=compute, cmd_collect=cmd_collect, cmd_recompute=cmd_recompute).items():
        if not hasattr(c74, k):
            raise SystemExit(f'm174_cp2_eval has no {k}')
        setattr(c74, k, v)
    ev63.AMEND_A_MARK = 'M183 CP1 has no amendment of the pinned kind'
    c74.bind()
    if (ev63.TASK_ID, ev63.REF, ev63.ME) != (TASK_ID, REF, ME) or ev.install_window_recorder is not e69.install_recorders:
        raise SystemExit('M183 CP1: unexpected wiring')


rebind()


# ------------------------------------------------------------------ children
def install_wide():
    """Base SAFE-M-251 only: M175's input + model patches in M169's evaluation child (the order of M175's step-0 identity child, as M180's CP1)."""
    import m157_swept_inputs as m157
    m175.hook_swept(m157)
    real = ev.install_window_recorder

    def install_recorders(pre):
        real(pre)
        m175.install_model()
    ev.install_window_recorder = install_recorders


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode' and _B['base'] == 'safem251':
        install_wide()
    if argv and argv[0] in ('m183-cp1', 'm183-rest'):
        argv = [{'m183-cp1': 'm174-cp2', 'm183-rest': 'm174-rest'}[argv[0]]] + argv[1:]      # the pinned parser's names
    if argv and argv[0] == 'step0':
        if not IDENT:
            sys.exit('M183 CP1: no identity game for this base')
        c74.ARM = AVG                                                           # this process only: the pinned step 0 plays its pipeline game with "the arm"
    return c74.main(argv)


if __name__ == '__main__':
    sys.exit(main())
