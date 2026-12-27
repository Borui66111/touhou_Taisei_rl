#!/usr/bin/env python3
"""M179 ATTRIBUTION (report only; opens only after an unambiguous M179 CP1 = SUPPORTED): SAFE-251 on CP1's rows -- longer caps, or just 36 more phases?

Brief claude/taisei-rsi-worker-brief-20261221.md, lane B 4; preregistration T-20261128-598 ("If SUPPORTED: SAFE-251 on the same rows, report only: caps v more phases").
SAFE-251 = M174's committed index-251 models: same start (SAFE-215 + Adam), recipe and phase count as LATE-251, old caps (10,000 on every stage), other rollout seeds.
THIN WRAPPER over m179_cp1_eval.py (and through it the pinned m174_cp2_eval.py effcfe76... and M169's evaluation child): rows, seeds, caps, child, records are CP1's;
only the played arm, its model path, its folder, its job names and the gates differ. 144 games (SAFE-251 only); LATE-251 and SAFE-215 are CP1's committed games.
REPORT (no verdict, no bar): LATE-251 v SAFE-251 (what the caps bring at equal phases) and SAFE-251 v SAFE-215 (what 36 more phases bring): genuine clears D, R = mean
  over the rows of the mean-value ratio, paired clears, by row and lineage, with and without 48500 (held-key labels), hits per 1,000 before / from frame 10,000.
BUDGET: inside M179's hard stop 18M; 6 shards, each stop = min(own worst case, an equal share of what the hard stop leaves).
Modes: episode / replay (children), m179-s251 / m179-s251rest (runner entries), shard-stops, report, recompute.
"""
from __future__ import annotations

import json
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
import m179_cp1_eval as d  # noqa: E402  (binds M179 CP1's names on the pinned module; rebound below)

c74, ev, ev63, fec, _wj = d.c74, d.ev, d.ev63, d.fec, d._wj
ARM, REF, LATE = 'safe251', 'safe215', 'late251'
CP1_MARK = 'M179 CP1'
OUT_DIR = d.TRAIN_OUT / 'attribution_safe251'
M174_TRAIN = HERE / 'evidence' / 'm174_second_round_20261218' / 'train' / 'train.json'
SAFE251_SHA = {48500: '5e6fa31bd8d8bb41e0ec39ba71f328a81856609b92c06abf59f46d0d782de632', 48600: '07d48dbd4264c988d3b31333859d44069a76d418974589055a6a777fe8e975f0',
               48700: 'c828dc6b621ed4cdde0faf911ccdfd719567a5484f291672ec75a7ea00cd217b'}
SHARDS = {'cp2': 6}                                                             # 'cp2' = the pinned module's name of its main phase
JOBS = {'cp2': 'm179-s251-20261221', 'rest': 'm179-s251rest-20261221'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_SHA = c74.committed_model_sha


def model_path(c):
    w, p = c74.parse(c)
    return d.model_path(c) if w != ARM else d.RESULTS / 'm174-train-20261218' / f'train-safe-{p}' / f'm174_safe_of_{p}' / 'cp1_model_phase251.pt'


def training_passed():
    """M174's own integrity report (its hit rule failed, which is no gate here: SAFE-251 is a control)."""
    return M174_TRAIN.exists() and json.loads(M174_TRAIN.read_text()).get('pass') is True


def committed_model_sha(c):
    """The pinned gate (file == state == runner manifest, training report) and the sha written above."""
    h = _SHA(c)
    w, p = c74.parse(c)
    return h if w != ARM or h == SAFE251_SHA[p] else None


def cp1_supported(events):
    """The first M179 CP1 event is an unambiguous SUPPORTED."""
    for e in events:
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) and m.get('checkpoint') == 'CP1':
            return e.get('status') == 'succeeded' and m.get('cp1_unambiguous') is True and m.get('verdict') == 'SUPPORTED'
    return False


def checks_passed():
    """CP1's step 0: the same child, rows and records."""
    f = d.OUT_DIR / 'checks' / 'checks.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def rebind():
    d.rebind()
    for k, v in dict(CP1_MARK=CP1_MARK, OUT_DIR=OUT_DIR, ARM=ARM, REF=REF, WHO=(REF, ARM), PLAYED={g: (ARM,) for g in d.ROWS}, SHARDS=SHARDS, JOBS=JOBS, IDENT={}, PIPE=(None, None),
                     REPLAYS=0, ME=ME, model_path=model_path, training_passed=training_passed, committed_model_sha=committed_model_sha, cp1_passed=cp1_supported,
                     checks_passed=checks_passed).items():
        if not hasattr(c74, k):
            raise SystemExit(f'm174_cp2_eval has no {k}')
        setattr(c74, k, v)
    c74.bind()
    if (ev63.TASK_ID, ev63.ARM, ev63.ME) != ('M179', ARM, ME) or ev.install_window_recorder is not d.e69.install_recorders:
        raise SystemExit('M179 attribution: unexpected wiring')


# ------------------------------------------------------------------ report (no verdict)
def contrast(eps, a, b, parents):
    """Pure. a v b on the same rows, seeds and lineages."""
    won = {k: bool(e['cleared'] and e['genuine']) for k, e in eps.items()}
    ks = [(g, p, s) for g in d.ROWS for p in parents for s in d.SEEDS[g]]
    row = {}
    for g in d.ROWS:
        va, vb = (sum(Fraction(eps[(g, w, p, s)]['value']) for q, p, s in ks if q == g) for w in (a, b))
        row[g] = {'clears': {w: sum(won[(g, w, p, s)] for q, p, s in ks if q == g) for w in (a, b)}, 'value_ratio': va / vb}
    pa = [(won[(g, a, p, s)], won[(g, b, p, s)]) for g, p, s in ks]
    return {'arms': [a, b], 'lineages': list(parents), 'pairs': len(ks), 'D': sum(x - y for x, y in pa), 'R': sum(x['value_ratio'] for x in row.values()) / len(row),
            'only_first': sum(x and not y for x, y in pa), 'only_second': sum(y and not x for x, y in pa), 'by_row': row,
            'D_by_lineage': {str(p): sum(won[(g, a, q, s)] - won[(g, b, q, s)] for g, q, s in ks if q == p) for p in parents}}


def compute():
    d.rebind()
    eps = c74.load(d.OUT_DIR)                                                   # CP1's committed games (LATE-251, SAFE-215)
    rebind()
    eps.update(c74.load(OUT_DIR))
    who = (REF, ARM, LATE)
    return {'task': 'M179', 'part': 'attribution, report only', 'episodes_played_here': sum(1 for k in eps if k[1] == ARM),
            'decisions_played_here': sum(e['decisions'] for k, e in eps.items() if k[1] == ARM),
            'not_genuine': [list(k) for k, e in eps.items() if e['cleared'] and not e['genuine']],
            **{name: {'caps_at_equal_phases': contrast(eps, LATE, ARM, ps), 'more_phases_at_old_caps': contrast(eps, ARM, REF, ps)}
               for name, ps in (('all_lineages', d.PARENTS), ('without_held_key_lineage', d.CLEAN))},
            'table': {w: c74.side_table([e for k, e in eps.items() if k[1] == w]) for w in who},
            'before_after_10k': {g: {w: d.before_after([e for k, e in eps.items() if k[0] == g and k[1] == w]) for w in who} for g in d.ROWS}}


def cmd_report():
    rebind()
    for ph in ('cp2', 'rest'):
        if (d.RESULTS / JOBS[ph]).exists():
            fec.collect_outputs(d.RESULTS / JOBS[ph], ph, OUT_DIR / ph)
    r = ev.jsonable(compute())
    _wj(OUT_DIR / 'result.json', r)
    print(json.dumps(r, indent=1))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'report':
        return cmd_report()
    if argv and argv[0] == 'recompute':
        same = ev.jsonable(compute()) == json.loads((OUT_DIR / 'result.json').read_text())
        print(json.dumps({'recompute_equal': same}))
        return 0 if same else 1
    if argv and argv[0] not in ('episode', 'replay', 'm179-s251', 'm179-s251rest', 'shard-stops', '-h', '--help'):
        sys.exit('not a mode of the M179 attribution driver')
    rebind()
    if argv and argv[0] in ('m179-s251', 'm179-s251rest'):
        argv = [{'m179-s251': 'm174-cp2', 'm179-s251rest': 'm174-rest'}[argv[0]]] + argv[1:]
    return c74.main(argv)


if __name__ == '__main__':
    sys.exit(main())
