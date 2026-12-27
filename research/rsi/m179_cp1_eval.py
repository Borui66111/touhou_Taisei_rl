#!/usr/bin/env python3
"""M179 CP1 (final test of H179): LATE-251 v SAFE-215, policy alone, fresh seeds -- EVALUATION driver (training: m179_late_caps.py).

Brief claude/taisei-rsi-worker-brief-20261221.md, lane B 4 (supervisor Cycle 139). Opens only after checkpoint 0 (an event 'M179 CP0 ...', kind measurement, status
succeeded, metrics.cp0_unambiguous true; or, supervisor ruling Cycle 141, a later 'M179 Amendment A' event whose parent is the first CP0 event) and the passing
training report.
THIN WRAPPER over lane A's pinned M174 evaluation driver (m174_cp2_eval.py effcfe76..., never edited), in the pattern of M175's; through it M169's evaluation child:
policy argmax, native wall mask, skill head unforced under the native skill mask, no shield, no rule, swept contact test in the 18 time-to-impact inputs, read-only
killer record, the skip loader. Rebound: names, rows, seeds, caps, models, gates, budget, criteria.
ROWS (value = cap if cleared else alive frames; D = LATE - SAFE-215 genuine clears; R = mean over the rows of the mean-value ratio; three lineages; both arms here):
  S4H 182632-182647 (20,000), S5N 182648-182663 (30,000), S6E 182664-182679 (40,000): 144 pairs, 288 games. Lane A's M180 plays the same seeds later on purpose.
CRITERIA (brief): SUPPORTED iff D >= +14 AND R >= 1.04 AND no lineage < REF - 3 clears AND every clear genuine AND the lowest-seed LATE clear of each row replays
  digest-equal. FALSIFIED iff D <= 0 or R <= 1.00. Else INDETERMINATE.
  AMENDMENT A (Cycle 141, before any arm game; stricter): SUPPORTED also needs D > 0 over the lineages that have no held-key label (48600 + 48700, 96 pairs); if it
  fails while the other bars hold: INDETERMINATE. Every number is also reported without 48500 (`without_held_key_lineage`).
MECHANISM (report): hits per 1,000 decisions before / from frame 10,000 of the game, per row, LATE v SAFE-215; alive when cut.
STEP 0 (<= 100,000 decisions; Intel): model gates; one committed M169 CP2 episode of SAFE-215 made on an Intel runner (S3H 175374) equal on every field and row; one
  S6E pipeline game of LATE-251 (187580, cap 40,000) with the independent recomputation of the 18 inputs on every call + digest-equal replay; seed scan.
  Seed scan, one named exception (`SHARED`): lane A's M180 preregistration T-20261128-599 names CP1's seeds because it plays them later on purpose (brief, T-20261128-598
  limits). That one plan event is left out of the ledger text search and listed; any file with such a seed, or any other event naming one, still blocks.
BUDGET: M179 soft 15M, hard 18M in all. 12 shards, each stop = min(its own worst case, an equal share of what the hard stop leaves); an episode cut by a shard stop is
  played later, unchanged (`m179-rest`), inside the hard stop; if that is not possible the test is INCOMPLETE.
Modes: episode / replay (children), step0, m179-cp1 / m179-rest (runner entries), shard-stops, seed-scan, collect, recompute.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import tempfile
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN = {'m174_cp2_eval.py': 'effcfe76f8d67369b03a3cebc217197ce5c84592018b36ec58b3dceb60988f58'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M179 CP1: the pinned {_f} differs')
import m174_cp2_eval as c74  # noqa: E402  (pinned; binds M174's names at import, rebound below)
import m179_held_key as hk  # noqa: E402  (Amendment A)

e69, ev63, ev, ev65, fec, read_gz, _wj = c74.e69, c74.ev63, c74.ev, c74.ev65, c74.fec, c74.read_gz, c74._wj
TASK_ID, PREREG_MARK, CP0_MARK, AMEND_A_MARK = 'M179', 'M179 preregistration', 'M179 CP0', 'M179 Amendment A'
TRAIN_OUT = HERE / 'evidence' / 'm179_late_caps_20261221'
OUT_DIR, RESULTS, PARENTS = TRAIN_OUT / 'cp1', c74.RESULTS, list(c74.PARENTS)
ARM, REF = 'late251', 'safe215'
WHO = (REF, ARM)
TRAIN_JOB = 'm179-train-20261221'
SAFE215_SHA = dict(c74.SAFE215_SHA)
PRIMARY = ROWS = ('s4h', 's5n', 's6e')
SD = {'s4h': (4, 3), 's5n': (5, 2), 's6e': (6, 1), 's3h': (3, 3)}               # s3h: identity only
CAPS = {'s4h': 20_000, 's5n': 30_000, 's6e': 40_000, 's3h': 20_000}
SEEDS = {g: list(range(182632 + 16 * i, 182648 + 16 * i)) for i, g in enumerate(PRIMARY)}
PLAYED = {g: WHO for g in ROWS}
SHARDS = {'cp2': 12}                                                            # 'cp2' = the pinned module's name of its main phase (folder cp1/cp2/)
JOBS = {'cp2': 'm179-cp1-20261221', 'rest': 'm179-rest-20261221'}
IDENT = {'ident_safe': ('m169_safe215_of_48600', 's3h', 175374, RESULTS / 'm169-cp2-20261218' / 'cp2-s1' / 'cp2')}
PIPE = ('s6e', 187580)
SCAN_BLOCKS, LANE = ((182632, 182679), (187580, 187589)), (180000, 189999)
USED = [(182000, 182551), (187500, 187579), (188456, 189355), (189356, 189955)]
BUDGET, TOTAL_HARD_STOP = 15_000_000, 18_000_000
REPLAYS = sum(CAPS[g] + 15 for g in PRIMARY)
MIN_D, MIN_R, FALS_D, FALS_R, GUARD = 14, Fraction(104, 100), 0, Fraction(1), 3
CAP10 = 10_000
CLEAN = (48600, 48700)                                                          # Amendment A: lineages without a held-key label (must equal train.json's list)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_COMPUTE, _LOAD, _COLLECT = c74.compute, c74.load, fec.collect_outputs


def cand(p, who):
    return f'm179_{who}_of_{p}'


def model_path(c):
    w, p = c74.parse(c)
    return (e69.safe_dir(p) / 'cp1_model_phase215.pt') if w in (REF, 'ident_safe') else \
        (RESULTS / TRAIN_JOB / f'train-safe-{p}' / f'm179_safe_of_{p}' / 'cp1_model_phase251.pt')


def cp0_passed(events):
    """The first M179 CP0 event is an unambiguous success, or a later 'M179 Amendment A' event names it as a parent."""
    return hk.amended_open(events, CP0_MARK, 'CP0', 'cp0_unambiguous', AMEND_A_MARK)


def training_passed():
    f = TRAIN_OUT / 'train' / 'train.json'
    if not f.exists():
        return False
    t = json.loads(f.read_text())
    return t.get('pass') is True and (t.get('checkpoint0') or {}).get('pass') is True and clean_ok(t)


def clean_ok(t):
    """Pure. CLEAN is exactly the training report's list of lineages without a held-key label, and there is at least one."""
    return bool(CLEAN) and list(CLEAN) == ((t.get('amendment_a') or {}).get('lineages_without_held_key_label'))


# ------------------------------------------------------------------ pure rules (tested)
def base_rule(v, c, all_genuine, replays_ok):
    """The pinned module calls this under its own name final_rule; the lineage guard is added in `compute` (it needs the clears by lineage)."""
    m = ev65.measures(v, c, PRIMARY, ARM, REF)
    cond = {'D': m['D'] >= MIN_D, 'R': m['R'] >= MIN_R, 'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= FALS_D or m['R'] <= FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'conditions': cond, 'verdict': o, 'thresholds': {'D': MIN_D, 'R': MIN_R, 'falsified': 'D <= 0 or R <= 1.00', 'lineage_guard': 'LATE >= REF - 3 clears'}}


def with_guard(r, by_lineage):
    """Pure. r = base_rule's record; by_lineage = {lineage: {who: clears}} -> the final verdict."""
    diff = {p: x[ARM] - x[REF] for p, x in by_lineage.items()}
    clean = sum(diff[str(p)] for p in CLEAN)
    cond = dict(r['conditions'], lineage_guard=all(d >= -GUARD for d in diff.values()), clean_lineages_D=clean > 0)
    o = r['verdict'] if r['verdict'] == 'FALSIFIED' else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return dict(r, conditions=cond, verdict=o, clears_total_by_lineage=by_lineage, lineage_difference=diff, clean_lineages=list(CLEAN), clean_lineages_D=clean)


def before_after(eps):
    """Pure. Decisions and hits before / from decision 10,000 of the game."""
    out = {}
    for k, inside in (('before', lambda i: i < CAP10), ('from', lambda i: i >= CAP10)):
        n = sum(min(int(e['decisions']), CAP10) if k == 'before' else max(0, int(e['decisions']) - CAP10) for e in eps)
        h, by = 0, {}
        for e in eps:
            for i, who in e['killers']:
                if inside(int(i)):
                    h += 1
                    by[who] = by.get(who, 0) + 1
        out[k] = {'decisions': n, 'hits': h, 'hits_per_1000': 1000 * h / n if n else None, 'by_killer': dict(sorted(by.items()))}
    return out


def numbers(eps, parents):
    """Pure. The CP1 numbers over the given lineages (no verdict): D, R, clears, mean values, hits, paired clears, before / from frame 10,000."""
    won = {k: bool(e['cleared'] and e['genuine']) for k, e in eps.items()}

    def sub(w, g=None):
        return [e for k, e in eps.items() if k[1] == w and g in (None, k[0])]
    v = {g: {w: [eps[(g, w, p, s)]['value'] for p in parents for s in SEEDS[g]] for w in WHO} for g in ROWS}
    c = {g: {w: sum(won[(g, w, p, s)] for p in parents for s in SEEDS[g]) for w in WHO} for g in ROWS}
    m = ev65.measures(v, c, PRIMARY, ARM, REF)
    pairs = [(won[(g, ARM, p, s)], won[(g, REF, p, s)]) for g in ROWS for p in parents for s in SEEDS[g]]
    return {'lineages': list(parents), 'pairs': len(pairs), 'D': m['D'], 'R': m['R'], 'clears': c, 'only_late': sum(a and not b for a, b in pairs),
            'only_ref': sum(b and not a for a, b in pairs), 'table': {w: c74.side_table(sub(w)) for w in WHO},
            'before_after_10k': {g: {w: before_after(sub(w, g)) for w in WHO} for g in ROWS}}


SHARED = ('T-20261128-599', 'M180 preregistration')


def shared_plan(e):
    """Pure. The one plan event that may name CP1's seeds: M180's preregistration (a plan, not a play)."""
    return e.get('event_id') == SHARED[0] and e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(SHARED[1])


def seed_scan():
    evs = ev._events()
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE, USED, TASK_ID, [e for e in evs if not shared_plan(e)]) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values()), 'plan_events_left_out': [e['event_id'] for e in evs if shared_plan(e)]}


def load(out_dir=OUT_DIR, rows=ROWS):
    """The pinned loader on M179's rows (its own default argument is still M174's rows: a default is bound when the pinned module is imported)."""
    return _LOAD(out_dir, rows)


def collect_outputs(res_root, cp, out):
    """The shared collector (fresh_eval_common, unchanged) takes only folders named <phase>-*; this job's are named cp1-s<i> and hold the phase folder cp2/. It is given
    links cp2-s<i> -> cp1-s<i>; its own checks (manifest, nothing delivered twice) run on the real files. Every shard folder of the job must be there."""
    root = pathlib.Path(res_root)
    if cp != 'cp2':
        return _COLLECT(root, cp, out)
    names = [f'cp1-s{i}' for i in range(SHARDS['cp2'])]
    if sorted(x.name for x in root.iterdir() if x.is_dir()) != sorted(names):
        raise SystemExit(f'M179 CP1: shard folders missing or unexpected in {root}')
    with tempfile.TemporaryDirectory() as t:
        for n in names:
            (pathlib.Path(t) / n.replace('cp1-', 'cp2-')).symlink_to((root / n).resolve(), target_is_directory=True)
        r = _COLLECT(t, cp, out)
    f = pathlib.Path(out) / 'budget.json'
    b = json.loads(f.read_text())
    b['runners'] = {k.replace('cp2-', 'cp1-'): v for k, v in b['runners'].items()}
    f.write_text(json.dumps(b, indent=1, sort_keys=True) + '\n')
    return r


def compute(replays=None, out_dir=None):
    r, eps = _COMPUTE(replays, out_dir or c74.OUT_DIR)
    lin = {str(p): {w: sum(r['clears_by_lineage'][g][w][str(p)] for g in ROWS) for w in WHO} for p in PARENTS}
    r = with_guard(r, lin)
    r['thresholds']['clean_lineages'] = 'D > 0 over 48600 + 48700 (Amendment A)'
    r['without_held_key_lineage'] = numbers({k: e for k, e in eps.items() if k[2] in CLEAN}, CLEAN)
    r['all_lineages'] = numbers(eps, PARENTS)
    r['before_after_10k'] = {g: {w: before_after([e for k, e in eps.items() if k[0] == g and k[1] == w]) for w in WHO} for g in ROWS}
    return r, eps


def rebind():
    """M179's names on the pinned M174 evaluation module, then its bind() (M163 -> M153 names, M169's recorder hook)."""
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP0_MARK, TRAIN_OUT=TRAIN_OUT, OUT_DIR=OUT_DIR, ARM=ARM, REF=REF, WHO=WHO, TRAIN_JOB=TRAIN_JOB,
                     PRIMARY=PRIMARY, ROWS=ROWS, SD=SD, CAPS=CAPS, SEEDS=SEEDS, PLAYED=PLAYED, SHARDS=SHARDS, JOBS=JOBS, IDENT=IDENT, PIPE=PIPE, SCAN_BLOCKS=SCAN_BLOCKS,
                     LANE_A=LANE, USED=USED, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, REPLAYS=REPLAYS, MIN_D=MIN_D, MIN_R=MIN_R, FALS_D=FALS_D, FALS_R=FALS_R,
                     ME=ME, cand=cand, model_path=model_path, training_passed=training_passed, cp1_passed=cp0_passed, final_rule=base_rule, compute=compute, seed_scan=seed_scan, load=load).items():
        if not hasattr(c74, k):
            raise SystemExit(f'm174_cp2_eval has no {k}')
        setattr(c74, k, v)
    ev63.AMEND_A_MARK = 'M179 CP1 has no amendment of the pinned kind'
    c74.bind()
    if (ev63.TASK_ID, ev63.ARM, ev63.REF, ev63.ME) != (TASK_ID, ARM, REF, ME) or ev.install_window_recorder is not e69.install_recorders:
        raise SystemExit('M179 CP1: unexpected wiring')


rebind()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ('m179-cp1', 'm179-rest'):
        argv = [{'m179-cp1': 'm174-cp2', 'm179-rest': 'm174-rest'}[argv[0]]] + argv[1:]      # the pinned parser's names
    if argv and argv[0] == 'collect':
        fec.collect_outputs = collect_outputs                                   # this process only
    return c74.main(argv)


if __name__ == '__main__':
    sys.exit(main())
