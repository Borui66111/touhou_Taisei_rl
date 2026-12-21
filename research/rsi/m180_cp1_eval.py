#!/usr/bin/env python3
"""M180 CP1 (final test of H180): SAFE-M-251 v SAFE-215, policy alone -- EVALUATION driver (training: m180_moving_labels.py).

Brief claude/taisei-rsi-worker-brief-20261221.md, lane A 3 (supervisor Cycle 139). Opens only after checkpoint 0 (an event 'M180 CP0 ...', kind measurement, status
succeeded, metrics.cp0_unambiguous true) and the passing training report (train.json `pass_all`).
THIN WRAPPER over the pinned M174 evaluation driver (m174_cp2_eval.py effcfe76...), in the pattern of M175's CP2 driver: child = M169's evaluation child (policy argmax,
native wall mask, skill head unforced under the native skill mask, no shield, no rule, swept inputs, read-only killer record, the skip loader); ARM episodes add
M175's two training-time patches (the 18 appended inputs, add_in). The hit-time switch of the training (which columns S and the shield's label read) plays no part
here: no shield and no loss in an evaluation episode.
ROWS, SEEDS, BARS = M179 CP1's, on purpose: S4H 182632-647 (20,000), S5N 182648-663 (30,000), S6E 182664-679 (40,000), three lineages, 144 pairs.
  ARM is played here. REF = SAFE-215's episodes of M179 CP1 (the same child, the same models, the same seeds; read from lane B's committed runner outputs, checked:
  task M179, candidate, row, seed, cap, model sha, one file each). If M179 never plays them, they are played here (`--play-ref` specs), unchanged.
CRITERIA: SUPPORTED iff D >= +14 AND R >= 1.04 AND no lineage < REF - 3 clears AND every clear genuine AND the lowest-seed ARM clear of each row replays digest-equal.
  FALSIFIED iff D <= 0 or R <= 1.00. Else INDETERMINATE.
REPORT: against M179's LATE-251 (labels + inputs isolated), hits and laser hits per 1,000 decisions before / from frame 10,000, alive when cut.
BUDGET: M180 soft 12M, hard 15M in all. 12 shards, each stop its own worst case or an equal share of what the hard stop leaves; a cut episode is played later, unchanged
  (`m180-rest`). Step 0 (<= 100,000; Intel): model gates, M174's identity episode (S3H 175374 of SAFE-215), one S6E pipeline game of SAFE-M-251 (175490) with its
  independent recomputation + digest-equal replay, seed scan.
Modes: episode / replay (children), step0, m180-cp1 / m180-rest (runner entries), shard-stops, seed-scan, collect, recompute.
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
        raise SystemExit(f'M180 CP1: the pinned {_f} differs')
import m175_shield_inputs_train as m175  # noqa: E402  (first: m172's Final captures its first-hit functions at import, before any installer)
import m174_cp2_eval as c74  # noqa: E402  (pinned; binds M174's names at import, rebound below)

e69, ev63, ev, ev65, fec, read_gz, _wj = c74.e69, c74.ev63, c74.ev, c74.ev65, c74.fec, c74.read_gz, c74._wj
TASK_ID, PREREG_MARK, CP0_MARK = 'M180', 'M180 preregistration', 'M180 CP0'
TRAIN_OUT = HERE / 'evidence' / 'm180_moving_labels_20261221'
OUT_DIR, RESULTS, PARENTS = TRAIN_OUT / 'cp1', c74.RESULTS, list(c74.PARENTS)
ARM, REF = 'safem251', 'safe215'
WHO = (REF, ARM)
TRAIN_JOBS = ('m180-train-seg2-20261221',)                                      # the chain's last job; a wall-stopped segment 2 adds its continuation here (disclosed)
SAFE215_SHA = dict(c74.SAFE215_SHA)
PRIMARY = ROWS = ('s4h', 's5n', 's6e')
SD = {'s4h': (4, 3), 's5n': (5, 2), 's6e': (6, 1), 's3h': (3, 3)}               # s3h: identity only
CAPS = {'s4h': 20_000, 's5n': 30_000, 's6e': 40_000, 's3h': 20_000}
SEEDS = {g: list(range(182632 + 16 * i, 182648 + 16 * i)) for i, g in enumerate(PRIMARY)}
PLAYED = {g: WHO for g in ROWS}
SHARDS = {'cp2': 12}                                                            # 'cp2' = the pinned module's name of its main phase (folder cp1/cp2/)
JOBS = {'cp2': 'm180-cp1-20261221', 'rest': 'm180-rest-20261221'}
M179_JOBS = ('m179-cp1-20261221', 'm179-rest-20261221')
IDENT = {'ident_safe': ('m169_safe215_of_48600', 's3h', 175374, RESULTS / 'm169-cp2-20261218' / 'cp2-s1' / 'cp2')}
PIPE = ('s6e', 175490)
SCAN_BLOCKS, LANE = ((175490, 175498),), (170000, 179999)
USED = [(173288, 173887), (175480, 175489), (175500, 175695)]
BUDGET, TOTAL_HARD_STOP = 12_000_000, 15_000_000
REPLAYS = sum(CAPS[g] + 15 for g in PRIMARY)
MIN_D, MIN_R, FALS_D, FALS_R, GUARD = 14, Fraction(104, 100), 0, Fraction(1), 3
CAP10 = 10_000
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_COMPUTE, _SPECS = c74.compute, c74.run_specs
_REF_HERE = {'on': False}                                                       # set when M179's SAFE-215 episodes do not exist


def cand(p, who):
    return f'm180_{who}_of_{p}'


def model_path(c):
    w, p = c74.parse(c)
    if w in (REF, 'ident_safe'):
        return e69.safe_dir(p) / 'cp1_model_phase215.pt'
    for job in reversed(TRAIN_JOBS):
        f = RESULTS / job / f'train-safe-{p}' / f'm180_safe_of_{p}' / 'cp1_model_phase251.pt'
        if f.exists():
            return f
    return RESULTS / TRAIN_JOBS[0] / f'train-safe-{p}' / f'm180_safe_of_{p}' / 'cp1_model_phase251.pt'


def cp0_passed(events):
    """The first M180 CP0 event is an unambiguous success."""
    for e in events:
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP0_MARK) and m.get('checkpoint') == 'CP0':
            return e.get('status') == 'succeeded' and m.get('cp0_unambiguous') is True
    return False


def training_passed():
    f = TRAIN_OUT / 'train' / 'train.json'
    return f.exists() and json.loads(f.read_text()).get('pass_all') is True


def run_specs(phase='cp2'):
    """The pinned order; SAFE-215 only if it must be played here."""
    return [s for s in _SPECS(phase) if _REF_HERE['on'] or c74.parse(s[1])[0] == ARM]


# ------------------------------------------------------------------ REF = M179's committed SAFE-215 episodes
def m179_ref_file(g, p, s, results=None):
    fs = [f for job in M179_JOBS for ph in ('cp2', 'rest') for f in sorted((pathlib.Path(results or RESULTS) / job).glob(f'*/{ph}/{g}/m179_{REF}_of_{p}/learned/{s}.json'))]
    if len(fs) != 1:
        raise SystemExit(f'INCOMPLETE or delivered twice: M179 {g} {p} {s}: {len(fs)} files')
    return fs[0]


def ref_ok(e, g, p, s):
    """Pure. The record is SAFE-215's episode of that row and seed under the same cap and model."""
    return (e['task'], e['cand'], e['row'], e['seed'], e['cap'], e['model_sha256']) == ('M179', f'm179_{REF}_of_{p}', g, s, CAPS[g], SAFE215_SHA[p]) and e.get('swept_inputs') is not None


def load(out_dir=None, rows=ROWS, results=None):
    out, d = {}, pathlib.Path(out_dir or OUT_DIR)
    for g in rows:
        for p in PARENTS:
            for w in WHO:
                h = committed_model_sha(cand(p, w))
                for s in SEEDS[g]:
                    if w == REF and not _REF_HERE['on']:
                        f = m179_ref_file(g, p, s, results)
                        e = json.loads(f.read_text())
                        good = ref_ok(e, g, p, s)
                    else:
                        fs = [x for x in (d / ph / g / cand(p, w) / 'learned' / f'{s}.json' for ph in ('cp2', 'rest')) if x.exists()]
                        if len(fs) != 1:
                            raise SystemExit(f'INCOMPLETE or delivered twice: {g} {cand(p, w)} {s}')
                        f, e = fs[0], json.loads(fs[0].read_text())
                        good = h is not None and (e['task'], e['cand'], e['row'], e['seed'], e['cap'], e['model_sha256']) == (TASK_ID, cand(p, w), g, s, CAPS[g], h) \
                            and e.get('swept_inputs') is not None
                    if not good:
                        raise SystemExit(f'episode record mismatch {f}')
                    out[(g, w, p, s)] = dict(e, prefix=str(f)[:-5])
    return out


def committed_model_sha(c):
    """file == state == runner manifest; SAFE-215 also == the pinned sha; SAFE-M-251 also the passing training report."""
    w, p = c74.parse(c)
    f = model_path(c)
    if not f.exists():
        return None
    h = e69.m149._gated_sha(f, 251 if w == ARM else 215)
    if h is None or fec.sha256(f) != h:
        return None
    if w != ARM:
        return h if h == SAFE215_SHA[p] else None
    return h if training_passed() else None


# ------------------------------------------------------------------ pure rules (tested)
def base_rule(v, c, all_genuine, replays_ok):
    """The pinned module calls this under its own name final_rule; the lineage guard is added in `compute`."""
    m = ev65.measures(v, c, PRIMARY, ARM, REF)
    cond = {'D': m['D'] >= MIN_D, 'R': m['R'] >= MIN_R, 'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= FALS_D or m['R'] <= FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'conditions': cond, 'verdict': o, 'thresholds': {'D': MIN_D, 'R': MIN_R, 'falsified': 'D <= 0 or R <= 1.00', 'lineage_guard': 'ARM >= REF - 3 clears'}}


def with_guard(r, by_lineage):
    """Pure. The verdict with 'no lineage < REF - 3 clears'."""
    diff = {p: x[ARM] - x[REF] for p, x in by_lineage.items()}
    cond = dict(r['conditions'], lineage_guard=all(d >= -GUARD for d in diff.values()))
    o = r['verdict'] if r['verdict'] == 'FALSIFIED' else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return dict(r, conditions=cond, verdict=o, clears_total_by_lineage=by_lineage, lineage_difference=diff)


def before_after(eps):
    """Pure. Decisions, hits and laser hits before / from decision 10,000 of the game."""
    out = {}
    for k in ('before', 'from'):
        n = sum(min(int(e['decisions']), CAP10) if k == 'before' else max(0, int(e['decisions']) - CAP10) for e in eps)
        by = {}
        for e in eps:
            for i, who in e['killers']:
                if (int(i) < CAP10) == (k == 'before'):
                    by[who] = by.get(who, 0) + 1
        h = sum(by.values())
        out[k] = {'decisions': n, 'hits': h, 'hits_per_1000': 1000 * h / n if n else None, 'laser_per_1000': 1000 * by.get('laser', 0) / n if n else None, 'by_killer': dict(sorted(by.items()))}
    return out


def compute(replays=None, out_dir=None):
    r, eps = _COMPUTE(replays, out_dir or c74.OUT_DIR)
    lin = {str(p): {w: sum(r['clears_by_lineage'][g][w][str(p)] for g in ROWS) for w in WHO} for p in PARENTS}
    r = with_guard(r, lin)
    r['before_after_10k'] = {g: {w: before_after([e for k, e in eps.items() if k[0] == g and k[1] == w]) for w in WHO} for g in ROWS}
    r['ref_source'] = 'played here' if _REF_HERE['on'] else f'lane B\'s committed M179 CP1 episodes ({", ".join(M179_JOBS)})'
    r['decisions_played_here'] = sum(e['decisions'] for k, e in eps.items() if k[1] == ARM or _REF_HERE['on'])
    return r, eps


def rebind():
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP0_MARK, TRAIN_OUT=TRAIN_OUT, OUT_DIR=OUT_DIR, ARM=ARM, REF=REF, WHO=WHO, TRAIN_JOB=TRAIN_JOBS[0],
                     PRIMARY=PRIMARY, ROWS=ROWS, SD=SD, CAPS=CAPS, SEEDS=SEEDS, PLAYED=PLAYED, SHARDS=SHARDS, JOBS=JOBS, IDENT=IDENT, PIPE=PIPE, SCAN_BLOCKS=SCAN_BLOCKS,
                     LANE_A=LANE, USED=USED, BUDGET=BUDGET, TOTAL_HARD_STOP=TOTAL_HARD_STOP, REPLAYS=REPLAYS, MIN_D=MIN_D, MIN_R=MIN_R, FALS_D=FALS_D, FALS_R=FALS_R,
                     ME=ME, cand=cand, model_path=model_path, committed_model_sha=committed_model_sha, training_passed=training_passed, cp1_passed=cp0_passed,
                     final_rule=base_rule, compute=compute, run_specs=run_specs, load=load).items():
        if not hasattr(c74, k):
            raise SystemExit(f'm174_cp2_eval has no {k}')
        setattr(c74, k, v)
    ev63.AMEND_A_MARK = 'M180 CP1 has no amendment'
    c74.bind()
    if (ev63.TASK_ID, ev63.ARM, ev63.REF, ev63.ME) != (TASK_ID, ARM, REF, ME) or ev.install_window_recorder is not e69.install_recorders:
        raise SystemExit('M180 CP1: unexpected wiring')


rebind()


# ------------------------------------------------------------------ the ARM child
def is_arm(argv):
    return c74.parse(argv[argv.index('--cand') + 1])[0] == ARM


def install_arm():
    """M175's input + model patches in M169's evaluation child, in the order of M175's step-0 identity child."""
    import m157_swept_inputs as m157
    m175.hook_swept(m157)
    real = ev.install_window_recorder

    def install_recorders(pre):
        real(pre)
        m175.install_model()
    ev.install_window_recorder = install_recorders


def cmd_episode(argv):
    if is_arm(argv):
        install_arm()
    return e69.cmd_episode(argv)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--play-ref' in argv:
        argv.remove('--play-ref')
        _REF_HERE['on'] = True
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    if argv and argv[0] == 'replay':
        return ev63.cmd_replay(argv)
    if argv and argv[0] in ('m180-cp1', 'm180-rest'):
        argv = [{'m180-cp1': 'm174-cp2', 'm180-rest': 'm174-rest'}[argv[0]]] + argv[1:]      # the pinned parser's names
    return c74.main(argv)


if __name__ == '__main__':
    sys.exit(main())
