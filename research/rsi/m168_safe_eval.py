#!/usr/bin/env python3
"""M168 (LONG, lane B): learned-only evaluation of SAFE-215 against OWN-215 -- EVALUATION driver (training and gate: m168_safe_set.py).

Brief claude/taisei-rsi-worker-brief-20261218.md, lane B 3 (supervisor Cycle 122).
Child = M163's evaluation child, unchanged, through M165's pinned driver (m165_own_eval.py): policy argmax, native wall mask, skill head unforced under the native
skill mask, no shield, no rule, swept contact test in the 18 time-to-impact inputs, read-only killer record; M168's names, gates and criteria rebound.
ARMS  ARM = SAFE-215; REF = OWN-215 (M165's ARM; its CP2 episodes, not played here).
CP1 (final for the mechanism) = M163's CP2 block, on purpose: S3N 175340-355, S3H 175360-375, S4N 175380-395, S4H 175400-415 (cap 20,000), S5E 175420-435
  (30,000); three lineages, 240 pairs. Value = cap if cleared else alive frames; D = ARM - REF genuine clears; R = mean over the rows of the mean-value ratio.
CRITERIA (brief, verbatim in substance). PASS iff D >= +18 AND R >= 1.05 AND every clear genuine. FALSIFIED iff D <= +2 OR R < 1.00. Else stop, the supervisor decides.
MECHANISM (report): hits per 1,000 alive, share of hits after a visible alarm (M165's table), death-bomb recall.
CP2 (182416-182495) belongs to a later brief: this driver refuses those seeds.
Modes: episode / replay (children), step0, m168-cp1 (runner entry, --shard), shard-stops, seed-scan, collect, recompute.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN_EV65 = 'ff1905d9b1cac00465b68fb964b43305701b2ed44c479e4035ff6565b27c3976'
if hashlib.sha256((HERE / 'm165_own_eval.py').read_bytes()).hexdigest() != PIN_EV65:
    raise SystemExit('M168: the pinned m165_own_eval.py differs')
import m165_own_eval as ev65  # noqa: E402  (pinned; its names are rebound below)
import m168_safe_set as tr  # noqa: E402

ev63, ev, fec, m149, read_gz, _wj = ev65.ev63, ev65.ev, ev65.fec, ev65.m149, ev65.read_gz, ev65._wj
TASK_ID, PREREG_MARK = 'M168', tr.PREREG_MARK
OUT_DIR, M165_OUT, RESULTS, PARENTS = tr.OUT_DIR, tr.m165.OUT_DIR, tr.RESULTS, tr.PARENTS
ARM, REF, PIPE_WHO = 'safe215', 'own215', 'own215pipe'              # PIPE_WHO: OWN-215's model, the step-0 pipeline only
WHO = (REF, ARM)
SD, CAPS, ROWS = ev65.SD, ev65.CAPS, ev65.ROWS['cp2']
SEEDS = ev65.SEEDS['cp2']
SHARDS, JOB = 6, 'm168-cp1-20261218'
PIPE = {'s5e': 187550}
IDENT, IDENT_CAND = ('s3h', 187420), 'm165_own215_of_48600'         # a committed OWN-215 episode of M165's CP1
SCAN_BLOCKS, LANE_B = ((187550, 187559), (182416, 182495)), (180000, 189999)
USED = [(180000, 182415), (183000, 187549), (187980, 188455)]
CHECKS_LIMIT = 100_000                                              # worst 20,015 + 2 x 30,015
BUDGET, TOTAL_HARD_STOP = 14_000_000, 14_000_000
CP1_REPLAYS = sum(CAPS[g] + 15 for g in ROWS)
CP1_D, CP1_R, CP1_FALS_D, CP1_FALS_R = 18, Fraction(105, 100), 2, Fraction(1)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


# ------------------------------------------------------------------ candidates and gates (tested)
def cand(p, who):
    return f'm168_{who}_of_{p}'


def parse(c):
    if c == IDENT_CAND:
        return 'ident', 48600
    for w in (ARM, PIPE_WHO):
        if c.startswith(f'm168_{w}_of_') and int(c.split('_')[-1]) in PARENTS:
            return w, int(c.split('_')[-1])
    raise ValueError(f'not an M168 candidate: {c}')


def model_path(c):
    w, p = parse(c)
    return (tr.chain_dir(p) if w == ARM else tr.CTRL_DIR[p]) / 'cp1_model_phase215.pt'


def training_passed():
    f = OUT_DIR / 'train' / 'train.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def own_training_passed():
    return json.loads((M165_OUT / 'train' / 'train.json').read_text()).get('pass') is True


def committed_model_sha(c):
    """file == state == runner manifest, and the task's passing training report."""
    h = m149._gated_sha(model_path(c), 215)
    if h is None or fec.sha256(model_path(c)) != h:
        return None
    return h if (training_passed if parse(c)[0] == ARM else own_training_passed)() else None


def seed_allowed(c, g, seed, mode, events=None):
    w, p = parse(c)
    s = int(seed)
    if s in ev.SEALED or g not in SD:
        return False
    if mode == 'identity':
        return w == 'ident' and (g, s) == IDENT
    if mode == 'pipeline':
        return w == PIPE_WHO and p == ev.P0 and PIPE.get(g) == s
    return mode == 'run' and w == ARM and s in SEEDS.get(g, ()) and ev.prereg_id(ev._events() if events is None else events) is not None


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_B, USED, TASK_ID, ev._events()) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


def bind():
    """M168's names on the pinned M163 module, then its own bind() onto M153's (as M165 does). Every function of the child reads these globals."""
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK='M168 CP1', AMEND_A_MARK='M168 Amendment A', OUT_DIR=OUT_DIR, ARM=ARM, REF=REF, WHO=WHO,
                     SWEPT=(ARM, REF, PIPE_WHO, 'ident'), ME=ME, cand=cand, parse=parse, model_path=model_path, committed_model_sha=committed_model_sha,
                     training_passed=training_passed, seed_allowed=seed_allowed).items():
        if not hasattr(ev63, k):
            raise SystemExit(f'm163_both_eval has no {k}')
        setattr(ev63, k, v)
    ev63.bind()


bind()


# ------------------------------------------------------------------ pure rule, queue and budget (tested)
def cp1_rule(v, c, all_genuine):
    m = ev65.measures(v, c, ROWS, ARM, REF)
    o = 'INTEGRITY_STOP' if not all_genuine else 'FALSIFIED' if m['D'] <= CP1_FALS_D or m['R'] < CP1_FALS_R else \
        'PASS' if m['D'] >= CP1_D and m['R'] >= CP1_R else 'BORDERLINE'
    return {**m, 'verdict': o, 'all_clears_genuine': bool(all_genuine), 'thresholds': {'D': CP1_D, 'R': CP1_R, 'falsified': 'D <= 2 or R < 1.00'}}


def run_specs():
    """Seed-major [(row, cand, stage, diff, seed, dev, worst)]; the order rotates with the seed index."""
    per = [(g, p) for p in PARENTS for g in ROWS]
    return [(g, cand(p, ARM), *SD[g], SEEDS[g][i], False, CAPS[g] + 15) for i in range(16) for g, p in (per[(7 * i + k) % len(per)] for k in range(len(per)))]


def shard_worst(i):
    return sum(s[-1] for s in fec.shard_of(run_specs(), i, SHARDS))


def shard_stops(used):
    """Per-shard stop = min(its own worst case, its equal share of what is left below the hard stop after the replay reserve)."""
    share = (TOTAL_HARD_STOP - int(used) - CP1_REPLAYS) // SHARDS
    stops = {i: min(shard_worst(i), share) for i in range(SHARDS)}
    return {'ok': share > 0, 'stops': stops, 'used': int(used), 'reserve': CP1_REPLAYS, 'total_if_all_stop': int(used) + sum(stops.values()) + CP1_REPLAYS}


def cmd_runner(a):
    if ev.prereg_id(ev._events()) is None or not tr.checks_passed() or not training_passed():
        sys.exit('M168 CP1 needs its preregistration, passing step-0 checks and the passing training report')
    if any(committed_model_sha(cand(p, ARM)) is None for p in PARENTS):
        sys.exit('model not committed')
    if int(a.hard_stop) > shard_worst(a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, ev.shim(), fec.shard_of(run_specs(), a.shard, SHARDS), 'cp1', int(a.shard), arm='learned')


# ------------------------------------------------------------------ worker side
def own_sha(p):
    h = m149._gated_sha(tr.CTRL_DIR[p] / 'cp1_model_phase215.pt', 215)
    return h if own_training_passed() else None


def load(out_dir=OUT_DIR, m165=M165_OUT):
    """{(row, who, lineage, seed): episode}; every episode of the design must be there with the committed model, cap and inputs."""
    out = {}
    for g in ROWS:
        for p in PARENTS:
            for w, root, cp, c, h in ((ARM, out_dir, 'cp1', cand(p, ARM), committed_model_sha(cand(p, ARM))), (REF, m165, 'cp2', f'm165_own215_of_{p}', own_sha(p))):
                for s in SEEDS[g]:
                    f = pathlib.Path(root) / cp / g / c / 'learned' / f'{s}.json'
                    if not f.exists():
                        raise SystemExit(f'INCOMPLETE: {f} missing')
                    e = json.loads(f.read_text())
                    if h is None or (e['cand'], e['row'], e['seed'], e['cap'], e['model_sha256']) != (c, g, s, CAPS[g], h) or e.get('swept_inputs') is None:
                        raise SystemExit(f'episode record mismatch {f}')
                    out[(g, w, p, s)] = dict(e, prefix=str(f)[:-5])
    return out


def compute(replays=None, out_dir=OUT_DIR, m165=M165_OUT):
    eps, ks = load(out_dir, m165), [(p, i) for p in PARENTS for i in range(16)]
    at = lambda g, w, p, i: eps[(g, w, p, SEEDS[g][i])]             # noqa: E731
    v = {g: {w: [at(g, w, p, i)['value'] for p, i in ks] for w in WHO} for g in ROWS}
    won = {g: {w: {(p, i): at(g, w, p, i)['cleared'] and at(g, w, p, i)['genuine'] for p, i in ks} for w in WHO} for g in ROWS}
    r = cp1_rule(v, {g: {w: sum(won[g][w].values()) for w in WHO} for g in ROWS}, all(e['genuine'] for e in eps.values() if e['cleared']))

    def sub(w, g=None, p=None):
        return [e for k, e in eps.items() if k[1] == w and g in (None, k[0]) and p in (None, k[2])]
    r.update(task=TASK_ID, checkpoint='CP1', episodes=len(eps), decisions_played_here=sum(e['decisions'] for e in sub(ARM)), replays=replays,
             paired={g: ev.paired(won[g][ARM], won[g][REF]) for g in ROWS},
             clears_by_lineage={g: {w: {str(p): sum(won[g][w][(p, i)] for i in range(16)) for p in PARENTS} for w in WHO} for g in ROWS},
             recall={w: ev.recall([e['window_anatomy'] for e in sub(w)]) for w in WHO}, hit_rates={w: ev63.hit_rates(sub(w)) for w in WHO},
             hit_rates_by_row={g: {w: ev63.hit_rates(sub(w, g)) for w in WHO} for g in ROWS},
             alarms={w: ev65.alarm_table(sub(w)) for w in WHO}, alarms_by_row={g: {w: ev65.alarm_table(sub(w, g)) for w in WHO} for g in ROWS},
             description={g: {w: ev.describe(sub(w, g)) for w in WHO} for g in ROWS},
             description_by_lineage={str(p): {w: ev.describe(sub(w, p=p)) for w in WHO} for p in PARENTS},
             not_genuine=[list(k) for k, e in eps.items() if e['cleared'] and not e['genuine']])
    return r, eps


def cmd_collect(a):
    fec.collect_outputs(RESULTS / JOB, 'cp1', OUT_DIR / 'cp1')
    _, eps = compute()
    reps = {}
    for g in ROWS:                                                  # lowest-seed ARM clear of each row
        k = sorted((s, p) for (gg, w, p, s), e in eps.items() if gg == g and w == ARM and e['cleared'] and e['genuine'])
        if k:
            ev.EPW = CAPS[g] + 15
            reps[g] = ev.replay(a.library, a.resource_path, eps[(g, ARM, k[0][1], k[0][0])]['prefix'], OUT_DIR / 'replays' / g)
    _wj(OUT_DIR / 'replays.json', reps)
    r, _ = compute(reps)
    _wj(OUT_DIR / 'cp1.json', ev.jsonable(r))
    print(json.dumps(ev.jsonable({k: r.get(k) for k in ('verdict', 'D', 'R', 'recall', 'per_row', 'paired', 'clears_by_lineage', 'alarms', 'hit_rates', 'not_genuine',
                                                       'decisions_played_here')}), indent=1))
    return 0


def cmd_recompute(a):
    same = ev.jsonable(compute(json.loads((OUT_DIR / 'replays.json').read_text()))[0]) == json.loads((OUT_DIR / 'cp1.json').read_text())
    print(json.dumps({'recompute_equal': same}))
    return 0 if same else 1


def step0_pass(rec):
    p, i = rec.get('pipeline') or {}, rec.get('identity') or {}
    return bool(not rec['errors'] and rec['seed_scan']['free'] and all(rec['models'].values()) and bool(i)
                and all(i.get(x) is True for x in ('report_equal', 'rows_ok', 'record_equal')) and p.get('independent_checked') == p.get('decisions', -2) + 1
                and p.get('independent_mismatches') == 0 and p.get('cap') == CAPS['s5e'] and (rec.get('replay') or {}).get('pass') is True)


def cmd_step0(a):
    out, work = OUT_DIR / 'checks' / 'eval', pathlib.Path(a.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec = {'task': TASK_ID, 'part': 'eval', 'driver_sha256': fec.sha256(__file__), 'training_driver_sha256': fec.sha256(tr.__file__), 'library_sha256': fec.sha256(a.library),
           'm165_own_eval_sha256': PIN_EV65, 'seed_scan': seed_scan(), 'models': {cand(p, PIPE_WHO): committed_model_sha(cand(p, PIPE_WHO)) for p in PARENTS}}
    if not rec['seed_scan']['free']:
        _wj(out / 'checks.json', rec)
        sys.exit(json.dumps(rec['seed_scan'], indent=1))
    sh = {m: ev.shim(m) for m in ('identity', 'pipeline')}
    k = fec.Checks(sh['identity'], out / 'budget.json', CHECKS_LIMIT)

    def identity():
        g, s = IDENT
        pre, th = work / 'identity' / g / str(s), M165_OUT / 'cp1' / g / IDENT_CAND / 'learned' / str(s)
        k.run('identity', ev.episode_cmd(a.library, a.resource_path, IDENT_CAND, g, s, pre, 'identity'), pre, CAPS[g] + 15)
        m, t = (json.loads(pathlib.Path(f'{x}.json').read_text()) for x in (pre, th))
        # the runner's CPU vendor may differ: then the logged P(Bomb) alone may differ in its last decimal (M163's rule)
        rec['identity'] = {'episode': str(th.relative_to(HERE)), 'decisions': m['decisions'], 'report_equal': m['report'] == t['report'],
                           **ev63.same_rows(read_gz(f'{pre}.tti.jsonl.gz'), read_gz(f'{th}.tti.jsonl.gz'), False),
                           'record_equal': all(m[x] == t[x] for x in t if x not in ('task', 'p_bomb_window'))}

    def pipeline():
        (g, s), = PIPE.items()
        pr = out / 'pipeline' / g / str(s)
        k.run('pipeline', ev.episode_cmd(a.library, a.resource_path, cand(ev.P0, PIPE_WHO), g, s, pr, 'pipeline'), pr, CAPS[g] + 15)
        e = json.loads(pathlib.Path(f'{pr}.json').read_text())
        w = e['swept_inputs']
        rec['pipeline'] = {'row': g, 'seed': s, 'cap': e['cap'], 'cleared': e['cleared'], 'genuine': e['genuine'], 'decisions': e['decisions'],
                           'deaths': int(e['report']['deaths']), 'killers': e['killers'], 'independent_checked': w['calls'] if w['independent'] else 0,
                           'independent_mismatches': w['independent_mismatches'], 'alarms': ev65.alarm_table([dict(e, prefix=str(pr))])}
        rp = out / 'pipeline' / g / f'{s}_replay'
        k.run('replay', ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pr), '--out-prefix', str(rp)], rp, CAPS[g] + 15)
        rec['replay'] = json.loads(pathlib.Path(f'{rp}.json').read_text())
    errs = sh['pipeline'].pool_run([identity, pipeline], a.nproc)
    rec['errors'] = [str(e) for e in errs]
    rec['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    rec['pass'] = step0_pass(rec)
    _wj(out / 'checks.json', rec)
    print(json.dumps({x: rec.get(x) for x in ('pass', 'identity', 'pipeline', 'replay', 'errors', 'decisions')}, indent=1))
    return 0 if rec['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return ev63.cmd_episode(argv)
    if argv and argv[0] == 'replay':
        return ev63.cmd_replay(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('m168-cp1')
    for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s.add_argument('--label-procs', type=int, default=1)
    s.add_argument('--shard', type=int, required=True)
    s.add_argument('--hard-stop', type=int, required=True)
    for name in ('step0', 'collect', 'recompute', 'shard-stops', 'seed-scan'):
        s = sub.add_parser(name)
        if name in ('step0', 'collect'):
            s.add_argument('--library', required=True)
            s.add_argument('--resource-path', required=True)
            s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        if name == 'step0':
            s.add_argument('--work-dir', required=True)
        if name == 'shard-stops':
            s.add_argument('--used', type=int, required=True)
    a = ap.parse_args(argv)
    if a.mode == 'm168-cp1':
        return cmd_runner(a)
    if a.mode in ('shard-stops', 'seed-scan'):
        print(json.dumps(shard_stops(a.used) if a.mode == 'shard-stops' else seed_scan(), indent=1))
        return 0
    return {'step0': cmd_step0, 'collect': cmd_collect, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
