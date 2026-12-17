#!/usr/bin/env python3
"""M165 (LONG, lane B): learned-only evaluation of OWN-215 against DBS-215 -- EVALUATION driver (training: m165_own_moves.py).

Brief claude/taisei-rsi-worker-brief-20261217-e.md, lane B 1 (supervisor Cycle 118).
Child = M163's evaluation child, unchanged (pinned m163_both_eval.py 7f373173..., through it M153's learned-only child: policy argmax, native wall mask, skill
head unforced under the native skill mask, no shield, no rule; swept contact test in the 18 time-to-impact inputs; read-only killer record), with M165's names,
gates and criteria rebound. Rows, seeds and caps are M163's own objects.
ARMS  ARM = OWN-215 (m165_own_moves.py); REF = DBS-215 (M163's ARM, its committed CP1 / CP2 episodes); PAR = DBT-179 (M163's CP2 episodes; separate claim only).
      If M163 stops before a checkpoint, REF (and PAR on CP2) are played here (`--who ref`), opened by a ledger event whose intervention starts with REF_MARK + CP1 / CP2.
CRITERIA (brief, verbatim in substance). Value = cap if cleared else alive frames; D = ARM - REF genuine clears; R = mean over the rows of the mean-value ratio.
  CP1 (S2H, S3N, S3H; 144 pairs): PASS (self-continue) iff D >= +10 AND R >= 1.04 AND every clear genuine. FALSIFIED (final) iff D <= 0 OR R < 1.00.
  Else stop, wake the supervisor.
  CP2 = final (S3N, S3H, S4N, S4H, S5E; 240 pairs): SUPPORTED iff D >= +16 AND R >= 1.04 AND every clear genuine AND the lowest-seed ARM clear of each row with
  a clear replays digest-equal. FALSIFIED iff D <= +2 OR R < 1.00. Else INDETERMINATE.
  Separate claim "best learned-only policy": ARM v DBT-179 on the CP2 pairs, D >= +20 AND R >= 1.05 (every clear genuine).
MECHANISM (report): the alarm table (supervisor's definition, reproduced exactly on M153's committed CP2 by a test): alarm = S30F reason `override` (code 2 in the
tti rows) for the action played; per hit at decision k: any alarm in the rows k-29..k / alarm in row k / no reason other than `safe` in the rows k-29..k.
Modes: episode / replay (children), step0, m165-cp1 / m165-cp2 (runner entries, --who own | ref, --shard), shard-stops, seed-scan, collect, recompute.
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
PIN_EV63 = '7f37317376c6b6ae28421bc75bdfc6ac0e22ff8338c518a79ce130ddbe8c5290'
if hashlib.sha256((HERE / 'm163_both_eval.py').read_bytes()).hexdigest() != PIN_EV63:
    raise SystemExit('M165: the pinned m163_both_eval.py differs')
import m163_both_eval as ev63  # noqa: E402  (pinned; its names are rebound below)
import m165_own_moves as tr  # noqa: E402

ev, fec, m149, read_gz, _wj = ev63.ev, ev63.fec, ev63.m149, ev63.read_gz, ev63._wj
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK, REF_MARK = 'M165', tr.PREREG_MARK, 'M165 CP1', 'M165 Amendment A', 'M165 REF played here'
OUT_DIR, M163_OUT, RESULTS, PARENTS = tr.OUT_DIR, tr.M163_OUT, tr.RESULTS, tr.PARENTS
ARM, REF, PAR, PIPE_WHO = 'own215', 'dbs215', 'dbt179', 'dbt179swept'
WHO = (PAR, REF, ARM)
SD, CAPS, ROWS, SEEDS = ev63.SD, ev63.CAPS, ev63.ROWS, ev63.SEEDS
COMPARED = {'cp1': (REF, ARM), 'cp2': (PAR, REF, ARM)}
PLAYED = {('cp1', 'own'): (ARM,), ('cp2', 'own'): (ARM,), ('cp1', 'ref'): (REF,), ('cp2', 'ref'): (PAR, REF)}
SHARDS = {('cp1', 'own'): 6, ('cp2', 'own'): 6, ('cp1', 'ref'): 6, ('cp2', 'ref'): 12}
JOBS = {('cp1', 'own'): 'm165-cp1-20261217', ('cp2', 'own'): 'm165-cp2-20261217', ('cp1', 'ref'): 'm165-cp1-ref-20261217', ('cp2', 'ref'): 'm165-cp2-ref-20261217'}
PIPE = {'s5e': 187530}
IDENT, IDENT_CAND = ('s4h', 178896), 'm163_dbt179swept_of_48600'    # M163's committed step-0 pipeline, reproduced through this driver
SCAN_BLOCK, LANE_B = (187530, 187539), (180000, 189999)
USED = [(180000, 181999), (183000, 187529), (187980, 188455)]
CHECKS_LIMIT = 100_000                                              # worst 20,015 + 2 x 30,015
BUDGET, TOTAL_HARD_STOP = 13_000_000, 15_000_000
CP2_REPLAYS = sum(CAPS[g] + 15 for g in ROWS['cp2'])
CP1_D, CP1_R, CP1_FALS_D, CP1_FALS_R = 10, Fraction(104, 100), 0, Fraction(1)
CP2_D, CP2_R, CP2_FALS_D, CP2_FALS_R = 16, Fraction(104, 100), 2, Fraction(1)
BEST_D, BEST_R = 20, Fraction(105, 100)
SAFE, OVERRIDE, ALARM_WINDOW = 0, 2, 30
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_M163_TRAINED = ev63.training_passed


# ------------------------------------------------------------------ candidates and gates (tested)
def cand(p, who):
    return f'm165_{who}_of_{p}'


def parse(c):
    if c == IDENT_CAND:
        return 'ident', 48600
    for w in WHO + (PIPE_WHO,):
        if c.startswith(f'm165_{w}_of_') and int(c.split('_')[-1]) in PARENTS:
            return w, int(c.split('_')[-1])
    raise ValueError(f'not an M165 candidate: {c}')


def model_path(c):
    w, p = parse(c)
    if w in (ARM, REF):
        return (tr.chain_dir(p) if w == ARM else tr.CTRL_DIR[p]) / 'cp1_model_phase215.pt'
    return tr.m163.dbt_dir(p) / 'cp1_model_phase179.pt'


def training_passed():
    f = OUT_DIR / 'train' / 'train.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def committed_model_sha(c):
    """file == state == runner manifest; DBT-179 also == the pinned sha; OWN-215 / DBS-215 also need their task's passing training report."""
    w, p = parse(c)
    h = m149._gated_sha(model_path(c), 215 if w in (ARM, REF) else 179)
    if h is None or fec.sha256(model_path(c)) != h or (w not in (ARM, REF) and h != tr.m163.DBT_SHA[p]):
        return None
    ok = {ARM: training_passed, REF: _M163_TRAINED}.get(w, lambda: True)()
    return h if ok else None


def ref_open(events, cp):
    """REF (and PAR) of this checkpoint are played here: a ledger event 'M165 REF played here CP1 ...' / '... CP2 ...' says so."""
    return any(str(e.get('intervention', '')).startswith(f'{REF_MARK} {cp.upper()}') for e in events)


def seed_allowed(c, g, seed, mode, events=None):
    w, p = parse(c)
    s = int(seed)
    if s in ev.SEALED or g not in SD:
        return False
    if mode == 'identity':
        return w == 'ident' and (g, s) == IDENT
    if mode == 'pipeline':
        return w == PIPE_WHO and p == ev.P0 and PIPE.get(g) == s
    if mode != 'run' or w not in WHO:
        return False
    evs = ev._events() if events is None else events
    cp = 'cp1' if s in SEEDS['cp1'].get(g, ()) else 'cp2' if s in SEEDS['cp2'].get(g, ()) else None
    if ev.prereg_id(evs) is None or cp is None or w not in COMPARED[cp] or (w != ARM and not ref_open(evs, cp)):
        return False
    return cp == 'cp1' or ev.cp2_open(evs)


def seed_scan():
    return fec.seed_scan(SCAN_BLOCK, LANE_B, USED, TASK_ID, ev._events())


def bind():
    """M165's names on the pinned M163 module, then its own bind() onto M153's. Every function of the child reads these globals."""
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR, ARM=ARM, REF=REF, WHO=WHO,
                     SWEPT=(ARM, REF, PIPE_WHO, 'ident'), ME=ME, cand=cand, parse=parse, model_path=model_path, committed_model_sha=committed_model_sha,
                     training_passed=training_passed, seed_allowed=seed_allowed).items():
        if not hasattr(ev63, k):
            raise SystemExit(f'm163_both_eval has no {k}')
        setattr(ev63, k, v)
    ev63.bind()


bind()


# ------------------------------------------------------------------ pure rules (tested)
def measures(v, c, rows, arm=ARM, ref=REF):
    per = {g: {'clears': {w: int(c[g][w]) for w in (ref, arm)}, 'D': int(c[g][arm]) - int(c[g][ref]), 'pairs': len(v[g][arm]),
               'mean_value': {w: float(fec.mean(v[g][w])) for w in (ref, arm)}, 'ratio': fec.mean(v[g][arm]) / fec.mean(v[g][ref])} for g in rows}
    return {'D': sum(x['D'] for x in per.values()), 'R': fec.mean(x['ratio'] for x in per.values()), 'per_row': per}


def cp1_rule(v, c, all_genuine, rows=ROWS['cp1']):
    m = measures(v, c, rows)
    o = 'INTEGRITY_STOP' if not all_genuine else 'FALSIFIED' if m['D'] <= CP1_FALS_D or m['R'] < CP1_FALS_R else \
        'PASS' if m['D'] >= CP1_D and m['R'] >= CP1_R else 'BORDERLINE'
    return {**m, 'verdict': o, 'self_continue': o == 'PASS', 'all_clears_genuine': bool(all_genuine),
            'thresholds': {'D': CP1_D, 'R': CP1_R, 'falsified': 'D <= 0 or R < 1.00'}}


def cp2_rule(v, c, all_genuine, replays_ok, rows=ROWS['cp2']):
    m, b = measures(v, c, rows), measures(v, c, rows, ref=PAR)
    cond = {'D': m['D'] >= CP2_D, 'R': m['R'] >= CP2_R, 'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= CP2_FALS_D or m['R'] < CP2_FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    best = {**b, 'claim_holds': bool(b['D'] >= BEST_D and b['R'] >= BEST_R and all_genuine), 'thresholds': {'D': BEST_D, 'R': BEST_R}}
    return {**m, 'conditions': cond, 'verdict': o, 'best_learned_only_v_dbt179': best,
            'thresholds': {'D': CP2_D, 'R': CP2_R, 'falsified': 'D <= 2 or R < 1.00'}}


def alarm_counts(hits, reasons):
    """Pure. One episode: hits = decisions of the hits, reasons = S30F code of every decision (for the action played)."""
    w = [reasons[max(0, k - ALARM_WINDOW + 1):k + 1] for k in hits]
    return {'hits': len(hits), 'alarm_in_last_30': sum(1 for x in w if OVERRIDE in x), 'alarm_at_the_hit': sum(1 for x in w if x[-1] == OVERRIDE),
            'no_alarm_in_30': sum(1 for x in w if not any(x)), 'override_decisions': sum(1 for r in reasons if r == OVERRIDE), 'decisions': len(reasons)}


def alarm_table(eps):
    """The supervisor's table (brief) over loaded episodes: read from the committed tti rows."""
    t = {k: 0 for k in ('hits', 'alarm_in_last_30', 'alarm_at_the_hit', 'no_alarm_in_30', 'override_decisions', 'decisions')}
    for e in eps:
        x = alarm_counts([h['decision'] for h in e['window_anatomy']], [r[3] for r in read_gz(f"{e['prefix']}.tti.jsonl.gz")])
        t = {k: t[k] + x[k] for k in t}
    al = sum(int(e['report']['alive_frames']) for e in eps)
    return dict(t, alive=al, share_alarm_in_last_30=t['alarm_in_last_30'] / t['hits'] if t['hits'] else None, overrides_per_1000_alive=1000 * t['override_decisions'] / al)


# ------------------------------------------------------------------ queue and budget (tested)
def run_specs(cp, who='own'):
    """Seed-major [(row, cand, stage, diff, seed, dev, worst)]; the order rotates with the seed index."""
    per = [(g, w, p) for p in PARENTS for g in ROWS[cp] for w in PLAYED[(cp, who)]]
    out = []
    for i in range(16):
        for k in range(len(per)):
            g, w, p = per[(7 * i + k) % len(per)]
            out.append((g, cand(p, w), *SD[g], SEEDS[cp][g][i], False, CAPS[g] + 15))
    return out


def shard_worst(cp, i, who='own'):
    return sum(s[-1] for s in fec.shard_of(run_specs(cp, who), i, SHARDS[(cp, who)]))


def shard_stops(cp, used, who='own'):
    """Per-shard stop = min(its own worst case, its equal share of what is left below the hard stop after the CP2 replay reserve)."""
    n, reserve = SHARDS[(cp, who)], CP2_REPLAYS if cp == 'cp2' else 0
    share = (TOTAL_HARD_STOP - int(used) - reserve) // n
    stops = {i: min(shard_worst(cp, i, who), share) for i in range(n)}
    return {'ok': share > 0, 'stops': stops, 'used': int(used), 'reserve': reserve, 'total_if_all_stop': int(used) + sum(stops.values()) + reserve}


def cmd_runner(a, cp):
    evs = ev._events()
    if ev.prereg_id(evs) is None or not tr.checks_passed():
        sys.exit('M165 needs its preregistration and passing step-0 checks')
    if cp == 'cp2' and not ev.cp2_open(evs):
        sys.exit('M165 CP2 needs an unambiguous M165 CP1 event (or Amendment A)')
    if a.who == 'ref' and not ref_open(evs, cp):
        sys.exit('REF is played here only after a ledger event opens it')
    if any(committed_model_sha(cand(p, w)) is None for p in PARENTS for w in PLAYED[(cp, a.who)]):
        sys.exit('model not committed or its training report missing')
    if int(a.hard_stop) > shard_worst(cp, a.shard, a.who):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, ev.shim(), fec.shard_of(run_specs(cp, a.who), a.shard, SHARDS[(cp, a.who)]), cp, int(a.shard), arm='learned')


# ------------------------------------------------------------------ worker side
def episode_file(cp, w, g, p, s, here, out_dir=OUT_DIR, m163=M163_OUT):
    root, c = (out_dir, cand(p, w)) if w == ARM or here else (m163, f'm163_{w}_of_{p}')
    return pathlib.Path(root) / cp / g / c / 'learned' / f'{s}.json', c


def load(cp, here, out_dir=OUT_DIR, m163=M163_OUT):
    """{(row, who, lineage, seed): episode}; every episode of the design must be there with the committed model, cap and inputs."""
    out = {}
    for g in ROWS[cp]:
        for w in COMPARED[cp]:
            for p in PARENTS:
                h = committed_model_sha(cand(p, w))
                for s in SEEDS[cp][g]:
                    f, c = episode_file(cp, w, g, p, s, here, out_dir, m163)
                    if not f.exists():
                        raise SystemExit(f'INCOMPLETE: {f} missing')
                    e = json.loads(f.read_text())
                    if h is None or (e['cand'], e['row'], e['seed'], e['cap'], e['model_sha256']) != (c, g, s, CAPS[g], h) or (
                            e.get('swept_inputs') is not None) != (w != PAR):
                        raise SystemExit(f'episode record mismatch {f}')
                    out[(g, w, p, s)] = dict(e, prefix=str(f)[:-5])
    return out


def compute(cp, replays=None, here=None, out_dir=OUT_DIR, m163=M163_OUT):
    here = ref_open(ev._events(), cp) if here is None else here
    eps, rows, who = load(cp, here, out_dir, m163), ROWS[cp], COMPARED[cp]
    ks = [(p, i) for p in PARENTS for i in range(16)]

    def won1(g, w, p, i):
        e = eps[(g, w, p, SEEDS[cp][g][i])]
        return e['cleared'] and e['genuine']
    v = {g: {w: [eps[(g, w, p, SEEDS[cp][g][i])]['value'] for p, i in ks] for w in who} for g in rows}
    won = {g: {w: {(p, i): won1(g, w, p, i) for p, i in ks} for w in who} for g in rows}
    c = {g: {w: sum(won[g][w].values()) for w in who} for g in rows}
    gen = all(e['genuine'] for e in eps.values() if e['cleared'])
    r = cp1_rule(v, c, gen) if cp == 'cp1' else cp2_rule(v, c, gen, bool(replays is not None and all(x['pass'] for x in replays.values())))

    def sub(w, g=None, p=None):
        return [e for k, e in eps.items() if k[1] == w and g in (None, k[0]) and p in (None, k[2])]
    r.update(task=TASK_ID, checkpoint=cp.upper(), episodes=len(eps), ref_source='here' if here else 'M163',
             decisions_played_here=sum(e['decisions'] for e in eps.values() if e['task'] == TASK_ID),
             paired={g: ev.paired(won[g][ARM], won[g][REF]) for g in rows},
             clears_by_lineage={g: {w: {str(p): sum(won[g][w][(p, i)] for i in range(16)) for p in PARENTS} for w in who} for g in rows},
             recall={w: ev.recall([e['window_anatomy'] for e in sub(w)]) for w in who}, hit_rates={w: ev63.hit_rates(sub(w)) for w in who},
             hit_rates_by_row={g: {w: ev63.hit_rates(sub(w, g)) for w in who} for g in rows},
             alarms={w: alarm_table(sub(w)) for w in who}, alarms_by_row={g: {w: alarm_table(sub(w, g)) for w in who} for g in rows},
             description={g: {w: ev.describe(sub(w, g)) for w in who} for g in rows},
             description_by_lineage={str(p): {w: ev.describe(sub(w, p=p)) for w in who} for p in PARENTS},
             not_genuine=[list(k) for k, e in eps.items() if e['cleared'] and not e['genuine']])
    return r, eps


def lowest_clears(eps, rows=ROWS['cp2']):
    out = {}
    for g in rows:
        k = sorted((s, p) for (gg, w, p, s), e in eps.items() if gg == g and w == ARM and e['cleared'] and e['genuine'])
        if k:
            out[g] = eps[(g, ARM, k[0][1], k[0][0])]['prefix']
    return out


def cmd_collect(a):
    cp, reps = a.cp, None
    for who in ('own', 'ref') if ref_open(ev._events(), cp) else ('own',):
        fec.collect_outputs(RESULTS / JOBS[(cp, who)], cp, OUT_DIR / cp)
        b = OUT_DIR / cp / 'budget.json'
        b.rename(b.with_name(f'budget_{who}.json'))
    _, eps = compute(cp)
    if cp == 'cp2':
        reps = {}
        for g, pre in lowest_clears(eps).items():
            ev.EPW = CAPS[g] + 15                                   # the charge of a failed replay
            reps[g] = ev.replay(a.library, a.resource_path, pre, OUT_DIR / 'replays' / g)
        _wj(OUT_DIR / 'replays.json', reps)
    r, _ = compute(cp, reps)
    _wj(OUT_DIR / f'{cp}.json', ev.jsonable(r))
    print(json.dumps(ev.jsonable({k: r.get(k) for k in ('verdict', 'D', 'R', 'recall', 'per_row', 'paired', 'clears_by_lineage', 'best_learned_only_v_dbt179', 'alarms',
                                                       'hit_rates', 'not_genuine', 'decisions_played_here')}), indent=1))
    return 0


def cmd_recompute(a):
    reps = json.loads((OUT_DIR / 'replays.json').read_text()) if a.cp == 'cp2' else None
    same = ev.jsonable(compute(a.cp, reps)[0]) == json.loads((OUT_DIR / f'{a.cp}.json').read_text())
    print(json.dumps({'recompute_equal': same}))
    return 0 if same else 1


def step0_pass(rec):
    p, i = rec.get('pipeline') or {}, rec.get('identity') or {}
    return bool(not rec['errors'] and rec['seed_scan']['free'] and all(rec['models'].values()) and bool(i)
                and all(i.get(x) is True for x in ('report_equal', 'rows_equal', 'record_equal')) and p.get('independent_checked') == p.get('decisions', -2) + 1
                and p.get('independent_mismatches') == 0 and p.get('cap') == CAPS['s5e'] and (rec.get('replay') or {}).get('pass') is True)


def cmd_step0(a):
    out, work = OUT_DIR / 'checks' / 'eval', pathlib.Path(a.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec = {'task': TASK_ID, 'part': 'eval', 'driver_sha256': fec.sha256(__file__), 'training_driver_sha256': fec.sha256(tr.__file__), 'library_sha256': fec.sha256(a.library),
           'm163_both_eval_sha256': PIN_EV63, 'm153_learned_eval_sha256': ev63.PIN_EV, 'seed_scan': seed_scan(),
           'models': {cand(p, PAR): committed_model_sha(cand(p, PAR)) for p in PARENTS}}
    if not rec['seed_scan']['free']:
        _wj(out / 'checks.json', rec)
        sys.exit(json.dumps(rec['seed_scan'], indent=1))
    sh = {m: ev.shim(m) for m in ('identity', 'pipeline')}
    k = fec.Checks(sh['identity'], out / 'budget.json', CHECKS_LIMIT)

    def identity():
        g, s = IDENT
        pre, th = work / 'identity' / g / str(s), M163_OUT / 'checks' / 'eval' / 'pipeline' / g / str(s)
        k.run('identity', ev.episode_cmd(a.library, a.resource_path, IDENT_CAND, g, s, pre, 'identity'), pre, CAPS[g] + 15)
        m, t = (json.loads(pathlib.Path(f'{x}.json').read_text()) for x in (pre, th))
        rec['identity'] = {'episode': str(th.relative_to(HERE)), 'decisions': m['decisions'], 'report_equal': m['report'] == t['report'],
                           'rows_equal': read_gz(f'{pre}.tti.jsonl.gz') == read_gz(f'{th}.tti.jsonl.gz'),
                           'record_equal': all(m[x] == t[x] for x in t if x not in ('task', 'swept_inputs')) and m['swept_inputs']['calls'] == t['swept_inputs']['calls']}

    def pipeline():
        (g, s), = PIPE.items()
        pr = out / 'pipeline' / g / str(s)
        k.run('pipeline', ev.episode_cmd(a.library, a.resource_path, cand(ev.P0, PIPE_WHO), g, s, pr, 'pipeline'), pr, CAPS[g] + 15)
        e = json.loads(pathlib.Path(f'{pr}.json').read_text())
        w = e['swept_inputs']
        rec['pipeline'] = {'row': g, 'seed': s, 'cap': e['cap'], 'cleared': e['cleared'], 'genuine': e['genuine'], 'decisions': e['decisions'],
                           'deaths': int(e['report']['deaths']), 'killers': e['killers'], 'independent_checked': w['calls'] if w['independent'] else 0,
                           'independent_mismatches': w['independent_mismatches'], 'alarms': alarm_table([dict(e, prefix=str(pr))])}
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
    for name in ('m165-cp1', 'm165-cp2'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--who', choices=['own', 'ref'], required=True)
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
        if name in ('collect', 'recompute', 'shard-stops'):
            s.add_argument('--cp', choices=['cp1', 'cp2'], required=True)
        if name == 'shard-stops':
            s.add_argument('--used', type=int, required=True)
            s.add_argument('--who', choices=['own', 'ref'], default='own')
    a = ap.parse_args(argv)
    if a.mode in ('m165-cp1', 'm165-cp2'):
        return cmd_runner(a, a.mode[-3:])
    if a.mode in ('shard-stops', 'seed-scan'):
        print(json.dumps(shard_stops(a.cp, a.used, a.who) if a.mode == 'shard-stops' else seed_scan(), indent=1))
        return 0
    return {'step0': cmd_step0, 'collect': cmd_collect, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
