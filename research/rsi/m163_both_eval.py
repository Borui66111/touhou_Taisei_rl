#!/usr/bin/env python3
"""M163 (LONG, lane A): learned-only evaluation of DBS-215 against DBT-179 -- EVALUATION driver (training: m163_teach_both.py).

Brief claude/taisei-rsi-worker-brief-20261217-c.md, lane A 1 (supervisor Cycle 116).
Child = M153's learned-only child (pinned m153_learned_eval.py 1ac35853...: policy argmax, native wall mask, skill head unforced under the native skill mask,
no shield, no rule) with M163's names, rows, caps and gates rebound, plus (i) for the ARM the swept contact test in the 18 time-to-impact inputs
(m157_swept_inputs.install_swept) and (ii) one read-only layer naming the killer of every hit (pinned m155_contact_check.py).
ARMS  ARM = DBS-215 (trained and played with swept inputs); REF = DBT-179 (M153's committed models, its OLD inputs). Two agents, not one factor.
ROWS  CP1: S2H 187120-135, S3N 187320-335, S3H 187420-435, cap 20,000 (144 pairs); only the ARM is played, REF = M153 CP2's committed episodes.
      CP2 = final, both arms on new seeds: S3N 175340-355, S3H 175360-375, S4N 175380-395, S4H 175400-415 (20,000), S5E 175420-435 (30,000) (240 pairs).
CRITERIA (brief, verbatim in substance). Value = cap if cleared else alive frames; D = ARM - REF genuine clears; R = mean over the rows of the mean-value ratio.
  CP1: PASS (self-continue) iff D >= +12 AND R >= 1.04 AND every clear genuine. FALSIFIED (final) iff D <= 0 OR R < 1.00. Else stop, wake the supervisor.
  CP2: SUPPORTED iff D >= +20 AND R >= 1.05 AND every clear genuine AND the lowest-seed ARM clear of each row with a clear replays digest-equal.
  FALSIFIED iff D <= +4 OR R < 1.01. Else INDETERMINATE. Separate claim, REF or ARM alone: first learned-only clears on S4N / S4H / S5E at >= 3 of 48.
Modes: episode / replay (children), step0, m163-cp1 / m163-cp2 (runner entries, --shard), shard-stops, collect, recompute.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import threading
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN_EV = '1ac358539665917edfd703724c5f0b46a850285b5b010421cce1eae65a122fa4'
if hashlib.sha256((HERE / 'm153_learned_eval.py').read_bytes()).hexdigest() != PIN_EV:
    raise SystemExit('M163: the pinned m153_learned_eval.py differs')
import m153_learned_eval as ev  # noqa: E402  (pinned; its names are rebound below)
import m163_teach_both as tr  # noqa: E402

fec, m149, m157, read_gz, _wj = ev.fec, tr.m149, tr.m157, ev.read_gz, ev._wj
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M163', tr.PREREG_MARK, 'M163 CP1', 'M163 Amendment A'
OUT_DIR, RESULTS, PARENTS = tr.OUT_DIR, tr.RESULTS, tr.PARENTS
ARM, REF, PIPE_WHO = 'dbs215', 'dbt179', 'dbt179swept'              # PIPE_WHO: DBT-179's weights with swept inputs, step-0 pipelines only
WHO = (REF, ARM)
SWEPT = (ARM, PIPE_WHO)
SD = {'s2h': (2, 3), 's3n': (3, 2), 's3h': (3, 3), 's4n': (4, 2), 's4h': (4, 3), 's5e': (5, 1)}
CAPS = {g: 30_000 if g == 's5e' else 20_000 for g in SD}
ROWS = {'cp1': ('s2h', 's3n', 's3h'), 'cp2': ('s3n', 's3h', 's4n', 's4h', 's5e')}
SEEDS = {'cp1': {g: list(range(b, b + 16)) for g, b in (('s2h', 187120), ('s3n', 187320), ('s3h', 187420))},
         'cp2': {g: list(range(b, b + 16)) for g, b in (('s3n', 175340), ('s3h', 175360), ('s4n', 175380), ('s4h', 175400), ('s5e', 175420))}}
PLAYED = {'cp1': (ARM,), 'cp2': WHO}
PIPE = {'s4h': 178896, 's5e': 178897}
SCAN_BLOCKS = ((175340, 175435), (178896, 178905))
LANE_A = (170000, 179999)
USED = [(175300, 175333), (175900, 175999), (176000, 178399), (178400, 178499), (178500, 178575), (178600, 178615), (178620, 178695), (178700, 178895)]
M153_OUT, IDENT = tr.m153.OUT_DIR, ('s3h', 187420)                  # REF's committed M153 CP2 episode of 48600, reproduced in step 0
IDENT_CAND = 'm153_dbt179_of_48600'
SHARDS = {'cp1': 6, 'cp2': 12}
JOBS = {'cp1': 'm163-cp1-20261217', 'cp2': 'm163-cp2-20261217'}
CHECKS_LIMIT = 130_000                                              # worst case; the plan is about 40,000
BUDGET, TOTAL_HARD_STOP = 12_500_000, 14_500_000
CP2_REPLAYS = sum(CAPS[g] + 15 for g in ROWS['cp2'])
CP1_D, CP1_R, CP1_FALS_D, CP1_FALS_R = 12, Fraction(104, 100), 0, Fraction(1)
CP2_D, CP2_R, CP2_FALS_D, CP2_FALS_R = 20, Fraction(105, 100), 4, Fraction(101, 100)
FIRST_ROWS, FIRST_CLEARS = ('s4n', 's4h', 's5e'), 3
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_ORIG = {k: getattr(ev, k) for k in ('assemble', 'install_window_recorder')}
_LOCK = threading.Lock()


# ------------------------------------------------------------------ candidates and gates (tested)
def cand(p, who):
    return f'm163_{who}_of_{p}'


def parse(c):
    if c == IDENT_CAND:
        return 'ident', 48600
    for w in WHO + (PIPE_WHO,):
        if c.startswith(f'm163_{w}_of_') and int(c.split('_')[-1]) in PARENTS:
            return w, int(c.split('_')[-1])
    raise ValueError(f'not an M163 candidate: {c}')


def model_path(c):
    w, p = parse(c)
    return tr.chain_dir(p) / 'cp1_model_phase215.pt' if w == ARM else tr.dbt_dir(p) / 'cp1_model_phase179.pt'


def training_passed():
    f = OUT_DIR / 'train' / 'train.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def committed_model_sha(c):
    """file == state == runner manifest; DBT-179 also == the pinned sha; DBS-215 also needs the passing training report."""
    w, p = parse(c)
    h = m149._gated_sha(model_path(c), 215 if w == ARM else 179)
    if h is None or fec.sha256(model_path(c)) != h or (w != ARM and h != tr.DBT_SHA[p]):
        return None
    return None if w == ARM and not training_passed() else h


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
    if ev.prereg_id(evs) is None:
        return False
    return (w in PLAYED['cp1'] and s in SEEDS['cp1'].get(g, ())) or (s in SEEDS['cp2'].get(g, ()) and ev.cp2_open(evs))


# ------------------------------------------------------------------ children
def install_killer_recorder(prefix):
    """Read-only: the killer of every hit from the native snapshots before and after the step (M157's layer)."""
    import m155_contact_check as cc
    from native_rl import torch_ppo
    rec = []

    class Killers(torch_ppo.TaiseiEnv):
        n = 0

        def step(self, action):
            before = self.prev
            out = super().step(action)
            after = self.prev
            if before[0].player.alive and not after[0].player.alive:
                rec.append([Killers.n, cc.killer(cc.projectile_contacts(before, after)[0], cc.body_contacts(before, after),
                                                 cc.laser_contacts(before, after))])
            Killers.n += 1
            return out

        def __exit__(self, *exc):
            s = m157._SW['rec']
            pathlib.Path(f'{prefix}.killers.json').write_text(json.dumps({'hits': rec, 'swept_inputs': None if s is None else {
                'calls': s.calls, 'independent': s.independent, 'independent_mismatches': s.brute_bad}}, sort_keys=True) + '\n')
            return super().__exit__(*exc)
    torch_ppo.TaiseiEnv = Killers


def install_recorders(prefix):
    _ORIG['install_window_recorder'](prefix)
    install_killer_recorder(prefix)


def assemble(prefix, c, g, seed, model_sha):
    """M153's record under the row's cap + the killers; fails closed unless the swept inputs answered every decision of a swept arm and none of REF's."""
    k, w = json.loads(pathlib.Path(f'{prefix}.killers.json').read_text()), parse(c)[0]
    with _LOCK:                                                     # the pinned function reads the module constant CAP
        ev.CAP = CAPS[g]
        try:
            e = _ORIG['assemble'](prefix, c, g, seed, model_sha)
        finally:
            ev.CAP = None
    s = k['swept_inputs']
    if (s is not None) != (w in SWEPT) or (s is not None and (s['calls'] != e['decisions'] + 1 or s['independent_mismatches'])) \
            or [h[0] for h in k['hits']] != [h['decision'] for h in e['window_anatomy']] or e['cap'] != CAPS[g]:
        pathlib.Path(f'{prefix}.json').unlink()
        raise RuntimeError(f'swept-input / killer record wrong: {s}')
    e.update(task=TASK_ID, killers=k['hits'], swept_inputs=s)
    pathlib.Path(f'{prefix}.json').write_text(json.dumps(e, sort_keys=True) + '\n')
    pathlib.Path(f'{prefix}.killers.json').unlink()
    return e


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_A, USED, TASK_ID, ev._events()) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


def bind():
    """M163's names on the pinned M153 evaluation module. CAP / EPW are unset here: every user sets the row's own value first (fail closed)."""
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR, ARM=ARM, REF=REF, WHO=WHO,
                     SD=SD, CAP=None, EPW=None, ME=ME, cand=cand, parse=parse, model_path=model_path, committed_model_sha=committed_model_sha,
                     training_passed=training_passed, seed_allowed=seed_allowed, assemble=assemble, install_window_recorder=install_recorders).items():
        if not hasattr(ev, k):
            raise SystemExit(f'm153_learned_eval has no {k}')
        setattr(ev, k, v)


bind()


def cmd_episode(argv):
    g, w = argv[argv.index('--row') + 1], parse(argv[argv.index('--cand') + 1])[0]
    ev.CAP, ev.EPW = CAPS[g], CAPS[g] + 15
    if w in SWEPT:
        m157.install_swept(independent=argv[argv.index('--set') + 1] == 'pipeline')
    return ev.cmd_episode(argv)


def cmd_replay(argv):
    cap = json.loads(pathlib.Path(argv[argv.index('--episode-prefix') + 1] + '.json').read_text())['cap']
    ev.CAP, ev.EPW = cap, cap + 15
    return ev.cmd_replay(argv)


# ------------------------------------------------------------------ pure rules (tested)
def measures(v, c, rows):
    per = {g: {'clears': {w: int(c[g][w]) for w in WHO}, 'D': int(c[g][ARM]) - int(c[g][REF]), 'pairs': len(v[g][ARM]),
               'mean_value': {w: float(fec.mean(v[g][w])) for w in WHO}, 'ratio': fec.mean(v[g][ARM]) / fec.mean(v[g][REF])} for g in rows}
    return {'D': sum(x['D'] for x in per.values()), 'R': fec.mean(x['ratio'] for x in per.values()), 'per_row': per}


def cp1_rule(v, c, all_genuine, rows=ROWS['cp1']):
    m = measures(v, c, rows)
    o = 'INTEGRITY_STOP' if not all_genuine else 'FALSIFIED' if m['D'] <= CP1_FALS_D or m['R'] < CP1_FALS_R else \
        'PASS' if m['D'] >= CP1_D and m['R'] >= CP1_R else 'BORDERLINE'
    return {**m, 'verdict': o, 'self_continue': o == 'PASS', 'all_clears_genuine': bool(all_genuine),
            'thresholds': {'D': CP1_D, 'R': CP1_R, 'falsified': 'D <= 0 or R < 1.00'}}


def cp2_rule(v, c, all_genuine, replays_ok, rows=ROWS['cp2']):
    m = measures(v, c, rows)
    cond = {'D': m['D'] >= CP2_D, 'R': m['R'] >= CP2_R, 'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= CP2_FALS_D or m['R'] < CP2_FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'conditions': cond, 'verdict': o, 'first_learned_only_clears': {g: {w: int(c[g][w]) >= FIRST_CLEARS for w in WHO} for g in FIRST_ROWS},
            'thresholds': {'D': CP2_D, 'R': CP2_R, 'falsified': 'D <= 4 or R < 1.01', 'first_clears': FIRST_CLEARS}}


def hit_rates(eps):
    """Hits per 1,000 alive decisions, in total and by killer (None where the committed episode carries no killer record)."""
    al, n, by = sum(int(e['report']['alive_frames']) for e in eps), sum(len(e['window_anatomy']) for e in eps), {}
    known = all('killers' in e for e in eps)
    for e in eps if known else []:
        for _, k in e['killers']:
            by[k] = by.get(k, 0) + 1
    return {'alive': al, 'hits': n, 'per_1000': 1000 * n / al, 'by_killer': {k: {'hits': x, 'per_1000': 1000 * x / al} for k, x in sorted(by.items())}
            if known else None}


# ------------------------------------------------------------------ queue and budget (tested)
def run_specs(cp):
    """Seed-major [(row, cand, stage, diff, seed, dev, worst)]; the order rotates with the seed index."""
    per = [(g, w, p) for p in PARENTS for g in ROWS[cp] for w in PLAYED[cp]]
    out = []
    for i in range(16):
        for k in range(len(per)):
            g, w, p = per[(7 * i + k) % len(per)]
            out.append((g, cand(p, w), *SD[g], SEEDS[cp][g][i], False, CAPS[g] + 15))
    return out


def shard_worst(cp, i):
    return sum(s[-1] for s in fec.shard_of(run_specs(cp), i, SHARDS[cp]))


def shard_stops(cp, used):
    """Per-shard stop = min(its own worst case, its equal share of what is left below the hard stop after the CP2 replay reserve)."""
    reserve = CP2_REPLAYS if cp == 'cp2' else 0
    share = (TOTAL_HARD_STOP - int(used) - reserve) // SHARDS[cp]
    stops = {i: min(shard_worst(cp, i), share) for i in range(SHARDS[cp])}
    return {'ok': share > 0, 'stops': stops, 'used': int(used), 'reserve': reserve, 'total_if_all_stop': int(used) + sum(stops.values()) + reserve}


def cmd_runner(a, cp):
    evs = ev._events()
    if ev.prereg_id(evs) is None or not tr.checks_passed() or not training_passed():
        sys.exit('M163 needs its preregistration, passing step-0 checks and the passing training report')
    if cp == 'cp2' and not ev.cp2_open(evs):
        sys.exit('M163 CP2 needs an unambiguous M163 CP1 event (or Amendment A)')
    if any(committed_model_sha(cand(p, w)) is None for p in PARENTS for w in PLAYED[cp]):
        sys.exit('model not committed')
    if int(a.hard_stop) > shard_worst(cp, a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, ev.shim(), fec.shard_of(run_specs(cp), a.shard, SHARDS[cp]), cp, int(a.shard), arm='learned')


# ------------------------------------------------------------------ worker side
def episode_file(cp, w, g, p, s, out_dir=OUT_DIR, m153=M153_OUT):
    if cp == 'cp1' and w == REF:
        return pathlib.Path(m153) / 'cp2' / g / f'm153_{REF}_of_{p}' / 'learned' / f'{s}.json'
    return pathlib.Path(out_dir) / cp / g / cand(p, w) / 'learned' / f'{s}.json'


def load(cp, out_dir=OUT_DIR, m153=M153_OUT):
    """{(row, who, lineage, seed): episode}; every episode of the design must be there with the committed model, cap and inputs."""
    out = {}
    for g in ROWS[cp]:
        for w in WHO:
            for p in PARENTS:
                h = tr.DBT_SHA[p] if w == REF else committed_model_sha(cand(p, w))
                for s in SEEDS[cp][g]:
                    f = episode_file(cp, w, g, p, s, out_dir, m153)
                    if not f.exists():
                        raise SystemExit(f'INCOMPLETE: {f} missing')
                    e = json.loads(f.read_text())
                    c = IDENT_CAND[:-5] + str(p) if cp == 'cp1' and w == REF else cand(p, w)
                    if (e['cand'], e['row'], e['seed'], e['cap'], e['model_sha256']) != (c, g, s, CAPS[g], h) or (
                            e.get('swept_inputs') is not None) != (w in SWEPT):
                        raise SystemExit(f'episode record mismatch {f}')
                    out[(g, w, p, s)] = dict(e, prefix=str(f)[:-5])
    return out


def compute(cp, replays=None, out_dir=OUT_DIR, m153=M153_OUT):
    eps, rows = load(cp, out_dir, m153), ROWS[cp]
    ks = [(p, s) for p in PARENTS for s in range(16)]
    v = {g: {w: [eps[(g, w, p, SEEDS[cp][g][i])]['value'] for p, i in ks] for w in WHO} for g in rows}
    won = {g: {w: {(p, i): eps[(g, w, p, SEEDS[cp][g][i])]['cleared'] and eps[(g, w, p, SEEDS[cp][g][i])]['genuine'] for p, i in ks} for w in WHO} for g in rows}
    c = {g: {w: sum(won[g][w].values()) for w in WHO} for g in rows}
    gen = all(e['genuine'] for e in eps.values() if e['cleared'])
    r = cp1_rule(v, c, gen) if cp == 'cp1' else cp2_rule(v, c, gen, bool(replays is not None and all(x['pass'] for x in replays.values())))

    def sub(w, g=None, p=None):
        return [e for k, e in eps.items() if k[1] == w and g in (None, k[0]) and p in (None, k[2])]
    r.update(task=TASK_ID, checkpoint=cp.upper(), episodes=len(eps), decisions_played_here=sum(e['decisions'] for e in eps.values() if e['task'] == TASK_ID),
             paired={g: ev.paired(won[g][ARM], won[g][REF]) for g in rows},
             clears_by_lineage={g: {w: {str(p): sum(won[g][w][(p, i)] for i in range(16)) for p in PARENTS} for w in WHO} for g in rows},
             recall={w: ev.recall([e['window_anatomy'] for e in sub(w)]) for w in WHO}, hit_rates={w: hit_rates(sub(w)) for w in WHO},
             hit_rates_by_row={g: {w: hit_rates(sub(w, g)) for w in WHO} for g in rows},
             description={g: {w: ev.describe(sub(w, g)) for w in WHO} for g in rows},
             description_by_lineage={str(p): {w: ev.describe(sub(w, p=p)) for w in WHO} for p in PARENTS},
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
    fec.collect_outputs(RESULTS / JOBS[cp], cp, OUT_DIR / cp)
    _, eps = compute(cp)
    if cp == 'cp2':
        reps = {}
        for g, pre in lowest_clears(eps).items():
            ev.EPW = CAPS[g] + 15                                   # the charge of a failed replay
            reps[g] = ev.replay(a.library, a.resource_path, pre, OUT_DIR / 'replays' / g)
        _wj(OUT_DIR / 'replays.json', reps)
    r, _ = compute(cp, reps)
    _wj(OUT_DIR / f'{cp}.json', ev.jsonable(r))
    print(json.dumps(ev.jsonable({k: r.get(k) for k in ('verdict', 'D', 'R', 'recall', 'per_row', 'paired', 'clears_by_lineage', 'first_learned_only_clears',
                                                       'hit_rates', 'not_genuine', 'decisions_played_here')}), indent=1))
    return 0


def cmd_recompute(a):
    reps = json.loads((OUT_DIR / 'replays.json').read_text()) if a.cp == 'cp2' else None
    same = ev.jsonable(compute(a.cp, reps)[0]) == json.loads((OUT_DIR / f'{a.cp}.json').read_text())
    print(json.dumps({'recompute_equal': same}))
    return 0 if same else 1


P_BOMB, P_TOL = 6, 2e-6                                             # column of the tti rows: P(Bomb), logged with six decimals


def same_rows(mine, theirs, same_vendor):
    """Pure. Every decision row equal; on another CPU vendor the logged P(Bomb) alone may differ in its last decimal (no rule reads it)."""
    rest = len(mine) == len(theirs) and all([v for i, v in enumerate(x) if i != P_BOMB] == [v for i, v in enumerate(y) if i != P_BOMB] for x, y in zip(mine, theirs))
    d = [abs(x[P_BOMB] - y[P_BOMB]) for x, y in zip(mine, theirs) if x[P_BOMB] != y[P_BOMB]]
    return {'rows_equal': mine == theirs, 'rows_equal_but_p_bomb': rest, 'p_bomb_rows_different': len(d), 'p_bomb_max_abs_diff': max(d, default=0.0),
            'same_vendor': bool(same_vendor), 'rows_ok': mine == theirs or (rest and not same_vendor and max(d, default=0.0) <= P_TOL)}


def identity_rows(pre):
    th = M153_OUT / 'cp2' / IDENT[0] / IDENT_CAND / 'learned' / str(IDENT[1])
    b = json.loads((M153_OUT / 'cp2' / 'budget.json').read_text())['runners']
    key = f'{IDENT[0]}_{IDENT_CAND}_{IDENT[1]}'
    d = next(x for x in (RESULTS / 'm153-cp2-20261216').glob('cp2-s*') if any(
        key in json.loads(y.read_text())['charged'] for y in (x / 'cp2').glob('budget_*.json')))
    made, here = b[d.name]['cpu'], ev.shim().m85_cpu()
    here = here if isinstance(here, str) else json.dumps(here)
    return {**same_rows(read_gz(f'{pre}.tti.jsonl.gz'), read_gz(f'{th}.tti.jsonl.gz'), m149.vendor_of(made) == m149.vendor_of(here)), 'committed_on': made, 'here': here}


def step0_pass(rec):
    return bool(not rec['errors'] and rec['seed_scan']['free'] and all(rec['models'].values())
                and all(rec['identity'][x] for x in ('report_equal', 'rows_ok', 'record_equal')) and sorted(rec['pipelines']) == sorted(PIPE)
                and all(x['independent_checked'] == x['decisions'] + 1 and x['independent_mismatches'] == 0 and x['cap'] == CAPS[g]
                        for g, x in rec['pipelines'].items()) and rec['replay'].get('pass') is True)


def cmd_step0(a):
    out, work = OUT_DIR / 'checks' / 'eval', pathlib.Path(a.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec = {'task': TASK_ID, 'part': 'eval', 'driver_sha256': fec.sha256(__file__), 'training_driver_sha256': fec.sha256(tr.__file__),
           'library_sha256': fec.sha256(a.library), 'm153_learned_eval_sha256': PIN_EV, 'seed_scan': seed_scan(), 'pipelines': {}, 'replay': {},
           'models': {cand(p, REF): committed_model_sha(cand(p, REF)) for p in PARENTS}}
    if not rec['seed_scan']['free']:
        _wj(out / 'checks.json', rec)
        sys.exit(json.dumps(rec['seed_scan'], indent=1))
    sh = {m: ev.shim(m) for m in ('identity', 'pipeline')}
    k = fec.Checks(sh['identity'], out / 'budget.json', CHECKS_LIMIT)

    def identity():
        g, s = IDENT
        pre, th = work / 'identity' / g / str(s), M153_OUT / 'cp2' / g / IDENT_CAND / 'learned' / str(s)
        k.run('identity', ev.episode_cmd(a.library, a.resource_path, IDENT_CAND, g, s, pre, 'identity'), pre, CAPS[g] + 15)
        m, t = (json.loads(pathlib.Path(f'{x}.json').read_text()) for x in (pre, th))
        rec['identity'] = {'episode': str(th.relative_to(HERE)), 'decisions': m['decisions'], 'report_equal': m['report'] == t['report'],
                           **identity_rows(pre),
                           'record_equal': all(m[x] == t[x] for x in t if x != 'task'), 'killers': m['killers']}

    def one(g):
        pr = out / 'pipeline' / g / str(PIPE[g])
        k.run(f'pipeline_{g}', ev.episode_cmd(a.library, a.resource_path, cand(ev.P0, PIPE_WHO), g, PIPE[g], pr, 'pipeline'), pr, CAPS[g] + 15)
        e = json.loads(pathlib.Path(f'{pr}.json').read_text())
        s = e['swept_inputs']
        rec['pipelines'][g] = {'seed': PIPE[g], 'cap': e['cap'], 'cleared': e['cleared'], 'genuine': e['genuine'], 'decisions': e['decisions'],
                               'deaths': int(e['report']['deaths']), 'killers': e['killers'], 'independent_checked': s['calls'] if s['independent'] else 0,
                               'independent_mismatches': s['independent_mismatches']}
        if g == 's5e':                                              # the 30,000-frame row
            rp = out / 'pipeline' / g / f'{PIPE[g]}_replay'
            k.run(f'replay_{g}', ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pr),
                                       '--out-prefix', str(rp)], rp, CAPS[g] + 15)
            rec['replay'] = json.loads(pathlib.Path(f'{rp}.json').read_text())
    errs = sh['pipeline'].pool_run([identity] + [lambda g=g: one(g) for g in PIPE], a.nproc)
    rec['errors'] = [str(e) for e in errs]
    rec['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    rec['pass'] = not errs and step0_pass(rec)
    _wj(out / 'checks.json', rec)
    print(json.dumps({x: rec.get(x) for x in ('pass', 'identity', 'pipelines', 'replay', 'errors', 'decisions')}, indent=1), rec['seed_scan']['free'])
    return 0 if rec['pass'] else 1


def cmd_recheck(a):
    """Step 0 again from its recorded episodes (nothing is played): the first verdict compared the rows strictly across two CPU vendors."""
    f = OUT_DIR / 'checks' / 'eval' / 'checks.json'
    rec = json.loads(f.read_text())
    if 'first_verdict' in rec or rec['pass']:
        sys.exit('nothing to recheck')
    rec['first_verdict'] = {'pass': rec['pass'], 'rows_equal': rec['identity']['rows_equal'], 'driver_sha256': rec['driver_sha256']}
    rec['identity'].update(identity_rows(pathlib.Path(a.work_dir) / 'identity' / IDENT[0] / str(IDENT[1])))
    rec.update(driver_sha256=fec.sha256(__file__), training_driver_sha256=fec.sha256(tr.__file__))
    rec['pass'] = step0_pass(rec)
    _wj(f, rec)
    print(json.dumps({'pass': rec['pass'], 'identity': rec['identity']}, indent=1))
    return 0 if rec['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    if argv and argv[0] == 'replay':
        return cmd_replay(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m163-cp1', 'm163-cp2'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--shard', type=int, required=True)
        s.add_argument('--hard-stop', type=int, required=True)
    for name in ('step0', 'recheck', 'collect', 'recompute', 'shard-stops', 'seed-scan'):
        s = sub.add_parser(name)
        if name in ('step0', 'collect'):
            s.add_argument('--library', required=True)
            s.add_argument('--resource-path', required=True)
            s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        if name in ('step0', 'recheck'):
            s.add_argument('--work-dir', required=True)
        if name in ('collect', 'recompute', 'shard-stops'):
            s.add_argument('--cp', choices=['cp1', 'cp2'], required=True)
        if name == 'shard-stops':
            s.add_argument('--used', type=int, required=True)
    a = ap.parse_args(argv)
    if a.mode in ('m163-cp1', 'm163-cp2'):
        return cmd_runner(a, a.mode[-3:])
    if a.mode in ('shard-stops', 'seed-scan'):
        print(json.dumps(shard_stops(a.cp, a.used) if a.mode == 'shard-stops' else seed_scan(), indent=1))
        return 0
    return {'step0': cmd_step0, 'recheck': cmd_recheck, 'collect': cmd_collect, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
