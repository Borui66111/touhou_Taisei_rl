#!/usr/bin/env python3
"""M171 (lane A, single run, eval only): the SAFE+SKIP refit of OWN-215 against OWN-215, policy alone, on fresh seeds.

Brief claude/taisei-rsi-worker-brief-20261218-c.md, lane A 1 (supervisor Cycle 124).
H171: the SAFE+SKIP refit of OWN-215 (M169's three committed models, by sha256) clears more than OWN-215 when both play alone, on seeds nobody has used.
DISCLOSED: designed after M169 CP1 was read; the refit is known to win on M163's seeds (85 v 45 of 144). Nothing is refitted or chosen here.

THIN WRAPPER over M169's pinned evaluation driver (m169_safe_eval.py 8ebf80a9..., never edited). Child = M169's child, unchanged: policy argmax, native wall mask,
skill head unforced under the native skill mask, no shield, no rule, swept contact test in the 18 time-to-impact inputs, read-only killer record, the skip loader.
Rebound: names, rows, seeds, caps, gates, criteria.
ROWS (value = cap if cleared else alive frames; D = ARM - REF genuine clears; R = mean over the rows of the mean-value ratio; three lineages)
  primary 240 pairs: S3H 175700-715, S4H 175716-731 (20,000), S5E 175732-747, S5N 175748-763 (30,000), S3L 175764-779 (20,000);
  guard 48 pairs: S1H 175780-787, S2H 175788-795 (20,000); map, refit only: S6E 175796-811 (40,000).
CRITERIA (brief, verbatim in substance)
  SUPPORTED iff D >= +20 of 240 AND R >= 1.05 AND guard D >= -4 of 48 AND every clear genuine AND the lowest-seed refit clear of each primary row replays
  digest-equal. FALSIFIED iff D <= +6 OR R < 1.00. Else INDETERMINATE.
  Separate claims, refit alone (first capability without shield and rules): S5N, S3L, S6E, each >= 5 of 48 genuine clears.
STEP 0 (<= 100,000 decisions): model sha; one committed M169 CP1 episode of the refit and one committed M165 episode of OWN-215, both made on Intel runners, equal on
  every field and row (so this check needs an Intel machine); one S6E pipeline (cap 40,000, stage 6: new for this child) with the independent recomputation of the 18
  inputs on every call + digest-equal replay; seed scan. Every child runs with LANG=C.UTF-8 and without PYTHONUTF8.
BUDGET <= 10M, hard 12M. `main` = primary rows, 9 shards; `side` = guard + map, 3 shards. An episode cut by a shard stop is played later, unchanged, from what is left
  (mode `rest`), inside the hard stop; if that is not possible the test is INCOMPLETE.
Modes: episode / replay (children), step0, m171-main / -side / -rest (runner entries), shard-stops, seed-scan, collect, recompute.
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
PIN = {'m169_safe_eval.py': '8ebf80a9', 'm169_safe_refit.py': '7eb0b7a2'}
for _f, _h in PIN.items():
    if not hashlib.sha256((HERE / _f).read_bytes()).hexdigest().startswith(_h):
        raise SystemExit(f'M171: the pinned {_f} differs')
import m169_safe_eval as e69  # noqa: E402  (pinned; binds itself at import, then this module binds over it)

ev65, ev63, ev, fec, rf, read_gz, _wj = e69.ev65, e69.ev63, e69.ev, e69.fec, e69.rf, e69.read_gz, e69._wj
TASK_ID, PREREG_MARK = 'M171', 'M171 preregistration'
OUT_DIR, RESULTS, PARENTS = HERE / 'evidence' / 'm171_fresh_refit_20261218', e69.RESULTS, e69.PARENTS
ARM, REF = 'refit', 'own215'
WHO = (REF, ARM)
MODEL_OF = {ARM: e69.SKIP, REF: e69.OWN}                             # M169's names of the two agents
REFIT_SHA = {48500: '79dd84f4f0a121e06607a4ce85c3748f4e8659719e85c79abfafa16bd48456d6', 48600: 'aa584406a3fa0e1d0e6a801226de7502cc81de0bfc2bd7a5d57df0d51bc86a50',
             48700: 'd03c88c2b3378f3c2d01f5a71b0376e92c34590436589fbf7892e817217564c9'}
PRIMARY, GUARD, MAP = ('s3h', 's4h', 's5e', 's5n', 's3l'), ('s1h', 's2h'), ('s6e',)
ROWS = (*PRIMARY, *GUARD, *MAP)
SD = {'s3h': (3, 3), 's4h': (4, 3), 's5e': (5, 1), 's5n': (5, 2), 's3l': (3, 4), 's1h': (1, 3), 's2h': (2, 3), 's6e': (6, 1), 's3n': (3, 2)}      # s3n: identity only
CAPS = {g: {5: 30_000, 6: 40_000}.get(SD[g][0], 20_000) for g in SD}
FIRST = {'s3h': (175700, 16), 's4h': (175716, 16), 's5e': (175732, 16), 's5n': (175748, 16), 's3l': (175764, 16), 's1h': (175780, 8), 's2h': (175788, 8), 's6e': (175796, 16)}
SEEDS = {g: list(range(a, a + n)) for g, (a, n) in FIRST.items()}
PLAYED = {g: (ARM,) if g in MAP else WHO for g in ROWS}
PHASE_ROWS = {'main': PRIMARY, 'side': (*GUARD, *MAP)}
SHARDS = {'main': 9, 'side': 3}
JOBS = {'main': 'm171-main-20261218', 'side': 'm171-side-20261218', 'rest': 'm171-rest-20261218'}
IDENT = {'ident_refit': ('m169_safe_skip_of_48600', 's5e', 175429, e69.RESULTS / 'm169-cp1-20261218' / 'cp1-s2' / 'cp1'),
         'ident_own': ('m165_own215_of_48600', 's3n', 187333, ev65.OUT_DIR / 'cp1')}         # both made on Intel runners
PIPE = ('s6e', 175452)                                              # 175446-175451: M167's block holds 175451 (scan), so the scan starts at 175452
SCAN_BLOCKS, LANE_A = ((175700, 175811), (175452, 175459)), (170000, 179999)
USED = [(175000, 175451), (175500, 175595), (175600, 175695), (175900, 178499), (178500, 178575), (178600, 178615), (178620, 178695), (178700, 178905)]
CHECKS_LIMIT, BUDGET, TOTAL_HARD_STOP = 100_000, 10_000_000, 12_000_000
REPLAYS = sum(CAPS[g] + 15 for g in (*PRIMARY, *MAP))
MIN_D, MIN_R, GUARD_D, FALS_D, FALS_R = 20, Fraction(105, 100), -4, 6, Fraction(1)
CLAIMS, CLAIM_BAR = ('s5n', 's3l', 's6e'), 5
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


# ------------------------------------------------------------------ candidates and gates (tested)
def cand(p, who):
    return f'm171_{who}_of_{p}'


def parse(c):
    for k, x in IDENT.items():
        if c == x[0]:
            return k, 48600
    for w in WHO:
        if c in [cand(p, w) for p in PARENTS]:
            return w, int(c.split('_')[-1])
    raise ValueError(f'not an M171 candidate: {c}')


def _their(c):
    """M169's name of the same committed model, resolved by M169's own (pinned) gate functions."""
    w, p = parse(c)
    return (ARM if w == 'ident_refit' else REF if w == 'ident_own' else w), p


_M169 = {k: getattr(e69, k) for k in ('model_path', 'committed_model_sha')}


def model_path(c):
    w, p = _their(c)
    return _M169['model_path'](e69.cand(p, MODEL_OF[w]))


def committed_model_sha(c):
    """Refit: the pinned sha and file == models.json (exported after M169's gate PASS, logits equal). OWN-215: file == state == runner manifest + M165's passing report."""
    w, p = _their(c)
    h = _M169['committed_model_sha'](e69.cand(p, MODEL_OF[w]))
    return None if w == ARM and h != REFIT_SHA[p] else h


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
    return w in PLAYED[g] and s in SEEDS[g] and ev.prereg_id(ev._events() if events is None else events) is not None


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_A, USED, TASK_ID, ev._events()) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


def bind():
    """M171's names on the pinned M163 module, then its own bind() onto M153's, then M169's recorder hook (exactly as M169 binds itself)."""
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK='M171 has no CP1', AMEND_A_MARK='M171 has no amendment', OUT_DIR=OUT_DIR, ARM=ARM, REF=REF, WHO=WHO,
                     SWEPT=(*WHO, *IDENT), SD=SD, CAPS=CAPS, ME=ME, cand=cand, parse=parse, model_path=model_path, committed_model_sha=committed_model_sha,
                     training_passed=lambda: True, seed_allowed=seed_allowed).items():
        if not hasattr(ev63, k):
            raise SystemExit(f'm163_both_eval has no {k}')
        setattr(ev63, k, v)
    ev63.bind()
    if ev.install_window_recorder is not ev63.install_recorders:
        raise SystemExit('M171: unexpected recorder hook')
    ev.install_window_recorder = e69.install_recorders


bind()


def child_env():
    """The runner's locale, the fault that stopped M161's first launch must show here."""
    os.environ['LANG'] = 'C.UTF-8'
    os.environ.pop('PYTHONUTF8', None)


# ------------------------------------------------------------------ pure rules (tested)
def final_rule(v, c, all_genuine, replays_ok):
    """v[row][who] = values, c[row][who] = genuine clears."""
    m, gd = ev65.measures(v, c, PRIMARY, ARM, REF), sum(int(c[g][ARM]) - int(c[g][REF]) for g in GUARD)
    cond = {'D': m['D'] >= MIN_D, 'R': m['R'] >= MIN_R, 'guard': gd >= GUARD_D, 'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= FALS_D or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'guard_D': gd, 'conditions': cond, 'verdict': o, 'thresholds': {'D': MIN_D, 'R': MIN_R, 'guard_D': GUARD_D, 'falsified': 'D <= 6 or R < 1.00'}}


def claims(c, all_genuine):
    """Refit alone."""
    return {g: {'genuine_clears': int(c[g][ARM]), 'episodes': 48, 'bar': CLAIM_BAR, 'wilson95': fec.wilson(int(c[g][ARM]), 48),
                'verdict': 'SUPPORTED' if int(c[g][ARM]) >= CLAIM_BAR and all_genuine[g] else 'NOT_SHOWN'} for g in CLAIMS}


# ------------------------------------------------------------------ queue and budget (tested)
def run_specs(phase):
    """Seed-major; both arms of a pair next to each other in the list, the order of rows and lineages rotates with the seed index."""
    per, out = [(g, p) for p in PARENTS for g in PHASE_ROWS[phase]], []
    for i in range(16):
        for k in range(len(per)):
            g, p = per[(7 * i + k) % len(per)]
            if i < len(SEEDS[g]):
                out += [(g, cand(p, w), *SD[g], SEEDS[g][i], False, CAPS[g] + 15) for w in PLAYED[g]]
    return out


def shard_specs(phase, i):
    return fec.shard_of(run_specs(phase), i, SHARDS[phase])


def shard_worst(phase, i):
    return sum(s[-1] for s in shard_specs(phase, i))


SIDE_STOP = 900_000


def shard_stops(used):
    main = (TOTAL_HARD_STOP - int(used) - REPLAYS - SHARDS['side'] * SIDE_STOP) // SHARDS['main']
    st = {'main': {i: min(main, shard_worst('main', i)) for i in range(SHARDS['main'])}, 'side': {i: min(SIDE_STOP, shard_worst('side', i)) for i in range(SHARDS['side'])}}
    total = int(used) + REPLAYS + sum(sum(x.values()) for x in st.values())
    return {'ok': main > 0 and total <= TOTAL_HARD_STOP, 'stops': st, 'used': int(used), 'replay_reserve': REPLAYS, 'total_if_all_stop': total}


def missing_specs(results=RESULTS):
    """Counted episodes that no committed shard has delivered (after every main and side shard has ended)."""
    have = set()
    for ph in ('main', 'side'):
        for d in sorted(x for x in (pathlib.Path(results) / JOBS[ph]).iterdir() if x.is_dir()):
            have |= {(f.parts[-4], f.parts[-3], int(f.stem)) for f in d.glob(f'{ph}/*/*/learned/*.json') if f.stem.isdigit()}
    return [s for ph in ('main', 'side') for s in run_specs(ph) if (s[0], s[1], s[4]) not in have]


def checks_passed():
    f = OUT_DIR / 'checks' / 'checks.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def cmd_runner(a, phase):
    if ev.prereg_id(ev._events()) is None or not checks_passed():
        sys.exit('M171 needs its preregistration and passing step-0 checks')
    if any(committed_model_sha(cand(p, w)) is None for p in PARENTS for w in WHO):
        sys.exit('model not committed')
    specs = missing_specs() if phase == 'rest' else shard_specs(phase, a.shard)
    if int(a.hard_stop) > sum(s[-1] for s in specs):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, ev.shim(), specs, phase, int(a.shard), arm='learned')


# ------------------------------------------------------------------ worker side
def load(out_dir=OUT_DIR, rows=ROWS):
    """{(row, who, lineage, seed): episode}; every episode of the design must be there with the committed model, cap and inputs."""
    out = {}
    for g in rows:
        for p in PARENTS:
            for w in PLAYED[g]:
                c, h = cand(p, w), committed_model_sha(cand(p, w))
                for s in SEEDS[g]:
                    f = [x for x in (pathlib.Path(out_dir) / ph / g / c / 'learned' / f'{s}.json' for ph in ('main', 'side', 'rest')) if x.exists()]
                    if len(f) != 1:
                        raise SystemExit(f'INCOMPLETE or delivered twice: {g} {c} {s}')
                    e = json.loads(f[0].read_text())
                    if h is None or (e['task'], e['cand'], e['row'], e['seed'], e['cap'], e['model_sha256']) != (TASK_ID, c, g, s, CAPS[g], h) or e.get('swept_inputs') is None:
                        raise SystemExit(f'episode record mismatch {f[0]}')
                    out[(g, w, p, s)] = dict(e, prefix=str(f[0])[:-5])
    return out


def side_table(eps):
    """M169's table (hits per 1,000 alive by killer, alarms, unsafe share in play, death-bomb recall) + real lives lost."""
    al, lost = sum(int(e['report']['alive_frames']) for e in eps), sum(int(e['report']['deaths']) for e in eps)
    return {**e69.side_table(eps), 'lives_lost': lost, 'lives_lost_per_1000': 1000 * lost / al, 'alive_frames_per_lost_life': al / lost if lost else None,
            'alive_when_cut': sum(1 for e in eps if not e['cleared'] and int(e['report']['frames']) >= e['cap'])}


def compute(replays=None, out_dir=OUT_DIR):
    eps = load(out_dir)
    won = {k: bool(e['cleared'] and e['genuine']) for k, e in eps.items()}

    def sub(w, g=None, p=None, rows=ROWS):
        return [e for k, e in eps.items() if k[1] == w and k[0] in rows and g in (None, k[0]) and p in (None, k[2])]
    v = {g: {w: [eps[(g, w, p, s)]['value'] for p in PARENTS for s in SEEDS[g]] for w in PLAYED[g]} for g in ROWS}
    c = {g: {w: sum(won[(g, w, p, s)] for p in PARENTS for s in SEEDS[g]) for w in PLAYED[g]} for g in ROWS}
    gen = {g: all(e['genuine'] for k, e in eps.items() if k[0] == g and e['cleared']) for g in ROWS}
    need = {g for g in (*PRIMARY, *MAP) if c[g][ARM]}
    ok = replays is not None and set(replays) == need and all(x['pass'] for x in replays.values())
    r = final_rule(v, c, all(gen.values()), ok)
    both = (*PRIMARY, *GUARD)
    cells = {(g, i): tuple(e69.rate([eps[(g, w, p, SEEDS[g][i])] for p in PARENTS]) for w in (ARM, REF)) for g in PRIMARY for i in range(16)}
    r.update(task=TASK_ID, episodes=len(eps), decisions_played_here=sum(e['decisions'] for e in eps.values()), replays=replays, claims=claims(c, gen), clears=c,
             guard={g: {w: c[g][w] for w in WHO} for g in GUARD},
             hit_ratio=e69.hit_ratio(e69.rate(sub(ARM, rows=PRIMARY)), e69.rate(sub(REF, rows=PRIMARY))), hit_ratio_seeds_resampled=e69.resampled_ratio(cells),
             paired={g: ev.paired({k[2:]: x for k, x in won.items() if k[:2] == (g, ARM)}, {k[2:]: x for k, x in won.items() if k[:2] == (g, REF)}) for g in both},
             clears_by_lineage={g: {w: {str(p): sum(won[(g, w, p, s)] for s in SEEDS[g]) for p in PARENTS} for w in PLAYED[g]} for g in ROWS},
             table_primary={w: side_table(sub(w, rows=PRIMARY)) for w in WHO}, table_by_row={g: {w: side_table(sub(w, g)) for w in PLAYED[g]} for g in ROWS},
             table_by_lineage={str(p): {w: side_table(sub(w, p=p, rows=PRIMARY)) for w in WHO} for p in PARENTS},
             description={g: {w: ev.describe(sub(w, g)) for w in PLAYED[g]} for g in ROWS}, not_genuine=[list(k) for k, e in eps.items() if e['cleared'] and not e['genuine']])
    return r, eps


def cmd_collect(a):
    for ph in ('main', 'side', 'rest'):
        if (RESULTS / JOBS[ph]).exists():
            fec.collect_outputs(RESULTS / JOBS[ph], ph, OUT_DIR / ph)
    _, eps = compute()
    reps = {}
    for g in (*PRIMARY, *MAP):                                        # lowest-seed refit clear of each primary row (criterion) and of the map (claim)
        k = sorted((s, p) for (gg, w, p, s), e in eps.items() if gg == g and w == ARM and e['cleared'] and e['genuine'])
        if k:
            ev.EPW = CAPS[g] + 15
            reps[g] = ev.replay(a.library, a.resource_path, eps[(g, ARM, k[0][1], k[0][0])]['prefix'], OUT_DIR / 'replays' / g)
    _wj(OUT_DIR / 'replays.json', reps)
    r, _ = compute(reps)
    _wj(OUT_DIR / 'result.json', ev.jsonable(r))
    print(json.dumps(ev.jsonable({k: v for k, v in r.items() if k not in ('description',)}), indent=1))
    return 0


def cmd_recompute(a):
    same = ev.jsonable(compute(json.loads((OUT_DIR / 'replays.json').read_text()))[0]) == json.loads((OUT_DIR / 'result.json').read_text())
    print(json.dumps({'recompute_equal': same}))
    return 0 if same else 1


# ------------------------------------------------------------------ step 0
def step0_pass(rec):
    i, p = rec.get('identity') or {}, rec.get('pipeline') or {}
    return bool(not rec['errors'] and rec['seed_scan']['free'] and all(rec['models'].values()) and sorted(i) == sorted(IDENT)
                and all(x['rows_equal'] is True and x['whole_record_equal'] is True for x in i.values()) and p.get('independent_checked') == p.get('decisions', -2) + 1
                and p.get('independent_mismatches') == 0 and p.get('cap') == CAPS[PIPE[0]] and (p.get('replay') or {}).get('pass') is True)


def cmd_step0(a):
    out, work = OUT_DIR / 'checks', pathlib.Path(a.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    child_env()
    sh = {m: ev.shim(m) for m in ('identity', 'pipeline')}
    cpu = sh['identity'].m85_cpu()
    if e69.m149.vendor_of(cpu if isinstance(cpu, str) else json.dumps(cpu)) != 'Intel':
        sys.exit('the strict identities need an Intel machine')
    rec = {'task': TASK_ID, 'driver_sha256': fec.sha256(__file__), 'pins': {f: fec.sha256(HERE / f) for f in PIN}, 'library_sha256': fec.sha256(a.library), 'cpu': cpu,
           'seed_scan': seed_scan(), 'models': {cand(p, w): committed_model_sha(cand(p, w)) for p in PARENTS for w in WHO}, 'identity': {}}
    if not rec['seed_scan']['free'] or not all(rec['models'].values()):
        _wj(out / 'checks.json', rec)
        sys.exit(json.dumps({k: rec[k] for k in ('seed_scan', 'models')}, indent=1))
    k = fec.Checks(sh['identity'], out / 'budget.json', CHECKS_LIMIT)

    def identity(w):
        c, g, s, root = IDENT[w]
        pre, th = work / 'identity' / w / g / str(s), root / g / c / 'learned' / str(s)
        k.run(w, ev.episode_cmd(a.library, a.resource_path, c, g, s, pre, 'identity'), pre, CAPS[g] + 15)
        m, t = (json.loads(pathlib.Path(f'{x}.json').read_text()) for x in (pre, th))
        rec['identity'][w] = {'episode': str(th.relative_to(HERE)), 'decisions': m['decisions'], 'hits': len(m['window_anatomy']), 'cleared': m['cleared'],
                              'rows_equal': read_gz(f'{pre}.tti.jsonl.gz') == read_gz(f'{th}.tti.jsonl.gz'), 'whole_record_equal': all(m[x] == t[x] for x in t if x != 'task')}

    def pipeline():
        g, s = PIPE
        pr, rp = out / 'pipeline' / g / str(s), out / 'pipeline' / g / f'{s}_replay'
        k.run('pipeline', ev.episode_cmd(a.library, a.resource_path, cand(ev.P0, ARM), g, s, pr, 'pipeline'), pr, CAPS[g] + 15)
        pathlib.Path(f'{pr}.logits.npz').unlink(missing_ok=True)      # M169's step 0 compared the logits; not needed again
        e = json.loads(pathlib.Path(f'{pr}.json').read_text())
        k.run('replay', ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pr), '--out-prefix', str(rp)], rp, e['decisions'] + 15)
        x = e['swept_inputs']
        rec['pipeline'] = {'row': g, 'seed': s, 'cap': e['cap'], 'cleared': e['cleared'], 'decisions': e['decisions'], 'deaths': int(e['report']['deaths']), 'killers': e['killers'],
                           'independent_checked': x['calls'] if x['independent'] else 0, 'independent_mismatches': x['independent_mismatches'],
                           'replay': json.loads(pathlib.Path(f'{rp}.json').read_text())}
    errs = sh['pipeline'].pool_run([lambda w=w: identity(w) for w in IDENT], a.nproc) + sh['pipeline'].pool_run([pipeline], 1)
    rec['errors'] = [str(e) for e in errs]
    rec['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    rec['pass'] = step0_pass(rec)
    _wj(out / 'checks.json', rec)
    print(json.dumps({x: rec.get(x) for x in ('pass', 'identity', 'pipeline', 'errors', 'decisions', 'models')}, indent=1))
    return 0 if rec['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return e69.cmd_episode(argv)
    if argv and argv[0] == 'replay':
        return ev63.cmd_replay(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m171-main', 'm171-side', 'm171-rest'):
        s = sub.add_parser(name)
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
    if a.mode.startswith('m171-'):
        return cmd_runner(a, a.mode[5:])
    if a.mode in ('shard-stops', 'seed-scan'):
        print(json.dumps(shard_stops(a.used) if a.mode == 'shard-stops' else seed_scan(), indent=1))
        return 0
    return {'step0': cmd_step0, 'collect': cmd_collect, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
