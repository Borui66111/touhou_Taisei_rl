#!/usr/bin/env python3
"""M174 CP2 (final): SAFE-251 v SAFE-215, policy alone, on fresh seeds -- EVALUATION driver (training: m174_second_round.py).

Brief claude/taisei-rsi-worker-brief-20261218-d.md, lane A 3 (supervisor Cycle 126; dispatched Cycle 127). Opens only on an unambiguous M174 CP1 (an event
'M174 CP1 ...', kind measurement, status succeeded, metrics.cp1_unambiguous true) and the passing training report.

THIN WRAPPER over M169's pinned evaluation driver (m169_safe_eval.py 8ebf80a9..., never edited), in the pattern of M171 (m171_fresh_refit.py). Child = M169's child,
unchanged: policy argmax, native wall mask, skill head unforced under the native skill mask, no shield, no rule, swept contact test in the 18 time-to-impact inputs,
read-only killer record, the skip loader (both models carry the skip layer). Rebound: names, rows, seeds, caps, models, gates, criteria.
ROWS (value = cap if cleared else alive frames; D = ARM - REF genuine clears; R = mean over the rows of the mean-value ratio; three lineages; both arms played here)
  S3L 178906-921, S4L 178922-937 (20,000), S5N 178938-953, S5H 178954-969 (30,000), S6E 178970-985 (40,000): 240 pairs.
CRITERIA (brief, verbatim in substance)
  SUPPORTED iff D >= +16 AND R >= 1.04 AND every clear genuine AND the lowest-seed ARM clear of each row replays digest-equal. FALSIFIED iff D <= +2 OR R < 1.00.
  Else INDETERMINATE.
STEP 0 (<= 100,000 decisions; needs an Intel machine): model gates; one committed M169 CP2 episode of SAFE-215 made on an Intel runner (S3H 175374) equal on every
  field and row; one S6E pipeline game of SAFE-251 (175460, cap 40,000) with the independent recomputation of the 18 inputs on every call + digest-equal replay; seed scan.
BUDGET: M174 <= 13M, hard 15M in all. `cp2` = 12 shards; an episode cut by a shard stop is played later, unchanged, from what is left (mode `rest`), inside the
  hard stop; if that is not possible the test is INCOMPLETE.
Modes: episode / replay (children), step0, m174-cp2 / m174-rest (runner entries), shard-stops, seed-scan, collect, recompute.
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
PIN = {'m169_safe_eval.py': '8ebf80a9d4f51950d14fd6506653c6d279ea3c6a5f2c7a9dd0695fa5bf68f3e0',
       'm169_safe_refit.py': '7eb0b7a28936a444fe5f81407996f167065764764bbe4877977cdd5c4733f5f1'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M174: the pinned {_f} differs')
import m169_safe_eval as e69  # noqa: E402  (pinned; binds itself at import, then this module binds over it)

ev65, ev63, ev, fec, rf, read_gz, _wj = e69.ev65, e69.ev63, e69.ev, e69.fec, e69.rf, e69.read_gz, e69._wj
TASK_ID, PREREG_MARK, CP1_MARK = 'M174', 'M174 preregistration', 'M174 CP1'
TRAIN_OUT = HERE / 'evidence' / 'm174_second_round_20261218'
OUT_DIR, RESULTS, PARENTS = TRAIN_OUT / 'cp2', e69.RESULTS, e69.PARENTS
ARM, REF = 'safe251', 'safe215'
WHO = (REF, ARM)
TRAIN_JOB = 'm174-train-20261218'
SAFE215_SHA = {48500: 'adf54ab459c93bd5e82e76353c49f04532208a17776a7130ef3e6a6fd1236931', 48600: '2f979091805f8115c0b32dfa3b0696eae4b6cc2f3b41766abb54ba39c3e75b4e',
               48700: '86f9340bc4bfac007a12f206400c8c696a2986dbf8d78b49a6967f02555c69be'}
PRIMARY = ('s3l', 's4l', 's5n', 's5h', 's6e')
ROWS = PRIMARY
SD = {'s3l': (3, 4), 's4l': (4, 4), 's5n': (5, 2), 's5h': (5, 3), 's6e': (6, 1), 's3h': (3, 3)}      # s3h: identity only
CAPS = {g: {5: 30_000, 6: 40_000}.get(SD[g][0], 20_000) for g in SD}
SEEDS = {g: list(range(178906 + 16 * i, 178922 + 16 * i)) for i, g in enumerate(PRIMARY)}
PLAYED = {g: WHO for g in ROWS}
SHARDS = {'cp2': 12}
JOBS = {'cp2': 'm174-cp2-20261218', 'rest': 'm174-rest-20261218'}
IDENT = {'ident_safe': ('m169_safe215_of_48600', 's3h', 175374, RESULTS / 'm169-cp2-20261218' / 'cp2-s1' / 'cp2')}      # made on an Intel runner
PIPE = ('s6e', 175460)
SCAN_BLOCKS, LANE_A = ((178906, 178985), (175460, 175499)), (170000, 179999)
USED = [(175000, 175459), (175500, 175595), (175600, 175695), (175700, 175891), (175900, 178905), (172000, 172899)]
CHECKS_LIMIT, BUDGET, TOTAL_HARD_STOP = 100_000, 13_000_000, 15_000_000
REPLAYS = sum(CAPS[g] + 15 for g in PRIMARY)
MIN_D, MIN_R, FALS_D, FALS_R = 16, Fraction(104, 100), 2, Fraction(1)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


# ------------------------------------------------------------------ candidates and gates (tested)
def cand(p, who):
    return f'm174_{who}_of_{p}'


def parse(c):
    for k, x in IDENT.items():
        if c == x[0]:
            return k, 48600
    for w in WHO:
        if c in [cand(p, w) for p in PARENTS]:
            return w, int(c.split('_')[-1])
    raise ValueError(f'not an M174 candidate: {c}')


def model_path(c):
    w, p = parse(c)
    return (e69.safe_dir(p) / 'cp1_model_phase215.pt') if w in (REF, 'ident_safe') else \
        (RESULTS / TRAIN_JOB / f'train-safe-{p}' / f'm174_safe_of_{p}' / 'cp1_model_phase251.pt')


def cp1_passed(events):
    """The first M174 CP1 event is an unambiguous success."""
    for e in events:
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) and m.get('checkpoint') == 'CP1':
            return e.get('status') == 'succeeded' and m.get('cp1_unambiguous') is True
    return False


def training_passed():
    f = TRAIN_OUT / 'train' / 'train.json'
    if not f.exists():
        return False
    t = json.loads(f.read_text())
    return t.get('pass') is True and (t.get('cp1') or {}).get('pass') is True


def committed_model_sha(c):
    """file == state == runner manifest; SAFE-215 also == the pinned sha; SAFE-251 also the passing training report (CP1 PASS)."""
    w, p = parse(c)
    f = model_path(c)
    if not f.exists():
        return None
    j = 251 if w == ARM else 215
    h = e69.m149._gated_sha(f, j)
    if h is None or fec.sha256(f) != h:
        return None
    if w != ARM:
        return h if h == SAFE215_SHA[p] else None
    return h if training_passed() else None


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
    return w in PLAYED[g] and s in SEEDS[g] and ev.prereg_id(evs) is not None and cp1_passed(evs)


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_A, USED, TASK_ID, ev._events()) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


def bind():
    """M174's names on the pinned M163 module, then its own bind() onto M153's, then M169's recorder hook (exactly as M169 / M171 bind themselves)."""
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK='M174 has no amendment', OUT_DIR=OUT_DIR, ARM=ARM, REF=REF, WHO=WHO,
                     SWEPT=(*WHO, *IDENT), SD=SD, CAPS=CAPS, ME=ME, cand=cand, parse=parse, model_path=model_path, committed_model_sha=committed_model_sha,
                     training_passed=training_passed, seed_allowed=seed_allowed).items():
        if not hasattr(ev63, k):
            raise SystemExit(f'm163_both_eval has no {k}')
        setattr(ev63, k, v)
    ev63.bind()
    if ev.install_window_recorder is not ev63.install_recorders:
        raise SystemExit('M174: unexpected recorder hook')
    ev.install_window_recorder = e69.install_recorders


bind()


def child_env():
    os.environ['LANG'] = 'C.UTF-8'
    os.environ.pop('PYTHONUTF8', None)


# ------------------------------------------------------------------ pure rules (tested)
def final_rule(v, c, all_genuine, replays_ok):
    """v[row][who] = values, c[row][who] = genuine clears."""
    m = ev65.measures(v, c, PRIMARY, ARM, REF)
    cond = {'D': m['D'] >= MIN_D, 'R': m['R'] >= MIN_R, 'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= FALS_D or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'conditions': cond, 'verdict': o, 'thresholds': {'D': MIN_D, 'R': MIN_R, 'falsified': 'D <= 2 or R < 1.00'}}


# ------------------------------------------------------------------ queue and budget (tested)
def run_specs(phase='cp2'):
    """Seed-major; both arms of a pair next to each other, the order of rows and lineages rotates with the seed index."""
    per, out = [(g, p) for p in PARENTS for g in PRIMARY], []
    for i in range(16):
        for k in range(len(per)):
            g, p = per[(7 * i + k) % len(per)]
            out += [(g, cand(p, w), *SD[g], SEEDS[g][i], False, CAPS[g] + 15) for w in PLAYED[g]]
    return out


def shard_specs(phase, i):
    return fec.shard_of(run_specs(phase), i, SHARDS[phase])


def shard_worst(phase, i):
    return sum(s[-1] for s in shard_specs(phase, i))


def shard_stops(used):
    """Per shard min(its own worst case, an equal share of what the hard stop leaves after the replay reserve)."""
    share = (TOTAL_HARD_STOP - int(used) - REPLAYS) // SHARDS['cp2']
    st = {i: min(share, shard_worst('cp2', i)) for i in range(SHARDS['cp2'])}
    total = int(used) + REPLAYS + sum(st.values())
    return {'ok': share > 0 and total <= TOTAL_HARD_STOP, 'stops': st, 'used': int(used), 'replay_reserve': REPLAYS, 'total_if_all_stop': total}


def missing_specs(results=RESULTS):
    have = set()
    d0 = pathlib.Path(results) / JOBS['cp2']
    for d in sorted(x for x in d0.iterdir() if x.is_dir()) if d0.exists() else []:
        have |= {(f.parts[-4], f.parts[-3], int(f.stem)) for f in d.glob('cp2/*/*/learned/*.json') if f.stem.isdigit()}
    return [s for s in run_specs('cp2') if (s[0], s[1], s[4]) not in have]


def checks_passed():
    f = OUT_DIR / 'checks' / 'checks.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def cmd_runner(a, phase):
    if ev.prereg_id(ev._events()) is None or not cp1_passed(ev._events()) or not checks_passed():
        sys.exit('M174 CP2 needs its preregistration, an unambiguous CP1 and passing step-0 checks')
    if any(committed_model_sha(cand(p, w)) is None for p in PARENTS for w in WHO):
        sys.exit('model not committed')
    specs = missing_specs() if phase == 'rest' else shard_specs(phase, a.shard)
    if int(a.hard_stop) > sum(s[-1] for s in specs):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, ev.shim(), specs, phase, int(a.shard), arm='learned')


# ------------------------------------------------------------------ worker side
def load(out_dir=OUT_DIR, rows=ROWS):
    out = {}
    for g in rows:
        for p in PARENTS:
            for w in PLAYED[g]:
                c, h = cand(p, w), committed_model_sha(cand(p, w))
                for s in SEEDS[g]:
                    f = [x for x in (pathlib.Path(out_dir) / ph / g / c / 'learned' / f'{s}.json' for ph in ('cp2', 'rest')) if x.exists()]
                    if len(f) != 1:
                        raise SystemExit(f'INCOMPLETE or delivered twice: {g} {c} {s}')
                    e = json.loads(f[0].read_text())
                    if h is None or (e['task'], e['cand'], e['row'], e['seed'], e['cap'], e['model_sha256']) != (TASK_ID, c, g, s, CAPS[g], h) or e.get('swept_inputs') is None:
                        raise SystemExit(f'episode record mismatch {f[0]}')
                    out[(g, w, p, s)] = dict(e, prefix=str(f[0])[:-5])
    return out


def side_table(eps):
    al, lost = sum(int(e['report']['alive_frames']) for e in eps), sum(int(e['report']['deaths']) for e in eps)
    return {**e69.side_table(eps), 'lives_lost': lost, 'lives_lost_per_1000': 1000 * lost / al, 'alive_frames_per_lost_life': al / lost if lost else None,
            'alive_when_cut': sum(1 for e in eps if not e['cleared'] and int(e['report']['frames']) >= e['cap'])}


def compute(replays=None, out_dir=OUT_DIR):
    eps = load(out_dir)
    won = {k: bool(e['cleared'] and e['genuine']) for k, e in eps.items()}

    def sub(w, g=None, p=None):
        return [e for k, e in eps.items() if k[1] == w and g in (None, k[0]) and p in (None, k[2])]
    v = {g: {w: [eps[(g, w, p, s)]['value'] for p in PARENTS for s in SEEDS[g]] for w in PLAYED[g]} for g in ROWS}
    c = {g: {w: sum(won[(g, w, p, s)] for p in PARENTS for s in SEEDS[g]) for w in PLAYED[g]} for g in ROWS}
    gen = {g: all(e['genuine'] for k, e in eps.items() if k[0] == g and e['cleared']) for g in ROWS}
    need = {g for g in PRIMARY if c[g][ARM]}
    ok = replays is not None and set(replays) == need and all(x['pass'] for x in replays.values())
    r = final_rule(v, c, all(gen.values()), ok)
    cells = {(g, i): tuple(e69.rate([eps[(g, w, p, SEEDS[g][i])] for p in PARENTS]) for w in (ARM, REF)) for g in PRIMARY for i in range(16)}
    lin = {str(q): final_rule({g: {w: [eps[(g, w, p, s)]['value'] for p in PARENTS if p != q for s in SEEDS[g]] for w in WHO} for g in ROWS},
                              {g: {w: sum(won[(g, w, p, s)] for p in PARENTS if p != q for s in SEEDS[g]) for w in WHO} for g in ROWS}, True, True) for q in PARENTS}
    r.update(task=TASK_ID, episodes=len(eps), decisions_played_here=sum(e['decisions'] for e in eps.values()), replays=replays, clears=c,
             hit_ratio=e69.hit_ratio(e69.rate(sub(ARM)), e69.rate(sub(REF))), hit_ratio_seeds_resampled=e69.resampled_ratio(cells),
             paired={g: ev.paired({k[2:]: x for k, x in won.items() if k[:2] == (g, ARM)}, {k[2:]: x for k, x in won.items() if k[:2] == (g, REF)}) for g in ROWS},
             clears_by_lineage={g: {w: {str(p): sum(won[(g, w, p, s)] for s in SEEDS[g]) for p in PARENTS} for w in PLAYED[g]} for g in ROWS},
             lineage_dropped={q: {k: x[k] for k in ('D', 'R')} for q, x in lin.items()},
             table={w: side_table(sub(w)) for w in WHO}, table_by_row={g: {w: side_table(sub(w, g)) for w in PLAYED[g]} for g in ROWS},
             table_by_lineage={str(p): {w: side_table(sub(w, p=p)) for w in WHO} for p in PARENTS},
             description={g: {w: ev.describe(sub(w, g)) for w in PLAYED[g]} for g in ROWS}, not_genuine=[list(k) for k, e in eps.items() if e['cleared'] and not e['genuine']])
    return r, eps


def cmd_collect(a):
    for ph in ('cp2', 'rest'):
        if (RESULTS / JOBS[ph]).exists():
            fec.collect_outputs(RESULTS / JOBS[ph], ph, OUT_DIR / ph)
    _, eps = compute()
    reps = {}
    for g in PRIMARY:                                                  # lowest-seed ARM clear of each row (criterion)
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
        sys.exit('the strict identity needs an Intel machine')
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
                              'rows_equal': read_gz(f'{pre}.tti.jsonl.gz') == read_gz(f'{th}.tti.jsonl.gz'),
                              'whole_record_equal': all(m[x] == t[x] for x in t if x != 'task'), 'differing_fields': sorted(x for x in t if x != 'task' and m.get(x) != t[x])}

    def pipeline():
        g, s = PIPE
        pr, rp = out / 'pipeline' / g / str(s), out / 'pipeline' / g / f'{s}_replay'
        k.run('pipeline', ev.episode_cmd(a.library, a.resource_path, cand(ev.P0, ARM), g, s, pr, 'pipeline'), pr, CAPS[g] + 15)
        pathlib.Path(f'{pr}.logits.npz').unlink(missing_ok=True)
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
    print(json.dumps({x: rec.get(x) for x in ('pass', 'identity', 'pipeline', 'errors', 'decisions', 'models')}, indent=1, default=str))
    return 0 if rec['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return e69.cmd_episode(argv)
    if argv and argv[0] == 'replay':
        return ev63.cmd_replay(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m174-cp2', 'm174-rest'):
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
    if a.mode.startswith('m174-'):
        return cmd_runner(a, a.mode[5:])
    if a.mode in ('shard-stops', 'seed-scan'):
        print(json.dumps(shard_stops(a.used) if a.mode == 'shard-stops' else seed_scan(), indent=1))
        return 0
    return {'step0': cmd_step0, 'collect': cmd_collect, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
