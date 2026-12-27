#!/usr/bin/env python3
"""M172 (LONG, lane A): the policy sees what the shield sees -- GAMES driver (offline part: m172_shield_inputs.py).

Brief claude/taisei-rsi-worker-brief-20261218-c.md, lane A 2 (supervisor Cycle 124).
Child = M169's evaluation child (pinned m169_safe_eval.py 8ebf80a9..., through it M163's learned-only child: argmax, native wall mask, skill head unforced, no shield,
no rule, read-only killer record, M169's skip loader), with ONE difference for the new arm: x[552:570] = the final shield's first-hit frames
(m172_shield_inputs.install_final) instead of M157's swept test. The M171 refit arm plays exactly as in M171 (swept inputs).
ARMS  NEW = the SAFE+SKIP refit of OWN-215 fitted on the new inputs (m172_shield_inputs export, three lineages);
      OLD = M169's committed SAFE+SKIP refit (M171's ARM, old inputs).
CP1   NEW only, M171's seeds on purpose (the control = M171's committed refit games, paid and known by then: disclosed): S5E, S5N, S6E, S4H, 192 pairs.
      Ratios of hits per 1,000 alive decisions, NEW / OLD, each summed over all games of the arm: LB = laser + body hits, ALL = every hit.
      PASS iff LB <= 0.75 AND ALL <= 0.92 AND D >= 0 (every clear genuine). FALSIFIED iff ALL >= 1.00 OR D <= -8. Else stop, the supervisor decides.
CP2   = final, both arms, fresh seeds 175812-175891: S3H, S4H, S5E, S5N, S6E, 16 seeds each in this order (caps 20k, 20k, 30k, 30k, 40k), 240 pairs.
      SUPPORTED iff D >= +16 AND R >= 1.04 AND every clear genuine AND the lowest-seed NEW clear of each row with a clear replays digest-equal.
      FALSIFIED iff D <= +2 OR R < 1.00. Else INDETERMINATE.
      CP2 opens on an M172 CP1 event (succeeded, cp1_unambiguous) or a later 'M172 Amendment A' citing it.
Value = cap if cleared else alive frames; D = NEW - OLD genuine clears; R = mean over the rows of the mean-value ratio.
Modes: episode / replay (children), step0, m172-cp1 / m172-cp2 (runner entries), shard-stops, collect, recompute.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
import m171_fresh_refit as m171  # noqa: E402  (M171's own loader for the control; it binds the pinned M169 child at import, rebound below)
import m172_shield_inputs as si  # noqa: E402

e69, ev65, ev63, ev, fec, read_gz, _wj = m171.e69, m171.ev65, m171.ev63, m171.ev, m171.fec, m171.read_gz, m171._wj
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M172', si.PREREG_MARK, 'M172 CP1', 'M172 Amendment A'
OUT_DIR, RESULTS, PARENTS = si.OUT_DIR, m171.RESULTS, m171.PARENTS
NEW, OLD = 'shield_in', 'refit'
WHO = (OLD, NEW)
SD = dict(m171.SD)
CAPS = dict(m171.CAPS)
ROWS = {'cp1': ('s5e', 's5n', 's6e', 's4h'), 'cp2': ('s3h', 's4h', 's5e', 's5n', 's6e')}
SEEDS = {'cp1': {g: list(m171.SEEDS[g]) for g in ROWS['cp1']}, 'cp2': {g: list(range(175812 + 16 * i, 175828 + 16 * i)) for i, g in enumerate(ROWS['cp2'])}}
PLAYED = {'cp1': (NEW,), 'cp2': WHO}
SHARDS = {'cp1': 9, 'cp2': 12}
JOBS = {'cp1': 'm172-cp1-20261218', 'cp2': 'm172-cp2-20261218'}
PIPE = ('s5e', 175453)
SCAN_BLOCKS, LANE_A = ((175812, 175891), (175453, 175458)), m171.LANE_A        # 175459 is named as the end of M171's scanned block
USED = m171.USED + [(175700, 175811)]
BUDGET, TOTAL_HARD_STOP = 12_500_000, 14_000_000
CP2_REPLAYS = sum(CAPS[g] + 15 for g in ROWS['cp2'])
LB_PASS, ALL_PASS, ALL_FALS, CP1_D, CP1_FALS_D = Fraction(75, 100), Fraction(92, 100), Fraction(1), 0, -8
CP2_D, CP2_R, CP2_FALS_D, CP2_FALS_R = 16, Fraction(104, 100), 2, Fraction(1)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


# ------------------------------------------------------------------ candidates and gates (tested)
def cand(p, who):
    return f'm172_{who}_of_{p}'


def parse(c):
    for w in WHO:
        if c in [cand(p, w) for p in PARENTS]:
            return w, int(c.split('_')[-1])
    raise ValueError(f'not an M172 candidate: {c}')


def model_path(c):
    w, p = parse(c)
    return si.model_file(p) if w == NEW else m171.model_path(m171.cand(p, m171.ARM))


def committed_model_sha(c):
    """NEW: file == models.json (exported after the gate PASS, logits equal to the fit). OLD: M171's gate (pinned sha, M169's models.json)."""
    w, p = parse(c)
    if w == OLD:
        return m171.committed_model_sha(m171.cand(p, m171.ARM))
    r, f = si.models_record().get(str(p)) or {}, si.model_file(p)
    return r['sha256'] if f.exists() and r.get('logits_equal') is True and r.get('sha256') == fec.sha256(f) else None


def gate_passed():
    f = OUT_DIR / 'gate' / 'gate.json'
    return f.exists() and json.loads(f.read_text()).get('verdict') == 'PASS'


def cp2_open(events):
    return e69.cp_open(events, CP1_MARK, 'CP1', 'cp1_unambiguous', AMEND_A_MARK)


def cp_allowed(cp, events):
    return ev.prereg_id(events) is not None and gate_passed() and (cp == 'cp1' or cp2_open(events))


def seed_allowed(c, g, seed, mode, events=None):
    w, p = parse(c)
    s = int(seed)
    if s in ev.SEALED or g not in SD:
        return False
    if mode == 'pipeline':
        return w == NEW and p == ev.P0 and (g, s) == PIPE
    if mode != 'run':
        return False
    evs = ev._events() if events is None else events
    return any(w in PLAYED[cp] and s in SEEDS[cp].get(g, ()) and cp_allowed(cp, evs) for cp in ROWS)


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_A, USED, TASK_ID, ev._events()) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


def bind():
    """M172's names on the pinned M163 module (as M169 / M171 bind theirs), then M169's recorder hook."""
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR, ARM=NEW, REF=OLD, WHO=WHO,
                     SWEPT=WHO, SD=SD, CAPS=CAPS, ME=ME, cand=cand, parse=parse, model_path=model_path, committed_model_sha=committed_model_sha,
                     training_passed=lambda: True, seed_allowed=seed_allowed).items():
        if not hasattr(ev63, k):
            raise SystemExit(f'm163_both_eval has no {k}')
        setattr(ev63, k, v)
    ev63.bind()
    if ev.install_window_recorder is not ev63.install_recorders:
        raise SystemExit('M172: unexpected recorder hook')
    ev.install_window_recorder = e69.install_recorders


bind()


def cmd_episode(argv):
    """OLD: M169's child unchanged (swept inputs). NEW: the same child with the final shield's frames as inputs; M157's record slot carries the new block's
    counts, so the pinned assemble() checks calls == decisions + 1 exactly as for the swept inputs."""
    w = parse(argv[argv.index('--cand') + 1])[0]
    if w == OLD:
        return e69.cmd_episode(argv)
    g = argv[argv.index('--row') + 1]
    ev.CAP, ev.EPW = CAPS[g], CAPS[g] + 15
    e69._PIPE['on'] = argv[argv.index('--set') + 1] == 'pipeline'
    rec, final = si.install_final()
    ev63.m157._SW['rec'] = rec
    prefix = argv[argv.index('--out-prefix') + 1]
    orig = os._exit

    def _exit(code):
        pathlib.Path(f'{prefix}.m172.json').write_text(json.dumps({'calls': rec.calls, 'resets': final.resets, 'block_ms': 1000 * rec.t_new / max(1, rec.calls)}) + '\n')
        if code == 0 and final.resets != [0]:
            code = 95
        orig(code)
    os._exit = _exit
    if e69._PIPE['on']:
        import numpy as np

        def save(code, _inner=os._exit):
            np.savez_compressed(f'{prefix}.frames.npz', frames=np.stack(rec.frames))
            _inner(code)
        os._exit = save
    return ev.cmd_episode(argv)


# ------------------------------------------------------------------ pure rules (tested)
def rates(eps, killers=None):
    """(hits, alive decisions) over episodes; killers = the hits counted (None = all)."""
    h = sum(len(e['window_anatomy']) if killers is None else sum(1 for _, k in e['killers'] if k in killers) for e in eps)
    return h, sum(int(e['report']['alive_frames']) for e in eps)


def cp1_rule(v, c, lb, al, all_genuine):
    """lb / al = ((hits, alive) NEW, (hits, alive) OLD) for laser + body hits / all hits."""
    m, qlb, qal = ev65.measures(v, c, ROWS['cp1'], NEW, OLD), e69.hit_ratio(*lb), e69.hit_ratio(*al)
    o = 'INTEGRITY_STOP' if not all_genuine else 'FALSIFIED' if qal >= ALL_FALS or m['D'] <= CP1_FALS_D else \
        'PASS' if qlb <= LB_PASS and qal <= ALL_PASS and m['D'] >= CP1_D else 'BORDERLINE'
    return {**m, 'ratio_laser_body': qlb, 'ratio_all': qal, 'verdict': o, 'self_continue': o == 'PASS', 'all_clears_genuine': bool(all_genuine),
            'thresholds': {'laser_body': LB_PASS, 'all': ALL_PASS, 'D': CP1_D, 'falsified': 'all >= 1.00 or D <= -8'}}


def cp2_rule(v, c, all_genuine, replays_ok):
    m = ev65.measures(v, c, ROWS['cp2'], NEW, OLD)
    cond = {'D': m['D'] >= CP2_D, 'R': m['R'] >= CP2_R, 'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= CP2_FALS_D or m['R'] < CP2_FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {**m, 'conditions': cond, 'verdict': o, 'thresholds': {'D': CP2_D, 'R': CP2_R, 'falsified': 'D <= 2 or R < 1.00'}}


# ------------------------------------------------------------------ queue and budget (tested)
def run_specs(cp):
    per, out = [(g, p) for p in PARENTS for g in ROWS[cp]], []
    for i in range(16):
        for k in range(len(per)):
            g, p = per[(7 * i + k) % len(per)]
            out += [(g, cand(p, w), *SD[g], SEEDS[cp][g][i], False, CAPS[g] + 15) for w in PLAYED[cp]]
    return out


def shard_worst(cp, i):
    return sum(s[-1] for s in fec.shard_of(run_specs(cp), i, SHARDS[cp]))


def shard_stops(cp, used):
    reserve = CP2_REPLAYS if cp == 'cp2' else 0
    share = (TOTAL_HARD_STOP - int(used) - reserve) // SHARDS[cp]
    stops = {i: min(shard_worst(cp, i), share) for i in range(SHARDS[cp])}
    return {'ok': share > 0, 'stops': stops, 'used': int(used), 'reserve': reserve, 'total_if_all_stop': int(used) + sum(stops.values()) + reserve}


def checks_passed():
    f = OUT_DIR / 'checks' / 'eval' / 'checks.json'
    return gate_passed() and f.exists() and json.loads(f.read_text()).get('pass') is True


def cmd_runner(a, cp):
    if not cp_allowed(cp, ev._events()) or not checks_passed():
        sys.exit(f'M172 {cp} is not open: preregistration, gate, step 0 or CP1 missing')
    if any(committed_model_sha(cand(p, w)) is None for p in PARENTS for w in PLAYED[cp]):
        sys.exit('model not committed')
    if int(a.hard_stop) > shard_worst(cp, a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, ev.shim(), fec.shard_of(run_specs(cp), a.shard, SHARDS[cp]), cp, int(a.shard), arm='learned')


# ------------------------------------------------------------------ worker side
def load(cp, out_dir=OUT_DIR):
    """{(row, who, lineage, seed): episode}. CP1's OLD = M171's committed refit games (its own loader)."""
    out = {}
    if cp == 'cp1':
        for (g, w, p, s), e in m171.load(rows=ROWS['cp1']).items():
            if w == m171.ARM:
                out[(g, OLD, p, s)] = e
    for g in ROWS[cp]:
        for p in PARENTS:
            for w in PLAYED[cp]:
                c, h = cand(p, w), committed_model_sha(cand(p, w))
                for s in SEEDS[cp][g]:
                    f = pathlib.Path(out_dir) / cp / g / c / 'learned' / f'{s}.json'
                    if not f.exists():
                        raise SystemExit(f'INCOMPLETE: {f} missing')
                    e = json.loads(f.read_text())
                    if h is None or (e['task'], e['cand'], e['row'], e['seed'], e['cap'], e['model_sha256']) != (TASK_ID, c, g, s, CAPS[g], h) or e.get('swept_inputs') is None:
                        raise SystemExit(f'episode record mismatch {f}')
                    out[(g, w, p, s)] = dict(e, prefix=str(f)[:-5])
    return out


def compute(cp, replays=None, out_dir=OUT_DIR):
    eps, rows = load(cp, out_dir), ROWS[cp]
    won = {k: bool(e['cleared'] and e['genuine']) for k, e in eps.items()}
    v = {g: {w: [eps[(g, w, p, s)]['value'] for p in PARENTS for s in SEEDS[cp][g]] for w in WHO} for g in rows}
    c = {g: {w: sum(won[(g, w, p, s)] for p in PARENTS for s in SEEDS[cp][g]) for w in WHO} for g in rows}
    gen = all(e['genuine'] for e in eps.values() if e['cleared'])

    def sub(w, g=None, p=None):
        return [e for k, e in eps.items() if k[1] == w and g in (None, k[0]) and p in (None, k[2])]
    if cp == 'cp1':
        r = cp1_rule(v, c, (rates(sub(NEW), si.KILLERS), rates(sub(OLD), si.KILLERS)), (rates(sub(NEW)), rates(sub(OLD))), gen)
    else:
        need = {g for g in rows if c[g][NEW]}
        r = cp2_rule(v, c, gen, replays is not None and set(replays) == need and all(x['pass'] for x in replays.values()))
    q = lambda kill=None, **kw: e69.hit_ratio(rates(sub(NEW, **kw), kill), rates(sub(OLD, **kw), kill)) if rates(sub(OLD, **kw), kill)[0] else None   # noqa: E731
    r.update(task=TASK_ID, checkpoint=cp.upper(), episodes=len(eps), replays=replays, clears=c,
             decisions_played_here=sum(e['decisions'] for k, e in eps.items() if e['task'] == TASK_ID),
             ratio_by_row={g: {'all': q(g=g), 'laser_body': q(si.KILLERS, g=g)} for g in rows}, ratio_by_lineage={str(p): {'all': q(p=p), 'laser_body': q(si.KILLERS, p=p)} for p in PARENTS},
             paired={g: ev.paired({k[2:]: x for k, x in won.items() if k[:2] == (g, NEW)}, {k[2:]: x for k, x in won.items() if k[:2] == (g, OLD)}) for g in rows},
             clears_by_lineage={g: {w: {str(p): sum(won[(g, w, p, s)] for s in SEEDS[cp][g]) for p in PARENTS} for w in WHO} for g in rows},
             table={w: m171.side_table(sub(w)) for w in WHO}, table_by_row={g: {w: m171.side_table(sub(w, g)) for w in WHO} for g in rows},
             table_by_lineage={str(p): {w: m171.side_table(sub(w, p=p)) for w in WHO} for p in PARENTS},
             not_genuine=[list(k) for k, e in eps.items() if e['cleared'] and not e['genuine']])
    return r, eps


def cmd_collect(a):
    cp, reps = a.cp, None
    fec.collect_outputs(RESULTS / JOBS[cp], cp, OUT_DIR / cp)
    _, eps = compute(cp)
    if cp == 'cp2':
        reps = {}
        for g in ROWS[cp]:
            k = sorted((s, p) for (gg, w, p, s), e in eps.items() if gg == g and w == NEW and e['cleared'] and e['genuine'])
            if k:
                ev.EPW = CAPS[g] + 15
                reps[g] = ev.replay(a.library, a.resource_path, eps[(g, NEW, k[0][1], k[0][0])]['prefix'], OUT_DIR / 'replays' / g)
        _wj(OUT_DIR / 'replays.json', reps)
    r, _ = compute(cp, reps)
    _wj(OUT_DIR / f'{cp}.json', ev.jsonable(r))
    print(json.dumps(ev.jsonable({k: x for k, x in r.items() if not k.startswith('table_by')}), indent=1))
    return 0


def cmd_recompute(a):
    reps = json.loads((OUT_DIR / 'replays.json').read_text()) if a.cp == 'cp2' else None
    same = ev.jsonable(compute(a.cp, reps)[0]) == json.loads((OUT_DIR / f'{a.cp}.json').read_text())
    print(json.dumps({'recompute_equal': same}))
    return 0 if same else 1


# ------------------------------------------------------------------ step 0 of the games
def step0_pass(rec):
    p = rec.get('pipeline') or {}
    return bool(not rec['errors'] and rec['seed_scan']['free'] and all(rec['models'].values()) and p.get('inputs_are_frames') is True and p.get('logits_equal') is True
                and p.get('resets') == [0] and p.get('calls') == p.get('decisions', -2) + 1 and p.get('cap') == CAPS[PIPE[0]] and (p.get('replay') or {}).get('pass') is True)


def cmd_step0(a):
    """One NEW pipeline game (48600, S5E 175453, not counted): the policy's inputs x[552:570] = encoded(the new block's frames) on every decision, the child's
    logits = the fit code's model on those inputs, one history start, digest-equal replay; seed scan; models."""
    import numpy as np
    import torch
    m171.child_env()
    out, work = OUT_DIR / 'checks' / 'eval', pathlib.Path(a.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    rec = {'task': TASK_ID, 'driver_sha256': fec.sha256(__file__), 'inputs_driver_sha256': fec.sha256(si.__file__), 'library_sha256': fec.sha256(a.library),
           'seed_scan': seed_scan(), 'models': {cand(p, w): committed_model_sha(cand(p, w)) for p in PARENTS for w in WHO}, 'errors': []}
    if not rec['seed_scan']['free'] or not all(rec['models'].values()):
        _wj(out / 'checks.json', rec)
        sys.exit(json.dumps({k: rec[k] for k in ('seed_scan', 'models')}, indent=1))
    sh = ev.shim('pipeline')
    k = fec.Checks(sh, out / 'budget.json', 2 * (CAPS[PIPE[0]] + 15))
    g, s = PIPE
    pr, rp = out / 'pipeline' / g / str(s), out / 'pipeline' / g / f'{s}_replay'
    try:
        k.run('pipeline', ev.episode_cmd(a.library, a.resource_path, cand(ev.P0, NEW), g, s, pr, 'pipeline'), pr, CAPS[g] + 15)
        e, m = json.loads(pathlib.Path(f'{pr}.json').read_text()), json.loads(pathlib.Path(f'{pr}.m172.json').read_text())
        z, F = np.load(f'{pr}.logits.npz'), np.load(f'{pr}.frames.npz')['frames']
        rows = read_gz(f'{pr}.tti.jsonl.gz')
        rf = si.rf_mod()
        m168 = rf.at_lineage(ev.P0)
        model = m168.skip_policy(m168.load_own())
        model.load_state_dict(torch.load(si.job_dir(ev.P0) / 'fit_safe_skip_m172.pt', weights_only=False)['state'])
        model.eval()
        with torch.no_grad():
            mine = np.stack([model(torch.as_tensor(x).unsqueeze(0))[0][0].numpy() for x in z['x']])
        k.run('replay', ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pr), '--out-prefix', str(rp)], rp, e['decisions'] + 15)
        rec['pipeline'] = {'row': g, 'seed': s, 'cap': e['cap'], 'cleared': e['cleared'], 'decisions': e['decisions'], 'deaths': int(e['report']['deaths']), 'killers': e['killers'],
                           'calls': m['calls'], 'resets': m['resets'], 'block_ms': m['block_ms'],
                           'inputs_are_frames': bool(len(z['x']) == e['decisions'] == len(rows) and np.array_equal(z['x'][:, si.TTI], si.encoded(F[:len(z['x'])]))),
                           'logits_equal': bool(np.array_equal(mine, z['lg'])), 'replay': json.loads(pathlib.Path(f'{rp}.json').read_text())}
        for f in (f'{pr}.logits.npz', f'{pr}.frames.npz'):
            pathlib.Path(f).rename(work / pathlib.Path(f).name)     # tens of MB; the comparison is recorded
    except Exception as x:                                          # noqa: BLE001
        rec['errors'].append(repr(x))
    rec['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    rec['pass'] = step0_pass(rec)
    _wj(out / 'checks.json', rec)
    print(json.dumps({x: rec.get(x) for x in ('pass', 'pipeline', 'errors', 'decisions')}, indent=1, default=str))
    return 0 if rec['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    if argv and argv[0] == 'replay':
        return ev63.cmd_replay(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m172-cp1', 'm172-cp2'):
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
        if name in ('collect', 'recompute', 'shard-stops'):
            s.add_argument('--cp', choices=sorted(ROWS), required=True)
        if name == 'shard-stops':
            s.add_argument('--used', type=int, required=True)
    a = ap.parse_args(argv)
    if a.mode.startswith('m172-'):
        return cmd_runner(a, a.mode[-3:])
    if a.mode in ('shard-stops', 'seed-scan'):
        print(json.dumps(shard_stops(a.cp, a.used) if a.mode == 'shard-stops' else seed_scan(), indent=1))
        return 0
    return {'step0': cmd_step0, 'collect': cmd_collect, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
