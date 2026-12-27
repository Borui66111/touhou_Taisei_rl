#!/usr/bin/env python3
"""M169 (LONG, lane B): learned-only games of the refits (SAFE+SKIP v CE) and of SAFE-215 v OWN-215 -- EVALUATION driver (offline part: m169_safe_refit.py).

Brief claude/taisei-rsi-worker-brief-20261218-b.md, lane B 1 (supervisor Cycle 123).
Child = M163's evaluation child, unchanged, through M165's pinned driver (m165_own_eval.py): policy argmax, native wall mask, skill head unforced under the native
skill mask, no shield, no rule, swept contact test in the 18 time-to-impact inputs, read-only killer record; M169's names, gates and criteria rebound.
The one addition: torch_ppo.load_policy reads checkpoints with `skip.weight` (m169_safe_refit.install_skip_loader); other checkpoints load as before.
ARMS / SEEDS (value = cap if cleared else alive frames; D = ARM - REF genuine clears; R = mean over the rows of the mean-value ratio; three lineages)
  CP1  ARM = SAFE+SKIP refit, REF = CE refit, both played here, M163's CP2 seeds on purpose: S3H 175360-375, S4H 175400-415 (20,000), S5E 175420-435 (30,000); 144 pairs.
       Q = (hits per 1,000 alive decisions of the ARM, summed over all its games) / (the same of the REF).
       PASS iff Q <= 0.85 AND D >= 0 AND every clear genuine. FALSIFIED iff Q >= 0.95 OR D <= -8. Else stop, the supervisor decides.
  CP2  ARM = SAFE-215 (trained after a CP1 PASS), REF = OWN-215 (M165's committed CP2 games), M163's whole CP2 block, 240 pairs.
       PASS iff D >= +16 AND R >= 1.04 AND every clear genuine. FALSIFIED iff D <= +2 OR R < 1.00. Else stop.
  CP3  = final, both arms, fresh seeds 182416-182495: S3N, S3H, S4N, S4H, S5E, 16 each in this order, 240 pairs.
       SUPPORTED iff D >= +16 AND R >= 1.04 AND every clear genuine AND the lowest-seed ARM clear of each row replays digest-equal. FALSIFIED iff D <= +2 OR R < 1.00.
  CP2 opens on an M169 CP1 event (succeeded, cp1_unambiguous) and the passing training report; CP3 on an M169 CP2 event (succeeded, cp2_unambiguous).
Modes: episode / replay (children), step0, recheck, m169-cp1 / -cp2 / -cp3 (runner entries, --shard), shard-stops, seed-scan, collect, recompute.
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
    raise SystemExit('M169: the pinned m165_own_eval.py differs')
import m165_own_eval as ev65  # noqa: E402  (pinned; M163's module below it gets M169's names)
import m169_safe_refit as rf  # noqa: E402

ev63, ev, fec, m149, read_gz, _wj = ev65.ev63, ev65.ev, ev65.fec, ev65.m149, ev65.read_gz, ev65._wj
TASK_ID, PREREG_MARK, CP1_MARK, CP2_MARK, AMEND_A_MARK, AMEND_B_MARK = 'M169', rf.PREREG_MARK, 'M169 CP1', 'M169 CP2', 'M169 Amendment A', 'M169 Amendment B'
OUT_DIR, M165_OUT, RESULTS, PARENTS, OWN_DIR = rf.OUT_DIR, ev65.OUT_DIR, ev65.RESULTS, rf.PARENTS, dict(rf.m168.CTRL_DIR)
CE, SKIP, SAFE, OWN = rf.CE, rf.SKIP, 'safe215', 'own215'
WHO = (CE, SKIP, SAFE, OWN)
SD, CAPS, M163_SEEDS = ev65.SD, ev65.CAPS, ev65.SEEDS['cp2']
ROWS = {'cp1': ('s3h', 's4h', 's5e'), 'cp2': ev65.ROWS['cp2'], 'cp3': ev65.ROWS['cp2']}
SEEDS = {'cp1': {g: M163_SEEDS[g] for g in ROWS['cp1']}, 'cp2': dict(M163_SEEDS),
         'cp3': {g: list(range(182416 + 16 * i, 182432 + 16 * i)) for i, g in enumerate(('s3n', 's3h', 's4n', 's4h', 's5e'))}}
PAIR = {'cp1': (CE, SKIP), 'cp2': (OWN, SAFE), 'cp3': (OWN, SAFE)}  # (REF, ARM)
PLAYED = {'cp1': (CE, SKIP), 'cp2': (SAFE,), 'cp3': (OWN, SAFE)}
SHARDS = {'cp1': 9, 'cp2': 6, 'cp3': 12}
JOBS = {'cp1': 'm169-cp1-20261218', 'cp2': 'm169-cp2-20261218', 'cp3': 'm169-cp3-20261218'}
TRAIN_JOB = 'm169-train-20261218'
PIPE = {SKIP: ('s5e', 187550), CE: ('s4h', 187551)}
IDENT, IDENT_CAND = ('s3h', 187420), 'm165_own215_of_48600'         # a committed OWN-215 episode of M165's CP1 (made on an AMD runner)
IDENT2 = ('s3n', 187333)                                            # the same model, made on an Intel runner: strict comparison on an Intel machine (`recheck`)
SCAN_BLOCKS, LANE_B = ((187550, 187559), (182416, 182495)), (180000, 189999)
USED = [(180000, 182415), (183000, 187549), (187980, 188455)]
CHECKS_LIMIT = 130_000                                              # worst 20,015 + 2 x 30,015 + 2 x 20,015
BUDGET, TOTAL_HARD_STOP = 19_500_000, 20_000_000
CP3_REPLAYS = sum(CAPS[g] + 15 for g in ROWS['cp3'])
Q_PASS, Q_FALS, CP1_D, CP1_FALS_D = Fraction(85, 100), Fraction(95, 100), 0, -8
CP2_D, CP2_R, CP2_FALS_D, CP2_FALS_R = 16, Fraction(104, 100), 2, Fraction(1)
BOOT, BOOT_SEED = 10_000, 169
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


# ------------------------------------------------------------------ candidates and gates (tested)
def cand(p, who):
    return f'm169_{who}_of_{p}'


def parse(c):
    if c == IDENT_CAND:
        return 'ident', 48600
    for w in WHO:
        if c in [cand(p, w) for p in PARENTS]:
            return w, int(c.split('_')[-1])
    raise ValueError(f'not an M169 candidate: {c}')


def safe_dir(p):
    return RESULTS / TRAIN_JOB / f'train-safe-{p}' / f'm169_safe_of_{p}'


def model_path(c):
    w, p = parse(c)
    return rf.model_file(p, w) if w in (CE, SKIP) else (safe_dir(p) if w == SAFE else OWN_DIR[p]) / 'cp1_model_phase215.pt'


def training_passed():
    f = OUT_DIR / 'train' / 'train.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def committed_model_sha(c):
    """Refits: file == models.json (written by the export after the gate PASS). Trained models: file == state == runner manifest + the task's passing report."""
    w, p = parse(c)
    f = model_path(c)
    if not f.exists():
        return None
    if w in (CE, SKIP):
        r = rf.models_record().get(f'{p}_{w}') or {}
        return r['sha256'] if r.get('logits_equal') is True and r.get('sha256') == fec.sha256(f) else None
    h = m149._gated_sha(f, 215)
    if h is None or fec.sha256(f) != h:
        return None
    ok = training_passed() if w == SAFE else json.loads((M165_OUT / 'train' / 'train.json').read_text()).get('pass') is True
    return h if ok else None


def cp_open(events, mark, cp, key, amend):
    """As M153's cp2_open: the first event of that checkpoint is an unambiguous success, or a later amendment cites it."""
    for i, e in enumerate(events):
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(mark) and m.get('checkpoint') == cp:
            return (e.get('status') == 'succeeded' and m.get(key) is True) or any(
                x.get('kind') == 'experiment_plan' and str(x.get('intervention', '')).startswith(amend) and e['event_id'] in x.get('parent_ids', []) for x in events[i + 1:])
    return False


def cp1_passed(events):
    return cp_open(events, CP1_MARK, 'CP1', 'cp1_unambiguous', AMEND_A_MARK)


def cp2_passed(events):
    return cp_open(events, CP2_MARK, 'CP2', 'cp2_unambiguous', AMEND_B_MARK)


def cp_allowed(cp, events):
    return ev.prereg_id(events) is not None and (cp == 'cp1' or cp1_passed(events)) and (cp != 'cp3' or cp2_passed(events))


def seed_allowed(c, g, seed, mode, events=None):
    w, p = parse(c)
    s = int(seed)
    if s in ev.SEALED or g not in SD:
        return False
    if mode == 'identity':
        return w == 'ident' and (g, s) in (IDENT, IDENT2)
    if mode == 'pipeline':
        return p == ev.P0 and PIPE.get(w) == (g, s)
    if mode != 'run' or w == 'ident':
        return False
    evs = ev._events() if events is None else events
    return any(w in PLAYED[cp] and s in SEEDS[cp].get(g, ()) and cp_allowed(cp, evs) for cp in ROWS)


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_B, USED, TASK_ID, ev._events()) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


# ------------------------------------------------------------------ child layers
_PIPE = {'on': False}


def install_recorders(prefix):
    """M163's recorders + the skip loader (after the recipe's own loader patch); step-0 pipelines: every input and movement logit the child used."""
    ev63.install_recorders(prefix)
    rf.install_skip_loader()
    if not _PIPE['on']:
        return
    import numpy as np
    import torch
    from native_rl import torch_ppo
    xs, ls = [], []

    def hook(mod, inp, out):
        if isinstance(mod, torch_ppo.SkillActorCritic):
            xs.append(inp[0].detach()[0].numpy().copy())
            ls.append(out[0].detach()[0].numpy().copy())
    torch.nn.modules.module.register_module_forward_hook(hook)

    class Logits(torch_ppo.TaiseiEnv):
        def __exit__(self, *exc):
            np.savez(f'{prefix}.logits.npz', x=np.stack(xs), lg=np.stack(ls))
            return super().__exit__(*exc)
    torch_ppo.TaiseiEnv = Logits


def bind():
    """M169's names on the pinned M163 module, then its own bind() onto M153's (as M165 does). Every function of the child reads these globals."""
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR, ARM=SKIP, REF=CE, WHO=WHO,
                     SWEPT=WHO + ('ident',), ME=ME, cand=cand, parse=parse, model_path=model_path, committed_model_sha=committed_model_sha,
                     training_passed=training_passed, seed_allowed=seed_allowed).items():
        if not hasattr(ev63, k):
            raise SystemExit(f'm163_both_eval has no {k}')
        setattr(ev63, k, v)
    ev63.bind()
    if ev.install_window_recorder is not ev63.install_recorders:
        raise SystemExit('M169: unexpected recorder hook')
    ev.install_window_recorder = install_recorders


bind()


def cmd_episode(argv):
    _PIPE['on'] = argv[argv.index('--set') + 1] == 'pipeline'
    return ev63.cmd_episode(argv)


# ------------------------------------------------------------------ pure rules (tested)
def rate(eps):
    """(hits, alive decisions) over episodes."""
    return sum(len(e['window_anatomy']) for e in eps), sum(int(e['report']['alive_frames']) for e in eps)


def hit_ratio(arm, ref):
    """(hits, alive) x 2 -> exact ratio of the hit rates."""
    return Fraction(arm[0] * ref[1], arm[1] * ref[0])


def cp1_rule(v, c, arm, ref, all_genuine):
    """arm / ref = (hits, alive decisions) summed over all games of the arm."""
    m, q = ev65.measures(v, c, ROWS['cp1'], SKIP, CE), hit_ratio(arm, ref)
    o = 'INTEGRITY_STOP' if not all_genuine else 'FALSIFIED' if q >= Q_FALS or m['D'] <= CP1_FALS_D else 'PASS' if q <= Q_PASS and m['D'] >= CP1_D else 'BORDERLINE'
    return {**m, 'Q': q, 'hits': {CE: ref[0], SKIP: arm[0]}, 'alive': {CE: ref[1], SKIP: arm[1]}, 'verdict': o, 'self_continue': o == 'PASS', 'all_clears_genuine': bool(all_genuine),
            'thresholds': {'Q': Q_PASS, 'D': CP1_D, 'falsified': 'Q >= 0.95 or D <= -8'}}


def game_rule(cp, v, c, all_genuine, replays_ok=None):
    """CP2 (PASS) and CP3 (SUPPORTED, needs the replays too)."""
    m = ev65.measures(v, c, ROWS[cp], SAFE, OWN)
    good = m['D'] >= CP2_D and m['R'] >= CP2_R and all_genuine and (cp == 'cp2' or bool(replays_ok))
    o = 'INTEGRITY_STOP' if not all_genuine else 'FALSIFIED' if m['D'] <= CP2_FALS_D or m['R'] < CP2_FALS_R else \
        ('PASS' if cp == 'cp2' else 'SUPPORTED') if good else 'BORDERLINE' if cp == 'cp2' else 'INDETERMINATE'
    return {**m, 'verdict': o, 'all_clears_genuine': bool(all_genuine), 'thresholds': {'D': CP2_D, 'R': CP2_R, 'falsified': 'D <= 2 or R < 1.00'}}


def resampled_ratio(cells, n=BOOT, seed=BOOT_SEED):
    """Report only. cells = {(row, seed index): ((hits, alive) ARM, (hits, alive) REF)} over the lineages; seeds resampled within each row, both arms together."""
    import random
    rng, rows, out = random.Random(seed), sorted({g for g, _ in cells}), []
    by = {g: [cells[k] for k in sorted(cells) if k[0] == g] for g in rows}
    for _ in range(n):
        t = [0, 0, 0, 0]
        for g in rows:
            for x in rng.choices(by[g], k=len(by[g])):
                t = [t[0] + x[0][0], t[1] + x[0][1], t[2] + x[1][0], t[3] + x[1][1]]
        out.append(t[0] * t[3] / (t[1] * t[2]) if t[1] * t[2] else float('inf'))
    out.sort()
    return {'n': n, 'seed': seed, 'low_2_5': out[int(.025 * n)], 'median': out[n // 2], 'high_97_5': out[int(.975 * n) - 1]}


# ------------------------------------------------------------------ queue and budget (tested)
def run_specs(cp):
    """Seed-major [(row, cand, stage, diff, seed, dev, worst)]; the order rotates with the seed index."""
    per = [(g, w, p) for p in PARENTS for g in ROWS[cp] for w in PLAYED[cp]]
    return [(g, cand(p, w), *SD[g], SEEDS[cp][g][i], False, CAPS[g] + 15) for i in range(16) for g, w, p in (per[(7 * i + k) % len(per)] for k in range(len(per)))]


def shard_worst(cp, i):
    return sum(s[-1] for s in fec.shard_of(run_specs(cp), i, SHARDS[cp]))


def shard_stops(cp, used):
    """Per-shard stop = min(its own worst case, its equal share of what is left below the hard stop after the CP3 replay reserve)."""
    reserve = CP3_REPLAYS if cp == 'cp3' else 0
    share = (TOTAL_HARD_STOP - int(used) - reserve) // SHARDS[cp]
    stops = {i: min(shard_worst(cp, i), share) for i in range(SHARDS[cp])}
    return {'ok': share > 0, 'stops': stops, 'used': int(used), 'reserve': reserve, 'total_if_all_stop': int(used) + sum(stops.values()) + reserve}


def checks_passed():
    f = [OUT_DIR / 'offline' / 'gate.json', OUT_DIR / 'checks' / 'eval' / 'checks.json']
    return all(x.exists() for x in f) and json.loads(f[0].read_text())['verdict'] == 'PASS' and json.loads(f[1].read_text()).get('pass') is True


def cmd_runner(a, cp):
    if not cp_allowed(cp, ev._events()) or not checks_passed() or (cp != 'cp1' and not training_passed()):
        sys.exit(f'M169 {cp} is not open: preregistration, step 0, the earlier checkpoint or the training report is missing')
    if any(committed_model_sha(cand(p, w)) is None for p in PARENTS for w in PLAYED[cp]):
        sys.exit('model not committed')
    if int(a.hard_stop) > shard_worst(cp, a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, ev.shim(), fec.shard_of(run_specs(cp), a.shard, SHARDS[cp]), cp, int(a.shard), arm='learned')


# ------------------------------------------------------------------ worker side
def load(cp, out_dir=OUT_DIR, m165=M165_OUT):
    """{(row, who, lineage, seed): episode}; every episode of the design must be there with the committed model, cap and inputs."""
    out = {}
    for g in ROWS[cp]:
        for p in PARENTS:
            for w in PAIR[cp]:
                here = w in PLAYED[cp]
                c, h = cand(p, w) if here else f'm165_own215_of_{p}', committed_model_sha(cand(p, w))
                for s in SEEDS[cp][g]:
                    f = (pathlib.Path(out_dir) / cp if here else pathlib.Path(m165) / 'cp2') / g / c / 'learned' / f'{s}.json'
                    if not f.exists():
                        raise SystemExit(f'INCOMPLETE: {f} missing')
                    e = json.loads(f.read_text())
                    if h is None or (e['cand'], e['row'], e['seed'], e['cap'], e['model_sha256']) != (c, g, s, CAPS[g], h) or e.get('swept_inputs') is None:
                        raise SystemExit(f'episode record mismatch {f}')
                    out[(g, w, p, s)] = dict(e, prefix=str(f)[:-5])
    return out


def side_table(eps):
    """The report's numbers of one group of games. unsafe_in_play = share of the alive decisions whose played move the shield would have overridden by a free one."""
    a = ev65.alarm_table(eps)
    h = ev63.hit_rates(eps)
    return {'games': len(eps), 'clears': sum(e['cleared'] and e['genuine'] for e in eps), 'hits_per_1000': h['per_1000'], 'by_killer': h['by_killer'], 'alarms': a,
            'unsafe_in_play': a['override_decisions'] / a['alive'], 'recall': ev.recall([e['window_anatomy'] for e in eps]), 'mean_value': sum(e['value'] for e in eps) / len(eps)}


def committed_controls():
    """OWN-215, DBS-215 and DBT-179 on CP1's rows and seeds: M165's and M163's committed CP2 games through M165's own loader."""
    keep = ev63.OUT_DIR
    ev63.OUT_DIR = ev65.M163_OUT                                    # M165's gate asks M163's own training report, which reads this (rebound) name
    try:
        return {k: e for k, e in ev65.load('cp2', False).items() if k[0] in ROWS['cp1']}
    finally:
        ev63.OUT_DIR = keep


def compute(cp, replays=None, out_dir=OUT_DIR):
    (ref, arm), rows = PAIR[cp], ROWS[cp]
    eps, ks = load(cp, out_dir), [(p, i) for p in PARENTS for i in range(16)]
    at = lambda g, w, p, i: eps[(g, w, p, SEEDS[cp][g][i])]         # noqa: E731
    v = {g: {w: [at(g, w, p, i)['value'] for p, i in ks] for w in PAIR[cp]} for g in rows}
    won = {g: {w: {(p, i): at(g, w, p, i)['cleared'] and at(g, w, p, i)['genuine'] for p, i in ks} for w in PAIR[cp]} for g in rows}
    c, gen = {g: {w: sum(won[g][w].values()) for w in PAIR[cp]} for g in rows}, all(e['genuine'] for e in eps.values() if e['cleared'])

    def sub(w, g=None, p=None, src=eps):
        return [e for k, e in src.items() if k[1] == w and g in (None, k[0]) and p in (None, k[2])]
    if cp == 'cp1':
        r = cp1_rule(v, c, rate(sub(arm)), rate(sub(ref)), gen)
    else:
        r = game_rule(cp, v, c, gen, None if replays is None else len(replays) == sum(c[g][arm] > 0 for g in rows) and all(x['pass'] for x in replays.values()))
    cells = {(g, i): tuple(rate([at(g, w, p, i) for p in PARENTS]) for w in (arm, ref)) for g in rows for i in range(16)}
    q = lambda **kw: hit_ratio(rate(sub(arm, **kw)), rate(sub(ref, **kw))) if rate(sub(ref, **kw))[0] else None        # noqa: E731
    r.update(task=TASK_ID, checkpoint=cp.upper(), episodes=len(eps), decisions_played_here=sum(e['decisions'] for e in eps.values() if e['task'] == TASK_ID), replays=replays,
             hit_ratio_by_row={g: q(g=g) for g in rows}, hit_ratio_by_lineage={str(p): q(p=p) for p in PARENTS}, hit_ratio_seeds_resampled=resampled_ratio(cells),
             paired={g: ev.paired(won[g][arm], won[g][ref]) for g in rows},
             clears_by_lineage={g: {w: {str(p): sum(won[g][w][(p, i)] for i in range(16)) for p in PARENTS} for w in PAIR[cp]} for g in rows},
             table={w: side_table(sub(w)) for w in PAIR[cp]}, table_by_row={g: {w: side_table(sub(w, g)) for w in PAIR[cp]} for g in rows},
             table_by_lineage={str(p): {w: side_table(sub(w, p=p)) for w in PAIR[cp]} for p in PARENTS},
             description={g: {w: ev.describe(sub(w, g)) for w in PAIR[cp]} for g in rows},
             not_genuine=[list(k) for k, e in eps.items() if e['cleared'] and not e['genuine']])
    if cp == 'cp1':
        k = committed_controls()
        r['committed_on_the_same_seeds'] = {w: {'all': side_table(sub(w, src=k)), **{g: side_table(sub(w, g, src=k)) for g in rows}} for w in ev65.COMPARED['cp2']}
    return r, eps


def cmd_collect(a):
    cp, reps = a.cp, None
    fec.collect_outputs(RESULTS / JOBS[cp], cp, OUT_DIR / cp)
    _, eps = compute(cp)
    if cp == 'cp3':
        reps = {}
        for g in ROWS[cp]:                                          # lowest-seed ARM clear of each row
            k = sorted((s, p) for (gg, w, p, s), e in eps.items() if gg == g and w == SAFE and e['cleared'] and e['genuine'])
            if k:
                ev.EPW = CAPS[g] + 15
                reps[g] = ev.replay(a.library, a.resource_path, eps[(g, SAFE, k[0][1], k[0][0])]['prefix'], OUT_DIR / 'replays' / g)
        _wj(OUT_DIR / 'replays.json', reps)
    r, _ = compute(cp, reps)
    _wj(OUT_DIR / f'{cp}.json', ev.jsonable(r))
    print(json.dumps(ev.jsonable({k: r.get(k) for k in ('verdict', 'Q', 'D', 'R', 'hits', 'alive', 'per_row', 'paired', 'hit_ratio_by_row', 'hit_ratio_by_lineage', 'hit_ratio_seeds_resampled',
                                                       'clears_by_lineage', 'table', 'not_genuine', 'decisions_played_here')}), indent=1))
    return 0


def cmd_recompute(a):
    reps = json.loads((OUT_DIR / 'replays.json').read_text()) if a.cp == 'cp3' else None
    same = ev.jsonable(compute(a.cp, reps)[0]) == json.loads((OUT_DIR / f'{a.cp}.json').read_text())
    print(json.dumps({'recompute_equal': same}))
    return 0 if same else 1


def child_logits(npz, p, arm, rows, record):
    """The child's logits against the FIT code's model on the child's own inputs, one row at a time (batch 1, as played), and the played move against them."""
    import numpy as np
    import torch
    z, model = np.load(npz), rf.fit_model(p, arm)
    with torch.no_grad():
        mine = np.stack([model(torch.as_tensor(x).unsqueeze(0))[0][0].numpy() for x in z['x']])
    free = [int(np.argmax(l)) for l in z['lg']]
    r = {'decisions': len(z['x']), 'rows_different': int((mine != z['lg']).any(1).sum()), 'skip_active_rows': int(z['x'][:, rf.TTI].any(1).sum()),
         'played_equals_unmasked_best': sum(a == int(b[1]) for a, b in zip(free, rows)), 'model_sha256': record['model_sha256']}
    r['ok'] = r['rows_different'] == 0 and r['decisions'] == record['decisions'] == len(rows)
    return r


def identity_ok(i, j):
    """Pure (tested). i: the AMD-made episode; everything equal, the logged P(Bomb) alone may differ, by at most two units of its last logged digit (1e-6; M163's rule,
    read in units because 2e-6 is not exact in floating point). j: the Intel-made episode; equal on every field and row, nothing excused."""
    return bool(i.get('report_equal') is True and i.get('record_equal') is True and i.get('rows_equal_but_p_bomb') is True and round(i['p_bomb_max_abs_diff'] * 1e6) <= 2
                and abs(i['p_bomb_max_abs_diff'] * 1e6 - round(i['p_bomb_max_abs_diff'] * 1e6)) < 1e-6 and j.get('report_equal') is True and j.get('rows_equal') is True
                and j.get('whole_record_equal') is True)


def step0_pass(rec):
    i, j, pl = rec.get('identity') or {}, rec.get('identity_intel') or {}, rec.get('pipelines') or {}
    return bool(not rec['errors'] and rec['seed_scan']['free'] and all(rec['models'].values()) and bool(i) and identity_ok(i, j)
                and sorted(pl) == sorted(PIPE) and all(x['independent_checked'] == x['decisions'] + 1 and x['independent_mismatches'] == 0 and x['cap'] == CAPS[PIPE[w][0]]
                                                       and x['logits']['ok'] is True and x['replay'].get('pass') is True for w, x in pl.items()))


def cmd_recheck(a):
    """Step 0 once more from its recorded episodes plus ONE new one: the strict identity on an Intel-made committed episode. The first verdict stays in the record."""
    f, work = OUT_DIR / 'checks' / 'eval' / 'checks.json', pathlib.Path(a.work_dir)
    rec = json.loads(f.read_text())
    if 'first_verdict' in rec or rec['pass']:
        sys.exit('nothing to recheck')
    sh = ev.shim('identity')
    cpu = sh.m85_cpu()
    if m149.vendor_of(cpu if isinstance(cpu, str) else json.dumps(cpu)) != 'Intel':
        sys.exit('the strict identity needs an Intel machine')
    k, (g, s) = fec.Checks(sh, f.with_name('budget_recheck.json'), CAPS[IDENT2[0]] + 15), IDENT2
    pre, th = work / 'identity' / g / str(s), M165_OUT / 'cp1' / g / IDENT_CAND / 'learned' / str(s)
    k.run('identity_intel', ev.episode_cmd(a.library, a.resource_path, IDENT_CAND, g, s, pre, 'identity'), pre, CAPS[g] + 15)
    m, t = (json.loads(pathlib.Path(f'{x}.json').read_text()) for x in (pre, th))
    rec['first_verdict'] = {'pass': rec['pass'], 'driver_sha256': rec['driver_sha256'], 'why': 'P(Bomb) of the AMD-made episode differs by 2 units of its last logged digit; 2.0000000000575e-06 > 2e-6'}
    rec['identity_intel'] = {'episode': str(th.relative_to(HERE)), 'decisions': m['decisions'], 'here': cpu, 'report_equal': m['report'] == t['report'],
                             'rows_equal': read_gz(f'{pre}.tti.jsonl.gz') == read_gz(f'{th}.tti.jsonl.gz'), 'whole_record_equal': all(m[x] == t[x] for x in t if x != 'task')}
    rec['decisions'] += sum(json.loads(f.with_name('budget_recheck.json').read_text())['charged'].values())
    rec.update(driver_sha256=fec.sha256(__file__), offline_driver_sha256=fec.sha256(rf.__file__))
    rec['pass'] = step0_pass(rec)
    _wj(f, rec)
    print(json.dumps({x: rec[x] for x in ('pass', 'identity', 'identity_intel', 'first_verdict', 'decisions')}, indent=1))
    return 0 if rec['pass'] else 1


def cmd_step0(a):
    import torch
    torch.set_num_threads(1)
    out, work = OUT_DIR / 'checks' / 'eval', pathlib.Path(a.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec = {'task': TASK_ID, 'part': 'eval', 'driver_sha256': fec.sha256(__file__), 'offline_driver_sha256': fec.sha256(rf.__file__), 'library_sha256': fec.sha256(a.library),
           'm165_own_eval_sha256': PIN_EV65, 'seed_scan': seed_scan(), 'models': {cand(p, w): committed_model_sha(cand(p, w)) for p in PARENTS for w in (CE, SKIP, OWN)}, 'pipelines': {}}
    if not rec['seed_scan']['free'] or not all(rec['models'].values()):
        _wj(out / 'checks.json', rec)
        sys.exit(json.dumps({k: rec[k] for k in ('seed_scan', 'models')}, indent=1))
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

    def pipeline(w):
        g, s = PIPE[w]
        pr, wk = out / 'pipeline' / w / g / str(s), work / f'{w}.logits.npz'
        k.run(f'pipeline_{w}', ev.episode_cmd(a.library, a.resource_path, cand(ev.P0, w), g, s, pr, 'pipeline'), pr, CAPS[g] + 15)
        e = json.loads(pathlib.Path(f'{pr}.json').read_text())
        work.mkdir(parents=True, exist_ok=True)
        pathlib.Path(wk).write_bytes(pathlib.Path(f'{pr}.logits.npz').read_bytes())
        pathlib.Path(f'{pr}.logits.npz').unlink()                   # 18 MB; the comparison is recorded
        x, rp = e['swept_inputs'], out / 'pipeline' / w / g / f'{s}_replay'
        k.run(f'replay_{w}', ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pr), '--out-prefix', str(rp)], rp, CAPS[g] + 15)
        rec['pipelines'][w] = {'row': g, 'seed': s, 'cap': e['cap'], 'cleared': e['cleared'], 'genuine': e['genuine'], 'decisions': e['decisions'], 'deaths': int(e['report']['deaths']),
                               'killers': e['killers'], 'independent_checked': x['calls'] if x['independent'] else 0, 'independent_mismatches': x['independent_mismatches'],
                               'logits_file': str(wk), 'replay': json.loads(pathlib.Path(f'{rp}.json').read_text())}
    errs = sh['pipeline'].pool_run([identity] + [lambda w=w: pipeline(w) for w in PIPE], a.nproc)
    rec['errors'] = [str(e) for e in errs]
    for w, x in rec['pipelines'].items():
        pr = out / 'pipeline' / w / x['row'] / str(x['seed'])
        x['logits'] = child_logits(x.pop('logits_file'), ev.P0, w, read_gz(f'{pr}.tti.jsonl.gz'), json.loads(pathlib.Path(f'{pr}.json').read_text()))
    rec['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    rec['pass'] = step0_pass(rec)
    _wj(out / 'checks.json', rec)
    print(json.dumps({x: rec.get(x) for x in ('pass', 'identity', 'pipelines', 'errors', 'decisions')}, indent=1))
    return 0 if rec['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    if argv and argv[0] == 'replay':
        return ev63.cmd_replay(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m169-cp1', 'm169-cp2', 'm169-cp3'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--shard', type=int, required=True)
        s.add_argument('--hard-stop', type=int, required=True)
    for name in ('step0', 'recheck', 'collect', 'recompute', 'shard-stops', 'seed-scan'):
        s = sub.add_parser(name)
        if name in ('step0', 'recheck', 'collect'):
            s.add_argument('--library', required=True)
            s.add_argument('--resource-path', required=True)
            s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        if name in ('step0', 'recheck'):
            s.add_argument('--work-dir', required=True)
        if name in ('collect', 'recompute', 'shard-stops'):
            s.add_argument('--cp', choices=sorted(ROWS), required=True)
        if name == 'shard-stops':
            s.add_argument('--used', type=int, required=True)
    a = ap.parse_args(argv)
    if a.mode.startswith('m169-'):
        return cmd_runner(a, a.mode[-3:])
    if a.mode in ('shard-stops', 'seed-scan'):
        print(json.dumps(shard_stops(a.cp, a.used) if a.mode == 'shard-stops' else seed_scan(), indent=1))
        return 0
    return {'step0': cmd_step0, 'recheck': cmd_recheck, 'collect': cmd_collect, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
