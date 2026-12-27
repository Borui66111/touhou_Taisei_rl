#!/usr/bin/env python3
"""M157 (LONG, lane B): learned-only evaluation of SWT-179 against SCALE-179 -- EVALUATION driver (training + wrapper: m157_swept_inputs.py).

Brief claude/taisei-rsi-worker-brief-20261216-h.md, lane B 1 (supervisor Cycle 112).
Child = M153's learned-only child (pinned m153_learned_eval.py 1ac35853..., M111's validation child: policy argmax, native wall mask, no shield, no rule)
with M157's names and gates rebound, plus (i) for the swept arms the one change `m157_swept_inputs.install_swept` and (ii) one read-only layer that
names the killer of every hit (M155's measurement, pinned m155_contact_check.py).
ARMS  swt179 = SWT-179 (trained and played with swept inputs); zero179 = SCALE-179's weights with swept inputs (no training, report only);
      scale179 = CTRL = SCALE-179 with the old inputs = the episodes M153's CP1 / CP2 play (if M153 stops before them, played here).
ROWS  S1H, S2H, S3E, S3N, S3H; cap 20,000. CP1 = M153's CP1 seeds (8 x 3 lineages x 5 rows = 120 pairs per arm); CP2 = M153's CP2 primary seeds (240).
CRITERIA (brief, verbatim in substance). Value = cap if cleared else alive frames; D = arm - CTRL genuine clears; R = mean over the rows of the
mean-value ratio.
  CP1: PASS iff D >= +12 AND R >= 1.08 AND every clear genuine (self-continue). FALSIFIED (final) iff D <= +2 OR R < 1.02. Anything else, or an
  integrity failure -> stop this task. ZERO is report only; if it meets the ARM bars by itself, that is said first.
  CP2 = final: SUPPORTED iff D >= +24 AND R >= 1.08 AND every clear genuine AND the lowest-seed ARM clear of each row with a clear replays digest-equal.
  FALSIFIED iff D <= +5 OR R < 1.02. Else INDETERMINATE. Row claims: D >= 10 % of the row's pairs AND ratio >= 1.03.
Step 0 (d): wrapper off = M106's committed learned-only episode (48600 index 80, S3E 136800) exact; SHORT-143 (48600) with swept inputs on one pipeline
seed per row, inputs compared with the independent recomputation at every decision, replay digest-equal.
Modes: episode / replay (children), step0, m157-cp1 / m157-cp2 (runner entries, --who, --shard), shard-stops, ctrl-killers, collect, recompute.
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
PIN_EV = '1ac358539665917edfd703724c5f0b46a850285b5b010421cce1eae65a122fa4'
if hashlib.sha256((HERE / 'm153_learned_eval.py').read_bytes()).hexdigest() != PIN_EV:
    raise SystemExit('M157: the pinned m153_learned_eval.py differs')
import m153_learned_eval as ev  # noqa: E402  (pinned; its names are rebound below)
import m157_swept_inputs as tr  # noqa: E402

fec, m149, read_gz, _wj = ev.fec, tr.m149, ev.read_gz, ev._wj
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M157', tr.PREREG_MARK, 'M157 CP1', 'M157 Amendment A'
OUT_DIR, RESULTS, PARENTS = tr.OUT_DIR, tr.RESULTS, tr.PARENTS
ARM, ZERO, CTRL = 'swt179', 'zero179', 'scale179'
ARMS, SWEPT = (CTRL, ZERO, ARM), (ARM, ZERO, 'short143')
ROWS, SEEDS, SD, EPW, CAP = ev.ROWS, ev.SEEDS, ev.SD, ev.EPW, ev.CAP
M153_OUT, M153_PREFIX = ev.OUT_DIR, 'm153_scale179_of_'
PIPE = {g: 187500 + i for i, g in enumerate(ROWS)}
SCAN_BLOCKS = ((187500, 187509),)
SHARDS = {'cp1': 3, 'cp2': 6}                                       # per arm, 40 episodes each
WHO_CP = {'cp1': ARMS, 'cp2': (CTRL, ARM)}
JOBS = {(cp, w): f'm157-{cp}-{w}-20261216' for cp in SHARDS for w in WHO_CP[cp]}
CHECKS_LIMIT = 225_000
BUDGET, TOTAL_HARD_STOP = 15_000_000, 18_000_000
CP2_REPLAYS = 5 * EPW
KILLER_SEEDS = 2                                                    # CTRL killers: open-loop replays of the first two CP1 seeds of every row
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_ORIG = {k: getattr(ev, k) for k in ('assemble', 'install_window_recorder')}


# ------------------------------------------------------------------ candidates and gates (tested)
def cand(p, who):
    return f'm157_{who}_of_{p}'


def parse(c):
    if c == ev.IDENT_CAND:
        return 'ident', 48600
    for w in ARMS + ('short143',):
        if c.startswith(f'm157_{w}_of_') and int(c.split('_')[-1]) in PARENTS:
            return w, int(c.split('_')[-1])
    raise ValueError(f'not an M157 candidate: {c}')


def model_path(c):
    w, p = parse(c)
    if w == 'ident':
        return ev.IDENT_DIR.parents[3] / 'cp1_model_phase80.pt'
    if w == 'short143':
        return m149.short_dir(p) / 'cp1_model_phase143.pt'
    return (tr.chain_dir(p) if w == ARM else tr.CTRL_DIR[p]) / 'cp1_model_phase179.pt'


def training_passed():
    f = OUT_DIR / 'train' / 'train.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def committed_model_sha(c):
    """file == state == runner manifest; SCALE-179 (CTRL, ZERO) and SHORT-143 also == the pinned sha; SWT-179 also needs the passing report."""
    w, p = parse(c)
    h = m149._gated_sha(model_path(c), {'ident': 80, 'short143': 143}.get(w, 179))
    if h is None or fec.sha256(model_path(c)) != h or (w in (CTRL, ZERO) and h != tr.CTRL_SHA[p]) or (w == 'short143' and h != m149.SHORT_SHA[p]):
        return None
    return None if w == ARM and not training_passed() else h


def seed_allowed(c, g, seed, mode, events=None):
    w, p = parse(c)
    if int(seed) in ev.SEALED or g not in ROWS:
        return False
    if mode == 'identity':
        return w == 'ident' and (g, int(seed)) == ev.IDENT
    if mode == 'pipeline':
        return w == 'short143' and p == ev.P0 and int(seed) == PIPE[g]
    if mode != 'run' or w not in ARMS:
        return False
    evs = ev._events() if events is None else events
    if ev.prereg_id(evs) is None:
        return False
    return int(seed) in SEEDS['cp1'][g] or (w in WHO_CP['cp2'] and int(seed) in SEEDS['cp2'][g] and ev.cp2_open(evs))


# ------------------------------------------------------------------ children
def install_killer_recorder(prefix):
    """Read-only: the killer of every hit from the native snapshots before and after the step."""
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
            s = tr._SW['rec']
            pathlib.Path(f'{prefix}.killers.json').write_text(json.dumps({'hits': rec, 'swept_inputs': None if s is None else {
                'calls': s.calls, 'independent': s.independent, 'independent_mismatches': s.brute_bad, 'block_ms': 1000 * s.t_new / max(s.calls, 1)}},
                sort_keys=True) + '\n')
            return super().__exit__(*exc)
    torch_ppo.TaiseiEnv = Killers


def install_recorders(prefix):
    _ORIG['install_window_recorder'](prefix)
    install_killer_recorder(prefix)


def assemble(prefix, c, g, seed, model_sha):
    """M153's record + the killers; fails closed unless the swept inputs were active exactly for the swept arms, on every decision."""
    k = json.loads(pathlib.Path(f'{prefix}.killers.json').read_text())
    w = parse(c)[0]
    e = _ORIG['assemble'](prefix, c, g, seed, model_sha)
    s = k['swept_inputs']
    if (s is not None) != (w in SWEPT) or (s is not None and (s['calls'] != e['decisions'] + 1 or s['independent_mismatches'])):
        pathlib.Path(f'{prefix}.json').unlink()
        raise RuntimeError(f'swept-input record wrong: {s}')
    if [h[0] for h in k['hits']] != [h['decision'] for h in e['window_anatomy']]:
        pathlib.Path(f'{prefix}.json').unlink()
        raise RuntimeError('killer record and hit record differ')
    e.update(task=TASK_ID, killers=k['hits'], swept_inputs=s)
    pathlib.Path(f'{prefix}.json').write_text(json.dumps(e, sort_keys=True) + '\n')
    pathlib.Path(f'{prefix}.killers.json').unlink()
    return e


def bind():
    """M157's names on the pinned M153 evaluation module (constants and accessors; its child, runner shim and pure rules are used unchanged)."""
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR, ARM=ARM, REF=CTRL,
                     WHO=(CTRL, ARM), PIPE=PIPE, SCAN_BLOCKS=SCAN_BLOCKS, ME=ME, cand=cand, parse=parse, model_path=model_path,
                     committed_model_sha=committed_model_sha, training_passed=training_passed, seed_allowed=seed_allowed, assemble=assemble,
                     install_window_recorder=install_recorders).items():
        if not hasattr(ev, k):
            raise SystemExit(f'm153_learned_eval has no {k}')
        setattr(ev, k, v)


bind()


def cmd_episode(argv):
    w = parse(argv[argv.index('--cand') + 1])[0]
    if w in SWEPT:
        tr.install_swept(independent=argv[argv.index('--set') + 1] == 'pipeline')
    return ev.cmd_episode(argv)


def cmd_replay(argv):
    """M153's open-loop replay; --killers adds the read-only killer record (CTRL description)."""
    argv = list(argv)
    if '--killers' in argv:
        argv.remove('--killers')
        from native_rl import env as nenv
        from native_rl import torch_ppo
        real = torch_ppo.TaiseiEnv
        install_killer_recorder(argv[argv.index('--out-prefix') + 1])
        nenv.TaiseiEnv, torch_ppo.TaiseiEnv = torch_ppo.TaiseiEnv, real
    return ev.cmd_replay(argv)


# ------------------------------------------------------------------ queue and budget (tested)
def run_specs(cp, who):
    """Seed-major [(row, cand, stage, diff, seed, dev, worst)] of one arm; the order rotates with the seed index."""
    per = [(g, p) for p in PARENTS for g in ROWS]
    n = len(SEEDS[cp]['s1h'])
    return [(g, cand(p, who), *SD[g], SEEDS[cp][g][i], False, EPW) for i in range(n) for g, p in [per[(4 * i + k) % len(per)] for k in range(len(per))]]


def shard_worst(cp, who, i):
    return sum(s[-1] for s in fec.shard_of(run_specs(cp, who), i, SHARDS[cp]))


def shard_stops(used, whos=WHO_CP['cp2']):
    """CP2: per-shard stop = min(own worst case, equal share of what is left below the hard stop after the replay reserve)."""
    n = SHARDS['cp2'] * len(whos)
    share = (TOTAL_HARD_STOP - int(used) - CP2_REPLAYS) // n
    stops = {f'{w}-{i}': min(shard_worst('cp2', w, i), share) for w in whos for i in range(SHARDS['cp2'])}
    return {'ok': share > 0, 'stops': stops, 'used': int(used), 'reserve': CP2_REPLAYS, 'total_if_all_stop': int(used) + sum(stops.values()) + CP2_REPLAYS}


def cmd_runner(a, cp):
    evs = ev._events()
    if ev.prereg_id(evs) is None or not tr.checks_passed():
        sys.exit('M157 needs its preregistration and passing step-0 checks')
    if cp == 'cp2' and not ev.cp2_open(evs):
        sys.exit('M157 CP2 needs an unambiguous M157 CP1 event (or Amendment A)')
    if a.who not in WHO_CP[cp]:
        sys.exit('arm not in this checkpoint')
    if any(committed_model_sha(cand(p, a.who)) is None for p in PARENTS):
        sys.exit('model not committed (SWT-179 also needs the passing training report)')
    if int(a.hard_stop) > shard_worst(cp, a.who, a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, ev.shim(), fec.shard_of(run_specs(cp, a.who), a.shard, SHARDS[cp]), cp, int(a.shard), arm='learned')


# ------------------------------------------------------------------ worker side
def episode_file(cp, who, g, p, s, out_dir=OUT_DIR, m153=M153_OUT):
    """CTRL comes from M153's committed checkpoint if it has the episode, else from this task."""
    mine = pathlib.Path(out_dir) / cp / who / g / cand(p, who) / 'learned' / f'{s}.json'
    if who != CTRL:
        return mine
    f = pathlib.Path(m153) / cp / g / f'{M153_PREFIX}{p}' / 'learned' / f'{s}.json'
    return f if f.exists() else mine


def load(cp, whos, out_dir=OUT_DIR, m153=M153_OUT):
    out, src = {}, {}
    for w in whos:
        for g in ROWS:
            for p in PARENTS:
                for s in SEEDS[cp][g]:
                    f = episode_file(cp, w, g, p, s, out_dir, m153)
                    if not f.exists():
                        raise SystemExit(f'INCOMPLETE: {f} missing')
                    e = json.loads(f.read_text())
                    h = tr.CTRL_SHA[p] if w == CTRL else committed_model_sha(cand(p, w))
                    if (e['row'], e['seed'], e['cap'], e['model_sha256']) != (g, s, CAP, h) or e['cand'] not in (cand(p, w), f'{M153_PREFIX}{p}'):
                        raise SystemExit(f'episode record mismatch {f}')
                    if (e.get('swept_inputs') is not None) != (w in SWEPT):
                        raise SystemExit(f'wrong inputs {f}')
                    out[(g, w, p, s)] = dict(e, prefix=str(f)[:-5])
                    src.setdefault(w, set()).add(e['task'])
    return out, {w: sorted(x) for w, x in src.items()}


def killers_per_episode(eps):
    n, k = len(eps), {}
    for e in eps:
        for _, x in e['killers']:
            k[x] = k.get(x, 0) + 1
    return {'episodes': n, 'hits': sum(k.values()), 'per_episode': {x: v / n for x, v in sorted(k.items())}}


def compare(eps, a, b, cp):
    """Arm a against arm b under the CP1 bars: values, genuine clears, pairs, lineages."""
    v = {g: {ARM: [eps[(g, a, p, s)]['value'] for p in PARENTS for s in SEEDS[cp][g]],
             CTRL: [eps[(g, b, p, s)]['value'] for p in PARENTS for s in SEEDS[cp][g]]} for g in ROWS}
    won = {w: {g: {(p, s): eps[(g, w, p, s)]['cleared'] and eps[(g, w, p, s)]['genuine'] for p in PARENTS for s in SEEDS[cp][g]} for g in ROWS}
           for w in (a, b)}
    c = {g: {ARM: sum(won[a][g].values()), CTRL: sum(won[b][g].values())} for g in ROWS}
    gen = all(e['genuine'] for k, e in eps.items() if k[1] in (a, b) and e['cleared'])
    return v, c, gen, {'paired': {g: ev.paired(won[a][g], won[b][g]) for g in ROWS},
                       'clears_by_lineage': {g: {w: {str(p): sum(won[w][g][(p, s)] for s in SEEDS[cp][g]) for p in PARENTS} for w in (a, b)} for g in ROWS}}


def compute(cp, replays=None, out_dir=OUT_DIR, m153=M153_OUT, whos=None):
    whos = whos or WHO_CP[cp]
    eps, src = load(cp, whos, out_dir, m153)
    r = {'task': TASK_ID, 'checkpoint': cp.upper(), 'sources': src, 'episodes': len(eps),
         'decisions_played_here': sum(e['decisions'] for e in eps.values() if e['task'] == TASK_ID)}
    if ARM in whos:
        v, c, gen, d = compare(eps, ARM, CTRL, cp)
        r.update(ev.cp1_rule(v, c, gen) if cp == 'cp1' else ev.cp2_rule(v, c, gen, bool(
            replays is not None and all(x['pass'] for x in replays.values()))), **d)
    if ZERO in whos:
        for name, b, x in (('zero_vs_ctrl', CTRL, ZERO),) + ((('arm_vs_zero', ZERO, ARM),) if ARM in whos else ()):
            v, c, gen, d = compare(eps, x, b, cp)
            m = ev.cp1_rule(v, c, gen)
            r[name] = {**{k: m[k] for k in ('D', 'R', 'per_row', 'all_reported_clears_genuine')}, 'meets_the_arm_bars': m['verdict'] == 'PASS', **d}
    r['description'] = {g: {w: ev.describe([e for k, e in eps.items() if k[0] == g and k[1] == w]) for w in whos} for g in ROWS}
    r['killers'] = {w: {g: killers_per_episode([e for k, e in eps.items() if k[0] == g and k[1] == w]) for g in ROWS} for w in whos if w != CTRL}
    f = pathlib.Path(out_dir) / 'ctrl_killers.json'
    if cp == 'cp1' and f.exists():
        sub = {g: SEEDS[cp][g][:KILLER_SEEDS] for g in ROWS}
        r['killers_matched_subset'] = {'seeds': sub, CTRL: json.loads(f.read_text())['per_row'], **{
            w: {g: killers_per_episode([e for k, e in eps.items() if k[0] == g and k[1] == w and k[3] in sub[g]]) for g in ROWS} for w in whos if w != CTRL}}
    r['not_genuine'] = [list(k) for k, e in eps.items() if e['cleared'] and not e['genuine']]
    return r, eps


def cmd_ctrl_killers(a):
    """CTRL's committed CP1 episodes carry no killer record: open-loop replays (digest-equal) of the first KILLER_SEEDS seeds of every row and lineage."""
    import m81_tti_shield as m81
    out, per, dec = OUT_DIR / 'ctrl_killers', {g: [] for g in ROWS}, []

    def one(g, p, s):
        o = out / g / f'{p}_{s}'
        o.parent.mkdir(parents=True, exist_ok=True)
        rc, _ = m81._run(ME + ['replay', '--killers', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix',
                               str(episode_file('cp1', CTRL, g, p, s))[:-5], '--out-prefix', str(o)], f'{o}.log')
        if rc != 0 or not json.loads(pathlib.Path(f'{o}.json').read_text())['pass']:
            raise RuntimeError(f'CTRL replay {g} {p} {s} rc {rc}')
        pathlib.Path(f'{o}.log').unlink()
        dec.append(json.loads(pathlib.Path(f'{o}.json').read_text())['decisions'])
        per[g].append({'killers': json.loads(pathlib.Path(f'{o}.killers.json').read_text())['hits']})
    errs = m81.pool_run([lambda x=x: one(*x) for x in [(g, p, s) for g in ROWS for p in PARENTS for s in SEEDS['cp1'][g][:KILLER_SEEDS]]], a.nproc)
    if errs:
        sys.exit(str(errs))
    _wj(OUT_DIR / 'ctrl_killers.json', {'decisions': sum(dec), 'per_row': {g: killers_per_episode(x) for g, x in per.items()}})
    print(json.dumps({'decisions': sum(dec), 'episodes': len(dec)}))
    return 0


def whos_present(cp):
    return tuple(w for w in WHO_CP[cp] if w == CTRL or (OUT_DIR / cp / w).exists())


def cmd_collect(a):
    cp = a.cp
    for w in WHO_CP[cp]:
        if (RESULTS / JOBS[(cp, w)]).exists():
            fec.collect_outputs(RESULTS / JOBS[(cp, w)], cp, OUT_DIR / cp / w)
    whos, reps = whos_present(cp), None
    if cp == 'cp2':
        _, eps = compute(cp, whos=whos)
        reps = {g: ev.replay(a.library, a.resource_path, pre, OUT_DIR / 'replays' / g) for g, pre in ev.lowest_clears(eps).items()}
        _wj(OUT_DIR / 'replays.json', reps)
    r, _ = compute(cp, reps, whos=whos)
    _wj(OUT_DIR / f'{cp}.json', ev.jsonable(r))
    print(json.dumps(ev.jsonable({k: r.get(k) for k in ('verdict', 'D', 'R', 'per_row', 'paired', 'zero_vs_ctrl', 'arm_vs_zero', 'sources', 'not_genuine',
                                                       'decisions_played_here')}), indent=1))
    return 0


def cmd_recompute(a):
    reps = json.loads((OUT_DIR / 'replays.json').read_text()) if a.cp == 'cp2' else None
    same = ev.jsonable(compute(a.cp, reps, whos=whos_present(a.cp))[0]) == json.loads((OUT_DIR / f'{a.cp}.json').read_text())
    print(json.dumps({'recompute_equal': same}))
    return 0 if same else 1


def step0_pass(rec):
    return bool(not rec['errors'] and rec['seed_scan']['free'] and all(rec['models'].values())
                and all(rec['identity'][x] for x in ('report_equal', 'rows_equal', 'skill_summary_equal')) and sorted(rec['pipelines']) == sorted(ROWS)
                and all(x['replay'] and x['independent_checked'] == x['decisions'] + 1 and x['independent_mismatches'] == 0 for x in rec['pipelines'].values()))


def cmd_step0(a):
    out, work = OUT_DIR / 'checks' / 'eval', pathlib.Path(a.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec = {'task': TASK_ID, 'part': 'eval', 'driver_sha256': fec.sha256(__file__), 'training_driver_sha256': fec.sha256(tr.__file__),
           'library_sha256': fec.sha256(a.library), 'm153_learned_eval_sha256': PIN_EV,
           'models': {cand(p, w): committed_model_sha(cand(p, w)) for p in PARENTS for w in (CTRL, ZERO, 'short143')}, 'seed_scan': ev.seed_scan()}
    sh = {m: ev.shim(m) for m in ('identity', 'pipeline')}
    k = fec.Checks(sh['identity'], out / 'budget.json', CHECKS_LIMIT)
    rec['pipelines'] = {}

    def identity():
        g, s = ev.IDENT
        pre = work / 'identity' / g / str(s)
        k.run('identity', ev.episode_cmd(a.library, a.resource_path, ev.IDENT_CAND, g, s, pre, 'identity'), pre, EPW)
        mine, th = json.loads(pathlib.Path(f'{pre}.json').read_text()), read_gz(f'{ev.IDENT_DIR}.report.jsonl.gz')[0]
        rec['identity'] = {'episode': str(ev.IDENT_DIR.relative_to(HERE)), 'report_equal': mine['report'] == th,
                           'rows_equal': read_gz(f'{pre}.tti.jsonl.gz') == read_gz(f'{ev.IDENT_DIR}.tti.jsonl.gz'),
                           'skill_summary_equal': json.loads(pathlib.Path(f'{pre}.skill.json').read_text()) == json.loads(
                               pathlib.Path(f'{ev.IDENT_DIR}.skill.json').read_text()), 'killers': mine['killers']}

    def one(g):
        pr, rp = out / 'pipeline' / g / str(PIPE[g]), out / 'pipeline' / g / f'{PIPE[g]}_replay'
        k.run(f'pipeline_{g}', ev.episode_cmd(a.library, a.resource_path, cand(ev.P0, 'short143'), g, PIPE[g], pr, 'pipeline'), pr, EPW)
        e = json.loads(pathlib.Path(f'{pr}.json').read_text())
        k.run(f'replay_{g}', ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pr),
                                   '--out-prefix', str(rp)], rp, EPW)
        s = e['swept_inputs']
        rec['pipelines'][g] = {'seed': PIPE[g], 'cleared': e['cleared'], 'genuine': e['genuine'], 'decisions': e['decisions'],
                               'deaths': int(e['report']['deaths']), 'killers': e['killers'], 'independent_checked': s['calls'] if s['independent'] else 0,
                               'independent_mismatches': s['independent_mismatches'], 'replay': json.loads(pathlib.Path(f'{rp}.json').read_text())['pass']}
    errs = sh['pipeline'].pool_run([identity] + [lambda g=g: one(g) for g in ROWS], a.nproc)
    rec['errors'] = [str(e) for e in errs]
    rec['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    rec['pass'] = not errs and step0_pass(rec)
    _wj(out / 'checks.json', rec)
    print(json.dumps({x: rec.get(x) for x in ('pass', 'identity', 'pipelines', 'errors', 'decisions')}, indent=1), rec['seed_scan']['free'])
    return 0 if rec['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    if argv and argv[0] == 'replay':
        return cmd_replay(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m157-cp1', 'm157-cp2'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--who', choices=list(ARMS), required=True)
        s.add_argument('--shard', type=int, required=True)
        s.add_argument('--hard-stop', type=int, required=True)
    for name in ('step0', 'ctrl-killers', 'collect', 'recompute', 'shard-stops'):
        s = sub.add_parser(name)
        if name in ('step0', 'ctrl-killers', 'collect'):
            s.add_argument('--library', required=True)
            s.add_argument('--resource-path', required=True)
            s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        if name == 'step0':
            s.add_argument('--work-dir', required=True)
        if name in ('collect', 'recompute'):
            s.add_argument('--cp', choices=['cp1', 'cp2'], required=True)
        if name == 'shard-stops':
            s.add_argument('--used', type=int, required=True)
    a = ap.parse_args(argv)
    if a.mode in ('m157-cp1', 'm157-cp2'):
        return cmd_runner(a, a.mode[-3:])
    if a.mode == 'shard-stops':
        print(json.dumps(shard_stops(a.used), indent=1))
        return 0
    return {'step0': cmd_step0, 'ctrl-killers': cmd_ctrl_killers, 'collect': cmd_collect, 'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
