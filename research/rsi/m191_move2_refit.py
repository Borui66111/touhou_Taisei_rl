#!/usr/bin/env python3
"""M191 (LONG, lane B): MOVE-2 = one more on-policy refit round of M182's recipe, from MOVE, on MOVE's own whole late-stage games -- OFFLINE driver
(step 0, data games, G0, fit, G1, dataset card); the games of CP1: m191_cp1_eval.py (committed before G1 is read).

Brief claude/taisei-rsi-worker-brief-20261223.md, lane B 4 (supervisor Cycle 153).
H191: MOVE still fails late in Stages 5-6, partly to lasers; refitting it on its own games (the states it now visits) with the same moving-laser safe-set loss cuts
  those failures further -- the DAgger step of the M169 -> M182 loop.
THIN WRAPPER over the pinned m182_late_refit.py (3420495a..., never edited): its module names are rebound (task, seeds, jobs, folders, base = MOVE) and the work runs
  through M182's own functions: the data runner (cmd_data), the open-loop feature replay (cmd_features), G0 (cmd_g0 / g0_rule, rule of T-20261128-611 and T-613),
  the S30F labels (labels_checked), the safe set (free_moves / counting, checked against M168's safe_set), G1 counts and rule (g1_counts / g1_rule).
Changes, each marked 'M191' below:
  BASE   MOVE per lineage = M182's committed fit m182_move_of_<p>.pt (630 inputs, its own add_in); sha = M182's G1 record = the runner manifest = MOVE_SHA here.
  DATA   (`m191-data`, runner, one job per lineage): 90 greedy games of MOVE alone to their natural end, training seeds 200620-200649 (48500), 200650-200679 (48600),
         200680-200709 (48700), each 5 S5E, 8 S5N, 5 S5H (cap 30,000), 8 S6E, 4 S6N (40,000); every fourth game of a row held out (index 3, 7): M182's mix and split.
         Child = M182 CP1's MOVE child (M169's evaluation child + M175's 18 appended inputs + add_in, same order) + M182's read-only recorder. The recorder keeps the
         612 base inputs (so M182's feature replay checks them unchanged) and checks on every decision that the 18 appended inputs equal encoded(Final's frames)
         (<prefix>.m191.json; a game without it, or with a difference, is a bad record).
  G0     M182's definitions on MOVE's games (MOVE = the model). PASS iff p_hit >= 0.40 AND (p_hit - p_base) / (1 - p_base) >= 0.40, lineages pooled; else H191 FALSIFIED
         at G0, no fit. Report also: Bomb presses before a hit (last 30 alive decisions) v in the base blocks.
  FIT    (`m191-fit`, runner, one job per lineage, only after an 'M191 G0' PASS event): M182's MOVE fit unchanged in its constants (label loss = cross entropy on 64
         uniform fit rows of the S30F label from the moving-laser hit times + 1.0 x M168's safe-set loss on 64 counting rows; 18,816 updates, lr 1e-4, gradient clip 0.5,
         streams [p, 182, 0] / [p, 182, 1]) starting from MOVE's weights with a FRESH Adam: M182's fit files carry no optimizer state (its cmd_fit_arm drops it).
         One arm (MOVE-2). Ties of the label by MOVE's own logits. Skill head: no loss on it (as M182); its change is recorded (expected 0: no gradient).
  G1     (`g1`, read once, held-out games of the three lineages pooled; base = MOVE, arm = MOVE-2): PASS iff unsafe(MOVE-2) <= 0.75 x unsafe(MOVE) on counting
         decisions >= 10,000 AND <= 1.05 x before 10,000 (new times; unsafe = the masked best move outside S_new); a miss = FALSIFIED at the gate.
STEP 0 (<= 150,000, local Intel): model gates; IDENTITY = M182 CP1's committed MOVE game S5H 48600 / 182712 played again through M191's data child (every record field
  but 'task' and every tti row equal; appended inputs = encoded frames); PIPELINE = M182's smoke on S5N 48600 / 187740 (game through the data child, its open-loop
  feature replay equal, the observer's old times equal, swept inputs independently checked); seed scan of 200620-200773 + 187740-187749.
BUDGET soft 10M, hard 12M in all (data + the fit jobs' replays of the data games + CP1 + step 0s + replays).
Modes: episode / features / fit-arm / moves (children), m191-data / m191-fit (runner entries), identity, smoke, step0, seed-scan, g0, g1, card."""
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
PIN = {'m182_late_refit.py': '3420495a994b1da6a3c3b3203029eeae5d90280490d5ab340e3d14f0fa19cd87',
       'm168_safe_set.py': 'a6dc023378f983a9571effed5cbad2c8453788ea26dc05a6729bda5117fab71a',
       'e17_ppo_aux_oracle.py': '2ec0f9c6b35148c7742e624715520d0717d99a77dc89d7cdeee896ed99c0b66b'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M191: the pinned {_f} differs')
import numpy as np  # noqa: E402
import m182_late_refit as m82  # noqa: E402  (imports m175 first, then the pinned modules)

c74, m175, m172, ev, fec, e69, _wj, read_gz = m82.c74, m82.m175, m82.m172, m82.ev, m82.fec, m82.e69, m82._wj, m82.read_gz
TASK_ID, PREREG_MARK, G0_MARK, G1_MARK = 'M191', 'M191 preregistration', 'M191 G0', 'M191 G1'
OUT_DIR = HERE / 'evidence' / 'm191_move2_refit_20261223'
RESULTS, PARENTS = m82.RESULTS, m82.PARENTS
BASE = 'MOVE'
BLOCK = {48500: 200620, 48600: 200650, 48700: 200680}
SMOKE = ('s5n', 187740)
CP1_BLOCK = (200710, 200773)                                                    # claimed here, played by m191_cp1_eval.py
SCAN = (((200620, 200773), (200000, 209999)), ((187740, 187749), (180000, 189999)))
USED = [(200000, 200619), (187500, 187739)]
NOT_SEED = {('T-20261128-158', 200704): ('lc_steps', 1)}                       # M30's PPO step count, not a seed (checked exactly, listed)
JOBS = {'data': 'm191-data-20261223', 'fit': 'm191-fit-20261223'}
MOVE_JOB = 'm182-fit-20261221'
MOVE_SHA = {48500: '4e40d0b1bd37f4b8ee90198255d70e05923544ea7fb88a85befad6897ac5bd43',
            48600: '7bcfadd6121ec6e136cd60e89789e0ee7fb04d33f7158110b9687a94b599681a',
            48700: '89ac602cc1a513f092ec9dc15d3a1384d1b9e4d0d02543af050a5a6397d9fc43'}
M182_G1 = m82.OUT_DIR / 'g1.json'                                              # read before the rebinding: M182's own folder
IDENT = ('m182_move_of_48600', 's5h', 182712, HERE / 'evidence' / 'm182_late_refit_20261221' / 'cp1' / 'cp2')
ARM, N_OLD, N_WIDE = 'move2', 612, 630
SKILL_HEAD = ('skill_actor.',)
CHECKS_LIMIT = 150_000
BUDGET, TOTAL_HARD_STOP = 10_000_000, 12_000_000
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_M82 = {'seed_allowed': m82.seed_allowed, 'game_ok': m82.game_ok}


# ------------------------------------------------------------------ names, models, seeds (tested)
def cand(p, who='base'):
    return f'm191_{who}_of_{p}'


def parse(c):
    if c == IDENT[0]:
        return 'ident', 48600
    for w in ('base', ARM):
        if c in [cand(p, w) for p in PARENTS]:
            return w, int(c.split('_')[-1])
    raise ValueError(f'not an M191 candidate: {c}')


def base_who(result=None):
    """M191: the base is MOVE by the brief (no decision to read)."""
    return BASE


def move_path(p, results=None):
    return pathlib.Path(results or RESULTS) / MOVE_JOB / f'fit-{p}' / 'fit' / f'm182_move_of_{p}.pt'


def model_path(c):
    w, p = parse(c)
    if w == ARM:
        return fit_dir(p) / f'm191_{ARM}_of_{p}.pt'
    return move_path(p)


def move_sha(p, results=None, g1=M182_G1):
    """MOVE: file == MOVE_SHA == M182's G1 record (verdict PASS) == the line of the runner manifest."""
    f = move_path(p, results)
    if not f.exists() or not pathlib.Path(g1).exists():
        return None
    h, r = fec.sha256(f), json.loads(pathlib.Path(g1).read_text())
    man = f.parents[1] / 'SHA256SUMS'
    ok = h == MOVE_SHA[p] and r['verdict'] == 'PASS' and r['fits'][f'{p}_move']['model_sha256'] == h and man.exists() and \
        f'{h}  {f.relative_to(f.parents[1])}' in man.read_text().splitlines()
    return h if ok else None


def committed_model_sha(c):
    w, p = parse(c)
    if w == ARM:
        f, g = model_path(c), OUT_DIR / 'g1.json'
        if not f.exists() or not g.exists():
            return None
        r, h = json.loads(g.read_text()), fec.sha256(f)
        man = fit_dir(p).parent / 'SHA256SUMS'
        ok = r['verdict'] == 'PASS' and r['fits'][str(p)]['model_sha256'] == h and man.exists() and f'{h}  {f.relative_to(fit_dir(p).parent)}' in man.read_text().splitlines()
        return h if ok else None
    return move_sha(p)


def seed_allowed(c, g, seed, mode, events=None):
    """M182's rule for the data games and the pipeline (rebound names) + the identity game."""
    w, _ = parse(c)
    if int(seed) in ev.SEALED:
        return False
    if mode == 'identity':
        return w == 'ident' and (g, int(seed)) == IDENT[1:3]
    if w != 'base':
        return False
    return _M82['seed_allowed'](c, g, seed, mode, events)


def excuse(scan, events, not_seed=NOT_SEED):
    """Pure. The strict scan + the exactly-checked non-seed numbers removed from its ledger text hits ('free' = strict free once those are excused)."""
    by = {e['event_id']: e for e in events}
    keep, ex = [], []
    for eid, v in scan['ledger_text_hits']:
        k = not_seed.get((eid, v))
        e = by.get(eid, {})
        x = (e.get('metrics') or {}).get(k[0]) if k else None
        once = k is not None and json.dumps({q: y for q, y in e.items() if q != 'next_action'}).count(str(v)) == 1
        if k and isinstance(x, list) and len(x) > k[1] and x[k[1]] == v and once:
            ex.append([eid, v, f'metrics.{k[0]}[{k[1]}]'])
        else:
            keep.append([eid, v])
    strict = scan['free']
    clean = not scan['n_block_value_hits'] and not scan['ledger_seed_key_hits'] and not keep and not scan['used_overlaps'] and scan['in_lane_block'] and len(scan['ledger_text_hits']) < 10
    return dict(scan, free_strict=strict, ledger_text_hits=keep, ledger_text_excused=ex, free=bool(strict or clean))


def seed_scan():
    evs = ev._events()
    r = {f'{lo}-{hi}': excuse(fec.seed_scan((lo, hi), lane, USED, TASK_ID, evs), evs) for (lo, hi), lane in SCAN}
    return {'blocks': r, 'free': all(x['free'] for x in r.values()), 'free_strict': all(x['free_strict'] for x in r.values())}


def game_ok(pre):
    """M182's record check + M191's: the 630 inputs were read and their last 18 equal encoded(Final's frames) on every decision."""
    f = pathlib.Path(f'{pre}.m191.json')
    if not _M82['game_ok'](pre) or not f.exists():
        return False
    r, e = json.loads(f.read_text()), json.loads(pathlib.Path(f'{pre}.json').read_text())
    return r.get('inputs') == N_WIDE and r.get('appended_equal_new') is True and r.get('rows') == e['decisions']


def bind():
    """Rebind M182's module names (read at call time by its functions), then M182's own rebinding of the pinned evaluation driver."""
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, G0_MARK=G0_MARK, G1_MARK=G1_MARK, OUT_DIR=OUT_DIR, BLOCK=BLOCK, SMOKE=SMOKE, JOBS=JOBS, ME=ME, cand=cand,
                     parse=parse, base_who=base_who, model_path=model_path, committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan,
                     game_ok=game_ok).items():
        if not hasattr(m82, k):
            raise SystemExit(f'm182_late_refit has no {k}')
        setattr(m82, k, v)
    m82.rebind()
    ev63 = c74.ev63
    if 'ident' not in ev63.SWEPT:                                               # M191: the identity candidate reads the swept inputs too (= c74.bind's SWEPT with IDENT)
        ev63.SWEPT = (*ev63.SWEPT, 'ident')


def fit_dir(p, results=None):
    return pathlib.Path(results or RESULTS) / JOBS['fit'] / f'fit-{p}' / 'fit'


# ------------------------------------------------------------------ the data child
class Rows191(m82.Rows):
    """M182's rows; M191: the policy read 630 inputs, the record keeps the 612 base inputs and checks the 18 appended ones."""

    wide = None

    def arrays(self, frames):
        n = len(self.x)
        X = np.stack(self.x) if n else np.zeros((0, N_WIDE), np.float32)
        if X.shape != (n, N_WIDE):
            raise RuntimeError(f'M191: inputs {X.shape}, expected {N_WIDE} (fail closed)')
        if len(frames) != n + 1:
            raise RuntimeError(f'{len(frames)} hit-time calls for {n} decisions (fail closed)')
        enc = m172.encoded(np.stack(frames[:n])) if n else np.zeros((0, 18), np.float32)
        self.wide = appended_record(X, enc)
        self.x = [r[:N_OLD] for r in self.x]
        return super().arrays(frames)


def appended_record(X, enc):
    """Pure. The 18 appended inputs against encoded(Final's frames)."""
    tail = np.asarray(X)[:, N_OLD:N_WIDE]
    return {'inputs': int(np.asarray(X).shape[1]), 'rows': int(len(X)), 'x630_sha256': m82.digest(np.asarray(X)), 'appended_equal_new': bool(np.array_equal(tail, enc)),
            'appended_max_abs_difference': float(np.abs(tail.astype(np.float64) - np.asarray(enc, np.float64)).max()) if len(X) else 0.0}


def cmd_episode(argv):
    """M182 CP1's MOVE child (M175's appended inputs, then add_in after the recorders, as m182_cp1_eval.cmd_episode) + M182's read-only recorder (M191: 630 rows)."""
    import m157_swept_inputs as m157
    m175.hook_swept(m157)                                                       # M191: the 18 values are appended (MOVE reads them), not record-only
    prefix = argv[argv.index('--out-prefix') + 1]
    real = ev.install_window_recorder

    def install_recorders(pre):
        real(pre)
        m175.install_model()                                                    # = m182_cp1_eval.cmd_episode's MOVE path
        import torch
        from native_rl import torch_ppo
        rows, last = Rows191(), {'x': None, 'differ': 0}

        def hook(mod, inp, out):
            if isinstance(mod, torch_ppo.SkillActorCritic):
                last['x'] = inp[0].detach()[0].numpy().copy()
        torch.nn.modules.module.register_module_forward_hook(hook)

        class Late(torch_ppo.TaiseiEnv):
            def reset(self, *args, **kw):
                o = super().reset(*args, **kw)
                self._m182 = o[0]
                return o

            def step(self, action):
                x, last['x'] = last['x'], None
                if x is None:
                    raise RuntimeError('no fresh policy input (fail closed)')
                last['differ'] += int(not np.array_equal(x, torch_ppo.skill_features(self._m182)))
                rows.add(x, self._m182, action)
                o = super().step(action)
                self._m182 = o[0]
                return o

            def __exit__(self, *exc):
                X, M, arr = rows.arrays(m175._ST['rec'].frames)
                np.savez_compressed(f'{prefix}.late.npz', **arr)
                pathlib.Path(f'{prefix}.feat.json').write_text(json.dumps(m82.record_of(X, M, arr, {'inputs_differ': last['differ']}), sort_keys=True) + '\n')
                pathlib.Path(f'{prefix}.m191.json').write_text(json.dumps(rows.wide, sort_keys=True) + '\n')
                return super().__exit__(*exc)
        torch_ppo.TaiseiEnv = Late
    ev.install_window_recorder = install_recorders
    return e69.cmd_episode(argv)


# ------------------------------------------------------------------ step 0
def identity_compare(m, t, rows_equal):
    """Pure. The pinned step 0's identity test: every field of the committed record but 'task', and the tti rows."""
    return {'rows_equal': bool(rows_equal), 'whole_record_equal': all(m.get(x) == t[x] for x in t if x != 'task'),
            'differing_fields': sorted(x for x in t if x != 'task' and m.get(x) != t[x]), 'decisions': m.get('decisions'), 'cleared': m.get('cleared')}


def cmd_identity(a):
    out, work = OUT_DIR / 'checks', pathlib.Path(a.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    c74.child_env()
    sh = ev.shim('identity')
    cpu = sh.m85_cpu()
    if e69.m149.vendor_of(cpu if isinstance(cpu, str) else json.dumps(cpu)) != 'Intel':
        sys.exit('the strict identity needs an Intel machine')
    c, g, s, root = IDENT
    k = fec.Checks(sh, out / 'budget_identity.json', m82.CAPS[g] + 15)
    pre, th = work / 'identity' / g / str(s), root / g / c / 'learned' / str(s)
    k.run('identity', ev.episode_cmd(a.library, a.resource_path, c, g, s, pre, 'identity'), pre, m82.CAPS[g] + 15)
    m, t = (json.loads(pathlib.Path(f'{x}.json').read_text()) for x in (pre, th))
    r = {'task': TASK_ID, 'episode': str(th.relative_to(HERE)), 'cpu': cpu, 'model': committed_model_sha(c),
         **identity_compare(m, t, read_gz(f'{pre}.tti.jsonl.gz') == read_gz(f'{th}.tti.jsonl.gz')),
         'wide': json.loads(pathlib.Path(f'{pre}.m191.json').read_text()), 'record_ok': game_ok(pre),
         'decisions_charged': sum(json.loads((out / 'budget_identity.json').read_text())['charged'].values())}
    r['pass'] = bool(r['rows_equal'] and r['whole_record_equal'] and r['record_ok'] and r['model'])
    _wj(out / 'identity.json', r)
    print(json.dumps(r, indent=1))
    return 0 if r['pass'] else 1


def step0_pass(ident, smoke, models, scan):
    """Pure."""
    return bool(ident.get('pass') is True and smoke.get('pass') is True and all(models.values()) and scan.get('free') is True
                and (smoke.get('features_replay') or {}).get('pass') is True and smoke.get('record_ok') is True)


def cmd_step0(a):
    """Reads the identity and smoke records (both written by this driver), writes checks/step0.json."""
    out = OUT_DIR / 'checks'
    ident, smoke = (json.loads((out / f).read_text()) for f in ('identity.json', 'checks.json'))
    models = {cand(p): committed_model_sha(cand(p)) for p in PARENTS}
    scan = seed_scan()
    r = {'task': TASK_ID, 'driver_sha256': fec.sha256(__file__), 'pins': {f: fec.sha256(HERE / f) for f in PIN}, 'models': models, 'seed_scan': scan,
         'identity': {k: v for k, v in ident.items() if k != 'task'}, 'pipeline': {k: smoke[k] for k in ('game', 'record_ok', 'decisions_game', 'cleared', 'features_replay',
                                                                                                         'swept_inputs', 'old_times_equal_the_observer', 'pass')},
         'pipeline_wide': json.loads((out / 'smoke' / f'{SMOKE[1]}.m191.json').read_text()),
         'decisions': ident['decisions_charged'] + smoke['decisions'], 'limit': CHECKS_LIMIT}
    r['pass'] = step0_pass(ident, smoke, models, scan) and r['decisions'] <= CHECKS_LIMIT and r['pipeline_wide'].get('appended_equal_new') is True
    _wj(out / 'step0.json', r)
    print(json.dumps({k: v for k, v in r.items() if k != 'seed_scan'}, indent=1, default=str))
    return 0 if r['pass'] else 1


# ------------------------------------------------------------------ G0 (M182's) + the Bomb report
def bomb_report(z, killers, cap10=m82.CAP10):
    """Report only. Bomb presses (skill 1) while alive: in the last 30 alive decisions before each hit from decision 10,000 on, and per 1,000 alive decisions."""
    al, sk = np.asarray(z['alive'], bool), np.asarray(z['skill'])
    press = al & (sk == 1)
    alive_ix, w = np.flatnonzero(al), []
    for k, _ in killers:
        if int(k) < cap10:
            continue
        win = alive_ix[alive_ix <= int(k)][-m82.LAST:]
        w.append(int(press[win].sum()))
    late = np.arange(len(al)) >= cap10
    return {'late_hits': len(w), 'late_hits_with_press': sum(x > 0 for x in w), 'presses_in_hit_windows': sum(w), 'presses_alive_late': int((press & late).sum()),
            'alive_late': int((al & late).sum()), 'presses_alive': int(press.sum()), 'alive': int(al.sum())}


def cmd_g0(a):
    f = OUT_DIR / 'g0.json'
    if f.exists():
        sys.exit('G0 has been read')
    m82.cmd_g0(a)
    r = json.loads(f.read_text())
    per = {}
    for p in PARENTS:
        for g, s, held, pre, e in m82.games_of(p):
            per[f'{p}/{g}/{s}'] = bomb_report(np.load(f'{pre}.late.npz'), e['killers'])
    tot = {k: sum(x[k] for x in per.values()) for k in next(iter(per.values()))}
    r['bomb_report'] = {'totals': tot, 'by_lineage': {str(p): {k: sum(x[k] for n, x in per.items() if n.startswith(str(p))) for k in tot} for p in PARENTS}, 'per_game': per,
                        'note': 'report only; skill 1 = Bomb pressed while alive (accepted or not)'}
    r['m191_driver_sha256'] = fec.sha256(__file__)
    _wj(f, ev.jsonable(r))
    print(json.dumps({'bomb_report': r['bomb_report']['totals']}, indent=1))
    return 0


# ------------------------------------------------------------------ fit
def cmd_fit_arm(argv):
    """Child: one fit of one lineage = m82.cmd_fit_arm's MOVE arm with the M191 lines marked (start = MOVE, fresh Adam)."""
    ap = argparse.ArgumentParser()
    for k in ('work-dir', 'out'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--parent', type=int, required=True)
    ap.add_argument('--steps', type=int, default=m82.STEPS)
    ap.add_argument('--results')
    a = ap.parse_args(argv[1:])
    import torch
    import e17_ppo_aux_oracle as e17
    import m168_safe_set as m168
    import m61_stage3_ppo as m61
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    p = a.parent
    model, f, h = m82.load_base(p, True)                                         # M191: MOVE (630 inputs, its own add_in) through the recipe's loaders
    if h != MOVE_SHA[p] or float(model.add_in.weight.detach().abs().max()) == 0.0:
        raise RuntimeError('M191: the start is not MOVE (fail closed)')
    d, names = m82.assemble(p, a.work_dir, a.results)
    F = d['new']
    X = np.concatenate([d['X'], m172.encoded(d['new'])], 1)
    d['X'] = None
    lg, _ = m82.logits(model, X)                                                # M191: MOVE's own logits (labels' ties, base_argmax_equals_played)
    same = float((np.where(d['M'], lg, -np.inf).argmax(1) == d['move']).mean())
    y, danger = m82.labels_checked(F, d['M'], lg, d['move'])
    S = m82.free_moves(F, d['M'])
    cnt = m82.counting(S, d['M'], d['alive'])
    S2, cnt2 = m168.safe_set(m172.encoded(F), d['M'], d['alive'])
    if not (np.array_equal(S, S2) and np.array_equal(cnt, cnt2)):
        raise RuntimeError('S differs from M168\'s safe_set (fail closed)')
    start = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=m61.LR)                       # M191: fresh Adam (MOVE's file has no optimizer state)
    buf = e17.AuxBuffer(cap=len(y))
    buf.add(np.arange(len(y)), X, d['M'], y)
    fn = m168.add_losses(e17.aux_loss_factory(buf, np.random.default_rng([p, m82.STREAM, 0])),
                         m168.safe_factory(X, d['M'], S, cnt, np.random.default_rng([p, m82.STREAM, 1]), m82.WEIGHT))
    log, every, acc = [], max(1, a.steps // 12), []
    for n in range(1, a.steps + 1):
        loss, st = fn(model)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        acc.append([st.get('loss'), st.get('safe_loss'), st.get('safe_unsafe_share'), float(norm)])
        if n % every == 0:
            log.append({'step': n, **{k: float(np.mean([x[i] for x in acc if x[i] is not None])) for i, k in enumerate(('label_loss', 'safe_loss', 'safe_unsafe_share', 'grad_norm_preclip'))}})
            acc = []
            print(json.dumps(log[-1]), flush=True)
    model.eval()
    change = {k: float((v.detach().double() - start[k].double()).abs().max()) for k, v in model.state_dict().items() if v.is_floating_point()}
    obj = torch.load(f, map_location='cpu', weights_only=False)
    obj = {k: v for k, v in obj.items() if k not in ('optimizer', 'training_state')}
    obj.update(model={k: v.detach().clone() for k, v in model.state_dict().items()}, input_dim=X.shape[1])
    if sorted(obj['model']) != sorted(torch.load(f, map_location='cpu', weights_only=False)['model']):
        raise RuntimeError(f'unexpected parameter names {sorted(obj["model"])}')
    torch.save(obj, a.out)
    probe = X[:4096]
    again = torch_ppo.load_policy(str(a.out), 'cpu')[0]
    eq = all(np.array_equal(u, v) for u, v in zip(m82.logits(model, probe), m82.logits(again, probe)))
    pathlib.Path(f'{a.out}.json').write_text(json.dumps({
        'task': TASK_ID, 'arm': ARM, 'lineage': p, 'base': BASE, 'start_sha256': h, 'steps': a.steps, 'weight': m82.WEIGHT, 'lr': opt.param_groups[0]['lr'], 'adam': 'fresh',
        'adam_restored': False, 'inputs': int(X.shape[1]), 'fit_games': names, 'fit_rows': len(y), 'fit_counting': int(cnt.sum()), 'label_changed_rows': int((y != d['move']).sum()),
        'danger_rows': int(danger.sum()), 'base_argmax_equals_played': same, 'log': log, 'logits_equal_after_reload': eq, 'model_sha256': fec.sha256(a.out),
        'max_abs_change': change, 'skill_head_max_abs_change': max([v for k, v in change.items() if k.startswith(SKILL_HEAD)], default=None),
        'add_in_abs_max': float(model.add_in.weight.detach().abs().max())}, indent=1, sort_keys=True) + '\n')
    return 0 if eq else 1


def cmd_moves(argv):
    """Child: masked best move, Bomb-head preference and skill logits of MOVE (no --model) or MOVE-2 on the held-out rows (630 inputs) -> npz per game."""
    ap = argparse.ArgumentParser()
    for k in ('work-dir', 'out'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--parent', type=int, required=True)
    ap.add_argument('--model')
    ap.add_argument('--results')
    a = ap.parse_args(argv[1:])
    import torch
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    model, _, _ = m82.load_base(a.parent, True)
    if a.model:
        model, _ = torch_ppo.load_policy(a.model, 'cpu')
    d, names = m82.assemble(a.parent, a.work_dir, a.results, held=True)
    X = np.concatenate([d['X'], m172.encoded(d['new'])], 1)
    lg, sk = m82.logits(model, X)
    mv = np.where(d['M'], lg, -np.inf).argmax(1).astype(np.uint8)
    out = {}
    for i, (_, s) in enumerate(names):
        r = d['game'] == i
        out.update({f'move_{s}': mv[r], f'bomb_{s}': (sk[r, 1] > sk[r, 0]).astype(np.uint8), f'skill_{s}': sk[r].astype(np.float32)})
    np.savez_compressed(a.out, **out)
    return 0


def cmd_fit(a):
    p, out, work = int(a.parent), pathlib.Path(a.out_dir) / 'fit', pathlib.Path(a.work_dir)
    evs = ev._events()
    if m82.prereg_base(evs) != BASE or not m82.gate_open(evs, G0_MARK) or move_sha(p) is None:
        sys.exit('M191 fits need the preregistration, an unambiguous M191 G0 PASS event and the committed MOVE')
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    m82.manifest_ok(m82.data_dir(p))
    gs = m82.games_of(p)
    need = sum(e['decisions'] for *_, e in gs)
    if int(a.hard_stop) < need or int(a.hard_stop) > need + 1000:
        sys.exit(f'hard stop must be the {need} decisions of the committed games')
    m81 = __import__('m81_tti_shield')

    def one(s, pre):
        rc, _ = m81._run(ME + ['features', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', pre, '--out-prefix', str(work / f'{p}_{s}')],
                         str(work / f'{p}_{s}.log'))
        if rc:
            raise RuntimeError(f'{s} rc {rc}: ' + pathlib.Path(work / f'{p}_{s}.log').read_text()[-1500:])
    errs = m81.pool_run([lambda s=s, pre=pre: one(s, pre) for _, s, _, pre, _ in sorted(gs, key=lambda x: -x[4]['decisions'])], a.nproc)
    reps = {str(s): json.loads((work / f'{p}_{s}.json').read_text()) for _, s, *_ in gs if (work / f'{p}_{s}.json').exists()}
    _wj(out / 'replay.json', {'lineage': p, 'errors': [str(e) for e in errs], 'games': reps, 'decisions': sum(r['decisions'] for r in reps.values()),
                              'ok': not errs and len(reps) == len(gs) and all(r['pass'] for r in reps.values()), 'library_sha256': fec.sha256(a.library)})
    if errs or not json.loads((out / 'replay.json').read_text())['ok']:
        sys.exit(f'replay failed: {errs}')

    def child(cmd, log):
        rc, _ = m81._run(ME + cmd, str(out / log))
        if rc:
            raise RuntimeError(f'{log} rc {rc}')
    child(['fit-arm', '--parent', str(p), '--work-dir', str(work), '--out', str(out / f'm191_{ARM}_of_{p}.pt')], f'fit_{ARM}.log')
    errs = m81.pool_run([lambda w=w: child(['moves', '--parent', str(p), '--work-dir', str(work), '--out', str(out / f'held_{w}.npz'),
                                            *([] if w == 'base' else ['--model', str(out / f'm191_{ARM}_of_{p}.pt')])], f'moves_{w}.log') for w in ('base', ARM)], 2)
    if errs:
        sys.exit(f'held-out moves failed: {errs}')
    return 0


# ------------------------------------------------------------------ G1
def cmd_g1(a):
    f = OUT_DIR / 'g1.json'
    if f.exists():
        sys.exit('G1 has been read')
    if not (HERE / 'm191_cp1_eval.py').exists():
        sys.exit('M191: the CP1 driver must be committed before G1 is read')
    per, extra, fits = {}, {}, {}
    for p in PARENTS:
        m82.manifest_ok(fit_dir(p).parent)
        if not json.loads((fit_dir(p) / 'replay.json').read_text())['ok']:
            sys.exit(f'{p}: replay not ok')
        r = fits[str(p)] = json.loads((fit_dir(p) / f'm191_{ARM}_of_{p}.pt.json').read_text())
        if r['steps'] != m82.STEPS or r['start_sha256'] != move_sha(p) or r['logits_equal_after_reload'] is not True or \
                r['model_sha256'] != fec.sha256(fit_dir(p) / f'm191_{ARM}_of_{p}.pt'):
            sys.exit(f'{p}: unfinished or foreign fit')
        mv = {w: np.load(fit_dir(p) / f'held_{w}.npz') for w in ('base', ARM)}
        for g, s, held, pre, e in m82.games_of(p):
            if not held:
                continue
            z = np.load(f'{pre}.late.npz')
            M = np.unpackbits(z['mask'], axis=1)[:, :18].astype(bool)
            S, k, al = m82.free_moves(z['new'], M), np.arange(len(M)), z['alive']
            m = {'base': mv['base'][f'move_{s}'].astype(np.int64), 'move': mv[ARM][f'move_{s}'].astype(np.int64)}   # g1_counts' slot 'move' holds MOVE-2 here
            if any(len(x) != len(M) or not M[k, x].all() for x in m.values()):
                sys.exit(f'{s}: held-out moves do not fit the game')
            n = f'{p}/{g}/{s}'
            per[n] = m82.g1_counts(S, m82.counting(S, M, al), k, {**m, 'static': m['base']})          # 'static' = the base (unused slot of M182's rule)
            b = {w: mv[w][f'bomb_{s}'] for w in mv}
            extra[n] = {'alive': int(al.sum()), 'dead': int((~al).sum()), 'base_equals_played': int((m['base'] == z['move']).sum()), 'decisions': len(M),
                        'changed_alive': int((m['move'] != m['base'])[al].sum()), 'bomb_differs_alive': int((b[ARM] != b['base'])[al].sum()),
                        'bomb_differs_dead': int((b[ARM] != b['base'])[~al].sum())}
    rule = m82.g1_rule(list(per.values()))
    r = {'task': TASK_ID, 'gate': 'G1', 'base': BASE, 'arm': ARM, 'note': "slot 'move' = MOVE-2, slot 'base' = MOVE, slot 'static' = MOVE (unused)",
         'driver_sha256': fec.sha256(__file__), 'cp1_driver_sha256': fec.sha256(HERE / 'm191_cp1_eval.py'), 'held_out_games': len(per), **rule,
         'by_lineage': {str(p): {k: v for k, v in m82.g1_rule([x for n, x in per.items() if n.startswith(str(p))]).items() if k in ('pooled', 'ratio')} for p in PARENTS},
         'by_row': {g: {k: v for k, v in m82.g1_rule([x for n, x in per.items() if n.split('/')[1] == g]).items() if k in ('pooled', 'ratio')} for g in m82.SD},
         'totals': {k: sum(x[k] for x in extra.values()) for k in next(iter(extra.values()))}, 'per_game': per, 'per_game_extra': extra, 'fits': fits}
    _wj(f, r)
    print(json.dumps({k: v for k, v in r.items() if k not in ('per_game', 'per_game_extra', 'fits')}, indent=1))
    return 0


# ------------------------------------------------------------------ dataset card, main
def cmd_card(a):
    m82.cmd_card(a)
    f = OUT_DIR / 'DATASET_CARD.json'
    r = json.loads(f.read_text())
    r.update(name='m191_move_late_games_20261223', purpose='refit of MOVE (M182) on its own whole late-stage games: one more on-policy round (training data, never an evaluation)',
             source='rebuilt Taisei simulator; greedy games of MOVE alone (630 inputs: 612 + the 18 moving-laser hit times), own moves executed, no shield, no rule',
             fields=dict(r['fields'], inputs='the 612 base inputs are rebuilt by open-loop replay and checked by sha256 (feat.json); the 18 appended inputs = encoded(new), checked '
                                                 'per decision in the game (m191.json)'))
    _wj(f, r)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    bind()
    children = {'episode': cmd_episode, 'features': m82.cmd_features, 'fit-arm': cmd_fit_arm, 'moves': cmd_moves}
    if argv and argv[0] in children:
        return children[argv[0]](argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m191-data', 'm191-fit'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--parent', type=int, required=True)
        s.add_argument('--hard-stop', type=int, required=True)
    for name in ('identity', 'smoke'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
    for name in ('step0', 'seed-scan', 'g0', 'g1', 'card'):
        sub.add_parser(name)
    a = ap.parse_args(argv)
    if a.mode == 'seed-scan':
        print(json.dumps(seed_scan(), indent=1))
        return 0
    return {'m191-data': m82.cmd_data, 'm191-fit': cmd_fit, 'identity': cmd_identity, 'smoke': m82.cmd_smoke, 'step0': cmd_step0, 'g0': cmd_g0, 'g1': cmd_g1,
            'card': cmd_card}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
