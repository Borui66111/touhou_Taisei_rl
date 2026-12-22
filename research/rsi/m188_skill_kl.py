#!/usr/bin/env python3
"""M188 (lane B): one network with MOVE's moves and LATE-251's Bombs -- OFFLINE driver (fits, offline gate G0). CP1: m188_cp1_eval.py.

Brief claude/taisei-rsi-worker-brief-20261222-d.md, lane B 3 (supervisor Cycle 151; design = brief 20261222-c lane B 4, with the supervisor's rulings (a) and (b)).
H188: M182's refit plus a distillation loss that keeps LATE-251's Bomb decisions gives one network ("MOVE-K") that clears more than MOVE alone (and about as many as HYB-M).
FIT (`m188-fit`, runner, one job per lineage): M182's MOVE fit exactly (m182_late_refit.py, pinned: same base LATE-251 per lineage, same committed data games
  187610-187699 and fit / held-out split, the same open-loop replay of them, the same 18 moving-laser inputs (add_in, zero-initialised), label loss, safe-set loss,
  18,816 updates, lr, gradient clip, Adam state, random streams [p, 182, 0] / [p, 182, 1]) PLUS ONE TERM:
    LAMBDA x KL(teacher || student) of the skill head, teacher = LATE-251 of the same lineage, frozen: its skill logits on its own 612 inputs, computed once before
    the first update (the start model with add_in = 0 is LATE-251 on x[:612]; checked: add_in is all zero at the start). LAMBDA = 1.0.
    Rows (ruling (b)): every fit row (alive and dead, i.e. the death-bomb window included) is eligible; each update draws KL_BATCH = 64 of them uniformly without
    replacement from a third random stream [p, 188, 2], so M182's two streams draw exactly as in M182. Unmasked 3-way skill distributions (the fit rows carry no skill mask).
    Side effect of the one change, disclosed: M182's fit gives the skill head no gradient, so Adam skipped it (it stayed LATE-251's); with the term the skill head has a
    gradient, so Adam also moves it by its restored moments (measured locally on one update with lambda 0: skill_actor max |change| 2.6e-5, every other parameter equal).
  Identity inside the job (fail closed), three one-update fits from the same start: (1) LAMBDA, (2) lambda 0 with the term present, (3) no term (= M182's MOVE fit).
    (1) v (2): every parameter within ID_TOL = 1e-6 (at the start the student equals the teacher, so the term's gradient is float rounding), and the KL logged at
    the first update <= KL_TOL = 1e-8.   (1) v (3): every parameter outside the skill head (skill_actor.*) within ID_TOL; the skill head's difference is recorded.
G0 (`g0`, offline, read once, M182's held-out games of the three lineages):
  (i) skill argmax agreement of MOVE-K with LATE-251 on held-out ALIVE rows >= 0.98 AND mean |P_K(Bomb) - P_L(Bomb)| over the same rows <= 0.02 (lineages pooled;
      unmasked softmax; dead rows and per lineage reported);
  (ii) ruling (a): per lineage, M182's G1 move measure: keep = (1 - ratio_K) / (1 - ratio_MOVE) >= 0.90, ratio = unsafe(model) / unsafe(LATE-251) on counting
      decisions >= 10,000 by the new times (M182's g1_counts / g1_rule), ratio_MOVE = M182's committed G1 value (evidence/m182_late_refit_20261221/g1.json,
      by_lineage.<p>.ratio.from.move: 0.416 / 0.328 / 0.320); MOVE-K's ratio by the same code on the same held-out rows.
  PASS iff (i) and (ii) for all three lineages; a miss = H188 FALSIFIED at G0.
BUDGET soft 7M, hard 8M in all (the fit jobs' replays of the data games are counted: M182's 1,690,040; CP1 in m188_cp1_eval.py).
Seeds: pipelines 200600-200619; no new game in the fit.
Modes: features / fit-arm / moves (children), m188-fit (runner entry), g0."""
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
        raise SystemExit(f'M188: the pinned {_f} differs')
import numpy as np  # noqa: E402
import m182_late_refit as m82  # noqa: E402  (keeps M182's own names: its data games carry task M182)

fec, ev, _wj, m172 = m82.fec, m82.ev, m82._wj, m82.m172
TASK_ID, PREREG_MARK, G0_MARK = 'M188', 'M188 preregistration', 'M188 G0'
OUT_DIR = HERE / 'evidence' / 'm188_skill_kl_20261222'
RESULTS, PARENTS = m82.RESULTS, m82.PARENTS
JOBS = {'fit': 'm188-fit-20261222'}
ARM, LAMBDA, KL_BATCH, KL_STREAM = 'movek', 1.0, 64, 188
ID_TOL, KL_TOL = 1e-6, 1e-8
SKILL_HEAD = ('skill_actor.',)
G0_AGREE, G0_DP, G0_KEEP = Fraction(49, 50), Fraction(1, 50), Fraction(9, 10)        # exact: 0.98, 0.02, 0.90
M182_G1 = m82.OUT_DIR / 'g1.json'
BUDGET, TOTAL_HARD_STOP = 7_000_000, 8_000_000
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


# ------------------------------------------------------------------ pure measures (tested)
def softmax(z):
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def kl_rows(teacher, student):
    """Pure. KL(softmax(teacher) || softmax(student)) per row (numpy reference of the torch term)."""
    t, s = np.asarray(teacher, np.float64), np.asarray(student, np.float64)
    lt = t - t.max(1, keepdims=True)
    lt = lt - np.log(np.exp(lt).sum(1, keepdims=True))
    ls = s - s.max(1, keepdims=True)
    ls = ls - np.log(np.exp(ls).sum(1, keepdims=True))
    return (np.exp(lt) * (lt - ls)).sum(1)


def skill_agreement(sk_k, sk_l, rows):
    """Pure. (argmax agreement, mean |dP(Bomb)|, rows) of two skill-logit arrays on the selected rows."""
    rows = np.asarray(rows, bool)
    n = int(rows.sum())
    if n == 0:
        return {'rows': 0, 'agreement': None, 'mean_abs_dp_bomb': None}
    a, b = np.asarray(sk_k)[rows], np.asarray(sk_l)[rows]
    return {'rows': n, 'agreement': float((a.argmax(1) == b.argmax(1)).mean()), 'mean_abs_dp_bomb': float(np.abs(softmax(a)[:, 1] - softmax(b)[:, 1]).mean()),
            'agree_count': int((a.argmax(1) == b.argmax(1)).sum())}


def keep_share(ratio_k, ratio_move):
    """Pure. Share of MOVE's G1 reduction that MOVE-K keeps: (1 - ratio_K) / (1 - ratio_MOVE)."""
    return (1 - ratio_k) / (1 - ratio_move)


def g0_rule(pooled_alive, keep):
    """Pure. pooled_alive = skill_agreement(...) on alive held-out rows (lineages pooled); keep = {lineage: keep_share}."""
    ok_i = pooled_alive['rows'] > 0 and Fraction(pooled_alive['agree_count'], pooled_alive['rows']) >= G0_AGREE and pooled_alive['mean_abs_dp_bomb'] <= float(G0_DP)
    ok_ii = {str(p): bool(keep[str(p)] is not None and keep[str(p)] >= float(G0_KEEP)) for p in PARENTS}
    cond = {'skill_agreement_and_dp': bool(ok_i), **{f'keep_{p}': v for p, v in ok_ii.items()}}
    return {'conditions': cond, 'verdict': 'PASS' if all(cond.values()) else 'MISS', 'h188': None if all(cond.values()) else 'FALSIFIED (at G0)',
            'thresholds': {'agreement': float(G0_AGREE), 'mean_abs_dp_bomb': float(G0_DP), 'keep': float(G0_KEEP)}}


def prereg_seen(events):
    return any(e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK) for e in events)


def kl_factory(teacher, X, rng, lam=LAMBDA, batch=KL_BATCH):
    """lam x KL(teacher || student) of the skill head on `batch` uniform rows of X (all rows eligible)."""
    import torch
    T = np.asarray(teacher, np.float32)

    def fn(model):
        ix = np.sort(rng.choice(len(X), size=min(batch, len(X)), replace=False))
        s = model(torch.as_tensor(X[ix]))[1]
        lt = torch.log_softmax(torch.as_tensor(T[ix]), 1)
        kl = (lt.exp() * (lt - torch.log_softmax(s, 1))).sum(1).mean()
        return lam * kl, {'kl': float(kl.detach())}
    return fn


# ------------------------------------------------------------------ children
def cmd_fit_arm(argv):
    """Child: one fit of one lineage = m82.cmd_fit_arm (MOVE arm) with the M188 lines marked."""
    ap = argparse.ArgumentParser()
    for k in ('work-dir', 'out'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--parent', type=int, required=True)
    ap.add_argument('--steps', type=int, default=m82.STEPS)
    ap.add_argument('--lam', type=float, default=LAMBDA)
    ap.add_argument('--no-kl', action='store_true')                             # identity only: M182's MOVE fit without the term
    ap.add_argument('--results')
    a = ap.parse_args(argv[1:])
    import torch
    import e17_ppo_aux_oracle as e17
    import m168_safe_set as m168
    import m61_stage3_ppo as m61
    from native_rl import torch_ppo
    torch.set_num_threads(1)
    p = a.parent
    model, f, h = m82.load_base(p, True)
    if float(model.add_in.weight.detach().abs().max()) != 0.0:                 # M188: the start is LATE-251 on x[:612]
        raise RuntimeError('add_in is not zero at the start (fail closed)')
    d, names = m82.assemble(p, a.work_dir, a.results)
    F = d['new']
    X = np.concatenate([d['X'], m172.encoded(d['new'])], 1)
    d['X'] = None
    lg, sk_t = m82.logits(model, X)                                             # M188: sk_t = LATE-251's skill logits on its own 612 inputs (teacher)
    same = float((np.where(d['M'], lg, -np.inf).argmax(1) == d['move']).mean())
    y, danger = m82.labels_checked(F, d['M'], lg, d['move'])
    S = m82.free_moves(F, d['M'])
    cnt = m82.counting(S, d['M'], d['alive'])
    S2, cnt2 = m168.safe_set(m172.encoded(F), d['M'], d['alive'])
    if not (np.array_equal(S, S2) and np.array_equal(cnt, cnt2)):
        raise RuntimeError('S differs from M168\'s safe_set (fail closed)')
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=m61.LR)
    torch_ppo._restore_init_optimizer(opt, str(f), m61.LR)
    buf = e17.AuxBuffer(cap=len(y))
    buf.add(np.arange(len(y)), X, d['M'], y)
    fn = m168.add_losses(e17.aux_loss_factory(buf, np.random.default_rng([p, m82.STREAM, 0])),
                         m168.safe_factory(X, d['M'], S, cnt, np.random.default_rng([p, m82.STREAM, 1]), m82.WEIGHT))
    if not a.no_kl:
        fn = m168.add_losses(fn, kl_factory(sk_t, X, np.random.default_rng([p, KL_STREAM, 2]), a.lam))   # M188: the one added term
    log, every, acc = [], max(1, a.steps // 12), []
    for n in range(1, a.steps + 1):
        loss, st = fn(model)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        acc.append([st.get('loss'), st.get('safe_loss'), st.get('safe_unsafe_share'), st.get('kl'), float(norm)])
        if n % every == 0:
            log.append({'step': n, **{k: float(np.mean([x[i] for x in acc if x[i] is not None])) for i, k in enumerate(('label_loss', 'safe_loss', 'safe_unsafe_share', 'kl', 'grad_norm_preclip'))}})
            acc = []
            print(json.dumps(log[-1]), flush=True)
    model.eval()
    obj = torch.load(f, map_location='cpu', weights_only=False)
    obj = {k: v for k, v in obj.items() if k not in ('optimizer', 'training_state')}
    obj.update(model={k: v.detach().clone() for k, v in model.state_dict().items()}, input_dim=X.shape[1])
    if sorted(obj['model']) != sorted(set(torch.load(f, map_location='cpu', weights_only=False)['model']) | {'add_in.weight'}):
        raise RuntimeError(f'unexpected parameter names {sorted(obj["model"])}')
    torch.save(obj, a.out)
    probe = X[:4096]
    again = torch_ppo.load_policy(str(a.out), 'cpu')[0]
    eq = all(np.array_equal(u, v) for u, v in zip(m82.logits(model, probe), m82.logits(again, probe)))
    pathlib.Path(f'{a.out}.json').write_text(json.dumps({
        'task': TASK_ID, 'arm': ARM, 'lineage': p, 'base': m82.base_who(), 'start_sha256': h, 'steps': a.steps, 'weight': m82.WEIGHT, 'lambda': None if a.no_kl else a.lam, 'kl_batch': KL_BATCH,
        'lr': opt.param_groups[0]['lr'], 'adam_restored': True, 'inputs': int(X.shape[1]), 'fit_games': names, 'fit_rows': len(y), 'fit_counting': int(cnt.sum()),
        'label_changed_rows': int((y != d['move']).sum()), 'danger_rows': int(danger.sum()), 'base_argmax_equals_played': same, 'log': log,
        'logits_equal_after_reload': eq, 'model_sha256': fec.sha256(a.out), 'add_in_abs_max': float(model.add_in.weight.detach().abs().max())}, indent=1, sort_keys=True) + '\n')
    return 0 if eq else 1


def cmd_moves(argv):
    """Child: = m82.cmd_moves (wide models) + the skill logits -> npz per game: move, bomb (as M182), skill (argmax), pbomb (softmax[:, 1])."""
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
    model, _, _ = m82.load_base(a.parent, True)                                 # the base read wide (add_in = 0) = LATE-251 on x[:612]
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


# ------------------------------------------------------------------ runner entry and G0
def cmd_fit(a):
    p, out, work = int(a.parent), pathlib.Path(a.out_dir) / 'fit', pathlib.Path(a.work_dir)
    if not prereg_seen(ev._events()) or m82.committed_model_sha(m82.cand(p)) is None:
        sys.exit('M188 fits need the preregistration and the committed base')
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
    # identity: one update with LAMBDA, with 0 (term present) and without the term (= M182's MOVE fit), from the same start
    one = {'lam': ['--lam', str(LAMBDA)], 'zero': ['--lam', '0.0'], 'none': ['--no-kl']}
    errs = m81.pool_run([lambda k=k, x=x: child(['fit-arm', '--parent', str(p), '--steps', '1', *x, '--work-dir', str(work), '--out', str(work / f'one_{k}.pt')],
                                               f'one_{k}.log') for k, x in one.items()], 2)
    if errs:
        sys.exit(f'identity fits failed: {errs}')
    _wj(out / 'identity.json', {**identity_check(work / 'one_lam.pt', work / 'one_zero.pt'),
                                'versus_m182_fit': identity_check(work / 'one_lam.pt', work / 'one_none.pt', skip=SKILL_HEAD)})
    if not identity_ok(json.loads((out / 'identity.json').read_text())):
        sys.exit('identity failed: the first update with the KL term differs beyond the tolerance')
    child(['fit-arm', '--parent', str(p), '--work-dir', str(work), '--out', str(out / f'm188_{ARM}_of_{p}.pt')], f'fit_{ARM}.log')
    errs = m81.pool_run([lambda w=w: child(['moves', '--parent', str(p), '--work-dir', str(work), '--out', str(out / f'held_{w}.npz'),
                                            *([] if w == 'base' else ['--model', str(out / f'm188_{ARM}_of_{p}.pt')])], f'moves_{w}.log') for w in ('base', ARM)], 2)
    if errs:
        sys.exit(f'held-out moves failed: {errs}')
    return 0


def identity_rule(max_abs, kl_first, same_names):
    """Pure."""
    return bool(same_names and max_abs is not None and max_abs <= ID_TOL and kl_first is not None and kl_first <= KL_TOL)


def identity_ok(rec):
    """Pure. rec = identity.json: (1) v (2) on every parameter + the first KL; (1) v (3) outside the skill head."""
    return bool(rec.get('equal') is True and (rec.get('versus_m182_fit') or {}).get('equal') is True)


def identity_check(fa, fb, skip=()):
    import torch
    a, b = (torch.load(f, map_location='cpu', weights_only=False)['model'] for f in (fa, fb))
    same = sorted(a) == sorted(b)
    d = {k: float((a[k].double() - b[k].double()).abs().max()) for k in a if k in b and a[k].is_floating_point()} if same else {}
    kept = {k: v for k, v in d.items() if not k.startswith(tuple(skip))}
    kl = json.loads(pathlib.Path(f'{fa}.json').read_text())['log'][0].get('kl')
    mx = max(kept.values()) if kept else None
    return {'equal': identity_rule(mx, kl, same), 'max_abs_difference': mx, 'bitwise_equal': same and all(torch.equal(a[k], b[k]) for k in a),
            'kl_first_update': kl, 'tolerances': {'parameters': ID_TOL, 'kl': KL_TOL}, 'parameters': len(a), 'skipped': sorted(set(d) - set(kept)),
            'skipped_max_abs_difference': {k: d[k] for k in sorted(set(d) - set(kept))}}


def fit_dir(p, results=None):
    return pathlib.Path(results or RESULTS) / JOBS['fit'] / f'fit-{p}' / 'fit'


def committed_g1_move(f=M182_G1):
    g = json.loads(pathlib.Path(f).read_text())
    return {str(p): float(g['by_lineage'][str(p)]['ratio']['from']['move']) for p in PARENTS}


def cmd_g0(a):
    f = OUT_DIR / 'g0.json'
    if f.exists():
        sys.exit('G0 has been read')
    ref, per, fits, alive_k, alive_l, dead_k, dead_l, lin = committed_g1_move(), {}, {}, [], [], [], [], {}
    for p in PARENTS:
        m82.manifest_ok(fit_dir(p).parent)
        if not json.loads((fit_dir(p) / 'replay.json').read_text())['ok'] or not identity_ok(json.loads((fit_dir(p) / 'identity.json').read_text())):
            sys.exit(f'{p}: replay or identity not ok')
        r = fits[str(p)] = json.loads((fit_dir(p) / f'm188_{ARM}_of_{p}.pt.json').read_text())
        if r['steps'] != m82.STEPS or r['lambda'] != LAMBDA or r['start_sha256'] != m82.committed_model_sha(m82.cand(p)) or r['logits_equal_after_reload'] is not True or \
                r['model_sha256'] != fec.sha256(fit_dir(p) / f'm188_{ARM}_of_{p}.pt'):
            sys.exit(f'{p}: unfinished or foreign fit')
        mv = {w: np.load(fit_dir(p) / f'held_{w}.npz') for w in ('base', ARM)}
        cnts, la, ll, lda, ldl = [], [], [], [], []
        for g, s, held, pre, e in m82.games_of(p):
            if not held:
                continue
            z = np.load(f'{pre}.late.npz')
            M = np.unpackbits(z['mask'], axis=1)[:, :18].astype(bool)
            S, k, al = m82.free_moves(z['new'], M), np.arange(len(M)), z['alive']
            m = {'base': mv['base'][f'move_{s}'].astype(np.int64), 'move': mv[ARM][f'move_{s}'].astype(np.int64)}   # g1_counts' slot 'move' holds MOVE-K here
            if any(len(x) != len(M) or not M[k, x].all() for x in m.values()):
                sys.exit(f'{s}: held-out moves do not fit the game')
            per[f'{p}/{g}/{s}'] = c = m82.g1_counts(S, m82.counting(S, M, al), k, {**m, 'static': m['base']})
            cnts.append(c)
            sk_k, sk_l = mv[ARM][f'skill_{s}'], mv['base'][f'skill_{s}']
            la.append(sk_k[al]), ll.append(sk_l[al]), lda.append(sk_k[~al]), ldl.append(sk_l[~al])
        rk = m82.g1_rule(cnts)['ratio']['from']['move']
        lin[str(p)] = {'ratio_from_movek': rk, 'ratio_from_move_committed': ref[str(p)], 'keep': None if rk is None else keep_share(rk, ref[str(p)]),
                       'skill_alive': skill_agreement(np.concatenate(la), np.concatenate(ll), np.ones(sum(len(x) for x in la), bool)),
                       'skill_dead': skill_agreement(np.concatenate(lda), np.concatenate(ldl), np.ones(sum(len(x) for x in lda), bool))}
        alive_k += la
        alive_l += ll
        dead_k += lda
        dead_l += ldl
    A = (np.concatenate(alive_k), np.concatenate(alive_l))
    pooled = skill_agreement(*A, np.ones(len(A[0]), bool))
    D = (np.concatenate(dead_k), np.concatenate(dead_l))
    r = {'task': TASK_ID, 'gate': 'G0', 'driver_sha256': fec.sha256(__file__), 'held_out_games': len(per), 'skill_alive_pooled': pooled,
         'skill_dead_pooled_report': skill_agreement(*D, np.ones(len(D[0]), bool)), 'by_lineage': lin,
         **g0_rule(pooled, {p: x['keep'] for p, x in lin.items()}), 'per_game': per, 'fits': fits}
    _wj(f, r)
    print(json.dumps({k: v for k, v in r.items() if k not in ('per_game', 'fits')}, indent=1))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    m82.rebind()
    m82.ME = ME                                                                 # the features child runs through this file (same function)
    children = {'features': m82.cmd_features, 'fit-arm': cmd_fit_arm, 'moves': cmd_moves}
    if argv and argv[0] in children:
        return children[argv[0]](argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('m188-fit')
    for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s.add_argument('--label-procs', type=int, default=1)
    s.add_argument('--parent', type=int, required=True)
    s.add_argument('--hard-stop', type=int, required=True)
    sub.add_parser('g0')
    a = ap.parse_args(argv)
    return {'m188-fit': cmd_fit, 'g0': cmd_g0}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
