#!/usr/bin/env python3
"""M165 (LONG, lane B): the rollouts execute the policy's own move, the shield only labels -- TRAINING driver (evaluation: m165_own_eval.py).

Brief claude/taisei-rsi-worker-brief-20261217-e.md, lane B 1 (supervisor Cycle 118).
H165: with the policy's own moves executed in the rollouts and the shield's move kept as the aux label wherever it would have overridden, the policy learns
to dodge by itself: hit less and clearing more ALONE than the same training with the shield's moves executed.

THIN WRAPPER over the pinned M163 driver (m163_teach_both.py 628dbdee..., never edited; through it M149 segment 2, M153's death-bomb rule, M157's swept
inputs, M106's rollout patch). ARM = OWN-215, three lineages: M163's recipe byte for byte (parent DBT-179 + Adam, indices 180..215, schedule, caps, torch
seeds, rollout seeds, windows 172..179). REF = DBS-215 = M163's ARM (no new training here).
THE ONE CHANGE (`install_own`): M106's patched Categorical computes the shield for every decision and returns the SHIELD's move; a subclass on top of it
returns the SAMPLED move instead. So the sampled move is executed, stored and gets its own log-probability. Nothing else is touched:
  aux label    M106's label wrapper still replaces the recipe's label by the shield's move on overridden decisions, and only there;
  rule Bomb    M98's trigger still reads the shield's best move (t_new), which is no longer the move played (disclosed); the Bomb is still executed + labelled;
  death-bomb rule, wall mask, skill head, loss weights: as M163.
The sampled move is always drawn first, so ARM and REF see the same random stream until the first override.
M106's row check compares row[1] (the shield's move) with the executed move; in this mode the executed move is row[0], so the check is asked about row[0]
(`rows_as_played`) and the shield's move is checked as the LABEL instead (`own_check`). Record per phase: <cdir>/own/phase<j>.json.

Step 0 (`m165-checks`, before the preregistration; Intel only, lineage 48600), from one window replay 172..179:
  (a) switch at "shield" (execute): S2 Hard, 4,096 decisions == M163's committed plumbing phase 3 on every field incl. all update statistics;
  (b) switch at "own" (label only): S3 Hard and S5 Normal, 25,088 decisions each: all conditions of M163's plumbing phases + own_check; equal to the
      "shield" run up to the first override (S3 Hard: M163's committed plumbing phase 2; S5 Normal: played here);
  (c) report: overrides per 1,000 alive decisions, hits, share of decisions past frames 3,000 / 6,000, next to the "shield" run's.
Modes: phase / restore (children), m165-checks, m165-train (runner), audit, train-report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN163 = '628dbdee4d6c3fc28150f7fd75a12f456e89362740abe5635d9c23d718e794a3'
if hashlib.sha256((HERE / 'm163_teach_both.py').read_bytes()).hexdigest() != PIN163:
    raise SystemExit('M165: the pinned m163_teach_both.py differs')
import m163_teach_both as m163  # noqa: E402  (pinned; its names are rebound by wire165 only, never at import)

m157, m153, m149, m143, m139 = m163.m157, m163.m153, m163.m149, m163.m143, m163.m139
_wj, read_gz, sha256 = m163._wj, m163.read_gz, m143.sha256
TASK_ID, EXPERIMENT, PREREG_MARK = 'M165', 'E58ownmoves', 'M165 preregistration'
OUT_DIR = HERE / 'evidence' / 'm165_own_moves_20261217'
RESULTS, PARENTS, START, LO, HI = m163.RESULTS, list(m163.PARENTS), m163.START, m163.LO, m163.HI
OWN, SHIELD = 'own', 'shield'                                       # the switch: whose move is executed
JOBS = {'checks': 'm165-step0-20261217', 'train': 'm165-train-20261217'}
CTRL_DIR = {p: m163.chain_dir(p) for p in PARENTS}                  # M163's chains (DBS), captured before any rebinding
M163_OUT = m163.OUT_DIR
M163_SMOKE = {'s3h': M163_OUT / 'checks' / 'train' / 'smoke' / 'm163_smoke2_of_48600', 's2h': M163_OUT / 'checks' / 'train' / 'smoke' / 'm163_smoke3_of_48600'}
LINEAGE = m163.IDENTITY_LINEAGE
PLUMBING = {'exec_s2h': (2, 3, 4_096, SHIELD), 'own_s3h': (3, 3, 25_088, OWN), 'own_s5n': (5, 2, 25_088, OWN), 'exec_s5n': (5, 2, 25_088, SHIELD)}
CHECKS_STOP = 8 * 25_088 + sum(x[2] for x in PLUMBING.values())     # 280,064
LATE = (3_000, 6_000)
LOGP_TOL = m153.LOGP_TOL
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def cand(p, arm=OWN):
    if arm != OWN:
        raise ValueError(arm)
    return f'm165_{arm}_of_{p}'


def chain_dir(p, results=RESULTS):
    return pathlib.Path(results) / JOBS['train'] / f'train-{OWN}-{p}' / cand(p)


# ------------------------------------------------------------------ pure rules (tested)
def rows_as_played(rows):
    """M106's rows with the executed move (= the sampled one, row[0]) where its check expects it (row[1])."""
    return [[r[0], r[0]] + list(r[2:]) for r in rows]


def own_check(steps, rows, base, actions, logp, moves):
    """Pure, one phase. Executed = stored = the drawn move (moves 'own') or the shield's move ('shield') on every row; stored skill = executed skill; the
    movement label is the shield's move on every overridden row and the recipe's own label elsewhere; stored joint log-probability = the recomputed one."""
    n, ex = len(steps), {OWN: 0, SHIELD: 1}[moves]
    r = {'moves': moves, 'rows': n, 'lengths_ok': n == len(rows) == len(base) == len(actions) == len(logp)}
    z = list(zip(steps, rows, base, actions))
    r['executed_mismatches'] = sum(1 for s, w, _, a in z if not int(s['move']) == int(w[ex]) == int(a[0]))
    r['skill_mismatches'] = sum(1 for s, w, _, a in z if not int(s['skill']) == int(w[8]) == int(a[1]))
    r['label_mismatches_overridden'] = sum(1 for s, w, _, _ in z if w[2] and int(s['v31']) != int(w[1]))
    r['label_mismatches_elsewhere'] = sum(1 for s, w, b, _ in z if not w[2] and int(s['v31']) != int(b))
    r['shield_rows_consistent'] = all(bool(w[2]) == (int(w[0]) != int(w[1])) for w in rows)
    r['logprob_max_abs_diff'] = max((abs(x - y) for x, y in logp), default=0.0)
    r['overrides'] = sum(1 for w in rows if w[2])
    r['first_override'] = next((i for i, w in enumerate(rows) if w[2]), None)
    r['ok'] = bool(r['lengths_ok'] and r['shield_rows_consistent'] and r['logprob_max_abs_diff'] <= LOGP_TOL and not any(
        r[k] for k in ('executed_mismatches', 'skill_mismatches', 'label_mismatches_overridden', 'label_mismatches_elsewhere')))
    return r


def prefix_up_to_override(mine, theirs):
    """Pure. mine / theirs = (steps, rows) of the same phase with the switch at 'own' / 'shield': equal before the first override; at it the same state, the
    same drawn move, the same shield row and label, and only the executed move (hence what follows) differs."""
    (sa, ra), (sb, rb) = mine, theirs
    i = next((k for k, w in enumerate(ra) if w[2]), None)
    if i is None:
        return {'first_override': None, 'ok': sa == sb and ra == rb}
    x, y = dict(sa[i]), dict(sb[i])
    after = ('move', 'post_alive', 'post_deaths', 'digest_after')   # consequences of the step
    same_state = {k: v for k, v in x.items() if k not in after} == {k: v for k, v in y.items() if k not in after}
    r = {'first_override': i, 'equal_before': sa[:i] == sb[:i] and ra[:i] == rb[:i], 'same_state_row_and_label': same_state and ra[i] == rb[i],
         'moves_there': [int(x['move']), int(y['move'])], 'first_difference': next((k for k, (u, v) in enumerate(zip(sa, sb)) if u != v), None)}
    r['ok'] = bool(r['equal_before'] and r['same_state_row_and_label'] and r['moves_there'] == [int(ra[i][0]), int(rb[i][1])] and r['first_difference'] == i)
    return r


def rollout_stats(steps, rows, hits):
    """Pure. (c) of the brief, one phase: overrides per 1,000 alive decisions, hits, how late in their episode the decisions are."""
    al = [i for i, s in enumerate(steps) if s['alive']]
    over = sum(1 for i in al if rows[i][2])
    return {'decisions': len(steps), 'alive': len(al), 'overrides_alive': over, 'overrides_per_1000': 1000 * over / len(al), 'fallbacks': sum(int(w[5]) for w in rows),
            'hits': hits, 'hits_per_1000': 1000 * hits / len(al), 'episodes': sum(1 for s in steps if s['k'] == 0),
            **{f'past_{t}': sum(1 for s in steps if s['k'] >= t) / len(steps) for t in LATE}}


def pool(stats):
    """Pure. The same over several phases."""
    s = {k: sum(x[k] for x in stats) for k in ('decisions', 'alive', 'overrides_alive', 'fallbacks', 'hits', 'episodes')}
    return dict(s, overrides_per_1000=1000 * s['overrides_alive'] / s['alive'], hits_per_1000=1000 * s['hits'] / s['alive'],
                **{f'past_{t}': sum(x[f'past_{t}'] * x['decisions'] for x in stats) / s['decisions'] for t in LATE})


def train_part_ok(r):
    pl, i = r.get('plumbing') or {}, r.get('identity') or {}
    return bool((r.get('window_172_179') or {}).get('ok') and r.get('same_vendor') is True and sorted(pl) == sorted(PLUMBING)
                and all(x.get('pass') is True and (x.get('own') or {}).get('ok') is True and x['own'].get('moves') == PLUMBING[k][3] for k, x in pl.items())
                and bool(i) and all(v is True for v in i.values()) and sorted(r.get('prefix') or {}) == ['s3h', 's5n']
                and all(x.get('ok') is True and x.get('first_override') is not None for x in r['prefix'].values()))


def checks_passed(out_dir=None):
    """Step 0 = checks/train (this file) and checks/eval (m165_own_eval.py)."""
    d, rec = pathlib.Path(out_dir or OUT_DIR) / 'checks', {}
    for k in ('train', 'eval'):
        f = d / k / 'checks.json'
        if not f.exists():
            return False
        rec[k] = json.loads(f.read_text())
    return bool(train_part_ok(rec['train']) and rec['eval'].get('pass') is True)


# ------------------------------------------------------------------ wiring
def wire165(seg=2):
    """M163's module under M165's names (its functions read these globals), then its own wiring."""
    for k, v in dict(TASK_ID=TASK_ID, EXPERIMENT=EXPERIMENT, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, DBS=OWN, JOBS=dict(JOBS), ME=list(ME), cand=cand,
                     checks_passed=checks_passed, PLUMBING=((0, 0, 0),) + tuple(x[:3] for x in PLUMBING.values())).items():
        if not hasattr(m163, k):
            raise SystemExit(f'm163 has no {k}')
        setattr(m163, k, v)
    if m163.chain_dir(PARENTS[0]) != chain_dir(PARENTS[0]):
        raise SystemExit('M165: unexpected chain directory')
    return m163.wire(seg)


# ------------------------------------------------------------------ children
def install_own(moves, real, arm, p, j, work, cdir):
    """Around M106's install106 (real): the recorder of the recipe's own label below M106's label wrapper, the switch above M106's sampler, a read-only look
    at every rollout before its update (stored actions, stored against recomputed joint log-probability of every row), the phase record."""
    import numpy as np
    import torch
    import m61_stage3_ppo as m61
    import m67_v4_demo_ppo as m67
    from native_rl import torch_ppo
    from native_rl.ppo_v2 import apply_movement_mask
    m106 = m139.m106mod()
    base, actions, logp, orig_label, orig_check = [], [], [], m61.teacher_label, m106.check_phase_rows

    def label(env, obs, stage):
        r = orig_label(env, obs, stage)
        base.append(int(r[0]))
        return r
    m61.teacher_label = label
    if moves == OWN:
        m106.check_phase_rows = lambda steps, rows, bomb_rec, a: orig_check(steps, rows_as_played(rows), bomb_rec, a)
    out = real(arm, p, j, work, cdir)
    if moves == OWN:
        shielded = torch_ppo.Categorical

        class OwnMove(shielded):
            def sample(self, sample_shape=torch.Size()):
                a = super().sample(sample_shape)                    # draws, asks the shield, records, hands the label on
                if tuple(self.logits.shape) != (1, 18):
                    return a
                cur = m106._S.cur
                if cur is None or int(a.item()) != int(cur[1]):
                    raise RuntimeError('own moves: no fresh shield row for this decision (fail closed)')
                return torch.as_tensor([int(cur[0])], dtype=a.dtype)
        torch_ppo.Categorical = OwnMove
    orig_opt = torch_ppo.optimize

    def optimize(model, optimizer, rollout, *args, **kw):
        with torch.no_grad():                                       # batch > 1: M106's batch-1 forward hook never sees it
            lg, sk, _ = model(torch.as_tensor(np.asarray(rollout['states']), dtype=torch.float32))
            ml = torch.log_softmax(apply_movement_mask(lg, rollout['movement_masks']), 1)
            sl = torch.log_softmax(torch_ppo.apply_skill_action_mask(sk, rollout['skill_masks']), 1)
        for i, (mv, s) in enumerate(rollout['actions']):
            actions.append([int(mv), int(s)])
            logp.append([float(rollout['logprobs'][i]), float(ml[i, int(mv)] + sl[i, int(s)])])
        return orig_opt(model, optimizer, rollout, *args, **kw)
    torch_ppo.optimize = optimize

    def finish():
        steps, rows = read_gz(pathlib.Path(cdir) / 'steps' / f'phase{j}.steps.jsonl.gz'), m157._rows_of(cdir, j)
        r = own_check(steps, rows, base, actions, logp, moves)
        d = pathlib.Path(cdir) / 'own'
        d.mkdir(parents=True, exist_ok=True)
        (d / f'phase{j}.json').write_text(json.dumps(r, sort_keys=True) + '\n')
        if not r['ok']:
            (pathlib.Path(work) / f'state_phase{j}.json').unlink(missing_ok=True)      # the chain sees a failed phase
    m67.EXIT_HOOKS.append(finish)                                   # after M106's own finish, which writes the rows
    return out


def cmd_phase(argv):
    """One M165 phase (180..215, own moves, after the preregistration) or a step-0 plumbing phase (--moves own | shield)."""
    argv, moves = list(argv), OWN
    if '--moves' in argv:
        k = argv.index('--moves')
        moves = argv[k + 1]
        del argv[k:k + 2]
        if moves not in (OWN, SHIELD) or '--smoke-stage' not in argv:
            sys.exit('--moves own | shield: step-0 plumbing phases only')
    j, cdir = int(argv[argv.index('--phase') + 1]), pathlib.Path(argv[argv.index('--cdir') + 1])
    if '--identity' in argv or not LO <= j <= HI:
        sys.exit('M165 trains indices 180..215 of the three lineages')
    if (cdir / 'own' / f'phase{j}.json').exists():
        sys.exit('phase already recorded')
    wire165(2)
    m106 = m139.m106mod()
    real = m106.install106
    m106.install106 = lambda arm, pp, jj, w, cd: install_own(moves, real, arm, pp, jj, w, cd)        # M163's child puts its two wrappers around this one
    return m163.cmd_phase(argv)


def cmd_restore(argv, audit=False):
    wire165(2)
    return m163.cmd_restore(argv, audit=audit)


# ------------------------------------------------------------------ step 0, training part
def phase_files(c, j):
    """Everything of one committed phase that must be equal between two runs of the same code on the same CPU vendor."""
    import numpy as np
    z = {f'{k}.{x}': v[x].tolist() for k, v in (('labels', np.load(c / 'labels' / f'phase{j}.npz')), ('skill', np.load(c / 'skill' / f'phase{j}.labels.npz')))
         for x in v.files}
    js = {k: json.loads((c / k / f'phase{j}.json').read_text()) for k in ('bomb', 'db', 'skill', 'swept', 'difficulty')}
    js['swept'].pop('block_ms')                                     # a wall time
    return {'steps': read_gz(c / 'steps' / f'phase{j}.steps.jsonl.gz'), 'skill_rows': read_gz(c / 'skill' / f'phase{j}.rows.jsonl.gz'), 'labels': z,
            **{f'{k}_record': v for k, v in js.items()}, 'update_stats': m149.update_stats(c / 'train.jsonl', j)}


def stats_of(c, j):
    return rollout_stats(read_gz(c / 'steps' / f'phase{j}.steps.jsonl.gz'), read_gz(c / 'skill' / f'phase{j}.rows.jsonl.gz'),
                         len(json.loads((c / 'bomb' / f'phase{j}.json').read_text()).get('life_losses', [])))


def steps_rows(c, j):
    return read_gz(c / 'steps' / f'phase{j}.steps.jsonl.gz'), read_gz(c / 'skill' / f'phase{j}.rows.jsonl.gz')


def cmd_checks(a):
    wire165(2)
    m75 = m143.bind().apply87()
    m67, vendor, p = m75.m67, m149.vendor_of(m75.cpu_record()['model_name']), LINEAGE
    theirs = json.loads((M163_OUT / 'checks' / 'train' / 'checks.json').read_text())
    if vendor != m163.IDENTITY_VENDOR or m149.vendor_of(theirs['cpu']['model_name']) != vendor:
        sys.exit(f'like for like needs {m163.IDENTITY_VENDOR}: {vendor}, {theirs["cpu"]}')
    out = pathlib.Path(a.out_dir) / 'checks' / 'train'
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, min(int(a.hard_stop), CHECKS_STOP))
    bud.write()
    R = m75.Run(a)
    rec = {'task': TASK_ID, 'part': 'train', 'cpu': m75.cpu_record(), 'lineage': p, 'm163_plumbing_cpu': theirs['cpu'], 'same_vendor': True,
           'parent_gates': {str(q): m163.parent_model(q, 2)[1] for q in PARENTS}, 'library_sha256': sha256(a.library),
           'pins': dict(m163.PINS, **m157.PINS, **{'m163_teach_both.py': PIN163}, **{f: sha256(HERE / f) for f in m149.PIN_FILES}),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')}}

    def done(ok, why=None):
        rec.update({'pass': bool(ok), 'driver_sha256': sha256(__file__)}, **({'failed': why} if why else {}))
        rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
        _wj(out / 'checks.json', rec)
        print(json.dumps({k: rec.get(k) for k in ('pass', 'failed', 'decisions', 'identity', 'prefix', 'report')}, indent=1, default=str))
        return 0 if ok else 1
    names = {k: f'm165_{k}_of_{p}' for k in PLUMBING}
    ws = m143.prepare143(a, R, bud, p, rec, list(names.values()))
    rec['window_172_179'] = rec.pop('window', None)
    if ws is None:
        return done(False, 'window restore 172..179 failed')
    keys = ('features_sha256', 'masks_sha256', 'labels_sha256', 'digest_mismatches', 'states')
    w = rec['window_172_179']
    w['equal_to_m163'] = all({x: w['summaries'][i][x] for x in keys} == {x: theirs['window_172_179']['summaries'][i][x] for x in keys} for i in w['summaries'])
    w['ok'] = bool(w['ok'] and w['equal_to_m163'])
    m114, rc = m143.wire114(OWN), {}

    def one(k):
        s, d, n, moves = PLUMBING[k]
        cmd = m114._phase_cmd(a, p, LO, ws[names[k]], out / 'smoke' / names[k], OWN, ['--smoke-stage', str(s), '--smoke-difficulty', str(d), '--smoke-steps', str(n),
                                                                                     '--smoke-warmup', '0', '--moves', moves])
        rc[k] = R.job(bud, names[k], n, cmd, str(out / f'{names[k]}.log'), 0)[0]
    m75._threads([(one, (k,)) for k in PLUMBING])
    rec['plumbing'] = {}
    for k, (s, d, n, _) in PLUMBING.items():
        c = out / 'smoke' / names[k]
        if rc[k] != 0:
            rec['plumbing'][k] = {'rc': rc[k], 'pass': False}
            continue
        x = rec['plumbing'][k] = m163.plumbing_result(c, s, d, n)
        x.update(own=json.loads((c / 'own' / f'phase{LO}.json').read_text()), driver_sha256=sha256(__file__))
    if any(v != 0 for v in rc.values()):
        return done(False, f'plumbing rc {rc}')
    c = {k: out / 'smoke' / names[k] for k in PLUMBING}
    u, v = phase_files(c['exec_s2h'], LO), phase_files(M163_SMOKE['s2h'], LO)
    rec['identity'] = {k: u[k] == v[k] for k in v}
    rec['prefix'] = {'s3h': prefix_up_to_override(steps_rows(c['own_s3h'], LO), steps_rows(M163_SMOKE['s3h'], LO)),
                     's5n': prefix_up_to_override(steps_rows(c['own_s5n'], LO), steps_rows(c['exec_s5n'], LO))}
    rec['report'] = {'s3h': {OWN: stats_of(c['own_s3h'], LO), SHIELD: stats_of(M163_SMOKE['s3h'], LO)},
                     's5n': {OWN: stats_of(c['own_s5n'], LO), SHIELD: stats_of(c['exec_s5n'], LO)}}
    return done(train_part_ok(rec))


# ------------------------------------------------------------------ worker side
def prefix_vs_ctrl(p, results=RESULTS):
    """Phase 180 against M163's: equal up to the first override (same CPU vendor only; else reported)."""
    c = chain_dir(p, results)
    cpu = [json.loads((d.parent / 'runner_job.json').read_text())['cpu']['model_name'] for d in (c, CTRL_DIR[p])]
    same = m149.vendor_of(cpu[0]) == m149.vendor_of(cpu[1])
    r = prefix_up_to_override(steps_rows(c, LO), steps_rows(CTRL_DIR[p], LO))
    return dict(r, cpu=cpu, same_vendor=same, ok=r['ok'] if same else None)


def train_integrity(results=RESULTS):
    """M163's own integrity report on this chain + the per-phase own-move record + phase 180 against DBS's; rollout statistics of both chains."""
    wire165(2)
    t = m163.train_integrity(results)
    for p in PARENTS:
        r, c = t['per_lineage'][str(p)], chain_dir(p, results)
        own = {str(j): json.loads((c / 'own' / f'phase{j}.json').read_text()) for j in range(LO, HI + 1) if (c / 'own' / f'phase{j}.json').exists()}
        r['own'], r['own_ok'] = own, len(own) == HI - LO + 1 and all(x['ok'] and x['moves'] == OWN for x in own.values())
        r['prefix_vs_dbs'] = prefix_vs_ctrl(p, results)
        r['rollouts'] = {k: {str(j): stats_of(d, j) for j in range(LO, HI + 1)} for k, d in ((OWN, c), ('dbs', CTRL_DIR[p]))}
        r['rollouts_pooled'] = {k: pool(list(x.values())) for k, x in r['rollouts'].items()}
        r['pass'] = bool(r['pass'] and r['own_ok'] and r['prefix_vs_dbs']['ok'] is not False)
    t['rollouts_pooled'] = {k: pool([x for p in PARENTS for x in t['per_lineage'][str(p)]['rollouts'][k].values()]) for k in (OWN, 'dbs')}
    t['rollouts_by_stage'] = {f's{s}d{d}': {k: pool([x for p in PARENTS for j, x in t['per_lineage'][str(p)]['rollouts'][k].items() if m149.scale_sd(int(j)) == (s, d)])
                                            for k in (OWN, 'dbs')} for s, d in sorted({tuple(m149.scale_sd(j)) for j in range(LO, HI + 1)})}
    t['pass'] = all(r['pass'] for r in t['per_lineage'].values())
    return t


def dataset_card(results=RESULTS):
    wire165(2)
    c = m163.dataset_card(results)
    c.update(name='M165 OWN continuation training rollouts and labels (M163\'s recipe; the policy\'s own sampled move is executed, the shield only labels)',
             task=TASK_ID, arm=OWN, created_by='lane B worker', source='GitHub-hosted runner jobs ' + JOBS['train'],
             executed_moves='the move drawn from the policy\'s masked distribution on every decision (M163: the shield\'s move on overridden decisions)',
             seeds_note='the same rollout seeds and torch seeds as M163 on purpose (matched control DBS-215)',
             excluded='dev 42152-42167, the sealed range, evaluation 187120-187135 / 187320-187335 / 187420-187435 / 175340-175435, pipelines 178896-178905, 187530-187539')
    c['labels']['movement'] = 'v3.1 (Stage 3) / v3-m3 (Stages 2, 4, 5, 6), replaced by the shield\'s move wherever the shield WOULD have overridden the played move'
    c['labels']['skill'] += '; the M98 trigger is computed for the shield\'s best move, which is not the move played on overridden decisions'
    return c


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    audit = '--audit' in argv
    argv = [x for x in argv if x != '--audit']
    if argv and argv[0] == 'phase':
        return cmd_phase(argv)
    if argv and argv[0] == 'restore':
        return cmd_restore(argv, audit=audit)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m165-checks', 'm165-train'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=m149.TRAIN_JOB_STOP)
        s.add_argument('--wall-limit-s', type=float, default=m143.JOB_WALL_S)
        if name == 'm165-train':
            s.add_argument('--parent', required=True)
            s.add_argument('--arm', choices=[OWN], default=OWN)
    s = sub.add_parser('audit')
    for k in ('library', 'resource-path', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    sub.add_parser('train-report')
    a = ap.parse_args(argv)
    if a.mode == 'm165-checks':
        return cmd_checks(a)
    if a.mode == 'm165-train':
        if a.hard_stop > m149.TRAIN_JOB_STOP:
            sys.exit('per-job hard stop above the line')
        wire165(2)
        return m143.cmd_train(a)
    if a.mode == 'audit':
        wire165(2)
        return m157.cmd_audit(a)
    r = train_integrity()
    _wj(OUT_DIR / 'train' / 'train.json', r)
    _wj(OUT_DIR / 'train' / 'DATASET_CARD.json', dataset_card())
    print(json.dumps({'pass': r['pass'], 'decisions': r['decisions'], 'rollouts_pooled': r['rollouts_pooled'],
                      'per_lineage': {p: {**{k: v for k, v in x.items() if isinstance(v, (bool, int, float, str))}, 'audit': x['audit'], 'prefix': x['prefix_vs_dbs']}
                                      for p, x in r['per_lineage'].items()}}, indent=1))
    return 0 if r['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
