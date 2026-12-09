#!/usr/bin/env python3
"""M78 (G6 LONG, lane B): distil T76 (M76's committed teacher, byte-identical) into the anchored student (P2).

claude/taisei-rsi-worker-brief-20261209-b.md task M78 (rank 3, lane B queued after M77; supervisor Cycle 46).
H78 (brief): T76 collects 91 % of the items it sees with Stage 1 Easy survival intact. Its labels on the student's
own states, used as the aux anchor in the M72 CONTROL recipe, make the student lose fewer items and collect more
without losing clears -- the first learned P2 progress.

Design = M76 CP2 exactly (M72 CONTROL recipe: E28r parents, Stage 1 Easy x 6 phases, beta 0, rollout seeds
85000+ / 100000+ / 101000+, torch seeds 100 p + j + 1,000,000, lambda_aux 1, FIFO 200k from the rebuilt M54 aggregate)
with the new states' aux labels from T76 (m76_safe_pickup_teacher.py unchanged, sha256 pinned). Labels are computed
online in the phase process at each decision (m61.teacher_label replaced; fork from the live state; no lag).
CONTROL = M72's committed phase-5 CONTROL children. Lane-B check seeds 113000-113999.

Modes: smoke / recompute; children: phase / rebuild / val-episode / cp2-fresh.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import random
import shutil
import sys
import threading
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import m76_safe_pickup_teacher as m76  # noqa: E402
import m74_gate_teacher as m74  # noqa: E402
import m73_poc_teacher as m73  # noqa: E402
import m72_s1_pickup_ppo as m72  # noqa: E402
import m70_pickup_ppo as m70  # noqa: E402
import m67_v4_demo_ppo as m67  # noqa: E402
import m61_stage3_ppo as m61  # noqa: E402
import oracle_lookahead as ol  # noqa: E402
from m58_oracle_relabel import sha256, read_gz, write_gz  # noqa: E402

M76_SHA256 = 'e724bbc421892110dab307fff9be203af830a63548be2f31daf7bba1532514a9'
PREREGISTRATION = 'T-20261128-2xx'          # set at preregistration time
PREREG_MARK = 'M78 preregistration'
TASK_ID, EXPERIMENT = 'M78', 'E40'
PARENTS = [48500, 48600, 48700]
EVIDENCE = HERE / 'evidence'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = EVIDENCE / 'm78_t76_student_20261209'
EASY = 1
TB, HIT_RULE = m76.TB, m76.HIT_RULE
t76_rule, outcome_hit, t76_continuation, FORK_LOG = m76.t76_rule, m76.outcome_hit, m76.t76_continuation, m76.FORK_LOG
UNAMBIGUOUS_REL = Fraction(2, 100)
CHECK_BLOCK = (113000, 113999)               # brief: new check seeds only from lane B 113000-113999
SMOKE_PARENT, SMOKE_STEPS, SMOKE_WARMUP = 48500, 2 * m61.ROLLOUT, 0      # "2-chunk smoke"
# ---- CP1 thresholds (brief verbatim; CONTROL = M72's committed children on 96400-96403)
M72_CONTROL_VAL = {'pickups': 12644, 'lost': 4427, 'clears': 12, 'deaths': 3}
CP1_MIN_PICKUPS, CP1_MAX_LOST, CP1_MIN_CLEARS, CP1_MAX_DEATHS = 13403, 3763, 11, 9
# ---- budgets (brief): M78 <= 10M; CP1 <= 7.5M; CP2 <= 2.0M
TOTAL_BUDGET, CP1_HARD_STOP, CP2_HARD_STOP = 10_000_000, 7_500_000, 2_000_000
PHASE_LOOKAHEAD_CEIL = 1_600_000            # per phase process (fail closed); 25,088 x 60 = 1.5M is the worst case
ARM_DECISIONS = 3 * (m61.phase_total(0) + 5 * m61.PHASE)               # 526,848 training decisions (3 chains)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def m76_file_ok():
    return sha256(HERE / 'm76_safe_pickup_teacher.py') == M76_SHA256


def preregistered():
    if not LEDGER.exists():
        return False
    for line in LEDGER.read_text().splitlines():
        e = json.loads(line)
        if e.get('kind') == 'experiment_plan' and PREREG_MARK in json.dumps(e) and TASK_ID in json.dumps(e):
            return True
    return False


def bind():
    if not m76_file_ok():
        raise SystemExit('m76_safe_pickup_teacher.py differs from the pinned M76 driver (sha256)')
    m76.bind()


def _lib(a):
    return ['--library', a.library, '--resource-path', a.resource_path]


def _env(a, shim):
    import m58_oracle_relabel as m58
    return m58._env(a.nothreads_shim if shim else None)


def _run(cmd, log, env):
    import m58_oracle_relabel as m58
    return m58._run(cmd, str(log), env=env, timeout=4 * 3600)


def _w(path, obj):
    m70._w(path, obj)


def provenance(a):
    p = m76.provenance(a)
    p['m76_sha256'] = M76_SHA256
    p['m78_sha256'] = sha256(HERE / 'm78_t76_student.py')
    return p


ARM_PREFIX = 'm78_t76_of_'
FIDELITY_MIN = 20
FIDELITY_SEED = 7601
T76_TEL = {'decisions': 0, 'forks': 0, 'vetoes': 0, 'lookahead_frames': 0, 'label_differs_v3m3': 0,
           'gate_true': 0}


def arm_name(p):
    return f'{ARM_PREFIX}{p}'


def apply76():
    """Point M74 (and through it M73 / M72 / M70 / M61) at M76's names, ledger mark, budgets and entry point, bind
    T_B, then bind the T76 continuation. Called in every CP2 process (orchestrator and children)."""
    m74.PREREGISTRATION, m74.PREREG_MARK, m74.TASK_ID, m74.EXPERIMENT = (PREREGISTRATION, PREREG_MARK, TASK_ID,
                                                                         EXPERIMENT)
    m74.OUT_DIR = OUT_DIR
    m74.ME = list(ME)
    m74.gate_name = arm_name
    m74.TOTAL_BUDGET = TOTAL_BUDGET
    m74.CP1_HARD_STOP, m74.CP2_HARD_STOP, m74.CP3_HARD_STOP = CP1_HARD_STOP, CP1_HARD_STOP, CP2_HARD_STOP
    m74.write_card = write_card_cp2
    m74.apply(TB)
    m73.poc_teacher_label = t76_teacher_label           # m73.cmd_phase_child installs it as m61.teacher_label
    m61.SMOKE_BLOCK = CHECK_BLOCK                       # smoke game seeds from lane B's check block
    bind()


def t76_teacher_label(env, obs, stage):
    """m61.teacher_label replacement in the CP2 phase processes (stage 1 only): (T76 label, T_B scores, v3-m3 label,
    None, None) -> step-log field v31 = T76 aux label (unmasked a_B / a_3 + masked continuation), m3 = v3-m3 label.
    Also feeds M73's gate telemetry (GATE_TEL) exactly as m73.poc_teacher_label does."""
    if stage != 1:
        raise RuntimeError('M78 trains on Stage 1 only')
    i = T76_TEL['decisions']
    a_t, s_t, a3, s3, g = m73.tpoc_label(env, obs)
    if a_t == a3:
        lab, out = a3, None
    else:
        res, _, _ = ol.fork_lookahead(env, obs, [a_t], 1, HIT_RULE)
        out = res[a_t]
        lab = t76_rule(a_t, a3, outcome_hit(out))
        FORK_LOG.append([int(i), int(a_t), int(a3), int(outcome_hit(out)), out['death_frame'], out['frames'],
                         out['digest_seq_sha256'], out['moves_sha256'], int(g)])
        T76_TEL['forks'] += 1
        T76_TEL['vetoes'] += int(outcome_hit(out))
        T76_TEL['lookahead_frames'] += int(out['frames'])
        if T76_TEL['lookahead_frames'] > PHASE_LOOKAHEAD_CEIL:
            raise RuntimeError(f'phase lookahead ceiling {PHASE_LOOKAHEAD_CEIL} reached (fail closed)')
    T76_TEL['decisions'] += 1
    T76_TEL['gate_true'] += int(g)
    T76_TEL['label_differs_v3m3'] += int(lab != a3)
    m73.GATE_TEL['decisions'] += 1
    m73.GATE_TEL['gate_true'] += int(g)
    m73.GATE_TEL['label_differs'] += int(lab != a3)
    m73.GATE_TEL['label_differs_on_gate'] += int(g and lab != a3)
    m73.GATE_TEL['rows'].append(int(g))
    return lab, s_t, a3, None, None


def cmd_phase_child76(argv):
    """M73's phase child (M72 CONTROL path, beta 0) with m61.teacher_label = t76_teacher_label; single-threaded
    process (shim); an exit hook writes the T76 fork telemetry + fork log."""
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    argv = list(argv)
    cdir = pathlib.Path(argv[argv.index('--cdir') + 1])
    j = int(argv[argv.index('--phase') + 1])

    def hook():
        d = cdir / 't76'
        d.mkdir(parents=True, exist_ok=True)
        write_gz(d / f'phase{j}.forks.jsonl.gz', FORK_LOG)
        m67._write_json(d / f'phase{j}.json', dict(T76_TEL, phase=j, forks_sha256=hashlib.sha256(
            json.dumps(FORK_LOG).encode()).hexdigest(), veto_rate=(T76_TEL['vetoes'] / T76_TEL['forks']
                                                                    if T76_TEL['forks'] else None)))
    m67.EXIT_HOOKS.append(hook)
    if '--smoke-stage' in argv:
        # smoke only: torch_ppo.train accepts a smoke game_seed_base only inside 47000-47999 unless an explicit block is
        # given; M78's smoke uses lane B's check block (same seed sequence game_seed(113000, k), block passed explicitly)
        from native_rl import torch_ppo
        orig = torch_ppo.train

        def train(cfg, **kw):
            if kw.get('game_seed_block') is None and CHECK_BLOCK[0] <= int(kw.get('game_seed_base') or -1) <= CHECK_BLOCK[1]:
                kw = dict(kw, game_seed_block=CHECK_BLOCK)
            return orig(cfg, **kw)
        torch_ppo.train = train
    return m73.cmd_phase_child(argv)


def chain76(a, R, bud, p, t0):
    """M73's chain (phases 0-5 then validation on 96400-96403 with M72's val code) with: phase processes run under
    the shim; each phase is reserved phase_total + the per-phase lookahead ceiling and charged phase_total + its
    lookahead decisions (from the committed telemetry)."""
    import m58_oracle_relabel as m58
    name = arm_name(p)
    cdir, work = pathlib.Path(a.out_dir) / name, pathlib.Path(a.work_dir) / name
    cdir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    for j in range(m73.LAST_PHASE + 1):
        if (work / f'state_phase{j}.json').exists():
            continue
        if time.time() - t0 > a.wall_limit_s:
            bud.note({'job': f'{name}_phase{j}', 'skipped': 'wall_limit'})
            return
        base = m61.phase_total(j)
        key = f'train_{name}_phase{j}'
        if not bud.reserve(key, base + PHASE_LOOKAHEAD_CEIL):
            bud.note({'job': key, 'skipped': 'hard_stop'})
            return
        cmd = m61._phase_cmd(a, p, j, work, cdir) + ['--arm', 'ctrl']
        R.slots.acquire(0)
        try:
            rc, wall = m58._run(cmd, str(work / f'phase{j}.log'), env=_env(a, True), timeout=4 * 3600)
        finally:
            R.slots.release()
        ok = rc == 0 and (work / f'state_phase{j}.json').exists()
        tq = cdir / 't76' / f'phase{j}.json'
        la = json.loads(tq.read_text())['lookahead_frames'] if tq.exists() else PHASE_LOOKAHEAD_CEIL
        bud.settle(key, base + la, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': base, 'lookahead': la})
        print(f'{time.strftime("%H:%M:%S")} {key} rc {rc} wall {wall} lookahead {la} total {bud.total()}', flush=True)
        if not ok:
            return
    model = work / f'model_phase{m73.LAST_PHASE}.pt'
    shutil.copyfile(model, cdir / f'cp2_model_phase{m73.LAST_PHASE}.pt')
    shutil.copyfile(work / f'state_phase{m73.LAST_PHASE}.json', cdir / f'cp2_state_phase{m73.LAST_PHASE}.json')
    sha = sha256(model)
    for s in m73.VAL_SEEDS:
        m70.episode_job(R, bud, 'val', name, model, sha, 1, s, cdir / f'val_phase{m73.LAST_PHASE}', 1)


def cmd_cp2(a):
    if not preregistered():
        sys.exit('CP2 needs the M76 preregistration in the ledger')
    out = pathlib.Path(a.out_dir)
    c1 = json.loads((out / 'cp1' / 'cp1.json').read_text())
    if not c1['cp1'].get('unambiguous_pass'):
        sys.exit('CP1 did not pass unambiguously: no student training in this session (supervisor decides)')
    apply76()
    R = m70.Run(a)
    bud = m67.Budget(out / 'cp2' / 'budget.json', 0, CP2_HARD_STOP)
    m72.Pool(a.nproc).run([lambda p=p, it=it: m70.rebuild_job(R, bud, p, it) for p in PARENTS
                           for it in range(m61.M54_ITERS)])
    for p in PARENTS:
        ok, _ = m61.rebuild_ok(a.work_dir, p)
        if not ok:
            _w(out / 'cp2' / 'rebuild_failed.json', {'parent': p})
            sys.exit(f'aux-buffer rebuild of {p} failed')
    t0 = time.time()
    mp = out / 'cp2' / 'run_meta.json'
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    meta.setdefault('starts_utc', []).append(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    meta['provenance'] = provenance(a)
    _w(mp, meta)
    ths = [threading.Thread(target=chain76, args=(a, R, bud, p, t0)) for p in PARENTS]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta.setdefault('wall_s', []).append(round(time.time() - t0, 1))
    _w(mp, meta)
    cp2_fidelity(a, out, bud)
    return cp2_finalize(out)


def t76_training_summary(cdir):
    per = []
    for j in range(m73.LAST_PHASE + 1):
        q = pathlib.Path(cdir) / 't76' / f'phase{j}.json'
        if q.exists():
            per.append(json.loads(q.read_text()))
    tot = {k: sum(x[k] for x in per) for k in ('decisions', 'forks', 'vetoes', 'lookahead_frames',
                                                'label_differs_v3m3', 'gate_true')}
    tot['phases'] = [x['phase'] for x in per]
    tot['veto_rate'] = tot['vetoes'] / tot['forks'] if tot['forks'] else None
    return {'per_phase': per, 'total': tot}


def select_cp2_fidelity(out, n=FIDELITY_MIN, seed=FIDELITY_SEED):
    """>= n forked states from the committed CP2 fork logs: first one vetoed + one non-vetoed per lineage (lowest
    phase, earliest), then uniform over all remaining forks (random.Random(seed)); -> [(parent, phase, i)]."""
    rows = []
    for p in PARENTS:
        for j in range(m73.LAST_PHASE + 1):
            q = pathlib.Path(out) / arm_name(p) / 't76' / f'phase{j}.forks.jsonl.gz'
            if q.exists():
                rows += [(p, j, r[0], r[3]) for r in read_gz(q)]
    take = []
    for p in PARENTS:
        for h in (1, 0):
            c = [r for r in rows if r[0] == p and r[3] == h]
            if c:
                take.append(c[0])
    rest = [r for r in rows if r not in take]
    rng = random.Random(seed)
    take += rng.sample(rest, max(0, min(len(rest), n - len(take))))
    return sorted((r[0], r[1], r[2]) for r in take)


def cmd_cp2_fresh(a):
    """Fresh plain process (no shim, no fork): for each (parent, phase, i) re-simulate the episode of step-log row i
    from its reset with oracle_lookahead.replay_to (digest_after checked on every step), recompute the unmasked a_B /
    a_3 and run t76_continuation in-process; the T76 label and the fork outcome must equal the committed ones."""
    from native_rl.env import TaiseiEnv
    bind()
    states = json.loads(a.states)
    cfg = m61._cfg(a, 1, m61.TRAIN_CAP[1])              # the training env's configuration (reward preset v2.1)
    res, frames = [], 0
    with TaiseiEnv(cfg) as env:
        for p, j, i in states:
            cdir = pathlib.Path(a.out_dir) / arm_name(p)
            log = read_gz(cdir / 'steps' / f'phase{j}.steps.jsonl.gz')
            fk = {r[0]: r for r in read_gz(cdir / 't76' / f'phase{j}.forks.jsonl.gz')}[i]
            row = log[i]
            ep = [dict(r, i=n) for n, r in enumerate(log) if r['ep'] == row['ep']]
            k = row['k']
            if [r['k'] for r in ep[:k + 1]] != list(range(k + 1)):
                raise RuntimeError('episode rows not contiguous from k = 0')
            env.cfg.max_frames = m61.TRAIN_CAP[1]
            obs = ol.replay_to(env, row['ep'], ep, k, check=True)
            a_t, s_t, a3, s3, g = m73.tpoc_label(env, obs)
            out = t76_continuation(env, obs, a_t, int(obs['deaths']))
            lab = t76_rule(a_t, a3, outcome_hit(out)) if a_t != a3 else a3
            frames += k + out['frames']
            match = (a_t == fk[1] and a3 == fk[2] and lab == row['v31'] and a3 == row['m3']
                     and int(outcome_hit(out)) == fk[3] and out['death_frame'] == fk[4] and out['frames'] == fk[5]
                     and out['digest_seq_sha256'] == fk[6] and out['moves_sha256'] == fk[7])
            res.append({'parent': p, 'phase': j, 'i': i, 'ep': row['ep'], 'k': k, 'label': lab, 'logged': row['v31'],
                        'hit': int(outcome_hit(out)), 'match': bool(match)})
    pathlib.Path(a.out).write_text(json.dumps({'rows': res, 'frames': frames}, sort_keys=True) + '\n')
    print(json.dumps({'n': len(res), 'matches': sum(r['match'] for r in res), 'frames': frames}))
    sys.stdout.flush()
    os._exit(0)


def cp2_fidelity(a, out, bud):
    fo = pathlib.Path(out) / 'cp2' / 'fidelity.json'
    if fo.exists():
        return
    st = select_cp2_fidelity(out)
    if len(st) < FIDELITY_MIN:
        _w(fo, {'rows': [], 'error': f'only {len(st)} forked states'})
        return
    rc, wall = _run(ME + ['cp2-fresh', *_lib(a), '--out-dir', str(out), '--states', json.dumps(st), '--out', str(fo)],
                    pathlib.Path(out) / 'cp2' / 'fidelity.log', _env(a, False))
    fr = json.loads(fo.read_text())['frames'] if fo.exists() else 0
    bud.settle('fidelity_cp2', fr, {'job': 'fidelity_cp2', 'rc': rc, 'wall_s': wall})


def cp2_compute(out):
    vals, g = m73.cp2_compute(out)
    fo = pathlib.Path(out) / 'cp2' / 'fidelity.json'
    rows = json.loads(fo.read_text()).get('rows', []) if fo.exists() else []
    fid = {'n': len(rows), 'matches': sum(r['match'] for r in rows),
           'pass': bool(len(rows) >= FIDELITY_MIN and all(r['match'] for r in rows))}
    g['label_fidelity'] = fid
    if g.get('pass') and not fid['pass']:
        g['pass'], g['reason'] = False, 'label fidelity check failed (infrastructure; CP2 INDETERMINATE)'
    if 'arm_pickups' in g:
        un = {'pickups': bool(g['arm_pickups'] > Fraction(CP2_MIN_PICKUPS) * (1 + UNAMBIGUOUS_REL)),
              'clears': bool(g['arm_clears'] >= CP2_MIN_CLEARS + 1),
              'deaths': bool(g['arm_deaths'] <= CP2_MAX_DEATHS - 1)}
        g['unambiguous_by_condition'] = un
        g['unambiguous_pass'] = bool(g['pass'] and all(un.values()))
    return vals, g


def write_card_cp2(cdir, p, ph):
    if not ph:
        return
    pk = [json.loads((pathlib.Path(cdir) / 'pickups' / f'phase{x["phase"]}.json').read_text()) for x in ph]
    tt = t76_training_summary(cdir)['total']
    _w(pathlib.Path(cdir) / 'DATASET_CARD.json', {
        'name': f'{arm_name(p)}_rollout_aux_labels', 'task': TASK_ID, 'preregistration': PREREGISTRATION,
        'content': 'on-policy Stage 1 Easy rollout states of phase indices 0-5 (incl. the phase-0 critic warm-up; '
                   'TSKILL3 v1 features in the work dir; step logs + label files + fork logs committed) labelled online '
                   'by T76 (m76.t76_teacher_label: unmasked a_B = T_B (M74 tb, w .048) and a_3 = v3-m3; a_B == a_3 -> '
                   'a_3; else one fork (oracle_lookahead.fork_lookahead, alive_drop) plays a_B then T_B (masked) for 60 '
                   'decisions: no hit -> a_B, hit -> a_3); step-log field v31 = T76 label, m3 = v3-m3 label. Used as '
                   'aux-CE targets in the M63 recipe FIFO 200k buffer that starts from the lineage M54 aggregate '
                   '(rebuilt by replay; v3.1 / v3-m3 labels, 150,000 states)',
        'states': sum(x['decisions'] for x in ph), 'phases': [x['phase'] for x in ph],
        'stages': [x['stage'] for x in ph], 'difficulty': 'Easy (1)',
        'game_seed_block': [m74.ROLLOUT_BLOCK[p], m74.ROLLOUT_BLOCK[p] + 999],
        'game_seeds_used': sorted({s for x in ph for s in x['game_seeds']}),
        'torch_seeds': [m70.actual_torch_seed(p, x['phase']) for x in ph],
        'labels_mask_invalid': sum(x['labels_mask_invalid'] for x in ph),
        't76_forks': tt['forks'], 't76_vetoes': tt['vetoes'], 'lookahead_decisions': tt['lookahead_frames'],
        'labels_differing_from_v3m3': tt['label_differs_v3m3'], 'gate_true_states': tt['gate_true'],
        'item_pickups_in_rollouts': sum(x['confirmed_item_pickups'] for x in pk),
        'reward': 'v2.1 (beta 0, M72 CONTROL)',
        'label_fidelity': 'cp2/fidelity.json (fresh-process replay of >= 20 forked states)',
        'oracle_fatal_sample': 'not drawn separately (T76 labels are oracle-checked for a_B by construction; CP1 '
                               'measured T76 as a policy on 12 training seeds)',
        'known_limits': ['the veto sees one 60-decision T_B continuation; later hits and v3-m3 fallbacks are not '
                         'oracle-checked', 'T_B parameters fixed by the brief (not tuned)',
                         'pickup meter counts disappear-while-attracted / within grab radius (pickup_meter.py)']})


def cp2_finalize(out):
    out = pathlib.Path(out)
    m73.cp2_compute = cp2_compute
    rc = m73.cp2_finalize(out)
    res = json.loads((out / 'cp2' / 'cp2.json').read_text())
    res['t76_training'] = {arm_name(p): t76_training_summary(out / arm_name(p)) for p in PARENTS}
    res['hard_stop'] = CP2_HARD_STOP
    _w(out / 'cp2' / 'cp2.json', res)
    return rc


# ------------------------------------------------------------------ CP0: 2-chunk smoke twice + cost projection
def cmd_smoke(a):
    """CP0 (pre-prereg): rebuild SMOKE_PARENT's M54 aux aggregate (needed by CP1 too), then one Stage 1 smoke phase
    of 2 rollout chunks (2 x 512 decisions, no warm-up) with T76 aux labels, twice in separate work dirs (game seeds
    from lane B's check block 113000+); step logs (incl. labels), fork logs, train logs and the final model must be
    identical. The measured fork share and lookahead per fork give the CP1 cost projection."""
    apply76()
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    R = m70.Run(a)
    bud = m67.Budget(out / 'budget.json', 0, 1_000_000)
    m72.Pool(a.nproc).run([lambda it=it: m70.rebuild_job(R, bud, SMOKE_PARENT, it) for it in range(m61.M54_ITERS)])
    ok, _ = m61.rebuild_ok(a.work_dir, SMOKE_PARENT)
    res = {'rebuild_ok': bool(ok), 'smoke_block': list(CHECK_BLOCK), 'smoke_steps': SMOKE_STEPS,
           'provenance': provenance(a)}
    if not ok:
        _w(out / 'smoke.json', res)
        sys.exit('rebuild failed')
    runs = {}
    for tag in ('A', 'B'):
        work = pathlib.Path(a.work_dir) / f'smoke_{tag}'
        cdir = out / f'smoke_{tag}'
        for d in (work, cdir):
            if d.exists():
                shutil.rmtree(d)
        work.mkdir(parents=True)
        cmd = m61._phase_cmd(a, SMOKE_PARENT, 0, work, cdir, smoke=(1, SMOKE_STEPS, SMOKE_WARMUP)) + ['--arm', 'ctrl']
        key = f'smoke_{tag}'
        bud.reserve(key, SMOKE_STEPS + PHASE_LOOKAHEAD_CEIL // 20)
        rc, wall = _run(cmd, work / 'phase0.log', _env(a, True))
        tel = json.loads((cdir / 't76' / 'phase0.json').read_text()) if (cdir / 't76' / 'phase0.json').exists() else {}
        bud.settle(key, SMOKE_STEPS + tel.get('lookahead_frames', 0), {'job': key, 'rc': rc, 'wall_s': wall})
        runs[tag] = {'rc': rc, 'wall_s': wall, 't76': tel,
                     'model_sha256': sha256(work / 'model_phase0.pt') if (work / 'model_phase0.pt').exists() else None}
    res['runs'] = runs
    try:
        A, B = out / 'smoke_A', out / 'smoke_B'
        res['identical'] = {
            'step_logs': read_gz(A / 'steps' / 'phase0.steps.jsonl.gz') == read_gz(B / 'steps' / 'phase0.steps.jsonl.gz'),
            'fork_logs': read_gz(A / 't76' / 'phase0.forks.jsonl.gz') == read_gz(B / 't76' / 'phase0.forks.jsonl.gz'),
            'train_logs': (pathlib.Path(a.work_dir) / 'smoke_A' / 'train_phase0.jsonl').read_text()
            == (pathlib.Path(a.work_dir) / 'smoke_B' / 'train_phase0.jsonl').read_text(),
            'final_model': runs['A']['model_sha256'] == runs['B']['model_sha256'] is not None}
        steps = read_gz(A / 'steps' / 'phase0.steps.jsonl.gz')
        forks = read_gz(A / 't76' / 'phase0.forks.jsonl.gz')
        fk = {r[0] for r in forks}
        res['label_rule'] = {'decisions': len(steps), 'forks': len(forks),
                             'label_equals_m3_without_fork': all(r['v31'] == r['m3'] for i, r in enumerate(steps) if i not in fk),
                             'difficulty': sorted({r['stage'] for r in steps})}
        t = runs['A']['t76']
        share = t['forks'] / t['decisions']
        per_fork = t['lookahead_frames'] / t['forks'] if t['forks'] else 0.0
        proj_train = ARM_DECISIONS * (1 + share * per_fork)
        res['projection'] = {'fork_share': share, 'lookahead_per_fork': per_fork, 'veto_rate': t.get('veto_rate'),
                             'arm_training_decisions': ARM_DECISIONS,
                             'cp1_training_incl_lookahead': round(proj_train),
                             'cp1_total_incl_rebuild_450k_val_240k': round(proj_train + 450_000 + 12 * 20_015),
                             'cp1_hard_stop': CP1_HARD_STOP}
    except Exception as e:  # noqa: BLE001 -- recorded; smoke fails closed
        res['error'] = repr(e)
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    res['pass'] = bool(res.get('identical') and all(res['identical'].values()) and res.get('label_rule', {}).get(
        'label_equals_m3_without_fork'))
    _w(out / 'smoke.json', res)
    print(json.dumps({k: v for k, v in res.items() if k != 'provenance'}, indent=1, default=float))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        sys.exit(__doc__)
    mode = argv[0]
    if mode == 'phase':
        apply76()
        return cmd_phase_child76(argv)
    if mode == 'rebuild':
        apply76()
        return m61.main(argv)
    if mode == 'val-episode':
        apply76()
        return m73.cmd_val_episode_child(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('smoke', 'cp2'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--nothreads-shim', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--work-dir', required=True)
        s.add_argument('--nproc', type=int, default=2)
        s.add_argument('--wall-limit-s', type=int, default=6 * 3600)
    s = sub.add_parser('cp2-fresh')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--out-dir', required=True)
    s.add_argument('--states', required=True)
    s.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    return {'smoke': cmd_smoke, 'cp2': cmd_cp2, 'cp2-fresh': cmd_cp2_fresh}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
