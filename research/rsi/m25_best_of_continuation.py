#!/usr/bin/env python3
"""M25 (brief 2026-11-29-i): best-of-continuation oracle (teacher v3 step 1) on M19's 200 audit states.

Opt-in tooling only: oracle_lookahead.py (M16 defaults, used by M17/M23) and m19_oracle_horizon.py are
not changed. A (state, action) outcome is *witnessed safe* if any continuation policy survives H frames
after the K-frame hold: the simulator is deterministic, so a surviving fork is a proof, and taking the
best of several continuations can only add safe actions (never a false "safe").

Design (fixed in the preregistration):
  states        M16's 200 audit states (training seeds 47000-47003; M16 pass-1 rollouts replayed in a
                single-threaded process, every per-step gameplay digest must equal M16 pass 1, teacher
                scores must equal M16's), exactly the states M19 labelled.
  continuations hold the action for K_HOLD = 8 frames, then
                  teacher = the E2 risk teacher: M19's committed H = 120 outcomes are reused; on a
                            preregistered 12-state sample the teacher continuation is recomputed here
                            with this module's generic continuation and must equal M19 on all 19
                            outcomes x all fields (incl. the 60-frame prefix);
                  student = the E13 ORACLE-48500 DAgger student (model.pt sha256 fixed below),
                            deterministic argmax over movement logits with the wall mask on
                            (ppo_v2.movement_action_mask, margin 12), skill NONE, 1 torch thread;
                up to H = 120 frames; hit = alive-flag drop / deaths counter / LOST (M16 'alive_drop').
  best-of       safe iff the teacher OR the student continuation survives (alive at H, no hit).
  K = 0 student reference: the student acting from t = 1 (its 60-frame prefix gives H = 60).
  fidelity      12 fresh-process (normal multi-threaded Taisei) pairs: 10 student-hold + 2 K = 0
                student; the fork child and the fresh process must agree on digests/alive/death/frames
                and the 60-frame prefix.

Decision rule (H25, preregistered): flip share = among danger states (teacher max score < -1), the
(state, action) outcomes that are fatal under the teacher continuation at H = 120, the share whose
student continuation survives. >= 10% -> SUPPORTED (future oracle labelling uses best-of-{teacher,
best student} at H = 120, opt-in config 'M25_BESTOF_H120'); < 10% -> FALSIFIED (the teacher
continuation stays; "continuation is not the bottleneck"). Any fidelity / identity / replay mismatch
or missing output -> INDETERMINATE.

Modes: run (orchestration) / label / fidelity (child processes) / finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import random
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
import oracle_lookahead as ol  # noqa: E402
import m19_oracle_horizon as m19  # noqa: E402

TASK_ID = 'M25'
PREREGISTRATION = 'T-20261128-110'
REF16 = m19.REF                                         # M16 rollouts + audit states
REF19 = 'research/rsi/evidence/m19_oracle_horizon_20261129'  # M19 committed H = 120 teacher outcomes
STUDENT_CKPT = 'research/rsi/evidence/e13_oracle_relabel_20261129/e13_oracle_of_48500/model.pt'
STUDENT_SHA256 = 'cec33e9371c24ba301898c7c2157e6e74a727acc5f3010239a4a4eac9c9674cd'
H, H_PREFIX, K_HOLD = m19.H_LONG, m19.H_SHORT, ol.K_HOLD   # 120, 60, 8
HIT_RULE = 'alive_drop'
K0 = m19.K0
N_IDENTITY, IDENTITY_SEED = 12, 2525
N_FIDELITY, N_FIDELITY_K0, FIDELITY_SEED = 12, 2, 2526
FLIP_THRESHOLD = 0.10
BUDGET_DECISIONS = 1_000_000    # preregistered hard stop (brief: ~0.5M estimate, hard stop 1M)
OUTCOME_KEYS = m19.OUTCOME_KEYS
FIDELITY_KEYS = ('digest_end', 'digest_seq_sha256', 'alive', 'death_frame', 'frames')
FUTURE_CONFIG = 'M25_BESTOF_H120'


# ------------------------------------------------------------------ pure helpers (tested)
def continuation_policy(env, obs, action, deaths0, policy, horizon=H, k_hold=K_HOLD, prefix=H_PREFIX,
                        hit_rule=HIT_RULE):
    """m19.continuation_ext with the post-hold policy as a parameter (policy(obs) -> move 0..17).
    With policy = risk_aware_action this is the same computation as m19.continuation_ext."""
    from native_rl.taisei_ffi import STATUS_RUNNING, STATUS_LOST
    env.cfg.max_frames = env.elapsed + horizon + 1  # this copy only: do not stop at the time limit
    digests, death_frame, mind, frames = [], None, ol.min_bullet_distance(obs), 0
    pre = None
    for t in range(1, horizon + 1):
        move = action if t <= k_hold else policy(obs)
        obs, _, term, trunc, info = env.step((int(move), 0))
        frames += 1
        digests.append(int(obs['gameplay_digest']))
        d = ol.min_bullet_distance(obs)
        if d is not None and (mind is None or d < mind):
            mind = d
        if death_frame is None and ol.is_hit(obs, info, deaths0, hit_rule, STATUS_LOST):
            death_frame = t
        stop = term or info['status'] != STATUS_RUNNING
        if pre is None and (t == prefix or stop):
            pre = m19.summarize(list(digests), death_frame, frames, mind, prefix)
        if stop:
            break
    if pre is None:
        pre = m19.summarize(list(digests), death_frame, frames, mind, prefix)
    out = m19.summarize(digests, death_frame, frames, mind, horizon)
    out['ended_before_horizon_without_hit'] = death_frame is None and frames < horizon
    out['prefix'] = pre
    return out


def best_of(o_teacher, o_student):
    """Best-of outcome for one (state, action): alive if either continuation survives; the death
    frame (for the empty-safe-set fallback of oracle_label) is the later of the two."""
    alive = bool(o_teacher['alive'] or o_student['alive'])
    if alive:
        df = None
    else:
        df = max(o_teacher['death_frame'] or 0, o_student['death_frame'] or 0) or None
    return {'alive': alive, 'death_frame': df,
            'witness': 'teacher' if o_teacher['alive'] else ('student' if o_student['alive'] else None)}


def flip_stats(sel):
    """H25: among teacher-continuation-fatal outcomes of states `sel`, how many the student continuation
    survives (witnessed safe). Deaths inside the hold are identical under both continuations."""
    fatal = flips = in_hold = in_hold_flips = 0
    for s in sel:
        for a in range(18):
            if not s['teacher_alive'][a]:
                fatal += 1
                df = s['teacher_death_frame'][a]
                inh = df is not None and df <= K_HOLD
                in_hold += inh
                if s['student_alive'][a]:
                    flips += 1
                    in_hold_flips += inh
    return {'states': len(sel), 'teacher_fatal_outcomes': fatal, 'witnessed_safe_by_student': flips,
            'flip_share': ol.rate(flips, fatal),
            'teacher_fatal_death_within_hold': in_hold, 'within_hold_flips': in_hold_flips,
            'teacher_fatal_after_hold': fatal - in_hold, 'after_hold_flips': flips - in_hold_flips,
            'flip_share_after_hold': ol.rate(flips - in_hold_flips, fatal - in_hold)}


def h25_verdict(flip_share, valid):
    if not valid or flip_share is None:
        return 'INDETERMINATE'
    return 'SUPPORTED' if flip_share >= FLIP_THRESHOLD else 'FALSIFIED'


def _sample(audit_keys, n, rng):
    return sorted(rng.sample(sorted(audit_keys), n))


def select_identity(audit, rng_seed=IDENTITY_SEED):
    """12 audit states (seed, i) at which the teacher continuation is recomputed (all 18 + K0)."""
    return [list(k) for k in _sample({(d['seed'], d['i']) for d in audit}, N_IDENTITY, random.Random(rng_seed))]


def select_fidelity(audit, rng_seed=FIDELITY_SEED):
    """12 (state, action) student-continuation pairs; the last N_FIDELITY_K0 are K = 0 references."""
    rng = random.Random(rng_seed)
    keys = sorted((d['seed'], d['i']) for d in audit)
    pick = rng.sample(keys, N_FIDELITY)
    out = []
    for n, (s, i) in enumerate(pick):
        a = K0 if n >= N_FIDELITY - N_FIDELITY_K0 else rng.randrange(18)
        out.append({'seed': s, 'i': i, 'action': a})
    return out


def fid_name(f):
    return f'{f["seed"]}_{f["i"]}_{f["action"]}'


# ------------------------------------------------------------------ student policy
class StudentPolicy:
    """Deterministic masked argmax of the E13 ORACLE-48500 student (skill NONE)."""

    def __init__(self, path=None):
        import torch
        from native_rl import torch_ppo
        torch.set_num_threads(1)
        path = str(ROOT / STUDENT_CKPT) if path is None else str(path)
        if ol.sha256(path) != STUDENT_SHA256:
            raise RuntimeError('student checkpoint sha256 mismatch')
        self.torch, self.tp = torch, torch_ppo
        self.model, self.meta = torch_ppo.load_policy(path, 'cpu')
        self.model.eval()

    def __call__(self, obs):
        from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
        torch = self.torch
        with torch.no_grad():
            x = torch.as_tensor(self.tp.skill_features(obs), dtype=torch.float32).unsqueeze(0)
            logits = self.model(x)[0]
            logits = apply_movement_mask(logits, [movement_action_mask(obs)])
            return int(logits.argmax(dim=1).item())


# ------------------------------------------------------------------ native modes
def fork_jobs(env, obs, jobs, max_conc, policies):
    """jobs: list of (name, policy_key, action|K0). Returns ({name: outcome}, cpu_s, wall_s)."""
    deaths0 = int(obs['deaths'])
    results, running, cpu, t0 = {}, {}, 0.0, time.time()
    pending = list(jobs)

    def reap():
        nonlocal cpu
        pid, status, ru = os.wait4(-1, 0)
        k, fd = running.pop(pid)
        with os.fdopen(fd, 'rb') as f:
            data = f.read()
        cpu += ru.ru_utime + ru.ru_stime
        if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0 or not data:
            raise RuntimeError(f'lookahead child {k} failed (status {status})')
        results[k] = json.loads(data)

    while pending or running:
        while pending and len(running) < max_conc:
            name, pk, act = pending.pop(0)
            ol.assert_single_thread()
            r, w = os.pipe()
            pid = os.fork()
            if pid == 0:  # child
                code = 0
                try:
                    os.close(r)
                    pol = policies[pk]
                    out = (continuation_policy(env, obs, 0, deaths0, pol, k_hold=0) if act == K0
                           else continuation_policy(env, obs, int(act), deaths0, pol))
                    os.write(w, json.dumps(out).encode())
                except BaseException as exc:  # noqa: BLE001
                    try:
                        sys.stderr.write(f'child error: {exc!r}\n')
                    finally:
                        code = 3
                finally:
                    os._exit(code)
            os.close(w)
            running[pid] = (name, r)
        reap()
    return results, cpu, time.time() - t0


def _keys():
    return list(range(18)) + [K0]


def cmd_label(a):
    from risk_aware_teacher import risk_aware_scores, risk_aware_action
    ref = ROOT / REF16
    steps = ol.read_gz(ref / f'rollouts/{a.seed}.steps.jsonl.gz')
    audit = {r['i']: r for r in ol.read_gz(ref / f'labels/{a.seed}.audit.jsonl.gz')}
    ident = {tuple(k) for k in json.loads(pathlib.Path(a.identity).read_text())}
    student = StudentPolicy()
    policies = {'student': student, 'teacher': risk_aware_action}
    conc = max(1, a.max_conc)
    rows, frames = [], 0
    env = ol.make_env(a)
    obs, _ = env.reset(seed=a.seed)
    threads_seen = ol.thread_count()
    for r in steps:
        i = r['i']
        if i in audit:
            sc = risk_aware_scores(obs)
            if [round(float(v), 4) for v in sc] != r['scores'] or audit[i]['scores'] != r['scores']:
                raise RuntimeError(f'teacher scores differ from M16 pass 1 at {i}')
            jobs = [(f's{k}', 'student', k) for k in _keys()]
            if (a.seed, i) in ident:
                jobs += [(f't{k}', 'teacher', k) for k in _keys()]
            res, cpu, wall = fork_jobs(env, obs, jobs, conc, policies)
            frames += sum(v['frames'] for v in res.values())
            row = {'seed': a.seed, 'i': i,
                   'student_h120': {str(k): res[f's{k}'] for k in _keys()},
                   'child_cpu_s': round(cpu, 4), 'wall_s': round(wall, 4)}
            if (a.seed, i) in ident:
                row['teacher_recomputed_h120'] = {str(k): res[f't{k}'] for k in _keys()}
            rows.append(row)
        obs, _, _, _, info = env.step((r['move'], r['skill']))
        if int(info['digest']) != r['digest_after']:
            raise RuntimeError(f'parent disturbed / replay mismatch: digest after decision {i}')
    ol.write_gz(a.out, rows)
    pathlib.Path(a.meta_out).write_text(json.dumps({
        'seed': a.seed, 'replayed_decisions': len(steps), 'lookahead_frames': frames,
        'parent_digests_match_m16_pass1': True, 'threads_at_start': threads_seen,
        'threads_after_student_load': ol.thread_count(), 'max_concurrent_children': conc}))
    print(json.dumps({'seed': a.seed, 'audit': len(rows), 'lookahead_frames': frames}))


def cmd_fidelity(a):
    steps = ol.read_gz(ROOT / REF16 / f'rollouts/{a.seed}.steps.jsonl.gz')
    student = StudentPolicy()
    env = ol.make_env(a)
    obs = ol.replay_to(env, a.seed, steps, a.index)
    act = K0 if a.action == K0 else int(a.action)
    out = (continuation_policy(env, obs, 0, int(obs['deaths']), student, k_hold=0) if act == K0
           else continuation_policy(env, obs, act, int(obs['deaths']), student))
    out.update({'seed': a.seed, 'i': a.index, 'action': act, 'prefix_decisions': a.index})
    with open(a.out, 'x', encoding='utf-8') as f:
        f.write(json.dumps(out))
        f.flush()
        os.fsync(f.fileno())
    print(json.dumps({k: out[k] for k in ('seed', 'i', 'action', 'alive', 'death_frame', 'frames')}), flush=True)
    sys.stderr.flush()
    os._exit(0)  # as oracle_lookahead.cmd_fidelity: skip the racy multi-threaded native teardown


# ------------------------------------------------------------------ orchestration
def provenance(a):
    p = m19.provenance(a)
    import torch
    p.update({'torch': torch.__version__, 'student_checkpoint': STUDENT_CKPT, 'student_sha256': ol.sha256(ROOT / STUDENT_CKPT)})
    return p


def audit_rows():
    return [r for s in ol.TRAIN_SEEDS for r in ol.read_gz(ROOT / REF16 / f'labels/{s}.audit.jsonl.gz')]


def worst_case(audit, identity, fidelity, replay):
    return replay + len(audit) * 19 * H + len(identity) * 19 * H + sum(f['i'] + H for f in fidelity)


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'labels').mkdir()
    (out / 'fidelity').mkdir()
    audit = audit_rows()
    replay = sum(len(ol.read_gz(ROOT / REF16 / f'rollouts/{s}.steps.jsonl.gz')) for s in ol.TRAIN_SEEDS)
    ident, fid = select_identity(audit), select_fidelity(audit)
    (out / 'identity_selection.json').write_text(json.dumps(ident))
    (out / 'fidelity_selection.json').write_text(json.dumps(fid, indent=1, sort_keys=True))
    nproc = os.cpu_count() or 1
    base = [sys.executable, __file__]
    lib = ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])
    meta = {'provenance': provenance(a), 'jobs': [], 'nproc': nproc,
            'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'budget_check': {'worst_case_total': worst_case(audit, ident, fid, replay), 'budget': BUDGET_DECISIONS}}
    try:
        if meta['budget_check']['worst_case_total'] > BUDGET_DECISIONS:
            raise RuntimeError('worst-case decisions exceed the preregistered hard stop')
        ol.run_jobs([(f'label_{s}', base + ['label', '--seed', str(s), '--max-conc', str(nproc),
                                           '--identity', str(out / 'identity_selection.json'),
                                           '--out', str(out / f'labels/{s}.student_h120.jsonl.gz'),
                                           '--meta-out', str(out / f'labels/{s}.meta.json')] + lib)
                     for s in ol.TRAIN_SEEDS], 1, meta, extra_env=ol.label_env(a))
        ol.run_jobs([(f'fidelity_{fid_name(f)}',
                      base + ['fidelity', '--seed', str(f['seed']), '--index', str(f['i']), '--action', str(f['action']),
                              '--out', str(out / f'fidelity/{fid_name(f)}.json')] + lib) for f in fid], nproc, meta)
        meta['status'] = 'completed'
    except Exception as exc:  # noqa: BLE001
        meta['status'] = 'failed'
        meta['error'] = repr(exc)
        raise
    finally:
        meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        (out / 'jobs.json').write_text(json.dumps(meta, indent=1, sort_keys=True))
    finalize(out)


def build_states(out):
    m16 = {(r['seed'], r['i']): r for r in audit_rows()}
    t19 = {(r['seed'], r['i']): r for s in ol.TRAIN_SEEDS for r in ol.read_gz(ROOT / REF19 / f'labels/{s}.h120.jsonl.gz')}
    new = {(r['seed'], r['i']): r for s in ol.TRAIN_SEEDS
           for r in ol.read_gz(out / f'labels/{s}.student_h120.jsonl.gz')}
    if not (set(m16) == set(new) == set(t19)):
        raise RuntimeError('student labels do not cover exactly the M16/M19 audit states')
    states, identity_rows = [], []
    for key in sorted(m16):
        r, t, n = m16[key], t19[key]['outcomes_h120'], new[key]
        st = n['student_h120']
        if 'teacher_recomputed_h120' in n:
            rc = n['teacher_recomputed_h120']
            bad = [k for k in t if any(rc[k][f] != t[k][f] for f in OUTCOME_KEYS) or rc[k]['prefix'] != t[k]['prefix']
                   or rc[k]['ended_before_horizon_without_hit'] != t[k]['ended_before_horizon_without_hit']]
            identity_rows.append({'seed': key[0], 'i': key[1], 'outcomes_checked': len(t), 'mismatched_keys': bad})
        ot = {a: t[str(a)] for a in range(18)}
        os_ = {a: st[str(a)] for a in range(18)}
        ob = {a: best_of(ot[a], os_[a]) for a in range(18)}
        lab_t, safe_t = ol.oracle_label(r['scores'], ot)
        lab_s, safe_s = ol.oracle_label(r['scores'], os_)
        lab_b, safe_b = ol.oracle_label(r['scores'], ob)
        states.append({
            'seed': key[0], 'i': key[1], 'stratum': r['stratum'], 'pre_hit': r['in_pre_hit_window'],
            'danger': ol.is_danger(r['scores']), 'teacher': r['teacher'], 'student': r['student'],
            'teacher_alive': [bool(ot[a]['alive']) for a in range(18)],
            'teacher_death_frame': [ot[a]['death_frame'] for a in range(18)],
            'student_alive': [bool(os_[a]['alive']) for a in range(18)],
            'student_death_frame': [os_[a]['death_frame'] for a in range(18)],
            'student_ended_without_hit': [bool(os_[a]['ended_before_horizon_without_hit']) for a in range(18)],
            'safe_teacher': safe_t, 'safe_student': safe_s, 'safe_bestof': safe_b,
            'oracle_teacher': lab_t, 'oracle_student': lab_s, 'oracle_bestof': lab_b,
            'pruned_teacher': ol.pruned_label(r['scores'], ot)[0], 'pruned_bestof': ol.pruned_label(r['scores'], ob)[0],
            'bestof_death_frame': [ob[a]['death_frame'] for a in range(18)],
            'k0_teacher_alive_h120': bool(t[K0]['alive']), 'k0_teacher_alive_h60': bool(t[K0]['prefix']['alive']),
            'k0_student_alive_h120': bool(st[K0]['alive']), 'k0_student_alive_h60': bool(st[K0]['prefix']['alive']),
            'k0_student_death_frame': st[K0]['death_frame']})
    return states, identity_rows, new


def stratify(states):
    return {'all': states, 'pre_hit_stratum': [s for s in states if s['stratum'] == 'pre_hit'],
            'uniform_stratum': [s for s in states if s['stratum'] == 'uniform'],
            'danger_states': [s for s in states if s['danger']]}


def quality_at(states, who, sk):
    return ol.quality([{**s, 'safe': s[f'safe_{sk}']} for s in states], who)


def hold_split_bestof(states, who):
    den = [s for s in states if s['safe_bestof']]
    fatal = [s for s in den if s[who] not in s['safe_bestof']]
    df = [s['bestof_death_frame'][s[who]] for s in fatal]
    within = sum(1 for d in df if d is not None and d <= K_HOLD)
    return {'nonempty_safe_set': len(den), 'oracle_fatal': len(fatal), 'oracle_fatal_rate': ol.rate(len(fatal), len(den)),
            'death_within_hold': within, 'death_after_hold': len(fatal) - within,
            'within_hold_rate': ol.rate(within, len(den)), 'after_hold_rate': ol.rate(len(fatal) - within, len(den))}


def finalize(out, write=True):
    out = pathlib.Path(out)
    states, identity_rows, new = build_states(out)
    lmeta = {s: json.loads((out / f'labels/{s}.meta.json').read_text()) for s in ol.TRAIN_SEEDS}
    audit = audit_rows()
    ident_sel = json.loads((out / 'identity_selection.json').read_text())
    fsel = json.loads((out / 'fidelity_selection.json').read_text())
    if select_identity(audit) != ident_sel or select_fidelity(audit) != fsel:
        raise RuntimeError('identity/fidelity selection does not reproduce')
    identity_pass = (len(identity_rows) == N_IDENTITY and sorted([r['seed'], r['i']] for r in identity_rows) == ident_sel
                     and all(not r['mismatched_keys'] and r['outcomes_checked'] == 19 for r in identity_rows))
    fid_rows, mism = [], 0
    for f in fsel:
        fr = json.loads((out / f'fidelity/{fid_name(f)}.json').read_text())
        child = new[(f['seed'], f['i'])]['student_h120'][str(f['action'])]
        ok = all(fr[k] == child[k] for k in FIDELITY_KEYS) and fr['prefix'] == child['prefix']
        mism += not ok
        fid_rows.append({'seed': f['seed'], 'i': f['i'], 'action': f['action'], 'match': ok,
                         'fork': {k: child[k] for k in FIDELITY_KEYS}, 'fresh': {k: fr[k] for k in FIDELITY_KEYS}})
    fidelity_pass = mism == 0 and len(fid_rows) == N_FIDELITY
    complete = len(states) == 200 and all(m['parent_digests_match_m16_pass1'] for m in lmeta.values())
    single_thread = all(m['threads_at_start'] == 1 and m['threads_after_student_load'] == 1 for m in lmeta.values())
    valid = fidelity_pass and identity_pass and complete and single_thread
    st = stratify(states)
    flips = {k: flip_stats(v) for k, v in st.items()}
    reverse = sum(1 for s in states for a in range(18) if s['teacher_alive'][a] and not s['student_alive'][a])
    safe_sets = {}
    for k, v in st.items():
        n = len(v)
        safe_sets[k] = {f'mean_size_{sk}': ol.rate(sum(len(s[f'safe_{sk}']) for s in v), n) for sk in ('teacher', 'student', 'bestof')}
        safe_sets[k].update({f'empty_{sk}': sum(not s[f'safe_{sk}'] for s in v) for sk in ('teacher', 'student', 'bestof')})
        safe_sets[k]['states_bestof_differs_from_teacher'] = sum(s['safe_bestof'] != s['safe_teacher'] for s in v)
    labels = {who: {sk: {k: quality_at(v, who, sk) for k, v in st.items()} for sk in ('teacher', 'student', 'bestof')}
              for who in ('teacher', 'student')}
    split = {who: {k: hold_split_bestof(v, who) for k, v in st.items() if k != 'danger_states'} for who in ('teacher', 'student')}
    k0 = {pol: {hk: {k: {'states': len(v), 'policy_hit': sum(not s[f'k0_{pol}_alive_{hk}'] for s in v),
                         'rate': ol.rate(sum(not s[f'k0_{pol}_alive_{hk}'] for s in v), len(v))} for k, v in st.items()}
                for hk in ('h60', 'h120')} for pol in ('teacher', 'student')}
    label_changes = {
        'oracle_bestof_vs_teacher_cont': sum(s['oracle_bestof'] != s['oracle_teacher'] for s in states),
        'oracle_bestof_vs_teacher_cont_danger': sum(s['oracle_bestof'] != s['oracle_teacher'] for s in st['danger_states']),
        'pruned_bestof_vs_teacher_cont': sum(s['pruned_bestof'] != s['pruned_teacher'] for s in states),
        'pruned_vs_full_disagreement_bestof': sum(s['pruned_bestof'] != s['oracle_bestof'] for s in states),
        'student_cont_ended_without_hit_outcomes': sum(sum(s['student_ended_without_hit']) for s in states)}
    decisions = {'replay': sum(m['replayed_decisions'] for m in lmeta.values()),
                 'lookahead_frames_label_processes': sum(m['lookahead_frames'] for m in lmeta.values()),
                 'fidelity_processes': sum(f['i'] + json.loads((out / f'fidelity/{fid_name(f)}.json').read_text())['frames']
                                           for f in fsel)}
    decisions['total'] = sum(decisions.values())
    share = flips['danger_states']['flip_share']
    verdict = h25_verdict(share, valid)
    result = {
        'task': TASK_ID, 'preregistration': PREREGISTRATION, 'state_reference': REF16, 'teacher_reference': REF19,
        'config': {'H': H, 'H_prefix': H_PREFIX, 'K_hold': K_HOLD, 'hit_rule': HIT_RULE,
                   'student_checkpoint': STUDENT_CKPT, 'student_sha256': STUDENT_SHA256,
                   'student_policy': 'deterministic masked argmax (movement_action_mask margin 12), skill NONE',
                   'danger_max_score': ol.DANGER_MAX_SCORE, 'flip_threshold': FLIP_THRESHOLD,
                   'identity_seed': IDENTITY_SEED, 'fidelity_seed': FIDELITY_SEED, 'train_seeds': ol.TRAIN_SEEDS,
                   'budget': BUDGET_DECISIONS},
        'validity': {'states': len(states), 'complete': complete, 'single_thread_forks': single_thread,
                     'teacher_identity': {'states': len(identity_rows), 'outcomes_checked': sum(r['outcomes_checked'] for r in identity_rows),
                                          'mismatched_states': [r for r in identity_rows if r['mismatched_keys']],
                                          'pass': identity_pass},
                     'fidelity': {'checked': len(fid_rows), 'mismatches': mism, 'pass': fidelity_pass, 'rows': fid_rows},
                     'threads': {str(s): [m['threads_at_start'], m['threads_after_student_load']] for s, m in lmeta.items()},
                     'valid': valid},
        'flips': flips, 'teacher_safe_but_student_fatal_outcomes': reverse,
        'safe_sets': safe_sets, 'label_changes': label_changes,
        'h25': {'verdict': verdict, 'flip_share_danger': share, 'threshold': FLIP_THRESHOLD,
                'future_oracle_continuation': None if verdict == 'INDETERMINATE' else
                (f'best-of-{{teacher, E13 ORACLE-48500 student}} at H = {H} ({FUTURE_CONFIG}, opt-in)' if verdict == 'SUPPORTED'
                 else 'teacher continuation stays (continuation is not the bottleneck)')},
        'label_quality': labels, 'qa4_hold_split_bestof': split, 'k0_reference': k0,
        'headline': {
            'flip_share_danger': share,
            'flip_share_danger_after_hold': flips['danger_states']['flip_share_after_hold'],
            'teacher_label_prehit_oracle_fatal_teacher_cont': labels['teacher']['teacher']['pre_hit_stratum']['oracle_fatal_rate'],
            'teacher_label_prehit_oracle_fatal_bestof': labels['teacher']['bestof']['pre_hit_stratum']['oracle_fatal_rate'],
            'student_label_prehit_oracle_fatal_teacher_cont': labels['student']['teacher']['pre_hit_stratum']['oracle_fatal_rate'],
            'student_label_prehit_oracle_fatal_bestof': labels['student']['bestof']['pre_hit_stratum']['oracle_fatal_rate'],
            'empty_safe_set_teacher_cont': safe_sets['all']['empty_teacher'],
            'empty_safe_set_bestof': safe_sets['all']['empty_bestof'],
            'k0_student_policy_hit_prehit_h120': k0['student']['h120']['pre_hit_stratum']['rate'],
            'k0_teacher_policy_hit_prehit_h120': k0['teacher']['h120']['pre_hit_stratum']['rate']},
        'decisions': decisions, 'sealed_final_seeds_used': 0, 'dev_eval_seeds_used': 0,
    }
    card = dataset_card(states, result)
    addendum = m19_card_addendum(result)
    if write:
        (out / 'result.json').write_text(json.dumps(result, indent=1, sort_keys=True))
        (out / 'oracle_labels_bestof_h120.jsonl.gz').unlink(missing_ok=True)
        ol.write_gz(out / 'oracle_labels_bestof_h120.jsonl.gz', states)
        (out / 'DATASET_CARD.json').write_text(json.dumps(card, indent=1, sort_keys=True))
        (out / 'M19_DATASET_CARD_ADDENDUM.json').write_text(json.dumps(addendum, indent=1, sort_keys=True))
        ol.write_manifest(out)
    return result, states, card, addendum


def dataset_card(states, result):
    hist = [0] * 18
    for s in states:
        hist[s['oracle_bestof']] += 1
    lq = result['label_quality']['teacher']['bestof']['all']
    return {
        'name': 'm25_oracle_audit_labels_bestof_h120', 'file': 'oracle_labels_bestof_h120.jsonl.gz', 'task': TASK_ID,
        'source_policy': 'E8 child-48600 (state distribution; M16 pass-1 rollouts replayed); labels: simulator lookahead '
                         f'oracle, K={K_HOLD} hold then best of {{E2 teacher (M19 committed), E13 ORACLE-48500 student '
                         f'(masked argmax)}} to H={H}; also K=0 student-policy reference',
        'source_checkpoint_sha256': ol.STUDENT[1], 'continuation_checkpoint_sha256': STUDENT_SHA256,
        'state_source': REF16, 'teacher_outcome_source': REF19,
        'game_seeds': {'train': ol.TRAIN_SEEDS, 'dev_eval_used': [], 'sealed_used': []},
        'episodes': len(ol.TRAIN_SEEDS), 'states': len(states),
        'strata': {'pre_hit': sum(s['stratum'] == 'pre_hit' for s in states),
                   'uniform': sum(s['stratum'] == 'uniform' for s in states)},
        'oracle_action_histogram': hist,
        'oracle_stay_share': ol.rate(sum(ol.is_stay(s['oracle_bestof']) for s in states), len(states)),
        'share_within_120_frames_before_death_of_labelling_policy': ol.rate(sum(s['pre_hit'] for s in states), len(states)),
        'oracle_fatal_label_rate_teacher': lq['oracle_fatal_rate'],
        'oracle_fatal_label_rate_oracle': 0.0, 'oracle_fatal_sample_size': lq['nonempty_safe_set'],
        'known_defects': [
            'Stratified sample (100 pre-hit + 100 uniform): rates are not population rates.',
            '"Safe" = some continuation in {teacher, one student} survives; safe sets are lower bounds of true '
            'survivability (an optimal continuation could save more actions). "Fatal" is not proven fatal.',
            f'Horizon {H} frames: deaths later than {H} frames are not seen.',
            m19.HOLD_CAVEAT,
            'The student continuation was trained on states of the same game (E13, training seeds 53500+), '
            'not on these audit episodes (seeds 47000-47003).',
            'A continuation that ends before H without a hit (stage end) counts as not alive.',
        ],
    }


def m19_card_addendum(result):
    card = json.loads((ROOT / REF19 / 'DATASET_CARD.json').read_text())
    card['known_defects'] = card['known_defects'] + [
        f'M25: a second continuation (E13 ORACLE-48500 student) witnesses as safe '
        f'{result["flips"]["danger_states"]["witnessed_safe_by_student"]} of the '
        f'{result["flips"]["danger_states"]["teacher_fatal_outcomes"]} teacher-continuation-fatal outcomes on danger states '
        f'(share {result["flips"]["danger_states"]["flip_share"]}); M19 "fatal" therefore partly reflects the teacher continuation.']
    card['addendum'] = {'written_by': TASK_ID, 'preregistration': PREREGISTRATION,
                        'note': 'M19 committed evidence is not edited; this addendum quantifies its continuation caveat.',
                        'm19_card_sha256': ol.sha256(ROOT / REF19 / 'DATASET_CARD.json'),
                        'h25_verdict': result['h25']['verdict']}
    return card


def cmd_recompute(a):
    out = pathlib.Path(a.out_dir)
    result, states, card, add = finalize(out, write=False)
    ok = (json.loads(json.dumps(result)) == json.loads((out / 'result.json').read_text())
          and json.loads(json.dumps(states)) == ol.read_gz(out / 'oracle_labels_bestof_h120.jsonl.gz')
          and json.loads(json.dumps(card)) == json.loads((out / 'DATASET_CARD.json').read_text())
          and json.loads(json.dumps(add)) == json.loads((out / 'M19_DATASET_CARD_ADDENDUM.json').read_text()))
    bad = [l for l in (out / 'SHA256SUMS').read_text().splitlines()
           if ol.sha256(out / l.split('  ', 1)[1]) != l.split('  ', 1)[0]]
    print(json.dumps({'recompute_identical': ok, 'manifest_mismatches': bad, 'h25': result['h25']['verdict']}))
    return 0 if ok and not bad else 1


def main(argv=None):
    p0 = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sp = p0.add_subparsers(dest='cmd', required=True)

    def lib(p):
        p.add_argument('--library', required=True)
        p.add_argument('--resource-path')
    p = sp.add_parser('run'); lib(p); p.add_argument('--out-dir', required=True)
    p.add_argument('--nothreads-shim', required=True, help='built research/rsi/oracle_nothreads.c (.so)')
    p = sp.add_parser('label'); lib(p); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--max-conc', type=int, default=os.cpu_count() or 1)
    p.add_argument('--identity', required=True)
    p.add_argument('--out', required=True); p.add_argument('--meta-out', required=True)
    p = sp.add_parser('fidelity'); lib(p); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--index', type=int, required=True); p.add_argument('--action', required=True)
    p.add_argument('--out', required=True)
    p = sp.add_parser('finalize'); p.add_argument('--out-dir', required=True)
    p = sp.add_parser('recompute'); p.add_argument('--out-dir', required=True)
    a = p0.parse_args(argv)
    if getattr(a, 'seed', None) is not None and (a.seed in ol.FORBIDDEN or a.seed not in ol.TRAIN_SEEDS):
        sys.exit('not an M16/M19/M25 training seed')
    if a.cmd == 'finalize':
        finalize(a.out_dir)
        return 0
    return {'run': cmd_run, 'label': cmd_label, 'fidelity': cmd_fidelity, 'recompute': cmd_recompute}[a.cmd](a) or 0


if __name__ == '__main__':
    sys.exit(main())
