#!/usr/bin/env python3
"""M19 (brief 2026-11-29-h): oracle label-quality refinement on M16's exact 200 audit states.

Opt-in tooling only: research/rsi/oracle_lookahead.py (the M16 defaults that M17 runs with) is not
changed. This module adds a generalised continuation (horizon H and hold K as parameters) and runs:

  (a) full 18-action lookahead at H = 120 (hold K = 8, then the E2 teacher; hit = alive-flag drop),
  (b) a reference outcome per state where the teacher policy acts from t = 1 (K = 0, H = 120),
  (c) the QA-4 split of teacher-fatal labels into death <= K_HOLD vs > K_HOLD, at H = 60 and H = 120.

The H = 60 outcomes are M16's committed ones. Because the continuation is deterministic and the
first 60 frames of an H = 120 continuation are the same computation as an H = 60 continuation, every
H = 120 child also reports its 60-frame prefix (alive, death frame, frames, final digest, digest-
sequence hash, minimum bullet distance), which must equal M16's committed outcome for that
(state, action) on all 3,600 pairs: this ties the new lookahead to M16's fidelity-checked one.
Frames 61-120 are checked by fresh-process fidelity (12 preregistered pairs, 2 of them K = 0).

Pipeline (one native process per job; independent jobs in parallel up to nproc):
  label     per training seed: replay the committed M16 pass-1 rollout (per-step digests must match),
            fork 18 + 1 children at each audit state (single-threaded Taisei: oracle_nothreads.c shim
            + TAISEI_LOG_ASYNC=0, as M13/M16).
  fidelity  fresh process: reset(seed) + replay the prefix + the same continuation; must match.
  finalize  pure aggregation -> result.json, oracle_labels_h120.jsonl.gz, DATASET_CARD.json,
            M16_DATASET_CARD_ADDENDUM.json, SHA256SUMS.  `recompute` re-derives all of them.

Decision rule (preregistered): among the audit states that are danger states (teacher max score
< -1, the pruned-oracle predicate), the share whose H = 120 safe set differs from the H = 60 safe set
is > 10% -> H19 FALSIFIED (future oracle labelling after M17 uses H = 120); <= 10% -> H19 SUPPORTED
(H = 60 stays). Any fidelity mismatch, prefix mismatch or missing output -> INDETERMINATE.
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

TASK_ID = 'M19'
PREREGISTRATION = 'T-20261128-101'
REF = 'research/rsi/evidence/m16_oracle_hitfix_20261129'
H_SHORT, H_LONG, K_HOLD = 60, 120, ol.K_HOLD
HIT_RULE = 'alive_drop'
K0 = 'k0'                       # key of the K = 0 teacher-policy reference outcome
N_FIDELITY, N_FIDELITY_K0, FIDELITY_SEED = 12, 2, 1919
DIFFER_THRESHOLD = 0.10
BUDGET_DECISIONS = 1_000_000    # preregistered hard stop (brief: ~0.5M estimate, hard stop 1M)
OUTCOME_KEYS = ('alive', 'death_frame', 'frames', 'digest_end', 'digest_seq_sha256', 'min_bullet_distance_px')


# ------------------------------------------------------------------ pure helpers (tested)
def summarize(digests, death_frame, frames, mind, horizon):
    return {'alive': death_frame is None and frames == horizon, 'death_frame': death_frame, 'frames': frames,
            'min_bullet_distance_px': None if mind is None else round(mind, 3),
            'digest_end': digests[-1] if digests else None,
            'digest_seq_sha256': hashlib.sha256(json.dumps(digests).encode()).hexdigest()}


def continuation_ext(env, obs, action, deaths0, horizon=H_LONG, k_hold=K_HOLD, prefix=H_SHORT, hit_rule=HIT_RULE):
    """Hold `action` for k_hold frames (k_hold = 0: never), then follow the E2 teacher up to `horizon`
    frames. Same rules as oracle_lookahead.continuation; also returns the `prefix`-frame outcome, which
    is exactly what an H = prefix continuation reports (same frames, same hit rule)."""
    from native_rl.taisei_ffi import STATUS_RUNNING, STATUS_LOST
    from risk_aware_teacher import risk_aware_action
    env.cfg.max_frames = env.elapsed + horizon + 1  # this copy only: do not stop at the time limit
    digests, death_frame, mind, frames = [], None, ol.min_bullet_distance(obs), 0
    pre = None
    for t in range(1, horizon + 1):
        move = action if t <= k_hold else risk_aware_action(obs)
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
            pre = summarize(list(digests), death_frame, frames, mind, prefix)
        if stop:
            break
    if pre is None:  # horizon < prefix (not used)
        pre = summarize(list(digests), death_frame, frames, mind, prefix)
    out = summarize(digests, death_frame, frames, mind, horizon)
    out['ended_before_horizon_without_hit'] = death_frame is None and frames < horizon
    out['prefix'] = pre
    return out


def safe_set(outcomes, actions=range(18)):
    return [a for a in actions if outcomes[a]['alive']]


def hold_split(states, who, horizon_key):
    """QA-4: who's labels that are oracle-fatal (label not in the safe set, safe set non-empty), split by
    the label's death frame <= K_HOLD (dies inside the hold) vs > K_HOLD (after the teacher takes over)."""
    den = [s for s in states if s[f'safe_{horizon_key}']]
    fatal = [s for s in den if s[who] not in s[f'safe_{horizon_key}']]
    df = [s[f'death_frames_{horizon_key}'][s[who]] for s in fatal]
    within = sum(1 for d in df if d is not None and d <= K_HOLD)
    return {'nonempty_safe_set': len(den), 'oracle_fatal': len(fatal),
            'oracle_fatal_rate': ol.rate(len(fatal), len(den)),
            'death_within_hold': within, 'death_after_hold': len(fatal) - within,
            'within_hold_rate': ol.rate(within, len(den)), 'after_hold_rate': ol.rate(len(fatal) - within, len(den)),
            'death_frames': sorted(d for d in df if d is not None)}


def reference_rate(states, horizon_key):
    """K = 0 reference: share of states where the teacher policy acting from t = 1 is hit within H."""
    dead = sum(1 for s in states if not s[f'k0_alive_{horizon_key}'])
    return {'states': len(states), 'teacher_policy_hit': dead, 'rate': ol.rate(dead, len(states))}


def h19_verdict(differ_danger, n_danger, valid):
    if not valid or not n_danger:
        return 'INDETERMINATE'
    return 'FALSIFIED' if differ_danger / n_danger > DIFFER_THRESHOLD else 'SUPPORTED'


def select_fidelity(audit, rng_seed=FIDELITY_SEED):
    """12 (state, action) pairs from the audit states; the last N_FIDELITY_K0 are K = 0 references."""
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


# ------------------------------------------------------------------ native modes
def fork_jobs(env, obs, keys, max_conc):
    """keys: actions 0..17 (hold K_HOLD) or K0 (teacher from t = 1). Returns ({key: outcome}, cpu, wall)."""
    deaths0 = int(obs['deaths'])
    results, running, cpu, t0 = {}, {}, 0.0, time.time()
    pending = list(keys)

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
            k = pending.pop(0)
            ol.assert_single_thread()
            r, w = os.pipe()
            pid = os.fork()
            if pid == 0:  # child
                code = 0
                try:
                    os.close(r)
                    out = (continuation_ext(env, obs, 0, deaths0, k_hold=0) if k == K0
                           else continuation_ext(env, obs, k, deaths0))
                    os.write(w, json.dumps(out).encode())
                except BaseException as exc:  # noqa: BLE001
                    try:
                        sys.stderr.write(f'child error: {exc!r}\n')
                    finally:
                        code = 3
                finally:
                    os._exit(code)
            os.close(w)
            running[pid] = (k, r)
        reap()
    return results, cpu, time.time() - t0


def cmd_label(a):
    from risk_aware_teacher import risk_aware_scores
    ref = ROOT / REF
    steps = ol.read_gz(ref / f'rollouts/{a.seed}.steps.jsonl.gz')
    audit = {r['i']: r for r in ol.read_gz(ref / f'labels/{a.seed}.audit.jsonl.gz')}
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
            res, cpu, wall = fork_jobs(env, obs, list(range(18)) + [K0], conc)
            frames += sum(v['frames'] for v in res.values())
            rows.append({'seed': a.seed, 'i': i, 'outcomes_h120': {str(k): v for k, v in res.items()},
                         'child_cpu_s': round(cpu, 4), 'wall_s': round(wall, 4)})
        obs, _, _, _, info = env.step((r['move'], r['skill']))
        if int(info['digest']) != r['digest_after']:
            raise RuntimeError(f'parent disturbed / replay mismatch: digest after decision {i}')
    ol.write_gz(a.out, rows)
    pathlib.Path(a.meta_out).write_text(json.dumps({
        'seed': a.seed, 'replayed_decisions': len(steps), 'lookahead_frames': frames,
        'parent_digests_match_m16_pass1': True, 'threads_at_start': threads_seen, 'max_concurrent_children': conc}))
    print(json.dumps({'seed': a.seed, 'audit': len(rows), 'lookahead_frames': frames}))


def cmd_fidelity(a):
    steps = ol.read_gz(ROOT / REF / f'rollouts/{a.seed}.steps.jsonl.gz')
    env = ol.make_env(a)
    obs = ol.replay_to(env, a.seed, steps, a.index)
    act = K0 if a.action == K0 else int(a.action)
    out = (continuation_ext(env, obs, 0, int(obs['deaths']), k_hold=0) if act == K0
           else continuation_ext(env, obs, act, int(obs['deaths'])))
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
    lock = dict(l.split('=', 1) for l in (ROOT / 'my_test/sim_rebuild/UPSTREAM_PUBLIC.lock').read_text().splitlines()
                if '=' in l)
    return {'repo_head_at_run': subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True,
                                               text=True).stdout.strip(),
            'library_sha256': ol.sha256(a.library), 'upstream_public_lock': lock,
            'nothreads_shim': {'path': a.nothreads_shim, 'sha256': ol.sha256(a.nothreads_shim),
                               'source_sha256': ol.sha256(HERE / 'oracle_nothreads.c')},
            'python': sys.version.split()[0], 'cpu_count': os.cpu_count()}


def worst_case(audit_rows, fidelity, replay):
    return replay + len(audit_rows) * 19 * H_LONG + sum(f['i'] + H_LONG for f in fidelity)


def cmd_run(a):
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'labels').mkdir()
    (out / 'fidelity').mkdir()
    ref = ROOT / REF
    audit = [r for s in ol.TRAIN_SEEDS for r in ol.read_gz(ref / f'labels/{s}.audit.jsonl.gz')]
    replay = sum(len(ol.read_gz(ref / f'rollouts/{s}.steps.jsonl.gz')) for s in ol.TRAIN_SEEDS)
    fid = select_fidelity(audit)
    (out / 'fidelity_selection.json').write_text(json.dumps(fid, indent=1, sort_keys=True))
    nproc = os.cpu_count() or 1
    base = [sys.executable, __file__]
    lib = ['--library', a.library] + (['--resource-path', a.resource_path] if a.resource_path else [])
    meta = {'provenance': provenance(a), 'jobs': [], 'nproc': nproc,
            'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'budget_check': {'worst_case_total': worst_case(audit, fid, replay), 'budget': BUDGET_DECISIONS}}
    try:
        if meta['budget_check']['worst_case_total'] > BUDGET_DECISIONS:
            raise RuntimeError('worst-case decisions exceed the preregistered hard stop')
        ol.run_jobs([(f'label_{s}', base + ['label', '--seed', str(s), '--max-conc', str(nproc),
                                           '--out', str(out / f'labels/{s}.h120.jsonl.gz'),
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
    ref = ROOT / REF
    m16 = {(r['seed'], r['i']): r for s in ol.TRAIN_SEEDS for r in ol.read_gz(ref / f'labels/{s}.audit.jsonl.gz')}
    new = {(r['seed'], r['i']): r for s in ol.TRAIN_SEEDS for r in ol.read_gz(out / f'labels/{s}.h120.jsonl.gz')}
    if set(m16) != set(new):
        raise RuntimeError('H = 120 labels do not cover exactly the M16 audit states')
    states, prefix_mismatch = [], []
    for key in sorted(m16):
        r, n = m16[key], new[key]
        o60 = {int(k): v for k, v in r['outcomes'].items()}
        o120 = {int(k): v for k, v in n['outcomes_h120'].items() if k != K0}
        k0 = n['outcomes_h120'][K0]
        for a in range(18):
            if any(o120[a]['prefix'][k] != o60[a][k] for k in OUTCOME_KEYS):
                prefix_mismatch.append({'seed': key[0], 'i': key[1], 'action': a})
        lab60, safe60 = ol.oracle_label(r['scores'], o60)
        lab120, safe120 = ol.oracle_label(r['scores'], o120)
        states.append({
            'seed': key[0], 'i': key[1], 'stratum': r['stratum'], 'pre_hit': r['in_pre_hit_window'],
            'danger': ol.is_danger(r['scores']), 'teacher': r['teacher'], 'student': r['student'],
            'near_tie': (lambda sc: sc[0] - sc[1] < 1)(sorted(r['scores'], reverse=True)),
            'safe_h60': safe60, 'safe_h120': safe120, 'oracle_h60': lab60, 'oracle_h120': lab120,
            'pruned_h60': ol.pruned_label(r['scores'], o60)[0], 'pruned_h120': ol.pruned_label(r['scores'], o120)[0],
            'death_frames_h60': [o60[a]['death_frame'] for a in range(18)],
            'death_frames_h120': [o120[a]['death_frame'] for a in range(18)],
            'ended_without_hit_h120': [bool(o120[a]['ended_before_horizon_without_hit']) for a in range(18)],
            'k0_alive_h60': bool(k0['prefix']['alive']), 'k0_alive_h120': bool(k0['alive']),
            'k0_death_frame': k0['death_frame']})
    return states, prefix_mismatch, new


def stratify(states):
    return {'all': states, 'pre_hit_stratum': [s for s in states if s['stratum'] == 'pre_hit'],
            'uniform_stratum': [s for s in states if s['stratum'] == 'uniform'],
            'danger_states': [s for s in states if s['danger']]}


def quality_at(states, who, hk):
    return ol.quality([{**s, 'safe': s[f'safe_{hk}']} for s in states], who)


def finalize(out, write=True):
    out = pathlib.Path(out)
    states, prefix_mismatch, new = build_states(out)
    lmeta = {s: json.loads((out / f'labels/{s}.meta.json').read_text()) for s in ol.TRAIN_SEEDS}
    fsel = json.loads((out / 'fidelity_selection.json').read_text())
    audit_ref = [r for s in ol.TRAIN_SEEDS for r in ol.read_gz(ROOT / REF / f'labels/{s}.audit.jsonl.gz')]
    if select_fidelity(audit_ref) != fsel:
        raise RuntimeError('fidelity_selection.json does not reproduce')
    fid_rows, mism = [], 0
    for f in fsel:
        fr = json.loads((out / f'fidelity/{fid_name(f)}.json').read_text())
        child = new[(f['seed'], f['i'])]['outcomes_h120'][str(f['action'])]
        keys = ('digest_end', 'digest_seq_sha256', 'alive', 'death_frame', 'frames')
        ok = all(fr[k] == child[k] for k in keys) and fr['prefix'] == child['prefix']
        mism += not ok
        fid_rows.append({'seed': f['seed'], 'i': f['i'], 'action': f['action'], 'match': ok,
                         'fork': {k: child[k] for k in keys}, 'fresh': {k: fr[k] for k in keys}})
    fidelity_pass = mism == 0 and len(fid_rows) == N_FIDELITY
    complete = len(states) == 200 and all(m['parent_digests_match_m16_pass1'] for m in lmeta.values())
    valid = fidelity_pass and not prefix_mismatch and complete
    st = stratify(states)
    danger = st['danger_states']
    differ = [s for s in danger if s['safe_h60'] != s['safe_h120']]
    differ_all = [s for s in states if s['safe_h60'] != s['safe_h120']]
    flips_hist = {}
    for s in states:
        for a in range(18):
            if a in s['safe_h60'] and a not in s['safe_h120']:
                d = s['death_frames_h120'][a]
                b = 'ended_without_hit' if d is None else f'{(d - 1) // 10 * 10 + 1}-{(d - 1) // 10 * 10 + 10}'
                flips_hist[b] = flips_hist.get(b, 0) + 1
    horizon = {
        'danger_states': len(danger), 'danger_states_safe_set_differs': len(differ),
        'danger_share_differs': ol.rate(len(differ), len(danger)),
        'all_states_safe_set_differs': len(differ_all),
        'by_stratum_differs': {k: sum(s['safe_h60'] != s['safe_h120'] for s in v) for k, v in st.items()},
        'safe_h120_subset_of_h60_all': all(set(s['safe_h120']) <= set(s['safe_h60']) for s in states),
        'mean_safe_set_size_h60': ol.rate(sum(len(s['safe_h60']) for s in states), len(states)),
        'mean_safe_set_size_h120': ol.rate(sum(len(s['safe_h120']) for s in states), len(states)),
        'empty_safe_set_h60': sum(not s['safe_h60'] for s in states),
        'empty_safe_set_h120': sum(not s['safe_h120'] for s in states),
        'outcomes_safe_h60_fatal_h120': sum(flips_hist.values()),
        'flip_h120_death_frame_bins': dict(sorted(flips_hist.items())),
        'outcomes_ended_without_hit_h120': sum(sum(s['ended_without_hit_h120']) for s in states),
        'oracle_label_changed': sum(s['oracle_h60'] != s['oracle_h120'] for s in states),
        'oracle_label_changed_danger': sum(s['oracle_h60'] != s['oracle_h120'] for s in danger),
        'pruned_label_changed': sum(s['pruned_h60'] != s['pruned_h120'] for s in states),
        'pruned_vs_full_disagreement_h120': sum(s['pruned_h120'] != s['oracle_h120'] for s in states),
    }
    labels = {who: {hk: {k: quality_at(v, who, hk) for k, v in st.items()} for hk in ('h60', 'h120')}
              for who in ('teacher', 'student')}
    split = {who: {hk: {k: hold_split(v, who, hk) for k, v in st.items() if k != 'danger_states'}
                   for hk in ('h60', 'h120')} for who in ('teacher', 'student')}
    k0 = {hk: {k: reference_rate(v, hk) for k, v in st.items()} for hk in ('h60', 'h120')}
    cross = {}
    for hk in ('h60', 'h120'):
        pre = [s for s in st['pre_hit_stratum'] if s[f'safe_{hk}']]
        tf = [s for s in pre if s['teacher'] not in s[f'safe_{hk}']]
        cross[hk] = {'pre_hit_nonempty': len(pre), 'teacher_label_fatal': len(tf),
                     'teacher_label_fatal_and_teacher_policy_hit': sum(not s[f'k0_alive_{hk}'] for s in tf),
                     'teacher_label_fatal_but_teacher_policy_survives': sum(s[f'k0_alive_{hk}'] for s in tf),
                     'teacher_label_safe_but_teacher_policy_hit': sum(
                         not s[f'k0_alive_{hk}'] for s in pre if s['teacher'] in s[f'safe_{hk}'])}
    decisions = {'replay': sum(m['replayed_decisions'] for m in lmeta.values()),
                 'lookahead_frames_label_processes': sum(m['lookahead_frames'] for m in lmeta.values()),
                 'fidelity_processes': sum(f['i'] + json.loads((out / f'fidelity/{fid_name(f)}.json').read_text())['frames']
                                           for f in fsel)}
    decisions['total'] = sum(decisions.values())
    verdict = h19_verdict(len(differ), len(danger), valid)
    result = {
        'task': TASK_ID, 'preregistration': PREREGISTRATION, 'reference': REF,
        'config': {'H_short': H_SHORT, 'H_long': H_LONG, 'K_hold': K_HOLD, 'hit_rule': HIT_RULE,
                   'danger_max_score': ol.DANGER_MAX_SCORE, 'differ_threshold': DIFFER_THRESHOLD,
                   'fidelity_seed': FIDELITY_SEED, 'train_seeds': ol.TRAIN_SEEDS, 'budget': BUDGET_DECISIONS},
        'validity': {'states': len(states), 'complete': complete, 'prefix_pairs_checked': 18 * len(states),
                     'prefix_mismatches': len(prefix_mismatch), 'prefix_mismatch_rows': prefix_mismatch[:20],
                     'fidelity': {'checked': len(fid_rows), 'mismatches': mism, 'pass': fidelity_pass, 'rows': fid_rows},
                     'threads_at_start': {str(s): m['threads_at_start'] for s, m in lmeta.items()},
                     'valid': valid},
        'horizon_sensitivity': horizon,
        'h19': {'verdict': verdict, 'danger_share_differs': horizon['danger_share_differs'],
                'threshold': DIFFER_THRESHOLD,
                'future_oracle_horizon': None if verdict == 'INDETERMINATE' else (H_LONG if verdict == 'FALSIFIED' else H_SHORT)},
        'label_quality': labels, 'qa4_hold_split': split, 'k0_teacher_policy_reference': k0,
        'teacher_label_vs_policy_pre_hit': cross,
        'headline': {
            'teacher_prehit_oracle_fatal_h60': labels['teacher']['h60']['pre_hit_stratum']['oracle_fatal_rate'],
            'teacher_prehit_oracle_fatal_h120': labels['teacher']['h120']['pre_hit_stratum']['oracle_fatal_rate'],
            'teacher_prehit_within_hold_h60': split['teacher']['h60']['pre_hit_stratum']['within_hold_rate'],
            'teacher_prehit_within_hold_h120': split['teacher']['h120']['pre_hit_stratum']['within_hold_rate'],
            'k0_teacher_policy_hit_prehit_h60': k0['h60']['pre_hit_stratum']['rate'],
            'k0_teacher_policy_hit_prehit_h120': k0['h120']['pre_hit_stratum']['rate'],
            'k0_teacher_policy_hit_uniform_h60': k0['h60']['uniform_stratum']['rate'],
            'k0_teacher_policy_hit_uniform_h120': k0['h120']['uniform_stratum']['rate']},
        'decisions': decisions, 'sealed_final_seeds_used': 0, 'dev_eval_seeds_used': 0,
    }
    card = dataset_card(states, result)
    addendum = m16_card_addendum(result)
    if write:
        (out / 'result.json').write_text(json.dumps(result, indent=1, sort_keys=True))
        (out / 'oracle_labels_h120.jsonl.gz').unlink(missing_ok=True)
        ol.write_gz(out / 'oracle_labels_h120.jsonl.gz', states)
        (out / 'DATASET_CARD.json').write_text(json.dumps(card, indent=1, sort_keys=True))
        (out / 'M16_DATASET_CARD_ADDENDUM.json').write_text(json.dumps(addendum, indent=1, sort_keys=True))
        ol.write_manifest(out)
    return result, states, card, addendum


HOLD_CAVEAT = ('"Teacher oracle-fatal" means the teacher\'s action held for K_HOLD = 8 frames, then the teacher '
               'policy, not the teacher\'s own per-frame policy; a fatal label may die after the hold (QA-4). '
               'See qa4_hold_split and k0_teacher_policy_reference in M19 result.json.')


def dataset_card(states, result):
    hist = [0] * 18
    for s in states:
        hist[s['oracle_h120']] += 1
    lq = result['label_quality']['teacher']['h120']['all']
    return {
        'name': 'm19_oracle_audit_labels_h120', 'file': 'oracle_labels_h120.jsonl.gz', 'task': TASK_ID,
        'source_policy': 'E8 child-48600 (state distribution; M16 pass-1 rollouts replayed); labels: simulator '
                         f'lookahead oracle (K={K_HOLD} hold + E2 teacher to H={H_LONG}; also K=0 teacher-policy '
                         'reference); teacher = risk_aware_teacher E2',
        'source_checkpoint_sha256': ol.STUDENT[1], 'state_source': REF,
        'game_seeds': {'train': ol.TRAIN_SEEDS, 'dev_eval_used': [], 'sealed_used': []},
        'episodes': len(ol.TRAIN_SEEDS), 'states': len(states),
        'strata': {'pre_hit': sum(s['stratum'] == 'pre_hit' for s in states),
                   'uniform': sum(s['stratum'] == 'uniform' for s in states)},
        'oracle_action_histogram': hist,
        'oracle_stay_share': ol.rate(sum(ol.is_stay(s['oracle_h120']) for s in states), len(states)),
        'teacher_near_tie_share_top2_margin_lt_1': ol.rate(sum(s['near_tie'] for s in states), len(states)),
        'share_within_120_frames_before_death_of_labelling_policy': ol.rate(sum(s['pre_hit'] for s in states), len(states)),
        'oracle_fatal_label_rate_teacher': lq['oracle_fatal_rate'],
        'oracle_fatal_label_rate_oracle': 0.0, 'oracle_fatal_sample_size': lq['nonempty_safe_set'],
        'known_defects': [
            'Stratified sample (100 pre-hit + 100 uniform): rates are not population rates.',
            'Oracle continuation follows the E2 teacher after the 8-frame hold, so "safe" means safe under the '
            'teacher continuation, not under an optimal continuation; it under-counts safe actions.',
            f'Horizon {H_LONG} frames: deaths later than {H_LONG} frames are not seen.',
            HOLD_CAVEAT,
            'A continuation that ends before H without a hit (stage end) counts as not alive '
            '(see horizon_sensitivity.outcomes_ended_without_hit_h120).',
            'Minimum bullet distance is a centre distance over the 64 observed projectiles, not a hitbox clearance.',
        ],
    }


def m16_card_addendum(result):
    card = json.loads((ROOT / REF / 'DATASET_CARD.json').read_text())
    card['known_defects'] = card['known_defects'] + [HOLD_CAVEAT]
    card['addendum'] = {
        'written_by': TASK_ID, 'preregistration': PREREGISTRATION,
        'note': 'M16 committed evidence is not edited; this addendum adds the hold caveat (QA-4) to its known_defects.',
        'm16_card_sha256': ol.sha256(ROOT / REF / 'DATASET_CARD.json'),
        'teacher_prehit_within_hold_rate_h60': result['headline']['teacher_prehit_within_hold_h60'],
        'k0_teacher_policy_hit_prehit_h60': result['headline']['k0_teacher_policy_hit_prehit_h60']}
    return card


def cmd_recompute(a):
    out = pathlib.Path(a.out_dir)
    result, states, card, add = finalize(out, write=False)
    ok = (json.loads(json.dumps(result)) == json.loads((out / 'result.json').read_text())
          and json.loads(json.dumps(states)) == ol.read_gz(out / 'oracle_labels_h120.jsonl.gz')
          and json.loads(json.dumps(card)) == json.loads((out / 'DATASET_CARD.json').read_text())
          and json.loads(json.dumps(add)) == json.loads((out / 'M16_DATASET_CARD_ADDENDUM.json').read_text()))
    bad = [l for l in (out / 'SHA256SUMS').read_text().splitlines()
           if ol.sha256(out / l.split('  ', 1)[1]) != l.split('  ', 1)[0]]
    print(json.dumps({'recompute_identical': ok, 'manifest_mismatches': bad, 'h19': result['h19']['verdict']}))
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
    p.add_argument('--out', required=True); p.add_argument('--meta-out', required=True)
    p = sp.add_parser('fidelity'); lib(p); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--index', type=int, required=True); p.add_argument('--action', required=True)
    p.add_argument('--out', required=True)
    p = sp.add_parser('finalize'); p.add_argument('--out-dir', required=True)
    p = sp.add_parser('recompute'); p.add_argument('--out-dir', required=True)
    a = p0.parse_args(argv)
    if getattr(a, 'seed', None) is not None and (a.seed in ol.FORBIDDEN or a.seed not in ol.TRAIN_SEEDS):
        sys.exit('not an M16/M19 training seed')
    if a.cmd == 'finalize':
        finalize(a.out_dir)
        return 0
    return {'run': cmd_run, 'label': cmd_label, 'fidelity': cmd_fidelity, 'recompute': cmd_recompute}[a.cmd](a) or 0


if __name__ == '__main__':
    sys.exit(main())
