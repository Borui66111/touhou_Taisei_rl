#!/usr/bin/env python3
"""M30 / E21: does the anchored PPO recipe keep improving with budget? (claude/taisei-rsi-worker-brief-20261130-b.md
task M30, settled in brief 2026-11-30-c and carried unchanged through briefs -e / -f / -g; strategy
claude/taisei-rsi-strategy-ppo-v2.md §4 step 9b, §5 "budget scaling of the anchored PPO"; QA-9 closure).

Preregistration: ledger PREREGISTRATION. Launch not before 00:00 SGT 2026-12-01 (cmd_run refuses earlier).
Rebuilt simulator (public Taisei 5668c41b + patch), Stage 1 Easy, Reimu A, 1-frame actions, 10k-frame episode
cap, skills forced NONE. One process per buffer rebuild, training run and evaluation episode.

H30: E17's gain is not saturated at 100k PPO decisions: +300k more PPO-phase decisions improve each arm over its
own committed starting checkpoint.

Two arms (M29 INDETERMINATE -> both), one candidate per E8 parent 48500 / 48600 / 48700:
  TEACHER  continue the committed E17 AUX-TEACHER model.pt (T-20261128-112; e17_ppo_aux_oracle recipe: PPO v2.1
           + constant aux CE lambda 1.0 toward E2 teacher labels, entropy 0.01, policy_loss_coef 1.0).
  ONLY     continue the committed E19 AUX-ONLY model.pt (T-20261128-123; same recipe with the clipped surrogate
           and the entropy bonus at weight 0: policy_loss_coef 0.0, entropy 0.0).
  Continuation (identical in both arms except the two PG weights above):
  - model AND Adam state (moments, step counts) from the starting model.pt (torch_ppo.train(init=...,
    init_optimizer=True), opt-in, default path bit-identical); lr 1e-4 (checked against the saved state);
  - NO critic warm-up (the critic is the trained one), no KL anchor, no regret weights (M31 FALSIFIED);
  - PPO_DECISIONS = 12 phases x 25,088 = 301,056 decisions (rollout 512, v2.1 reward, gamma 0.999, GAE 0.95,
    shared SkillActorCritic, wall mask with the W-1 fix, skills NONE, lambda_aux 1.0, aux minibatch 64 per PPO
    minibatch, labels = first argmax of the E2 risk_aware_scores);
  - aux buffer at the start = EVERY decision the starting run logged (its steps.jsonl.gz: critic warm-up +
    4 PPO phases, i.e. its final buffer plus its unlabelled phase-4 states, which a longer E17 run would have
    labelled at a 4th PPO boundary), rebuilt by replaying each logged training episode from its game seed in a
    separate process: per-step digests AND the logged E2 teacher label must match (fail closed); features and
    wall masks recomputed. Buffer cap 200k FIFO as E17 (binds in this run);
  - label boundaries after continued phases 1..11 (phase 12's states are not labelled: no update follows),
    each adding all states since the previous boundary with E2 teacher labels (e17 Boundaries / AuxBuffer /
    aux_loss_factory unchanged);
  - aux minibatch RNG = numpy default_rng(parent) re-created (not saved in E17/E19 checkpoints); torch / numpy /
    python RNG seeded with the parent id as in E17 (checkpoint RNG states not restored);
  - training game seeds 47000 + n_src + k (n_src = number of episodes in the starting run's step log), i.e.
    continuing the starting run's seed sequence without reusing its last (truncated) episode's seed;
  - grad_telemetry=True (per-update pre-clip norms + clip factor) and, per aux minibatch, the pre-clip aux CE
    gradient norm via torch.autograd.grad (does not touch .grad, so the update is unchanged) - QA-9 telemetry.
Evaluation exactly as E17/E19 (final checkpoint = the candidate): deterministic argmax, mask on, skills NONE,
  16 dev seeds 42152-42167 (e17 eval-episode); report only: M26 mask-off on 42152-42159 (e19 eval-maskoff);
  learning curve (report only, never used to pick a checkpoint): snapshots after continued phases 4 and 8
  (+100,352 / +200,704) evaluated mask on at 42152-42155; dataset card (uniform 100-state oracle sample of the
  continuation's newly labelled states, e17/e13 card protocol) budget-gated last.
Criteria (brief M30 verbatim; per arm vs its own committed starting checkpoint; 16-seed means, paired by parent;
  change = (continued - start) / start):
  H30-<arm> SUPPORTED  mean change >= +5% AND >= 2/3 parents improve AND no change < -10%.
            FALSIFIED  mean change <= 0.
  otherwise INDETERMINATE; any incomplete candidate -> INDETERMINATE (that arm).
  Report next to each verdict (QA-9): per-arm median over PPO updates of the clip factor, median pre-clip aux
  grad norm, and median effective aux step (aux norm x that update's mean clip factor).
Budget: hard stop 1,000,000 decisions per candidate (buffer replay + training + evaluations + card), 6M total.

Modes: pipecheck (before preregistration), rebuild-buffer / train (child processes), run (orchestration),
finalize / recompute (pure).
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = ROOT / 'research' / 'rsi'
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

import e8_dagger_finetune as e8  # noqa: E402
import e12_ppo_warmstart as e12  # noqa: E402
import e13_oracle_relabel as e13  # noqa: E402
import e17_ppo_aux_oracle as e17  # noqa: E402
import e19_aux_only as e19  # noqa: E402
import idle_audit  # noqa: E402
import survival_dodge_audit  # noqa: E402

PREREGISTRATION = 'T-20261128-158'
TASK_ID = 'M30'
PARENTS = e17.PARENTS
EVAL_SEEDS = e17.EVAL_SEEDS
MASKOFF_SEEDS = e19.MASKOFF_SEEDS
LC_SEEDS = list(range(42152, 42156))
SEALED = set(range(43000, 43100))
FORBIDDEN = set(EVAL_SEEDS) | SEALED
E17_DIR = e19.E17_DIR
E19_DIR = HERE / 'evidence' / 'e19_aux_only_20261130'
ARMS = ('TEACHER', 'ONLY')
SOURCE = {   # arm -> (evidence dir, candidate name pattern, entropy, policy_loss_coef, ledger event)
    'TEACHER': (E17_DIR, 'aux_teacher_{}', 0.01, 1.0, 'T-20261128-112'),
    'ONLY': (E19_DIR, 'aux_only_{}', 0.0, 0.0, 'T-20261128-123'),
}
START_MEANS = {   # committed 16-seed means of the starting checkpoints (preregistered constants)
    'TEACHER': {48500: 6509.6875, 48600: 5125.6875, 48700: 6102.5625},
    'ONLY': {48500: 5763.625, 48600: 5703.125, 48700: 5865.3125},
}
START_SHA256 = {
    'TEACHER': {48500: 'd72ca9de8266192d4275c1ffd7a5c2c915f1c1d6f0be2392a463b7219ad11248',
                48600: 'e77cfddb1065d0ddfbefda1a1d7e26e852cb58b8daf1d13aa72add4fe8dcec8f',
                48700: 'ba66eba0a85f5240db4181a2f1f0f13355cf6739419b5b32a13ee28ec9694e40'},
    'ONLY': {48500: 'b360e4f9f68fbcd4a56f6d92695e04dc26ce933f51994227121e7febf80c2f01',
             48600: '1e3b839422a5a25723238a0b26ad8e7abf4d7b5e677b6518035685ff569ca00f',
             48700: '7e9b29413753c629b83e37a5434aa7f20d2950e6b5f7c43d1fcabb781a141525'},
}
LR, GAMMA, ROLLOUT = e17.LR, e17.GAMMA, e17.ROLLOUT
PHASE = e17.PHASE                     # 25,088
N_PHASES = 12
PPO_DECISIONS = N_PHASES * PHASE      # 301,056
LC_STEPS = (4 * PHASE, 8 * PHASE)     # 100,352 / 200,704
GAME_SEED_BASE = 47000
SUPPORT_REL, REGRESS_REL = 0.05, -0.10
BUDGET = 1_000_000
TOTAL_BUDGET = 6_000_000
MAX_EPISODE = e17.MAX_EPISODE
CARD_LOOKAHEAD_CAP = 100 * 18 * e13.ol.HORIZON
LAUNCH_NOT_BEFORE_UTC = datetime.datetime(2026, 11, 30, 16, 0, tzinfo=datetime.timezone.utc)  # 00:00 SGT 12-01

mean = e19.mean
read_gz, read_jsonl = e17.read_gz, e17.read_jsonl


def cand(arm, parent):
    return f'cont_{arm.lower()}_{parent}'


def src_dir(arm, parent):
    d, pat = SOURCE[arm][0], SOURCE[arm][1]
    return d / pat.format(parent)


# ------------------------------------------------------------------ pure helpers (tested)
def verdict(cont, start, complete):
    """cont / start: {parent: 16-seed mean}. Returns (verdict, evidence) for one arm."""
    ch = {p: (cont[p] - start[p]) / start[p] for p in cont if p in start}
    ev = {'change_vs_start': {str(p): v for p, v in ch.items()}, 'evaluation_complete': complete}
    if not complete or len(ch) != len(PARENTS):
        return 'INDETERMINATE', ev
    m = mean(ch.values())
    ev.update({'mean_change': m, 'parents_improved': sum(v > 0 for v in ch.values()),
               'min_change': min(ch.values())})
    if m <= 0:
        return 'FALSIFIED', ev
    if m >= SUPPORT_REL and ev['parents_improved'] >= 2 and ev['min_change'] >= REGRESS_REL:
        return 'SUPPORTED', ev
    return 'INDETERMINATE', ev


def seed_base(n_src_episodes):
    """Continuation game-seed base: the starting run used 47000 + 0..n_src-1."""
    b = GAME_SEED_BASE + int(n_src_episodes)
    if not 47000 <= b <= 47999 - 400:
        raise ValueError('continuation seed base outside the PPO training block')
    return b


def episodes_in_order(log):
    """{ep: rows} in order of first appearance; each episode's k must be 0..n-1 (fail closed)."""
    eps = {}
    for r in log:
        eps.setdefault(r['ep'], []).append(r)
    for ep, rows in eps.items():
        if [r['k'] for r in rows] != list(range(len(rows))):
            raise ValueError(f'episode {ep}: non-contiguous steps')
    return eps


def qa9_summary(train_rows, aux_norms):
    """Per-candidate QA-9 telemetry: medians over PPO updates of the clip factor (update mean), pre-clip aux grad
    norm per aux minibatch, and the effective aux step (aux norm x its update's mean clip factor)."""
    import statistics
    clip = {}
    for r in train_rows:
        g = r.get('grad_telemetry')
        if g and not r.get('critic_only'):
            clip[r['updates']] = g['clip_factor_mean']
    norms = [x['norm'] for x in aux_norms]
    eff = [x['norm'] * clip[x['update']] for x in aux_norms if x['update'] in clip]
    return {'updates_with_telemetry': len(clip), 'aux_minibatches': len(norms),
            'clip_factor_median': statistics.median(clip.values()) if clip else None,
            'clipped_share_mean': mean(r['grad_telemetry']['clipped_share'] for r in train_rows
                                       if r.get('grad_telemetry')) if clip else None,
            'aux_grad_norm_median': statistics.median(norms) if norms else None,
            'effective_aux_step_median': statistics.median(eff) if eff else None}


def worst_case(dec_so_far, block):
    """Worst-case candidate total if `block` is launched after `dec_so_far` actual decisions (written a priori)."""
    caps = {'lc': len(LC_STEPS) * len(LC_SEEDS) * MAX_EPISODE,
            'maskoff': len(MASKOFF_SEEDS) * MAX_EPISODE}
    return dec_so_far + caps[block]


# ------------------------------------------------------------------ child: buffer rebuild by replay
def cmd_rebuild_buffer(a):
    import numpy as np
    import torch
    from native_rl import torch_ppo
    from native_rl.env import TaiseiEnv
    from native_rl.ppo_v2 import movement_action_mask
    from risk_aware_teacher import risk_aware_scores
    torch.set_num_threads(1)
    sd = src_dir(a.arm, a.parent)
    log = read_gz(sd / 'steps.jsonl.gz')
    if a.limit:
        log = log[:a.limit]
    eps = episodes_in_order(log)
    if FORBIDDEN & set(eps):
        sys.exit('forbidden seed in the starting run')
    bl = np.load(sd / 'buffer_labels.npz')
    if not np.array_equal(bl['final'], bl['teacher']) or not np.array_equal(bl['g'], np.arange(len(bl['g']))):
        sys.exit('starting buffer is not a plain teacher-labelled prefix')
    teach = [r['teacher'] for r in log]
    if teach[:len(bl['teacher'])] != bl['teacher'][:len(teach)].tolist():
        sys.exit('starting buffer labels differ from the step log')
    X = np.zeros((len(log), 546), np.float32)
    M = np.zeros((len(log), 18), bool)
    Y = np.zeros(len(log), np.int64)
    bad_digest = bad_label = 0
    g = 0
    t0 = time.time()
    with TaiseiEnv(e17._cfg(a)) as env:
        for ep, rows in eps.items():
            obs, _ = env.reset(seed=ep)
            for r in rows:
                X[g] = torch_ppo.skill_features(obs)
                M[g] = movement_action_mask(obs)
                Y[g] = e13.ol.first_argmax(risk_aware_scores(obs))
                bad_label += int(Y[g] != r['teacher'])
                obs, _, _, _, info = env.step((int(r['move']), int(r['skill'])))
                bad_digest += int(int(info['digest']) != int(r['digest_after']))
                if bad_digest or bad_label:
                    sys.exit(f'replay mismatch at ep {ep} k {r["k"]} (digest {bad_digest}, label {bad_label})')
                g += 1
    np.save(a.out + '.X.npy', X)
    np.save(a.out + '.M.npy', M)
    np.save(a.out + '.Y.npy', Y)
    import hashlib
    summ = {'arm': a.arm, 'parent': a.parent, 'source': str(sd.relative_to(ROOT)), 'decisions_replayed': g,
            'episodes': len(eps), 'source_labelled_upto': int(len(bl['g'])), 'digest_mismatches': bad_digest,
            'teacher_label_mismatches': bad_label, 'features_sha256': hashlib.sha256(X.tobytes()).hexdigest(),
            'masks_sha256': hashlib.sha256(M.tobytes()).hexdigest(), 'labels_sha256': hashlib.sha256(Y.tobytes()).hexdigest(),
            'wall_s': round(time.time() - t0, 1)}
    pathlib.Path(a.summary_out).write_text(json.dumps(summ, indent=1, sort_keys=True) + '\n')
    print(json.dumps(summ))


# ------------------------------------------------------------------ child: continued training
def aux_with_norms(fn, store, counter):
    """Wrap an e17 aux_loss_fn: also record the pre-clip gradient norm of the aux loss (autograd.grad)."""
    import torch

    def f(model):
        loss, info = fn(model)
        if loss is not None:
            ps = [q for q in model.parameters() if q.requires_grad]
            gs = torch.autograd.grad(loss, ps, retain_graph=True, allow_unused=True)
            n = math.sqrt(math.fsum(float(x.detach().pow(2).sum()) for x in gs if x is not None))
            store.append({'update': counter['updates'] + 1, 'norm': n})
        return loss, info
    return f


def cmd_train(a):
    import numpy as np
    import torch
    from native_rl import torch_ppo
    from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask, categorical_kl
    from risk_aware_teacher import risk_aware_scores
    torch.set_num_threads(1)
    arm, parent = a.arm, a.parent
    cdir = pathlib.Path(a.out_dir)
    cdir.mkdir(parents=True, exist_ok=False)
    src = src_dir(arm, parent) / 'model.pt'
    if e8.sha256(src) != START_SHA256[arm][parent]:
        sys.exit('starting checkpoint sha256 mismatch')
    smoke = a.smoke_steps is not None
    total = PPO_DECISIONS if not smoke else a.smoke_steps
    phase = PHASE if not smoke else a.smoke_phase
    n_phases = N_PHASES if not smoke else max(2, total // phase)
    bsum = json.loads(pathlib.Path(a.buffer + '.summary.json').read_text())
    if bsum['arm'] != arm or bsum['parent'] != parent or bsum['digest_mismatches'] or bsum['teacher_label_mismatches']:
        sys.exit('buffer rebuild summary does not match / failed')
    X0, M0, Y0 = (np.load(a.buffer + s) for s in ('.X.npy', '.M.npy', '.Y.npy'))
    n_src = len(Y0)
    base = seed_base(bsum['episodes']) if not smoke else 47900
    _, entropy, plc = SOURCE[arm][1], SOURCE[arm][2], SOURCE[arm][3]
    log, feats = [], []

    class SpyEnv(torch_ppo.TaiseiEnv):
        def reset(self, *args, **kw):
            obs, info = super().reset(*args, **kw)
            self._ep = kw.get('seed', args[0] if args else None)
            if self._ep in FORBIDDEN:
                raise RuntimeError('forbidden game seed')
            self._k, self._obs = 0, obs
            return obs, info

        def step(self, action):
            o = self._obs
            out = super().step(action)
            o2, info = out[0], out[4]
            log.append({'ep': self._ep, 'k': self._k, 'move': int(action[0]), 'skill': int(action[1]),
                        'alive': bool(o['skill_state'][0]), 'invulnerable': bool(o['player'][7]),
                        'pre_deaths': int(o['deaths']), 'post_alive': bool(o2['skill_state'][0]),
                        'post_deaths': int(o2['deaths']), 'digest_after': int(info['digest']),
                        'teacher': e13.ol.first_argmax(risk_aware_scores(o)), 'mask': movement_action_mask(o)})
            feats.append(torch_ppo.skill_features(o))
            self._k += 1
            self._obs = o2
            return out

    torch_ppo.TaiseiEnv = SpyEnv
    buf = e17.AuxBuffer()
    buf.add(range(n_src), X0, M0, Y0)
    del X0, M0
    rng = np.random.default_rng(parent)
    bnd = e17.Boundaries(phase=phase, n_phases=n_phases)
    start_model, start_obj = torch_ppo.load_policy(str(src), 'cpu')
    for q in start_model.parameters():
        q.requires_grad_(False)
    state = {'labelled_upto': 0, 'boundary': 0, 'records': []}
    counter = {'updates': 0}
    aux_norms = []
    snaps = {}

    def label_boundary(name):
        lo, hi = state['labelled_upto'], len(log)
        if any(r['skill'] for r in log[lo:hi]):
            raise RuntimeError('a skill was used although skills are forced NONE')
        buf.add(range(n_src + lo, n_src + hi), feats[lo:hi], [r['mask'] for r in log[lo:hi]],
                [r['teacher'] for r in log[lo:hi]])
        for i in range(lo, hi):
            feats[i] = None
        state['labelled_upto'] = hi
        rec = {'boundary': state['boundary'], 'name': name, 'steps': hi, 'new_teacher_labels': hi - lo,
               'buffer': len(buf), 'buffer_oldest_g': int(buf.G[0])}
        state['records'].append(rec)
        state['boundary'] += 1
        print(json.dumps(rec), flush=True)
        return rec

    def after_update(info):
        counter['updates'] = info['updates']
        out = {}
        b = info['batch']
        with torch.no_grad():
            x = torch.as_tensor(np.stack(b['states']), dtype=torch.float32)
            m = b['movement_masks']
            lc = apply_movement_mask(info['model'](x)[0], m)
            lp = apply_movement_mask(start_model(x)[0], m)
            out['kl_to_parent_on_rollout'] = float(categorical_kl(lc, lp).mean())
        if len(log) != info['steps']:
            raise RuntimeError('step log / decision count mismatch')
        name = bnd.check(info)
        if name is not None:
            out['label_boundary'] = label_boundary(name)
        if not smoke and info['steps'] in LC_STEPS:
            p = cdir / f'lc_{info["steps"]}.pt'
            torch.save({k: v for k, v in start_obj.items() if k not in ('optimizer', 'model')}
                       | {'model': info['model'].state_dict(), 'steps': info['steps'], 'updates': info['updates'],
                          'snapshot_of': TASK_ID}, p)
            snaps[str(info['steps'])] = p.name
            out['learning_curve_snapshot'] = p.name
        out['buffer'] = len(buf)
        return out

    t0 = time.time()
    kw = dict(outfile=str(cdir / 'model.pt'), total_steps=total, rollout_steps=ROLLOUT, learning_rate=LR,
              seed=parent, gamma=GAMMA, log_path=str(cdir / 'train.jsonl'), policy_type='skill',
              skill_action_mask=True, entropy_coef=entropy, movement_mask=True, init=str(src), init_optimizer=True,
              critic_warmup=0, force_skill_none=True, game_seed_base=base, critic_warmup_extend=None,
              legacy_stale_mask_obs=False, mask_telemetry=True, grad_telemetry=True,
              aux_loss_fn=aux_with_norms(e17.aux_loss_factory(buf, rng), aux_norms, counter),
              after_update=after_update, policy_loss_coef=plc)
    torch_ppo.train(e17._cfg(a), **kw)
    e13.write_gz(cdir / 'steps.jsonl.gz', [{k: v for k, v in r.items() if k != 'mask'} for r in log])
    n = state['labelled_upto']
    sel = buf.G >= n_src
    np.savez_compressed(cdir / 'buffer_labels.npz', g=buf.G[sel] - n_src, final=buf.Y[sel],
                        teacher=np.array([log[int(g) - n_src]['teacher'] for g in buf.G[sel]], dtype=np.int64),
                        episode=np.array([log[int(g) - n_src]['ep'] for g in buf.G[sel]]),
                        step=np.array([log[int(g) - n_src]['k'] for g in buf.G[sel]]),
                        source_g_kept=buf.G[~sel])
    e13.write_gz(cdir / 'aux_grad_norms.jsonl.gz', aux_norms)
    cfg_rec = {k: v for k, v in kw.items() if k not in ('aux_loss_fn', 'after_update')}
    (cdir / 'arm_config.json').write_text(json.dumps(
        {'arm': arm, 'source': str(src.relative_to(ROOT)), 'source_sha256': START_SHA256[arm][parent],
         'source_ledger': SOURCE[arm][4], 'buffer_rebuild': bsum, 'train_call': cfg_rec}, indent=1, sort_keys=True) + '\n')
    (cdir / 'boundaries.json').write_text(json.dumps(
        {'records': state['records'], 'labelled_upto': n, 'decisions_logged': len(log), 'source_buffer_states': n_src,
         'learning_curve_snapshots': snaps, 'wall_s': round(time.time() - t0, 1)}, indent=1) + '\n')


# ------------------------------------------------------------------ pipeline check (before preregistration)
def cmd_pipecheck(a):
    """Re-evaluate both arms' starting 48500 checkpoints on dev seed 42152 through e17's unchanged eval child and
    compare trace + report with the committed evaluation (reproduction only)."""
    import subprocess
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = {'task': TASK_ID, 'check': 'pipeline: committed starting checkpoints re-evaluated on 42152', 'items': []}
    for arm in ARMS:
        sd = src_dir(arm, 48500)
        if e8.sha256(sd / 'model.pt') != START_SHA256[arm][48500]:
            sys.exit('sha mismatch')
        pre = out / f'{arm.lower()}_48500_42152'
        cmd = [sys.executable, str(HERE / 'e17_ppo_aux_oracle.py'), 'eval-episode', '--checkpoint', str(sd / 'model.pt'),
               '--seed', '42152', '--trace-out', f'{pre}.trace.jsonl.gz', '--report-out', f'{pre}.report.jsonl.gz'] \
            + e17._lib(a)
        rc = subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        new_t, old_t = read_gz(f'{pre}.trace.jsonl.gz'), read_gz(sd / 'eval_42152.trace.jsonl.gz')
        new_r, old_r = read_gz(f'{pre}.report.jsonl.gz')[0], read_gz(sd / 'eval_42152.report.jsonl.gz')[0]
        same_rows = sum(json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True) for x, y in zip(new_t, old_t))
        res['items'].append({'arm': arm, 'rc': rc, 'decisions': len(new_t), 'trace_rows_committed': len(old_t),
                             'trace_rows_identical': same_rows, 'alive_new': new_r['alive_frames'],
                             'alive_committed': old_r['alive_frames'],
                             'pass': rc == 0 and same_rows == len(new_t) == len(old_t)
                             and new_r['alive_frames'] == old_r['alive_frames']})
    res['pass'] = all(i['pass'] for i in res['items'])
    res['decisions'] = sum(i['decisions'] for i in res['items'])
    res['provenance'] = e8.provenance(a)
    (out / 'pipecheck.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'decisions')}))
    return 0 if res['pass'] else 1


# ------------------------------------------------------------------ orchestration
def cmd_run(a):
    if datetime.datetime.now(datetime.timezone.utc) < LAUNCH_NOT_BEFORE_UTC:
        sys.exit('M30 may not launch before 00:00 SGT 2026-12-01')
    out = pathlib.Path(a.out_dir)
    work = pathlib.Path(a.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    (out / 'logs').mkdir(parents=True, exist_ok=True)
    meta_path = out / 'jobs.json'
    prov = e13.provenance(a)
    prov['preregistration'] = PREREGISTRATION
    meta = {'provenance': prov, 'jobs': [], 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    sch = e13.Sched(a.nproc, meta, meta_path)
    me = [sys.executable, __file__]
    nt = e13._nothreads_env(a)

    def spent(c):
        d = out / c
        s = json.loads((d / 'arm_config.json').read_text())['buffer_rebuild']['decisions_replayed']
        s += read_jsonl(d / 'train.jsonl')[-1]['steps']
        for p in list(d.glob('eval_*.report.jsonl.gz')) + list(d.glob('maskoff/eval_*.report.jsonl.gz')) \
                + list(d.glob('lc/*/eval_*.report.jsonl.gz')):
            s += read_gz(p)[0]['frames']
        return s

    def after_train(arm, parent):
        c = cand(arm, parent)
        d = out / c

        def f():
            ck = str(d / 'model.pt')
            pending = {'n': len(EVAL_SEEDS)}

            def done_eval():
                pending['n'] -= 1
                if pending['n'] == 0:
                    tail()
            for s in EVAL_SEEDS:
                pre = d / f'eval_{s}'
                sch.add(f'eval_{c}_{s}', [sys.executable, str(HERE / 'e17_ppo_aux_oracle.py'), 'eval-episode',
                                          '--checkpoint', ck, '--seed', str(s), '--trace-out', f'{pre}.trace.jsonl.gz',
                                          '--report-out', f'{pre}.report.jsonl.gz'] + e17._lib(a),
                        cand=c, then=done_eval, out=f'{pre}.report.jsonl.gz')

            def tail():   # report-only blocks, budget-gated in this order: mask-off, learning curve, card
                blocks = {'n': 0}

                def maybe_card():
                    blocks['n'] -= 1
                    if blocks['n'] == 0:
                        card(c)
                if worst_case(spent(c), 'maskoff') <= BUDGET:
                    (d / 'maskoff').mkdir(exist_ok=True)
                    for s in MASKOFF_SEEDS:
                        pre = d / 'maskoff' / f'eval_{s}'
                        blocks['n'] += 1
                        sch.add(f'maskoff_{c}_{s}', [sys.executable, str(HERE / 'e19_aux_only.py'), 'eval-maskoff',
                                                     '--checkpoint', ck, '--seed', str(s), '--trace-out',
                                                     f'{pre}.trace.jsonl.gz', '--report-out',
                                                     f'{pre}.report.jsonl.gz'] + e17._lib(a),
                                cand=c, then=maybe_card, out=f'{pre}.report.jsonl.gz')
                if worst_case(spent(c) + len(MASKOFF_SEEDS) * MAX_EPISODE, 'lc') <= BUDGET:
                    for st in LC_STEPS:
                        (d / 'lc' / str(st)).mkdir(parents=True, exist_ok=True)
                        for s in LC_SEEDS:
                            pre = d / 'lc' / str(st) / f'eval_{s}'
                            blocks['n'] += 1
                            sch.add(f'lc_{c}_{st}_{s}', [sys.executable, str(HERE / 'e17_ppo_aux_oracle.py'),
                                                         'eval-episode', '--checkpoint', str(d / f'lc_{st}.pt'),
                                                         '--seed', str(s), '--trace-out', f'{pre}.trace.jsonl.gz',
                                                         '--report-out', f'{pre}.report.jsonl.gz'] + e17._lib(a),
                                    cand=c, then=maybe_card, out=f'{pre}.report.jsonl.gz')
                if blocks['n'] == 0:
                    card(c)
        return f

    def card(c):   # e19/e17 card(): uniform 100-state oracle sample of the continuation's labelled states
        d = out / c
        cd = d / 'card_sample'
        cd.mkdir(exist_ok=True)
        log = read_gz(d / 'steps.jsonl.gz')
        n = json.loads((d / 'boundaries.json').read_text())['labelled_upto']
        sample = e13.card_sample([log[:n]])
        by = {}
        for _, ep, k in sample:
            by.setdefault(ep, []).append(k)
        bound = {'spent_actual': spent(c), 'card_replay': sum(max(ks) + 1 for ks in by.values()),
                 'card_lookahead_cap': len(sample) * 18 * e13.ol.HORIZON, 'budget': BUDGET}
        bound['total'] = bound['spent_actual'] + bound['card_replay'] + bound['card_lookahead_cap']
        if bound['total'] > BUDGET:
            (cd / 'card_skipped.json').write_text(json.dumps(bound, indent=1, sort_keys=True) + '\n')
            return
        (cd / 'sample.json').write_text(json.dumps(sample))
        for ep, ks in sorted(by.items()):
            rows = [r for r in log if r['ep'] == ep]
            rp = cd / f'{ep}.replay.jsonl.gz'
            e13.write_gz(rp, [{'k': r['k'], 'move': r['move'], 'digest_after': r['digest_after'],
                               'teacher': r['teacher']} for r in rows[:max(ks) + 1]])
            (cd / f'{ep}.targets.json').write_text(json.dumps({str(k): list(range(18)) for k in ks}))
            sch.add(f'card_{c}_{ep}', [sys.executable, str(HERE / 'e13_oracle_relabel.py'), 'label', '--seed', str(ep),
                                       '--replay', str(rp), '--targets', str(cd / f'{ep}.targets.json'),
                                       '--out', str(cd / f'{ep}.labels.jsonl.gz')] + e17._lib(a),
                    cand=c, env=nt, out=str(cd / f'{ep}.labels.jsonl.gz'))

    def after_rebuild(arm, parent):
        c = cand(arm, parent)

        def f():
            sch.add(f'train_{c}', me + ['train', '--arm', arm, '--parent', str(parent), '--out-dir', str(out / c),
                                        '--buffer', str(work / c)] + e17._lib(a),
                    cand=c, then=after_train(arm, parent), out=str(out / c / 'boundaries.json'))
        return f

    for arm in ARMS:
        for parent in PARENTS:
            c = cand(arm, parent)
            sch.add(f'rebuild_{c}', me + ['rebuild-buffer', '--arm', arm, '--parent', str(parent), '--out',
                                          str(work / c), '--summary-out', str(work / c) + '.summary.json'] + e17._lib(a),
                    cand=c, then=after_rebuild(arm, parent), out=str(work / c) + '.summary.json')
    sch.loop()
    meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    meta_path.write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    return finalize(out)


# ------------------------------------------------------------------ aggregation (pure)
def _eval_block(d, seeds, mask=True):
    reps, rows = [], []
    for s in seeds:
        rp = d / f'eval_{s}.report.jsonl.gz'
        if not rp.exists():
            return None, None
        rep = read_gz(rp)[0]
        tr = [e12.expand_row(r) for r in read_gz(d / f'eval_{s}.trace.jsonl.gz')]
        if len(tr) != rep['frames']:
            raise ValueError(f'{d} {s}: trace/report length mismatch')
        reps.append(rep)
        rows += tr
    return reps, rows


def aggregate(out):
    import numpy as np
    out = pathlib.Path(out)
    jobs = json.loads((out / 'jobs.json').read_text())
    teacher_ref = json.loads((ROOT / e17.TEACHER_FILE).read_text())['arms'][e17.TEACHER_ARM]['per_seed_alive_frames']
    res = {'schema': 'e21_budget_scaling_v1', 'brief_task': TASK_ID, 'preregistration': PREREGISTRATION,
           'spec': {'ppo_decisions': PPO_DECISIONS, 'phases': N_PHASES, 'phase': PHASE, 'eval_seeds': EVAL_SEEDS,
                    'maskoff_seeds': MASKOFF_SEEDS, 'lc_seeds': LC_SEEDS, 'lc_steps': list(LC_STEPS),
                    'budget_per_candidate': BUDGET, 'arms': {k: {'source_ledger': v[4], 'entropy': v[2],
                                                                 'policy_loss_coef': v[3]} for k, v in SOURCE.items()}},
           'start_means': {arm: {str(p): v for p, v in m.items()} for arm, m in START_MEANS.items()},
           'sealed_final_seeds_used': 0, 'candidates': {},
           'failed_jobs': [j for j in jobs['jobs'] if j.get('rc') not in (0, None)]}
    verdicts, evid = {}, {}
    for arm in ARMS:
        sres = json.loads((SOURCE[arm][0] / 'result.json').read_text())
        complete = not [j for j in res['failed_jobs'] if j.get('cand', '').startswith(f'cont_{arm.lower()}_')]
        cont = {}
        for parent in PARENTS:
            sc = sres['candidates'][SOURCE[arm][1].format(parent)]
            if sc['mean_alive'] != START_MEANS[arm][parent]:
                raise ValueError('committed starting mean differs from the preregistered value')
            c = cand(arm, parent)
            d = out / c
            ent = {'arm': arm, 'parent': parent}
            if not (d / 'boundaries.json').exists() or not (d / 'model.pt').exists():
                complete = False
                res['candidates'][c] = dict(ent, status='incomplete')
                continue
            rows_t = read_jsonl(d / 'train.jsonl')
            bjs = json.loads((d / 'boundaries.json').read_text())
            ac = json.loads((d / 'arm_config.json').read_text())
            log = read_gz(d / 'steps.jsonl.gz')
            ent['arm_config'] = ac
            ent['training'] = e17._train_summary(rows_t)
            ent['label_boundaries'] = bjs['records']
            ent['model_sha256'] = e8.sha256(d / 'model.pt')
            ent['qa9'] = qa9_summary(rows_t, read_gz(d / 'aux_grad_norms.jsonl.gz'))
            ent['training_seeds'] = sorted({r['ep'] for r in log})
            if set(ent['training_seeds']) & FORBIDDEN:
                raise ValueError('forbidden training seed')
            reps, rows = _eval_block(d, EVAL_SEEDS)
            if reps is None:
                complete = False
            else:
                sps = {x['seed']: x for x in sc['per_seed']}
                ent['per_seed'] = [{'seed': s, 'alive': r['alive_frames'], 'deaths': r['deaths'],
                                    'start': sps[s]['alive'], 'beyond_teacher': r['alive_frames'] > teacher_ref[s - 42152]}
                                   for s, r in zip(EVAL_SEEDS, reps)]
                ent['mean_alive'] = mean(r['alive_frames'] for r in reps)
                ent['bombs_used'] = sum(r['bombs_used'] for r in reps)
                ent['clears'] = sum(bool(r['cleared']) for r in reps)
                ent['timeouts_10k_not_clears'] = sum(bool(r['truncated'] and not r['cleared']) for r in reps)
                ent['beyond_teacher_count'] = sum(p['beyond_teacher'] for p in ent['per_seed'])
                ent['seeds_improved_vs_start'] = sum(p['alive'] > p['start'] for p in ent['per_seed'])
                mi = [r for r in rows if r.get('mask_intervened') is not None]
                ent['mask_intervention'] = {'decisions': len(mi), 'intervened': sum(bool(r['mask_intervened']) for r in mi)}
                audit = survival_dodge_audit.analyze(rows)['metrics']
                ent['audit_v2'] = {k: audit[k] for k in ('hit_transitions', 'fatal_outward_command_decisions',
                                                         'fraction_vulnerable_steps_command_outward')}
                fz = idle_audit.analyze_v2(rows, movement_mask=True)
                ent['freeze_v2_report_only'] = {k: fz[k] for k in ('stay_rate', 'unjustified_stay_rate', 'jitter_rate')}
                ent['freeze_v2_report_only'].update(gate=fz['freeze_v2']['gate'], reasons=fz['freeze_v2']['reasons'])
                ent['m2_agreement'] = e12.agreement_summary(e12.steps_from_trace(rows))
                cont[parent] = ent['mean_alive']
                ent['change_vs_start'] = (ent['mean_alive'] - START_MEANS[arm][parent]) / START_MEANS[arm][parent]
            ent['maskoff_report_only'] = e19._maskoff_block(d / 'maskoff') if (d / 'maskoff').exists() else None
            lc = {}
            for st in LC_STEPS:
                r2, _ = _eval_block(d / 'lc' / str(st), LC_SEEDS) if (d / 'lc' / str(st)).exists() else (None, None)
                lc[str(st)] = None if r2 is None else {'per_seed': [r['alive_frames'] for r in r2],
                                                        'mean_alive': mean(r['alive_frames'] for r in r2)}
            lc['start'] = {'per_seed': [next(x['alive'] for x in sc['per_seed'] if x['seed'] == s) for s in LC_SEEDS]}
            lc['start']['mean_alive'] = mean(lc['start']['per_seed'])
            if reps is not None:
                lc['final'] = {'per_seed': [r['alive_frames'] for r in reps[:len(LC_SEEDS)]]}
                lc['final']['mean_alive'] = mean(lc['final']['per_seed'])
            ent['learning_curve_report_only'] = lc
            n = bjs['labelled_upto']
            # aggregation fix after the native run (disclosed in the result limits): the 200k FIFO cap removed the
            # oldest continuation states from the final buffer, but the card sample is drawn over all n labelled
            # states; a dropped state carried its E2 teacher label (E21 never relabels; final == teacher on every
            # kept state, asserted here), so that label is used for it.
            bl_chk = np.load(d / 'buffer_labels.npz')
            if not np.array_equal(bl_chk['final'], bl_chk['teacher']):
                raise ValueError('E21 buffer final labels differ from teacher labels')
            card, card_dec = e17._card(out, c, 'TEACHER', parent, log, n, bjs['records'],
                                       label_of_dropped=lambda g: int(log[g]['teacher']))
            if card:
                card.update({'name': f'{c}_continuation_aux_labels', 'task': TASK_ID, 'arm': arm,
                             'source_checkpoint_sha256': START_SHA256[arm][parent],
                             'source_policy': f'{c}: continued {SOURCE[arm][1].format(parent)} ({SOURCE[arm][4]}), '
                                              'stochastic training rollouts, wall mask on',
                             'scope': 'states labelled during this continuation only; the aux buffer also held the '
                                      'starting run\'s states (their card is in the starting evidence dir)'})
                (d / 'DATASET_CARD.json').write_text(json.dumps(card, indent=1, sort_keys=True) + '\n')
                ent['dataset_card'] = f'{c}/DATASET_CARD.json'
            mo = ent['maskoff_report_only']
            dec = {'buffer_replay': ac['buffer_rebuild']['decisions_replayed'], 'train': ent['training']['decisions'],
                   'eval': sum(r['frames'] for r in reps) if reps else 0, 'maskoff_eval': mo['frames'] if mo else 0,
                   'learning_curve_eval': 0, 'dataset_card_sample': card_dec}
            for st in LC_STEPS:
                r2, _ = _eval_block(d / 'lc' / str(st), LC_SEEDS) if (d / 'lc' / str(st)).exists() else (None, None)
                dec['learning_curve_eval'] += sum(r['frames'] for r in r2) if r2 else 0
            dec['total'] = sum(dec.values())
            dec['budget'] = BUDGET
            if dec['total'] > BUDGET:
                complete = False
            ent['decisions'] = dec
            res['candidates'][c] = ent
        v, ev = verdict(cont, START_MEANS[arm], complete)
        ev['qa9_per_arm'] = {k: mean(res['candidates'][cand(arm, p)]['qa9'][k] for p in PARENTS
                                     if cand(arm, p) in res['candidates'] and 'qa9' in res['candidates'][cand(arm, p)]
                                     and res['candidates'][cand(arm, p)]['qa9'][k] is not None)
                             for k in ('clip_factor_median', 'aux_grad_norm_median', 'effective_aux_step_median')}
        ev['qa9_per_arm']['note'] = 'mean over the arm\'s candidates of each candidate\'s median'
        verdicts[f'H30-{arm}'], evid[f'H30-{arm}'] = v, ev
    res['verdict'], res['verdict_evidence'] = verdicts, evid
    tot = {c: e['decisions']['total'] for c, e in res['candidates'].items() if 'decisions' in e}
    res['decisions'] = {'per_candidate': tot, 'total': sum(tot.values()),
                        'max_per_candidate': max(tot.values()) if tot else None}
    return res


def finalize(out):
    out = pathlib.Path(out)
    res = aggregate(out)
    (out / 'result.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    e8.write_manifest(out)
    print(json.dumps({'verdict': res['verdict'], 'evidence': res['verdict_evidence'], 'decisions': res['decisions']},
                     indent=1))
    return 0


def recompute(a):
    out = pathlib.Path(a.evidence_dir)
    bad = [n for dg, n in (l.split('  ', 1) for l in (out / 'SHA256SUMS').read_text().splitlines())
           if e8.sha256(out / n) != dg]
    cards = {p: p.read_text() for p in out.glob('*/DATASET_CARD.json')}
    again = aggregate(out)
    stored = json.loads((out / 'result.json').read_text())
    same = json.dumps(again, sort_keys=True) == json.dumps(stored, sort_keys=True)
    same_cards = all(p.read_text() == t for p, t in cards.items())
    print(json.dumps({'manifest_mismatches': bad, 'result_reproduced': same, 'cards_reproduced': same_cards,
                      'verdict': again['verdict']}, indent=2))
    return 0 if (same and same_cards and not bad) else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)

    def lib(s):
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path')
    s = sub.add_parser('pipecheck'); lib(s); s.add_argument('--out-dir', required=True)
    s = sub.add_parser('rebuild-buffer'); lib(s)
    s.add_argument('--arm', choices=ARMS, required=True); s.add_argument('--parent', type=int, choices=PARENTS, required=True)
    s.add_argument('--out', required=True); s.add_argument('--summary-out', required=True)
    s.add_argument('--limit', type=int, help='engineering check only: replay the first N logged decisions')
    s = sub.add_parser('train'); lib(s)
    s.add_argument('--arm', choices=ARMS, required=True); s.add_argument('--parent', type=int, choices=PARENTS, required=True)
    s.add_argument('--out-dir', required=True); s.add_argument('--buffer', required=True)
    s.add_argument('--smoke-steps', type=int, help='engineering check only (game seeds 47900+)')
    s.add_argument('--smoke-phase', type=int, default=1024)
    s = sub.add_parser('run'); lib(s); s.add_argument('--out-dir', required=True); s.add_argument('--work-dir', required=True)
    s.add_argument('--nothreads-shim', required=True); s.add_argument('--nproc', type=int, default=os.cpu_count() or 1)
    for name in ('recompute', 'finalize'):
        sub.add_parser(name).add_argument('evidence_dir')
    a = p.parse_args(argv)
    return {'pipecheck': cmd_pipecheck, 'rebuild-buffer': cmd_rebuild_buffer, 'train': cmd_train, 'run': cmd_run,
            'finalize': lambda x: finalize(x.evidence_dir), 'recompute': recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
