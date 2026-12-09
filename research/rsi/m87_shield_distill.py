#!/usr/bin/env python3
"""M87 (G6 LONG, lane B): distil M81's test-time TTI shield into the policy.

Brief claude/taisei-rsi-worker-brief-20261209-g.md task M87 (rank 4, lane B queued after M86; supervisor Cycle 52).
H87: PPO rollouts executed through the shield, with the shield's action as the aux label on overridden decisions,
move the shield's survival gain into the policy (shield-free at test time).

THIN WRAPPER over research/rsi/m75_scale_ppo.py (sha256 pinned, M75_SHA256) and through it the pinned M68 / M67 / M61
phase process (the M75 recipe = M68 CONTROL anchored PPO: lr 1e-4 with the saved Adam restored, gamma .999, GAE .95,
entropy .01, aux CE lambda 1, aux batch 64, FIFO 200k, labels v3.1 (Stage 3) / v3-m3 (Stage 1), phases alternating
Stage 3 Easy (even index) / Stage 1 Normal (odd index), wall mask on, skills NONE). Lane A's files are read only.
  * Parent (both arms): M75's committed index-47 checkpoints m75_arm_of_<p>/cp2_model_phase47.pt (model + Adam;
    sha256 = cp2_state_phase47.json). FIFO window at index 48 restored exactly as M75 CP3 does: phase<i>.Y.npy of
    indices 0..39 from M75's committed labels (sizes only), X / M / Y of the window indices 40..47 by digest-checked
    replay of M75's committed steps logs (m75 `restore --source m75`, every per-step digest equal, fail closed).
  * Indices 48..71 (24 phases) per arm and lineage, the M75 phase child unchanged except:
      - rollout seeds: lane-B blocks 119500-119599 (48500), 119600-119699 (48600), 119700-119799 (48700), episode
        counter restarted at 0 (the index-47 state is rewritten with next_episode_index 0); the same seeds in both arms;
      - torch seed of index j: 100 p + j + 8,700,000 (both arms);
      - ARM only: every rollout movement action passes through the shield: the movement action sampled from the
        policy's masked distribution is the shield's `chosen` action, the shield rule is research/rsi/tti_shield.py
        unchanged (sha256 pinned; h* = 30; x = the exact input vector of the policy's forward pass for this decision,
        masked logits = the distribution's logits), and when it overrides, the executed action is the shield's action,
        PPO stores that action with its log-probability under the policy's distribution (standard post-posed shield
        update), and the decision's aux label is the shield's action; every other label is unchanged (v3.1 / v3-m3).
        The sampled action is always drawn first (same RNG consumption as CONTROL).
      - CONTROL: recipe unchanged.
  * Validation (policy only, no shield; M75's validation child = m54 episode child + M56 difficulty observer,
    deterministic argmax, mask on, skills NONE): Stage 3 Easy 10k 119200-119207, Stage 1 Normal 20k 119300-119307,
    Stage 1 Easy guard 20k 119400-119403; val score = S3 mean + 1,000 x Normal clears (M75 rule).
Checkpoints (brief, verbatim):
  CP1 (<= 6M) val, policy only, both arms: PASS iff ARM arm-mean val score >= 1.05 x CONTROL; >= 2/3 lineages improve;
      ARM S3 val >= 0.80 x index-47 val per lineage; Easy guard >= 10/12; Bombs 0.
  CP2 (<= 3M) dev 42152-42167, policy only, both arms: Stage 3 Easy 20k + Normal 20k + Easy 20k guard. SUPPORTED iff
      ARM dev S3 arm-mean 20k value >= 1.05 x CONTROL AND ARM Normal dev clears >= CONTROL AND ARM Easy >= 46/48.
      FALSIFIED: CP1 FAIL or CP2 S3 ratio < 1.00. (CP2 is coded only after an unambiguous CP1 pass.)
Readings fixed in the preregistration: index-47 val = M75's committed CP2 Stage 3 val mean S on V per lineage
(8,167.25 / 6,919.875 / 8,408.625; cp2/cp2.json); "improve" = ARM val score > CONTROL val score; Easy guard = ARM's 12
Easy val episodes; Bombs 0 over all val episodes of both arms.
Execution: GitHub-hosted runners (M80 fan-out, per-vendor F0'): one job per lineage running BOTH arms (same CPU, CPU
recorded), each chain atomic in its job; outputs committed back and collected locally with manifests.

Modes: phase / restore / val-episode (children), m87-cp1 (runner entry), collect / cp1-compute / recompute.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import sys
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

TASK_ID, EXPERIMENT = 'M87', 'E36distill'
PREREG_MARK = 'M87 preregistration'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm87_shield_distill_20261210'
M75_SHA256 = '934813a30c94c715c949ab7ea65b317cc44a805ef41ce26081f55eb9be54fa72'   # m75_scale_ppo.py at base 57d3933c (lane A's file, read only)
TTI_SHIELD_SHA256 = '1ceaa6d46690fd9d2448f484c836268509b892a1388c30b9eafadb419f055ccd'
PARENTS = [48500, 48600, 48700]
ARMS = ('ctrl', 'shield')
START, LO, HI = 47, 48, 71
H_STAR = 30
BLOCK87 = {48500: 119500, 48600: 119600, 48700: 119700}
BLOCK_WIDTH87 = 100
VAL87 = {'s3e': (3, 1, list(range(119200, 119208))),
         's1n': (1, 2, list(range(119300, 119308))),
         's1e': (1, 1, list(range(119400, 119404)))}
LANE_B = (110000, 119999)
TORCH_SEED_OFFSET87 = 8_700_000
INDEX47_S3_VAL = {48500: Fraction(816725, 100), 48600: Fraction(6919875, 1000), 48700: Fraction(8408625, 1000)}
CP1_RATIO, COLLAPSE, EASY_MIN, MIN_IMPROVED = Fraction(105, 100), Fraction(80, 100), 10, 2
UNAMBIGUOUS_REL = Fraction(2, 100)
JOB_HARD_STOP = 2_050_000     # restore 200,704 + train 2 x 24 x 25,088 + val 2 x 320,360 = 2,045,648
CP1_HARD_STOP = 3 * JOB_HARD_STOP
M87_BUDGET = 9_000_000
JOB_WALL_S = 4.9 * 3600
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def cand(p, arm):
    return f'm87_{arm}_of_{p}'


# ------------------------------------------------------------------ pure rules
def val_score(s3_mean, normal_clears):
    return Fraction(s3_mean) + 1000 * int(normal_clears)


def cp1_rule(vals):
    """vals: {p: {'ctrl': {'score', 's3_mean', 'e_clears', 'bombs'}, 'shield': {...}}} (Fractions / ints)."""
    sc = {a: sum(Fraction(vals[p][a]['score']) for p in PARENTS) / len(PARENTS) for a in ARMS}
    ratio = {p: Fraction(vals[p]['shield']['score']) / Fraction(vals[p]['ctrl']['score']) for p in PARENTS}
    improved = sum(1 for p in PARENTS if Fraction(vals[p]['shield']['score']) > Fraction(vals[p]['ctrl']['score']))
    floors = {p: COLLAPSE * INDEX47_S3_VAL[p] for p in PARENTS}
    easy = sum(int(vals[p]['shield']['e_clears']) for p in PARENTS)
    bombs = sum(int(vals[p][a]['bombs']) for p in PARENTS for a in ARMS)
    c = {'arm_ratio': sc['shield'] >= CP1_RATIO * sc['ctrl'], 'improved': improved >= MIN_IMPROVED,
         'no_collapse': all(Fraction(vals[p]['shield']['s3_mean']) >= floors[p] for p in PARENTS),
         'easy_guard': easy >= EASY_MIN, 'bombs': bombs == 0}
    un = {'arm_ratio': sc['shield'] > CP1_RATIO * sc['ctrl'] * (1 + UNAMBIGUOUS_REL),
          'improved': improved >= MIN_IMPROVED + 1,
          'no_collapse': all(Fraction(vals[p]['shield']['s3_mean']) > floors[p] * (1 + UNAMBIGUOUS_REL) for p in PARENTS),
          'easy_guard': easy >= EASY_MIN + 1, 'bombs': bombs == 0}
    ok = all(c.values())
    return {'conditions': c, 'pass': bool(ok), 'unambiguous_by_condition': un,
            'unambiguous_pass': bool(ok and all(un.values())), 'arm_mean_score': sc,
            'arm_ratio': sc['shield'] / sc['ctrl'], 'lineage_ratio': ratio, 'improved': improved,
            'collapse_floors': floors, 'easy_clears': easy, 'bombs': bombs}


def check_rollout_rows(steps, rows):
    """ARM phase consistency (fail closed): steps log rows (m61) vs shield rows [chosen, executed, over, t_chosen]:
    same length, executed == the step's move, an overridden decision's v31 label == the shield action."""
    if len(steps) != len(rows):
        return {'ok': False, 'reason': f'length {len(steps)} != {len(rows)}'}
    bad_move = sum(1 for s, r in zip(steps, rows) if int(s['move']) != int(r[1]))
    bad_label = sum(1 for s, r in zip(steps, rows) if r[2] and int(s['v31']) != int(r[1]))
    return {'ok': bad_move == 0 and bad_label == 0, 'move_mismatch': bad_move, 'label_mismatch': bad_label,
            'decisions': len(rows), 'overrides': sum(int(r[2]) for r in rows),
            'alive_overrides': sum(1 for s, r in zip(steps, rows) if r[2] and s['alive'])}


def prereg_id():
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            e = json.loads(line)
            if e.get('kind') == 'experiment_plan' and PREREG_MARK in json.dumps(e) and TASK_ID in e.get('intervention', ''):
                return e['event_id']
    return None


# ------------------------------------------------------------------ wiring (children)
def m75mod():
    import m75_scale_ppo as m75
    if M75_SHA256 and sha256(HERE / 'm75_scale_ppo.py') != M75_SHA256:
        raise SystemExit('m75_scale_ppo.py differs from the pinned M75 driver (sha256)')
    if sha256(HERE / 'tti_shield.py') != TTI_SHIELD_SHA256:
        raise SystemExit('tti_shield.py changed (sha256 pin)')
    return m75


def apply87():
    """m75.apply() (M68 CONTROL recipe, pins), then M87's seeds / torch-seed offset / names / validation set, and all
    children re-entering through this driver."""
    m75 = m75mod()
    m75.apply()
    m61, m67 = m75.m61, m75.m67
    m61.BLOCK = dict(BLOCK87)
    m61.BLOCK_WIDTH = BLOCK_WIDTH87
    m61.FORBIDDEN_RANGES = list(m61.FORBIDDEN_RANGES) + [(119200, 119499)]
    m67.TORCH_SEED_OFFSET = TORCH_SEED_OFFSET87
    m61.PREREGISTRATION, m61.TASK_ID, m61.EXPERIMENT = prereg_id(), TASK_ID, EXPERIMENT
    m61.ME = list(ME)
    m61.HARD_STOP_TOTAL = M87_BUDGET
    m75.VAL = VAL87
    m75.ME = list(ME)
    for lo, hi in (m61.block_of(p) for p in PARENTS):
        if not (LANE_B[0] <= lo and hi <= LANE_B[1]):
            raise SystemExit('M87 rollout block outside lane B')
    m61.seed_audit()
    return m75


class _Shield:
    x = None            # the input vector of the last batch-1 policy forward (the decision forward)
    fwd = 0
    used_fwd = -1
    pending = None      # (over, executed) of the current decision, consumed by the label wrapper
    rows = []


def install_shield(cdir, j):
    """ARM rollout patch inside one phase process (see the module docstring)."""
    import torch
    import tti_shield
    import m61_stage3_ppo as m61
    import m67_v4_demo_ppo as m67
    from native_rl import torch_ppo

    def hook(mod, inp, out):
        if isinstance(out, tuple) and len(out) == 3 and out[0].dim() == 2 and out[0].shape == (1, 18) \
                and inp and inp[0].dim() == 2 and inp[0].shape[0] == 1:
            _Shield.x = inp[0].detach()[0].tolist()
            _Shield.fwd += 1
    torch.nn.modules.module.register_module_forward_hook(hook)
    base = torch_ppo.Categorical

    class ShieldCategorical(base):
        def sample(self, sample_shape=torch.Size()):
            a = super().sample(sample_shape)
            if tuple(self.logits.shape) != (1, 18):
                return a
            if _Shield.fwd == _Shield.used_fwd or _Shield.x is None:
                raise RuntimeError('shield: no fresh policy forward for this decision (fail closed)')
            _Shield.used_fwd = _Shield.fwd
            if _Shield.pending is not None:
                raise RuntimeError('shield: previous decision not consumed by the label wrapper (fail closed)')
            lg = self.logits[0].tolist()
            chosen = int(a.item())
            act, over, info = tti_shield.shield_action(_Shield.x, lg, chosen, H_STAR)
            _Shield.pending = (bool(over), int(act))
            _Shield.rows.append([chosen, int(act), int(over), info.get('t_chosen')])
            return torch.as_tensor([int(act)], dtype=a.dtype) if over else a
    torch_ppo.Categorical = ShieldCategorical
    orig = m61.teacher_label

    def teacher_label(env, obs, stage):
        a31, s31, a3, n_nm, n_ov = orig(env, obs, stage)
        if _Shield.pending is None:
            raise RuntimeError('shield: env step without a shielded decision (fail closed)')
        over, act = _Shield.pending
        _Shield.pending = None
        return (act if over else a31), s31, a3, n_nm, n_ov
    m61.teacher_label = teacher_label

    def finish():
        import m57_death_anatomy as m57
        steps = m57.read_gz(pathlib.Path(cdir) / 'steps' / f'phase{j}.steps.jsonl.gz')
        chk = check_rollout_rows(steps, _Shield.rows)
        d = pathlib.Path(cdir) / 'shield'
        d.mkdir(parents=True, exist_ok=True)
        m57.write_gz(d / f'phase{j}.rows.jsonl.gz', _Shield.rows)
        alive = sum(1 for s in steps if s['alive'])
        (d / f'phase{j}.json').write_text(json.dumps(dict(chk, phase=j, alive_decisions=alive, h=H_STAR,
                                                          override_rate_alive=(chk.get('alive_overrides', 0) / alive
                                                                               if alive else None)),
                                                     sort_keys=True) + '\n')
        if not chk['ok']:
            work = None
            for k, v in enumerate(sys.argv):
                if v == '--work-dir':
                    work = pathlib.Path(sys.argv[k + 1])
            if work is not None:
                (work / f'state_phase{j}.json').unlink(missing_ok=True)   # the chain sees a failed phase
    m67.EXIT_HOOKS.append(finish)


def widen_request_block(m75, cdir, j):
    """CP1 attempt-1 infrastructure fix (orchestration only): torch_ppo.train accepts a game_seed_block only if the
    REQUESTED seed cycle base + k mod 1000 fits inside it (width >= 1000). In the m61 phase process those requested
    values are never played: m61's SpyEnv checks each request (== base + n mod 1000) and resets the native game with
    the real seed episode_seed(block, offset + n) inside the lineage's 100-seed block (fail closed outside it). So the
    lineage block is passed to torch_ppo widened to (lo, lo + 999) for its request check only; every played seed stays
    in 119500-119599 / 119600-119699 / 119700-119799 (enforced by SpyEnv; recorded per phase in game_seeds)."""
    from native_rl import torch_ppo
    m61 = m75.m61
    orig = torch_ppo.train

    def train(cfg, **kw):
        gb = kw.get('game_seed_block')
        if gb is not None:
            lo, hi = int(gb[0]), int(gb[1])
            if (lo, hi) not in [m61.block_of(p) for p in PARENTS] or int(kw.get('game_seed_base')) != lo:
                raise RuntimeError('unexpected training block (fail closed)')
            kw['game_seed_block'] = (lo, lo + 999)
            d = pathlib.Path(cdir) / 'm87_seed_request'
            d.mkdir(parents=True, exist_ok=True)
            (d / f'phase{j}.json').write_text(json.dumps({'phase': j, 'played_block': [lo, hi],
                                                         'torch_request_block': [lo, lo + 999]}) + '\n')
        return orig(cfg, **kw)
    torch_ppo.train = train


def cmd_phase(argv):
    argv = list(argv)
    if prereg_id() is None and '--smoke-stage' not in argv:
        sys.exit('M87 training phases need the M87 preregistration in the ledger')
    k = argv.index('--arm')
    arm = argv[k + 1]
    del argv[k:k + 2]
    if arm not in ARMS:
        sys.exit('--arm ctrl|shield')
    m75 = apply87()
    j = int(argv[argv.index('--phase') + 1])
    if not LO <= j <= HI and '--smoke-stage' not in argv:
        sys.exit('M87 trains indices 48-71 only')
    widen_request_block(m75, argv[argv.index('--cdir') + 1], j)
    if arm == 'shield':
        install_shield(argv[argv.index('--cdir') + 1], j)
    return m75.cmd_phase_child(argv)


def cmd_val_episode(argv):
    m75 = m75mod()
    m75.VAL = VAL87
    a = argv[argv.index('--seed') + 1]
    if not any(int(a) in s for _, _, s in VAL87.values()):
        sys.exit('M87 validation seeds only')
    return m75.main(argv)


# ------------------------------------------------------------------ runner entry: one lineage, both arms
def prepare(a, R, bud, p, rec):
    """FIFO window at index 48 (committed labels for sizes, digest-checked replay of M75's committed steps logs of the
    window indices into a shared dir) and one work dir per arm at index 47 (episode counter restarted at 0)."""
    import numpy as np
    m75 = m75mod()
    m61 = m75.m61
    work0 = pathlib.Path(a.work_dir)
    # (1) FIFO window at index 48: committed labels for sizes, digest-checked replay of the window (M75 resume path)
    src = m75.OUT_DIR / m75.cand(p)
    st47 = json.loads((src / 'cp2_state_phase47.json').read_text())
    if st47['phase'] != START or sha256(src / 'cp2_model_phase47.pt') != st47['model_sha256']:
        sys.exit('index-47 model / state mismatch')
    sizes = []
    for i in range(START + 1):
        lab = np.load(m75.phase_labels_file(p, i))['v31'].astype(np.int64)
        sizes.append(len(lab))
    win = m75.window_indices(sizes)
    if not m75.m54_droppable(sizes):
        sys.exit('window holds M54 states')
    shared = work0 / f'window_{p}'
    shared.mkdir(parents=True, exist_ok=True)
    todo = [i for i in win if not (shared / f'phase{i}.summary.json').exists()]
    m75._threads([(R.job, (bud, f'resume_{p}_phase{i}', m61.PHASE,
                           list(m75.ME[:1]) + [str(HERE / 'm75_scale_ppo.py'), 'restore', '--library', a.library,
                                                '--resource-path', a.resource_path, '--parent', str(p), '--phase',
                                                str(i), '--source', 'm75', '--out', str(shared / f'phase{i}')],
                           str(shared / f'resume_phase{i}.log'), 1)) for i in todo])
    sums = {str(i): json.loads((shared / f'phase{i}.summary.json').read_text()) for i in win
            if (shared / f'phase{i}.summary.json').exists()}
    rec['window'] = {'indices': win, 'summaries': sums,
                     'ok': len(sums) == len(win) and all(s['digest_mismatches'] == 0 for s in sums.values())}
    if not rec['window']['ok']:
        return False
    # (2) two work dirs at index 47 (episode counter restarted in the new block)
    for arm in ARMS:
        w = work0 / cand(p, arm)
        w.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / 'cp2_model_phase47.pt', w / 'model_phase47.pt')
        (w / 'state_phase47.json').write_text(json.dumps({'model_sha256': st47['model_sha256'],
                                                          'next_episode_index': 0, 'phase': START}, indent=1) + '\n')
        for i in range(START + 1):
            if i in win:
                for suf in ('X.npy', 'M.npy', 'Y.npy', 'summary.json'):
                    q = w / f'phase{i}.{suf}'
                    if not q.exists():
                        os.link(shared / f'phase{i}.{suf}', q)
            elif not (w / f'phase{i}.Y.npy').exists():
                np.save(w / f'phase{i}.Y.npy', np.load(m75.phase_labels_file(p, i))['v31'].astype(np.int64))
    return True


def cmd_runner_cp1(a):
    import numpy as np
    if prereg_id() is None:
        sys.exit('M87 CP1 needs the M87 preregistration in the ledger')
    m75 = apply87()
    m61, m67 = m75.m61, m75.m67
    p = int(a.parent)
    out, work0 = pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    t0 = time.time()
    rec = {'task': TASK_ID, 'checkpoint': 'CP1', 'parent': p, 'cpu': m75.cpu_record(), 'starts_utc':
           time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    bud = m67.Budget(out / 'cp1' / f'budget_{p}.json', 0, JOB_HARD_STOP)
    (out / 'cp1').mkdir(parents=True, exist_ok=True)
    bud.write()
    R = m75.Run(a)
    if not prepare(a, R, bud, p, rec):
        (out / 'cp1' / f'runner_{p}.json').write_text(json.dumps(rec, indent=1, default=str) + '\n')
        sys.exit('window restore failed')
    # (3) chains (both arms in parallel), then validation of both index-71 models
    res = {}

    def chain(arm):
        w, cdir = work0 / cand(p, arm), out / cand(p, arm)
        cdir.mkdir(parents=True, exist_ok=True)
        last = START
        for j in range(LO, HI + 1):
            if time.time() - t0 > a.wall_limit_s:
                bud.note({'job': f'{cand(p, arm)}_phase{j}', 'skipped': 'wall_limit'})
                break
            if (w / f'state_phase{j}.json').exists():
                last = j
                continue
            cmd = ME + ['phase', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(p),
                        '--phase', str(j), '--work-dir', str(w), '--cdir', str(cdir), '--buffer-dir',
                        str(w / 'rebuild'), '--arm', arm]
            rc, _ = R.job(bud, f'train_{cand(p, arm)}_phase{j}', m61.PHASE, cmd, str(w / f'phase{j}.log'), 0)
            if rc != 0 or not (w / f'state_phase{j}.json').exists():
                bud.note({'job': f'{cand(p, arm)}_phase{j}', 'stopped': 'phase failed'})
                break
            last = j
        ok = False
        if last >= LO:
            st = json.loads((w / f'state_phase{last}.json').read_text())
            ok = st['model_sha256'] == sha256(w / f'model_phase{last}.pt')
            if ok:
                shutil.copyfile(w / f'model_phase{last}.pt', cdir / f'cp1_model_phase{last}.pt')
                shutil.copyfile(w / f'state_phase{last}.json', cdir / f'cp1_state_phase{last}.json')
        res[arm] = {'last_completed_index': last, 'checkpoint_ok': ok, 'complete': ok and last == HI}
        if ok and last == HI:
            m75._threads(m75.val_all(R, bud, f'{cand(p, arm)}_cp1', w / f'model_phase{HI}.pt', st['model_sha256'],
                                     cdir / f'val_phase{HI}', prio=1))
    m75._threads([(chain, (arm,)) for arm in ARMS])
    rec.update(chains=res, finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               wall_s=round(time.time() - t0, 1),
               decisions=sum(json.loads(bud.path.read_text())['charged'].values()))
    (out / 'cp1' / f'runner_{p}.json').write_text(json.dumps(rec, indent=1, sort_keys=True, default=str) + '\n')
    return 0 if all(v['complete'] for v in res.values()) else 1


def cmd_checks(a):
    """Before the preregistration (local): pins, seed audit, the window restore of lineage 48500 (digest-checked) and
    one 1,024-decision smoke phase (index 48, Stage 3, M61 smoke block) per arm from the same work-dir state: the
    shield arm's consistency check (executed == step move, label == shield action on overrides) passes, it overrides at
    least once, and both arms' step logs are identical (moves + digests) up to the shield's first override."""
    import m57_death_anatomy as m57
    m75 = apply87()
    m61, m67 = m75.m61, m75.m67
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, 260_000)
    bud.write()
    R = m75.Run(a)
    p = PARENTS[0]
    rec = {'m75_sha256': sha256(HERE / 'm75_scale_ppo.py'), 'tti_shield_sha256': sha256(HERE / 'tti_shield.py'),
           'seed_audit': m61.seed_audit(), 'blocks': {str(q): list(m61.block_of(q)) for q in PARENTS},
           'torch_seed_offset': m67.TORCH_SEED_OFFSET}
    if not prepare(a, R, bud, p, rec):
        _wj(out / 'checks.json', rec)
        sys.exit('window restore failed')
    work0 = pathlib.Path(a.work_dir)
    for arm in ARMS:
        w, cdir = work0 / cand(p, arm), out / f'smoke_{arm}'
        if (cdir / 'steps' / 'phase48.steps.jsonl.gz').exists():
            continue
        cmd = ME + ['phase', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(p),
                    '--phase', '48', '--work-dir', str(w), '--cdir', str(cdir), '--buffer-dir', str(w / 'rebuild'),
                    '--arm', arm, '--smoke-stage', '3', '--smoke-steps', '1024', '--smoke-warmup', '0']
        rc, _ = R.job(bud, f'smoke_{arm}', 1024, cmd, str(out / f'smoke_{arm}.log'), 0)
        rec[f'smoke_{arm}_rc'] = rc
    st = {arm: m57.read_gz(out / f'smoke_{arm}' / 'steps' / 'phase48.steps.jsonl.gz') for arm in ARMS}
    sh = json.loads((out / 'smoke_shield' / 'shield' / 'phase48.json').read_text())
    rows = m57.read_gz(out / 'smoke_shield' / 'shield' / 'phase48.rows.jsonl.gz')
    first = next((i for i, r in enumerate(rows) if r[2]), len(rows))
    same = all(st['ctrl'][i]['move'] == st['shield'][i]['move'] and
               st['ctrl'][i]['digest_after'] == st['shield'][i]['digest_after'] for i in range(first))
    rec['smoke'] = {'shield_consistency': sh, 'first_override': first, 'prefix_identical': same,
                    'decisions': {arm: len(st[arm]) for arm in ARMS},
                    'ctrl_shield_files': sorted(str(q.relative_to(out)) for q in (out / 'smoke_ctrl').rglob('shield*'))}
    rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
    rec['pass'] = bool(rec['window']['ok'] and sh['ok'] and sh['overrides'] > 0 and same and
                       not rec['smoke']['ctrl_shield_files'] and all(len(st[arm]) == 1024 for arm in ARMS))
    rec['window'] = {k: v for k, v in rec['window'].items() if k != 'summaries'} | {
        'digest_mismatches': sum(s['digest_mismatches'] for s in rec['window']['summaries'].values())}
    _wj(out / 'checks.json', rec)
    print(json.dumps(rec, indent=1, default=str))
    return 0 if rec['pass'] else 1


def _wj(path, obj):
    pathlib.Path(path).write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + '\n')


# ------------------------------------------------------------------ worker side: collect + compute
def collect(job_id, out_dir=OUT_DIR, results=HERE / 'fanout' / 'results'):
    root = pathlib.Path(results) / job_id
    out = pathlib.Path(out_dir)
    runners = {}
    for d in sorted(root.iterdir()):
        for line in (d / 'SHA256SUMS').read_text().splitlines():
            hsh, _, rel = line.partition('  ')
            if sha256(d / rel) != hsh:
                sys.exit(f'manifest mismatch {d}/{rel}')
        for f in d.rglob('*'):
            rel = f.relative_to(d)
            if f.is_file() and rel.parts[0] == 'cp1':
                dst = out / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, dst)
        rj = json.loads((d / 'runner_job.json').read_text())
        runners[d.name] = {'cpu': rj['cpu']['model_name'], 'run': rj['run'].get('GITHUB_RUN_ID'), 'rc': rj['rc'],
                           'wall_s': rj['wall_s']}
    return runners


CP1_JOB = 'm87-cp1b-20261210'          # attempt 2 (attempt 1 = infrastructure failure, nothing to read)


def cp1_compute(out_dir=OUT_DIR, results=HERE / 'fanout' / 'results' / CP1_JOB):
    """CP1 from the committed runner outputs (results/<job>/cp1-<p>/, manifests checked at collection); the chain
    directories are not duplicated into the evidence dir."""
    m75 = m75mod()
    vals, recs, mech, dec = {}, {}, {}, 0
    for p in PARENTS:
        out = pathlib.Path(results) / f'cp1-{p}'
        b = out / 'cp1' / f'budget_{p}.json'
        dec += sum(json.loads(b.read_text())['charged'].values()) if b.exists() else 0
        for arm in ARMS:
            v = m75.val_summary(out / cand(p, arm) / f'val_phase{HI}', sets=VAL87)
            if v is None:
                return {'verdict': 'INCOMPLETE', 'decisions': dec}
            vals.setdefault(p, {})[arm] = {'score': v['score'], 's3_mean': v['s3_mean'], 'e_clears': v['e']['clears'],
                                          'bombs': v['bombs']}
            recs.setdefault(p, {})[arm] = m75.val_record(v)
        sh = [json.loads((out / cand(p, 'shield') / 'shield' / f'phase{j}.json').read_text())
              for j in range(LO, HI + 1) if (out / cand(p, 'shield') / 'shield' / f'phase{j}.json').exists()]
        mech[p] = {'override_rate_alive_by_phase': [round(s['override_rate_alive'], 5) for s in sh],
                   'consistency_ok': all(s['ok'] for s in sh) and len(sh) == HI - LO + 1}
    rule = cp1_rule(vals)
    return {'rule': rule, 'verdict': 'PASS' if rule['pass'] else 'FAIL', 'val': recs, 'mechanism': mech,
            'decisions': dec}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'phase':
        return cmd_phase(argv)
    if argv and argv[0] == 'val-episode':
        return cmd_val_episode(argv)
    if argv and argv[0] == 'restore':
        return m75mod().main(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('m87-cp1')
    for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s.add_argument('--label-procs', type=int, default=1)
    s.add_argument('--wall-limit-s', type=float, default=JOB_WALL_S)
    s = sub.add_parser('checks')
    for k in ('library', 'resource-path', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('collect')
    s.add_argument('--job-id', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s = sub.add_parser('cp1-compute')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode == 'm87-cp1':
        return cmd_runner_cp1(a)
    if a.mode == 'checks':
        return cmd_checks(a)
    if a.mode == 'collect':
        r = collect(a.job_id, a.out_dir)
        (pathlib.Path(a.out_dir) / 'cp1' / 'runners.json').write_text(json.dumps(r, indent=1, sort_keys=True) + '\n')
    res = cp1_compute(a.out_dir)
    (pathlib.Path(a.out_dir) / 'cp1' / 'cp1.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'decisions')}, default=str))
    print(json.dumps(res.get('rule'), default=str, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
