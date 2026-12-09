#!/usr/bin/env python3
"""M90 (G6 LONG, lane B): scale x shield distillation -- M87 ARM index-71 continued to index 107 vs M75 index-107.

Brief claude/taisei-rsi-worker-brief-20261210-c.md task M90 (rank 2, lane B; supervisor Cycle 55).
H90: continuing the shield-distillation recipe (M87 ARM: shielded rollouts + shield action as aux label on overrides;
everything else the M75/M87 recipe) from M87 ARM index-71 to index 107 gives a better learned-only agent than M75-107
(same index-47 ancestors, same 107 PPO indices, 60 phases without distillation).

THIN WRAPPER over research/rsi/m87_shield_distill.py (sha256 pinned, M87_SHA256; M87's own pins of m75_scale_ppo.py
934813a3... and tti_shield.py 1ceaa6d4... stay in force) -> m75 -> m68 / m67 / m61. Module constants of m87 are
rebound (bind()); every M87 / M75 function runs unchanged.
  * Parent per lineage = M87 ARM index-71 chain state (read only, sha256-gated: file == committed state ==
    runner manifest) in research/rsi/fanout/results/m87-cp1b-20261210/cp1-<p>/m87_shield_of_<p>/.
  * FIFO window at index 72 restored exactly: phase<i>.Y.npy of indices 0..47 from M75's committed labels and of
    48..63 from M87 ARM's committed labels (sizes only), X / M / Y of the window indices 64..71 by digest-checked replay
    of M87 ARM's committed steps logs (m75 `restore` with its source rebound to the M87 ARM chain; every per-step
    digest equal, labels == the steps log's v31 field == the committed labels npz, fail closed).
  * One arm, indices 72..107 (36 phases) per lineage = the M87 ARM phase process unchanged (m87.cmd_phase with
    --arm shield: shielded rollouts, tti_shield.py h* = 30, shield action as the aux label on overrides; lr 1e-4 with
    the saved Adam restored; Stage 3 Easy on even, Stage 1 Normal on odd indices; torch seed 100 p + j + 8,700,000)
    except: rollout seeds = lane-B blocks 121000-121299 (48500), 121300-121599 (48600), 121600-121899 (48700),
    episode counter restarted at 0 (the index-71 state is rewritten with next_episode_index 0).
  * CP1 = index 89 on V (policy only; M87's val seeds and M75's validation child unchanged).
  * CP2 = index 107 on dev 42152-42167 (policy only), coded and committed before any dev episode.
Execution: GitHub-hosted runners (M80 fan-out, pinned math env, CPU recorded): one job per lineage trains 72 -> 107 in
one chain (one window replay); the index-89 model + state are committed and its V validation runs in the same job
while the chain continues. CP2's dev episodes run only after an unambiguous CP1 pass (index 90-107 training before
the CP1 verdict is preregistered; if CP1 fails, the index 90-107 models are never evaluated).

Modes: phase / restore / val-episode (children), m90-train (runner entry), checks / seed-scan / collect /
  cp1-compute (worker side).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

TASK_ID, EXPERIMENT = 'M90', 'E37scaledistill'
PREREG_MARK = 'M90 preregistration'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm90_scale_distill_20261210'
M87_SHA256 = '285a086b6bbf1143a6ddc4e00d0c3337b3972a8ee484d927c3d890f2df1affac'   # m87_shield_distill.py @ d43e4b9a
M87_RESULTS = HERE / 'fanout' / 'results' / 'm87-cp1b-20261210'
PARENTS = [48500, 48600, 48700]
START, LO, CP1_INDEX, HI = 71, 72, 89, 107
WINDOW = list(range(64, 72))
M87_FIRST = 48                                   # M87 trained 48..71; 0..47 are M75's
BLOCK90 = {48500: 121000, 48600: 121300, 48700: 121600}
BLOCK_WIDTH90 = 300
LANE_B90 = (121000, 121999)
SCAN_BLOCKS = [(121000, 121999)]
JOB_WALL_S = 4.9 * 3600
JOB_HARD_STOP = 1_430_000        # window 200,704 + train 36 x 25,088 = 903,168 + V worst 320,300 = 1,424,172
CP1_HARD_STOP = 3 * JOB_HARD_STOP
BUDGET = 7_000_000
TOTAL_HARD_STOP = 8_000_000
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]

# CP1 references: M87 ARM index-71 on V (evidence/m87_shield_distill_20261210/cp1/cp1.json, committed b5ecc845)
REF71_SCORE = {48500: Fraction(16976625, 1000), 48600: Fraction(16545125, 1000), 48700: Fraction(15916875, 1000)}
REF71_S3 = {48500: Fraction(8976625, 1000), 48600: Fraction(8545125, 1000), 48700: Fraction(8916875, 1000)}
REF71_ARM_MEAN = Fraction(395509, 24)            # 16,479.5417
CP1_ARM, CP1_LINEAGE, CP1_COLLAPSE = Fraction(98, 100), Fraction(97, 100), Fraction(80, 100)
CP1_MIN_LINEAGES, EASY_MIN = 2, 10
UNAMBIGUOUS_REL = Fraction(2, 100)
# CP2 (brief verbatim; dev 42152-42167, policy only)
CP2_RATIO, CP2_NORMAL_MIN, CP2_EASY_MIN, CP2_EASY_DEATHS_MAX = Fraction(105, 100), 41, 46, 24
CAP20, CAP10 = 20_000, 10_000


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def cand(p):
    return f'm90_arm_of_{p}'


def m87_src(p):
    return M87_RESULTS / f'cp1-{p}' / f'm87_shield_of_{p}'


# ------------------------------------------------------------------ pure rules
def value20(rep):
    """Stage 3 value at the 20k cap (QA-15, M87 CP2): 20,000 if cleared, else alive frames."""
    return CAP20 if rep.get('cleared') else int(rep['alive_frames'])


def value10(rep):
    """10k-truncated value, the rule used for every reported 10k-truncated number of this task (identical to M87's
    m87.value10, so it compares with M87 ARM-71's 8,558.98 and M85): 10,000 if the episode lasted >= 10,000 decisions
    (frames >= 10,000, which includes a clear), else alive frames. (A plain min(alive_frames, 10,000) recount differs by
    the few frames of death / respawn time inside the first 10,000 decisions; reported alongside as value10_plain.)"""
    return CAP10 if int(rep['frames']) >= CAP10 else int(rep['alive_frames'])


def value10_plain(rep):
    """Report only: min(alive_frames, 10,000), a clear = 10,000."""
    return CAP10 if rep.get('cleared') else min(int(rep['alive_frames']), CAP10)


def cp1_rule(v):
    """v: {p: {'score', 's3_mean', 'e_clears', 'bombs'}} of the index-89 models on V (Fractions / ints).
    PASS iff ARM val score (mean of the 3 lineage val scores) >= 0.98 x M87 ARM index-71's (16,479.54 -> 16,149.95);
    >= 2/3 lineages >= 0.97 x their own index-71 score; every lineage's S3 val >= 0.80 x its own index-71 S3 val;
    Easy >= 10/12; Bombs 0. Unambiguous: > 2 % relative margin per ratio condition, >= 1 count per count condition."""
    arm = sum(Fraction(v[p]['score']) for p in PARENTS) / len(PARENTS)
    arm_thr = CP1_ARM * REF71_ARM_MEAN
    lin_thr = {p: CP1_LINEAGE * REF71_SCORE[p] for p in PARENTS}
    lin_ok = sum(1 for p in PARENTS if Fraction(v[p]['score']) >= lin_thr[p])
    floors = {p: CP1_COLLAPSE * REF71_S3[p] for p in PARENTS}
    easy = sum(int(v[p]['e_clears']) for p in PARENTS)
    bombs = sum(int(v[p]['bombs']) for p in PARENTS)
    c = {'arm_score': arm >= arm_thr, 'lineages': lin_ok >= CP1_MIN_LINEAGES,
         'no_collapse': all(Fraction(v[p]['s3_mean']) >= floors[p] for p in PARENTS),
         'easy_guard': easy >= EASY_MIN, 'bombs': bombs == 0}
    un = {'arm_score': arm > arm_thr * (1 + UNAMBIGUOUS_REL), 'lineages': lin_ok >= CP1_MIN_LINEAGES + 1,
          'no_collapse': all(Fraction(v[p]['s3_mean']) > floors[p] * (1 + UNAMBIGUOUS_REL) for p in PARENTS),
          'easy_guard': easy >= EASY_MIN + 1, 'bombs': bombs == 0}
    ok = all(c.values())
    return {'conditions': c, 'pass': bool(ok), 'unambiguous_by_condition': un,
            'unambiguous_pass': bool(ok and all(un.values())), 'arm_score': arm, 'arm_threshold': arm_thr,
            'arm_ratio_to_index71': arm / REF71_ARM_MEAN, 'lineage_thresholds': lin_thr, 'lineages_ok': lin_ok,
            'lineage_ratio_to_index71': {p: Fraction(v[p]['score']) / REF71_SCORE[p] for p in PARENTS},
            'collapse_floors': floors, 'easy_clears': easy, 'bombs': bombs}


def cp2_rule(arm, ref):
    """arm: {p: {'s3_values': [16 x value20], 'n_clears', 'e_clears', 'e_deaths', 'bombs'}} (ARM index 107);
    ref: {p: {'s3_values': [16 x value20]}} (M75 index 107, NONE). Arm mean = mean of the 3 lineage means.
    SUPPORTED iff ARM S3 dev 20k arm mean >= 1.05 x M75-107 NONE's AND ARM Normal clears >= 41/48 AND ARM Easy >=
    46/48 with <= 24 deaths AND Bombs 0 (ARM episodes); FALSIFIED iff the S3 ratio < 1.00 (CP1 passed); else
    INDETERMINATE."""
    def am(d):
        return sum(Fraction(sum(d[p]['s3_values']), len(d[p]['s3_values'])) for p in PARENTS) / len(PARENTS)
    a, r = am(arm), am(ref)
    ratio = a / r
    nc = sum(int(arm[p]['n_clears']) for p in PARENTS)
    ec = sum(int(arm[p]['e_clears']) for p in PARENTS)
    ed = sum(int(arm[p]['e_deaths']) for p in PARENTS)
    bombs = sum(int(arm[p]['bombs']) for p in PARENTS)
    c = {'s3_ratio': a >= CP2_RATIO * r, 'normal_clears': nc >= CP2_NORMAL_MIN,
         'easy': ec >= CP2_EASY_MIN and ed <= CP2_EASY_DEATHS_MAX, 'bombs': bombs == 0}
    verdict = 'SUPPORTED' if all(c.values()) else 'FALSIFIED' if ratio < 1 else 'INDETERMINATE'
    return {'conditions': c, 'verdict': verdict, 'arm_mean_20k': a, 'ref_mean_20k': r, 's3_ratio': ratio,
            'normal_clears': nc, 'easy_clears': ec, 'easy_deaths': ed, 'bombs': bombs}


def prereg_id():
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            e = json.loads(line)
            if e.get('kind') == 'experiment_plan' and PREREG_MARK in json.dumps(e) and \
                    str(e.get('intervention', '')).startswith(TASK_ID):
                return e['event_id']
    return None


# ------------------------------------------------------------------ wiring
def m87mod():
    if sha256(HERE / 'm87_shield_distill.py') != M87_SHA256:
        raise SystemExit('m87_shield_distill.py differs from the pinned M87 driver (sha256)')
    import m87_shield_distill as m87
    return m87


def bind():
    """Rebind M87's module constants to M90 (task, blocks, index range, children re-entering through this driver)."""
    m87 = m87mod()
    m87.TASK_ID, m87.EXPERIMENT, m87.PREREG_MARK = TASK_ID, EXPERIMENT, PREREG_MARK
    m87.prereg_id = prereg_id
    m87.OUT_DIR = OUT_DIR
    m87.BLOCK87 = dict(BLOCK90)
    m87.BLOCK_WIDTH87 = BLOCK_WIDTH90
    m87.LANE_B = LANE_B90
    m87.START, m87.LO, m87.HI = START, LO, HI
    m87.ME = list(ME)
    m87.M87_BUDGET = TOTAL_HARD_STOP
    return m87


def index71(p):
    """(path, sha256, state) of M87 ARM's committed index-71 model; fail closed unless file == state == manifest."""
    d = M87_RESULTS / f'cp1-{p}'
    mf = m87_src(p) / 'cp1_model_phase71.pt'
    st = json.loads((m87_src(p) / 'cp1_state_phase71.json').read_text())
    man = {rel: h for h, _, rel in (l.partition('  ') for l in (d / 'SHA256SUMS').read_text().splitlines())}
    h = sha256(mf)
    if st.get('phase') != START or h != st['model_sha256'] or \
            man.get(f'm87_shield_of_{p}/cp1_model_phase71.pt') != h:
        raise SystemExit(f'M87 ARM index-71 sha256 gate failed for {p}')
    return mf, h, st


def cmd_restore(argv):
    """Replay one committed M87 ARM phase (index 48..71) in the training env stack: m75.cmd_restore with its source
    (OUT_DIR / cand / BLOCK) rebound to the M87 ARM chain of the lineage; all of its checks unchanged."""
    m87 = m87mod()
    m75 = m87.m75mod()
    i = int(argv[argv.index('--phase') + 1])
    if not M87_FIRST <= i <= START:
        sys.exit('M90 restores M87 ARM indices 48-71 only')
    m75.OUT_DIR = M87_RESULTS
    m75.cand = lambda q: f'cp1-{q}/m87_shield_of_{q}'
    m75.BLOCK = {q: m87.BLOCK87[q] for q in PARENTS}     # M87's own blocks (its steps logs; read only)
    argv = [x for x in argv if x != '--source']
    return m75.main(argv + ['--source', 'm75'])


def cmd_phase(argv):
    argv = list(argv)
    if '--arm' in argv:
        k = argv.index('--arm')
        if argv[k + 1] != 'shield':
            sys.exit('M90 has one arm: the M87 ARM recipe (--arm shield)')
        del argv[k:k + 2]
    m87 = bind()
    j = int(argv[argv.index('--phase') + 1])
    if '--smoke-stage' not in argv and not LO <= j <= HI:
        sys.exit('M90 trains indices 72-107 only')
    return m87.cmd_phase(argv + ['--arm', 'shield'])


def cmd_val_episode(argv):
    m87 = bind()
    return m87.cmd_val_episode(argv)


# ------------------------------------------------------------------ runner: window + chain 72..107 (+ V at 89)
def prepare(a, R, bud, p, rec):
    import numpy as np
    m87 = bind()
    m75 = m87.m75mod()
    work0 = pathlib.Path(a.work_dir)
    mf, h, st71 = index71(p)
    sizes = []
    for i in range(START + 1):
        f = m75.phase_labels_file(p, i) if i < M87_FIRST else m87_src(p) / 'labels' / f'phase{i}.npz'
        sizes.append(len(np.load(f)['v31']))
    win = m75.window_indices(sizes)
    if win != WINDOW or not m75.m54_droppable(sizes):
        sys.exit(f'unexpected FIFO window {win}')
    shared = work0 / f'window_{p}'
    shared.mkdir(parents=True, exist_ok=True)
    todo = [i for i in win if not (shared / f'phase{i}.summary.json').exists()]
    m75._threads([(R.job, (bud, f'resume_{p}_phase{i}', m75.m61.PHASE,
                           ME + ['restore', '--library', a.library, '--resource-path', a.resource_path, '--parent',
                                 str(p), '--phase', str(i), '--out', str(shared / f'phase{i}')],
                           str(shared / f'resume_phase{i}.log'), 1)) for i in todo])
    sums = {str(i): json.loads((shared / f'phase{i}.summary.json').read_text()) for i in win
            if (shared / f'phase{i}.summary.json').exists()}
    rec['window'] = {'indices': win, 'ok': len(sums) == len(win) and
                     all(s['digest_mismatches'] == 0 for s in sums.values()),
                     'summaries': {k: {x: s[x] for x in ('states', 'episodes', 'digest_mismatches', 'steps_log_sha256',
                                                          'labels_npz_sha256', 'features_sha256', 'masks_sha256',
                                                          'labels_sha256')} for k, s in sums.items()}}
    if not rec['window']['ok']:
        return None
    w = work0 / cand(p)
    w.mkdir(parents=True, exist_ok=True)
    if not (w / f'model_phase{START}.pt').exists():
        shutil.copyfile(mf, w / f'model_phase{START}.pt')
    (w / f'state_phase{START}.json').write_text(json.dumps(
        {'model_sha256': h, 'next_episode_index': 0, 'phase': START,
         'source': str(mf.relative_to(ROOT)), 'm87_next_episode_index': st71.get('next_episode_index'),
         'note': 'M90: episode counter restarts at 0 in the new rollout block'}, indent=1) + '\n')
    for i in range(START + 1):
        if i in win:
            for suf in ('X.npy', 'M.npy', 'Y.npy', 'summary.json'):
                q = w / f'phase{i}.{suf}'
                if not q.exists():
                    os.link(shared / f'phase{i}.{suf}', q)
        elif not (w / f'phase{i}.Y.npy').exists():
            f = m75.phase_labels_file(p, i) if i < M87_FIRST else m87_src(p) / 'labels' / f'phase{i}.npz'
            np.save(w / f'phase{i}.Y.npy', np.load(f)['v31'].astype(np.int64))
    rec['parent'] = {'model': str(mf.relative_to(ROOT)), 'sha256': h, 'm87_state': st71}
    return w


def _save_ckpt(w, cdir, j, tag):
    st = json.loads((w / f'state_phase{j}.json').read_text())
    if st['model_sha256'] != sha256(w / f'model_phase{j}.pt'):
        raise RuntimeError(f'state / model sha256 mismatch at index {j}')
    shutil.copyfile(w / f'model_phase{j}.pt', cdir / f'{tag}_model_phase{j}.pt')
    shutil.copyfile(w / f'state_phase{j}.json', cdir / f'{tag}_state_phase{j}.json')
    return st


def cmd_runner_train(a):
    import threading
    if prereg_id() is None:
        sys.exit('M90 training needs the M90 preregistration in the ledger')
    m87 = bind()
    m75 = m87.apply87()
    m61, m67 = m75.m61, m75.m67
    p = int(a.parent)
    if p not in PARENTS:
        sys.exit('unknown lineage')
    out, work0 = pathlib.Path(a.out_dir), pathlib.Path(a.work_dir)
    t0 = time.time()
    rec = {'task': TASK_ID, 'parent_lineage': p, 'cpu': m75.cpu_record(), 'prereg': prereg_id(),
           'starts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'block': list(m61.block_of(p))}
    (out / 'train').mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'train' / f'budget_{p}.json', 0, int(a.hard_stop))
    bud.write()
    R = m75.Run(a)
    w = prepare(a, R, bud, p, rec)
    if w is None:
        m87._wj(out / 'train' / f'runner_{p}.json', rec)
        sys.exit('window restore failed')
    cdir = out / cand(p)
    cdir.mkdir(parents=True, exist_ok=True)
    last, val_threads = START, []
    for j in range(LO, HI + 1):
        if time.time() - t0 > a.wall_limit_s:
            bud.note({'job': f'{cand(p)}_phase{j}', 'skipped': 'wall_limit'})
            break
        if not (w / f'state_phase{j}.json').exists():
            cmd = ME + ['phase', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(p),
                        '--phase', str(j), '--work-dir', str(w), '--cdir', str(cdir), '--buffer-dir',
                        str(w / 'rebuild'), '--arm', 'shield']
            rc, _ = R.job(bud, f'train_{cand(p)}_phase{j}', m61.PHASE, cmd, str(w / f'phase{j}.log'), 0)
            if rc != 0 or not (w / f'state_phase{j}.json').exists():
                bud.note({'job': f'{cand(p)}_phase{j}', 'stopped': 'phase failed', 'rc': rc})
                shutil.copyfile(w / f'phase{j}.log', cdir / f'failed_phase{j}.log') if (w / f'phase{j}.log').exists() \
                    else None
                break
        last = j
        if j == CP1_INDEX:
            st = _save_ckpt(w, cdir, j, 'cp1')
            th = threading.Thread(target=m75._threads, args=(m75.val_all(
                R, bud, f'{cand(p)}_cp1', cdir / f'cp1_model_phase{j}.pt', st['model_sha256'],
                cdir / f'val_phase{j}', prio=1),))
            th.start()
            val_threads.append(th)
    res = {'last_completed_index': last, 'complete': last == HI}
    if last >= LO:
        tag = 'cp2' if last == HI else 'resume'
        _save_ckpt(w, cdir, last, tag)
        res['checkpoint'] = f'{tag}_model_phase{last}.pt'
    for th in val_threads:
        th.join()
    rec.update(chain=res, finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               wall_s=round(time.time() - t0, 1), decisions=sum(json.loads(bud.path.read_text())['charged'].values()))
    m87._wj(out / 'train' / f'runner_{p}.json', rec)
    return 0 if res['complete'] else 1


# ------------------------------------------------------------------ worker side: seed scan, checks, collect, CP1
def seed_scan():
    """Collision scan for the M90 rollout block 121000-121999 before the preregistration: M75's evidence scanner
    (seed-keyed integers in every .json / .jsonl) over research/rsi/evidence and research/rsi/fanout/results, every
    integer of the ledger's metrics, and a raw text search of every number in the ledger lines."""
    m75 = bind().m75mod()
    m75.SCAN_SKIP = ('m90_',)
    ev = m75.evidence_scan(SCAN_BLOCKS)
    fr = m75.evidence_scan(SCAN_BLOCKS, root=HERE / 'fanout' / 'results')
    txt = [int(x) for line in LEDGER.read_text().splitlines()
           if not str(json.loads(line).get('intervention', '')).startswith(TASK_ID)     # M90's own declarations
           for x in re.findall(r'(?<![\d.])\d{6}(?![\d.])', line) if 121000 <= int(x) <= 121999]
    ok = ev['played_overlaps'] == 0 and fr['played_overlaps'] == 0 and ev['ledger_seed_key_hits'] == 0 and not txt
    return {'blocks': SCAN_BLOCKS, 'rollout_blocks': {str(p): [BLOCK90[p], BLOCK90[p] + BLOCK_WIDTH90 - 1]
                                                      for p in PARENTS},
            'evidence': ev, 'fanout_results': fr, 'ledger_text_hits': txt, 'pass': bool(ok)}


def cmd_checks(a):
    """Before the preregistration (local): pins, seed scan, seed audit, the index-71 sha256 gates of all 3 lineages,
    the window restore of lineage 48500 (indices 64-71, digest-checked) and one 1,024-decision smoke phase (index 72,
    Stage 3, M61 smoke block) of the M90 phase child from the restored work-dir state: the shield consistency check
    passes (executed == step move; label == shield action on overrides) and 1,024 decisions are logged."""
    import m57_death_anatomy as m57
    m87 = bind()
    m75 = m87.apply87()
    m61, m67 = m75.m61, m75.m67
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, 210_000)
    bud.write()
    R = m75.Run(a)
    rec = {'m87_sha256': sha256(HERE / 'm87_shield_distill.py'), 'm75_sha256': sha256(HERE / 'm75_scale_ppo.py'),
           'tti_shield_sha256': sha256(HERE / 'tti_shield.py'), 'seed_audit': m61.seed_audit(),
           'blocks': {str(q): list(m61.block_of(q)) for q in PARENTS}, 'torch_seed_offset': m67.TORCH_SEED_OFFSET,
           'index71': {str(q): index71(q)[1] for q in PARENTS}, 'seed_scan': seed_scan()}
    p = PARENTS[0]
    w = prepare(a, R, bud, p, rec)
    if w is None:
        m87._wj(out / 'checks.json', rec)
        sys.exit('window restore failed')
    cdir = out / 'smoke'
    if not (cdir / 'steps' / f'phase{LO}.steps.jsonl.gz').exists():
        cmd = ME + ['phase', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(p),
                    '--phase', str(LO), '--work-dir', str(w), '--cdir', str(cdir), '--buffer-dir', str(w / 'rebuild'),
                    '--arm', 'shield', '--smoke-stage', '3', '--smoke-steps', '1024', '--smoke-warmup', '0']
        rc, _ = R.job(bud, 'smoke_shield', 1024, cmd, str(out / 'smoke.log'), 0)
        rec['smoke_rc'] = rc
    steps = m57.read_gz(cdir / 'steps' / f'phase{LO}.steps.jsonl.gz')
    sh = json.loads((cdir / 'shield' / f'phase{LO}.json').read_text())
    buf = json.loads((cdir / 'm75_buffer' / f'phase{LO}.json').read_text())
    rec['smoke'] = {'shield_consistency': sh, 'decisions': len(steps), 'buffer': buf,
                    'seeds': sorted({r['ep'] for r in steps})}
    rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
    rec['pass'] = bool(rec['window']['ok'] and sh['ok'] and len(steps) == 1024 and rec['seed_scan']['pass']
                       and not buf['m54_parts_in_window'])
    m87._wj(out / 'checks.json', rec)
    print(json.dumps({k: rec[k] for k in ('pass', 'decisions')}, default=str))
    return 0 if rec['pass'] else 1


TRAIN_JOB = 'm90-train-20261210'


def collect(job_id=TRAIN_JOB, results=HERE / 'fanout' / 'results'):
    """Manifest check of every runner output dir of the job; returns the runner records (CPU, run, rc, wall)."""
    root = pathlib.Path(results) / job_id
    runners = {}
    for d in sorted(root.iterdir()):
        for line in (d / 'SHA256SUMS').read_text().splitlines():
            hsh, _, rel = line.partition('  ')
            if sha256(d / rel) != hsh:
                sys.exit(f'manifest mismatch {d}/{rel}')
        rj = json.loads((d / 'runner_job.json').read_text())
        runners[d.name] = {'cpu': rj['cpu']['model_name'], 'run': rj['run'].get('GITHUB_RUN_ID'), 'rc': rj['rc'],
                           'wall_s': rj['wall_s']}
    return runners


def mechanism(d, p):
    """Report only: override rate per index (alive decisions), share of Stage 3 training segments (episodes within a
    phase) that reach the 10k training cap, and the per-phase consistency check."""
    import m57_death_anatomy as m57
    sh, s3 = {}, {'segments': 0, 'reached_cap': 0}
    for j in range(LO, HI + 1):
        f = d / cand(p) / 'shield' / f'phase{j}.json'
        if f.exists():
            sh[j] = json.loads(f.read_text())
        sf = d / cand(p) / 'steps' / f'phase{j}.steps.jsonl.gz'
        if j % 2 == 0 and sf.exists():
            seg = {}
            for r in m57.read_gz(sf):
                seg[r['ep']] = max(seg.get(r['ep'], -1), int(r['k']))
            s3['segments'] += len(seg)
            s3['reached_cap'] += sum(1 for k in seg.values() if k >= CAP10 - 1)
    return {'override_rate_alive': {str(j): round(s['override_rate_alive'], 5) for j, s in sh.items()},
            'consistency_ok': all(s['ok'] for s in sh.values()), 'phases_logged': len(sh),
            'stage3_segments': s3}


def cp1_compute(results=None):
    m75 = bind().m75mod()
    m75.VAL = bind().VAL87
    res = pathlib.Path(results or HERE / 'fanout' / 'results' / TRAIN_JOB)
    vals, recs, mech, dec = {}, {}, {}, 0
    for p in PARENTS:
        d = res / f'train-{p}'
        b = d / 'train' / f'budget_{p}.json'
        dec += sum(json.loads(b.read_text())['charged'].values()) if b.exists() else 0
        v = m75.val_summary(d / cand(p) / f'val_phase{CP1_INDEX}', sets=m75.VAL)
        if v is None:
            return {'verdict': 'INCOMPLETE', 'decisions': dec}
        st = json.loads((d / cand(p) / f'cp1_state_phase{CP1_INDEX}.json').read_text())
        if st['model_sha256'] != sha256(d / cand(p) / f'cp1_model_phase{CP1_INDEX}.pt'):
            sys.exit(f'index-89 model sha256 mismatch ({p})')
        vals[p] = {'score': v['score'], 's3_mean': v['s3_mean'], 'e_clears': v['e']['clears'], 'bombs': v['bombs']}
        recs[p] = dict(m75.val_record(v), model_sha256=st['model_sha256'])
        mech[p] = mechanism(d, p)
    rule = cp1_rule(vals)
    return {'rule': rule, 'verdict': 'PASS' if rule['pass'] else 'FAIL', 'val': recs, 'mechanism': mech,
            'decisions': dec}


# ------------------------------------------------------------------ CP2 (dev, policy only) -- coded after the
# preregistration and before any dev episode; runs only after an unambiguous CP1 pass is in the ledger.
DEV_SEEDS = list(range(42152, 42168))
DEV_BLOCKS = {'arm': ('s3e', 's1n', 's1e'), 'm75': ('s3e',)}     # ARM-107: S3 + Normal + Easy; M75-107 NONE: S3
CP2_HARD_STOP = 3_500_000
CP2_JOB_HARD_STOP = 1_166_000                                     # <= CP2 hard stop / 3
EP_WORST = CAP20 + 15
M75_DIR = HERE / 'evidence' / 'm75_scale_ppo_20261209'
CP1_MARK = 'M90 CP1'


def cp1_unambiguous_id():
    """The M90 CP1 measurement event, if it records an unambiguous pass (gate for every dev episode)."""
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            e = json.loads(line)
            if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) and \
                    e.get('status') == 'succeeded' and (e.get('metrics') or {}).get('cp1_unambiguous') is True:
                return e['event_id']
    return None


def dev_model(p, who, results=None):
    """(path, sha256) of a CP2 model, fail closed: 'arm' = M90's committed index-107 model (file == state == runner
    manifest); 'm75' = M75's committed index-107 model (file == cp3_state_phase107.json)."""
    if who == 'arm':
        d = pathlib.Path(results or HERE / 'fanout' / 'results' / TRAIN_JOB) / f'train-{p}'
        mf = d / cand(p) / f'cp2_model_phase{HI}.pt'
        st = json.loads((d / cand(p) / f'cp2_state_phase{HI}.json').read_text())
        man = {rel: h for h, _, rel in (l.partition('  ') for l in (d / 'SHA256SUMS').read_text().splitlines())}
        h = sha256(mf)
        if st.get('phase') != HI or h != st['model_sha256'] or man.get(f'{cand(p)}/cp2_model_phase{HI}.pt') != h:
            raise SystemExit(f'M90 index-107 sha256 gate failed for {p}')
        return mf, h
    if who == 'm75':
        mf = M75_DIR / f'm75_arm_of_{p}' / 'cp3_model_phase107.pt'
        st = json.loads((M75_DIR / f'm75_arm_of_{p}' / 'cp3_state_phase107.json').read_text())
        h = sha256(mf)
        if st.get('phase') != 107 or h != st['model_sha256']:
            raise SystemExit(f'M75 index-107 sha256 gate failed for {p}')
        return mf, h
    raise SystemExit('unknown CP2 model')


def cmd_dev_episode(argv):
    """One policy-only dev episode = M87 CP2's dev child (m87.cmd_dev_episode: M75's validation child, deterministic
    argmax, mask on, skills NONE, M56 difficulty observer, every cap 20,000) with its model gate, arms and gate event
    rebound to M90 (ARM-107: S3 / Normal / Easy; M75-107 NONE: S3)."""
    m87 = bind()
    if prereg_id() is None or cp1_unambiguous_id() is None:
        sys.exit('M90 dev episodes need the preregistration and an unambiguous CP1 pass in the ledger')
    m87.addendum_id = cp1_unambiguous_id
    m87.ARMS = tuple(DEV_BLOCKS)
    m87.CP2_BLOCKS = dict(DEV_BLOCKS)
    m87.index71_model = lambda p, who, results=None: dev_model(p, who)
    if '--identity' in argv:
        sys.exit('no identity mode in M90')
    return m87.cmd_dev_episode(argv)


def cmd_combo_episode(argv):
    """Report only: COMBO-90 = ARM-107 + M81 shield (h* = 30) on Stage 3 Easy 20k dev, through M85's COMBO harness
    (m85.cmd_episode unchanged: torch_ppo.evaluate + m81.ShieldGuard, tti_shield pinned) with its model gate rebound
    to M90's committed index-107 model and its seed gate to the dev seeds."""
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'parent', 'seed', 'out-prefix'):
        ap.add_argument(f'--{k}', required=True)
    a = ap.parse_args(argv[1:])
    p, seed = int(a.parent), int(a.seed)
    if prereg_id() is None or cp1_unambiguous_id() is None:
        sys.exit('M90 dev episodes need the preregistration and an unambiguous CP1 pass in the ledger')
    if p not in PARENTS or seed not in DEV_SEEDS:
        sys.exit('COMBO-90: dev seeds 42152-42167 and the 3 lineages only')
    mf, h = dev_model(p, 'arm')
    import m85_combo_shield as m85
    c = cand(p)
    m85.CANDS = [c]
    m85.model_path = lambda x: mf
    m85.committed_model_sha = lambda x: h
    m85.BLOCK = (DEV_SEEDS[0], DEV_SEEDS[-1])          # M85's seed gate -> the dev seeds (M90 gates above)
    ns = argparse.Namespace(library=a.library, resource_path=a.resource_path, cand=c, model=str(mf), stage=3,
                            seed=seed, arm='combo', out_prefix=a.out_prefix, difficulty=None, dev=False,
                            identity=False, fixture=False)
    return m85.cmd_episode(ns)


IDENTITY90 = {('s1e', 107200): 1, ('s3e', 107000): 3}     # M75's committed V episodes of m75_arm_of_48500 index 107


def cmd_dev_identity_child(argv):
    """Pipeline identity check of the CP2 dev child (no dev seed): M75-107 (lineage 48500) through exactly the
    cmd_dev_episode rebinding, on two of M75's committed index-107 V episodes (S1 Easy 107200 at 20k = its V cap;
    S3 Easy 107000, a game over before 10k), with only the seed gate rebound to that one seed."""
    m87 = bind()
    blk, seed = argv[argv.index('--block') + 1], int(argv[argv.index('--seed') + 1])
    if prereg_id() is None or (blk, seed) not in IDENTITY90 or argv[argv.index('--arm') + 1] != 'm75' or \
            argv[argv.index('--parent') + 1] != '48500':
        sys.exit('identity: M75-107 48500 on its committed V episodes 107200 / 107000 only')
    m87.addendum_id = lambda: 'identity'
    m87.ARMS = ('m75',)
    m87.CP2_BLOCKS = {'m75': (blk,)}
    m87.DEV_SEEDS = [seed]
    st, d, _ = m87.DEV87[blk]
    m87.DEV87 = dict(m87.DEV87, **{blk: (st, d, [seed])})
    m87.index71_model = lambda p, who, results=None: dev_model(p, who)
    return m87.cmd_dev_episode(argv)


def cmd_cp2_identity(a):
    m75 = bind().m75mod()
    out = pathlib.Path(a.out_dir) / 'cp2' / 'identity'
    out.mkdir(parents=True, exist_ok=True)
    mf, h = dev_model(48500, 'm75')
    ref = M75_DIR / 'm75_arm_of_48500' / 'val_phase107'
    res, dec = {}, 0
    for (blk, seed), stage in sorted(IDENTITY90.items()):
        prefix = out / f's{stage}_{seed}'
        if not _dev_done(prefix, 'm75'):
            rc, _ = m75.m67._run(ME + ['dev-identity', '--library', a.library, '--resource-path', a.resource_path,
                                       '--model', str(mf), '--model-sha256', h, '--parent', '48500', '--arm', 'm75',
                                       '--block', blk, '--seed', str(seed), '--out-prefix', str(prefix)],
                                 str(prefix) + '.stderr.txt')
            if rc != 0:
                sys.exit(f'identity episode {blk} {seed} rc {rc}')
        mine = m75.read_gz(f'{prefix}.report.jsonl.gz')[0]
        theirs = m75.read_gz(ref / f's{stage}_{seed}.report.jsonl.gz')[0]
        keys = ('frames', 'alive_frames', 'deaths', 'cleared', 'digest')
        tr = [r['movement_action'] for r in m75.read_gz(f'{prefix}.trace.jsonl.gz')]
        tr0 = [r['movement_action'] for r in m75.read_gz(ref / f's{stage}_{seed}.trace.jsonl.gz')]
        res[f'{blk}_{seed}'] = {'report_identical': {k: mine[k] for k in keys} == {k: theirs[k] for k in keys},
                                'actions_identical': tr == tr0, 'decisions': int(mine['frames']), 'cap': CAP20,
                                'difficulty': json.loads(pathlib.Path(f'{prefix}.difficulty.json').read_text())[
                                    'reported_difficulty_values']}
        dec += int(mine['frames'])
    res['decisions'] = dec
    res['pass'] = all(v['report_identical'] and v['actions_identical'] for v in res.values() if isinstance(v, dict))
    bind()._wj(out / 'identity.json', res)
    print(json.dumps(res, indent=1))
    return 0 if res['pass'] else 1


def cp2_episodes(combo=True):
    """[(who, blk, seed)] in run order: primary episodes first (ARM S3, M75 S3, ARM Normal, ARM Easy), COMBO last
    (report only; cut first by the budget)."""
    out = [('arm', 's3e', s) for s in DEV_SEEDS] + [('m75', 's3e', s) for s in DEV_SEEDS] + \
        [('arm', 's1n', s) for s in DEV_SEEDS] + [('arm', 's1e', s) for s in DEV_SEEDS]
    return out + ([('combo', 's3e', s) for s in DEV_SEEDS] if combo else [])


def dev_prefix(out, p, who, blk, seed):
    stage = 3 if blk == 's3e' else 1
    name = {'arm': cand(p), 'm75': f'm75_arm_of_{p}', 'combo': f'combo90_of_{p}'}[who]
    return pathlib.Path(out) / name / f'dev_phase{HI}' / blk / f's{stage}_{seed}'


def _dev_done(prefix, who):
    if who == 'combo':
        return pathlib.Path(f'{prefix}.json').exists()
    return all(pathlib.Path(f'{prefix}.{s}').exists() for s in ('report.jsonl.gz', 'difficulty.json', 'fatal.json'))


def cmd_runner_cp2(a):
    """Runner entry: one lineage's CP2 dev episodes, nproc at a time; each reserves its worst case (20,015) when it
    can start; past the job hard stop it waits for running episodes and is cut only when nothing is running (as
    M87 CP2)."""
    import queue
    import threading
    if prereg_id() is None or cp1_unambiguous_id() is None:
        sys.exit('M90 CP2 needs the preregistration and an unambiguous CP1 pass in the ledger')
    m75 = bind().m75mod()
    p, out, t0 = int(a.parent), pathlib.Path(a.out_dir), time.time()
    hard = int(a.hard_stop)
    if hard > CP2_JOB_HARD_STOP:
        sys.exit('per-job hard stop above the CP2 line / 3')
    (out / 'cp2').mkdir(parents=True, exist_ok=True)
    bud = m75.m67.Budget(out / 'cp2' / f'budget_{p}.json', 0, hard)
    bud.write()
    models = {who: dev_model(p, who) for who in ('arm', 'm75')}
    rec = {'task': TASK_ID, 'checkpoint': 'CP2', 'parent_lineage': p, 'cpu': m75.cpu_record(), 'hard_stop': hard,
           'models': {w: m[1] for w, m in models.items()}, 'cp1_event': cp1_unambiguous_id(), 'combo': not a.no_combo,
           'starts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    q = queue.Queue()
    for e in cp2_episodes(combo=not a.no_combo):
        q.put(e)
    cut, failed, lock = [], [], threading.Lock()

    def worker():
        while True:
            try:
                who, blk, sd = q.get_nowait()
            except queue.Empty:
                return
            prefix = dev_prefix(out, p, who, blk, sd)
            if _dev_done(prefix, who):
                continue
            key = f'dev_{who}_{p}_{blk}_{sd}'
            while not bud.reserve(key, EP_WORST):
                with bud.lock:
                    running = bool(bud.meta['reserved'])
                if not running:
                    with lock:
                        cut.append(key)
                    bud.note({'job': key, 'skipped': 'hard_stop'})
                    break
                time.sleep(3)
            else:
                prefix.parent.mkdir(parents=True, exist_ok=True)
                if who == 'combo':
                    cmd = ME + ['combo-episode', '--library', a.library, '--resource-path', a.resource_path,
                                '--parent', str(p), '--seed', str(sd), '--out-prefix', str(prefix)]
                else:
                    cmd = ME + ['dev-episode', '--library', a.library, '--resource-path', a.resource_path,
                                '--model', str(models[who][0]), '--model-sha256', models[who][1], '--parent', str(p),
                                '--arm', who, '--block', blk, '--seed', str(sd), '--out-prefix', str(prefix)]
                rc, wall = m75.m67._run(cmd, str(prefix) + '.stderr.txt')
                used = EP_WORST
                if rc == 0 and _dev_done(prefix, who):
                    used = (json.loads(pathlib.Path(f'{prefix}.json').read_text())['decisions'] if who == 'combo'
                            else m75.read_gz(str(prefix) + '.report.jsonl.gz')[0]['frames'])
                    pathlib.Path(str(prefix) + '.stderr.txt').unlink(missing_ok=True)
                else:
                    with lock:
                        failed.append(key)
                bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall, 'decisions': used})
                print(f'{time.strftime("%H:%M:%S")} {key} rc {rc} wall {wall} used {used} total {bud.total()}',
                      flush=True)
    ths = [threading.Thread(target=worker) for _ in range(max(1, int(a.nproc)))]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    rec.update(cut=sorted(cut), failed=sorted(failed), wall_s=round(time.time() - t0, 1),
               finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               decisions=sum(json.loads(bud.path.read_text())['charged'].values()))
    bind()._wj(out / 'cp2' / f'runner_{p}.json', rec)
    primary_cut = [k for k in cut + failed if not k.startswith('dev_combo_')]
    return 0 if not primary_cut else 1


def cp2_compute(results_dirs):
    """CP2 from the committed runner outputs (manifests checked by collect())."""
    import m54_stage3_curriculum as m54
    m75 = bind().m75mod()
    dirs = [pathlib.Path(r) for r in results_dirs]
    arm, ref, rep, dec, integ = {}, {}, {}, 0, {'difficulty_ok': True, 'complete': True}
    combo = {}

    def find(p, who, blk):
        for r in dirs:
            c = dev_prefix(r / f'cp2-{p}', p, who, blk, 0).parent
            if c.exists():
                return c
        return None
    for p in PARENTS:
        for r in dirs:
            b = r / f'cp2-{p}' / 'cp2' / f'budget_{p}.json'
            dec += sum(json.loads(b.read_text())['charged'].values()) if b.exists() else 0
        for who in ('arm', 'm75'):
            v = {}
            for blk in DEV_BLOCKS[who]:
                stage, diff, _ = m75.DEV[blk]
                dd = find(p, who, blk)
                ep = m54._episodes(dd, stage, DEV_SEEDS) if dd is not None else {}
                if not ep.get('complete'):
                    integ['complete'] = False
                    return {'verdict': 'INCOMPLETE', 'decisions': dec, 'missing': [p, who, blk]}
                reps = {s: m75.read_gz(dd / f's{stage}_{s}.report.jsonl.gz')[0] for s in DEV_SEEDS}
                integ['difficulty_ok'] &= all(json.loads((dd / f's{stage}_{s}.difficulty.json').read_text())[
                    'reported_difficulty_values'] == [diff] for s in DEV_SEEDS)
                fat = {}
                for s in DEV_SEEDS:
                    for e in json.loads((dd / f's{stage}_{s}.fatal.json').read_text())['events']:
                        fat[e['class']] = fat.get(e['class'], 0) + 1
                r = {'clears': ep['clears'], 'deaths': ep['deaths'], 'bombs': ep['bombs'],
                     'fatal_outward': ep['fatal_outward'], 'deaths_by_class': fat,
                     'decisions': sum(int(reps[s]['frames']) for s in DEV_SEEDS)}
                if stage == 3:
                    r.update(values_20k=[value20(reps[s]) for s in DEV_SEEDS],
                             values_10k=[value10(reps[s]) for s in DEV_SEEDS],
                             values_10k_plain=[value10_plain(reps[s]) for s in DEV_SEEDS])
                    r.update(mean_20k=Fraction(sum(r['values_20k']), 16), mean_10k=Fraction(sum(r['values_10k']), 16),
                             mean_10k_plain=Fraction(sum(r['values_10k_plain']), 16))
                    v['s3_values'] = r['values_20k']
                elif blk == 's1n':
                    v['n_clears'] = ep['clears']
                else:
                    v['e_clears'], v['e_deaths'] = ep['clears'], ep['deaths']
                rep.setdefault(p, {}).setdefault(who, {})[blk] = r
            if who == 'arm':
                v['bombs'] = sum(rep[p]['arm'][b]['bombs'] for b in DEV_BLOCKS['arm'])
                arm[p] = v
            else:
                ref[p] = v
        cdd = find(p, 'combo', 's3e')
        if cdd is not None:
            js = [json.loads(f.read_text()) for f in sorted(cdd.glob('s3_*.json'))]
            if js:
                combo[p] = {'episodes': len(js), 'clears': sum(1 for j in js if j['report'].get('cleared')),
                            'mean_20k': Fraction(sum(value20(j['report']) for j in js), len(js)),
                            'deaths': sum(int(j['report'].get('deaths', 0)) for j in js),
                            'bombs': sum(int(j['report'].get('bomb_attempts') or 0) + int(j['report'].get(
                                'bomb_uses_confirmed') or 0) + int(j['report'].get('bombs_used') or 0) for j in js),
                            'override_rate': Fraction(sum(j['overrides'] for j in js),
                                                      max(1, sum(j['decisions'] for j in js)))}
    rule = cp2_rule(arm, ref)
    verdict = rule['verdict'] if integ['difficulty_ok'] else 'INFRA_FAIL'
    s3 = {who: {'clears': sum(rep[p][who]['s3e']['clears'] for p in PARENTS),
                'mean_20k': sum(rep[p][who]['s3e']['mean_20k'] for p in PARENTS) / 3,
                'mean_10k': sum(rep[p][who]['s3e']['mean_10k'] for p in PARENTS) / 3,
                'mean_10k_plain': sum(rep[p][who]['s3e']['mean_10k_plain'] for p in PARENTS) / 3,
                'deaths': sum(rep[p][who]['s3e']['deaths'] for p in PARENTS)} for who in ('arm', 'm75')}
    if len(combo) == 3 and all(c['episodes'] == 16 for c in combo.values()):
        s3['combo90'] = {'clears': sum(c['clears'] for c in combo.values()),
                         'mean_20k': sum(c['mean_20k'] for c in combo.values()) / 3}
    return {'verdict': verdict, 'rule': rule, 'episodes': rep, 'stage3_summary': s3, 'combo90': combo,
            'integrity': integ, 'decisions': dec}


def m87_arm71_dev():
    """Report only: M87 ARM index-71 dev numbers (M87 CP2, committed) for the scale-within-distillation comparison."""
    c = json.loads((HERE / 'evidence' / 'm87_shield_distill_20261210' / 'cp2' / 'cp2.json').read_text())
    return {'s3_arm_mean_20k': c['rule']['arm_mean_20k'].get('shield'), 'stage3_summary': c['stage3_summary'].get(
        'shield'), 'normal_clears': c['rule']['normal_clears'].get('shield'), 'easy_clears': c['rule']['arm_easy_clears']}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'phase':
        return cmd_phase(argv)
    if argv and argv[0] == 'val-episode':
        return cmd_val_episode(argv)
    if argv and argv[0] == 'restore':
        return cmd_restore(argv)
    if argv and argv[0] == 'dev-episode':
        return cmd_dev_episode(argv)
    if argv and argv[0] == 'combo-episode':
        return cmd_combo_episode(argv)
    if argv and argv[0] == 'dev-identity':
        return cmd_dev_identity_child(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('m90-train')
    for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s.add_argument('--label-procs', type=int, default=1)
    s.add_argument('--wall-limit-s', type=float, default=JOB_WALL_S)
    s.add_argument('--hard-stop', type=int, default=JOB_HARD_STOP)
    s = sub.add_parser('m90-cp2')
    for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s.add_argument('--label-procs', type=int, default=1)
    s.add_argument('--hard-stop', type=int, default=CP2_JOB_HARD_STOP)
    s.add_argument('--no-combo', action='store_true')
    s = sub.add_parser('cp2-identity')
    for k in ('library', 'resource-path'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s = sub.add_parser('cp2-compute')
    s.add_argument('--job-ids', nargs='+', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s = sub.add_parser('checks')
    for k in ('library', 'resource-path', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    sub.add_parser('seed-scan')
    s = sub.add_parser('cp1-compute')
    s.add_argument('--job-id', default=TRAIN_JOB)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode == 'm90-train':
        if a.hard_stop > JOB_HARD_STOP:
            sys.exit('per-job hard stop above the CP1 line / 3')
        return cmd_runner_train(a)
    if a.mode == 'checks':
        return cmd_checks(a)
    if a.mode == 'cp2-identity':
        return cmd_cp2_identity(a)
    if a.mode == 'm90-cp2':
        return cmd_runner_cp2(a)
    if a.mode == 'cp2-compute':
        runners = {j: collect(j) for j in a.job_ids}
        r = cp2_compute([HERE / 'fanout' / 'results' / j for j in a.job_ids])
        r['runners'] = runners
        r['mechanism_72_107'] = {p: mechanism(HERE / 'fanout' / 'results' / TRAIN_JOB / f'train-{p}', p)
                                 for p in PARENTS}
        r['m87_arm71_dev'] = m87_arm71_dev()
        bind()._wj(pathlib.Path(a.out_dir) / 'cp2' / 'cp2.json', r)
        print(json.dumps({k: r.get(k) for k in ('verdict', 'decisions', 'integrity')}, default=str))
        print(json.dumps(r.get('rule'), default=str, indent=1))
        print(json.dumps(r.get('stage3_summary'), default=str, indent=1))
        return 0
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps({k: r[k] for k in ('pass', 'ledger_text_hits')} | {
            'evidence_files': r['evidence']['files_scanned'], 'results_files': r['fanout_results']['files_scanned'],
            'played': r['evidence']['played_overlaps'] + r['fanout_results']['played_overlaps']}))
        return 0 if r['pass'] else 1
    if a.mode == 'cp1-compute':
        runners = collect(a.job_id)
        r = cp1_compute(HERE / 'fanout' / 'results' / a.job_id)
        r['runners'] = runners
        bind()._wj(pathlib.Path(a.out_dir) / 'cp1' / 'cp1.json', r)
        print(json.dumps({k: r.get(k) for k in ('verdict', 'decisions')}, default=str))
        print(json.dumps(r.get('rule'), default=str, indent=1))
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
