#!/usr/bin/env python3
"""M174 (LONG, lane A): a second round of the M169 recipe from SAFE-215 -- TRAINING driver (CP1; the CP2 games come later in their own driver).

Brief claude/taisei-rsi-worker-brief-20261218-d.md, lane A 3 (supervisor Cycle 126; dispatched Cycle 127).
H174: one more round of the same recipe (own moves executed, the final shield labels, L_safe weight 1.0, the skip layer trained on), started from
SAFE-215's committed model AND optimizer state, makes a policy (SAFE-251) that clears more than SAFE-215 alone on rows that still have room.

THIN WRAPPER over the pinned M169 training driver (m169_safe_train.py 0b040d9f..., never edited; through it m168 / m165 / m163 / m149 / m143 and the
recipe's phase process). Nothing is copied; names are REBOUND only (`rebind174`), so the phase child is M169's child (m169.cmd_phase) byte for byte;
what differs:
  * the start index: segment 2 of the chain is 216..251 (START 215), segment 1 (the FIFO window source and the parent) is SAFE-215's committed chain
    180..215 (m169-train-20261218), segment 3 (audit replays only) is this task's chain; m61.N_PHASES 216 -> 252 (model.pt is written at 251);
  * parent model + Adam (+ the skip layer and its Adam state) = SAFE-215's cp1_model_phase215.pt, pinned sha == file == state == runner manifest;
  * aux FIFO window = SAFE-215's indices 208..215, digest-checked replay (the restore child sees SAFE-215's rollout block, where those games were played);
  * rollout seeds: a NEW lane-A block, episode counter restarting at 0 (BLOCK174 below; scanned before use, named in the preregistration);
  * the audit phases (fixed before training): AUDIT174.
Labels of indices 144..179 (sizes only) come from M153's chain, 180..215 from SAFE-215's (`labels_source174`).
STEP 0 (`m174-checks`, local, lineage 48600, <= 250,880 decisions): window 208..215 digest-equal; the plumbing phase (S3 Hard, 25,088 decisions, standing
smoke seeds, weight 1.0, layer trained) at index 216 from SAFE-215 played TWICE in two work dirs -> every committed file of the phase and the index-216
model equal; all records hold (own, safe, skip, death-bomb, swept); the start carries SAFE-215's layer and its Adam state.
CP1 (`train-report`): integrity as M169 (all 36 phases of 3 lineages, audit 3 of 3, death-bombs accepted) AND rollout hits per 1,000 alive decisions
over 240..251 <= 0.95 x SAFE-215's over 204..215 (committed: 342 hits in 894,731 alive decisions = 0.382238; bar 0.363126).
Modes: phase / restore (children), m174-checks, m174-train (runner), audit, train-report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN169 = '0b040d9f381e1c6a8574a0a21e759f6e8155e2e68094fa1810deb564099d997c'
if hashlib.sha256((HERE / 'm169_safe_train.py').read_bytes()).hexdigest() != PIN169:
    raise SystemExit('M174: the pinned m169_safe_train.py differs')
import m169_safe_train as m169  # noqa: E402  (pinned; rebinds m168 to M169's names at import)

m168 = m169.m168
m165, m163, m157, m153, m149, m143, m139 = m168.m165, m168.m163, m168.m157, m168.m153, m168.m149, m168.m143, m168.m139
_wj, read_gz, sha256 = m168._wj, m168.read_gz, m143.sha256
TASK_ID, EXPERIMENT, PREREG_MARK, CP1_MARK = 'M174', 'E62secondround', 'M174 preregistration', 'M174 CP1'
OUT_DIR = HERE / 'evidence' / 'm174_second_round_20261218'
RESULTS, PARENTS, SAFE = m168.RESULTS, list(m168.PARENTS), m168.SAFE
SEGMENTS = {0: (143, 144, 179), 1: (179, 180, 215), 2: (215, 216, 251), 3: (251, 252, 287)}   # 0 = M153's chain (schedule only), 1 = SAFE-215's,
#                                                                                 2 = this task's, 3 = audit replays of 2
START, LO, HI = SEGMENTS[2]
N_PHASES = HI + 1                                                                # 252
JOBS = {'checks': 'm174-step0-20261218', 'train': 'm174-train-20261218'}
SAFE215_JOB = 'm169-train-20261218'
SAFE215_SHA = {48500: 'adf54ab459c93bd5e82e76353c49f04532208a17776a7130ef3e6a6fd1236931',   # m169-train-20261218 runner manifests (T-20261128-570)
               48600: '2f979091805f8115c0b32dfa3b0696eae4b6cc2f3b41766abb54ba39c3e75b4e',
               48700: '86f9340bc4bfac007a12f206400c8c696a2986dbf8d78b49a6967f02555c69be'}
BLOCK174 = {48500: 172000, 48600: 172300, 48700: 172600}                         # new lane-A rollout block 172000-172899 (scanned 2026-12-18)
BLOCK_WIDTH174 = 300
AUDIT174 = {48500: 219, 48600: 223, 48700: 224}                                  # = M163's audit offsets + 36; fixed before training
DBT_LO, DBT_HI = 144, 179                                                        # M153's chain (labels of these indices, sizes only)
LINEAGE = 48600
SMOKE = (3, 3, 25_088)                                                           # S3 Hard, plumbing size of M168 / M169
CHECKS_STOP = 8 * 25_088 + 2 * SMOKE[2]                                          # 250,880
CP1_REF = (204, 215)                                                             # SAFE-215's last 12 phases
CP1_ARM = (240, 251)
CP1_RATIO = 0.95
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_ORIG = {'prepare149': m149.prepare149, 'labels_source': m149.labels_source, 'block': dict(m149.BLOCK149), 'width': m149.BLOCK_WIDTH149,
         'dbt_dir': m163.dbt_dir}


def cand(p, arm=SAFE):
    if arm != SAFE:
        raise ValueError(arm)
    return f'm174_{arm}_of_{p}'


def safe215_dir(p, results=RESULTS):
    """SAFE-215's committed chain 180..215."""
    return pathlib.Path(results) / SAFE215_JOB / f'train-{SAFE}-{p}' / f'm169_{SAFE}_of_{p}'


def chain_dir(p, results=RESULTS):
    return pathlib.Path(results) / JOBS['train'] / f'train-{SAFE}-{p}' / cand(p)


# ------------------------------------------------------------------ pure rules (tested)
def cp1_rule(arm, ref, integrity_ok, ratio=CP1_RATIO):
    """Pure. arm / ref = pooled rollout statistics {'hits', 'alive'} over 240..251 / SAFE-215's 204..215."""
    a, r = 1000 * arm['hits'] / arm['alive'], 1000 * ref['hits'] / ref['alive']
    q = a / r
    return {'arm_hits_per_1000': a, 'ref_hits_per_1000': r, 'ratio': q, 'bar': ratio, 'integrity_ok': bool(integrity_ok),
            'pass': bool(integrity_ok and q <= ratio)}


def block_ok(blocks, width, forbidden):
    """Pure. Per-lineage blocks inside lane A 170000-179999, pairwise disjoint, outside every forbidden range."""
    rs = sorted((b, b + width - 1) for b in blocks.values())
    return bool(all(170000 <= lo and hi <= 179999 for lo, hi in rs) and all(a[1] < b[0] for a, b in zip(rs, rs[1:]))
                and all(hi < f0 or f1 < lo for lo, hi in rs for f0, f1 in forbidden))


def labels_source174(p, i):
    """Committed labels / skill directory of index i: the recipe's sources through 143, M153's chain 144..179, SAFE-215's 180..215."""
    if i <= m149.SHORT_HI:
        return _ORIG['labels_source'](p, i)
    if DBT_LO <= i <= DBT_HI:
        return _ORIG['dbt_dir'](p)
    if SEGMENTS[1][1] <= i <= SEGMENTS[1][2]:
        return safe215_dir(p)
    raise ValueError(f'no committed labels for index {i}')


def parent_model174(p, seg):
    """Segment 2: SAFE-215 (pinned sha == file == state == runner manifest). Segment 3 (audit): this chain's end (same gate)."""
    j = SEGMENTS[seg][0]
    mf = (safe215_dir(p) if seg == 2 else chain_dir(p)) / f'cp1_model_phase{j}.pt'
    h = m149._gated_sha(mf, j)
    if h is None or sha256(mf) != h or (seg == 2 and h != SAFE215_SHA[p]):
        raise SystemExit(f'M174 parent model gate failed for {p}, segment {seg}')
    return mf, h


def prepare174(a, R, bud, p, rec, names):
    """M149's prepare (window 208..215 of SAFE-215's chain, parent model + Adam), then the episode counter restarts at 0 in the new block."""
    m149.BLOCK149, m149.BLOCK_WIDTH149 = dict(_ORIG['block']), _ORIG['width']        # nothing in the runner reads it; kept as M169 had it
    ws = _ORIG['prepare149'](a, R, bud, p, rec, names)
    m149.BLOCK149, m149.BLOCK_WIDTH149 = dict(BLOCK174), BLOCK_WIDTH174
    if ws is None:
        return None
    for w in ws.values():
        f = w / f'state_phase{START}.json'
        st = json.loads(f.read_text())
        st.update(next_episode_index=0, note=f'M174: episode counter starts at 0 in the new rollout block {BLOCK174[p]}-{BLOCK174[p] + BLOCK_WIDTH174 - 1}')
        f.write_text(json.dumps(st, indent=1) + '\n')
    rec.update(next_episode_index=0, rollout_block=[BLOCK174[p], BLOCK174[p] + BLOCK_WIDTH174 - 1], m174_driver_sha256=sha256(__file__))
    return ws


def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'train' / 'checks.json'
    return bool(f.exists() and json.loads(f.read_text()).get('pass') is True)


# ------------------------------------------------------------------ wiring
def rebind174(old_block=False):
    """M174's names on the pinned modules (after m169's own rebind at import). old_block: the window-restore child, which replays games of SAFE-215's
    rollout block; every other process sees the new block."""
    def put(mod, **kw):
        for k, v in kw.items():
            if not hasattr(mod, k):
                raise SystemExit(f'{mod.__name__} has no {k}')
            setattr(mod, k, v)
    put(m168, TASK_ID=TASK_ID, EXPERIMENT=EXPERIMENT, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, JOBS=dict(JOBS), ME=list(ME), cand=cand,
        checks_passed=checks_passed, START=START, LO=LO, HI=HI)
    put(m169, LO=LO, HI=HI, OUT_DIR=OUT_DIR, TASK_ID=TASK_ID, JOBS=dict(JOBS), ME=list(ME), cand=cand)
    put(m165, START=START, LO=LO, HI=HI)
    put(m163, SEGMENTS=dict(SEGMENTS), START=START, LO=LO, HI=HI, AUDIT=dict(AUDIT174), dbt_dir=safe215_dir, DBT_SHA=dict(SAFE215_SHA),
        parent_model=parent_model174)
    put(m149, N_PHASES149=N_PHASES, labels_source=labels_source174, prepare149=prepare174,
        BLOCK149=dict(_ORIG['block'] if old_block else BLOCK174), BLOCK_WIDTH149=_ORIG['width'] if old_block else BLOCK_WIDTH174)
    m168.wire168(2)
    if (m143.START, m143.LO, m143.HI, m143.N_PHASES143) != (START, LO, HI, N_PHASES) or m163.chain_dir(PARENTS[0]) != chain_dir(PARENTS[0]) \
            or m163.segment_dir(PARENTS[0], 1) != safe215_dir(PARENTS[0]) or m143.lateh_dir(PARENTS[0]) != safe215_dir(PARENTS[0]):
        raise SystemExit('M174: unexpected wiring')
    if not old_block and not block_ok(BLOCK174, BLOCK_WIDTH174, [(42152, 42167), (43000, 43099), (174000, 179999)]):
        raise SystemExit('M174: rollout block check failed')


# ------------------------------------------------------------------ children
def cmd_phase(argv):
    rebind174()
    return m169.cmd_phase(argv)


def cmd_restore(argv, audit=False):
    rebind174(old_block=not audit)
    return m168.cmd_restore(argv, audit=audit)


# ------------------------------------------------------------------ step 0 (local)
def phase_equal(c1, c2, w1, w2, j):
    """Everything committed of phase j in two cdirs (+ the two index-j models) equal."""
    u, v = m165.phase_files(c1, j), m165.phase_files(c2, j)
    keys = sorted(set(u) | set(v))
    out = {k: u.get(k) == v.get(k) for k in keys}
    for k in ('own', 'safe', 'skip', 'db', 'swept'):
        a, b = (json.loads((c / k / f'phase{j}.json').read_text()) for c in (c1, c2))
        for x in (a, b):
            x.pop('wall_s', None)
            if k == 'swept':
                x.pop('block_ms', None)                             # a wall time (as m165.phase_files)
        out[f'record_{k}'] = a == b
    out['model'] = sha256(w1 / f'model_phase{j}.pt') == sha256(w2 / f'model_phase{j}.pt')
    out['state'] = (w1 / f'state_phase{j}.json').read_text() == (w2 / f'state_phase{j}.json').read_text()
    return out


def start_record(w):
    import torch
    o = torch.load(w / f'model_phase{START}.pt', map_location='cpu', weights_only=False)
    st = o['optimizer']['state'].get(m169.N_OLD) or {}
    return {'sha256': sha256(w / f'model_phase{START}.pt'), 'skip_in_model': 'skip.weight' in o['model'],
            'skip_norm': float(o['model']['skip.weight'].norm()) if 'skip.weight' in o['model'] else None,
            'skip_adam_step': float(st['step']) if st else None, 'adam_tensors': len(o['optimizer']['state'])}


def cmd_checks(a):
    rebind174()
    m75 = m143.bind().apply87()
    m67, p = m75.m67, LINEAGE
    out = pathlib.Path(a.out_dir) / 'checks' / 'train'
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, min(int(a.hard_stop), CHECKS_STOP))
    bud.write()
    R = m75.Run(a)
    rec = {'task': TASK_ID, 'part': 'train', 'cpu': m75.cpu_record(), 'lineage': p, 'parent_gates': {str(q): parent_model174(q, 2)[1] for q in PARENTS},
           'library_sha256': sha256(a.library), 'pins': {'m169_safe_train.py': PIN169, 'm168_safe_set.py': sha256(HERE / 'm168_safe_set.py'),
                                                         'm165_own_moves.py': m168.PIN165, 'm163_teach_both.py': m165.PIN163},
           'rollout_block': {str(q): [BLOCK174[q], BLOCK174[q] + BLOCK_WIDTH174 - 1] for q in PARENTS}, 'audit_phases': {str(q): j for q, j in AUDIT174.items()},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')}}

    def done(ok, why=None):
        rec.update({'pass': bool(ok), 'driver_sha256': sha256(__file__)}, **({'failed': why} if why else {}))
        rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
        _wj(out / 'checks.json', rec)
        print(json.dumps({k: rec.get(k) for k in ('pass', 'failed', 'decisions', 'equal', 'start', 'report')}, indent=1, default=str))
        return 0 if ok else 1
    names = [f'm174_plumb{k}_of_{p}' for k in ('a', 'b')]
    ws = m143.prepare143(a, R, bud, p, rec, names)
    rec['window_208_215'] = rec.pop('window', None)
    if ws is None:
        return done(False, 'window restore 208..215 failed')
    rec['start'] = {n: start_record(ws[n]) for n in names}
    rec['start_ok'] = all(x['sha256'] == SAFE215_SHA[p] and x['skip_in_model'] and x['skip_norm'] > 0 and x['skip_adam_step'] for x in rec['start'].values())
    rec['counter'] = {n: json.loads((ws[n] / f'state_phase{START}.json').read_text())['next_episode_index'] for n in names}
    m114, rc = m143.wire114(SAFE), {}
    s, d, n = SMOKE

    def one(name):
        cmd = m114._phase_cmd(a, p, LO, ws[name], out / 'smoke' / name, SAFE, ['--smoke-stage', str(s), '--smoke-difficulty', str(d), '--smoke-steps', str(n),
                                                                                  '--smoke-warmup', '0', '--weight', str(m168.WEIGHT)])
        rc[name] = R.job(bud, name, n, cmd, str(out / f'{name}.log'), 0)[0]
    m75._threads([(one, (x,)) for x in names])
    if any(v != 0 for v in rc.values()):
        return done(False, f'plumbing rc {rc}')
    c = {x: out / 'smoke' / x for x in names}
    rec['plumbing'] = {}
    for x in names:
        r = rec['plumbing'][x] = m163.plumbing_result(c[x], s, d, n)
        r.update({k: json.loads((c[x] / k / f'phase{LO}.json').read_text()) for k in ('own', 'safe', 'skip')})
        r['records_ok'] = bool(r.get('pass') is True and r['own']['ok'] is True and r['own']['moves'] == m165.OWN and r['safe']['ok'] is True
                               and r['safe']['weight'] == m168.WEIGHT and r['skip'].get('ok') is True and m169.skip_record_ok(r['skip'], False))
    rec['equal'] = phase_equal(c[names[0]], c[names[1]], ws[names[0]], ws[names[1]], LO)
    rec['report'] = {x: {**m165.stats_of(c[x], LO), **{q: rec['plumbing'][x]['safe'][q] for q in ('drawn_unsafe_share', 'greedy_unsafe_share', 'loss_mean', 'counting')},
                         'skip_norm_after': rec['plumbing'][x]['skip']['norm_after']} for x in names}
    ok = bool(rec['window_208_215']['ok'] and rec['start_ok'] and set(rec['counter'].values()) == {0} and all(rec['equal'].values())
              and all(x['records_ok'] for x in rec['plumbing'].values()))
    rec['plumbing_pass_m163'] = {x: rec['plumbing'][x].get('pass') for x in names}
    return done(ok)


def cmd_recheck(a):
    """Step 0, first run: the swept record differed only in `block_ms`, a wall time that m165.phase_files also drops; `phase_equal` now drops it too.
    Recomputes the equality from the committed files of that run (nothing is played again) and keeps the first verdict on record."""
    rebind174()
    out = pathlib.Path(a.out_dir) / 'checks' / 'train'
    rec = json.loads((out / 'checks.json').read_text())
    names = sorted(rec['plumbing'])
    c = {x: out / 'smoke' / x for x in names}
    w = {x: pathlib.Path(a.work_dir) / x for x in names}
    first = {k: rec[k] for k in ('pass', 'equal', 'driver_sha256')}
    rec['equal'] = phase_equal(c[names[0]], c[names[1]], w[names[0]], w[names[1]], LO)
    ok = bool(rec['window_208_215']['ok'] and rec['start_ok'] and set(rec['counter'].values()) == {0} and all(rec['equal'].values())
              and all(x['records_ok'] for x in rec['plumbing'].values()))
    rec.update(first_run=first, recheck_note=cmd_recheck.__doc__.strip(), pass_=None)
    rec.pop('pass_')
    rec.update({'pass': ok, 'driver_sha256': sha256(__file__)})
    _wj(out / 'checks.json', rec)
    print(json.dumps({'pass': ok, 'equal': rec['equal'], 'first_run': first}, indent=1))
    return 0 if ok else 1


# ------------------------------------------------------------------ worker side
def cp1_measure(results=RESULTS):
    rebind174()
    arm = [m165.stats_of(chain_dir(p, results), j) for p in PARENTS for j in range(CP1_ARM[0], CP1_ARM[1] + 1)]
    ref = [m165.stats_of(safe215_dir(p, results), j) for p in PARENTS for j in range(CP1_REF[0], CP1_REF[1] + 1)]
    return m165.pool(arm), m165.pool(ref)


def train_report():
    """M168's integrity pieces on this chain (M163's lineage report, own / safe / skip records of every phase), the audit, new seeds against SAFE-215's
    chain, statistics per 12 phases, the CP1 rule."""
    rebind174()
    import m169_safe_refit as rf
    m153.OUT_DIR = rf.OUT_DIR                                        # M163's new-seed check reads the PARENT chain's train.json: SAFE-215's
    t = m163.train_integrity(RESULTS)
    n = HI - LO + 1
    for p in PARENTS:
        r, c = t['per_lineage'][str(p)], chain_dir(p)
        rec = {k: {str(j): json.loads((c / k / f'phase{j}.json').read_text()) for j in range(LO, HI + 1) if (c / k / f'phase{j}.json').exists()}
               for k in ('own', 'safe', 'skip')}
        r['own'], r['own_ok'] = rec['own'], len(rec['own']) == n and all(x['ok'] and x['moves'] == m165.OWN for x in rec['own'].values())
        r['safe'], r['safe_ok'] = rec['safe'], len(rec['safe']) == n and all(x['ok'] and x['weight'] == m168.WEIGHT for x in rec['safe'].values())
        r['skip'], r['skip_ok'] = rec['skip'], len(rec['skip']) == n and all(m169.skip_record_ok(x, False) for x in rec['skip'].values())
        r['rollouts'] = {str(j): m165.stats_of(c, j) for j in range(LO, HI + 1)}
        r['pass'] = bool(r['pass'] and r['own_ok'] and r['safe_ok'] and r['skip_ok'])
    per = t['per_lineage']
    blocks = {f'{lo}-{lo + 11}': range(lo, lo + 12) for lo in (LO, LO + 12, LO + 24)}
    t['rollouts_by_12_phases'] = {b: m165.pool([per[str(p)]['rollouts'][str(j)] for p in PARENTS for j in js]) for b, js in blocks.items()}
    t['unsafe_by_12_phases'] = {b: {q: sum(per[str(p)]['safe'][str(j)][q] * per[str(p)]['safe'][str(j)]['counting'] for p in PARENTS for j in js)
                                    / sum(per[str(p)]['safe'][str(j)]['counting'] for p in PARENTS for j in js)
                                    for q in ('drawn_unsafe_share', 'greedy_unsafe_share')} for b, js in blocks.items()}
    t['entropy_by_12_phases'] = {b: sum(per[str(p)]['progress'][str(j)]['entropy'] if isinstance(per[str(p)]['progress'], dict) and str(j) in per[str(p)]['progress']
                                        else 0.0 for p in PARENTS for j in js) / (12 * len(PARENTS)) for b, js in blocks.items()}
    t['skip_norm_at_end'] = {str(p): per[str(p)]['skip'].get(str(HI), {}).get('norm_after') for p in PARENTS}
    t['pass'] = all(r['pass'] for r in per.values())
    arm, ref = cp1_measure()
    t['cp1'] = dict(cp1_rule(arm, ref, t['pass']), arm=arm, ref=ref, arm_phases=list(CP1_ARM), ref_phases=list(CP1_REF))
    card = m168.dataset_card()
    card.update(name='M174 second-round SAFE training rollouts and labels (M169 recipe continued from SAFE-215, indices 216..251)', task=TASK_ID,
                created_by='lane A worker', source='GitHub-hosted runner jobs ' + JOBS['train'],
                parents='SAFE-215 = M169 index-215 models + Adam + skip layer, sha256 ' + json.dumps({str(p): h for p, h in SAFE215_SHA.items()}),
                aux_fifo_start="indices 208..215 of SAFE-215's chain (digest-checked replay)",
                seeds_note=f'new rollout block {min(BLOCK174.values())}-{max(BLOCK174.values()) + BLOCK_WIDTH174 - 1} ' + json.dumps(
                    {str(p): [b, b + BLOCK_WIDTH174 - 1] for p, b in BLOCK174.items()}) + ', episode counter from 0',
                excluded='dev 42152-42167, the sealed range, M174 CP2 178906-178985, pipelines 175460-175499, every lane-B block')
    _wj(OUT_DIR / 'train' / 'train.json', t)
    _wj(OUT_DIR / 'train' / 'DATASET_CARD.json', card)
    print(json.dumps({'pass': t['pass'], 'decisions': t['decisions'], 'cp1': {k: v for k, v in t['cp1'].items() if k not in ('arm', 'ref')},
                      'rollouts_by_12_phases': t['rollouts_by_12_phases'], 'unsafe_by_12_phases': t['unsafe_by_12_phases'],
                      'entropy_by_12_phases': t['entropy_by_12_phases'], 'skip_norm_at_end': t['skip_norm_at_end'],
                      'per_lineage': {p: {k: v for k, v in x.items() if isinstance(v, (bool, int, float, str))} for p, x in per.items()}}, indent=1, default=str))
    return 0 if t['cp1']['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0
    if argv[0] == 'phase':
        return cmd_phase(argv)
    if argv[0] == 'restore':
        audit = '--audit' in argv
        return cmd_restore([x for x in argv if x != '--audit'], audit=audit)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m174-checks', 'm174-train'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=m149.TRAIN_JOB_STOP)
        s.add_argument('--wall-limit-s', type=float, default=m143.JOB_WALL_S)
        if name == 'm174-train':
            s.add_argument('--parent', required=True)
            s.add_argument('--arm', choices=[SAFE], default=SAFE)
    s = sub.add_parser('checks-recheck')
    for k in ('out-dir', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s = sub.add_parser('audit')
    for k in ('library', 'resource-path', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    sub.add_parser('train-report')
    a = ap.parse_args(argv)
    if a.mode == 'm174-checks':
        return cmd_checks(a)
    if a.mode == 'm174-train':
        if a.hard_stop > m149.TRAIN_JOB_STOP:
            sys.exit('per-job hard stop above the line')
        rebind174()
        if m143.prereg_id() is None or not checks_passed():
            sys.exit('M174 training needs the M174 preregistration and the passing step-0 checks')
        return m143.cmd_train(a)
    if a.mode == 'checks-recheck':
        return cmd_recheck(a)
    if a.mode == 'audit':
        rebind174()
        return m157.cmd_audit(a)
    return train_report()


if __name__ == '__main__':
    sys.exit(main())
