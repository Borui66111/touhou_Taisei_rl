#!/usr/bin/env python3
"""M149 (LONG, lane A): the scale test on the current best base -- TRAINING driver (evaluation: m149_scale_eval.py).

Brief claude/taisei-rsi-worker-brief-20261216-c.md, lane A 1 (supervisor Cycle 106).
H149: continuing SHORT-143 for 72 phases (indices 144..215, four times the usual step) on a merged schedule raises genuine clears
across the weak rows, inside the same stack.

THIN WRAPPER over the pinned M143 driver (m143_long_caps.py c87b3672..., never edited) and through it the pinned m139 / m111 / m114 /
m106 / m90 / m87 / m75 / m67 / m61 phase process, in the pattern of M146 (m146_broad_exposure.py c238e698..., pinned, not imported:
it rebinds m143 at import). Constants, names and SOURCES are rebound only, per segment (`wire(seg)`):
  * one arm, SCALE, three lineages (48500 / 48600 / 48700). The M139 recipe byte for byte, 25,088 decisions per phase, training cap
    10,000 on every stage. ONE change = the schedule, j mod 12:
        0 S3H, 1 S5E, 2 S4H, 3 S3L, 4 S6E, 5 S2H, 6 S3H, 7 S5N, 8 S4L, 9 S2L, 10 S6E, 11 S4H
  * segment 1 = 144..179: parent model + Adam = SHORT-143 (M143's committed cp1_model_phase143.pt; pinned sha == file == state ==
    runner manifest); aux FIFO windows = SHORT's indices 136..143 by digest-checked replay;
    segment 2 = 180..215: parent = this task's committed index-179 model (file == state == runner manifest); windows = its indices
    172..179; the episode counter of the rollout block continues (no rollout seed is used twice).
  * Stage 2 among M139's 10k-cap stages, as M146. Labels follow the recipe's code path: Stage 3 = v3.1, every other stage = v3-m3,
    both replaced by the S30F action on overrides; rollouts keep the v1 fork.
  * rollout seeds 176000-178399 (800 per lineage); 175910-175929 (pipelines) and 179000-179999 (CP2) are forbidden to rollouts.
  Label condition = M143 Amendment A (amended_label_check): labels = 1 exactly on the Bombs the game accepted.
Step 0 (training parts): `identity` = window 118..125 + M143's OWN phase child (SHORT) on index 126 == its committed phase 126, rollouts
  and per-update statistics, exactly, like for like on the CPU vendor (Intel: 48500, AMD: 48700; M146's finding); `window` = the window
  136..143 of one lineage digest-equal through THIS driver's wiring + one 2,048-decision plumbing smoke of this driver's phase child at
  index 144 (S3H, standing smoke seeds 47900+; never counted). `eval` = m149_scale_eval.py.
Modes: phase / restore (children), m149-checks, m149-train --segment, train-report --segment, m149-eval-checks (-> eval driver).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import types

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))

PINS = {'m143_long_caps.py': 'c87b36724364e1e425a74ba3a06721b69b2cdbf62d0218110359d30d71a87ab0'}
for _f, _h in PINS.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M149: the pinned {_f} differs')
import m143_long_caps as m143  # noqa: E402  (pinned; pins m139 and through it the recipe)

m139 = m143.m139
TASK_ID, EXPERIMENT, PREREG_MARK = 'M149', 'E48longscale', 'M149 preregistration'
OUT_DIR = HERE / 'evidence' / 'm149_long_scale_20261216'
RESULTS = m143.RESULTS
PARENTS = list(m143.PARENTS)
EASY, NORMAL, HARD, LUNATIC = 1, 2, 3, 4
SCALE = 'scale'
SCHEDULE = {0: (3, HARD), 1: (5, EASY), 2: (4, HARD), 3: (3, LUNATIC), 4: (6, EASY), 5: (2, HARD),
            6: (3, HARD), 7: (5, NORMAL), 8: (4, LUNATIC), 9: (2, LUNATIC), 10: (6, EASY), 11: (4, HARD)}       # j mod 12 (brief)
SHORT_SCHEDULE = dict(m143.SCHEDULE)                                # M143's 126..143, j mod 6 (captured before any rebinding)
SHORT_BLOCK, SHORT_WIDTH = dict(m143.BLOCK143), m143.BLOCK_WIDTH143
SHORT_JOB = m143.JOBS['train']
SHORT_LO, SHORT_HI = m143.LO, m143.HI                               # 126, 143
SEGMENTS = {1: (143, 144, 179), 2: (179, 180, 215)}                 # START, LO, HI
FIRST, LAST = 144, 215
N_PHASES149 = LAST + 1                                              # 216
CAP10 = m143.CAP10
CAP10_STAGES = (2, 4, 5, 6)
CAPS = {m143.SHORT: {s: CAP10 for s in (2, 3, 4, 5, 6)}, SCALE: {s: CAP10 for s in (2, 3, 4, 5, 6)}}
BLOCK149 = {48500: 176000, 48600: 176800, 48700: 177600}
BLOCK_WIDTH149 = 800
LANE_A149 = (170000, 179999)
RESERVED = ((175900, 175999), (179000, 179999))                     # M148 / M149 pipelines, CP2: never a rollout seed
SHORT_SHA = {48500: '130a2459d541f04322b915b3db9866bfbc91fd28617680248eff5b0a1d383c8a',          # T-20261128-465 / M145
             48600: 'bb66f088a85faed751b900f15518f1c68f3e17562f56a8b09b31da50486d3247',
             48700: '3b504f8dc4dd221bf0497f88a96f69d1a867d2dd9a86c638edd5394d9d2c56dc'}
IDENTITY_BY_VENDOR = {'Intel': 48500, 'AMD': 48700}                 # lineage whose committed M143 SHORT phases ran on that vendor
IDENTITY_INDEX = 126
UPDATE_KEYS = ('updates', 'steps', 'policy_loss', 'value_loss', 'entropy', 'explained_variance', 'grad_telemetry', 'aux')
WINDOW_PARENT = 48600
SMOKES = ((3, HARD),)
SMOKE_STEPS = 2_048                                                 # 4 rollouts of 512
PARTS = ('identity', 'window')
CHECKS_STOP = {'identity': 225_800, 'window': 202_800}              # 200,704 + 25,088; 200,704 + 2,048
TRAIN_DECISIONS = 36 * m143.PHASE_DECISIONS                         # 903,168 per segment and lineage
TRAIN_JOB_STOP = 1_104_000                                          # worst 200,704 + 903,168 = 1,103,872
JOBS = {'checks': 'm149-step0-20261216', 1: 'm149-seg1-20261216', 2: 'm149-seg2-20261216'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_SEG = {'seg': None}
_M143_BIND, _M143_WIRE114, _M143_PREPARE = m143.bind, m143.wire114, m143.prepare143
PIN_FILES = ('m143_long_caps.py', 'm146_broad_exposure.py', 'm139_hard_exposure.py', 'm111_late_exposure.py',
             'm114_mix_curriculum.py', 'm106_learned_bomb.py', 'm109_stage_exposure.py', 'm90_scale_distill.py',
             'm87_shield_distill.py', 'm75_scale_ppo.py', 'm67_v4_demo_ppo.py', 'm61_stage3_ppo.py', 'tti_shield_bomb.py',
             'tti_shield_ext.py', 'm98_shield_bomb.py')


# ------------------------------------------------------------------ pure rules (tested)
def cand(p, arm=SCALE):
    if arm != SCALE:
        raise ValueError(arm)
    return f'm149_{arm}_of_{p}'


def segment_of(j):
    for s, (_, lo, hi) in SEGMENTS.items():
        if lo <= j <= hi:
            return s
    raise ValueError('M149 trains indices 144..215')


def segment_of_window(j):
    """Segment whose FIFO window (the eight indices before its first) contains j."""
    for s, (st, _, _) in SEGMENTS.items():
        if st - 7 <= j <= st:
            return s
    raise ValueError('M149 restores 136..143 and 172..179')


def short_sd(j):
    if not SHORT_LO <= j <= SHORT_HI:
        raise ValueError('M143 SHORT indices are 126..143')
    return SHORT_SCHEDULE[j % 6]


def scale_sd(j):
    """(stage, difficulty) of index j in 144..215."""
    segment_of(j)
    return SCHEDULE[j % 12]


def chain_sd(j):
    """(stage, difficulty) of any index 126..215 (M143 SHORT, then M149)."""
    return short_sd(j) if j <= SHORT_HI else scale_sd(j)


def vendor_of(model_name):
    s = str(model_name).upper()
    return 'AMD' if 'AMD' in s else 'Intel' if 'INTEL' in s else None


def update_stats(train_jsonl, j):
    return [{k: r.get(k) for k in UPDATE_KEYS} for r in map(json.loads, pathlib.Path(train_jsonl).read_text().splitlines())
            if r.get('phase') == j]


def train_part_ok(r):
    ident, win = r.get('identity') or {}, r.get('window') or {}
    it = ident.get('identity_train') or {}
    return bool((ident.get('window') or {}).get('ok') and ident.get('same_vendor') is True and sorted(it) == [str(IDENTITY_INDEX)]
                and all(it[k].get(x) is True for k in it for x in m143.IDENT_KEYS + ('update_stats_identical',))
                and (win.get('window') or {}).get('ok') and win.get('n_phases') == N_PHASES149
                and (win.get('smoke') or {}).get('pass') is True)


def checks_passed(out_dir=None):
    """Step 0 = three committed records: checks/identity, checks/window (this file), checks/eval (m149_scale_eval.py)."""
    d = pathlib.Path(out_dir or OUT_DIR) / 'checks'
    rec = {}
    for k in PARTS + ('eval',):
        f = d / k / 'checks.json'
        if not f.exists():
            return False
        rec[k] = json.loads(f.read_text())
    return bool(train_part_ok(rec) and rec['eval'].get('pass') is True)


# ------------------------------------------------------------------ models (fail-closed gates; independent of the wiring)
def short_dir(p):
    return RESULTS / SHORT_JOB / f'train-short-{p}' / f'm143_short_of_{p}'


def segment_dir(p, seg, results=RESULTS):
    return pathlib.Path(results) / JOBS[seg] / f'train-{SCALE}-{p}' / cand(p)


def model_file(p, seg, results=RESULTS):
    return segment_dir(p, seg, results) / f'cp1_model_phase{SEGMENTS[seg][2]}.pt'


def _gated_sha(mf, j):
    """sha of a chain-end model from its committed files: state == runner manifest (else None)."""
    sf, man_f = mf.parent / f'cp1_state_phase{j}.json', mf.parents[1] / 'SHA256SUMS'
    if not (mf.exists() and sf.exists() and man_f.exists()):
        return None
    st = json.loads(sf.read_text())
    man = {rel: h for h, _, rel in (x.partition('  ') for x in man_f.read_text().splitlines())}
    h = man.get(f'{mf.parent.name}/{mf.name}')
    return h if st.get('phase') == j and h is not None and st.get('model_sha256') == h else None


def committed_sha(p, seg, results=RESULTS):
    return _gated_sha(model_file(p, seg, results), SEGMENTS[seg][2])


def parent_dir(p, seg):
    return short_dir(p) if seg == 1 else segment_dir(p, 1)


def parent_model(p, seg):
    """Segment 1: SHORT-143 (pinned sha == file == state == manifest). Segment 2: this task's index-179 model (same gate)."""
    j = SEGMENTS[seg][0]
    mf = parent_dir(p, seg) / f'cp1_model_phase{j}.pt'
    h = _gated_sha(mf, j)
    if h is None or m143.sha256(mf) != h or (seg == 1 and h != SHORT_SHA[p]):
        raise SystemExit(f'M149 parent model gate failed for {p}, segment {seg}')
    return mf, h


# ------------------------------------------------------------------ wiring
def _seg():
    if _SEG['seg'] not in SEGMENTS:
        raise SystemExit('M149: no segment wired')
    return _SEG['seg']


def labels_source(p, i):
    """Committed labels / skill directory of index i >= 72: M106, M111, M139, M143 SHORT (126..143), M149 segment 1 (144..179)."""
    if i < 90:
        return m139.m111mod().m106_src(p)
    if i <= m139.START:
        return m139.late_src(p)
    if i <= m139.HI:
        return m139.lateh_path(p).parent
    return short_dir(p) if i <= SHORT_HI else segment_dir(p, 1)


def bind149():
    """M143's bind() on the rebound names; M87's budget line is M149's."""
    m87 = _M143_BIND()
    m87.M87_BUDGET = 29_000_000
    return m87


def apply149():
    """M139's apply139 (recipe + schedules through 125), M143 SHORT's schedule for 126..143, M149's for 144..215, N_PHASES 216, the
    difficulty of the one stage this phase process trains, the reserved ranges. Fails closed unless every cap is 10,000."""
    if m139._STATE != {'j': None, 'smoke': None}:
        raise SystemExit('M139 state set inside an M149 process')
    m75 = m139.apply139()
    m61, m67 = m75.m61, m75.m67
    base = m75.stage_of                                             # reset by apply139 on every call
    m75.stage_of = lambda j: base(j) if j <= m139.HI else chain_sd(j)[0]
    m61.N_PHASES = N_PHASES149
    m61.STAGE_OF_PHASE = [m75.stage_of(j) for j in range(N_PHASES149)]
    if any(m61.TRAIN_CAP.get(s) != CAP10 for s in (2, 3, 4, 5, 6)):
        raise SystemExit(f'unexpected training caps {m61.TRAIN_CAP}')
    st = m143._STATE
    sd = st['smoke'] if st['smoke'] is not None else scale_sd(st['j']) if st['j'] is not None else None
    if sd is not None:
        m67.STAGE_DIFF[sd[0]] = sd[1]
    for r in RESERVED:
        if r not in m61.FORBIDDEN_RANGES:
            m61.FORBIDDEN_RANGES = list(m61.FORBIDDEN_RANGES) + [r]
    m61.seed_audit()
    return m75


def wire114(arm=None):
    """M143's wire114 (M114's restore child and mechanism report) with the window source of the wired segment."""
    m114 = _M143_WIRE114(arm)
    blk, width = (SHORT_BLOCK, SHORT_WIDTH) if _seg() == 1 else (BLOCK149, BLOCK_WIDTH149)
    src = types.SimpleNamespace(BLOCK110=dict(blk), BLOCK_WIDTH110=width)
    m114.hn_sd, m114.m110mod = chain_sd, (lambda: src)
    return m114


def prepare149(a, R, bud, p, rec, names):
    """M143's prepare143 on the rebound sources; segment 2 continues the parent's committed episode counter."""
    ws = _M143_PREPARE(a, R, bud, p, rec, names)
    if ws is None:
        return None
    start = SEGMENTS[_seg()][0]
    nxt = 0 if _seg() == 1 else int(rec['parent']['m139_state']['next_episode_index'])
    for w in ws.values():
        f = w / f'state_phase{start}.json'
        st = json.loads(f.read_text())
        st.update(next_episode_index=nxt, note=f'M149 segment {_seg()}: episode counter starts at {nxt} in the M149 rollout block')
        f.write_text(json.dumps(st, indent=1) + '\n')
    rec.update(segment=_seg(), next_episode_index=nxt, driver_sha256=m143.sha256(__file__))
    return ws


def wire(seg):
    """Constants / names / sources of the pinned M143 module -> M149 segment `seg`."""
    start, lo, hi = SEGMENTS[seg]
    _SEG['seg'] = seg
    for k, v in dict(TASK_ID=TASK_ID, EXPERIMENT=EXPERIMENT, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, START=start, LO=lo, HI=hi,
                     N_PHASES143=N_PHASES149, SCHEDULE=dict(SCHEDULE), m143_sd=scale_sd, LONG=SCALE, ARMS=(SCALE,), CAPS=CAPS,
                     BLOCK143=dict(BLOCK149), BLOCK_WIDTH143=BLOCK_WIDTH149, LANE_A143=LANE_A149, RESERVED=RESERVED[1],
                     SMOKES=SMOKES, SMOKE_STEPS=SMOKE_STEPS, MECH_STAGES=(2, 4, 5, 6), JOBS={'checks': JOBS['checks'],
                                                                                           'train': JOBS[seg]},
                     TRAIN_DECISIONS=TRAIN_DECISIONS, TRAIN_JOB_STOP=TRAIN_JOB_STOP, ME=list(ME), cand=cand,
                     checks_passed=checks_passed, bind=bind149, apply143=apply149, wire114=wire114, prepare143=prepare149,
                     labels_source=labels_source, lateh_dir=lambda p: parent_dir(p, seg),
                     lateh_model=lambda p: parent_model(p, seg)).items():
        if not hasattr(m143, k):
            raise SystemExit(f'm143 has no {k}')
        setattr(m143, k, v)
    m139.CAP10_STAGES = CAP10_STAGES
    return m143


# ------------------------------------------------------------------ step 0, training parts
def smoke_result(cdir):
    """Plumbing smoke at index 144 (S3 Hard) through this driver's child: rows, stage, difficulty, cap, labels, seeds."""
    import numpy as np
    j = FIRST
    f = cdir / 'steps' / f'phase{j}.steps.jsonl.gz'
    if not f.exists() or not (cdir / 'skill' / f'phase{j}.json').exists():
        return {'pass': False, 'failed': 'no outputs'}
    steps = m139.wire114().read_gz(f)
    dif, sk, brec = (json.loads((cdir / k / f'phase{j}.json').read_text()) for k in ('difficulty', 'skill', 'bomb'))
    am = m143.amended_label_check(np.load(cdir / 'skill' / f'phase{j}.labels.npz')['skill'], brec, steps, sk.get('ok'))
    r = {'decisions': len(steps), 'stage_rows': sorted({x['stage'] for x in steps}), 'reported_difficulty': dif.get('reported'),
         'stage_ids': dif.get('stage_ids'), 'max_frames': sk.get('max_frames'), 'amended_label_check': am,
         'episodes': m143.episode_rows(steps), 'skill_buffer_parts': sk.get('skill_buffer_parts'), 'overrides': sk.get('overrides')}
    r['pass'] = bool(len(steps) == SMOKE_STEPS and r['stage_rows'] == [3] == dif.get('stage_ids') and dif.get('reported') == [HARD]
                     and sk.get('ok') and sk.get('max_frames') == CAP10 and sk.get('force_skill_none') is False and am['ok']
                     and all(m139.SMOKE_BLOCK139[0] <= e <= m139.SMOKE_BLOCK139[1] for e, _ in r['episodes']))
    return r


def cmd_checks(a):
    """Step 0, one training part (fail closed; before the preregistration)."""
    if a.part == 'window':
        wire(1)
    m75 = m143.bind().apply87()
    m67, vendor = m75.m67, vendor_of(m75.cpu_record()['model_name'])
    if a.part == 'identity' and vendor not in IDENTITY_BY_VENDOR:
        sys.exit(f'identity: no committed M143 SHORT phase for this CPU vendor ({vendor})')
    p = IDENTITY_BY_VENDOR[vendor] if a.part == 'identity' else WINDOW_PARENT
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, min(int(a.hard_stop), CHECKS_STOP[a.part]))
    bud.write()
    R = m75.Run(a)
    rec = {'task': TASK_ID, 'part': a.part, 'cpu': m75.cpu_record(), 'lineage': p,
           'parent_gates': {str(q): parent_model(q, 1)[1] for q in PARENTS},
           'pins': {f: m143.sha256(HERE / f) for f in PIN_FILES}, 'driver_sha256': m143.sha256(__file__),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')}}

    def done(ok, why=None):
        rec.update({'pass': bool(ok)}, **({'failed': why} if why else {}))
        rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
        m139._wj(out / 'checks.json', rec)
        print(json.dumps({k: rec.get(k) for k in ('part', 'pass', 'failed', 'decisions', 'identity_train', 'smoke')}, default=str))
        return 0 if ok else 1
    name = f'm149_{a.part}_of_{p}'
    ws = m143.prepare143(a, R, bud, p, rec, [name])                 # identity: M143's own prepare and restore child (118..125)
    if ws is None:
        return done(False, 'window restore failed')
    if a.part == 'identity':
        m114, j = m143.wire114(m143.SHORT), IDENTITY_INDEX
        m114.hn_src, m114.ME = short_dir, list(ME)
        cdir, src = out / 'identity_train' / name, short_dir(p)
        r = m114.identity_phase(a, R, bud, out, p, j, ws[name], cdir)
        theirs = update_stats(src / 'train.jsonl', j)
        r['update_stats_identical'] = bool(theirs) and update_stats(cdir / 'train.jsonl', j) == theirs
        r['updates_compared'] = len(theirs)
        made = json.loads((src.parent / 'runner_job.json').read_text())['cpu']['model_name']
        rec.update(identity_train={str(j): r}, committed_phase_cpu=made, same_vendor=vendor_of(made) == vendor)
        return done(rec['same_vendor'] and all(r.get(x) is True for x in m143.IDENT_KEYS + ('update_stats_identical',)))
    m61 = m143.bind().apply87().m61
    rec.update(n_phases=m61.N_PHASES, seed_audit=m61.seed_audit(), blocks={str(q): list(m61.block_of(q)) for q in PARENTS},
               schedule={str(j): [m61.phase_stage(j)] + list(scale_sd(j)) for j in range(FIRST, LAST + 1)},
               train_cap={str(k): v for k, v in m61.TRAIN_CAP.items()})
    cdir = out / 'smoke' / name
    (s, d), m114 = SMOKES[0], m143.wire114(SCALE)
    cmd = m114._phase_cmd(a, p, FIRST, ws[name], cdir, SCALE, ['--smoke-stage', str(s), '--smoke-difficulty', str(d),
                                                               '--smoke-steps', str(SMOKE_STEPS), '--smoke-warmup', '0'])
    rc = R.job(bud, 'smoke_s3h', SMOKE_STEPS, cmd, str(out / 'smoke_s3h.log'), 0)[0]
    rec['smoke'] = dict(smoke_result(cdir), rc=rc)
    return done(rc == 0 and rec['smoke']['pass'] and all(v[0] == v[1] for v in rec['schedule'].values()))


# ------------------------------------------------------------------ worker side
def train_integrity(seg, results=RESULTS):
    """M143's lineage report (manifest, window, parent, rows, schedule, caps, lengths, amended labels, seeds, model sha) per lineage,
    plus: segment 2 uses no rollout seed of segment 1; collapse signs per phase (report only)."""
    wire(seg)
    m143.LATEH_SHA = {p: parent_model(p, seg)[1] for p in PARENTS}
    per = {}
    for p in PARENTS:
        r = per[str(p)] = m143.lineage_report(p, SCALE, results)
        r['progress'] = progress(segment_dir(p, seg, results), seg)
        if seg == 2:
            prev = json.loads((OUT_DIR / 'train' / 'seg1.json').read_text())['per_lineage'][str(p)]['episodes_per_phase']
            a, b = ({e for v in x.values() for e, _ in v} for x in (prev, r['episodes_per_phase']))
            r['new_seeds_ok'] = not a & b
            r['pass'] = bool(r['pass'] and r['new_seeds_ok'])
    return {'segment': seg, 'per_lineage': per, 'pass': all(r['pass'] for r in per.values()),
            'decisions': sum(r['decisions'] for r in per.values())}


def progress(d, seg):
    """Report only: last-update entropy / value loss / explained variance, override rate and rule-Bomb count of every phase."""
    rows, out = {}, {}
    for r in map(json.loads, (d / 'train.jsonl').read_text().splitlines()):
        rows.setdefault(r['phase'], []).append(r)
    for j in range(SEGMENTS[seg][1], SEGMENTS[seg][2] + 1):
        f = d / 'skill' / f'phase{j}.json'
        if j not in rows or not f.exists():
            continue
        s, x = json.loads(f.read_text()), rows[j]
        out[str(j)] = {'sd': list(scale_sd(j)), **{k: sum(float(q[k]) for q in x) / len(x) for k in ('entropy', 'value_loss',
                                                                                                    'explained_variance')
                                                   if all(q.get(k) is not None for q in x)},
                       'override_rate_alive': s.get('override_rate_alive'), 'rule_bombs': s.get('confirmed')}
    return out


def dataset_card(seg, results=RESULTS):
    d = pathlib.Path(results) / JOBS[seg]
    start, lo, hi = SEGMENTS[seg]
    files = sorted(str(f.relative_to(HERE)) for f in d.glob(f'train-{SCALE}-*/*/labels/phase*.npz'))
    return {'name': f'M149 SCALE continuation training rollouts and labels, segment {seg}', 'task': TASK_ID, 'arm': SCALE,
            'segment': seg, 'created_by': 'lane A worker', 'source': 'GitHub-hosted runner jobs ' + JOBS[seg],
            'parents': f'{"M143 SHORT" if seg == 1 else "M149 SCALE"} index-{start} (3 lineages), sha256 ' + json.dumps(
                {str(p): parent_model(p, seg)[1] for p in PARENTS}),
            'seeds': {'rollouts': {str(p): [BLOCK149[p], BLOCK149[p] + BLOCK_WIDTH149 - 1] for p in PARENTS}},
            'schedule': f'indices {lo}..{hi}, j mod 12: ' + ', '.join(f'{k} S{s} d{x}' for k, (s, x) in SCHEDULE.items()),
            'decisions_per_phase': m143.PHASE_DECISIONS, 'train_cap_frames': {str(k): v for k, v in CAPS[SCALE].items()},
            'labels': {'movement': 'v3.1 (Stage 3) / v3-m3 (Stages 2, 4, 5, 6), replaced by the S30F action on overrides',
                       'skill': 'M98 rule: 1 on rule-Bomb decisions (request AND Bomb valid under the native mask)'},
            'aux_fifo_start': f'indices {start - 7}..{start} of the parent chain (digest-checked replay)',
            'excluded': 'dev 42152-42167, the sealed range, pipelines 175900-175999, CP2 179000-179999',
            'files_labels_npz': files, 'licence': 'project-internal research data'}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'phase':
        j, p = (int(argv[argv.index(k) + 1]) for k in ('--phase', '--parent'))
        if '--identity' in argv:                                    # M143's OWN phase child, unwired: SHORT, index 126 only
            argv.remove('--identity')
            i = argv.index('--arm')
            if argv[i + 1] != 'hn' or j != IDENTITY_INDEX or p not in IDENTITY_BY_VENDOR.values():
                sys.exit('identity: M143 SHORT index 126 of the IDENTITY_BY_VENDOR lineages only')
            argv[i + 1] = m143.SHORT
            return m143.cmd_phase(argv)
        wire(segment_of(j))
        return m143.cmd_phase(argv)
    if argv and argv[0] == 'restore':
        wire(segment_of_window(int(argv[argv.index('--phase') + 1])))
        return m143.wire114().cmd_restore(argv)
    if argv and argv[0] == 'm149-eval-checks':                      # one fan-out spec has one entry point: same job, eval driver
        import m149_scale_eval
        return m149_scale_eval.main(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m149-checks', 'm149-train'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=TRAIN_JOB_STOP)
        s.add_argument('--wall-limit-s', type=float, default=m143.JOB_WALL_S)
        if name == 'm149-checks':
            s.add_argument('--part', choices=list(PARTS), required=True)
        else:
            s.add_argument('--parent', required=True)
            s.add_argument('--arm', choices=[SCALE], default=SCALE)
            s.add_argument('--segment', type=int, choices=list(SEGMENTS), required=True)
    s = sub.add_parser('train-report')
    s.add_argument('--segment', type=int, choices=list(SEGMENTS), required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode == 'm149-checks':
        return cmd_checks(a)
    if a.mode == 'm149-train':
        if a.hard_stop > TRAIN_JOB_STOP:
            sys.exit('per-job hard stop above the line')
        if a.segment == 2 and not segment1_passed():
            sys.exit('M149 segment 2 needs the passing, committed segment-1 integrity report')
        wire(a.segment)
        return m143.cmd_train(a)
    r = train_integrity(a.segment)
    m139._wj(pathlib.Path(a.out_dir) / 'train' / f'seg{a.segment}.json', r)
    m139._wj(pathlib.Path(a.out_dir) / 'train' / f'seg{a.segment}' / 'DATASET_CARD.json', dataset_card(a.segment))
    print(json.dumps({'segment': a.segment, 'pass': r['pass'], 'decisions': r['decisions'],
                      'per_lineage': {p: {k: v for k, v in x.items() if isinstance(v, (bool, int, float, str))}
                                      for p, x in r['per_lineage'].items()}}, indent=1))
    return 0 if r['pass'] else 1


def segment1_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'train' / 'seg1.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


if __name__ == '__main__':
    sys.exit(main())
