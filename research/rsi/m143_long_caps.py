#!/usr/bin/env python3
"""M143 (LONG, lane A): training episodes that reach the late stage halves -- TRAINING driver (evaluation: m143_long_eval.py).

Brief claude/taisei-rsi-worker-brief-20261215-c.md lane A 2 (supervisor Cycle 101).
H143: letting Stage 4 / 5 / 6 training episodes run to the evaluation cap lifts the frontier stack on S4H, S5E and S6E more
than the same training with the 10k cap.

THIN WRAPPER over the pinned M139 driver (m139_hard_exposure.py e995749b..., never edited) and through it the pinned
m111 / m114 / m106 / m90 / m87 / m75 / m67 / m61 phase process. Two matched arms per lineage (48500 / 48600 / 48700):
  * parent of both = LATEH-125 (M139's committed cp1_model_phase125.pt, model + Adam; gate: pinned sha of T-20261128-456 ==
    file == state == runner manifest); movement + skill aux FIFO = M139's indices 118..125, digest-checked replay;
  * both continue on indices 126..143 with the M139 recipe byte for byte and ONE shared schedule, j mod 6:
        0 S3 Hard, 1 S5 Easy, 2 S4 Hard, 3 S3 Hard, 4 S6 Easy, 5 S4 Hard   (S3H 6, S4H 6, S5E 3, S6E 3 phases)
    the same rollout seed blocks and torch seeds;
  * SHORT = all training caps as M139 (10,000). LONG = the ONLY difference m61.TRAIN_CAP: S4 20,000, S5 = S6 = 30,000
    (S3 stays 10,000). 25,088 decisions per phase in both arms. A phase starts with a fresh episode (as everywhere in this
    chain), so one training episode can hold at most 25,088 decisions: the 30,000 cap means "to the end of the phase".
  Phase 126 (S3 Hard) has identical settings in both arms, so its rollouts must be identical (checked on the outputs).
Constants rebound on top of M139's apply: m75.stage_of, m61.STAGE_OF_PHASE, m67.STAGE_DIFF of the one stage a phase process
  trains, m61.N_PHASES 126 -> 144, m61.TRAIN_CAP (LONG only), rollout blocks, names, index range, budget.
Window replay: the pinned M114 restore child with its source rebound to M139's committed outputs (constants / accessors only).
  `prepare143` is M114's prepare with three label sources (M106 / M111 / M139) and M139's state file name.
Step 0: window restore at 125 (118..125) and at 107 (100..107, M139's own prepare); identity of the training child = M139's OWN
  phase child on indices 108 / 109 of 48600 == its committed phases (109's committed rollouts are sampled from the index-108
  model, so they verify the 108 update); LONG smoke phases S6 Easy (cap 30,000) and S4 Hard (cap 20,000) at index 126 on the
  standing smoke seeds 47900+, where an episode must continue past decision 10,000 with labels and masks valid.
M143 Amendment A (supervisor ruling, Cycle 102, brief 2026-12-15-d; before any trained-arm val episode): the label condition of
  the training report (`labels_ok`) accepts a label on a not-alive state iff it is a Bomb the game accepted (amended_label_check).
Modes: phase / restore (children), m143-checks (step 0, training part), m143-train (runner), train-report / dataset-card.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import sys
import threading
import time
import types

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))

TASK_ID, EXPERIMENT = 'M143', 'E46longcaps'
PREREG_MARK = 'M143 preregistration'
OUT_DIR = HERE / 'evidence' / 'm143_long_caps_20261215'
RESULTS = HERE / 'fanout' / 'results'
M139_SHA256 = 'e995749bf4e630c5f8892c3ae9b280a629a4ee7878690659ff141b9fdc0f6a9e'


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


if sha256(HERE / 'm139_hard_exposure.py') != M139_SHA256:
    raise SystemExit('M143: the pinned m139_hard_exposure.py differs')
import m139_hard_exposure as m139  # noqa: E402  (pinned; pins m111 / m114 / m106 / m109 itself)

# LATEH-125 (ledger T-20261128-456 metrics.lateh_125_sha256; tested)
LATEH_SHA = {48500: '0fadac91a48be434e7c835817fbb96c8eaa1b7399002eb200e121128965227cc',
             48600: '0ef4aed2e4fae08668dfda3b08546e8d438e1c8019a4ec7f66cfb4b7585174b0',
             48700: '42e9fd94829b7e8a2750bdce9d4431274b3bcb7b8c8c61017095d1abd31465fe'}
PARENTS = [48500, 48600, 48700]
SHORT, LONG = 'short', 'long'
ARMS = (SHORT, LONG)
START, LO, HI = 125, 126, 143
N_PHASES143 = HI + 1                                  # 144
EASY, HARD = 1, 3
SCHEDULE = {0: (3, HARD), 1: (5, EASY), 2: (4, HARD), 3: (3, HARD), 4: (6, EASY), 5: (4, HARD)}   # j mod 6 (brief)
CAP10 = 10_000
CAPS = {SHORT: {3: CAP10, 4: CAP10, 5: CAP10, 6: CAP10}, LONG: {3: CAP10, 4: 20_000, 5: 30_000, 6: 30_000}}
BLOCK143 = {48500: 171000, 48600: 171200, 48700: 171400}
BLOCK_WIDTH143 = 200
LANE_A143 = (170000, 179999)
RESERVED = (174000, 174999)                           # validation + pipelines: never a rollout seed
SMOKE_STEPS = 14_336                                  # 28 rollouts of 512
SMOKES = ((6, EASY), (4, HARD))
SMOKE_LONG_STAGE = 6                                  # its smoke must contain an episode longer than 10,000 decisions
IDENTITY_TRAIN = (48600, (108, 109))
PHASE_DECISIONS = 25_088
WINDOW_DECISIONS = 8 * PHASE_DECISIONS                # 200,704
TRAIN_DECISIONS = (HI - LO + 1) * PHASE_DECISIONS     # 451,584
TRAIN_JOB_STOP = 653_000                              # worst 652,288
CHECKS_STOP = 482_000                                 # 2 windows + 2 phases + 2 smokes = 480,256
MECH_STAGES, MECH_MIN_SHARE = (4, 5, 6), 0.25         # mechanism gate (brief): LONG decisions past frame 10,000
JOB_WALL_S = 4.75 * 3600
JOBS = {'checks': 'm143-step0-20261215', 'train': 'm143-train-20261215'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_STATE = {'j': None, 'smoke': None, 'arm': None}


def cand(p, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return f'm143_{arm}_of_{p}'


# ------------------------------------------------------------------ pure rules (tested)
def m143_sd(j):
    """(stage, difficulty) of index j in 126..143: SCHEDULE[j mod 6], the same in both arms."""
    if not LO <= j <= HI:
        raise ValueError('M143 trains indices 126..143')
    return SCHEDULE[j % 6]


def past_cap_share(ep_lengths):
    """Share of decisions whose index inside their episode is >= 10,000 (ep_lengths: decisions per episode)."""
    n = sum(ep_lengths)
    return sum(max(0, x - CAP10) for x in ep_lengths) / n if n else 0.0


def prereg_id(events=None):
    for e in (m139._ledger_events() if events is None else events):
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK):
            return e['event_id']
    return None


IDENT_KEYS = ('steps_identical', 'labels_identical', 'skill_rows_identical', 'bomb_record_identical',
              'skill_summary_identical')


def train_part_ok(r):
    ident, smoke = r.get('identity_train') or {}, r.get('smoke') or {}
    return bool((r.get('window') or {}).get('ok') and (r.get('window_at_107') or {}).get('ok')
                and sorted(ident) == [str(j) for j in IDENTITY_TRAIN[1]]
                and all(ident[k].get(x) is True for k in ident for x in IDENT_KEYS)
                and r.get('n_phases') == N_PHASES143
                and all(smoke.get(f's{s}', {}).get('pass') is True for s, _ in SMOKES)
                and smoke.get(f's{SMOKE_LONG_STAGE}', {}).get('continues_past_10k') is True)


def checks_passed(out_dir=None):
    """Step 0 = two committed records: checks/train (this file) and checks/eval (m143_long_eval.py)."""
    d = pathlib.Path(out_dir or OUT_DIR) / 'checks'
    rec = {}
    for k in ('train', 'eval'):
        f = d / k / 'checks.json'
        if not f.exists():
            return False
        rec[k] = json.loads(f.read_text())
    return bool(train_part_ok(rec['train']) and rec['eval'].get('pass') is True)


# ------------------------------------------------------------------ wiring
def bind():
    """M139's bind() (pins checked), then M143's names, blocks, index range and budget; re-entry comes here."""
    import m90_scale_distill as m90
    m87 = m139.bind()
    m87.TASK_ID, m87.EXPERIMENT, m87.PREREG_MARK = TASK_ID, EXPERIMENT, PREREG_MARK
    m87.prereg_id = prereg_id
    m87.OUT_DIR = OUT_DIR
    m87.BLOCK87, m87.BLOCK_WIDTH87, m87.LANE_B = dict(BLOCK143), BLOCK_WIDTH143, LANE_A143
    m87.START, m87.LO, m87.HI = START, LO, HI
    m87.ME = list(ME)
    m87.M87_BUDGET = 19_000_000
    m87.apply87 = apply143
    m90.bind, m90.ME = bind, list(ME)
    return m87


def apply143():
    """M139's apply139 (recipe + schedules through 125), then the M143 schedule for 126..143, N_PHASES 144, the difficulty
    of the one stage this phase process trains, the arm's TRAIN_CAP (no arm set: M139's 10k caps) and the reserved range."""
    if m139._STATE != {'j': None, 'smoke': None}:
        raise SystemExit('M139 state set inside an M143 process')
    m75 = m139.apply139()
    m61, m67 = m75.m61, m75.m67
    base = m75.stage_of                                  # reset by apply139 on every call
    m75.stage_of = lambda j: base(j) if j <= START else m143_sd(j)[0]
    m61.N_PHASES = N_PHASES143
    m61.STAGE_OF_PHASE = [m75.stage_of(j) for j in range(N_PHASES143)]
    if any(m61.TRAIN_CAP.get(s) != c for s, c in CAPS[SHORT].items()):
        raise SystemExit(f'unexpected M139 training caps {m61.TRAIN_CAP}')
    if _STATE['arm'] is not None:
        m61.TRAIN_CAP.update(CAPS[_STATE['arm']])
    sd = _STATE['smoke'] if _STATE['smoke'] is not None else \
        m143_sd(_STATE['j']) if _STATE['j'] is not None and _STATE['j'] > START else None
    if sd is not None:
        m67.STAGE_DIFF[sd[0]] = sd[1]
    if RESERVED not in m61.FORBIDDEN_RANGES:
        m61.FORBIDDEN_RANGES = list(m61.FORBIDDEN_RANGES) + [RESERVED]
    m61.seed_audit()
    return m75


# ------------------------------------------------------------------ models (fail-closed gates)
def lateh_dir(p):
    return m139.lateh_path(p).parent


def lateh_model(p):
    """LATEH-125: file sha == pinned (T-456) == state == M139 runner manifest."""
    mf = m139.lateh_path(p)
    h = sha256(mf)
    if h != LATEH_SHA[p] or m139.lateh_committed_sha(p) != h:
        raise SystemExit(f'LATEH-125 sha256 gate failed for {p}')
    return mf, h


def model_file(p, arm, results=RESULTS):
    return pathlib.Path(results) / JOBS['train'] / f'train-{arm}-{p}' / cand(p, arm) / f'cp1_model_phase{HI}.pt'


def committed_sha(p, arm, results=RESULTS):
    """Index-143 sha from the committed training outputs: state == runner manifest (else None)."""
    mf = model_file(p, arm, results)
    sf, man_f = mf.parent / f'cp1_state_phase{HI}.json', mf.parents[1] / 'SHA256SUMS'
    if not (mf.exists() and sf.exists() and man_f.exists()):
        return None
    st = json.loads(sf.read_text())
    man = {rel: h for h, _, rel in (x.partition('  ') for x in man_f.read_text().splitlines())}
    h = man.get(f'{cand(p, arm)}/cp1_model_phase{HI}.pt')
    return h if st.get('phase') == HI and h is not None and st.get('model_sha256') == h else None


def wire114(arm=None):
    """The pinned M114 driver with its source rebound to M139's committed LATEH outputs (restore child, phase identity,
    mechanism report; its own prepare is not used for the 125 window, see prepare143)."""
    m114 = m139.wire114()
    src = types.SimpleNamespace(BLOCK110=dict(m139.BLOCK139), BLOCK_WIDTH110=m139.BLOCK_WIDTH139)
    for k, v in dict(TASK_ID=TASK_ID, EXPERIMENT=EXPERIMENT, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, START=START, LO=LO,
                     HI=HI, CP1_INDEX=HI, ME=list(ME), bind=bind, hn_src=lateh_dir, hn_sd=m139.lateh_sd,
                     m110mod=lambda: src, prereg_id=prereg_id, mix_sd=m143_sd, IDENTITY_TRAIN=IDENTITY_TRAIN,
                     cand=(lambda p, who=None: cand(p, arm))).items():
        if not hasattr(m114, k):
            raise SystemExit(f'm114 has no {k}')
        setattr(m114, k, v)
    return m114


def labels_source(p, i):
    """Committed labels / skill directory of index i >= 72: M106 ARM-B 72..89, M111 ARM-L 90..107, M139 LATEH 108..125."""
    if i < 90:
        return m139.m111mod().m106_src(p)
    return m139.late_src(p) if i <= m139.START else lateh_dir(p)


def prepare143(a, R, bud, p, rec, names):
    """Shared window 118..125 (digest-checked replay of M139's committed steps logs) and one work dir per name at index 125:
    LATEH-125 model + Adam, episode counter 0 in the M143 block, Y of every index, S / K of 72.., X / M / Y / S / K of the
    window. Returns {name: work dir} or None."""
    import numpy as np
    import m90_scale_distill as m90
    m114 = wire114()
    m87 = bind()
    m75 = m87.m75mod()
    work0 = pathlib.Path(a.work_dir)
    mf, h = lateh_model(p)
    st = json.loads((lateh_dir(p) / f'cp1_state_phase{START}.json').read_text())

    def labels_file(i):
        if i < 48:
            return m75.phase_labels_file(p, i)
        return (m90.m87_src(p) if i < 72 else labels_source(p, i)) / 'labels' / f'phase{i}.npz'
    sizes = [len(np.load(labels_file(i))['v31']) for i in range(START + 1)]
    win = m75.window_indices(sizes)
    if win != list(range(START - 7, START + 1)) or not m75.m54_droppable(sizes) or m114.M106_LO != 72:
        sys.exit(f'unexpected FIFO window {win}')
    shared = work0 / f'window_{p}_at{START}'
    shared.mkdir(parents=True, exist_ok=True)
    m75._threads([(R.job, (bud, f'restore_{p}_phase{i}', m75.m61.PHASE,
                           ME + ['restore', '--library', a.library, '--resource-path', a.resource_path, '--parent',
                                 str(p), '--phase', str(i), '--out', str(shared / f'phase{i}')],
                           str(shared / f'restore_phase{i}.log'), 1))
                  for i in win if not (shared / f'phase{i}.summary.json').exists()])
    sums = {str(i): json.loads((shared / f'phase{i}.summary.json').read_text()) for i in win
            if (shared / f'phase{i}.summary.json').exists()}
    rec['window'] = {'indices': win, 'summaries': sums,
                     'ok': len(sums) == len(win) and all(s['digest_mismatches'] == 0 and s['max_frames'] == CAP10
                                                         for s in sums.values())}
    if not rec['window']['ok']:
        return None
    rec['parent'] = {'model': str(mf.relative_to(ROOT)), 'sha256': h, 'm139_state': st}
    out = {}
    for name in names:
        w = out[name] = work0 / name
        w.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(mf, w / f'model_phase{START}.pt')
        (w / f'state_phase{START}.json').write_text(json.dumps(
            {'model_sha256': h, 'next_episode_index': 0, 'phase': START, 'source': str(mf.relative_to(ROOT)),
             'note': 'M143: episode counter restarts at 0 in the new rollout block'}, indent=1) + '\n')
        for i in range(START + 1):
            if i in win:
                for suf in ('X.npy', 'M.npy', 'Y.npy', 'S.npy', 'K.npy', 'summary.json'):
                    os.link(shared / f'phase{i}.{suf}', w / f'phase{i}.{suf}')
                continue
            np.save(w / f'phase{i}.Y.npy', np.load(labels_file(i))['v31'].astype(np.int64))
            if i >= m114.M106_LO:
                z = np.load(labels_source(p, i) / 'skill' / f'phase{i}.labels.npz')
                np.save(w / f'phase{i}.S.npy', z['skill'].astype(np.int8))
                np.save(w / f'phase{i}.K.npy', z['mask'].astype(bool))
    return out


# ------------------------------------------------------------------ children
def cmd_phase(argv):
    """--arm short / long: one M143 phase (126..143, after the preregistration; or a step-0 LONG smoke phase at 126).
    --arm hn --identity (M114's identity command line): M139's OWN pinned phase child unchanged, 108 / 109 of 48600 only."""
    argv = list(argv)
    pop = m139.wire114()._pop
    arm = pop(argv, '--arm')
    identity = bool(pop(argv, '--identity', flag=True))
    j = int(argv[argv.index('--phase') + 1])
    p = int(argv[argv.index('--parent') + 1])
    if identity:
        if arm != 'hn' or p != IDENTITY_TRAIN[0] or j not in IDENTITY_TRAIN[1]:
            sys.exit('identity: M139 wiring, indices 108-109 of lineage 48600 only')
        return m139.cmd_phase(argv + ['--arm', 'mix'])
    if arm not in ARMS:
        sys.exit('--arm short | long (or hn with --identity)')
    smoke_diff = pop(argv, '--smoke-difficulty')
    _STATE.update(j=j, arm=arm)
    if '--smoke-stage' in argv:
        s = int(argv[argv.index('--smoke-stage') + 1])
        if smoke_diff is None or (s, int(smoke_diff)) not in SMOKES or j != LO or arm != LONG:
            sys.exit('smoke: LONG arm, S6 Easy / S4 Hard at index 126 only')
        _STATE['smoke'] = (s, int(smoke_diff))
        m109 = m139.m109mod()
        m109.NEW_STAGES = tuple(m139.CAP10_STAGES)       # parser choices only (m61's --smoke-stage)
        m109.widen_smoke_choices()
    m87 = bind()
    if _STATE['smoke']:
        m87.prereg_id = lambda: 'checks'                 # step 0 only: smoke phases (never counted)
    else:
        if prereg_id() is None:
            sys.exit('M143 training phases need the M143 preregistration in the ledger')
        if not checks_passed():
            sys.exit('M143 training phases need the passing step-0 checks')
        m143_sd(j)                                       # raises outside 126..143
    m139.m106mod().install106('bomb', p, j, argv[argv.index('--work-dir') + 1], argv[argv.index('--cdir') + 1])
    return m87.cmd_phase(argv + ['--arm', 'ctrl'])       # M87's own S30 shield is NOT installed, as M111 / M139


# ------------------------------------------------------------------ runner: step-0 training checks
def episode_rows(steps):
    """[(episode seed, decisions)] in order."""
    out = []
    for r in steps:
        if not out or out[-1][0] != r['ep']:
            if r['k'] != 0:
                raise ValueError('episode does not start at k = 0')
            out.append([r['ep'], 0])
        if r['k'] != out[-1][1]:
            raise ValueError('gap in an episode')
        out[-1][1] += 1
    return [tuple(x) for x in out]


def smoke_result(cdir, s, diff):
    """Acceptance of one LONG smoke phase: stage / difficulty at every state, cap == the LONG cap inside the env, consistent
    rows and rule-Bomb labels, standing smoke seeds; and the rows past decision 10,000 of an episode (if any): labels present,
    a native movement label mask and skill mask for each of them."""
    import numpy as np
    m114, m111 = m139.wire114(), m139.m111mod()
    f = cdir / 'steps' / f'phase{LO}.steps.jsonl.gz'
    if not f.exists() or not (cdir / 'skill' / f'phase{LO}.json').exists():
        return {'pass': False, 'failed': 'no outputs'}
    steps = m114.read_gz(f)
    dif, sk, brec = (json.loads((cdir / k / f'phase{LO}.json').read_text()) for k in ('difficulty', 'skill', 'bomb'))
    z = np.load(cdir / 'skill' / f'phase{LO}.labels.npz')
    lab = np.load(cdir / 'labels' / f'phase{LO}.npz')['v31']
    lc = m111.smoke_label_check(z['skill'], brec)
    eps = episode_rows(steps)
    late = [i for i, x in enumerate(steps) if x['k'] >= CAP10]

    def valid(idx):
        return sum(1 for i in idx if steps[i]['label_mask_valid']) / len(idx) if idx else None
    r = {'decisions': len(steps), 'episodes': eps, 'max_frames': sk.get('max_frames'), 'cap_expected': CAPS[LONG][s],
         'stage_rows': sorted({x['stage'] for x in steps}), 'skill_ok': sk.get('ok'),
         'difficulty_check': {k: dif.get(k) for k in ('configured_difficulty', 'resets', 'pre_step_states_checked',
                                                      'reported', 'stage_ids')},
         'overrides': sk.get('overrides'), 'rule_bombs': sk.get('confirmed'), 'label_check': lc,
         'label_mask_valid_share': valid(range(len(steps))), 'late_rows': len(late),
         'late_label_mask_valid_share': valid(late), 'late_alive': sum(1 for i in late if steps[i]['alive']),
         'late_labels_in_range': all(0 <= int(lab[i]) < 18 and int(lab[i]) == int(steps[i]['v31']) for i in late),
         'late_skill_mask_none_allowed': bool(z['mask'][late][:, 0].all()) if late else None}
    r['continues_past_10k'] = bool(late and max(n for _, n in eps) > CAP10 and r['late_labels_in_range']
                                   and r['late_skill_mask_none_allowed'] and r['late_label_mask_valid_share'] > 0.5)
    r['pass'] = bool(len(steps) == SMOKE_STEPS == len(lab) and r['stage_rows'] == [s] and dif.get('reported') == [diff]
                     and dif.get('stage_ids') == [s] and dif.get('pre_step_states_checked') == SMOKE_STEPS
                     and sk.get('ok') and sk.get('stage') == s and sk.get('difficulty') == diff
                     and sk.get('max_frames') == CAPS[LONG][s] and sk.get('force_skill_none') is False and lc['ok']
                     and all(m139.SMOKE_BLOCK139[0] <= e <= m139.SMOKE_BLOCK139[1] for e, _ in eps))
    return r


def cmd_checks(a):
    """Step 0, training part (fail closed; before the preregistration)."""
    m75 = m139.bind().apply87()
    m67 = m75.m67
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, min(int(a.hard_stop), CHECKS_STOP))
    bud.write()
    R = m75.Run(a)
    p = IDENTITY_TRAIN[0]
    rec = {'task': TASK_ID, 'cpu': m75.cpu_record(), 'lateh_gates': {str(q): lateh_model(q)[1] for q in PARENTS},
           'pins': {f: sha256(HERE / f) for f in ('m139_hard_exposure.py', 'm111_late_exposure.py', 'm114_mix_curriculum.py',
                                                  'm106_learned_bomb.py', 'm109_stage_exposure.py', 'm90_scale_distill.py',
                                                  'm87_shield_distill.py', 'm75_scale_ppo.py', 'm67_v4_demo_ppo.py',
                                                  'm61_stage3_ppo.py', 'tti_shield_bomb.py', 'tti_shield_ext.py',
                                                  'm98_shield_bomb.py')},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')}}

    def done(ok, why=None):
        rec.update({'pass': bool(ok)}, **({'failed': why} if why else {}))
        rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
        m139._wj(out / 'checks.json', rec)
        return 0 if ok else 1
    # (1) M139's own work dir at index 107 for the identity of its phase child (M139's prepare, M139 wiring)
    r107 = {}
    wi = m139.wire114().prepare(a, R, bud, p, r107, m139.START, f'm143_ident_of_{p}')
    rec['window_at_107'] = r107.get('window')
    if wi is None:
        return done(False, 'window restore (107) failed')
    # (2) M143 wiring: window 118..125, two smoke work dirs
    ws = prepare143(a, R, bud, p, rec, [f'm143_smoke{s}_of_{p}' for s, _ in SMOKES])
    if ws is None:
        return done(False, 'window restore (125) failed')
    m114 = wire114()
    m61 = bind().apply87().m61
    rec.update(n_phases=m61.N_PHASES, seed_audit=m61.seed_audit(), blocks={str(q): list(m61.block_of(q)) for q in PARENTS},
               schedule={str(j): [m61.phase_stage(j)] + list(m143_sd(j)) for j in range(LO, HI + 1)}, caps=CAPS)
    ident, smoke = {}, {}

    def run_ident():
        cdir = out / 'identity_train' / f'm143_ident_of_{p}'
        for j in IDENTITY_TRAIN[1]:
            ident[str(j)] = m114.identity_phase(a, R, bud, out, p, j, wi, cdir)

    def run_smoke(s, diff):
        cdir = out / 'smoke' / f'm143_smoke{s}_of_{p}'
        cmd = m114._phase_cmd(a, p, LO, ws[f'm143_smoke{s}_of_{p}'], cdir, LONG,
                              ['--smoke-stage', str(s), '--smoke-difficulty', str(diff), '--smoke-steps',
                               str(SMOKE_STEPS), '--smoke-warmup', '0'])
        rc = R.job(bud, f'smoke_s{s}', SMOKE_STEPS, cmd, str(out / f'smoke_s{s}.log'), 0)[0]
        smoke[f's{s}'] = {'rc': rc, 'cdir': cdir}
    ths = [threading.Thread(target=run_smoke, args=x) for x in SMOKES] + [threading.Thread(target=run_ident)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    rec.update(identity_train=ident, smoke={f's{s}': dict(smoke_result(smoke[f's{s}']['cdir'], s, d),
                                                          rc=smoke[f's{s}']['rc']) for s, d in SMOKES})
    rc = done(train_part_ok(rec))
    print(json.dumps({k: rec[k] for k in ('pass', 'decisions', 'identity_train', 'smoke')}, default=str))
    return rc


# ------------------------------------------------------------------ runner: window + chain 126..143 of one arm
def cmd_train(a):
    if prereg_id() is None:
        sys.exit('M143 training needs the M143 preregistration in the ledger')
    if not checks_passed():
        sys.exit('M143 training needs the passing step-0 checks')
    p, arm = int(a.parent), a.arm
    if p not in PARENTS or arm not in ARMS:
        sys.exit('unknown lineage / arm')
    import m90_scale_distill as m90
    m75 = bind().apply87()
    m61, m67 = m75.m61, m75.m67
    out, t0, name = pathlib.Path(a.out_dir), time.time(), cand(p, arm)
    rec = {'task': TASK_ID, 'arm': arm, 'parent_lineage': p, 'cpu': m75.cpu_record(), 'prereg': prereg_id(),
           'starts_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'block': list(m61.block_of(p)),
           'schedule': {str(j): list(m143_sd(j)) for j in range(LO, HI + 1)}, 'caps': CAPS[arm],
           'pins': {'m139': M139_SHA256, 'm111': m139.M111_SHA256, 'm114': m139.M114_SHA256, 'm106': m139.M106_SHA256}}
    (out / 'train').mkdir(parents=True, exist_ok=True)
    runner = out / 'train' / f'runner_{arm}_{p}.json'
    bud = m67.Budget(out / 'train' / f'budget_{arm}_{p}.json', 0, int(a.hard_stop))
    bud.write()
    R = m75.Run(a)
    ws = prepare143(a, R, bud, p, rec, [name])
    if ws is None:
        m139._wj(runner, rec)
        sys.exit('window restore failed')
    w, cdir, last = ws[name], out / name, START
    cdir.mkdir(parents=True, exist_ok=True)
    m114 = wire114(arm)
    for j in range(LO, HI + 1):
        if time.time() - t0 > a.wall_limit_s:
            bud.note({'job': f'{name}_phase{j}', 'skipped': 'wall_limit'})
            break
        rc, _ = R.job(bud, f'train_{name}_phase{j}', m61.PHASE, m114._phase_cmd(a, p, j, w, cdir, arm),
                      str(w / f'phase{j}.log'), 0)
        if rc != 0 or not (w / f'state_phase{j}.json').exists():
            bud.note({'job': f'{name}_phase{j}', 'stopped': 'phase failed', 'rc': rc})
            if (w / f'phase{j}.log').exists():
                shutil.copyfile(w / f'phase{j}.log', cdir / f'failed_phase{j}.log')
            break
        last = j
    r = {'last_completed_index': last, 'complete': last == HI}
    if last >= LO:
        tag = 'cp1' if last == HI else 'resume'
        m90._save_ckpt(w, cdir, last, tag)
        r['checkpoint'] = f'{tag}_model_phase{last}.pt'
    rec.update(chain=r, finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), wall_s=round(time.time() - t0, 1),
               decisions=sum(json.loads(bud.path.read_text())['charged'].values()))
    m139._wj(runner, rec)
    return 0 if r['complete'] else 1


# ------------------------------------------------------------------ worker side
def amended_label_check(labels, bomb_rec, steps, rows_ok):
    """M143 Amendment A, one phase (pure; tested): check_phase_rows ok AND labels = 1 exactly on the confirmed Bombs (same
    decisions, hence the same number) AND every label on a not-alive state is a Bomb the game accepted (stock falls, alive
    after the step, no death counted on that step). A state counts as not alive if the steps log or the Bomb record says so."""
    lab1 = [g for g, x in enumerate(labels) if int(x) == 1]
    bombs = {int(b['step']): b for b in bomb_rec.get('bombs', [])}
    conf = sorted(g for g, b in bombs.items() if int(b.get('bombs_used_delta', 0)) > 0)
    dead, refused = [], []
    for g in lab1:
        b, x = bombs.get(g), steps[g]
        if x['alive'] and (b is None or b['alive'][0]):
            continue
        dead.append(g)
        if not (b is not None and int(b['bombs_after']) < int(b['bombs_before']) and b['alive'][1] and x['post_alive']
                and int(x['post_deaths']) == int(x['pre_deaths'])):
            refused.append(g)
    return {'labels': len(lab1), 'confirmed': len(conf), 'labels_equal_confirmed': lab1 == conf, 'rows_ok': bool(rows_ok),
            'not_alive_labels': dead, 'not_alive_not_accepted': refused,
            'ok': bool(rows_ok and len(labels) == len(steps) and lab1 == conf and not refused)}


def lineage_report(p, arm, results=RESULTS):
    """One chain: runner manifest, completeness, window, rows / stage / difficulty / cap / labels / seeds of every phase,
    episode lengths, share of decisions past frame 10,000."""
    import numpy as np
    import m115_late_combo as m115
    m114 = wire114(arm)
    d = pathlib.Path(results) / JOBS['train'] / f'train-{arm}-{p}'
    rj = json.loads((d / 'train' / f'runner_{arm}_{p}.json').read_text())
    mech = m114.phase_mechanism(d, p)
    eps, amended, c = {}, {}, d / cand(p, arm)
    for j in mech:
        steps = m114.read_gz(c / 'steps' / f'phase{j}.steps.jsonl.gz')
        eps[j] = episode_rows(steps)
        amended[j] = amended_label_check(np.load(c / 'skill' / f'phase{j}.labels.npz')['skill'],
                                         json.loads((c / 'bomb' / f'phase{j}.json').read_text()), steps, mech[j].get('ok'))
    lo = BLOCK143[p]
    late = {s: [n for j in eps if m143_sd(j)[0] == s for _, n in eps[j]] for s in (3,) + MECH_STAGES}
    r = {'manifest_ok': not m115.check_manifest(d), 'chain': rj['chain'], 'window_ok': rj['window']['ok'],
         'parent_ok': rj['parent']['sha256'] == LATEH_SHA[p],
         'rows_ok': all(v.get('ok') for v in mech.values()),
         'schedule_ok': len(mech) == HI - LO + 1 and all(
             (v['stage'], v['difficulty']) == m143_sd(j) and v.get('reported_difficulty') == [m143_sd(j)[1]]
             for j, v in mech.items()),
         'caps_ok': all(v['max_frames'] == CAPS[arm][v['stage']] for v in mech.values())
         and all(n <= CAPS[arm][m143_sd(j)[0]] for j in eps for _, n in eps[j]),
         'lengths_ok': all(sum(n for _, n in v) == PHASE_DECISIONS for v in eps.values()),
         'labels_ok': len(amended) == len(mech) and all(v['ok'] for v in amended.values()),          # Amendment A
         'm111_label_check_ok': all(v.get('label_check', {}).get('ok') for v in mech.values()),      # as first preregistered
         'amended_label_check': {str(j): v for j, v in amended.items()},
         'seeds_ok': all(lo <= e <= lo + BLOCK_WIDTH143 - 1 for v in eps.values() for e, _ in v),
         'model_sha': committed_sha(p, arm, results), 'decisions': rj['decisions'], 'cpu': rj['cpu'], 'wall_s': rj['wall_s'],
         'episodes_per_phase': {str(j): [[int(e), int(n)] for e, n in v] for j, v in eps.items()},
         'past_10k_share_by_stage': {str(s): past_cap_share(v) for s, v in late.items()},
         'mech_stage_lengths': [n for s in MECH_STAGES for n in late[s]],
         'mechanism': {str(j): v for j, v in mech.items()}}
    r['model_sha_ok'] = r['model_sha'] is not None and sha256(model_file(p, arm, results)) == r['model_sha']
    r['pass'] = bool(rj['chain'].get('complete') and all(r[k] for k in (
        'manifest_ok', 'window_ok', 'parent_ok', 'rows_ok', 'schedule_ok', 'caps_ok', 'lengths_ok', 'labels_ok', 'seeds_ok',
        'model_sha_ok')))
    return r


def phase126_identical(p, results=RESULTS):
    """Phase 126 (S3 Hard, the same cap in both arms): rollouts, labels and skill rows equal across the two chains."""
    import numpy as np
    m114 = m139.wire114()
    a, b = (pathlib.Path(results) / JOBS['train'] / f'train-{x}-{p}' / cand(p, x) for x in ARMS)
    la, lb = (np.load(x / 'labels' / f'phase{LO}.npz') for x in (a, b))
    return {'steps': m114.read_gz(a / 'steps' / f'phase{LO}.steps.jsonl.gz') == m114.read_gz(
                b / 'steps' / f'phase{LO}.steps.jsonl.gz'),
            'labels': sorted(la.files) == sorted(lb.files) and all(np.array_equal(la[k], lb[k]) for k in la.files),
            'skill_rows': m114.read_gz(a / 'skill' / f'phase{LO}.rows.jsonl.gz') == m114.read_gz(
                b / 'skill' / f'phase{LO}.rows.jsonl.gz')}


def train_integrity(results=RESULTS):
    per = {arm: {str(p): lineage_report(p, arm, results) for p in PARENTS} for arm in ARMS}
    same = {str(p): phase126_identical(p, results) for p in PARENTS}
    share = {arm: past_cap_share([n for p in PARENTS for n in per[arm][str(p)]['mech_stage_lengths']]) for arm in ARMS}
    return {'per_arm': per, 'phase126_identical': same, 'past_10k_share_s4_s5_s6': share,
            'mechanism_gate': {'min_share': MECH_MIN_SHARE, 'long_share': share[LONG], 'ok': share[LONG] >= MECH_MIN_SHARE},
            'pass': bool(all(per[a][p]['pass'] for a in ARMS for p in per[a])
                         and all(all(v.values()) for v in same.values())),
            'decisions': sum(per[a][p]['decisions'] for a in ARMS for p in per[a])}


def dataset_card(arm, results=RESULTS):
    d = pathlib.Path(results) / JOBS['train']
    files = sorted(str(f.relative_to(HERE)) for f in d.glob(f'train-{arm}-*/*/labels/phase*.npz'))
    return {'name': f'M143 {arm.upper()} continuation training rollouts and labels', 'task': TASK_ID, 'arm': arm,
            'created_by': 'lane A worker', 'source': 'GitHub-hosted runner jobs ' + JOBS['train'],
            'parents': 'M139 LATEH index-125 (3 lineages), sha256 ' + json.dumps({str(k): v for k, v in LATEH_SHA.items()}),
            'seeds': {'rollouts': {str(p): [BLOCK143[p], BLOCK143[p] + BLOCK_WIDTH143 - 1] for p in PARENTS}},
            'seeds_note': 'SHORT and LONG use the same rollout seed blocks (matched arms)',
            'schedule': 'indices 126..143, j mod 6: 0 S3 Hard, 1 S5 Easy, 2 S4 Hard, 3 S3 Hard, 4 S6 Easy, 5 S4 Hard',
            'decisions_per_phase': PHASE_DECISIONS, 'train_cap_frames': {str(k): v for k, v in CAPS[arm].items()},
            'labels': {'movement': 'v3.1 (Stage 3) / v3-m3 (Stages 4, 5, 6), replaced by the S30F action on overrides',
                       'skill': 'M98 rule: 1 on rule-Bomb decisions (request AND Bomb valid under the native mask)'},
            'aux_fifo_start': 'M139 LATEH indices 118..125 (digest-checked replay)',
            'excluded': 'dev 42152-42167, the sealed range, val / pipelines 174000-174999',
            'files_labels_npz': files, 'licence': 'project-internal research data'}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'phase':
        return cmd_phase(argv)
    if argv and argv[0] == 'restore':
        return wire114().cmd_restore(argv)
    if argv and argv[0] == 'm143-eval-checks':            # one fan-out spec has one entry point: same job, eval driver
        import m143_long_eval
        return m143_long_eval.main(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name, hs in (('m143-checks', CHECKS_STOP), ('m143-train', TRAIN_JOB_STOP)):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--parent', default=str(IDENTITY_TRAIN[0]))
        s.add_argument('--arm', choices=list(ARMS), default=LONG)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=hs)
        s.add_argument('--wall-limit-s', type=float, default=JOB_WALL_S)
    s = sub.add_parser('train-report')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode == 'm143-checks':
        return cmd_checks(a)
    if a.mode == 'm143-train':
        if a.hard_stop > TRAIN_JOB_STOP:
            sys.exit('per-job hard stop above the line')
        return cmd_train(a)
    r = train_integrity()
    m139._wj(pathlib.Path(a.out_dir) / 'train' / 'train.json', r)
    for arm in ARMS:
        m139._wj(pathlib.Path(a.out_dir) / 'train' / arm / 'DATASET_CARD.json', dataset_card(arm))
    print(json.dumps({k: r[k] for k in ('pass', 'decisions', 'phase126_identical', 'mechanism_gate',
                                        'past_10k_share_s4_s5_s6')}, indent=1))
    return 0 if r['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
