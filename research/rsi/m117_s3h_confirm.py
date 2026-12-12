#!/usr/bin/env python3
"""M117 (lane B): Stage 3 Hard capability confirmation -- B89-COMBO (primary, pre-chosen) + LATE-107-COMBO (report only),
dev only.

Brief claude/taisei-rsi-worker-brief-20261212-e.md task M117 (rank 1, lane B; supervisor Cycle 79).
H117: the BOMB stack on the learned base B89 (M106 ARM-B-89 + S30F + pinned M98 rule + M112's learned-request layer)
  has a real Stage 3 Hard capability. Evidence: M116 CP1 val 142100-142107 gave B89 3/24 genuine S3H clears (one per
  lineage, 15,888-16,498 frames) -- the first Stage 3 Hard clears observed; that val gate (>= 1/24, all genuine) is met
  by committed, preregistered data (M116, T-20261128-380 / T-20261128-383), so this task is the dev confirmation.
  The primary agent is fixed before any dev S3H episode: B89-COMBO. LATE-107-COMBO runs on the same dev seeds as REPORT
  ONLY (it cannot be promoted by this task's dev result).

THIN WRAPPER over the M116 driver, pinned by sha256 (m116_hn_combo.py 0dbce5be...), and through it M113 (11552eb2...)
and M112 (4f580ac7...); no pinned file is edited and no episode / replay / learned-request code is copied:
  * Episode and replay children = M112's (the pinned M98 child, M93's child, M97's read-only observer, tti_shield_bomb
    BombGuard + make_bomb_env, M104's stage observer, M112's learned-request layer installed for BOTH arms -- M116's
    `_m112_who` maps every candidate to M112's learned arm, exactly as M115 does for LATE-107).
  * Runner = M116's `cmd_runner` (M112's loop + seed-major queue), collect = M116's `cmd_collect` (manifests checked,
    open-loop replays with the M97 observer) -- run with M116's module constants rebound here (`bind()`).
  * Constants only: task id / marks, out dir, the one stage group (S3 Hard, difficulty 3, 20k), seeds, identity, scan
    block, job name, budgets, ME = this file, arm naming (REF label 'b89' = B89 = the PRIMARY; ARM label 'late' =
    LATE-107 = report only), model paths and sha gates.
  * New code here (no episode code): the dev gate (`cp2_gate`: this task is dev-only by the brief, so the gate is the
    M117 preregistration itself), the verdict rule, compute (over M112's `load` / `arm_report`), replay targets, step 0
    and the seed scan (M112's rule; own dirs skipped).
Arms (per lineage 48500 / 48600 / 48700), both in the identical BOMB stack (S30F + pinned M98 rule, skill head unforced):
  B89  = M106 ARM-B index-89 (cand m106_bomb_of_<p>; M112's pinned sha AND the M106 runner manifest) -- PRIMARY.
  LATE = M111 ARM-L index-107 (cand m111_late_of_<p> = fanout/results/m111-cp1-20261212/cp1-<p>/m111_late_of_<p>/
    cp2_model_phase107.pt; sha 4672d401 / 8995cd24 / c3298e4a = pinned m115_late_combo.py 6ac5d535... LATE_SHA AND the
    M111 runner manifest) -- REPORT ONLY.
Group: s3h = Stage 3 Hard (difficulty 3), cap 20k (value 20,000 on a clear else alive frames). Dev 42152-42167 only
  (CP2), after the M117 preregistration. Pipeline 143990-143999 (step 0 only, never counted). No val block (M116's val is
  the val evidence). Sealed never; lane A's 138000-138999 never.
Genuine clear = M112's genuine (pinned m98.genuine at 20k: M97's native checks -- report cleared, stage_clear 1,
  game_over 0, practice 0, continues 0, frame < cap, unexplained-invulnerable 0; Bombs allowed; difficulty == [3]) AND
  M104's stage check.
Criteria (brief 2026-12-12-e, verbatim):
  SUPPORTED (candidate first Stage 3 Hard capability, "with skills: Bombs" row) iff B89-COMBO dev S3H genuine clears
    >= 3/48 AND all reported B89 clears genuine AND the lowest-seed B89 clear replays digest-equal.
  FALSIFIED iff B89 0/48. Else (1-2/48) INDETERMINATE.
  Report only: LATE clears / 20k means on the same seeds, per-lineage clears, deaths, Bombs by source, boss-phase death
    share, override rate.
Budget: <= 1.6M, hard stop 2.0M = step 0 <= 150,000 + CP2 3 x 640,480 (worst; 32 eps) + replays 2 x 20,015 =
  2,111,470 worst; per-job stop = worst case, so no episode can be cut (expected ~1.0-1.3M).

Modes: episode / replay (children, M112's), step0, m117-cp2 (runner entry), collect, recompute, seed-scan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
M116_SHA = '0dbce5be9d1f2c4442d939f099e4b3ef5da53a017cf6b48985c3579f2b176a7f'
M115_SHA = '6ac5d535944b2bdec41a9f130e66684beb6c16e58b4d39251d526ac2fd3cd20f'   # reference only (LATE_SHA, layer)


def _sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


for _f, _h in (('m116_hn_combo.py', M116_SHA), ('m115_late_combo.py', M115_SHA)):
    if _sha256(HERE / _f) != _h:
        raise SystemExit(f'{_f} differs from the pinned driver (sha256)')
import m116_hn_combo as m116  # noqa: E402  (pinned above; imports and binds the pinned m113 / m112)

m112, m113 = m116.m112, m116.m113
m98, m104 = m112.m98, m112.m104
TASK_ID, PREREG_MARK = 'M117', 'M117 preregistration'
CP1_MARK, AMEND_A_MARK = 'M117 CP1', 'M117 Amendment A'          # never issued (dev-only task); M112 needs the names
OUT_DIR = HERE / 'evidence' / 'm117_s3h_confirm_20261212'
RESULTS = m112.RESULTS
M111_RESULTS = RESULTS / 'm111-cp1-20261212'
M116_RESULTS = RESULTS / 'm116-cp1-20261212'
PARENTS = m112.PARENTS
B89, LATE = 'b89', 'late'
REF, ARM = B89, LATE                    # M116's slots: REF = the PRIMARY (B89), ARM = report-only LATE-107
PRIMARY = B89
WHO = (B89, LATE)
BOMB = m112.BOMB
HARD = 3
CAP20 = m112.CAP20
EP_WORST = m112.EP_WORST[CAP20]                                   # 20,015
LATE_SHA = {48500: '4672d401da24900f560e380c3ed217a8ae9b18dce06329b071ae3fc9d4e9c65f',
            48600: '8995cd246ec3429c68a5a1c570a76c2e78f79ca4a00d4d45b9b9c879807d472a',
            48700: 'c3298e4a6ad21c7211be3ee3ab946e032c1c386ee414a71b2db5495b7896ca13'}
STAGES = {'s3h': (3, HARD, CAP20, [])}          # no val block in this task
GROUPS = ('s3h',)
DEV_SEEDS = list(range(42152, 42168))
PIPELINE_SEEDS = list(range(143990, 144000))
PIPE = 143990
PIPE_EXTRA = [143991, 143992]               # only if no learned AND rule Bomb was confirmed on the first pipeline
SCAN_BLOCK = (143000, 143999)
LANE_B = (143000, 144999)                   # brief 2026-12-12-e: lane B 143000-144999 (M117 / M118)
SEALED = set(range(43000, 43100))
USED = [(120000, 122999), (123000, 123299), (124000, 124099), (125000, 125099), (125500, 125899),
        (126000, 126399), (127000, 127999), (128000, 128999), (129000, 129999), (140000, 140999), (141000, 141999),
        (142000, 142999), (42152, 42167), (43000, 43099), (104000, 109999), (130000, 139999)]
# identity: B89 through this binding == the committed M116 CP1 B89 S3 Hard CLEAR (lineage 48600, seed 142102, AMD EPYC
# 9V45 runner; 15,888 frames, 2 deaths, 7 Bombs) -- report, trace, shield, Bomb / M97 / learned / stage records
IDENTITIES = {'s3h': ('m106_bomb_of_48600', 3, HARD, 142102,
                      M116_RESULTS / 'cp1-48600' / 'cp1' / 's3h' / 'm106_bomb_of_48600' / BOMB / '142102')}
STEP0_LIMIT = 150_000
CP2_JOB_WORST = len(WHO) * len(DEV_SEEDS) * EP_WORST                    # 640,480
REPLAY_RESERVE = len(WHO) * EP_WORST                                    # 40,030
BUDGET, TOTAL_HARD_STOP = 1_600_000, 2_000_000
JOBS = {'cp2': 'm117-cp2-20261212'}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
CAPABILITY_MIN = 3
NON_SEED_LEDGER_HITS = {}                   # filled from step 0's scan if a text hit is classified (none expected)


def cand(p, who):
    return f'm106_bomb_of_{p}' if who == B89 else f'm111_late_of_{p}'


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of_arm(c):
    c = str(c)
    if c.startswith('m106_bomb_of_'):
        return B89
    if c.startswith('m111_late_of_'):
        return LATE
    raise ValueError(f'not an M117 candidate: {c}')


def lineage_of(c):
    return int(str(c).rsplit('_', 1)[1])


def model_path(c):
    p = lineage_of(c)
    if who_of_arm(c) == B89:
        return m112.M106_RESULTS / f'cp1-{p}' / f'm106_bomb_of_{p}' / 'cp2_model_phase89.pt'
    return M111_RESULTS / f'cp1-{p}' / f'm111_late_of_{p}' / 'cp2_model_phase107.pt'


def committed_model_sha(c):
    """B89: M112's gate (pinned sha AND M106 runner manifest). LATE: the pinned LATE sha AND the M111 runner manifest
    line (else None)."""
    p = lineage_of(c)
    if who_of_arm(c) == B89:
        rel, sha, man_p = f'm106_bomb_of_{p}/cp2_model_phase89.pt', m112.B89_SHA[p], m112.M106_RESULTS
    else:
        rel, sha, man_p = f'm111_late_of_{p}/cp2_model_phase107.pt', LATE_SHA[p], M111_RESULTS
    man = {r: h for h, _, r in (l.partition('  ') for l in
                                (man_p / f'cp1-{p}' / 'SHA256SUMS').read_text().splitlines())}
    return sha if man.get(rel) == sha else None


def cp2_gate(events):
    """Dev gate of this dev-only task (brief: prereg -> CP2 dev only): the M117 preregistration event id, else None."""
    for e in events:
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK):
            return e['event_id']
    return None


# ------------------------------------------------------------------ pure rule (tested)
def final_rule(b89_genuine, b89_all_reported_genuine, b89_replay_ok, n=48):
    """SUPPORTED iff B89 dev S3H genuine clears >= 3/48 AND all reported B89 clears genuine AND the lowest-seed B89 clear
    replays digest-equal; FALSIFIED iff B89 0/48; else INDETERMINATE."""
    g = int(b89_genuine)
    sup = g >= CAPABILITY_MIN and bool(b89_all_reported_genuine) and bool(b89_replay_ok)
    verdict = 'SUPPORTED' if sup else ('FALSIFIED' if g == 0 else 'INDETERMINATE')
    return {'verdict': verdict, 'b89_genuine': g, 'n': n, 'capability_min': CAPABILITY_MIN,
            'b89_all_reported_genuine': bool(b89_all_reported_genuine), 'b89_replay_ok': bool(b89_replay_ok)}


# ------------------------------------------------------------------ seed scan (M112's rule; own dirs skipped)
def seed_scan(block=SCAN_BLOCK):
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m117_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m117-')
    evs = [e for e in m112._events() if not str(e.get('intervention', '')).startswith(TASK_ID)]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    lo, hi = block
    pat = r'(?<![\d.])\d{6}(?![\d.])'
    raw_txt, resv = [], []
    for e in evs:
        body = {k: v for k, v in e.items() if k != 'next_action'}
        raw_txt += [(e['event_id'], int(x)) for x in re.findall(pat, json.dumps(body)) if lo <= int(x) <= hi]
        resv += [(e['event_id'], int(x)) for x in re.findall(pat, str(e.get('next_action', ''))) if lo <= int(x) <= hi]
    txt = [h for h in raw_txt if tuple(h) not in NON_SEED_LEDGER_HITS]
    classified = [[i, v, NON_SEED_LEDGER_HITS[(i, v)]] for i, v in raw_txt if (i, v) in NON_SEED_LEDGER_HITS]
    hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
    lh = [[i, v] for i, v in led if lo <= v <= hi]
    uo = [u for u in USED if u[0] <= hi and lo <= u[1]]
    return {'block': [lo, hi], 'n_block_value_hits': len(hits), 'block_value_hits': hits[:10],
            'ledger_seed_key_hits': lh, 'ledger_text_hits': txt[:10], 'reservation_mentions_next_action': resv,
            'ledger_text_hits_classified_non_seed': classified,
            'used_overlaps': uo, 'files_scanned': files + rf, 'seed_integers_scanned': len(vals) + len(rv),
            'in_lane_b': LANE_B[0] <= lo and hi <= LANE_B[1],
            'free': not hits and not lh and not txt and not uo and LANE_B[0] <= lo and hi <= LANE_B[1]}


# ------------------------------------------------------------------ compute
def compute(out_dir, cp='cp2'):
    if cp != 'cp2':
        return {'verdict': 'INCOMPLETE'}
    eps = m116.load(out_dir, 'cp2')          # M112's integrity checks incl. a learned record for every episode
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    g = 's3h'
    m112.apply(g, 'cp2')
    rep = {w: m112.arm_report([x for x in eps[g] if x['who'] == w], g) for w in WHO}
    rr = {}
    for w in WHO:
        low = rep[w]['lowest_clear']
        rp = pathlib.Path(out_dir) / f'replay_{w}_{g}' / 'replay.json'
        rj = json.loads(rp.read_text()) if rp.exists() else None
        ok = bool(rj and rj.get('pass') and low is not None and rj.get('digest_equal')
                  and [int(rj['seed']), lineage_of(rj['cand'])] == low and who_of_arm(rj['cand']) == w)
        rr[w] = {'lowest_clear': low, 'replayed': rj is not None, 'ok': ok, 'steps': None if rj is None else rj['steps'],
                 'bombs_used': None if rj is None else rj.get('bombs_used'), 'won': None if rj is None else rj.get('won')}
    b = rep[B89]
    rule = final_rule(b['genuine_clears'], b['genuine_clears'] == b['reported_clears'], rr[B89]['ok'])
    out = {'report': {g: rep}, 'genuine_clears': {w: rep[w]['genuine_clears'] for w in WHO},
           'reported_clears': {w: rep[w]['reported_clears'] for w in WHO},
           'mean_value': {w: rep[w]['mean_value'] for w in WHO}, 'replays': rr, 'rule': rule,
           'verdict': rule['verdict'], 'primary': PRIMARY, 'report_only': [LATE],
           'late_report': {'genuine_clears': rep[LATE]['genuine_clears'],
                           'all_reported_genuine': rep[LATE]['genuine_clears'] == rep[LATE]['reported_clears'],
                           'replay_ok': rr[LATE]['ok'],
                           'note': 'report only; cannot be promoted by this task (selection on dev)'},
           'mechanism': {w: {'override_rate': rep[w]['override_rate'], 'bombs_by_source': rep[w]['bombs_by_source'],
                             'boss_at_death': m116.boss_share(rep[w]['boss_at_death']),
                             'boss_phase_death_share': (Fraction(m116.boss_share(rep[w]['boss_at_death'])['boss_active'],
                                                                 m116.boss_share(rep[w]['boss_at_death'])['life_losses'])
                                                        if m116.boss_share(rep[w]['boss_at_death'])['life_losses']
                                                        else None),
                             'deaths': rep[w]['deaths']} for w in WHO}}
    bj = pathlib.Path(out_dir) / 'cp2' / 'budget.json'
    out['decisions'] = sum(json.loads(bj.read_text())['charged'].values()) if bj.exists() else None
    return out


def replay_targets(r0):
    """CP2: the lowest-seed genuine B89 dev clear (criterion) and LATE's (report), when they exist."""
    return [(w, 's3h') for w in WHO if r0['report']['s3h'][w]['lowest_clear'] is not None]


# ------------------------------------------------------------------ binding
def bind():
    """Rebind M116's module constants / helpers (and through M116's own bind(), M112's and M113's) for M117; their code
    is unchanged; children re-enter through this file."""
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK,
                     OUT_DIR=OUT_DIR, REF=REF, ARM=ARM, WHO=WHO, STAGES=STAGES, GROUPS=GROUPS, DEV_SEEDS=DEV_SEEDS,
                     PIPELINE_SEEDS=PIPELINE_SEEDS, SCAN_BLOCK=SCAN_BLOCK, LANE_B=LANE_B, USED=USED,
                     IDENTITIES=IDENTITIES, JOBS=JOBS, ME=list(ME), STEP0_LIMIT=STEP0_LIMIT,
                     CP1_JOB_WORST=0, CP2_JOB_WORST=CP2_JOB_WORST, REPLAY_RESERVE=REPLAY_RESERVE, BUDGET=BUDGET,
                     TOTAL_HARD_STOP=TOTAL_HARD_STOP, ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm,
                     lineage_of=lineage_of, model_path=model_path, committed_model_sha=committed_model_sha,
                     seed_scan=seed_scan, compute=compute, replay_targets=replay_targets,
                     CAPABILITY_MIN=CAPABILITY_MIN).items():
        setattr(m116, k, v)
    m116.bind()                     # -> M112 constants (incl. who_of = M116's _m112_who: learned layer for both arms)
    m112.cp2_gate = cp2_gate        # dev-only task: the gate is the M117 preregistration
    m112.seed_scan = seed_scan
    return m112


bind()


# ------------------------------------------------------------------ step 0
def cmd_step0(a):
    """Disclosed checks before the preregistration: pins, model gates (both arms), seed scan; B89 identity with the
    committed M116 CP1 B89 S3 Hard clear (48600 / 142102); LATE (lineage 48600) pipeline S3 Hard on 143990: difficulty
    3 and stage 3 at reset and every step, M97 clear flags present, learned skill == evaluate's masked argmax at every
    decision, Bombs natively confirmed by source (extra pipeline seeds only if no learned AND rule Bomb was confirmed);
    open-loop replay of every pipeline episode (digest-equal)."""
    m93 = m112.apply('s3h', 'cp1')
    out = pathlib.Path(a.out_dir) / 'step0'
    out.mkdir(parents=True, exist_ok=True)
    res = {'m116_sha256': _sha256(HERE / 'm116_hn_combo.py'), 'm115_sha256': _sha256(HERE / 'm115_late_combo.py'),
           'm113_sha256': _sha256(HERE / 'm113_b89_frontier.py'), 'm112_sha256': _sha256(HERE / 'm112_b89_combo.py'),
           'seed_scan': seed_scan(),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'models': {c: {'path': str(model_path(c).relative_to(HERE)), 'sha256': m112.sha256(model_path(c)),
                          'committed': committed_model_sha(c)} for c in ALL_CANDS}}
    res['models_ok'] = all(v['sha256'] == v['committed'] for v in res['models'].values())
    if not (res['models_ok'] and res['seed_scan']['free']):
        (out / 'step0.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
        sys.exit('step 0: model gates or seed scan failed')
    bud = m93.Budget(out / 'budget.json', STEP0_LIMIT)
    lib = ['--library', a.library, '--resource-path', a.resource_path]

    def run(key, cmd, prefix, worst):
        if not bud.reserve(key, worst):
            raise RuntimeError(f'step 0 budget at {key}')
        pathlib.Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        rc, wall = m93._run(cmd, f'{prefix}.log')
        used = worst
        if rc == 0 and pathlib.Path(f'{prefix}.json').exists():
            j = json.loads(pathlib.Path(f'{prefix}.json').read_text())
            used = int(j.get('decisions', j.get('steps', worst)))
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')

    def pipe_pre(seed):
        return out / 'pipeline' / 's3h' / cand(48600, LATE) / BOMB / str(seed)

    def pipe_job(seed):
        pre = pipe_pre(seed)
        if pathlib.Path(f'{pre}.json').exists():
            return []
        m93_ = m112.apply('s3h', 'cp1')
        return [lambda k=f'pipeline_s3h_{seed}_late', cm=m93_.episode_cmd(a, cand(48600, LATE), 3, HARD, seed, BOMB,
                                                                          pre, check=True), p=pre: run(k, cm, p,
                                                                                                       EP_WORST)]

    jobs = []
    g, (c, st, d, seed, ref) = 's3h', IDENTITIES['s3h']
    id_pre = out / 'identity' / g / c / BOMB / str(seed)
    if not pathlib.Path(f'{id_pre}.json').exists():
        jobs.append(lambda cm=m93.episode_cmd(a, c, st, d, seed, BOMB, id_pre, identity=True):
                    run('identity_s3h', cm, id_pre, EP_WORST))
    jobs += pipe_job(PIPE)
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'step 0 episodes failed: {errs}')

    def pipe_rec(seed):
        m112.apply('s3h', 'cp1')
        pre = pipe_pre(seed)
        e = json.loads(pathlib.Path(f'{pre}.json').read_text())
        bomb = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
        lp = pathlib.Path(f'{pre}.learned.json')
        learned = json.loads(lp.read_text()) if lp.exists() else None
        obs = json.loads(pathlib.Path(f'{pre}.m97obs.json').read_text())
        x = {'prefix': pre, 'ep': e, 'obs': obs}
        stg = m104._stage_rec(pre)
        return {'group': 's3h', 'who': LATE, 'seed': seed, 'frames': e['report']['frames'],
                'cleared': bool(e['report'].get('cleared')), 'deaths': e['report']['deaths'],
                'bombs_used': e['report'].get('bombs_used'), 'difficulty': e['difficulty'],
                'difficulty_values': e['difficulty_values'], 'stage': stg, 'stage_ok': m104.stage_ok(stg, obs, 3),
                'cap': e['cap'], 'bombs_by_source': m112.bomb_sources(bomb, learned),
                'rule_requests': len(bomb['requests']),
                'clear_flags_present': all(k in obs.get('final', {}) for k in m116.FLAG_KEYS),
                'm97obs_final': {k: obs.get('final', {}).get(k) for k in m116.FLAG_KEYS + ('difficulty', 'stage_id')},
                'final_difficulty_stage_ok': [obs.get('final', {}).get(k) for k in ('difficulty', 'stage_id')]
                == [HARD, 3],
                'learned': None if learned is None else {
                    k: learned[k] for k in ('decisions', 'trace_checked', 'mask_version', 'learned_bomb_decisions',
                                            'learned_special_decisions', 'learned_only_injected', 'both')},
                'learned_ok': learned is not None and learned['trace_checked'] == learned['decisions']
                == e['decisions'],
                'genuine': m112.genuine(x, 's3h') if e['report'].get('cleared') else None}

    def confirmed(recs):
        lrn = sum(r['bombs_by_source']['learned']['confirmed'] + r['bombs_by_source']['both']['confirmed']
                  for r in recs)
        rul = sum(r['bombs_by_source']['rule']['confirmed'] + r['bombs_by_source']['both']['confirmed'] for r in recs)
        return lrn, rul

    pipes = [PIPE]
    for extra in PIPE_EXTRA:
        lrn, rul = confirmed([pipe_rec(s) for s in pipes])
        if lrn and rul:
            break
        errs = m93.pool_run(pipe_job(extra), 1)
        if errs:
            sys.exit(f'step 0 extra pipeline failed: {errs}')
        pipes.append(extra)
    rjobs = []
    for s in pipes:
        rp = out / 'replay' / 's3h' / LATE / str(s) / 'replay'
        if not pathlib.Path(f'{rp}.json').exists():
            rjobs.append(lambda k=f'replay_s3h_late_{s}', cm=ME + ['replay', *lib, '--episode-prefix', str(pipe_pre(s)),
                                                                   '--out-prefix', str(rp)], p=rp: run(k, cm, p,
                                                                                                       EP_WORST))
    errs = m93.pool_run(rjobs, a.nproc)
    if errs:
        sys.exit(f'step 0 replays failed: {errs}')
    mine, theirs = (json.loads(pathlib.Path(f'{x}.json').read_text()) for x in (id_pre, ref))
    eq = {k: mine[k] == theirs[k] for k in ('report', 'decisions', 'value20', 'cap', 'model_sha256')}
    eq['trace'] = m98.read_gz(f'{id_pre}.trace.jsonl.gz') == m98.read_gz(f'{ref}.trace.jsonl.gz')
    eq['shield'] = m98.read_gz(f'{id_pre}.shield.jsonl.gz') == m98.read_gz(f'{ref}.shield.jsonl.gz')
    for suf in ('bomb', 'm97obs', 'learned', 'stage'):
        eq[f'{suf}_record'] = json.loads(pathlib.Path(f'{id_pre}.{suf}.json').read_text()) == json.loads(
            pathlib.Path(f'{ref}.{suf}.json').read_text())
    res['identity'] = {'s3h': {'ref': str(pathlib.Path(ref).relative_to(HERE)), 'equal': eq, 'pass': all(eq.values()),
                               'frames': mine['report']['frames'], 'bombs': mine['report'].get('bombs_used'),
                               'cleared': bool(mine['report'].get('cleared')), 'digest': mine['report'].get('digest')}}
    res['pipeline'] = {f's3h/{LATE}/{s}': pipe_rec(s) for s in pipes}
    res['replay'] = {}
    for s in pipes:
        r = json.loads((out / 'replay' / 's3h' / LATE / str(s) / 'replay.json').read_text())
        res['replay'][f's3h/{LATE}/{s}'] = {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths',
                                                                  'won', 'bombs_used', 'bomb_steps')}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    pl = res['pipeline']
    res['learned_bombs_confirmed'], res['rule_bombs_confirmed'] = confirmed(list(pl.values()))
    res['pass'] = bool(res['models_ok'] and res['seed_scan']['free']
                       and all(v['pass'] for v in res['identity'].values())
                       and all(v['stage_ok'] and v['learned_ok'] and v['clear_flags_present']
                               and v['final_difficulty_stage_ok'] and v['difficulty'] == HARD
                               and v['difficulty_values'] == [HARD] for v in pl.values())
                       and all(v['pass'] and v['digest_equal'] for v in res['replay'].values())
                       and (res['learned_bombs_confirmed'] or res['rule_bombs_confirmed']))
    res['bombs_confirmed_both_sources'] = bool(res['learned_bombs_confirmed'] and res['rule_bombs_confirmed'])
    (out / 'step0.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'learned_bombs_confirmed', 'rule_bombs_confirmed')}))
    print(json.dumps({'identity': res['identity'], 'pipeline': pl, 'replay': res['replay']}, default=str, indent=1))
    return 0 if res['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return m112.cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    s = sub.add_parser('m117-cp2')
    for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s.add_argument('--label-procs', type=int, default=1)
    s.add_argument('--hard-stop', type=int, default=CP2_JOB_WORST)
    s = sub.add_parser('step0')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    for name in ('collect', 'recompute'):
        s = sub.add_parser(name)
        s.add_argument('--cp', default='cp2', choices=['cp2'])
        s.add_argument('--out-dir', default=str(OUT_DIR))
        if name == 'collect':
            s.add_argument('--library', required=True)
            s.add_argument('--resource-path', required=True)
            s.add_argument('--results-dir', default=str(RESULTS))
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return m112.cmd_replay(a)
    if a.mode == 'm117-cp2':
        return m116.cmd_runner(a, 'cp2')
    if a.mode == 'step0':
        return cmd_step0(a)
    if a.mode == 'collect':
        return m116.cmd_collect(a)
    if a.mode == 'recompute':
        r = compute(a.out_dir, 'cp2')
        prev = json.loads((pathlib.Path(a.out_dir) / 'cp2.json').read_text())
        same = json.dumps(r.get('rule'), default=str, sort_keys=True) == json.dumps(prev.get('rule'), default=str,
                                                                                   sort_keys=True)
        print(json.dumps({'verdict': r.get('verdict'), 'cp2_reproduced': same}, default=str))
        return 0 if same else 1
    if a.mode == 'seed-scan':
        r = seed_scan()
        print(json.dumps(r, default=str, indent=1))
        return 0 if r['free'] else 1
    return 1


if __name__ == '__main__':
    sys.exit(main())
