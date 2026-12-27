#!/usr/bin/env python3
"""M180 (LONG, lane A): labels that see moving lasers, with M175's inputs and M179's longer training caps -- TRAINING driver (CP1 games: own driver later).

Brief claude/taisei-rsi-worker-brief-20261221.md, lane A 3 (supervisor Cycle 139).
H180: with longer training caps on Stages 4-6, M175's 18 appended inputs AND the safe set + shield label computed from the SAME moving-laser hit times, the policy
alone is hit less by lasers and clears more than SAFE-215.

THIN WRAPPER over lane B's pinned M175 driver (m175_shield_inputs_train.py dcd3888f..., never edited; through it M174's wiring, M169's training child, M168's
safe-set loss, M165's own moves, M163, M157, M149, M143 and the recipe's phase process). ARM = SAFE-M-251: M175's recipe from SAFE-215 (+ its Adam), indices
216..251, three lineages. TWO differences from M175, installed in every phase child:
  1. CAPS (`wire_caps`): m61.TRAIN_CAP S4 20,000, S5 30,000, S6 40,000 (S2, S3 stay 10,000), as M179. The FIFO window 208..215 is replayed at its own cap
     (10,000, SAFE-215's chain); replays of this chain's phases use this chain's caps. A phase is 25,088 decisions in one process and starts a new episode, so
     no training episode can pass frame 25,088, whatever the cap (disclosed; the same holds for M179).
  2. HIT TIMES (`install_hits`, switch 'new'): the readers of the 18 stored hit times read x[612:630] (M175's appended values = the final stack's shield frames:
     combined fork, SWEPT + BODY, moving lasers) in place of x[552:570] (swept projectiles + STATIC lasers):
       S      m168.TTI (the set of safe moves of L_safe, on the FIFO rows and in the phase record);
       label  tti_shield.TTI_OFFSET (the one decoder of the shield M106's rollout patch asks: S30F's override move = the movement label), hence also the
              row-by-row check of S against the shield's own decoder.
     No pinned file is edited: both are module names read at call time. DISCLOSED: M98's proactive Bomb trigger reads the same shield row (t_new, fallback), so in
     'new' it also acts on the final stack's hit times (as in the final stack, M166). The policy's inputs are M175's exactly: the skip layer still reads
     x[552:570] (m169_safe_refit.TTI, not touched) and add_in reads x[612:630].
     M157's record check "the shield read the stored frames" is asked about the new frames (`phase_record_new`, `rule_reads_new`); its checks of the stored
     swept inputs are unchanged. 'old' (step 0 only) installs nothing: M175's child.
ROLLOUT SEEDS: lane-A block 173288-173887 (200 per lineage, counter from 0). CP1 plays M179's seeds 182632-182679 on purpose (REF shared).
SEGMENTS: 1 = 216..233, 2 = 234..251. Segment 1's job writes resume_model_phase233.pt; segment 2 (and any wall stop inside a segment) continues through M175's
  continuation path (m175_continue.py, pinned, under this driver's names): resume gate, FIFO rebuilt by digest-checked replay, counter carried on.
STEP 0 (`m180-checks`, local, Intel, <= 700,000 decisions, lineage 48600):
  (a) window 208..215 digest-equal; the plumbing phase at 216 (S3 Hard, 25,088) with 'old' = M175's committed plumbing phase on every committed field, record,
      update statistic and on the index-216 model's effect (record of add_in / skip layer); then the same phase with 'new': all records hold, S = the shield's
      decoder on every row, the label is the shield's move, at least one shield row differs from the old hit times; and one Stage 6 Easy phase with 'new' at the
      40,000 cap: an episode passes frame 10,000 and every record holds there;
  (b) `announced`: SAFE-215's committed late laser hits (M177, Stages 5 / 6 Easy, step >= 10,000) in the games GAMES_B (rule fixed in `pick_games` from the
      committed killer records only), replayed open loop: was the PLAYED move announced in the last 30 decisions, by the old and by the new hit times? GATE:
      new >= 50 % of these hits, else stop;
  (c) cost per phase (report).
Modes: phase / restore (children), announce-game (child), m180-checks, announced, pick-games, seed-scan, m180-train (runner, segment 1), m180-cont (runner), audit."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))
PIN = {'m175_shield_inputs_train.py': 'dcd3888fb72a2d202634cec1ba84b266dfd1d76564f68ee3e36877b7e090630f',
       'm175_continue.py': '146a0425'}                                          # continuation path (prefix pin, as m175_continue_a2.py cites it)
for _f, _h in PIN.items():
    if not hashlib.sha256((HERE / _f).read_bytes()).hexdigest().startswith(_h):
        raise SystemExit(f'M180: the pinned {_f} differs')
import numpy as np  # noqa: E402
import m175_shield_inputs_train as m175  # noqa: E402  (pinned)

m172 = m175.m172
TASK_ID, EXPERIMENT, PREREG_MARK, CP1_MARK = 'M180', 'E65movinglabels', 'M180 preregistration', 'M180 CP1'
OUT_DIR = HERE / 'evidence' / 'm180_moving_labels_20261221'
RESULTS = HERE / 'fanout' / 'results'
PARENTS = m175.PARENTS
LANE_A = (170000, 179999)
BLOCK180, WIDTH180 = {48500: 173288, 48600: 173488, 48700: 173688}, 200
SCAN_BLOCKS = ((173288, 173887), (175490, 175498))
JOBS = {'checks': 'm180-step0-20261221', 'train': 'm180-train-20261221', 'cont1': 'm180-train-cont-20261221', 'seg2': 'm180-train-seg2-20261221'}
START0, SEG1_END, HI = 215, 233, 251
PHASE, WINDOW = 25_088, 8 * 25_088
CAPS180 = {2: 10_000, 3: 10_000, 4: 20_000, 5: 30_000, 6: 40_000}
CAP10 = 10_000
SEG_STOP = 128 + WINDOW + 18 * PHASE                                            # 652,416: each of the two planned segments
OLD, NEW = slice(552, 570), slice(612, 630)
H_FREE, LAST = 30, 30
LINEAGE = 48600
PLUMB = {'old_s3h': (3, 3, 'old'), 'new_s3h': (3, 3, 'new'), 'new_s6e': (6, 1, 'new')}
M175_PLUMB = m175.HERE / 'evidence' / 'm175_shield_inputs_20261219' / 'checks' / 'train' / 'smoke' / 'm174_plumba_of_48600'
CHECKS_STOP, STEP0_LIMIT = WINDOW + 3 * PHASE, 700_000                          # 275,968
LATE = 10_000
N_GAMES, GATE_SHARE = 4, 0.5
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_CAPS = {'on': True}
_HITS = {'mode': None, 'frames': None}


def cand(p, arm='safe'):
    if arm != 'safe':
        raise ValueError(arm)
    return f'm180_{arm}_of_{p}'


def sha256(p):
    return m175.sha256(p)


def _wj(p, o):
    m175._wj(p, o)


def _events():
    return [json.loads(x) for x in (HERE / 'trajectory' / 'events.jsonl').read_text().splitlines() if x.strip()]


# ------------------------------------------------------------------ M175 under M180's names
def checks_passed(out_dir=None):
    d = pathlib.Path(out_dir or OUT_DIR) / 'checks'
    return all(f.exists() and json.loads(f.read_text()).get('pass') is True for f in (d / 'checks.json', d / 'announced.json'))


def block_ok(blocks, width, forbidden=((42152, 42167), (43000, 43099), (173000, 173287), (175400, 175999))):
    rs = sorted((b, b + width - 1) for b in blocks.values())
    return bool(all(LANE_A[0] <= lo and hi <= LANE_A[1] for lo, hi in rs) and all(a[1] < b[0] for a, b in zip(rs, rs[1:]))
                and all(hi < f0 or f1 < lo for lo, hi in rs for f0, f1 in forbidden))


vars(m175).update(TASK_ID=TASK_ID, EXPERIMENT=EXPERIMENT, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, OUT_DIR=OUT_DIR, JOBS={'checks': JOBS['checks'], 'train': JOBS['train']},
                  BLOCK175=dict(BLOCK180), BLOCK_WIDTH175=WIDTH180, LANE_B=LANE_A, ME=list(ME), cand=cand, checks_passed=checks_passed)
_REBIND175 = m175.rebind175


def wire_caps(d):
    """The caps of Stages 4-6 in every process that trains or replays THIS chain (_CAPS['on']); the names M149 / M163 hand down stay theirs otherwise."""
    m149, m163, m143 = d.m149, d.m163, d.m143
    if getattr(m163.wire, 'm180', False):
        return
    real_wire, real_apply = m163.wire, m149.apply149

    def apply149():
        m75 = real_apply()                                                      # fails closed unless every cap is the recipe's 10,000
        if _CAPS['on']:
            m75.m61.TRAIN_CAP.update(CAPS180)
        return m75

    def wire(seg=2):
        m = real_wire(seg)
        if _CAPS['on']:
            m143.CAPS = {k: (dict(v) if k == m143.SHORT else dict(CAPS180)) for k, v in m143.CAPS.items()}
        return m
    wire.m180 = True
    m149.apply149, m163.wire = apply149, wire


def rebind180(old_block=False):
    if not block_ok(BLOCK180, WIDTH180):
        raise SystemExit('M180: rollout block check failed')
    d = m175.m174()
    wire_caps(d)
    d.m168.PLUMBING = {k: (s, x, PHASE, d.m168.WEIGHT) for k, (s, x, _) in PLUMB.items()}      # the smoke stages the recipe's parser accepts
    d = _REBIND175(old_block=old_block)
    want = CAPS180 if _CAPS['on'] else {s: CAP10 for s in CAPS180}
    if d.m143.CAPS[d.m168.SAFE] != want or d.m143.apply143 is not d.m149.apply149:
        raise SystemExit(f'M180: unexpected caps {d.m143.CAPS}')
    return d


m175.rebind175 = rebind180


# ------------------------------------------------------------------ the hit times S and the label read
def shield_mismatches(rows, F, decoded):
    """Pure. M157's row check: t of the drawn move, and t of the shield's move on overrides, are the frames F."""
    return sum(1 for f, s in zip(F, rows) if s[3] != decoded(f[s[0]]) or (s[2] and s[4] != decoded(f[s[1]])))


def install_hits(d, mode):
    """'new': S and the shield's decoder read x[612:630]; M157 / M163's record checks of the shield rows are asked about the new frames."""
    if mode not in ('old', 'new') or _HITS['mode'] is not None:
        raise RuntimeError('hit times: old | new, once per process')
    _HITS['mode'] = mode
    if mode == 'old':
        return
    import m169_safe_refit as rf
    import tti_shield
    m157, m163, m168 = d.m157, d.m163, d.m168
    if (m168.TTI, tti_shield.TTI_OFFSET, rf.TTI) != (OLD, OLD.start, OLD):
        raise RuntimeError('unexpected hit-time columns (fail closed)')
    m168.TTI, tti_shield.TTI_OFFSET = NEW, NEW.start                            # rf.TTI (the skip layer's input) stays OLD
    real_record, real_reads = m157.phase_record, m163.rule_reads

    def phase_record_new(X, steps, rows, rec):
        r, F = real_record(X, steps, None, rec)                                 # stored swept inputs, calls, independent recomputation: unchanged
        N = np.stack(m175._ST['rec'].frames)[m157.call_index(steps)]
        _HITS['frames'] = N
        r.update(shield_reads='x[612:630]', shield_rows=len(rows), shield_mismatches=shield_mismatches(rows, N, m157.decoded),
                 shield_rows_other_value_with_swept=sum(1 for g, s in enumerate(rows) if m157.decoded(N[g][s[0]]) != m157.decoded(F[g][s[0]])))
        r['ok'] = bool(r['ok'] and r['shield_mismatches'] == 0 and len(rows) == len(steps))
        return r, F

    def rule_reads_new(rows, F, O, steps):
        return real_reads(rows, _HITS['frames'], O, steps)
    m157.phase_record, m163.rule_reads = phase_record_new, rule_reads_new


def install_late_record(d, cdir, work, j, mode):
    """Per phase <cdir>/m180/phase<j>.json: the switch, the cap, decisions and hits before / after frame 10,000 with their killers."""
    import m67_v4_demo_ppo as m67

    def finish():
        steps = d.m168.read_gz(cdir / 'steps' / f'phase{j}.steps.jsonl.gz')
        sk = json.loads((cdir / 'skill' / f'phase{j}.json').read_text())
        hit_steps = [i for i, s in enumerate(steps) if s['alive'] and not s['post_alive']]
        r = late_record(steps, m175._ST['killers'], hit_steps)
        r.update(hits_read=_HITS['mode'], max_frames=sk.get('max_frames'), stage=sk.get('stage'), difficulty=sk.get('difficulty'))
        r['ok'] = bool(r['killers_match'] and r['max_frames'] == CAPS180.get(r['stage']) and all(x[1] <= r['max_frames'] for x in r['episodes']))
        f = cdir / 'm180' / f'phase{j}.json'
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(r, sort_keys=True) + '\n')
        if not r['ok']:
            (pathlib.Path(work) / f'state_phase{j}.json').unlink(missing_ok=True)
    m67.EXIT_HOOKS.append(finish)


def late_record(steps, killers, hit_steps):
    """Pure. killers in order of the hits; hit_steps = rows whose step took the player from alive to not alive."""
    eps = []
    for s in steps:
        if s['k'] == 0:
            eps.append([int(s['ep']), 0])
        eps[-1][1] += 1
    out = {'episodes': eps, 'killers_match': len(killers) == len(hit_steps)}
    for name, late in (('early', False), ('late', True)):
        al = sum(1 for s in steps if s['alive'] and (s['k'] >= LATE) == late)
        k = {}
        for i, q in zip(hit_steps, killers):
            if (steps[i]['k'] >= LATE) == late:
                k[q] = k.get(q, 0) + 1
        out[name] = {'rows': sum(1 for s in steps if (s['k'] >= LATE) == late), 'alive': al, 'hits': sum(k.values()), 'killers': k}
    return out


# ------------------------------------------------------------------ children
def _pop(argv, key, default=None):
    if key not in argv:
        return default
    i = argv.index(key)
    v = argv[i + 1]
    del argv[i:i + 2]
    return v


def cmd_phase(argv):
    """M175's phase child with the caps and the hit-time switch. --hits old: step-0 plumbing only."""
    argv = list(argv)
    mode = _pop(argv, '--hits', 'new')
    if mode != 'new' and '--smoke-stage' not in argv:
        sys.exit('--hits old: step-0 plumbing phase only')
    _CAPS['on'] = True
    d = rebind180()
    install_hits(d, mode)
    j, cdir, work = int(argv[argv.index('--phase') + 1]), pathlib.Path(argv[argv.index('--cdir') + 1]), argv[argv.index('--work-dir') + 1]
    real = m175.install_phase_records

    def install_phase_records(c, w, jj):
        real(c, w, jj)
        install_late_record(d, cdir, work, j, mode)
    m175.install_phase_records = install_phase_records
    return m175.cmd_phase(argv)


def cmd_restore(argv, audit=False, root=None):
    """Window / audit replay: index <= 215 at the recipe's caps (SAFE-215's chain), later indices at this chain's caps."""
    i = int(argv[argv.index('--phase') + 1])
    _CAPS['on'] = i > START0
    if root is not None:
        import m175_continue as mc
        return mc.cmd_restore(argv, root)
    if audit != (i > START0):
        sys.exit('window: 208..215; audit: 216..251')
    return m175.cmd_restore(argv, audit=audit)


# ------------------------------------------------------------------ step 0 (a), (c)
def cmd_checks(a):
    d = rebind180()
    m75 = d.m143.bind().apply87()
    m67, m149, m163, m168, m165, p = m75.m67, d.m149, d.m163, d.m168, d.m165, LINEAGE
    out = pathlib.Path(a.out_dir) / 'checks' / 'train'
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, min(int(a.hard_stop), CHECKS_STOP))
    bud.write()
    R = m75.Run(a)
    theirs = json.loads((M175_PLUMB.parents[1] / 'checks.json').read_text())
    rec = {'task': TASK_ID, 'cpu': m75.cpu_record(), 'm175_cpu': theirs['cpu'], 'lineage': p, 'library_sha256': sha256(a.library), 'pins': PIN,
           'parent_gates': {str(q): d.parent_model174(q, 2)[1] for q in PARENTS}, 'driver_sha256': sha256(__file__),
           'rollout_block': {str(q): [b, b + WIDTH180 - 1] for q, b in BLOCK180.items()}, 'caps': CAPS180, 'segment_stop': SEG_STOP,
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA', 'LANG', 'PYTHONUTF8')}}
    if m149.vendor_of(rec['cpu']['model_name']) != m149.vendor_of(rec['m175_cpu']['model_name']):
        sys.exit('like for like needs the CPU vendor of M175\'s committed plumbing phase')

    def done(why=None):
        rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
        rec['pass'] = why is None and part_a_ok(rec)
        if why:
            rec['failed'] = why
        _wj(out.parent / 'checks.json', rec)
        print(json.dumps({k: rec.get(k) for k in ('pass', 'failed', 'decisions', 'start_ok', 'old_equal', 'cost')}, indent=1, default=str))
        print(json.dumps({k: {q: v for q, v in x.items() if isinstance(v, (bool, int, float, str))} for k, x in rec.get('plumbing', {}).items()}, indent=1))
        return 0 if rec['pass'] else 1
    names = {k: f'm180_{k}_of_{p}' for k in PLUMB}
    ws = d.m143.prepare143(a, R, bud, p, rec, list(names.values()))
    rec['window_208_215'] = rec.pop('window', None)
    if ws is None:
        return done('window restore 208..215 failed')
    rec['start'] = {k: d.start_record(ws[n]) for k, n in names.items()}
    rec['start_ok'] = all(x['sha256'] == d.SAFE215_SHA[p] and x['skip_in_model'] for x in rec['start'].values())
    m114, rc = d.m143.wire114('safe'), {}

    def one(k):
        s, x, mode = PLUMB[k]
        cmd = m114._phase_cmd(a, p, d.LO, ws[names[k]], out / 'smoke' / names[k], 'safe', ['--smoke-stage', str(s), '--smoke-difficulty', str(x), '--smoke-steps', str(PHASE),
                                                                                         '--smoke-warmup', '0', '--weight', str(m168.WEIGHT), '--hits', mode])
        rc[k] = R.job(bud, names[k], PHASE, cmd, str(out / f'{names[k]}.log'), 0)[0]
    m75._threads([(one, (k,)) for k in PLUMB])
    if any(v != 0 for v in rc.values()):
        return done(f'plumbing rc {rc}')
    j, c, rec['plumbing'] = d.LO, {k: out / 'smoke' / n for k, n in names.items()}, {}
    for k, (s, x, mode) in PLUMB.items():
        cap = CAPS180[s]
        saved, m149.CAP10 = m149.CAP10, cap                                     # M163's plumbing conditions with this stage's own cap
        try:
            r = m163.plumbing_result(c[k], s, x, PHASE)
        finally:
            m149.CAP10 = saved
        r.update({q: json.loads((c[k] / q / f'phase{j}.json').read_text()) for q in ('own', 'safe', 'skip', 'inputs175', 'm180')})
        r['records_ok'] = bool(r.get('pass') is True and r['own']['ok'] is True and r['own']['moves'] == m165.OWN and r['safe']['ok'] is True and r['safe']['weight'] == m168.WEIGHT
                               and r['skip'].get('ok') is True and r['inputs175']['ok'] is True and r['m180']['ok'] is True and r['m180']['hits_read'] == mode)
        r['stats'] = m165.stats_of(c[k], j)
        rec['plumbing'][k] = r
    rec['old_equal'] = equal_to_m175(d, c['old_s3h'], j)
    rec['prefix_new_v_old'] = m165.prefix_vs_rows(c['new_s3h'], c['old_s3h'], j) if hasattr(m165, 'prefix_vs_rows') else first_rows(d, c['new_s3h'], c['old_s3h'], j)
    rec['cost'] = {k: {q: rec['plumbing'][k]['inputs175'][q] for q in ('process_wall_s', 'final_s', 'final_ms_per_call', 'cost_ratio')} for k in PLUMB}
    return done()


def first_rows(d, u, v, j):
    """Report: the first decision at which the 'new' phase differs from the 'old' one in the shield row, and in the drawn move (the same random stream)."""
    a, b = (d.m165.steps_rows(x, j)[1] for x in (u, v))
    return {'first_shield_row_difference': next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None),
            'first_drawn_move_difference': next((i for i, (x, y) in enumerate(zip(a, b)) if x[0] != y[0]), None)}


def equal_to_m175(d, c, j):
    """M175's committed plumbing phase, every committed field and record (wall times dropped)."""
    ref = M175_PLUMB
    u, v = d.m165.phase_files(c, j), d.m165.phase_files(ref, j)
    out = {k: u.get(k) == v.get(k) for k in sorted(set(u) | set(v))}
    for k in ('own', 'safe', 'skip', 'db', 'swept', 'inputs175'):
        x, y = (json.loads((q / k / f'phase{j}.json').read_text()) for q in (c, ref))
        for z in (x, y):
            z.pop('wall_s', None)
            if k == 'swept':
                z.pop('block_ms', None)
        out[f'record_{k}'] = m175.strip_wall(x) == m175.strip_wall(y) if k == 'inputs175' else x == y
    return out


def part_a_ok(r):
    pl = r.get('plumbing') or {}
    late = (pl.get('new_s6e') or {}).get('m180') or {}
    return bool((r.get('window_208_215') or {}).get('ok') and r.get('start_ok') and sorted(pl) == sorted(PLUMB) and all(x['records_ok'] for x in pl.values())
                and r.get('old_equal') and all(r['old_equal'].values()) and (late.get('late') or {}).get('rows', 0) > 0
                and pl['new_s3h']['swept'].get('shield_rows_other_value_with_swept', 0) > 0)


# ------------------------------------------------------------------ step 0 (b): are the late laser hits announced?
def m177_games(results=RESULTS):
    """{(lineage, first): {'dir', 'decisions': [per stage], 'late': {stage: [steps of late laser hits]}}} from M177's committed records."""
    out = {}
    for f in sorted(pathlib.Path(results).glob('m177-w*/cp1-s*/cp1/games/*.json')):
        if f.name.count('.') != 1:
            continue
        g = json.loads(f.read_text())
        late = {}
        for s in g['stages']:
            if s['stage'] in (5, 6):
                e = json.loads((f.parents[1] / s['row'] / g['cand'] / 'learned' / f"{s['seed']}.json").read_text())
                late[s['stage']] = [int(k) for k, q in e['killers'] if q == 'laser' and int(k) >= LATE]
        out[(g['lineage'], g['first_seed'])] = {'dir': str(f.with_suffix('').relative_to(HERE)), 'decisions': [s['decisions'] for s in g['stages']], 'late': late}
    return out


def replay_cost(g):
    """Decisions up to the last late laser hit."""
    last = max((k for k, v in g['late'].items() if v), default=None)
    return 0 if last is None else sum(g['decisions'][:last - 1]) + max(g['late'][last]) + 1


def pick_games(games, n=N_GAMES):
    """Pure. From the committed killer records only: per lineage the game with the most late laser hits (ties: fewer decisions to replay, then lower first seed),
    then the best remaining game overall, up to n."""
    key = lambda k: (-sum(len(v) for v in games[k]['late'].values()), replay_cost(games[k]), k[1], k[0])      # noqa: E731
    order = sorted((k for k in games if replay_cost(games[k])), key=key)
    first = [next(k for k in order if k[0] == p) for p in PARENTS]
    return (first + [k for k in order if k not in first])[:n]


def announced_hit(k, frames, moves, alive, last=LAST, h=H_FREE):
    """Pure. A hit in step k; frames[j] = the 18 first-hit frames of the observation before step j (0 = none), moves[j] = the played move. Over the last `last`
    decisions j = k - last + 1 .. k with the player alive: `any` = the played move was unsafe (1 <= frame <= h, exactly "not in S") at least once; `timed` = at least
    once the predicted frame is the true one (k - j + 1) within 3 frames; `n` = how many of them were unsafe; `first` = the largest warning in decisions."""
    js = [j for j in range(max(0, k - last + 1), k + 1) if alive[j]]
    un = [j for j in js if 1 <= int(frames[j][moves[j]]) <= h]
    return {'any': bool(un), 'timed': any(abs(int(frames[j][moves[j]]) - (k - j + 1)) <= 3 for j in un), 'n': len(un), 'decisions': len(js),
            'first': max((k - j + 1 for j in un), default=0)}


def cmd_announce_game(a):
    """Child: one committed M177 game open loop up to its last late laser hit; around every late laser hit the old and the new hit times of the played move."""
    from native_rl.env import EnvConfig, REWARD_PRESETS, TaiseiEnv
    import gzip
    import m155_contact_check as cc
    import m157_swept_inputs as m157
    import whole_game as wg
    g = m177_games()[(a.lineage, a.first)]
    f, late = HERE / g['dir'], g['late']
    with gzip.open(f'{f}.replay.json.gz', 'rt') as z:
        js = json.loads(z.read())
    end_stage, n, rows, eq = max(k for k, v in late.items() if v), 0, [], []
    v1_block, v1_first, fm = m172.t3.tskill3_block, m172.t3.first_hit_frames, m172.fm
    game = wg.GameNative(a.library, a.resource_path)
    with wg.shared_native(game):
        for r in js[:end_stage]:
            k, hits, stop = r['stage'], late.get(r['stage'], []), None
            if k == end_stage:
                stop = max(hits) + 1
            cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=k, difficulty=1, practice=False, max_frames=r['cap'], **REWARD_PRESETS['v2.1'])
            need = {j for h in hits for j in range(max(0, h - a.warm), h + 1)}
            final, swept, last_j, F, O, L, mv, al = None, None, None, {}, {}, {}, {}, {}
            with TaiseiEnv(cfg) as env:
                env.reset(seed=r['seed'])
                for j, act in enumerate(r['actions'][:stop]):
                    if j in need:
                        if last_j != j - 1:
                            final = m172.Final()
                            swept = m157.make_block(v1_block, v1_first, m157.Record(0, False))
                        last_j = j
                        F[j] = [int(x) for x in final.first(env.prev)]
                        O[j] = m157.frames_of(swept(env.prev)[6:24])
                        st = env.prev[0]
                        paths = m172.t3.player_paths(st.player.position.x, st.player.position.y, m172.fc.HORIZON)
                        L[j] = [int(x) for x in m172.fs.first_of(fm.moving_hits(paths, env.prev, final.lasers, m172.MEMBER)[0])]
                        mv[j], al[j] = int(act[0]), bool(st.player.alive)
                    before = env.prev
                    _, _, term, trunc, _ = env.step((int(act[0]), int(act[1])))
                    n += 1
                    if j in hits:
                        dead = bool(before[0].player.alive and not env.prev[0].player.alive)
                        killer = cc.killer(cc.projectile_contacts(before, env.prev)[0], cc.body_contacts(before, env.prev), cc.laser_contacts(before, env.prev)) if dead else None
                        rows.append({'stage': k, 'step': j, 'dead': dead, 'killer': killer, 'old': announced_hit(j, O, mv, al), 'new': announced_hit(j, F, mv, al),
                                     'moving_laser_only': announced_hit(j, L, mv, al), 'old_frames': [O[q][mv[q]] for q in range(j - LAST + 1, j + 1)],
                                     'new_frames': [F[q][mv[q]] for q in range(j - LAST + 1, j + 1)]})
                    if term or trunc:
                        break
            eq.append(game.starts[-1] == r['start'] and (k == end_stage or (game.ends[-1] == r['end'])))
    res = {'lineage': a.lineage, 'first_seed': a.first, 'decisions': n, 'state_equal': eq, 'hits': rows, 'expected_hits': sum(len(v) for v in late.values()), 'warm': a.warm,
           'library_sha256': sha256(a.library)}
    res['ok'] = bool(all(eq) and len(rows) == res['expected_hits'] and all(x['dead'] and x['killer'] == 'laser' for x in rows))
    _wj(a.out, res)
    sys.stdout.flush()
    os._exit(0 if res['ok'] else 1)


def announced_rule(hits):
    """Pure. The gate and the report."""
    n = len(hits)
    s = {w: {q: sum(bool(x[w][q]) for x in hits) for q in ('any', 'timed')} for w in ('old', 'new', 'moving_laser_only')}
    return {'hits': n, 'announced': s, 'share': {w: {q: v / n for q, v in x.items()} for w, x in s.items()} if n else None, 'bar': GATE_SHARE,
            'pass': bool(n and 2 * s['new']['any'] >= n)}


def cmd_announced(a):
    games = m177_games()
    pick = pick_games(games)
    out = OUT_DIR / 'checks' / 'announced'
    out.mkdir(parents=True, exist_ok=True)
    m81 = __import__('m81_tti_shield')

    def one(k):
        f = out / f'{k[0]}_{k[1]}.json'
        if not f.exists():
            rc, _ = m81._run(ME + ['announce-game', '--library', a.game_library, '--resource-path', a.game_resource_path, '--lineage', str(k[0]), '--first', str(k[1]),
                                   '--warm', str(a.warm), '--out', str(f)], str(out / f'{k[0]}_{k[1]}.log'))
            if rc != 0:
                raise RuntimeError(f'{k} rc {rc}')
            (out / f'{k[0]}_{k[1]}.log').unlink(missing_ok=True)
    errs = m81.pool_run([lambda k=k: one(k) for k in pick], a.nproc)
    recs = [json.loads((out / f'{p}_{x}.json').read_text()) for p, x in pick if (out / f'{p}_{x}.json').exists()]
    hits = [dict(h, lineage=r['lineage'], first_seed=r['first_seed']) for r in recs for h in r['hits']]
    res = {'task': TASK_ID, 'rule': pick_games.__doc__.strip(), 'measure': announced_hit.__doc__.strip(), 'games': [list(k) for k in pick],
           'all_late_laser_hits_in_m177': {str(s): sum(len(g['late'].get(s, [])) for g in games.values()) for s in (5, 6)}, 'decisions': sum(r['decisions'] for r in recs),
           'errors': [str(e) for e in errs], 'games_ok': len(recs) == len(pick) and all(r['ok'] for r in recs), **announced_rule(hits),
           'by_stage': {str(s): announced_rule([h for h in hits if h['stage'] == s]) for s in (5, 6)}, 'driver_sha256': sha256(__file__)}
    res['pass'] = bool(res['pass'] and res['games_ok'])
    _wj(OUT_DIR / 'checks' / 'announced.json', res)
    print(json.dumps({k: v for k, v in res.items() if k not in ('rule', 'measure')}, indent=1))
    return 0 if res['pass'] else 1


# ------------------------------------------------------------------ seeds
USED = [(104000, 109999), (120000, 173287), (173888, 175489), (175499, 181999), (182000, 189355), (42152, 42167), (43000, 43099)]


def seed_scan():
    import fresh_eval_common as fec
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_A, USED, TASK_ID, _events(), {}) for lo, hi in SCAN_BLOCKS}
    return {'task': TASK_ID, 'blocks': r, 'free': all(x['free'] for x in r.values()), 'shared_on_purpose': 'CP1 plays M179\'s 182632-182679 (brief)'}


# ------------------------------------------------------------------ runner: segments
def segment_tag(real, last_index):
    """m90._save_ckpt under the resume tag unless the chain is complete at 251 (a finished segment 1 is a resume point, not CP1)."""
    def save(w, cdir, j, tag):
        return real(w, cdir, j, tag if int(j) == last_index else 'resume')
    return save


def cmd_train(a):
    """Segment 1: window 208..215 + indices 216..233 of one lineage."""
    if a.hard_stop > SEG_STOP:
        sys.exit('per-job hard stop above the segment line')
    d = rebind180()
    if d.m143.prereg_id() is None or not checks_passed():
        sys.exit('M180 training needs the M180 preregistration and the passing step-0 checks')
    import m90_scale_distill as m90
    m90._save_ckpt = segment_tag(m90._save_ckpt, HI)
    d.m143.HI = SEG1_END                                                        # this runner process only; the phase children wire 216..251 themselves
    return d.m143.cmd_train(a)


def amendment(events, p, k, job=None):
    """Pure. The event that allows lineage p to continue after index k: the preregistration (planned segment 2, k = 233) or an 'M180 Amendment' for a wall stop.
    An entry is {k, hard_stop, from_job} or a list of them; with `job`, only an entry for that job (or without from_job) counts, so that a lineage whose segment 1
    ended in a continuation job can start segment 2 from it (Amendment W1)."""
    for e in events:
        iv = str(e.get('intervention', ''))
        if e.get('kind') == 'experiment_plan' and iv.startswith((PREREG_MARK, 'M180 Amendment')):
            x = ((e.get('metrics') or {}).get('continue') or {}).get(str(p)) or []
            for y in x if isinstance(x, list) else [x]:
                if int(y['k']) == int(k) and (job is None or y.get('from_job', job) == job):
                    return dict(y, event_id=e['event_id'])
    return None


def cmd_cont(a):
    """Continue one lineage from the committed resume state of --from-job (m175_continue's prepare_cont / wire_cont under this driver's names)."""
    import m175_continue as mc
    p, job = int(a.parent), RESULTS / a.from_job / f'train-safe-{a.parent}'
    k = int(a.k)
    d = rebind180()
    if mc.resume_gate(job, p, k, cand(p)) is None:
        sys.exit(f'no gated resume checkpoint for {p} at {k} in {a.from_job}')
    am = amendment(_events(), p, k, a.from_job)
    if am is None or a.hard_stop > int(am['hard_stop']) or am.get('from_job', a.from_job) != a.from_job:
        sys.exit(f'no event allows {p} to continue at {k} from {a.from_job} with this stop')
    mc.ME = list(ME)                                                            # restore children: this driver with --chain-root
    mc.AMEND_MARK = am['event_id']

    class Cap(int):
        """The window of a continuation holds phases with different caps: M143's one-number check accepts this chain's caps; `window_caps` below is exact."""
        def __eq__(self, o):
            return int(o) in set(CAPS180.values())
        __hash__ = int.__hash__
    prep = mc.prepare_cont

    def prepare_cont(aa, R, bud, q, rec, names, kk, src):
        saved, d.m143.CAP10 = d.m143.CAP10, Cap(CAP10)
        try:
            ws = prep(aa, R, bud, q, rec, names, kk, src)
        finally:
            d.m143.CAP10 = saved
        w = (rec.get('window') or {}).get('summaries') or {}
        rec['window_caps'] = window_caps_ok(w)
        return ws if rec['window_caps'] else None
    mc.prepare_cont = prepare_cont
    mc.wire_cont(p, k, job)
    return d.m143.cmd_train(a)


def window_caps_ok(summaries):
    """Pure. Every replayed window phase ran at its own cap: 10,000 up to index 215, this chain's cap of its stage after."""
    return bool(summaries) and all(int(s['max_frames']) == (CAP10 if int(i) <= START0 else CAPS180[int(s['stage'])]) for i, s in summaries.items())


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    root = _pop(argv, '--chain-root')
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0
    if argv[0] == 'phase':
        return cmd_phase(argv)
    if argv[0] == 'restore':
        return cmd_restore([x for x in argv if x != '--audit'], audit='--audit' in argv, root=root)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m180-checks', 'm180-train', 'm180-cont'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=SEG_STOP)
        s.add_argument('--wall-limit-s', type=float, default=4.75 * 3600)
        if name != 'm180-checks':
            s.add_argument('--parent', required=True, choices=[str(p) for p in PARENTS])
            s.add_argument('--arm', choices=['safe'], default='safe')
        if name == 'm180-cont':
            s.add_argument('--from-job', required=True)
            s.add_argument('--k', required=True, type=int)
    s = sub.add_parser('announce-game')
    for k in ('library', 'resource-path', 'out'):
        s.add_argument(f'--{k}', required=True)
    for k in ('lineage', 'first'):
        s.add_argument(f'--{k}', required=True, type=int)
    s.add_argument('--warm', type=int, default=330)
    s = sub.add_parser('announced')
    for k in ('game-library', 'game-resource-path'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--warm', type=int, default=330)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s = sub.add_parser('audit')
    for k in ('library', 'resource-path', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    for name in ('pick-games', 'seed-scan'):
        sub.add_parser(name)
    a = ap.parse_args(argv)
    if a.mode == 'pick-games':
        g = m177_games()
        print(json.dumps([[k, g[k]['late'], replay_cost(g[k])] for k in pick_games(g)]))
        return 0
    if a.mode == 'seed-scan':
        r = seed_scan()
        _wj(OUT_DIR / 'seed_scan.json', r)
        print(json.dumps(r, indent=1, default=str)[:3000])
        return 0 if r['free'] else 1
    if a.mode == 'audit':
        return rebind180().m157.cmd_audit(a)
    return {'announce-game': cmd_announce_game, 'announced': cmd_announced, 'm180-checks': cmd_checks, 'm180-train': cmd_train, 'm180-cont': cmd_cont}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
