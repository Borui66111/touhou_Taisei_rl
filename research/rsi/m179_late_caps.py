#!/usr/bin/env python3
"""M179 (LONG, lane B): training episodes that reach the second half of the late stages -- TRAINING driver (CP1 games: m179_cp1_eval.py).

Brief claude/taisei-rsi-worker-brief-20261221.md, lane B 4 (supervisor Cycle 139).
H179: the policy alone fails where training never goes. Raising ONLY the training caps on Stages 4-6 makes a policy LATE-251 that clears more, alone, than SAFE-215.

THIN WRAPPER over lane A's pinned M174 training driver (m174_second_round.py 5002a6a7..., never edited; through it M169's training child, M168, M165, M163, M149,
M143 and the recipe's phase process). M174's globals are REBOUND to M179's names (`rebind179`, then M174's own `rebind174`), so the phase child is M169's child as
M174 runs it. ONE change:
  * the training cap (EnvConfig.max_frames of the rollouts): S4 10,000 -> 20,000, S5 -> 30,000, S6 -> 40,000; S2 and S3 stay 10,000 (`CAPS_LATE`, applied after
    M149's own apply, which still checks that every cap was 10,000 before).
  A phase is 25,088 decisions and starts with a fresh episode (everywhere in this chain; m143_long_caps.py), so no training episode can be longer than 25,088
  decisions: the S5 and S6 caps mean "to the end of the phase". That is the recipe's phase length, left as it is.
Not a change of the recipe: the rollout seeds (new lane-B block 189356-189955, 200 per lineage, counter from 0) and a READ-ONLY record of what hit the player
(<cdir>/killers179/phase<j>.json; m155_contact_check.killer on the two states around each hit, as M175). A failed record is reported; it never stops the chain.
Everything else is M174's: start SAFE-215 + Adam (pinned shas), indices 216..251, window 208..215 of SAFE-215's chain (digest-checked replay at the old caps, with
which those games were played), schedule, own moves, L_safe 1.0, skip layer trained, torch seeds, audit phases 219 / 223 / 224.

STEP 0 (`m179-checks`, local, lineage 48600, <= 275,968 decisions):
  (a) window 208..215 digest-equal; the wrapper at the OLD caps plays M174's plumbing phase (index 216, S3 Hard, 25,088 decisions, standing smoke seeds) = M174's
      committed plumbing phase on every field (steps, labels, rows, every record, every update statistic);
  (b) one S6 Easy and one S4 Hard phase (25,088 decisions each, standing smoke seeds, index 216) at the NEW caps: max_frames inside the env = the new cap, at least
      one episode longer than 10,000 decisions, all records (own, safe, skip, death-bomb, swept with the independent recomputation) hold over the whole phase and
      the labels of the rows past 10,000 are in range and equal to the steps log.
CHECKPOINT 0 (`train-report`): integrity only (as M174: 108 phases, audit 3 of 3). Report, never a gate: share of decisions past frame 10,000 per stage, hits per
  1,000 alive decisions before / after it by 12 phases, killers, M174's hit rule.
AMENDMENT A (supervisor ruling, Cycle 141; report side only, no phase is trained again): once the event 'M179 Amendment A' (parent = the first 'M179 CP0' event) is in
  the ledger, `train-report` also applies the narrow held-key label rule (m179_held_key.py); train.json keeps the strict result (`strict_pass`, labels_ok) next to it.
Modes: phase / restore (children), m179-checks, m179-train (runner), audit, train-report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN = {'m174_second_round.py': '5002a6a78358bd49b6d00d44ac52bf63a454c58e7c8d66252813175b33f04577',
       'm155_contact_check.py': '9fd90faf746595aac8d968407fc2da3def66cf5299d7c799599e1c970b793ef6'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M179: the pinned {_f} differs')
import m174_second_round as d74  # noqa: E402  (pinned)
import m179_held_key as hk  # noqa: E402  (Amendment A)

m169, m168, m165, m163, m157, m153, m149, m143, m139 = (d74.m169, d74.m168, d74.m165, d74.m163, d74.m157, d74.m153, d74.m149, d74.m143, d74.m139)
_wj, read_gz, sha256 = d74._wj, d74.read_gz, d74.sha256
TASK_ID, EXPERIMENT, PREREG_MARK, CP1_MARK = 'M179', 'E64latecaps', 'M179 preregistration', 'M179 CP1'
CP0_MARK, AMEND_A_MARK = 'M179 CP0', 'M179 Amendment A'
OUT_DIR = HERE / 'evidence' / 'm179_late_caps_20261221'
RESULTS, PARENTS, SAFE, LINEAGE = d74.RESULTS, list(d74.PARENTS), d74.SAFE, d74.LINEAGE
START, LO, HI = d74.START, d74.LO, d74.HI                                       # 215, 216, 251
JOBS = {'checks': 'm179-step0-20261221', 'train': 'm179-train-20261221'}
BLOCK179 = {48500: 189356, 48600: 189556, 48700: 189756}                        # new lane-B rollout block 189356-189955 (brief; scanned)
BLOCK_WIDTH179 = 200
LANE_B = (180000, 189999)
CAP10 = m143.CAP10
CAPS_OLD = {s: CAP10 for s in (2, 3, 4, 5, 6)}
CAPS_LATE = {2: CAP10, 3: CAP10, 4: 20_000, 5: 30_000, 6: 40_000}               # the ONE change
LATE_STAGES = (4, 5, 6)
PHASE = m143.PHASE_DECISIONS                                                    # 25,088
M174_PLUMB = d74.OUT_DIR / 'checks' / 'train' / 'smoke' / 'm174_plumba_of_48600'
SMOKES = {'old': (3, 3), 's6e': (6, 1), 's4h': (4, 3)}                          # step 0: 'old' = M174's plumbing phase at the old caps
CHECKS_STOP = 8 * PHASE + len(SMOKES) * PHASE                                   # 275,968
BLOCKS12 = {f'{lo}-{lo + 11}': range(lo, lo + 12) for lo in (LO, LO + 12, LO + 24)}
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_CAPS = {'late': None}                                                          # set by rebind179: which caps this process uses
_ORIG = {'wire149': m149.wire, 'apply149': m149.apply149}


def cand(p, arm=SAFE):
    if arm != SAFE:
        raise ValueError(arm)
    return f'm179_{arm}_of_{p}'


def chain_dir(p, results=RESULTS):
    return pathlib.Path(results) / JOBS['train'] / f'train-{SAFE}-{p}' / cand(p)


# ------------------------------------------------------------------ pure rules (tested)
def block_ok(blocks, width, forbidden=((42152, 42167), (43000, 43099), (182632, 182775), (187580, 187599))):
    """Pure. Per-lineage blocks inside lane B 180000-189999, pairwise disjoint, outside every forbidden range (dev, sealed, this task's evaluation seeds)."""
    rs = sorted((b, b + width - 1) for b in blocks.values())
    return bool(all(LANE_B[0] <= lo and hi <= LANE_B[1] for lo, hi in rs) and all(a[1] < b[0] for a, b in zip(rs, rs[1:]))
                and all(hi < f0 or f1 < lo for lo, hi in rs for f0, f1 in forbidden))


def late_split(steps, killers=None):
    """Pure, one phase. Alive decisions and hits (alive -> not alive over the decision) before / from decision 10,000 of their episode; killers by the same split."""
    r = {k: {'decisions': 0, 'alive': 0, 'hits': 0, 'killers': {}} for k in ('early', 'late')}
    kill = {int(h['step']): h['killer'] for h in killers or []}
    for i, s in enumerate(steps):
        x = r['late' if s['k'] >= CAP10 else 'early']
        x['decisions'] += 1
        x['alive'] += bool(s['alive'])
        if s['alive'] and not s['post_alive']:
            x['hits'] += 1
            if killers is not None:
                k = kill.get(i, 'missing')
                x['killers'][k] = x['killers'].get(k, 0) + 1
    return r


def pool_split(rs):
    """Pure. The sum of several phases' late_split, with rates."""
    out = {}
    for k in ('early', 'late'):
        x = {q: sum(r[k][q] for r in rs) for q in ('decisions', 'alive', 'hits')}
        x['hits_per_1000'] = 1000 * x['hits'] / x['alive'] if x['alive'] else None
        x['killers'] = {}
        for r in rs:
            for n, v in r[k]['killers'].items():
                x['killers'][n] = x['killers'].get(n, 0) + v
        out[k] = x
    n = out['early']['decisions'] + out['late']['decisions']
    out['share_past_10k'] = out['late']['decisions'] / n if n else None
    return out


def killers_ok(steps, rec):
    """Pure. One env step per steps-log row, and a killer exactly on every alive -> not-alive row."""
    return bool(rec['steps'] == len(steps) and [h['step'] for h in rec['hits']] == [i for i, s in enumerate(steps) if s['alive'] and not s['post_alive']])


def late_rows(steps, labels, masks0):
    """Pure. The rows past decision 10,000 of an episode: how many, labels in range and equal to the steps log, skill 'none' allowed, label-mask validity."""
    late = [i for i, s in enumerate(steps) if s['k'] >= CAP10]
    r = {'rows': len(late), 'alive': sum(1 for i in late if steps[i]['alive']), 'longest_episode': max(s['k'] for s in steps) + 1,
         'labels_ok': all(0 <= int(labels[i]) < 18 and int(labels[i]) == int(steps[i]['v31']) for i in late), 'skill_none_allowed': all(bool(masks0[i]) for i in late),
         'label_mask_valid_share': sum(1 for i in late if steps[i]['label_mask_valid']) / len(late) if late else None}
    r['ok'] = bool(late and r['longest_episode'] > CAP10 and r['labels_ok'] and r['skill_none_allowed'] and r['label_mask_valid_share'] > 0.5)
    return r


def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'train' / 'checks.json'
    return bool(f.exists() and json.loads(f.read_text()).get('pass') is True)


# ------------------------------------------------------------------ wiring
def wire179(seg):
    """M149's wire with this process's caps in the table that M143's runner record, lineage report and dataset card read."""
    m149.CAPS = {m143.SHORT: dict(CAPS_OLD), SAFE: dict(CAPS_LATE if _CAPS['late'] else CAPS_OLD)}
    return _ORIG['wire149'](seg)


def apply179():
    """M149's apply (it fails closed unless every cap is 10,000), then the late caps."""
    m75 = _ORIG['apply149']()
    if _CAPS['late'] is None:
        raise SystemExit('M179: caps not chosen')
    if _CAPS['late']:
        m75.m61.TRAIN_CAP.update(CAPS_LATE)
    return m75


def rebind179(late=True, old_block=False):
    """M179's names on M174's module globals (its functions read them at call time), then M174's own rebind174 hands them down the pinned stack.
    late: the new training caps (phases, their audit replay, runner record, reports); False: the window-restore child and step 0 (a)."""
    _CAPS['late'] = bool(late)
    for k, v in dict(TASK_ID=TASK_ID, EXPERIMENT=EXPERIMENT, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, OUT_DIR=OUT_DIR, JOBS=dict(JOBS), ME=list(ME),
                     BLOCK174=dict(BLOCK179), BLOCK_WIDTH174=BLOCK_WIDTH179, cand=cand, chain_dir=chain_dir, checks_passed=checks_passed,
                     block_ok=lambda blocks, width, forbidden: block_ok(blocks, width)).items():
        if not hasattr(d74, k):
            raise SystemExit(f'm174 has no {k}')
        setattr(d74, k, v)
    m149.wire, m149.apply149 = wire179, apply179
    m149.LANE_A149 = (170000, 179999) if old_block else LANE_B                  # the recipe's rollout-range guard (as M175)
    m168.PLUMBING = {k: (s, d, PHASE, m168.WEIGHT) for k, (s, d) in SMOKES.items()}      # which (stage, difficulty) a step-0 phase may ask for
    d74.rebind174(old_block=old_block)
    want = CAPS_LATE if late else CAPS_OLD
    if m168.TASK_ID != TASK_ID or m168.PREREG_MARK != PREREG_MARK or m143.N_PHASES143 != 252 or m163.chain_dir(LINEAGE) != chain_dir(LINEAGE) \
            or m143.CAPS[SAFE] != want or m143.apply143 is not apply179:
        raise SystemExit('M179: unexpected wiring')


# ------------------------------------------------------------------ children
def install_killers(cdir, j):
    """Read-only: what hit the player on every alive -> not-alive step of the rollouts (as M175's install_killers, plus the step number)."""
    import m155_contact_check as cc
    import m67_v4_demo_ppo as m67
    from native_rl import torch_ppo
    rec = {'steps': 0, 'hits': []}

    class Killers(torch_ppo.TaiseiEnv):
        def step(self, action):
            before = self.prev
            r = super().step(action)
            if before[0].player.alive and not self.prev[0].player.alive:
                rec['hits'].append({'step': rec['steps'], 'killer': cc.killer(cc.projectile_contacts(before, self.prev)[0], cc.body_contacts(before, self.prev),
                                                                              cc.laser_contacts(before, self.prev))})
            rec['steps'] += 1
            return r
    torch_ppo.TaiseiEnv = Killers

    def finish():
        steps = read_gz(cdir / 'steps' / f'phase{j}.steps.jsonl.gz')
        f = cdir / 'killers179' / f'phase{j}.json'
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(dict(rec, ok=killers_ok(steps, rec)), sort_keys=True) + '\n')
    m67.EXIT_HOOKS.append(finish)


def cmd_phase(argv):
    argv = list(argv)
    old = '--old-caps' in argv
    if old:
        argv.remove('--old-caps')
        if '--smoke-stage' not in argv:
            sys.exit('--old-caps: step 0 (a) only')
    rebind179(late=not old)
    j, cdir = int(argv[argv.index('--phase') + 1]), pathlib.Path(argv[argv.index('--cdir') + 1])
    real = m169.install_skip

    def install_skip(frozen):
        real(frozen)
        install_killers(cdir, j)
    m169.install_skip = install_skip
    return d74.cmd_phase(argv)


def cmd_restore(argv, audit=False):
    rebind179(late=audit, old_block=not audit)                                  # the window = SAFE-215's own games at the old caps; the audit = this chain's
    return d74.cmd_restore(argv, audit=audit)


# ------------------------------------------------------------------ step 0 (local)
def smoke_result(cdir, s, d, late):
    """M163's plumbing conditions with the cap this phase must have shown inside the env, own / safe / skip records, the rows past 10,000."""
    import numpy as np
    cap, keep = (CAPS_LATE if late else CAPS_OLD)[s], m149.CAP10
    m149.CAP10 = cap                                                            # read by m163.plumbing_result as "the cap", nowhere else in this call
    try:
        r = m163.plumbing_result(cdir, s, d, PHASE)
    finally:
        m149.CAP10 = keep
    r.update({k: json.loads((cdir / k / f'phase{LO}.json').read_text()) for k in ('own', 'safe', 'skip')})
    r['killers'] = json.loads((cdir / 'killers179' / f'phase{LO}.json').read_text())
    steps = read_gz(cdir / 'steps' / f'phase{LO}.steps.jsonl.gz')
    z = np.load(cdir / 'skill' / f'phase{LO}.labels.npz')
    r['late'] = late_rows(steps, np.load(cdir / 'labels' / f'phase{LO}.npz')['v31'], z['mask'][:, 0])
    r['split'] = pool_split([late_split(steps, r['killers']['hits'])])
    r['cap_expected'] = cap
    r['records_ok'] = bool(r.get('pass') is True and r['max_frames'] == cap and r['own']['ok'] is True and r['own']['moves'] == m165.OWN and r['safe']['ok'] is True
                           and r['safe']['weight'] == m168.WEIGHT and r['skip'].get('ok') is True and m169.skip_record_ok(r['skip'], False) and r['killers']['ok'])
    return r


def equal_to_m174(cdir):
    """Every committed file of M174's plumbing phase = this phase's (wall times dropped, as M174's own phase_equal)."""
    u, v = m165.phase_files(cdir, LO), m165.phase_files(M174_PLUMB, LO)
    out = {k: u.get(k) == v.get(k) for k in sorted(set(u) | set(v))}
    for k in ('own', 'safe', 'skip', 'db', 'swept'):
        a, b = (json.loads((c / k / f'phase{LO}.json').read_text()) for c in (cdir, M174_PLUMB))
        for x in (a, b):
            x.pop('wall_s', None)
            if k == 'swept':
                x.pop('block_ms', None)
        out[f'record_{k}'] = a == b
    return out


def step0_rule(rec):
    """Pure."""
    pl = rec.get('smoke') or {}
    return bool((rec.get('window_208_215') or {}).get('ok') and rec.get('start_ok') and sorted(pl) == sorted(SMOKES) and all(x.get('records_ok') for x in pl.values())
                and rec.get('equal_to_m174') and all(rec['equal_to_m174'].values()) and all(pl[k]['late']['ok'] for k in ('s6e', 's4h')))


def cmd_checks(a):
    rebind179(late=True)
    m75 = m143.bind().apply87()
    m67, p = m75.m67, LINEAGE
    out = pathlib.Path(a.out_dir) / 'checks' / 'train'
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, min(int(a.hard_stop), CHECKS_STOP))
    bud.write()
    R = m75.Run(a)
    rec = {'task': TASK_ID, 'part': 'train', 'cpu': m75.cpu_record(), 'lineage': p, 'parent_gates': {str(q): d74.parent_model174(q, 2)[1] for q in PARENTS},
           'library_sha256': sha256(a.library), 'pins': dict(PIN, **{'m169_safe_train.py': d74.PIN169}), 'caps_late': CAPS_LATE, 'caps_old': CAPS_OLD,
           'rollout_block': {str(q): [b, b + BLOCK_WIDTH179 - 1] for q, b in BLOCK179.items()}, 'audit_phases': {str(q): j for q, j in d74.AUDIT174.items()},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')}}

    def done(ok, why=None):
        rec.update({'pass': bool(ok), 'driver_sha256': sha256(__file__)}, **({'failed': why} if why else {}))
        rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
        _wj(out / 'checks.json', rec)
        print(json.dumps({k: rec.get(k) for k in ('pass', 'failed', 'decisions', 'equal_to_m174', 'start_ok')}, indent=1, default=str))
        return 0 if ok else 1
    names = {k: f'm179_{k}_of_{p}' for k in SMOKES}
    ws = m143.prepare143(a, R, bud, p, rec, list(names.values()))
    rec['window_208_215'] = rec.pop('window', None)
    if ws is None:
        return done(False, 'window restore 208..215 failed')
    rec['start'] = {n: d74.start_record(ws[n]) for n in names.values()}
    rec['start_ok'] = all(x['sha256'] == d74.SAFE215_SHA[p] and x['skip_in_model'] and x['skip_norm'] > 0 and x['skip_adam_step'] for x in rec['start'].values())
    m114, rc = m143.wire114(SAFE), {}

    def one(k):
        (s, d), n = SMOKES[k], names[k]
        cmd = m114._phase_cmd(a, p, LO, ws[n], out / 'smoke' / n, SAFE, ['--smoke-stage', str(s), '--smoke-difficulty', str(d), '--smoke-steps', str(PHASE),
                                                                       '--smoke-warmup', '0', '--weight', str(m168.WEIGHT)] + (['--old-caps'] if k == 'old' else []))
        rc[k] = R.job(bud, n, PHASE, cmd, str(out / f'{n}.log'), 0)[0]
    m75._threads([(one, (k,)) for k in SMOKES])
    if any(v != 0 for v in rc.values()):
        return done(False, f'smoke rc {rc}')
    rec['smoke'] = {k: smoke_result(out / 'smoke' / names[k], *SMOKES[k], k != 'old') for k in SMOKES}
    rec['equal_to_m174'] = equal_to_m174(out / 'smoke' / names['old'])
    return done(step0_rule(rec))


# ------------------------------------------------------------------ worker side
def late_report(results=RESULTS):
    """Report only: hits before / after decision 10,000 of an episode by stage, by 12 phases, by lineage; killers."""
    sp, stage, ok = {}, {}, {}
    for p in PARENTS:
        c = chain_dir(p, results)
        for j in range(LO, HI + 1):
            k = json.loads((c / 'killers179' / f'phase{j}.json').read_text())
            sp[(p, j)], ok[(p, j)], stage[j] = late_split(read_gz(c / 'steps' / f'phase{j}.steps.jsonl.gz'), k['hits']), k['ok'], m149.scale_sd(j)[0]
    ks = sorted(sp)
    return {'killer_records_ok': all(ok.values()), 'all': pool_split([sp[k] for k in ks]),
            'by_stage': {str(s): pool_split([sp[k] for k in ks if stage[k[1]] == s]) for s in sorted(set(stage.values()))},
            'by_12_phases': {b: pool_split([sp[k] for k in ks if k[1] in js]) for b, js in BLOCKS12.items()},
            'late_stages_by_12_phases': {b: {str(s): pool_split([sp[k] for k in ks if k[1] in js and stage[k[1]] == s]) for s in LATE_STAGES} for b, js in BLOCKS12.items()},
            'by_lineage': {str(q): pool_split([sp[k] for k in ks if k[0] == q]) for q in PARENTS}}


def amendment_a(events):
    """Pure. ID of the amendment that names the first M179 CP0 event as a parent, else None."""
    cp0 = next((e['event_id'] for e in events if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP0_MARK)
                and (e.get('metrics') or {}).get('checkpoint') == 'CP0'), None)
    return hk.amendment_of(events, AMEND_A_MARK, cp0)


def apply_amendment_a(t, event_id):
    """Amendment A on the training report t: strict_pass = the result as preregistered (kept); pass = the same conditions with the held-key label rule."""
    per = {p: hk.amend_lineage(r, chain_dir(int(p)), HI - LO + 1) for p, r in t['per_lineage'].items()}
    t['strict_pass'] = bool(t['pass'])
    t['amendment_a'] = {'event': event_id, 'per_lineage': per, 'lineages_without_held_key_label': [int(p) for p in per if per[p]['held_key_labels'] == 0],
                        'pass': bool(sorted(per) == sorted(map(str, PARENTS)) and all(x['pass'] for x in per.values()))}
    t['pass'] = t['amendment_a']['pass']
    return t


def train_report():
    """M174's own report under M179's names (integrity of the 108 phases + audit), then M179's report-only tables; checkpoint 0 = integrity alone."""
    rebind179(late=True)
    d74.train_report()                                                          # its return value is M174's hit rule, which is no rule here
    f, g = OUT_DIR / 'train' / 'train.json', OUT_DIR / 'train' / 'DATASET_CARD.json'
    t, card = json.loads(f.read_text()), json.loads(g.read_text())
    t['report_m174_hit_rule'] = dict(t.pop('cp1'), note="M174's CP1 rule on these rollouts, report only; rollouts now include harder, later frames")
    t['late'] = late_report()
    t['caps'] = {str(s): c for s, c in CAPS_LATE.items()}
    am = amendment_a(m139._ledger_events())
    if am is not None:
        apply_amendment_a(t, am)
    t['checkpoint0'] = {'pass': bool(t['pass']), 'rule': 'integrity only: all 108 phases (M163 lineage report, own / safe / skip records), audit 3 of 3'
                        + ('; labels: strict check OR the held-key rule of ' + am if am else '')}
    card.update(name='M179 LATE training rollouts and labels (M174\'s recipe from SAFE-215, indices 216..251, training caps S4 20,000 / S5 30,000 / S6 40,000)', task=TASK_ID,
                created_by='lane B worker', source='GitHub-hosted runner jobs ' + JOBS['train'],
                train_cap_frames={str(s): c for s, c in CAPS_LATE.items()},
                caps_note='a phase is 25,088 decisions and starts with a fresh episode, so no episode is longer than that: S5 / S6 run to the end of the phase',
                seeds_note=f'new rollout block {min(BLOCK179.values())}-{max(BLOCK179.values()) + BLOCK_WIDTH179 - 1} ' + json.dumps(
                    {str(p): [b, b + BLOCK_WIDTH179 - 1] for p, b in BLOCK179.items()}) + ', episode counter from 0',
                excluded='dev 42152-42167, the sealed range, M179 CP1 182632-182679, CP2 182680-182775, pipelines 187580-187599, every lane-A block',
                killers='killers179/phase<j>.json: what hit the player (m155_contact_check.killer), read-only, not used in training')
    _wj(f, t)
    _wj(g, card)
    print(json.dumps({'checkpoint0': t['checkpoint0'], 'decisions': t['decisions'], 'late': t['late']}, indent=1))
    return 0 if t['pass'] else 1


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
    for name in ('m179-checks', 'm179-train'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=m149.TRAIN_JOB_STOP)
        s.add_argument('--wall-limit-s', type=float, default=m143.JOB_WALL_S)
        if name == 'm179-train':
            s.add_argument('--parent', required=True)
            s.add_argument('--arm', choices=[SAFE], default=SAFE)
    s = sub.add_parser('audit')
    for k in ('library', 'resource-path', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    sub.add_parser('train-report')
    a = ap.parse_args(argv)
    if a.mode == 'm179-checks':
        return cmd_checks(a)
    if a.mode == 'm179-train':
        if a.hard_stop > m149.TRAIN_JOB_STOP:
            sys.exit('per-job hard stop above the line')
        rebind179(late=True)
        if m143.prereg_id() is None or not checks_passed():
            sys.exit('M179 training needs the M179 preregistration and the passing step-0 checks')
        return m143.cmd_train(a)
    if a.mode == 'audit':
        rebind179(late=True)
        return m157.cmd_audit(a)
    return train_report()


if __name__ == '__main__':
    sys.exit(main())
