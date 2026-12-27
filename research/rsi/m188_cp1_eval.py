#!/usr/bin/env python3
"""M188 CP1 (final test of H188): MOVE-K alone on M187's panel against M187's committed MOVE / HYB-M games -- EVALUATION driver (fits and G0: m188_skill_kl.py).

Brief claude/taisei-rsi-worker-brief-20261222-d.md, lane B 3 (supervisor Cycle 151; design = brief 20261222-c lane B 4).
H188: M182's refit plus a distillation loss that keeps LATE-251's Bomb decisions gives one network (MOVE-K) that clears more than MOVE alone (and about as many as HYB-M).
OPENS only after the preregistration AND an unambiguous 'M188 G0' PASS event AND M187's committed result (its 'M187 result' ledger event and its evidence manifest):
  M187's MOVE and HYB-M games are the comparators and are never played again here.
THIN WRAPPER over M187's driver (m187_fresh_hybrid.py 2b2d8a3f..., never edited) and through it M185's hybrid child (m185_move_bomb_swap.py dd385c2b..., never edited),
  i.e. exactly the child that played M187's arms (policy argmax, native wall mask, skill head unforced under the native skill mask, no shield, no rule, swept contact
  test in the 18 time-to-impact inputs, read-only killer record, the skip loader, M175's 18 appended moving-laser inputs + add_in). MOVE-K is played as the pair
  (movement network, Bomb / skill network) = (MOVE-K, MOVE-K) -- one network, both roles -- as M187's MOVE arm was played as (MOVE, MOVE).
  MOVE-K of lineage p = fanout/results/m188-fit-20261222/fit-<p>/fit/m188_movek_of_<p>.pt; gate: file sha == the fit's own record == the runner manifest == the
  sha G0 was read with, and G0 = PASS.
ROWS / CAPS / SEEDS = M187's (value = cap if cleared else alive frames): S4L 190620-190635 (20,000), S5N 190636-190651 (30,000), S5H 190652-190667 (30,000),
  S6E 190668-190683 (40,000); 16 seeds x 3 lineages = 192 games of MOVE-K. These are lane A's seeds, played by lane B on purpose as an evaluation panel (never trained on).
PRIMARY (MOVE-K v M187's MOVE; D = genuine clears of 192; R = mean over the four rows of the ratio of the mean values):
  SUPPORTED iff D >= +18 AND R >= 1.04 AND no lineage with MOVE-K < MOVE - 3 clears AND every MOVE-K clear genuine AND the lowest-seed MOVE-K clear of each row with a
  MOVE-K clear replays digest-equal.   FALSIFIED iff D <= +2 or R < 1.00.   Else INDETERMINATE.
REPORT: MOVE-K v M187's HYB-M ("matches HYB-M" iff D >= -6), by row and lineage; S6E clears; hits, lives lost, Bombs before a hit, death-bombs, hits with no Bomb
  left, per 1,000 alive, by killer and arm (M185's tally).
STEP 0 (<= 100,000; Intel, the reference game was made on an Intel runner): the model gates (all three MOVE-K files + M182's MOVE files); one identity game: the
  child with both roles = MOVE reproduces M182's committed MOVE S5H 48600 / 182712 on every committed record (M185's `same_files`; = M187's identity of its MOVE arm);
  one MOVE-K pipeline game S4L 48600 / 200600 with the independent recomputation of the swept inputs on every call and a digest-equal open-loop replay; seed scan of
  the pipeline block 200600-200619 (the panel 190620-190683 is M187's, re-used on purpose).
BUDGET: M188 hard 8M in all (fit replays + step 0 + shards + replays); 8 shards (folders cp2-s*), each 6 games of each row, stop = min(own worst case, equal share
  of what the hard stop leaves after `used` and the replay reserve); cut games -> `m188-rest` within the hard stop, else INCOMPLETE.
Modes: episode / replay (children), step0, m188-cp1 / m188-rest (runner entries), shard-stops, seed-scan, collect, recompute."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN = {'m187_fresh_hybrid.py': '2b2d8a3fb2ce5f89e4887f47950dc29b3590a895830ac0a268b2055dfb19eb70',
       'm185_move_bomb_swap.py': 'dd385c2b631433bb9c3eb456116faf745edeae72a0a88bcd58a8d75cd18d912e',
       'm182_cp1_eval.py': '79a4b7a08bc24409601e840eb2251cbfb7e523847b63167d89b77b876be6acd4',
       'm182_late_refit.py': '3420495a994b1da6a3c3b3203029eeae5d90280490d5ab340e3d14f0fa19cd87'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M188: the pinned {_f} differs')
import m187_fresh_hybrid as m87  # noqa: E402  (pinned; imports M185's driver, which this module rebinds; M187's own rebind() is never called here)
import m188_skill_kl as fit  # noqa: E402  (M188's fit / G0 driver: fit_dir, ARM, G0_MARK, OUT_DIR)

m85, m82, c74, d = m87.m85, m87.m82, m87.c74, m87.d                             # m82 = m182_cp1_eval, d = m182_late_refit
e69, ev63, ev, fec, _wj = m87.e69, m87.ev63, m87.ev, m87.fec, m87._wj
TASK_ID, PREREG_MARK, RESULT_MARK, G0_MARK = 'M188', fit.PREREG_MARK, 'M188 result', fit.G0_MARK
OUT_DIR, RESULTS, PARENTS = fit.OUT_DIR / 'cp1', c74.RESULTS, list(m87.PARENTS)
NMOVE, NMOVEK = m85.MOVE, 'movek'                                               # network names: M182's MOVE ('move'), M188's MOVE-K
MOVEK, IDM = 'movek', 'idm'                                                     # arm names
ROLES = {MOVEK: (NMOVEK, NMOVEK), IDM: (NMOVE, NMOVE)}                          # (movement network, Bomb / skill network)
WHO = (MOVEK,)
ROWS, SD, CAPS, SEEDS = m87.ROWS, m87.SD, m87.CAPS, m87.SEEDS                   # = M187's panel
PLAYED = {g: WHO for g in ROWS}
SHARDS = {'cp2': 8}
JOBS = {'cp2': 'm188-cp1-20261222', 'rest': 'm188-rest-20261222'}
M187_OUT, M187_ARMS = m87.OUT_DIR, (m87.MOVE, m87.HYBM)                         # comparators: M187's committed MOVE and HYB-M games
M187_ROLES = {m87.MOVE: (NMOVE, NMOVE), m87.HYBM: (NMOVE, m85.LATE)}
IDENT = {IDM: ('m188_idm_of_48600', 's5h', 182712, m85.M182_RES / 'cp2-s6' / 'cp2', 'm182_move_of_48600')}
PIPE = (MOVEK, 48600, 's4l', 200600)
SCAN_BLOCKS, LANE = ((200600, 200619),), (200000, 209999)
USED = []
CHECKS_LIMIT, TOTAL_HARD_STOP = 100_000, fit.TOTAL_HARD_STOP
REPLAYS = sum(CAPS[g] + 15 for g in ROWS)                                       # one MOVE-K clear per row
MIN_D, MIN_R, FALS_D, FALS_R, GUARD, MATCH_D = 18, Fraction(104, 100), 2, Fraction(1), 3, -6
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


# ------------------------------------------------------------------ candidates, networks and gates (tested)
def cand(p, who):
    return f'm188_{who}_of_{p}'


def movek_path(p, results=None):
    return fit.fit_dir(p, results) / f'm188_{fit.ARM}_of_{p}.pt'


def movek_sha(p, results=None, g0=None):
    """MOVE-K's gate: file == the fit's own record == the runner manifest == the sha in G0's record, and G0 = PASS."""
    f, g = movek_path(p, results), pathlib.Path(g0 or (fit.OUT_DIR / 'g0.json'))
    rec, man = pathlib.Path(f'{f}.json'), fit.fit_dir(p, results).parent / 'SHA256SUMS'
    if not (f.exists() and g.exists() and rec.exists() and man.exists()):
        return None
    r, h = json.loads(g.read_text()), fec.sha256(f)
    ok = r.get('verdict') == 'PASS' and r['fits'][str(p)]['model_sha256'] == h == json.loads(rec.read_text())['model_sha256'] \
        and f'{h}  {f.relative_to(fit.fit_dir(p, results).parent)}' in man.read_text().splitlines()
    return h if ok else None


def net_path(p, net):
    return movek_path(p) if net == NMOVEK else m82.model_path(m82.cand(p, net))


def net_sha(p, net):
    return movek_sha(p) if net == NMOVEK else m82.committed_model_sha(m82.cand(p, net))


def model_path(c):
    """The movement network's file (the child's --model)."""
    r = m85.roles(c)
    return net_path(r['lineage'], r['movement'])


def skill_model_path(c):
    r = m85.roles(c)
    return net_path(r['lineage'], r['skill'])


def committed_model_sha(c):
    r = m85.roles(c)
    return net_sha(r['lineage'], r['movement'])


def skill_model_sha(c):
    r = m85.roles(c)
    return net_sha(r['lineage'], r['skill'])


def m187_committed(events):
    """M187's result event exists (the ledger's result events are kind measurement, intervention 'M187 result ...') and its result + manifest are committed."""
    return any(e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(m87.RESULT_MARK) for e in events) \
        and (M187_OUT / 'result.json').exists() and (M187_OUT / 'SHA256SUMS').exists()


def cp1_open(events):
    return m85.prereg_id(events) is not None and d.gate_open(events, G0_MARK) and m187_committed(events)


_M85_SEED_ALLOWED = m85.seed_allowed


def seed_allowed(c, g, seed, mode, events=None):
    """M185's seed gate over M188's names; 'run' needs the CP1 gate as well."""
    evs = ev._events() if events is None else events
    if mode == 'run' and not cp1_open(evs):
        return False
    return _M85_SEED_ALLOWED(c, g, seed, mode, evs)


def seed_scan():
    evs = ev._events()
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE, USED, TASK_ID, evs) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values()), 'panel_reused_on_purpose': [min(SEEDS['s4l']), max(SEEDS['s6e'])]}


# ------------------------------------------------------------------ queue and budget (tested)
def run_specs(phase='cp2'):
    """M187's order of (row, lineage) per seed index, one MOVE-K game each."""
    per, out = [(g, p) for p in PARENTS for g in ROWS], []
    for i in range(16):
        for k in range(len(per)):
            g, p = per[(7 * i + k) % len(per)]
            out.append((g, cand(p, MOVEK), *SD[g], SEEDS[g][i], False, CAPS[g] + 15))
    return out


def shard_specs(phase, i):
    """Specs stably sorted by row before the every-n-th split: each of the 8 shards holds 6 games of each row (equal worst cases)."""
    return fec.shard_of(sorted(run_specs(), key=lambda s: ROWS.index(s[0])), i, SHARDS[phase])


def shard_stops(used):
    share = (TOTAL_HARD_STOP - int(used) - REPLAYS) // SHARDS['cp2']
    st = {i: min(share, sum(s[-1] for s in shard_specs('cp2', i))) for i in range(SHARDS['cp2'])}
    total = int(used) + REPLAYS + sum(st.values())
    return {'ok': share > 0 and total <= TOTAL_HARD_STOP, 'stops': st, 'used': int(used), 'replay_reserve': REPLAYS, 'total_if_all_stop': total}


# ------------------------------------------------------------------ pure rules (tested)
def rule(m, all_genuine, replays_ok):
    """Pure. m = contrast(MOVE-K, MOVE)."""
    cond = {'D': m['D'] >= MIN_D, 'R': m['R'] >= MIN_R, 'lineage_guard': all(x >= -GUARD for x in m['D_by_lineage'].values()),
            'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok)}
    o = 'FALSIFIED' if m['D'] <= FALS_D or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    return {'verdict': o, 'conditions': cond,
            'thresholds': {'D': MIN_D, 'R': MIN_R, 'falsified': 'D <= +2 or R < 1.00', 'lineage_guard': 'MOVE-K >= MOVE - 3 clears in every lineage'}}


def matches(m):
    """Pure. m = contrast(MOVE-K, HYB-M)."""
    return {'matches_hybm': m['D'] >= MATCH_D, 'threshold': 'D(MOVE-K - HYB-M) >= -6'}


def lowest_clears(eps):
    out = {}
    for g in ROWS:
        k = sorted((s, p) for (gg, w, p, s), e in eps.items() if gg == g and w == MOVEK and e['cleared'] and e['genuine'])
        if k:
            out[g] = (g, MOVEK, k[0][1], k[0][0])
    return out


# ------------------------------------------------------------------ worker side
def _manifest(path):
    return {rel.lstrip('./'): h for h, _, rel in (ln.partition('  ') for ln in pathlib.Path(path).read_text().splitlines())}


def load_m187(root=None, shas=None):
    """M187's committed MOVE and HYB-M games: each file sha-checked against M187's evidence manifest; names, seed, cap, the movement sha (record) and both roles' shas
    (the child's m185.json) checked; nothing is played again. shas = {(p, net): sha} (tests); default M182's gates."""
    root = pathlib.Path(root or M187_OUT)
    man = _manifest(root / 'SHA256SUMS')
    out = {}
    for g in ROWS:
        for p in PARENTS:
            for w in M187_ARMS:
                c = m87.cand(p, w)
                mv, sk = M187_ROLES[w]
                hm, hs = ((shas or {}).get((p, mv)), (shas or {}).get((p, sk))) if shas is not None else (net_sha(p, mv), net_sha(p, sk))
                for s in SEEDS[g]:
                    f = [x for x in (root / ph / g / c / 'learned' / f'{s}.json' for ph in ('cp2', 'rest')) if x.exists()]
                    if len(f) != 1:
                        raise SystemExit(f'M187 game missing or twice: {g} {c} {s}')
                    side = pathlib.Path(str(f[0])[:-5] + '.m185.json')
                    for x in (f[0], side):
                        if man.get(str(x.relative_to(root))) != fec.sha256(x):
                            raise SystemExit(f'M187 file not in its manifest: {x}')
                    e, r = json.loads(f[0].read_text()), json.loads(side.read_text())
                    if hm is None or hs is None or (e['task'], e['cand'], e['row'], e['seed'], e['cap'], e['model_sha256']) != ('M187', c, g, s, CAPS[g], hm) \
                            or (r['cand'], r['movement'], r['skill'], r['movement_model_sha256'], r['skill_model_sha256'], r['hybrid_loads']) != (c, mv, sk, hm, hs, 1):
                        raise SystemExit(f'M187 record mismatch {f[0]}')
                    out[(g, w, p, s)] = dict(e, prefix=str(f[0])[:-5])
    return out


def load(out_dir=None):
    """This task's MOVE-K games through M185's loader (M188's names bound on M185's module)."""
    return m85.load_hybrids(out_dir or OUT_DIR)


def compute(replays=None, out_dir=None, ref=None):
    eps = {**(ref if ref is not None else load_m187()), **load(out_dir)}
    arms = (MOVEK, *M187_ARMS)

    def sub(w, g=None, p=None):
        return [e for k, e in eps.items() if k[1] == w and g in (None, k[0]) and p in (None, k[2])]
    m, need = m87.contrast(eps, MOVEK, m87.MOVE), set(lowest_clears(eps))
    ok = replays is not None and set(replays) == need and all(x['pass'] for x in replays.values())
    gen = all(e['genuine'] for k, e in eps.items() if k[1] == MOVEK and e['cleared'])
    t = {w: m85.tally(sub(w)) for w in arms}
    h = m87.contrast(eps, MOVEK, m87.HYBM)
    r = {'task': TASK_ID, 'episodes': {w: len(sub(w)) for w in arms}, 'decisions_played_here': sum(e['decisions'] for k, e in eps.items() if k[1] == MOVEK),
         'replays': replays, 'primary': {**m, **rule(m, gen, ok)}, 'report_movek_v_hybm': {**h, **matches(h)},
         'clears': {w: t[w]['clears'] for w in arms}, 'rate': {w: t[w]['rate'] for w in arms},
         'not_genuine': [list(k) for k, e in eps.items() if k[1] == MOVEK and e['cleared'] and not e['genuine']]}
    r['verdict'] = r['primary']['verdict']
    r['matches_hybm'] = r['report_movek_v_hybm']['matches_hybm']
    r['s6e_clears'] = {w: m85.tally(sub(w, 's6e'))['clears'] for w in arms}
    r['paired'] = {'movek_v_move': m85.paired(eps, MOVEK, m87.MOVE), 'movek_v_hybm': m85.paired(eps, MOVEK, m87.HYBM)}
    drop = ('rate',)
    r['table'] = {w: {k: v for k, v in t[w].items() if k not in drop} for w in arms}
    r['table_by_row'] = {g: {w: {k: v for k, v in m85.tally(sub(w, g)).items() if k not in drop} for w in arms} for g in ROWS}
    r['table_by_lineage'] = {str(p): {w: {k: v for k, v in m85.tally(sub(w, p=p)).items() if k not in drop} for w in arms} for p in PARENTS}
    return r, eps


def cmd_collect(a):
    root, names = RESULTS / JOBS['cp2'], [f'cp2-s{i}' for i in range(SHARDS['cp2'])]
    if sorted(x.name for x in root.iterdir() if x.is_dir()) != sorted(names):
        raise SystemExit(f'M188: shard folders missing or unexpected in {root}')
    for ph in ('cp2', 'rest'):
        if (RESULTS / JOBS[ph]).exists():
            fec.collect_outputs(RESULTS / JOBS[ph], ph, OUT_DIR / ph)
    _, eps = compute()
    reps = {}
    for g, k in lowest_clears(eps).items():
        ev.EPW = CAPS[g] + 15
        reps[g] = ev.replay(a.library, a.resource_path, eps[k]['prefix'], OUT_DIR / 'replays' / g)
    _wj(OUT_DIR / 'replays.json', reps)
    r = ev.jsonable(compute(reps)[0])
    _wj(OUT_DIR / 'result.json', r)
    p = r['primary']
    print(json.dumps({'verdict': r['verdict'], 'D': p['D'], 'R': p['R'], 'D_by_lineage': p['D_by_lineage'], 'conditions': p['conditions'], 'clears': r['clears'],
                      'matches_hybm': r['matches_hybm'], 's6e_clears': r['s6e_clears']}, indent=1, default=str))
    return 0


def cmd_recompute(a):
    same = ev.jsonable(compute(json.loads((OUT_DIR / 'replays.json').read_text()))[0]) == json.loads((OUT_DIR / 'result.json').read_text())
    print(json.dumps({'recompute_equal': same}))
    return 0 if same else 1


def cmd_step0(a):
    """MOVE-K's three gates first (fail closed), then M185's step 0 with M188's identity / pipeline; MOVE-K's shas and this driver's sha in checks/m188_models.json."""
    shas = {str(p): movek_sha(p) for p in PARENTS}
    (OUT_DIR / 'checks').mkdir(parents=True, exist_ok=True)
    _wj(OUT_DIR / 'checks' / 'm188_models.json', {'movek': shas, 'driver_sha256': fec.sha256(__file__), 'fit_driver_sha256': fec.sha256(fit.__file__)})
    if not all(shas.values()) or not d.gate_open(ev._events(), G0_MARK):
        sys.exit(f'M188 CP1 step 0 needs G0 = PASS and the three gated MOVE-K files: {shas}')
    return m85.cmd_step0(a)


# ------------------------------------------------------------------ wiring
M85_NAMES = dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, RESULT_MARK=RESULT_MARK, OUT_DIR=OUT_DIR, HYBM=MOVEK, HYBL=IDM, ROLES=ROLES, WHO=WHO, CELLS=WHO, ROWS=ROWS,
                 SD=SD, CAPS=CAPS, SEEDS=SEEDS, PLAYED=PLAYED, SHARDS=SHARDS, JOBS=JOBS, IDENT=IDENT, PIPE=PIPE, SCAN_BLOCKS=SCAN_BLOCKS, LANE=LANE, USED=USED,
                 CHECKS_LIMIT=CHECKS_LIMIT, TOTAL_HARD_STOP=TOTAL_HARD_STOP, REPLAYS=REPLAYS, ME=ME, cand=cand, seed_scan=seed_scan,
                 model_path=model_path, skill_model_path=skill_model_path, committed_model_sha=committed_model_sha, skill_model_sha=skill_model_sha,
                 _SPECS=run_specs, _SHARD=shard_specs, compute=compute, cmd_collect=cmd_collect, cmd_recompute=cmd_recompute, lowest_clears=lowest_clears)


def rebind():
    """M188's names on M185's module (whose child, hybrid loader, record loader and step 0 read them), then on the pinned M174 module as M185's / M187's rebind do."""
    for k, v in M85_NAMES.items():
        if not hasattr(m85, k):
            raise SystemExit(f'm185_move_bomb_swap has no {k}')
        setattr(m85, k, v)
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK='M188 CP1 opens on its G0 gate', TRAIN_OUT=d.OUT_DIR, OUT_DIR=OUT_DIR, ARM=MOVEK, REF=IDM, WHO=WHO,
                     PRIMARY=ROWS, ROWS=ROWS, SD=SD, CAPS=CAPS, SEEDS=SEEDS, PLAYED=PLAYED, SHARDS=SHARDS, JOBS=JOBS, IDENT={w: x[:4] for w, x in IDENT.items()},
                     PIPE=PIPE[2:], CHECKS_LIMIT=CHECKS_LIMIT, TOTAL_HARD_STOP=TOTAL_HARD_STOP, REPLAYS=REPLAYS, ME=ME, cand=cand, parse=m85.parse,
                     model_path=model_path, committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan,
                     cp1_passed=cp1_open, training_passed=lambda: True, checks_passed=m85.checks_passed,
                     run_specs=run_specs, shard_specs=shard_specs, shard_stops=shard_stops, compute=compute, cmd_collect=cmd_collect, cmd_recompute=cmd_recompute,
                     cmd_step0=cmd_step0).items():
        if not hasattr(c74, k):
            raise SystemExit(f'm174_cp2_eval has no {k}')
        setattr(c74, k, v)
    ev63.AMEND_A_MARK = 'M188 has no amendment of the pinned kind'
    c74.bind()
    if (ev63.TASK_ID, ev63.ARM, ev63.REF, ev63.ME) != (TASK_ID, MOVEK, IDM, ME) or ev.install_window_recorder is not e69.install_recorders:
        raise SystemExit('M188: unexpected wiring')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rebind()
    if argv and argv[0] == 'episode':
        return m85.cmd_episode(argv)
    if argv and argv[0] in ('m188-cp1', 'm188-rest'):
        argv = [{'m188-cp1': 'm174-cp2', 'm188-rest': 'm174-rest'}[argv[0]]] + argv[1:]                              # the pinned parser's names
    return c74.main(argv)


if __name__ == '__main__':
    sys.exit(main())
