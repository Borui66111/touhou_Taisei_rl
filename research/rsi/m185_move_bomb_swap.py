#!/usr/bin/env python3
"""M185 (lane B; diagnosis, does not count as a gain): moves or Bombs? A 2 x 2 swap of M182's MOVE and its base LATE-251 on M182's CP1 seeds.

Brief claude/taisei-rsi-worker-brief-20261222-b.md, lane B 3 (supervisor Cycle 146).
H185: MOVE's clear gain over LATE-251 in M182 CP1 (85 v 61 of 192) comes mainly from its moves, not from its earlier Bombs.
ARMS (policy alone, deterministic, M182 CP1's child, rows, caps and seeds: S4L 182680-695 (20,000), S5N 182696-711, S5H 182712-727 (30,000), S6E 182728-743 (40,000),
  16 seeds x 3 lineages per row = 192 games per arm):
  HYB-M = the movement decision of MOVE, the Bomb / skill decision of LATE-251;  HYB-L = the movement decision of LATE-251, the Bomb / skill decision of MOVE.
  Both networks run on every decision, each on its own inputs (no head transplant: the shared layers differ). Every M185 child installs M182's MOVE input patches
  (M175's 18 appended moving-laser hit times + add_in); LATE-251 is read through the same loader as there (612 checkpoint -> add_in = 0, i.e. it reads x[:612] only).
  The hybrid policy object = the movement network whose forward returns (movement logits and value of the movement network, skill logits of the Bomb network);
  the child's argmax, wall mask, native skill mask, held-key handling and death-bomb path are M182's, unchanged. The two corner cells are M182's committed MOVE
  and LATE-251 games (evidence/m182_late_refit_20261221/cp1/cp2, not replayed).
STEP 0 (<= 150,000; Intel, because both reference games were made on Intel runners): the hybrid child with BOTH roles given to the same network reproduces a committed
  M182 CP1 game of that network on every committed record (tti rows, report, skill / stage / difficulty / fatal / m97obs / win files, every field of the episode
  record except its task and candidate names): MOVE S6E 48700 / 182729 and LATE-251 S5H 48600 / 182712 (both with death-bombs); one HYB-M pipeline game
  (S5H 48600 / 187720) with the independent recomputation of the swept inputs and a digest-equal open-loop replay; seed scan of the pipelines 187720-187729.
READING (clears = genuine clears of 192; LATE = M182's 61, MOVE = M182's 85): D_M = HYB-M - LATE, D_B = HYB-L - LATE.
  rate(arm) = (hits + Bombs cast before any hit) per 1,000 alive frames over the arm's 192 games; hits = the game's killer records; Bombs before any hit = confirmed
  Bombs (report bombs_used) minus Bombs that saved a hit (death-bombs: window_anatomy `saved`) -- the definition of M182's bomb_split.py (LATE-251: 0.5917).
  MOVES (H185 SUPPORTED) iff D_M >= +12 AND rate(HYB-M) <= 0.90 x rate(LATE-251) (exact, from the committed games) AND every clear of both hybrid arms genuine AND the
    lowest-seed HYB-M clear of each row with an HYB-M clear replays digest-equal.
  BOMBS (H185 FALSIFIED) iff D_M <= +5 AND D_B >= +12.   Otherwise MIXED (H185 INDETERMINATE).
  Report: D_M, D_B, interaction = MOVE - HYB-M - HYB-L + LATE, by row and lineage; hits, lives lost, Bombs before a hit, death-bombs, hits with no Bomb left,
  per 1,000 alive, by killer and arm; S6E clears per arm; paired counts against LATE-251.
BUDGET: soft 7.5M, hard 8.5M in all (step 0 + 16 shards + replays); shard stop = min(own worst case, equal share); cut games -> `m185-rest`.
Modes: episode / replay (children), step0, m185-swap / m185-rest (runner entries), shard-stops, seed-scan, collect, recompute."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN = {'m182_cp1_eval.py': '79a4b7a08bc24409601e840eb2251cbfb7e523847b63167d89b77b876be6acd4',
       'm182_late_refit.py': '3420495a994b1da6a3c3b3203029eeae5d90280490d5ab340e3d14f0fa19cd87',
       'm174_cp2_eval.py': 'effcfe76f8d67369b03a3cebc217197ce5c84592018b36ec58b3dceb60988f58',
       'm175_shield_inputs_train.py': 'dcd3888fb72a2d202634cec1ba84b266dfd1d76564f68ee3e36877b7e090630f'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M185: the pinned {_f} differs')
import m182_cp1_eval as m82  # noqa: E402  (imports m175 first, then the pinned modules; binds c74 with M182's names, rebound below)

d, c74, m175, m181 = m82.d, m82.c74, m82.m175, m82.m181
e69, ev63, ev, fec, _wj, read_gz = c74.e69, c74.ev63, c74.ev, c74.fec, c74._wj, c74.read_gz
TASK_ID, PREREG_MARK, RESULT_MARK = 'M185', 'M185 preregistration', 'M185 result'
OUT_DIR, RESULTS, PARENTS = HERE / 'evidence' / 'm185_move_bomb_swap_20261222', c74.RESULTS, list(m82.PARENTS)
M182_CP1 = m82.OUT_DIR                                                           # evidence/m182_late_refit_20261221/cp1
M182_MANIFEST = d.OUT_DIR / 'SHA256SUMS'
MOVE, LATE = m82.ARM, m82.REF                                                    # M182's names of the two networks: 'move', 'base' (= LATE-251)
HYBM, HYBL, IDM, IDL = 'hybm', 'hybl', 'idm', 'idl'
ROLES = {HYBM: (MOVE, LATE), HYBL: (LATE, MOVE), IDM: (MOVE, MOVE), IDL: (LATE, LATE)}          # (movement network, Bomb / skill network)
WHO = (HYBM, HYBL)
CELLS = (MOVE, LATE, HYBM, HYBL)
ROWS, SD, CAPS, SEEDS = m82.ROWS, m82.SD, m82.CAPS, m82.SEEDS
PLAYED = {g: WHO for g in ROWS}
SHARDS = {'cp2': 16}
JOBS = {'cp2': 'm185-swap-20261222', 'rest': 'm185-rest-20261222'}
M182_RES = RESULTS / 'm182-cp1-20261221'
IDENT = {IDM: (f'm185_{IDM}_of_48700', 's6e', 182729, M182_RES / 'cp2-s4' / 'cp2', 'm182_move_of_48700'),
         IDL: (f'm185_{IDL}_of_48600', 's5h', 182712, M182_RES / 'cp2-s6' / 'cp2', 'm182_base_of_48600')}
PIPE = (HYBM, 48600, 's5h', 187720)
SCAN_BLOCKS, LANE = ((187720, 187729),), d.LANE
USED = [(182000, 182679), (182744, 182855), (187500, 187719), (188456, 189955)]
CHECKS_LIMIT, SOFT_STOP, TOTAL_HARD_STOP = 150_000, 7_500_000, 8_500_000
REPLAYS = sum(CAPS[g] + 15 for g in ROWS)
MIN_DM, MAX_RATE, BOMBS_DM, BOMBS_DB = 12, Fraction(9, 10), 5, 12
COMPARED = ('report.jsonl.gz', 'tti.jsonl.gz', 'skill.json', 'stage.json', 'difficulty.json', 'fatal.json', 'm97obs.json', 'win.json')
NAMES_ONLY = ('task', 'cand')                                                   # episode-record fields that name the task / candidate, not the game
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


# ------------------------------------------------------------------ candidates and gates (tested)
def cand(p, who):
    return f'm185_{who}_of_{p}'


def parse(c):
    for w in ROLES:
        for p in PARENTS:
            if c == cand(p, w):
                return w, p
    raise ValueError(f'not an M185 candidate: {c}')


def roles(c):
    w, p = parse(c)
    return {'movement': ROLES[w][0], 'skill': ROLES[w][1], 'lineage': p}


def net_cand(p, net):
    """M182's candidate name of one network."""
    return m82.cand(p, net)


def model_path(c):
    """The movement network's file (the child's --model): the policy object the evaluator loads."""
    r = roles(c)
    return m82.model_path(net_cand(r['lineage'], r['movement']))


def skill_model_path(c):
    r = roles(c)
    return m82.model_path(net_cand(r['lineage'], r['skill']))


def committed_model_sha(c):
    """The movement network's sha through M182's own gate (MOVE: file == fit record == manifest == G1's sha, G1 PASS; LATE-251: M181's gate)."""
    r = roles(c)
    return m82.committed_model_sha(net_cand(r['lineage'], r['movement']))


def skill_model_sha(c):
    r = roles(c)
    return m82.committed_model_sha(net_cand(r['lineage'], r['skill']))


def prereg_id(events):
    return next((e['event_id'] for e in events if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK)), None)


def checks_passed():
    f = OUT_DIR / 'checks' / 'checks.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def seed_allowed(c, g, seed, mode, events=None):
    w, p = parse(c)
    s = int(seed)
    if s in ev.SEALED or g not in SD:
        return False
    if mode == 'identity':
        return w in IDENT and (cand(p, w), g, s) == IDENT[w][:3]
    if mode == 'pipeline':
        return (w, p, g, s) == PIPE
    if mode != 'run' or w not in WHO or g not in ROWS:
        return False
    evs = ev._events() if events is None else events
    return s in SEEDS[g] and prereg_id(evs) is not None


def seed_scan():
    """Only the pipeline block: the CP seeds 182680-182743 are M182's, replayed here on purpose (brief), and compared with M182's committed games."""
    evs = ev._events()
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE, USED, TASK_ID, evs) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values()), 'cp_seeds_replayed_on_purpose': [min(SEEDS['s4l']), max(SEEDS['s6e'])]}


# ------------------------------------------------------------------ the hybrid policy (child)
def attach_skill(model, skill):
    """Pure wiring (tested with stand-ins): model(x) -> (movement logits and value of `model`, skill logits of `skill`), both on the same x.
    `skill` is kept outside the module tree (no new state-dict key, no new parameter)."""
    real = model.forward

    def forward(x):
        lg, _, v = real(x)
        _, sl, _ = skill(x)
        return lg, sl, v
    object.__setattr__(model, '_m185_skill', skill)
    model.forward = forward
    return model


def install_hybrid(c, prefix):
    """Outermost loader (after M175's): the movement network's file -> the hybrid; any other path -> unchanged. Both networks are sha-gated here again."""
    from native_rl import torch_ppo
    inner, mv, sk = torch_ppo.load_policy, pathlib.Path(model_path(c)).resolve(), pathlib.Path(skill_model_path(c)).resolve()
    hm, hs = committed_model_sha(c), skill_model_sha(c)
    rec = {'task': TASK_ID, 'cand': c, **roles(c), 'movement_model_sha256': hm, 'skill_model_sha256': hs, 'hybrid_loads': 0, 'other_loads': []}

    def load_policy(path, device='cpu'):
        if pathlib.Path(path).resolve() != mv:
            rec['other_loads'].append(str(path))
            pathlib.Path(f'{prefix}.m185.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
            return inner(path, device)
        if hm is None or hs is None or fec.sha256(mv) != hm or fec.sha256(sk) != hs:
            raise RuntimeError('M185: network gate failed')
        model, meta = inner(str(path), device)
        skill, smeta = inner(str(sk), device)
        if smeta.get('skill_action_mask_version') != meta.get('skill_action_mask_version') or smeta.get('input_dim') != meta.get('input_dim'):
            raise RuntimeError('M185: the two networks differ in mask version or input width')
        attach_skill(model, skill)
        rec['hybrid_loads'] += 1
        rec['input_dim'] = meta.get('input_dim')
        pathlib.Path(f'{prefix}.m185.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
        return model, dict(meta, m185_skill_model_sha256=hs)
    torch_ppo.load_policy = load_policy


def cmd_episode(argv):
    """M182's MOVE child (M175's input + model patches, in the order of M182's cmd_episode) for every M185 candidate, then the hybrid loader on top."""
    c, pre = argv[argv.index('--cand') + 1], argv[argv.index('--out-prefix') + 1]
    parse(c)
    import m157_swept_inputs as m157
    m175.hook_swept(m157)
    real = ev.install_window_recorder

    def install_recorders(p):
        real(p)
        m175.install_model()
        install_hybrid(c, pre)
    ev.install_window_recorder = install_recorders
    return e69.cmd_episode(argv)


# ------------------------------------------------------------------ queue and budget (tested)
def _SPECS(phase='cp2'):
    """Seed-major; both hybrid arms of a (row, lineage, seed) next to each other, the first arm alternating; rows and lineages rotate with the seed index (M182's order)."""
    per, out = [(g, p) for p in PARENTS for g in ROWS], []
    for i in range(16):
        for k in range(len(per)):
            g, p = per[(7 * i + k) % len(per)]
            out += [(g, cand(p, WHO[(i + k + j) % 2]), *SD[g], SEEDS[g][i], False, CAPS[g] + 15) for j in range(2)]
    return out


def _SHARD(phase, i):
    s = _SPECS()
    return [x for u in fec.shard_of([s[n:n + 2] for n in range(0, len(s), 2)], i, SHARDS[phase]) for x in u]


# ------------------------------------------------------------------ pure measures and rule (tested)
def won(e):
    return bool(e['cleared'] and e['genuine'])


def death_bombs(e):
    return sum(1 for a in e['window_anatomy'] if a['saved'])


def tally(eps):
    """Pure. Sums over a list of episode records."""
    t = {'games': len(eps), 'clears': sum(won(e) for e in eps), 'alive': sum(int(e['report']['alive_frames']) for e in eps), 'hits': sum(len(e['killers']) for e in eps),
         'lives_lost': sum(int(e['report']['deaths']) for e in eps), 'bombs': sum(int(e['report']['bombs_used']) for e in eps), 'death_bombs': sum(death_bombs(e) for e in eps),
         'hits_no_bomb_left': sum(1 for e in eps for a in e['window_anatomy'] if int(a['stock']) == 0), 'by_killer': {}}
    for e in eps:
        for _, k in e['killers']:
            t['by_killer'][k] = t['by_killer'].get(k, 0) + 1
    t['by_killer'] = dict(sorted(t['by_killer'].items()))
    t['bombs_before_a_hit'] = t['bombs'] - t['death_bombs']
    t['rate'] = Fraction(1000 * (t['hits'] + t['bombs_before_a_hit']), t['alive']) if t['alive'] else None
    al = t['alive'] / 1000 if t['alive'] else None
    t['per_1000_alive'] = {k: (t[k] / al if al else None) for k in ('hits', 'lives_lost', 'bombs_before_a_hit', 'death_bombs', 'hits_no_bomb_left', 'bombs')}
    t['per_1000_alive']['hits_plus_bombs_before_a_hit'] = float(t['rate']) if t['rate'] is not None else None
    t['per_1000_alive_by_killer'] = {k: v / al for k, v in t['by_killer'].items()} if al else {}
    return t


def rule(clears, rates, hyb_genuine, replays_ok):
    """Pure. clears / rates: {cell: genuine clears of 192 / Fraction}."""
    dm, db = clears[HYBM] - clears[LATE], clears[HYBL] - clears[LATE]
    moves = {'D_M': dm >= MIN_DM, 'rate': rates[HYBM] <= MAX_RATE * rates[LATE], 'all_hybrid_clears_genuine': bool(hyb_genuine), 'lowest_clear_replays': bool(replays_ok)}
    bombs = {'D_M': dm <= BOMBS_DM, 'D_B': db >= BOMBS_DB}
    o = 'MOVES' if all(moves.values()) else 'BOMBS' if all(bombs.values()) else 'MIXED'
    return {'reading': o, 'verdict': {'MOVES': 'SUPPORTED', 'BOMBS': 'FALSIFIED', 'MIXED': 'INDETERMINATE'}[o], 'D_M': dm, 'D_B': db,
            'interaction': clears[MOVE] - clears[HYBM] - clears[HYBL] + clears[LATE], 'gain_G': clears[MOVE] - clears[LATE],
            'rate_bar': MAX_RATE * rates[LATE], 'conditions_moves': moves, 'conditions_bombs': bombs,
            'thresholds': {'MOVES': 'D_M >= +12 AND rate(HYB-M) <= 0.90 x rate(LATE-251) AND every hybrid clear genuine AND lowest-seed HYB-M clears replay equal',
                           'BOMBS': 'D_M <= +5 AND D_B >= +12', 'MIXED': 'otherwise'}}


def paired(eps, a, b):
    ks = [(k[0], k[2], k[3]) for k in eps if k[1] == a]
    x = sum(won(eps[(g, a, p, s)]) and not won(eps[(g, b, p, s)]) for g, p, s in ks)
    y = sum(won(eps[(g, b, p, s)]) and not won(eps[(g, a, p, s)]) for g, p, s in ks)
    return {'only_first': x, 'only_second': y}


# ------------------------------------------------------------------ worker side
def _manifest(path):
    return {rel.lstrip('./'): h for h, _, rel in (ln.partition('  ') for ln in pathlib.Path(path).read_text().splitlines())}


def load_corners(root=None, manifest=None):
    """M182's committed MOVE and LATE-251 CP1 games: each file sha-checked against M182's evidence manifest, names, seed, cap and the network's sha checked."""
    root = pathlib.Path(root or M182_CP1)
    man = _manifest(manifest or M182_MANIFEST)
    base = pathlib.Path(manifest or M182_MANIFEST).parent
    out = {}
    for g in ROWS:
        for p in PARENTS:
            for w in (MOVE, LATE):
                c, h = net_cand(p, w), m82.committed_model_sha(net_cand(p, w)) if manifest is None else None
                for s in SEEDS[g]:
                    f = [x for x in (root / ph / g / c / 'learned' / f'{s}.json' for ph in ('cp2', 'rest')) if x.exists()]
                    if len(f) != 1:
                        raise SystemExit(f'M182 game missing or twice: {g} {c} {s}')
                    rel = str(f[0].relative_to(base))
                    if man.get(rel) != fec.sha256(f[0]):
                        raise SystemExit(f'M182 game not in its manifest: {rel}')
                    e = json.loads(f[0].read_text())
                    if (e['task'], e['cand'], e['row'], e['seed'], e['cap']) != ('M182', c, g, s, CAPS[g]) or (h is not None and e['model_sha256'] != h):
                        raise SystemExit(f'M182 record mismatch {f[0]}')
                    out[(g, w, p, s)] = dict(e, prefix=str(f[0])[:-5])
    return out


def load_hybrids(out_dir=None):
    """This task's games: names, seed, cap, the movement sha (record) and both roles' shas (the child's m185.json) checked."""
    out_dir = pathlib.Path(out_dir or OUT_DIR)
    out = {}
    for g in ROWS:
        for p in PARENTS:
            for w in WHO:
                c = cand(p, w)
                hm, hs = committed_model_sha(c), skill_model_sha(c)
                for s in SEEDS[g]:
                    f = [x for x in (out_dir / ph / g / c / 'learned' / f'{s}.json' for ph in ('cp2', 'rest')) if x.exists()]
                    if len(f) != 1:
                        raise SystemExit(f'INCOMPLETE or delivered twice: {g} {c} {s}')
                    e = json.loads(f[0].read_text())
                    r = json.loads(pathlib.Path(str(f[0])[:-5] + '.m185.json').read_text())
                    if hm is None or hs is None or (e['task'], e['cand'], e['row'], e['seed'], e['cap'], e['model_sha256']) != (TASK_ID, c, g, s, CAPS[g], hm) \
                            or e.get('swept_inputs') is None or (r['cand'], r['movement'], r['skill'], r['movement_model_sha256'], r['skill_model_sha256'], r['hybrid_loads']) \
                            != (c, *ROLES[w], hm, hs, 1):
                        raise SystemExit(f'episode record mismatch {f[0]}')
                    out[(g, w, p, s)] = dict(e, prefix=str(f[0])[:-5])
    return out


def lowest_clears(eps):
    out = {}
    for g in ROWS:
        k = sorted((s, p) for (gg, w, p, s), e in eps.items() if gg == g and w == HYBM and won(e))
        if k:
            out[g] = (g, HYBM, k[0][1], k[0][0])
    return out


def compute(replays=None, out_dir=None, corners=None):
    eps = {**(corners if corners is not None else load_corners()), **load_hybrids(out_dir)}

    def sub(w, g=None, p=None):
        return [e for k, e in eps.items() if k[1] == w and g in (None, k[0]) and p in (None, k[2])]
    t = {w: tally(sub(w)) for w in CELLS}
    need = set(lowest_clears(eps))
    ok = replays is not None and set(replays) == need and all(x['pass'] for x in replays.values())
    gen = all(e['genuine'] for k, e in eps.items() if k[1] in WHO and e['cleared'])
    r = {'task': TASK_ID, 'episodes': {w: len(sub(w)) for w in CELLS}, 'decisions_played_here': sum(e['decisions'] for k, e in eps.items() if k[1] in WHO),
         'replays': replays, **rule({w: t[w]['clears'] for w in CELLS}, {w: t[w]['rate'] for w in CELLS}, gen, ok),
         'clears': {w: t[w]['clears'] for w in CELLS}, 'rate': {w: t[w]['rate'] for w in CELLS},
         'not_genuine': [list(k) for k, e in eps.items() if k[1] in WHO and e['cleared'] and not e['genuine']]}
    by_row = {g: {w: tally(sub(w, g)) for w in CELLS} for g in ROWS}
    by_lin = {str(p): {w: tally(sub(w, p=p)) for w in CELLS} for p in PARENTS}
    r['by_row'] = {g: {'clears': {w: x[w]['clears'] for w in CELLS}, 'D_M': x[HYBM]['clears'] - x[LATE]['clears'], 'D_B': x[HYBL]['clears'] - x[LATE]['clears'],
                       'interaction': x[MOVE]['clears'] - x[HYBM]['clears'] - x[HYBL]['clears'] + x[LATE]['clears']} for g, x in by_row.items()}
    r['by_lineage'] = {p: {'clears': {w: x[w]['clears'] for w in CELLS}, 'D_M': x[HYBM]['clears'] - x[LATE]['clears'], 'D_B': x[HYBL]['clears'] - x[LATE]['clears'],
                           'interaction': x[MOVE]['clears'] - x[HYBM]['clears'] - x[HYBL]['clears'] + x[LATE]['clears']} for p, x in by_lin.items()}
    r['s6e_clears'] = {w: by_row['s6e'][w]['clears'] for w in CELLS}
    r['paired_against_late'] = {w: paired(eps, w, LATE) for w in (MOVE, HYBM, HYBL)}
    drop = ('rate',)
    r['table'] = {w: {k: v for k, v in t[w].items() if k not in drop} for w in CELLS}
    r['table_by_row'] = {g: {w: {k: v for k, v in x[w].items() if k not in drop} for w in CELLS} for g, x in by_row.items()}
    return r, eps


def cmd_collect(a):
    root, names = RESULTS / JOBS['cp2'], [f'cp2-s{i}' for i in range(SHARDS['cp2'])]
    if sorted(x.name for x in root.iterdir() if x.is_dir()) != sorted(names):
        raise SystemExit(f'M185: shard folders missing or unexpected in {root}')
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
    print(json.dumps({k: r[k] for k in ('reading', 'verdict', 'D_M', 'D_B', 'interaction', 'clears', 'rate', 'conditions_moves', 'conditions_bombs')}, indent=1))
    return 0


def cmd_recompute(a):
    same = ev.jsonable(compute(json.loads((OUT_DIR / 'replays.json').read_text()))[0]) == json.loads((OUT_DIR / 'result.json').read_text())
    print(json.dumps({'recompute_equal': same}))
    return 0 if same else 1


# ------------------------------------------------------------------ step 0
def same_files(mine, theirs):
    """Every committed record of the reference game against the new one: equal (parsed); the episode record without the name fields."""
    out = {}
    for s in COMPARED:
        a, b = pathlib.Path(f'{mine}.{s}'), pathlib.Path(f'{theirs}.{s}')
        if not b.exists():
            out[s] = 'not committed'
            continue
        x, y = (read_gz(str(z)) if s.endswith('.gz') else json.loads(z.read_text()) for z in (a, b)) if a.exists() else (None, 1)
        out[s] = x == y
    m, t = (json.loads(pathlib.Path(f'{z}.json').read_text()) for z in (mine, theirs))
    out['record'] = all(m.get(k) == v for k, v in t.items() if k not in NAMES_ONLY)
    out['record_differing_fields'] = sorted(k for k, v in t.items() if k not in NAMES_ONLY and m.get(k) != v)
    return out


def step0_pass(rec):
    i, pl = rec.get('identity') or {}, rec.get('pipeline') or {}
    files_ok = all(all(v is True for k, v in x['files'].items() if k != 'record_differing_fields') and x['roles_ok'] for x in i.values())
    return bool(not rec['errors'] and rec['seed_scan']['free'] and all(rec['models'].values()) and sorted(i) == sorted(IDENT) and files_ok
                and pl.get('independent_checked') == pl.get('decisions', -2) + 1 and pl.get('independent_mismatches') == 0 and pl.get('cap') == CAPS[PIPE[2]]
                and pl.get('roles_ok') is True and (pl.get('replay') or {}).get('pass') is True)


def cmd_step0(a):
    out, work = OUT_DIR / 'checks', pathlib.Path(a.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    c74.child_env()
    sh = {m: ev.shim(m) for m in ('identity', 'pipeline')}
    cpu = sh['identity'].m85_cpu()
    if e69.m149.vendor_of(cpu if isinstance(cpu, str) else json.dumps(cpu)) != 'Intel':
        sys.exit('the strict identity needs an Intel machine (both reference games were made on Intel runners)')
    rec = {'task': TASK_ID, 'driver_sha256': fec.sha256(__file__), 'pins': {f: fec.sha256(HERE / f) for f in PIN}, 'library_sha256': fec.sha256(a.library), 'cpu': cpu,
           'seed_scan': seed_scan(), 'models': {net_cand(p, w): m82.committed_model_sha(net_cand(p, w)) for p in PARENTS for w in (MOVE, LATE)}, 'identity': {}}
    if not rec['seed_scan']['free'] or not all(rec['models'].values()):
        _wj(out / 'checks.json', rec)
        sys.exit(json.dumps({k: rec[k] for k in ('seed_scan', 'models')}, indent=1))
    k = fec.Checks(sh['identity'], out / 'budget.json', CHECKS_LIMIT)

    def roles_ok(pre, c):
        r = json.loads(pathlib.Path(f'{pre}.m185.json').read_text())
        return (r['movement'], r['skill'], r['hybrid_loads'], r['movement_model_sha256'], r['skill_model_sha256']) == \
            (*ROLES[parse(c)[0]], 1, committed_model_sha(c), skill_model_sha(c))

    def identity(w):
        c, g, s, root, ref = IDENT[w]
        pre, th = work / 'identity' / w / g / str(s), root / g / ref / 'learned' / str(s)
        k.run(w, ev.episode_cmd(a.library, a.resource_path, c, g, s, pre, 'identity'), pre, CAPS[g] + 15)
        m = json.loads(pathlib.Path(f'{pre}.json').read_text())
        rec['identity'][w] = {'reference': str(th.relative_to(HERE)), 'reference_cpu': json.loads((root.parent / 'runner_job.json').read_text())['cpu'],
                              'decisions': m['decisions'], 'hits': len(m['killers']), 'death_bombs': m['bombs_accepted_window'], 'bombs': m['report']['bombs_used'],
                              'cleared': m['cleared'], 'files': same_files(pre, th), 'roles_ok': roles_ok(pre, c)}

    def pipeline():
        w, p, g, s = PIPE
        c = cand(p, w)
        pr, rp = out / 'pipeline' / g / str(s), out / 'pipeline' / g / f'{s}_replay'
        k.run('pipeline', ev.episode_cmd(a.library, a.resource_path, c, g, s, pr, 'pipeline'), pr, CAPS[g] + 15)
        pathlib.Path(f'{pr}.logits.npz').unlink(missing_ok=True)
        e = json.loads(pathlib.Path(f'{pr}.json').read_text())
        k.run('replay', ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pr), '--out-prefix', str(rp)], rp, e['decisions'] + 15)
        x = e['swept_inputs']
        rec['pipeline'] = {'cand': c, 'row': g, 'seed': s, 'cap': e['cap'], 'cleared': e['cleared'], 'decisions': e['decisions'], 'deaths': int(e['report']['deaths']),
                           'bombs': int(e['report']['bombs_used']), 'death_bombs': e['bombs_accepted_window'], 'killers': e['killers'],
                           'independent_checked': x['calls'] if x['independent'] else 0, 'independent_mismatches': x['independent_mismatches'], 'roles_ok': roles_ok(pr, c),
                           'replay': json.loads(pathlib.Path(f'{rp}.json').read_text())}
    errs = sh['pipeline'].pool_run([lambda w=w: identity(w) for w in IDENT] + [pipeline], a.nproc)
    rec['errors'] = [str(e) for e in errs]
    rec['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    rec['pass'] = step0_pass(rec)
    _wj(out / 'checks.json', rec)
    print(json.dumps({x: rec.get(x) for x in ('pass', 'identity', 'pipeline', 'errors', 'decisions')}, indent=1, default=str))
    return 0 if rec['pass'] else 1


# ------------------------------------------------------------------ wiring
def rebind():
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK='M185 has no checkpoint gate', TRAIN_OUT=d.OUT_DIR, OUT_DIR=OUT_DIR, ARM=HYBM, REF=HYBL, WHO=WHO,
                     PRIMARY=ROWS, ROWS=ROWS, SD=SD, CAPS=CAPS, SEEDS=SEEDS, PLAYED=PLAYED, SHARDS=SHARDS, JOBS=JOBS, IDENT={w: x[:4] for w, x in IDENT.items()}, PIPE=PIPE[2:],
                     CHECKS_LIMIT=CHECKS_LIMIT, TOTAL_HARD_STOP=TOTAL_HARD_STOP, REPLAYS=REPLAYS, ME=ME, cand=cand, parse=parse, model_path=model_path,
                     committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan, cp1_passed=lambda events: prereg_id(events) is not None,
                     training_passed=lambda: True, checks_passed=checks_passed, run_specs=_SPECS, shard_specs=_SHARD, compute=compute, cmd_collect=cmd_collect,
                     cmd_recompute=cmd_recompute, cmd_step0=cmd_step0).items():
        if not hasattr(c74, k):
            raise SystemExit(f'm174_cp2_eval has no {k}')
        setattr(c74, k, v)
    ev63.AMEND_A_MARK = 'M185 has no amendment of the pinned kind'
    c74.bind()
    if (ev63.TASK_ID, ev63.ARM, ev63.REF, ev63.ME) != (TASK_ID, HYBM, HYBL, ME) or ev.install_window_recorder is not e69.install_recorders:
        raise SystemExit('M185: unexpected wiring')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rebind()
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    if argv and argv[0] in ('m185-swap', 'm185-rest'):
        argv = [{'m185-swap': 'm174-cp2', 'm185-rest': 'm174-rest'}[argv[0]]] + argv[1:]                              # the pinned parser's names
    return c74.main(argv)


if __name__ == '__main__':
    sys.exit(main())
