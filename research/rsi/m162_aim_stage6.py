#!/usr/bin/env python3
"""M162 (lane B, single run, eval only): is one Bomb for one life a good trade? AIM over the whole of Stage 6.

Brief claude/taisei-rsi-worker-brief-20261217-b.md, lane B 4 (supervisor Cycle 115).
H162: the rule AIM (aim_layer.py 0d5c9e8e..., unchanged) on the standard stack raises genuine Stage 6 clears over a whole stage.
DISCLOSED: this task was designed after M159's gate was seen. There AIM failed on hits (+0.81 per episode, bar +0.25), but all 45 hits were saved by a
death-bomb, nobody lost a life, and 30 of 36 episodes gained one. M159 stays as it is.

THIN WRAPPER over the pinned M159 driver (m159_stage6_life.py; it pins std_stack.py): the same child (std_stack.install + install_aim), loader, record checks,
pairing, report and final rule. SHORT-143, three lineages, cap 40,000.
  REF = M159's map (the standard stack alone, rule off), read only after this task's preregistration is in the ledger.
  ARM = the same stack with AIM on, the same seeds: S6E 188000-188015, S6N 188100-188115, S6H 188200-188215 (144 pairs, 6 shards of 24).
STEP 0: pins; model gates; seed owners; AIM through this child = one of M159's gate episodes on every record; one 40k pipeline of the ARM (S6E, 48600, seed 187513)
  with a digest-equal replay. No dev seed, no sealed seed.
CRITERIA (brief, verbatim in substance; M159's own). Value = 40,000 if cleared else alive frames; D = ARM - REF genuine clears; R = mean over the rows of the
  mean-value ratio. SUPPORTED iff D >= +14 of 144 AND R >= 1.03 AND every clear genuine AND the lowest-seed ARM clear of each row with a clear replays
  digest-equal. FALSIFIED iff D <= +2 or R < 1.00. Else INDETERMINATE. Pairs are equal up to the first changed action; > 5 % mismatches = integrity failure
  (then not SUPPORTED).
REPORT: life collected; Bombs spent before frame 1,500; lives and Bomb stock when the first boss appears (mode boss-stock: open-loop replays of both arms up to that
  frame, the first 4 seeds per row and lineage = 72); clears by frame 30,000; per-lineage clears.
BUDGET: <= 5M decisions, hard 6M. A shard's stop = min(its own worst case, its equal share of what is left). Jobs <= 330 min. An episode cut by a stop makes the test
  INCOMPLETE. A crashed episode follows T-20261128-470 (one unchanged re-run, else not cleared; never dropped).
Modes: episode / replay / boss-child (children), step0, m162-cp1 (runner entry, --shard i), shard-stops, collect, boss-stock, recompute.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PIN = {'m159_stage6_life.py': 'ce69d6a4be5c30b8a95e6b078c1f3e7739718cc5333b0eeb3d97b66890725e4c', 'aim_layer.py': '0d5c9e8e2fcd25eec545839526d4b75c1e5e3da41b960a347586d3fec5c0a389', 'cap40.py': '32aa6e78062f4b4211468a72e758ca330401a56de9e7503eaf2462e509c085e5'}


def check_pins():
    for f, h in PIN.items():
        if hashlib.sha256((HERE / f).read_bytes()).hexdigest() != h:
            raise SystemExit(f'M162: the pinned {f} differs')


check_pins()
import m159_stage6_life as m159  # noqa: E402  (pinned)

std, m150, m144, fec, e9 = m159.std, m159.m150, m159.m144, m159.fec, m159.e9
m112, m136, m104, m98 = m159.m112, m159.m136, m159.m104, m159.m98
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M162', 'M162 preregistration', 'M162 CP1', 'M162 Amendment A'
OUT_DIR, M159_OUT = HERE / 'evidence' / 'm162_aim_stage6_20261217', m159.OUT_DIR
RESULTS, PARENTS, BOMB, P0 = m159.RESULTS, m159.PARENTS, m159.BOMB, m159.P0
REF, ARM, WHO = m159.REF, m159.AIM, (m159.AIM,)
ROWS, SEEDS, STAGES, SD = m159.ROWS, m159.SEEDS, m159.STAGES, m159.SD
PREFIX = 'm162_aim_short143_of_'
IDENT, PIPE = ('s6n', 48700, 188312), {'s6e': 187513}                          # a gate episode with a hit, a kill and the life collected
SEED_OWNERS = {'M159', 'M162'}
CHECKS_LIMIT, SHARDS = 85_000, {'cp1': 6}
BUDGET, TOTAL_HARD_STOP = 5_000_000, 6_000_000
JOBS = {'cp1': 'm162-cp1-20261217'}
BOSS_SEEDS, EARLY = 4, 1500
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
lineage_of = e9.lineage_of


def cand(p, who=ARM):
    if who != ARM:
        raise ValueError('only the ARM plays here')
    return f'{PREFIX}{p}'


ALL_CANDS = [cand(p) for p in PARENTS]


def who_of_arm(c):
    if str(c).startswith(PREFIX):
        return ARM
    raise ValueError(f'not an M162 candidate: {c}')


def _c159(c):
    who_of_arm(c)
    return m159.cand(lineage_of(c), ARM)


def model_path(c):
    return m159.model_path(_c159(c))


def committed_model_sha(c):
    return m159.committed_model_sha(_c159(c))


def epw(g):
    return e9.EPW[STAGES[g][2]]


# ------------------------------------------------------------------ queue, budget, gates (tested)
def run_specs():
    """Seed-major, rotated: the map's order, so that a pair's two episodes have the same shard number."""
    return [(g, cand(lineage_of(c)), st, d, x, dev, w) for g, c, st, d, x, dev, w in m159.map_specs()]


def shard_worst(i):
    return sum(s[-1] for s in fec.shard_of(run_specs(), i, SHARDS['cp1']))


def shard_stops(used):
    reserve = sum(epw(g) for g in ROWS)
    share = (TOTAL_HARD_STOP - int(used) - reserve) // SHARDS['cp1']
    stops = {i: min(shard_worst(i), share) for i in range(SHARDS['cp1'])}
    total = int(used) + sum(stops.values()) + reserve
    return {'ok': share > 0 and total <= TOTAL_HARD_STOP, 'stops': stops, 'used': int(used), 'replay_reserve': reserve, 'total_if_all_stop': total}


def seed_allowed(a, events=None):
    seed, g = int(a.seed), e9.group_of_sd(a.stage, a.difficulty)
    if seed in m144.SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or a.identity or g not in ROWS:
        return False
    if a.check:
        return (g, lineage_of(a.cand), seed) == IDENT or (PIPE.get(g) == seed and lineage_of(a.cand) == P0)
    return m112.prereg_id(m112._events() if events is None else events) is not None and seed in SEEDS[g]


def seed_scan():
    raise SystemExit('M162 claims no new seed block: it plays M159\'s seeds on purpose (seed_owners)')


def seed_owners():
    """Every committed file that holds one of the test seeds under a seed-named key must belong to M159 or this task. Reads seed values only."""
    import m72_s1_pickup_ppo as m72
    vals = [('evidence/' + f, v) for f, v in m72.evidence_seed_values(skip_prefix='m162_')[0]]
    vals += [('results/' + f, v) for f, v in m72.evidence_seed_values(root=RESULTS, skip_prefix='m162-')[0]]
    sd, by = {x for g in ROWS for x in SEEDS[g]} | set(PIPE.values()), {}
    for f, v in vals:
        if v in sd:
            t = f.split('/')[1][:4].upper()
            by[t] = by.get(t, 0) + 1
    return {'excused_tasks': sorted(SEED_OWNERS), 'hits_by_task': by, 'ok': set(by) <= SEED_OWNERS}


# ------------------------------------------------------------------ binding
REBIND = {**m159.REBIND, **dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, AMEND_A_MARK=AMEND_A_MARK, OUT_DIR=OUT_DIR, PIPE=PIPE,
                                PIPELINE_SEEDS=sorted([*PIPE.values(), IDENT[2]]), IDENTITIES={}, CHECKS_LIMIT=CHECKS_LIMIT, BUDGET=BUDGET,
                                TOTAL_HARD_STOP=TOTAL_HARD_STOP, JOBS=JOBS, ME=ME, WHO=WHO, ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm,
                                model_path=model_path, committed_model_sha=committed_model_sha, seed_allowed=seed_allowed, seed_scan=seed_scan)}


def bind():
    for k, v in REBIND.items():
        if not hasattr(e9, k):
            raise SystemExit(f'M162: {k} is not in m139_hard_eval')
        setattr(e9, k, v)
    return e9.bind()


bind()


# ------------------------------------------------------------------ children
def cmd_episode(argv):
    """M159's child (the same calls in the same order) with the rule on."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M162: no forced Bomb steps')
    bind()
    g = e9.group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M162: unknown row')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M162 episode: seed / model / gate refused')
    std.install(a.stage, a.out_prefix, **std.STANDARD)
    m159.install_aim(a.out_prefix, ARM)
    if a.check and int(a.seed) == IDENT[2]:
        sys.modules['m93_shield_sweep'].CAP = m159.SHORT_CAP
    return m98.cmd_episode(argv)


def cmd_boss_child(a):
    """Open-loop replay of one committed episode up to the first snapshot with an active boss: the player's lives and Bombs there."""
    from native_rl.env import EnvConfig, REWARD_PRESETS, TaiseiEnv
    pre = pathlib.Path(a.episode_prefix)
    ep, bs = json.loads(pathlib.Path(f'{pre}.json').read_text()), set(json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())['bomb_steps'])
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=int(ep['stage']), difficulty=int(ep['difficulty']), practice=False,
                    max_frames=int(ep['cap']), **REWARD_PRESETS['v2.1'])
    out = {'episode': str(pre.relative_to(HERE)), 'boss_step': None, 'lives': None, 'bombs': None}
    with TaiseiEnv(cfg) as env:
        env.reset(seed=int(ep['seed']))
        for i, row in enumerate(m98.read_gz(f'{pre}.trace.jsonl.gz')):
            _, _, term, trunc, _ = env.step((int(row[0]), 1 if i in bs else 0))
            st = env.prev[0]
            if st.boss.active:
                out.update(boss_step=i, lives=int(st.player.lives), bombs=int(st.player.bombs), life_fragments=int(st.player.life_fragments),
                           bomb_fragments=int(st.player.bomb_fragments))
                break
            if term or trunc:
                break
    out['decisions'] = i + 1
    pathlib.Path(f'{a.out_prefix}.json').write_text(json.dumps(out, sort_keys=True) + '\n')
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ runner
def checks_passed(out_dir=None):
    f = pathlib.Path(out_dir or OUT_DIR) / 'checks' / 'checks.json'
    return f.exists() and bool(json.loads(f.read_text()).get('pass'))


def cmd_runner(a):
    m93 = m112.apply(ROWS[0], 'cp1')
    if m112.prereg_id(m112._events()) is None or not checks_passed():
        sys.exit('M162 needs its preregistration and passing step-0 checks')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    if int(a.hard_stop) > shard_worst(a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, fec.shard_of(run_specs(), a.shard, SHARDS['cp1']), 'cp1', int(a.shard))


# ------------------------------------------------------------------ load
def load_arm(out_dir, g, cp='cp1', parents=PARENTS, seeds=None):
    eps = m150._load(out_dir, cp, g, TASK_ID, [cand(p) for p in parents], SEEDS[g] if seeds is None else seeds)
    return None if eps is None else m159.with_aim(eps, ARM)


def load_ref(g, m159_out=None):
    """M159's collected map episodes; refused before this task's preregistration."""
    if m112.prereg_id(m112._events()) is None:
        raise RuntimeError('M162 reads the map only after its own preregistration')
    eps = m150._load(m159_out or M159_OUT, 'map', g, 'M159', [m159.cand(p, REF) for p in PARENTS], SEEDS[g])
    return None if eps is None else m159.with_aim(eps, REF)


def same_first_change(arm, ref):
    """REF's layer logs what AIM would have done: its first changed decision must be the ARM's."""
    k = {m159._key(x): x['aim']['changed'][:1] for x in ref}
    return sum(x['aim']['changed'][:1] != k[m159._key(x)] for x in arm)


def early_bombs(eps, until=EARLY):
    """Accepted Bombs before frame `until`: [death-bombs, proactive]."""
    b = [q for x in eps for q in x['bomb']['bombs'] if int(q['step']) < until and int(q['bombs_used_delta']) > 0]
    return [sum(not q['alive'][0] for q in b), sum(bool(q['alive'][0]) for q in b)]


def _replay(out_dir, g, low):
    f = pathlib.Path(out_dir) / f'replay_{g}' / 'replay.json'
    j = json.loads(f.read_text()) if f.exists() else None
    ok = bool(j and j.get('pass') and j.get('digest_equal') and low is not None and [int(j['seed']), lineage_of(j['cand'])] == low)
    return {'lowest_clear': low, 'replayed': j is not None, 'steps': None if j is None else j['steps'], 'ok': ok if low is not None else True}


# ------------------------------------------------------------------ compute
def compute(out_dir):
    od = pathlib.Path(out_dir)
    rep, v, c, c30, pr, boot, pair, per, early = ({} for _ in range(9))
    gen = stage_ok = db_ok = True
    other = 0
    for g in ROWS:
        by = {REF: load_ref(g), ARM: load_arm(od, g)}
        if any(x is None for x in by.values()):
            return {'verdict': 'INCOMPLETE'}
        rep[g] = {w: m159.report(x, g) for w, x in by.items()}
        o = {w: m144.outcomes(x, g) for w, x in by.items()}
        c[g], per[g] = {w: rep[g][w]['genuine_clears'] for w in by}, {w: rep[g][w]['per_lineage_genuine_clears'] for w in by}
        c30[g] = {w: rep[g][w]['mechanism_m159']['clears_by_30000'] for w in by}
        early[g] = {w: early_bombs(x) for w, x in by.items()}
        v[g] = {w: [o[w][k][1] for k in sorted(o[w])] for w in by}
        gen = gen and all(rep[g][w]['genuine_clears'] == rep[g][w]['reported_clears'] for w in by)
        stage_ok = stage_ok and all(rep[g][w]['all_episodes_stage_ok'] for w in by)
        db_ok = db_ok and not any(rep[g][w]['anatomy']['db_bad'] for w in by)
        pair[g], pr[g] = m159.pairing(by[ARM], by[REF]), m144.paired(o[ARM], o[REF])
        other += same_first_change(by[ARM], by[REF])
        boot[g] = {x: sum(int(o[ARM][(p, x)][0]) - int(o[REF][(p, x)][0]) for p in PARENTS) for x in SEEDS[g]}
    n, bad = sum(x['pairs'] for x in pair.values()), sum(len(x['mismatches']) for x in pair.values())
    integ = {'pairs': n, 'mismatches': bad, 'first_change_differs_from_the_one_ref_logged': other, 'db_bombs_ok': db_ok,
             'ok': bool(db_ok and bad <= m159.MISMATCH_MAX * n)}
    rr = {g: _replay(od, g, rep[g][ARM]['lowest_clear']) for g in ROWS}
    out = {'report': rep, 'genuine_clears': c, 'clears_by_frame_30000': c30, 'per_lineage': per, 'seed_paired': pr, 'pairing': pair, 'integrity': integ, 'replays': rr,
           'bombs_before_frame_1500_death_and_proactive': early, 'all_reported_clears_genuine': gen, 'all_episodes_stage_ok': stage_ok, 'values': v,
           'D_seed_cluster_bootstrap95_report_only': m144.cluster_bootstrap(boot, seed=162)}
    out['rule'] = {k: q for k, q in m159.final_rule(v, c, ARM, gen and stage_ok, all(x['ok'] for x in rr.values()), integ['ok']).items() if k != 'first_capability'}
    out['verdict'] = out['rule']['verdict']
    b = od / 'cp1' / 'budget.json'
    out['decisions'] = sum(json.loads(b.read_text())['charged'].values()) if b.exists() else None
    return out


SHOW = ('verdict', 'rule', 'genuine_clears', 'clears_by_frame_30000', 'per_lineage', 'seed_paired', 'integrity', 'bombs_before_frame_1500_death_and_proactive',
        'decisions', 'replays', 'replay_decisions', 'D_seed_cluster_bootstrap95_report_only')


def cmd_collect(a):
    """Committed runner outputs (manifests checked) -> OUT_DIR/cp1; replay each row's lowest-seed ARM clear in a fresh process; write cp1.json. M159's map must
    have been collected first (m159_stage6_life.py collect-map)."""
    m93, od = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    _, runners = fec.collect_outputs(RESULTS / JOBS['cp1'], 'cp1', od / 'cp1')
    r0 = compute(od)
    if 'replays' not in r0:
        sys.exit('M162 or map episodes incomplete')
    for g, r in r0['replays'].items():
        rd = od / f'replay_{g}'
        if r['lowest_clear'] is None or (rd / 'replay.json').exists():
            continue
        rd.mkdir(parents=True, exist_ok=True)
        sd, p = r['lowest_clear']
        rc, _ = m93._run(ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix',
                               str(od / 'cp1' / g / cand(p) / BOMB / str(sd)), '--out-prefix', str(rd / 'replay')], str(rd / 'replay.log'))
        if rc != 0:
            sys.exit(f'replay child rc {rc}')
        (rd / 'replay.log').unlink(missing_ok=True)
    res = compute(od)
    res.update(runners=runners, replay_decisions=sum(json.loads(f.read_text())['steps'] for f in od.glob('replay_*/replay.json')))
    (od / 'cp1.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in SHOW}, default=str, indent=1))
    return 0


def cmd_boss_stock(a):
    """Report only: lives and Bomb stock at the first boss, both arms, the first 4 seeds per row and lineage."""
    m93, od, jobs = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir), []
    specs = [(w, g, p, x) for g in ROWS for p in PARENTS for x in SEEDS[g][:BOSS_SEEDS] for w in (REF, ARM)]
    src = {REF: lambda g, p, x: M159_OUT / 'map' / g / m159.cand(p, REF) / BOMB / str(x), ARM: lambda g, p, x: od / 'cp1' / g / cand(p) / BOMB / str(x)}
    (od / 'boss_stock').mkdir(parents=True, exist_ok=True)
    for w, g, p, x in specs:
        pre = od / 'boss_stock' / f'{w}_{g}_{p}_{x}'
        if not pathlib.Path(f'{pre}.json').exists():
            cm = ME + ['boss-child', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(src[w](g, p, x)), '--out-prefix', str(pre)]
            jobs.append(lambda cm=cm, pre=pre: None if m93._run(cm, f'{pre}.log')[0] == 0 else (_ for _ in ()).throw(RuntimeError(str(pre))))
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'boss-stock replays failed: {errs}')
    rows = {k: json.loads((od / 'boss_stock' / f'{"_".join(map(str, k))}.json').read_text()) for k in specs}
    res = {'per_row': {g: {w: boss_summary([q for k, q in rows.items() if k[:2] == (w, g)]) for w in (REF, ARM)} for g in ROWS},
           'all': {w: boss_summary([q for k, q in rows.items() if k[0] == w]) for w in (REF, ARM)}, 'decisions': sum(q['decisions'] for q in rows.values())}
    for f in (od / 'boss_stock').glob('*.log'):
        f.unlink()
    (od / 'boss_stock.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n')
    print(json.dumps(res, indent=1))
    return 0


def boss_summary(q):
    """Pure (tested)."""
    s = [x for x in q if x['boss_step'] is not None]
    return {'episodes': len(q), 'reached_a_boss': len(s), 'mean_lives': round(sum(x['lives'] for x in s) / len(s), 3) if s else None,
            'mean_bombs': round(sum(x['bombs'] for x in s) / len(s), 3) if s else None}


# ------------------------------------------------------------------ step 0
def cmd_step0(a):
    m93, od = m112.apply(ROWS[0], 'cp1'), pathlib.Path(a.out_dir)
    out = od / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': {f: fec.sha256(HERE / f) for f in [*PIN, *m159.PIN, *std.PIN]}, 'driver': {'m162_aim_stage6.py': fec.sha256(__file__)},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')}, 'library_sha256': fec.sha256(a.library),
           'models': {c: {'sha256': fec.sha256(model_path(c)), 'committed': committed_model_sha(c)} for c in ALL_CANDS}, 'seed_owners': seed_owners(),
           'map_outputs_in_this_checkout': (RESULTS / m159.JOBS['map']).exists()}
    ok = all(x['committed'] is not None and x['sha256'] == x['committed'] for x in res['models'].values()) and res['seed_owners']['ok']
    print(json.dumps({'static': ok, 'seed_owners': res['seed_owners'], 'map_outputs_in_this_checkout': res['map_outputs_in_this_checkout']}), flush=True)
    if not ok:
        sys.exit('M162 static checks failed')
    ck, jobs = fec.Checks(m93, out / 'budget.json', CHECKS_LIMIT), []
    gi, pi, xi = IDENT
    idp, pipe = out / 'identity' / gi / cand(pi) / BOMB / str(xi), out / 'pipeline' / 's6e' / cand(P0) / BOMB / str(PIPE['s6e'])
    for key, g, p, x, pre, worst in (('identity', gi, pi, xi, idp, m159.SHORT_CAP + m98.EP_SLACK), ('pipeline', 's6e', P0, PIPE['s6e'], pipe, epw('s6e'))):
        if not pathlib.Path(f'{pre}.json').exists():
            m112.apply(g, 'cp1')
            cm = m93.episode_cmd(a, cand(p), *SD[g][:2], x, BOMB, pre, check=True)
            jobs.append(lambda key=key, cm=cm, pre=pre, worst=worst: ck.run(key, cm, pre, worst))
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'checks episodes failed: {errs}')
    rp = out / 'replay' / 'replay'
    if not pathlib.Path(f'{rp}.json').exists():
        ck.run('replay', ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pipe), '--out-prefix', str(rp)], rp, epw('s6e'))
    ref = M159_OUT / 'checks' / 'gate' / gi / m159.cand(pi, ARM) / BOMB / str(xi)
    eq = m136.k2_identity_compare(idp, ref)
    for s in ('db', 'hold', 'life5', 'aim'):
        eq[f'{s}_record'] = json.loads(pathlib.Path(f'{idp}.{s}.json').read_text()) == json.loads(pathlib.Path(f'{ref}.{s}.json').read_text())
    res['identity'] = {'ref': str(ref.relative_to(HERE)), 'equal': eq, 'pass': all(eq.values())}
    ep = load_arm(out, 's6e', 'pipeline', [P0], [PIPE['s6e']])[0]
    m112.apply('s6e', 'cp1')
    e, r = ep['ep'], json.loads(pathlib.Path(f'{rp}.json').read_text())
    won = bool(e['report'].get('cleared'))
    res['pipeline'] = {'seed': PIPE['s6e'], 'decisions': e['decisions'], 'deaths': e['report']['deaths'], 'cleared': won, 'cap': e['cap'],
                       'stage_ok': m104.stage_ok(m104._stage_rec(ep['prefix']), ep['obs'], 6), 'difficulty_ok': e['difficulty_values'] == [1],
                       'genuine': m112.genuine(ep, 's6e') if won else None, 'mechanism': m159.stage6_mechanism([ep]),
                       'replay': {k: r.get(k) for k in ('pass', 'digest_equal', 'steps', 'deaths', 'won')}}
    res['decisions'] = used_before(a.out_dir)
    p = res['pipeline']
    res['pass'] = bool(res['identity']['pass'] and p['stage_ok'] and p['difficulty_ok'] and p['cap'] == m159.CAP40 and (p['genuine'] is None or p['genuine'][0])
                       and p['replay']['pass'] and p['replay']['digest_equal'])
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'identity', 'pipeline')}, default=str, indent=1))
    return 0 if res['pass'] else 1


def used_before(out_dir):
    f = pathlib.Path(out_dir) / 'checks' / 'budget.json'
    return sum(json.loads(f.read_text())['charged'].values()) if f.exists() else 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('replay', 'boss-child'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
            s.add_argument(f'--{k}', required=True)
    m150.add_runner_args(sub.add_parser('m162-cp1'))
    for name in ('step0', 'collect', 'boss-stock'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--nproc', type=int, default=2)
    for name in ('recompute', 'shard-stops'):
        sub.add_parser(name).add_argument('--out-dir', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode == 'replay':
        return m112.cmd_replay(a)
    if a.mode == 'shard-stops':
        r = shard_stops(used_before(a.out_dir))
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    if a.mode == 'recompute':
        r, prev = compute(a.out_dir), json.loads((pathlib.Path(a.out_dir) / 'cp1.json').read_text())
        same = all(json.dumps(r.get(k), default=str, sort_keys=True) == json.dumps(prev.get(k), default=str, sort_keys=True)
                   for k in ('rule', 'genuine_clears', 'clears_by_frame_30000', 'seed_paired', 'integrity'))
        print(json.dumps({'verdict': r.get('verdict'), 'cp1_reproduced': same}))
        return 0 if same else 1
    return {'boss-child': cmd_boss_child, 'm162-cp1': cmd_runner, 'step0': cmd_step0, 'collect': cmd_collect, 'boss-stock': cmd_boss_stock}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
