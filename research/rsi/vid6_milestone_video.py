#!/usr/bin/env python3
"""VID-6 (brief claude/taisei-rsi-worker-brief-20261216-f.md lane B 4; governance G4): milestone-6 video of SHORT-143 lineage 48600 in M150's DB
stack (M121 ARM stack + death-bomb rule; Bombs allowed) on Stage 6 Easy, 30k cap -- the first Stage 6 capability (M150, audit run 30 PASS).

Agent and row are pre-chosen by the supervisor (Cycle 110: best lineage on fresh seeds, 8/16). Seed rule (brief): play the dev seeds in order from
42152 until the first genuine clear; render that episode; none clears -> the longest survival. The dev episodes choose nothing else.
Never fake or reconstruct footage: the pipeline of VID-1..5 (genuine gl33 renderer, Mesa llvmpipe, Xvfb, X11 SDL3; every presented swap captured by
the m5_frame_probe.c probe) is reused; this file rebinds vid5_milestone_video.py's names.

Steps: record (one dev seed, or --identity = the committed M150 CP2 episode 185205), select, replay + compare, verify, tamper, build-probe, render,
encode, finalize, recompute.
  record    M150's own pinned episode child with VID-6's dev gate and the read-only per-frame observer underneath; saves the native .tsr.
  compare   there is no committed runner episode of these dev seeds, so the pipeline identity is: (1) the same wrapper reproduces the committed M150
            CP2 episode 185205 field by field; (2) a fresh-process open-loop replay of the dev episode is digest-equal; (3) genuine clear.
  highlight 90 s that END one second after the boss defeat (brief: the highlight includes the defeat).
Budget <= 0.5M simulator decisions. Names no sealed seed.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'my_test'))
sys.path.insert(0, str(HERE))
import vid5_milestone_video as v5  # noqa: E402

m32, m46, m47, v1 = v5.m32, v5.m46, v5.m47, v5.v1
TASK_ID, ROW, STAGE, EASY, LINEAGE = 'VID-6', 's6e', 6, 1, 48600
DEV_SEEDS = list(range(42152, 42168))
CAP, DECISION_CAP = 30_000, 500_000
AGENT_NAME, CAND = 'SHORT-143-48600 (M150 DB stack)', f'm150_db_short143_of_{LINEAGE}'
AGENT_SHA256 = 'bb66f088a85faed751b900f15518f1c68f3e17562f56a8b09b31da50486d3247'
M150_SHA256 = '3cf500432de11b6ae1fe5b895ef8094563ebd3373b2018c698e989972347bd6f'
IDENT_SEED = 185205
IDENT_REF = HERE / 'evidence' / 'm150_death_bomb_20261216' / 'cp2' / ROW / CAND / 'bomb' / str(IDENT_SEED)
EVID = HERE / 'evidence' / 'vid6_milestone_video_20261216'
STACK = 'M150 DB child = M121 ARM stack (S30F + combined fork + M98 rule + learned-request layer) + death-bomb rule'
LADDER = v5.LADDER + [('480x360', 38), ('400x300', 34), ('400x300', 37), ('400x300', 40)]
sha256, read_jsonl, write_gz = v5.sha256, v5.read_jsonl, v5.write_gz


# ------------------------------------------------------------------ pure rules (tested)
def choose(episodes):
    """episodes = [(seed, genuine clear, alive frames)] in playing order -> the seed to render (None while the rule wants another episode)."""
    want = DEV_SEEDS[:len(episodes)]
    if [e[0] for e in episodes] != want:
        raise ValueError('dev seeds must be played in order from 42152')
    for s, ok, _ in episodes:
        if ok:
            return s
    return max(episodes, key=lambda e: (e[2], -e[0]))[0] if len(episodes) == len(DEV_SEEDS) else None


def highlight_window(ev, hit_frames, last_frame):
    """90 s ending one second after the defeat (or at the last frame)."""
    end = min(ev['D'] + 60, last_frame)
    return max(1, end - 5400), end


def selected():
    f = EVID / 'selected.json'
    return json.loads(f.read_text())['seed'] if f.exists() else None


def rebind():
    s = selected()
    if s is None:
        sys.exit('VID-6: no episode selected yet')
    for k, v in dict(TASK_ID=TASK_ID, SEED=s, STAGE=STAGE, HARD=EASY, LINEAGE=LINEAGE, ROW=ROW, AGENT_NAME=AGENT_NAME, CAND=CAND,
                     AGENT_SHA256=AGENT_SHA256, DECISION_CAP=DECISION_CAP, NAME=f'short143_db_48600_s6e_{s}', LADDER=LADDER).items():
        if not hasattr(v5, k):
            raise SystemExit(f'vid5 has no {k}')
        setattr(v5, k, v)
    return s


def m150mod():
    if sha256(HERE / 'm150_death_bomb.py') != M150_SHA256:
        sys.exit('m150_death_bomb.py differs from its pin')
    import m150_death_bomb as m150
    return m150


def cmd_record(a):
    m150 = m150mod()
    import m54_stage3_curriculum as m54
    from native_rl import torch_ppo
    seed = IDENT_SEED if a.identity else int(a.seed)
    if not a.identity and seed not in DEV_SEEDS:
        sys.exit('VID-6 records dev seeds only')
    if sha256(m150.model_path(CAND)) != AGENT_SHA256 or m150.committed_model_sha(CAND) != AGENT_SHA256:
        sys.exit('agent model gate failed')
    out = pathlib.Path(a.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)

    def seed_allowed(x, events=None):
        return (x.cand, int(x.seed), int(x.stage), int(x.difficulty), x.arm) == (CAND, seed, STAGE, EASY, 'bomb')
    m150.e9.seed_allowed = seed_allowed                            # VID-6's own gate: this one episode
    rows = []
    m54._install()
    base = torch_ppo.TaiseiEnv

    class Observer(base):                                           # VID-5's read-only observer + the native replay save
        def _observe(self, snapshot):
            st, arr = snapshot
            b = st.boss
            rows.append({'logical_frame': int(st.logical_frame), 'player': [float(st.player.position.x), float(st.player.position.y)],
                         'projectile_count': int(st.projectile_count), 'laser_count': int(st.laser_count), 'alive': bool(st.player.alive),
                         'stage_clear': int(st.stage_clear), 'episode_status': int(st.episode_status), 'deaths': int(st.deaths),
                         'boss': {k: (float(getattr(b, k)) if k in ('hp', 'max_hp') else int(getattr(b, k))) for k in m46.BOSS_KEYS}})
            return super()._observe(snapshot)

        def __exit__(self, *exc):
            self.native.save_replay(str(out) + '.tsr')
            r = super().__exit__(*exc)
            write_gz(str(out) + '.frames.jsonl.gz', rows)
            return r
    torch_ppo.TaiseiEnv = Observer
    return m150.cmd_episode(['episode', '--library', a.library, '--resource-path', a.resource_path, '--cand', CAND, '--model',
                             str(m150.model_path(CAND)), '--arm', 'bomb', '--out-prefix', str(out), '--stage', str(STAGE), '--difficulty', str(EASY),
                             '--seed', str(seed)])


def genuine_of(prefix):
    m150 = m150mod()
    m150.e9.bind()
    m150.m112.apply(ROW, 'cp1')
    ep = json.loads(pathlib.Path(f'{prefix}.json').read_text())
    x = {'prefix': str(prefix), 'ep': ep, 'obs': json.loads(pathlib.Path(f'{prefix}.m97obs.json').read_text())}
    return ep, m150.m112.genuine(x, ROW) if ep['report'].get('cleared') else (False, ['not cleared'])


def cmd_select(a):
    eps = []
    for s in DEV_SEEDS:
        pre = EVID / 'resim' / str(s)
        if not pathlib.Path(f'{pre}.json').exists():
            break
        ep, (ok, fails) = genuine_of(pre)
        eps.append((s, bool(ok), int(ep['report']['alive_frames']), int(ep['report']['deaths']), int(ep['decisions']), fails))
    s = choose([e[:3] for e in eps]) if eps else None
    res = {'episodes': [dict(zip(('seed', 'genuine_clear', 'alive_frames', 'deaths', 'decisions', 'failed_checks'), e)) for e in eps], 'seed': s}
    if s is not None:
        (EVID / 'selected.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res))
    return 0


def cmd_replay(a):
    m150 = m150mod()
    m150.e9.bind()
    m150.m112.apply(ROW, 'cp1')
    return m150.m112.cmd_replay(a)


def cmd_compare(a):
    s = rebind()
    m150 = m150mod()
    p = str(EVID / 'resim' / str(s))
    mine, (ok, fails) = genuine_of(p)
    ident, ref = EVID / 'identity' / str(IDENT_SEED), IDENT_REF
    eq = m150.e9.m136.k2_identity_compare(str(ident), str(ref))
    eq['db_record'] = json.loads(pathlib.Path(f'{ident}.db.json').read_text()) == json.loads(pathlib.Path(f'{ref}.db.json').read_text())
    rep = mine['report']
    rp = json.loads(pathlib.Path(f'{p}_replay.json').read_text())
    res = {'identity_committed_episode': str(ref.relative_to(HERE)), 'identity': eq, 'digest': rep.get('digest'), 'trace_rows': int(mine['decisions']),
           'open_loop_replay': {k: rp.get(k) for k in ('pass', 'digest_equal', 'steps', 'frames', 'deaths', 'won', 'bombs_used')},
           'digest_equal': bool(rp['digest_equal']), 'model_sha256': mine['model_sha256'], 'difficulty_values': mine['difficulty_values'],
           'new_tsr_sha256': sha256(p + '.tsr'), 'genuine_clear': bool(ok), 'genuine_failed': fails,
           'stage_record': json.loads(pathlib.Path(f'{p}.stage.json').read_text())}
    bomb, learned, db = (json.loads(pathlib.Path(f'{p}.{x}.json').read_text()) for x in ('bomb', 'learned', 'db'))
    res['hit_anatomy'] = m150.hit_anatomy(bomb['life_losses'], bomb['bombs'])
    res['death_bombs_requested'] = db['requests']
    res['report'] = {k: rep[k] for k in ('frames', 'alive_frames', 'won', 'cleared', 'deaths', 'bombs_used', 'boss_damage')}
    rows = read_jsonl(p + '.frames.jsonl.gz')
    res['events'], res['hits'] = m46.events(rows), v1.hits(rows)
    res['bomb_frames'] = [e['logical_frame'] for e in rep['skill_events'] if e['bomb_use_confirmed']]
    res['highlight_window'] = list(highlight_window(res['events'], [h['frame'] for h in res['hits']], res['events']['last_observed_frame']))
    res['pass'] = bool(all(eq.values()) and rp['pass'] and rp['digest_equal'] and res['genuine_clear'] and res['difficulty_values'] == [EASY]
                       and res['model_sha256'] == AGENT_SHA256)
    pathlib.Path(p + '.compare.json').write_text(json.dumps(res, indent=2, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'identity', 'trace_rows', 'open_loop_replay', 'genuine_clear', 'events', 'hits', 'bomb_frames',
                                          'highlight_window')}, sort_keys=True, default=str))
    return 0 if res['pass'] else 1


def cmd_finalize(a):
    rebind()
    rc = v5.cmd_finalize(a)
    f = pathlib.Path(a.evidence_dir) / 'result.json'
    r = json.loads(f.read_text())
    r['agent']['stack'] = STACK
    r['dev_episodes'] = json.loads((EVID / 'selected.json').read_text())['episodes']
    r['decisions'] = {'dev_episodes': sum(e['decisions'] for e in r['dev_episodes']), 'hard_stop': DECISION_CAP}
    w = r['pipeline_identity']['highlight_window']
    r['highlight_includes_defeat'] = w[0] < r['events']['D'] <= w[1]
    r['acceptance']['highlight_includes_defeat'] = r['highlight_includes_defeat']
    r['acceptance']['pass'] = bool(r['acceptance']['pass'] and r['highlight_includes_defeat'])
    f.write_text(json.dumps(r, indent=2, sort_keys=True) + '\n')
    print(json.dumps(r['acceptance']))
    return 0 if r['acceptance']['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ('verify', 'tamper', 'build-probe', 'render', 'encode', 'recompute'):
        rebind()
        return v5.main(argv)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    r = sub.add_parser('record')
    r.add_argument('--library', required=True)
    r.add_argument('--resource-path', required=True)
    r.add_argument('--seed', type=int, default=DEV_SEEDS[0])
    r.add_argument('--identity', action='store_true')
    r.add_argument('--out-prefix', required=True)
    q = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        q.add_argument(f'--{k}', required=True)
    sub.add_parser('select')
    sub.add_parser('compare')
    sub.add_parser('finalize').add_argument('evidence_dir')
    a = p.parse_args(argv)
    rc = {'record': cmd_record, 'replay': cmd_replay, 'select': cmd_select, 'compare': cmd_compare, 'finalize': cmd_finalize}[a.mode](a)
    sys.exit(rc if isinstance(rc, int) else 0)


if __name__ == '__main__':
    main()
