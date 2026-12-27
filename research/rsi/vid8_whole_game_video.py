#!/usr/bin/env python3
"""VID-8 (brief claude/taisei-rsi-worker-brief-20261218.md lane A 2; governance G4): one whole game of Taisei on film, six stages on one credit.

Agent, difficulty and seeds are fixed by the supervisor (Cycle 122): M161's agent exactly as played (SHORT-143 + DB + HOLD1 + LIFE5 + SWEPT+BODY; no AIM, no LASER),
lineage 48600, Normal, dev seeds 42152-42157 (one per stage). If that game is not cleared, 42158-42163 once; if neither is, the one that got further is shown and said
to be lost. Nothing else is chosen from these games.
Never fake or reconstruct footage: every video frame is a back buffer that the genuine gl33 renderer presented while the patched game played the replay file
(Mesa llvmpipe, Xvfb, X11 SDL3; m5_frame_probe.c, the pipeline of VID-1..7).

  play         M161's pinned whole-game child with a read-only per-frame observer underneath: the committed M161 game 48600 / 178800 (identity) and the dev
               game, in two processes; then the dev game's open-loop replay in a fresh process.
  select       identity on every field, replay, genuineness, the game's own --verify-replay -> selected.json
  vid8-render  (runner, --shard k = stage k + 1) the game plays stage k of the one replay file: split_tsr copies that stage's record and events byte for byte into a file
               of its own (a release build cannot start a replay at a later stage; every replayed stage starts from its own recorded player state anyway), and the game's
               own --verify-replay must pass on it. The probe captures every presented swap and logs frame, position and object counts of each. The stage's swaps go to a 30 fps small part of the full film (every second swap), bit rate = the stage's share
               of 30 MB; stills; on Stage 6 also the highlight (60 fps, all swaps).
  join         the six parts are joined without re-encoding; result.json; recompute re-derives every check from the committed logs.
Budget <= 600,000 decisions. Names no sealed seed."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shlex
import subprocess
import sys
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m167_hard_one_credit as m167  # noqa: E402  (pins M161's driver and whole_game.py)

g61, full, fec, m112, m150 = m167.g61, m167.full, m167.fec, m167.m112, m167.m150
import m32_replay_render as m32  # noqa: E402
import m46_clear_render as m46  # noqa: E402
import m47_clear_swap_render as m47  # noqa: E402

TASK_ID, LINEAGE, DIFF, DEV_FIRST, IDENT_FIRST = 'VID-8', 48600, 'n', (42152, 42158), 178800
OUT_DIR = HERE / 'evidence' / 'vid8_whole_game_video_20261218'
VIDEO_DIR = HERE / 'evidence' / 'videos' / 'G2-8_whole_game_48600_normal'
JOBS = {'render': 'vid8-render-20261218'}
LIMIT, FULL_MAX_BYTES, FULL_TARGET_BYTES, HIGHLIGHT_MAX_BYTES = 600_000, 30_000_000, 28_600_000, 45_000_000
FULL_SIZE, FULL_FPS, WINDOW, SWAP_TAIL, SWAP_MAX = (384, 288), 30, (800, 600), 600, 60_000
NAME = 'short143_48600_whole_game_normal'
ME = [sys.executable, '-X', 'utf8', str(pathlib.Path(__file__).resolve())]
SWITCHES = dict(db=True, hold1=True, life5=True, contact='body')              # M161's preregistered stack
CAND = f'vid8_game_short143_of_{LINEAGE}'
STACK = 'M161: SHORT-143 + M121 ARM stack + DB + HOLD1 + LIFE5 + SWEPT+BODY'


def seed_allowed(a, events=None):
    """Only these games: the committed M161 game and the two dev games, lineage 48600, Normal."""
    return (a.cand, int(a.difficulty), a.arm) == (CAND, 2, 'bomb') and int(a.stage) in g61.CAPS and int(a.seed) not in g61.m144.SEALED \
        and int(a.seed) - int(a.stage) + 1 in (IDENT_FIRST, *DEV_FIRST)


def rebind():
    first = [IDENT_FIRST, *DEV_FIRST]
    stages = {f's{k}n': (k, 2, g61.CAPS[k], [f + k - 1 for f in first]) for k in g61.CAPS}
    new = dict(TASK_ID=TASK_ID, PREREG_MARK='VID-8 has no preregistration', OUT_DIR=OUT_DIR, DIFFS={'n': 2}, FIRST={'n': first}, ROWS=tuple(stages), GROUPS=tuple(stages),
               STAGES=stages, PREFIX='vid8_game_short143_of_', ME=ME, seed_allowed=seed_allowed, switches=lambda stage: dict(SWITCHES), full=full)
    vars(g61).update(new)
    g61.ALL_CANDS = [CAND]
    g61.REBIND = {**g61.REBIND, **{k: new[k] for k in ('TASK_ID', 'PREREG_MARK', 'OUT_DIR', 'STAGES', 'GROUPS', 'ME', 'seed_allowed')}, 'ALL_CANDS': [CAND]}
    return g61.bind()


rebind()


# ------------------------------------------------------------------ play
def cmd_game(a):
    """Child: M161's game child, unchanged, over VID-6's read-only observer (one row per observed frame, one file per stage)."""
    import m54_stage3_curriculum as m54
    from native_rl import torch_ppo
    m54._install()
    base, rows, out = torch_ppo.TaiseiEnv, [], pathlib.Path(a.out_dir) / a.cp / 'frames'
    out.mkdir(parents=True, exist_ok=True)

    class Observer(base):
        def _observe(self, snapshot):
            st = snapshot[0]
            b = st.boss
            rows.append({'logical_frame': int(st.logical_frame), 'player': [float(st.player.position.x), float(st.player.position.y)], 'stage': int(st.stage_id),
                         'projectile_count': int(st.projectile_count), 'laser_count': int(st.laser_count), 'alive': bool(st.player.alive), 'lives': int(st.player.lives),
                         'stage_clear': int(st.stage_clear), 'episode_status': int(st.episode_status), 'deaths': int(st.deaths), 'bombs_used': int(st.bombs_used),
                         'boss': {k: (float(getattr(b, k)) if k in ('hp', 'max_hp') else int(getattr(b, k))) for k in m46.BOSS_KEYS}})
            return super()._observe(snapshot)

        def __exit__(self, *exc):
            r = super().__exit__(*exc)
            m32.write_gz(str(out / f'{a.lineage}_{a.first}_s{rows[-1]["stage"]}.jsonl.gz'), rows)
            rows.clear()
            return r
    torch_ppo.TaiseiEnv = Observer
    return g61.cmd_game(a)


def game_file(cp, first):
    return OUT_DIR / cp / 'games' / f'{LINEAGE}_{first}'


def cleared(cp, first):
    f = game_file(cp, first)
    return pathlib.Path(f'{f}.json').exists() and json.loads(pathlib.Path(f'{f}.json').read_text())['one_credit_clear']


def cmd_play(a):
    """Identity and dev game side by side (a game already on disk is kept and charged); the second dev game only if the first is not cleared; replays of the dev games."""
    m93 = m112.apply('s1n', 'cp1')
    (OUT_DIR / 'play').mkdir(parents=True, exist_ok=True)
    args, ck = ['--library', a.library, '--resource-path', a.resource_path], fec.Checks(m93, OUT_DIR / 'play' / 'budget.json', LIMIT)

    def play(key, first):
        f = game_file('play', first)
        if pathlib.Path(f'{f}.json').exists():
            if key not in json.loads(ck.bud.path.read_text() if ck.bud.path.exists() else '{"charged": {}}')['charged']:
                ck.bud.reserve(key, 125_000)
                ck.bud.settle(key, json.loads(pathlib.Path(f'{f}.json').read_text())['decisions'], {'job': key, 'rc': 0, 'wall_s': None, 'note': 'played by the same child, started by hand'})
        else:
            ck.run(key, ME + ['game', *args, '--out-dir', str(OUT_DIR), '--cp', 'play', '--lineage', str(LINEAGE), '--diff', DIFF, '--first', str(first)], f, 125_000)

    def replay(first):
        f = OUT_DIR / 'play' / f'replay_{first}'
        if not pathlib.Path(f'{f}.json').exists():
            ck.run(f'replay_{first}', ME + ['replay', *args, '--game', str(game_file('play', first)), '--out-prefix', str(f)], f, 125_000)
    errs = m93.pool_run([lambda: play('identity', IDENT_FIRST), lambda: play('dev_1', DEV_FIRST[0])], 2)
    if not errs:
        replay(DEV_FIRST[0])
        if not cleared('play', DEV_FIRST[0]):
            play('dev_2', DEV_FIRST[1])
            replay(DEV_FIRST[1])
    return 1 if errs else 0


# ------------------------------------------------------------------ select (checks of the game)
def take(job, name):
    """One committed runner folder, manifest checked."""
    d = g61.RESULTS / JOBS[job] / name
    for line in (d / 'SHA256SUMS').read_text().splitlines():
        h, _, rel = line.partition('  ')
        if fec.sha256(d / rel) != h:
            sys.exit(f'manifest mismatch {d}/{rel}')
    return d


def pick(games):
    """Pure (tested). games = [(first seed, cleared on one credit, stages cleared)] in playing order -> the first seed to film."""
    if [g[0] for g in games] != list(DEV_FIRST[:len(games)]) or not games:
        raise ValueError('dev games are played in order from 42152')
    for f, ok, _ in games:
        if ok:
            return f
    return max(games, key=lambda g: (g[2], -g[0]))[0] if len(games) == len(DEV_FIRST) else None


def stage_rows(root, first, k):
    return m32.read_jsonl(str(pathlib.Path(root) / 'play' / 'frames' / f'{LINEAGE}_{first}_s{k}.jsonl.gz'))


def highlight_window(ev):
    """90 s that end one second after the defeat (or with the last observed frame)."""
    end = min(ev['D'] + 60, ev['last_observed_frame'])
    return [max(1, end - 5399), end]


def cmd_select(a):
    ref = HERE / m167.ID_GAME[3]
    g = g61.load_game(OUT_DIR, 'play', LINEAGE, IDENT_FIRST, DIFF)
    eq = {'game': {**m167.game_equal({k: v for k, v in g.items() if k != 'eps'}, json.loads((ref / 'games' / f'{LINEAGE}_{IDENT_FIRST}.json').read_text())),
                   'replay_file': m167.same_tsr(f"{game_file('play', IDENT_FIRST)}.tsr", ref / 'games' / f'{LINEAGE}_{IDENT_FIRST}.tsr')}}
    for r in g['stages']:
        eq[r['row']] = m167.same_records(g61.stage_prefix(OUT_DIR, 'play', r['row'], LINEAGE, r['seed']), ref / r['row'] / f'm161_game_short143_of_{LINEAGE}' / 'bomb' / str(r['seed']))
    games = [(f, cleared('play', f), json.loads(pathlib.Path(f'{game_file("play", f)}.json').read_text())['stages_cleared'])
             for f in DEV_FIRST if pathlib.Path(f'{game_file("play", f)}.json').exists()]
    first = pick(games)
    if first is None:
        sys.exit('VID-8: no game to film yet')
    d = g61.load_game(OUT_DIR, 'play', LINEAGE, first, DIFF)
    f = game_file('play', first)
    ok, why = g61.genuine_game(d) if d['one_credit_clear'] else (False, ['not cleared'])
    rp, ev = json.loads((OUT_DIR / 'play' / f'replay_{first}.json').read_text()), {}
    stages = []
    for r, x in zip(d['stages'], d['eps']):
        rows = stage_rows(OUT_DIR, first, r['stage'])
        ev = m46.events(rows)
        lost = [b['logical_frame'] for p, b in zip(rows, rows[1:]) if b['deaths'] > p['deaths']]
        stages.append({'stage': r['stage'], 'seed': r['seed'], 'frames': rows[-1]['logical_frame'], 'decisions': r['decisions'], 'cleared': r['cleared'], 'events': ev,
                       'lives_start': r['start']['lives'], 'lives_end': r['end']['lives'], 'bombs_start': r['start']['bombs'], 'bombs_used': r['end']['bombs_used'] - r['start']['bombs_used'],
                       'power_start': r['start']['stored_power'], 'score_end': r['end']['score'], 'lives_lost_at': lost, 'hits': len(x['bomb']['life_losses'])})
    res = {'games': [dict(zip(('first_seed', 'one_credit_clear', 'stages_cleared'), q)) for q in games], 'first_seed': first, 'genuine_clear': ok, 'genuine_failed': why,
           'identity': {'ref': f'{m167.ID_GAME[3]}/games/{LINEAGE}_{IDENT_FIRST}', 'equal': eq, 'fields': sum(len(v) for v in eq.values()), 'pass': all(all(v.values()) for v in eq.values())},
           'replay': {k: rp[k] for k in ('pass', 'equal', 'decisions')}, 'stages': stages, 'tsr_sha256': fec.sha256(f'{f}.tsr'), 'highlight_window': highlight_window(ev),
           'verify_replay_by_the_game': g61.verify_tsr(a.taisei_exe, f'{f}.tsr', a.resource_path, OUT_DIR / 'storage.tmp'),
           'decisions': sum(json.loads((OUT_DIR / 'play' / 'budget.json').read_text())['charged'].values())}
    v = res['verify_replay_by_the_game']
    res['pass'] = bool(res['identity']['pass'] and rp['pass'] and v['pass'] and v['stages_entered'] == [s['stage'] for s in stages] and (ok or not d['one_credit_clear']))
    (OUT_DIR / 'selected.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'identity'}, default=str, indent=1), res['identity']['fields'], res['identity']['pass'])
    return 0 if res['pass'] else 1


# ------------------------------------------------------------------ render one stage
def bit_rate(total_frames, target=FULL_TARGET_BYTES):
    """Bits per second of film so that all parts together stay under the limit (every second frame at 30 fps = real time)."""
    return int(target * 8 / (total_frames / 60))


def labels_of(s, lives_lost):
    ev = s['events']
    out = {ev['B'] + 60: 'boss', ev['D'] - 10: 'before_defeat', ev['D']: 'defeat'} if ev.get('B') and ev.get('D') else {}
    if lives_lost:
        out.setdefault(lives_lost[0] - 1, 'first_life_lost')
    return out


def split_tsr(data, k):
    """Pure (tested). The k-th stage (1-based) of a replay file as a file of its own: header, player name and flags kept, the stage's record and events copied byte for byte."""
    import struct

    import human_demo_convert as hdc
    z, off = hdc._zstd(), struct.unpack_from('<I', data, 17)[0]
    meta, events = z.ZstdDecompressor().decompress(data[21:off]), z.ZstdDecompressor().decompress(data[off:])
    st, o, size = hdc.parse_tsr(data)['stages'], meta[0] + 1, struct.calcsize(hdc.STAGE_FMT)
    first = sum(len(x['events']) for x in st[:k - 1])
    rec = meta[o + 6 + size * (k - 1):o + 6 + size * k]
    m = z.compress(meta[:o + 4] + struct.pack('<H', 1) + rec)
    return data[:17] + struct.pack('<I', 21 + len(m) + 4) + m + bytes(4) + z.compress(events[7 * first:7 * (first + len(st[k - 1]['events']))]) + data[-1:]


class Sink:
    """Takes the captured swaps of one stage in order, each once, deletes the files, feeds the encoders. Stops at the first swap of another stage."""
    def __init__(self, rdir, encoders, keep):
        self.rdir, self.enc, self.keep, self.pos, self.queue = rdir, encoders, keep, 0, []
        self.fed, self.last, self.over, self.kept, self.sums, self.skipped = 0, None, False, {}, hashlib.sha256(), 0

    def take(self, g):
        p = self.rdir / f"swap_{g['swap_capture']:07d}.ppm"
        if self.over or not g['stage'] or (self.last is not None and g['frames'] < self.last):
            self.over = self.over or (self.last is not None and bool(g['stage']))
            self.skipped += 1
            p.unlink(missing_ok=True)
            return
        self.last = g['frames']
        data = p.read_bytes()
        self.sums.update(hashlib.sha256(data).digest())
        for want, ff in self.enc:
            if want(self.fed, g['frames']):
                ff.stdin.write(data)
        if g['frames'] in self.keep and g['frames'] not in self.kept:
            self.kept[g['frames']] = p.rename(self.rdir / f"keep_{g['frames']:06d}.ppm")
        else:
            p.unlink()
        self.fed += 1

    def poll(self):
        with open(self.rdir / 'probe.jsonl') as f:
            f.seek(self.pos)
            chunk = f.read()
        cut = chunk.rfind('\n') + 1
        self.pos += cut
        n = 0
        for line in chunk[:cut].splitlines():
            g = json.loads(line)
            if 'swap_capture' in g:                                           # logged after the file is closed
                self.take(g)
                n += 1
        return n


def ffmpeg_raw(size_in, args):
    return ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'image2pipe', '-framerate', '60', '-c:v', 'ppm', '-i', '-', *args]


def setup_renderer(work, src_exe):
    """X11 SDL3 of the same tag + the probe, built here."""
    work.mkdir(parents=True, exist_ok=True)
    subprocess.run('sudo apt-get install -y xvfb ffmpeg mesa-utils libgl1-mesa-dri libegl-dev libgl-dev libx11-dev libxext-dev libxcursor-dev libxi-dev libxrandr-dev '
                   'libxss-dev libxfixes-dev libxkbcommon-dev libxtst-dev >/dev/null', shell=True, check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pillow'], check=True)
    tag = 'taisei-3.4.12'
    subprocess.run(['git', 'clone', '-q', '--depth', '1', '--branch', tag, 'https://github.com/taisei-project/SDL.git', str(work / 'sdl')], check=True)
    subprocess.run(['cmake', '-S', str(work / 'sdl'), '-B', str(work / 'sdl-build'), '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', f'-DCMAKE_INSTALL_PREFIX={work / "sdl-x11"}',
                    '-DCMAKE_INSTALL_LIBDIR=lib', '-DSDL_SHARED=ON', '-DSDL_STATIC=OFF', '-DSDL_X11=ON', '-DSDL_WAYLAND=OFF', '-DSDL_OPENGL=ON', '-DSDL_TESTS=OFF', '-DSDL_EXAMPLES=OFF',
                    '-DSDL_DISABLE_UNINSTALL=ON'], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(['cmake', '--build', str(work / 'sdl-build'), '--parallel'], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(['cmake', '--install', str(work / 'sdl-build')], check=True, stdout=subprocess.DEVNULL)
    so = work / 'm5_probe.so'
    m32.build_probe(argparse.Namespace(compile_commands=str(src_exe.parents[1] / 'compile_commands.json'), out=str(so)))
    return work / 'sdl-x11' / 'lib', so


def render_stage(k, exe, resources, sdl, probe, out, work, max_frames=None, size=WINDOW):
    sel = json.loads((OUT_DIR / 'selected.json').read_text())
    s = next(x for x in sel['stages'] if x['stage'] == k)
    tsr, total = pathlib.Path(f"{game_file('play', sel['first_seed'])}.tsr"), sum(x['frames'] for x in sel['stages'])
    if not sel['pass'] or fec.sha256(tsr) != sel['tsr_sha256']:
        sys.exit('VID-8: the game did not pass its checks; not rendering')
    rdir = work / f'render_s{k}'
    rdir.mkdir(parents=True)
    out.mkdir(parents=True, exist_ok=True)
    one = out / f'stage_{k}.tsr'
    one.write_bytes(split_tsr(tsr.read_bytes(), k))
    vr = g61.verify_tsr(exe, one, resources, rdir / '.verify')
    if not vr['pass'] or vr['stages_entered'] != [k]:
        sys.exit(f'VID-8: the one-stage file does not verify: {vr}')
    nm = subprocess.run(['nm', str(exe)], capture_output=True, text=True).stdout
    off = next(l.split()[0] for l in nm.splitlines() if l.split()[-1:] == ['global'] and l.split()[1] in 'BbDd')
    env = dict(os.environ, LD_LIBRARY_PATH=str(sdl), LD_PRELOAD=str(probe), SDL_VIDEODRIVER='x11', SDL_AUDIODRIVER='dummy', LIBGL_ALWAYS_SOFTWARE='1', GALLIUM_DRIVER='llvmpipe',
               TAISEI_RES_PATH=str(resources), TAISEI_STORAGE_PATH=str(rdir / '.storage'), TAISEI_SIM_SKIP_DIALOG_WAITS='1', M5_GLOBAL_OFF='0x' + off, M5_LOG=str(rdir / 'probe.jsonl'),
               M5_OUT_DIR=str(rdir), M5_CAPTURE_SWAPS='1', M5_SWAP_TAIL=str(SWAP_TAIL), M5_SWAP_MAX=str(SWAP_MAX))
    w, h = FULL_SIZE
    master = work / f'master_s{k}.mkv'                                        # small, 30 fps, visually lossless; the two-pass encode reads it; not committed
    enc = [(lambda i, f: i % 2 == 0, subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'image2pipe', '-framerate', str(FULL_FPS), '-c:v', 'ppm', '-i', '-', '-vf',
                                                       f'scale={w}:{h}:flags=lanczos', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '10', '-pix_fmt', 'yuv420p', str(master)],
                                                      stdin=subprocess.PIPE))]
    hl = out / 'highlight.mp4'
    if k == sel['stages'][-1]['stage']:
        a0, a1 = sel['highlight_window']
        enc.append((lambda i, f: a0 <= f <= a1, subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'image2pipe', '-framerate', '60', '-c:v', 'ppm', '-i', '-', '-vf',
                                                                 'scale=640:480:flags=lanczos', '-c:v', 'libx264', '-preset', 'medium', '-crf', '23', '-pix_fmt', 'yuv420p',
                                                                 '-movflags', '+faststart', str(hl)], stdin=subprocess.PIPE)))
    labels = labels_of(s, s['lives_lost_at'])
    (rdir / 'probe.jsonl').touch()
    sink = Sink(rdir, enc, set(labels))
    cmd = ['xvfb-run', '-a', '-s', '-screen 0 1280x960x24', str(exe), '--replay', str(one), '--width', str(size[0]), '--height', str(size[1])]
    t0 = time.time()
    with open(rdir / 'game.log', 'w') as lg:
        p = subprocess.Popen(cmd, env=env, stdout=lg, stderr=subprocess.STDOUT, start_new_session=True)
        while p.poll() is None and not sink.over and (max_frames is None or sink.fed < max_frames):
            if not sink.poll():
                time.sleep(0.05)
        ended = 'game exited' if p.poll() is not None else 'next stage began' if sink.over else 'test limit'
        if p.poll() is None:                                                  # the stage is over; the game would go on with the next one
            os.killpg(p.pid, 15)
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, 9)
        while ended == 'game exited' and sink.poll():
            pass
    rcs = []
    for _, ff in enc:
        ff.stdin.close()
        rcs.append(ff.wait())
    wall = round(time.time() - t0, 1)
    rate = bit_rate(total)
    part, base = out / f'part_s{k}.mp4', ['-c:v', 'libx264', '-preset', 'slower', '-profile:v', 'high', '-b:v', str(rate), '-g', '300', '-pix_fmt', 'yuv420p', '-video_track_timescale', '15360']
    for n, tail in ((1, ['-f', 'null', os.devnull]), (2, [str(part)])):
        rcs.append(subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', str(master), *base, '-pass', str(n), '-passlogfile', str(work / f'pass_s{k}'), *tail]).returncode)
    from PIL import Image
    stills = []
    for f, path in sorted(sink.kept.items()):
        iw, ih, img = m32.read_ppm(path)
        name = f'still_s{k}_f{f:06d}_{labels[f]}.png'
        Image.frombytes('RGB', (iw, ih), img).save(out / name)
        stills.append({'frame': f, 'label': labels[f], 'png': name, 'sha256': fec.sha256(out / name)})
    log = [json.loads(x) for x in (rdir / 'probe.jsonl').read_text().splitlines()[:-1]]
    m32.write_gz(str(out / f'probe_s{k}.jsonl.gz'), log)
    (out / f'game_s{k}.log').write_text((rdir / 'game.log').read_text()[-20000:])
    meta = {'stage': k, 'first_seed': sel['first_seed'], 'swaps_fed': sink.fed, 'swaps_of_other_screens': sink.skipped, 'last_frame': sink.last, 'ended': ended, 'ffmpeg_rcs': rcs, 'wall_s': wall,
            'bit_rate': rate, 'part': {'bytes': part.stat().st_size, 'sha256': fec.sha256(part)}, 'highlight': {'bytes': hl.stat().st_size, 'sha256': fec.sha256(hl)} if hl.exists() else None,
            'sha256_over_all_captured_frames': sink.sums.hexdigest(), 'stills': stills, 'tsr_sha256': sel['tsr_sha256'], 'stage_tsr_sha256': fec.sha256(one), 'verify_replay_of_the_stage': vr, 'taisei_exe_sha256': fec.sha256(exe), 'probe_so_sha256': fec.sha256(probe),
            'command': shlex.join(cmd), 'window': size, 'film': {'size': FULL_SIZE, 'fps': FULL_FPS}}
    (out / f'render_s{k}.json').write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    print(json.dumps({q: meta[q] for q in ('stage', 'swaps_fed', 'last_frame', 'ended', 'ffmpeg_rcs', 'wall_s', 'part', 'highlight')}))
    return 0 if not any(rcs) and ended != 'test limit' else 1


def cmd_render(a):
    """Runner entry: --shard k renders stage k + 1."""
    lib = pathlib.Path(a.library).resolve()
    src = next(p.parent for p in lib.parents if p.name == 'install')
    work = pathlib.Path(a.work_dir).resolve() / 'vid8'
    exe = src / 'build' / 'src' / 'taisei'
    sdl, probe = setup_renderer(work, exe)
    return render_stage(a.shard + 1, exe, a.resource_path, sdl, probe, pathlib.Path(a.out_dir) / 'render', work)


def cmd_render_local(a):
    return render_stage(a.stage, pathlib.Path(a.taisei_exe).resolve(), a.resource_path, a.sdl_x11_libdir, a.probe, pathlib.Path(a.out), pathlib.Path(a.work), a.max_frames)


# ------------------------------------------------------------------ checks of the film, join
def stage_log(log):
    """Pure (tested). The probe's per-swap rows of the filmed stage: from the first staged swap until the frame counter falls (the next stage)."""
    out, last = [], None
    for g in log:
        if 'frames' in g and 'swap' in g and 'capture' not in g and 'swap_capture' not in g:
            if last is not None and g['frames'] < last:
                break
            out.append(g)
            last = g['frames']
    return out


PLAYBACK_TAIL = 20


def check_stage(rows, log, fed):
    """Pure (tested). Frame-exact: M47's mapping rule (offset 0, equal player position, projectile and laser counts on every common frame), every simulated frame
    shown, every captured swap of the stage used once. Frames after the last observed one are the game's own score screen. A replay that ends with this stage (the game's
    last one: nothing follows in the file) fades out on a standing frame a little before the simulator's last frame, as in VID-3 .. VID-7; so up to PLAYBACK_TAIL frames may
    be missing, but only at the very end and after the last boss is down."""
    ev, seen = m46.events(rows), stage_log(log)
    mc = m47.mapping_check(rows, seen, ev)
    sim, shown = {r['logical_frame'] for r in rows}, [g['frames'] for g in seen]
    n = sum(1 for g in seen if g['frames'] > max(sim))
    missing = sorted(sim - set(shown))
    res = {'offset': mc.get('frame_offset_game_minus_sim'), 'frames_compared': mc.get('frames_compared'), 'position_mismatches': mc.get('position_mismatches'),
           'projectile_mismatches': mc.get('projectile_mismatches'), 'laser_count_mismatches': mc.get('laser_count_mismatches'), 'swaps_shown': len(seen),
           'sim_frames': len(sim), 'sim_frames_not_shown': len(missing), 'first_not_shown': missing[:3], 'swaps_after_the_last_observed_frame': n, 'swaps_fed': fed}
    tail = len(missing) <= PLAYBACK_TAIL and missing == list(range(max(sim) - len(missing) + 1, max(sim) + 1)) and (not missing or missing[0] > (ev['D'] or max(sim)))
    res['pass'] = bool(mc.get('pass_')) and (not missing or tail) and fed == len(seen)
    return res


def derive():
    sel, out = json.loads((OUT_DIR / 'selected.json').read_text()), {}
    for s in sel['stages']:
        k = s['stage']
        meta = json.loads((OUT_DIR / 'render' / f'render_s{k}.json').read_text())
        out[str(k)] = check_stage(stage_rows(OUT_DIR, sel['first_seed'], k), m32.read_jsonl(str(OUT_DIR / 'render' / f'probe_s{k}.jsonl.gz')), meta['swaps_fed'])
    return sel, out


def ffprobe(path):
    p = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-show_entries', 'format=duration,size:stream=width,height,nb_read_frames,codec_name,r_frame_rate', '-of', 'json',
                        str(path)], capture_output=True, text=True)
    return json.loads(p.stdout) if p.returncode == 0 else {'error': p.stderr[-500:]}


def cmd_join(a):
    sel = json.loads((OUT_DIR / 'selected.json').read_text())
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / 'render').mkdir(exist_ok=True)
    metas, parts, hl = {}, [], None
    for s in sel['stages']:
        k = s['stage']
        local = pathlib.Path(a.parts_dir or '.') / f'render_s{k}.json'                     # a stage rendered in the worker's session with the same function
        d = local.parent if a.parts_dir and local.exists() else take('render', f'render-s{k}') / 'render'
        for f in (f'render_s{k}.json', f'probe_s{k}.jsonl.gz'):
            (OUT_DIR / 'render' / f).write_bytes((d / f).read_bytes())
        metas[k] = json.loads((d / f'render_s{k}.json').read_text())
        parts.append(d / f'part_s{k}.mp4')
        for q in metas[k]['stills']:
            (VIDEO_DIR / q['png']).write_bytes((d / q['png']).read_bytes())
        hl = d / 'highlight.mp4' if metas[k]['highlight'] else hl
    lst = OUT_DIR / 'parts.txt'
    lst.write_text(''.join(f"file '{p.resolve()}'\n" for p in parts))
    film, high = VIDEO_DIR / f'{NAME}_full.mp4', VIDEO_DIR / f'{NAME}_last_boss_highlight.mp4'
    rc = subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(lst), '-c', 'copy', '-movflags', '+faststart', str(film)]).returncode
    lst.unlink()
    if hl.stat().st_size <= HIGHLIGHT_MAX_BYTES:
        high.write_bytes(hl.read_bytes())
    else:                                                                     # over the repository's file limit: the same frames, encoded smaller
        rc = rc or subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', str(hl), '-c:v', 'libx264', '-preset', 'slow', '-crf', '27', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                                   str(high)]).returncode
    _, checks = derive()
    pf, ph = ffprobe(film), ffprobe(high)
    w = sel['highlight_window']
    acc = {'identity': sel['identity']['pass'], 'replay': sel['replay']['pass'], 'verify_replay': sel['verify_replay_by_the_game']['pass'], 'genuine_one_credit_clear': sel['genuine_clear'],
           'frame_exact_every_stage': all(x['pass'] for x in checks.values()), 'renderers_rc0': rc == 0 and not any(x for m in metas.values() for x in m['ffmpeg_rcs']),
           'full_le_30000000_bytes': film.stat().st_size <= FULL_MAX_BYTES, 'film_frames': int(pf['streams'][0]['nb_read_frames']) == sum((m['swaps_fed'] + 1) // 2 for m in metas.values()),
           'highlight_60_90s_incl_defeat': 3600 <= int(ph['streams'][0]['nb_read_frames']) <= 5401 and w[0] < sel['stages'][-1]['events']['D'] <= w[1],
           'budget': sel['decisions'] <= LIMIT}
    t, times = 0, []
    for s in sel['stages']:
        n = metas[s['stage']]['swaps_fed']
        B, D = s['events'].get('B'), s['events'].get('D')
        times.append({'stage': s['stage'], 'starts_at_s': round(t / 60, 1), 'last_boss_from_s': round((t + B) / 60, 1) if B else None, 'last_boss_down_s': round((t + D) / 60, 1) if D else None})
        t += n
    res = {'task': TASK_ID, 'agent': {'lineage': LINEAGE, 'stack': STACK, 'model_sha256': m150.committed_model_sha(g61._c150(CAND))}, 'difficulty': 'Normal', 'first_seed': sel['first_seed'],
           'frame_checks': checks, 'acceptance': acc, 'pass': all(acc.values()), 'film_times': times, 'stages': sel['stages'],
           'files': {p.name: {'bytes': p.stat().st_size, 'sha256': fec.sha256(p), 'probe': q} for p, q in ((film, pf), (high, ph))}, 'renders': metas}
    (OUT_DIR / 'result.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('acceptance', 'pass', 'film_times', 'frame_checks')}, indent=1))
    return 0 if res['pass'] else 1


def cmd_recompute(a):
    res, (_, checks) = json.loads((OUT_DIR / 'result.json').read_text()), derive()
    same = checks == res['frame_checks'] and all(fec.sha256(VIDEO_DIR / n) == x['sha256'] for n, x in res['files'].items())
    print(json.dumps({'recompute_identical': same}))
    return 0 if same else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    m150.add_runner_args(sub.add_parser('vid8-render'))
    s = {n: sub.add_parser(n) for n in ('play', 'game', 'replay', 'select', 'render-local', 'join', 'recompute')}
    for n in ('play', 'game', 'replay'):
        s[n].add_argument('--library', required=True)
    for n in ('play', 'game', 'replay', 'select', 'render-local'):
        s[n].add_argument('--resource-path', required=True)
    for k in ('out-dir', 'cp'):
        s['game'].add_argument(f'--{k}', required=True)
    s['game'].add_argument('--lineage', type=int, choices=[LINEAGE], required=True)
    s['game'].add_argument('--diff', choices=[DIFF], required=True)
    s['game'].add_argument('--first', type=int, choices=[IDENT_FIRST, *DEV_FIRST], required=True)
    s['game'].set_defaults(check=False)
    for k in ('game', 'out-prefix'):
        s['replay'].add_argument(f'--{k}', required=True)
    for n in ('select', 'render-local'):
        s[n].add_argument('--taisei-exe', required=True)
    for k in ('sdl-x11-libdir', 'probe', 'out', 'work'):
        s['render-local'].add_argument(f'--{k}', required=True)
    s['render-local'].add_argument('--stage', type=int, required=True)
    s['render-local'].add_argument('--max-frames', type=int)
    s['join'].add_argument('--parts-dir')
    a = ap.parse_args(argv)
    return {'game': cmd_game, 'replay': g61.cmd_replay, 'select': cmd_select, 'play': cmd_play, 'vid8-render': cmd_render, 'render-local': cmd_render_local, 'join': cmd_join,
            'recompute': cmd_recompute}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
