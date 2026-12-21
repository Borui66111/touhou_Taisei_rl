#!/usr/bin/env python3
"""SEALED-5: separate raw recount from the per-episode files (no driver import). Written after the run and after its result was known."""
import gzip, json, pathlib
E = pathlib.Path(__file__).resolve().parent
A = E / 'agent' / 's5l' / 'sealed5_laser_short143_of_48600' / 'bomb'
out = {}
for who, pre in (('agent', lambda s: A / f'{s}'), ('teacher', lambda s: E / 'teacher' / f's5l_{s}')):
    rows = []
    for s in range(43064, 43080):
        r = json.load(open(f'{pre(s)}.json'))['report'] if who == 'agent' else json.loads(gzip.open(f'{pre(s)}.full.report.jsonl.gz', 'rt').readline())
        o = json.load(open(f'{pre(s)}.m97obs.json'))
        f = o.get('final', {})
        gen = bool(r['cleared'] and f.get('stage_clear') == 1 and f.get('game_over') == 0 and f.get('practice_mode') == 0 and f.get('continues_used') == 0
                   and f.get('logical_frame', 10**9) < 30_000 and f.get('stage_id') == 5 and f.get('difficulty') == 4 and o.get('invulnerable_unexplained_alive_frames') == 0)
        rows.append((s, bool(r['cleared']), gen, r['deaths'], r.get('bombs_used') or 0, r['alive_frames'], r['frames']))
    out[who] = {'clears': sum(x[1] for x in rows), 'genuine': sum(x[2] for x in rows), 'deaths': sum(x[3] for x in rows), 'bombs': sum(x[4] for x in rows),
                'mean_value30': sum(30_000 if x[1] else x[5] for x in rows) / 16, 'mean_alive': sum(x[5] for x in rows) / 16, 'decisions': sum(x[6] for x in rows), 'rows': rows}
print(json.dumps({k: {q: v for q, v in x.items() if q != 'rows'} for k, x in out.items()}, indent=1))
for x in out['agent']['rows']:
    print(*x)
