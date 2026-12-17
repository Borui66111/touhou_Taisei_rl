"""M168, POST HOC description of the finished gate fits (written after gate.json was read; no new fit, no rule, changes no verdict).
Usage: python3 posthoc.py <gate work dir> (repository root, pinned math env). Held-out phases 210..215 of OWN-48600."""
import json, pathlib, sys
sys.path[:0] = ['research/rsi', 'my_test']
import numpy as np, torch
import m168_safe_set as t
w = pathlib.Path(sys.argv[1])
d = t.gate_rows(w, t.HOLD)
S, c = t.safe_set(d['X'][:, t.TTI], d['M'], d['A'])
g = {'start': t.greedy(t.load_own(), d['X'], d['M'])}
for a in t.ARMS:
    m = t.skip_policy(t.load_own()) if a == 'safe_skip' else t.load_own()
    m.load_state_dict(torch.load(w / f'gate_{a}.pt', weights_only=False)['state'])
    g[a] = t.greedy(m, d['X'], d['M'])
# rows in the 30 decisions up to and including a hit (the sampled policy's own hits in the committed logs); an episode starts at k = 0
near, hits, off = np.zeros(len(S), bool), 0, 0
for i in t.HOLD:
    st = t.read_gz(t.CTRL_DIR[t.LINEAGE] / 'steps' / f'phase{i}.steps.jsonl.gz')
    for q, s in enumerate(st):
        if s['alive'] and not s['post_alive']:
            hits += 1
            near[off + max(q - 29, q - s['k']):off + q + 1] = True
    off += len(st)
in_s = lambda m: S[np.arange(len(S)), m]
k = c & in_s(g['start'])
r = {'post_hoc': True, 'hits_in_held_out_phases': hits, 'counting_rows_near_a_hit': int((c & near).sum()),
     'unsafe_share_near_a_hit': {a: t.share(m, S, c & near) for a, m in g.items()},
     'unsafe_share_elsewhere': {a: t.share(m, S, c & ~near) for a, m in g.items()},
     'of_the_starts_unsafe_moves_made_safe': {a: float(in_s(m)[c & ~in_s(g['start'])].mean()) for a, m in g.items()},
     'of_the_starts_safe_moves_made_unsafe': {a: float((~in_s(m))[k].mean()) for a, m in g.items()},
     'differs_from_ce_where_start_was_safe': {a: float((m != g['ce'])[k].mean()) for a, m in g.items()},
     'drift_from_start': {a: float((m != g['start'])[k].mean()) for a, m in g.items()}}
pathlib.Path(__file__).with_name('posthoc.json').write_text(json.dumps(r, indent=1, sort_keys=True) + '\n')
print(json.dumps(r, indent=1))
