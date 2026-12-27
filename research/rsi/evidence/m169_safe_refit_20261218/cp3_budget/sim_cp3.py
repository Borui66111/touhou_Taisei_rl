"""M169 CP3 budget check (report only, before any CP3 game): Monte Carlo of the runner's shard queue (fresh_eval_common.run_shard: every game reserves its worst case,
4 workers per runner) with per-game decisions drawn from the committed CP2 games of each row (OWN-215 = M165's CP2 games, SAFE-215 = M169's CP2 games).
Usage (repository root): python3 research/rsi/evidence/m169_safe_refit_20261218/cp3_budget/sim_cp3.py"""
import sys, json, glob, random, heapq, collections
sys.path[:0] = ['research/rsi', 'my_test']
import m169_safe_eval as m
emp = collections.defaultdict(list)
for f in glob.glob('research/rsi/evidence/m165_own_moves_20261217/cp2/*/m165_own215_of_*/learned/*.json'):
    if f.count('.') == 1: emp[('own215', f.split('/')[5])].append(json.load(open(f))['decisions'])
for f in glob.glob('research/rsi/evidence/m169_safe_refit_20261218/cp2/*/m169_safe215_of_*/learned/*.json'):
    if f.count('.') == 1: emp[('safe215', f.split('/')[5])].append(json.load(open(f))['decisions'])
print({k: len(v) for k, v in emp.items()})
specs = m.run_specs('cp3')
def who(c): return 'own215' if 'own215' in c else 'safe215'
def sim(stop, nproc, rng):
    cuts = 0; tot = 0
    for i in range(12):
        sh = m.fec.shard_of(specs, i, 12)
        charged = 0; running = []  # (end_time, key, worst, used)
        t = 0.0; q = list(sh)
        reserved = 0
        while q or running:
            while q and len(running) < nproc:
                g, c, st, d, x, dev, worst = q.pop(0)
                if charged + reserved + worst > stop:
                    cuts += 1; continue
                u = rng.choice(emp[(who(c), g)])
                reserved += worst
                heapq.heappush(running, (t + u, worst, u))
            if running:
                t, worst, u = heapq.heappop(running)
                reserved -= worst; charged += u
        tot += charged
    return cuts, tot
rng = random.Random(1)
for stop in (632297, 660000, 680000, 700000):
    for nproc in (4,):
        res = [sim(stop, nproc, rng) for _ in range(400)]
        print(stop, nproc, 'P(any cut)', sum(c > 0 for c, _ in res) / len(res), 'mean cuts', sum(c for c, _ in res) / len(res), 'mean total', sum(t for _, t in res) / len(res))
