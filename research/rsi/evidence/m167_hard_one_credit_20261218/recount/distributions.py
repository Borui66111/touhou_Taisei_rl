"""M167, report only (no project module imported). Usage, from the repository root: distributions.py h|l
Bomb stock at every lost life, hits that cost no life and where they fall (distance to the end of the stage), and whether any clear leans on them."""
import json,glob,collections,sys,statistics as st
d=sys.argv[1]; B='research/rsi/fanout/results/m167-cp1-20261218/*/cp1/'
G=[json.load(open(f)) for f in glob.glob(B+'games/*.json')]; G=[g for g in G if g['diff']==d]; assert len(G)==48,len(G)
print(d,'distinct final digests',len({g['stages'][-1]['end']['digest'] for g in G}),'| lives lost per game',sorted(collections.Counter(g['stages'][-1]['end']['deaths'] for g in G).items()),'mean',round(st.mean(g['stages'][-1]['end']['deaths'] for g in G),2))
print('lives in reserve at the end of the cleared games',sorted(collections.Counter(g['stages'][-1]['end']['lives'] for g in G if g['one_credit_clear']).items()))
ks=collections.Counter(); free=[]; lean=[]
for g in G:
    n=0
    for s in g['stages']:
        pre=glob.glob(f"{B}{s['row']}/*_of_{g['lineage']}/bomb/{s['seed']}.bomb.json")[0][:-10]; b=json.load(open(pre+'.bomb.json'))
        sv=[x['step'] for x in b['bombs'] if not x['alive'][0] and x['bombs_used_delta']>0 and x['alive'][1]]
        un=[h for h in b['life_losses'] if not any(h['step']<u<=h['step']+15 for u in sv)]; k=len(un)-(s['end']['deaths']-s['start']['deaths'])
        n+=k
        if k: free.append((g['lineage'],g['first_seed'],'stage',s['stage'],'hits without a life',k,'steps before the end',[b['steps']-h['step'] for h in un][-k:],'voltage at the end',s['end']['voltage']))
        for h in un: ks['empty stock' if h['stock_before']==0 else f"stock {h['stock_before']}"]+=1
    if n and g['one_credit_clear'] and g['stages'][-1]['end']['lives']<n: lean.append((g['lineage'],g['first_seed']))
print('unsaved hits by Bomb stock',dict(ks)); print('hits that cost no life:'); [print(' ',*x) for x in sorted(free)]
print('clears that would be lost if those hits had cost a life:',lean)
v3=sorted(g['stages'][2]['end']['voltage'] for g in G if len(g['stages'])>2); print('Stage 3 end voltage, highest',v3[-12:])
for g in G:
    if not g['one_credit_clear']: print('lost game',g['lineage'],g['first_seed'],[(s['stage'],s['start']['lives'],s['start']['bombs'],s['start']['stored_power'],s['end']['deaths']-s['start']['deaths'],s['end']['logical_frame']) for s in g['stages']])
