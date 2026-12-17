import json,glob,gzip,collections
R='/home/claude/rsi_work/research/rsi/fanout/results/m161-cp1-20261217/*/cp1/'
rows=[]
for f in sorted(glob.glob(R+'s3e/*/bomb/*.bomb.json')):
    pre=f[:-10]; b=json.load(open(f)); o=json.load(open(pre+'.m97obs.json')); s=pre.split('/')[-1]; p=pre.split('_of_')[1][:5]
    c=dict(json.load(open(pre+'.contact.json'))['killers']); n=o['final']
    sv=[x['step'] for x in b['bombs'] if not x['alive'][0] and x['bombs_used_delta']>0]
    for h in b['life_losses']:
        t=h['step']
        if not any(t<u<=t+15 for u in sv): rows.append((p,s,t,b['steps'],b['steps']-t,h,c.get(t),n['logical_frame'],n['stage_clear'],n['deaths'],n['lives']))
for r in rows[:30]: print(r)
pre=glob.glob(R+f's3e/*_of_{rows[0][0]}/bomb/{rows[0][1]}.trace.jsonl.gz')[0]
L=[json.loads(x) for x in gzip.open(pre,'rt')]; print(len(L),str(L[0])[:400]); t=rows[0][2]
for x in L[max(0,t-2):t+6]: print(str(x)[:300])
