import json,glob,collections,statistics as st
B='/home/claude/rsi_work/research/rsi/fanout/results/'; R=B+'m161-cp1-20261217/*/cp1/'
def real(pre):
    b=json.load(open(pre+'.bomb.json')); c=json.load(open(pre+'.contact.json')); k={a:n for a,n in c['killers']}
    # a hit is saved if a Bomb is confirmed while not alive right after it (death-bomb)
    sv=[x['step'] for x in b['bombs'] if not x['alive'][0] and x['bombs_used_delta']>0]
    out=[]
    for h in b['life_losses']:
        s=h['step']; out.append((s,k.get(s,'?'),h['stock_before'],any(s<t<=s+15 for t in sv)))
    return out
for row in ('s5e','s6e'):
    H=[];n=0
    for f in sorted(glob.glob(R+row+'/*/bomb/*.bomb.json')):
        H+=real(f[:-10]); n+=1
    rl=[h for h in H if not h[3]]
    print(row,'games',n,'hits',len(H),'saved',len(H)-len(rl),'real',len(rl),'killers',collections.Counter(h[1] for h in rl),'stock at real loss',sorted(collections.Counter(h[2] for h in rl).items()))
    print('  frame bins of 1000:',sorted(collections.Counter(h[0]//1000 for h in rl).items()))
# the same spread in single-stage games already played (no whole-game code)
for name,pat in (('M159 map S6E, 3 lives, 40k','m159*/*/*/s6e/*/bomb/*.m97obs.json'),('M159 map S6N','m159*/*/*/s6n/*/bomb/*.m97obs.json'),('M162 AIM S6E','m162*/*/*/s6e/*/bomb/*.m97obs.json'),('M155 body S5N CP2','m155-cp2*/*/cp2/s5n/m155_body*/bomb/*.m97obs.json')):
    F=glob.glob(B+pat); d=[json.load(open(f))['final'] for f in F]
    if d: x=[e['deaths'] for e in d]; print(name,len(x),'deaths hist',sorted(collections.Counter(x).items()),'clear',sum(e['stage_clear'] for e in d),'mean/var',round(st.mean(x),2),round(st.pvariance(x),2),'among clears',sorted(collections.Counter(e['deaths'] for e in d if e['stage_clear']).items()))
