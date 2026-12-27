"""M167, report only: what AIM does on every stage, from the raw runner files (no project module imported). Usage, from the repository root: aim_by_stage.py h|l|pipe
Per stage: share of decisions on which AIM speaks and on which it changes the move; hits and lost lives while AIM speaks or <= 60 decisions after it last changed a move, against the
whole stage; where the lives gained come from (score thresholds, life fragments, life items). Lost lives = hits without a Bomb confirmed within 15 decisions, capped by the game's counter."""
import json,glob,sys,bisect
d=sys.argv[1]; R='research/rsi/evidence/m167_hard_one_credit_20261218/checks/pipeline/laser/' if d=='pipe' else 'research/rsi/fanout/results/m167-cp1-20261218/*/cp1/'
G=[json.load(open(f)) for f in glob.glob(R+'games/*.json')]; G=[g for g in G if d=='pipe' or g['diff']==d]; base=lambda g,s: glob.glob(f"{R}{s['row']}/*_of_{g['lineage']}/bomb/{s['seed']}.bomb.json")[0][:-10]
print('games',len(G))
for k in range(1,7):
    n=act=chg=near=h=hn=u=un=dl=sl=fr=it=big=0; x=0
    for g in G:
        for s in g['stages']:
            if s['stage']!=k: continue
            x+=1; p=base(g,s); a=json.load(open(p+'.aim.json')); b=json.load(open(p+'.bomb.json')); c=[q[0] for q in a['changed']]; n+=a['decisions']
            on=set(i for l,r in a['active'] for i in range(l,r+1)); act+=len(on); chg+=len(c); big+=len(a['enemies'])
            sv=[q['step'] for q in b['bombs'] if not q['alive'][0] and q['bombs_used_delta']>0 and q['alive'][1]]
            for i in (q['step'] for q in b['life_losses']):
                j=bisect.bisect_right(c,i); close=i in on or (j>0 and i-c[j-1]<=60); lost=not any(i<t<=i+15 for t in sv)
                h+=1; hn+=close; u+=lost; un+=lost and close
            q=s['account']; dl+=s['end']['deaths']-s['start']['deaths']; sl+=q['score_lives']; m=q['items_gone_at_a_gain']; fr+=m.get('life_fragment',0); it+=m.get('life',0)
    if x: print(f'stage {k}: entered {x}, big enemies {big}, AIM speaks on {100*act/n:.1f} % and changes {100*chg/n:.1f} % of decisions | hits {h}, {hn} near AIM | lives lost {dl} (unsaved hits {u}, {un} near AIM) | lives gained in the stage: {sl} by score, {fr} life fragments, {it} life items')
