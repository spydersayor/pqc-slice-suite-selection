import numpy as np, pandas as pd, pqcsel as q
# learning curves: mean regret in successive 1000-request blocks (10 seeds), S1 and S2, mMTC
rows=[]
for model,ext in [("S1",False),("S2",True)]:
  for s in ["mMTC","URLLC"]:
    cal=q.calibrate(s,model)
    for sd in range(2000,2010):
      rng=np.random.default_rng(sd); n=12000
      ctx=q.sample_contexts(s,n,rng); L,E,R,el=q.costs(s,ctx,model)
      orc=q.run_policy("Oracle",s,ctx,L,E,R,el,rng)
      for pol in ["Epsilon-Greedy","LinUCB","Linear TS","Calibrated-Fixed"]:
        a=q.run_policy(pol,s,ctx,L,E,R,el,np.random.default_rng(sd+5),ext,cal)
        reg=R[np.arange(n),orc]-R[np.arange(n),a]
        for blk in range(12): rows.append(dict(model=model,slice=s,seed=sd,policy=pol,block=blk+1,regret=reg[blk*1000:(blk+1)*1000].mean()))
pd.DataFrame(rows).to_csv("results/curves.csv",index=False)
