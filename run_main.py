import numpy as np, pandas as pd, time, sys, zlib
import pqcsel as q
t0=time.time()
SEEDS30 = q.SEEDS + list(range(1000,1025))
N=6000
rows=[]
def run(model, policies, seeds, extended=False):
    for s in q.SLICES:
        cal=q.calibrate(s,model)
        for sd in seeds:
            rng=np.random.default_rng(sd*10+{"URLLC":1,"eMBB":2,"mMTC":3}[s])
            ctx=q.sample_contexts(s,N,rng)           # one trace per (seed,slice), reused by ALL policies
            L,E,Rw,el=q.costs(s,ctx,model)
            p=q.SLICES[s]
            orc=q.run_policy("Oracle",s,ctx,L,E,Rw,el,rng)
            r_or=Rw[np.arange(N),orc]
            for pol in policies+["Oracle"]:
                prng=np.random.default_rng(sd*100+zlib.crc32(pol.encode())%97)
                a=q.run_policy(pol,s,ctx,L,E,Rw,el,prng,extended,cal)
                i=np.arange(N)
                rows.append(dict(model=model,slice=s,seed=sd,policy=pol,reward=Rw[i,a].mean(),
                  lat=L[i,a].mean(),en=E[i,a].mean(),
                  lviol=100*(L[i,a]>p["Lb"]).mean(),eviol=100*(E[i,a]>p["Eb"]).mean(),
                  regret=(r_or-Rw[i,a]).mean(), match=100*(a==orc).mean(),
                  infeasible=100*(~((L<=p["Lb"])&(E<=p["Eb"])&el[None,:]).any(1)).mean() if pol=="Oracle" else np.nan,
                  below_min=100*(~el[a]).mean()))
        print(model,s,round(time.time()-t0),"s",flush=True)
which=sys.argv[1]
if which=="S1":
    pols=q.BASE_POLICIES+["Calibrated-Fixed","Budget-Enforcing","Epsilon-Greedy-P","LinUCB-P"]
    run("S1",pols,q.SEEDS)
    pd.DataFrame(rows).to_csv("results/S1_5seeds.csv",index=False)
elif which=="S1x":   # 30-seed paired replication for learners vs oracle
    run("S1",["Static","Heuristic","Smallest-Eligible","Epsilon-Greedy","LinUCB","Linear TS","Calibrated-Fixed"],SEEDS30)
    pd.DataFrame(rows).to_csv("results/S1_30seeds.csv",index=False)
elif which=="S2":
    pols=["Random","Calibrated-Fixed","Device-Rule","Budget-Enforcing","Epsilon-Greedy","LinUCB","Linear TS","Epsilon-Greedy-P","LinUCB-P"]
    run("S2",pols,SEEDS30,extended=True)
    pd.DataFrame(rows).to_csv("results/S2_30seeds.csv",index=False)
