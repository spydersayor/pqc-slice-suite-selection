import numpy as np, pandas as pd, pqcsel as q
# ---------- (A) endpoint calculation: K = L/Lb + E/Eb ; reward = 1/(1+K) ----------
# K(a)-K(b) = dW*(8e-3/(B*Lb) + R/Eb) + dC*S*(1/Lb + P/Eb),   RTT cancels, battery absent.
rows=[]
for s,p in q.SLICES.items():
    el=np.where(q.LAB>=p["minlab"])[0]
    C=q.C_KEM+q.C_SIG
    rng=np.random.default_rng(5); ctx=q.sample_contexts(s,300000,rng)
    L,E,R,_=q.costs(s,ctx); best=el[np.argmax(R[:,el].mean(0))]
    for a in el:
        if a==best: continue
        def dK(B):
            dW=q.W[a]-q.W[best]; dC=C[a]-C[best]
            return dW*(8e-3/(B*p["Lb"])+p["R"]/p["Eb"])+dC*p["S"]*(1/p["Lb"]+q.P_CPU/p["Eb"])
        lo,hi=dK(p["bw"][0]),dK(p["bw"][1])
        rows.append(dict(slice=s,best=int(best),rival=int(a),dK_Bmin=lo,dK_Bmax=hi,ranking_constant=bool(lo>0 and hi>0)))
pd.DataFrame(rows).to_csv("results/endpoints.csv",index=False); print(pd.DataFrame(rows).round(4))

# ---------- (B) sensitivity of the winning suite ----------
def study(slice_name, **kw):
    rng=np.random.default_rng(11); ctx=q.sample_contexts(slice_name,30000,rng)
    L,E,R,el=q.costs(slice_name,ctx,"S1",**kw); e=np.where(el)[0]
    best=e[np.argmax(R[:,e].mean(0))]; orc=e[np.argmax(R[:,e],1)]
    gap=(R[np.arange(len(R)),orc]-R[:,best]).mean()
    return int(best), 100*(orc!=best).mean(), gap
out=[]
grids=dict(falcon_mult=[1,2,4,8,16], proc_scale=[0.25,0.5,1,2,4], radio_scale=[0.25,0.5,1,2,4,8], bw_scale=[0.25,0.5,1,2,4,10])
for par,vals in grids.items():
    for v in vals:
        for s in q.SLICES:
            b,sw,g=study(s,**{par:v}); out.append(dict(param=par,value=v,slice=s,best_fixed=b,pct_requests_oracle_differs=sw,oracle_gain=g))
df=pd.DataFrame(out); df.to_csv("results/sensitivity.csv",index=False)
print(df[df.pct_requests_oracle_differs>0].round(4).to_string())
print(df.pivot_table(index=["param","value"],columns="slice",values="best_fixed").to_string())

# ---------- (C) eligibility ablation: reward-only choice without the security filter ----------
rows=[]
for s,p in q.SLICES.items():
    rng=np.random.default_rng(21); ctx=q.sample_contexts(s,300000,rng); L,E,R,el=q.costs(s,ctx)
    allb=int(np.argmax(R.mean(0))); eb=np.where(el)[0][np.argmax(R[:,el].mean(0))]
    rows.append(dict(slice=s,minlab=p["minlab"],best_unfiltered=allb,label_unfiltered=int(q.LAB[allb]),
        reward_unfiltered=R[:,allb].mean(),best_eligible=int(eb),reward_eligible=R[:,eb].mean(),
        reward_cost_of_filter=R[:,allb].mean()-R[:,eb].mean(),compliant=bool(el[allb])))
pd.DataFrame(rows).to_csv("results/eligibility_ablation.csv",index=False); print(pd.DataFrame(rows).round(4))
