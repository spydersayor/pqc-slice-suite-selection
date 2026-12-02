import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
import pqcsel as q
plt.rcParams.update({"font.size":7,"font.family":"serif","axes.linewidth":.6,"figure.dpi":300})
d=pd.read_csv("results/S1_5seeds.csv")
pols=q.BASE_POLICIES; sl=["URLLC","eMBB","mMTC"]
cols=["#7f7f7f","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2"]
def tci(x): x=np.asarray(x); return stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
# Fig 1
fig,ax=plt.subplots(figsize=(4.8,2.3)); w=0.11
for i,p in enumerate(pols):
    m=[d[(d.slice==s)&(d.policy==p)].reward.mean() for s in sl]; e=[tci(d[(d.slice==s)&(d.policy==p)].reward) for s in sl]
    ax.bar(np.arange(3)+(i-3)*w,m,w,yerr=e,color=cols[i],label=p,capsize=1,error_kw=dict(lw=.5))
for j,s in enumerate(sl):
    o=d[(d.slice==s)&(d.policy=="Oracle")].reward.mean(); ax.hlines(o,j-.42,j+.42,colors="k",linestyles="--",lw=.7,label="Oracle (= best fixed)" if j==0 else None)
ax.set_xticks(range(3)); ax.set_xticklabels(sl); ax.set_ylim(.3,.98); ax.set_ylabel("Mean reward"); ax.legend(ncol=4,fontsize=5.5,loc="upper right",frameon=False)
plt.tight_layout(); plt.savefig("figs/fig1_reward.png",dpi=300); plt.close()
# Fig 2
fig,axs=plt.subplots(1,2,figsize=(4.8,2.0))
for k,(c,t) in enumerate([("lviol","Latency-budget violations (%)"),("eviol","Energy-budget violations (%)")]):
    for i,p in enumerate(pols):
        axs[k].bar(np.arange(3)+(i-3)*w,[d[(d.slice==s)&(d.policy==p)][c].mean() for s in sl],w,color=cols[i],label=p if k==0 else None)
    axs[k].set_xticks(range(3)); axs[k].set_xticklabels(sl); axs[k].set_title(t,fontsize=7)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,fontsize=5.5,frameon=False,ncol=7,loc="lower center",handlelength=1.2,columnspacing=0.8)
plt.tight_layout(rect=(0,0.08,1,1)); plt.savefig("figs/fig2_violations.png",dpi=300); plt.close()
# Fig 3 sensitivity
fig,axs=plt.subplots(1,2,figsize=(4.8,2.1))
phis=np.geomspace(1,16,40); rng=np.random.default_rng(3); ctx=q.sample_contexts("mMTC",20000,rng)
res={a:[] for a in [0,1,2]}
for f in phis:
    L,E,R,el=q.costs("mMTC",ctx,"S1",falcon_mult=f)
    for a in res: res[a].append(R[:,a].mean())
lab={0:"ML-KEM-512+Falcon-512",1:"ML-KEM-512+ML-DSA-44",2:"ML-KEM-768+Falcon-512"}
for a in res: axs[0].plot(phis,res[a],label=lab[a],lw=1)
cross=phis[np.argmax(np.array(res[1])>np.array(res[0]))]
axs[0].axvline(cross,color="gray",ls=":",lw=.6); axs[0].set_xscale("log"); axs[0].set_xlabel("Falcon signing-time multiplier"); axs[0].set_ylabel("Mean reward (mMTC)"); axs[0].legend(fontsize=5,frameon=False)
bws=np.geomspace(.1,10,15)
for s,c in [("URLLC","C0"),("eMBB","C1")]:
    pc=[]
    for b in bws:
        r=np.random.default_rng(4); cx=q.sample_contexts(s,20000,r); L,E,R,el=q.costs(s,cx,"S1",bw_scale=b); e=np.where(el)[0]
        best=e[np.argmax(R[:,e].mean(0))]; pc.append(100*(e[np.argmax(R[:,e],1)]!=best).mean())
    axs[1].plot(bws,pc,label=s,color=c,marker="o",ms=2,lw=1)
axs[1].set_xscale("log"); axs[1].set_xlabel("Bandwidth scale factor"); axs[1].set_ylabel("Oracle \u2260 best fixed (% requests)"); axs[1].legend(fontsize=5.5,frameon=False)
plt.tight_layout(); plt.savefig("figs/fig3_sensitivity.png",dpi=300); plt.close()
print("Falcon crossover (mMTC) approx", cross)
# Fig 4 learning curves
c=pd.read_csv("results/curves.csv"); fig,axs=plt.subplots(1,2,figsize=(4.8,2.0),sharey=True)
for k,(m,t) in enumerate([("S1","S1 (baseline model)"),("S2","S2 (device-dependent costs)")]):
    for p,col in [("Epsilon-Greedy","C4"),("LinUCB","C5"),("Linear TS","C6")]:
        g=c[(c.model==m)&(c.slice=="mMTC")&(c.policy==p)].groupby("block").regret.mean(); axs[k].plot(g.index,g.values,label=p,color=col,lw=1,marker="o",ms=2)
    g=c[(c.model==m)&(c.slice=="mMTC")&(c.policy=="Calibrated-Fixed")].groupby("block").regret.mean(); axs[k].plot(g.index,g.values,"k--",lw=1,label="Calibrated-Fixed")
    axs[k].set_title(t+", mMTC",fontsize=7); axs[k].set_xlabel("Block of 1,000 requests")
axs[0].set_ylabel("Mean regret vs. oracle"); axs[1].legend(fontsize=5.5,frameon=False)
plt.tight_layout(); plt.savefig("figs/fig4_learning.png",dpi=300); plt.close()
# unfiltered-oracle share
for s in ["URLLC","eMBB"]:
    r=np.random.default_rng(9); cx=q.sample_contexts(s,100000,r); L,E,R,el=q.costs(s,cx,"S1")
    print(s,"share of contexts where unfiltered argmax is below min label:",100*(~el[np.argmax(R,1)]).mean())
