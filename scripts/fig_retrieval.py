import sys; sys.path.insert(0,'/home/claude/figs')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import style as S; S.setup()
t=pd.read_csv("/home/claude/rerun/curation_tiers.csv")
cl=pd.read_csv("/home/claude/rerun/clusters_30.csv")

fig=plt.figure(figsize=(7.1,2.6))
gs=fig.add_gridspec(1,2,width_ratios=[1.25,1],wspace=0.34)

# A -- curation census, stacked bar
ax=fig.add_subplot(gs[0]); S.panel(ax,"A",dx=-0.10,dy=1.10)
tiers=[("Excluded\nno defensible T2DM link",S.VERM),
       ("Sensitivity\nindirect link",S.ORANGE),
       ("Core\napproved drug or insulin pathway",S.GREEN)]
left=0
for nm,col in tiers:
    key=nm.split("\n")[0].lower()
    n=int(t[t.tier==key].entries.sum()); p=n/t.entries.sum()*100
    ax.barh(0,p,left=left,color=col,height=0.5,zorder=3,edgecolor="white",linewidth=1.2)
    ax.text(left+p/2,0,f"{p:.1f}%",ha="center",va="center",fontsize=8.5,
            color=S.INK if col==S.ORANGE else "white")
    ax.text(left+p/2,-0.40,nm.split("\n")[0],ha="center",va="top",fontsize=7.6,color=col)
    ax.text(left+p/2,-0.57,f"{n:,} entries",ha="center",va="top",fontsize=7,color=S.MUTE)
    left+=p
ax.set_xlim(0,100); ax.set_ylim(-1.75,0.55); ax.set_yticks([])
ax.set_xlabel("Share of the 2,222 retrieved entries (%)")
ax.spines["left"].set_visible(False)
ax.text(0,-1.12,"Among the excluded: $\\it{E.\\ coli}$ maltose-binding protein,\n"
        "thermolysin, SARS-CoV-2 replicase, cobra venom PLA$_2$,\n"
        "chicken calmodulin, DHFR, MDM2, CDK2, EGFR, BACE1",
        fontsize=7.1,color=S.MUTE,va="top",ha="left",linespacing=1.5)

# B -- Lorenz curve of entries per cluster
ax=fig.add_subplot(gs[1]); S.panel(ax,"B",dx=-0.22,dy=1.10)
sz=np.sort(cl.cluster.value_counts().values)[::-1]
cum=np.concatenate([[0],np.cumsum(sz)])/sz.sum()*100
x=np.arange(len(cum))/len(sz)*100
ax.plot([0,100],[0,100],color=S.MUTE,lw=0.8,ls=(0,(2,2)),zorder=2)
ax.plot(x,cum,color=S.BLUE,lw=1.8,zorder=3)
ax.fill_between(x,cum,x,color=S.BLUE,alpha=0.10,zorder=1)
i5=int(np.ceil(5/100*len(sz)))
ax.plot([x[i5],x[i5]],[x[i5],cum[i5]],color=S.VERM,lw=1.0,zorder=4)
ax.plot(x[i5],cum[i5],"o",color=S.VERM,ms=5,mec="white",mew=0.8,zorder=5)
ax.annotate(f"top 5% of clusters\nhold {cum[i5]:.0f}% of entries",
            xy=(x[i5],cum[i5]),xytext=(26,41),fontsize=7.3,color=S.INK,linespacing=1.35,
            arrowprops=dict(arrowstyle="-",lw=0.55,color=S.MUTE,connectionstyle="arc3,rad=0.2"))
ax.text(62,14,"Kish effective $n$ = 12.1\nof 140 clusters",fontsize=7.6,color=S.BLUE,
        linespacing=1.4,ha="left")
ax.set_xlim(0,100); ax.set_ylim(0,100)
ax.set_xlabel("Sequence clusters, largest first (%)")
ax.set_ylabel("Cumulative share of entries (%)")
S.save(fig,"fig_retrieval")
