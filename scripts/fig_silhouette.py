import sys; sys.path.insert(0,'/home/claude/figs')
import numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import style as S; S.setup()
SETS=[("All 33 features",S.MUTE),("Pocket geometry",S.GREEN),("Spectral + length",S.VERM)]
data={"Retrieved set\n2,222 entries · 196 proteins":[(0.292,0.150),(0.211,0.166),(0.460,0.131)],
      "Curated core\n320 entries · 14 proteins":   [(0.440,0.202),(0.274,0.398),(0.806,0.211)]}

def nudge(vals, minsep=0.030):
    """offset labels vertically so close values don't collide"""
    order=np.argsort(vals); out=list(vals)
    for i in range(1,len(order)):
        a,b=order[i-1],order[i]
        if out[b]-out[a]<minsep: out[b]=out[a]+minsep
    return out

fig,axes=plt.subplots(1,2,figsize=(7.1,3.05),sharey=True,gridspec_kw=dict(wspace=0.08))
for k,(ax,(title,rows)) in enumerate(zip(axes,data.items())):
    S.panel(ax,"AB"[k],dx=-0.11 if k==0 else -0.05,dy=1.15)
    ly=nudge([r[0] for r in rows]); ry=nudge([r[1] for r in rows])
    for (e,pr),(nm,col),lo,ro in zip(rows,SETS,ly,ry):
        ax.plot([0,1],[e,pr],color=col,lw=1.7,solid_capstyle="round",zorder=3)
        ax.plot([0,1],[e,pr],"o",color=col,ms=6,mec="white",mew=0.9,zorder=4)
        ax.text(-0.07,lo,f"{e:.3f}",ha="right",va="center",fontsize=7.2,color=col)
        ax.text( 1.07,ro,f"{pr:.3f}",ha="left", va="center",fontsize=7.2,color=col)
    ax.axhline(0.25,color=S.MUTE,lw=0.7,ls=(0,(2,2)),zorder=1)
    ax.set_xlim(-0.58,1.58); ax.set_ylim(0.04,0.90)
    ax.set_xticks([0,1]); ax.set_xticklabels(["per entry","per protein"])
    ax.set_title(title,fontsize=8.5,pad=10,linespacing=1.35)
    ax.spines["bottom"].set_visible(False); ax.tick_params(axis="x",length=0)
axes[0].set_ylabel("K-means silhouette ($k$ = 10)")
axes[0].text(1.56,0.258,"0.25",fontsize=6.9,color=S.MUTE,va="bottom",ha="right")
fig.legend(handles=[Line2D([0],[0],color=c,lw=1.7,marker="o",ms=5,mec="white",
           mew=0.8,label=n) for n,c in SETS],
           loc="lower center",bbox_to_anchor=(0.5,-0.055),ncol=3,
           handlelength=1.5,columnspacing=2.2,handletextpad=0.5)
S.save(fig,"fig_silhouette")
