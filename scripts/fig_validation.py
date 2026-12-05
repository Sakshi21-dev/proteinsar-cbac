#!/usr/bin/env python3
"""Usage: python3 fig_validation.py SRC OUT"""
import sys; sys.path.insert(0,'/home/claude/figs')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import style as S; S.setup()
import re
import sys, os, glob as _glob
SRC, OUT = os.path.expanduser(sys.argv[1]), os.path.expanduser(sys.argv[2])
def U_(name):
    """Resolve a data file by name, ignoring any upload-id prefix."""
    base = re.sub(r"^[0-9a-f]{6,10}-", "", os.path.basename(name))
    for c in (os.path.join(SRC, base), os.path.join(OUT, base),
              os.path.join(SRC, "t2dm_results", "audit_v1", base)):
        if os.path.exists(c): return c
    hits = _glob.glob(os.path.join(SRC, "**", base), recursive=True)
    if hits: return hits[0]
    sys.exit(f"not found anywhere under {SRC} or {OUT}: {base}")

ok=pd.read_csv(U_("4f363f3b-ligand_validation_per_entry.csv"))
ok=ok[ok.dca.notna()].copy()
for c in ("dca","dca_top3","dca_top5","dcc"): ok[c]=pd.to_numeric(ok[c],errors="coerce")
N=len(ok)

fig=plt.figure(figsize=(7.1,2.35))
gs=fig.add_gridspec(1,3,width_ratios=[1.45,1,1.05],wspace=0.46)

# A -- DCA distribution
ax=fig.add_subplot(gs[0]); S.panel(ax,"A",dx=-0.17,dy=1.10)
d=ok.dca.clip(upper=40)
ax.hist(d,bins=np.arange(0,41,1),color=S.BLUE,edgecolor="white",linewidth=0.25,zorder=3)
ax.axvline(4,color=S.VERM,lw=1.1,ls=(0,(3,2)),zorder=5)
top=ax.get_ylim()[1]
ax.text(5.0,top*0.97,"4 Å",color=S.VERM,fontsize=7.5,va="top",ha="left")
ax.annotate("62.0% here",xy=(2.2,top*0.50),xytext=(12,top*0.70),fontsize=7.5,
            color=S.INK,arrowprops=dict(arrowstyle="-",lw=0.55,color=S.MUTE,
            connectionstyle="arc3,rad=-0.25"))
ax.text(39.5,top*0.12,"≥40",fontsize=6.8,color=S.MUTE,ha="right")
ax.set_xlabel("DCA, pocket centre to nearest\nligand heavy atom (Å)",linespacing=1.35)
ax.set_ylabel("PDB entries")
ax.set_xlim(0,41); ax.xaxis.set_major_locator(MultipleLocator(10))

# B -- success by rank
ax=fig.add_subplot(gs[1]); S.panel(ax,"B",dx=-0.30,dy=1.10)
rows=[("Top 1","dca"),("Top 3","dca_top3"),("Top 5","dca_top5")]
y=np.arange(len(rows))[::-1]
for off,thr,col,lab in ((0.17,4,S.BLUE,"≤ 4 Å"),(-0.17,5,S.SKY,"≤ 5 Å")):
    v=[(ok[c]<=thr).sum()/N*100 for _,c in rows]
    ax.barh(y+off,v,height=0.32,color=col,label=lab,zorder=3)
    for yy,vv in zip(y+off,v):
        ax.text(vv+2,yy,f"{vv:.1f}",va="center",fontsize=7.2,color=S.INK)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
ax.set_xlim(0,112); ax.set_xticks([0,50,100])
ax.set_xlabel("Entries with a hit (%)")
ax.legend(loc="upper center",bbox_to_anchor=(0.5,1.20),ncol=2,
          handlelength=1.0,columnspacing=1.1,handletextpad=0.45)

# C -- rank of ligand-proximal pocket
ax=fig.add_subplot(gs[2]); S.panel(ax,"C",dx=-0.28,dy=1.10)
r=ok.rank_best_dca.astype(int).value_counts().sort_index()
r=pd.concat([r[r.index<=4],pd.Series({5:r[r.index>=5].sum()})])
pct=r.values/N*100
ax.bar(range(len(r)),pct,color=[S.GREEN]+[S.MUTE]*4,width=0.6,zorder=3)
for i,v in enumerate(pct): ax.text(i,v+1.8,f"{v:.0f}",ha="center",fontsize=7.2,color=S.INK)
ax.set_xticks(range(len(r))); ax.set_xticklabels(["1","2","3","4","≥5"])
ax.set_xlabel("Rank of the pocket\nnearest the ligand",linespacing=1.35)
ax.set_ylabel("Entries (%)"); ax.set_ylim(0,82)
S.save(fig,"fig_validation")
