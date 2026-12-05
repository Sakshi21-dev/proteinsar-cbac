import sys; sys.path.insert(0,'/home/claude/figs')
import numpy as np, matplotlib.pyplot as plt, json
import style as S; S.setup()
R=json.load(open("/home/claude/rerun/pred_cis.json"))

fig=plt.figure(figsize=(7.1,2.55))
gs=fig.add_gridspec(1,2,width_ratios=[1.75,1],wspace=0.40)

# ---- A: AUC dot-whisker
ax=fig.add_subplot(gs[0]); S.panel(ax,"A",dx=-0.135,dy=1.08)
rows=[("Random cross-validation","random"),
      ("Cluster identity alone\n(no sequence features)","lookup"),
      ("30%-grouped cross-validation","grouped")]
ypos=np.arange(len(rows))[::-1].astype(float)
cfg=[("all",S.MUTE,+0.15,"All entries (n = 2,222)","o"),
     ("validated",S.BLUE,-0.15,"Ligand-validated (n = 1,194)","s")]
ax.axvspan(0.0,0.5,color="#f2f2f2",zorder=0)
ax.axvline(0.5,color=S.MUTE,lw=0.7,ls=(0,(2,2)),zorder=2)
for key,col,off,lab,mk in cfg:
    for yy,(_,k) in zip(ypos,rows):
        est,lo,hi=R[key][k]
        ax.plot([lo,hi],[yy+off]*2,color=col,lw=1.4,solid_capstyle="round",zorder=3)
        ax.plot(est,yy+off,mk,color=col,ms=5.5,mec="white",mew=0.8,zorder=4,
                label=lab if yy==ypos[0] else None)
        ax.text(hi+0.012,yy+off,f"{est:.3f}",va="center",fontsize=7.2,color=S.INK)
ax.set_yticks(ypos); ax.set_yticklabels([r[0] for r in rows],linespacing=1.3)
ax.set_xlim(0.25,1.045); ax.set_xticks([0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0])
ax.set_xlabel("AUC  (95% cluster-bootstrap interval)")
ax.set_ylim(-0.6,2.6)
ax.text(0.375,2.52,"worse than chance",fontsize=7,color=S.MUTE,ha="center",style="italic")
ax.legend(loc="lower left",bbox_to_anchor=(0.0,-0.40),ncol=2,handlelength=0.9,
          columnspacing=1.6,handletextpad=0.5)

# ---- B: effective sample size
ax=fig.add_subplot(gs[1]); S.panel(ax,"B",dx=-0.28,dy=1.08)
arms=[("BioLiP cohort",936.6,S.GREEN),("Retrieved set",12.1,S.MUTE),
      ("Ligand-validated",10.0,S.BLUE),("Curated core",2.2,S.VERM)]
y=np.arange(len(arms))[::-1]
ax.barh(y,[a[1] for a in arms],color=[a[2] for a in arms],height=0.55,zorder=3)
for yy,(nm,v,_) in zip(y,arms):
    ax.text(v*1.18,yy,f"{v:g}",va="center",fontsize=7.3,color=S.INK)
ax.set_xscale("log"); ax.set_xlim(1,3000)
ax.set_yticks(y); ax.set_yticklabels([a[0] for a in arms])
ax.set_xlabel("Kish effective sample size")

S.save(fig,"fig_prediction")
