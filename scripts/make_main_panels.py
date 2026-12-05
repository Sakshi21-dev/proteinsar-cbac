#!/usr/bin/env python3
"""Main-text figures, one file per panel. Panel letters are added by LaTeX."""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
D = sys.argv[1] if len(sys.argv) > 1 else "data"
os.environ.setdefault("FIGOUT", sys.argv[2] if len(sys.argv) > 2 else "figures/main")
import figstyle as S
S.setup()
P = lambda f: os.path.join(D, f)
HALF, THIRD = (3.42, 2.85), (2.32, 2.70)

# ---------------------------------------------------- 1a  curation census
t = pd.read_csv(P("curation_tiers.csv"))
fig, ax = plt.subplots(figsize=HALF)
tiers = [("Excluded", S.VERM, "excluded"), ("Sensitivity", S.ORANGE, "sensitivity"),
         ("Core", S.GREEN, "core")]
tot = t.entries.sum(); left = 0
for nm, col, key in tiers:
    n_ = int(t[t.tier == key].entries.sum()); pc = n_ / tot * 100
    ax.barh(0, pc, left=left, color=col, height=0.42, zorder=3,
            edgecolor="white", linewidth=1.2)
    ax.text(left + pc/2, 0, f"{pc:.1f}%", ha="center", va="center",
            fontsize=8.5, color=S.INK if col == S.ORANGE else "white")
    ax.text(left + pc/2, -0.33, nm, ha="center", va="top", fontsize=7.8, color=col)
    ax.text(left + pc/2, -0.50, f"{n_:,} entries", ha="center", va="top",
            fontsize=7, color=S.MUTE)
    ax.text(left + pc/2, -0.66, f"{int((t.tier==key).sum())} proteins",
            ha="center", va="top", fontsize=7, color=S.MUTE)
    left += pc
ax.set_xlim(0, 100); ax.set_ylim(-0.95, 0.40); ax.set_yticks([])
ax.set_xlabel("Share of the 2,222 retrieved entries (%)")
ax.spines["left"].set_visible(False)
S.save(fig, "fig1a_curation_census")

# ---------------------------------------------------- 1b  concentration
cl = pd.read_csv(P("clusters_30.csv"))
cnt = np.sort(cl.cluster.value_counts().values)[::-1]
cum = np.cumsum(cnt) / cnt.sum() * 100
x = np.arange(1, len(cnt)+1) / len(cnt) * 100
neff = cnt.sum()**2 / (cnt**2).sum()
fig, ax = plt.subplots(figsize=HALF)
ax.plot(x, cum, color=S.BLUE, lw=1.8, zorder=3)
ax.plot([0, 100], [0, 100], color=S.MUTE, lw=0.8, ls=(0,(3,2.5)), zorder=2)
k = max(1, int(round(0.05*len(cnt)))); share5 = cum[k-1]
ax.plot([5,5],[0,share5], color=S.VERM, lw=0.9, ls=(0,(2,2)), zorder=4)
ax.plot(5, share5, "o", color=S.VERM, ms=5, mec="white", mew=0.8, zorder=5)
ax.annotate(f"largest 5% of clusters\ncarry {share5:.0f}% of entries",
            xy=(6, share5-2), xytext=(20, 14), fontsize=7.2, color=S.VERM,
            ha="left", va="center",
            arrowprops=dict(arrowstyle="-", color=S.VERM, lw=0.7,
                            connectionstyle="arc3,rad=-0.15"))
ax.text(87, 80, "equal contribution", fontsize=6.9, color=S.MUTE,
        rotation=41, ha="center", va="center", rotation_mode="anchor")
ax.text(0.985, 0.025, f"$n_{{\\mathrm{{eff}}}}$ = {neff:.1f} of {len(cnt)} clusters",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.2, color=S.INK)
ax.set_xlim(0,100); ax.set_ylim(0,102)
ax.set_xlabel("30% sequence clusters, ranked by size (%)")
ax.set_ylabel("Cumulative share of entries (%)")
S.save(fig, "fig1b_entry_concentration")

# ---------------------------------------------------- 2a,2b,2c  validation
ok = pd.read_csv(P("ligand_validation_per_entry.csv"))
ok = ok[ok.dca.notna()].copy()
for c in ("dca","dca_top3","dca_top5","dcc","rank_best_dca"):
    ok[c] = pd.to_numeric(ok[c], errors="coerce")
N = len(ok)

fig, ax = plt.subplots(figsize=(3.62, 2.70))
ax.hist(ok.dca.clip(upper=40), bins=np.arange(0,41,1.0), color=S.BLUE, alpha=0.9,
        edgecolor="white", linewidth=0.25, zorder=3)
ax.axvline(4, color=S.VERM, lw=1.1, ls=(0,(4,2.5)), zorder=4)
ax.text(5.2, ax.get_ylim()[1]*0.96, "4 Å", fontsize=7.6, color=S.VERM, va="top")
ax.annotate(f"{int((ok.dca>40).sum())} entries $\\geq$ 40 Å", xy=(39.4, 60),
            xytext=(21, 330), fontsize=7.0, color=S.MUTE, ha="left", va="center",
            arrowprops=dict(arrowstyle="-", color=S.MUTE, lw=0.6))
ax.text(0.97, 0.995, f"median {ok.dca.median():.2f} Å\n$n$ = {N:,}",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.6)
ax.set_xlabel("DCA (Å)"); ax.set_ylabel("Entries"); ax.set_xlim(0,40)
S.save(fig, "fig2a_dca_distribution")

fig, ax = plt.subplots(figsize=THIRD)
groups = [("Top 1","dca"),("Top 3","dca_top3"),("Top 5","dca_top5")]
w = 0.36
for j,(thr,col) in enumerate([(4,S.BLUE),(5,S.SKY)]):
    vals = [100*(ok[c] <= thr).mean() for _,c in groups]
    xs = np.arange(len(groups)) + (j-0.5)*w
    ax.bar(xs, vals, width=w*0.92, color=col, zorder=3, edgecolor="white",
           linewidth=0.7, label=f"{thr} Å")
    for xx,vv in zip(xs, vals):
        ax.text(xx, vv+1.8, f"{vv:.1f}", ha="center", fontsize=6.4, color=S.INK)
ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in groups])
ax.set_ylim(0,100); ax.set_ylabel("Entries within threshold (%)")
ax.set_xlabel("Pockets considered")
ax.legend(loc="upper left", bbox_to_anchor=(-0.02,1.04), handlelength=1.1,
          labelspacing=0.25)
S.save(fig, "fig2b_success_rates")

fig, ax = plt.subplots(figsize=THIRD)
r = ok.rank_best_dca.dropna()
counts = [100*(r==k_).mean() for k_ in (1,2,3)] + [100*(r>=4).mean()]
ax.bar(range(4), counts, width=0.62,
       color=[S.GREEN,S.MUTE,S.MUTE,S.MUTE], zorder=3, edgecolor="white", linewidth=0.7)
for i_,v in enumerate(counts):
    ax.text(i_, v+1.8, f"{v:.0f}", ha="center", fontsize=7, color=S.INK)
ax.set_xticks(range(4)); ax.set_xticklabels(["1","2","3","$\\geq$4"])
ax.set_ylim(0,100); ax.set_xlabel("Rank of nearest pocket"); ax.set_ylabel("Entries (%)")
S.save(fig, "fig2c_pocket_rank")

# ---------------------------------------------------- 3a,3b  prediction
TAB = {"all":{"random":0.895,"lookup":0.875,"grouped":(0.603,0.37,0.72)},
       "validated":{"random":0.927,"lookup":0.896,"grouped":(0.453,0.29,0.61)}}
fig, ax = plt.subplots(figsize=(4.30, 2.85))
rows = [("Random cross-validation","random"),
        ("Cluster identity alone\n(no sequence features)","lookup"),
        ("30%-grouped cross-validation","grouped")]
ypos = np.arange(len(rows))[::-1].astype(float)
ax.axvspan(0,0.5, color=S.PALE, zorder=0)
ax.axvline(0.5, color=S.MUTE, lw=0.7, ls=(0,(2,2)), zorder=2)
for key,col,off,lab,mk in [("all",S.MUTE,+0.16,"All entries ($n$ = 2,222)","o"),
                           ("validated",S.BLUE,-0.16,"Ligand-validated ($n$ = 1,194)","s")]:
    for yy,(_,k_) in zip(ypos, rows):
        v = TAB[key][k_]
        if isinstance(v, tuple):
            est,lo,hi = v
            ax.plot([lo,hi],[yy+off]*2, color=col, lw=1.4, solid_capstyle="round", zorder=3)
            for b_ in (lo,hi): ax.plot([b_,b_],[yy+off-0.055,yy+off+0.055], color=col, lw=1.1, zorder=3)
            right = hi
        else: est, right = v, v
        ax.plot(est, yy+off, mk, color=col, ms=5.5, mec="white", mew=0.8, zorder=4,
                label=lab if yy==ypos[0] else None)
        ax.text(right+0.014, yy+off, f"{est:.3f}", va="center", fontsize=7.2, color=S.INK)
ax.set_yticks(ypos); ax.set_yticklabels([r_[0] for r_ in rows], fontsize=7.8)
ax.set_xlim(0,1.13); ax.set_ylim(-1.05, len(rows)-0.42)
ax.set_xticks([0,0.25,0.5,0.75,1.0]); ax.set_xlabel("AUC")
ax.text(0.25, len(rows)-0.52, "worse than chance", fontsize=7, color=S.MUTE,
        ha="center", va="top")
ax.legend(loc="lower left", bbox_to_anchor=(0,0), ncol=1, handletextpad=0.5,
          borderpad=0.1, labelspacing=0.3)
S.save(fig, "fig3a_auc_by_subset")

fig, ax = plt.subplots(figsize=(2.90, 2.85))
arms = [("Retrieved\n2,222 entries",12.1,S.BLUE),
        ("Core + sensitivity\n1,086 entries",7.7,S.ORANGE),
        ("Curated core\n320 entries",2.2,S.GREEN),
        ("BioLiP cohort",936.6,S.MUTE)]
ys = np.arange(len(arms))[::-1]
for y_,(lab,v,c) in zip(ys,arms):
    ax.barh(y_, v, height=0.56, color=c, zorder=3)
    ax.text(v*1.22, y_, f"{v:.1f}", va="center", fontsize=7.4, color=S.INK)
ax.set_xscale("log"); ax.set_xlim(1,4200)
ax.set_yticks(ys); ax.set_yticklabels([a[0] for a in arms], fontsize=7.0)
ax.set_xlabel("Kish effective sample size")
S.save(fig, "fig3b_effective_sample_size")

# ---------------------------------------------------- 4  external (single panel)
EXT, EXT_LO, EXT_HI = 0.586, 0.561, 0.610
rows5 = [("Random CV, spectral",0.927,0.774,0.980,S.ORANGE,True),
         ("Random CV, ESM-2",0.935,None,None,S.ORANGE,True),
         ("Cluster identity, no features",0.896,0.665,0.970,S.MUTE,False),
         ("Grouped CV, spectral",0.453,0.294,0.610,S.BLUE,True),
         ("Grouped CV, ESM-2",0.623,0.338,0.810,S.BLUE,True),
         ("External, matched labelling",EXT,EXT_LO,EXT_HI,S.VERM,True),
         ("External, sequence length only",0.508,0.482,0.534,S.MUTE,False)][::-1]
fig, ax = plt.subplots(figsize=(6.9, 3.6))
ax.axvspan(EXT_LO, EXT_HI, color=S.VERM, alpha=0.10, zorder=0)
ax.axvline(EXT, color=S.VERM, lw=1.0, ls=(0,(4,2.5)), zorder=1)
for i_,(lab_,v,lo,hi,c,is_model) in enumerate(rows5):
    covers = (lo is not None) and (lo <= EXT <= hi) and ("External" not in lab_)
    ax.plot([0.26,v],[i_,i_], color=c, lw=0.9, alpha=0.30, zorder=2)
    if lo is not None:
        ax.plot([lo,hi],[i_,i_], color=c, lw=2.6 if covers else 1.5,
                solid_capstyle="round", zorder=3)
        for b_ in (lo,hi): ax.plot([b_,b_],[i_-.13,i_+.13], color=c, lw=1.2, zorder=3)
    ax.plot(v, i_, "o" if is_model else "D", color=c if is_model else "white",
            mec=c, mew=1.6, ms=7.5 if is_model else 6.0, zorder=5)
    ax.text(max(v, hi or 0)+0.016, i_, f"{v:.3f}", va="center", ha="left",
            fontsize=7.8, color=S.INK)
    if covers:
        ax.text(0.272, i_+0.27, "covers the external value", fontsize=6.5,
                color=S.BLUE, va="bottom", ha="left", style="italic")
ax.text(EXT, len(rows5)-0.30, "external 0.586", fontsize=7.6, color=S.VERM,
        va="bottom", ha="center")
ax.set_yticks(range(len(rows5))); ax.set_yticklabels([r_[0] for r_ in rows5])
ax.set_xlim(0.26,1.04); ax.set_ylim(-1.55, len(rows5)-0.10)
ax.set_xlabel("AUC"); ax.set_xticks([0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0])
ax.legend(handles=[Line2D([0],[0],color=S.ORANGE,marker="o",ls="",ms=7),
                   Line2D([0],[0],color=S.BLUE,marker="o",ls="",ms=7),
                   Line2D([0],[0],color=S.VERM,marker="o",ls="",ms=7),
                   Line2D([0],[0],color="white",marker="D",ls="",ms=6,mec=S.MUTE,mew=1.6)],
          labels=["Random split","30% grouped split","External proteome",
                  "No model (open marker)"],
          loc="lower left", bbox_to_anchor=(-0.01,-0.02), ncol=2,
          handletextpad=0.5, columnspacing=1.4, labelspacing=0.35)
S.save(fig, "fig4_estimator_comparison")

# ---------------------------------------------------- 5a,5b  silhouette
SETS = [("All 33 features",S.MUTE),("Pocket geometry",S.GREEN),("Spectral + length",S.VERM)]
data = {"fig5a_retrieved_arm": ("Retrieved set\n2,222 entries · 196 proteins",
          [(0.292,0.150),(0.211,0.166),(0.460,0.131)], True),
        "fig5b_curated_core":  ("Curated core\n320 entries · 14 proteins",
          [(0.440,0.202),(0.274,0.398),(0.806,0.211)], False)}
def nudge(vals, minsep=0.034):
    order=np.argsort(vals); out=list(vals)
    for i in range(1,len(order)):
        a,b=order[i-1],order[i]
        if out[b]-out[a]<minsep: out[b]=out[a]+minsep
    return out
for name,(title,rows_,show_y) in data.items():
    fig, ax = plt.subplots(figsize=HALF)
    ly, ry = nudge([r_[0] for r_ in rows_]), nudge([r_[1] for r_ in rows_])
    for (e,pr),(nm,col),lo_,ro in zip(rows_, SETS, ly, ry):
        ax.plot([0,1],[e,pr], color=col, lw=1.7, solid_capstyle="round", zorder=3)
        ax.plot([0,1],[e,pr], "o", color=col, ms=6, mec="white", mew=0.9, zorder=4)
        ax.text(-0.06, lo_, f"{e:.3f}", ha="right", va="center", fontsize=7.2, color=col)
        ax.text(1.06, ro, f"{pr:.3f}", ha="left", va="center", fontsize=7.2, color=col)
    ax.axhline(0.25, color=S.MUTE, lw=0.8, ls=(0,(4,2.5)), zorder=1)
    ax.text(-0.40, 0.258, "0.25", fontsize=6.8, color=S.MUTE, va="bottom")
    ax.set_title(title, fontsize=8.2, pad=8)
    ax.set_xlim(-0.44,1.44); ax.set_ylim(-0.02,0.88)
    ax.set_xticks([0,1]); ax.set_xticklabels(["Entry\nlevel","Protein\nlevel"], fontsize=8)
    ax.spines["bottom"].set_visible(False); ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Clustering silhouette ($k$ = 10)")
    if not show_y:
        ax.legend(handles=[Line2D([0],[0],color=c,lw=1.7,marker="o",ms=5,
                                  mec="white",label=n) for n,c in SETS],
                  loc="upper right", bbox_to_anchor=(1.04,1.03), labelspacing=0.3,
                  fontsize=7.2)
    S.save(fig, name)
