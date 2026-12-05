#!/usr/bin/env python3
"""Supplementary figures, one file per panel. Panel letters added by LaTeX."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
D = sys.argv[1] if len(sys.argv) > 1 else "data"
os.environ.setdefault("FIGOUT", sys.argv[2] if len(sys.argv) > 2 else "figures/SI")
import figstyle as S
S.setup()
P = lambda f: os.path.join(D, f)

cl   = pd.read_csv(P("clusters_30.csv"))
chem = pd.read_csv(P("pocket_chemistry.csv"))
d3   = pd.read_csv(P("enriched_pocket_descriptors_3tool.csv"))
mat  = pd.read_csv(P("protein_SAR_matrix.csv"))
spec = pd.read_csv(P("spectral_features.csv"))
m = d3.merge(chem, on=["protein","pocket_id"]).sort_values(
      ["druggability","volume","pocket_id"], ascending=[False,False,True])
b = m.groupby("protein", as_index=False).first()
b["y"] = ((b.hydrophobic - b.charged) > 0).astype(int)
lab = b.merge(cl, on="protein")

# ---- S1 PCA
X = mat.select_dtypes("number").fillna(0)
Z = StandardScaler().fit_transform(X); pca = PCA(2, random_state=0).fit(Z)
pcs = pca.transform(Z)
df = pd.DataFrame({"protein": mat.protein, "pc1": pcs[:,0], "pc2": pcs[:,1]}).merge(cl, on="protein")
top = cl.cluster.value_counts().head(6).index.tolist()
fig, ax = plt.subplots(figsize=(5.4, 3.9))
r_ = df[~df.cluster.isin(top)]
ax.scatter(r_.pc1, r_.pc2, s=5, c="#cfcfcf", lw=0, zorder=2, label="other clusters")
for c_, col in zip(top, S.ORDER):
    g = df[df.cluster == c_]
    ax.scatter(g.pc1, g.pc2, s=9, c=col, lw=0, zorder=3, label=f"{c_} ($n$={len(g)})")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% of variance)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
ax.legend(loc="upper left", bbox_to_anchor=(1.01,1.0), labelspacing=0.4,
          title="30% sequence cluster", title_fontsize=8)
S.save(fig, "figS1_pca_by_cluster")

# ---- S2 entropy vs length
rho,_ = spearmanr(spec.spectral_entropy, spec.seq_length)
fig, ax = plt.subplots(figsize=(4.8, 3.4))
ax.scatter(spec.seq_length, spec.spectral_entropy, s=5, c=S.BLUE, alpha=0.30, lw=0, zorder=3)
ax.set_xlabel("Sequence length (residues)"); ax.set_ylabel("Spectral entropy")
ax.text(0.97, 0.06, f"Spearman $\\rho$ = {rho:.3f}\n$n$ = {len(spec):,}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
ax.set_xlim(0, spec.seq_length.quantile(0.995)*1.05)
S.save(fig, "figS2_entropy_vs_length")

# ---- S3 label-rule sensitivity
mg = pd.read_csv(P("C_margin_sensitivity_grouped_cv.csv"))
rl = {"original_strict_rule_all_rows":"Original rule\n(all 2,222)",
      "exclude_exact_ties":"Exclude exact ties\n($n$=1,888)",
      "abs_delta>=0.05":"$|\\Delta| \\geq$ 0.05\n($n$=1,883)",
      "abs_delta>=0.10":"$|\\Delta| \\geq$ 0.10\n($n$=1,821)",
      "abs_delta>=0.20":"$|\\Delta| \\geq$ 0.20\n($n$=1,366)"}
ml = {"M2_composition_length":"Composition + length","M4_ISM_original":"ISM (17 features)",
      "M5_ISM_without_seq_length":"ISM without length"}
rules, models = list(rl), list(ml)
fig, ax = plt.subplots(figsize=(6.2, 3.3)); h = 0.24
for j, mo in enumerate(models):
    off = (j-1)*h
    v,lo,hi = [],[],[]
    for r2 in rules:
        q = mg[(mg.label_rule==r2)&(mg.model==mo)].iloc[0]
        v.append(q.pooled_AUC_repeat_avg); lo.append(q.pooled_CI95_lo); hi.append(q.pooled_CI95_hi)
    ys = np.arange(len(rules))[::-1] + off
    ax.barh(ys, v, height=h*0.88, color=S.ORDER[j], zorder=3, label=ml[mo])
    ax.hlines(ys, lo, hi, color=S.INK, lw=0.8, zorder=4)
ax.axvline(0.5, color=S.INK, lw=0.9, ls=(0,(4,2.5)), zorder=5)
ax.set_yticks(np.arange(len(rules))[::-1]); ax.set_yticklabels([rl[r2] for r2 in rules], fontsize=7.6)
ax.set_xlim(0,1.0); ax.set_xlabel("Pooled AUC under 30%-grouped CV (95% cluster-bootstrap)")
ax.text(0.5, len(rules)-0.35, " chance", fontsize=7.4, color=S.MUTE, ha="left")
ax.legend(loc="upper center", bbox_to_anchor=(0.5,-0.19), ncol=3, labelspacing=0.3,
          columnspacing=1.5, handlelength=1.3)
S.save(fig, "figS3_label_rule_sensitivity")

# ---- S4 per-fold spread
pf = pd.read_csv(P("per_fold_auc_raw.csv")); pf = pf[pf.set.str.startswith("all_2222")]
order = ["M0_prevalence","M3_length","M2_composition_length","M4_ISM_original",
         "M5_ISM_without_seq_length","F_cluster_lookup"]
nice = {"M0_prevalence":"Prevalence only","M3_length":"Length only",
        "M2_composition_length":"Composition + length","M4_ISM_original":"ISM (17)",
        "M5_ISM_without_seq_length":"ISM, no length","F_cluster_lookup":"Cluster identity"}
fig, ax = plt.subplots(figsize=(6.4, 3.4))
for j,des in enumerate(["random","group30"]):
    col = S.ORANGE if des=="random" else S.BLUE
    for i_,mo in enumerate(order):
        v = pf[(pf.design==des)&(pf.model==mo)].AUC.dropna().values
        if not len(v): continue
        x = i_ + (j-0.5)*0.34
        ax.scatter(np.full(len(v),x)+np.random.default_rng(i_*10+j).normal(0,0.035,len(v)),
                   v, s=7, color=col, alpha=0.55, lw=0, zorder=3)
        ax.plot([x-0.12,x+0.12],[v.mean()]*2, color=col, lw=1.8, zorder=4)
ax.axhline(0.5, color=S.INK, lw=0.8, ls=(0,(4,2.5)), zorder=2)
ax.set_xticks(range(len(order)))
ax.set_xticklabels([nice[m_] for m_ in order], fontsize=7.4, rotation=20, ha="right",
                   rotation_mode="anchor")
ax.set_ylabel("Per-fold AUC"); ax.set_ylim(0,1.05)
ax.legend(handles=[Line2D([0],[0],color=S.ORANGE,lw=2,label="Random split"),
                   Line2D([0],[0],color=S.BLUE,lw=2,label="30%-grouped split")],
          loc="lower left", ncol=2)
S.save(fig, "figS4_per_fold_spread")

# ---- S5a / S5b largest clusters
sz = lab.groupby("cluster").agg(n=("protein","size"), prev=("y","mean")).reset_index()
sz = sz.sort_values("n", ascending=False).head(10)
ys = np.arange(len(sz))[::-1]
fig, ax = plt.subplots(figsize=(3.45, 3.1))
ax.barh(ys, sz.n, height=0.6, color=S.BLUE, zorder=3)
for y_,v in zip(ys, sz.n): ax.text(v+8, y_, f"{v}", va="center", fontsize=7.4, color=S.INK)
ax.set_yticks(ys); ax.set_yticklabels(sz.cluster, fontsize=7.6)
ax.set_xlabel("Entries in cluster"); ax.set_xlim(0, sz.n.max()*1.18)
ax.set_ylabel("Cluster representative")
S.save(fig, "figS5a_cluster_sizes")

fig, ax = plt.subplots(figsize=(3.45, 3.1))
for y_,p_ in zip(ys, sz.prev):
    ax.barh(y_, p_, height=0.6, color=S.VERM if p_>0.5 else S.GREEN, zorder=3)
    ax.text(p_+0.02, y_, f"{p_:.2f}", va="center", fontsize=7.4, color=S.INK)
ax.axvline(0.5, color=S.INK, lw=0.8, ls=(0,(4,2.5)), zorder=4)
ax.set_yticks(ys); ax.set_yticklabels(sz.cluster, fontsize=7.6)
ax.set_xlim(0,1.18); ax.set_xlabel("Share labelled hydrophobic")
ax.set_ylabel("Cluster representative")
ax.legend(handles=[Line2D([0],[0],color=S.VERM,lw=5,label="mostly hydrophobic"),
                   Line2D([0],[0],color=S.GREEN,lw=5,label="mostly charged")],
          loc="upper center", bbox_to_anchor=(0.5,-0.17), ncol=1, fontsize=7.0,
          handlelength=1.2)
S.save(fig, "figS5b_label_prevalence")

# ---- S6a/b/c continuous targets, one design each, shared colour scale
cs = pd.read_csv(P("continuous_spearman.csv"))
tl = {"druggability":"Druggability","pocket_size":"Pocket size",
      "hydrophobic_prop":"Hydrophobic fraction","charged_prop":"Charged fraction",
      "delta":"$\\Delta$ (hydrophobic $-$ charged)"}
keep = ["M2_composition_length|rf","M3_length|rf","M4_ISM|rf","M5_ISM_no_length|rf","F_cluster_lookup"]
mlab = {"M2_composition_length|rf":"Composition + length","M3_length|rf":"Length only",
        "M4_ISM|rf":"ISM (17)","M5_ISM_no_length|rf":"ISM, no length",
        "F_cluster_lookup":"Cluster identity"}
targets = list(tl); VMAX = 0.8
for name, des, title in [("figS6a_random","random","Random split"),
                         ("figS6b_grouped30","group30","30% grouped split"),
                         ("figS6c_grouped50","group50","50% grouped split")]:
    fig, ax = plt.subplots(figsize=(2.75, 2.75))
    M = np.full((len(keep), len(targets)), np.nan); SIG = np.zeros_like(M, bool)
    for i_,mo in enumerate(keep):
        for j_,tg in enumerate(targets):
            q = cs[(cs.design==des)&(cs.model==mo)&(cs.target==tg)]
            if len(q):
                M[i_,j_] = q.spearman_pooled_oof.iloc[0]
                SIG[i_,j_] = not (q.ci_lo.iloc[0] <= 0 <= q.ci_hi.iloc[0])
    im = ax.imshow(M, cmap="RdBu_r", vmin=-VMAX, vmax=VMAX, aspect="auto")
    for i_ in range(M.shape[0]):
        for j_ in range(M.shape[1]):
            if np.isnan(M[i_,j_]):
                ax.add_patch(plt.Rectangle((j_-.5,i_-.5),1,1,fc="#ededed",ec="white",lw=1.1,zorder=2))
                ax.text(j_,i_,"n/a",ha="center",va="center",fontsize=7.4,color=S.MUTE,zorder=3)
                continue
            ax.text(j_, i_, f"{M[i_,j_]:.2f}", ha="center", va="center", fontsize=7.6,
                    color="white" if abs(M[i_,j_])>0.45 else S.INK,
                    fontweight="bold" if SIG[i_,j_] else "normal")
    ax.set_xticks(range(len(targets)))
    ax.set_xticklabels([tl[t_] for t_ in targets], rotation=40, ha="right", fontsize=7.8,
                       rotation_mode="anchor")
    ax.set_yticks(range(len(keep))); ax.set_yticklabels([mlab[m_] for m_ in keep], fontsize=8.0)
    ax.set_title(title, fontsize=9.6, pad=6)
    ax.set_xticks(np.arange(-.5,len(targets),1), minor=True)
    ax.set_yticks(np.arange(-.5,len(keep),1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.1); ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("Fold-centred Spearman $\\rho$", fontsize=7.8); cb.ax.tick_params(labelsize=7.2)
    S.save(fig, name)

# ---- S7 chemistry within clusters
top8 = lab.cluster.value_counts().head(8).index.tolist()
fig, ax = plt.subplots(figsize=(6.4, 3.3))
for i_,c_ in enumerate(top8):
    g = lab[lab.cluster==c_]
    for off,col,key in [(-0.18,S.BLUE,"hydrophobic"),(0.18,S.VERM,"charged")]:
        v = (g[key]/g.n_residues.replace(0,np.nan)).dropna().values
        ax.scatter(np.full(len(v), i_+off)+np.random.default_rng(i_).normal(0,0.045,len(v)),
                   v, s=5, color=col, alpha=0.35, lw=0, zorder=3)
        ax.plot([i_+off-0.13, i_+off+0.13],[np.median(v)]*2, color=col, lw=1.8, zorder=4)
ax.set_xticks(range(len(top8))); ax.set_xticklabels(top8, fontsize=7.4, rotation=20,
                                                    ha="right", rotation_mode="anchor")
ax.set_ylabel("Share of pocket residues"); ax.set_ylim(-0.03,1.03)
ax.set_xlabel("Cluster representative, eight largest clusters")
ax.legend(handles=[Line2D([0],[0],color=S.BLUE,lw=2,label="hydrophobic"),
                   Line2D([0],[0],color=S.VERM,lw=2,label="charged")],
          loc="upper right", ncol=2)
S.save(fig, "figS7_chemistry_within_clusters")
