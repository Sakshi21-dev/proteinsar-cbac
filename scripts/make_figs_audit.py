import os
import glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from scipy.stats import gaussian_kde
import sys
A = os.path.expanduser(sys.argv[1]) if len(sys.argv)>1 else "."
if not A.endswith(os.sep): A += os.sep
plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "path", "axes.linewidth": 0.8})
BL, OR, GR, VE, RE, GY, SK = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#8C8C8C", "#56B4E9"
OUT = "figs/"
def save(fig, name):
    fig.savefig(OUT + name + ".png", dpi=300, bbox_inches="tight"); fig.savefig(OUT + name + ".svg", bbox_inches="tight"); plt.close(fig)
def tag(ax, t, x=-0.02, y=1.04): ax.text(x, y, t, transform=ax.transAxes, fontweight="bold", fontsize=11, va="bottom", ha="left")

# ------------------------------------------------------------------ Fig 1  flow + concentration
def ribbon(ax, x0, x1, b0, t0, b1, t1, color, alpha=0.55, n=40):
    s = np.linspace(0, 1, n); e = s * s * (3 - 2 * s); x = x0 + (x1 - x0) * s
    ax.add_patch(Polygon(np.r_[np.c_[x, b0 + (b1 - b0) * e], np.c_[x[::-1], (t0 + (t1 - t0) * e)[::-1]]], closed=True, fc=color, ec="none", alpha=alpha))
U = pd.read_csv(A + "861b963e-P2_structures_per_uniprot.csv").sort_values("n_structures", ascending=False).reset_index(drop=True)
fig = plt.figure(figsize=(8.2, 3.9)); gs = fig.add_gridspec(1, 2, width_ratios=[1.9, 1], wspace=0.16)
ax = fig.add_subplot(gs[0]); ax.set_xlim(-0.4, 12.2); ax.set_ylim(-0.95, 1.2); ax.axis("off"); tag(ax, "A", 0, 0.99)
sc = 1.0 / 2414.0
stages = [("Retrieved", 2414), ("Cleaned", 2363), ("FPocket\nprocessed", 2358), ("≥ 2 tools", 2315), ("3 tools", 2229), ("Analysed\nentries", 2222)]
xs = np.linspace(0, 7.4, len(stages)); w = 0.18; col = "#9BC4E2"
for i, (lab, v) in enumerate(stages):
    h = v * sc; ax.add_patch(Rectangle((xs[i] - w / 2, 0.0), w, h, fc="#2F6B9A", ec="none")); ax.text(xs[i], h + 0.05, f"{v:,}", ha="center", fontsize=7.5, fontweight="bold"); ax.text(xs[i], -0.06, lab, ha="center", va="top", fontsize=6.8)
    if i: ribbon(ax, xs[i - 1] + w / 2, xs[i] - w / 2, 0, stages[i - 1][1] * sc, 0, h, col)
notes = [(0.5, "−81 duplicate IDs\n+30 recovered in conversion", "#555"), (1.5, "−5 incomplete\nbackbone", VE), (2.5, "−43 no\n2-tool pocket", VE), (3.5, "−86 no\n3-tool pocket", VE), (4.5, "−7 identifiers\ncorrupted", VE)]
for k, (pos, t, c) in enumerate(notes):
    xm = xs[0] + (xs[1] - xs[0]) * (pos); yy_ = -0.36 if k % 2 == 0 else -0.62; ax.plot([xm, xm], [0.0, -0.045], color=c, lw=1.2); ax.text(xm, yy_, t, fontsize=6.2, ha="center", va="top", color=c)
x7 = xs[-1]; xa, xb = 9.6, 11.4; h7 = 2222 * sc; hp, hc = 199 / 2222 * h7, 140 / 2222 * h7; c0 = h7 * 0.5
ribbon(ax, x7 + w / 2, xa - w / 2, 0, h7, c0 - hp / 2, c0 + hp / 2, "#8FD0B4", 0.75); ax.add_patch(Rectangle((xa - w / 2, c0 - hp / 2), w, hp, fc=GR, ec="none"))
ribbon(ax, xa + w / 2, xb - w / 2, c0 - hp / 2, c0 + hp / 2, c0 - hc / 2, c0 + hc / 2, "#F2C879", 0.8); ax.add_patch(Rectangle((xb - w / 2, c0 - hc / 2), w, hc, fc=OR, ec="none"))
ax.text(xa, c0 + hp / 2 + 0.06, "199", ha="center", fontsize=8, fontweight="bold"); ax.text(xa, -0.06, "UniProt\nproteins", ha="center", va="top", fontsize=6.8)
ax.text(xb, c0 + hc / 2 + 0.06, "140", ha="center", fontsize=8, fontweight="bold"); ax.text(xb, -0.06, "30%\nclusters", ha="center", va="top", fontsize=6.8)
ax.text(10.5, c0 + 0.38, "independent units", ha="center", fontsize=7, style="italic", color="#444")
bx = fig.add_subplot(gs[1]); n = U.n_structures.values; cum = np.r_[0, np.cumsum(n) / n.sum()]; px = np.linspace(0, 1, len(cum))
bx.fill_between(px, px, cum, color=SK, alpha=0.35); bx.plot(px, cum, color=BL, lw=1.6); bx.plot([0, 1], [0, 1], color="k", lw=0.7, ls="--")
gini = 2 * np.trapezoid(cum, px) - 1
for k, c, dy in [(10, VE, -0.1), (20, OR, -0.1)]:
    bx.scatter(k / len(n), cum[k], s=24, color=c, zorder=4, edgecolor="white", lw=0.6); bx.text(k / len(n) + 0.04, cum[k] + (0.0 if k == 20 else -0.08), f"top {k}: {cum[k]*100:.0f}%", fontsize=7, color=c, va="center")
top = U.head(5); lab = "\n".join(f"{r['name'].split('_')[0]}: {r.n_structures}" for _, r in top.iterrows())
bx.text(0.97, 0.05, "Most-represented\nproteins (entries)\n" + lab, ha="right", va="bottom", fontsize=6.3, color="#333", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
bx.set_xlabel("Cumulative share of proteins"); bx.set_ylabel("Cumulative share of entries"); bx.text(0.45, 0.55, f"Gini = {gini:.2f}", fontsize=8, fontweight="bold", rotation=0); tag(bx, "B", -0.14, 1.0)
bx.set_xlim(0, 1); bx.set_ylim(0, 1.02); save(fig, "fig1_flow_concentration")
print("gini", gini, "top10", cum[10], "top20", cum[20], len(n))

# ------------------------------------------------------------------ Fig 5  generalisation
pf = pd.read_csv(A + "42e97165-per_fold_auc_raw.csv"); pf = pf[pf.set.str.startswith("all")]
R = pd.read_csv(A + "7fee2df3-continuous_spearman_cluster_bootstrap.csv")
fig = plt.figure(figsize=(8.2, 4.4)); gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.2], wspace=0.62)
ax = fig.add_subplot(gs[0]); mods = [("M2_composition_length", "Composition\n+ length"), ("M3_length", "Length"), ("M4_ISM_original", "ISM"), ("M5_ISM_without_seq_length", "ISM\nno length")]
rng = np.random.default_rng(3); yy = np.linspace(0.05, 1, 200)
for i, (m, lab) in enumerate(mods):
    for side, des, c in [(-1, "random", GY), (1, "group30", BL)]:
        v = pf[(pf.design == des) & (pf.model == m)].AUC.values; kde = gaussian_kde(v, bw_method=0.35); d = kde(yy); d = d / d.max() * 0.38
        ax.fill_betweenx(yy, i, i + side * d, color=c, alpha=0.45, lw=0); ax.plot(i + side * d, yy, color=c, lw=0.7)
        ax.scatter(i + side * (0.05 + rng.random(len(v)) * 0.18), v, s=4, color=c, alpha=0.8, zorder=3); ax.plot([i, i + side * 0.3], [np.median(v)] * 2, color="k", lw=1.2)
ax.axhline(0.5, color="k", lw=0.8, ls="--"); ax.text(-0.48, 0.47, "chance", fontsize=6.5, ha="left", va="top")
ax.axhline(0.885, color=VE, lw=1, ls=":"); ax.text(3.58, 0.82, "cluster membership\nalone: AUC 0.885", fontsize=6.5, color=VE, ha="right", va="top")
ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in mods], fontsize=7); ax.set_ylim(0.05, 1.0); ax.set_xlim(-0.5, 3.6); ax.set_ylabel("Per-fold AUC (25 folds)")
ax.text(0.0, 0.1, "◀ random CV", color=GY, fontsize=6.8, fontweight="bold"); ax.text(1.6, 0.1, "30% grouped CV ▶", color=BL, fontsize=6.8, fontweight="bold"); tag(ax, "A", -0.12)
bx = fig.add_subplot(gs[1]); tg = [("hydrophobic_prop", "Hydrophobic fraction"), ("charged_prop", "Charged fraction"), ("delta", "Hydrophobic − charged"), ("pocket_size", "Pocket size"), ("druggability", "Druggability")]
ms = [("M2_composition_length|rf", "Composition+length (RF)", BL, "o"), ("M5_ISM_no_length|ridge", "ISM, no length (ridge)", OR, "s"), ("M5_ISM_no_length|rf", "ISM, no length (RF)", GR, "^")]
y = 0; yt, yl = [], []
for t, tl in tg:
    ys = []
    for j, (m, ml, c, mk) in enumerate(ms):
        g = R[(R.design == "group30") & (R.model == m) & (R.target == t)].iloc[0]; r_ = R[(R.design == "random") & (R.model == m) & (R.target == t)].iloc[0]
        bx.plot([g.ci_lo, g.ci_hi], [y, y], color=c, lw=1.6); bx.scatter(g.spearman_pooled_oof, y, color=c, marker=mk, s=26, zorder=3, label=ml if t == "hydrophobic_prop" else None)
        bx.scatter(r_.spearman_pooled_oof, y, facecolor="white", edgecolor=c, marker=mk, s=20, lw=0.9, zorder=2, label="random CV (hollow)" if (t == "hydrophobic_prop" and j == 0) else None)
        ys.append(y); y -= 1
    yt.append(np.mean(ys)); yl.append(tl); y -= 0.7
bx.axvline(0, color="k", lw=0.8); bx.set_yticks(yt); bx.set_yticklabels(yl, fontsize=7.5); bx.set_xlabel("Fold-centred Spearman ρ (95% cluster-bootstrap CI)")
bx.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=2); bx.set_xlim(-0.6, 0.85); tag(bx, "B", -0.5)
bx.annotate("only CI above 0", xy=(0.435, yt[4] + 1), xytext=(0.5, yt[4] + 2.7), fontsize=6.5, color=BL, arrowprops=dict(arrowstyle="->", color=BL, lw=0.7)); save(fig, "fig5_generalisation")

# ------------------------------------------------------------------ S: margin sensitivity (forest)
M = pd.read_csv(A + "022532a5-C_margin_sensitivity_grouped_cv.csv"); rules = list(dict.fromkeys(M.label_rule))
rl = {"original_strict_rule_all_rows": "Original rule (n = 2,222)", "exclude_exact_ties": "Exact ties excluded (1,888)", "abs_delta>=0.05": "|Δ| ≥ 0.05 (1,883)", "abs_delta>=0.10": "|Δ| ≥ 0.10 (1,821)", "abs_delta>=0.20": "|Δ| ≥ 0.20 (1,366)"}
mm = [("M2_composition_length", "Composition + length", BL, "o"), ("M4_ISM_original", "ISM", OR, "s"), ("M5_ISM_without_seq_length", "ISM, no length", GR, "^")]
fig, ax = plt.subplots(figsize=(6.4, 3.6)); y = 0; yt = []
for r_ in rules:
    ys = []
    for m, ml, c, mk in mm:
        q = M[(M.label_rule == r_) & (M.model == m)].iloc[0]; ax.plot([q.pooled_CI95_lo, q.pooled_CI95_hi], [y, y], color=c, lw=1.6); ax.scatter(q.pooled_AUC_repeat_avg, y, color=c, marker=mk, s=24, zorder=3, label=ml if r_ == rules[0] else None); ys.append(y); y -= 1
    yt.append(np.mean(ys)); y -= 0.6
ax.axvline(0.5, ls="--", color="k", lw=0.8); ax.set_yticks(yt); ax.set_yticklabels([rl[r_] for r_ in rules], fontsize=7.5); ax.set_xlabel("Pooled AUC under 30% grouped CV (95% cluster-bootstrap CI)"); ax.legend(frameon=False, fontsize=7, loc="lower right"); save(fig, "figS3_label_rule_sensitivity")

# ------------------------------------------------------------------ S: down-sampling
d = pd.read_csv(A + "7a0bc7a8-S4_downsampling_raw.csv"); fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1)); rng = np.random.default_rng(1)
for i, (col, yl, ref) in enumerate([("silhouette", "Silhouette (k = 10)", 0.292), ("ARI_vs_original_labels", "ARI vs original groups", None)]):
    dat = [d[d.max_entries_per_uniprot == m][col].values for m in (1, 3, 10)]; vp = ax[i].violinplot(dat, showextrema=False, widths=0.8)
    for b in vp["bodies"]: b.set_facecolor(SK); b.set_alpha(0.6)
    for j, v in enumerate(dat): ax[i].scatter(rng.normal(j + 1, 0.04, len(v)), v, s=5, color=BL, alpha=0.7); ax[i].plot([j + 0.75, j + 1.25], [np.median(v)] * 2, color="k", lw=1.2)
    if ref: ax[i].axhline(ref, ls=":", color=VE, lw=1); ax[i].text(3.45, ref + 0.004, "all entries 0.292", fontsize=6.5, color=VE, ha="right")
    ax[i].set_xticks([1, 2, 3]); ax[i].set_xticklabels(["1", "3", "10"]); ax[i].set_xlabel("Maximum entries per protein"); ax[i].set_ylabel(yl); tag(ax[i], "AB"[i], -0.14)
plt.tight_layout(); save(fig, "figS4_downsampling")

# ------------------------------------------------------------------ S: top-10 clusters bubble
T = pd.read_csv(A + "9267d5ff-top10_clusters_summary.csv"); fig, ax = plt.subplots(figsize=(6.2, 3.7))
for _, r in T.iterrows():
    ax.plot([r.len_min, r.len_max], [r.prevalence_hydrophobic] * 2, color=GY, lw=1, zorder=1)
ax.scatter(T.len_median, T.prevalence_hydrophobic, s=T.n * 1.6, c=T.ties / T.n, cmap="YlOrRd", edgecolor="k", lw=0.6, zorder=2, vmin=0, vmax=0.45)
for _, r in T.iterrows(): ax.text(r.len_median, r.prevalence_hydrophobic + 0.075, f"{r.cluster30.upper()} (n={r.n})", fontsize=6.3, ha="center")
ax.axhline(0.47, ls="--", color="k", lw=0.7); ax.text(402, 0.485, "overall 0.47", fontsize=6.5, ha="right"); ax.set_xlabel("Sequence length, median and range (residues)"); ax.set_ylabel("Share of entries labelled hydrophobic"); ax.set_ylim(-0.08, 1.18)
sm = plt.cm.ScalarMappable(cmap="YlOrRd", norm=plt.Normalize(0, 0.45)); fig.colorbar(sm, ax=ax, label="Share of exact ties", shrink=0.8); save(fig, "figS5_top_clusters")

# ------------------------------------------------------------------ S: continuous heatmaps with CI marks
from matplotlib.patches import Rectangle as Rc
tg2 = ["hydrophobic_prop", "charged_prop", "delta", "pocket_size", "druggability"]; mods = [m for m in R.model.unique() if m not in ("M0_train_mean", "F_cluster_lookup")]
lab = lambda m: m.replace("M1_composition", "Composition").replace("M2_composition_length", "Comp.+length").replace("M3_length", "Length").replace("M5_ISM_no_length", "ISM no length").replace("M4_ISM", "ISM").replace("|", " · ")
fig, ax = plt.subplots(1, 3, figsize=(8.2, 4.1), sharey=True)
for k, des in enumerate(["random", "group30", "group50"]):
    S = R[R.design == des]; P = S.pivot(index="model", columns="target", values="spearman_pooled_oof").loc[mods, tg2]; lo = S.pivot(index="model", columns="target", values="ci_lo").loc[mods, tg2]
    im = ax[k].imshow(P.values, cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
    for i in range(P.shape[0]):
        for j in range(5):
            ax[k].text(j, i, f"{P.values[i,j]:.2f}", ha="center", va="center", fontsize=5.8)
            if lo.values[i, j] > 0: ax[k].add_patch(Rc((j - 0.5, i - 0.5), 1, 1, fill=False, ec="k", lw=1.4))
    ax[k].set_xticks(range(5)); ax[k].set_xticklabels(["Hydr.", "Chrg.", "Δ", "Size", "Drug."], fontsize=7); ax[k].set_title(["Random CV", "30% grouped CV", "50% grouped CV"][k], fontsize=8.5); tag(ax[k], "ABC"[k], -0.02, 1.07)
ax[0].set_yticks(range(len(mods))); ax[0].set_yticklabels([lab(m) for m in mods], fontsize=6.5)
fig.colorbar(im, ax=ax, shrink=0.6, label="Fold-centred Spearman ρ"); fig.text(0.5, 0.01, "Black outline: 95% cluster-bootstrap interval excludes zero", ha="center", fontsize=7); save(fig, "figS6_continuous_heatmaps")
print("done")
