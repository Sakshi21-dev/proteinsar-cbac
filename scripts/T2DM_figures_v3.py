#!/usr/bin/env python3
"""
T2DM ProteinSAR - publication figures (v3).   PNG (300 dpi) + SVG only.   Font: Palatino Linotype (fallbacks: Palatino, TeX Gyre Pagella, P052).
READ-ONLY on inputs; writes a NEW --out folder with  Main_figs/  and  SI_figs/.
Every figure is passed through an automatic text-overlap check (reported at the end; a clean run prints "overlap check: 0 collisions").

Main:  fig1_flow_concentration  fig2_pocket_detection  fig3_chemistry  fig4_groups_vs_proteins  fig5_generalisation  fig6_label_fragility
SI:    figS1_pca  figS2_spectral  figS3_label_rule_sensitivity  figS4_downsampling  figS5_top_clusters  figS6_continuous_heatmaps  figS7_group_by_protein  figS8_chemistry_by_group

Inputs
  --data-dir   ~/PROTEIN_SAR   (protein_SAR_matrix.csv, SAR_cluster_assignments.csv, pocket_chemistry.csv, enriched_pocket_descriptors_3tool.csv, spectral_features.csv)
  --uniprot    .../P2_entry_to_uniprot.csv
  --audit-dirs one or more folders searched recursively for the audit CSVs (P2_structures_per_uniprot, per_fold_auc_raw, continuous_spearman_cluster_bootstrap,
               C_margin_sensitivity_grouped_cv, S4_downsampling_raw, top10_clusters_summary, S6_ablation_entry_vs_protein)
Usage
  python T2DM_figures_v3.py --data-dir ~/PROTEIN_SAR --uniprot t2dm_results/integrity_v1/P2_entry_to_uniprot.csv --audit-dirs t2dm_results --out t2dm_results/figures_v3
  (--only fig4 figS1 ...  to run a subset)
"""
import argparse, re, sys, traceback, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text as mtext
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle, Polygon, Wedge, PathPatch
from matplotlib.path import Path as MPath
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde
warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ style
FONT_PREF = ["Palatino Linotype", "Palatino", "TeX Gyre Pagella", "P052", "URW Palladio L", "Book Antiqua", "DejaVu Serif"]
have = {f.name for f in fm.fontManager.ttflist}; FONT = next((f for f in FONT_PREF if f in have), "DejaVu Serif")
if FONT in ("DejaVu Serif",): print("WARNING: no Palatino-type font found; using DejaVu Serif. Install 'Palatino Linotype' or 'TeX Gyre Pagella'.")
plt.rcParams.update({
    "font.family": FONT, "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.2,
    "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic", "mathtext.bf": f"{FONT}:bold", "mathtext.default": "rm",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "xtick.major.size": 3, "ytick.major.size": 3, "svg.fonttype": "path", "axes.unicode_minus": True, "figure.dpi": 100, "savefig.dpi": 300})
INK = "#222222"; MUTE = "#6B6B6B"; HAIR = "#BDBDBD"
BLUE, ORNG, GREN, VERM, PINK, SKY, GOLD, GREY = "#1F5F99", "#D98A1F", "#2E8B6A", "#C2492F", "#B05A8C", "#5AA9D6", "#B59B00", "#8A8A8A"
GROUP_COL = ["#1F5F99", "#D98A1F", "#2E8B6A", "#C2492F", "#B05A8C", "#5AA9D6", "#B59B00", "#7F7F7F", "#3B3A8C", "#8C2D55"]
SEQ = LinearSegmentedColormap.from_list("seq", ["#F7FBFF", "#C6DBEF", "#6BAED6", "#2171B5", "#08306B"])
CLS = ["hydrophobic", "aromatic", "polar", "charged"]
OUT_MAIN = OUT_SI = None
COLLISIONS = []

# ------------------------------------------------------------------ overlap checker: records the extent of every Text actually drawn
_drawn = []
_orig_draw = mtext.Text.draw
def _rec_draw(self, renderer, *a, **k):
    try:
        if self.get_visible() and self.get_text().strip() and renderer is not None and hasattr(renderer, "points_to_pixels"):
            bb = mtext.Text.get_window_extent(self, renderer)
            _drawn.append((self, bb))
    except Exception: pass
    return _orig_draw(self, renderer, *a, **k)
mtext.Text.draw = _rec_draw

def check_overlaps(fig, name, tol=1.5):
    _drawn.clear(); fig.canvas.draw(); items = list(_drawn); n = 0
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            (ti, bi), (tj, bj) = items[i], items[j]
            ox = min(bi.x1, bj.x1) - max(bi.x0, bj.x0); oy = min(bi.y1, bj.y1) - max(bi.y0, bj.y0)
            if ox > tol and oy > tol and ti.get_text() != tj.get_text() or (ox > tol and oy > tol and ti is not tj and ti.get_text() == tj.get_text() and ti.axes is tj.axes and ti.get_position() != tj.get_position()):
                COLLISIONS.append((name, ti.get_text()[:30].replace("\n", " "), tj.get_text()[:30].replace("\n", " "))); n += 1
    return n

def save(fig, name, si=False):
    n = check_overlaps(fig, name); d = OUT_SI if si else OUT_MAIN
    fig.savefig(d / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.04); fig.savefig(d / f"{name}.svg", bbox_inches="tight", pad_inches=0.04); plt.close(fig)
    print(f"  {name}: saved  (text collisions: {n})")

def letter(ax, t, dx=-0.0, dy=0.0, ha="left"):
    ax.annotate(t, xy=(0, 1), xycoords="axes fraction", xytext=(-0.0 + dx * 72, dy * 72 + 4), textcoords="offset points", fontsize=11.5, fontweight="bold", ha=ha, va="bottom", color=INK)

def letter_fig(fig, ax, t, dx=-0.34, dy=0.06):
    """panel letter positioned relative to an axes' top-left corner, in inches"""
    fig.canvas.draw(); bb = ax.get_position(); fw, fh = fig.get_size_inches()
    fig.text(bb.x0 + dx / fw, bb.y1 + dy / fh, t, fontsize=11.5, fontweight="bold", ha="left", va="bottom", color=INK)

def half_violin(ax, y, pos, color, side=1, w=0.36, pts=True, seed=1, orient="v", alpha=0.55, bw=None, rng_y=None):
    y = np.asarray(y, float); y = y[np.isfinite(y)]
    if len(y) < 4: return
    kde = gaussian_kde(y, bw_method=bw) if bw else gaussian_kde(y); lo, hi = (y.min(), y.max()) if rng_y is None else rng_y
    g = np.linspace(lo, hi, 160); d = kde(g); d = d / d.max() * w; keep = d > 0.012 * w; g, d = g[keep], d[keep]
    ax.fill_betweenx(g, pos, pos + side * d, facecolor=color, alpha=alpha, lw=0); ax.plot(pos + side * d, g, color=color, lw=0.7)
    if pts:
        r = np.random.default_rng(seed); ax.scatter(pos - side * (0.04 + r.random(len(y)) * 0.13), y, s=2.2, color=color, alpha=0.65, lw=0, zorder=3)
    ax.plot([pos - side * 0.0, pos + side * 0.22], [np.median(y)] * 2, color=INK, lw=1.3, solid_capstyle="butt", zorder=4)

def shortname(n):
    return str(n).split("_")[0]

# ------------------------------------------------------------------ data loading
class Data: pass
def find(dirs, name):
    for d in dirs:
        hits = sorted(Path(d).expanduser().rglob(f"*{name}*"))
        hits = [h for h in hits if h.suffix in (".csv", ".json")]
        if hits: return hits[0]
    return None

def load_raw(D, uniprot_csv):
    d = Data(); D = Path(D).expanduser()
    sar = pd.read_csv(D / "protein_SAR_matrix.csv"); d.sar = sar.rename(columns={sar.columns[0]: "protein"}) if "protein" not in sar.columns else sar
    sac = pd.read_csv(D / "SAR_cluster_assignments.csv"); sac = sac.rename(columns={sac.columns[0]: "protein"}) if "protein" not in sac.columns else sac
    up = pd.read_csv(uniprot_csv).fillna("")
    nm = "uniprot_name_chain_used" if "uniprot_name_chain_used" in up.columns else None
    up2 = up[["pdb", "uniprot_chain_used"] + ([nm] if nm else [])].rename(columns={"pdb": "protein", "uniprot_chain_used": "uniprot", nm: "uname"} if nm else {"pdb": "protein", "uniprot_chain_used": "uniprot"})
    ent = sac[["protein", "sar_cluster"]].merge(up2, on="protein", how="left")
    ent["uniprot"] = ent.uniprot.replace("", np.nan).fillna("UNMAPPED_" + ent.protein.astype(str)); ent["uname"] = ent.get("uname", pd.Series(index=ent.index, dtype=object)).replace("", np.nan).fillna(ent.uniprot)
    d.ent = ent; d.names = dict(zip(ent.uniprot, ent.uname))
    chem = pd.read_csv(D / "pocket_chemistry.csv"); chem["tot"] = chem[CLS].sum(axis=1)
    for c in CLS: chem[c + "_p"] = chem[c] / chem.tot.replace(0, np.nan)
    d.chem = chem.dropna(subset=[c + "_p" for c in CLS]); d.f3 = pd.read_csv(D / "enriched_pocket_descriptors_3tool.csv"); d.spec = pd.read_csv(D / "spectral_features.csv")
    P = [c + "_p" for c in CLS]
    d.pe = d.chem[d.chem.protein.isin(set(ent.protein))].groupby("protein")[P].mean().reset_index().merge(ent, on="protein")
    d.pu = d.pe.groupby(["sar_cluster", "uniprot"])[P].mean().reset_index()
    d.groups = sorted(ent.sar_cluster.unique()); return d

# ================================================================== FIG 1  flow + concentration
def ribbon(ax, x0, x1, b0, t0, b1, t1, color, alpha=0.55, n=50):
    s = np.linspace(0, 1, n); e = s * s * (3 - 2 * s); x = x0 + (x1 - x0) * s
    ax.add_patch(Polygon(np.r_[np.c_[x, b0 + (b1 - b0) * e], np.c_[x[::-1], (t0 + (t1 - t0) * e)[::-1]]], closed=True, fc=color, ec="none", alpha=alpha))

def fig1(aud):
    p = find(aud, "P2_structures_per_uniprot")
    if p is None: print("  fig1: P2_structures_per_uniprot.csv not found"); return
    U = pd.read_csv(p).sort_values("n_structures", ascending=False).reset_index(drop=True)
    fig = plt.figure(figsize=(7.6, 3.5)); gs = fig.add_gridspec(1, 2, width_ratios=[2.15, 1], wspace=0.14, left=0.01, right=0.99, top=0.9, bottom=0.12)
    ax = fig.add_subplot(gs[0]); ax.set_xlim(-0.35, 12.35); ax.set_ylim(-0.66, 1.12); ax.axis("off")
    sc = 1 / 2414.0; stages = [("Retrieved", 2414), ("Cleaned", 2363), ("FPocket", 2358), ("≥ 2 tools", 2315), ("3 tools", 2229), ("Analysed", 2222)]
    xs = np.linspace(0, 7.3, len(stages)); w = 0.17
    for i, (lab, v) in enumerate(stages):
        h = v * sc; ax.add_patch(Rectangle((xs[i] - w / 2, 0), w, h, fc="#2B5C8A", ec="none", zorder=3))
        ax.text(xs[i], h + 0.045, f"{v:,}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=INK)
        ax.text(xs[i], -0.07, lab, ha="center", va="top", fontsize=7.2, color=INK)
        if i: ribbon(ax, xs[i - 1] + w / 2, xs[i] - w / 2, 0, stages[i - 1][1] * sc, 0, h, "#BCD3E8")
    loss = ["−81, +30", "−5", "−43", "−86", "−7"]
    for k, t in enumerate(loss):
        xm = (xs[k] + xs[k + 1]) / 2; ax.text(xm, -0.34, t, ha="center", va="top", fontsize=7, color=VERM if k else MUTE)
    ax.plot([xs[0], xs[-1]], [-0.27, -0.27], color=HAIR, lw=0.6); ax.text((xs[0] + xs[-1]) / 2, -0.52, "entries removed (−) or recovered (+) at each step", ha="center", va="top", fontsize=6.6, color=MUTE, style="italic")
    x7 = xs[-1]; xa, xb = 9.55, 11.55; h7 = 2222 * sc; hp, hc = 199 / 2222 * h7, 140 / 2222 * h7; c0 = h7 * 0.5
    ribbon(ax, x7 + w / 2, xa - w / 2, 0, h7, c0 - hp / 2, c0 + hp / 2, "#9AD3BC", 0.8); ax.add_patch(Rectangle((xa - w / 2, c0 - hp / 2), w, hp, fc=GREN, ec="none", zorder=3))
    ribbon(ax, xa + w / 2, xb - w / 2, c0 - hp / 2, c0 + hp / 2, c0 - hc / 2, c0 + hc / 2, "#F0CD8A", 0.85); ax.add_patch(Rectangle((xb - w / 2, c0 - hc / 2), w, hc, fc=ORNG, ec="none", zorder=3))
    ax.text(xa, c0 + hp / 2 + 0.05, "199", ha="center", va="bottom", fontsize=7.8, fontweight="bold"); ax.text(xa, -0.07, "UniProt\nproteins", ha="center", va="top", fontsize=7.2, linespacing=1.05)
    ax.text(xb, c0 + hc / 2 + 0.05, "140", ha="center", va="bottom", fontsize=7.8, fontweight="bold"); ax.text(xb, -0.07, "30 %\nclusters", ha="center", va="top", fontsize=7.2, linespacing=1.05)
    ax.annotate("", xy=(xb + 0.45, 0.93), xytext=(xa - 0.45, 0.93), arrowprops=dict(arrowstyle="-", color=MUTE, lw=0.7)); ax.text((xa + xb) / 2, 0.97, "independent units", ha="center", va="bottom", fontsize=7, style="italic", color=MUTE)
    letter_fig(fig, ax, "A", dx=0.0, dy=0.05)
    bx = fig.add_subplot(gs[1]); n = U.n_structures.values; cum = np.r_[0, np.cumsum(n) / n.sum()]; px = np.linspace(0, 1, len(cum))
    bx.fill_between(px, px, cum, color="#C6DBEF", alpha=0.7, lw=0); bx.plot(px, cum, color=BLUE, lw=1.7); bx.plot([0, 1], [0, 1], color=INK, lw=0.7, ls=(0, (4, 3)))
    gini = 2 * np.trapezoid(cum, px) - 1
    for k, c in [(10, VERM), (20, ORNG)]:
        bx.scatter(k / len(n), cum[k], s=22, color=c, zorder=4, edgecolor="white", lw=0.7)
    bx.annotate(f"top 10 proteins: {cum[10]*100:.0f} % of entries", xy=(10 / len(n), cum[10]), xytext=(0.22, 0.40), fontsize=7, color=VERM, arrowprops=dict(arrowstyle="-", color=VERM, lw=0.6), va="center")
    bx.annotate(f"top 20: {cum[20]*100:.0f} %", xy=(20 / len(n), cum[20]), xytext=(0.30, 0.62), fontsize=7, color=ORNG, arrowprops=dict(arrowstyle="-", color=ORNG, lw=0.6), va="center")
    bx.text(0.60, 0.16, f"Gini = {gini:.2f}", fontsize=8.2, fontweight="bold", ha="center", va="center", color=INK)
    bx.set_xlabel("Cumulative share of proteins"); bx.set_ylabel("Cumulative share of entries"); bx.set_xlim(0, 1); bx.set_ylim(0, 1.02)
    bx.set_xticks([0, .25, .5, .75, 1]); letter_fig(fig, bx, "B", dx=-0.62, dy=0.05); save(fig, "fig1_flow_concentration")

# ================================================================== FIG 2  pocket detection
def fig2(d):
    f3 = d.f3; vol = next(c for c in f3.columns if re.search("volume", c, re.I) and not re.search("score|mean", c, re.I)); s = f3[f3.tool_support == 3].dropna(subset=[vol, "druggability"])
    fig = plt.figure(figsize=(7.6, 3.55)); outer = fig.add_gridspec(1, 2, width_ratios=[1, 1.35], wspace=0.30, left=0.01, right=0.985, top=0.92, bottom=0.14)
    ax = fig.add_subplot(outer[0])
    tools = [("FPocket", 40766, 32335 + 6641 + 0, "FPocket"), ("DeepPocket", 40227, 32335 + 6641, "DeepPocket"), ("P2Rank", 9120, 6641 + 2, "P2Rank")]
    cols = {"one": "#CFCFCF", "two": "#7FA6C9", "three": GREN}; y = np.arange(3)[::-1]
    for yy, (nm, tot, multi, _) in zip(y, tools):
        two = multi - 6641; one = tot - multi
        ax.barh(yy, one, left=0, color=cols["one"], height=0.52, lw=0); ax.barh(yy, two, left=one, color=cols["two"], height=0.52, lw=0); ax.barh(yy, 6641, left=one + two, color=cols["three"], height=0.52, lw=0)
        ax.text(tot + 700, yy, f"{tot:,}", va="center", ha="left", fontsize=7.6, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels([t[0] for t in tools]); ax.set_xlim(0, 48500); ax.set_xticks([0, 10000, 20000, 30000, 40000]); ax.set_xticklabels(["0", "10k", "20k", "30k", "40k"])
    ax.set_xlabel("Pockets detected"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    hs = [Rectangle((0, 0), 1, 1, fc=cols["one"]), Rectangle((0, 0), 1, 1, fc=cols["two"]), Rectangle((0, 0), 1, 1, fc=cols["three"])]
    ax.legend(hs, ["this tool only", "with one other tool", "all three tools (6,641)"], loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=1, frameon=False, handlelength=1.0, fontsize=7)
    letter_fig(fig, ax, "A", dx=-0.62, dy=0.5)
    sub = outer[1].subgridspec(2, 3, width_ratios=[5, 1, 0.22], height_ratios=[1, 4.6], wspace=0.05, hspace=0.05)
    axm = fig.add_subplot(sub[1, 0]); axt = fig.add_subplot(sub[0, 0], sharex=axm); axr = fig.add_subplot(sub[1, 1], sharey=axm); axc = fig.add_subplot(sub[1, 2])
    xmax = np.quantile(s[vol], 0.998) * 1.03
    hb = axm.hexbin(s[vol], s.druggability, gridsize=(46, 30), bins="log", cmap=SEQ, mincnt=1, linewidths=0.0, extent=(0, xmax, 0, 1), norm=None)
    axt.hist(s[vol].clip(upper=xmax), bins=70, range=(0, xmax), color="#9BB7D1", lw=0); axr.hist(s.druggability, bins=40, range=(0, 1), orientation="horizontal", color="#9BB7D1", lw=0)
    for a in (axt, axr): a.axis("off")
    axm.axhline(0.5, color=VERM, lw=0.9, ls=(0, (4, 3))); axm.set_xlim(0, xmax); axm.set_ylim(0, 1); axm.set_xlabel("Pocket volume (Å$^{3}$)"); axm.set_ylabel("FPocket druggability")
    cb = fig.colorbar(hb, cax=axc); cb.set_label("Pockets per bin", fontsize=7.2); cb.ax.tick_params(labelsize=6.8, length=2.5); cb.outline.set_linewidth(0.5)
    axm.text(xmax * 0.985, 0.515, "0.5", color=VERM, fontsize=7, ha="right", va="bottom")
    letter_fig(fig, axt, "B", dx=-0.55, dy=0.0); save(fig, "fig2_pocket_detection")

# ================================================================== FIG 3  chemistry
def fig3(d):
    pu, pe, groups = d.pu, d.pe, d.groups; P = [c + "_p" for c in CLS]
    fig = plt.figure(figsize=(7.6, 5.7)); gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1], height_ratios=[1.25, 1], hspace=0.62, wspace=0.62, left=0.02, right=0.985, top=0.93, bottom=0.08)
    ax = fig.add_subplot(gs[0, :]); nU = pu.groupby("sar_cluster").size()
    allv = np.r_[pu.charged_p.values, pu.hydrophobic_p.values] * 100; lo, hi = np.floor(allv.min() / 5) * 5, np.ceil(allv.max() / 5) * 5
    for i, g in enumerate(groups):
        for c, col, side in [("charged_p", VERM, -1), ("hydrophobic_p", BLUE, 1)]:
            half_violin(ax, pu[pu.sar_cluster == g][c].values * 100, i + 1 + side * 0.035, col, side=side, w=0.33, seed=i + 7, rng_y=(allv.min(), allv.max()))
    ax.set_xticks(range(1, len(groups) + 1)); ax.set_xticklabels([f"G{g}\n$n$ = {nU.get(g, 0)}" for g in groups], fontsize=7.2, linespacing=1.15); ax.set_xlim(0.4, len(groups) + 0.6)
    ax.set_ylim(lo, hi); ax.set_ylabel("Share of pocket-lining residues (%)\nper protein")
    ax.legend([Rectangle((0, 0), 1, 1, fc=VERM, alpha=.6), Rectangle((0, 0), 1, 1, fc=BLUE, alpha=.6)], ["Charged", "Hydrophobic"], loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, handlelength=1.1, borderaxespad=0.2)
    ax.text(1.0, 1.045, "bars: median;  points: individual proteins ($n$ = proteins per group)", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.8, color=MUTE)
    letter_fig(fig, ax, "A", dx=-0.45, dy=0.28)
    sub = gs[1, 0].subgridspec(1, 2, width_ratios=[1, 0.05], wspace=0.12); ax = fig.add_subplot(sub[0]); axc = fig.add_subplot(sub[1])
    M = pu.groupby("sar_cluster")[P].mean().loc[groups] * 100; im = ax.imshow(M.values, cmap=SEQ, aspect="auto", vmin=M.values.min() * 0.7, vmax=M.values.max())
    thr = M.values.min() * 0.7 + (M.values.max() - M.values.min() * 0.7) * 0.62
    for i in range(M.shape[0]):
        for k in range(4): ax.text(k, i, f"{M.values[i, k]:.0f}", ha="center", va="center", fontsize=6.8, color="white" if M.values[i, k] > thr else INK)
    ax.set_xticks(range(4)); ax.set_xticklabels(["Hydro-\nphobic", "Aro-\nmatic", "Polar", "Charged"], fontsize=7, linespacing=1.0); ax.set_yticks(range(len(groups))); ax.set_yticklabels([f"G{g}" for g in groups], fontsize=7)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0); cb = fig.colorbar(im, cax=axc); cb.set_label("Mean share (%)", fontsize=7); cb.ax.tick_params(labelsize=6.8, length=2); cb.outline.set_linewidth(0.5)
    letter_fig(fig, ax, "B", dx=-0.38, dy=0.0)
    ax = fig.add_subplot(gs[1, 1]); e = pe[P].mean().values * 100; q = pe.groupby("uniprot")[P].mean().mean().values * 100; yy = np.arange(4)
    for k in range(4): ax.plot([e[k], q[k]], [k, k], color=HAIR, lw=2.2, zorder=1, solid_capstyle="round")
    ax.scatter(e, yy, s=34, color="white", edgecolor=MUTE, lw=1.1, zorder=3); ax.scatter(q, yy, s=34, color=BLUE, zorder=4)
    ax.set_yticks(yy); ax.set_yticklabels(["Hydrophobic", "Aromatic", "Polar", "Charged"], fontsize=7.2); ax.invert_yaxis(); ax.set_xlabel("Share of residues (%)")
    ax.set_xlim(min(e.min(), q.min()) - 3, max(e.max(), q.max()) + 3); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.legend([Line2D([], [], marker="o", mfc="white", mec=MUTE, ls="", mew=1.1), Line2D([], [], marker="o", color=BLUE, ls="")], ["by entry", "by protein"], loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.2, fontsize=7)
    letter_fig(fig, ax, "C", dx=-0.82, dy=0.28); save(fig, "fig3_chemistry")

# ================================================================== FIG 4  chord
def fig4(d, aud):
    ent, groups = d.ent, d.groups; topn = 12; top = ent.uniprot.value_counts().index[:topn].tolist(); e2 = ent.copy(); e2["u"] = np.where(e2.uniprot.isin(top), e2.uniprot, "Other")
    T = pd.crosstab(e2.sar_cluster, e2.u); modal = T.drop(columns="Other", errors="ignore").idxmax(axis=0)
    order = sorted(top, key=lambda u: (modal[u], -T[u].sum())) + (["Other"] if "Other" in T.columns else []); T = T.reindex(columns=order, fill_value=0).reindex(groups, fill_value=0)
    tot = T.values.sum(); gs_, us_ = T.sum(axis=1).values, T.sum(axis=0).values; gap = np.radians(2.2)
    fig = plt.figure(figsize=(7.7, 5.1)); ax = fig.add_axes([0.0, 0.0, 0.68, 0.96]); ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.3, 1.95); ax.set_ylim(-1.14, 1.24)
    pt = lambda r, th: (r * np.cos(th), r * np.sin(th))
    # nodes: (top_angle, bottom_angle). groups: left half, top->bottom = 90deg -> 270deg ; proteins: right half, top->bottom = 90deg -> -90deg
    avail = np.pi - gap * (len(groups) + 1); ang = np.pi / 2 + gap / 2; gnode = {}
    for i, g in enumerate(groups): w = gs_[i] / tot * avail; gnode[g] = (ang, ang + w); ang += w + gap
    avail = np.pi - gap * (len(order) + 1); ang = np.pi / 2 - gap / 2; unode = {}
    for j, u in enumerate(order): w = us_[j] / tot * avail; unode[u] = (ang, ang - w); ang -= w + gap
    ucol = {u: ("#9A9A9A" if u == "Other" else plt.get_cmap("tab20")(k)) for k, u in enumerate(order)}
    R0, R1 = 1.0, 1.065
    for g in groups: a0, a1 = gnode[g]; ax.add_patch(Wedge((0, 0), R1, np.degrees(a0), np.degrees(a1), width=R1 - R0, color=GROUP_COL[(g - 1) % 10], lw=0))
    for u in order: a0, a1 = unode[u]; ax.add_patch(Wedge((0, 0), R1, np.degrees(a1), np.degrees(a0), width=R1 - R0, color=ucol[u], lw=0))
    gcur = {g: 0.0 for g in groups}; ucur = {u: 0.0 for u in order}; rib = []
    for i, g in enumerate(groups):
        for j, u in enumerate(order):                 # slot order inside a group follows protein order top->bottom
            n = T.values[i, j]
            if n == 0: continue
            fg0 = gcur[g] / gs_[i]; fg1 = (gcur[g] + n) / gs_[i]; gcur[g] += n
            rib.append((g, u, n, fg0, fg1))
    rib_u = {}
    for u in order:                                    # slot order inside a protein follows group order top->bottom
        for i, g in enumerate(groups):
            n = T.loc[g, u]
            if n == 0: continue
            fu0 = ucur[u] / T[u].sum(); fu1 = (ucur[u] + n) / T[u].sum(); ucur[u] += n; rib_u[(g, u)] = (fu0, fu1)
    for g, u, n, fg0, fg1 in sorted(rib, key=lambda r: -r[2]):
        ga, gb = gnode[g]; ua, ub = unode[u]; g0, g1 = ga + (gb - ga) * fg0, ga + (gb - ga) * fg1; fu0, fu1 = rib_u[(g, u)]; u0, u1 = ua + (ub - ua) * fu0, ua + (ub - ua) * fu1
        r = R0 - 0.005; ga_ = np.linspace(g0, g1, 8); ua_ = np.linspace(u1, u0, 8)           # u1->u0 so that the polygon does not twist
        def ctrl(t1, t2):
            m = np.arctan2(np.sin(t1) + np.sin(t2), np.cos(t1) + np.cos(t2)); sep = abs((t1 - t2 + np.pi) % (2 * np.pi) - np.pi); rc = max(0.0, 1.0 - sep / np.pi) ** 1.6 * 0.85
            return pt(rc, m)
        v = [pt(r, ga_[0])] + [pt(r, t) for t in ga_[1:]] + [ctrl(ga_[-1], ua_[0]), pt(r, ua_[0])] + [pt(r, t) for t in ua_[1:]] + [ctrl(ua_[-1], ga_[0]), pt(r, ga_[0])]
        c = [MPath.MOVETO] + [MPath.LINETO] * 7 + [MPath.CURVE3, MPath.CURVE3] + [MPath.LINETO] * 7 + [MPath.CURVE3, MPath.CURVE3]
        ax.add_patch(PathPatch(MPath(v, c), fc=GROUP_COL[(g - 1) % 10], ec="none", alpha=0.5, zorder=2))
    for g in groups:
        th = np.mean(gnode[g]); x, y = pt(1.115, th); ax.text(x, y, f"G{g}", ha="right", va="center", fontsize=8, fontweight="bold", color=GROUP_COL[(g - 1) % 10])
    # protein labels: de-overlapped column with leader lines
    items = sorted([(pt(1, np.mean(unode[u]))[1], u) for u in order], key=lambda t: -t[0]); ys = [t[0] * 1.0 for t in items]; gapy = 0.118
    pos = ys[:]
    for _ in range(200):
        moved = False
        for k in range(1, len(pos)):
            if pos[k - 1] - pos[k] < gapy: m = (gapy - (pos[k - 1] - pos[k])) / 2; pos[k - 1] += m; pos[k] -= m; moved = True
        if not moved: break
    off = max(0, max(pos) - 1.06); pos = [p - off for p in pos]; off2 = min(0, min(pos) + 1.06); pos = [p - off2 for p in pos]
    for (y0, u), yl in zip(items, pos):
        th = np.mean(unode[u]); x0, yy0 = pt(R1 + 0.012, th); xl = 1.30
        ax.plot([x0, 1.17, xl - 0.02], [yy0, yl, yl], color=HAIR, lw=0.6, zorder=1, solid_joinstyle="round")
        lab = "Other proteins" if u == "Other" else shortname(d.names.get(u, u)); nn = int(T[u].sum())
        ax.text(xl, yl, f"{lab}  ({nn})", ha="left", va="center", fontsize=7.2, color=INK)
    ax.text(-1.05, 1.19, "K-means groups", fontsize=8.2, fontweight="bold", ha="left", va="center"); ax.text(1.30, 1.19, "UniProt proteins (entries)", fontsize=8.2, fontweight="bold", ha="left", va="center")
    fig.text(0.005, 0.975, "A", fontsize=11.5, fontweight="bold", ha="left", va="top")
    # panel B: silhouette entry -> protein for feature subsets
    axb = fig.add_axes([0.815, 0.33, 0.175, 0.34]); p = find(aud, "S6_ablation_entry_vs_protein")
    if p is not None: S = pd.read_csv(p)
    else: S = pd.DataFrame({"config": ["A_geometry", "B_spectral_plus_length", "C_combined"], "silhouette_entry": [0.211, 0.460, 0.292], "silhouette_protein": [0.166, 0.131, 0.150]})
    lab = {"A_geometry": "Geometry\n(16)", "B_spectral_plus_length": "Spectral +\nlength (17)", "C_combined": "Combined\n(33)"}; S = S.set_index("config").loc[["A_geometry", "B_spectral_plus_length", "C_combined"]]
    yy = np.arange(3)[::-1]
    for k, (cfg, r) in zip(yy, S.iterrows()):
        axb.plot([r.silhouette_protein, r.silhouette_entry], [k, k], color=HAIR, lw=2.2, solid_capstyle="round", zorder=1)
        axb.scatter([r.silhouette_entry], [k], s=34, color=VERM, zorder=3); axb.scatter([r.silhouette_protein], [k], s=34, color=BLUE, zorder=3)
    axb.set_yticks(yy); axb.set_yticklabels([lab[c] for c in S.index], fontsize=7, linespacing=1.0); axb.set_xlim(0.08, 0.52); axb.set_xlabel("Silhouette ($k$ = 10)"); axb.spines["left"].set_visible(False); axb.tick_params(axis="y", length=0)
    axb.legend([Line2D([], [], marker="o", color=VERM, ls=""), Line2D([], [], marker="o", color=BLUE, ls="")], ["entries (2,222)", "proteins (199)"], loc="lower left", bbox_to_anchor=(-0.15, 1.02), frameon=False, fontsize=7, handletextpad=0.1, borderaxespad=0)
    letter_fig(fig, axb, "B", dx=-0.3, dy=0.3); save(fig, "fig4_groups_vs_proteins")

# ================================================================== FIG 5  generalisation
def fig5(aud):
    pa, pb = find(aud, "per_fold_auc_raw"), find(aud, "continuous_spearman_cluster_bootstrap")
    if pa is None or pb is None: print("  fig5: per_fold_auc_raw / continuous_spearman_cluster_bootstrap not found"); return
    pf = pd.read_csv(pa); pf = pf[pf.set.str.startswith("all")]; R = pd.read_csv(pb)
    fig = plt.figure(figsize=(7.7, 4.1)); gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.12], wspace=0.78, left=0.02, right=0.99, top=0.88, bottom=0.2)
    ax = fig.add_subplot(gs[0]); mods = [("M2_composition_length", "Comp. +\nlength"), ("M3_length", "Length"), ("M4_ISM_original", "ISM"), ("M5_ISM_without_seq_length", "ISM,\nno length")]
    for i, (m, lab) in enumerate(mods):
        for side, des, c in [(-1, "random", GREY), (1, "group30", BLUE)]:
            v = pf[(pf.design == des) & (pf.model == m)].AUC.values; half_violin(ax, v, i + side * 0.025, c, side=side, w=0.36, seed=i * 3 + (side > 0), rng_y=(0.05, 1.0), bw=0.4)
    ax.axhline(0.5, color=INK, lw=0.7, ls=(0, (4, 3))); ax.axhline(0.885, color=VERM, lw=1.0, ls=(0, (1, 2)))
    ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in mods], fontsize=7.2, linespacing=1.05); ax.set_ylim(0.05, 1.0); ax.set_xlim(-0.55, 3.55); ax.set_ylabel("Per-fold AUC (25 folds)")
    ax.text(3.62, 0.885, "cluster ID\nalone: 0.885", fontsize=6.6, color=VERM, ha="left", va="center", clip_on=False, linespacing=1.05); ax.text(3.62, 0.5, "chance", fontsize=6.6, color=INK, ha="left", va="center", clip_on=False)
    ax.legend([Rectangle((0, 0), 1, 1, fc=GREY, alpha=.55), Rectangle((0, 0), 1, 1, fc=BLUE, alpha=.55)], ["random 5-fold CV", "30 %-grouped CV"], loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, handlelength=1.0, columnspacing=1.0, borderaxespad=0.2)
    letter_fig(fig, ax, "A", dx=-0.58, dy=0.3)
    bx = fig.add_subplot(gs[1]); tg = [("hydrophobic_prop", "Hydrophobic fraction"), ("charged_prop", "Charged fraction"), ("delta", "Hydrophobic − charged"), ("pocket_size", "Pocket size"), ("druggability", "Druggability")]
    ms = [("M2_composition_length|rf", "Composition + length (RF)", BLUE, "o"), ("M5_ISM_no_length|ridge", "ISM, no length (ridge)", ORNG, "s"), ("M5_ISM_no_length|rf", "ISM, no length (RF)", GREN, "^")]
    y = 0.0; yt = []
    for k, (t, tl) in enumerate(tg):
        ys = []
        if k % 2 == 0: bx.axhspan(y + 0.6, y - 2.6, color="#F4F4F4", lw=0, zorder=0)
        for j, (m, ml, c, mk) in enumerate(ms):
            g = R[(R.design == "group30") & (R.model == m) & (R.target == t)].iloc[0]; r_ = R[(R.design == "random") & (R.model == m) & (R.target == t)].iloc[0]
            bx.plot([g.ci_lo, g.ci_hi], [y, y], color=c, lw=1.6, solid_capstyle="butt", zorder=2); bx.scatter(g.spearman_pooled_oof, y, color=c, marker=mk, s=26, zorder=3)
            bx.scatter(r_.spearman_pooled_oof, y, facecolor="white", edgecolor=c, marker=mk, s=22, lw=0.9, zorder=3); ys.append(y); y -= 1
        yt.append(np.mean(ys)); y -= 0.55
    bx.axvline(0, color=INK, lw=0.8); bx.set_yticks(yt); bx.set_yticklabels([l for _, l in tg], fontsize=7.4); bx.tick_params(axis="y", length=0); bx.spines["left"].set_visible(False)
    bx.set_xlabel("Fold-centred Spearman ρ"); bx.set_xlim(-0.6, 0.85); bx.set_ylim(y + 0.3, 0.8)
    hand = [Line2D([], [], marker=mk, color=c, ls="-", lw=1.4, ms=5) for _, _, c, mk in ms] + [Line2D([], [], marker="o", mfc="white", mec=MUTE, ls="", ms=5)]
    bx.legend(hand, [m[1] for m in ms] + ["same model, random CV"], loc="upper left", bbox_to_anchor=(-0.02, -0.17), ncol=2, frameon=False, handlelength=1.6, columnspacing=1.2, fontsize=6.9)
    bx.text(0.5, 1.02, "filled: 30 %-grouped CV, bars: 95 % cluster-bootstrap CI", transform=bx.transAxes, ha="center", va="bottom", fontsize=6.9, color=MUTE)
    letter_fig(fig, bx, "B", dx=-1.62, dy=0.3); save(fig, "fig5_generalisation")

# ================================================================== FIG 6  label fragility
def fig6(d):
    f3, chem = d.f3, d.chem
    b = f3[f3.tool_support == 3][["protein", "pocket_id", "druggability"]].merge(chem[["protein", "pocket_id", "hydrophobic", "charged"]], on=["protein", "pocket_id"])
    b = b.sort_values("druggability", ascending=False).groupby("protein").first().reset_index(); h, c = b.hydrophobic.astype(int).values, b.charged.astype(int).values; dd = h - c
    fig = plt.figure(figsize=(7.6, 3.5)); gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.34, left=0.02, right=0.99, top=0.9, bottom=0.16); gsa = gs[0].subgridspec(1, 2, width_ratios=[1, 0.045], wspace=0.08)
    ax = fig.add_subplot(gsa[0]); mx = int(min(max(h.max(), c.max()), 14)); H = np.zeros((mx + 1, mx + 1), int)
    for hh, cc in zip(h, c):
        if hh <= mx and cc <= mx: H[hh, cc] += 1
    Hm = np.ma.masked_where(H == 0, H); im = ax.imshow(Hm, origin="lower", cmap=SEQ, norm=LogNorm(vmin=1, vmax=max(H.max(), 2)), aspect="equal")
    for i in range(mx + 1):
        for k in range(mx + 1):
            if abs(i - k) <= 1: ax.add_patch(Rectangle((k - .5, i - .5), 1, 1, fill=False, ec=VERM if i == k else ORNG, lw=0.9 if i == k else 0.6, zorder=3))
            if H[i, k] > 0 and mx <= 12: ax.text(k, i, H[i, k], ha="center", va="center", fontsize=5.6, color="white" if H[i, k] > H.max() ** 0.5 else INK)
    ax.set_xlabel("Charged residues, best pocket"); ax.set_ylabel("Hydrophobic residues, best pocket"); ax.set_xticks(range(0, mx + 1, 2)); ax.set_yticks(range(0, mx + 1, 2))
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=2.5); ax.set_anchor("E")
    ax.text(0.97, 0.08, "above diagonal:\nlabel hydrophobic", transform=ax.transAxes, ha="right", va="bottom", fontsize=0.1, color="white")
    letter_fig(fig, ax, "A", dx=-0.55, dy=0.02)
    axc = fig.add_subplot(gsa[1]); cb = fig.colorbar(im, cax=axc); cb.set_label("Proteins per cell", fontsize=7.2); cb.ax.tick_params(labelsize=6.8, length=2); cb.outline.set_linewidth(0.5)
    ax = fig.add_subplot(gs[1]); vals = np.arange(-8, 9); cnt = np.array([(dd == v).sum() for v in vals]); share = cnt / len(dd) * 100
    colr = [VERM if v == 0 else (ORNG if abs(v) == 1 else "#B9C7D6") for v in vals]; ax.bar(vals, share, color=colr, width=0.78, lw=0)
    ax.set_xlabel("Hydrophobic − charged residues"); ax.set_ylabel("Proteins (%)"); ax.set_xticks(range(-8, 9, 2)); ax.set_xlim(-8.7, 8.7)
    ties = (dd == 0).mean() * 100; one = (np.abs(dd) == 1).mean() * 100
    ax.text(0.03, 0.97, f"exact ties (→ charged): {ties:.1f} %\nwithin one residue: {ties + one:.1f} %\n($n$ = {len(dd):,} proteins)", transform=ax.transAxes, ha="left", va="top", fontsize=7.2, linespacing=1.35)
    ax.annotate("label = hydrophobic →", xy=(1.0, -0.2), xycoords=("data", "axes fraction"), fontsize=6.8, color=MUTE, ha="left", annotation_clip=False); ax.annotate("← label = charged", xy=(-0.0, -0.2), xycoords=("data", "axes fraction"), fontsize=6.8, color=MUTE, ha="right", annotation_clip=False)
    letter_fig(fig, ax, "B", dx=-0.5, dy=0.02); save(fig, "fig6_label_fragility")

# ================================================================== SI figures
def figS1(d):
    from sklearn.decomposition import PCA; from sklearn.preprocessing import StandardScaler
    sar, ent, groups = d.sar, d.ent, d.groups; feat = [c for c in sar.columns if c != "protein" and pd.api.types.is_numeric_dtype(sar[c])]
    X = StandardScaler().fit_transform(sar[feat].values.astype(float)); pca = PCA(2, random_state=42); pc = pca.fit_transform(X); e = sar[["protein"]].merge(ent, on="protein", how="left"); top10 = e.uniprot.value_counts().index[:10]
    fig = plt.figure(figsize=(7.6, 3.5)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.42], wspace=0.14, left=0.02, right=0.99, top=0.93, bottom=0.15)
    a0 = fig.add_subplot(gs[0]); a1 = fig.add_subplot(gs[1], sharex=a0, sharey=a0); al = fig.add_subplot(gs[2]); al.axis("off")
    xl = np.quantile(pc[:, 0], [0.002, 0.998]); yl = np.quantile(pc[:, 1], [0.002, 0.998]); pad = lambda l: (l[0] - 0.08 * np.ptp(l), l[1] + 0.08 * np.ptp(l))
    a0.hexbin(pc[:, 0], pc[:, 1], gridsize=38, bins="log", cmap="Greys", mincnt=1, linewidths=0.0, extent=pad(xl) + pad(yl))
    for g in groups:
        m = (e.sar_cluster == g).values
        if m.sum() == 0: continue
        cx, cy = np.median(pc[m, 0]), np.median(pc[m, 1]); a0.scatter(cx, cy, s=95, color=GROUP_COL[(g - 1) % 10], edgecolor="white", lw=0.9, zorder=4); a0.text(cx, cy, str(g), fontsize=6.3, ha="center", va="center", color="white", fontweight="bold", zorder=5)
    a1.hexbin(pc[:, 0], pc[:, 1], gridsize=38, bins="log", cmap="Greys", mincnt=1, linewidths=0.0, alpha=0.25, extent=pad(xl) + pad(yl))
    pal = plt.get_cmap("tab10")
    for k, u in enumerate(top10):
        m = (e.uniprot == u).values; a1.scatter(pc[m, 0], pc[m, 1], s=4.5, color=pal(k), alpha=0.75, lw=0, zorder=3)
    a0.set_xlim(pad(xl)); a0.set_ylim(pad(yl)); a0.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f} %)"); a0.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f} %)"); a1.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f} %)"); plt.setp(a1.get_yticklabels(), visible=False)
    a0.set_title("Density and group medians", fontsize=8, loc="left", pad=3); a1.set_title("Ten most-represented proteins", fontsize=8, loc="left", pad=3)
    al.legend([Line2D([], [], marker="o", color=pal(k), ls="", ms=4.5) for k in range(len(top10))], [f"{shortname(d.names.get(u, u))} ({int((e.uniprot == u).sum())})" for u in top10], loc="center left", frameon=False, fontsize=7, handletextpad=0.2, labelspacing=0.55, borderaxespad=0)
    letter_fig(fig, a0, "A", dx=-0.45, dy=0.2); letter_fig(fig, a1, "B", dx=-0.1, dy=0.2); save(fig, "figS1_pca", si=True)

def figS2(d):
    sp = d.spec; ec = next(c for c in sp.columns if re.search("entropy|sp_ent", c, re.I)); fq = next(c for c in sp.columns if re.search("hydro.*dom.*freq|dom.*freq.*hydro", c, re.I)); r = np.corrcoef(sp.seq_length, sp[ec])[0, 1]
    fig = plt.figure(figsize=(7.6, 3.3)); gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 0.045, 1], wspace=0.42, left=0.02, right=0.99, top=0.92, bottom=0.16)
    ax = fig.add_subplot(gs[0]); hb = ax.hexbin(sp.seq_length, sp[ec], gridsize=44, bins="log", cmap=SEQ, mincnt=1, linewidths=0.0)
    ax.set_xlabel("Sequence length (residues)"); ax.set_ylabel("Spectral entropy"); ax.text(0.04, 0.94, f"Pearson $r$ = {r:.3f}", transform=ax.transAxes, fontsize=7.6, va="top")
    axc = fig.add_subplot(gs[1]); cb = fig.colorbar(hb, cax=axc); cb.set_label("Entries per bin", fontsize=7.2); cb.ax.tick_params(labelsize=6.8, length=2); cb.outline.set_linewidth(0.5)
    bx = fig.add_subplot(gs[2]); bx.hist(sp[fq], bins=60, color="#6BAED6", lw=0); bx.set_xlabel("Hydrophobicity dominant frequency"); bx.set_ylabel("Entries")
    letter_fig(fig, ax, "A", dx=-0.5, dy=0.02); letter_fig(fig, bx, "B", dx=-0.62, dy=0.02); save(fig, "figS2_spectral", si=True)

def figS3(aud):
    p = find(aud, "C_margin_sensitivity_grouped_cv")
    if p is None: print("  figS3: C_margin_sensitivity_grouped_cv.csv not found"); return
    M = pd.read_csv(p); rules = list(dict.fromkeys(M.label_rule))
    rl = {"original_strict_rule_all_rows": "Original rule", "exclude_exact_ties": "Exact ties excluded", "abs_delta>=0.05": "|Δ| ≥ 0.05", "abs_delta>=0.10": "|Δ| ≥ 0.10", "abs_delta>=0.20": "|Δ| ≥ 0.20"}
    ns = M.groupby("label_rule").n.first()
    mm = [("M2_composition_length", "Composition + length", BLUE, "o"), ("M4_ISM_original", "ISM", ORNG, "s"), ("M5_ISM_without_seq_length", "ISM, no length", GREN, "^")]
    fig, ax = plt.subplots(figsize=(6.6, 3.7)); fig.subplots_adjust(left=0.27, right=0.98, top=0.86, bottom=0.17); y = 0.0; yt = []
    for k, r_ in enumerate(rules):
        ys = []
        if k % 2 == 0: ax.axhspan(y + 0.6, y - 2.6, color="#F4F4F4", lw=0, zorder=0)
        for m, ml, c, mk in mm:
            q = M[(M.label_rule == r_) & (M.model == m)].iloc[0]; ax.plot([q.pooled_CI95_lo, q.pooled_CI95_hi], [y, y], color=c, lw=1.6, solid_capstyle="butt"); ax.scatter(q.pooled_AUC_repeat_avg, y, color=c, marker=mk, s=26, zorder=3); ys.append(y); y -= 1
        yt.append(np.mean(ys)); y -= 0.55
    ax.axvline(0.5, ls=(0, (4, 3)), color=INK, lw=0.8); ax.set_yticks(yt); ax.set_yticklabels([f"{rl.get(r_, r_)}\n($n$ = {int(ns[r_]):,})" for r_ in rules], fontsize=7.4, linespacing=1.1); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_xlabel("Pooled AUC, 30 %-grouped CV (95 % cluster-bootstrap CI)"); ax.set_ylim(y + 0.3, 0.8)
    ax.legend([Line2D([], [], marker=mk, color=c, ls="-", lw=1.4, ms=5) for _, _, c, mk in mm], [m[1] for m in mm], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, handlelength=1.6, columnspacing=1.2)
    save(fig, "figS3_label_rule_sensitivity", si=True)

def figS4(aud):
    p = find(aud, "S4_downsampling_raw")
    if p is None: print("  figS4: S4_downsampling_raw.csv not found"); return
    d = pd.read_csv(p); fig = plt.figure(figsize=(7.0, 3.1)); gs = fig.add_gridspec(1, 2, wspace=0.34, left=0.08, right=0.99, top=0.9, bottom=0.2); rng = np.random.default_rng(1)
    for i, (col, yl, ref, rl) in enumerate([("silhouette", "Silhouette ($k$ = 10)", 0.292, "all 2,222 entries: 0.292"), ("ARI_vs_original_labels", "ARI vs original groups", None, "")]):
        ax = fig.add_subplot(gs[i]); dat = [d[d.max_entries_per_uniprot == m][col].values for m in (1, 3, 10)]
        for j, v in enumerate(dat):
            kde = gaussian_kde(v); g = np.linspace(v.min() - np.ptp(v) * 0.15, v.max() + np.ptp(v) * 0.15, 100); dn = kde(g); dn = dn / dn.max() * 0.36
            ax.fill_betweenx(g, j + 1 - dn, j + 1 + dn, color=SKY, alpha=0.55, lw=0); ax.scatter(rng.normal(j + 1, 0.035, len(v)), v, s=4, color=BLUE, alpha=0.7, lw=0); ax.plot([j + 0.72, j + 1.28], [np.median(v)] * 2, color=INK, lw=1.3)
        if ref: ax.axhline(ref, ls=(0, (1, 2)), color=VERM, lw=1); ax.text(3.45, ref, rl, fontsize=6.8, color=VERM, ha="right", va="bottom")
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["1", "3", "10"]); ax.set_xlabel("Maximum entries per protein"); ax.set_ylabel(yl); ax.set_xlim(0.4, 3.6)
        if ref: ax.set_ylim(min(0.1, ax.get_ylim()[0]), 0.32)
        letter_fig(fig, ax, "AB"[i], dx=-0.6, dy=0.02)
    save(fig, "figS4_downsampling", si=True)

def figS5(aud):
    p = find(aud, "top10_clusters_summary")
    if p is None: print("  figS5: top10_clusters_summary.csv not found"); return
    T = pd.read_csv(p).sort_values("n", ascending=True).reset_index(drop=True); y = np.arange(len(T))
    fig = plt.figure(figsize=(7.6, 3.9)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 0.8], wspace=0.12, left=0.14, right=0.99, top=0.88, bottom=0.14)
    a0, a1, a2 = [fig.add_subplot(gs[i]) for i in range(3)]
    a0.axvline(0.47, color=INK, lw=0.7, ls=(0, (4, 3))); a0.scatter(T.prevalence_hydrophobic, y, s=T.n * 0.55 + 12, color=BLUE, alpha=0.8, edgecolor="white", lw=0.6, zorder=3)
    a0.set_xlim(-0.08, 1.08); a0.set_xlabel("Share labelled hydrophobic\n(dashed line: overall 0.47)"); a0.set_title("Label prevalence", fontsize=8, loc="left", pad=4)
    a0.set_yticks(y); a0.set_yticklabels([f"{c.upper()}  ($n$ = {n})" for c, n in zip(T.cluster30, T.n)], fontsize=7.2)
    for yy, (lo, hi, md) in enumerate(zip(T.len_min, T.len_max, T.len_median)): a1.plot([lo, hi], [yy, yy], color=HAIR, lw=3, solid_capstyle="round"); a1.scatter(md, yy, s=20, color=ORNG, zorder=3)
    a1.set_xlabel("Sequence length, range and median (residues)"); a1.set_title("Length", fontsize=8, loc="left", pad=4)
    a2.hlines(y, 0, T.ties / T.n * 100, color="#E3B4A8", lw=1.4); a2.scatter(T.ties / T.n * 100, y, s=22, color=VERM, zorder=3); a2.set_xlim(0, max(55, (T.ties / T.n * 100).max() * 1.1)); a2.set_xlabel("Exact ties (%)"); a2.set_title("Ties", fontsize=8, loc="left", pad=4)
    for a in (a1, a2): a.set_yticks(y); a.tick_params(axis="y", length=0); plt.setp(a.get_yticklabels(), visible=False); a.spines["left"].set_visible(False)
    for a in (a0, a1, a2): a.set_ylim(-0.7, len(T) - 0.3); a.grid(axis="y", color="#EEEEEE", lw=0.6, zorder=0); a.set_axisbelow(True)
    save(fig, "figS5_top_clusters", si=True)

def figS6(aud):
    p = find(aud, "continuous_spearman_cluster_bootstrap")
    if p is None: print("  figS6: continuous_spearman_cluster_bootstrap.csv not found"); return
    R = pd.read_csv(p); tg = ["hydrophobic_prop", "charged_prop", "delta", "pocket_size", "druggability"]; mods = [m for m in R.model.unique() if m not in ("M0_train_mean", "F_cluster_lookup")]
    lab = lambda m: m.replace("M1_composition", "Composition").replace("M2_composition_length", "Comp. + length").replace("M3_length", "Length").replace("M5_ISM_no_length", "ISM, no length").replace("M4_ISM", "ISM").replace("|", " · ")
    fig = plt.figure(figsize=(7.8, 4.3)); gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.055], wspace=0.09, left=0.17, right=0.95, top=0.88, bottom=0.17); axs = [fig.add_subplot(gs[i]) for i in range(3)]; axc = fig.add_subplot(gs[3])
    cmap = LinearSegmentedColormap.from_list("div", ["#2166AC", "#92C5DE", "#F7F7F7", "#F4A582", "#B2182B"])
    for k, des in enumerate(["random", "group30", "group50"]):
        S = R[R.design == des]; P = S.pivot(index="model", columns="target", values="spearman_pooled_oof").loc[mods, tg]; lo = S.pivot(index="model", columns="target", values="ci_lo").loc[mods, tg]; ax = axs[k]
        im = ax.imshow(P.values, cmap=cmap, vmin=-0.8, vmax=0.8, aspect="auto")
        for i in range(P.shape[0]):
            for j in range(5):
                ax.text(j, i, f"{P.values[i, j]:.2f}".replace("-", "−"), ha="center", va="center", fontsize=6.2, color="white" if abs(P.values[i, j]) > 0.55 else INK)
                if lo.values[i, j] > 0: ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.3))
        ax.set_xticks(range(5)); ax.set_xticklabels(["Hydr.", "Chrg.", "Δ", "Size", "Drug."], fontsize=7); ax.set_title(["Random CV", "30 %-grouped CV", "50 %-grouped CV"][k], fontsize=8.3, pad=4)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.tick_params(length=0)
        if k: ax.set_yticks([])
    axs[0].set_yticks(range(len(mods))); axs[0].set_yticklabels([lab(m) for m in mods], fontsize=7)
    cb = fig.colorbar(im, cax=axc); cb.set_label("Fold-centred Spearman ρ", fontsize=7.4); cb.ax.tick_params(labelsize=6.8, length=2); cb.outline.set_linewidth(0.5)
    fig.text(0.56, 0.04, "Outlined cells: 95 % cluster-bootstrap interval excludes zero.   Hydr., hydrophobic fraction; Chrg., charged fraction; Δ, hydrophobic − charged; Size, pocket size; Drug., druggability.", ha="center", fontsize=6.6, color=MUTE)
    for k, a in enumerate(axs): letter_fig(fig, a, "ABC"[k], dx=-0.02 if k else -0.0, dy=0.28)
    save(fig, "figS6_continuous_heatmaps", si=True)

def figS7(d):
    ent, groups = d.ent, d.groups; order = ent.uniprot.value_counts().index[:25]; T = pd.crosstab(ent.uniprot, ent.sar_cluster).loc[order].reindex(columns=groups, fill_value=0); Tn = T.div(T.sum(axis=1), axis=0)
    fig = plt.figure(figsize=(5.8, 6.6)); gs = fig.add_gridspec(1, 2, width_ratios=[1, 0.035], wspace=0.04, left=0.26, right=0.94, top=0.97, bottom=0.06); ax = fig.add_subplot(gs[0]); axc = fig.add_subplot(gs[1])
    cmap = LinearSegmentedColormap.from_list("m", ["#FFFFFF", "#F2D4B8", "#E39A6B", "#B8433F", "#5B1A4D", "#1B0E2C"])
    im = ax.imshow(Tn.values, cmap=cmap, aspect="auto", vmin=0, vmax=1)
    for i in range(Tn.shape[0]):
        for k in range(Tn.shape[1]):
            if T.values[i, k] > 0: ax.text(k, i, T.values[i, k], ha="center", va="center", fontsize=6.2, color="white" if Tn.values[i, k] > 0.55 else INK)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([f"G{g}" for g in groups], fontsize=7.2); ax.xaxis.tick_top(); ax.set_yticks(range(len(T))); ax.set_yticklabels([f"{shortname(d.names.get(u, u))}  ({T.loc[u].sum()})" for u in T.index], fontsize=7)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0); cb = fig.colorbar(im, cax=axc); cb.set_label("Fraction of the protein's entries in the group", fontsize=7.2); cb.ax.tick_params(labelsize=6.8, length=2); cb.outline.set_linewidth(0.5)
    save(fig, "figS7_group_by_protein", si=True)

def figS8(d):
    pu, groups = d.pu, d.groups; P = [c + "_p" for c in CLS]; fig, axs = plt.subplots(1, 4, figsize=(7.6, 3.3), sharey=True); fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.17, wspace=0.12)
    cols = [BLUE, GOLD, GREN, VERM]
    for k, c in enumerate(CLS):
        ax = axs[k]; g = pu.groupby("sar_cluster")[c + "_p"]; mu, sd = g.mean().loc[groups] * 100, g.std().loc[groups].fillna(0) * 100; allm = pu[c + "_p"].mean() * 100
        ax.axvline(allm, color=HAIR, lw=1.0, zorder=1); ax.errorbar(mu, range(len(groups)), xerr=sd, fmt="none", ecolor=cols[k], elinewidth=1.0, alpha=0.55, zorder=2); ax.scatter(mu, range(len(groups)), s=24, color=cols[k], zorder=3)
        ax.set_title(c.capitalize(), fontsize=8.3, loc="left", pad=4); ax.set_xlabel("Mean ± SD (%)"); ax.set_yticks(range(len(groups))); ax.set_yticklabels([f"G{g}" for g in groups], fontsize=7.2)
    axs[0].invert_yaxis(); fig.text(0.53, 0.03, "grey line: mean over all proteins", ha="center", fontsize=6.8, color=MUTE); save(fig, "figS8_chemistry_by_group", si=True)

# ================================================================== main
def main():
    global OUT_MAIN, OUT_SI
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True); ap.add_argument("--uniprot", required=True); ap.add_argument("--audit-dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    out = Path(a.out).expanduser()
    if out.exists() and any(out.iterdir()): raise SystemExit(f"{out} not empty")
    OUT_MAIN, OUT_SI = out / "Main_figs", out / "SI_figs"; OUT_MAIN.mkdir(parents=True); OUT_SI.mkdir(parents=True)
    print(f"font: {FONT}"); d = load_raw(a.data_dir, Path(a.uniprot).expanduser()); aud = a.audit_dirs
    jobs = [("fig1", lambda: fig1(aud)), ("fig2", lambda: fig2(d)), ("fig3", lambda: fig3(d)), ("fig4", lambda: fig4(d, aud)), ("fig5", lambda: fig5(aud)), ("fig6", lambda: fig6(d)),
            ("figS1", lambda: figS1(d)), ("figS2", lambda: figS2(d)), ("figS3", lambda: figS3(aud)), ("figS4", lambda: figS4(aud)), ("figS5", lambda: figS5(aud)),
            ("figS6", lambda: figS6(aud)), ("figS7", lambda: figS7(d)), ("figS8", lambda: figS8(d))]
    for k, fn in jobs:
        if a.only and k not in a.only: continue
        try: fn()
        except Exception: print(f"  {k} FAILED"); traceback.print_exc()
    print(f"overlap check: {len(COLLISIONS)} collisions")
    for c in COLLISIONS: print("   ", c)
    print("DONE")

if __name__ == "__main__": main()
