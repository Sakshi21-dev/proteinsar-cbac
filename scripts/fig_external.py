#!/usr/bin/env python3
"""
Figure: every AUC-scale result in the paper on one axis, so the leaky estimates, the
no-feature baselines and the external test can be read against each other directly.
All values are constants from the analyses; see reproduce_v4.py and the JSON outputs.
Usage: python3 fig_external.py [OUTDIR]
"""
import sys, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import setup, BLUE, VERM, ORANGE, INK, MUTE
setup()
OUT = sys.argv[1] if len(sys.argv) > 1 else "."

#        label                                   value   lo     hi    colour      model?
rows = [
    ("Random CV, spectral",                      0.927,  None,  None, ORANGE, True),
    ("Random CV, ESM-2",                         0.935,  None,  None, ORANGE, True),
    ("Cluster identity, no features",            0.896,  None,  None, MUTE,  False),
    ("Grouped CV, spectral",                     0.453, 0.294, 0.610, BLUE,  True),
    ("Grouped CV, ESM-2",                        0.623, 0.338, 0.810, BLUE,  True),
    ("External, spectral model",                 0.512, 0.477, 0.547, VERM,  True),
    ("External, sequence length only",           0.539,  None,  None, MUTE,  False),
]
rows = rows[::-1]

fig, ax = plt.subplots(figsize=(6.6, 3.05))
ypos = range(len(rows))
for i, (lab, v, lo, hi, c, is_model) in zip(ypos, rows):
    ax.barh(i, v, height=0.62, color=c, edgecolor="white", linewidth=0.8,
            alpha=1.0 if is_model else 0.55,
            hatch=None if is_model else "///")
    if lo is not None:
        ax.plot([lo, hi], [i, i], color=INK, lw=1.1, solid_capstyle="butt", zorder=4)
        for b in (lo, hi):
            ax.plot([b, b], [i - .11, i + .11], color=INK, lw=1.1, zorder=4)
    xt = max(v, hi or 0) + 0.012
    ax.text(xt, i, f"{v:.3f}", va="center", ha="left", fontsize=8, color=INK)

ax.axvline(0.5, color=INK, lw=0.9, ls=(0, (4, 2.5)), zorder=1)
ax.text(0.5, len(rows) - 0.32, " chance", fontsize=7.8, color=MUTE,
        va="bottom", ha="left")

ax.set_yticks(list(ypos)); ax.set_yticklabels([r[0] for r in rows])
ax.set_xlim(0.30, 1.03); ax.set_ylim(-0.62, len(rows) - 0.28)
ax.set_xlabel("AUC")
ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

handles = [plt.Rectangle((0, 0), 1, 1, color=ORANGE),
           plt.Rectangle((0, 0), 1, 1, color=BLUE),
           plt.Rectangle((0, 0), 1, 1, color=VERM),
           plt.Rectangle((0, 0), 1, 1, color=MUTE, alpha=0.55, hatch="///")]
ax.legend(handles,
          ["Random split (leaky)", "30% grouped split", "External proteome",
           "No model"],
          loc="lower right", bbox_to_anchor=(1.005, -0.03), ncol=2,
          handlelength=1.1, handleheight=0.9, columnspacing=1.1, labelspacing=0.35)

for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_external.{ext}"))
print("wrote fig_external.pdf / .png to", OUT)
