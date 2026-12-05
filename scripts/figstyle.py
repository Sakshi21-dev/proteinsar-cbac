"""Shared figure style for all main and supplementary figures.
TeX Gyre Pagella (Palatino-metric), Okabe-Ito colourblind-safe palette.
Every figure is written as SVG (editable vector), PDF (for LaTeX) and PNG (preview).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt

BLUE="#0072B2"; VERM="#D55E00"; GREEN="#009E73"; ORANGE="#E69F00"
PURPLE="#CC79A7"; SKY="#56B4E9"; YELLOW="#F0E442"
INK="#1a1a1a"; MUTE="#6b6b6b"; GRID="#d9d9d9"; PALE="#f2f2f2"

# fixed categorical order -- never cycled, never reassigned per figure
ORDER = [BLUE, ORANGE, GREEN, VERM, PURPLE, SKY, YELLOW]

def setup():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["TeX Gyre Pagella", "Palatino Linotype", "Palatino",
                       "URW Palladio L", "DejaVu Serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "TeX Gyre Pagella",
        "mathtext.it": "TeX Gyre Pagella:italic",
        "mathtext.bf": "TeX Gyre Pagella:bold",
        "mathtext.cal": "TeX Gyre Pagella:italic",
        "mathtext.sf": "TeX Gyre Pagella",
        "mathtext.tt": "DejaVu Sans Mono",
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.edgecolor": MUTE, "axes.linewidth": 0.6, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": MUTE, "ytick.color": MUTE,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.5,
        "legend.frameon": False,
        "figure.dpi": 150, "savefig.dpi": 600,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "path",   # text as outlines: renders identically everywhere
    })

def panel(ax, letter, dx=-0.085, dy=1.045):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", va="top", ha="left", color=INK)

OUT = os.environ.get("FIGOUT", "figures")

def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print(f"  {name}.svg / .pdf / .png")
