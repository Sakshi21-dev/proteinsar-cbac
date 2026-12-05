"""Shared journal figure style: TeX Gyre Pagella (Palatino), Okabe-Ito palette."""
import matplotlib as mpl, matplotlib.pyplot as plt
BLUE="#0072B2"; VERM="#D55E00"; GREEN="#009E73"; ORANGE="#E69F00"
PURPLE="#CC79A7"; SKY="#56B4E9"; INK="#1a1a1a"; MUTE="#6b6b6b"; GRID="#d9d9d9"
def setup():
    mpl.rcParams.update({
        "font.family":"serif",
        "font.serif":["TeX Gyre Pagella","Palatino Linotype","Palatino","URW Palladio L","DejaVu Serif"],
        "mathtext.fontset":"custom",
        "mathtext.rm":"TeX Gyre Pagella","mathtext.it":"TeX Gyre Pagella:italic",
        "font.size":8.5,"axes.titlesize":9.5,"axes.labelsize":8.5,
        "xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":8,
        "axes.edgecolor":MUTE,"axes.linewidth":0.6,"axes.labelcolor":INK,
        "text.color":INK,"xtick.color":MUTE,"ytick.color":MUTE,
        "xtick.major.width":0.6,"ytick.major.width":0.6,
        "xtick.major.size":2.5,"ytick.major.size":2.5,
        "axes.spines.top":False,"axes.spines.right":False,
        "axes.grid":False,"grid.color":GRID,"grid.linewidth":0.5,
        "legend.frameon":False,"figure.dpi":150,"savefig.dpi":600,
        "savefig.bbox":"tight","savefig.pad_inches":0.02,
        "pdf.fonttype":42,"ps.fonttype":42,
    })
def panel(ax, letter, dx=-0.085, dy=1.045):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", va="top", ha="left", color=INK)
def save(fig, name):
    for ext in ("pdf","png"):
        fig.savefig(f"/home/claude/figs/out/{name}.{ext}")
    plt.close(fig); print(f"  wrote {name}.pdf / .png")
