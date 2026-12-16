#!/usr/bin/env python3
"""CCF-Figure house style -- 'muted editorial'.
A restrained, professional, colorblind-separable palette + helpers, shared by
every figure in a paper so the whole deck reads as one designed system.

Usage:
    import ccf_style as S
    S.apply()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot(x, y, color=S.TEAL)
    S.despine(ax)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ---- palette (muted, deep, grayscale-separable) ----
INK   = "#23222B"   # text, spines
TEAL  = "#2E6E8E"   # primary series
CLAY  = "#C2674F"   # accent / contrast ("worse" / baseline-bad)
SAGE  = "#5C9A77"   # positive / concrete / "fixed"
PLUM  = "#7D6A9C"   # third series
GOLD  = "#D2A35C"   # highlight / callout
GREY  = "#9A949E"   # secondary / baseline
MIST  = "#D9D5DE"   # muted fill (connector bars, error bands)
GRID  = "#EAE8EE"   # gridlines
PAPER = "#FBFAFC"   # near-white panel

SERIES = [TEAL, CLAY, SAGE, PLUM, GOLD, GREY]

# single-hue sequential map for heatmaps (light -> deep teal); avoids rainbow
SEQ = LinearSegmentedColormap.from_list(
    "ccf_seq", ["#F4F2F0", "#BBD0D4", "#5E97A3", "#23566A", "#143341"])

def apply():
    """Set rcParams for the whole deck. Call once at the top of each figure script."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "DejaVu Sans",   # swap for a Times/Helvetica clone to match body text
        "font.size": 11.5,
        "axes.edgecolor": "#B9B5BE",
        "axes.linewidth": 0.9,
        "axes.titlesize": 12.5,
        "axes.titleweight": "semibold",
        "axes.titlecolor": INK,
        "axes.labelsize": 11.5,
        "axes.labelcolor": INK,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "xtick.color": INK, "ytick.color": INK,
        "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
        "text.color": INK,
        "legend.frameon": False,
        "legend.fontsize": 10.5,
        "figure.dpi": 150,
    })

def despine(ax, left=True, bottom=True, grid_axis="y"):
    """Editorial spines: drop top/right, keep a light baseline; faint single-axis grid.
    grid_axis="y" for bar/scatter where the value axis is y; "x" for horizontal bars;
    "both" for scatter plots where both axes carry meaning."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if not left:   ax.spines["left"].set_visible(False)
    if not bottom: ax.spines["bottom"].set_visible(False)
    if grid_axis == "both":
        ax.grid(True, color=GRID, linewidth=1.0)
    else:
        ax.grid(axis=grid_axis, color=GRID, linewidth=1.0)
        ax.grid(axis=("x" if grid_axis == "y" else "y"), visible=False)
    ax.tick_params(length=0)

def bar_value_labels(ax, bars, fmt="{:.2f}", dy=0.012, fs=8.5, color=INK):
    """Label each bar with its value just above the top."""
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h),
                ha="center", va="bottom", fontsize=fs, color=color)

def callout(ax, xy, text, xytext, color=GOLD, fs=8.5):
    """A short curved-arrow annotation pointing at xy from xytext. Use to put the
    takeaway ON the figure instead of only in the caption."""
    ax.annotate(text, xy=xy, xytext=xytext, fontsize=fs, color=color, ha="center",
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4,
                                connectionstyle="arc3,rad=-0.2"))

def panel_tag(ax, tag, x=-0.02, y=1.06):
    """Bold (A)/(B)/(C) tag at the top-left of a multi-panel subplot."""
    ax.text(x, y, tag, transform=ax.transAxes, fontsize=12, fontweight="bold",
            color=INK, ha="right", va="bottom")

if __name__ == "__main__":
    apply()
    print("CCF-Figure palette:", SERIES)
    print("ok")
