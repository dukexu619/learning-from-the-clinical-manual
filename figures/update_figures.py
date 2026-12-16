"""Refresh the affected panels using the original Nature Communications figure styles."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_nc_figs as original


def main():
    results = json.loads((HERE.parent / "results/bench4/summary4.json").read_text(encoding="utf-8"))

    def save(figure, name):
        if name == "fig2_main":
            # The original figure capped Medical-Abstracts at 100%.
            ratio_label, = (text for text in figure.axes[0].texts if text.get_text() == "100%")
            med = original.D.EARLIER["medabs"]
            ratio_label.set_text(f"{100 * med['student'] / med['sup']:.0f}%")
        elif name == "fig4_manual":
            # Reuse the teacher ladder and budget curves. Replace the middle student panel.
            ax = figure.axes[3]
            ax.clear()
            keys = ("eeg", "eog", "full")
            raw = [results["sleep"][key]["mean"] for key in keys]
            smooth = [results["sleep"][key + "_smooth"]["mean"] for key in keys]
            x = range(len(keys))
            ax.plot(x, raw, marker="o", color=original.ZL, label="unsmoothed", zorder=3)
            ax.plot(x, smooth, marker="s", mfc="white", ls="--", color=original.S.PLUM,
                    label="smoothed", zorder=4)
            for position, score in zip(x, raw):
                ax.annotate(f"{score:.3f}", (position, score), xytext=(0, -8),
                            textcoords="offset points", ha="center", va="top",
                            color=original.ZL, fontsize=5.6)
            ax.set(xticks=x, xticklabels=["EEG", "+ EOG", "+ EMG"],
                   xlim=(-0.25, 2.25), ylim=(0.20, 0.46), ylabel="EEG-only student κ")
            ax.legend(loc="upper left", handlelength=1.5, fontsize=5.2)
            original.S.despine(ax)
            original.tag(ax, "c", x=-0.38)
        elif name == "fig6_external":
            # Add the target-only route (student trained on local teacher labels alone).
            loc = lambda key: results[key + " external"]["local_zl"]["mean"]
            pts = [(figure.axes[0], [1], [loc("chapman")]),
                   (figure.axes[1], [1, 2], [loc("messidor"), loc("idrid")]),
                   (figure.axes[2], [1], [loc("isic")])]
            for ax, xs, ys in pts:
                ax.scatter([x + 0.12 for x in xs], ys, marker="^", s=20, facecolor="white", edgecolor=original.ADD,
                           linewidth=0.9, zorder=5, label="target-only pseudo-labels")
            ax = figure.axes[1]
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=5.6)
        figure.savefig(HERE / "figs_nc" / (name + ".pdf"), bbox_inches="tight")
        original.plt.close(figure)

    original.save = save
    original.fig2()
    original.fig4()
    original.fig6()


if __name__ == "__main__":
    main()
