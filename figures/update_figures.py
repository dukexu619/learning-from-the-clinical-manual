"""Refresh the affected panels using the original Nature Communications figure styles."""
import json
import numpy as np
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

        if name == "fig2_main":
            ax = figure.axes[1]                                   # panel c, clinical endpoints
            ax.text(0.6, 1.62, "zero-label sens/spec 0.99/0.80\nsupervised sens/spec 0.90/0.97",
                    fontsize=5.0, color=original.S.GREY, va="top", ha="left", linespacing=1.15)
        if name == "fig4_manual":
            ax = figure.axes[3]                                   # panel c, EEG-only students
            k4 = results["sleep"]["student_4ch"]["mean"]
            ax.scatter([2.18], [k4], marker="D", s=16, color=original.SUP, zorder=5,
                       label="student given all channels")
            ax.legend(loc="upper left", handlelength=1.5, fontsize=5.0)

        if name == "fig4_manual":
            S, D = original.S, original.D
            ax = figure.axes[0]; pos = ax.get_position(); ax.remove()
            short = ["v1 scope", "+ BBB", "+ axis", "+ Q", "+ T inv.", "+ QTc", "+ voltage", "+ strain", "+ sex/\nage"]
            cls = ["NORM", "MI", "STTC", "CD", "HYP"]
            M = np.array([d["pc"] for d in D.DOSE]).T                # classes x steps
            mac = [d["macro"] for d in D.DOSE]
            top = figure.add_axes([pos.x0, pos.y0 + pos.height * 0.66, pos.width * 0.86, pos.height * 0.34])
            top.plot(range(len(mac)), mac, color=original.ZL, lw=1.6, marker="o", ms=3.2)
            for i, v in enumerate(mac):
                top.text(i, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=5.0, color=original.ZL)
            d0, lo, hi = D.DOSE_CI
            top.text(1.0, 1.08, f"full manual − v1 scope: +{d0:.3f} [{lo:+.3f}, {hi:+.3f}]", transform=top.transAxes,
                     ha="right", fontsize=5.6, color=original.ZL)
            top.set_xlim(-0.5, len(mac) - 0.5); top.set_ylim(0.27, 0.47); top.set_xticks([]); top.set_yticks([0.3, 0.4])
            top.set_ylabel("macro-F1", fontsize=5.8)
            top.set_title("criterion groups added cumulatively", loc="left", fontsize=6.3, fontweight="normal")
            S.despine(top); original.tag(top, "a", x=-0.12, y=1.0)
            hm = figure.add_axes([pos.x0, pos.y0, pos.width * 0.86, pos.height * 0.60])
            im = hm.imshow(M, aspect="auto", cmap=S.SEQ, vmin=0, vmax=0.75)
            for r in range(M.shape[0]):
                for c in range(M.shape[1]):
                    hm.text(c, r, f"{M[r, c]:.2f}", ha="center", va="center", fontsize=4.8,
                            color="white" if M[r, c] > 0.45 else S.INK)
            hm.set_yticks(range(5)); hm.set_yticklabels(cls, fontsize=5.8)
            hm.set_xticks(range(len(short))); hm.set_xticklabels(short, fontsize=5.6)
            for sp in hm.spines.values(): sp.set_visible(False)
            hm.tick_params(length=0); hm.grid(False)
            cax = figure.add_axes([pos.x0 + pos.width * 0.88, pos.y0, pos.width * 0.018, pos.height * 0.60])
            cb = figure.colorbar(im, cax=cax); cb.set_label("class F1", fontsize=5.6); cb.ax.tick_params(labelsize=5.2, length=2)
            cb.outline.set_visible(False)
        if name in ("fig3_perception", "fig5_rare"):
            extra = 2.3 if name == "fig3_perception" else 3.0
            w0, h0 = figure.get_size_inches(); h1 = h0 + extra
            for a in figure.axes:
                p = a.get_position()
                a.set_position([p.x0, (p.y0 * h0 + extra) / h1, p.width, p.height * h0 / h1])
            figure.set_size_inches(w0, h1)
            fr = lambda inch: inch / h1
        if name == "fig3_perception":
            S = original.S
            for j, (t, metric, lab) in enumerate([("dr", "QWK", "Retinopathy (APTOS)"), ("skin", "macro-F1", "Dermoscopy (HAM10000)")]):
                r = results[t]
                ax = figure.add_axes([0.08 + 0.30 * j, fr(0.42), 0.20, fr(1.45)])
                for k, (arm, col, mk, nm) in enumerate([("manual", original.ZL, "o", "complete criteria"),
                                                        ("names", S.GREY, "s", "class names only")]):
                    Tv = r[arm + "_T"].get("mean", r[arm + "_T"].get("qwk", r[arm + "_T"].get("macro_f1")))
                    Sm, Ssd = r[arm + "_S"]["mean"], r[arm + "_S"]["sd"]
                    xs = [0 + (k - 0.5) * 0.12, 1 + (k - 0.5) * 0.12]
                    ax.plot(xs, [Tv, Sm], color=col, lw=1.0, marker=mk, ms=3.6, label=nm, zorder=3)
                    ax.errorbar(xs[1], Sm, yerr=Ssd, color=col, lw=0.8, capsize=1.5, zorder=2)
                    ax.text(xs[1] + (0.08 if k else -0.08), Sm, f"{Sm:.3f}", fontsize=5.2, color=col,
                            ha="left" if k else "right", va="center")
                d = r["manual_S minus names_S"]; lo, hi = d["ci95"]
                ax.set_title(f"{lab}\nstudent Δ {d['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}]", loc="left",
                             fontsize=5.8, fontweight="normal")
                ax.set_xticks([0, 1]); ax.set_xticklabels(["teacher", "student"]); ax.set_xlim(-0.4, 1.55)
                ax.set_ylabel(f"{metric} (test)")
                S.despine(ax)
                if j == 0:
                    original.tag(ax, "c", x=-0.42, y=1.18)
                    ax.legend(loc="lower left", bbox_to_anchor=(2.85, 0.15), fontsize=5.4, frameon=False,
                              title="teacher prompt", title_fontsize=5.4)
        if name == "fig5_rare":
            S = original.S; D = original.D
            ax = figure.add_axes([0.10, fr(0.42), 0.30, fr(1.85)])
            meas = {"STACH", "SBRAD", "1AVB", "CRBBB", "RBBB", "PVC", "LVH"}
            pts = []
            for c in ["1AVB", "WPW", "CLBBB", "CRBBB", "LAFB", "LVH", "LMI", "ILMI"]:
                pts.append(("PTB-XL", c, D.rare_ptbxl(c)["k10"][0], D.rare_ptbxl(c, "physioomni")["k10"][0]))
            for c in ["AFIB", "SBRAD", "STACH", "PVC"]:
                pts.append(("PTB-XL", c, D.rare3("ptbxl_rhythm", c)["k10"][0], D.rare3("ptbxl_rhythm", c, "physioomni")["k10"][0]))
            for c in ["1AVB", "RBBB", "LVH", "WPW", "AFIB", "SBRAD", "STACH", "PVC"]:
                pts.append(("Chapman", c, D.rare3("chapman", c)["k10"][0], D.rare3("chapman", c, "physioomni")["k10"][0]))
            ax.plot([0.45, 1.0], [0.45, 1.0], color=S.GREY, lw=0.6, ls=":")
            for site, c, xm, yp in pts:
                col = original.ZL if c in meas else S.CLAY
                ax.scatter(xm, yp, s=16, marker="o" if site == "PTB-XL" else "s", color=col, alpha=0.9, zorder=3,
                           edgecolor="white", linewidth=0.4)
                if yp > xm or c in ("AFIB",) and site == "PTB-XL" or c == "STACH" and site == "PTB-XL":
                    ax.annotate(c, (xm, yp), xytext=(3, 2), textcoords="offset points", fontsize=5.0, color=col)
            ax.set_xlim(0.45, 1.0); ax.set_ylim(0.45, 1.0)
            ax.set_xlabel("manual features (balanced accuracy, k = 10)")
            ax.set_ylabel("PhysioOmni features")
            ax.set_title("Few-shot classifiers on two representations", loc="left", fontsize=6.0, fontweight="normal")
            S.despine(ax); original.tag(ax, "c", x=-0.28, y=1.04)
            from matplotlib.lines import Line2D
            h = [Line2D([], [], marker="o", ls="", color=original.ZL, ms=4, label="criterion = one measurement"),
                 Line2D([], [], marker="o", ls="", color=S.CLAY, ms=4, label="criterion = morphology"),
                 Line2D([], [], marker="o", ls="", color=S.GREY, ms=4, label="PTB-XL"),
                 Line2D([], [], marker="s", ls="", color=S.GREY, ms=4, label="Chapman/Ningbo")]
            ax.legend(handles=h, loc="lower left", bbox_to_anchor=(1.08, 0.25), fontsize=5.4, frameon=False)
            below = sum(yp < xm for _, _, xm, yp in pts)
            ax.text(1.12, 0.12, f"{below} of {len(pts)} code–cohort pairs below the diagonal\n(manual features better)",
                    transform=ax.transAxes, fontsize=5.4, color=S.INK)
        for out in (HERE / "figs_nc",):
            out.mkdir(exist_ok=True)
            figure.savefig(out / (name + ".pdf"), bbox_inches="tight")
        figure.savefig(HERE / "figs_nc" / (name + ".png"), dpi=200, bbox_inches="tight")
        original.plt.close(figure)

    original.save = save
    original.fig2()
    original.fig4()
    original.fig6()
    original.fig3()
    original.fig5()
    f7 = fig7(results)
    save(f7, "fig7_interventions")


def fig7(results):
    """Summary of the interventions on what the teacher can perceive (differences on each task's own metric)."""
    S, D = original.S, original.D
    sl, dr, sk = results["sleep"], results["dr"], results["skin"]
    E = {e["teacher"]: e for e in D.ECG_READ}
    R = D.EARLIER["dr_resolution"]
    ci = lambda d: (d["delta"], tuple(d["ci95"]))
    flip = lambda d: (-d["delta"], (-d["ci95"][1], -d["ci95"][0]))
    rows = [
        ("What the teacher sees", None),
        ("Retinal image 64 → 768 px", (R[768] - R[64], None, "QWK")),
        ("Newer vision–language model, retinopathy", (D.teacher("dr", "qwen3vl") - D.teacher("dr", "vlm72b"), None, "QWK")),
        ("Newer vision–language model, dermoscopy", (D.teacher("skin", "qwen3vl") - D.teacher("skin", "vlm72b"), None, "macro-F1")),
        ("ECG chart image → measured criteria", (E["rule v2"]["macro"] - E["qwen3vl (VLM)"]["macro"], None, "macro-F1")),
        ("Stronger language model, 7 verbalised ECG features", (E["qwen3vl (LLM)"]["macro"] - 0.233, None, "macro-F1")),
        ("How much of the ECG manual is executable", None),
        ("Original criterion scope → full manual", (D.DOSE_CI[0], (D.DOSE_CI[1], D.DOSE_CI[2]), "macro-F1")),
        ("Original rule → full executable rule", (*ci(results["PTB-XL"]["all rule minus all legacy"]), "macro-F1")),
        ("Signals the AASM manual names", None),
        ("Sleep teacher + EOG", (*D.within_rule("+ EOG (eye movements)"), "κ")),
        ("Sleep teacher + EOG + chin EMG", (*D.within_rule("+ EOG + chin EMG"), "κ")),
        ("EEG-only student, teacher + EOG", (*ci(sl["eog minus eeg"]), "κ")),
        ("EEG-only student, teacher + EOG + chin EMG", (*ci(sl["full minus eeg"]), "κ")),
        ("Student also given EOG + EMG at inference", (*flip(sl["full minus student_4ch"]), "κ")),
        ("What the teacher is told (criteria vs class names)", None),
        ("Retinopathy teacher", (*ci(dr["manual_T minus names_T"]), "QWK")),
        ("Retinopathy student", (*ci(dr["manual_S minus names_S"]), "QWK")),
        ("Dermoscopy teacher", (*ci(sk["manual_T minus names_T"]), "macro-F1")),
        ("Dermoscopy student", (*ci(sk["manual_S minus names_S"]), "macro-F1")),
    ]
    fig = original.plt.figure(figsize=(original.W * 0.72, 4.6))
    ax = fig.add_axes([0.47, 0.08, 0.36, 0.88])
    y = len(rows); ticks, labels = [], []
    for name, v in rows:
        y -= 1
        if v is None:
            ax.text(-1.27, y - 0.05, name, transform=ax.get_yaxis_transform(), ha="left", fontsize=6.2,
                    fontweight="bold", color=S.INK, va="center")
            continue
        d, c, metric = v
        ticks.append(y); labels.append(name)
        col = original.ZL if (c is None or c[0] > 0 or c[1] < 0) and d > 0 else (S.CLAY if c is not None and c[1] < 0 else S.GREY)
        if c is not None:
            ax.plot(c, [y, y], color=col, lw=1.3, solid_capstyle="round", zorder=2)
            ax.scatter(d, y, s=22, color=col, zorder=3)
            txt = f"{d:+.3f} [{c[0]:+.3f}, {c[1]:+.3f}]"
        else:
            ax.scatter(d, y, s=24, marker="D", facecolor="white", edgecolor=col, lw=1.0, zorder=3)
            txt = f"{d:+.3f}"
        ax.text(1.02, y, txt, transform=ax.get_yaxis_transform(), fontsize=5.4, va="center", color=S.INK)
        ax.text(1.50, y, metric, transform=ax.get_yaxis_transform(), fontsize=5.4, va="center", color=S.GREY)
    ax.axvline(0, color=S.INK, lw=0.6)
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=5.9)
    ax.set_ylim(-0.7, len(rows) - 0.3); ax.set_xlim(-0.08, 0.36)
    ax.set_xlabel("difference in task metric (higher = better)")
    ax.text(1.02, len(rows) - 0.6, "Δ [95% CI]", transform=ax.get_yaxis_transform(), fontsize=5.4, color=S.GREY)
    ax.text(1.50, len(rows) - 0.6, "metric", transform=ax.get_yaxis_transform(), fontsize=5.4, color=S.GREY)
    S.despine(ax, grid_axis="x")
    return fig


if __name__ == "__main__":
    main()
