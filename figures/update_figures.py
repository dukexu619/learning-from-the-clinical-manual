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
        if name == "fig5_rare":                                  # PTB-XL panel -> Supplementary Fig. 1
            for a in figure.axes[1:]:
                a.remove()
            ax = figure.axes[0]; p = ax.get_position()
            ax.set_position([p.x0 + 0.08, p.y0, 0.62, p.height]); figure.set_size_inches(original.W * 0.75, 3.6)
            for t_ in ax.texts:
                if t_.get_text() == "a":
                    t_.set_visible(False)
            name = "supp_fig1_ptbxl_rare"
            for out in (HERE / "figs_nc",):
                figure.savefig(out / (name + ".pdf"), bbox_inches="tight")
            figure.savefig(HERE / "figs_nc" / (name + ".png"), dpi=200, bbox_inches="tight")
            original.plt.close(figure)
            return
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
        if name in ("fig3_perception", "fig5_rare", "fig4_manual"):
            extra = {"fig3_perception": 2.3, "fig5_rare": 3.0, "fig4_manual": 1.85}[name]
            w0, h0 = figure.get_size_inches(); h1 = h0 + extra
            for a in figure.axes:
                p = a.get_position()
                a.set_position([p.x0, (p.y0 * h0 + extra) / h1, p.width, p.height * h0 / h1])
            figure.set_size_inches(w0, h1)
            fr = lambda inch: inch / h1

        if name == "fig3_perception":
            S = original.S
            wv = np.load("/tmp/ecg00005.npy")                       # (5000, 12) mV, 500 Hz, band-passed
            ax = figure.add_axes([0.655, fr(0.42), 0.17, fr(1.62)])
            order = [["I", "AVR", "V1", "V4"], ["II", "AVL", "V2", "V5"], ["III", "AVF", "V3", "V6"]]
            names = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
            for gx in np.arange(0, 10.01, 0.2):
                ax.axvline(gx, color="#F2B8B8", lw=0.25, zorder=0)
            for gy in np.arange(-0.5, 4.51, 0.5):
                ax.axhline(gy, color="#F2B8B8", lw=0.25, zorder=0)
            seg = 1250
            for r, row in enumerate(order):
                base = 3.6 - r * 1.0
                for c, lead in enumerate(row):
                    y = wv[c * seg:(c + 1) * seg, names.index(lead)]
                    ax.plot(np.arange(seg) / 500 + c * 2.5, y * 0.45 + base, color=S.INK, lw=0.3)
                    ax.text(c * 2.5 + 0.08, base + 0.32, lead.replace("AV", "aV"), fontsize=3.8, color=S.INK)
            ax.plot(np.arange(5000) / 500, wv[:, 1] * 0.45 + 0.4, color=S.INK, lw=0.3)
            ax.set_xlim(0, 10); ax.set_ylim(-0.3, 4.3); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values(): sp.set_color("#E3A1A1"); sp.set_linewidth(0.4)
            ax.set_title("input to the vision–language model", loc="left", fontsize=5.6, fontweight="normal")
            original.tag(ax, "d", x=-0.12, y=1.10)
            B = np.load("/tmp/beat2.npz"); fs = int(B["fs"]); on, off, pr = int(B["on"]), int(B["off"]), float(B["pr"])
            a0, b0 = on - int(0.30 * fs), off + int(0.36 * fs); beat = B["ii"][a0:b0]
            tms = (np.arange(len(beat)) - (on - a0)) * 1000 / fs
            ax2 = figure.add_axes([0.855, fr(0.42), 0.13, fr(1.62)])
            ax2.plot(tms, beat, color=S.INK, lw=0.8)
            lo = beat.min() - 0.12
            for x0, x1, lab, yy in [(-pr, 0, f"PR {pr:.0f} ms", lo), (0, (off - on) * 1000 / fs, f"QRS {(off - on) * 1000 / fs:.0f} ms", lo - 0.14)]:
                ax2.plot([x0, x1], [yy, yy], color=original.ZL, lw=0.8)
                ax2.plot([x0, x0], [yy - 0.03, yy + 0.03], color=original.ZL, lw=0.6)
                ax2.plot([x1, x1], [yy - 0.03, yy + 0.03], color=original.ZL, lw=0.6)
                ax2.text(x1 + 12, yy, lab, fontsize=4.8, color=original.ZL, va="center")
            jx = (off - on) * 1000 / fs
            ax2.scatter([jx], [beat[off - a0]], s=14, facecolor="none", edgecolor=original.ZL, lw=0.6, zorder=4)
            jy = beat[off - a0]
            ax2.annotate("J point", xy=(jx, jy), xytext=(jx + 150, jy + 0.55), fontsize=4.8, color=original.ZL,
                         arrowprops=dict(arrowstyle="-", color=original.ZL, lw=0.5))
            ax2.set_xlabel("ms from QRS onset", fontsize=5.4); ax2.set_yticks([]); ax2.tick_params(labelsize=5.0)
            ax2.set_ylim(lo - 0.3, beat.max() + 0.1)
            for k in ("left", "top", "right"): ax2.spines[k].set_visible(False)
            ax2.grid(False)
            ax2.set_title("measured by the rule (lead II median beat)", loc="left", fontsize=5.6, fontweight="normal")
        if name == "fig4_manual":
            S = original.S
            E = np.load("/tmp/sedf_epochs2.npz")
            rows_ = [("EEG (Fpz–Cz)", 0, S.INK), ("EOG", 1, original.ZL)]
            cols_ = [("N2", "n2"), ("REM", "rem")]
            hrow = 0.62
            for j, (stg, key) in enumerate(cols_):
                for i, (lab, ch, col) in enumerate(rows_):
                    ax = figure.add_axes([0.10 + j * 0.45, fr(0.30 + (1 - i) * hrow), 0.40, fr(hrow * 0.88)])
                    sig = E[key][ch] * 1e6
                    both = np.concatenate([E["n2"][ch], E["rem"][ch]]) * 1e6
                    lim = np.percentile(np.abs(both), 99.5) * 1.1
                    ax.plot(np.arange(len(sig)) / 100, sig, color=col, lw=0.35)
                    ax.set_ylim(-lim if ch < 2 else -lim, lim); ax.set_xlim(0, 30)
                    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                    for sp in ax.spines.values(): sp.set_visible(False)
                    if j == 0:
                        ax.text(-0.01, 0.5, lab, transform=ax.transAxes, ha="right", va="center", fontsize=5.6, color=col)
                    if i == 0:
                        ax.set_title(f"{stg} (reference stage), 30 s", loc="left", fontsize=6.0, fontweight="normal")
                        if j == 0:
                            original.tag(ax, "d", x=-0.2, y=1.25)
                    if i == 1 and j == 1:
                        ax.plot([25, 30], [-lim * 0.9] * 2, color=S.INK, lw=0.8)
                        ax.text(27.5, -lim * 0.9 - lim * 0.15, "5 s", ha="center", va="top", fontsize=5.0)
            figure.text(0.10, fr(0.06), "Example epochs from a Sleep-EDF recording; each row uses one amplitude scale across N2 and REM. "
                        "Rapid eye movements appear in the EOG, not in the EEG.", fontsize=5.0, color=S.GREY)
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
                    ax.legend(loc="upper left", fontsize=5.2, frameon=False,
                              title="teacher prompt", title_fontsize=5.2)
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
    original.fig3()
    original.fig5()
    f7 = fig7(results)
    save(f7, "fig6_interventions")
    save(fig5_transfer(results), "fig5_transfer")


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
        ("Eye and muscle signals (sleep)", None),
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
    y = len(rows); ticks, labels = [], []; band = 0; gstart = None
    for name, v in rows:
        y -= 1
        if v is None:
            if gstart is not None and band % 2 == 1:
                ax.axhspan(y + 0.5, gstart + 0.5, color="#F4F4F6", zorder=0, lw=0)
            band += 1; gstart = y
            ax.text(-1.27, y - 0.05, name, transform=ax.get_yaxis_transform(), ha="left", fontsize=6.2,
                    fontweight="bold", color=S.INK, va="center")
            continue
        d, c, metric = v
        ticks.append(y); labels.append(name)
        col = original.ZL if (c is None or c[0] > 0 or c[1] < 0) and d > 0 else (S.CLAY if c is not None and c[1] < 0 else S.GREY)
        if c is not None and not (c[0] > 0 or c[1] < 0):
            col = S.GREY
        if c is not None:
            ax.barh(y, d, height=0.56, color=col, alpha=0.9, zorder=2)
            ax.plot(c, [y, y], color=S.INK, lw=0.7, zorder=3)
            for e in c:
                ax.plot([e, e], [y - 0.13, y + 0.13], color=S.INK, lw=0.7, zorder=3)
            txt = f"{d:+.3f} [{c[0]:+.3f}, {c[1]:+.3f}]"
        else:
            ax.barh(y, d, height=0.56, facecolor="white", edgecolor=col, hatch="//////", lw=0.6, zorder=2)
            txt = f"{d:+.3f}"
        ax.text(1.02, y, txt, transform=ax.get_yaxis_transform(), fontsize=5.4, va="center", color=S.INK)
        ax.text(1.50, y, metric, transform=ax.get_yaxis_transform(), fontsize=5.4, va="center", color=S.GREY)
    if band % 2 == 1:
        ax.axhspan(-0.7, gstart + 0.5, color="#F4F4F6", zorder=0, lw=0)
    ax.axvline(0, color=S.INK, lw=0.6)
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=5.9)
    ax.set_ylim(-0.7, len(rows) - 0.3); ax.set_xlim(-0.08, 0.36)
    ax.set_xlabel("difference in task metric (higher = better)")
    ax.text(1.02, len(rows) - 0.6, "Δ [95% CI]", transform=ax.get_yaxis_transform(), fontsize=5.4, color=S.GREY)
    ax.text(1.50, len(rows) - 0.6, "metric", transform=ax.get_yaxis_transform(), fontsize=5.4, color=S.GREY)
    S.despine(ax, grid_axis="x")
    return fig


def fig5_transfer(results):
    """Fig. 5: what transfers - explicit criteria (a), measured vs learned representations (b), learned students (c)."""
    S, D, plt = original.S, original.D, original.plt
    ZL, SUP, ADD, ALT = original.ZL, original.SUP, original.ADD, original.ALT
    fig = plt.figure(figsize=(original.W, 5.6))
    # ---- a: Chapman rules
    ax = fig.add_axes([0.17, 0.585, 0.40, 0.375])
    codes = [("SBRAD", "sinus bradycardia"), ("STACH", "sinus tachycardia"), ("1AVB", "1st-degree AV block"),
             ("LVH", "LV hypertrophy"), ("RBBB", "RBBB"), ("PVC", "premature ventricular\ncomplexes"),
             ("AFIB", "atrial fibrillation"), ("WPW", "WPW (n=30)")]
    y = np.arange(len(codes))[::-1]
    for yi, (c, n) in zip(y, codes):
        r = D.rare3("chapman", c)
        ax.plot([min(r["rule"], r["all"], r["transfer"]), max(r["rule"], r["all"], r["transfer"])], [yi, yi], color=S.MIST, lw=3, zorder=1)
        ax.scatter(r["all"], yi, marker="D", s=15, color=SUP, zorder=3, label="all local labels" if yi == y[0] else None)
        ax.scatter(r["transfer"], yi, marker="s", s=15, color=ALT, zorder=3, label="trained on PTB-XL, transferred" if yi == y[0] else None)
        ax.scatter(r["rule"], yi, s=28, color=ZL if c not in ("AFIB", "WPW") else S.CLAY, zorder=4,
                   label="zero-label rule, unchanged" if yi == y[0] else None)
        ax.text(1.005, yi, f"{r['n']:,}", va="center", fontsize=5.2, color=S.GREY, transform=ax.get_yaxis_transform())
    ax.text(1.005, len(codes) - 0.45, "test\npositives", fontsize=5.0, color=S.GREY, transform=ax.get_yaxis_transform(), va="bottom")
    ax.set_yticks(y); ax.set_yticklabels([n for _, n in codes], fontsize=5.8); ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("balanced accuracy (Chapman-Shaoxing/Ningbo, China)")
    ax.legend(loc="upper left", fontsize=5.2, bbox_to_anchor=(-0.02, -0.17), ncol=3, columnspacing=0.8, frameon=False)
    ax.set_title("Explicit criteria applied unchanged in a new country", loc="left", fontsize=6.3, fontweight="normal")
    S.despine(ax, grid_axis="x"); original.tag(ax, "a", x=-0.42, y=1.02)
    # ---- b: manual vs PhysioOmni representations
    ax = fig.add_axes([0.70, 0.585, 0.27, 0.375])
    meas = {"STACH", "SBRAD", "1AVB", "CRBBB", "RBBB", "PVC", "LVH"}
    pts = [("PTB-XL", c, D.rare_ptbxl(c)["k10"][0], D.rare_ptbxl(c, "physioomni")["k10"][0])
           for c in ["1AVB", "WPW", "CLBBB", "CRBBB", "LAFB", "LVH", "LMI", "ILMI"]]
    pts += [("PTB-XL", c, D.rare3("ptbxl_rhythm", c)["k10"][0], D.rare3("ptbxl_rhythm", c, "physioomni")["k10"][0])
            for c in ["AFIB", "SBRAD", "STACH", "PVC"]]
    pts += [("Chapman", c, D.rare3("chapman", c)["k10"][0], D.rare3("chapman", c, "physioomni")["k10"][0])
            for c in ["1AVB", "RBBB", "LVH", "WPW", "AFIB", "SBRAD", "STACH", "PVC"]]
    ax.fill_between([0.45, 1.0], [0.45, 1.0], [0.45, 0.45], color="#EEF4F7", zorder=0)
    ax.plot([0.45, 1.0], [0.45, 1.0], color=S.GREY, lw=0.6, ls=":")
    for site, c, xm, yp in pts:
        col = ZL if c in meas else S.CLAY
        ax.scatter(xm, yp, s=15, marker="o" if site == "PTB-XL" else "s", color=col, alpha=0.9, zorder=3,
                   edgecolor="white", linewidth=0.4)
        if yp > xm:
            ax.annotate(c, (xm, yp), xytext=(3, 2), textcoords="offset points", fontsize=4.9, color=col)
    below = sum(yp < xm for _, _, xm, yp in pts)
    ax.text(0.97, 0.47, f"manual features better\n({below} of {len(pts)} code–cohort pairs)", ha="right", va="bottom",
            fontsize=5.0, color=ZL)
    ax.set_xlim(0.45, 1.0); ax.set_ylim(0.45, 1.0)
    ax.set_xlabel("manual measurements (balanced accuracy)"); ax.set_ylabel("PhysioOmni embeddings")
    ax.set_title("Few-shot classifiers, k = 10 positives", loc="left", fontsize=6.3, fontweight="normal")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=ZL, ms=3.6, label="one measurement"),
         Line2D([], [], marker="o", ls="", color=S.CLAY, ms=3.6, label="morphology"),
         Line2D([], [], marker="o", ls="", color=S.GREY, ms=3.6, label="PTB-XL"),
         Line2D([], [], marker="s", ls="", color=S.GREY, ms=3.6, label="Chapman")]
    ax.legend(handles=h, loc="upper left", fontsize=4.9, frameon=False, handletextpad=0.2, borderaxespad=0.2)
    S.despine(ax); original.tag(ax, "b", x=-0.30, y=1.02)
    # ---- c: learned students across four external cohorts (grouped bars)
    ext = [("Chapman-Shaoxing/Ningbo\nECG, AUROC", "chapman", D.ecg_external("PTB-XL", "sup")["auroc"][0], D.ecg_external("PTB-XL", "zl")["auroc"][0], (0.5, 1.0)),
           ("Messidor-2 (France)\nretinopathy, QWK", "messidor", D.img_external("dr", "source", "sup")["metric"][0], D.img_external("dr", "source", "zl")["metric"][0], (0.0, 1.0)),
           ("IDRiD (India)\nretinopathy, QWK", "idrid", D.img_external("dr", "source", "sup")["metric"][0], D.img_external("dr", "source", "zl")["metric"][0], (0.0, 1.0)),
           ("ISIC 2019 (Spain, USA)\ndermoscopy, macro-F1", "isic", D.img_external("skin", "source", "sup")["metric"][0], D.img_external("skin", "source", "zl")["metric"][0], (0.0, 0.8))]
    routes = [("sup", "supervised, unchanged", SUP, None), ("zl", "zero-label, unchanged", ZL, None),
              ("adapt", "zero-label, adapted on site", ADD, None), ("local_zl", "site pseudo-labels only", "white", ADD)]
    for k, (title, key, int_sup, int_zl, ylim) in enumerate(ext):
        ax = fig.add_axes([0.07 + k * 0.235, 0.085, 0.18, 0.245])
        r = results[key + " external"]
        for j, (rk, lab, col, edge) in enumerate(routes):
            m, sd = r[rk]["mean"], r[rk].get("sd", np.std(r[rk]["scores"], ddof=1))
            ax.bar(j, m, width=0.72, color=col, edgecolor=edge or col, lw=0.7, label=lab if k == 0 else None, zorder=2)
            ax.errorbar(j, m, yerr=sd, color=S.INK, lw=0.6, capsize=1.2, zorder=3)
        ax.plot([-0.36, 0.36], [int_sup] * 2, color=S.INK, lw=1.0, zorder=4)
        ax.plot([0.64, 1.36], [int_zl] * 2, color=S.INK, lw=1.0, zorder=4, label="same model, internal test" if k == 0 else None)
        if key in ("messidor", "idrid"):
            mg = D.img_external("dr", key, "teacher MedGemma")["metric"][0]
            ax.axhline(mg, color=ALT, lw=0.7, ls="--", zorder=1, label="MedGemma (specialist)" if k == 1 else None)
        ax.set_xticks([]); ax.set_ylim(*ylim); ax.set_title(title, loc="left", fontsize=5.8, fontweight="normal")
        S.despine(ax)
        if k == 0:
            original.tag(ax, "c", x=-0.32, y=1.36)
    h1, l1 = fig.axes[2].get_legend_handles_labels(); h2, l2 = fig.axes[3].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, -0.005), ncol=6, fontsize=5.2, frameon=False,
               columnspacing=1.0, handlelength=1.4)
    fig.text(0.07, 0.425, "Learned students across four external cohorts (no target labels used for training)", fontsize=6.3)
    return fig


if __name__ == "__main__":
    main()
