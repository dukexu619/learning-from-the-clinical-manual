"""gen_nc_figs.py - Figures 1-6 of the Nature Communications manuscript (paper/ncomms/figs_nc/*.pdf + .png).
All plotted numbers come from nc_data.py (which reads results/SUMMARY2.md and results/SUMMARY3.md).
Style: ccf_style (muted, colourblind-separable), scaled to Nature's 180 mm double-column width.
Colour semantics used in every figure:
  TEAL = zero-label student (this work)      CLAY = teacher      GREY = supervised (all labels)
  SAGE = manual + gold / site re-distillation   PLUM = transferred classifier / specialist model
"""
from __future__ import annotations
import os
import numpy as np
import ccf_style as S
S.apply()
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import nc_data as D

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs_nc")
os.makedirs(OUT, exist_ok=True)
W = 7.2                                                     # 183 mm
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.2, "axes.titleweight": "bold",
                     "lines.linewidth": 1.1, "lines.markersize": 4, "axes.linewidth": 0.5,
                     "grid.linewidth": 0.4, "grid.color": "#ECEAF0", "axes.edgecolor": "#8C8791",
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "errorbar.capsize": 1.5,
                     "pdf.fonttype": 42, "svg.fonttype": "none",
                     "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"]})
T_COL, ZL, SUP, ADD, ALT = S.CLAY, S.TEAL, S.GREY, S.SAGE, S.PLUM


def tag(ax, t, x=-0.12, y=1.04):
    ax.text(x, y, t, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left", color=S.INK)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".svg"), bbox_inches="tight")
    plt.close(fig)


# =====================================================================================================  Fig. 1
def fig1():
    fig = plt.figure(figsize=(W, 4.3))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, tc=S.INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=7.3, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h - 4.6, body, ha="center", va="top", fontsize=6.2, color=S.INK, linespacing=1.35)

    def arrow(x0, y0, x1, y1, c=S.INK):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=1.0, color=c))

    ax.text(1, 58.5, "a", fontsize=10, fontweight="bold")
    box(2, 42, 17, 13, "Clinical manual", "ICDR scale · AASM manual\ndermoscopy criteria\nECG guidelines", "#F6F3EF", S.GREY)
    box(2, 27, 17, 12, "Unlabelled data", "fundus · dermoscopy\nECG · polysomnography\nclinical text", "#F6F3EF", S.GREY)
    box(26, 27, 22, 28, "Teacher (used once)", "", "#FBEDE8", T_COL, T_COL)
    ax.text(37, 49.5, "perceived criteria", ha="center", fontsize=6.4, fontweight="bold", color=S.INK)
    ax.text(37, 47.3, "vision–language / language model\nreads the manual verbatim\n(Qwen-VL, open weights)", ha="center", va="top", fontsize=6.0, linespacing=1.3)
    ax.plot([28.5, 45.5], [39.6, 39.6], color=T_COL, lw=0.5, ls=(0, (2, 2)))
    ax.text(37, 37.8, "measured criteria", ha="center", fontsize=6.4, fontweight="bold", color=S.INK)
    ax.text(37, 35.6, "guideline criteria measured from\nthe waveform and run as code\n(ECG, sleep)", ha="center", va="top", fontsize=6.0, linespacing=1.3)
    arrow(19.6, 48.5, 25.4, 44); arrow(19.6, 33, 25.4, 36)
    box(55, 34, 14, 14, "Pseudo-labels", "no human label\nused anywhere\nin training", "#F2F6F8", S.GREY)
    arrow(48.6, 41, 54.4, 41)
    box(76, 34, 21, 15, "Deployable student", "11–66 M parameters\nfixed budget, EMA,\nno label-based selection\nruns locally / on device", "#E7F0F3", ZL, ZL)
    arrow(69.6, 41, 75.4, 41)
    ax.text(86.5, 31.0, "gold labels: evaluation only", ha="center", fontsize=6.0, style="italic", color=S.GREY)

    ax.text(1, 22.5, "b", fontsize=10, fontweight="bold")
    tasks = [("Clinical text", "PubMed RCT\nMedical-\nAbstracts", "perceived"), ("Retina", "APTOS\n→ Messidor-2\n→ IDRiD", "perceived"),
             ("Skin", "HAM10000\n→ ISIC 2019", "perceived"), ("ECG", "PTB-XL\n→ Chapman/\nNingbo", "measured"),
             ("Sleep", "MESA\nEEG · EOG\n· chin EMG", "measured")]
    for i, (m, d, k) in enumerate(tasks):
        x = 2 + i * 9.6
        c = "#FBEDE8" if k == "perceived" else "#E7F0F3"
        ax.add_patch(FancyBboxPatch((x, 3), 9.0, 16, boxstyle="round,pad=0.3,rounding_size=1", fc=c, ec=S.MIST, lw=0.6))
        ax.text(x + 4.5, 17.2, m, ha="center", va="top", fontsize=6.6, fontweight="bold")
        ax.text(x + 4.5, 13.4, d, ha="center", va="top", fontsize=5.6, linespacing=1.3)
        ax.text(x + 4.5, 4.4, k, ha="center", fontsize=5.6, style="italic", color=T_COL if k == "perceived" else ZL)

    ax.text(51, 22.5, "c", fontsize=10, fontweight="bold")
    inter = [("Perceiver", "teacher model\ngeneration;\nimage resolution"), ("Input format", "ECG read as an\nimage vs its\nmeasured criteria"),
             ("Completeness", "ECG criteria\nadded one group\nat a time"), ("Signals", "sleep rule given\nEEG, + EOG,\n+ chin EMG")]
    for i, (t, d) in enumerate(inter):
        x = 52 + i * 11.8
        ax.add_patch(FancyBboxPatch((x, 3), 11.0, 16, boxstyle="round,pad=0.3,rounding_size=1", fc="white", ec=S.GOLD, lw=0.8))
        ax.text(x + 5.5, 17.2, t, ha="center", va="top", fontsize=6.6, fontweight="bold", color=S.INK)
        ax.text(x + 5.5, 13.4, d, ha="center", va="top", fontsize=5.8, linespacing=1.3)
    ax.text(76, 0.6, "interventions on what the teacher can perceive", ha="center", fontsize=6.0, style="italic", color=S.GREY)
    save(fig, "fig1_overview")


# =====================================================================================================  Fig. 2
def fig2():
    fig = plt.figure(figsize=(W, 5.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.55, wspace=0.42)
    gtop = gs[0, :].subgridspec(1, 2, width_ratios=[2.15, 1], wspace=0.62)
    # ---- a: teacher / student / supervised per task
    ax = fig.add_subplot(gtop[0, 0])
    E = D.EARLIER
    rows = [("Medical-Abstracts", "macro-F1", E["medabs"]["teacher"], (E["medabs"]["student"], 0), E["medabs"]["sup"]),
            ("PubMed RCT", "accuracy", E["pubmed"]["teacher"], (E["pubmed"]["student"], 0), E["pubmed"]["sup"]),
            ("Retinopathy", "QWK", D.teacher("dr", "qwen3vl"), D.student("dr", "cnx_512", "zl", "qwen3vl", "ce", 0),
             D.student("dr", "cnx_512", "gold", "-", "ce", 0)[0]),
            ("ECG", "macro-F1", D.DOSE[-1]["macro"], D.student("ecg", "cnn", "zl", "v2", "ce", 0),
             D.student("ecg", "cnn", "gold", "-", "ce", 0)[0]),
            ("Sleep (EEG)", "Cohen's κ", D.SLEEP_LADDER["+ EOG + chin EMG + transitions"]["kappa"],
             D.sleep_student("EEG only (cnn)", "zl", "mm", 0)[0], D.student("sleep", "cnn", "gold", "-", "ce", 0)[0]),
            ("Dermoscopy", "macro-F1", D.teacher("skin", "qwen3vl"), D.student("skin", "cnx_512", "zl", "qwen3vl", "ce", 0),
             D.student("skin", "cnx_512", "gold", "-", "ce", 0)[0])]
    for i, (name, met, t, (s, sd), sup) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([t, s], [y, y], color=S.MIST, lw=2.2, zorder=1)
        ax.scatter(t, y, s=26, facecolor="white", edgecolor=T_COL, lw=1.2, zorder=3, label="teacher" if i == 0 else None)
        ax.errorbar(s, y, xerr=sd, fmt="o", color=ZL, ms=5, zorder=4, label="zero-label student" if i == 0 else None)
        ax.scatter(sup, y, marker="D", s=22, color=SUP, zorder=2, label="supervised (all labels)" if i == 0 else None)
        ax.text(1.06, y, f"{100 * min(s / sup, 1):.0f}%", va="center", ha="center", fontsize=6.4, color=ZL, fontweight="bold")
        ax.text(-0.01, y - 0.32, met, va="center", ha="right", fontsize=5.6, color=S.GREY, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(0.2, 1.11); ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_xlabel("test-set score (task metric)")
    ax.axvspan(1.015, 1.11, color="#F4F7F8", zorder=0, lw=0)
    ax.text(1.06, -0.62, "% of\nsupervised", fontsize=5.2, color=S.GREY, ha="center", va="top")
    S.despine(ax, grid_axis="x"); ax.legend(loc="lower left", ncol=3, bbox_to_anchor=(0, 1.0), handletextpad=0.3, columnspacing=1.0)
    tag(ax, "a", x=-0.2, y=1.1)
    # ---- c: clinical endpoints
    ax = fig.add_subplot(gtop[0, 1])
    ep = [("Referable DR", D.endpoint("**dr: referable DR", "teacher qwen3vl")[2],
           D.endpoint("**dr: referable DR", "cnx_512 zl qwen3vl ce")[2], D.endpoint("**dr: referable DR", "cnx_512 gold - ce all-gold")[2]),
          ("Abnormal ECG", np.nan, D.endpoint("**ecg: abnormal vs normal ECG", "po_ft zl v2 ce")[2],
           D.ecg_external("PTB-XL", "sup")["auroc"][0]),
          ("Melanoma", np.nan, D.endpoint("**skin: melanoma vs rest", "cnx_512 zl qwen3vl ce")[2],
           D.endpoint("**skin: melanoma vs rest", "cnx_512 gold - ce all-gold")[2])]
    for i, (n, t, s, sup) in enumerate(ep):
        y = len(ep) - 1 - i
        if np.isfinite(t):
            ax.scatter(t, y, s=26, facecolor="white", edgecolor=T_COL, lw=1.2, zorder=3)
        ax.plot([s, sup], [y, y], color=S.MIST, lw=2.2, zorder=1)
        ax.scatter(s, y, s=30, color=ZL, zorder=4); ax.scatter(sup, y, marker="D", s=22, color=SUP, zorder=3)
        ax.text(s, y + 0.22, f"{s:.2f}", ha="center", fontsize=5.8, color=ZL)
    ax.set_yticks(range(len(ep))); ax.set_yticklabels([e[0] for e in ep][::-1]); ax.set_xlim(0.6, 1.0)
    ax.set_xlabel("AUROC"); S.despine(ax, grid_axis="x"); tag(ax, "c", x=-0.62, y=1.1)
    # ---- b: label efficiency
    specs = [("Retinopathy (QWK)", "dr", "cnx_512", "qwen3vl", [20, 100], 2197, "images"),
             ("ECG (macro-F1)", "ecg", "cnn", "v2", [50, 200, 1000], 17000, "ECGs"),
             ("Sleep (κ, EEG only)", "sleep", "cnn", "mm", [2, 8, 30], 135, "nights")]
    for j, (title, task, arm, T, Ns, nall, unit) in enumerate(specs):
        ax = fig.add_subplot(gs[1, j])
        g = [D.student(task, arm, "gold", "-", "ce", n) for n in Ns]
        o = [D.student(task, arm, "ours", T, "ce", n) for n in Ns]
        zl = D.student(task, arm, "zl", T, "ce", 0)[0]; sup = D.student(task, arm, "gold", "-", "ce", 0)[0]
        ax.errorbar(Ns, [x[0] for x in g], yerr=[x[1] for x in g], color=SUP, marker="o", ms=3.5, capsize=1.5, label="reference labels only")
        ax.errorbar(Ns, [x[0] for x in o], yerr=[x[1] for x in o], color=ADD, marker="s", ms=3.5, capsize=1.5, label="manual + reference")
        ax.axhline(zl, color=ZL, ls="--", lw=1.1, label="zero-label student")
        ax.axhline(sup, color=SUP, ls=":", lw=1.0, label=f"all labels (n≈{nall:,})")
        ax.set_xscale("log"); ax.set_xticks(Ns); ax.set_xticklabels([str(n) for n in Ns]); ax.minorticks_off()
        ax.set_xlabel(f"labelled {unit}"); ax.set_title(title, loc="left"); S.despine(ax)
        if j == 0:
            tag(ax, "b", x=-0.28, y=1.1); ax.legend(loc="lower right", fontsize=5.6, handlelength=1.6)
    save(fig, "fig2_main")


# =====================================================================================================  Fig. 3
def fig3():
    fig = plt.figure(figsize=(W, 2.6))
    ax = fig.add_axes([0.06, 0.2, 0.25, 0.7])
    models = ["Qwen2.5-VL\n72B", "Qwen3-VL\n32B", "MedGemma\n27B†"]
    dr = [D.teacher("dr", "vlm72b"), D.teacher("dr", "qwen3vl"), D.teacher("dr", "medgemma")]
    sk = [D.teacher("skin", "vlm72b"), D.teacher("skin", "qwen3vl"), np.nan]
    x = np.arange(3); w = 0.36
    b1 = ax.bar(x - w / 2, dr, w, color=T_COL, label="retinopathy (QWK)")
    b2 = ax.bar(x + w / 2, sk, w, color=S.GOLD, label="dermoscopy (macro-F1)")
    for b, v in list(zip(b1, dr)) + list(zip(b2, sk)):
        if np.isfinite(v):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=5.6)
    ax.text(x[2] + w / 2, 0.03, "not\nevaluable", ha="center", fontsize=5.0, color=S.GREY, rotation=90, va="bottom")
    ax.axhline(D.student("dr", "cnx_512", "gold", "-", "ce", 0)[0], color=T_COL, ls=":", lw=0.9)
    ax.axhline(D.student("skin", "cnx_512", "gold", "-", "ce", 0)[0], color=S.GOLD, ls=":", lw=0.9)
    ax.text(-0.45, D.student("dr", "cnx_512", "gold", "-", "ce", 0)[0] + 0.012, "supervised", fontsize=5.2, va="bottom", ha="left", color=S.GREY)
    ax.set_xticks(x); ax.set_xticklabels(models); ax.set_ylabel("teacher score")
    ax.set_ylim(0, 1.12); ax.legend(loc="upper left", fontsize=5.4, ncol=2, bbox_to_anchor=(-0.02, 1.13), columnspacing=0.8)
    S.despine(ax); tag(ax, "a", x=-0.28, y=1.02)
    ax = fig.add_axes([0.39, 0.2, 0.15, 0.7])
    R = D.EARLIER["dr_resolution"]; px = sorted(R)
    ax.plot(px, [R[p] for p in px], color=T_COL, marker="o"); ax.set_xscale("log", base=2)
    ax.set_xticks(px); ax.set_xticklabels([str(p) for p in px]); ax.minorticks_off()
    for p in px:
        ax.text(p, R[p] - 0.075, f"{R[p]:.2f}", ha="center", fontsize=5.6)
    ax.set_ylim(0, 0.8); ax.set_xlabel("image size (pixels)"); ax.set_ylabel("retinopathy teacher QWK")
    ax.set_title("Qwen2.5-VL-72B, by resolution", loc="left", fontsize=6.0, fontweight="normal"); S.despine(ax)
    ax = fig.add_axes([0.78, 0.2, 0.17, 0.7])
    lab = {"qwen3vl (VLM)": ("Qwen3-VL reads ECG image", T_COL), "medgemma (VLM)": ("MedGemma reads ECG image", T_COL),
           "qwen3vl (LLM)": ("Qwen3 reads 7 verbalised features", ALT), "rule v1": ("rule on 7 measured features", SUP),
           "rule v2": ("complete measured manual", ZL)}
    E = D.ECG_READ
    y = np.arange(len(E))[::-1]
    for yi, e in zip(y, E):
        name, c = lab[e["teacher"]]
        ax.barh(yi, e["macro"], color=c, height=0.62, alpha=0.95 if "image" not in name else 0.55)
        ax.text(e["macro"] + 0.008, yi, f"{e['macro']:.2f}", va="center", fontsize=5.8)
        ax.text(0.6, yi, f"{e['sens']:.2f} / {e['spec']:.2f}", va="center", fontsize=5.8, color=S.GREY)
    ax.text(0.6, len(E) - 0.35, "sens / spec\n(abnormal)", fontsize=5.4, color=S.GREY, va="bottom")
    ax.set_yticks(y); ax.set_yticklabels([lab[e["teacher"]][0] for e in E]); ax.set_xlim(0, 0.8); ax.set_xticks([0, 0.2, 0.4])
    ax.set_xlabel("ECG macro-F1 (PTB-XL test)"); S.despine(ax, grid_axis="x"); tag(ax, "b", x=-1.15, y=1.02)
    save(fig, "fig3_perception")


# =====================================================================================================  Fig. 4
def fig4():
    fig = plt.figure(figsize=(W, 5.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], width_ratios=[1.6, 0.9, 1.0], hspace=0.65, wspace=0.55)
    ax = fig.add_subplot(gs[0, :2])
    steps = [d["step"] for d in D.DOSE]
    short = ["v1 scope", "+ BBB", "+ axis", "+ Q", "+ T inv.", "+ QTc", "+ voltage", "+ strain", "+ sex/\nage"]
    cls = ["NORM", "MI", "STTC", "CD", "HYP"]; cc = [S.GREY, S.CLAY, S.PLUM, S.GOLD, S.SAGE]
    ends = [(D.DOSE[-1]["pc"][k], cls[k], cc[k], False) for k in range(5)] + [(D.DOSE[-1]["macro"], "macro-F1", ZL, True)]
    ends.sort(key=lambda t: t[0]); ypos = []
    for v, *_ in ends:                                      # spread end labels so they never overlap
        ypos.append(max(v, ypos[-1] + 0.045) if ypos else v)
    for k in range(5):
        ax.plot(steps, [d["pc"][k] for d in D.DOSE], color=cc[k], lw=0.8, alpha=0.9, marker=".", ms=3)
    ax.plot(steps, [d["macro"] for d in D.DOSE], color=ZL, lw=2.2, marker="o", ms=4, label="macro-F1")
    for (v, name, c, bold), yp in zip(ends, ypos):
        ax.text(8.2, yp, name, fontsize=5.6, color=c, va="center", fontweight="bold" if bold else "normal")
    d, lo, hi = D.DOSE_CI
    ax.annotate(f"+{d:.3f} [{lo:+.3f}, {hi:+.3f}]", xy=(8, D.DOSE[-1]["macro"]), xytext=(4.8, 0.62), fontsize=6.2,
                color=ZL, arrowprops=dict(arrowstyle="-|>", color=ZL, lw=0.8))
    ax.set_xticks(steps); ax.set_xticklabels(short, fontsize=5.8); ax.set_xlim(-0.3, 9.1); ax.set_ylim(0, 0.8)
    ax.set_ylabel("ECG teacher F1 (PTB-XL test)"); ax.set_title("criterion groups added cumulatively", loc="left", fontsize=6.3, fontweight="normal")
    S.despine(ax); tag(ax, "a", x=-0.1)
    ax = fig.add_subplot(gs[0, 2])
    loo = sorted(D.LOO, key=lambda t: t[2])
    ax.barh(range(len(loo)), [t[2] for t in loo], color=[ZL if t[2] < 0 else S.CLAY for t in loo], height=0.6)
    short_loo = {"bundle-branch morphology": "BBB morphology", "frontal axis (LAFB)": "axis", "pathological Q waves": "Q waves",
                 "T-wave inversion": "T inversion", "voltage / chamber criteria": "voltage", "LVH strain rule": "strain",
                 "sex/age-specific thresholds": "sex/age", "QTc": "QTc"}
    ax.set_yticks(range(len(loo))); ax.set_yticklabels([short_loo.get(t[0], t[0]) for t in loo], fontsize=5.8)
    ax.axvline(0, color=S.INK, lw=0.6); ax.set_xlabel("Δ macro-F1 when removed"); S.despine(ax, grid_axis="x")
    ax.set_title("leave one group out", loc="left", fontsize=6.3, fontweight="normal")
    # ---- b sleep ladder (same rule, transitions on)
    ax = fig.add_subplot(gs[1, 0])
    L = D.SLEEP_LADDER
    keys = ["multichannel rule, EEG only + transitions", "+ EOG (eye movements) + transitions", "+ EOG + chin EMG + transitions"]
    names = ["EEG", "EEG + EOG", "EEG + EOG\n+ chin EMG"]
    k = [L[x]["kappa"] for x in keys]; rem = [L[x]["stage"][4] for x in keys]; wk = [L[x]["stage"][0] for x in keys]
    xs = np.arange(3)
    ax.bar(xs - 0.18, k, 0.36, color=ZL, label="Cohen's κ")
    ax.bar(xs + 0.18, rem, 0.36, color=S.GOLD, label="REM F1")
    for xi, v in zip(xs, k):
        ax.text(xi - 0.18, v + 0.01, f"{v:.2f}", ha="center", fontsize=5.6)
    for xi, v in zip(xs, rem):
        ax.text(xi + 0.18, v + 0.01, f"{v:.2f}", ha="center", fontsize=5.6)
    d1, c1 = D.within_rule("+ EOG (eye movements)"); d2, c2 = D.within_rule("+ EOG + chin EMG")
    ax.text(1 - 0.18, k[1] + 0.045, f"+{d1:.3f}\n({c1[0]:.3f}–{c1[1]:.3f})", ha="center", fontsize=5.0, color=ZL)
    ax.text(2 - 0.18, k[2] + 0.045, f"+{d2:.3f}\n({c2[0]:.3f}–{c2[1]:.3f})", ha="center", fontsize=5.0, color=ZL)
    ax.set_xticks(xs); ax.set_xticklabels(names); ax.set_ylim(0, 0.5); ax.set_ylabel("teacher (held-out nights)")
    ax.legend(loc="upper left", fontsize=5.6); ax.set_title("one AASM rule, inputs changed", loc="left", fontsize=6.3, fontweight="normal")
    S.despine(ax); tag(ax, "b", x=-0.22)
    # ---- c EEG-only students
    ax = fig.add_subplot(gs[1, 1])
    raw = [D.student("sleep", "cnn", "zl", "hmm", "ce", 0)[0], D.sleep_student("EEG only (cnn)", "zl", "mm", 0)[0][0]]
    smo = [D.sleep_hmm2("cnn zl hmm ce")[1], D.sleep_student("EEG only (cnn)", "zl", "mm", 0)[1]]
    xs = np.arange(2)
    ax.bar(xs - 0.18, raw, 0.36, color=ZL, label="student")
    ax.bar(xs + 0.18, smo, 0.36, color=ZL, alpha=0.45, label="+ transition rules")
    for xi, v in zip(xs, raw):
        ax.text(xi - 0.18, v + 0.01, f"{v:.2f}", ha="center", fontsize=5.6)
    for xi, v in zip(xs, smo):
        ax.text(xi + 0.18, v + 0.01, f"{v:.2f}", ha="center", fontsize=5.6)
    ax.set_xticks(xs); ax.set_xticklabels(["EEG-only\nteacher", "multichannel\nteacher"])
    ax.set_ylim(0, 0.5); ax.set_ylabel("EEG-only student κ (zero labels)")
    ax.legend(loc="upper left", fontsize=5.4, ncol=2, bbox_to_anchor=(-0.05, 1.16), columnspacing=0.6, handlelength=1.2); S.despine(ax)
    tag(ax, "c", x=-0.38)
    ax = fig.add_subplot(gs[1, 2])
    Ns = [2, 8, 30]
    for lbl, f, c, m in [("labels only (CNN)", lambda n: D.student("sleep", "cnn", "gold", "-", "ce", n), SUP, "o"),
                         ("labels only (PhysioOmni)", lambda n: D.student("sleep", "po_ft", "gold", "-", "ce", n), ALT, "^"),
                         ("EEG-only teacher + labels", lambda n: D.student("sleep", "cnn", "ours", "hmm", "ce", n), S.GOLD, "s"),
                         ("multichannel teacher + labels", lambda n: D.student("sleep", "cnn", "ours", "mm", "ce", n), ZL, "D")]:
        v = [f(n) for n in Ns]
        ax.errorbar(Ns, [a[0] for a in v], yerr=[a[1] for a in v], color=c, marker=m, ms=3.2, capsize=1.5, label=lbl, lw=1.0)
    ax.set_xscale("log"); ax.set_xticks(Ns); ax.set_xticklabels([str(n) for n in Ns]); ax.minorticks_off()
    ax.set_xlabel("labelled nights"); ax.set_ylabel("EEG-only κ")
    ax.legend(loc="upper center", fontsize=5.0, handlelength=1.4, bbox_to_anchor=(0.3, -0.3), ncol=2, columnspacing=0.6)
    S.despine(ax)
    save(fig, "fig4_manual")


# =====================================================================================================  Fig. 5
def fig5():
    fig = plt.figure(figsize=(W, 3.6))
    gs = fig.add_gridspec(1, 2, wspace=0.55)
    ax = fig.add_subplot(gs[0, 0])
    meas = [("STACH", "sinus tachycardia", "r3"), ("SBRAD", "sinus bradycardia", "r3"), ("1AVB", "1st-degree AV block", "r2"),
            ("CRBBB", "complete RBBB", "r2"), ("PVC", "premature ventricular\ncomplexes", "r3"), ("LVH", "LV hypertrophy", "r2")]
    morph = [("AFIB", "atrial fibrillation", "r3"), ("CLBBB", "complete LBBB", "r2"), ("LAFB", "left anterior\nfascicular block", "r2"),
             ("WPW", "WPW (n=8)", "r2"), ("LMI", "old lateral MI", "r2"), ("ILMI", "old inferolateral MI", "r2")]
    def get(code, src):
        return D.rare3("ptbxl_rhythm", code) if src == "r3" else D.rare_ptbxl(code)
    items = meas + morph; y = np.arange(len(items))[::-1]
    for yi, (code, name, src) in zip(y, items):
        r = get(code, src)
        ax.plot([r["k10"][0], r["k50"][0]], [yi, yi], color=S.MIST, lw=3, zorder=1)
        ax.scatter(r["k10"][0], yi, s=14, color=SUP, zorder=2, marker="|", label="few-shot k=10 → 50" if yi == y[0] else None)
        ax.scatter(r["k50"][0], yi, s=14, color=SUP, zorder=2)
        ax.scatter(r["all"], yi, marker="D", s=16, color=SUP, zorder=3, label="all labels" if yi == y[0] else None)
        ax.scatter(r["rule"], yi, s=30, color=ZL if (code, name, src) in meas else S.CLAY, zorder=4,
                   label="zero-label rule" if yi == y[0] else None)
    ax.axhline(len(morph) - 0.5, color=S.GREY, lw=0.6, ls=":")
    ax.text(0.405, len(items) - 0.6, "criterion = one measurement", fontsize=5.8, color=ZL, fontweight="bold")
    ax.text(0.405, len(morph) - 1.0, "criterion = morphology", fontsize=5.8, color=S.CLAY, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels([n for _, n, _ in items], fontsize=5.8); ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("balanced accuracy (PTB-XL test)"); ax.legend(loc="lower left", fontsize=5.4, bbox_to_anchor=(0, -0.24), ncol=3)
    S.despine(ax, grid_axis="x"); tag(ax, "a", x=-0.45)
    ax = fig.add_subplot(gs[0, 1])
    codes = [("SBRAD", "sinus bradycardia"), ("STACH", "sinus tachycardia"), ("1AVB", "1st-degree AV block"),
             ("LVH", "LV hypertrophy"), ("RBBB", "RBBB"), ("PVC", "premature ventricular\ncomplexes"),
             ("AFIB", "atrial fibrillation"), ("WPW", "WPW (n=30)")]
    y = np.arange(len(codes))[::-1]
    for yi, (c, n) in zip(y, codes):
        r = D.rare3("chapman", c)
        ax.plot([min(r["rule"], r["all"], r["transfer"]), max(r["rule"], r["all"], r["transfer"])], [yi, yi], color=S.MIST, lw=3, zorder=1)
        ax.scatter(r["all"], yi, marker="D", s=16, color=SUP, zorder=3, label="all local labels" if yi == y[0] else None)
        ax.scatter(r["transfer"], yi, marker="s", s=16, color=ALT, zorder=3, label="trained on PTB-XL, transferred" if yi == y[0] else None)
        ax.scatter(r["rule"], yi, s=30, color=ZL if c not in ("AFIB", "WPW") else S.CLAY, zorder=4,
                   label="zero-label rule, unchanged" if yi == y[0] else None)
        ax.text(1.005, yi, f"{r['n']:,}", va="center", fontsize=5.4, color=S.GREY, transform=ax.get_yaxis_transform())
    ax.text(1.005, len(codes) - 0.4, "test\npositives", fontsize=5.2, color=S.GREY, transform=ax.get_yaxis_transform(), va="bottom")
    ax.set_yticks(y); ax.set_yticklabels([n for _, n in codes], fontsize=5.8); ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("balanced accuracy (Chapman/Ningbo, China)"); ax.legend(loc="lower left", fontsize=5.4, bbox_to_anchor=(-0.1, -0.24), ncol=3, columnspacing=0.8)
    S.despine(ax, grid_axis="x"); tag(ax, "b", x=-0.45)
    save(fig, "fig5_rare")


# =====================================================================================================  Fig. 6
def fig6():
    fig = plt.figure(figsize=(W, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 1.35, 0.9], wspace=0.45)
    def routes(ax, xs, sup, zl, adapt, teach=None, spec=None):
        ax.plot(xs, [v[0] for v in sup], color=SUP, marker="D", ms=3.5, label="supervised, unchanged")
        ax.plot(xs, [v[0] for v in zl], color=ZL, marker="o", ms=4, label="zero-label, unchanged")
        ax.scatter(xs[1:], [v[0] for v in adapt], color=ADD, marker="s", s=18, zorder=4, label="re-distilled at new site")
        if teach is not None:
            ax.scatter(xs, teach, facecolor="white", edgecolor=T_COL, s=20, zorder=4, label="teacher (Qwen3-VL)")
        if spec is not None:
            ax.scatter(xs, spec, color=ALT, marker="*", s=30, zorder=4, label="MedGemma (specialist)")
    ax = fig.add_subplot(gs[0, 0])
    sup = [D.ecg_external("PTB-XL", "sup")["auroc"], D.ecg_external("Chapman", "sup")["auroc"]]
    zl = [D.ecg_external("PTB-XL", "zl")["auroc"], D.ecg_external("Chapman", "zl")["auroc"]]
    ad = [D.ecg_external("Chapman", "adapt")["auroc"]]
    routes(ax, [0, 1], sup, zl, ad)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["PTB-XL\n(internal)", "Chapman/\nNingbo"]); ax.set_xlim(-0.3, 1.3)
    ax.set_ylim(0.5, 1.0); ax.set_ylabel("abnormal-ECG AUROC"); ax.set_title("ECG", loc="left"); S.despine(ax); tag(ax, "a", x=-0.32)
    ax = fig.add_subplot(gs[0, 1])
    sites = [("source", "APTOS\n(internal)"), ("messidor", "Messidor-2"), ("idrid", "IDRiD")]
    sup = [D.img_external("dr", s, "sup")["metric"] for s, _ in sites]
    zl = [D.img_external("dr", s, "zl")["metric"] for s, _ in sites]
    ad = [D.img_external("dr", s, "adapt")["metric"] for s, _ in sites[1:]]
    te = [D.teacher("dr", "qwen3vl")] + [D.img_external("dr", s, "teacher Qwen3")["metric"][0] for s, _ in sites[1:]]
    mg = [D.teacher("dr", "medgemma")] + [D.img_external("dr", s, "teacher MedGemma")["metric"][0] for s, _ in sites[1:]]
    routes(ax, [0, 1, 2], sup, zl, ad, te, mg)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels([n for _, n in sites]); ax.set_xlim(-0.3, 2.3); ax.set_ylim(0.2, 1.0)
    ax.set_ylabel("retinopathy QWK"); ax.set_title("Retina", loc="left"); S.despine(ax); tag(ax, "b", x=-0.22)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=5.6)
    ax = fig.add_subplot(gs[0, 2])
    sites = [("source", "HAM10000\n(internal)"), ("isic", "ISIC 2019\nBCN/MSK")]
    sup = [D.img_external("skin", s, "sup")["metric"] for s, _ in sites]
    zl = [D.img_external("skin", s, "zl")["metric"] for s, _ in sites]
    ad = [D.img_external("skin", "isic", "adapt")["metric"]]
    te = [D.teacher("skin", "qwen3vl"), D.img_external("skin", "isic", "teacher Qwen3")["metric"][0]]
    routes(ax, [0, 1], sup, zl, ad, te)
    ax.set_xticks([0, 1]); ax.set_xticklabels([n for _, n in sites]); ax.set_xlim(-0.3, 1.3); ax.set_ylim(0.2, 0.8)
    ax.set_ylabel("dermoscopy macro-F1"); ax.set_title("Skin", loc="left"); S.despine(ax); tag(ax, "c", x=-0.32)
    save(fig, "fig6_external")


if __name__ == "__main__":
    for f in (fig2, fig3, fig4, fig5, fig6):          # Fig. 1 is the vector illustration in fig1_svg.py
        f(); print("ok", f.__name__)
