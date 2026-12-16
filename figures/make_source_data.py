import sys, numpy as np, matplotlib
matplotlib.use("Agg")
from pathlib import Path
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.collections import PathCollection, LineCollection
import openpyxl
from openpyxl.styles import Font
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ROWS = {}
NAMES = {"fig2_main": "Fig. 2", "fig3_perception": "Fig. 3", "fig4_manual": "Fig. 4", "fig5_transfer": "Fig. 5", "fig6_interventions": "Fig. 6", "supp_fig1_ptbxl_rare": "Supp. Fig. 1"}
def r(v):
    try: return round(float(v), 4)
    except Exception: return v
def extract(fig, name):
    rows = []
    for k, ax in enumerate(fig.axes):
        if not ax.has_data(): continue
        panel = next((t.get_text() for t in ax.texts if t.get_text() in list("abcdef") and t.get_fontweight() in ("bold", 700)), "")
        head = dict(panel=panel, axes=k + 1, title=ax.get_title(loc="left") or ax.get_title(), xlabel=ax.get_xlabel(), ylabel=ax.get_ylabel())
        xt = {r(t): l.get_text() for t, l in zip(ax.get_xticks(), ax.get_xticklabels()) if l.get_text()}
        yt = {r(t): l.get_text() for t, l in zip(ax.get_yticks(), ax.get_yticklabels()) if l.get_text()}
        def cat(m, v):
            if not m or all(_isnum(s) for s in m.values()): return ""
            try: key = min(m, key=lambda t: abs(float(t) - float(v)))
            except Exception: return ""
            return m[key] if abs(float(key) - float(v)) <= 0.25 else ""
        plab = {}
        for cont in getattr(ax, "containers", []):
            cl = cont.get_label() or ""
            for p in getattr(cont, "patches", []): plab[id(p)] = "" if cl.startswith("_") else cl
        def add(series, kind, x, y, extra=""):
            rows.append([head["panel"], head["axes"], head["title"], head["xlabel"], head["ylabel"], series, kind, r(x), cat(xt, x), r(y), cat(yt, y), extra])
        for ln in ax.lines:
            xd, yd = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
            lab = ln.get_label(); lab = "" if lab.startswith("_") else lab
            if len(xd) == 2 and (xd[0] == xd[1] or yd[0] == yd[1]) and not lab:
                kind = "reference/error segment"
            else: kind = "line/points"
            if len(xd) > 600:
                add(lab, "example waveform (public record; see legend)", "", "", f"{len(xd)} samples not tabulated")
                continue
            for x, y in zip(xd, yd): add(lab, kind, x, y)
        for im_ in ax.images:
            A = np.asarray(im_.get_array())
            for r_ in range(A.shape[0]):
                for c_ in range(A.shape[1]):
                    add("heatmap cell", "heatmap", c_, r_, f"value {float(A[r_, c_]):.4f}")
        for c in ax.collections:
            lab = c.get_label(); lab = "" if lab.startswith("_") else lab
            if isinstance(c, PathCollection):
                for x, y in c.get_offsets(): add(lab, "marker", x, y)
            elif isinstance(c, LineCollection):
                for seg in c.get_segments():
                    if len(seg) == 2: add(lab, "error bar / range", seg[0][0], seg[0][1], f"to ({r(seg[1][0])}, {r(seg[1][1])})")
        orient = {}
        for cont in getattr(ax, "containers", []):
            o = getattr(cont, "orientation", None)
            for p in getattr(cont, "patches", []): orient[id(p)] = o
        for p in ax.patches:
            if not isinstance(p, Rectangle) or p.get_alpha() == 0: continue
            w, h, x0, y0 = p.get_width(), p.get_height(), p.get_x(), p.get_y()
            if w == 0 or h == 0: continue
            lab = p.get_label(); lab = plab.get(id(p), "") if lab.startswith("_") else lab
            if id(p) not in orient: continue          # background shading, legend boxes
            if orient[id(p)] == "horizontal":
                add(lab, "horizontal bar", x0 + w, y0 + h / 2, f"bar from {r(x0)}")
            else:
                add(lab, "bar", x0 + w / 2, y0 + h, f"bar from {r(y0)}")
    ROWS[name] = rows
def _isnum(s):
    try: float(s.replace("−", "-")); return True
    except Exception: return False
def fake_savefig(self, fname, *a, **k):
    extract(self, Path(str(fname)).stem)
Figure.savefig = fake_savefig
import gen_nc_figs as G
import update_figures as U
U.main()                     # Figs. 2-7 as published
wb = openpyxl.Workbook(); ws = wb.active; ws.title = "README"
ws.append(["Source data for Figs. 2-6 and Supplementary Fig. 1 of 'Learning from the clinical manual: perceivable criteria enable label-free medical AI'."])
ws.append(["Each sheet lists every plotted value, extracted from the figure objects used to render the published panels."])
ws.append(["x/y are plot coordinates; 'x category'/'y category' give the tick label when an axis is categorical. Fig. 1 is a schematic (no quantitative data)."])
ws.append(["Underlying per-seed results: results/SUMMARY2.md, results/SUMMARY3.md, results/bench4/summary4.json in the code repository."])
hdr = ["panel", "axes #", "axes title", "x label", "y label", "series", "element", "x", "x category", "y", "y category", "note"]
for stem in list(NAMES):
    w = wb.create_sheet(NAMES[stem]); w.append(hdr)
    for c in w[1]: c.font = Font(bold=True)
    for row in ROWS.get(stem, []): w.append(row)
    print(stem, len(ROWS.get(stem, [])))
wb.save(HERE / "Source_Data.xlsx")
