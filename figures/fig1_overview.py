"""fig1_academic.py - Fig. 1 (study design), academic schematic style. Vector SVG -> PDF/PNG, 183 mm wide.

Drawn from primitives only (no generative imagery). Real signals: PTB-XL records 00001 (lead II strip) and 00005
(lead II median beat) [CC BY 4.0]; example 30-s EEG/EOG epochs from Sleep-EDF SC4001 [ODC-By] (see make_waveforms
in the repository). Inputs: /tmp/strip.npy, /tmp/beat2.npz, /tmp/sedf_epochs2.npz.
"""
from __future__ import annotations
import os, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTS = [os.path.join(HERE, "figs_nc")]
MM = 4.0
W, H = 183 * MM, 106 * MM
PT = MM * 0.3528
FONT = "Liberation Sans, Arial, Helvetica, sans-serif"
MONO = "Liberation Mono, Courier New, monospace"
INK, DARK, GREY, RULE, FAINT = "#1F1F24", "#4A4A52", "#8A8A92", "#C4C4CA", "#F3F3F5"
TEAL, CLAY = "#2E6E8E", "#C2674F"

els: list[str] = []


def t(x, y, s, size=6.0, w="normal", c=INK, anchor="start", style="normal", ls=1.25, font=FONT):
    for i, line in enumerate(s.split("\n")):
        line = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        els.append(f'<text x="{x:.1f}" y="{y + i * size * PT * ls:.1f}" font-family="{font}" font-size="{size * PT:.2f}" '
                   f'font-weight="{w}" font-style="{style}" fill="{c}" text-anchor="{anchor}">{line}</text>')


def rect(x, y, w, h, fill="none", stroke="none", sw=0.5, r=0.4, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    els.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r * MM:.1f}" fill="{fill}" '
               f'stroke="{stroke}" stroke-width="{sw * PT:.2f}"{d}/>')


def line(x0, y0, x1, y1, c=INK, sw=0.5, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    els.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{c}" stroke-width="{sw * PT:.2f}"{d}/>')


def arrow(x0, y0, x1, y1, c=DARK, sw=0.6, head=5.5):
    a = math.atan2(y1 - y0, x1 - x0)
    line(x0, y0, x1 - head * 0.8 * math.cos(a), y1 - head * 0.8 * math.sin(a), c, sw)
    p = [(x1, y1), (x1 - head * math.cos(a - 0.38), y1 - head * math.sin(a - 0.38)),
         (x1 - head * math.cos(a + 0.38), y1 - head * math.sin(a + 0.38))]
    els.append(f'<polygon points="{" ".join(f"{u:.1f},{v:.1f}" for u, v in p)}" fill="{c}"/>')


def path(pts, c=INK, sw=0.5, fill="none", close=False):
    d = "M" + " L".join(f"{u:.1f},{v:.1f}" for u, v in pts) + (" Z" if close else "")
    els.append(f'<path d="{d}" fill="{fill}" stroke="{c}" stroke-width="{sw * PT:.2f}" stroke-linejoin="round" stroke-linecap="round"/>')


def trace(sig, x, y, w, h, c=INK, sw=0.45, lo=None, hi=None):
    sig = np.asarray(sig, float); n = len(sig)
    lo = sig.min() if lo is None else lo; hi = sig.max() if hi is None else hi
    pts = [(x + w * i / (n - 1), y + h - h * (v - lo) / (hi - lo + 1e-12)) for i, v in enumerate(sig)]
    path(pts[:: max(1, n // 500)], c, sw)
    return pts


def header(x, y, w, num, title):
    t(x, y, num, 6.2, "bold", GREY)
    t(x + 3.2 * MM, y, title, 6.2, "bold")
    line(x, y + 1.3 * MM, x + w, y + 1.3 * MM, INK, 0.5)


def quote(x, y, src, body, w=33 * MM):
    line(x, y - 2.2 * MM, x, y + (body.count("\n") + 1) * 2.25 * MM - 0.2 * MM, GREY, 0.9)
    t(x + 1.6 * MM, y, src, 5.2, "bold", DARK)
    t(x + 1.6 * MM, y + 2.4 * MM, body, 5.0, c=DARK, style="italic", ls=1.3)


def fundus_lineart(cx, cy, r, c=GREY):
    els.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="none" stroke="{c}" stroke-width="{0.5 * PT:.2f}"/>')
    dx, dy = cx + 0.42 * r, cy - 0.05 * r
    els.append(f'<ellipse cx="{dx:.1f}" cy="{dy:.1f}" rx="{0.13 * r:.1f}" ry="{0.16 * r:.1f}" fill="none" stroke="{c}" stroke-width="{0.5 * PT:.2f}"/>')
    for s_ in (-1, 1):                     # superior/inferior arcades with nasal and temporal branches
        for (k1, k2, k3, wdt) in [((-0.1, 0.55), (-0.6, 0.6), (-0.9, 0.25), 0.5), ((0.0, 0.3), (-0.3, 0.42), (-0.55, 0.78), 0.35),
                                  ((0.15, 0.35), (0.3, 0.6), (0.35, 0.85), 0.35), ((-0.25, 0.62), (-0.45, 0.7), (-0.62, 0.92) if False else (-0.7, 0.55), 0.3)]:
            els.append(f'<path d="M{dx:.1f},{dy + s_ * 0.1 * r:.1f} C{cx + k1[0] * r:.1f},{cy + s_ * k1[1] * r:.1f} {cx + k2[0] * r:.1f},{cy + s_ * k2[1] * r:.1f} '
                       f'{cx + k3[0] * r:.1f},{cy + s_ * k3[1] * r:.1f}" fill="none" stroke="{c}" stroke-width="{wdt * PT:.2f}"/>')
    for u, v in [(-0.32, 0.18), (-0.18, -0.36), (-0.55, -0.05), (-0.05, 0.48)]:
        els.append(f'<circle cx="{cx + u * r:.1f}" cy="{cy + v * r:.1f}" r="{0.035 * r:.1f}" fill="{c}"/>')


def lesion_lineart(cx, cy, r, c=GREY):
    rng = np.random.default_rng(4); n = 26; a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rad = r * (0.62 + 0.2 * rng.random(n))
    path([(cx + q * math.cos(b), cy + q * math.sin(b)) for b, q in zip(a, rad)], c, 0.5, close=True)
    path([(cx + 0.5 * q * math.cos(b), cy + 0.5 * q * math.sin(b)) for b, q in zip(a, rad)], c, 0.35, close=True)
    rect(cx - r, cy - r, 2 * r, 2 * r, stroke=RULE, sw=0.4, r=0.2)


def textlines(x, y, w, c=GREY):
    for i, f in enumerate([1.0, 0.85, 0.95, 0.55]):
        line(x, y + i * 1.5 * MM, x + w * f, y + i * 1.5 * MM, c, 0.9)


# ---------------------------------------------------------------------------------------------- data
strip = np.load("/tmp/strip.npy")
B = np.load("/tmp/beat2.npz"); fs = int(B["fs"]); on, off, pr = int(B["on"]), int(B["off"]), float(B["pr"])
a0, b0 = on - int(0.30 * fs), off + int(0.36 * fs)
beat = B["ii"][a0:b0]; QON, QOFF, PON = on - a0, off - a0, on - a0 - int(round(pr / 1000 * fs))
EP = np.load("/tmp/sedf_epochs2.npz")

els.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="white"/>')

# ================================================================================ a: study design
t(0.5 * MM, 4.2 * MM, "a", 8.5, "bold")
cols = [(4, 37, "1", "Written criteria"), (45, 41, "2", "Unlabelled training pool"),
        (91, 52, "3", "Teacher labels the pool once"), (148, 34, "4", "Deployed student")]
for x, w, n, ttl in cols:
    header(x * MM, 4.2 * MM, w * MM, n, ttl)

# 1 manual excerpts
qx = 5 * MM
quote(qx, 10.0 * MM, "ICDR severity scale", "2  moderate NPDR: more than just\n   microaneurysms, less than severe")
quote(qx, 20.6 * MM, "Fourth Universal Definition of MI", "pathological Q wave ≥ 30 ms and\n≥ 0.1 mV in two contiguous leads")
quote(qx, 31.2 * MM, "AASM scoring manual", "R: low chin EMG tone and rapid\neye movements")
quote(qx, 41.8 * MM, "Dermoscopy criteria", "melanoma: atypical network,\nblue-white veil, ≥ 3 colours")
t(qx, 53.5 * MM, "manual text or its criteria executed\nas code; no labelled examples", 4.9, c=GREY, ls=1.3)

# 2 unlabelled pool
px = 45 * MM
rows2 = [("Fundus photographs", "APTOS 2019", "2,197"), ("Dermoscopic images", "HAM10000", "6,001"),
         ("12-lead ECG", "PTB-XL", "17,418"), ("Polysomnography", "MESA", "135 nights"),
         ("Abstract sentences", "PubMed 20k RCT", "—")]
ys = [9.4, 18.6, 27.8, 37.0, 49.6]
for (mod, ds, n), yy in zip(rows2, ys):
    t(px + 13.5 * MM, yy * MM, mod, 5.4, "bold")
    t(px + 13.5 * MM, yy * MM + 2.3 * MM, f"{ds} · n = {n}" if n != "—" else ds, 4.9, c=GREY)
fundus_lineart(px + 5.5 * MM, 9.6 * MM, 3.4 * MM)
lesion_lineart(px + 5.5 * MM, 18.9 * MM, 3.2 * MM)
trace(strip[:1500], px + 0.5 * MM, 25.8 * MM, 11.5 * MM, 4.0 * MM, INK, 0.4)
rem = EP["rem"]
trace(rem[0][:1500], px + 0.5 * MM, 33.6 * MM, 11.5 * MM, 2.6 * MM, INK, 0.35)
trace(rem[1][:1500], px + 0.5 * MM, 36.8 * MM, 11.5 * MM, 2.6 * MM, TEAL, 0.35)
t(px + 13.5 * MM, 43.6 * MM, "EEG, EOG, chin EMG", 4.6, c=GREY)
textlines(px + 0.5 * MM, 47.6 * MM, 11 * MM)
t(px, 56.6 * MM, "reference labels withheld", 4.9, c=GREY, style="italic")

# 3 teacher: two routes
tx = 91 * MM
t(tx, 10.2 * MM, "Perceived", 5.8, "bold", CLAY)
t(tx + 12 * MM, 10.2 * MM, "frozen vision–language or language model", 5.0, c=DARK)
rect(tx, 12.6 * MM, 15 * MM, 8.0 * MM, stroke=RULE, sw=0.5)
t(tx + 7.5 * MM, 15.6 * MM, "manual text", 4.9, c=DARK, anchor="middle")
t(tx + 7.5 * MM, 18.4 * MM, "+ input", 4.9, c=DARK, anchor="middle")
arrow(tx + 15.6 * MM, 16.6 * MM, tx + 19.6 * MM, 16.6 * MM)
rect(tx + 20 * MM, 12.6 * MM, 15 * MM, 8.0 * MM, stroke=CLAY, sw=0.6)
t(tx + 27.5 * MM, 15.6 * MM, "Qwen3-VL-32B", 4.9, "bold", CLAY, "middle")
t(tx + 27.5 * MM, 18.4 * MM, "greedy decoding", 4.6, c=GREY, anchor="middle")
arrow(tx + 35.6 * MM, 16.6 * MM, tx + 39.6 * MM, 16.6 * MM)
t(tx + 40.2 * MM, 17.6 * MM, "GRADE: 2", 5.2, "bold", INK, font=MONO)

line(tx, 24.0 * MM, tx + 52 * MM, 24.0 * MM, RULE, 0.4, dash="2,2")
t(tx, 28.2 * MM, "Measured", 5.8, "bold", TEAL)
t(tx + 12 * MM, 28.2 * MM, "criteria computed from the waveform", 5.0, c=DARK)
bx, by, bw, bh = tx + 1 * MM, 30.5 * MM, 26 * MM, 13 * MM
pts = trace(beat, bx, by, bw, bh, INK, 0.6)
nb = len(beat)
xat = lambda i: bx + bw * i / (nb - 1)
for a, b, lab, yb in [(PON, QON, f"PR {pr:.0f} ms", by + bh + 1.6 * MM), (QON, QOFF, f"QRS {(QOFF - QON) * 1000 / fs:.0f} ms", by + bh + 4.4 * MM)]:
    line(xat(a), yb, xat(b), yb, TEAL, 0.6)
    for xx in (xat(a), xat(b)):
        line(xx, yb - 0.8 * MM, xx, yb + 0.8 * MM, TEAL, 0.5)
    t(xat(b) + 1.0 * MM, yb + 0.7 * MM, lab, 4.7, c=TEAL)
jx, jy = xat(QOFF), pts[QOFF][1]
els.append(f'<circle cx="{jx:.1f}" cy="{jy:.1f}" r="{0.7 * MM:.1f}" fill="none" stroke="{TEAL}" stroke-width="{0.5 * PT:.2f}"/>')
line(jx + 0.5 * MM, jy - 0.6 * MM, jx + 3.6 * MM, jy - 4.0 * MM, TEAL, 0.4)
t(jx + 3.9 * MM, jy - 4.3 * MM, "J point", 4.7, c=TEAL)
arrow(tx + 28.6 * MM, 37.5 * MM, tx + 31.6 * MM, 37.5 * MM)
rect(tx + 32 * MM, 31.0 * MM, 20 * MM, 14.2 * MM, fill=FAINT, stroke=RULE, sw=0.4)
for i, s in enumerate(["if PR > 200 ms", "  → 1st-deg. AV block", "if Q path. (2 leads)", "  → MI", "…"]):
    t(tx + 33 * MM, (33.8 + i * 2.35) * MM, s, 4.4, c=INK, font=MONO)
t(tx, 55.0 * MM, "AASM rule: EEG, EOG and EMG cues with stage-transition model", 4.9, c=GREY)

# 4 student
sx = 148 * MM
for i, (hh, ww) in enumerate([(14, 2.8), (11, 2.8), (8, 2.8), (5.5, 2.8), (3, 2.8)]):
    xx = sx + 0.5 * MM + i * 3.7 * MM; yy = (19 - hh / 2) * MM
    rect(xx, yy, ww * MM, hh * MM, fill=FAINT if i < 4 else "white", stroke=DARK, sw=0.45, r=0.15)
arrow(sx + 19.6 * MM, 19 * MM, sx + 22.6 * MM, 19 * MM)
t(sx + 23.2 * MM, 18.0 * MM, "class", 4.7, c=DARK)
t(sx + 23.2 * MM, 20.3 * MM, "probabilities", 4.7, c=DARK)
t(sx, 31.5 * MM, "ConvNeXt-T, ResNet-18\n1D-CNN, PhysioOmni\nDistilBERT", 5.0, c=DARK, ls=1.35)
t(sx, 41.6 * MM, "trained on pseudo-labels\nfixed budget, EMA weights\nno label-based selection\nruns locally", 4.9, c=GREY, ls=1.35)
rect(sx, 50.6 * MM, 34 * MM, 6.6 * MM, stroke=GREY, sw=0.5, dash="3,2")
t(sx + 17 * MM, 53.4 * MM, "reference labels:", 4.9, "bold", DARK, "middle")
t(sx + 17 * MM, 55.8 * MM, "test-set evaluation only", 4.9, c=DARK, anchor="middle")

# connecting arrows between columns
for x0, x1, y in [(41.6, 44.6, 30), (86.8, 90.4, 16.6), (86.8, 90.4, 37.5), (143.6, 147.6, 19)]:
    arrow(x0 * MM, y * MM, x1 * MM, y * MM, DARK, 0.6)

# ================================================================================ b: tasks
yb0 = 64.5 * MM
t(0.5 * MM, yb0, "b", 8.5, "bold")
t(4 * MM, yb0, "Tasks, manuals and external cohorts", 6.2, "bold")
hx = [4, 29, 55, 70, 81]
line(4 * MM, yb0 + 2.0 * MM, 108 * MM, yb0 + 2.0 * MM, INK, 0.6)
for xx, h in zip(hx, ["Task", "Manual", "Criteria", "Teacher", "External validation"]):
    t(xx * MM, yb0 + 5.0 * MM, h, 5.2, "bold", DARK)
line(4 * MM, yb0 + 6.6 * MM, 108 * MM, yb0 + 6.6 * MM, INK, 0.35)
rows = [("Sentence role", "structured-abstract roles", "perceived", "LLM", "—"),
        ("Disease category", "category definitions", "perceived", "LLM", "—"),
        ("Retinopathy grade", "ICDR scale", "perceived", "VLM", "Messidor-2 (FR), IDRiD (IN)"),
        ("Skin lesion type", "dermoscopy criteria", "perceived", "VLM", "ISIC 2019 (ES, US)"),
        ("ECG superclass, rhythm", "ECG guidelines", "measured", "rule", "Chapman-Shaoxing/Ningbo (CN)"),
        ("Sleep stage", "AASM manual", "measured", "rule", "—")]
for i, (a1, a2, a3, a4, a5) in enumerate(rows):
    yy = yb0 + (10.4 + i * 4.3) * MM
    t(hx[0] * MM, yy, a1, 5.2); t(hx[1] * MM, yy, a2, 5.0, c=DARK)
    c = TEAL if a3 == "measured" else CLAY
    if a3 == "measured":
        els.append(f'<circle cx="{(hx[2] + 1) * MM:.1f}" cy="{yy - 0.75 * MM:.1f}" r="{0.75 * MM:.1f}" fill="{c}"/>')
    else:
        els.append(f'<circle cx="{(hx[2] + 1) * MM:.1f}" cy="{yy - 0.75 * MM:.1f}" r="{0.68 * MM:.1f}" fill="white" stroke="{c}" stroke-width="{0.6 * PT:.2f}"/>')
    t((hx[2] + 2.6) * MM, yy, a3, 5.0, c=c)
    t(hx[3] * MM, yy, a4, 5.0, c=DARK); t(hx[4] * MM, yy, a5, 5.0, c=DARK)
line(4 * MM, yb0 + 34.2 * MM, 108 * MM, yb0 + 34.2 * MM, INK, 0.6)
t(4 * MM, yb0 + 38.0 * MM, "LLM, language model (Qwen2.5-72B); VLM, vision–language model (Qwen3-VL-32B); rule, executable criteria.",
  4.6, c=GREY)

# ================================================================================ c: manipulations
xc = 113 * MM
t(xc - 3.5 * MM, yb0, "c", 8.5, "bold")
t(xc, yb0, "Controlled manipulations of the teacher", 6.2, "bold")
line(xc, yb0 + 2.0 * MM, 182 * MM, yb0 + 2.0 * MM, INK, 0.6)
for xx, h in [(xc, "What is varied"), (xc + 27 * MM, "Levels"), (xc + 62 * MM, "Figure")]:
    t(xx, yb0 + 5.0 * MM, h, 5.2, "bold", DARK)
line(xc, yb0 + 6.6 * MM, 182 * MM, yb0 + 6.6 * MM, INK, 0.35)
man = [("Perceiving model", ["Qwen2.5-VL", "Qwen3-VL"], "3a"),
       ("Image resolution", ["64", "256", "768 px"], "3a"),
       ("ECG representation", ["image", "7 features", "criteria"], "3b"),
       ("Executable criteria", ["7 features", "+8 groups"], "4a"),
       ("Teacher signals", ["EEG", "+EOG", "+EMG"], "4b,c"),
       ("Prompt content", ["class names", "criteria"], "3c")]
for i, (what, levels, fig) in enumerate(man):
    yy = yb0 + (10.4 + i * 4.3) * MM
    t(xc, yy, what, 5.2)
    x = xc + 27 * MM
    for j, lv in enumerate(levels):
        wbox = (len(lv) * 0.82 + 1.8) * MM
        rect(x, yy - 2.6 * MM, wbox, 3.4 * MM, stroke=GREY, sw=0.4, r=0.3)
        t(x + wbox / 2, yy - 0.15 * MM, lv, 4.6, c=DARK, anchor="middle")
        x += wbox
        if j < len(levels) - 1:
            arrow(x + 0.3 * MM, yy - 0.9 * MM, x + 1.8 * MM, yy - 0.9 * MM, GREY, 0.45, head=3.0)
            x += 2.1 * MM
    t(xc + 62 * MM, yy, fig, 5.0, c=DARK)
line(xc, yb0 + 34.2 * MM, 182 * MM, yb0 + 34.2 * MM, INK, 0.6)
t(xc, yb0 + 38.0 * MM, "All other settings fixed; Fig. 7 summarizes every contrast.", 4.6, c=GREY)

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W / MM}mm" height="{H / MM}mm" viewBox="0 0 {W} {H}">'
       + "".join(els) + "</svg>")
import cairosvg
for out in OUTS:
    os.makedirs(out, exist_ok=True)
    cairosvg.svg2pdf(bytestring=svg.encode(), write_to=os.path.join(out, "fig1_overview.pdf"))
open(os.path.join(OUTS[0], "fig1_overview.svg"), "w").write(svg)
cairosvg.svg2png(bytestring=svg.encode(), write_to=os.path.join(OUTS[0], "fig1_overview.png"), scale=2.4)
print("fig1 (academic) written")
