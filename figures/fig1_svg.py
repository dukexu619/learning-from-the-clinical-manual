"""fig1_svg.py - Fig. 1 (overview) as a hand-built vector illustration (SVG -> PDF/PNG), Nature double-column width.
No generative-AI imagery (Nature Portfolio policy): every shape is drawn from primitives here; the ECG traces are real
PTB-XL signals (record 00001, lead II; CC BY 4.0), the EEG/EOG/EMG glyphs are schematic.
Units: 1 mm = 4 px. Canvas 183 x 112 mm. Font: Liberation Sans (Arial metrics), 5-7 pt.
"""
from __future__ import annotations
import os, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figs_nc")
MM = 4.0
W, H = 183 * MM, 112 * MM
PT = MM * 0.3528                       # 1 pt in px
FONT = "Liberation Sans, Arial, Helvetica, sans-serif"
INK, GREY, LIGHT, MIST = "#23222B", "#8C8791", "#F5F3F1", "#E4E1E7"
WARM, WARM_L, WARM_D = "#C2674F", "#FBEDE8", "#9E4E3A"
TEAL, TEAL_L, TEAL_D = "#2E6E8E", "#E6F0F4", "#1F4F67"
SAGE, GOLD, PLUM = "#5C9A77", "#D2A35C", "#7D6A9C"

els: list[str] = []


def t(x, y, s, size=6.0, w="normal", c=INK, anchor="start", style="normal", ls=1.2):
    lines = s.split("\n")
    for i, line in enumerate(lines):
        els.append(f'<text x="{x:.1f}" y="{y + i * size * PT * ls:.1f}" font-family="{FONT}" font-size="{size * PT:.2f}" '
                   f'font-weight="{w}" font-style="{style}" fill="{c}" text-anchor="{anchor}">{line}</text>')


def rect(x, y, w, h, fill="none", stroke="none", sw=0.6, r=2.0, dash=None, op=1.0):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    els.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r * MM:.1f}" fill="{fill}" '
               f'fill-opacity="{op}" stroke="{stroke}" stroke-width="{sw * PT:.2f}"{d}/>')


def line(x0, y0, x1, y1, c=INK, sw=0.6, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    els.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{c}" stroke-width="{sw * PT:.2f}"{d}/>')


def arrow(x0, y0, x1, y1, c=INK, sw=0.9):
    line(x0, y0, x1 - 6 * (1 if x1 > x0 else 0), y1, c, sw)
    a = math.atan2(y1 - y0, x1 - x0); L = 9
    p = [(x1, y1), (x1 - L * math.cos(a - 0.4), y1 - L * math.sin(a - 0.4)), (x1 - L * math.cos(a + 0.4), y1 - L * math.sin(a + 0.4))]
    els.append(f'<polygon points="{" ".join(f"{u:.1f},{v:.1f}" for u, v in p)}" fill="{c}"/>')


def path(pts, c=INK, sw=0.7, fill="none"):
    d = "M" + " L".join(f"{u:.1f},{v:.1f}" for u, v in pts)
    els.append(f'<path d="{d}" fill="{fill}" stroke="{c}" stroke-width="{sw * PT:.2f}" stroke-linejoin="round" stroke-linecap="round"/>')


def trace(sig, x, y, w, h, c=INK, sw=0.7):
    sig = np.asarray(sig, float); n = len(sig)
    lo, hi = sig.min(), sig.max()
    pts = [(x + w * i / (n - 1), y + h - h * (v - lo) / (hi - lo + 1e-9)) for i, v in enumerate(sig)]
    path(pts[:: max(1, n // 400)], c, sw)
    return pts


def panel(letter, x, y):
    t(x, y, letter, 8.5, "bold")


# ------------------------------------------------------------------------------------------- icons
def icon_manual(x, y, s=1.0):
    w, h = 13 * MM * s, 16 * MM * s
    els.append(f'<path d="M{x},{y} h{w - 3 * MM * s} l{3 * MM * s},{3 * MM * s} v{h - 3 * MM * s} h{-w} z" fill="white" stroke="{GREY}" stroke-width="{0.6 * PT}"/>')
    els.append(f'<path d="M{x + w - 3 * MM * s},{y} v{3 * MM * s} h{3 * MM * s}" fill="none" stroke="{GREY}" stroke-width="{0.6 * PT}"/>')
    for i in range(6):
        ww = w * (0.72 if i % 3 == 2 else 0.8)
        line(x + 1.5 * MM * s, y + (4.2 + i * 1.9) * MM * s, x + 1.5 * MM * s + ww - 3 * MM * s, y + (4.2 + i * 1.9) * MM * s, MIST, 1.4)
    rect(x + 1.5 * MM * s, y + 1.4 * MM * s, 5.5 * MM * s, 1.6 * MM * s, fill=WARM, r=0.4)


def icon_fundus(cx, cy, r):
    els.append(f'<defs><radialGradient id="fg" cx="45%" cy="45%" r="60%"><stop offset="0%" stop-color="#F2B27E"/>'
               f'<stop offset="70%" stop-color="#D9774C"/><stop offset="100%" stop-color="#8E3B22"/></radialGradient></defs>')
    els.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="url(#fg)"/>')
    dx, dy = cx + r * 0.35, cy - r * 0.05
    els.append(f'<circle cx="{dx}" cy="{dy}" r="{r * 0.17}" fill="#FBE6B8"/>')
    for sgn in (-1, 1):                                    # superior / inferior vascular arcades
        els.append(f'<path d="M{dx},{dy} C{dx - 0.2 * r},{dy + sgn * 0.55 * r} {cx - 0.55 * r},{cy + sgn * 0.6 * r} {cx - 0.85 * r},{cy + sgn * 0.2 * r}" '
                   f'stroke="#7A2614" stroke-width="{0.75 * PT}" fill="none" stroke-linecap="round"/>')
        els.append(f'<path d="M{dx - 0.18 * r},{dy + sgn * 0.33 * r} C{cx - 0.1 * r},{cy + sgn * 0.75 * r} {cx - 0.3 * r},{cy + sgn * 0.85 * r} {cx - 0.45 * r},{cy + sgn * 0.82 * r}" '
                   f'stroke="#7A2614" stroke-width="{0.5 * PT}" fill="none" stroke-linecap="round"/>')
        els.append(f'<path d="M{dx},{dy} C{dx + 0.25 * r},{dy + sgn * 0.4 * r} {dx + 0.35 * r},{dy + sgn * 0.6 * r} {dx + 0.3 * r},{dy + sgn * 0.8 * r}" '
                   f'stroke="#7A2614" stroke-width="{0.45 * PT}" fill="none" stroke-linecap="round"/>')
    for (u, v) in [(-0.45, 0.05), (-0.15, -0.2), (-0.3, 0.3)]:      # microaneurysms / haemorrhages
        els.append(f'<circle cx="{cx + u * r}" cy="{cy + v * r}" r="{r * 0.045}" fill="#6E140A"/>')
    els.append(f'<circle cx="{cx - 0.05 * r}" cy="{cy}" r="{r * 0.09}" fill="#A2412A" opacity="0.6"/>')


def icon_skin(cx, cy, r):
    rect(cx - r, cy - r, 2 * r, 2 * r, fill="#EBC8AE", r=0.8)
    rng = np.random.default_rng(3); n = 28
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False); rad = r * (0.55 + 0.18 * rng.random(n))
    pts = [(cx + rr * math.cos(a), cy + rr * math.sin(a)) for a, rr in zip(ang, rad)]
    els.append(f'<path d="M{" L".join(f"{u:.1f},{v:.1f}" for u, v in pts)} Z" fill="#7B4A2E" opacity="0.85"/>')
    pts2 = [(cx + 0.55 * (u - cx), cy + 0.55 * (v - cy)) for u, v in pts]
    els.append(f'<path d="M{" L".join(f"{u:.1f},{v:.1f}" for u, v in pts2)} Z" fill="#4A2A1A" opacity="0.8"/>')


def icon_eeg(x, y, w, h, seed=0, amp=1.0, freq=1.0, c=INK):
    rng = np.random.default_rng(seed); n = 200; tt = np.linspace(0, 1, n)
    s = amp * (np.sin(2 * np.pi * 7 * freq * tt) * 0.5 + np.sin(2 * np.pi * 2.3 * freq * tt + 1) * 0.6 + 0.35 * rng.standard_normal(n))
    trace(s, x, y, w, h, c, 0.55)


def icon_text(x, y, w):
    for i, ww in enumerate([1.0, 0.92, 0.97, 0.6]):
        line(x, y + i * 2.2 * MM, x + w * ww, y + i * 2.2 * MM, "#B7B2BC", 1.6)


def icon_net(cx, cy, s=1.0, c=TEAL):
    layers = [3, 4, 4, 2]; xs = [cx + (i - 1.5) * 5 * MM * s for i in range(4)]
    nodes = []
    for i, k in enumerate(layers):
        nodes.append([(xs[i], cy + (j - (k - 1) / 2) * 3.2 * MM * s) for j in range(k)])
    for a, b in zip(nodes[:-1], nodes[1:]):
        for p in a:
            for q in b:
                line(p[0], p[1], q[0], q[1], "#A9C3CF", 0.35)
    for layer in nodes:
        for p in layer:
            els.append(f'<circle cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="{1.0 * MM * s:.1f}" fill="{c}"/>')


def icon_device(x, y, s=1.0):
    rect(x, y, 9 * MM * s, 6 * MM * s, fill="white", stroke=TEAL_D, sw=0.7, r=0.6)
    rect(x - 1.2 * MM * s, y + 6 * MM * s, 11.4 * MM * s, 1.1 * MM * s, fill=TEAL_D, r=0.4)
    path([(x + 1.5 * MM * s, y + 4.5 * MM * s), (x + 3.5 * MM * s, y + 2.2 * MM * s), (x + 5 * MM * s, y + 3.6 * MM * s),
          (x + 7.5 * MM * s, y + 1.3 * MM * s)], TEAL, 0.8)


# ------------------------------------------------------------------------------------------- canvas
els.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="white"/>')
strip = np.load("/tmp/strip.npy")
_B = np.load("/tmp/beat2.npz"); _fs = int(_B["fs"]); _on, _off, _pr = int(_B["on"]), int(_B["off"]), float(_B["pr"])
_a, _b = _on - int(0.30 * _fs), _off + int(0.36 * _fs)
beat = _B["ii"][_a:_b]; QRS_ON, QRS_OFF, P_ON = _on - _a, _off - _a, _on - _a - int(round(_pr / 1000 * _fs))

# ===== a =====
panel("a", 1 * MM, 5 * MM)
# inputs
rect(4 * MM, 8 * MM, 38 * MM, 22 * MM, fill=LIGHT, stroke=MIST)
t(6.5 * MM, 12.5 * MM, "Clinical manual", 7, "bold")
icon_manual(6.5 * MM, 14.3 * MM, 0.85)
t(19.5 * MM, 17.3 * MM, "ICDR scale\nAASM scoring manual\ndermoscopy criteria\nECG guidelines", 5.4, c=INK, ls=1.3)
rect(4 * MM, 33 * MM, 38 * MM, 27 * MM, fill=LIGHT, stroke=MIST)
t(6.5 * MM, 37.5 * MM, "Unlabelled data", 7, "bold")
icon_fundus(10.5 * MM, 44.6 * MM, 4.0 * MM); t(10.5 * MM, 51.6 * MM, "retina", 5, c=GREY, anchor="middle")
icon_skin(21 * MM, 44.6 * MM, 3.8 * MM); t(21 * MM, 51.6 * MM, "skin", 5, c=GREY, anchor="middle")
icon_text(27.5 * MM, 41.5 * MM, 11 * MM); t(33 * MM, 51.6 * MM, "text", 5, c=GREY, anchor="middle")
trace(strip[:1400], 6.5 * MM, 53.2 * MM, 15 * MM, 3.6 * MM, INK, 0.5)
icon_eeg(24.5 * MM, 53.2 * MM, 15 * MM, 3.6 * MM, seed=1)
t(14 * MM, 58.9 * MM, "ECG", 5, c=GREY, anchor="middle"); t(32 * MM, 58.9 * MM, "polysomnography", 5, c=GREY, anchor="middle")
arrow(42.6 * MM, 19 * MM, 49.4 * MM, 26 * MM); arrow(42.6 * MM, 46.5 * MM, 49.4 * MM, 40 * MM)

# teacher
rect(50 * MM, 8 * MM, 58 * MM, 52 * MM, fill="white", stroke=INK, sw=0.7)
t(79 * MM, 13 * MM, "Teacher  (run once, offline)", 7, "bold", anchor="middle")
rect(52.5 * MM, 15.5 * MM, 53 * MM, 19.5 * MM, fill=WARM_L, stroke="none")
t(54.5 * MM, 19.8 * MM, "criteria perceived", 6.3, "bold", WARM_D)
t(54.5 * MM, 23.6 * MM, "an open-weight vision–language\nor language model reads the\nmanual verbatim with each input", 5.4, ls=1.3)
icon_fundus(96.5 * MM, 25.5 * MM, 5.2 * MM)
els.append(f'<text x="{96.5 * MM}" y="{33.6 * MM}" font-family="{FONT}" font-size="{5 * PT}" fill="{WARM_D}" text-anchor="middle">“GRADE: 2”</text>')
rect(52.5 * MM, 37 * MM, 53 * MM, 21 * MM, fill=TEAL_L, stroke="none")
t(54.5 * MM, 41.3 * MM, "criteria measured", 6.3, "bold", TEAL_D)
t(54.5 * MM, 45.1 * MM, "guideline criteria measured\nfrom the waveform and\nexecuted as code", 5.4, ls=1.3)
bx, by, bw, bh = 80 * MM, 39.5 * MM, 24.5 * MM, 11.5 * MM
pts = trace(beat, bx, by, bw, bh, INK, 0.7)
n = len(beat); fs = 500
def xat(i): return bx + bw * i / (n - 1)
r_i = int(np.argmax(beat))
for (a, b, lab, col, yb) in [(P_ON, QRS_ON, f"PR {_pr:.0f} ms", WARM_D, by + bh + 1.4 * MM),
                             (QRS_ON, QRS_OFF, f"QRS {(QRS_OFF - QRS_ON) * 1000 / _fs:.0f} ms", TEAL_D, by + bh + 4.4 * MM)]:
    line(xat(a), yb, xat(b), yb, col, 0.8)
    for xx in (xat(a), xat(b)):
        line(xx, yb - 0.9 * MM, xx, yb + 0.9 * MM, col, 0.6)
    t(xat(b) + 1.0 * MM, yb + 0.7 * MM, lab, 4.6, "bold", col)
st_x = xat(QRS_OFF); st_y = pts[QRS_OFF][1]
els.append(f'<circle cx="{st_x:.1f}" cy="{st_y:.1f}" r="{0.8 * MM}" fill="none" stroke="{GOLD}" stroke-width="{0.8 * PT}"/>')
t(st_x + 1.3 * MM, st_y + 2.4 * MM, "J point / ST", 4.6, "bold", "#A8792E")
arrow(108.6 * MM, 34 * MM, 114.4 * MM, 34 * MM)

# pseudo-labels
rect(115 * MM, 20 * MM, 21 * MM, 28 * MM, fill="white", stroke=MIST)
t(125.5 * MM, 25 * MM, "Pseudo-labels", 6.6, "bold", anchor="middle")
cols = [TEAL, WARM, GOLD, SAGE, PLUM]
for i in range(6):
    yy = 28.2 * MM + i * 2.6 * MM
    rect(117.5 * MM, yy, 2 * MM, 1.7 * MM, fill=cols[(i * 3) % 5], r=0.3)
    line(120.6 * MM, yy + 0.85 * MM, 133.2 * MM - (i % 3) * 2 * MM, yy + 0.85 * MM, MIST, 1.4)
t(125.5 * MM, 46 * MM, "no human labels", 5.0, c=GREY, anchor="middle", style="italic")
arrow(136.6 * MM, 34 * MM, 142.4 * MM, 34 * MM)

# student
rect(143 * MM, 13 * MM, 38 * MM, 38 * MM, fill=TEAL_L, stroke=TEAL, sw=0.7)
t(162 * MM, 18.2 * MM, "Deployable student", 7, "bold", TEAL_D, "middle")
icon_net(156 * MM, 29.5 * MM, 0.85)
icon_device(166 * MM, 25 * MM, 1.0)
t(162 * MM, 41 * MM, "compact model · runs locally\nfixed budget, no label-based\nmodel selection", 5.2, c=INK, anchor="middle", ls=1.3)
t(162 * MM, 56.3 * MM, "gold labels: evaluation only", 5.2, c=GREY, anchor="middle", style="italic")

# ===== b =====
panel("b", 1 * MM, 67 * MM)
t(5 * MM, 67 * MM, "Six manual-defined tasks, four external cohorts", 6.6, "bold")
rows = [("Clinical text", "role / category definitions", "perceived", "—"),
        ("Retina", "ICDR scale", "perceived", "Messidor-2 (FR), IDRiD (IN)"),
        ("Skin", "dermoscopy criteria", "perceived", "ISIC 2019 BCN/MSK"),
        ("ECG", "guideline ECG criteria", "measured", "Chapman/Ningbo (CN)"),
        ("Sleep", "AASM manual", "measured", "—")]
hx = [5 * MM, 25 * MM, 55 * MM, 72 * MM]
for xx, hdr in zip(hx, ["task", "manual", "criterion", "external cohort"]):
    t(xx, 72.8 * MM, hdr, 5.2, "bold", GREY)
line(5 * MM, 74 * MM, 103 * MM, 74 * MM, MIST, 0.6)
for i, (a1, a2, a3, a4) in enumerate(rows):
    yy = 78.2 * MM + i * 6.4 * MM
    if i % 2 == 0:
        rect(4 * MM, yy - 3.8 * MM, 100 * MM, 6.0 * MM, fill="#FAF9FB", r=0.6)
    t(hx[0], yy, a1, 5.8, "bold"); t(hx[1], yy, a2, 5.6)
    col, fill = (WARM_D, WARM_L) if a3 == "perceived" else (TEAL_D, TEAL_L)
    rect(hx[2] - 0.6 * MM, yy - 2.9 * MM, 14 * MM, 3.9 * MM, fill=fill, r=1.8)
    t(hx[2] + 6.4 * MM, yy, a3, 5.4, "bold", col, "middle"); t(hx[3], yy, a4, 5.6)

# ===== c =====
panel("c", 107 * MM, 67 * MM)
t(111 * MM, 67 * MM, "Interventions on what the teacher can perceive", 6.6, "bold")
cards = [("Perceiver", "model generation\nand image resolution"), ("Input format", "ECG as an image vs\nits measured criteria"),
         ("Completeness", "criterion groups\nadded one at a time"), ("Signals", "sleep rule given EEG,\n+ EOG, + chin EMG")]
for i, (ttl, desc) in enumerate(cards):
    x0 = 108 * MM + i * 18.6 * MM; y0 = 71 * MM; cw, ch = 17.4 * MM, 31.5 * MM
    rect(x0, y0, cw, ch, fill="white", stroke=GOLD, sw=0.7)
    t(x0 + cw / 2, y0 + 4.4 * MM, ttl, 6.0, "bold", anchor="middle")
    gx, gy = x0 + 2 * MM, y0 + 7.5 * MM
    if i == 0:
        for k, (r_, c_) in enumerate([(1.6, "#E8B79F"), (2.6, "#D98C6A"), (3.6, WARM)]):
            icon_fundus(gx + (2.2 + k * 4.6) * MM, gy + 6.5 * MM, r_ * MM)
        t(x0 + cw / 2, gy + 13.3 * MM, "64 → 768 px", 4.8, c=GREY, anchor="middle")
    elif i == 1:
        rect(gx, gy + 1 * MM, 6.2 * MM, 9 * MM, fill="#FFF5F5", stroke="#F4C2C2", r=0.3)
        trace(strip[:700], gx + 0.4 * MM, gy + 3.5 * MM, 5.4 * MM, 3 * MM, INK, 0.4)
        t(gx + 3.1 * MM, gy + 12.6 * MM, "image", 4.6, c=WARM_D, anchor="middle")
        trace(beat, gx + 7.8 * MM, gy + 2.2 * MM, 5.6 * MM, 6 * MM, INK, 0.5)
        line(gx + 7.8 * MM, gy + 9.2 * MM, gx + 13.4 * MM, gy + 9.2 * MM, TEAL_D, 0.6)
        t(gx + 10.6 * MM, gy + 12.6 * MM, "measured", 4.6, c=TEAL_D, anchor="middle")
    elif i == 2:
        for k in range(5):
            hh = (2.2 + k * 1.7) * MM
            rect(gx + k * 2.7 * MM, gy + 11 * MM - hh, 2.0 * MM, hh, fill=TEAL if k == 4 else "#A9C3CF", r=0.2)
        t(x0 + cw / 2, gy + 13.3 * MM, "0.30 → 0.43", 4.8, c=GREY, anchor="middle")
    else:
        for k, (lab, sd) in enumerate([("EEG", 2), ("EOG", 4), ("EMG", 6)]):
            icon_eeg(gx + 4.6 * MM, gy + 0.6 * MM + k * 3.8 * MM, 9.0 * MM, 2.6 * MM, seed=sd, freq=1 + k, c=INK if k == 0 else TEAL)
            t(gx - 0.4 * MM, gy + 2.6 * MM + k * 3.8 * MM, lab, 4.4, c=GREY)
    t(x0 + cw / 2, y0 + 26.5 * MM, desc, 5.0, anchor="middle", ls=1.3)

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W / MM}mm" height="{H / MM}mm" viewBox="0 0 {W} {H}">'
       + "".join(els) + "</svg>")
os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, "fig1_overview.svg"), "w").write(svg)
import cairosvg
cairosvg.svg2pdf(bytestring=svg.encode(), write_to=os.path.join(OUT, "fig1_overview.pdf"))
cairosvg.svg2png(bytestring=svg.encode(), write_to=os.path.join(OUT, "fig1_overview.png"), scale=2.2)
print("fig1 written")
