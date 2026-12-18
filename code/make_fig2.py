#!/usr/bin/env python3
"""Figure 2: methodological workflow, redrawn from the revised caption (Section 2 text) at 6.5 in print width."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "figures"
DPI = int(sys.argv[2]) if len(sys.argv) > 2 else 600
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "pdf.fonttype": 42})
W, H = 6.5, 3.95
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
TEAL, GRY, GRN, PUR, RED, DRK, ORG, YEL = "#4DB8C8", "#7F7F7F", "#6DB870", "#9B7BB8", "#E8475F", "#3D3D3D", "#F78A55", "#F0B93D"
HEAD, BOX = 8.3, 7.7


def box(x, y, w, h, color, text, fs=BOX):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", facecolor=color, edgecolor="#333333", linewidth=1.0, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold", color="white", linespacing=1.15, zorder=4)


def head(x, y, text, color, ha="left"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=HEAD, fontweight="bold", fontstyle="italic", color=color, linespacing=1.1)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.4, mutation_scale=9, shrinkA=0, shrinkB=0), zorder=2)


def line(xs, ys):
    ax.plot(xs, ys, color="#333333", lw=1.4, solid_capstyle="butt", zorder=2)


bh = 0.60
c1x, c1w = 0.05, 1.18
c2x, c2w = 1.42, 0.98
c3x, c3w = 2.60, 1.32
c4x, c4w = 4.10, 1.02
c5x, c5w = 5.30, 1.15
top = 3.52
ys = [top - bh, top - 2 * bh - 0.10, top - 3 * bh - 0.20]
hy = 3.80
head(0.05, hy, "1. Data acquisition", "#2A8794")
head(c2x - 0.02, hy, "2. Harmonization", "#555555")
head(c3x, hy, "3. Standardization", "#3C7F3F")
head(c4x, hy, "4. Combination", "#5E3F7A")
head(c5x, hy, "5. Climate veto", "#B52A40")
box(c1x, ys[0], c1w, bh, TEAL, "Topography (DEM)\nUSGS 3DEP, ~10 m")
box(c1x, ys[1], c1w, bh, TEAL, "Land cover\nNLCD 2021")
box(c1x, ys[2], c1w, bh, TEAL, "Sea-level rise\nNOAA depth, 1, 2, 3 ft")
mid = (ys[0] + ys[2] + bh) / 2
box(c2x, mid - 0.45, c2w, 0.90, GRY, "Reprojection\n& resampling\n(UTM 17N, 10 m,\ncounty clip)")
xj = c1x + c1w + 0.10
for yy in ys:
    line([c1x + c1w, xj], [yy + bh / 2] * 2)
line([xj, xj], [ys[2] + bh / 2, ys[0] + bh / 2])
arrow(xj, mid, c2x, mid)
box(c3x, ys[0], c3w, bh, GRN, "Slope suitability\nlinear, \u03b8 = 10\u00b0, w = 0.20")
box(c3x, ys[1], c3w, bh, GRN, "Land-use compatibility\nw = 0.50")
box(c3x, ys[2], c3w, bh, GRN, "Distance to demand\nEuclidean, w = 0.30")
xk = c2x + c2w + 0.10
line([c2x + c2w, xk], [mid, mid])
line([xk, xk], [ys[2] + bh / 2, ys[0] + bh / 2])
for yy in ys:
    arrow(xk, yy + bh / 2, c3x, yy + bh / 2)
box(c4x, mid - 0.45, c4w, 0.90, PUR, "AHP-weighted\nlinear\ncombination\nBase score\n(CR = 0.00)", fs=7.4)
xl = c3x + c3w + 0.10
for yy in ys:
    line([c3x + c3w, xl], [yy + bh / 2] * 2)
line([xl, xl], [ys[2] + bh / 2, ys[0] + bh / 2])
arrow(xl, mid, c4x, mid)
vh = 0.80
box(c5x, top - vh, c5w, vh, RED, "Non-compensatory\nveto: V(x) = 0 if\ninundated at 2 ft\n(incl. water at MHHW),\nelse V(x) = 1", fs=6.9)
si_h = 0.72
si_y = 1.78
box(c5x, si_y, c5w, si_h, DRK, "Final suitability\nindex\nSI = Base \u00d7 V(x)", fs=7.4)
xe = c4x + c4w + 0.09
line([c4x + c4w, xe], [mid, mid])
line([xe, xe], [mid, top - vh / 2])
arrow(xe, top - vh / 2, c5x, top - vh / 2)
arrow(c5x + c5w / 2, top - vh, c5x + c5w / 2, si_y + si_h)
ob_y, ob_h, ow = 0.12, 0.80, 1.25
box(0.05, ob_y, ow, ob_h, ORG, "Morphological filter\ncandidate raster\nclusters \u2265 1 ha")
box(0.05 + ow + 0.18, ob_y, ow, ob_h, ORG, "Distance to mapped\ninundation boundary\n(500 m buffer)", fs=7.4)
box(0.05 + 2 * (ow + 0.18), ob_y, ow, ob_h, ORG, "Demand proximity\nEDT to demand\n(500 m / 2 km)", fs=7.4)
arrow(0.05 + ow, ob_y + ob_h / 2, 0.05 + ow + 0.18, ob_y + ob_h / 2)
arrow(0.05 + 2 * ow + 0.18, ob_y + ob_h / 2, 0.05 + 2 * ow + 0.36, ob_y + ob_h / 2)
yb = 1.38
xm = c5x + c5w / 2
line([xm, xm], [si_y, yb])
line([0.05 + ow / 2, xm], [yb, yb])
arrow(0.05 + ow / 2, yb, 0.05 + ow / 2, ob_y + ob_h)
head(0.05 + ow / 2 + 0.14, 1.14, "6. Post-processing", "#A8501F")
box(c5x - 0.04, ob_y, c5w + 0.04, ob_h, YEL, "OAT and Monte\nCarlo weights,\nthresholds,\nplant check", fs=7.4)
arrow(xm, yb, xm, ob_y + ob_h)
head(xm - 0.14, 1.14, "7. Sensitivity and plausibility", "#9A7416", ha="right")
fig.savefig(f"{OUT}/Figure1_workflow.png", dpi=DPI, facecolor="white")
fig.savefig(f"{OUT}/Figure1_workflow.pdf", facecolor="white")
print("wrote Figure1_workflow")
