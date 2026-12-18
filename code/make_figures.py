#!/usr/bin/env python3
"""Figures 2 to 8 and S1 for the R1 revision, drawn at their final printed size
(6.5 in for multi-panel figures) so that the type sizes below are the sizes that print.
One map style: white background, county outline (TIGER/Line), km axes, scale bar, north arrow.
Type sizes (pt): ticks 8.5, axis labels 9.5 bold, legends 8.5, scale bar 9 bold, panel letters 13 bold."""
import os, csv, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MultipleLocator
import geopandas as gpd
import matplotlib.patheffects as pe
from scipy.ndimage import maximum_filter

RES = os.environ.get("FIG_RES", "results") .rstrip("/") + "/"
DATA_DIR = os.environ.get("FIG_DATA", "data")
OUT = sys.argv[1] if len(sys.argv) > 1 else "figures"
DPI = int(sys.argv[2]) if len(sys.argv) > 2 else 600
os.makedirs(OUT, exist_ok=True)
TICK, LAB, LEG, SCALE, PANEL = 8.5, 9.5, 8.5, 9.0, 13.0
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": TICK, "axes.linewidth": 0.7, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.labelsize": LAB, "axes.labelweight": "bold", "xtick.labelsize": TICK, "ytick.labelsize": TICK,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.fontsize": LEG, "xtick.direction": "out", "ytick.direction": "out",
})
OI = np.array([[0, 0, 0], [230, 159, 0], [86, 180, 233], [0, 158, 115], [240, 228, 66], [0, 114, 178], [213, 94, 0], [204, 121, 167]]) / 255
GREY = np.array([0.80, 0.80, 0.80])
d = np.load(RES + "figdata.npz")
x, y = d["x"], d["y"]
S = int(d["stride"])
half = 5.0 * S
EXT = [(x[0] - half) / 1000, (x[-1] + half) / 1000, (y[-1] - half) / 1000, (y[0] + half) / 1000]
cty = gpd.read_file(os.environ.get("FIG_COUNTY", "tl_2024_us_county.shp"), where="GEOID='12086'").to_crs("EPSG:26917")
geom = cty.geometry.iloc[0]
polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]


def outline(ax):
    for p in polys:
        xs, ys = p.exterior.xy
        ax.plot(np.array(xs) / 1000, np.array(ys) / 1000, color="#333333", lw=0.6, zorder=5)
        for h in p.interiors:
            xs, ys = h.xy
            ax.plot(np.array(xs) / 1000, np.array(ys) / 1000, color="#333333", lw=0.5, zorder=5)


def furniture(ax, scale_km=10):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    dx, dy = x1 - x0, y1 - y0
    xs, ys = x0 + 0.05 * dx, y0 + 0.045 * dy
    halo = [pe.withStroke(linewidth=5.5, foreground="white")]
    ax.plot([xs, xs + scale_km], [ys, ys], "k-", lw=3.0, solid_capstyle="butt", zorder=10, path_effects=halo)
    ax.text(xs + scale_km / 2, ys + 0.018 * dy, f"{scale_km:g} km", ha="center", va="bottom", fontsize=SCALE, fontweight="bold", zorder=10,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.9))
    xn, yn = x1 - 0.05 * dx, y1 - 0.20 * dy
    ax.add_patch(Rectangle((xn - 0.045 * dx, yn - 0.012 * dy), 0.09 * dx, 0.155 * dy, facecolor="white", edgecolor="none", alpha=0.85, zorder=9))
    ax.annotate("", xy=(xn, yn + 0.085 * dy), xytext=(xn, yn), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.4, mutation_scale=11), zorder=11)
    ax.text(xn, yn + 0.095 * dy, "N", ha="center", va="bottom", fontsize=SCALE, fontweight="bold", zorder=10,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.9))


def mappanel(ax, img, cmap, vmin, vmax, letter=None, scale_km=10, extent=EXT, county=True, ylab=True, xstep=20, ystep=20):
    m = np.ma.masked_invalid(img)
    ax.set_facecolor("white")
    im = ax.imshow(m, extent=extent, origin="upper", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest", zorder=1)
    if county:
        outline(ax)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.xaxis.set_major_locator(MultipleLocator(xstep))
    ax.yaxis.set_major_locator(MultipleLocator(ystep))
    ax.set_xlabel("Easting (km)")
    if ylab:
        ax.set_ylabel("Northing (km)")
    else:
        ax.tick_params(labelleft=False)
    if letter:
        ax.text(0.015, 0.985, letter, transform=ax.transAxes, ha="left", va="top", fontsize=PANEL, fontweight="bold", zorder=12,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85))
    furniture(ax, scale_km)
    return im


def inset_cbar(fig, ax, im, label, ticks=None, loc=(0.46, 0.085, 0.50, 0.028), box=True):
    if box:
        ax.add_patch(Rectangle((loc[0] - 0.04, loc[1] - 0.095), loc[2] + 0.08, loc[3] + 0.095 + 0.10, transform=ax.transAxes,
                               facecolor="white", edgecolor="#666666", linewidth=0.6, alpha=0.93, zorder=19))
    cax = ax.inset_axes(list(loc), zorder=20)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=ticks)
    cb.set_label(label, fontsize=LAB, fontweight="bold", labelpad=3)
    cb.ax.xaxis.set_label_position("top")
    cb.ax.tick_params(labelsize=TICK, length=5, width=0.6, direction="inout")
    cb.outline.set_linewidth(0.6)
    return cb


def catlegend(ax, colors, labels, loc="lower right", anchor=None):
    h = [Patch(facecolor=c, edgecolor="#555555", linewidth=0.5, label=l) for c, l in zip(colors, labels)]
    kw = dict(handles=h, loc=loc, frameon=True, fancybox=False, edgecolor="#666666", fontsize=LEG, borderpad=0.5,
              handlelength=1.1, handleheight=0.9, labelspacing=0.3, handletextpad=0.5)
    if anchor:
        kw["bbox_to_anchor"] = anchor
    lg = ax.legend(**kw)
    lg.set_zorder(25)
    lg.get_frame().set_linewidth(0.6)
    return lg


def finish_ticks(fig):
    """Tick rule: sides with tick labels get ticks that cross the axis (inside and outside);
    sides without labels (mirrored top/right, shared-axis panels) get inside-only ticks."""
    for ax in list(fig.axes):
        if not ax.axison:
            continue
        xl = ax.xaxis.get_tick_params(which="major").get("labelbottom", True)
        yl = ax.yaxis.get_tick_params(which="major").get("labelleft", True)
        ax.tick_params(axis="x", which="major", bottom=True, top=False, direction="inout" if xl else "in", length=5 if xl else 3, width=0.7)
        ax.tick_params(axis="y", which="major", left=True, right=False, direction="inout" if yl else "in", length=5 if yl else 3, width=0.7)
        x0, x1 = sorted(ax.get_xlim()); y0, y1 = sorted(ax.get_ylim())
        xt = [t for t in ax.get_xticks() if x0 - 1e-9 <= t <= x1 + 1e-9]
        yt = [t for t in ax.get_yticks() if y0 - 1e-9 <= t <= y1 + 1e-9]
        sx = ax.secondary_xaxis("top"); sx.set_xticks(xt); sx.tick_params(direction="in", length=3, width=0.7, labeltop=False)
        sy = ax.secondary_yaxis("right"); sy.set_yticks(yt); sy.tick_params(direction="in", length=3, width=0.7, labelright=False)
        for sec in (sx, sy):
            for sp in sec.spines.values():
                sp.set_visible(False)


def save(fig, name):
    finish_ticks(fig)
    fig.savefig(f"{OUT}/{name}.png", dpi=DPI, facecolor="white")
    fig.savefig(f"{OUT}/{name}.pdf", facecolor="white")
    plt.close(fig)
    print("wrote", name, flush=True)


seq = plt.get_cmap("viridis")
cats = lambda cols: ListedColormap(cols)
W = 6.5
SINGLE = 5.2

# ---- Figure 3. Inputs (manual layout: maps on top, legend / colorbar strip underneath)
ML, GAP, MR, MB, STRIP = 0.62, 0.14, 0.04, 0.50, 0.95
pw = (W - ML - MR - 2 * GAP) / 3
asp = (EXT[1] - EXT[0]) / (EXT[3] - EXT[2])
ph = pw / asp
H3 = MB + STRIP + ph + 0.04
fig = plt.figure(figsize=(W, H3))
axs = []
for k in range(3):
    axs.append(fig.add_axes([(ML + k * (pw + GAP)) / W, (MB + STRIP) / H3, pw / W, ph / H3]))
im = mappanel(axs[0], d["dem"], seq, 0, 5, "(a)")
for r_ in csv.DictReader(open(os.path.join(DATA_DIR, "wwtp_locations.csv"))):
    axs[0].plot(float(r_["Easting"]) / 1000, float(r_["Northing"]) / 1000, "^", mfc=OI[6], mec="k", ms=5.5, mew=0.7, zorder=15)
c3 = [GREY, OI[2], OI[3], OI[1], OI[6]]
mappanel(axs[1], d["lcm"], cats(c3), -0.5, 4.5, "(b)", ylab=False)
mappanel(axs[2], d["infl"], cats([[1, 1, 1], OI[5]]), 0, 1, "(c)", ylab=False)
for a_ in axs[1:]:
    a_.tick_params(labelleft=False)
# strip under each panel
cax = fig.add_axes([(ML + 0.12) / W, 0.55 / H3, (pw - 0.24) / W, 0.10 / H3])
cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 1, 2, 3, 4, 5])
cb.set_label("Elevation (m)", fontsize=LAB, fontweight="bold", labelpad=2)
cb.ax.xaxis.set_label_position("top")
cb.ax.tick_params(labelsize=TICK, length=5, width=0.6, direction="inout")
cb.outline.set_linewidth(0.6)
def strip_legend(k, colors, labels, ncol):
    sax = fig.add_axes([(ML + k * (pw + GAP)) / W, 0.18 / H3, pw / W, 0.74 / H3])
    sax.axis("off")
    h = [Patch(facecolor=c, edgecolor="#555555", linewidth=0.5, label=l) for c, l in zip(colors, labels)]
    sax.legend(handles=h, loc="center", ncol=ncol, frameon=False, fontsize=LEG, handlelength=1.0, handleheight=0.9,
               labelspacing=0.25, handletextpad=0.4, columnspacing=0.8, borderpad=0.1)
strip_legend(1, c3, ["Other", "Open space", "Low int.", "Medium int.", "High int."], 2)
strip_legend(2, [[1, 1, 1], OI[5]], ["Not inundated", "Inundated"], 1)
from matplotlib.lines import Line2D
pax = fig.add_axes([ML / W, 0.02 / H3, pw / W, 0.26 / H3]); pax.axis("off")
pax.legend(handles=[Line2D([0], [0], marker="^", color="none", mfc=OI[6], mec="k", mew=0.7, ms=7, label="Wastewater treatment plant")],
           loc="center", frameon=False, fontsize=LEG, handletextpad=0.4, borderpad=0.1)
for h_ in axs[2].get_children():
    pass
save(fig, "Figure2_inputs")

# ---- Figure 4. Suitability and Climate Trap
fig, axs = plt.subplots(1, 2, figsize=(W, 3.85), sharey=True)
im = mappanel(axs[0], d["si"], seq, 0, 1, "(a)")
inset_cbar(fig, axs[0], im, "Suitability index", ticks=[0, 0.5, 1])
c4 = [GREY, OI[6]]
tz_disp = np.where(maximum_filter(np.nan_to_num(d["tz"]) == 1, size=3), 1.0, d["tz"])  # trap cells drawn one display cell wider
mappanel(axs[1], tz_disp, cats(c4), 0, 1, "(b)", ylab=False)
catlegend(axs[1], c4, ["Other land", "Climate Trap"], loc="lower right", anchor=(1.0, 0.07))
fig.subplots_adjust(left=0.095, right=0.995, top=0.99, bottom=0.115, wspace=0.05)
save(fig, "Figure3_suitability_trap")

# ---- Figure 5. Morphology (manual layout)
fx, fy = d["f5_x"], d["f5_y"]
e5 = [(fx[0] - 5) / 1000, (fx[-1] + 5) / 1000, (fy[-1] - 5) / 1000, (fy[0] + 5) / 1000]
H5 = 3.95
fig = plt.figure(figsize=(W, H5))
ax_a = fig.add_axes([0.80 / W, 0.62 / H5, 2.55 / W, 2.55 / H5])
hb = 2.85
wb = hb * (EXT[1] - EXT[0]) / (EXT[3] - EXT[2])
ax_b = fig.add_axes([(W - 0.05 - wb) / W, 0.62 / H5, wb / W, hb / H5])
im = mappanel(ax_a, d["f5_si"], seq, 0, 1, "(a)", scale_km=0.5, extent=e5, county=False, xstep=0.5, ystep=0.5)
ax_a.set_xticks(np.arange(572, 573.8, 0.5))
ax_a.set_xticklabels(["572.0", "572.5", "573.0", "573.5"])
cax = fig.add_axes([(0.80 + 0.45) / W, (0.62 + 2.55 + 0.30) / H5, 1.65 / W, 0.11 / H5])
cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
cb.set_label("Suitability index", fontsize=LAB, fontweight="bold", labelpad=2)
cb.ax.xaxis.set_label_position("top")
cb.ax.xaxis.set_ticks_position("bottom")
cb.ax.tick_params(labelsize=TICK, length=5, width=0.6, direction="inout")
cb.outline.set_linewidth(0.6)
c5 = [GREY, OI[6], OI[3]]
mappanel(ax_b, d["mz"], cats(c5), -0.5, 2.5, "(b)")
catlegend(ax_b, c5, ["Other land", "Removed (<1 ha)", "Retained (\u22651 ha)"], loc="lower right", anchor=(1.0, 0.07))
ax_b.add_patch(Rectangle((e5[0], e5[2]), e5[1] - e5[0], e5[3] - e5[2], fill=False, edgecolor="k", lw=1.2, zorder=12))
save(fig, "Figure4_morphology")

# ---- Figure 6. Land-cover composition
T5 = list(csv.DictReader(open(RES + "Table5_landcover.csv")))
a = [float(r["pct_of_developed"]) for r in T5]
b = [float(r["pct_of_high"]) for r in T5]
fig, ax = plt.subplots(figsize=(3.7, 3.35))
xx = np.arange(4)
ax.set_axisbelow(True)
ax.grid(axis="y", color="#d9d9d9", lw=0.6)
ax.bar(xx - 0.2, a, 0.4, color=GREY, edgecolor="#777777", linewidth=0.5, label="Regional availability")
ax.bar(xx + 0.2, b, 0.4, color=OI[3], edgecolor="#1b6b53", linewidth=0.5, label="High-suitability land")
ax.set_xticks(xx)
ax.set_xticklabels(["Open\nspace", "Low\nintensity", "Medium\nintensity", "High\nintensity"])
ax.set_xlabel("Developed land-cover class (NLCD)")
ax.set_ylabel("Land composition (%)")
ax.set_ylim(0, 60)
ax.set_yticks(range(0, 61, 10))
ax.tick_params(top=True, right=True, labeltop=False, labelright=False)
ax.legend(loc="upper left", frameon=True, fancybox=False, edgecolor="#666666", borderaxespad=0.5)
fig.subplots_adjust(left=0.17, right=0.97, top=0.97, bottom=0.25)
save(fig, "Figure5_landcover")

# ---- Figure 7. Proximity
seq4 = [GREY, [0.78, 0.86, 0.94], [0.42, 0.68, 0.84], [0.13, 0.40, 0.67]]
fig, axs = plt.subplots(1, 2, figsize=(W, 3.85), sharey=True)
mappanel(axs[0], d["bz"], cats(seq4), -0.5, 3.5, "(a)")
catlegend(axs[0], seq4, ["Other land", "> 1,500 m", "500 to 1,500 m", "\u2264 500 m"], loc="lower right", anchor=(1.0, 0.07))
mappanel(axs[1], d["pz"], cats(seq4), -0.5, 3.5, "(b)", ylab=False)
catlegend(axs[1], seq4, ["Other land", "Low (> 2 km)", "Moderate", "High (\u2264 500 m)"], loc="lower right", anchor=(1.0, 0.07))
fig.subplots_adjust(left=0.095, right=0.995, top=0.99, bottom=0.115, wspace=0.05)
save(fig, "Figure6_proximity")

# ---- Figure 8. OAT (common y scale, boxed axes)
w0 = [0.5, 0.3, 0.2]
names = ["landuse", "distance", "slope"]
xl = ["Land-use weight", "Distance weight", "Slope weight"]
fig, axs = plt.subplots(1, 3, figsize=(W, 2.65), sharey=True)
for i, nm in enumerate(names):
    rows = list(csv.DictReader(open(RES + f"TableS5_OAT_{nm}_varied.csv")))
    xv = [float(r[["w_landuse", "w_distance", "w_slope"][i]]) for r in rows]
    yv = [float(r["area_km2"]) for r in rows]
    ax = axs[i]
    ax.set_axisbelow(True)
    ax.plot(xv, yv, "-o", color=OI[5], mfc=OI[5], ms=3.5, lw=1.4)
    ax.axvline(w0[i], color="#4d4d4d", ls="--", lw=1.0)
    ax.set_xlabel(xl[i])
    ax.text(0.04, 0.96, "(" + "abc"[i] + ")", transform=ax.transAxes, ha="left", va="top", fontsize=PANEL, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.tick_params(top=True, right=True, labeltop=False, labelright=False)
axs[0].set_ylabel("High-suitability area (km$^2$)")
axs[0].set_ylim(0, 4200)
axs[0].set_yticks([0, 1000, 2000, 3000, 4000])
fig.subplots_adjust(left=0.115, right=0.985, top=0.98, bottom=0.20, wspace=0.12)
save(fig, "Figure7_OAT")

# ---- Figure 9. Policy zones
zc = [GREY, [0.35, 0.35, 0.35], OI[3], OI[1], OI[6]]
fig, ax = plt.subplots(figsize=(SINGLE, 5.0))
zone_disp = np.where(maximum_filter(np.nan_to_num(d["zone"]) == 4, size=3), 4.0, d["zone"])  # Climate Trap drawn one display cell wider
mappanel(ax, zone_disp, cats(zc), -0.5, 4.5)
catlegend(ax, zc, ["Other land", "Urban core", "Grey space", "Coastal buffer", "Climate Trap"], loc="center right", anchor=(1.0, 0.40))
fig.subplots_adjust(left=0.15, right=0.98, top=0.98, bottom=0.10)
save(fig, "Figure8_policy_zones")

# ---- Figure S1. Monte Carlo frequency
s1 = np.load(RES + "figdata_s1.npz")["s1"]
fig, ax = plt.subplots(figsize=(SINGLE, 5.0))
im = mappanel(ax, s1, seq, 0, 1)
inset_cbar(fig, ax, im, "Selection frequency", ticks=[0, 0.5, 1], loc=(0.56, 0.085, 0.40, 0.028))
fig.subplots_adjust(left=0.15, right=0.98, top=0.98, bottom=0.10)
save(fig, "FigureS1_MC_frequency")
