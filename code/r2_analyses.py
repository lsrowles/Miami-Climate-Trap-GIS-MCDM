#!/usr/bin/env python3
"""
r2_analyses.py (R2 revision, CACINT-D-26-00972)

Additional analyses requested in the second review round. It reads the aligned 10 m rasters
written by prep_rasters.py and prep_extra.py and the cache written by pipeline_numpy.py
(B.npy = base score, dist_dem.npy), and writes tables to PIPE_OUT/r2/.

  A  Climate Trap area as a function of sea level (0.5 ft steps)              -> TableS10
  B  Depth of inundation inside the Climate Trap, three cases                 -> TableS11
  C  Depth-graded veto (linear penalty to zero at d_max)                      -> TableS12
  D  Elevation-error propagation (independent per-cell error, systematic offset) -> TableS13
  E  Combined uncertainty (weights x elevation error x case)                  -> TableS14
  F  Decision metrics: clusters eliminated or trimmed, overlap among cases,
     stability of the largest clusters, mean suitability and distance to demand -> TableS15, S16
  G  Overlay with FEMA Special Flood Hazard Areas                             -> TableS17
  H  Monte Carlo summary with bootstrap interval for the median               -> TableS18

Environment: PIPE_DATA (aligned rasters), PIPE_OUT (results), PIPE_WL (Dirichlet weight draws).
"""
import os, sys, time, json, gc
import numpy as np
import rasterio
from scipy import ndimage as ndi

DATA = os.environ["PIPE_DATA"]
OUT = os.path.join(os.environ["PIPE_OUT"], "r2")
CACHE = os.path.join(os.environ["PIPE_OUT"], "cache")
WL = os.environ["PIPE_WL"]
FLAG_MODE = os.environ.get("PIPE_FLAG_MODE", "water")   # see pipeline_numpy.py
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
F32 = np.float32
RNG = np.random.default_rng(20261218)
LEVELS_FT = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
FT = 0.3048
TAU = F32(0.70)
W0 = [0.50, 0.30, 0.20]
THETA = 10.0
DMAX = 5000.0
N_DRAWS = int(os.environ.get("R2_DRAWS", 300))
N_COMB = int(os.environ.get("R2_COMB", 300))


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def read_tif(name):
    with rasterio.open(os.path.join(DATA, name)) as s:
        return s.read(1), s.transform


def write_csv(name, header, rows, fmt="%.6g"):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join('"%s"' % v if isinstance(v, str) else (fmt % v) for v in r) + "\n")


def label8(mask):
    lab, n = ndi.label(mask, structure=np.ones((3, 3), dtype=int))
    cnt = np.bincount(lab.ravel(), minlength=n + 1)
    return lab, n, cnt


def pct(v, p):
    """MATLAB/Octave prctile (Hyndman-Fan type 5), as in pipeline_numpy.py."""
    return float(np.percentile(v, p, method="hazen"))


# ------------------------------------------------------------------ load
log("config", dict(N_DRAWS=N_DRAWS, N_COMB=N_COMB, FLAG_MODE=FLAG_MODE, DATA=DATA))
log("loading")
nlcd, tr = read_tif("nlcd_10m.tif")
nlcd = nlcd.astype(np.uint8)
cell_m = float(tr.a)
cell_km2 = cell_m ** 2 / 1e6
km2 = lambda n: float(n) * cell_km2
county = read_tif("county_mask_10m.tif")[0] == 1
dem = read_tif("dem_10m.tif")[0].astype(np.float32)
dem[dem <= -9990] = np.nan
terr = county & np.isfinite(dem) & (nlcd != 11) & (nlcd != 0)
H, W = dem.shape
mc1 = int(np.ceil(1.0 / (cell_m ** 2 / 1e4) - 1e-9))   # cells in 1 ha
B = np.load(os.path.join(CACHE, "B.npy"))
pre_hi = (B >= TAU) & terr
A_terr = km2(terr.sum())
A_prehi = km2(pre_hi.sum())
log(f"terr {A_terr:.2f} km2, pre-veto high {A_prehi:.2f} km2")

depth = {}   # only the three named cases are kept in memory as depth grids
L = np.zeros((H, W), dtype=np.int8)   # index (1..9) of the first level at which the cell is inundated
lvl_rows = []
for k, ft in enumerate(LEVELS_FT):
    nm = ("%.1f" % ft).replace(".", "p")
    p = f"slr_{nm}ft_10m.tif" if ft not in (1.0, 2.0, 3.0) else f"slr_{int(ft)}ft_10m.tif"
    if not os.path.isfile(os.path.join(DATA, p)):
        log("missing", p)
        continue
    d = read_tif(p)[0].astype(F32)
    d[~np.isfinite(d) | (d < 0)] = 0
    fl = d >= 50
    if FLAG_MODE == "dry":
        d[fl] = 0
    wet = (d > 0) & ~fl if FLAG_MODE == "water" else d > 0
    if ft == 2.0:
        FLM = fl if FLAG_MODE == "water" else np.zeros(d.shape, dtype=bool)
    newly = wet & (L == 0)
    L[newly] = k + 1
    trap = pre_hi & wet
    lvl_rows.append([ft, km2((terr & wet).sum()), km2(trap.sum()), 100 * km2(trap.sum()) / A_prehi])
    if ft in (1.0, 2.0, 3.0):
        depth[ft] = d
    del d, wet, newly, trap
    gc.collect()
write_csv("TableS10_trap_vs_level.csv", ["sea_level_ft_above_MHHW", "inundated_land_km2", "trap_km2", "trap_pct_of_preveto_high"], lvl_rows)
log("A done", [round(r[2], 2) for r in lvl_rows])

# ------------------------------------------------------------------ B depth inside the trap
d2 = depth[2.0]
V = {ft: depth[ft] <= 0 for ft in (1.0, 2.0, 3.0)}
cls = [(0, 0.15), (0.15, 0.30), (0.30, 0.60), (0.60, 1.0), (1.0, 1e9)]
rows = []
for ft in (1.0, 2.0, 3.0):
    dd = depth[ft][pre_hi & ~V[ft] & ~FLM]
    row = [ft, km2(dd.size), float(np.median(dd)) if dd.size else 0, pct(dd, 90) if dd.size else 0, float(dd.max()) if dd.size else 0]
    for lo, hi_ in cls:
        row.append(km2(((dd > lo) & (dd <= hi_)).sum()))
    rows.append(row)
write_csv("TableS11_trap_depth.csv", ["sea_level_ft", "trap_km2", "median_depth_m", "p90_depth_m", "max_depth_m",
                                      "km2_0_0.15m", "km2_0.15_0.30m", "km2_0.30_0.60m", "km2_0.60_1.0m", "km2_gt_1.0m"], rows)
log("B done")

# ------------------------------------------------------------------ C graded veto
lab, nl, cnt = label8(pre_hi & V[2.0])
good = cnt >= mc1
good[0] = False
n_bin = int(good.sum())
a_bin = km2(cnt[good].sum())
hi_bin = pre_hi & V[2.0]
rows = [["binary veto (baseline)", 0.0, km2(hi_bin.sum()), n_bin, a_bin, float(B[hi_bin].mean()), 0.0, 0.0]]
del lab, cnt, good
for dmax in (0.30, 0.60, 1.00):
    f = np.clip(1.0 - d2 / F32(dmax), 0, 1).astype(F32)
    SIg = B * f
    hg = (SIg >= TAU) & terr
    lab, nl, cnt = label8(hg)
    good = cnt >= mc1
    good[0] = False
    rows.append([f"linear penalty, d_max = {dmax:.2f} m", dmax, km2(hg.sum()), int(good.sum()), km2(cnt[good].sum()),
                 float(SIg[hg].mean()), km2((hi_bin & ~hg).sum()), km2((hg & ~hi_bin).sum())])
    del f, SIg, hg, lab, cnt, good
    gc.collect()
write_csv("TableS12_graded_veto.csv", ["veto", "d_max_m", "high_area_km2", "clusters_1ha", "clusters_area_km2",
                                        "mean_SI_of_high", "high_lost_vs_binary_km2", "high_gained_vs_binary_km2"], rows)
log("C done")
del d2
gc.collect()

# ------------------------------------------------------------------ slope and scores for the Monte Carlo subset
log("slope")
S_s = np.empty((H, W), dtype=F32)
step = 500
for r0 in range(0, H, step):
    r1 = min(H, r0 + step)
    a0, a1 = max(0, r0 - 1), min(H, r1 + 1)
    blk = dem[a0:a1].astype(np.float64)
    gy = np.gradient(blk, cell_m, axis=0)
    gx = np.gradient(blk, cell_m, axis=1)
    sl = np.degrees(np.arctan(np.hypot(gx, gy)))[r0 - a0:r1 - a0]
    ss = 1.0 - sl / THETA
    ss = np.clip(ss, 0, 1)
    ss[~np.isfinite(ss)] = 0
    S_s[r0:r1] = ss.astype(F32)
del dem, blk, gx, gy, sl, ss
dist_dem = np.load(os.path.join(CACHE, "dist_dem.npy"), mmap_mode="r")
lut = np.zeros(256, dtype=F32)
lut[21], lut[22], lut[23], lut[24] = 1.0, 0.8, 0.5, 0.2

# ---- criterion dependence (reviewer: are the criteria independent?) on a random sample of terrestrial cells
log("criterion correlations")
from scipy.stats import spearmanr
tidx = np.flatnonzero(terr.ravel())
samp = RNG.choice(tidx, size=min(2_000_000, tidx.size), replace=False)
c_l = lut[nlcd.ravel()[samp]]
c_d = np.clip(1.0 - np.asarray(dist_dem).ravel()[samp] / F32(DMAX), 0, 1)
c_s = S_s.ravel()[samp]
cm = np.zeros((3, 3))
cols = [c_l, c_d, c_s]
for i in range(3):
    for j in range(3):
        cm[i, j] = 1.0 if i == j else spearmanr(cols[i], cols[j])[0]
write_csv("TableS19_criterion_correlation.csv", ["criterion", "land_use", "distance", "slope"],
          [["land_use", *cm[0]], ["distance", *cm[1]], ["slope", *cm[2]]], fmt="%.4f")
# land-use score by demand class: share of demand cells (NLCD 23, 24) among cells with distance score 1
dmask = np.isin(nlcd.ravel()[samp], (23, 24))
log("corr", np.round(cm, 3).tolist(), "n", samp.size)
del samp, c_l, c_d, c_s, cols, dmask, tidx
gc.collect()

sub = terr & (L > 0)
idx = np.flatnonzero(sub.ravel())
nsub = idx.size
Ls = L.ravel()[idx].astype(np.float32)
Sl = lut[nlcd.ravel()[idx]]
Sd = np.clip(1.0 - np.asarray(dist_dem).ravel()[idx] / F32(DMAX), 0, 1).astype(F32)
Ss = S_s.ravel()[idx]
del S_s
Bs = (F32(W0[0]) * Sl + F32(W0[1]) * Sd + F32(W0[2]) * Ss)
log(f"MC subset: {nsub} cells ({km2(nsub):.1f} km2)")
# check: baseline trap from the subset must equal the pipeline value
for ft in (1.0, 2.0, 3.0):
    chk = km2(((Bs >= TAU) & (Ls <= {1.0: 2, 2.0: 4, 3.0: 6}[ft])).sum())
    log(f"  check trap at {ft} ft from subset: {chk:.2f} km2")

LEVEL_FT = np.array([0] + LEVELS_FT, dtype=np.float32)


def flooded(h_ft, sigma_m, offset_m=0.0, ii=None):
    """Boolean for the subset cells `ii` (default all): cell inundated at sea level h_ft once its ground
    height is perturbed by N(offset, sigma) metres. Within a half-foot bin the true threshold is uniform."""
    Lq = Ls if ii is None else Ls[ii]
    n = Lq.size
    hi_lv = LEVEL_FT[Lq.astype(np.int16)]
    thr = hi_lv - 0.5 + RNG.random(n, dtype=np.float32) * 0.5      # ft, level at which the cell floods
    err = offset_m / FT
    if sigma_m > 0:
        err = err + RNG.standard_normal(n, dtype=np.float32) * (sigma_m / FT)
    return thr + err <= h_ft


LV = {1.0: 2, 2.0: 4, 3.0: 6}     # level index of the 1, 2 and 3 ft grids
CASES = ((1.0, "1-ft"), (2.0, "2-ft (baseline)"), (3.0, "3-ft"))

# ------------------------------------------------------------------ D elevation error
log("D elevation error")
bh = np.flatnonzero(Bs >= TAU)
rows = []
for h_ft, nm in CASES:
    det = km2((Ls[bh] <= LV[h_ft]).sum())
    rows.append([nm, 0.00, "none", det, det, det, det])
    for sg in (0.05, 0.10, 0.15, 0.20):
        a_ = np.array([km2(flooded(h_ft, sg, 0.0, bh).sum()) for _ in range(N_DRAWS)])
        rows.append([nm, sg, "independent per cell", a_.mean(), pct(a_, 5), pct(a_, 50), pct(a_, 95)])
    for off in (-0.10, 0.10):
        a_ = np.array([km2(flooded(h_ft, 0.0, off, bh).sum()) for _ in range(20)])
        rows.append([nm, abs(off), f"systematic {'+' if off > 0 else '-'}{abs(off):.2f} m", a_.mean(), pct(a_, 5), pct(a_, 50), pct(a_, 95)])
write_csv("TableS13_elevation_error.csv", ["case", "sigma_or_offset_m", "error_type", "trap_mean_km2", "p5_km2", "median_km2", "p95_km2"], rows)
log("D done")

# ------------------------------------------------------------------ E combined uncertainty
log("E combined")
WLm = np.loadtxt(WL, delimiter=",")
comb = {nm: [] for _, nm in CASES}
wonly = {nm: [] for _, nm in CASES}
prob_cnt = np.zeros(nsub, dtype=np.uint16)
for r in range(N_COMB):
    w = WLm[r % WLm.shape[0]]
    sc = F32(w[0]) * Sl + F32(w[1]) * Sd + F32(w[2]) * Ss
    sel = np.flatnonzero(sc >= TAU)
    for h_ft, nm in CASES:
        wonly[nm].append(km2((Ls[sel] <= LV[h_ft]).sum()))
        f_ = flooded(h_ft, 0.10, 0.0, sel)
        comb[nm].append(km2(f_.sum()))
        if h_ft == 2.0:
            prob_cnt[sel[f_]] += 1
rows, rowsW = [], []
for h_ft, nm in CASES:
    det = km2((Ls[bh] <= LV[h_ft]).sum())
    o = np.array(comb[nm]); wo = np.array(wonly[nm])
    rows.append([nm, det, o.mean(), pct(o, 5), pct(o, 50), pct(o, 95), float(o.min()), float(o.max())])
    rowsW.append([nm, wo.mean(), pct(wo, 5), pct(wo, 50), pct(wo, 95)])
write_csv("TableS14_combined_uncertainty.csv", ["case", "deterministic_km2", "mean_km2", "p5_km2", "median_km2", "p95_km2", "min_km2", "max_km2"], rows)
write_csv("TableS14b_weights_only.csv", ["case", "mean_km2", "p5_km2", "median_km2", "p95_km2"], rowsW)
np.savez_compressed(os.path.join(OUT, "comb_draws.npz"), **{k.split()[0]: np.array(v) for k, v in comb.items()})
P = prob_cnt.astype(np.float32) / N_COMB
rowsP = []
for lo, hi_, lab_ in ((0.9, 1.01, ">= 0.9"), (0.5, 0.9, "0.5 to < 0.9"), (0.1, 0.5, "0.1 to < 0.5"), (1e-9, 0.1, "> 0 to < 0.1")):
    m_ = (P >= lo) & (P < hi_)
    rowsP.append([lab_, km2(m_.sum())])
rowsP.append(["expected area (sum of probabilities)", km2(P.sum())])
write_csv("TableS14c_trap_probability.csv", ["probability_of_being_in_trap_2ft", "area_km2"], rowsP)
sel = np.flatnonzero(P > 0)
rr_, cc_ = np.divmod(idx[sel], W)
np.savez_compressed(os.path.join(OUT, "trap_prob.npz"), r=rr_.astype(np.int32), c=cc_.astype(np.int32), p=P[sel].astype(np.float16))
del Ls, Sl, Sd, Ss, Bs, idx, bh, prob_cnt
gc.collect()
log("E done")

# ------------------------------------------------------------------ F decision metrics
log("F decision metrics")
dist_dem = np.asarray(dist_dem)
mean_B_pre = float(B[pre_hi].mean())
rows16 = []
keepc = {}
hi_s = {}
for ft in (1.0, 2.0, 3.0):
    hi_s[ft] = pre_hi & V[ft]
# 1-ha clusters under each case
for ft in (1.0, 2.0, 3.0):
    lab, nl, cnt = label8(hi_s[ft])
    g = cnt >= mc1
    g[0] = False
    keepc[ft] = g[lab]
    rows16.append([ft, int(g.sum()), km2(cnt[g].sum())])
    del lab, cnt, g
    gc.collect()
# pre-veto clusters (>= 1 ha) eliminated or trimmed by the baseline veto
lab_pre, npre, cnt_pre = label8(pre_hi)
big = cnt_pre >= mc1
big[0] = False
ret = np.bincount(lab_pre[keepc[2.0]], minlength=npre + 1)
elim = big & (ret == 0)
trim = big & (ret > 0) & (ret < cnt_pre)
intact = big & (ret == cnt_pre)
n_pre_big = int(big.sum())
a_pre_big = km2(cnt_pre[big].sum())
a_elim = km2(cnt_pre[elim].sum())
a_trim_lost = km2((cnt_pre[trim] - ret[trim]).sum())
del lab_pre, cnt_pre, ret
gc.collect()
# overlap among cases
def jac(a, b):
    return float((a & b).sum()) / float((a | b).sum())
j12, j23, j13 = jac(keepc[1.0], keepc[2.0]), jac(keepc[2.0], keepc[3.0]), jac(keepc[1.0], keepc[3.0])
# stability of the largest baseline clusters
lab, nl, cnt = label8(keepc[2.0])
cnt = cnt.astype(np.float64)
order = np.argsort(-cnt[1:]) + 1
top = order[:20]
frac = {}
for ft in (1.0, 3.0):
    inside = np.bincount(lab[keepc[2.0]], weights=V[ft][keepc[2.0]].astype(np.float64), minlength=nl + 1)
    frac[ft] = inside[top] / cnt[top]
n_top = len(top)
top_area = km2(cnt[top].sum())
sumB = np.bincount(lab[keepc[2.0]], weights=B[keepc[2.0]].astype(np.float64), minlength=nl + 1)
meanB_c = sumB[1:] / cnt[1:]
okc = cnt[1:] >= mc1
rankB = np.argsort(-(meanB_c * okc + 1e-9 * cnt[1:]))[:20] + 1
fracB = {}
for ft in (1.0, 3.0):
    inside = np.bincount(lab[keepc[2.0]], weights=V[ft][keepc[2.0]].astype(np.float64), minlength=nl + 1)
    fracB[ft] = inside[rankB] / cnt[rankB]
del lab
gc.collect()
trap2 = pre_hi & ~V[2.0] & ~FLM
dd_trap = float(dist_dem[trap2].mean() / 1000.0)
dd_keep = float(dist_dem[keepc[2.0]].mean() / 1000.0)
dd_pre = float(dist_dem[pre_hi].mean() / 1000.0)
metrics = [
    ["pre_veto_high_km2", A_prehi],
    ["pre_veto_clusters_1ha", n_pre_big], ["pre_veto_clusters_1ha_km2", a_pre_big],
    ["clusters_1ha_after_veto_1ft", rows16[0][1]], ["clusters_1ha_after_veto_2ft", rows16[1][1]], ["clusters_1ha_after_veto_3ft", rows16[2][1]],
    ["viable_km2_1ft", rows16[0][2]], ["viable_km2_2ft", rows16[1][2]], ["viable_km2_3ft", rows16[2][2]],
    ["pre_veto_clusters_eliminated_2ft", int(elim.sum())], ["pre_veto_clusters_eliminated_km2", a_elim],
    ["pre_veto_clusters_trimmed_2ft", int(trim.sum())], ["pre_veto_trimmed_area_lost_km2", a_trim_lost],
    ["pre_veto_clusters_unchanged_2ft", int(intact.sum())],
    ["jaccard_1ft_2ft", j12], ["jaccard_2ft_3ft", j23], ["jaccard_1ft_3ft", j13],
    ["top20_area_clusters_km2", top_area],
    ["top20_area_ge90pct_retained_1ft", int((frac[1.0] >= 0.9).sum())], ["top20_area_ge90pct_retained_3ft", int((frac[3.0] >= 0.9).sum())],
    ["top20_area_min_retained_3ft_pct", 100 * float(frac[3.0].min())],
    ["top20_meanSI_ge90pct_retained_1ft", int((fracB[1.0] >= 0.9).sum())], ["top20_meanSI_ge90pct_retained_3ft", int((fracB[3.0] >= 0.9).sum())],
    ["top20_meanSI_min_retained_3ft_pct", 100 * float(fracB[3.0].min())],
    ["mean_base_score_preveto_high", mean_B_pre],
    ["mean_base_score_retained_clusters", float(B[keepc[2.0]].mean())],
    ["mean_base_score_trap", float(B[trap2].mean())],
    ["mean_dist_to_demand_km_preveto_high", dd_pre], ["mean_dist_to_demand_km_trap", dd_trap], ["mean_dist_to_demand_km_retained", dd_keep],
    ["trap_pct_reduction_of_candidate_land", 100 * km2(trap2.sum()) / A_prehi],
    ["viable_pct_reduction_vs_preveto_high_2ft", 100 * (A_prehi - rows16[1][2]) / A_prehi],
]
write_csv("TableS15_decision_metrics.csv", ["metric", "value"], metrics, fmt="%.6g")
log("F done")

# ------------------------------------------------------------------ G FEMA SFHA overlay
fp = os.path.join(DATA, "fema_sfha_10m.tif")
if os.path.isfile(fp):
    log("G FEMA overlay")
    sf = read_tif("fema_sfha_10m.tif")[0] == 1
    inund = terr & ~V[2.0] & ~FLM
    both = inund & sf
    retained = keepc[2.0]
    fe_veto = pre_hi & sf
    rowsG = [
        ["terrestrial_km2_in_SFHA", km2((terr & sf).sum()), 100 * km2((terr & sf).sum()) / A_terr],
        ["inundated_land_2ft_km2", km2(inund.sum()), 100 * km2(inund.sum()) / A_terr],
        ["inundated_2ft_inside_SFHA_km2", km2(both.sum()), 100 * km2(both.sum()) / km2(inund.sum())],
        ["SFHA_land_inundated_2ft_pct", 100 * km2(both.sum()) / km2((terr & sf).sum()), 0.0],
        ["climate_trap_2ft_km2", km2(trap2.sum()), 0.0],
        ["climate_trap_inside_SFHA_km2", km2((trap2 & sf).sum()), 100 * km2((trap2 & sf).sum()) / km2(trap2.sum())],
        ["preveto_high_km2", A_prehi, 0.0],
        ["preveto_high_inside_SFHA_km2", km2(fe_veto.sum()), 100 * km2(fe_veto.sum()) / A_prehi],
        ["preveto_high_outside_SFHA_but_trap_km2", km2((trap2 & ~sf).sum()), 100 * km2((trap2 & ~sf).sum()) / A_prehi],
        ["retained_clusters_km2", km2(retained.sum()), 0.0],
        ["retained_clusters_inside_SFHA_km2", km2((retained & sf).sum()), 100 * km2((retained & sf).sum()) / km2(retained.sum())],
        ["retained_clusters_outside_SFHA_km2", km2((retained & ~sf).sum()), 100 * km2((retained & ~sf).sum()) / km2(retained.sum())],
    ]
    for ft in (1.0, 3.0):
        i_ = terr & ~V[ft] & ~FLM
        rowsG.append([f"inundated_{int(ft)}ft_inside_SFHA_pct", 100 * km2((i_ & sf).sum()) / km2(i_.sum()), 0.0])
    # per-plant check
    write_csv("TableS17_FEMA_overlay.csv", ["quantity", "value_km2_or_pct", "pct_of_reference"], rowsG)
    del sf, inund, both, fe_veto
    log("G done")
else:
    log("no FEMA raster; skipping G")

# ------------------------------------------------------------------ H Monte Carlo summary
mc = np.load(os.path.join(os.environ["PIPE_OUT"], "mc_draws.npz"))
rowsH = []
for nm, key in (("Dirichlet around baseline", "areaL"), ("Uniform over simplex", "areaG")):
    a = mc[key]
    bs = np.array([np.median(RNG.choice(a, a.size)) for _ in range(2000)])
    rowsH.append([nm, a.size, a.mean(), a.std(ddof=1), pct(a, 2.5), pct(a, 5), pct(a, 50), pct(a, 95), pct(a, 97.5), pct(bs, 2.5), pct(bs, 97.5)])
write_csv("TableS18_MonteCarlo_distribution.csv",
          ["design", "n_draws", "mean_km2", "sd_km2", "p2.5_km2", "p5_km2", "median_km2", "p95_km2", "p97.5_km2", "median_CI_lo_km2", "median_CI_hi_km2"], rowsH)
log("all done")
