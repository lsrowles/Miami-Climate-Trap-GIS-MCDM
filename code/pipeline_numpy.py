#!/usr/bin/env python3
"""
pipeline_numpy.py: memory-lean NumPy pipeline (suitability, climate veto, Climate Trap,
clusters, proximity, sensitivity) plus export of decimated arrays for the figures.

The full 10 m county grid is 8,127 x 9,328 = 75.8 M cells, so arrays are processed in chunks.
Scores are single precision and slope is double precision. Percentiles use the Hazen
method (Hyndman-Fan type 5), clustering is 8-connected, and distances are exact Euclidean.

Environment:
  PIPE_DATA   folder with dem_10m.tif, nlcd_10m.tif, county_mask_10m.tif, slr_*_10m.tif
  PIPE_OUT    results folder
  PIPE_WL/WG  CSV of Monte Carlo weights (Dirichlet-local, uniform), from Octave randg
  PIPE_STRIDE decimation for the figure arrays (default 2)
  PIPE_EDT_HALO_DEM / PIPE_EDT_HALO_FLD  halo rows for chunked EDT (default 600 / 200)
  PIPE_EDT_CHUNK  rows per EDT chunk (default 1000)
"""
import os, sys, time, json, gc
import numpy as np
import rasterio
from scipy import ndimage as ndi

DATA = os.environ["PIPE_DATA"]
OUT = os.environ["PIPE_OUT"]
WL = os.environ["PIPE_WL"]
WG = os.environ["PIPE_WG"]
STRIDE = int(os.environ.get("PIPE_STRIDE", 2))
HALO_DEM = int(os.environ.get("PIPE_EDT_HALO_DEM", 600))
HALO_FLD = int(os.environ.get("PIPE_EDT_HALO_FLD", 200))
CHUNK = int(os.environ.get("PIPE_EDT_CHUNK", 1000))
# NOAA depth grids hold code values of about 99 to 100 m on cells that are ocean-connected water at present MHHW.
# "water" (R2, final): flagged cells are vetoed but are not counted as Climate Trap (they are already inundated).
# "wet" (R1): flagged cells are vetoed and counted as Climate Trap.  "dry": flagged cells are treated as dry (rejected).
FLAG_MODE = os.environ.get("PIPE_FLAG_MODE", "water")
CACHE = os.path.join(OUT, "cache")
os.makedirs(CACHE, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


F32 = np.float32
cfg = dict(
    w0=[0.50, 0.30, 0.20], tau=0.70, theta=10.0, d_max=5000.0, min_ha=1.0,
    min_ha_grid=[0.25, 0.5, 1, 2, 5, 10], prox_thr=[250, 500, 750, 1000, 1500, 2000, 3000],
    buffer_m=500.0, depth_to_m=1.0, depth_thr_m=[0, 0.05, 0.15, 0.30, 0.50],
    scen_labels=["1-ft case", "2-ft case (baseline)", "3-ft case"], base_scen=1,
)
# Octave range 0.05:0.05:0.90 -> base + i*inc
cfg["oat_grid"] = 0.05 + np.arange(18) * 0.05


# ------------------------------------------------------------------ helpers
def prctile5(v, p):
    """Octave/MATLAB prctile (Hyndman-Fan type 5)."""
    v = np.sort(np.asarray(v, dtype=np.float64).ravel())
    n = v.size
    pos = n * p / 100.0 + 0.5
    if pos <= 1:
        return float(v[0])
    if pos >= n:
        return float(v[-1])
    lo = int(np.floor(pos))
    f = pos - lo
    return float(v[lo - 1] * (1 - f) + v[lo] * f)


def _write_csv(path, header, rows, fmt):
    with open(path, "w") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            out = []
            for v in r:
                out.append('"%s"' % v if isinstance(v, str) else fmt % v)
            f.write(",".join(out) + "\n")


def write_csv(path, header, rows, fmt="%.6g"):
    rows = [list(r) for r in rows]
    _write_csv(path, header, rows, fmt)
    pdir = os.path.join(os.path.dirname(path), "precise")
    os.makedirs(pdir, exist_ok=True)
    _write_csv(os.path.join(pdir, os.path.basename(path)), header, rows, "%.10g")


def read_tif(name):
    with rasterio.open(os.path.join(DATA, name)) as s:
        a = s.read(1)
        t = s.transform
    return a, t


def edt_chunked(fg_zero_mask, halo, chunk, cap):
    """Euclidean distance (in cells) from every cell to the nearest True cell of
    `fg_zero_mask`, computed in row chunks with a halo. Distances below `halo`
    cells are exact; larger values are only guaranteed to be >= halo and are
    capped at `cap` cells. Returns float32."""
    H, W = fg_zero_mask.shape
    out = np.empty((H, W), dtype=np.float32)
    for r0 in range(0, H, chunk):
        r1 = min(H, r0 + chunk)
        a0 = max(0, r0 - halo)
        a1 = min(H, r1 + halo)
        sub = fg_zero_mask[a0:a1]
        if not sub.any():
            out[r0:r1] = np.float32(cap)
            continue
        d = ndi.distance_transform_edt(~sub)  # distance to nearest True of sub
        out[r0:r1] = np.minimum(d[r0 - a0:r1 - a0], cap).astype(np.float32)
        del d
    return out


def label8(mask):
    lab, n = ndi.label(mask, structure=np.ones((3, 3), dtype=int))
    cnt = np.bincount(lab.ravel(), minlength=n + 1)
    return lab, n, cnt


def keep_from(lab, cnt, min_cells):
    good = cnt >= min_cells
    good[0] = False
    return good[lab], int(good.sum()), int(cnt[good].sum())


def min_cells_for(min_ha, cell_m):
    cell_ha = cell_m ** 2 / 1e4
    return int(np.ceil(min_ha / cell_ha - 1e-9))


def base_score_block(Sl, Sd, Ss, w, out):
    # single-precision arithmetic in the same order as base_score.m
    np.multiply(Sl, F32(w[0]), out=out)
    out += F32(w[1]) * Sd
    out += F32(w[2]) * Ss
    return out


# ------------------------------------------------------------------ 1. load
log("loading")
nlcd, tr = read_tif("nlcd_10m.tif")
nlcd = nlcd.astype(np.uint8)
county = read_tif("county_mask_10m.tif")[0] == 1
dem = read_tif("dem_10m.tif")[0].astype(np.float32)
cell_m = float(tr.a)
x0 = float(tr.c)
y0 = float(tr.f)
H, W = dem.shape
cell_km2 = cell_m ** 2 / 1e6
km2 = lambda n: float(n) * cell_km2
area_cf = lambda n: float(n) * cell_m ** 2 / 1e6   # as in cluster_filter.m
x = x0 + cell_m * (np.arange(W) + 0.5)
y = y0 - cell_m * (np.arange(H) + 0.5)
log(f"grid {H} x {W}, cell {cell_m} m")
S = STRIDE
step = 500

dem[dem <= -9990] = np.nan
dom = county & np.isfinite(dem)
terr = dom & (nlcd != 11) & (nlcd != 0)
A_terr = km2(terr.sum())
n_county = int(county.sum())
n_dom = int(dom.sum())
n_water = int((dom & (nlcd == 11)).sum())
water_idx_B = None
del dom
gc.collect()

# ------------------------------------------------------------------ 2. scores
log("slope")
S_s = np.empty((H, W), dtype=np.float32)
slope_terr = []
for r0 in range(0, H, step):
    r1 = min(H, r0 + step)
    a0, a1 = max(0, r0 - 1), min(H, r1 + 1)
    blk = dem[a0:a1].astype(np.float64)
    gy = np.gradient(blk, cell_m, axis=0)
    gx = np.gradient(blk, cell_m, axis=1)
    sl = np.degrees(np.arctan(np.hypot(gx, gy)))[r0 - a0:r1 - a0]
    ss = 1.0 - sl / cfg["theta"]
    ss[ss < 0] = 0
    ss[ss > 1] = 1
    ss[~np.isfinite(ss)] = 0
    S_s[r0:r1] = ss.astype(np.float32)
    slope_terr.append(sl[terr[r0:r1]])
slope_terr = np.concatenate(slope_terr)
N54 = prctile5(slope_terr, 50)
N55 = prctile5(slope_terr, 95)
del slope_terr, blk, gx, gy, sl, ss
fig_dem = np.where(terr[::S, ::S], dem[::S, ::S], np.nan).astype(np.float32)
del dem
gc.collect()

log("distance to demand (chunked EDT)")
demand = (nlcd == 23) | (nlcd == 24)
dist_dem = edt_chunked(demand, HALO_DEM, CHUNK, cap=1e5)
dist_dem *= F32(cell_m)
del demand
gc.collect()
np.save(os.path.join(CACHE, "dist_dem.npy"), dist_dem)
S_d = F32(1.0) - dist_dem / F32(cfg["d_max"])
S_d[S_d < 0] = 0
del dist_dem
gc.collect()

lut = np.zeros(256, dtype=np.float32)
lut[21], lut[22], lut[23], lut[24] = 1.0, 0.8, 0.5, 0.2

# ------------------------------------------------------------------ inundation
log("inundation grids")
V = []
FLs = []
depth2 = None
for s, nm in enumerate(["1ft", "2ft", "3ft"]):
    d = read_tif(f"slr_{nm}_10m.tif")[0].astype(np.float32) * F32(cfg["depth_to_m"])
    d[~np.isfinite(d) | (d < 0)] = 0
    if FLAG_MODE == "dry":
        d[d >= 50] = 0   # NOAA code values (about 99 to 100) are not ocean-connected inundation depths
    V.append(d <= 0)
    FLs.append((d >= 50) if FLAG_MODE == "water" else np.zeros(d.shape, dtype=bool))
    if s == cfg["base_scen"]:
        depth2 = d
    else:
        del d
Vb = V[cfg["base_scen"]]
np.save(os.path.join(CACHE, "Vb.npy"), Vb)
tau32 = F32(cfg["tau"])
mo_lo = F32(0.4)

# ------------------------------------------------------------------ base score
log("base score")
B = np.empty((H, W), dtype=np.float32)
for r0 in range(0, H, step):
    r1 = min(H, r0 + step)
    Sl = lut[nlcd[r0:r1]]
    base_score_block(Sl, S_d[r0:r1], S_s[r0:r1], cfg["w0"], B[r0:r1])
np.save(os.path.join(CACHE, "B.npy"), B)

valid = terr & Vb
S_l1 = lut[nlcd[valid]]
S_d1 = S_d[valid]
S_s1 = S_s[valid]
nv = S_l1.size
del S_d, S_s
gc.collect()
log(f"valid cells {nv}")

# ------------------------------------------------------------------ 4. area accounting
log("area accounting")
n_hi = n_mo = n_lo = n_vet = n_prehi = n_water_mod = 0
pre_hi = np.zeros((H, W), dtype=bool)
hi = np.zeros((H, W), dtype=bool)
for r0 in range(0, H, step):
    r1 = min(H, r0 + step)
    b = B[r0:r1]
    v = Vb[r0:r1]
    t = terr[r0:r1]
    si = b * v.astype(np.float32)
    ph = (b >= tau32) & t
    h = (si >= tau32) & t
    pre_hi[r0:r1] = ph
    hi[r0:r1] = h
    n_hi += int(h.sum())
    n_mo += int(((si >= mo_lo) & (si < tau32) & t).sum())
    n_lo += int(((si < mo_lo) & t & v).sum())
    n_vet += int((t & ~v).sum())
    n_prehi += int(ph.sum())
    n_water_mod += int((((nlcd[r0:r1] == 11) & county[r0:r1]) & (b >= mo_lo)).sum())
T3 = [km2(n_hi), km2(n_mo), km2(n_lo), km2(n_vet)]
# note: water cells are dom & nlcd == 11; county & finite DEM holds for every county cell here
S8 = [km2(n_county), km2(n_dom), A_terr, km2(n_water), km2(n_water_mod), km2(n_prehi)]
log(f"terr {A_terr:.2f} km2, high {T3[0]:.2f}, pre-veto high {S8[5]:.2f}")

# ------------------------------------------------------------------ 11. veto depth thresholds (S7)
log("veto depth thresholds (S7)")
mc1 = min_cells_for(cfg["min_ha"], cell_m)
TS7 = []
for thr in cfg["depth_thr_m"]:
    Vd = depth2 <= F32(thr)
    ph_vd = pre_hi & Vd
    lab, nl, cnt = label8(ph_vd)
    _, _, akd = keep_from(lab, cnt, mc1)
    TS7.append([thr, km2((pre_hi & ~Vd & ~FLs[1]).sum()), km2(ph_vd.sum()), area_cf(akd)])
    del lab, cnt, Vd, ph_vd
    gc.collect()
del depth2
gc.collect()

# ------------------------------------------------------------------ 5. Climate Trap
T4 = np.zeros((3, 3))
trap_base = None
for s in range(3):
    t_s = pre_hi & ~V[s] & ~FLs[s]
    T4[s] = [km2((~V[s] & ~FLs[s] & terr).sum()), km2(t_s.sum()), 0.0]
    T4[s, 2] = 100 * T4[s, 1] / S8[5]
    if s == cfg["base_scen"]:
        trap_base = t_s
    del t_s
robust_all3 = km2((pre_hi & V[0] & V[1] & V[2]).sum())
log("trap clusters")
lab, nlab, cnt = label8(trap_base)
_, n_trap_clusters, _ = keep_from(lab, cnt, mc1)
del lab, cnt
gc.collect()

# ------------------------------------------------------------------ 6. morphological filter
log("morphological filter (S3)")
lab, nlab, cnt = label8(hi)
TS3 = []
for thr in cfg["min_ha_grid"]:
    _, nk, ak = keep_from(lab, cnt, min_cells_for(thr, cell_m))
    TS3.append([nk, area_cf(ak)])
keep1, n1, ak1 = keep_from(lab, cnt, mc1)
a1 = area_cf(ak1)
del lab, cnt
gc.collect()
TS3 = np.array(TS3)
TS3 = np.column_stack([TS3, TS3[:, 1] - a1, 100 * (TS3[:, 1] - a1) / a1])
keep1_v = keep1[valid]

# ------------------------------------------------------------------ 7. proximity
log("distance to inundation boundary (chunked EDT)")
dist_flood = edt_chunked(~Vb, HALO_FLD, CHUNK, cap=1e5)
dist_flood *= F32(cell_m)
dist_dem = np.load(os.path.join(CACHE, "dist_dem.npy"), mmap_mode="r")
b500 = F32(cfg["buffer_m"])
buf = [km2((keep1 & (dist_flood <= b500)).sum()),
       km2((keep1 & (dist_flood > b500) & (dist_flood <= F32(1500))).sum()),
       km2((keep1 & (dist_flood > F32(1500))).sum())]
prox = [km2((keep1 & (dist_dem <= F32(500))).sum()),
        km2((keep1 & (dist_dem > F32(500)) & (dist_dem <= F32(2000))).sum()),
        km2((keep1 & (dist_dem > F32(2000))).sum())]
TS4 = []
for thr in cfg["prox_thr"]:
    a = km2((keep1 & (dist_dem <= F32(thr))).sum())
    TS4.append([thr, a, 100 * a / a1])

# ------------------------------------------------------------------ 8. land cover composition
log("land cover composition")
codes = [21, 22, 23, 24]
dev = terr & np.isin(nlcd, codes)
n_dev = int(dev.sum())
T5 = np.zeros((4, 3))
for k, c in enumerate(codes):
    T5[k] = [100 * km2((dev & (nlcd == c)).sum()) / km2(n_dev),
             100 * km2((hi & (nlcd == c)).sum()) / km2(hi.sum()),
             100 * km2((keep1 & (nlcd == c)).sum()) / km2(keep1.sum())]
np.save(os.path.join(CACHE, "Bdev.npy"), B[dev])
del dev
gc.collect()

# ------------------------------------------------------------------ figure arrays (each decimated and freed at once)
log("figure arrays")
figs = {}


def catmap(fill_fn):
    a = np.full(terr.shape, np.nan, dtype=np.float32)
    a[terr] = 0
    fill_fn(a)
    return a


def f_zone(a):
    a[terr & (nlcd == 24) & Vb] = 1
    a[keep1 & (dist_flood > b500)] = 2
    a[keep1 & (dist_flood <= b500)] = 3
    a[trap_base] = 4


zone = catmap(f_zone)
zone_area = [km2((zone == z).sum()) for z in (1, 2, 3, 4)]
figs["zone"] = zone[::S, ::S].copy()
del zone


def f_bz(a):
    a[keep1 & (dist_flood > F32(1500))] = 1
    a[keep1 & (dist_flood > b500) & (dist_flood <= F32(1500))] = 2
    a[keep1 & (dist_flood <= b500)] = 3


bz = catmap(f_bz)
figs["bz"] = bz[::S, ::S].copy()
del bz


def f_pz(a):
    a[keep1 & (dist_dem > F32(2000))] = 1
    a[keep1 & (dist_dem > F32(500)) & (dist_dem <= F32(2000))] = 2
    a[keep1 & (dist_dem <= F32(500))] = 3


pz = catmap(f_pz)
figs["pz"] = pz[::S, ::S].copy()
del pz


def f_mz(a):
    a[hi & ~keep1] = 1
    a[keep1] = 2


mz = catmap(f_mz)
figs["mz"] = mz[::S, ::S].copy()
del mz


def f_lcm(a):
    for k, c in enumerate(codes):
        a[terr & (nlcd == c)] = k + 1


lcm = catmap(f_lcm)
figs["lcm"] = lcm[::S, ::S].copy()
del lcm
tz = catmap(lambda a: a.__setitem__(trap_base, 1))
figs["tz"] = tz[::S, ::S].copy()
del tz
del dist_flood
gc.collect()
figs["infl"] = np.where(county[::S, ::S], (~Vb[::S, ::S]).astype(np.float32), np.nan).astype(np.float32)
sid = B[::S, ::S] * Vb[::S, ::S].astype(np.float32)
sid[~terr[::S, ::S]] = np.nan
figs["si"] = sid

# Figure 5(a): 2 km window with the highest local SI variability
win = int(round(2000 / cell_m))
stp = max(1, int(round(win / 2)))
best, br, bc = -1.0, 0, 0
for r0 in range(0, H - win, stp):
    for c0 in range(0, W - win, stp):
        tb = terr[r0:r0 + win, c0:c0 + win]
        if tb.mean() < 0.9:
            continue
        blk = (B[r0:r0 + win, c0:c0 + win] * Vb[r0:r0 + win, c0:c0 + win].astype(np.float32)).astype(np.float64)
        v = blk.std(ddof=1)
        if v > best:
            best, br, bc = v, r0, c0
rr = slice(br, br + win)
cc_ = slice(bc, bc + win)
f5_si = np.where(terr[rr, cc_], B[rr, cc_] * Vb[rr, cc_].astype(np.float32), np.nan).astype(np.float32)
np.savez_compressed(
    os.path.join(OUT, "figdata.npz"), stride=S, x=x[::S], y=y[::S], dem=fig_dem,
    county=county[::S, ::S].astype(np.uint8), terr=terr[::S, ::S].astype(np.uint8),
    f5_si=f5_si, f5_x=x[cc_], f5_y=y[rr], f5_r0=br, f5_c0=bc, f5_win=win, **figs)
del figs, fig_dem, f5_si, sid, B
gc.collect()

# ------------------------------------------------------------------ 12. retention of baseline clusters (S8b)
log("cluster retention (S8b)")
lab, nlab, cnt = label8(keep1)
kidx = keep1.ravel()
lab_k = lab.ravel()[kidx]
del lab, cnt
cnt_k = np.bincount(lab_k, minlength=nlab + 1).astype(np.float64)
TS8b = []
for s in range(3):
    vv = V[s].ravel()[kidx].astype(np.float64)
    frac = np.bincount(lab_k, weights=vv, minlength=nlab + 1)[1:] / cnt_k[1:]
    del vv
    lab2, nl2, cnt2 = label8(pre_hi & V[s])
    _, ns, nas = keep_from(lab2, cnt2, mc1)
    del lab2, cnt2
    TS8b.append([100 * km2((keep1 & V[s]).sum()) / a1, int((frac >= 0.9).sum()), ns, area_cf(nas)])
    gc.collect()
del lab_k, kidx
gc.collect()

BLK = 1 << 18


def count_ge(w):
    tot = 0
    buf_ = np.empty(BLK, dtype=np.float32)
    for i in range(0, nv, BLK):
        j = min(nv, i + BLK)
        b_ = base_score_block(S_l1[i:j], S_d1[i:j], S_s1[i:j], w, buf_[:j - i])
        tot += int((b_ >= tau32).sum())
    return tot


log("OAT (S5)")
w0 = np.array(cfg["w0"])
R = np.zeros((len(cfg["oat_grid"]), 4, 3))
for i in range(3):
    others = [k for k in range(3) if k != i]
    ratio = w0[others] / w0[others].sum()
    for j, gw in enumerate(cfg["oat_grid"]):
        w = np.zeros(3)
        w[i] = gw
        w[others] = (1 - gw) * ratio
        R[j, :3, i] = w
        R[j, 3, i] = km2(count_ge(w))
corr = []
for i in range(3):
    ok = np.abs(R[:, 3, i] - km2(n_hi)) <= 0.05 * km2(n_hi)
    corr.append([cfg["oat_grid"][ok].min(), cfg["oat_grid"][ok].max()] if ok.any() else [np.nan, np.nan])


def mc_run(Wm):
    nr = Wm.shape[0]
    area_n = np.zeros(nr, dtype=np.int64)
    freq = np.zeros(nv, dtype=np.uint16)
    buf_ = np.empty(BLK, dtype=np.float32)
    for i in range(0, nv, BLK):
        j = min(nv, i + BLK)
        Sl, Sd, Ss, fb = S_l1[i:j], S_d1[i:j], S_s1[i:j], freq[i:j]
        bb = buf_[:j - i]
        for r in range(nr):
            base_score_block(Sl, Sd, Ss, Wm[r], bb)
            sel = bb >= tau32
            area_n[r] += int(sel.sum())
            fb += sel
    return area_n * cell_km2, freq


log("Monte Carlo (local)")
WLm = np.loadtxt(WL, delimiter=",")
WGm = np.loadtxt(WG, delimiter=",")
mcL_area, mcL_freq = mc_run(WLm)
log("Monte Carlo (global)")
mcG_area, mcG_freq = mc_run(WGm)
nrL, nrG = WLm.shape[0], WGm.shape[0]
fL = mcL_freq.astype(np.float32) / F32(nrL)
fG = mcG_freq.astype(np.float32) / F32(nrG)
core90 = fL >= F32(0.9)
core90G = fG >= F32(0.9)
q = lambda v: [prctile5(v, 5), prctile5(v, 50), prctile5(v, 95)]
TS6 = [q(mcL_area) + [km2(core90.sum()), 100 * km2((core90 & keep1_v).sum()) / a1],
       q(mcG_area) + [km2(core90G.sum()), 100 * km2((core90G & keep1_v).sum()) / a1]]
tmpf = np.zeros((H, W), dtype=np.float32)
tmpf[valid] = fL
fs1 = tmpf[::S, ::S].copy()
del tmpf
fs1[(fs1 <= 0) | ~terr[::S, ::S].astype(bool)] = np.nan
np.savez_compressed(os.path.join(OUT, "figdata_s1.npz"), s1=fs1)
np.savez_compressed(os.path.join(OUT, "mc_draws.npz"), WL=WLm, WG=WGm, areaL=mcL_area, areaG=mcG_area)
# ------------------------------------------------------------------ 3. AHP
A = np.array([[1, 5 / 3, 5 / 2], [3 / 5, 1, 3 / 2], [2 / 5, 2 / 3, 1]])
ev, evec = np.linalg.eig(A)
k = int(np.argmax(ev.real))
lam = float(ev.real[k])
wv = np.abs(evec[:, k].real)
wv = wv / wv.sum()
CI = (lam - 3) / 2
CR = CI / 0.58

# ------------------------------------------------------------------ 15. tables and numbers
log("writing results")
os.makedirs(OUT, exist_ok=True)
tabs = []
write_csv(os.path.join(OUT, "TableS2_AHP.csv"), ["criterion", "land_use", "distance", "slope", "weight"],
          [["Land use", *A[0], wv[0]], ["Distance", *A[1], wv[1]], ["Slope", *A[2], wv[2]]])
T3rows = [[l, a, 100 * a / A_terr] for l, a in zip(["High (SI>=0.7)", "Moderate (0.4-0.7)", "Low (<0.4)", "Excluded by veto (2-ft case)"], T3)]
write_csv(os.path.join(OUT, "Table3_suitability_classes.csv"), ["class", "area_km2", "pct_terrestrial"], T3rows)
write_csv(os.path.join(OUT, "TableS8_area_accounting.csv"),
          ["county_km2", "county_valid_km2", "terrestrial_km2", "open_water_km2", "water_scoring_ge_0p4_km2", "pre_veto_high_km2"], [S8])
write_csv(os.path.join(OUT, "Table4_climate_trap.csv"), ["case", "inundated_land_km2", "trap_km2", "trap_pct_of_preveto_high"],
          [[l, *T4[s]] for s, l in enumerate(cfg["scen_labels"])])
write_csv(os.path.join(OUT, "TableS3_min_area.csv"), ["min_area_ha", "n_clusters", "area_km2", "delta_km2", "delta_pct"],
          [[g, *TS3[i]] for i, g in enumerate(cfg["min_ha_grid"])])
write_csv(os.path.join(OUT, "TableS4_demand_thresholds.csv"), ["threshold_m", "area_within_km2", "pct_of_viable"], TS4)
write_csv(os.path.join(OUT, "Table5_landcover.csv"), ["nlcd", "pct_of_developed", "pct_of_high", "pct_of_1ha_clusters"],
          [[c, *T5[i]] for i, c in enumerate(codes)])
for i, nm in enumerate(["landuse", "distance", "slope"]):
    write_csv(os.path.join(OUT, f"TableS5_OAT_{nm}_varied.csv"), ["w_landuse", "w_distance", "w_slope", "area_km2"], R[:, :, i])
write_csv(os.path.join(OUT, "TableS6_MonteCarlo.csv"),
          ["design", "area_p5_km2", "area_median_km2", "area_p95_km2", "area_selected_ge90pct_km2", "pct_of_baseline_clusters_ge90pct"],
          [["Dirichlet around baseline (kappa = 30)", *TS6[0]], ["Uniform over weight simplex", *TS6[1]]])
write_csv(os.path.join(OUT, "TableS7_depth_thresholds.csv"), ["depth_threshold_m", "trap_km2", "high_after_veto_km2", "viable_1ha_km2"], TS7)
write_csv(os.path.join(OUT, "TableS8b_cluster_retention.csv"),
          ["case", "pct_baseline_cluster_area_retained", "n_baseline_clusters_ge90pct_retained", "n_clusters_recomputed", "area_recomputed_km2"],
          [[l, *TS8b[s]] for s, l in enumerate(cfg["scen_labels"])])

dthr = cfg["depth_thr_m"]
N = [
    ("N01_terrestrial_km2", A_terr), ("N02_high_km2", T3[0]), ("N03_high_pct", 100 * T3[0] / A_terr),
    ("N04_mod_km2", T3[1]), ("N05_mod_pct", 100 * T3[1] / A_terr), ("N06_low_km2", T3[2]), ("N07_low_pct", 100 * T3[2] / A_terr),
    ("N08_vetoed_km2", T3[3]), ("N09_vetoed_pct", 100 * T3[3] / A_terr), ("N10_preveto_high_km2", S8[5]),
    ("N11_trap_1ft_km2", T4[0, 1]), ("N12_trap_2ft_km2", T4[1, 1]), ("N13_trap_3ft_km2", T4[2, 1]),
    ("N14_trap_2ft_pct", T4[1, 2]), ("N15_high_all_three_km2", robust_all3), ("N16_high_all_three_pct", 100 * robust_all3 / T3[0]),
    ("N17_clusters_1ha", n1), ("N18_viable_1ha_km2", a1), ("N19_fragment_loss_km2", T3[0] - a1),
    ("N20_fragment_loss_pct", 100 * (T3[0] - a1) / T3[0]),
    ("N21_buffer500_km2", buf[0]), ("N22_buffer500_pct", 100 * buf[0] / a1),
    ("N23_prox_high_km2", prox[0]), ("N24_prox_mod_km2", prox[1]), ("N25_prox_low_km2", prox[2]), ("N26_prox_high_pct", 100 * prox[0] / a1),
    ("N27_lc21_pct", T5[0, 1]), ("N28_lc22_pct", T5[1, 1]), ("N29_lc23_pct", T5[2, 1]), ("N30_lc24_pct", T5[3, 1]),
    ("N31_mc_local_median_km2", TS6[0][1]), ("N32_mc_local_p5_km2", TS6[0][0]), ("N33_mc_local_p95_km2", TS6[0][2]),
    ("N34_mc_core90_km2", TS6[0][3]), ("N35_mc_core90_pct_of_clusters", TS6[0][4]), ("N36_mc_global_median_km2", TS6[1][1]),
    ("N37_oat_slope_corridor_lo", corr[2][0]), ("N38_oat_slope_corridor_hi", corr[2][1]),
    ("N39_oat_lu_corridor_lo", corr[0][0]), ("N40_oat_lu_corridor_hi", corr[0][1]),
    ("N41_oat_dist_corridor_lo", corr[1][0]), ("N42_oat_dist_corridor_hi", corr[1][1]),
    ("N43_retained_1ft_pct", TS8b[0][0]), ("N44_retained_3ft_pct", TS8b[2][0]), ("N45_clusters_ge90_3ft", TS8b[2][1]),
    ("N46_trap_depth015_km2", TS7[dthr.index(0.15)][1]), ("N47_trap_depth030_km2", TS7[dthr.index(0.30)][1]),
    ("N48_water_scoring_ge0p4_km2", S8[4]), ("N49_ahp_CR", CR),
    ("N50_zone_urban_km2", zone_area[0]), ("N51_zone_grey_km2", zone_area[1]), ("N52_zone_buffer_km2", zone_area[2]),
    ("N53_zone_trap_km2", zone_area[3]), ("N54_slope_median_deg", N54), ("N55_slope_p95_deg", N55),
    ("N56_trap_clusters_1ha", n_trap_clusters),
]
write_csv(os.path.join(OUT, "manuscript_numbers.csv"), ["key", "value"], N, fmt="%.4f")
json.dump(dict(ahp_w=wv.tolist(), ahp_lambda=lam, ahp_CI=CI, ahp_CR=CR, f5_std=best, f5_r0=br, f5_c0=bc, nv=int(nv),
               cell_m=cell_m, x0=x0, y0=y0, H=H, W=W), open(os.path.join(OUT, "run_info.json"), "w"), indent=1)
log(f"AHP: w = {np.round(wv,3)}, lambda_max = {lam:.4f}, CR = {abs(CR):.4f}")
log(f"Wrote {len(N)} manuscript values")
log("done")
