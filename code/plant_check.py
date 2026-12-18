"""Table S9: base score, veto, final SI, distance to demand and percentile at the three WWTP locations."""
import os, sys, csv, numpy as np, rasterio
DATA, OUT, FLAG = os.environ["PIPE_DATA"], os.environ["PIPE_OUT"], os.environ.get("PIPE_FLAG_MODE", "water")
pts = list(csv.DictReader(open(os.environ["WWTP_CSV"])))
with rasterio.open(os.path.join(DATA, "nlcd_10m.tif")) as s:
    tr = s.transform; nl = s.read(1)
with rasterio.open(os.path.join(DATA, "slr_2ft_10m.tif")) as s:
    d2 = s.read(1)
if FLAG == "dry":
    d2 = np.where(d2 >= 50, 0, d2)
B = np.load(os.path.join(OUT, "cache", "B.npy"), mmap_mode="r")
D = np.load(os.path.join(OUT, "cache", "dist_dem.npy"), mmap_mode="r")
Bdev = np.load(os.path.join(OUT, "cache", "Bdev.npy"))
rows = []
for p in pts:
    xs = tr.c + tr.a * (np.arange(nl.shape[1]) + 0.5); ys = tr.f + tr.e * (np.arange(nl.shape[0]) + 0.5)
    c = int(np.argmin(np.abs(xs - float(p["Easting"])))); r = int(np.argmin(np.abs(ys - float(p["Northing"]))))   # nearest cell centre, first on ties (as point_sample.m)
    b = float(B[r, c]); veto = 0 if d2[r, c] > 0 else 1
    rows.append([p["Name"], int(nl[r, c]), b, veto, b * veto, float(D[r, c]), 100.0 * float((Bdev <= b).mean()), float(d2[r, c])])
    print(rows[-1])
with open(os.path.join(OUT, "TableS9_WWTP_check.csv"), "w") as f:
    f.write("facility,nlcd,base_score,veto,final_SI,dist_to_demand_m,percentile_among_developed_cells,baseline_depth_m\n")
    for r in rows:
        f.write('"%s",%d,%.6g,%d,%.6g,%.6g,%.6g,%.4g\n' % tuple(r))
