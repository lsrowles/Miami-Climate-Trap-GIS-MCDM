"""FEMA SFHA vs NOAA inundation, developed land only (NLCD 21-24), refined veto."""
import os, numpy as np, rasterio
D = os.environ["PIPE_DATA"]; O = os.environ["PIPE_OUT"]
rd = lambda n: rasterio.open(os.path.join(D, n)).read(1)
nl = rd("nlcd_10m.tif"); cm = rd("county_mask_10m.tif") == 1; sf = rd("fema_sfha_10m.tif") == 1
dev = np.isin(nl, [21, 22, 23, 24]) & cm
km = lambda m: float(m.sum()) * 1e-4
rows = [["developed_land_km2", km(dev), ""], ["developed_in_SFHA_km2", km(dev & sf), 100 * km(dev & sf) / km(dev)]]
for ft in ("1", "2", "3"):
    d = rd(f"slr_{ft}ft_10m.tif"); wet = (d > 0) & (d < 50)
    w = dev & wet
    rows.append([f"developed_inundated_{ft}ft_km2", km(w), ""])
    rows.append([f"developed_inundated_{ft}ft_in_SFHA_pct", 100 * km(w & sf) / km(w), ""])
    rows.append([f"developed_SFHA_inundated_{ft}ft_pct", 100 * km(w & sf) / km(dev & sf), ""])
with open(os.path.join(O, "r2", "TableS17b_FEMA_developed.csv"), "w") as f:
    f.write("quantity,value,pct\n")
    for r in rows:
        f.write("%s,%.4f,%s\n" % (r[0], r[1], ("%.4f" % r[2]) if r[2] != "" else ""))
        print(r)
