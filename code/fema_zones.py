"""FEMA coverage and flood-zone overlap with the mapped inundation (R2). Keeps the original FLD_ZONE categories.
Environment: PIPE_DATA (grids from prep_rasters.py), PIPE_OUT, FEMA_GEOJSON (from fetch_fema.py), PIPE_FLAG_MODE."""
import os, csv, numpy as np, rasterio, geopandas as gpd
from rasterio.features import rasterize
D = os.environ["PIPE_DATA"]; O = os.environ["PIPE_OUT"]
rd = lambda n: rasterio.open(os.path.join(D, n)).read(1)
nlcd = rd("nlcd_10m.tif"); cm = rd("county_mask_10m.tif") == 1
dem = rd("dem_10m.tif").astype("float32"); d2 = rd("slr_2ft_10m.tif").astype("float32")
terr = cm & (dem > -9990) & (nlcd != 11) & (nlcd != 0)
inun = terr & np.isfinite(d2) & (d2 > 0) & (d2 < 50)
src = rasterio.open(os.path.join(D, "nlcd_10m.tif")); tf = src.transform; shp = nlcd.shape
g = gpd.read_file(os.environ["FEMA_GEOJSON"]).to_crs(src.crs)
km = lambda m: m.sum() / 1e4
zones = sorted(g["FLD_ZONE"].dropna().unique())
code = {z: i + 1 for i, z in enumerate(zones)}
zr = np.zeros(shp, np.uint8)
# paint in order so that SFHA zones are drawn last
order = sorted(zones, key=lambda z: (z in ("A", "AE", "AH", "AO", "VE"), z))
for z in order:
    geoms = [x for x in g[g["FLD_ZONE"] == z].geometry if x is not None and not x.is_empty]
    if geoms:
        zr[rasterize([(x, code[z]) for x in geoms], out_shape=shp, transform=tf, fill=0, dtype="uint8") > 0] = code[z]
rows = [["quantity", "terrestrial_km2", "inundated_2ft_km2", "pct_of_terrestrial", "pct_of_inundated"]]
rows.append(["terrestrial domain", km(terr), km(inun), 100.0, 100.0])
cov = zr > 0
rows.append(["covered by an NFHL polygon", km(terr & cov), km(inun & cov), 100 * km(terr & cov) / km(terr), 100 * km(inun & cov) / km(inun)])
rows.append(["no NFHL polygon (unmapped in the query)", km(terr & ~cov), km(inun & ~cov), 100 * km(terr & ~cov) / km(terr), 100 * km(inun & ~cov) / km(inun)])
for z in zones:
    m = zr == code[z]
    rows.append([f"zone {z}", km(terr & m), km(inun & m), 100 * km(terr & m) / km(terr), 100 * km(inun & m) / km(inun)])
with open(os.path.join(O, "r2", "TableS17c_FEMA_zones.csv"), "w", newline="") as f:
    csv.writer(f).writerows([[round(x, 3) if isinstance(x, float) else x for x in r] for r in rows])
for r in rows: print(r)
