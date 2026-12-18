"""prep_extra.py (R2): warp the half-foot NOAA depth grids and the FEMA flood zones onto the
analysis grid built by prep_rasters.py (same bounds, same CRS, same cell size).
Environment: MIAMI_DATA, MIAMI_OUT, MIAMI_RES as in prep_rasters.py; FEMA_GEOJSON = path to nfhl_fz.geojson."""
import os, sys, json
import numpy as np
import geopandas as gpd
from rasterio.enums import Resampling
from rasterio.features import rasterize
import prep_rasters as pr

county, bounds = pr.county_geometry(pr.PATHS["county"], pr.COUNTY_GEOID)
transform, width, height = pr.target_grid(bounds)
os.makedirs(pr.OUT_DIR, exist_ok=True)
for ft in ("0_5", "1_5", "2_5", "3_5", "4_0", "4_5"):
    p = os.path.join(pr.BASE, "3-Sea Level Rise", f"FL_SE_slr_depth_{ft}ft.tif")
    if not os.path.isfile(p):
        print("missing", p); continue
    a = pr.warp_to_grid(p, transform, width, height, Resampling.nearest, "float32", pr.NODATA_F)
    a[a == pr.NODATA_F] = 0.0
    pr.write(os.path.join(pr.OUT_DIR, f"slr_{ft.replace('_','p')}ft_{int(pr.RES)}m.tif"), a, transform, pr.NODATA_F)
    print("wrote", ft)
fe = os.environ.get("FEMA_GEOJSON")
if fe and os.path.isfile(fe):
    g = gpd.read_file(fe).to_crs(pr.DST_CRS)
    sf = g[(g["SFHA_TF"].astype(str).str.upper().isin(["T", "TRUE"]))]
    m = rasterize([(x, 1) for x in sf.geometry if x is not None and not x.is_empty],
                  out_shape=(height, width), transform=transform, fill=0, dtype="uint8")
    pr.write(os.path.join(pr.OUT_DIR, f"fema_sfha_{int(pr.RES)}m.tif"), m, transform, 255)
    print("SFHA polygons", len(sf), "cells", int(m.sum()), "zones", sorted(sf["FLD_ZONE"].dropna().unique()))
