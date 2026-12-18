"""Compare the flagged code values (depth >= 50) in the NOAA depth grids with NOAA's ocean-connected extent rasters
(FL_SE_connectRaster_*.tif, same grid) inside Miami-Dade County. Output: TableS21_NOAA_extent_check.csv.
Environment: MIAMI_DATA (as in prep_rasters.py), EXTENT_DIR (folder with the extent rasters), CHECK_OUT."""
import os, sys, csv, numpy as np, rasterio
from rasterio.windows import Window
from rasterio.features import geometry_mask
import geopandas as gpd
from pyproj import Geod
sys.path.insert(0, os.path.dirname(__file__))
import prep_rasters as pr
EXT = os.environ["EXTENT_DIR"]; OUT = os.environ["CHECK_OUT"]
cg, _ = pr.county_geometry(pr.PATHS["county"], pr.COUNTY_GEOID)
cty = cg.to_crs(4269).geometry.union_all()
geod = Geod(ellps="GRS80")
rows = []
for ft, dft in (("0_0", "0_5"), ("0_5", "0_5"), ("1_0", "1_0"), ("2_0", "2_0"), ("3_0", "3_0")):
    sd = rasterio.open(os.path.join(pr.BASE, "3-Sea Level Rise", f"FL_SE_slr_depth_{dft}ft.tif"))
    se = rasterio.open(os.path.join(EXT, f"FL_SE_connectRaster_{ft}.tif"))
    assert sd.shape == se.shape and sd.transform == se.transform
    minx, miny, maxx, maxy = cty.bounds
    r0, c0 = sd.index(minx, maxy); r1, c1 = sd.index(maxx, miny)
    r0, c0 = max(r0, 0), max(c0, 0); r1, c1 = min(r1 + 1, sd.height), min(c1 + 1, sd.width)
    cnt = dict(flag=0, flag_in_ext=0, phys=0, phys_in_ext=0, ext=0, ext_flag_free=0)
    area = dict(flag=0.0, flag_in_ext=0.0, phys=0.0, phys_in_ext=0.0, ext=0.0)
    vals = set()
    for r in range(r0, r1, 1000):
        h = min(1000, r1 - r)
        w = Window(c0, r, c1 - c0, h)
        tf = sd.window_transform(w)
        m = geometry_mask([cty], out_shape=(h, c1 - c0), transform=tf, invert=True)
        if not m.any(): continue
        d = sd.read(1, window=w); e = se.read(1, window=w)
        vals.update(np.unique(e[m]).tolist())
        lat = tf.f + tf.e * (h / 2)
        ca = abs(geod.polygon_area_perimeter([0, tf.a, tf.a, 0], [lat - tf.e / 2 * 0, lat, lat + abs(tf.e), lat + abs(tf.e)])[0]) / 1e6 if False else None
        # cell area (km2) at this latitude block
        lons = [0, abs(tf.a), abs(tf.a), 0]; lats = [lat, lat, lat + abs(tf.e), lat + abs(tf.e)]
        ca = abs(geod.polygon_area_perimeter(lons, lats)[0]) / 1e6
        fin = np.isfinite(d) & (d < 1e30) & (d > -1e30)
        flag = m & fin & (d >= 50); phys = m & fin & (d > 0) & (d < 50); inext = e == 1
        for k, mk in (("flag", flag), ("flag_in_ext", flag & inext), ("phys", phys), ("phys_in_ext", phys & inext), ("ext", m & inext)):
            area[k] += mk.sum() * ca
    rows.append([ft.replace("_", ".") + " ft extent" + ("" if ft == dft else " (flags from the 0.5 ft depth grid)"), round(area["flag"], 2), round(area["flag_in_ext"], 2), round(area["phys"], 2),
                 round(area["phys_in_ext"], 2), round(area["ext"], 2), sorted(vals)])
    print(rows[-1], flush=True)
with open(os.path.join(OUT, "TableS21_NOAA_extent_check.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["case", "flagged_km2", "flagged_in_connected_extent_km2", "physical_depth_km2", "physical_depth_in_connected_extent_km2", "connected_extent_km2", "extent_values"]); w.writerows(rows)
