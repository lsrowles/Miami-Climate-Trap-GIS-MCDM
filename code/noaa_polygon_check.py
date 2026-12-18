"""Compare flagged code-value cells and physical-depth cells with NOAA's vector extents (ocean-connected 'slr' and
unconnected low-lying 'low' polygons, FL_SE_slr_final_dist.gpkg), on the 10 m analysis grid.
Environment: PIPE_DATA (grids), GPKG (path), CHECK_OUT."""
import os, csv, numpy as np, rasterio, geopandas as gpd
from rasterio.features import rasterize
D = os.environ["PIPE_DATA"]; OUT = os.environ["CHECK_OUT"]; GP = os.environ["GPKG"]
src = rasterio.open(os.path.join(D, "nlcd_10m.tif")); tf = src.transform; shp = (src.height, src.width)
cm = src.read(1) is not None and rasterio.open(os.path.join(D, "county_mask_10m.tif")).read(1) == 1
d = rasterio.open(os.path.join(D, "slr_2ft_10m.tif")).read(1).astype("float32")
flag = cm & np.isfinite(d) & (d >= 50); phys = cm & np.isfinite(d) & (d > 0) & (d < 50)
b = src.bounds
km = lambda m: round(float(m.sum()) / 1e4, 2)
rows = []
for layer in ("FL_SE_slr_0_0ft", "FL_SE_slr_2_0ft", "FL_SE_low_0_0ft", "FL_SE_low_2_0ft"):
    g = gpd.read_file(GP, layer=layer, bbox=tuple(gpd.GeoSeries.from_xy([b.left, b.right], [b.bottom, b.top], crs=src.crs).to_crs(4269).total_bounds), engine="pyogrio").to_crs(src.crs)
    m = rasterize([(x, 1) for x in g.geometry if x is not None and not x.is_empty], out_shape=shp, transform=tf, fill=0, dtype="uint8") == 1
    rows.append([layer, len(g), km(cm & m), km(flag), km(flag & m), km(phys), km(phys & m)])
    print(rows[-1], flush=True)
    del m, g
with open(os.path.join(OUT, "TableS21b_NOAA_polygon_check.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["layer", "polygons", "layer_area_in_county_km2", "flagged_km2", "flagged_in_layer_km2", "physical_depth_2ft_km2", "physical_depth_2ft_in_layer_km2"]); w.writerows(rows)
