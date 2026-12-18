"""
prep_rasters.py  (R1 revision)

Builds the common analysis grid used by Master_Script_R1.m.

Why this step exists (R1 changes):
  * The original workflow ran on the native USGS 3DEP 1/3 arc-second tile
    (USGS_13_n26w081, 25-26 N, 80-81 W) in geographic coordinates and
    assumed 10 m x 10 m pixels. At this latitude the native cells are about
    10.3 m (N-S) by 9.3 m (E-W), roughly 95 m2 rather than 100 m2, so every
    area was overstated by about 5 percent, and the tile extends beyond
    Miami-Dade County (Monroe County mainland, Florida Bay, upper Keys).
  * This script reprojects every layer to NAD83 / UTM zone 17N (EPSG:26917)
    on an exact 10 m grid and clips the domain to the Miami-Dade County
    boundary, so pixel areas and distances are true metres.

Inputs (edit PATHS below): the same public files listed in data/README_DATA.md
  - USGS 3DEP 1/3 arc-second DEM tile(s)
  - Annual NLCD 2021 land cover (CONUS)
  - NOAA Office for Coastal Management SLR depth grids (1, 2, 3 ft above MHHW)
  - Census TIGER/Line county boundaries (GEOID 12086 = Miami-Dade)
  - Optional: Miami-Dade Urban Development Boundary (UDB) shapefile

Outputs (written to OUT_DIR, all on the identical 10 m grid):
  dem_10m.tif, nlcd_10m.tif, slr_1ft_10m.tif, slr_2ft_10m.tif,
  slr_3ft_10m.tif, county_mask_10m.tif, grid_info.json

Resampling: bilinear for elevation, nearest neighbour for categorical land
cover and for the SLR depth grids (nearest keeps the inundation extent
identical to the NOAA product rather than smearing its edge).
"""

import json
import os
import sys

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import reproject

# ---------------------------------------------------------------- PATHS
BASE = os.environ.get("MIAMI_DATA", r"E:\Academic\Projects\Panah\1\Dataset")
PATHS = {
    "dem": [os.path.join(BASE, "1-Elevation (DEM)", "USGS_13_n26w081_20231221.tif")],
    "nlcd": os.path.join(BASE, "2-Land Use", "Annual_NLCD_LndCov_2021_CU_C1V1.tif"),
    "slr_1ft": os.path.join(BASE, "3-Sea Level Rise", "FL_SE_slr_depth_1_0ft.tif"),
    "slr_2ft": os.path.join(BASE, "3-Sea Level Rise", "FL_SE_slr_depth_2_0ft.tif"),
    "slr_3ft": os.path.join(BASE, "3-Sea Level Rise", "FL_SE_slr_depth_3_0ft.tif"),
    "county": os.path.join(BASE, "4-Boundaries", "tl_2024_us_county.shp"),
    # optional: Miami-Dade Urban Development Boundary polygon (county GIS open data)
    "udb": os.path.join(BASE, "4-Boundaries", "Urban_Development_Boundary.shp"),
}
COUNTY_GEOID = "12086"          # Miami-Dade County, FL
DST_CRS = "EPSG:26917"          # NAD83 / UTM zone 17N (metres)
RES = float(os.environ.get("MIAMI_RES", 10.0))  # analysis cell size (m)
OUT_DIR = os.environ.get("MIAMI_OUT", os.path.join(BASE, "R1_aligned"))
NODATA_F = -9999.0
NODATA_U8 = 0


def county_geometry(path, geoid):
    """Return the county polygon (projected) and its bounds snapped to RES."""
    gdf = gpd.read_file(path)
    if "GEOID" in gdf.columns:
        gdf = gdf[gdf["GEOID"].astype(str) == geoid]
    if gdf.empty:
        sys.exit(f"County {geoid} not found in {path}")
    gdf = gdf.to_crs(DST_CRS)
    minx, miny, maxx, maxy = gdf.total_bounds
    minx = np.floor(minx / RES) * RES
    miny = np.floor(miny / RES) * RES
    maxx = np.ceil(maxx / RES) * RES
    maxy = np.ceil(maxy / RES) * RES
    return gdf, (minx, miny, maxx, maxy)


def target_grid(bounds):
    minx, miny, maxx, maxy = bounds
    width = int(round((maxx - minx) / RES))
    height = int(round((maxy - miny) / RES))
    transform = from_origin(minx, maxy, RES, RES)
    return transform, width, height


def warp_to_grid(src_paths, transform, width, height, resampling, dtype, nodata):
    """Reproject one or more source rasters (mosaicked in order) onto the grid."""
    if isinstance(src_paths, str):
        src_paths = [src_paths]
    out = np.full((height, width), nodata, dtype=dtype)
    for p in src_paths:
        with rasterio.open(p) as src:
            tmp = np.full((height, width), nodata, dtype=dtype)
            reproject(
                source=rasterio.band(src, 1),
                destination=tmp,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=transform,
                dst_crs=DST_CRS,
                dst_nodata=nodata,
                resampling=resampling,
            )
            fill = (out == nodata) & (tmp != nodata)
            out[fill] = tmp[fill]
    return out


WRITE_MAT = "--mat" in sys.argv


def write(path, arr, transform, nodata):
    if WRITE_MAT:  # optional .mat copy for Octave users and testing
        from scipy.io import savemat
        h, w = arr.shape
        x = transform.c + transform.a * (np.arange(w) + 0.5)
        y = transform.f + transform.e * (np.arange(h) + 0.5)
        savemat(os.path.splitext(path)[0] + ".mat",
                {"A": arr, "cell_m": float(transform.a), "x": x, "y": y},
                do_compression=True)
    profile = dict(driver="GTiff", height=arr.shape[0], width=arr.shape[1],
                   count=1, dtype=arr.dtype, crs=DST_CRS, transform=transform,
                   nodata=nodata, compress="deflate", tiled=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr, 1)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    county, bounds = county_geometry(PATHS["county"], COUNTY_GEOID)
    transform, width, height = target_grid(bounds)
    print(f"Grid: {width} x {height} cells at {RES} m ({DST_CRS})")

    mask = rasterize([(g, 1) for g in county.geometry], out_shape=(height, width),
                     transform=transform, fill=0, dtype="uint8")
    write(os.path.join(OUT_DIR, "county_mask_10m.tif"), mask, transform, 255)

    if os.path.isfile(PATHS["udb"]):
        udb = gpd.read_file(PATHS["udb"]).to_crs(DST_CRS)
        um = rasterize([(g, 1) for g in udb.geometry], out_shape=(height, width),
                       transform=transform, fill=0, dtype="uint8")
        write(os.path.join(OUT_DIR, "udb_mask_10m.tif"), um, transform, 255)

    dem = warp_to_grid(PATHS["dem"], transform, width, height,
                       Resampling.bilinear, "float32", NODATA_F)
    write(os.path.join(OUT_DIR, "dem_10m.tif"), dem, transform, NODATA_F)

    nlcd = warp_to_grid(PATHS["nlcd"], transform, width, height,
                        Resampling.nearest, "uint8", NODATA_U8)
    write(os.path.join(OUT_DIR, "nlcd_10m.tif"), nlcd, transform, NODATA_U8)

    for key in ("slr_1ft", "slr_2ft", "slr_3ft"):
        if not os.path.isfile(PATHS[key]):
            print(f"WARNING: {PATHS[key]} not found; skipping {key}")
            continue
        slr = warp_to_grid(PATHS[key], transform, width, height,
                           Resampling.nearest, "float32", NODATA_F)
        # NOAA depth grids carry no value where land stays dry: store 0 there
        slr[slr == NODATA_F] = 0.0
        write(os.path.join(OUT_DIR, f"{key}_10m.tif"), slr, transform, NODATA_F)

    info = {
        "crs": DST_CRS, "res_m": RES, "width": width, "height": height,
        "transform": list(transform)[:6], "county_geoid": COUNTY_GEOID,
        "county_cells": int(mask.sum()),
        "county_area_km2": float(mask.sum() * RES * RES / 1e6),
        "resampling": {"dem": "bilinear", "nlcd": "nearest", "slr": "nearest"},
    }
    with open(os.path.join(OUT_DIR, "grid_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
