# Data required (not stored in this repository because of size)

Place the files below under one folder and set `MIAMI_DATA` before running `code/prep_rasters.py`.

| Folder | File | Source |
|---|---|---|
| 1-Elevation (DEM) | USGS_13_n26w081_20231221.tif | USGS 3DEP 1/3 arc-second DEM |
| 2-Land Use | Annual_NLCD_LndCov_2021_CU_C1V1.tif | MRLC Annual NLCD, 2021 land cover (CONUS) |
| 3-Sea Level Rise | FL_SE_slr_depth_1_0ft.tif, FL_SE_slr_depth_2_0ft.tif, FL_SE_slr_depth_3_0ft.tif | NOAA Office for Coastal Management, Sea Level Rise Viewer depth grids (Florida southeast) |
| 4-Boundaries | tl_2024_us_county.shp | U.S. Census Bureau TIGER/Line counties (GEOID 12086) |
| 4-Boundaries (optional) | Urban_Development_Boundary.shp | Miami-Dade County open data |

`data/wwtp_locations.csv` lists the three regional wastewater treatment plants (Name, Easting, Northing in EPSG:26917).
