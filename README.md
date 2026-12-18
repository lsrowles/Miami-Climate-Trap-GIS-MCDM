# Miami Climate Trap GIS-MCDM (second revision)

Code, results, and figures for: Siting Coastal Water Reuse Infrastructure Under Sea-Level Rise: A Spatiotemporal Decision-Support Framework for Identifying the Climate Trap (CACINT-D-26-00972R2).

## Contents
- `code/prep_rasters.py`, `code/prep_extra.py`: harmonize the DEM, NLCD, and NOAA depth grids to a 10 m grid (extra grids at 0.5 ft steps and at 30 and 100 m).
- `code/pipeline_numpy.py`: main analysis (suitability, veto, Climate Trap, clusters, sensitivity). Percentiles use the Hazen method (Hyndman-Fan type 5).
- `code/r2_analyses.py`: uncertainty and consistency analyses (Tables S10 to S19). Defaults are 300 independent-error draws (`R2_DRAWS`) and 300 combined draws (`R2_COMB`); the run log `results/r2_run.log` records the configuration, including the veto mode.
- `code/plant_check.py`, `code/fema_dev.py`, `code/fema_zones.py`, `code/fetch_fema.py`: plant check and the FEMA National Flood Hazard Layer overlay and zone table.
- `code/noaa_extent_check.py`, `code/noaa_polygon_check.py`: comparison of the flagged NOAA code values with NOAA's ocean-connected extent rasters and vector layers (Table S21).
- `code/make_figures.py`, `code/make_fig2.py` (Figure 1), `code/make_si_figs.py`: figures.
- `code/run_all_example.sh`: the sequence of commands and environment variables used for the reported results (paths must be edited).
- `results/`: CSV tables (10 m), `results/r2/` (Tables S10 to S21), and the 30 m and 100 m resolution tests.
- `figures/`, `figures_si/`: figures in the manuscript and the Supplementary Information.
- `data/`: data documentation, Monte Carlo weight files, and plant locations. The Monte Carlo weight draws (`mc_weights_local.csv`, `mc_weights_global.csv`) were generated once in GNU Octave (`randg`) and are provided as fixed inputs; the Python code reads them and does not regenerate them.

## NOAA code values
The NOAA depth grids contain about 14.4 million cells at 10 m (about 1,442 km2) with values of about 99 to 100 m. Within Miami-Dade County, 99.7% of the flagged area lies inside NOAA's ocean-connected extent at 0.0 ft above MHHW (same release, `FL_SE_connectRaster_*.tif`), so we treat the flagged cells as water at present MHHW. They stay vetoed in every case and are not counted as Climate Trap (`PIPE_FLAG_MODE=water`, the default). The modes `wet` (flagged cells counted as Climate Trap) and `dry` (flagged cells treated as dry land) are kept for comparison. NOAA has not confirmed this interpretation. See Text S1 and Tables S20 and S21 of the Supplementary Information.

## Running
Set `MIAMI_DATA` to the folder of raw inputs, run `prep_rasters.py` and `prep_extra.py`, then set `PIPE_DATA`, `PIPE_OUT`, `PIPE_WL`, `PIPE_WG`, and `PIPE_FLAG_MODE=water` (plus `R2_DRAWS=300`, `R2_COMB=300`, `WWTP_CSV`, and `FEMA_GEOJSON`, the latter written by `fetch_fema.py`) and run `pipeline_numpy.py`, `r2_analyses.py`, `plant_check.py`, `fema_dev.py`, `fema_zones.py`, and the figure scripts. Use `MIAMI_RES=30` or `100` with `prep_rasters.py` for the coarser grids. `noaa_extent_check.py` needs `EXTENT_DIR`, `MIAMI_DATA`, and `CHECK_OUT`, and `noaa_polygon_check.py` needs `GPKG`. Raw data are public (USGS 3DEP, NLCD 2021, NOAA OCM, Census TIGER, FEMA NFHL); see `data/README_DATA.md`. Scripts were developed with Python 3 (numpy, scipy, rasterio, geopandas, matplotlib).
