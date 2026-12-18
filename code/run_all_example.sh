#!/bin/bash
S=$PWD; R=$S
export PIPE_FLAG_MODE=water PIPE_WL=$R/data/mc_weights_local.csv PIPE_WG=$R/data/mc_weights_global.csv R2_DRAWS=300 R2_COMB=300
export WWTP_CSV=$R/data/wwtp_locations.csv FEMA_GEOJSON=$S/raw/nfhl_fz.geojson
export PIPE_DATA=$S/al10 PIPE_OUT=$S/res10w; mkdir -p $PIPE_OUT
python3 $S/code/pipeline_numpy.py > $S/pipe10w.log 2>&1
python3 $S/code/r2_analyses.py > $S/r2w.log 2>&1
python3 $S/code/plant_check.py > $S/plantw.log 2>&1
python3 $S/code/fema_dev.py > $S/femadevw.log 2>&1
python3 $S/code/fema_zones.py > $S/femazw.log 2>&1
echo done10 > $S/final10.flag
for RES in 30 100; do
  export PIPE_DATA=$S/al$RES PIPE_OUT=$S/res${RES}w; mkdir -p $PIPE_OUT
  python3 $S/code/pipeline_numpy.py > $S/pipe${RES}w.log 2>&1
done
echo done > $S/final.flag
