#!/bin/bash
# STEP 2 - download data on the LOGIN node (compute nodes have no internet).
#   bash GeoFilter-ET-v2/cdac/01_download_login.sh
# The CryoET Data Portal bucket is public (no account needed). Folder names below are what the
# Portal normally uses; LIST FIRST and adjust the paths to what you see.
set -e
WORK=/scratch/$USER/geofilter
eval "$(conda shell.bash hook)"; conda activate /home/$USER/envs/geofilter
cd "$WORK/data"
B=s3://cryoet-data-portal-public
DS=10528                                   # dataset of Position056

# 2a. look before downloading
aws s3 ls --no-sign-request $B/$DS/ | head -50                    # runs (Position056, ...)
aws s3 ls --no-sign-request --recursive $B/$DS/Position056/ | head -100

# 2b. for 6-10 runs (2 to choose parameters, the rest to test), download:
#     - the reconstructed tomogram (.mrc) at the voxel size you will use (~10 A)
#     - the tilt angles (.tlt / .rawtlt, under TiltSeries or Alignments)
#     - the ribosome point annotations (.ndjson, under Annotations)
#     - raw frames (Frames/) ONLY if you will make even/odd halves with AreTomo3 (step 4b)
for RUN in Position056; do                 # <- add more run names here
  aws s3 sync --no-sign-request $B/$DS/$RUN/ "$WORK/data/$RUN/" \
      --exclude "*" --include "*.mrc" --include "*.tlt" --include "*.rawtlt" --include "*.ndjson" \
      --include "*.json"
done
du -sh "$WORK/data"/*

# 2c. a ribosome map from EMDB that matches the organism of this dataset (80S for eukaryotes,
#     70S for bacteria) - download it here with wget, then make template and mask (step 3).
