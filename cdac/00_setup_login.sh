#!/bin/bash
# STEP 1 - run once on the BRAF LOGIN node (only the login node has internet).
#   bash GeoFilter-ET-v2/cdac/00_setup_login.sh
set -e

WORK=/scratch/$USER/geofilter        # data + results (purged after 60 days, not backed up)
ENV=/home/$USER/envs/geofilter       # software lives in /home (kept)
mkdir -p "$WORK"/{data,filtered,tm,scores,real,templates,logs} /home/$USER/envs

# 1. conda: use a cluster module if there is one (module avail 2>&1 | grep -i -E "conda|python"),
#    otherwise install Miniforge in /home once:
if ! command -v conda >/dev/null 2>&1; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/mf.sh
  bash /tmp/mf.sh -b -p /home/$USER/miniforge3
  source /home/$USER/miniforge3/etc/profile.d/conda.sh
fi
eval "$(conda shell.bash hook)"

# 2. environment with GeoFilter-ET v2 (copy the unzipped GeoFilter-ET-v2 folder to $WORK first)
conda create -y -p "$ENV" --override-channels -c conda-forge python=3.10   # conda-forge: no Anaconda ToS needed
conda activate "$ENV"
pip install -e "$WORK/GeoFilter-ET-v2[figures,test]"
(cd "$WORK/GeoFilter-ET-v2" && pytest -q)            # expect: 9 passed

# 3. GPU template matching. V100 = sm_70: use a CUDA-12 CuPy (CUDA 13 dropped Volta).
#    The driver on the GPU nodes must report "CUDA Version: 12.x or newer" in nvidia-smi
#    (03_template_match.sbatch prints it).  If it reports 11.x, use cupy-cuda11x instead.
pip install pytom-match-pick cupy-cuda12x

# 4. data tools
pip install awscli cryoet-data-portal

# 5. print the template-matching flags of the installed version (compare with 03_template_match.sbatch)
pytom_match_template.py --help    > "$WORK/logs/pytom_match_template_help.txt"
pytom_extract_candidates.py --help > "$WORK/logs/pytom_extract_candidates_help.txt"
echo "Setup finished. Environment: $ENV"
