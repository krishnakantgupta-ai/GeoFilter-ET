#!/bin/bash
#SBATCH --job-name=gf_tm
#SBATCH --partition=braf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --output=logs/tm_%A_%a.out
#SBATCH --error=logs/tm_%A_%a.err
# STEP 6 - GPU job ARRAY: one filtered tomogram per array task (pytom-match-pick 0.9.0), then score
# the picks against the Portal's ribosome annotations.
#
# Make the list of tomograms to match, then submit one task per line:
#   Stage A (development runs, all 15 versions):
#     ls filtered/{RUN1,RUN2}__*.mrc > tm_list.txt
#   Stage B (test runs, only the versions chosen by 05_summarise.py on stage A), e.g.:
#     ls filtered/*__{raw,gauss-s2.3,deconv-radial-s1.2-e0.1,deconv-geometry-s1.2-e0.03,deconv-wrongaxis-s1.2-e0.03}.mrc \
#        | grep -v -E "RUN1|RUN2" > tm_list.txt
#   sbatch --array=1-$(wc -l < tm_list.txt)%8 GeoFilter-ET-v2/cdac/03_template_match.sbatch
#   (%8 = at most 8 tasks at once = all 8 V100s; lower it to share the cluster)
#
# tomos.txt : RUN  tomogram.mrc  angles.tlt  thickness_vox  [zmin zmax]   (z-range of the lamella, optional)
# truth.txt : RUN  annotations.ndjson  truth_scale  n_annotated
# The template must have the SAME contrast as the tomograms (dark or bright ribosomes);
# use pytom_create_template.py --invert if needed (step 3).

#In case any command fails the job stops instead of running to the time limit.
set -e

eval "$(conda shell.bash hook)"
conda activate /home/$USER/envs/geofilter
cd /scratch/$USER/geofilter
mkdir -p tm scores logs

echo "Hostname: $(hostname)  task ${SLURM_ARRAY_TASK_ID}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not-set}"
#Check before job that GPU is free
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv

bash GeoFilter-ET-v2/cdac/tm_one.sh "${SLURM_ARRAY_TASK_ID}" 0
