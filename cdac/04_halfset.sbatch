#!/bin/bash
#SBATCH --job-name=gf_half
#SBATCH --partition=braf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/half_%j.out
#SBATCH --error=logs/half_%j.err
# STEP 5 - CPU job (only if you have even/odd half tomograms): class-wise half-set FSC
# (experimental counterpart of Fig. 3), tilt-axis check, filtered slices.
#   cd /scratch/$USER/geofilter && sbatch GeoFilter-ET-v2/cdac/04_halfset.sbatch
# halves.txt:  Position056  <even.mrc>  <odd.mrc>  <angles.tlt>  150

#In case any command fails the job stops instead of running to the time limit.
set -e

eval "$(conda shell.bash hook)"
conda activate /home/$USER/envs/geofilter
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "Hostname: $(hostname)"

while read -r NAME EVEN ODD TLT THICK; do
  [[ -z "$NAME" || "$NAME" == \#* ]] && continue
  python GeoFilter-ET-v2/scripts/run_real_data.py --even "$EVEN" --odd "$ODD" --tlt "$TLT" \
      --axis 90 --thickness "$THICK" --crop 256 --check-axis --out "real/$NAME"
done < halves.txt
# In real/<name>/report.json: deep_wedge_fsc for the stated axis must be LOWER than for the
# orthogonal axis; if not, the axis is wrong (rerun with --axis 0).
