#!/bin/bash
#SBATCH --job-name=geofilter
#SBATCH --partition=braf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/geofilter_%j.out
#SBATCH --error=logs/geofilter_%j.err
# STEP 4 - CPU job: filter every tomogram in tomos.txt with every method and parameter set.
#   cd /scratch/$USER/geofilter && sbatch GeoFilter-ET-v2/cdac/02_filter.sbatch
# tomos.txt, one line per tomogram (thickness = specimen thickness in voxels, measured in IMOD/3dmod):
#   Position056  data/Position056/<tomogram>.mrc  data/Position056/<angles>.tlt  150

#In case any command fails the job stops instead of running to the time limit.
set -e

eval "$(conda shell.bash hook)"
conda activate /home/$USER/envs/geofilter
cd /scratch/$USER/geofilter
mkdir -p filtered logs
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "Hostname: $(hostname)"
python -c "import geofilter_et; print('geofilter_et', geofilter_et.__version__)"

# Reconstructed tomograms usually have the tilt axis along y -> AXIS=90.
# Confirm with step 5 (--check-axis) or from the wedge in the tomogram's x-z power spectrum.
AXIS=90

while read -r NAME TOMO TLT THICK _; do
  [[ -z "$NAME" || "$NAME" == \#* ]] && continue
  echo "== $NAME"
  # CTF model and dose per tilt for the deconvolution calibration, per dataset (EMPIAR-10988):
  #   10000 = defocus data (assumed 4 um, phase-flipped model; first zero ~ Nyquist at 13.48 A),
  #   10001 = Volta phase plate (CTF ~flat to Nyquist -> no CTF). Dose: 122 e/A^2 over 40 / 51 tilts.
  case "$NAME" in
    10001-*) CTFOPT="--ctf none --dose 2.39" ;;
    10000-*) CTFOPT="--ctf flip --defocus 4 --dose 3.05" ;;
    *)       CTFOPT="" ;;
  esac
  ln -sf "$(readlink -f "$TOMO")" "filtered/${NAME}__raw.mrc"
  for S in 1.0 1.5 2.3; do
    geofilter-et --tomo "$TOMO" --tlt "$TLT" --axis $AXIS --method gaussian --sigma $S \
                 --tile 256 -o "filtered/${NAME}__gauss-s${S}.mrc"
  done
  for S in 1.2 1.7; do
    for E in 0.03 0.1; do
      for SCH in radial geometry; do
        geofilter-et --tomo "$TOMO" --tlt "$TLT" --axis $AXIS --method deconv --scheme $SCH \
                     --sigma $S --eps $E --thickness "$THICK" --tile 256 $CTFOPT \
                     -o "filtered/${NAME}__deconv-${SCH}-s${S}-e${E}.mrc"
      done
      # control: same filter with a deliberately wrong tilt axis
      geofilter-et --tomo "$TOMO" --tlt "$TLT" --axis 0 --method deconv --scheme geometry \
                   --sigma $S --eps $E --thickness "$THICK" --tile 256 $CTFOPT \
                   -o "filtered/${NAME}__deconv-wrongaxis-s${S}-e${E}.mrc"
    done
  done
done < tomos.txt
ls -lh filtered/
