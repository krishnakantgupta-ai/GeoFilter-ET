#!/bin/bash
# One template-matching task: line <i> of tm_list.txt on GPU <g>, then score against ground truth.
#   bash GeoFilter-ET-v2/cdac/tm_one.sh <i> <g>     (called by 03_template_match.sbatch or 03b_tm_loop.sbatch)
set -e
I=$1; GPU=${2:-0}
cd /scratch/$USER/geofilter
mkdir -p tm scores logs

TEMPLATE=templates/ribosome_template.mrc
MASK=templates/ribosome_mask.mrc
DIAM=300            # particle diameter in Angstrom (S. pombe 80S ribosome)
VOXEL=13.48         # tomogram voxel size in Angstrom (EMPIAR-10988 crops)
RADIUS=9            # pick-to-truth match radius in voxels (~120 A, 0.4 x diameter)

T=$(sed -n "${I}p" tm_list.txt)
B=$(basename "$T" .mrc); NAME=${B%%__*}
read -r _ _ TLT _ ZMIN ZMAX < <(awk -v n="$NAME" '$1==n' tomos.txt)
read -r _ TRUTH SCALE NTRUE < <(awk -v n="$NAME" '$1==n' truth.txt)
NPICK=$(( NTRUE * 2 ))                       # extract 2x the annotated number -> full PR curve
ZOPT=""; [[ -n "$ZMIN" && -n "$ZMAX" ]] && ZOPT="--search-z $ZMIN $ZMAX"

if [[ -f "scores/${B}.json" ]]; then echo "already done: $B"; exit 0; fi
mkdir -p "tm/$B"; export CUPY_CACHE_DIR=/scratch/$USER/.cupy_cache
echo "== task $I on GPU $GPU: $B  (tilts $TLT, truth $TRUTH, picks $NPICK) $(date)"

# identical settings for every filtered version: no extra low-pass, no spectral whitening
pytom_match_template.py -t "$TEMPLATE" -m "$MASK" -v "$T" -d "tm/$B" \
    --particle-diameter $DIAM -a "$TLT" --per-tilt-weighting \
    --voxel-size-angstrom $VOXEL $ZOPT --rng-seed 1 -g $GPU --log info

pytom_extract_candidates.py -j "tm/$B/${B}_job.json" -n $NPICK -c 0 --particle-diameter $DIAM

python GeoFilter-ET-v2/scripts/eval_picks.py --picks "tm/$B/${B}_particles.star" \
    --truth "$TRUTH" --truth-scale "$SCALE" --radius $RADIUS --out "scores/${B}_pr.csv" > "scores/${B}.json.part"
mv "scores/${B}.json.part" "scores/${B}.json"
cat "scores/${B}.json"
rm -f "tm/$B/${B}_scores.mrc" "tm/$B/${B}_angles.mrc"
echo "== done task $I $(date)"
