#!/bin/bash
#SBATCH --job-name=gf_tm
#SBATCH --partition=braf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=40:00:00
#SBATCH --output=logs/tmloop_%j.out
#SBATCH --error=logs/tmloop_%j.err
# STEP 6 (one job instead of an array, for the per-user job limit): runs every line of tm_list.txt,
# two at a time, one per GPU of the node. Finished tasks (scores/<name>.json) are skipped, so the
# job can simply be resubmitted if it hits the time limit.
#   cd /scratch/$USER/geofilter && sbatch GeoFilter-ET-v2/cdac/03b_tm_loop.sbatch
# Per-task logs: logs/tm_<jobid>_task<i>.log
eval "$(conda shell.bash hook)"
conda activate /home/$USER/envs/geofilter
cd /scratch/$USER/geofilter
mkdir -p tm scores logs
echo "Hostname: $(hostname)  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not-set}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
N=$(wc -l < tm_list.txt)
NG=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | awk -F, "{print NF}")
echo "$N tasks on $NG GPU(s)"
worker() {
  local g=$1
  for ((i = g + 1; i <= N; i += NG)); do
    bash GeoFilter-ET-v2/cdac/tm_one.sh "$i" "$g" > "logs/tm_${SLURM_JOB_ID}_task${i}.log" 2>&1 \
      && echo "task $i ok (GPU $g) $(date +%H:%M)" || echo "task $i FAILED (GPU $g), see logs/tm_${SLURM_JOB_ID}_task${i}.log"
  done
}
for ((g = 0; g < NG; g++)); do worker "$g" & done
wait
echo "all done $(date)"; ls scores/*.json | wc -l
