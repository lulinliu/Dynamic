#!/bin/bash
# lpd_gen.sbatch -- LPD experiment G1 (M5, generative Evolve): runs of configs/g1_matrix.txt, one run per GPU (lpd/gen_dyn.py, 6000 steps on
# cached features, no video model) -> runs/lpd-g1/<name>/{result.json, log.jsonl, ckpt.pt}. Finished runs are skipped (resubmit to continue).
# Default = ONE GPU, one matrix line per job (1-GPU jobs get through the queue soonest): NSHARD = number of lines, SHARD = the line of this job.
# To run the whole matrix (8 lines):
#   for i in $(seq 0 7); do sbatch --export=ALL,NSHARD=8,SHARD=$i srcfield/slurm/lpd_gen.sbatch; done
# Another seed: add EXTRA="--seed 1",SUFFIX=-s1 to --export. More GPUs per job: --gres=gpu:H200:k --cpus-per-task=4k --mem=80k G and NG=k.
#SBATCH --job-name=lpd-g1
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield
PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}
MATRIX=${MATRIX:-$SF/configs/g1_matrix.txt}; OUT=${OUT:-$DW/runs/lpd-g1}; LOG=$SF/logs/g1_$SLURM_JOB_ID; mkdir -p "$OUT" "$LOG"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
nvidia-smi -L
grep -v '^\s*#' "$MATRIX" | grep '|' | awk -v n=${NSHARD:-1} -v s=${SHARD:-0} '(NR-1)%n==s' > "$LOG/matrix.txt"; NG=${NG:-1}   # NSHARD/SHARD: this job runs every NSHARD-th line; NG = GPUs of this job
cat "$LOG/matrix.txt"
for g in $(seq 0 $((NG - 1))); do
  (
    i=0
    while IFS='|' read -r name args; do
      name=$(echo $name)$( [ -n "${SUFFIX:-}" ] && echo "$SUFFIX" )
      if [ $((i % NG)) -eq $g ] && [ ! -e "$OUT/$name/result.json" ]; then
        CUDA_VISIBLE_DEVICES=$g "$PY" "$SF/lpd/gen_dyn.py" --name "$name" --out "$OUT" $args ${EXTRA:-} > "$LOG/$name.log" 2>&1 || echo "FAILED $name (see $LOG/$name.log)"
      fi
      i=$((i + 1))
    done < "$LOG/matrix.txt"
  ) &
done
wait
grep -h "RESULT\|RUN_DONE" "$LOG"/*.log || true
echo LPD_G1_DONE
