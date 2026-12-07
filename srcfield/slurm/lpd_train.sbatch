#!/bin/bash
# lpd_train.sbatch -- LPD experiment E0, step 2 of 2: every run of a matrix file, one run per GPU, 8 at a time. Needs lpd_prep.sbatch first.
# Each run: lpd/train_dyn.py (4000 steps, a ~5 M-parameter model on cached features) -> runs/lpd-e0/<name>/{result.json, log.jsonl, ckpt.pt}.
# Finished runs are skipped (resubmit to continue); runs whose feature file is missing fail on their own and do not stop the others.
# To run:  sbatch srcfield/slurm/lpd_train.sbatch              (configs/e0_matrix.txt)
#          MATRIX=/path/to/other_matrix.txt sbatch ...          EXTRA="--seed 1" SUFFIX=-s1 sbatch ...   (another seed of the same matrix)
# Output: runs/lpd-e0n (per-clip weighting, train_dyn.py --norm clip, since 2026-12-02). The first E0 runs (per-body weighting, one seed) are in
# runs/lpd-e0 and are not touched; to add to them: OUT=$DW/runs/lpd-e0 EXTRA="--norm body" sbatch ...
#SBATCH --job-name=lpd-train
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield
PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}
MATRIX=${MATRIX:-$SF/configs/e0_matrix.txt}; OUT=${OUT:-$DW/runs/lpd-e0n}; LOG=$SF/logs/train_$SLURM_JOB_ID; mkdir -p "$OUT" "$LOG"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
grep -v '^\s*#' "$MATRIX" | grep '|' | awk -v n=${NSHARD:-1} -v s=${SHARD:-0} '(NR-1)%n==s' > "$LOG/matrix.txt"; NG=${NG:-8}   # NSHARD/SHARD: this job runs every NSHARD-th line; NG = GPUs of this job
for g in $(seq 0 $((NG - 1))); do
  (
    i=0
    while IFS='|' read -r name args; do
      name=$(echo $name)$( [ -n "${SUFFIX:-}" ] && echo "$SUFFIX" )
      if [ $((i % NG)) -eq $g ] && [ ! -e "$OUT/$name/result.json" ]; then
        CUDA_VISIBLE_DEVICES=$g "$PY" "$SF/lpd/train_dyn.py" --name "$name" --out "$OUT" $args ${EXTRA:-} > "$LOG/$name.log" 2>&1 || echo "FAILED $name (see $LOG/$name.log)"
      fi
      i=$((i + 1))
    done < "$LOG/matrix.txt"
  ) &
done
wait
grep -h RESULT "$LOG"/*.log || true
"$PY" "$SF/lpd/report.py" "$OUT"
echo LPD_TRAIN_DONE
