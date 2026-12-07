#!/bin/bash
# lpd_r1_train.sbatch -- LPD experiment R1 (Render): the 8 arms of configs/r1_matrix.txt, one arm per GPU (frozen H3 + adapters, 3000 steps).
# Needs: lat_full.npy (lpd_cache2.sbatch) and the seed-0 E0 checkpoints of runs/lpd-e0n (lpd_train.sbatch with EXTRA="--seed 0" SUFFIX=-s0).
# Each arm: lpd/render.py -> runs/lpd-r1/<name>/{result.json, log.jsonl, ckpt.pt}; finished arms are skipped. End: runs/lpd-r1/report.md.
# To run:  sbatch srcfield/slurm/lpd_r1_train.sbatch        EXTRA="--steps 6000" SUFFIX=-6k sbatch ...
#SBATCH --job-name=lpd-r1
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=800G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield
PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}
MATRIX=${MATRIX:-$SF/configs/r1_matrix.txt}; OUT=${OUT:-$DW/runs/lpd-r1}; E0=${E0:-$DW/runs/lpd-e0n}; LOG=$SF/logs/r1_$SLURM_JOB_ID; mkdir -p "$OUT" "$LOG"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
grep -v '^\s*#' "$MATRIX" | grep '|' | sed "s#@E0@#$E0#g" | awk -v n=${NSHARD:-1} -v s=${SHARD:-0} '(NR-1)%n==s' > "$LOG/matrix.txt"; NG=${NG:-8}
for g in $(seq 0 $((NG - 1))); do
  (
    i=0
    while IFS='|' read -r name args; do
      name=$(echo $name)$( [ -n "${SUFFIX:-}" ] && echo "$SUFFIX" )
      if [ $((i % NG)) -eq $g ] && [ ! -e "$OUT/$name/result.json" ]; then
        CUDA_VISIBLE_DEVICES=$g "$PY" "$SF/lpd/render.py" --name "$name" --out "$OUT" $args ${EXTRA:-} > "$LOG/$name.log" 2>&1 || echo "FAILED $name (see $LOG/$name.log)"
      fi
      i=$((i + 1))
    done < "$LOG/matrix.txt"
  ) &
done
wait
grep -h RESULT "$LOG"/*.log || true
"$PY" "$SF/lpd/render_report.py" "$OUT"
echo LPD_R1_DONE
