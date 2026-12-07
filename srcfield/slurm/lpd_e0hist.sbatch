#!/bin/bash
# lpd_e0hist.sbatch -- E0 probe 'H3 hidden states + observed context motion' (lpd/e0_hist.py), runs listed in RUNS ("name|args;name|args"),
# one after another on one GPU -> runs/lpd-e0n/<name>/ (same protocol as the E0n matrix: --norm clip, seed 0).
#SBATCH --job-name=lpd-e0hist
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=02:30:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield
PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}; OUT=$DW/runs/lpd-e0n; LOG=$SF/logs/e0hist_$SLURM_JOB_ID; mkdir -p "$LOG"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
nvidia-smi -L
echo "$RUNS" | tr ';' '\n' | while IFS='|' read -r name args; do
  name=$(echo $name); [ -z "$name" ] && continue
  [ -e "$OUT/$name/result.json" ] || "$PY" "$SF/lpd/e0_hist.py" --name "$name" --out "$OUT" --source h3ctx+hist --layers 19,29,39 --seed 0 $args > "$LOG/$name.log" 2>&1 || echo "FAILED $name (see $LOG/$name.log)"
done
grep -h "RESULT\|RUN_DONE" "$LOG"/*.log || true
echo LPD_E0HIST_DONE
