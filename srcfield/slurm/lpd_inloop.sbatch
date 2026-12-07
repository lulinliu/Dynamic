#!/bin/bash
# lpd_inloop.sbatch -- LPD experiment L1 (M7): the state inside the denoising loop (lpd/inloop.py), one run on one GPU.
# Needs a gen_dyn.py checkpoint (GEN, default runs/lpd-g1/g-id-h3ctx-traj/ckpt.pt): submit with --dependency=afterok:<its job>.
# Phase 1 = smoke in the same allocation (6 clips, 6 steps, every evaluation, every sampling schedule for 3 steps) -> runs/_smoke_l1;
# only if it passes, phase 2 = the run -> runs/lpd-l1/<NAME>/{result.json, log.jsonl, ckpt.pt}. A finished run is skipped.
# To run:  sbatch --dependency=afterok:<g1 job> srcfield/slurm/lpd_inloop.sbatch       NAME=l1-x EXTRA="--p0 0.4" sbatch ...
#SBATCH --job-name=lpd-l1
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=06:30:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield
PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}
GEN=${GEN:-$DW/runs/lpd-g1/g-id-h3ctx-traj/ckpt.pt}; NAME=${NAME:-l1-traj}; OUT=${OUT:-$DW/runs/lpd-l1}; LOG=$SF/logs/l1_$SLURM_JOB_ID; mkdir -p "$OUT" "$LOG"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
nvidia-smi -L
[ -e "$GEN" ] || { echo "missing state-model checkpoint $GEN"; exit 1; }
if [ ! -e "$OUT/$NAME/result.json" ]; then
  rm -rf "$DW/runs/_smoke_l1/$NAME"
  "$PY" "$SF/lpd/inloop.py" --name "$NAME" --out "$DW/runs/_smoke_l1" --gen-ckpt "$GEN" --limit 6 --steps 6 --nval 2 --val-every 3 --log-every 2 --loop-smoke 3 ${EXTRA:-} > "$LOG/smoke.log" 2>&1 \
    || { echo "SMOKE FAILED (see $LOG/smoke.log)"; tail -30 "$LOG/smoke.log"; exit 1; }
  grep -h "RESULT\|loop smoke\|parity\|val step 0" "$LOG/smoke.log" | cut -c1-1500
  echo SMOKE_OK
  "$PY" "$SF/lpd/inloop.py" --name "$NAME" --out "$OUT" --gen-ckpt "$GEN" --loop-smoke 4 ${EXTRA:-} > "$LOG/$NAME.log" 2>&1 || { echo "FAILED $NAME (see $LOG/$NAME.log)"; tail -30 "$LOG/$NAME.log"; exit 1; }
fi
grep -h "RESULT\|RUN_DONE" "$LOG"/*.log | cut -c1-3000 || true
echo LPD_L1_DONE
