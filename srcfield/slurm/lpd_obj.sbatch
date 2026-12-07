#!/bin/bash
# lpd_obj.sbatch -- LPD M11: one run of the object-organised state (lpd/train_obj.py) on one GPU -> runs/lpd-obj/<NAME>/{result.json, log.jsonl, ckpt.pt}.
# Phase 1 = smoke of the SAME configuration on the tiny 'oracle' source (30 steps, 48 clips per split, full horizon: code path + peak memory),
# phase 2 = the real run. A finished run is skipped.
# To run:  NAME=id-obj-h3ctx SRC=h3ctx ARGS="--k 8" sbatch --export=ALL --job-name=lpd-obj-id-obj-h3ctx srcfield/slurm/lpd_obj.sbatch
#SBATCH --job-name=lpd-obj
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield
PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}; OUT=${OUT:-$DW/runs/lpd-obj}; LOG=$SF/logs/obj_$SLURM_JOB_ID; mkdir -p "$OUT" "$LOG"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
: "${NAME:?NAME}" "${SRC:?SRC}"; ARGS=${ARGS:-}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ -e "$OUT/$NAME/result.json" ]; then echo "done already: $OUT/$NAME"; exit 0; fi
SM=$DW/runs/_smoke_obj/j$SLURM_JOB_ID
"$PY" "$SF/lpd/train_obj.py" --name sm --out "$SM" --source oracle $ARGS --steps 30 --val-every 15 --limit 48 > "$LOG/smoke.log" 2>&1; rc=$?
tail -4 "$LOG/smoke.log"
if [ $rc -ne 0 ] || [ ! -e "$SM/sm/result.json" ]; then echo "SMOKE FAILED rc=$rc (see $LOG/smoke.log)"; tail -30 "$LOG/smoke.log"; exit 4; fi
case "$SM" in "$DW"/runs/_smoke_obj/j[0-9]*) rm -rf "$SM";; esac; rmdir "$DW/runs/_smoke_obj" 2>/dev/null || true
"$PY" "$SF/lpd/train_obj.py" --name "$NAME" --out "$OUT" --source "$SRC" $ARGS 2>&1 | tee "$LOG/$NAME.log" | grep -v '^\[..:..:..\] {"step"' ; rc=${PIPESTATUS[0]}
grep -h '"step"' "$LOG/$NAME.log" | awk 'NR%5==0' | cut -c1-260
echo "LPD_OBJ_DONE $NAME rc=$rc"; exit $rc
