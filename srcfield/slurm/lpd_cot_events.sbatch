#!/bin/bash
# cot_events.py: CoTracker3 (offline) point tracks of the real test clips as EVENT LABELS, checked against the simulator truth (lpd/cot_events.py, M27-12).
# A smoke run on 3 clips in the same allocation (it also runs the script's synthetic self-checks), then the 73 test clips. -> runs/lpd-cot/<NAME>/{result.json,rows.npz}
# To run:  NAME=cot30 sbatch --export=ALL --exclude=dgx003,dgx011,dgx013 --job-name=lpd-cot-cot30 srcfield/slurm/lpd_cot_events.sbatch
#          (LPD_SUB defaults to the 30 fps set mt3sub30; ARGS="--npts 32 --grid 8" for other settings; another set needs ARGS="--zero 0" or its own zero)
#SBATCH --job-name=lpd-cot
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield; PY=/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python
: "${NAME:?NAME}"; ARGS=${ARGS:-}; OUT=$DW/runs/lpd-cot; SM=$DW/runs/_smoke_cot/j$SLURM_JOB_ID; LOG=$SF/logs/cot_$SLURM_JOB_ID; mkdir -p "$OUT" "$LOG"
export LPD_SUB=${LPD_SUB:-$DW/data/nvsynth/mt3sub30} LPD_META=${LPD_META:-$DW/data/nvsynth/meta} PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
nvidia-smi -L
# -I -B: the tracker's code and weights are downloads (third_party/co-tracker, models/facebook__cotracker3); nothing is taken from the environment or the user site
"$PY" -I -B -u "$SF/lpd/cot_events.py" --name sm --out "$SM" $ARGS --limit 3 > "$LOG/smoke.log" 2>&1; rc=$?
grep -h "self-check\|COT" "$LOG/smoke.log" | cut -c1-700
if [ $rc -ne 0 ] || [ ! -e "$SM/sm/result.json" ]; then echo "SMOKE FAILED rc=$rc (see $LOG/smoke.log)"; tail -30 "$LOG/smoke.log"; exit 4; fi
case "$SM" in "$DW"/runs/_smoke_cot/j[0-9]*) rm -rf "$SM";; esac; rmdir "$DW/runs/_smoke_cot" 2>/dev/null || true
echo "SMOKE_OK $NAME"
"$PY" -I -B -u "$SF/lpd/cot_events.py" --name "$NAME" --out "$OUT" $ARGS 2>&1 | tee "$LOG/$NAME.log" | grep -v "^\[..:..:..\] clip "; rc=${PIPESTATUS[0]}
echo "LPD_COT_DONE $NAME rc=$rc"; exit $rc
