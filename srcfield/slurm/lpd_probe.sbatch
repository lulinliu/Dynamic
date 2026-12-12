#!/bin/bash
# probe_h3.py: where the frozen H3 holds physics, every block x noise level (lpd/probe_h3.py). A smoke run on a few clips, then the run.
# To run (sim):  NAME=sim-a MODE=sim ARGS="--sigmas 1.0,0.85,0.4" LPD_SUB=<DW>/data/nvsynth/mt3sub30 sbatch --export=ALL --exclude=dgx003,dgx011,dgx013 --job-name=lpd-probe-sim-a srcfield/slurm/lpd_probe.sbatch
#        (gen):  NAME=gen MODE=gen ARGS="--sigmas 0.95,0.85,0.7,0.4 --arms base,ctrl,..." sbatch ... (24 fps arms of runs/lpd-s1: no LPD_SUB)
#SBATCH --job-name=lpd-probe
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield; PY=/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python
: "${NAME:?NAME}" "${MODE:?MODE}"; ARGS=${ARGS:-}; OUT=$DW/runs/lpd-probe; SM=$DW/runs/_smoke_probe/j$SLURM_JOB_ID; LOG=$SF/logs/probe_$SLURM_JOB_ID; mkdir -p "$OUT" "$LOG"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
nvidia-smi -L
"$PY" "$SF/lpd/probe_h3.py" $MODE --name sm --out "$SM" $ARGS --limit 6 --sigmas 0.7 > "$LOG/smoke.log" 2>&1; rc=$?
grep -h "self-check\|sim:\|gen:\|PROBE" "$LOG/smoke.log" | cut -c1-500
if [ $rc -ne 0 ] || [ ! -e "$SM/sm/result.json" ]; then echo "SMOKE FAILED rc=$rc (see $LOG/smoke.log)"; tail -30 "$LOG/smoke.log"; exit 4; fi
case "$SM" in "$DW"/runs/_smoke_probe/j[0-9]*) rm -rf "$SM";; esac; rmdir "$DW/runs/_smoke_probe" 2>/dev/null || true
echo "SMOKE_OK $NAME"
"$PY" "$SF/lpd/probe_h3.py" $MODE --name "$NAME" --out "$OUT" $ARGS 2>&1 | tee "$LOG/$NAME.log" | grep -v "forward [0-9]* /\|clip [0-9]* /\|reversed clips"; rc=${PIPESTATUS[0]}
echo "LPD_PROBE_DONE $NAME rc=$rc"; exit $rc
