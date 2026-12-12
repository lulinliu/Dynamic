#!/bin/bash
# lpd_piq_eval.sbatch -- Physics-IQ Verified as a video evaluation of the LPD rig (lpd/piq_eval.py), one mode on one GPU.
#   MODE=sample  NAME=<run> TIME=p24|nat [ARGS="--lora <ckpt>" | "--carry <ckpt> --fields <npz>"] [SHARD=i/n]   smoke (2 views, 6 steps) then the run
#   MODE=ref     NAME=<run> TIME=p24|nat                                                                       smoke (2 views) then real2 / vae / static
#   MODE=viz     NAME=<out> TIME=p24|nat ARGS="--runs run=label,run=label"                                     side-by-side videos + stills
# -> runs/lpd-piq/<NAME>/ ; scores: python3 srcfield/lpd/piq_agg.py (standard library)
# To run: MODE=sample NAME=base-p24 TIME=p24 SHARD=0/2 sbatch --export=ALL --exclude=dgx003,dgx013 --job-name=lpd-piq-base-p24-0 srcfield/slurm/lpd_piq_eval.sbatch
#SBATCH --job-name=lpd-piq
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield; PY="/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python -I -u -B"      # -I: the benchmark files are downloaded data
: "${MODE:?MODE}" "${NAME:?NAME}" "${TIME:?TIME}"; ARGS=${ARGS:-}; SHARD=${SHARD:-0/1}; OUT=$DW/runs/lpd-piq; LOG=$SF/logs/piq_$SLURM_JOB_ID; mkdir -p "$OUT" "$LOG"
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
if [ "$MODE" = viz ]; then
  $PY "$SF/lpd/piq_eval.py" viz --name "$NAME" --time "$TIME" $ARGS 2>&1 | tee "$LOG/viz.log" | grep "wrote\|VIZ_DONE\|rror"; rc=${PIPESTATUS[0]}
  [ $rc -ne 0 ] && tail -30 "$LOG/viz.log"; echo "LPD_PIQ_DONE viz $NAME rc=$rc"; exit $rc
fi
SM=_smoke_j$SLURM_JOB_ID
if [ "$MODE" = sample ]; then EX="--shard $SHARD"; SX="--steps 6"; else EX=""; SX=""; fi
$PY "$SF/lpd/piq_eval.py" $MODE --name "$SM" --time "$TIME" $ARGS --limit 2 $SX > "$LOG/smoke.log" 2>&1; rc=$?
grep -h "check:\|RESULT\|LoRA \|carrier" "$LOG/smoke.log" | cut -c1-400
if [ $rc -ne 0 ] || ! grep -q "RUN_DONE" "$LOG/smoke.log"; then echo "SMOKE FAILED rc=$rc (see $LOG/smoke.log)"; tail -30 "$LOG/smoke.log"; exit 4; fi
case "$OUT/$SM" in "$DW"/runs/lpd-piq/_smoke_j[0-9]*) rm -rf "$OUT/$SM";; esac
echo "SMOKE_OK $NAME"
$PY "$SF/lpd/piq_eval.py" $MODE --name "$NAME" --time "$TIME" $ARGS $EX 2>&1 | tee "$LOG/$NAME.log" | grep "check:\|RESULT\|RUN_DONE\|rror\|/[0-9]* sid"; rc=${PIPESTATUS[0]}
[ $rc -ne 0 ] && tail -30 "$LOG/$NAME.log"
echo "LPD_PIQ_DONE $MODE $NAME rc=$rc"; exit $rc
