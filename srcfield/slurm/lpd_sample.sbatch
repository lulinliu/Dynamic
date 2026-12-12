#!/bin/bash
# lpd_sample.sbatch -- LPD sampling evaluation (M4): ONE arm on one GPU. lpd/sample.py generates the future of the 73 held-out NVIDIA clips
# with the frozen H3 (30 forwards) + the arm's injected state, decodes, measures the motion (DIS on the job's CPUs) -> runs/lpd-s1/<arm>/.
#   phase 1  smoke in the same allocation (2 clips, 6 forwards, 1 counterfactual clip, the report) -> runs/_smoke_s1/j<jobid>/ (removed on success)
#   phase 2  the real run (resumable: resubmit to continue), then lpd/sample_report.py -> runs/lpd-s1/report.md
# ARM=base (default): the frozen H3, needs no checkpoint.   ARM=<r1 arm>: needs runs/lpd-r1/<arm>/ckpt.pt (render.py); missing -> exit 3, loudly.
# SMOKE_STATE=1: phase 1 also rebuilds two state arms from the R1 smoke checkpoints (runs/_smoke_r1/sm-gtd, sm-lpd-v3), if they are still there
#                (exercises h3rig.R1State, the parity check with render.py, adherence and the counterfactuals before any R1 run has finished).
# PARITY_ONLY=1 (with ARM=base): only the parity check of h3rig.Rig against runs/lpd-r1/base/result.json (a few forwards).
# To run:  sbatch --job-name=lpd-s1-base --export=ALL,ARM=base,SMOKE_STATE=1 srcfield/slurm/lpd_sample.sbatch
#          sbatch --job-name=lpd-s1-gtd --time=04:30:00 --dependency=afterany:<the arm's lpd-r1 job> --export=ALL,ARM=gtd srcfield/slurm/lpd_sample.sbatch
#SBATCH --job-name=lpd-s1
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield
PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}
ARM=${ARM:-base}; R1=${R1:-$DW/runs/lpd-r1}; OUT=${OUT:-$DW/runs/lpd-s1}; SM=$DW/runs/_smoke_s1/j$SLURM_JOB_ID; LOG=$SF/logs/s1_$SLURM_JOB_ID; mkdir -p "$OUT" "$SM" "$LOG"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
S="$PY $SF/lpd/sample.py"
if [ "${PARITY_ONLY:-0}" = 1 ]; then
  [ "$ARM" = base ] || { echo "PARITY_ONLY is for ARM=base"; exit 2; }
  $S --arm base --parity-only --r1 "$R1" --out "$OUT" 2>&1 | tee "$LOG/parity_base.log"; rc=${PIPESTATUS[0]}
  [ $rc -eq 0 ] && "$PY" "$SF/lpd/sample_report.py" "$OUT" > /dev/null; echo "LPD_S1_PARITY_DONE rc=$rc"; exit $rc
fi
if [ "$ARM" = base ]; then A="--arm base --r1 $R1"
elif [ -n "${LPD_TRANSPORT:-}" ] && [ -n "${CKPT:-}" ]; then [ -e "$CKPT" ] || { echo "MISSING CHECKPOINT $CKPT"; exit 3; }; A="--arm $ARM --ckpt $CKPT"      # transport + trained adapters
elif [ -n "${LPD_LORA:-}" ] && [ -z "${CKPT:-}" ]; then [ -e "$LPD_LORA" ] || { echo "MISSING LORA $LPD_LORA"; exit 3; }; A="--arm $ARM --r1 $R1"      # LoRA on H3 (lora_render.py), with or without transport; read by sample.py from the environment
elif [ -n "${LPD_CARRY:-}" ]; then [ -e "$LPD_CARRY" ] || { echo "MISSING CARRIER CHECKPOINT $LPD_CARRY"; exit 3; }; A="--arm $ARM --r1 $R1"      # carrier tokens (dit_carry.py), read by sample.py from the environment
elif [ -n "${LPD_TRANSPORT:-}" ]; then A="--arm $ARM --r1 $R1"      # Render by transport (lpd/transport.py): no checkpoint; LPD_TRANSPORT / LPD_TR_SLO / LPD_TR_PREVIEW are read by sample.py
else
  CK=${CKPT:-$R1/$ARM/ckpt.pt}
  [ -e "$CK" ] || { echo "MISSING CHECKPOINT $CK: arm $ARM NOT SAMPLED (did its lpd-r1 job fail?)"; exit 3; }
  A="--arm $ARM --ckpt $CK"
fi
if [ -e "$OUT/$ARM/result.json" ]; then echo "already done: $OUT/$ARM"; else
  # ---------------- phase 1: smoke
  $S $A --out "$SM" --limit 2 --steps 6 --ncf 1 > "$LOG/smoke_$ARM.log" 2>&1 || { echo "SMOKE FAILED for $ARM (see $LOG/smoke_$ARM.log)"; tail -30 "$LOG/smoke_$ARM.log"; exit 1; }
  grep -h "check:\|PARITY\|RESULT\|COUNTERFACTUAL" "$LOG/smoke_$ARM.log"
  if [ "${SMOKE_STATE:-0}" = 1 ]; then
    for s in sm-gtd sm-lpd-v3; do
      if [ -e "$DW/runs/_smoke_r1/$s/ckpt.pt" ]; then
        if $S --arm $s --ckpt "$DW/runs/_smoke_r1/$s/ckpt.pt" --out "$SM" --limit 2 --steps 6 --ncf 1 > "$LOG/smoke_$s.log" 2>&1; then grep -h "PARITY\|RESULT\|COUNTERFACTUAL" "$LOG/smoke_$s.log"
        else echo "STATE SMOKE FAILED for $s (see $LOG/smoke_$s.log): the base run continues, the state arms will fail the same way"; tail -30 "$LOG/smoke_$s.log"; STATE_FAIL=1; fi
      else echo "state smoke skipped: $DW/runs/_smoke_r1/$s/ckpt.pt is gone"; fi
    done
  fi
  "$PY" "$SF/lpd/sample_report.py" "$SM" > "$LOG/smoke_report.md" 2>&1 || { echo "SMOKE REPORT FAILED (see $LOG/smoke_report.md)"; tail -30 "$LOG/smoke_report.md"; exit 1; }
  echo "SMOKE_OK $ARM"
  # ---------------- phase 2: the real run
  $S $A --out "$OUT" ${EXTRA:-} > "$LOG/$ARM.log" 2>&1 || { echo "FAILED $ARM (see $LOG/$ARM.log)"; tail -40 "$LOG/$ARM.log"; exit 1; }
  grep -h "check:\|PARITY\|RESULT\|COUNTERFACTUAL" "$LOG/$ARM.log"
  case "$SM" in "$DW"/runs/_smoke_s1/j[0-9]*) [ "${STATE_FAIL:-0}" = 1 ] || rm -rf "$SM";; esac      # the smoke outputs of this job (kept when a state smoke failed)
fi
"$PY" "$SF/lpd/sample_report.py" "$OUT" > /dev/null || echo "REPORT FAILED"
echo "LPD_S1_DONE $ARM state_smoke_failed=${STATE_FAIL:-0}"
[ "${STATE_FAIL:-0}" = 0 ]
