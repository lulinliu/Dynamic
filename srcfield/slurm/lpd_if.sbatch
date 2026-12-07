#!/bin/bash
# lpd_if.sbatch -- LPD experiment M6 (Render interface comparison on the frozen H3): ONE arm of configs/if_matrix.txt per 1-GPU job.
# Needs: lat_full.npy, the cached context features, and the seed-0 E0 checkpoint runs/lpd-e0n/id-h3ctx-v3-s0/ckpt.pt (job 1258963).
# Phase 1 (smoke, in this allocation, runs/_smoke_if/<jobid>): the arm for 6 steps on 6 clips -- calibration, training, every evaluation, the
#   zero-init check (xattn / splat must equal the base H3 at step 0; the run stops otherwise) and the checkpoint reload through IfState.
#   seq jobs also run seq-gtd without and with the attention gate; `render_if.py --gate-decide` then fixes --seq-gate for BOTH seq arms
#   (first job to decide writes runs/lpd-if/seq_gate.txt; delete that file to decide again): gate 0.1 only if the un-gated extra rows make
#   the base worse by > 10 % at step 0 and the gated smoke ran.
# Phase 2 (only if phase 1 passed): the arm, 3000 steps -> runs/lpd-if/<arm>/{result.json, log.jsonl, ckpt.pt}; then the report.
# To run:  ARM=splat-gtd sbatch --dependency=afterok:1258963 srcfield/slurm/lpd_if.sbatch      (seq arms: add --time=10:00:00)
#SBATCH --job-name=lpd-if
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield
PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}
MATRIX=${MATRIX:-$SF/configs/if_matrix.txt}; OUT=${OUT:-$DW/runs/lpd-if}; E0=${E0:-$DW/runs/lpd-e0n}; LOG=$SF/logs/if_$SLURM_JOB_ID; mkdir -p "$OUT" "$LOG"
SM=$DW/runs/_smoke_if/$SLURM_JOB_ID; mkdir -p "$SM"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ARM=${ARM:?set ARM to a name of the matrix}
getargs() { grep -v '^\s*#' "$MATRIX" | grep '|' | sed "s#@E0@#$E0#g" | awk -F'|' -v a="$1" '{n=$1; gsub(/[ \t]/, "", n); if (n == a) print $2}'; }
args=$(getargs "$ARM"); [ -n "$args" ] || { echo "no arm $ARM in $MATRIX"; exit 1; }
nvidia-smi -L; echo "arm $ARM: $args"
smoke() {   # smoke <name> <nval> <args...>
  local name=$1 nv=$2; shift 2
  "$PY" "$SF/lpd/render_if.py" --name "$name" --out "$SM" --limit 6 --nval "$nv" --steps 6 --log-every 2 --val-every 3 "$@" > "$LOG/$name.log" 2>&1
  local rc=$?; grep -E "step 0|trainable|seq layout|reload check|RESULT|Error|error|assert" "$LOG/$name.log" | cut -c1-600; return $rc
}
GATE=""
case "$ARM" in
  seq-*)
    smoke "sm-$ARM" 6 $args || { echo "SMOKE FAILED: sm-$ARM"; tail -30 "$LOG/sm-$ARM.log"; exit 1; }
    if [ "$ARM" != seq-gtd ]; then smoke sm-seq-gtd 6 $(getargs seq-gtd) || { echo "SMOKE FAILED: sm-seq-gtd"; tail -30 "$LOG/sm-seq-gtd.log"; exit 1; }; fi
    smoke sm-seq-gtd-gate 6 $(getargs seq-gtd) --seq-gate 0.1 || { echo "gated smoke failed (the gate will not be used):"; tail -15 "$LOG/sm-seq-gtd-gate.log"; rm -f "$SM/sm-seq-gtd-gate/result.json"; }
    v=$("$PY" "$SF/lpd/render_if.py" --gate-decide "$SM") || { echo "gate decision failed"; exit 1; }
    ( set -o noclobber; echo "$v" > "$OUT/seq_gate.txt" ) 2>/dev/null || true
    v=$(cat "$OUT/seq_gate.txt"); echo "SEQ GATE DECISION: $v (this job computed $( "$PY" "$SF/lpd/render_if.py" --gate-decide "$SM" 2>&1 | tr '\n' ' '))"
    [ "$v" != 0 ] && GATE="--seq-gate $v" ;;
  *)
    smoke "sm-$ARM" 2 $args || { echo "SMOKE FAILED: sm-$ARM"; tail -30 "$LOG/sm-$ARM.log"; exit 1; } ;;
esac
rm -f "$SM"/*/ckpt.pt
echo "PHASE 1 PASSED; phase 2: $ARM $args $GATE ${EXTRA:-}"
"$PY" "$SF/lpd/render_if.py" --name "$ARM" --out "$OUT" $args $GATE ${EXTRA:-} > "$LOG/$ARM.log" 2>&1 || { echo "FAILED $ARM (see $LOG/$ARM.log)"; tail -30 "$LOG/$ARM.log"; exit 1; }
grep -h RESULT "$LOG/$ARM.log" || true
"$PY" "$SF/lpd/render_if.py" --report "$OUT" --r1 "$DW/runs/lpd-r1"
echo LPD_IF_DONE
