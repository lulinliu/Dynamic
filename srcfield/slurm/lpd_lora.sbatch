#!/bin/bash
# lpd_lora.sbatch -- LoRA on the frozen H3 for the Render (lpd/lora_render.py), one arm on one GPU.
#   phase 1  smoke in the same allocation: 4 clips, 6 steps, validation, checkpoint, result -> runs/_smoke_lora/j<jobid>/ (removed on success)
#   phase 2  the real run -> runs/lpd-lora/<NAME>/
# To run: NAME=bridge-pix ARM=bridge [ARGS="--steps 3000"] sbatch --export=ALL --job-name=lpd-lora-bridge-pix srcfield/slurm/lpd_lora.sbatch
#SBATCH --job-name=lpd-lora
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield; PY=/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python
: "${NAME:?NAME}" "${ARM:?ARM}"; ARGS=${ARGS:-}; PAT=${PAT:-'^attn\.to_(q|k|v|out\.0)$'}
OUT=${OUT:-$DW/runs/lpd-lora}; SM=$DW/runs/_smoke_lora/j$SLURM_JOB_ID; LOG=$SF/logs/lora_$SLURM_JOB_ID; mkdir -p "$OUT" "$LOG"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
nvidia-smi -L
if [ -n "${EVAL:-}" ]; then      # EVAL=<ckpt>: only the validation table of a finished run, with the motion-token columns -> <its directory>/eval_mot.json
  [ -e "$EVAL" ] || { echo "MISSING CHECKPOINT $EVAL"; exit 3; }
  "$PY" "$SF/lpd/motw.py" || { echo "motw selftest failed"; exit 4; }
  "$PY" "$SF/lpd/lora_render.py" --name eval --arm "$ARM" --pattern "$PAT" --out "$OUT" --eval "$EVAL" $ARGS 2>&1 | tee "$LOG/eval_$NAME.log" | grep "RESULT\|EVAL_DONE\|motion tokens\|Error\|error"; rc=${PIPESTATUS[0]}
  [ $rc -ne 0 ] && tail -30 "$LOG/eval_$NAME.log"; echo "LPD_LORA_EVAL_DONE $NAME rc=$rc"; exit $rc
fi
if [ -e "$OUT/$NAME/result.json" ]; then echo "done already: $OUT/$NAME"; exit 0; fi
"$PY" "$SF/lpd/motw.py" || { echo "motw selftest failed"; exit 4; }
"$PY" "$SF/lpd/lora_render.py" --name sm --arm "$ARM" --pattern "$PAT" --out "$SM" $ARGS --limit 4 --steps 6 --val-every 3 --nval 2 --log-every 2 > "$LOG/smoke.log" 2>&1; rc=$?
grep -h "LoRA:\|sigma\*\|val before\|RESULT\|step 6" "$LOG/smoke.log" | cut -c1-420
if [ $rc -ne 0 ] || [ ! -e "$SM/sm/result.json" ]; then echo "SMOKE FAILED rc=$rc (see $LOG/smoke.log)"; tail -30 "$LOG/smoke.log"; exit 4; fi
case "$SM" in "$DW"/runs/_smoke_lora/j[0-9]*) rm -rf "$SM";; esac; rmdir "$DW/runs/_smoke_lora" 2>/dev/null || true
echo "SMOKE_OK $NAME"
"$PY" "$SF/lpd/lora_render.py" --name "$NAME" --arm "$ARM" --pattern "$PAT" --out "$OUT" $ARGS 2>&1 | tee "$LOG/$NAME.log" | grep -v "^\[..:..:..\] step " ; rc=${PIPESTATUS[0]}
grep -h "^\[..:..:..\] step " "$LOG/$NAME.log" | awk 'NR%10==0' | cut -c1-200
echo "LPD_LORA_DONE $NAME rc=$rc"; exit $rc
