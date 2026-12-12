#!/bin/bash
# lpd_align.sbatch -- LoRA on the frozen H3 + alignment of the video tokens' hidden states (lpd/dit_align.py), one arm on one GPU.
#   ALIGN=event  hit / onset / displacement after the onset of the bodies that are still in the context (interaction events)
#   ALIGN=traj   the dense baseline: every body's displacement at the scored frames
#   ALIGN=none   LoRA + flow matching only (the control)
#   phase 1  smoke in the same allocation: 4 clips (+ 4 of --extra), 6 steps, 2 validations, checkpoints, result -> runs/_smoke_align/j<jobid>/ (removed on success)
#   phase 2  the real run -> runs/lpd-align/<NAME>/{ckpt.pt, ckpt_best.pt, log.jsonl, result.json}
# LPD_SUB must be a 30 fps set (never mix 24 and 30 fps). The three arms must get the same ARGS (steps, seed, --extra).
# To run: NAME=align-event ALIGN=event LPD_SUB=<DW>/data/nvsynth/mt3sub30 ARGS="--extra <DW>/data/nvsynth/nvx30/lpd --steps 3000" \
#         sbatch --export=ALL --exclude=dgx003,dgx011,dgx013 --job-name=lpd-align-event srcfield/slurm/lpd_align.sbatch
# Then sample it as any LoRA: ARM=align-event LPD_LORA=<DW>/runs/lpd-align/align-event/ckpt.pt OUT=<DW>/runs/lpd-s1-30 R1=<DW>/runs/lpd-r1-30 LPD_SUB=<DW>/data/nvsynth/mt3sub30 sbatch ... slurm/lpd_sample.sbatch
# Time: lora_render's ctrl arm ran at 3.95 s/step (72 GB peak) on the 24 fps set; 3000 steps + 6 validations of 128 forwards + the test table fit in 8 h. For 6000 steps pass --time=14:00:00.
#SBATCH --job-name=lpd-align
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
: "${NAME:?NAME}" "${ALIGN:?ALIGN (event | traj | none)}" "${LPD_SUB:?LPD_SUB (the 30 fps set, e.g. $DW/data/nvsynth/mt3sub30)}"; ARGS=${ARGS:-}; PAT=${PAT:-'^attn\.to_(q|k|v|out\.0)$'}
OUT=${OUT:-$DW/runs/lpd-align}; SM=$DW/runs/_smoke_align/j$SLURM_JOB_ID; LOG=$SF/logs/align_$SLURM_JOB_ID; mkdir -p "$OUT" "$LOG"
export LPD_SUB PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
nvidia-smi -L
if [ -e "$OUT/$NAME/result.json" ]; then echo "done already: $OUT/$NAME"; exit 0; fi
"$PY" "$SF/lpd/motw.py" || { echo "motw selftest failed"; exit 4; }
"$PY" "$SF/lpd/dit_align.py" --name sm --align "$ALIGN" --pattern "$PAT" --out "$SM" $ARGS --limit 4 --steps 6 --val-every 3 --nval 2 --log-every 2 > "$LOG/smoke.log" 2>&1; rc=$?
grep -h "align $ALIGN\|extra set\|val before\|RESULT\|step 6" "$LOG/smoke.log" | cut -c1-600
if [ $rc -ne 0 ] || [ ! -e "$SM/sm/result.json" ] || [ ! -e "$SM/sm/ckpt.pt" ]; then echo "SMOKE FAILED rc=$rc (see $LOG/smoke.log)"; tail -30 "$LOG/smoke.log"; exit 4; fi
# the smoke checkpoint must be a lora_render checkpoint (what sample.py --lora loads): keys and the args it reads
"$PY" - "$SM/sm/ckpt.pt" <<'E' || { echo "SMOKE CHECKPOINT IS NOT A lora_render CHECKPOINT"; exit 4; }
import sys, torch
ck = torch.load(sys.argv[1], map_location='cpu', weights_only=True); a = ck['args']
assert {'lora', 'args', 'step', 'sigma_star'} <= set(ck) and a['arm'] == 'ctrl' and all(k in a for k in ('name', 'pattern', 'rank', 'alpha', 'sample_steps')), sorted(ck)
assert all(set(v) == {'A', 'B'} for v in ck['lora'].values()) and len(ck['lora']) > 0
print('checkpoint ok: %d LoRA layers, step %d, head %s' % (len(ck['lora']), ck['step'], 'head' in ck))
E
case "$SM" in "$DW"/runs/_smoke_align/j[0-9]*) rm -rf "$SM";; esac; rmdir "$DW/runs/_smoke_align" 2>/dev/null || true
echo "SMOKE_OK $NAME"
"$PY" "$SF/lpd/dit_align.py" --name "$NAME" --align "$ALIGN" --pattern "$PAT" --out "$OUT" $ARGS 2>&1 | tee "$LOG/$NAME.log" | grep -v "^\[..:..:..\] step " ; rc=${PIPESTATUS[0]}
grep -h "^\[..:..:..\] step " "$LOG/$NAME.log" | awk 'NR%10==0' | cut -c1-260
echo "LPD_ALIGN_DONE $NAME rc=$rc"; exit $rc
