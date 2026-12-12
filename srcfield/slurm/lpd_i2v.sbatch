#!/bin/bash
# lpd_i2v.sbatch -- the frozen H3 in its native image-to-video mode on the test clips (lpd/i2v_sample.py): keyframe = clip frame 16, empty prompt.
# A smoke (2 clips, 6 forwards) first, then the run (resumable). To run: LPD_SEEDK=1 OUT=<DW>/runs/lpd-i2v30/k1 LPD_SUB=<DW>/data/nvsynth/mt3sub30 sbatch --export=ALL --exclude=dgx003,dgx011,dgx013 --job-name=lpd-i2v-k1 srcfield/slurm/lpd_i2v.sbatch
#SBATCH --job-name=lpd-i2v
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield; PY=/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python
: "${OUT:?OUT}"; SM=$DW/runs/_smoke_i2v/j$SLURM_JOB_ID; LOG=$SF/logs/i2v_$SLURM_JOB_ID; mkdir -p "$OUT" "$LOG"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
nvidia-smi -L
"$PY" "$SF/lpd/i2v_sample.py" --out "$SM" --limit 2 --steps 6 > "$LOG/smoke.log" 2>&1 || { echo "SMOKE FAILED (see $LOG/smoke.log)"; tail -30 "$LOG/smoke.log"; exit 4; }
grep -h "check:\|I2V_DONE" "$LOG/smoke.log"; case "$SM" in "$DW"/runs/_smoke_i2v/j[0-9]*) rm -rf "$SM";; esac; rmdir "$DW/runs/_smoke_i2v" 2>/dev/null || true
echo "SMOKE_OK"
"$PY" "$SF/lpd/i2v_sample.py" --out "$OUT" ${EXTRA:-} 2>&1 | tee "$LOG/run.log" | grep "check:\|I2V_DONE\|clip \|Error\|Traceback"; rc=${PIPESTATUS[0]}
echo "LPD_I2V_DONE rc=$rc"; exit $rc
