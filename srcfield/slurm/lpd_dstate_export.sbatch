#!/bin/bash
# lpd_dstate_export.sbatch -- the state read INSIDE H3 (a dit_state.py checkpoint) on the test clips, as a file for sample.py --state-file.
# -> runs/lpd-dstate/<NAME>/pred_test.npz (dit_state.py --export; it checks itself against the run's test score)
# To run: NAME=dstate-lora-mlhi sbatch --export=ALL --exclude=dgx003,dgx011,dgx013 --job-name=lpd-dstate-export-mlhi srcfield/slurm/lpd_dstate_export.sbatch
#SBATCH --job-name=lpd-dstate-export
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield; PY=/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python
: "${NAME:?NAME}"; LOG=$SF/logs/dstate_$SLURM_JOB_ID; mkdir -p "$LOG"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
nvidia-smi -L
"$PY" "$SF/lpd/dit_state.py" --name "$NAME" --arm "${ARM:-lora}" --out "${OUT:-$DW/runs/lpd-dstate}" --export > "$LOG/export_$NAME.log" 2>&1; rc=$?
grep -h "EXPORT\|rror" "$LOG/export_$NAME.log" | cut -c1-400; [ $rc -ne 0 ] && tail -30 "$LOG/export_$NAME.log"
echo "LPD_DSTATE_EXPORT_DONE $NAME rc=$rc"; exit $rc
